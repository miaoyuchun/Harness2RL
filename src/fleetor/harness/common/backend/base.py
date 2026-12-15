"""Abstract base class for LLM I/O backends.

Backends handle all LLM-specific I/O operations (encoding, decoding, token tracking)
while the harness orchestrator handles pure logic (state machine, sub-agent lifecycle).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# Fixed margin (tokens) added to every estimate to cover chat-template control
# tokens and tokenizer-vs-tiktoken drift that litellm.token_counter misses.
TOKEN_ESTIMATE_MARGIN = 512
# Minimum completion budget we will ever request. When the remaining context
# headroom drops below this, the request is not worth issuing with a tiny budget
# (it produces truncated garbage); the backend's is_exceeded_max_token check is
# what actually ends the episode in that case.
MIN_OUTPUT_TOKENS = 512


def estimate_input_tokens(
    model: str,
    messages: List[Dict],
    tools: Optional[List[Dict]] = None,
) -> int:
    """Estimate the token cost of a Chat Completions request (messages + tools).

    Single source of truth shared by the orchestrator's max_tokens clamp and the
    backend's is_exceeded_max_token check, so both reason about the SAME input
    size. ``tools`` must be the value actually sent on the wire (None in XML mode,
    where the tool spec already lives inside the system prompt) so the schema is
    not double-counted.

    Uses litellm.token_counter (which natively accepts ``tools``); falls back to a
    chars/4 heuristic if it is unavailable. The fixed margin is added by callers,
    not here, so the raw estimate stays composable.
    """
    try:
        import litellm

        return int(litellm.token_counter(model=model, messages=messages, tools=tools))
    except Exception:
        n = sum(len(str(m.get("content", "") or "")) for m in messages)
        if tools:
            try:
                n += len(json.dumps(tools))
            except Exception:
                pass
        return n // 4


@dataclass
class TensorResponseState:
    """Response state for VLLMTensorBackend (torch tensors)."""
    # Populated by VLLMTensorBackend at runtime
    token_ids: Any = None       # torch.Tensor
    logprobs: Any = None        # torch.Tensor
    assistant_mask: Any = None  # torch.Tensor
    token_msg_idx: Any = None   # torch.Tensor


@dataclass
class MessageResponseState:
    """Response state for ChatAPI/VLLMAPI backends (message lists)."""
    messages: List[Dict] = field(default_factory=list)
    raw_responses: List[Any] = field(default_factory=list)


@dataclass
class AgentState:
    """Backend-agnostic state container for an agent context.

    Each agent (main or sub-agent) holds one AgentState. The backend operates
    on prompt_state and response_state without knowledge of harness orchestration.
    """
    prompt_state: Any = None           # Backend-specific prompt repr
    response_state: Any = None         # Backend-specific accumulated response
    messages: List[Dict] = field(default_factory=list)  # Message-level log (all modes)
    turn_count: int = 0
    new_msg_idx: int = 0
    completed: bool = False
    reward: List[float] = field(default_factory=list)


@dataclass
class ParsedLLMOutput:
    """Parsed result from backend.parse_llm_output()."""
    text: str                          # Decoded text content
    tool_calls: List[Dict]             # Unified format: [{"function": ..., "arguments": ...}]
    response_delta: Any = None         # Backend-specific delta to append
    raw_output: Any = None             # Original output for reference
    memory_update: Optional[str] = None  # Captured <memory>...</memory> note (if any)
    reasoning: str = ""                # Thinking-model reasoning_content (empty if none)


class LLMBackend(ABC):
    """Abstract LLM I/O backend for BranchHarness.

    Responsibilities:
    - Encoding initial prompts (chat → backend-specific representation)
    - Building LLM input requests
    - Parsing LLM outputs (tokens/messages → text + tool calls)
    - Appending responses and observations to state
    - Building trajectories for training/logging

    NOT responsible for:
    - State machine logic (branch/return/finish routing)
    - Sub-agent lifecycle management
    - Turn counting or budget warnings
    """

    @abstractmethod
    def init_state(self) -> AgentState:
        """Create a fresh AgentState with backend-appropriate response_state."""
        ...

    @abstractmethod
    def encode_initial_prompt(
        self,
        chat: List[Dict],
        tools_info: List[Dict],
        tokenizer: Any = None,
        enable_thinking: bool = False,
    ) -> Any:
        """Encode system+user chat into backend-specific prompt representation.

        Args:
            chat: List of message dicts [{"role": ..., "content": ...}]
            tools_info: OpenAI-format tool definitions
            tokenizer: HuggingFace tokenizer (None for ChatAPI)
            enable_thinking: Whether to enable thinking mode

        Returns:
            Opaque prompt_state (torch.Tensor for vLLM, List[Dict] for ChatAPI)
        """
        ...

    @abstractmethod
    def get_llm_input(
        self,
        state: AgentState,
        max_tokens: int,
        max_seq_len: int,
        agent_name: str = "main",
        **kwargs,
    ) -> Dict[str, Any]:
        """Build LLM input request from current state.

        For vLLM: returns {input_ids, attention_mask, max_new_tokens, _agent_name}
        For ChatAPI: returns {messages, tools, max_tokens, model, _agent_name}
        """
        ...

    @abstractmethod
    def parse_llm_output(
        self,
        llm_output: Dict[str, Any],
        state: AgentState,
    ) -> ParsedLLMOutput:
        """Parse LLM output into text + tool calls + response delta.

        For vLLM: decodes new tokens, regex-parses tool calls
        For ChatAPI: extracts message.content + message.tool_calls
        """
        ...

    @abstractmethod
    def append_response(
        self,
        state: AgentState,
        parsed: ParsedLLMOutput,
    ) -> None:
        """Append LLM response to agent state (in-place).

        For vLLM: concatenate token tensors with assistant_mask=1
        For ChatAPI: append assistant message to messages list
        """
        ...

    @abstractmethod
    def append_observation(
        self,
        state: AgentState,
        observation: str,
        role: str = "tool",
        name: Optional[str] = None,
        tool_call_id: Optional[str] = None,
    ) -> None:
        """Append environment observation to agent state (in-place).

        For vLLM: encode text → concat tensors with assistant_mask=0
        For ChatAPI: append tool/user message to messages list

        Args:
            tool_call_id: Original tool_call_id from the assistant message.
                         If provided, used as-is for the tool response.
                         If None, a synthetic ID is generated.
        """
        ...

    @abstractmethod
    def get_trajectory(
        self,
        state: AgentState,
        max_tokens: int = 0,
        max_seq_len: int = 0,
    ) -> Dict[str, Any]:
        """Build trajectory from agent state.

        For vLLM: returns tensor dict {input_ids, logprobs, assistant_mask, ...}
        For ChatAPI: returns message-level dict for logging/eval
        """
        ...

    @property
    @abstractmethod
    def requires_tokenizer(self) -> bool:
        """Whether this backend needs a tokenizer for operation."""
        ...

    def is_exceeded_max_token(
        self,
        state: AgentState,
        max_tokens: int,
        max_seq_len: int,
    ) -> bool:
        """Check if token/message limits are exceeded.

        Default implementation works for tensor backends.
        Override for message-based backends.
        """
        return False
