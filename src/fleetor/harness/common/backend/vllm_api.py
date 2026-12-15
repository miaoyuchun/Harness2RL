"""VLLMAPIBackend — tokenizer-based backend for vLLM Completions API debugging.

Uses tokenizer for template rendering and text encoding, but communicates with
vLLM via HTTP /completions endpoint (no GPU tensors).
Tool calls are extracted via regex (same as VLLMTensorBackend).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fleetor.harness.common.backend.base import AgentState, LLMBackend, MessageResponseState, ParsedLLMOutput
from fleetor.harness.common.branch_utils import (
    extract_all_fn_calls,
    extract_xml_fn_calls,
    format_message_to_append,
)

logger = logging.getLogger(__name__)


class VLLMAPIBackend(LLMBackend):
    """Backend for vLLM /completions API debugging.

    This backend:
    - Uses tokenizer.apply_chat_template(tokenize=False) for prompt rendering
    - Builds text-based /completions requests
    - Extracts tool calls via regex (same format as training mode)
    - Tracks conversation as accumulated text
    - Does NOT produce tensor trajectories (no torch needed at runtime)
    """

    def __init__(
        self,
        tokenizer: Any = None,
        model: str = "qwen-72b",
        base_url: str = "http://localhost:8000/v1",
        tool_call_format: str = "xml",
    ):
        self.tokenizer = tokenizer
        self.model = model
        self.base_url = base_url
        # "xml" -> R2E-Gym <function=...>; "native" -> Hermes <tool_call>{json}</tool_call>.
        self.tool_call_format = tool_call_format

    @property
    def requires_tokenizer(self) -> bool:
        return True

    def set_tokenizer(self, tokenizer: Any) -> None:
        """Set/update tokenizer."""
        self.tokenizer = tokenizer

    def init_state(self) -> AgentState:
        """Create fresh state with text-based response tracking."""
        state = AgentState()
        # response_state stores accumulated text (prompt + responses + observations)
        state.response_state = MessageResponseState()
        return state

    def encode_initial_prompt(
        self,
        chat: List[Dict],
        tools_info: List[Dict],
        tokenizer: Any = None,
        enable_thinking: bool = False,
    ) -> Any:
        """Render chat template to text string (no tokenization to tensors).

        Returns the full prompt text as prompt_state.
        """
        tok = tokenizer or self.tokenizer
        if tok is None:
            raise ValueError("VLLMAPIBackend requires a tokenizer")

        try:
            prompt_text = tok.apply_chat_template(
                chat, tools=tools_info, add_generation_prompt=True, tokenize=False,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            prompt_text = tok.apply_chat_template(
                chat, tools=tools_info, add_generation_prompt=True, tokenize=False,
            )

        return {
            "prompt_text": prompt_text,
            "chat": list(chat),
            "tools_info": tools_info,
            "enable_thinking": enable_thinking,
        }

    def get_llm_input(
        self,
        state: AgentState,
        max_tokens: int,
        max_seq_len: int,
        agent_name: str = "main",
        **kwargs,
    ) -> Dict[str, Any]:
        """Build vLLM /completions request.

        Returns the full prompt text (initial + accumulated conversation).
        """
        prompt_data = state.prompt_state
        rs: MessageResponseState = state.response_state

        # Build full text: initial prompt + all responses/observations
        full_text = prompt_data["prompt_text"]
        for msg in rs.messages:
            if msg["role"] == "assistant":
                full_text += msg["content"]
            else:
                # Observation: format using ChatML template
                formatted = format_message_to_append(
                    self.tokenizer, state.messages, msg
                )
                full_text += formatted
                # Add generation prompt after observation
                full_text += "<|im_start|>assistant\n"

        return {
            "prompt": full_text,
            "max_tokens": max_tokens, #min(max_tokens, 4096),
            "model": self.model,
            "base_url": self.base_url,
            "_agent_name": agent_name,
            "_backend": "vllm_api",
        }

    def parse_llm_output(
        self,
        llm_output: Dict[str, Any],
        state: AgentState,
    ) -> ParsedLLMOutput:
        """Parse vLLM /completions response text.

        Handles both:
        - Raw response object with choices[0].text
        - Pre-parsed dict with 'text' key
        """
        if hasattr(llm_output, "choices"):
            text = llm_output.choices[0].text or ""
        elif "text" in llm_output:
            text = llm_output["text"]
        elif "content" in llm_output:
            text = llm_output["content"]
        else:
            text = ""

        # Extract tool calls via regex (same as training mode)
        if self.tool_call_format == "xml":
            tool_calls = extract_xml_fn_calls(text)
        else:
            tool_calls = extract_all_fn_calls(text)

        return ParsedLLMOutput(
            text=text,
            tool_calls=tool_calls,
            response_delta={"role": "assistant", "content": text},
            raw_output=llm_output,
        )

    def append_response(
        self,
        state: AgentState,
        parsed: ParsedLLMOutput,
    ) -> None:
        """Append assistant response text."""
        rs: MessageResponseState = state.response_state
        rs.messages.append(parsed.response_delta)

    def append_observation(
        self,
        state: AgentState,
        observation: str,
        role: str = "tool",
        name: Optional[str] = None,
        tool_call_id: Optional[str] = None,
    ) -> None:
        """Append observation message."""
        rs: MessageResponseState = state.response_state
        msg = {"role": role, "content": observation}
        if name:
            msg["name"] = name
        rs.messages.append(msg)

    def get_trajectory(
        self,
        state: AgentState,
        max_tokens: int = 0,
        max_seq_len: int = 0,
    ) -> Dict[str, Any]:
        """Build text-level trajectory for logging/eval."""
        prompt_data = state.prompt_state
        rs: MessageResponseState = state.response_state

        return {
            "messages": list(prompt_data["chat"]) + [
                m for m in rs.messages
            ],
            "prompt_text": prompt_data["prompt_text"],
            "turn_counts": state.turn_count,
            "is_finish": state.completed,
            "reward": state.reward,
        }

    def is_exceeded_max_token(
        self,
        state: AgentState,
        max_tokens: int,
        max_seq_len: int,
    ) -> bool:
        """Estimate token usage from text length (rough heuristic).

        Uses character count / 4 as rough token estimate.
        """
        prompt_data = state.prompt_state
        rs: MessageResponseState = state.response_state

        total_chars = len(prompt_data.get("prompt_text", ""))
        for msg in rs.messages:
            total_chars += len(msg.get("content", ""))

        estimated_tokens = total_chars // 4
        return estimated_tokens >= max_seq_len if max_seq_len else False
