"""Abstract base class for multi-agent harness strategies.

All harness implementations (BranchHarness, ParallelHarness, AsyncHarness, etc.)
must implement this interface. This enables:
- Config-driven harness switching
- Uniform ARES training integration via FleetorAgent adapter
- Decoupling between harness logic and environment/training layers
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

import torch


class ScheduleStatus(str, Enum):
    """Agent scheduling state within the harness."""
    WAITING = "waiting"        # Ready for LLM inference
    GENERATING = "generating"  # LLM inference in progress
    PENDING = "pending"        # Waiting for environment step
    FINISHED = "finished"      # Harness execution complete


@dataclass
class ToolCall:
    """A single tool invocation request from the harness to the environment."""
    tool_name: str
    arguments: Dict[str, Any]
    call_id: int = 0
    agent_id: str = ""


@dataclass
class ToolsRequest:
    """Collection of tool calls to be executed by the environment."""
    tool_calls: List[ToolCall]
    agent_id: str = ""
    done: bool = False


@dataclass
class EnvResult:
    """Result from environment after executing tool calls."""
    observation: str
    reward: float = 0.0
    done: bool = False
    info: Dict[str, Any] = None

    def __post_init__(self):
        if self.info is None:
            self.info = {}


class BaseHarness(ABC):
    """Abstract base for all multi-agent harness strategies.

    Lifecycle:
        1. reset(prompt, tokenizer, tools_info) - Initialize with task
        2. Loop:
            a. get_llm_input() - Get tokenized input for active agent
            b. add_llm_output(output) - Parse LLM response, get tool requests
            c. add_env_output(result) - Feed environment results back
        3. get_trajectory() - Extract training-compatible trajectory

    All implementations must maintain token-level state for training compatibility.
    """

    @abstractmethod
    def reset(
        self,
        prompt: Dict[str, Any],
        tokenizer: Any = None,
        tools_info: List[Dict[str, Any]] = None,
    ) -> None:
        """Initialize the harness with a task prompt and tools.

        Args:
            prompt: Dict containing at minimum 'input_ids' (tokenized prompt tensor)
                   or 'observation' (text) and metadata like 'ares_id', 'sample_n_id'.
            tokenizer: HuggingFace tokenizer for encoding/decoding.
                      Optional for backends that don't require tokenization (e.g., ChatAPI).
            tools_info: List of tool definitions (OpenAI function format).
        """
        ...

    @abstractmethod
    def get_active_agents(self) -> List[str]:
        """Return IDs of currently active agents needing LLM inference."""
        ...

    @abstractmethod
    def get_llm_input(self, agent_id: Optional[str] = None) -> Dict[str, Any]:
        """Get tokenized input for LLM generation.

        Args:
            agent_id: Specific agent to get input for. If None, returns
                     input for the next agent needing inference.

        Returns:
            Dict with keys: input_ids, attention_mask, max_new_tokens,
            ares_id, sample_n_id, model_version, etc.
        """
        ...

    @abstractmethod
    def add_llm_output(
        self,
        llm_output: Dict[str, Any],
        agent_id: Optional[str] = None,
    ) -> Optional[ToolsRequest]:
        """Process LLM generation output.

        Parses the generated text, extracts tool calls, manages agent state.

        Args:
            llm_output: Dict with keys: input_ids, attention_mask, logprobs
                       (all as tensors from vLLM/API).
            agent_id: Which agent this output belongs to.

        Returns:
            ToolsRequest if tools need to be executed by environment,
            None if internal routing occurred (e.g., branch creation).
        """
        ...

    @abstractmethod
    def add_env_output(
        self,
        env_output: EnvResult,
        agent_id: Optional[str] = None,
    ) -> None:
        """Feed environment execution results back to the harness.

        Args:
            env_output: Result from environment tool execution.
            agent_id: Which agent should receive this result.
        """
        ...

    @abstractmethod
    def is_finished(self) -> bool:
        """Check if the harness has completed execution."""
        ...

    @abstractmethod
    def get_trajectory(self) -> Dict[str, torch.Tensor]:
        """Extract training-compatible trajectory.

        Returns:
            Dict with keys:
            - input_ids: Full token sequence (prompt + generated)
            - attention_mask: Valid token mask
            - logprobs: Log probabilities for each token
            - assistant_mask: 1 for model-generated tokens, 0 for prompt/env tokens
            - token_msg_idx: Message index for each token
            - env_scores: Reward signal per token (uniform across sequence)
            - loss_weight: Per-token loss weight for training
            - sample_index: Index to distinguish main/sub-agent samples
            - msg_infos: List of message metadata dicts
            - turn_counts: Total turn count
        """
        ...

    @property
    @abstractmethod
    def schedule_status(self) -> ScheduleStatus:
        """Current scheduling state of the harness."""
        ...

    # ------------------------------------------------------------------
    # Optional methods with default implementations
    # ------------------------------------------------------------------

    def get_llm_inputs_parallel(self) -> List[Dict[str, Any]]:
        """Get LLM inputs for ALL active agents (parallel inference).

        Default implementation returns a single input from get_llm_input().
        Override for harnesses that support parallel agent inference.
        """
        llm_input = self.get_llm_input()
        return [llm_input] if llm_input else []

    def get_eval_metrics(self) -> Dict[str, Any]:
        """Get evaluation metrics for this episode.

        Default returns empty dict. Override to provide harness-specific metrics.
        """
        return {}

    def add_llm_error(
        self,
        error: str,
        agent_id: Optional[str] = None,
    ) -> bool:
        """Consume a terminal LLM request failure when the harness can recover."""
        return False

    def handle_orchestrator_step_limit(
        self, agent_id: Optional[str] = None,
    ) -> Optional[ToolsRequest]:
        """Retire or submit an agent whose orchestrator-owned step budget ended."""
        return None

    def set_orchestrator_step_budget(
        self,
        agent_id: str,
        used_steps: int,
        max_steps: Optional[int],
    ) -> None:
        """Expose an orchestrator-owned per-agent budget to the harness.

        The orchestrator remains the sole authority that counts and enforces
        these steps. Harnesses may use this callback to make that external
        budget visible to an agent without reviving a separate legacy turn
        limit.
        """
        return None
