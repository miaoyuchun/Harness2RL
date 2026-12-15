"""PassthroughHarness - Simple harness for "reverse" environments like OpenClaw.

In a reverse environment, the container runs its own agent loop and sends
LLM requests to us. Our job is simply:
  1. Receive the container's request as "observation"
  2. Generate a response via vLLM
  3. Send the response back (via the "respond" tool call to env)
  4. Repeat until done

This harness maintains token tracking for training compatibility.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

from fleetor.harness.common.base import BaseHarness, EnvResult, ScheduleStatus, ToolCall, ToolsRequest

logger = logging.getLogger(__name__)


@dataclass
class PassthroughHarnessConfig:
    """Configuration for PassthroughHarness."""

    max_turns: int = 50
    max_tokens: int = 32768
    max_seq_len: int = 40960
    enable_thinking: bool = True
    # The tool name used to send response back to container
    respond_tool_name: str = "respond"


class PassthroughHarness(BaseHarness):
    """Simple passthrough harness for reverse-environment patterns.

    The container sends LLM requests; we generate responses and send them back.
    Each turn is independent — the container manages its own conversation context.

    From ARES training perspective:
    - Each turn = one LLM generation
    - The "tool call" is always "respond" with the generated content
    - Reward comes from env (container's final evaluation)
    """

    def __init__(self, config: PassthroughHarnessConfig):
        self.config = config
        self._status = ScheduleStatus.WAITING

        # Will be set in reset()
        self.tokenizer = None
        self.tools_info: List[Dict] = []
        self.initial_prompt_tokens = torch.empty(0, dtype=torch.long)

        # Token tracking for training
        self.token_ids = torch.empty(0, dtype=torch.long)
        self.logprobs = torch.empty(0, dtype=torch.float)
        self.assistant_mask = torch.empty(0, dtype=torch.long)
        self.token_msg_idx = torch.empty(0, dtype=torch.long)
        self.messages: List[Dict] = []

        # State
        self.turn_count = 0
        self.new_msg_idx = 0
        self.completed = False
        self.reward: float = 0.0

        # Current observation (messages from container's LLM request)
        self._current_observation: str = ""
        self._pending_env_result: bool = False

    @property
    def schedule_status(self) -> ScheduleStatus:
        return self._status

    def reset(
        self,
        prompt: Dict[str, Any],
        tokenizer: Any,
        tools_info: List[Dict[str, Any]],
    ) -> None:
        """Initialize with task prompt and tools.

        For OpenClaw, the initial prompt contains a system message and
        a placeholder user message. The real content comes from env output.
        """
        self.tokenizer = tokenizer
        self.tools_info = tools_info

        # Store initial prompt tokens
        input_ids = prompt.get('input_ids', torch.empty(0, dtype=torch.long))
        if input_ids.dim() > 1:
            input_ids = input_ids.squeeze(0)
        self.initial_prompt_tokens = input_ids.clone()

        # Initialize token tracking with prompt
        self.token_ids = input_ids.clone()
        self.logprobs = torch.zeros(input_ids.size(0), dtype=torch.float)
        self.assistant_mask = torch.zeros(input_ids.size(0), dtype=torch.long)
        self.token_msg_idx = torch.zeros(input_ids.size(0), dtype=torch.long)

        # State
        self.turn_count = 0
        self.new_msg_idx = 0
        self.completed = False
        self.reward = 0.0
        self._current_observation = ""
        self._pending_env_result = False
        self._status = ScheduleStatus.WAITING
        self.messages = []

        logger.info(
            f"[PassthroughHarness] Reset: prompt_len={input_ids.size(0)}, "
            f"max_turns={self.config.max_turns}"
        )

    def get_active_agents(self) -> List[str]:
        """Only one agent (the passthrough responder)."""
        if self.completed:
            return []
        return ["main"]

    def get_llm_input(self, agent_id: Optional[str] = None) -> Dict[str, Any]:
        """Get tokenized input for LLM generation.

        Returns the current accumulated token sequence for vLLM to continue.
        """
        if self.completed:
            return {}

        if self._status != ScheduleStatus.WAITING:
            return {}

        # Build input from current tokens
        input_ids = self.token_ids.unsqueeze(0)  # [1, seq_len]
        attention_mask = torch.ones_like(input_ids)

        # Respect max_seq_len
        if input_ids.size(1) > self.config.max_seq_len:
            # Truncate from the left (keep most recent context)
            input_ids = input_ids[:, -self.config.max_seq_len:]
            attention_mask = attention_mask[:, -self.config.max_seq_len:]

        max_new_tokens = min(
            self.config.max_tokens,
            self.config.max_seq_len - input_ids.size(1),
        )

        if max_new_tokens <= 0:
            logger.warning("[PassthroughHarness] No room for generation, finishing")
            self.completed = True
            self._status = ScheduleStatus.FINISHED
            return {}

        self._status = ScheduleStatus.GENERATING

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'max_new_tokens': max_new_tokens,
        }

    def add_llm_output(
        self,
        llm_output: Dict[str, Any],
        agent_id: Optional[str] = None,
    ) -> Optional[ToolsRequest]:
        """Process LLM output — extract response text and create 'respond' tool call.

        The entire generated text is the response to send back to the container.
        """
        if self.completed:
            return None

        # Extract generated tokens
        full_ids = llm_output.get('input_ids', None)
        full_logprobs = llm_output.get('logprobs', None)

        if full_ids is None:
            logger.warning("[PassthroughHarness] No input_ids in llm_output")
            self._status = ScheduleStatus.WAITING
            return None

        if full_ids.dim() > 1:
            full_ids = full_ids.squeeze(0)
        if full_logprobs is not None and full_logprobs.dim() > 1:
            full_logprobs = full_logprobs.squeeze(0)

        # The generated part is everything beyond our current token_ids
        prompt_len = self.token_ids.size(0)
        generated_ids = full_ids[prompt_len:]

        if generated_ids.size(0) == 0:
            logger.warning("[PassthroughHarness] Empty generation")
            self._status = ScheduleStatus.WAITING
            return None

        # Extract logprobs for generated tokens
        if full_logprobs is not None:
            generated_logprobs = full_logprobs[prompt_len:]
        else:
            generated_logprobs = torch.zeros(generated_ids.size(0), dtype=torch.float)

        # Append generated tokens to tracking
        self.token_ids = torch.cat([self.token_ids, generated_ids])
        self.logprobs = torch.cat([self.logprobs, generated_logprobs])
        # Mark generated tokens as assistant (trainable)
        self.assistant_mask = torch.cat([
            self.assistant_mask,
            torch.ones(generated_ids.size(0), dtype=torch.long),
        ])
        self.new_msg_idx += 1
        self.token_msg_idx = torch.cat([
            self.token_msg_idx,
            torch.full((generated_ids.size(0),), self.new_msg_idx, dtype=torch.long),
        ])

        # Decode the generated text
        response_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        self.turn_count += 1
        self.messages.append({
            "role": "assistant",
            "content": response_text,
            "turn": self.turn_count,
        })

        logger.debug(
            f"[PassthroughHarness] Turn {self.turn_count}: "
            f"generated {generated_ids.size(0)} tokens"
        )

        # Check turn limit
        if self.turn_count >= self.config.max_turns:
            logger.info("[PassthroughHarness] Max turns reached, finishing")
            self.completed = True
            self._status = ScheduleStatus.FINISHED
            return None

        # Create "respond" tool call to send response back to container
        self._status = ScheduleStatus.PENDING
        self._pending_env_result = True

        return ToolsRequest(
            tool_calls=[
                ToolCall(
                    tool_name=self.config.respond_tool_name,
                    arguments={"content": response_text},
                    agent_id="main",
                )
            ],
            agent_id="main",
        )

    def add_env_output(
        self,
        env_output: EnvResult,
        agent_id: Optional[str] = None,
    ) -> None:
        """Process environment output — the next observation from container.

        The observation is the next LLM request from the container,
        formatted as text. We tokenize and append it to the sequence.
        """
        self._pending_env_result = False

        if env_output.done:
            self.completed = True
            self.reward = env_output.reward
            self._status = ScheduleStatus.FINISHED
            logger.info(
                f"[PassthroughHarness] Episode done: reward={env_output.reward}, "
                f"turns={self.turn_count}"
            )
            return

        # Update reward if provided
        if env_output.reward != 0.0:
            self.reward = env_output.reward

        # Tokenize the observation and append to sequence
        observation = env_output.observation
        if observation:
            self._current_observation = observation

            # Encode as user message
            obs_text = f"\n{observation}\n"
            obs_tokens = self.tokenizer.encode(obs_text, add_special_tokens=False)
            obs_tensor = torch.tensor(obs_tokens, dtype=torch.long)

            # Append to token tracking (env tokens are NOT trainable)
            self.token_ids = torch.cat([self.token_ids, obs_tensor])
            self.logprobs = torch.cat([
                self.logprobs,
                torch.zeros(obs_tensor.size(0), dtype=torch.float),
            ])
            self.assistant_mask = torch.cat([
                self.assistant_mask,
                torch.zeros(obs_tensor.size(0), dtype=torch.long),
            ])
            self.new_msg_idx += 1
            self.token_msg_idx = torch.cat([
                self.token_msg_idx,
                torch.full((obs_tensor.size(0),), self.new_msg_idx, dtype=torch.long),
            ])

            self.messages.append({
                "role": "user",
                "content": observation,
                "turn": self.turn_count,
            })

        # Ready for next generation
        self._status = ScheduleStatus.WAITING

    def is_finished(self) -> bool:
        return self.completed

    def get_trajectory(self) -> Dict[str, torch.Tensor]:
        """Extract training-compatible trajectory.

        Returns the full token sequence with masks for training.
        """
        seq_len = self.token_ids.size(0)

        # Apply reward uniformly across assistant tokens
        env_scores = torch.zeros(seq_len, dtype=torch.float)
        if self.reward != 0.0:
            env_scores = self.assistant_mask.float() * self.reward

        # Loss weight: uniform for passthrough (all assistant tokens trained equally)
        loss_weight = self.assistant_mask.float()

        # Sample index: all main agent (0)
        sample_index = torch.zeros(seq_len, dtype=torch.long)

        return {
            'input_ids': self.token_ids,
            'attention_mask': torch.ones(seq_len, dtype=torch.long),
            'logprobs': self.logprobs,
            'assistant_mask': self.assistant_mask,
            'token_msg_idx': self.token_msg_idx,
            'env_scores': env_scores,
            'loss_weight': loss_weight,
            'sample_index': sample_index,
            'env_reward': self.reward,
            'total_steps': self.turn_count,
            'msg_infos': self.messages,
            'turn_counts': self.turn_count,
        }

    # ------------------------------------------------------------------
    # Optional: branch support (not applicable for passthrough)
    # ------------------------------------------------------------------

    @property
    def active_branches(self) -> List[str]:
        """No branches in passthrough mode."""
        return []

    def get_branch_status(self, branch_name: str) -> Optional[ScheduleStatus]:
        return None

    def is_branch_finished(self, branch_name: str) -> bool:
        return True

    def get_sub_trajectory(self, branch_name: str) -> Dict[str, Any]:
        return {}
