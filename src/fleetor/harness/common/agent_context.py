"""Per-agent context management with pluggable compression.

AgentContext owns the message history for a single agent and handles:
- Token tracking with budget enforcement
- Auto-compression when threshold is exceeded
- Summary injection (for task context from parent)
- Message truncation for oversized tool results
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from fleetor.compression.strategies import CompressionStrategy, SlidingWindowCompression
from fleetor.types import CompressionEvent

logger = logging.getLogger(__name__)


class AgentContext:
    """Manages message history and context budget for a single agent.

    Replaces the inline _trim_context / _truncate logic in LLMAgent with
    a proper class that integrates CompressionStrategy.
    """

    def __init__(
        self,
        agent_id: str,
        context_budget: int = 150_000,
        compression_strategy: Optional[CompressionStrategy] = None,
        compression_threshold: float = 0.75,
        max_message_chars: int = 30_000,
        window_size: int = 15,
    ):
        self.agent_id = agent_id
        self.context_budget = context_budget
        self.compression_threshold = compression_threshold
        self.max_message_chars = max_message_chars

        self._strategy = compression_strategy or SlidingWindowCompression(window_size=window_size)
        self._messages: List[Dict[str, Any]] = []
        self._token_count: int = 0
        self._compression_events: List[CompressionEvent] = []
        self._step_history: List[Dict] = []  # For compression strategy input

    # ========================================================================
    # Public API
    # ========================================================================

    @property
    def messages(self) -> List[Dict[str, Any]]:
        """Current message history."""
        return self._messages

    @property
    def token_count(self) -> int:
        return self._token_count

    @property
    def usage_ratio(self) -> float:
        """How full is the context (0.0 → 1.0)."""
        if self.context_budget <= 0:
            return 0.0
        return self._token_count / self.context_budget

    @property
    def compression_events(self) -> List[CompressionEvent]:
        return list(self._compression_events)

    def add_user_message(self, content: str):
        """Add a user message (observation) to context."""
        content = self._truncate_if_needed(content)
        self._messages.append({"role": "user", "content": content})
        self._token_count += self._estimate_tokens(content)
        self._maybe_compress()

    def add_assistant_message(self, message: Dict[str, Any]):
        """Add an assistant message (LLM response) to context."""
        self._messages.append(message)
        self._token_count += self._estimate_message_tokens(message)

    def add_tool_result(self, tool_call_id: str, result: str):
        """Add a tool result message."""
        result = self._truncate_if_needed(result)
        self._messages.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": result,
        })
        self._token_count += self._estimate_tokens(result)
        self._maybe_compress()

    def inject_summary(self, summary: str):
        """Inject a summary message (e.g., task context from parent).

        Placed at the beginning of the message history as context.
        """
        msg = {"role": "user", "content": f"## Context\n{summary}"}
        self._messages.insert(0, msg)
        self._token_count += self._estimate_tokens(summary)

    def record_step(self, step_id: int, action: Dict, observation: str):
        """Record a step for compression strategy use."""
        self._step_history.append({
            "step": step_id,
            "action": action,
            "observation": observation,
            "timestamp": time.time(),
        })

    def compress(self, step_id: int, trigger: str = "threshold") -> Optional[CompressionEvent]:
        """Run compression strategy on the step history.

        Returns CompressionEvent if compression happened, None otherwise.
        """
        if not self._step_history:
            return None

        tokens_before = self._token_count

        summary, event = self._strategy.compress(
            history=self._step_history,
            task_context={},
            agent_id=self.agent_id,
            step_id=step_id,
        )

        if not summary:
            return None

        # Apply compression: trim old messages and inject summary
        self._apply_sliding_window(summary)

        event.context_tokens_before = tokens_before
        event.context_tokens_after = self._token_count
        if tokens_before > 0:
            event.compression_ratio = tokens_before / max(self._token_count, 1)

        self._compression_events.append(event)
        logger.info(
            f"Agent {self.agent_id}: compressed {tokens_before} -> {self._token_count} tokens "
            f"(ratio {event.compression_ratio:.1f}x)"
        )
        return event

    def clear(self):
        """Clear all history."""
        self._messages = []
        self._token_count = 0
        self._step_history = []

    def get_summary(self) -> str:
        """Get a brief summary of context state."""
        return (
            f"Agent {self.agent_id}: {len(self._messages)} messages, "
            f"{self._token_count} tokens ({self.usage_ratio:.1%} of budget), "
            f"{len(self._compression_events)} compressions"
        )

    # ========================================================================
    # Private methods
    # ========================================================================

    def _maybe_compress(self):
        """Auto-compress if context exceeds threshold."""
        if self.usage_ratio > self.compression_threshold:
            # Use step count as step_id estimate
            step_id = len(self._step_history)
            self.compress(step_id, trigger="threshold")

    def _apply_sliding_window(self, summary: str):
        """Keep first 2 messages + summary + recent messages within budget."""
        target_tokens = int(self.context_budget * self.compression_threshold * 0.8)

        if len(self._messages) <= 4:
            # Too few messages, just truncate long ones
            self._truncate_long_messages()
            return

        # Keep first 2 messages (initial task)
        head = self._messages[:2]
        head_tokens = sum(self._estimate_message_tokens(m) for m in head)

        # Summary message
        summary_msg = {"role": "user", "content": f"## Compressed History\n{summary}"}
        summary_tokens = self._estimate_tokens(summary)

        # Fit recent messages
        available = target_tokens - head_tokens - summary_tokens
        tail = []
        tail_tokens = 0
        for msg in reversed(self._messages[2:]):
            msg_tokens = self._estimate_message_tokens(msg)
            if tail_tokens + msg_tokens > available:
                break
            tail.insert(0, msg)
            tail_tokens += msg_tokens

        self._messages = head + [summary_msg] + tail
        self._token_count = head_tokens + summary_tokens + tail_tokens

    def _truncate_long_messages(self):
        """Truncate individual messages exceeding max_message_chars."""
        for msg in self._messages:
            content = msg.get("content", "")
            if isinstance(content, str) and len(content) > self.max_message_chars:
                half = self.max_message_chars // 2
                msg["content"] = (
                    content[:half]
                    + "\n\n... [truncated] ...\n\n"
                    + content[-half:]
                )

    def _truncate_if_needed(self, text: str) -> str:
        """Truncate text if it exceeds max_message_chars."""
        if len(text) > self.max_message_chars:
            half = self.max_message_chars // 2
            return text[:half] + "\n\n... [truncated] ...\n\n" + text[-half:]
        return text

    def _estimate_tokens(self, text: str) -> int:
        """Rough estimate: ~4 chars per token."""
        if not text:
            return 0
        return len(text) // 4

    def _estimate_message_tokens(self, msg: Dict) -> int:
        """Estimate tokens for a message dict."""
        content = msg.get("content", "")
        if isinstance(content, str):
            tokens = self._estimate_tokens(content)
        elif isinstance(content, list):
            tokens = sum(
                self._estimate_tokens(str(item.get("text", "")))
                for item in content
                if isinstance(item, dict)
            )
        else:
            tokens = self._estimate_tokens(str(content))

        # Account for tool_calls
        tool_calls = msg.get("tool_calls", [])
        for tc in tool_calls:
            args = tc.get("function", {}).get("arguments", "")
            tokens += self._estimate_tokens(str(args))

        return tokens + 4  # overhead per message
