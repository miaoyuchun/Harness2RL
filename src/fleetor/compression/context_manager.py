"""Per-agent context management (compression / summarization).

A ``ContextManager`` decides, before each LLM call, whether an agent's context
has grown too large and — if so — compresses it. Compression is implemented as
**segmentation**, not in-place token surgery: the current ``AgentState`` is
sealed as a finished trajectory segment (one training sample), the dropped
history is summarized, and a fresh segment is started from
``system + summary + recent window``. This keeps each segment internally
self-consistent (assistant_mask / logprobs / token_msg_idx all aligned with the
tokens actually generated under that segment's prompt), so it is correct for
both ChatAPI eval (message-level) and vLLM-tensor training (token-level).

The default ``NoOpContextManager`` never compresses, so a harness that installs
it sees zero behavior change.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fleetor.agent.agent import Agent

logger = logging.getLogger(__name__)


@dataclass
class ContextConfig:
    """Configuration for context management (NoOp by default)."""

    strategy: str = "none"          # "none" | "summary" | "sliding_window" |
                                    # "selective" | "structured_summary" |
                                    # "micro_compaction" | "truncation"
    trigger: str = "turns"          # "turns" | "tokens"
    threshold: int = 0              # turns or tokens before compressing (0 = never)
    window_size: int = 8            # recent turns kept verbatim after a compression
    summarizer: str = "heuristic"   # "heuristic" (sync, no LLM) | "llm" (summary turn)
    summary_model: str = ""         # reserved (LLM summarizer uses the agent's backend)
    segment_reward: str = "split"   # "split" | "last" | "broadcast" (reward across segments)


class ContextManager(ABC):
    """Decides whether/how to compress an agent's context before an LLM call."""

    @abstractmethod
    def should_compress(self, agent: "Agent") -> bool:
        ...

    @abstractmethod
    def compress(self, agent: "Agent") -> None:
        """Compress in place by sealing the current segment and starting a new one."""
        ...

    def _strategy_name(self) -> str:
        cfg = getattr(self, "config", None)
        return getattr(cfg, "strategy", None) or type(self).__name__

    def maybe_compress(self, agent: "Agent") -> None:
        """Compress if needed. Called by Agent.get_llm_input() before building input.

        Captures the LLM-visible messages before and after compression so the
        change is auditable. For the LLM summarizer the real change happens later
        in ``finalize_summary``; we stash the "before" snapshot on the agent so
        that turn can complete the record.
        """
        if not self.should_compress(agent):
            return
        before = agent.snapshot_llm_messages()
        self.compress(agent)
        if getattr(agent, "_pending_summary", False):
            # Deferred (llm summarizer): record once the summary turn finalizes.
            agent._compression_before = before
            return
        after = agent.snapshot_llm_messages()
        agent.record_compression(self._strategy_name(), before, after)

    def finalize_summary(self, agent: "Agent", summary_text: str) -> None:
        """Complete an LLM-summary turn: seal the segment and reset around the summary.

        Only relevant for the LLM summarizer; the default is a no-op so the base
        / NoOp managers ignore it.
        """
        return None


class NoOpContextManager(ContextManager):
    """Default: never compress. Guarantees identical behavior to pre-feature code."""

    def should_compress(self, agent: "Agent") -> bool:
        return False

    def compress(self, agent: "Agent") -> None:  # pragma: no cover - never called
        return None


def build_context_manager(config: ContextConfig | None) -> ContextManager:
    """Factory: return the configured context manager (NoOp unless enabled)."""
    if config is None or config.strategy == "none" or config.threshold <= 0:
        return NoOpContextManager()
    if config.strategy == "summary":
        # Phase 2: real segmentation-based summarizer.
        from fleetor.compression.summary_manager import SummaryContextManager
        return SummaryContextManager(config)
    # strategies.py CompressionStrategy classes, driven via an adapter.
    from fleetor.compression.strategy_manager import _IN_PLACE, _SEGMENTING
    if config.strategy in _SEGMENTING or config.strategy in _IN_PLACE:
        from fleetor.compression.strategy_manager import StrategyContextManager
        return StrategyContextManager(config)
    logger.warning(f"[context] unknown strategy {config.strategy!r}; using NoOp")
    return NoOpContextManager()
