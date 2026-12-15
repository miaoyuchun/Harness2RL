"""StrategyContextManager — bridge ``CompressionStrategy`` → ``ContextManager``.

The codebase has two compression interfaces:

  - ``CompressionStrategy`` (strategies.py): ``compress(history, ...) -> (summary,
    event)`` over a list of ``{"action": {"tool"}, "observation", "role"}`` steps.
    Sliding-window, selective, structured-summary, micro-compaction, truncation.
  - ``ContextManager`` (context_manager.py): the *active* per-agent path, invoked
    by ``Agent.get_llm_input`` before every LLM call, operating on ``agent.state``.

This adapter lets the strategy classes drive the active path so that a
``--context-strategy`` selection in eval actually takes effect on a running Agent.

Two families of strategy, handled differently:

  - **segmenting** (sliding_window / selective / structured_summary): produce a
    handover *summary* of the dropped history and keep a recent window. We reuse
    the proven segmentation machinery (``seal_current_segment`` + ``reset_segment``),
    identical to ``SummaryContextManager`` — each sealed segment stays internally
    self-consistent for both ChatAPI eval and tensor training.
  - **in-place** (micro_compaction / truncation): do not drop turns; they shrink
    oversized tool observations. We apply the mutation directly to the live
    conversation (``response_state.messages``) — no segment is sealed.

``Agent.state.messages`` (the message-level log) and the backend's
``response_state.messages`` (the actual conversation sent to the LLM) are appended
in lockstep and both exclude the initial system+user prompt, so index *i* in one
maps to index *i* in the other. The in-place path relies on that alignment.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Tuple

from fleetor.compression.context_manager import ContextConfig, ContextManager
from fleetor.compression.strategies import (
    CompressionStrategy,
    MicroCompactionCompression,
    SelectiveCompression,
    SlidingWindowCompression,
    StructuredSummaryCompression,
    TruncationCompression,
)

if TYPE_CHECKING:
    from fleetor.agent.agent import Agent

logger = logging.getLogger(__name__)

# Strategies that compress by dropping+summarizing old turns (need segmentation).
_SEGMENTING = {"sliding_window", "selective", "structured_summary"}
# Strategies that shrink observations in place (mutate the live conversation).
_IN_PLACE = {"micro_compaction", "truncation"}


def build_strategy(config: ContextConfig) -> Tuple[CompressionStrategy, str]:
    """Instantiate the CompressionStrategy named by ``config.strategy``.

    Returns ``(strategy, mode)`` where mode is "segment" or "inplace".
    """
    name = config.strategy
    window = config.window_size
    if name == "sliding_window":
        return SlidingWindowCompression(window_size=window), "segment"
    if name == "selective":
        return SelectiveCompression(window_size=window), "segment"
    if name == "structured_summary":
        # Force the synchronous heuristic renderer: the active LLM-summary path is
        # a separate state machine (SummaryContextManager), so "llm" here would
        # wrongly embed the prompt as the summary.
        return StructuredSummaryCompression(window_size=window, summarizer="heuristic"), "segment"
    if name == "micro_compaction":
        return MicroCompactionCompression(keep_recent=max(0, window)), "inplace"
    if name == "truncation":
        return TruncationCompression(), "inplace"
    raise ValueError(f"unknown compression strategy: {name!r}")


class StrategyContextManager(ContextManager):
    """Drive a ``CompressionStrategy`` from the active per-agent compression hook."""

    def __init__(self, config: ContextConfig):
        self.config = config
        self.strategy, self.mode = build_strategy(config)

    # ---- trigger ---------------------------------------------------------
    def should_compress(self, agent: "Agent") -> bool:
        if self.config.threshold <= 0:
            return False
        if self.config.trigger == "tokens":
            return agent.backend.is_exceeded_max_token(
                agent.state, self.config.threshold, self.config.threshold
            )
        return agent.turn_count >= self.config.threshold

    # ---- compress --------------------------------------------------------
    def compress(self, agent: "Agent") -> None:
        if self.mode == "segment":
            self._segment_compress(agent)
        else:
            self._inplace_compress(agent)

    # ---- segmenting strategies ------------------------------------------
    def _segment_compress(self, agent: "Agent") -> None:
        msgs = list(agent.state.messages)
        history = self._to_history(msgs)
        summary, _ = self.strategy.compress(
            history, {}, agent.agent_id, agent._global_turn
        )
        if not summary:
            return  # not enough history to compress yet
        w = max(0, self.config.window_size)
        window = msgs[-w:] if w else []
        dropped = max(0, len(msgs) - len(window))
        agent.seal_current_segment()
        agent.reset_segment(summary, window)
        self._record_event(agent, dropped, summary)
        logger.info(
            f"[ctx] strategy={self.config.strategy} segment compress | "
            f"agent={agent.agent_id} | dropped={dropped} | kept_window={len(window)} | "
            f"segments={len(agent._sealed_segments)}"
        )

    # ---- in-place strategies --------------------------------------------
    def _inplace_compress(self, agent: "Agent") -> None:
        rs = agent.state.response_state
        live = getattr(rs, "messages", None)
        if not live:
            return
        history = self._to_history(live)
        # Strategies mutate ``history`` entries' "observation" in place.
        summary, event = self.strategy.compress(
            history, {}, agent.agent_id, agent._global_turn
        )
        changed = 0
        for i, step in enumerate(history):
            new_obs = step.get("observation", "")
            if i < len(live) and live[i].get("content") != new_obs:
                live[i]["content"] = new_obs
                # keep the parallel message-level log in sync when present
                if i < len(agent.state.messages):
                    agent.state.messages[i]["content"] = new_obs
                changed += 1
        if changed:
            self._record_event(agent, getattr(event, "steps_compressed", changed), summary)
            logger.info(
                f"[ctx] strategy={self.config.strategy} in-place compress | "
                f"agent={agent.agent_id} | observations_modified={changed}"
            )

    # ---- helpers ---------------------------------------------------------
    @staticmethod
    def _to_history(messages: List[Dict]) -> List[Dict]:
        """Map backend messages → the strategies' step model.

        Each step: ``{"step", "role", "action": {"tool"}, "observation"}``.
        The tool name for a tool message comes from its ``name`` field (set by
        ``append_observation``); assistant/user turns carry an empty tool.
        """
        history: List[Dict] = []
        for i, m in enumerate(messages):
            role = m.get("role", "?")
            history.append({
                "step": i,
                "role": role,
                "action": {"tool": m.get("name", "") if role == "tool" else ""},
                "observation": str(m.get("content", "")),
            })
        return history

    # ---- bookkeeping -----------------------------------------------------
    def _record_event(self, agent: "Agent", steps_compressed: int, summary: str) -> None:
        try:
            from fleetor.types import CompressionEvent
            agent.compression_events = getattr(agent, "compression_events", [])
            agent.compression_events.append(CompressionEvent(
                step_id=agent._global_turn,
                agent_id=agent.agent_id,
                trigger="threshold",
                context_tokens_before=0,
                summary_produced=summary,
                context_tokens_after=0,
                steps_compressed=max(0, steps_compressed),
            ))
        except Exception as e:  # bookkeeping must never break a run
            logger.warning(f"[ctx] failed to record CompressionEvent: {e}")
