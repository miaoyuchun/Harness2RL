"""SummaryContextManager — compression-as-segmentation.

When an agent's context exceeds a threshold, the current ``AgentState`` is sealed
as a finished trajectory segment, the dropped history is summarized, and a fresh
segment is started from ``system + summary + recent window``. Each sealed segment
is internally self-consistent (its assistant tokens were generated under its own
prompt), so this is correct for both ChatAPI eval and vLLM-tensor training without
any in-place token edits.

Two summarizers:
  - "heuristic" (default): synchronous, no LLM call. Structurally compresses the
    dropped messages (tool name + truncated observation + error/reward highlights).
  - "llm": asks the model to produce a handover summary as its next turn (via a
    small state machine on the Agent that is transparent to the orchestrator).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List

from fleetor.compression.context_manager import ContextConfig, ContextManager

if TYPE_CHECKING:
    from fleetor.agent.agent import Agent

logger = logging.getLogger(__name__)

# Generic handover summary request appended to the context before an LLM-summary
# turn. (Branch search/code prompts in branch_prompts.py are more specific; this
# manager stays workflow-agnostic.)
_LLM_SUMMARY_REQUEST = (
    "[SYSTEM: Your operational context is full. Produce a concise HANDOVER SUMMARY "
    "that will be your SOLE memory of everything above for continuing this task. "
    "Include: the objective, key findings/decisions so far, what has been tried "
    "(and failed), current file/state, and the exact next action you intend to "
    "take. Respond with the summary text only — do not call any tool.]"
)


def _heuristic_summary(dropped: List[Dict]) -> str:
    """Structurally compress dropped messages into a short text summary."""
    if not dropped:
        return "(no earlier context)"
    important_kw = ("error", "failed", "traceback", "passed", "reward", "exception")
    lines: List[str] = []
    for m in dropped:
        role = m.get("role", "?")
        content = str(m.get("content", "")).strip().replace("\n", " ")
        if not content:
            continue
        low = content.lower()
        # Keep more of high-signal messages; heavily truncate routine ones.
        limit = 300 if any(k in low for k in important_kw) else 120
        snippet = content[:limit] + ("…" if len(content) > limit else "")
        lines.append(f"- [{role}] {snippet}")
    return "Earlier turns (compressed):\n" + "\n".join(lines)


class SummaryContextManager(ContextManager):
    """Compress an agent's context by sealing a segment + summarizing the rest."""

    def __init__(self, config: ContextConfig):
        self.config = config

    # ---- trigger ---------------------------------------------------------
    def should_compress(self, agent: "Agent") -> bool:
        if self.config.threshold <= 0:
            return False
        if self.config.trigger == "tokens":
            # Use the backend's real token check when available; chat_api returns
            # False (no token counts) → never triggers on tokens (safe).
            return agent.backend.is_exceeded_max_token(
                agent.state, self.config.threshold, self.config.threshold
            )
        # default: turns within the current segment
        return agent.turn_count >= self.config.threshold

    # ---- compress --------------------------------------------------------
    def compress(self, agent: "Agent") -> None:
        if self.config.summarizer == "llm":
            self._begin_llm_summary(agent)
        else:
            self._heuristic_compress(agent)

    def _split_window(self, agent: "Agent"):
        """Return (dropped, recent_window) from the live segment's message log."""
        msgs = list(agent.state.messages)
        w = max(0, self.config.window_size)
        if w == 0:
            return msgs, []
        return msgs[:-w], msgs[-w:]

    def _heuristic_compress(self, agent: "Agent") -> None:
        dropped, window = self._split_window(agent)
        summary = _heuristic_summary(dropped)
        agent.seal_current_segment()
        agent.reset_segment(summary, window)
        self._record_event(agent, len(dropped), summary)
        logger.info(
            f"[ctx] heuristic compress | agent={agent.agent_id} | "
            f"dropped={len(dropped)} | kept_window={len(window)} | "
            f"segments={len(agent._sealed_segments)}"
        )

    def _begin_llm_summary(self, agent: "Agent") -> None:
        # Append a summary request and flag the agent; the model's next output is
        # captured as the summary in Agent.ingest_llm_output → finalize_summary.
        agent.add_observation(_LLM_SUMMARY_REQUEST, role="user", name=None, tool_call_id=None)
        agent._pending_summary = True
        logger.info(f"[ctx] llm summary requested | agent={agent.agent_id}")

    def finalize_summary(self, agent: "Agent", summary_text: str) -> None:
        # The summary turn (request + model summary) is part of the sealed segment;
        # the new segment starts from system + that summary.
        _, window = self._split_window(agent)
        agent.seal_current_segment()
        agent.reset_segment(summary_text, window)
        self._record_event(agent, -1, summary_text)
        # Complete the deferred before/after audit started in maybe_compress.
        before = getattr(agent, "_compression_before", None)
        if before is not None:
            agent.record_compression("summary", before, agent.snapshot_llm_messages())
            agent._compression_before = None
        logger.info(
            f"[ctx] llm compress finalized | agent={agent.agent_id} | "
            f"summary_len={len(summary_text)} | segments={len(agent._sealed_segments)}"
        )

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
