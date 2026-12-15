"""First-class Agent abstraction.

An ``Agent`` is the single per-agent primitive shared by every harness: the
branch main/orchestrator agent, each branch sub-agent, the single-agent harness's
sole agent, and (Phase 3) each parallel agent. It owns:

  - an ``AgentState`` (token- or message-level context, via the backend),
  - the per-turn I/O loop (build input → parse output → append response/observation),
  - an optional ``ContextManager`` (compression, default NoOp),
  - an optional ``MemoryView`` (scratchpad / blackboard / recall, default off),
  - trajectory segment collection (for compression-as-segmentation).

The harness keeps *only* orchestration concerns (spawn/destroy, tool routing
between agents, branch/return/finish semantics). All context accumulation,
limits, compression, memory injection and trajectory assembly live here.

With a ``NoOpContextManager`` and a disabled ``MemoryView`` (the defaults), an
Agent is behavior-identical to the previous inlined per-agent code.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from fleetor.compression.context_manager import ContextManager, NoOpContextManager
from fleetor.harness.common.backend.base import AgentState, LLMBackend, ParsedLLMOutput
from fleetor.harness.common.base import ScheduleStatus
from fleetor.memory.store import MemoryView

logger = logging.getLogger(__name__)


@dataclass
class AgentConfig:
    """Per-agent runtime configuration (subset shared across harnesses)."""

    max_tokens: int = 32768
    max_seq_len: int = 131072
    max_turn: Optional[int] = 64
    enable_thinking: bool = False


class Agent:
    """A single agent: AgentState + backend + context manager + memory.

    Lifecycle (driven by the owning harness):
        a = Agent(...); a.start(chat, tools_info)
        loop:
            inp = a.get_llm_input()
            parsed = a.ingest_llm_output(llm_output)   # appends response
            ... harness inspects parsed.tool_calls, routes to env ...
            a.add_observation(text, role, tool_call_id) # env result back
        a.finish()
        traj = a.get_trajectory()
    """

    def __init__(
        self,
        agent_id: str,
        backend: LLMBackend,
        config: AgentConfig,
        *,
        role: str = "main",
        tokenizer: Any = None,
        context_manager: Optional[ContextManager] = None,
        memory_view: Optional[MemoryView] = None,
    ):
        self.agent_id = agent_id
        self.role = role
        self.backend = backend
        self.config = config
        self.tokenizer = tokenizer
        self.context_manager = context_manager or NoOpContextManager()
        self.memory_view = memory_view  # None = memory disabled

        self.state: AgentState = backend.init_state()
        self.completed = False
        self.turn_count = 0          # turns within the current segment
        self._global_turn = 0        # turns across all segments (for max_turn budget)
        self.reward: List[float] = []
        self.last_response: Optional[str] = None
        self.schedule_status = ScheduleStatus.WAITING

        # Saved for rebuilding a fresh segment prompt on compression.
        self._system_prompt: str = ""
        self._tools_info: List[Dict] = []

        # LLM-summary state machine (transparent to the orchestrator): when set,
        # the next get_llm_input returns a summarization prompt and the next
        # ingest treats the model output as the summary instead of a normal turn.
        self._pending_summary: bool = False

        # Finished trajectory segments produced by context compression.
        # Empty in the NoOp case → get_segments() returns just the live segment.
        self._sealed_segments: List[Dict[str, Any]] = []

        # Before/after audit of each context compression: the exact messages that
        # would be sent to the LLM right *before* a compression vs. right *after*.
        # Empty unless a context manager records into it (NoOp never does), so a
        # run with compression off carries zero overhead and identical output.
        self.compression_records: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def start_from_chat(self, chat: List[Dict], tools_info: Optional[List[Dict]]) -> None:
        """Initialize prompt_state from a system+user chat (text path)."""
        # Remember the system prompt + tools so a compressed segment can be
        # rebuilt as system + summary + recent window.
        for m in chat:
            if m.get("role") == "system":
                self._system_prompt = m.get("content", "")
                break
        self._tools_info = list(tools_info or [])
        self.state.prompt_state = self.backend.encode_initial_prompt(
            chat, tools_info or [], tokenizer=self.tokenizer,
            enable_thinking=self.config.enable_thinking,
        )

    def start_from_tokens(self, input_ids) -> None:
        """Initialize prompt_state from pre-tokenized input (ARES training path)."""
        self.state.prompt_state = input_ids.squeeze(0)

    # ------------------------------------------------------------------
    # LLM input (with memory injection + compression hooks)
    # ------------------------------------------------------------------
    def get_llm_input(self) -> Dict[str, Any]:
        self.schedule_status = ScheduleStatus.GENERATING
        # 1) memory injection (no-op if memory disabled / nothing to inject)
        if self.memory_view is not None:
            rendered = self.memory_view.render()
            if rendered:
                self._inject_memory(rendered)
        # 2) compression (no-op with NoOpContextManager). Heuristic mode seals +
        #    resets the segment synchronously here; llm mode appends a summary
        #    request to the context and sets _pending_summary so the model's next
        #    output is captured as the summary (see ingest_llm_output). We skip
        #    re-triggering while a summary turn is already pending.
        if not self._pending_summary:
            self.context_manager.maybe_compress(self)
        # 3) build backend input.
        return self.backend.get_llm_input(
            state=self.state,
            max_tokens=self.config.max_tokens,
            max_seq_len=self.config.max_seq_len,
            agent_name=self.agent_id,
        )

    def _inject_memory(self, rendered: str) -> None:
        """Inject rendered memory as a user-role observation before the next turn.

        Uses the same append path as an environment observation (mask=0 for the
        tensor backend), so injected memory is context the model conditions on
        but is not trained to produce. Idempotent within a turn: we only inject
        when the rendered memory changed since the last injection.
        """
        if not rendered or rendered == getattr(self, "_last_injected_memory", None):
            return
        self._last_injected_memory = rendered
        self.add_observation(
            f"[MEMORY]\n{rendered}", role="user", name=None, tool_call_id=None,
        )

    # ------------------------------------------------------------------
    # Segmentation (used by the context manager to compress)
    # ------------------------------------------------------------------
    def snapshot_llm_messages(self) -> List[Dict[str, Any]]:
        """Return a deep copy of the exact messages the backend would send now.

        This is the LLM-visible conversation (initial prompt + accumulated
        response/observations) for the *current* segment — i.e. what
        ``backend.get_llm_input`` would build. Used to audit context compression
        (before vs. after). Returns ``[]`` for backends without a message view.
        """
        try:
            built = self.backend.get_llm_input(
                state=self.state,
                max_tokens=self.config.max_tokens,
                max_seq_len=self.config.max_seq_len,
                agent_name=self.agent_id,
            )
            return copy.deepcopy(built.get("messages", []))
        except Exception:  # auditing must never break a run
            return []

    def record_compression(
        self,
        strategy: str,
        before: List[Dict[str, Any]],
        after: List[Dict[str, Any]],
    ) -> None:
        """Append one before/after compression record (skips no-op changes)."""
        if before == after:
            return
        self.compression_records.append({
            "agent_id": self.agent_id,
            "global_turn": self._global_turn,
            "strategy": strategy,
            "messages_before": before,
            "messages_after": after,
            "num_before": len(before),
            "num_after": len(after),
        })

    def seal_current_segment(self) -> None:
        """Freeze the current AgentState as a finished trajectory segment."""
        self._sealed_segments.append(
            self.backend.get_trajectory(
                self.state, self.config.max_tokens, self.config.max_seq_len
            )
        )

    def reset_segment(self, summary: str, recent_window: List[Dict]) -> None:
        """Start a fresh segment seeded with system + summary + recent window.

        ``summary`` is the compressed handover text for the dropped history;
        ``recent_window`` is the list of recent message dicts kept verbatim.
        The new prompt is encoded exactly like an initial prompt so the tensor
        backend's segment-start tokens match training expectations.
        """
        user_parts = [
            "=== Compressed context (handover summary of earlier turns) ===",
            summary,
        ]
        if recent_window:
            user_parts.append("=== Recent turns (verbatim) ===")
            for m in recent_window:
                role = m.get("role", "?")
                content = str(m.get("content", ""))
                user_parts.append(f"[{role}] {content}")
        chat = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]
        new_state = self.backend.init_state()
        new_state.prompt_state = self.backend.encode_initial_prompt(
            chat, self._tools_info, tokenizer=self.tokenizer,
            enable_thinking=self.config.enable_thinking,
        )
        # Carry forward cumulative reward; reset per-segment turn counter.
        new_state.reward = list(self.state.reward)
        self.state = new_state
        self.turn_count = 0
        self._last_injected_memory = None

    # ------------------------------------------------------------------
    # LLM output
    # ------------------------------------------------------------------
    def parse(self, llm_output: Dict[str, Any]) -> ParsedLLMOutput:
        return self.backend.parse_llm_output(llm_output, self.state)

    def ingest_llm_output(self, llm_output: Dict[str, Any]) -> ParsedLLMOutput:
        """Parse + append the assistant response, advance turn counters.

        If a summary turn is pending (llm-summary mode), the model output IS the
        summary: it is appended to the live state (so it remains a trainable
        assistant turn) and then the segment is sealed and reset around it.
        ``parsed.tool_calls`` is cleared so the harness does not route it as a
        normal tool call.
        """
        parsed = self.backend.parse_llm_output(llm_output, self.state)
        self.backend.append_response(self.state, parsed)
        self.state.messages.append({
            "round": self.turn_count,
            "role": "assistant",
            "content": parsed.text,
        })
        self.turn_count += 1
        self._global_turn += 1
        self.state.turn_count = self.turn_count
        self.state.new_msg_idx += 1
        self.last_response = parsed.text
        # capture per-agent memory updates (no-op if memory disabled)
        if self.memory_view is not None and getattr(parsed, "memory_update", None):
            self.memory_view.note(parsed.memory_update)

        if self._pending_summary:
            # The model just produced the handover summary. Seal the current
            # segment (which includes this summary turn) and start fresh with
            # system + summary. Suppress tool routing for this turn.
            self._pending_summary = False
            self.context_manager.finalize_summary(self, parsed.text)
            parsed.tool_calls = []
        return parsed

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------
    def add_observation(
        self,
        observation: str,
        role: str = "tool",
        name: Optional[str] = None,
        tool_call_id: Optional[str] = None,
    ) -> None:
        self.backend.append_observation(
            state=self.state,
            observation=observation,
            role=role,
            name=name if name is not None else ("environment" if role == "tool" else None),
            tool_call_id=tool_call_id,
        )
        self.state.messages.append({
            "round": self.turn_count,
            "role": role,
            "content": observation,
        })
        self.state.new_msg_idx += 1
        self.schedule_status = ScheduleStatus.WAITING

    def record_reward(self, reward: float) -> None:
        self.reward.append(reward)
        self.state.reward.append(reward)

    # ------------------------------------------------------------------
    # Limits
    # ------------------------------------------------------------------
    def exceeded_max_token(self) -> bool:
        return self.backend.is_exceeded_max_token(
            self.state, self.config.max_tokens, self.config.max_seq_len
        )

    def reached_max_turn(self) -> bool:
        # Global budget across segments, so compression cannot extend the episode
        # indefinitely. Without compression _global_turn == turn_count.
        return self.config.max_turn is not None and self._global_turn >= self.config.max_turn

    # ------------------------------------------------------------------
    # Completion
    # ------------------------------------------------------------------
    def finish(self) -> None:
        self.completed = True
        self.state.completed = True
        self.schedule_status = ScheduleStatus.FINISHED

    # ------------------------------------------------------------------
    # Trajectory
    # ------------------------------------------------------------------
    def get_trajectory(self) -> Dict[str, Any]:
        """Backend trajectory for the live segment.

        In Phase 2, sealed segments from compression are returned via
        ``get_segments()``; harnesses that support segmentation iterate those.
        """
        return self.backend.get_trajectory(
            self.state, self.config.max_tokens, self.config.max_seq_len
        )

    def get_segments(self) -> List[Dict[str, Any]]:
        """All trajectory segments (sealed compressions + live). Phase 1: just live."""
        return list(self._sealed_segments) + [self.get_trajectory()]
