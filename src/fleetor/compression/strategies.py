"""Pluggable context compression strategies."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from fleetor.types import CompressionEvent


class CompressionStrategy(ABC):
    @abstractmethod
    def compress(
        self, history: list[dict], task_context: dict, agent_id: str, step_id: int
    ) -> tuple[str, CompressionEvent]:
        """Compress history into a summary. Returns (summary, event)."""
        ...


class SlidingWindowCompression(CompressionStrategy):
    """Keep recent N steps verbatim, summarize the rest."""

    def __init__(self, window_size: int = 15):
        self.window_size = window_size

    def compress(self, history, task_context, agent_id, step_id):
        old = history[: -self.window_size] if len(history) > self.window_size else []
        if not old:
            return "", CompressionEvent(
                step_id=step_id, agent_id=agent_id, trigger="threshold",
                context_tokens_before=0, summary_produced="", context_tokens_after=0,
            )

        lines = []
        for h in old:
            tool = h.get("action", {}).get("tool", "unknown")
            obs_preview = str(h.get("observation", ""))[:100]
            lines.append(f"Step {h.get('step', '?')}: {tool} -> {obs_preview}...")

        summary = "## Compressed history\n" + "\n".join(lines)
        return summary, CompressionEvent(
            step_id=step_id,
            agent_id=agent_id,
            trigger="threshold",
            context_tokens_before=0,
            summary_produced=summary,
            context_tokens_after=0,
            steps_compressed=len(old),
        )


class SelectiveCompression(CompressionStrategy):
    """Keep high-importance steps verbatim (errors, rewards), compress routine ones."""

    def __init__(self, window_size: int = 10, importance_keywords: list[str] | None = None):
        self.window_size = window_size
        self.importance_keywords = importance_keywords or ["error", "failed", "passed", "reward"]

    def _is_important(self, step: dict) -> bool:
        obs = str(step.get("observation", "")).lower()
        return any(kw in obs for kw in self.importance_keywords)

    def compress(self, history, task_context, agent_id, step_id):
        old = history[: -self.window_size] if len(history) > self.window_size else []
        if not old:
            return "", CompressionEvent(
                step_id=step_id, agent_id=agent_id, trigger="threshold",
                context_tokens_before=0, summary_produced="", context_tokens_after=0,
            )

        important = [h for h in old if self._is_important(h)]
        routine = [h for h in old if not self._is_important(h)]

        parts = []
        if important:
            parts.append("## Key events (kept verbatim)")
            for h in important:
                parts.append(f"Step {h.get('step')}: {h.get('action', {}).get('tool')} -> {str(h.get('observation', ''))[:300]}")

        if routine:
            parts.append(f"\n## Routine steps (summarized): {len(routine)} steps of file reading and exploration")

        summary = "\n".join(parts)
        return summary, CompressionEvent(
            step_id=step_id,
            agent_id=agent_id,
            trigger="threshold",
            context_tokens_before=0,
            summary_produced=summary,
            context_tokens_after=0,
            steps_compressed=len(old),
        )


# =============================================================================
# Claude-Code-style strategies
# -----------------------------------------------------------------------------
# Each class re-implements one of the context-management techniques Claude Code
# uses (src/services/compact/* in the claude-code source), in the same
# CompressionStrategy shape as the strategies above (compress() -> (summary,
# CompressionEvent)). They operate on the same ``history`` model: each step is
# {"step", "action": {"tool"}, "observation", "role"?}.
# =============================================================================

# Claude Code numeric constants (kept verbatim for parity).
DEFAULT_FILE_READ_MAX_TOKENS = 15_000       # FileReadTool default cap
DEFAULT_MAX_LINES = 2_000                   # FileReadTool default line cap
TIME_BASED_MC_KEEP_RECENT = 5               # tool results kept verbatim
TIME_BASED_MC_CLEARED_MESSAGE = "[Old tool result content cleared]"
_CHARS_PER_TOKEN = 4                        # rough char-based token estimate

# Tools whose results are large but disposable after the fact — only these get
# micro-compacted / truncated (mirror COMPACTABLE_TOOLS in microCompact.ts).
COMPACTABLE_TOOLS = frozenset({
    "read", "file_read", "bash", "execute_bash", "grep", "glob",
    "search", "web_search", "web_fetch", "file_editor", "edit", "write",
    "environment",
})


class MicroCompactionCompression(CompressionStrategy):
    """Clear old tool observations in place, keeping the most recent N verbatim.

    Mirrors Claude Code's time-based micro-compaction (microCompact.ts). Routine,
    disposable tool outputs (file reads, bash, search, …) are the bulk of the
    context, so once superseded their ``observation`` bodies are replaced with a
    placeholder. Non-compactable tools and the last ``keep_recent`` compactable
    steps are left untouched. Unlike the summarizing strategies, no step is
    dropped — only heavy observations are blanked.
    """

    def __init__(self, keep_recent: int = TIME_BASED_MC_KEEP_RECENT,
                 compactable_tools: frozenset | None = None):
        self.keep_recent = keep_recent
        self.compactable_tools = compactable_tools or COMPACTABLE_TOOLS

    def _is_compactable(self, step: dict) -> bool:
        if step.get("observation") == TIME_BASED_MC_CLEARED_MESSAGE:
            return False  # already cleared
        tool = str(step.get("action", {}).get("tool", "")).lower()
        return tool in self.compactable_tools if tool else False

    def compress(self, history, task_context, agent_id, step_id):
        compactable_idx = [i for i, s in enumerate(history) if self._is_compactable(s)]
        cleared = 0
        if len(compactable_idx) > self.keep_recent:
            clear_idx = (
                set(compactable_idx[: -self.keep_recent])
                if self.keep_recent > 0
                else set(compactable_idx)
            )
            for i in clear_idx:
                history[i] = {**history[i], "observation": TIME_BASED_MC_CLEARED_MESSAGE}
                cleared += 1

        summary = (
            f"## Micro-compaction\nCleared {cleared} old tool result(s), "
            f"kept last {self.keep_recent} verbatim."
            if cleared
            else ""
        )
        return summary, CompressionEvent(
            step_id=step_id,
            agent_id=agent_id,
            trigger="threshold",
            context_tokens_before=0,
            summary_produced=summary,
            context_tokens_after=0,
            steps_compressed=cleared,
        )


class TruncationCompression(CompressionStrategy):
    """Cap each step's observation by line count then token budget.

    Mirrors Claude Code's tool-output truncation (FileReadTool/limits.ts +
    BashTool/utils.ts): rather than summarizing, oversized observations are cut —
    by line count first, then by an estimated token budget — with a visible
    ``... [N lines truncated] ...`` marker appended. Only ``compactable_tools``
    steps are touched.
    """

    def __init__(self, max_tokens: int = DEFAULT_FILE_READ_MAX_TOKENS,
                 max_lines: int = DEFAULT_MAX_LINES,
                 compactable_tools: frozenset | None = None):
        self.max_tokens = max_tokens
        self.max_lines = max_lines
        self.compactable_tools = compactable_tools or COMPACTABLE_TOOLS

    def _truncate(self, text: str) -> tuple[str, bool]:
        if not text:
            return text, False
        truncated = False
        lines = text.split("\n")
        if len(lines) > self.max_lines:
            remaining = len(lines) - self.max_lines
            text = "\n".join(lines[: self.max_lines]) + f"\n\n... [{remaining} lines truncated] ..."
            truncated = True
        max_chars = self.max_tokens * _CHARS_PER_TOKEN
        if len(text) > max_chars:
            text = text[:max_chars] + "\n\n... [output truncated at token limit] ..."
            truncated = True
        return text, truncated

    def compress(self, history, task_context, agent_id, step_id):
        affected = 0
        for i, step in enumerate(history):
            tool = str(step.get("action", {}).get("tool", "")).lower()
            if tool and tool not in self.compactable_tools:
                continue
            new_obs, was_truncated = self._truncate(str(step.get("observation", "")))
            if was_truncated:
                history[i] = {**step, "observation": new_obs}
                affected += 1

        summary = f"## Truncation\nTruncated {affected} oversized observation(s)." if affected else ""
        return summary, CompressionEvent(
            step_id=step_id,
            agent_id=agent_id,
            trigger="threshold",
            context_tokens_before=0,
            summary_produced=summary,
            context_tokens_after=0,
            steps_compressed=affected,
        )


# Structured summary prompt (9 sections), mirroring BASE_COMPACT_PROMPT in
# compact/prompt.ts.
_COMPACT_PROMPT = """Your task is to create a detailed summary of the conversation so far, paying close attention to the user's explicit requests and your previous actions.

Before providing your final summary, wrap your analysis in <analysis> tags. Then provide a <summary> with these sections:

1. Primary Request and Intent: all of the user's explicit requests and intents.
2. Key Technical Concepts: technologies and frameworks discussed.
3. Files and Code Sections: files examined/modified/created, with code snippets and why each matters.
4. Errors and fixes: errors hit and how they were fixed, plus any user feedback.
5. Problem Solving: problems solved and ongoing troubleshooting.
6. All user messages: list ALL non-tool-result user messages (critical for intent).
7. Pending Tasks: tasks you were explicitly asked to work on.
8. Current Work: precisely what was being worked on immediately before this summary.
9. Optional Next Step: the next step, in line with the most recent explicit request (quote it verbatim to avoid drift).

Respond with TEXT ONLY: an <analysis> block followed by a <summary> block. Do not call any tools."""


class StructuredSummaryCompression(CompressionStrategy):
    """Render dropped steps into Claude Code's 9-section structured summary.

    Mirrors compact/prompt.ts. Like SlidingWindowCompression it keeps the recent
    ``window_size`` steps and summarizes the rest, but the summary follows the
    fixed 9-section schema (Primary Request, Files & Code, Errors & fixes, …).

    Two modes:
      - ``summarizer="heuristic"`` (default): build the structured text locally,
        no LLM call (suitable for sync compression).
      - ``summarizer="llm"``: return the summary *prompt* as the summary so the
        caller can run it as an LLM turn; ``format_summary()`` then strips the
        <analysis> scratchpad from the model's reply.
    """

    def __init__(self, window_size: int = 15, summarizer: str = "heuristic",
                 custom_instructions: str | None = None):
        self.window_size = window_size
        self.summarizer = summarizer
        self.custom_instructions = custom_instructions

    def build_prompt(self) -> str:
        """Return the structured summary instruction (for the LLM summarizer)."""
        prompt = _COMPACT_PROMPT
        if self.custom_instructions and self.custom_instructions.strip():
            prompt += f"\n\nAdditional Instructions:\n{self.custom_instructions}"
        return prompt

    @staticmethod
    def format_summary(raw: str) -> str:
        """Strip the <analysis> scratchpad and unwrap <summary> (formatCompactSummary)."""
        formatted = re.sub(r"<analysis>[\s\S]*?</analysis>", "", raw)
        match = re.search(r"<summary>([\s\S]*?)</summary>", formatted)
        if match:
            formatted = formatted.replace(match.group(0), f"Summary:\n{match.group(1).strip()}")
        return re.sub(r"\n\n+", "\n\n", formatted).strip()

    def _heuristic_summary(self, old: list[dict]) -> str:
        """Group dropped steps into the 9-section schema without an LLM."""
        user_msgs, files, errors, routine = [], [], [], []
        for h in old:
            tool = h.get("action", {}).get("tool", "unknown")
            obs = str(h.get("observation", ""))
            low = obs.lower()
            if h.get("role") == "user":
                user_msgs.append(obs[:200])
            elif tool in ("read", "file_read", "edit", "write", "file_editor"):
                files.append(f"{tool}: {obs[:150]}")
            elif any(k in low for k in ("error", "failed", "traceback", "exception")):
                errors.append(f"{tool}: {obs[:200]}")
            else:
                routine.append(tool)

        parts = ["Summary:", "1. Primary Request and Intent:"]
        parts += [f"   - {m}" for m in user_msgs] or ["   - (none captured)"]
        parts.append("3. Files and Code Sections:")
        parts += [f"   - {f}" for f in files] or ["   - (none)"]
        parts.append("4. Errors and fixes:")
        parts += [f"   - {e}" for e in errors] or ["   - (none)"]
        if routine:
            parts.append(f"5. Problem Solving:\n   - {len(routine)} routine step(s): {', '.join(sorted(set(routine)))}")
        return "\n".join(parts)

    def compress(self, history, task_context, agent_id, step_id):
        old = history[: -self.window_size] if len(history) > self.window_size else []
        if not old:
            return "", CompressionEvent(
                step_id=step_id, agent_id=agent_id, trigger="threshold",
                context_tokens_before=0, summary_produced="", context_tokens_after=0,
            )

        summary = self.build_prompt() if self.summarizer == "llm" else self._heuristic_summary(old)
        return summary, CompressionEvent(
            step_id=step_id,
            agent_id=agent_id,
            trigger="threshold",
            context_tokens_before=0,
            summary_produced=summary,
            context_tokens_after=0,
            steps_compressed=len(old),
        )