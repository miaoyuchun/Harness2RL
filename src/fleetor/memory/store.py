"""Per-agent / cross-agent / cross-episode memory for fleetor agents.

Three scopes, all optional (disabled by default so behavior is unchanged):
  - per-agent scratchpad : an agent's private notes, carried across its turns and
    rendered back into its own prompt.
  - cross-agent blackboard: structured findings shared between the orchestrator
    and sub-agents within one episode.
  - cross-episode persistence: notes flushed to a PersistenceBackend at episode
    end and recalled on the next reset (see ``backends.py``).

The harness owns one ``MemoryStore`` per episode and hands each Agent a
``MemoryView`` (a thin per-agent handle into the store).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class MemoryConfig:
    """Configuration for the memory subsystem (all off by default)."""

    scratchpad: bool = False        # per-agent private notes
    blackboard: bool = False        # cross-agent shared findings
    persist: bool = False           # cross-episode persistence
    persist_path: str = ""          # path for the persistence backend
    recall_topk: int = 5            # how many past items to recall on reset
    # How to render memory into a prompt: "system_suffix" appends to the system
    # message; "user_prefix" prepends to the next user/tool observation.
    inject_mode: str = "system_suffix"


@dataclass
class _SharedItem:
    key: str
    value: Any
    author: str


class MemoryStore:
    """Episode-scoped memory shared across all agents in one harness run.

    Holds per-agent scratchpads + a cross-agent blackboard, and (optionally) a
    persistence backend for cross-episode recall. With ``MemoryConfig`` defaults
    (everything False) every method is a cheap no-op / empty, so a harness that
    constructs a store but never enables anything sees no behavior change.
    """

    def __init__(self, config: Optional[MemoryConfig] = None, persist_backend: Any = None):
        self.config = config or MemoryConfig()
        self._scratchpads: Dict[str, List[str]] = {}
        self._blackboard: List[_SharedItem] = []
        self._persist = persist_backend  # PersistenceBackend | None (wired in Phase 3)
        self._recalled: List[Dict[str, Any]] = []

    # ---- lifecycle -------------------------------------------------------
    def recall(self, task_key: str) -> List[Dict[str, Any]]:
        """Load relevant past memories for a new episode (cross-episode)."""
        if not (self.config.persist and self._persist):
            return []
        try:
            self._recalled = self._persist.recall(task_key, topk=self.config.recall_topk)
        except Exception as e:  # persistence must never break a run
            logger.warning(f"[MemoryStore] recall failed: {e}")
            self._recalled = []
        return self._recalled

    def flush(self, task_key: str) -> None:
        """Persist this episode's memory at the end (cross-episode)."""
        if not (self.config.persist and self._persist):
            return
        try:
            self._persist.flush(task_key, scratchpads=self._scratchpads,
                                 blackboard=[i.__dict__ for i in self._blackboard])
        except Exception as e:
            logger.warning(f"[MemoryStore] flush failed: {e}")

    # ---- per-agent scratchpad -------------------------------------------
    def note(self, agent_id: str, text: str) -> None:
        if not self.config.scratchpad or not text:
            return
        self._scratchpads.setdefault(agent_id, []).append(text)

    def scratchpad(self, agent_id: str) -> List[str]:
        return self._scratchpads.get(agent_id, [])

    # ---- cross-agent blackboard -----------------------------------------
    def publish(self, key: str, value: Any, author: str) -> None:
        if not self.config.blackboard:
            return
        self._blackboard.append(_SharedItem(key=key, value=value, author=author))

    def read_shared(self) -> List[_SharedItem]:
        if not self.config.blackboard:
            return []
        return list(self._blackboard)

    # ---- view factory ----------------------------------------------------
    def view(self, agent_id: str) -> "MemoryView":
        return MemoryView(self, agent_id)


class MemoryView:
    """A single agent's handle into the shared ``MemoryStore``.

    The Agent calls ``render()`` when building its LLM input and ``note()`` /
    ``publish()`` when it produces memory updates. All calls are no-ops when the
    corresponding scope is disabled in ``MemoryConfig``.
    """

    def __init__(self, store: MemoryStore, agent_id: str):
        self._store = store
        self.agent_id = agent_id

    def note(self, text: str) -> None:
        """Write to this agent's private scratchpad."""
        self._store.note(self.agent_id, text)

    def publish(self, key: str, value: Any) -> None:
        """Write a finding to the cross-agent blackboard."""
        self._store.publish(key, value, author=self.agent_id)

    def render(self) -> str:
        """Render this agent's memory (scratchpad + shared + recalled) as text.

        Returns an empty string when nothing is enabled / present, so the Agent
        can skip injection entirely with a falsy check.
        """
        cfg = self._store.config
        parts: List[str] = []

        if cfg.persist and self._store._recalled:
            lines = [f"- {m.get('text', m)}" for m in self._store._recalled]
            parts.append("## Relevant past experience\n" + "\n".join(lines))

        if cfg.scratchpad:
            notes = self._store.scratchpad(self.agent_id)
            if notes:
                parts.append("## Your notes\n" + "\n".join(f"- {n}" for n in notes))

        if cfg.blackboard:
            shared = self._store.read_shared()
            if shared:
                lines = [f"- [{i.author}] {i.key}: {i.value}" for i in shared]
                parts.append("## Shared findings\n" + "\n".join(lines))

        return "\n\n".join(parts)
