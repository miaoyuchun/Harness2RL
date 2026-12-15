"""JSONL trajectory recorder for multi-agent episodes."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fleetor.types import (
    AgentSpec,
    CompressionEvent,
    Episode,
    MessageEvent,
    SpawnEvent,
    TrajectoryStep,
)


class TrajectoryRecorder:
    """Records all events during an episode to JSONL for offline analysis.

    Records step, compression, message, and spawn events.
    Each episode produces one JSONL file.
    """

    def __init__(self, storage_path: str | Path):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self._buffer: list[dict] = []
        self._episode_id: str | None = None

    def start_episode(self, episode_id: str, task_config: dict, agent_specs: list[dict]):
        self._episode_id = episode_id
        self._buffer = []
        self._buffer.append({
            "type": "episode_start",
            "timestamp": time.time(),
            "episode_id": episode_id,
            "task_config": task_config,
            "agent_specs": agent_specs,
        })

    def record_step(self, step: TrajectoryStep):
        self._buffer.append({
            "type": "step",
            "timestamp": time.time(),
            "data": step.to_dict(),
        })

    def record_compression(self, event: CompressionEvent):
        self._buffer.append({
            "type": "compression",
            "timestamp": time.time(),
            "data": event.to_dict(),
        })

    def record_message(self, message: MessageEvent):
        self._buffer.append({
            "type": "message",
            "timestamp": time.time(),
            "data": message.to_dict(),
        })

    def record_spawn(self, event: SpawnEvent):
        self._buffer.append({
            "type": "agent_spawn",
            "timestamp": time.time(),
            "data": event.to_dict(),
        })

    def flush_episode(self, metrics: dict) -> Path:
        """Write buffered events to JSONL file. Returns the file path."""
        self._buffer.append({
            "type": "episode_end",
            "timestamp": time.time(),
            "metrics": metrics,
        })

        filename = f"{self._episode_id}.jsonl"
        filepath = self.storage_path / filename

        with open(filepath, "w") as f:
            for event in self._buffer:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")

        event_count = len(self._buffer)
        self._buffer = []
        return filepath

    def load_episode(self, filepath: str | Path) -> list[dict]:
        """Load a recorded episode from JSONL."""
        events = []
        with open(filepath) as f:
            for line in f:
                if line.strip():
                    events.append(json.loads(line))
        return events

    @property
    def event_count(self) -> int:
        return len(self._buffer)
