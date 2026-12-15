"""Core data types for the fleetor multi-agent harness."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass
class Observation:
    content: str
    context_usage: float
    step_count: int
    available_actions: list[str]
    task_progress: dict[str, Any] = field(default_factory=dict)
    memory_summary: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Action:
    thought: str
    tool_name: str
    tool_args: dict[str, Any] = field(default_factory=dict)
    memory_update: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Action:
        return cls(**data)


@dataclass
class AgentSpec:
    agent_id: str
    role: str
    model: str
    api_base: str | None = None
    api_key: str | None = None
    context_budget: int = 150_000
    tools: list[str] = field(default_factory=list)
    system_prompt: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> AgentSpec:
        return cls(**data)


@dataclass
class TrajectoryStep:
    step_id: int
    timestamp: float
    agent_id: str
    thought: str
    action: dict[str, Any]
    observation: str
    context_tokens_before: int
    context_tokens_after: int
    memory_state: list[str] = field(default_factory=list)
    reward: float = 0.0
    cumulative_reward: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> TrajectoryStep:
        return cls(**data)


@dataclass
class CompressionEvent:
    step_id: int
    agent_id: str
    trigger: Literal["threshold", "manual", "checkpoint"]
    context_tokens_before: int
    summary_produced: str
    context_tokens_after: int
    steps_compressed: int = 0
    compression_ratio: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> CompressionEvent:
        return cls(**data)


@dataclass
class SpawnEvent:
    step_id: int
    parent_id: str
    child_spec: dict[str, Any]
    reason: str
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MessageEvent:
    from_agent: str
    to_agent: str
    content: str
    round_num: int
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RetireEvent:
    """Recorded when a sub-agent retires after completing/failing its task."""
    step_id: int
    agent_id: str
    parent_id: str
    reason: str  # "completed" | "failed" | "budget_exceeded" | "crashed"
    result: str = ""
    steps_used: int = 0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Episode:
    episode_id: str
    task_config: dict[str, Any]
    agent_specs: list[dict[str, Any]]
    steps: list[TrajectoryStep] = field(default_factory=list)
    compression_events: list[CompressionEvent] = field(default_factory=list)
    messages: list[MessageEvent] = field(default_factory=list)
    spawn_events: list[SpawnEvent] = field(default_factory=list)
    retire_events: list[RetireEvent] = field(default_factory=list)
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    total_reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    final_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)
