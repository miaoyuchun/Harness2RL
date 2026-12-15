"""YAML experiment configuration loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from fleetor.types import AgentSpec


@dataclass
class TaskConfig:
    instance_id: str
    dataset: str = "princeton-nlp/SWE-bench_Verified"
    max_steps: int = 200
    # R2E-Gym soft step budget: once exceeded, the env starts telling the model to
    # "submit NOW" (the hard cap is max_steps). R2E-Gym SWE default is 40 soft / 50 hard.
    max_steps_soft: int = 40
    # R2E-Gym prompt variant: "fn_calling" (native FC, short prompt) or
    # "non_fn_calling" (XML mode, long prompt embedding the function specs).
    prompt_variant: str = "fn_calling"


@dataclass
class CompressionConfig:
    strategy: str = "sliding_window"
    threshold: float = 0.8
    window_size: int = 15


@dataclass
class CheckpointConfig:
    interval: int = 10
    storage: str = "local"


@dataclass
class SandboxConfig:
    type: str = "docker"  # "docker" | "local" | "paas" | "openclaw" | "deep_research"
    testbed_root: str = "./testbeds"
    # PaaS-specific settings (SWE-bench)
    application_token: str = ""
    cluster_id: str = ""
    job_id: str = ""
    data_path: str = ""
    max_alive_time: int = 7200
    # OpenClaw-specific settings
    cluster_endpoint: str = ""
    task_name: str = ""
    task_b64_dir: str = ""
    proxy_port: int = 0
    git_repo_branch: str = ""
    max_turns: int = 50
    max_wait_time: int = 2700
    enable_thinking: bool = True
    http_proxy: str = ""
    sandbox_proxy: str = ""
    # OpenClaw context mode:
    #   "proxy"   - container owns context, harness only routes (passthrough)
    #   "harness" - harness owns per-agent context, intercepts container requests
    #   "executor" - (future) sandbox exposes /execute_tool, no internal agent loop
    openclaw_mode: str = "harness"
    # Deep Research-specific settings
    service_url: str = ""
    task_file: str = ""
    judge_api_base: str = ""
    judge_api_key: str = ""
    judge_model: str = ""
    judge_temperature: float = 1.0
    search_topk: int = 5
    # Deep Research timeout/retry (seconds / counts) for search service + judge LLM
    search_timeout: float = 30.0
    search_retries: int = 3
    judge_timeout: float = 60.0
    judge_retries: int = 3


@dataclass
class EnvironmentConfig:
    type: str = "single_agent"
    communication_mode: str = "directed"
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)


@dataclass
class TrajectoryConfig:
    format: str = "jsonl"  # "jsonl" (eval only) | "ares" (training compatible)
    storage_path: str = "./trajectories/"
    record_compression: bool = True
    record_messages: bool = True


@dataclass
class HarnessConfig:
    """Config for the multi-agent harness strategy."""
    type: str = "branch"  # "branch" | "parallel" | "async"
    # Branch-specific
    workflow: str = "code_branch"
    max_main_turn: int | None = 5
    branch_max_turn: int | None = 30
    # Per-agent UnifiedOrchestrator budgets (DeepResearch uses 20/30).
    main_orchestrator_steps: int | None = None
    subagent_orchestrator_steps: int | None = None
    branch_max_tokens: int = 16384
    # Original ARES total branch-session cap. None disables the cap.
    max_session: int | None = 5
    max_subagent: int | None = None
    branch_return_max_chars: int | None = None
    max_branches_per_round: int | None = None
    train_sub_agent: bool = True
    train_agent_type: str = "all"
    sub_agent_loss_weight: float = 1.0
    enable_thinking: bool = False
    enable_summary: bool = False
    orchestrator_only_plan: bool = False  # Main agent only gets branch+finish (pure coordinator)
    # Backend selection
    backend_type: str = "vllm_tensor"  # "vllm_tensor" | "chat_api" | "vllm_api"
    # Recover R2E-Gym `<function=...>` XML tool calls from content when native
    # function-calling returns nothing (chat_api backend, single-agent harness).
    enable_xml_tool_fallback: bool = False
    # Tool-call wire format for the chat_api backend (single-agent harness):
    #   "native" : native function-calling. "xml" : R2E-Gym XML mode (no native
    #   tools schema; parse `<function=...>` text). Pair with task.prompt_variant
    #   = "non_fn_calling" so the long function-spec system prompt is used.
    tool_call_format: str = "native"
    # Parallel-specific
    max_agents: int = 5
    communication_mode: str = "directed"

    # Per-agent context management (compression). Default off → no behavior change.
    context_strategy: str = "none"       # "none" | "summary"
    context_trigger: str = "turns"       # "turns" | "tokens"
    context_threshold: int = 0           # turns/tokens before compressing (0 = never)
    context_window_size: int = 8         # recent turns kept verbatim after compression
    context_summarizer: str = "heuristic"  # "heuristic" | "llm"
    context_segment_reward: str = "split"  # "split" | "last" | "broadcast"

    # Per-agent memory. Default off.
    memory_scratchpad: bool = False
    memory_blackboard: bool = False
    memory_persist: bool = False
    memory_persist_path: str = ""


@dataclass
class ModelConfig:
    """LLM model configuration."""
    name: str = ""
    api_base: str = ""
    api_key: str = "EMPTY"
    max_tokens: int = 32768
    max_seq_len: int = 131072
    temperature: float = 1.0
    num_retries: int = 3
    retry_backoff: float = 2.0
    request_timeout: float = 120.0  # per-LLM-request timeout (seconds)
    # Local HF tokenizer dir, required by the vllm_tensor / vllm_api backends
    # (they render the chat template + decode/encode token ids client-side).
    # Unused by the chat_api backend.
    tokenizer_path: str = ""


@dataclass
class ExperimentConfig:
    name: str
    seed: int = 42
    task: TaskConfig = field(default_factory=lambda: TaskConfig(instance_id=""))
    agents: list[AgentSpec] = field(default_factory=list)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    harness: HarnessConfig = field(default_factory=HarnessConfig)
    model: ModelConfig = field(default_factory=ModelConfig)


def _parse_agent_spec(raw: dict) -> AgentSpec:
    data = dict(raw)
    if "id" in data and "agent_id" not in data:
        data["agent_id"] = data.pop("id")
    return AgentSpec(**data)


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path) as f:
        raw = yaml.safe_load(f)

    exp = raw.get("experiment", {})
    task_raw = raw.get("task", {})
    agents_raw = raw.get("agents", [])
    env_raw = raw.get("environment", {})
    traj_raw = raw.get("trajectory", {})
    harness_raw = raw.get("harness", {})
    model_raw = raw.get("model", {})

    compression_raw = env_raw.pop("compression", {})
    checkpoint_raw = env_raw.pop("checkpoint", {})
    sandbox_raw = env_raw.pop("sandbox", {})

    # Parse harness config - flatten nested type-specific section
    harness_type = harness_raw.pop("type", "branch") if harness_raw else "branch"
    # Merge type-specific nested config (e.g., harness.branch.workflow)
    type_specific = harness_raw.pop(harness_type, {}) if harness_raw else {}
    harness_flat = {"type": harness_type, **harness_raw, **type_specific}

    return ExperimentConfig(
        name=exp.get("name", "unnamed"),
        seed=exp.get("seed", 42),
        task=TaskConfig(**task_raw),
        agents=[_parse_agent_spec(a) for a in agents_raw],
        environment=EnvironmentConfig(
            **env_raw,
            compression=CompressionConfig(**compression_raw),
            checkpoint=CheckpointConfig(**checkpoint_raw),
            sandbox=SandboxConfig(**sandbox_raw),
        ),
        trajectory=TrajectoryConfig(**traj_raw),
        harness=HarnessConfig(**{k: v for k, v in harness_flat.items()
                                 if k in HarnessConfig.__dataclass_fields__}),
        model=ModelConfig(**{k: v for k, v in model_raw.items()
                            if k in ModelConfig.__dataclass_fields__}),
    )


def build_context_config(harness: "HarnessConfig"):
    """Map flat HarnessConfig context_* fields → ContextConfig (or None if off)."""
    from fleetor.compression.context_manager import ContextConfig
    if getattr(harness, "context_strategy", "none") in ("none", "") or \
            getattr(harness, "context_threshold", 0) <= 0:
        return None
    return ContextConfig(
        strategy=harness.context_strategy,
        trigger=harness.context_trigger,
        threshold=harness.context_threshold,
        window_size=harness.context_window_size,
        summarizer=harness.context_summarizer,
        segment_reward=harness.context_segment_reward,
    )


def build_memory_config(harness: "HarnessConfig"):
    """Map flat HarnessConfig memory_* fields → MemoryConfig (or None if all off)."""
    from fleetor.memory.store import MemoryConfig
    if not (getattr(harness, "memory_scratchpad", False)
            or getattr(harness, "memory_blackboard", False)
            or getattr(harness, "memory_persist", False)):
        return None
    return MemoryConfig(
        scratchpad=harness.memory_scratchpad,
        blackboard=harness.memory_blackboard,
        persist=harness.memory_persist,
        persist_path=harness.memory_persist_path,
    )
