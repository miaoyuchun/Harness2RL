"""BrowseComp DeepResearch task glue for the fleetor-to-Slime integration.

The Fleetor environment owns search/open-page execution and judge reward. Slime
owns model sampling through the injected SGLang token bridge. Single and branch
therefore share one environment adapter and differ only in their harness, tools,
and per-agent step budgets.
"""

from __future__ import annotations

import os
from argparse import Namespace
from functools import lru_cache
from typing import Any


# UnifiedOrchestrator only consults this fallback when the environment does not
# return a system prompt. DeepResearch always returns its workflow-specific prompt.
BRANCH_SYSTEM_PROMPT = "You are a coordinator for a deep web research task."


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    value = os.environ.get(key)
    return int(value) if value not in (None, "") else default


def _env_float(key: str, default: float) -> float:
    value = os.environ.get(key)
    return float(value) if value not in (None, "") else default


def _env_bool(key: str, default: bool) -> bool:
    value = os.environ.get(key)
    if value in (None, ""):
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{key} must be a boolean value, got {value!r}")


def _env_optional_int(key: str, default: int | None = None) -> int | None:
    value = os.environ.get(key)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"", "none", "null"}:
        return None
    return int(normalized)


@lru_cache(maxsize=None)
def _load_fleetor_eval_config(path: str) -> dict[str, Any]:
    """Load the Fleetor eval YAML used by one Slime eval dataset."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Fleetor eval config does not exist: {path}")

    import yaml

    with open(path, encoding="utf-8") as fin:
        config = yaml.safe_load(fin)
    if not isinstance(config, dict):
        raise ValueError(f"Fleetor eval config must contain a mapping: {path}")
    return config


def build_env(args: Namespace, sample) -> Any:
    """Build the native Fleetor DeepResearch environment for one sample."""
    del args

    from fleetor.env.deep_research.ares_deepsearch_env import (
        FleetorDeepSearchEnvConfig,
    )
    from fleetor.env.deep_research.native_adapter import FleetorDeepSearchAdapter

    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    eval_config_path = metadata.get("fleetor_eval_config_path")
    eval_config = _load_fleetor_eval_config(eval_config_path) if eval_config_path else {}
    environment_config = eval_config.get("environment") or {}
    harness_config = eval_config.get("harness") or {}
    if not isinstance(environment_config, dict) or not isinstance(harness_config, dict):
        raise ValueError(
            f"Fleetor eval config has invalid environment/harness mappings: {eval_config_path}"
        )
    sandbox_config = environment_config.get("sandbox") or {}
    if not isinstance(sandbox_config, dict):
        raise ValueError(
            f"Fleetor eval config has an invalid environment.sandbox mapping: {eval_config_path}"
        )

    harness_type = _env("FLEETOR_HARNESS_TYPE", "single")
    if harness_type not in {"single", "branch"}:
        raise ValueError(
            "FLEETOR_HARNESS_TYPE must be 'single' or 'branch', "
            f"got {harness_type!r}"
        )
    configured_harness_type = harness_config.get("type")
    if configured_harness_type and configured_harness_type != harness_type:
        raise ValueError(
            f"Fleetor eval config requests harness.type={configured_harness_type!r}, "
            f"but the launch selected {harness_type!r}"
        )

    # Dataset metadata wins over the Fleetor eval YAML, which wins over the
    # train-time environment. This scopes eval-only Judge/search settings to eval
    # samples while preserving the existing training behavior.
    def resolve(metadata_key: str, config_key: str, env_key: str, default: Any = "") -> Any:
        if metadata_key in metadata:
            return metadata[metadata_key]
        if config_key in sandbox_config:
            return sandbox_config[config_key]
        return os.environ.get(env_key, default)

    task_file = resolve("task_file", "task_file", "FLEETOR_BROWSECOMP_TASK_FILE")
    if not task_file:
        raise ValueError(
            "BrowseComp rollout requires metadata.task_file or "
            "FLEETOR_BROWSECOMP_TASK_FILE"
        )
    if not os.path.isfile(task_file):
        raise FileNotFoundError(f"BrowseComp task file does not exist: {task_file}")

    search_service_url = resolve(
        "search_service_url", "service_url", "FLEETOR_SEARCH_SERVICE_URL"
    )
    if not search_service_url:
        raise ValueError("FLEETOR_SEARCH_SERVICE_URL is required for BrowseComp rollout")

    reward_mode = resolve("reward_mode", "reward_mode", "FLEETOR_REWARD_MODE", "judge")
    judge_api_base = resolve(
        "judge_api_base", "judge_api_base", "FLEETOR_JUDGE_API_BASE"
    )
    if reward_mode == "judge" and not judge_api_base:
        raise ValueError("FLEETOR_JUDGE_API_BASE is required when reward_mode=judge")

    config = FleetorDeepSearchEnvConfig(
        task_file=task_file,
        # Match eval_deepresearch.py: no shared search/open-page budget. The
        # orchestrator owns separate main/sub-agent LLM-step budgets instead.
        max_steps=_env_optional_int("FLEETOR_RESEARCH_MAX_STEPS", None),
        seed=_env_optional_int("FLEETOR_BROWSECOMP_SEED", None),
        workflow="search_single" if harness_type == "single" else "search_branch",
        reward_mode=reward_mode,
        search_service_url=search_service_url,
        search_timeout=float(
            resolve("search_timeout", "search_timeout", "FLEETOR_SEARCH_TIMEOUT", 30.0)
        ),
        search_retries=int(
            resolve("search_retries", "search_retries", "FLEETOR_SEARCH_RETRIES", 3)
        ),
        search_topk=int(
            resolve("search_topk", "search_topk", "FLEETOR_SEARCH_TOPK", 10)
        ),
        judge_api_base=judge_api_base,
        judge_api_key=resolve(
            "judge_api_key", "judge_api_key", "FLEETOR_JUDGE_API_KEY"
        ),
        judge_model=resolve(
            "judge_model", "judge_model", "FLEETOR_JUDGE_MODEL", "Qwen3.5-4B"
        ),
        judge_temperature=float(
            resolve(
                "judge_temperature",
                "judge_temperature",
                "FLEETOR_JUDGE_TEMPERATURE",
                1.0,
            )
        ),
        judge_timeout=float(
            resolve("judge_timeout", "judge_timeout", "FLEETOR_JUDGE_TIMEOUT", 180.0)
        ),
        judge_retries=int(
            resolve("judge_retries", "judge_retries", "FLEETOR_JUDGE_RETRIES", 3)
        ),
        must_search=_env_bool("FLEETOR_MUST_SEARCH", True),
    )
    return FleetorDeepSearchAdapter(config)


def build_harness(args: Namespace, evaluation: bool = False) -> Any:
    """Build a token-level single or branch DeepResearch harness."""
    harness_type = _env("FLEETOR_HARNESS_TYPE", "single")
    max_seq_len = args.eval_max_context_len if evaluation else args.rollout_max_context_len

    if harness_type == "single":
        from fleetor.harness.single.single_agent_harness import (
            SingleAgentHarness,
            SingleAgentHarnessConfig,
        )

        return SingleAgentHarness(
            SingleAgentHarnessConfig(
                max_tokens=_env_int("FLEETOR_MAX_TOKENS", 8192),
                max_seq_len=max_seq_len,
                max_turn=_env_optional_int("FLEETOR_MAX_TURN", None),
                enable_thinking=_env_bool("FLEETOR_ENABLE_THINKING", False),
                backend_type="vllm_tensor",
                # Qwen's chat template teaches native tool-call JSON.
                tool_call_format="native",
            )
        )

    if harness_type != "branch":
        raise ValueError(
            "FLEETOR_HARNESS_TYPE must be 'single' or 'branch', "
            f"got {harness_type!r}"
        )

    from fleetor.harness.branch.branch_config import BranchHarnessConfig
    from fleetor.harness.branch.branch_harness import BranchHarness
    from fleetor.harness.common.backend import create_backend

    # BranchHarnessConfig currently has no tool_call_format field and its tensor
    # backend defaults to R2E-Gym XML. Inject native parsing explicitly.
    backend = create_backend(backend_type="vllm_tensor", tool_call_format="native")
    config = BranchHarnessConfig(
        ares_0330_strict=True,
        workflow="search_branch",
        max_tokens=_env_int("FLEETOR_MAX_TOKENS", 8192),
        max_seq_len=max_seq_len,
        branch_max_tokens=_env_optional_int("FLEETOR_BRANCH_MAX_TOKENS", 2048),
        max_turn=_env_optional_int("FLEETOR_MAX_TURN", None),
        max_main_turn=_env_optional_int("FLEETOR_MAX_MAIN_TURN", None),
        branch_max_turn=_env_optional_int("FLEETOR_BRANCH_MAX_TURN", None),
        max_session=_env_optional_int("FLEETOR_MAX_SESSION", None),
        max_subagent=_env_optional_int("FLEETOR_MAX_SUBAGENT", None),
        branch_return_max_chars=_env_optional_int(
            "FLEETOR_BRANCH_RETURN_MAX_CHARS", None
        ),
        max_branches_per_round=_env_optional_int(
            "FLEETOR_MAX_BRANCHES_PER_ROUND", None
        ),
        train_sub_agent=_env_bool("FLEETOR_TRAIN_SUB_AGENT", True),
        train_agent_type=_env("FLEETOR_TRAIN_AGENT_TYPE", "all"),
        sub_agent_loss_weight=_env_float("FLEETOR_SUB_AGENT_LOSS_WEIGHT", 1.0),
        enable_thinking=_env_bool("FLEETOR_ENABLE_THINKING", False),
        enable_summary=_env_bool("FLEETOR_ENABLE_SUMMARY", True),
        orchestrator_only_plan=True,
        backend_type="vllm_tensor",
    )
    return BranchHarness(config, backend=backend)


def build_orchestrator_config(args: Namespace) -> dict[str, Any]:
    """Return DeepResearch-specific scheduler budgets for UnifiedOrchestrator."""
    del args
    harness_type = _env("FLEETOR_HARNESS_TYPE", "single")
    if harness_type == "single":
        return {
            "max_steps": _env_optional_int("FLEETOR_ORCHESTRATOR_MAX_STEPS", None),
            "max_main_steps": _env_optional_int("FLEETOR_MAIN_ORCHESTRATOR_STEPS", 100),
            "max_subagent_steps": None,
        }
    if harness_type == "branch":
        return {
            "max_steps": _env_optional_int("FLEETOR_ORCHESTRATOR_MAX_STEPS", None),
            "max_main_steps": _env_optional_int("FLEETOR_MAIN_ORCHESTRATOR_STEPS", 20),
            "max_subagent_steps": _env_optional_int(
                "FLEETOR_SUBAGENT_ORCHESTRATOR_STEPS", 30
            ),
        }
    raise ValueError(
        "FLEETOR_HARNESS_TYPE must be 'single' or 'branch', "
        f"got {harness_type!r}"
    )
