"""Unified ARES-compatible environment wrapper for fleetor.

Provides a single entry point (FleetorEnvWrapper + FleetorEnvConfig) that
delegates to the appropriate sandbox backend:
  - "paas" → FleetorSweEnvWrapper (SWE-bench via PaaS sandbox)
  - "openclaw" → FleetorOpenClawEnvWrapper (OpenClaw container)

This allows ARES training configs to use a single env name ("fleetor_env")
regardless of sandbox type. Switching sandboxes is just a config change.

Usage in local_config.py:
    from fleetor.env.ares_env import FleetorEnvConfig

    env_config = {
        "train": [EnvConfig(name="fleetor_env", config=FleetorEnvConfig(
            sandbox_type="paas",
            task_file="...",
            workflow="code_branch",
        ))],
    }
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class FleetorEnvConfig:
    """Unified configuration for fleetor environments in ARES.

    Selects sandbox backend via `sandbox_type`:
      - "paas": SWE-bench PaaS sandbox (remote code execution)
      - "openclaw": OpenClaw container (reverse proxy pattern)
    """

    # --- Sandbox selection ---
    sandbox_type: str = "paas"  # "paas" | "openclaw"

    # --- Common ---
    max_steps: int = 100
    workflow: Optional[str] = "code_branch"
    name: str = "fleetor_env"
    env_config_uuid: Optional[str] = None

    # --- PaaS (SWE-bench) specific ---
    task_file: str = ""
    max_errors: int = 10
    seed: Optional[int] = None
    application_token: str = ""
    cluster_id: str = ""
    job_id: str = ""
    data_path: str = ""
    max_alive_time: int = 7200

    # --- OpenClaw specific ---
    task_b64_dir: str = ""
    cluster_endpoint: str = ""
    git_repo_branch: str = ""
    max_wait_time: int = 2700
    base_proxy_port: int = 0
    health_port: int = 8081
    container_cpus: int = 1
    container_memory: str = "3g"
    http_proxy: str = ""
    sandbox_proxy: str = ""
    enable_thinking: bool = True
    max_new_tokens: int = 16384


class FleetorEnvWrapper:
    """Unified ARES env wrapper that delegates to the appropriate backend.

    Acts as a transparent proxy — all method calls (reset, step, get_tools_info,
    etc.) are forwarded to the underlying backend env.
    """

    def __init__(self, config: FleetorEnvConfig):
        self.config = config
        self.name = config.name

        # Create the appropriate backend
        self._backend = self._create_backend(config)

        # Forward EsManager properties
        self.env_id = self._backend.env_id
        self.env_group_id = self._backend.env_group_id
        self.env_config_uuid = config.env_config_uuid
        self.task_idx = self._backend.task_idx
        self.is_remote = self._backend.is_remote

    def _create_backend(self, config: FleetorEnvConfig):
        """Factory: create the sandbox-specific env wrapper."""
        if config.sandbox_type == "paas":
            from fleetor.env.swe.ares_swe_env import FleetorSweEnvWrapper, FleetorSweEnvConfig

            swe_config = FleetorSweEnvConfig(
                task_file=config.task_file,
                max_steps=config.max_steps,
                max_errors=config.max_errors,
                seed=config.seed,
                application_token=config.application_token,
                cluster_id=config.cluster_id,
                job_id=config.job_id,
                data_path=config.data_path,
                max_alive_time=config.max_alive_time,
                workflow=config.workflow,
                env_config_uuid=config.env_config_uuid,
                name=config.name,
            )
            return FleetorSweEnvWrapper(swe_config)

        elif config.sandbox_type == "openclaw":
            from fleetor.env.swe.ares_openclaw_env import FleetorOpenClawEnvWrapper, FleetorOpenClawEnvConfig

            openclaw_config = FleetorOpenClawEnvConfig(
                task_file=config.task_file,
                task_b64_dir=config.task_b64_dir,
                cluster_endpoint=config.cluster_endpoint,
                application_token=config.application_token,
                git_repo_branch=config.git_repo_branch,
                max_steps=config.max_steps,
                max_wait_time=config.max_wait_time,
                base_proxy_port=config.base_proxy_port,
                health_port=config.health_port,
                container_cpus=config.container_cpus,
                container_memory=config.container_memory,
                http_proxy=config.http_proxy,
                sandbox_proxy=config.sandbox_proxy,
                enable_thinking=config.enable_thinking,
                max_new_tokens=config.max_new_tokens,
                env_config_uuid=config.env_config_uuid,
                name=config.name,
            )
            return FleetorOpenClawEnvWrapper(openclaw_config)

        else:
            raise ValueError(
                f"Unknown sandbox_type: '{config.sandbox_type}'. "
                f"Supported: 'paas', 'openclaw'"
            )

    # ------------------------------------------------------------------
    # Forward all env interface methods to backend
    # ------------------------------------------------------------------

    @property
    def init_message(self) -> List[Dict]:
        return self._backend.init_message

    def reset(self, seed=None, task_idx=None, **kwargs) -> str:
        result = self._backend.reset(seed=seed, task_idx=task_idx, **kwargs)
        # Sync EsManager properties after reset
        self.task_idx = self._backend.task_idx
        return result

    def step(self, action) -> tuple:
        return self._backend.step(action)

    def get_tools_info(self) -> List[Dict]:
        return self._backend.get_tools_info()

    def get_tasks_num(self) -> int:
        return self._backend.get_tasks_num()

    def render(self, mode: str = "human") -> str:
        return self._backend.render(mode)

    def close(self):
        return self._backend.close()

    @property
    def reward(self) -> float:
        return self._backend.reward

    @property
    def finished(self) -> bool:
        return self._backend.finished

    @property
    def done(self) -> bool:
        return self._backend.done

    @done.setter
    def done(self, value: bool):
        self._backend.done = value

    def save_orcherstrator_state(self) -> Dict:
        return self._backend.save_orcherstrator_state()

    def restore_orcherstrator_state(self, sd: Dict):
        self._backend.restore_orcherstrator_state(sd)
