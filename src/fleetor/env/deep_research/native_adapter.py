"""FleetorDeepSearchAdapter - native BaseEnvAdapter for the deep research env.

Wraps the pure-fleetor ``FleetorDeepSearchEnvWrapper`` (real search service +
page opening + LLM judge) in the ``BaseEnvAdapter`` interface expected by
``UnifiedOrchestrator``. This is the single deep-research env chain shared by
both training (ARES uses ``FleetorDeepSearchEnvWrapper`` directly) and
evaluation (this adapter) — no external ARES_MA dependency.

Tool routing:
    - Main-agent tools  : branch, finish        (get_tools_info)
    - Sub-agent tools   : search, open_page, return (get_sub_agent_tools_info)
    - 'branch'/'return' are handled by BranchHarness and should not reach step();
      'search'/'open_page'/'finish' are executed by the env.

Usage:
    adapter = FleetorDeepSearchAdapter(FleetorDeepSearchEnvConfig(...))
    env_info = adapter.reset(instance_id="0")
    results = adapter.step([ToolCall(tool_name="search", arguments={"query": "..."})])
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fleetor.env.base_adapter import BaseEnvAdapter
from fleetor.env.deep_research.ares_deepsearch_env import (
    FleetorDeepSearchEnvConfig,
    FleetorDeepSearchEnvWrapper,
)
from fleetor.harness.common.base import EnvResult, ToolCall

logger = logging.getLogger(__name__)


class _Action:
    """Minimal action shim: FleetorDeepSearchEnvWrapper.step() reads .name/.kwargs."""

    def __init__(self, name: str, kwargs: Dict[str, Any]):
        self.name = name
        self.kwargs = kwargs


class FleetorDeepSearchAdapter(BaseEnvAdapter):
    """Adapt FleetorDeepSearchEnvWrapper to fleetor's BaseEnvAdapter interface."""

    def __init__(self, config: FleetorDeepSearchEnvConfig):
        self.config = config
        self.env = FleetorDeepSearchEnvWrapper(config)
        self._reward = 0.0
        self._done = False

    def reset(self, instance_id: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        task_idx = None
        if instance_id is not None:
            try:
                task_idx = int(instance_id)
            except (ValueError, TypeError):
                task_idx = None

        observation = self.env.reset(seed=self.config.seed, task_idx=task_idx)
        self._reward = 0.0
        self._done = False

        main_tools = self.env.get_tools_info()
        sub_tools = self.env.get_sub_agent_tools_info()

        logger.info(
            f"[FleetorDeepSearchAdapter] Reset | task_idx={task_idx} | "
            f"main_tools={[t['function']['name'] for t in main_tools]} | "
            f"sub_tools={[t['function']['name'] for t in sub_tools]} | "
            f"obs_len={len(observation)}"
        )

        return {
            "observation": observation,
            "user_prompt": self.env.resolve_user_prompt(observation),
            "tools_info": main_tools,
            "sub_agent_tools_info": sub_tools,
            # System prompt selected by workflow (single vs coordinator) by the env.
            "system_prompt": self.env.resolve_system_prompt(),
            "info": dict(self.env._info),
        }

    def step(self, tool_calls: List[ToolCall]) -> List[EnvResult]:
        results: List[EnvResult] = []
        advertised_main_tools = {
            tool.get("function", {}).get("name", "")
            for tool in self.env.get_tools_info()
            if isinstance(tool, dict)
        }
        for tc in tool_calls:
            if (
                tc.agent_id == "main"
                and tc.tool_name not in advertised_main_tools
            ):
                results.append(EnvResult(
                    observation=(
                        "[MAIN_TOOL_REJECTED:NOT_ADVERTISED] Main cannot "
                        f"call '{tc.tool_name}'. Advertised Main tools: "
                        f"{sorted(advertised_main_tools)}."
                    ),
                ))
                continue
            if tc.tool_name in ("branch", "return"):
                # Handled by BranchHarness; should not normally reach the env.
                results.append(EnvResult(
                    observation=f"'{tc.tool_name}' is a harness-internal tool, "
                    f"not an environment tool.",
                ))
                continue

            action = _Action(tc.tool_name, dict(tc.arguments) if tc.arguments else {})
            obs, reward, done, info = self.env.step(action)

            self._reward = reward
            self._done = done
            results.append(EnvResult(
                observation=obs,
                reward=reward,
                done=done,
                # The wrapped env reuses a mutable info dict across concurrent
                # branch calls; snapshot it so a later budget flag cannot rewrite
                # an earlier tool result retroactively.
                info=dict(info) if isinstance(info, dict) else {},
            ))
            if done:
                logger.info(
                    f"[FleetorDeepSearchAdapter] Episode done | reward={reward} | "
                    f"reason={info.get('finish_reason', 'unknown') if isinstance(info, dict) else 'unknown'}"
                )
                break
        return results

    def close(self) -> None:
        self.env.close()

    def get_tools_info(self) -> List[Dict[str, Any]]:
        return self.env.get_tools_info()

    def get_sub_agent_tools_info(self) -> List[Dict[str, Any]]:
        return self.env.get_sub_agent_tools_info()

    def get_reward(self) -> float:
        return self._reward

    @property
    def is_done(self) -> bool:
        return self._done
