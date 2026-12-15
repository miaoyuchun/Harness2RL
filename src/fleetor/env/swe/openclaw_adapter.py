"""Legacy OpenClaw adapter sketch (not an implemented execution path).

Use OpenClawSandbox or FleetorOpenClawEnvWrapper for the retained lifecycle.

This provides the BaseEnvAdapter interface for OpenClaw environments,
enabling both BranchHarness and ParallelHarness to work with OpenClaw tasks.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fleetor.env.base_adapter import BaseEnvAdapter
from fleetor.harness.common.base import EnvResult, ToolCall

logger = logging.getLogger(__name__)


class OpenClawAdapter(BaseEnvAdapter):
    """Adapts OpenClaw sandbox for use with BaseHarness interface.

    OpenClaw uses a cluster-based sandbox system with its own toolset.
    This adapter translates between the BaseEnvAdapter interface and
    the OpenClaw sandbox API.

    Configuration matches ARES_OPENCLAW's OpenClawSandboxConfig.
    """

    def __init__(
        self,
        cluster_endpoint: str = "",
        task_base_dir: str = "",
        task_b64_dir: str = "",
        rubric_dir: str = "",
        results_dir: str = "",
        git_repo_branch: str = "",
        base_proxy_port: int = 20000,
        max_turns: int = 100,
    ):
        self.cluster_endpoint = cluster_endpoint
        self.task_base_dir = task_base_dir
        self.task_b64_dir = task_b64_dir
        self.rubric_dir = rubric_dir
        self.results_dir = results_dir
        self.git_repo_branch = git_repo_branch
        self.base_proxy_port = base_proxy_port
        self.max_turns = max_turns

        self._sandbox = None
        self._done = False
        self._reward = 0.0
        self._tools_info: List[Dict] = []

    def reset(self, instance_id: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """This legacy interface never implemented the real sandbox lifecycle."""
        raise NotImplementedError(
            "Legacy OpenClawAdapter is a sketch. Use OpenClawSandbox or "
            "FleetorOpenClawEnvWrapper; see docs/swe.md."
        )

    def step(self, tool_calls: List[ToolCall]) -> List[EnvResult]:
        """This legacy interface never implemented the real sandbox lifecycle."""
        raise NotImplementedError(
            "Legacy OpenClawAdapter is a sketch. Use OpenClawSandbox or "
            "FleetorOpenClawEnvWrapper; see docs/swe.md."
        )

    def close(self) -> None:
        """Cleanup OpenClaw sandbox resources."""
        if self._sandbox:
            try:
                # TODO: Destroy OpenClaw sandbox
                pass
            except Exception as e:
                logger.warning(f"[OpenClawAdapter] Close error: {e}")
        self._sandbox = None

    def get_tools_info(self) -> List[Dict[str, Any]]:
        return self._tools_info

    def get_reward(self) -> float:
        return self._reward

    @property
    def is_done(self) -> bool:
        return self._done

    def _get_default_tools(self) -> List[Dict[str, Any]]:
        """Default OpenClaw tool definitions."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "execute_bash",
                    "description": "Execute a bash command in the environment.",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "str_replace_editor",
                    "description": "Edit a file using string replacement.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "enum": ["view", "create", "str_replace", "insert"]},
                            "path": {"type": "string"},
                            "old_str": {"type": "string"},
                            "new_str": {"type": "string"},
                        },
                        "required": ["command", "path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "finish",
                    "description": "Submit the final answer.",
                    "parameters": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": [],
                    },
                },
            },
        ]
