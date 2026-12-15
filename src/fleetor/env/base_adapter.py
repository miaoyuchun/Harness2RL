"""Abstract base class for environment adapters.

Environment adapters decouple sandbox implementations (PaaS, OpenClaw, etc.)
from the harness layer. Each adapter provides a uniform interface for:
- Resetting the environment with a task
- Executing tool calls
- Reporting rewards and done signals
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from fleetor.harness.common.base import EnvResult, ToolCall


class BaseEnvAdapter(ABC):
    """Abstract environment adapter.

    Lifecycle:
        1. reset(instance_id, ...) - Initialize environment with task
        2. step(tool_calls) - Execute tool calls, return results
        3. close() - Cleanup resources

    Implementations:
        - PaasSandboxAdapter: SWE-bench via env_sidecar_sdk
        - OpenClawAdapter: OpenClaw sandbox cluster
        - FleetorDeepSearchAdapter: Web search / deep research env (native fleetor)
    """

    @abstractmethod
    def reset(self, instance_id: str, **kwargs) -> Dict[str, Any]:
        """Reset environment with a new task.

        Args:
            instance_id: Task identifier (e.g., "django__django-13513")
            **kwargs: Additional env-specific params (dataset, seed, etc.)

        Returns:
            Dict with keys:
            - observation: str - Initial problem statement / task description
            - tools_info: List[Dict] - Available tool definitions (OpenAI format)
            - info: Dict - Additional metadata (session_id, etc.)
        """
        ...

    @abstractmethod
    def step(self, tool_calls: List[ToolCall]) -> List[EnvResult]:
        """Execute tool calls in the environment.

        Args:
            tool_calls: List of tool invocations to execute.

        Returns:
            List of EnvResult, one per tool call.
            If a single result covers all calls, return a list with one element.
        """
        ...

    @abstractmethod
    def close(self) -> None:
        """Release environment resources (destroy sandbox, close connections)."""
        ...

    @abstractmethod
    def get_tools_info(self) -> List[Dict[str, Any]]:
        """Get available tool definitions for this environment.

        Returns:
            List of tool definitions in OpenAI function-calling format.
        """
        ...

    # ------------------------------------------------------------------
    # Optional methods with default implementations
    # ------------------------------------------------------------------

    def get_reward(self) -> float:
        """Get the final task reward (e.g., from running tests).

        The runner reads this method into trajectory["env_reward"]. Override
        for every scored task: EnvResult.reward is not automatically accumulated
        here. The zero default is only appropriate for an unscored environment.
        """
        return 0.0

    def get_diff(self) -> str:
        """Get the git diff of changes made in the environment.

        Default returns empty string. Override for code environments.
        """
        return ""

    @property
    def is_done(self) -> bool:
        """Check if the environment has terminated.

        Default returns False. Override if environment tracks done state.
        """
        return False
