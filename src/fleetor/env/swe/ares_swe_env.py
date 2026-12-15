"""ARES-compatible SWE-bench environment wrapper using PaaS sandbox.

This module provides FleetorSweEnvWrapper which implements the interface
expected by ARES's UnifiedAgenticEnvWrapper:
  - __init__(config)
  - reset(seed, task_idx)
  - step(action: Action) → (obs, reward, done, info)
  - get_tools_info() → List[Dict]
  - get_tasks_num() → int
  - init_message property → List[Dict]

It uses fleetor's PaasSandbox for remote code execution in SWE-bench tasks.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from fleetor.env.agentic_env_mixin import AgenticEnvToolMixin

logger = logging.getLogger(__name__)


@dataclass
class FleetorSweEnvConfig:
    """Configuration for FleetorSweEnvWrapper."""

    # Task data
    task_file: str = ""  # Path to SWE-bench jsonl

    # Env limits
    max_steps: int = 100
    # R2E-Gym soft step budget: once exceeded, every observation tells the model
    # to "submit NOW" (mirrors eval's PaasSandboxAdapter + R2E-Gym agent.py:394-402).
    # The hard cap is max_steps. R2E-Gym SWE default is 40 soft / 50 hard.
    max_steps_soft: int = 40
    max_errors: int = 10
    seed: Optional[int] = None

    # PaaS sandbox config
    application_token: str = ""
    cluster_id: str = ""
    job_id: str = ""
    data_path: str = ""
    max_alive_time: int = 7200

    # Workflow (used by ARES agentic_handler for branch detection)
    workflow: Optional[str] = "code_branch"

    # Tool set: "r2egym" (default, R2E-Gym-aligned) or "legacy" (bash/write_file/finish).
    tool_set: str = "r2egym"
    # Reward mode: "swebench" (default, official grading) or "legacy" (regex).
    reward_mode: str = "swebench"
    # R2E-Gym prompt variant: "fn_calling" or "non_fn_calling".
    prompt_variant: str = "fn_calling"

    # Env UUID (assigned by EsManager)
    env_config_uuid: Optional[str] = None

    # Name for tool routing
    name: str = "fleetor_swe_env"


# Tool definitions exposed to the model (OpenAI function calling format)
SWE_TOOLS_INFO = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command in the repository. Use this for running commands, exploring the codebase, running tests, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute.",
                    }
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file, creating parent directories if needed. Overwrites existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute path to the file.",
                    },
                    "content": {
                        "type": "string",
                        "description": "The complete file content to write.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Submit the current changes as the final solution. This runs the test suite and reports the result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Brief explanation of the fix applied.",
                    }
                },
                "required": [],
            },
        },
    },
]

# Branch tool - appended when workflow contains 'branch'
BRANCH_TOOL = {
    "type": "function",
    "function": {
        "name": "branch",
        "description": "Create a new sub-agent branch to delegate a subtask. The sub-agent will have access to the same tools and execute independently.",
        "parameters": {
            "type": "object",
            "properties": {
                "instruction": {
                    "type": "string",
                    "description": "Detailed instruction for the sub-agent describing what to investigate or fix.",
                }
            },
            "required": ["instruction"],
        },
    },
}


# System prompt template
SYSTEM_PROMPT = """You are an expert software engineer working on fixing a bug in a code repository.
You have access to tools that let you explore and modify the codebase. The repository is at /testbed.

Guidelines:
- Start by understanding the problem and exploring relevant code
- Make minimal, targeted changes to fix the issue
- Run tests to verify your fix works
- Use `finish` when you're confident the fix is correct"""


class FleetorSweEnvWrapper(AgenticEnvToolMixin):
    """ARES-compatible SWE-bench environment using PaaS sandbox.

    Implements the env interface expected by UnifiedAgenticEnvWrapper:
    - Manages task loading from SWE-bench jsonl
    - Creates PaaS sandboxes for code execution
    - Returns gym-style (obs, reward, done, info) from step()
    """

    def __init__(self, config: FleetorSweEnvConfig):
        self.config = config
        self.name = config.name

        # Task management
        self._tasks: List[Dict] = []
        self._task_idx = 0
        self.current_task: Optional[Dict] = None

        # Environment state
        self.done = False
        self.step_count = 0
        self._obs = ""
        self._info: Dict[str, Any] = {}
        self._reward = 0.0
        self._graded = False

        # Sandbox instance
        self._sandbox = None

        # Init message (set after reset)
        self._init_message: List[Dict] = []

        # Load tasks
        if config.task_file and os.path.exists(config.task_file):
            self._tasks = self._load_tasks(config.task_file)
            logger.info(f"[FleetorSweEnv] Loaded {len(self._tasks)} tasks from {config.task_file}")
        else:
            logger.warning(f"[FleetorSweEnv] Task file not found: {config.task_file}")

        # Properties used by EsManager
        self.env_id = 0
        self.env_group_id = 0
        self.env_config_uuid = config.env_config_uuid
        self.task_idx = -1
        self.is_remote = False

    def _load_tasks(self, task_file: str) -> List[Dict]:
        """Load SWE-bench tasks from jsonl file."""
        tasks = []
        with open(task_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    tasks.append(json.loads(line))
        return tasks

    @property
    def init_message(self) -> List[Dict]:
        """Initial conversation messages (system + user problem statement)."""
        return self._init_message

    def reset(self, seed: Optional[int] = None, task_idx: Optional[int] = None, **kwargs) -> str:
        """Reset env: select task, create sandbox, return initial observation.

        Args:
            seed: Random seed for task selection
            task_idx: Specific task index (used by EsManager)

        Returns:
            Initial observation (problem statement)
        """
        if seed is not None:
            random.seed(seed)

        # Select task
        if task_idx is not None:
            self._task_idx = task_idx
        elif self._tasks:
            self._task_idx = random.randint(0, len(self._tasks) - 1)

        self.task_idx = self._task_idx

        if self._tasks:
            self.current_task = self._tasks[self._task_idx]
        else:
            self.current_task = kwargs.get('task', {})

        # Reset state
        self.done = False
        self.step_count = 0
        self._reward = 0.0
        self._graded = False  # whether reward has been computed for this episode

        # Close previous sandbox if any
        self._close_sandbox()

        # Get problem statement
        problem_statement = self.current_task.get('problem_statement', '')
        instance_id = self.current_task.get('instance_id', 'unknown')

        # Build init message for prompt construction. For R2E-Gym alignment, use
        # the verbatim R2E-Gym instance prompt; the system prompt is selected by
        # workflow (single task prompt vs branch coordinator prompt) via the mixin.
        if self.config.tool_set == "r2egym":
            from fleetor.env.swe.r2egym_prompts import get_instance_prompt

            self._init_message = [
                {"role": "system", "content": self.resolve_system_prompt()},
                {
                    "role": "user",
                    "content": get_instance_prompt(
                        problem_statement, variant=self.config.prompt_variant
                    ),
                },
            ]
        else:
            self._init_message = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Please fix the following issue:\n\n{problem_statement}"},
            ]

        self._obs = problem_statement
        self._info = {
            "task_idx": self._task_idx,
            "instance_id": instance_id,
            "max_steps": self.config.max_steps,
        }

        logger.info(
            f"[FleetorSweEnv] Reset: task_idx={self._task_idx}, "
            f"instance_id={instance_id}, problem_len={len(problem_statement)}"
        )

        return self._obs

    def _ensure_sandbox(self):
        """Lazily create the PaaS sandbox on first tool execution."""
        if self._sandbox is not None:
            return

        from fleetor.sandbox.paas_sandbox import PaasSandbox

        instance_id = self.current_task.get('instance_id', 'unknown')
        self._sandbox = PaasSandbox(
            instance_id=instance_id,
            application_token=self.config.application_token or os.environ.get("SANDBOX_PAAS_APPLICATION_TOKEN", ""),
            cluster_id=self.config.cluster_id or os.environ.get("SANDBOX_PAAS_CLUSTER_ID", ""),
            job_id=self.config.job_id or os.environ.get("SANDBOX_PAAS_JOB_ID", ""),
            data_path=self.config.data_path or self.config.task_file,
            max_alive_time=self.config.max_alive_time,
            reward_mode=self.config.reward_mode,
        )
        self._sandbox.start()
        logger.info(f"[FleetorSweEnv] Sandbox created for {instance_id}")

    def step(self, action) -> tuple:
        """Execute one action step.

        Args:
            action: Action object with .name and .kwargs attributes

        Returns:
            (observation, reward, done, info)
        """
        if self.done:
            return self._obs, 0.0, True, self._info

        self.step_count += 1

        # Check step limit
        if self.step_count >= self.config.max_steps:
            self.done = True
            self._info["finish_reason"] = "max_steps"
            # Run tests for final reward
            reward = self._compute_reward()
            return f"Max steps ({self.config.max_steps}) reached.", reward, True, self._info

        # Ensure sandbox is running
        try:
            self._ensure_sandbox()
        except Exception as e:
            logger.error(f"[FleetorSweEnv] Failed to create sandbox: {e}")
            return f"ERROR: Failed to create sandbox: {e}", 0.0, False, self._info

        action_name = action.name if hasattr(action, 'name') else action.get('name', '')
        action_kwargs = action.kwargs if hasattr(action, 'kwargs') else action.get('kwargs', {})

        if self.config.tool_set == "r2egym":
            return self._step_r2egym(action_name, action_kwargs)

        try:
            if action_name == "bash":
                cmd = action_kwargs.get("command", "")
                result = self._sandbox.execute(cmd)
                obs = result.output[:10000] if result.output else "(no output)"
                if result.timed_out:
                    obs = f"Command timed out.\n{obs}"

            elif action_name == "write_file":
                path = action_kwargs.get("path", "")
                content = action_kwargs.get("content", "")
                result = self._sandbox.write_file(path, content)
                obs = f"File written to {path}" if result.exit_code == 0 else f"Error writing file: {result.output}"

            elif action_name == "finish":
                self.done = True
                self._info["finish_reason"] = "agent_finish"
                reward = self._compute_reward()
                self._reward = reward
                obs = f"Submitted. Test result: {'PASS' if reward > 0 else 'FAIL'}"
                return obs, reward, True, self._info

            elif action_name == "branch":
                # Branch is handled by FleetorAgent/BranchHarness, not the env
                # This should not normally be called on the env directly
                instruction = action_kwargs.get("instruction", "")
                obs = f"Branch created with instruction: {instruction[:200]}"

            else:
                obs = f"Unknown tool: {action_name}. Available: bash, write_file, finish"

            self._obs = obs
            return obs, 0.0, False, self._info

        except Exception as e:
            logger.error(f"[FleetorSweEnv] step error: {e}")
            obs = f"ERROR: {str(e)[:500]}"
            self._obs = obs
            return obs, 0.0, False, self._info

    def _step_r2egym(self, action_name: str, action_kwargs: Dict[str, Any]) -> tuple:
        """Execute an R2E-Gym tool call (search/file_editor/execute_bash/finish).

        Mirrors R2E-Gym ``Action.to_bashcmd`` → run-in-sandbox. ``branch`` is
        handled by the BranchHarness/FleetorAgent layer (not the env). ``finish``
        finalizes the episode and triggers the swebench-official reward.
        """
        from fleetor.env.swe.r2egym_tools import (
            FINISH_TOOL_NAMES,
            tool_call_to_bashcmd,
        )

        try:
            if action_name and action_name.lower() in FINISH_TOOL_NAMES:
                self.done = True
                self._info["finish_reason"] = "agent_finish"
                reward = self._compute_reward()
                self._reward = reward
                obs = f"Submitted. Test result: {'PASS' if reward > 0 else 'FAIL'}"
                return obs, reward, True, self._info

            if action_name == "branch":
                # Branch is handled by FleetorAgent/BranchHarness, not the env.
                instruction = action_kwargs.get("instruction", "")
                obs = f"Branch created with instruction: {instruction[:200]}"
                self._obs = obs
                return obs + self._budget_suffix(), 0.0, False, self._info

            bashcmd = tool_call_to_bashcmd(action_name, action_kwargs)
            if not bashcmd:
                obs = (
                    f"Unknown tool: {action_name}. "
                    "Available: search, file_editor, execute_bash, finish"
                )
                self._obs = obs
                return obs + self._budget_suffix(), 0.0, False, self._info

            result = self._sandbox.execute(bashcmd)
            obs = result.output[:10000] if result.output else "(no output)"
            if result.timed_out:
                obs = f"Command timed out.\n{obs}"
            self._obs = obs
            return obs + self._budget_suffix(), 0.0, False, self._info

        except Exception as e:
            logger.error(f"[FleetorSweEnv] R2E step error: {e}")
            obs = f"ERROR: {str(e)[:500]}"
            self._obs = obs
            return obs + self._budget_suffix(), 0.0, False, self._info

    def _budget_suffix(self) -> str:
        """Per-step budget message, verbatim from R2E-Gym (agent.py:394-402).

        Mirrors eval's PaasSandboxAdapter._budget_suffix so the training (single)
        rollout sees the exact same "Steps Remaining / submit NOW" nudges as eval.
        """
        remaining = self.config.max_steps_soft - self.step_count
        if remaining > 0:
            return f"\nSteps Remaining: {remaining}"
        return (
            "\nYou have reached the maximum number of steps. "
            "Please submit your answer NOW."
        )

    def _compute_reward(self) -> float:
        """Compute reward by running tests (idempotent).

        Mirrors eval's PaasSandboxAdapter.get_reward: the official swebench
        grading runs at most once per episode. All termination paths (agent
        finish, max_steps hard cap, and the harness synthetic finish on
        truncation) funnel through here, so the ``_graded`` guard prevents a
        double ``/run_tests.sh`` if more than one fires.
        """
        if self._graded:
            return self._reward
        if self._sandbox is None:
            logger.warning("[FleetorSweEnv] Cannot compute reward: no sandbox")
            self._graded = True
            self._reward = 0.0
            return 0.0

        try:
            self._reward = self._sandbox.calculate_reward()
            logger.info(f"[FleetorSweEnv] Reward: {self._reward}")
        except Exception as e:
            logger.error(f"[FleetorSweEnv] Reward computation failed: {e}")
            self._reward = 0.0
        self._graded = True
        return self._reward

    def _close_sandbox(self):
        """Close and cleanup the sandbox."""
        if self._sandbox is not None:
            try:
                self._sandbox.stop()
            except Exception as e:
                logger.warning(f"[FleetorSweEnv] Stop sandbox error: {e}")
            self._sandbox = None

    def _base_tools(self) -> List[Dict]:
        """The full SWE working toolset (r2egym fn-calling or legacy)."""
        if self.config.tool_set == "r2egym":
            from fleetor.env.swe.r2egym_tools import R2EGYM_TOOLS_INFO

            return list(R2EGYM_TOOLS_INFO)
        return list(SWE_TOOLS_INFO)

    # --- AgenticEnvToolMixin hooks ---------------------------------------
    def _single_tools(self) -> List[Dict]:
        # Single agent does everything: full working toolset (incl. finish).
        return self._base_tools()

    def _branch_main_tools(self) -> List[Dict]:
        # Coordinator: full toolset + branch tool. (BranchHarness with
        # orchestrator_only_plan restricts to branch/finish at runtime, but keeps the
        # full list in _all_tools_info to derive sub-agent tools — see branch_harness.)
        return self._base_tools() + [BRANCH_TOOL]

    def _sub_agent_tools(self) -> List[Dict]:
        # Branch sub-agents: full working toolset WITHOUT coordinator-only tools.
        return [
            t for t in self._base_tools()
            if t.get("function", {}).get("name") not in ("branch", "finish", "submit")
        ]

    def _single_system_prompt(self) -> str:
        from fleetor.env.swe.r2egym_prompts import get_system_prompt
        return get_system_prompt(self.config.prompt_variant)

    def _coordinator_system_prompt(self) -> str:
        from fleetor.env.swe.r2egym_prompts import get_coordinator_system_prompt
        return get_coordinator_system_prompt()

    def get_tools_info(self) -> List[Dict]:
        """Main-agent tools, by workflow (single = full toolset; branch = + branch tool)."""
        return self.resolve_tools_info()

    def get_sub_agent_tools_info(self) -> List[Dict]:
        """Branch sub-agent tools (full working toolset minus branch/finish)."""
        return self.resolve_sub_agent_tools_info()

    def get_tasks_num(self) -> int:
        """Get number of available tasks."""
        return len(self._tasks)

    def render(self, mode: str = "human") -> str:
        """Render current observation."""
        return self._obs

    def close(self):
        """Close the environment."""
        self._close_sandbox()

    @property
    def reward(self) -> float:
        """Last computed reward."""
        return self._reward

    @property
    def finished(self) -> bool:
        """Whether the episode is done."""
        return self.done

    def save_orcherstrator_state(self) -> Dict:
        """Save state for ARES orchestrator checkpointing."""
        return {
            "task_idx": self._task_idx,
            "step_count": self.step_count,
            "done": self.done,
        }

    def restore_orcherstrator_state(self, sd: Dict):
        """Restore state from checkpoint."""
        self._task_idx = sd.get("task_idx", 0)
        self.step_count = sd.get("step_count", 0)
        self.done = sd.get("done", False)
