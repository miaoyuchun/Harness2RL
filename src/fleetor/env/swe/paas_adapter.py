"""PaaS Sandbox Adapter - wraps PaasSandbox as BaseEnvAdapter for SWE-bench.

Two tool sets are selectable via ``tool_set`` (default ``"r2egym"``):

- ``"r2egym"``: expose the exact R2E-Gym fn-calling toolset
  (``search``/``file_editor``/``execute_bash``/``finish``) and execute each call
  by translating it into the in-sandbox CLI command via
  ``tool_call_to_bashcmd`` (R2E-Gym ``Action.to_bashcmd`` port). ``reset`` also
  returns the R2E-Gym system prompt and renders the instance prompt into the
  observation so the harness sees benchmark-aligned prompts.
- ``"legacy"``: keep fleetor's original 8 custom tools (``read_file`` etc.) and
  the plain problem statement as observation, for backward compatibility.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fleetor.env.base_adapter import BaseEnvAdapter
from fleetor.env.agentic_env_mixin import AgenticEnvToolMixin
from fleetor.harness.common.base import EnvResult, ToolCall

logger = logging.getLogger(__name__)

# Tool definitions for SWE-bench environment (OpenAI function format)
SWE_TOOLS_INFO = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file at the given path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file at the given path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute",
            "description": "Execute a shell command in the sandbox.",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
                "required": ["cmd"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search for a pattern in the codebase using grep.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "default": "/testbed"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List directory contents.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "default": "/testbed"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the test suite to verify the fix.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_diff",
            "description": "Get the git diff of all changes made.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Submit the current changes as the final solution.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string", "description": "Optional summary"},
                },
                "required": [],
            },
        },
    },
]


class PaasSandboxAdapter(AgenticEnvToolMixin, BaseEnvAdapter):
    """Adapts PaasSandbox for use with BaseHarness interface.

    Wraps the existing fleetor PaasSandbox to provide:
    - reset() with problem statement from SWE-bench dataset
    - step() executing tool calls via remote sandbox
    - Reward from test execution
    """

    def __init__(
        self,
        instance_id: str,
        dataset_name: str = "princeton-nlp/SWE-bench_Verified",
        testbed_root: str = "./testbeds",
        application_token: str = "",
        cluster_id: str = "",
        job_id: str = "",
        data_path: str = "",
        max_alive_time: int = 7200,
        tool_set: str = "r2egym",
        reward_mode: str = "swebench",
        prompt_variant: str = "fn_calling",
        max_steps_soft: int = 40,
        workflow: Optional[str] = None,
    ):
        self.instance_id = instance_id
        self.dataset_name = dataset_name
        self.testbed_root = testbed_root
        self.application_token = application_token
        self.cluster_id = cluster_id
        self.job_id = job_id
        self.data_path = data_path
        self.max_alive_time = max_alive_time
        # "r2egym" (default, R2E-Gym-aligned) or "legacy" (original 8 tools).
        self.tool_set = tool_set
        # "swebench" (default, official grading) or "legacy" (regex grading).
        self.reward_mode = reward_mode
        # R2E-Gym prompt variant: "fn_calling" or "non_fn_calling".
        self.prompt_variant = prompt_variant
        # Workflow string (e.g. "code_branch"). When it contains 'branch' the main
        # agent is a pure coordinator -> use the coordinator system prompt + expose
        # sub-agent tools, mirroring the training env (ares_swe_env).
        self.workflow = workflow
        # R2E-Gym soft step budget: once exceeded, every observation tells the
        # model to "submit NOW" (mirrors R2E-Gym agent.py:394-402). The hard cap
        # is enforced separately by the orchestrator/harness max_turn.
        self.max_steps_soft = max_steps_soft

        self.sandbox = None
        self._done = False
        self._reward = 0.0
        self._graded = False  # whether reward has been computed for this episode
        self._problem_statement = ""
        self._step_count = 0

    def reset(self, instance_id: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """Create sandbox and return the (aligned) problem statement + prompts."""
        from fleetor.sandbox.paas_sandbox import PaasSandbox

        iid = instance_id or self.instance_id
        self.sandbox = PaasSandbox(
            instance_id=iid,
            dataset_name=self.dataset_name,
            testbed_root=self.testbed_root,
            application_token=self.application_token,
            cluster_id=self.cluster_id,
            job_id=self.job_id,
            data_path=self.data_path,
            max_alive_time=self.max_alive_time,
            reward_mode=self.reward_mode,
        )
        self._problem_statement = self.sandbox.start()
        self._done = False
        self._reward = 0.0
        self._graded = False
        self._step_count = 0

        result: Dict[str, Any] = {
            "tools_info": self.get_tools_info(),
            "info": {
                "instance_id": iid,
                "session_id": getattr(self.sandbox, "session_id", ""),
            },
        }

        if self.tool_set == "r2egym":
            # R2E-Gym instance prompt; system prompt selected by workflow (single
            # task prompt vs branch coordinator prompt) via the mixin.
            from fleetor.env.swe.r2egym_prompts import get_instance_prompt

            result["observation"] = get_instance_prompt(
                self._problem_statement, variant=self.prompt_variant
            )
            result["system_prompt"] = self.resolve_system_prompt()
            if self.is_branch_workflow():
                result["sub_agent_tools_info"] = self.get_sub_agent_tools_info()
        else:
            result["observation"] = self._problem_statement

        return result

    def step(self, tool_calls: List[ToolCall]) -> List[EnvResult]:
        """Execute tool calls in sandbox."""
        results = []
        for tc in tool_calls:
            self._step_count += 1
            result = self._execute_tool(tc.tool_name, tc.arguments)
            # R2E-Gym appends a per-step budget line to every (non-terminal)
            # observation so the model knows when to wrap up and submit.
            if not result.done:
                result.observation = (result.observation or "") + self._budget_suffix()
            results.append(result)
        return results

    def _budget_suffix(self) -> str:
        """Per-step budget message, verbatim from R2E-Gym (agent.py:394-402)."""
        remaining = self.max_steps_soft - self._step_count
        if remaining > 0:
            return f"\nSteps Remaining: {remaining}"
        return (
            "\nYou have reached the maximum number of steps. "
            "Please submit your answer NOW."
        )

    def _execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> EnvResult:
        """Execute a single tool in the sandbox."""
        if self.sandbox is None:
            return EnvResult(observation="ERROR: Sandbox not initialized", done=True)

        if self.tool_set == "r2egym":
            return self._execute_tool_r2egym(tool_name, arguments)

        try:
            if tool_name == "read_file":
                path = arguments.get("path", "")
                result = self.sandbox.execute(f"cat {path}")
                return EnvResult(observation=result.output[:10000])

            elif tool_name == "write_file":
                path = arguments.get("path", "")
                content = arguments.get("content", "")
                # Write via heredoc
                escaped = content.replace("'", "'\\''")
                cmd = f"cat > {path} << 'FLEETOR_EOF'\n{escaped}\nFLEETOR_EOF"
                result = self.sandbox.execute(cmd)
                obs = f"File written to {path}" if result.exit_code == 0 else result.output
                return EnvResult(observation=obs)

            elif tool_name == "execute":
                cmd = arguments.get("cmd", "")
                result = self.sandbox.execute(cmd)
                return EnvResult(observation=result.output[:10000])

            elif tool_name == "search":
                pattern = arguments.get("pattern", "")
                path = arguments.get("path", "/testbed")
                cmd = f"grep -rn '{pattern}' {path} --include='*.py' 2>/dev/null | head -50"
                result = self.sandbox.execute(cmd)
                return EnvResult(observation=result.output[:5000])

            elif tool_name == "list_dir":
                path = arguments.get("path", "/testbed")
                result = self.sandbox.execute(f"ls -la {path}")
                return EnvResult(observation=result.output[:5000])

            elif tool_name == "run_tests":
                result = self.sandbox.run_tests()
                # Return test output for agent to see, but don't set final reward yet
                # (intermediate run_tests gives no reward - only finish does)
                return EnvResult(observation=result.output[:10000], reward=0.0)

            elif tool_name == "get_diff":
                result = self.sandbox.execute("cd /testbed && git diff")
                return EnvResult(observation=result.output[:10000])

            elif tool_name in ("finish", "submit"):
                # Use strict SWE-bench evaluation: check FAIL_TO_PASS and PASS_TO_PASS
                reward = self.sandbox.calculate_reward()
                self._reward = reward
                self._done = True
                self._graded = True
                return EnvResult(
                    observation=f"Submitted. Test result: {'PASS' if reward > 0 else 'FAIL'}",
                    reward=reward,
                    done=True,
                )

            else:
                return EnvResult(observation=f"Unknown tool: {tool_name}")

        except Exception as e:
            logger.error(f"[PaasAdapter] Tool {tool_name} error: {e}")
            return EnvResult(observation=f"ERROR: {str(e)[:500]}")

    def _execute_tool_r2egym(
        self, tool_name: str, arguments: Dict[str, Any]
    ) -> EnvResult:
        """Execute an R2E-Gym tool call (search/file_editor/execute_bash/finish).

        Mirrors R2E-Gym ``Action.to_bashcmd`` → run-in-sandbox: every non-finish
        call is translated into the exact in-sandbox CLI invocation (the tool
        executables live at ``/usr/local/bin`` in the SWE-bench image, on PATH)
        and run via ``sandbox.execute``. ``finish`` finalizes and triggers the
        swebench-official reward.
        """
        from fleetor.env.swe.r2egym_tools import (
            FINISH_TOOL_NAMES,
            tool_call_to_bashcmd,
        )

        try:
            if tool_name and tool_name.lower() in FINISH_TOOL_NAMES:
                reward = self.sandbox.calculate_reward()
                self._reward = reward
                self._done = True
                self._graded = True
                return EnvResult(
                    observation=f"Submitted. Test result: {'PASS' if reward > 0 else 'FAIL'}",
                    reward=reward,
                    done=True,
                )

            bashcmd = tool_call_to_bashcmd(tool_name, arguments)
            if not bashcmd:
                return EnvResult(observation=f"Unknown tool: {tool_name}")

            result = self.sandbox.execute(bashcmd)
            return EnvResult(observation=result.output[:10000])

        except Exception as e:
            logger.error(f"[PaasAdapter] R2E tool {tool_name} error: {e}")
            return EnvResult(observation=f"ERROR: {str(e)[:500]}")

    def close(self) -> None:
        if self.sandbox:
            try:
                self.sandbox.stop()
            except Exception as e:
                logger.warning(f"[PaasAdapter] Stop error: {e}")
            self.sandbox = None

    def _base_tools(self) -> List[Dict[str, Any]]:
        if self.tool_set == "r2egym":
            from fleetor.env.swe.r2egym_tools import R2EGYM_TOOLS_INFO

            return list(R2EGYM_TOOLS_INFO)
        return list(SWE_TOOLS_INFO)

    # --- AgenticEnvToolMixin hooks ---------------------------------------
    # The adapter reads self.workflow (not self.config.workflow); override accordingly.
    def is_branch_workflow(self) -> bool:
        return bool(self.workflow and "branch" in self.workflow)

    def _single_tools(self) -> List[Dict[str, Any]]:
        return self._base_tools()

    def _branch_main_tools(self) -> List[Dict[str, Any]]:
        # Eval adds branch/finish/return on the harness side (build_harness), so the
        # env's main toolset is the same base set; the harness injects the branch tool.
        return self._base_tools()

    def _sub_agent_tools(self) -> List[Dict[str, Any]]:
        return [
            t for t in self._base_tools()
            if t.get("function", {}).get("name") not in ("branch", "finish", "submit")
        ]

    def _single_system_prompt(self) -> str:
        from fleetor.env.swe.r2egym_prompts import get_system_prompt
        return get_system_prompt(variant=self.prompt_variant)

    def _coordinator_system_prompt(self) -> str:
        from fleetor.env.swe.r2egym_prompts import get_coordinator_system_prompt
        return get_coordinator_system_prompt()

    def get_tools_info(self) -> List[Dict[str, Any]]:
        return self._base_tools()

    def get_sub_agent_tools_info(self) -> List[Dict[str, Any]]:
        """Tools for branch sub-agents — full toolset minus coordinator-only tools."""
        return self._sub_agent_tools()

    def get_reward(self) -> float:
        """Final episode reward (R2E-Gym-aligned).

        Called by the orchestrator at episode end. If the agent never called
        finish/submit (e.g. the episode hit max_turn / token limit), we still run
        the official grading once against the container's *current* state — this
        matches R2E-Gym, where the reward is computed on loop exit regardless of
        whether the agent submitted. Already-graded episodes (the finish path)
        return the cached reward without re-running tests.
        """
        if not self._graded and self.sandbox is not None:
            try:
                self._reward = self.sandbox.calculate_reward()
            except Exception as e:
                logger.warning(f"[PaasAdapter] final grading failed: {e}")
                self._reward = 0.0
            self._graded = True
        return self._reward

    def get_diff(self) -> str:
        if self.sandbox:
            result = self.sandbox.execute("cd /testbed && git diff")
            return result.output
        return ""

    @property
    def is_done(self) -> bool:
        return self._done
