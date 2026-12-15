"""AgenticEnvToolMixin - shared single/branch tool + prompt switching for envs.

Both the SWE env (``ares_swe_env`` / ``paas_adapter``) and the deep-research env
(``ares_deepsearch_env`` / ``native_adapter``) support two harness modes selected by
``config.workflow``:

  - **single**  (workflow does NOT contain 'branch'): one agent has the full working
    toolset (e.g. search/file_editor/execute_bash + finish) and a plain task prompt.
  - **branch**  (workflow contains 'branch'): the main agent is a pure COORDINATOR
    (tools = branch + finish, a coordinator/delegation prompt); sub-agents get the
    working toolset (+ a ``return`` tool the BranchHarness appends).

This mixin factors out the by-workflow selection so each env only declares its tool
lists and two prompts. It is stateless — it reads ``self.config.workflow`` and calls
the subclass hooks below. Adding a new agentic env then needs only those hooks, not a
re-implementation of the switching logic.

Subclasses MUST provide:
    _single_tools()            -> List[Dict]   # single-mode main-agent tools (incl finish)
    _branch_main_tools()       -> List[Dict]   # coordinator tools (branch + finish)
    _sub_agent_tools()         -> List[Dict]   # branch sub-agent tools (no branch/finish)
    _single_system_prompt()    -> str          # single-mode system prompt
    _coordinator_system_prompt() -> str        # branch coordinator system prompt
"""

from __future__ import annotations

from typing import Any, Dict, List


class AgenticEnvToolMixin:
    """Mixin that resolves tools/prompt by ``self.config.workflow``."""

    # --- subclass hooks (override all seven) -------------------------------
    def _single_tools(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def _branch_main_tools(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def _sub_agent_tools(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def _single_system_prompt(self) -> str:
        raise NotImplementedError

    def _coordinator_system_prompt(self) -> str:
        raise NotImplementedError

    def _single_user_prompt(self, observation: str) -> str:
        return observation

    def _coordinator_user_prompt(self, observation: str) -> str:
        return observation

    # --- resolved API used by the env ------------------------------------
    def is_branch_workflow(self) -> bool:
        """True when the configured workflow runs the branch (coordinator) harness."""
        workflow = getattr(self.config, "workflow", None)
        return bool(workflow and "branch" in workflow)

    def resolve_tools_info(self) -> List[Dict[str, Any]]:
        """Main-agent tools: coordinator (branch+finish) in branch mode, else the
        full single-agent working toolset."""
        return self._branch_main_tools() if self.is_branch_workflow() else self._single_tools()

    def resolve_sub_agent_tools_info(self) -> List[Dict[str, Any]]:
        """Tools for branch sub-agents (the agents that do the real work)."""
        return self._sub_agent_tools()

    def resolve_system_prompt(self) -> str:
        """Coordinator prompt in branch mode, else the single-agent prompt."""
        return self._coordinator_system_prompt() if self.is_branch_workflow() else self._single_system_prompt()

    def resolve_user_prompt(self, observation: str) -> str:
        """Render the workflow-specific user prompt around an observation."""
        if self.is_branch_workflow():
            return self._coordinator_user_prompt(observation)
        return self._single_user_prompt(observation)

    def build_init_message(self, observation: str) -> List[Dict[str, str]]:
        """Standard ``[system, user]`` init message with the by-workflow system prompt."""
        return [
            {"role": "system", "content": self.resolve_system_prompt()},
            {"role": "user", "content": self.resolve_user_prompt(observation)},
        ]
