"""BranchHarness - ARES_MA branch pattern implementation.

Main agent spawns sub-agents via `branch` tool. Sub-agents share the environment,
execute independently, and return results via `return` tool.

Architecture: Orchestration logic is separated from LLM I/O via pluggable backends.
- VLLMTensorBackend: training mode (tensor-level token tracking)
- ChatAPIBackend: API debugging (pure message-level, no tokenizer)
- VLLMAPIBackend: vLLM API debugging (tokenizer for template, no GPU)
"""

from __future__ import annotations

import copy
import json
import logging
import re
from collections import Counter
from itertools import groupby
from typing import Any, Dict, List, Optional, Tuple

import torch

from fleetor.agent.agent import Agent, AgentConfig
from fleetor.compression.context_manager import build_context_manager
from fleetor.harness.common.backend import AgentState, LLMBackend, ParsedLLMOutput, create_backend
from fleetor.harness.common.backend.base import estimate_input_tokens
from fleetor.harness.common.base import BaseHarness, EnvResult, ScheduleStatus, ToolCall, ToolsRequest
from fleetor.harness.common.branch_utils import format_tool_call_parse_error
from fleetor.harness.branch.branch_config import BranchHarnessConfig
from fleetor.harness.branch.ares_0330_prompts import (
    BRANCH_MESSAGE_CODE,
    BRANCH_SYSTEM_CODE,
    SUMMARY_PROMPT_CODE,
)
from fleetor.harness.branch.deepsearch_current import (
    DEEPSEARCH_SUBAGENT_SYSTEM_PROMPT,
    DEEPSEARCH_SUBAGENT_USER_PROMPT,
    DEEPSEARCH_SUMMARY_PROMPT,
)
from fleetor.harness.branch.branch_sub_agent import BranchSubAgent, SubAgentConfig
from fleetor.memory.store import MemoryConfig, MemoryStore

logger = logging.getLogger(__name__)


class BranchHarness(BaseHarness):
    """Multi-agent harness using the ARES branch pattern.

    Main agent acts as coordinator. It delegates tasks to sub-agents via
    the `branch` tool. Sub-agents execute independently and return results.

    The harness delegates all LLM I/O operations (encoding, decoding, token tracking)
    to a pluggable backend, keeping orchestration logic backend-agnostic.
    """

    def __init__(self, config: BranchHarnessConfig, backend: Optional[LLMBackend] = None):
        self.config = config
        if config.train_agent_type not in {"all", "main", "sub"}:
            raise ValueError("train_agent_type must be all, main or sub")
        if config.train_agent_type == "sub" and not config.train_sub_agent:
            raise ValueError("train_agent_type=sub requires train_sub_agent=True")
        if config.workflow == "search_branch" and (
            not getattr(config, "ares_0330_strict", False)
            or not config.orchestrator_only_plan
        ):
            raise ValueError(
                "search_branch requires ares_0330_strict=True and "
                "orchestrator_only_plan=True"
            )
        self._status = ScheduleStatus.WAITING

        # Create backend from config or explicit parameter
        if backend is not None:
            self.backend = backend
        else:
            self.backend = create_backend(
                backend_type=getattr(config, "backend_type", "vllm_tensor"),
                model=getattr(config, "model", ""),
                base_url=getattr(config, "base_url", ""),
            )

        # Main agent state lives on self.main_agent (built in reset()).
        self.tokenizer = None
        self.tools_info: List[Dict] = []
        self.prompt: Dict[str, Any] = {}

        # Main agent (built in reset()); context/memory default to off.
        self.main_agent: Optional[Agent] = None
        self._memory_store = MemoryStore(config.memory or MemoryConfig())

        # State
        self._pending_tool_call_id: Optional[str] = None  # for main agent env tool responses

        # Sub-agent management
        self.sub_agents: Dict[str, BranchSubAgent] = {}
        self.subagents: List[str] = []  # ordered list of agent names
        self.subagent_tasks: Dict[str, str] = {}
        self.subagent_queue: List[str] = []
        self.max_queue_depth = 0
        self.active_branches: List[str] = []
        self.active_branch: Optional[str] = None
        self.branch_returns: Dict[str, str] = {}
        self._branch_call_ids: Dict[str, str] = {}  # agent_name → original tool_call_id
        self.subagent_call_token_spans: Dict[str, Dict[str, Any]] = {}
        self._pending_branch_call_spans: List[Dict[str, Any]] = []
        self._branch_reject_count = 0
        self._branch_round_count = 0
        self._branch_return_compactions = 0
        self._llm_error_count = 0
        self._subagent_orchestrator_step_limit: Optional[int] = None
        self._cancelled_subagents = set()
        self._environment_done_source: Optional[str] = None
        self._max_parallel_branches = 0

        self._branch_rejection_reasons: Counter = Counter()
        self._finish_reject_count = 0

        # DeepSearch has one retained prompt profile; code_branch stays shared.
        if config.workflow == "search_branch":
            self.branch_system_prompt = DEEPSEARCH_SUBAGENT_SYSTEM_PROMPT
            self.branch_prompt_template = DEEPSEARCH_SUBAGENT_USER_PROMPT
            self.summary_prompt = DEEPSEARCH_SUMMARY_PROMPT
        else:
            self.branch_system_prompt = BRANCH_SYSTEM_CODE
            self.branch_prompt_template = BRANCH_MESSAGE_CODE
            self.summary_prompt = SUMMARY_PROMPT_CODE

    @property
    def schedule_status(self) -> ScheduleStatus:
        return self._status

    # ---- delegating views onto the main agent (keep prior attribute names) ----
    @property
    def state(self) -> Optional[AgentState]:
        return self.main_agent.state if self.main_agent else None

    @property
    def turn_count(self) -> int:
        return self.main_agent.turn_count if self.main_agent else 0

    @property
    def reward(self) -> List[float]:
        return self.main_agent.reward if self.main_agent else []

    @property
    def completed(self) -> bool:
        return self.main_agent.completed if self.main_agent else False

    def reset(
        self,
        prompt: Dict[str, Any],
        tokenizer: Any,
        tools_info: List[Dict[str, Any]],
    ) -> None:
        """Initialize with task prompt and tools."""
        # A harness instance is reused across dataset examples. Episode-local
        # coordinator and branch state must never leak into the next example.
        self._pending_tool_call_id = None
        self.sub_agents = {}
        self.subagents = []
        self.subagent_tasks = {}
        self.subagent_queue = []
        self.max_queue_depth = 0
        self.active_branches = []
        self.active_branch = None
        self.branch_returns = {}
        self._branch_call_ids = {}
        self.subagent_call_token_spans = {}
        self._pending_branch_call_spans = []
        self.tokenizer = tokenizer
        self.prompt = prompt
        self.tools_info = copy.deepcopy(tools_info)
        self._branch_round_count = 0
        self._branch_reject_count = 0
        self._branch_return_compactions = 0
        self._llm_error_count = 0
        self._cancelled_subagents = set()
        self._environment_done_source = None
        self._max_parallel_branches = 0
        self._branch_rejection_reasons = Counter()
        self._finish_reject_count = 0
        orchestrator_limits = prompt.get("orchestrator_step_limits") or {}
        self._subagent_orchestrator_step_limit = orchestrator_limits.get(
            "subagent"
        )

        # Store sub-agent tools if provided by env (e.g., deep research)
        # These override the default tool derivation in _spawn_sub_agent
        self._sub_agent_tools_info = prompt.get("sub_agent_tools_info", None)

        # Configure backend with tokenizer if needed
        if self.backend.requires_tokenizer and tokenizer:
            if hasattr(self.backend, "set_tokenizer"):
                self.backend.set_tokenizer(tokenizer)

        # Fresh memory store + main agent for this episode.
        self._memory_store = MemoryStore(self.config.memory or MemoryConfig())
        self.main_agent = Agent(
            agent_id="main",
            backend=self.backend,
            config=AgentConfig(
                max_tokens=self.config.max_tokens,
                max_seq_len=self.config.max_seq_len,
                max_turn=self.config.max_turn,
                enable_thinking=self.config.enable_thinking,
            ),
            role="main",
            tokenizer=tokenizer,
            context_manager=build_context_manager(self.config.context),
            memory_view=(self._memory_store.view("main")
                         if (self.config.memory and (self.config.memory.scratchpad
                             or self.config.memory.blackboard or self.config.memory.persist))
                         else None),
        )

        # Encode initial prompt
        if "input_ids" in prompt:
            # Pre-tokenized input (from ARES) — use directly as prompt_state
            self.main_agent.start_from_tokens(prompt["input_ids"])
        else:
            # Build from the env-provided workflow prompt.
            obs_text = prompt.get("user_prompt", prompt.get("observation", ""))
            system_msg = prompt.get("system_prompt", "You are a multi-agent coordinator.")
            chat = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": obs_text},
            ]
            self.main_agent.start_from_chat(chat, self.tools_info)

        # Inject `branch` tool into tools_info if not present
        self._ensure_branch_tool()

        # In orchestrator_only_plan mode, main agent only has branch + finish
        if self.config.orchestrator_only_plan:
            self._apply_orchestrator_only_tools()
        self._sync_main_tools()

        self._status = ScheduleStatus.WAITING
        logger.info(
            f"[BranchHarness] Reset | backend={type(self.backend).__name__} | "
            f"tools={[t['function']['name'] for t in self.tools_info]} | "
            f"workflow={self.config.workflow} | "
            f"orchestrator_only_plan={self.config.orchestrator_only_plan}"
        )

    def _ensure_branch_tool(self):
        """Add the branch tool definition if not already present."""
        has_branch = any(
            t.get("function", {}).get("name") == "branch" for t in self.tools_info
        )
        if not has_branch:
            branch_tool = {
                "type": "function",
                "function": {
                    "name": "branch",
                    "description": (
                        "Create a sub-agent to handle a specific sub-task. "
                        "The sub-agent will execute independently and return results."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "description": {
                                "type": "string",
                                "description": "Short name for the sub-agent task",
                            },
                            "prompt": {
                                "type": "string",
                                "description": "Detailed task instructions for the sub-agent",
                            },
                        },
                        "required": ["description", "prompt"],
                    },
                },
            }
            self.tools_info.append(branch_tool)

    def _apply_orchestrator_only_tools(self):
        """Restrict main agent to only branch + finish tools (pure coordinator)."""
        self._all_tools_info = list(self.tools_info)
        orchestrator_tool_names = {"branch", "finish"}
        self.tools_info = [
            t for t in self.tools_info
            if t.get("function", {}).get("name") in orchestrator_tool_names
        ]
        logger.info(
            f"[BranchHarness] orchestrator_only_plan: main tools restricted to "
            f"{[t['function']['name'] for t in self.tools_info]}"
        )

    def _ares_0330_strict(self) -> bool:
        return bool(getattr(self.config, "ares_0330_strict", False))

    def _deepsearch_active(self) -> bool:
        return self.config.workflow == "search_branch"


    def _sync_main_tools(self) -> None:
        """Keep the live backend request schema aligned with harness tools."""
        if self.main_agent is None:
            return
        tools = copy.deepcopy(self.tools_info)
        self.main_agent._tools_info = tools
        prompt_state = self.main_agent.state.prompt_state
        if isinstance(prompt_state, dict):
            prompt_state["tools_info"] = tools

    def _filter_unadvertised_main_calls(
        self,
        fn_calls: List[Dict],
    ) -> List[Dict]:
        """Reject Main calls absent from the live tool schema.

        Strict ARES historically forwarded any unknown function name to the
        environment. The coordinator-only profile must enforce its tool
        contract at execution time as well as in the prompt/API schema.
        """
        advertised = {
            tool.get("function", {}).get("name", "")
            for tool in self.tools_info
            if isinstance(tool, dict)
        }
        accepted: List[Dict] = []
        for call in fn_calls or []:
            if not isinstance(call, dict):
                continue
            function_name = str(call.get("function", "") or "")
            if function_name in advertised:
                accepted.append(call)
                continue
            call_id = str(call.get("id", "") or "")
            self._inject_observation(
                "[MAIN_TOOL_REJECTED:NOT_ADVERTISED] Main is a pure "
                f"coordinator and cannot call '{function_name or '<missing>'}'. "
                "Use branch to delegate research or finish to submit.",
                role="tool" if call_id else "user",
                tool_call_id=call_id or None,
            )
        return accepted


    def get_active_agents(self) -> List[str]:
        """Return IDs of agents needing inference."""
        agents = []
        if not self.completed and self._status == ScheduleStatus.WAITING:
            if self._ares_0330_strict() and self.active_branch:
                branch = self.sub_agents.get(self.active_branch)
                if branch is not None and not branch.completed:
                    agents.append(self.active_branch)
            elif self.active_branches:
                for name in self.active_branches:
                    if name in self.sub_agents and not self.sub_agents[name].completed:
                        agents.append(name)
            if not agents and not self.active_branch and not self.active_branches:
                agents.append("main")
        return agents

    def set_orchestrator_step_budget(
        self,
        agent_id: str,
        used_steps: int,
        max_steps: Optional[int],
    ) -> None:
        """Forward the scheduler's exact step budget to a branch sub-agent."""
        if self._ares_0330_strict():
            return
        if agent_id == "main":
            return
        sub_agent = self.sub_agents.get(agent_id)
        if sub_agent is not None and not sub_agent.completed:
            sub_agent.set_orchestrator_step_budget(used_steps, max_steps)

    def get_llm_input(self, agent_id: Optional[str] = None) -> Dict[str, Any]:
        """Get input for LLM generation.

        Args:
            agent_id: If specified, get input for this specific branch.
                     If None, returns input for the next available agent.
        """
        if self.completed:
            return {}
        # ARES 0330 has one active-agent pointer. Calls without an explicit
        # branch id (or calls labelled main by a legacy scheduler) still belong
        # to that branch until it returns.
        if self._ares_0330_strict() and self.active_branch:
            branch = self.sub_agents.get(self.active_branch)
            if branch is not None and not branch.completed:
                self._status = ScheduleStatus.GENERATING
                return branch.get_llm_input()

        # Direct routing to specific branch (used by FleetorSubAgent)
        if agent_id and agent_id != "main" and agent_id in self.sub_agents:
            if not self.sub_agents[agent_id].completed:
                return self.sub_agents[agent_id].get_llm_input()
            return {}

        # Route to active sub-agent if one exists (sequential fallback)
        if self.active_branches and not agent_id:
            for name in self.active_branches:
                if name in self.sub_agents and not self.sub_agents[name].completed:
                    self._status = ScheduleStatus.GENERATING
                    return self.sub_agents[name].get_llm_input()
            return {}

        # Main agent
        self._status = ScheduleStatus.GENERATING
        return self.main_agent.get_llm_input()

    def get_branch_status(self, branch_name: str) -> ScheduleStatus:
        """Get scheduling status of a specific branch."""
        if branch_name not in self.sub_agents:
            return ScheduleStatus.FINISHED
        sub = self.sub_agents[branch_name]
        if sub.completed:
            return ScheduleStatus.FINISHED
        if hasattr(sub, 'schedule_status'):
            return sub.schedule_status
        return ScheduleStatus.WAITING

    def is_branch_finished(self, branch_name: str) -> bool:
        """Check if a specific branch has completed."""
        if branch_name not in self.sub_agents:
            return True
        return self.sub_agents[branch_name].completed

    def get_sub_trajectory(self, branch_name: str) -> Dict[str, Any]:
        """Get trajectory for a specific branch sub-agent."""
        if branch_name not in self.sub_agents:
            return {}
        return self.sub_agents[branch_name].get_trajectory()

    def add_llm_output(
        self,
        llm_output: Dict[str, Any],
        agent_id: Optional[str] = None,
    ) -> Optional[ToolsRequest]:
        """Process LLM output, route to correct agent."""
        agent_name = llm_output.get("_agent_name") or agent_id or "main"

        # Route to sub-agent
        if agent_name != "main" and agent_name in self.sub_agents:
            result = self.sub_agents[agent_name].add_and_parse_llm_output(llm_output)
            branch = self.sub_agents[agent_name]
            if not branch.completed and not self.completed:
                self._status = branch.schedule_status

            if self._all_branches_finished():
                self._collect_branch_results()
            return result

        # Sequential fallback: if agent_name resolved to "main" but we have an
        # active branch being generated, route to that branch instead.
        # This handles the case where ARES strips _agent_name from LLM outputs.
        if agent_name == "main" and self.active_branch and self.active_branch in self.sub_agents:
            if not self.sub_agents[self.active_branch].completed:
                logger.debug(
                    f"[BranchHarness] Sequential routing: LLM output → active branch '{self.active_branch}'"
                )
                result = self.sub_agents[self.active_branch].add_and_parse_llm_output(llm_output)
                branch = self.sub_agents[self.active_branch]
                if not branch.completed and not self.completed:
                    self._status = branch.schedule_status

                if self._all_branches_finished():
                    self._collect_branch_results()
                return result

        # Main agent processing
        return self._main_add_llm_output(llm_output)

    def _main_add_llm_output(self, llm_output: Dict) -> Optional[ToolsRequest]:
        """Process main agent's LLM output via backend."""
        response_state = self.main_agent.state.response_state
        previous_tokens = getattr(response_state, "token_ids", None)
        token_offset = (
            int(previous_tokens.size(0))
            if previous_tokens is not None
            else 0
        )
        parsed = self.main_agent.ingest_llm_output(llm_output)
        if (
            self._ares_0330_strict()
            and self.config.process_penalty
            and self.tokenizer is not None
        ):
            self._pending_branch_call_spans = self._extract_branch_call_spans(
                parsed.text, token_offset
            )

        if self._ares_0330_strict() and self.main_agent.exceeded_max_token():
            self._handle_done()
            return None

        # Route based on parsed tool calls
        if parsed.tool_calls:
            return self._handle_main_function_calls(parsed.tool_calls)

        # Match the Single harness recovery path for malformed text-form tool
        # calls. The backend has already attempted the <tool_call> fallback;
        # reaching here means no executable call could be recovered. Do not
        # forward a synthetic ``respond`` action to DeepSearch (which does not
        # implement that tool). Give the model a precise correction and let it
        # retry on the next orchestrator step instead.
        if (
            self._ares_0330_strict()
            and not parsed.tool_calls
            and "<tool_call>" in parsed.text
        ):
            self._pending_tool_call_id = None
            self._inject_observation(
                format_tool_call_parse_error(parsed.text),
                role="user",
            )
            return None

        if self._ares_0330_strict():
            self._pending_tool_call_id = None
            self._inject_observation(
                "ERROR: You must call a tool. Use `branch` to delegate research "
                "tasks or `finish` to submit your final answer.",
                role="user",
            )
            return None

        # No tool calls - check if max turn
        if self.main_agent.reached_max_turn():
            self._handle_done()
            return None

        if not self._main_branch_tool_enabled() and parsed.text.strip():
            self._pending_tool_call_id = None
            self._status = ScheduleStatus.PENDING
            return ToolsRequest(tool_calls=[ToolCall(
                tool_name="finish",
                arguments={
                    "answer": parsed.text.strip(),
                    "explanation": "Best-effort synthesis after delegation budget exhaustion.",
                },
                agent_id="main",
            )], agent_id="main")

        # No valid tool calls parsed - inject error and let model retry
        if "<tool_call>" in parsed.text:
            # Model attempted a tool call but format was invalid
            self._inject_observation(
                format_tool_call_parse_error(parsed.text),
                role="tool",
            )
        else:
            # Model produced plain text without any tool call attempt
            self._inject_observation(
                "ERROR: You must call a tool. Use `branch` to delegate research tasks "
                "or `finish` to submit your final answer.",
                role="tool",
            )
        self._status = ScheduleStatus.WAITING
        return None

    @staticmethod

    @classmethod

    def _reject_branch(
        self,
        code: str,
        reason: str,
        correction: str,
        tool_call_id: str,
        *,
        terminal: bool = False,
    ) -> None:
        self._branch_reject_count += 1
        self._branch_rejection_reasons[code] += 1
        self._inject_observation(
            f"[BRANCH_REJECTED:{code}] {reason}\n"
            f"Correction: {correction}",
            role="tool",
            tool_call_id=tool_call_id,
        )
        if terminal:
            self._disable_main_branch_tool()







    def _handle_main_function_calls(self, fn_calls: List[Dict]) -> Optional[ToolsRequest]:
        """Handle main calls while preserving one tool response per call id."""
        if self.config.orchestrator_only_plan:
            fn_calls = self._filter_unadvertised_main_calls(fn_calls)
            if not fn_calls:
                self._status = ScheduleStatus.WAITING
                return None
        if self._ares_0330_strict():
            return self._handle_main_function_calls_ares_0330(fn_calls)
        tool_calls: List[ToolCall] = []
        branch_created = False
        accepted_this_round = 0

        names = [call.get("function", "") for call in fn_calls]
        terminal_names = {"finish", "submit", "return"}
        if (
            ("branch" in names and any(name in terminal_names for name in names))
            or sum(name in terminal_names for name in names) > 1
        ):
            for fn_call in fn_calls:
                call_id = fn_call.get("id", "")
                name = fn_call.get("function", "")
                if name == "branch":
                    self._branch_reject_count += 1
                    self._branch_rejection_reasons["MIXED_BRANCH_AND_FINISH"] += 1
                elif name in terminal_names:
                    self._finish_reject_count += 1
                self._inject_observation(
                    "[MAIN_CALL_REJECTED:MIXED_BRANCH_AND_FINISH] "
                    "A response must contain branch calls only, or exactly one finish call. "
                    "No call from this mixed batch was executed.",
                    role="tool",
                    tool_call_id=call_id,
                )
            return None

        for fn_call in fn_calls:
            func_name = fn_call.get("function", "")
            arguments = fn_call.get("arguments", {})
            call_id = fn_call.get("id", "")

            if func_name == "branch":
                agent_name = self._spawn_sub_agent(
                    arguments,
                    tool_call_id=call_id,
                    accepted_this_round=accepted_this_round,
                )
                if agent_name:
                    branch_created = True
                    accepted_this_round += 1
                continue

            if func_name in ("finish", "submit"):
                self._pending_tool_call_id = call_id
                tool_calls.append(ToolCall(
                    tool_name=func_name,
                    arguments=arguments,
                    agent_id="main",
                ))
                break

            if func_name == "return" and "branch" in self.config.workflow:
                message = str(arguments.get("message", "") or "")
                finish_arguments = {
                    "answer": message,
                    "explanation": message,
                }
                self._pending_tool_call_id = call_id
                tool_calls.append(ToolCall(
                    tool_name="finish",
                    arguments=finish_arguments,
                    agent_id="main",
                ))
                break

            # In orchestrator_only_plan mode, block all env tools.
            if self.config.orchestrator_only_plan:
                self._inject_observation(
                    f"ERROR: You are a COORDINATOR and cannot call '{func_name}' directly. "
                    "Use branch to delegate or finish to submit."
                    + self._branch_budget_hint(),
                    role="tool",
                    tool_call_id=call_id,
                )
                continue

            self._pending_tool_call_id = call_id
            tool_calls.append(ToolCall(
                tool_name=func_name,
                arguments=arguments,
                agent_id="main",
            ))
            break

        if branch_created:
            self._branch_round_count += 1
            self.active_branches = self.subagent_queue.copy()
            self._max_parallel_branches = max(
                self._max_parallel_branches, len(self.active_branches)
            )
            self.subagent_queue = []
            self.active_branch = self.active_branches[0] if self.active_branches else None
            if (
                self.config.max_main_turn is not None
                and self._branch_round_count >= self.config.max_main_turn
            ):
                self._disable_main_branch_tool()
            self._status = ScheduleStatus.WAITING
            logger.info(f"[BranchHarness] Activated branches: {self.active_branches}")
            return None

        if tool_calls:
            self._status = ScheduleStatus.PENDING
            return ToolsRequest(tool_calls=tool_calls, agent_id="main")

        self._status = ScheduleStatus.WAITING
        return None

    def _handle_main_function_calls_ares_0330(
        self, fn_calls: List[Dict],
    ) -> Optional[ToolsRequest]:
        """Port of ARES multi_agent_0330 main function-call precedence."""
        tool_calls: List[ToolCall] = []
        branch_agents_created: List[str] = []

        for fn_call in fn_calls:
            if not fn_call:
                continue
            func_name = fn_call.get("function", "")
            arguments = fn_call.get("arguments", {}) or {}
            call_id = fn_call.get("id", "")

            if func_name == "branch":
                agent_name = self._spawn_sub_agent(
                    arguments,
                    tool_call_id=call_id,
                    accepted_this_round=len(branch_agents_created),
                )
                if agent_name:
                    branch_agents_created.append(agent_name)
                    span = self._consume_pending_branch_span(arguments)
                    if span is not None:
                        self.subagent_call_token_spans[agent_name] = span
                    self.max_queue_depth = max(
                        self.max_queue_depth, len(self.subagent_queue)
                    )
                continue

            if func_name == "finish":
                self._pending_tool_call_id = call_id
                tool_calls.append(ToolCall(
                    tool_name=func_name,
                    arguments=arguments,
                    agent_id="main",
                ))
                break

            if func_name == "return":
                self._inject_observation(
                    "Main Agent cannot call return. Please Call finish instead.",
                    role="tool",
                    tool_call_id=call_id or None,
                )
                return None

            # ARES executes only the first ordinary environment tool, and only
            # when no branch has already been accepted in this response.
            if not branch_agents_created:
                self._pending_tool_call_id = call_id
                tool_calls.append(ToolCall(
                    tool_name=func_name,
                    arguments=arguments,
                    agent_id="main",
                ))
                break

        if branch_agents_created:
            self._branch_round_count += 1
            self.active_branches = list(branch_agents_created)
            self.active_branch = self.subagent_queue.pop(0)
            self._max_parallel_branches = max(
                self._max_parallel_branches, 1
            )
            self._status = ScheduleStatus.WAITING
            logger.info(
                "[BranchHarness] ARES 0330 queue activated | current=%s | queued=%s",
                self.active_branch,
                self.subagent_queue,
            )
            return None

        if tool_calls:
            self._status = ScheduleStatus.PENDING
            return ToolsRequest(tool_calls=tool_calls, agent_id="main")

        self._status = ScheduleStatus.WAITING
        return None

    def _extract_branch_call_spans(
        self, text: str, token_offset: int,
    ) -> List[Dict[str, Any]]:
        """Extract closed token spans for 0330 branch calls."""
        spans: List[Dict[str, Any]] = []
        for match in re.finditer(
            r"<tool_call>(.*?)</tool_call>", text, re.DOTALL
        ):
            try:
                parsed = json.loads(match.group(1).strip())
            except Exception:
                continue
            if not isinstance(parsed, dict):
                continue
            if (parsed.get("name") or parsed.get("function")) != "branch":
                continue
            arguments = parsed.get("arguments", {})
            if not isinstance(arguments, dict):
                arguments = {}
            fields = self._branch_match_fields(arguments)
            start = token_offset + len(self.tokenizer.encode(
                text[:match.start()], add_special_tokens=False
            ))
            end = token_offset + len(self.tokenizer.encode(
                text[:match.end()], add_special_tokens=False
            )) - 1
            if end >= start:
                spans.append({
                    "start_index": start,
                    "end_index": end,
                    "description": fields["description"],
                    "prompt": fields["prompt"],
                })
        return spans

    @staticmethod
    def _branch_match_fields(arguments: Dict[str, Any]) -> Dict[str, str]:
        return {
            "description": str(arguments.get("description", "Agent")),
            "prompt": str(arguments.get(
                "prompt",
                arguments.get("instruction", "Empty prompt"),
            )),
        }

    def _consume_pending_branch_span(
        self, arguments: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        fields = self._branch_match_fields(arguments)
        for index, span in enumerate(self._pending_branch_call_spans):
            if (
                span.get("description") == fields["description"]
                and span.get("prompt") == fields["prompt"]
            ):
                matched = self._pending_branch_call_spans.pop(index)
                return {
                    "start_index": int(matched["start_index"]),
                    "end_index": int(matched["end_index"]),
                    "expected_description": str(
                        matched.get("description", "")
                    ),
                    "expected_prompt": str(matched.get("prompt", "")),
                }
        return None

    def _spawn_sub_agent(
        self,
        arguments: Dict,
        tool_call_id: str = "",
        accepted_this_round: int = 0,
    ) -> Optional[str]:
        """Validate and create one sub-agent; return its scheduler name."""
        strict_0330 = self._ares_0330_strict()
        strict_limit = (
            self.config.max_subagent
            if self.config.max_subagent is not None
            else self.config.max_session
        )
        if (
            strict_0330
            and strict_limit is not None
            and len(self.subagents) >= strict_limit
        ):
            self._inject_observation(
                f"You've already reached the limit of {len(self.subagents)} "
                "branch calls. Continue working independently.",
                role="tool",
                tool_call_id=tool_call_id or None,
            )
            return None

        if (
            not strict_0330
            and
            self.config.max_main_turn is not None
            and self._branch_round_count >= self.config.max_main_turn
        ):
            self._reject_branch(
                "BRANCH_ROUND_LIMIT",
                f"Branch-round limit reached ({self.config.max_main_turn}).",
                "Submit the strongest eligible answer with finish.",
                tool_call_id,
                terminal=self.config.force_terminate_on_reject,
            )
            return None

        if (
            not strict_0330
            and
            self.config.max_branches_per_round is not None
            and accepted_this_round >= self.config.max_branches_per_round
        ):
            self._reject_branch(
                "PER_ROUND_LIMIT",
                f"At most {self.config.max_branches_per_round} branches may be accepted in one Main response.",
                "Wait for the accepted branches; delegate remaining orthogonal gaps later if still needed.",
                tool_call_id,
            )
            return None

        if (
            not strict_0330
            and
            self.config.max_subagent is not None
            and len(self.subagents) >= self.config.max_subagent
        ):
            self._reject_branch(
                "TOTAL_BRANCH_LIMIT",
                f"Maximum total sub-agents reached ({self.config.max_subagent}).",
                "Synthesize existing evidence and call finish.",
                tool_call_id,
                terminal=True,
            )
            return None

        description = str(arguments.get("description", "Agent"))
        message = str(arguments.get(
            "prompt",
            arguments.get("instruction", "Empty prompt"),
        ))
        name_suffix = description.replace(" ", "_")
        if not strict_0330:
            name_suffix = name_suffix[:20]
        agent_name = f"#{len(self.subagents)}-{name_suffix}"
        self.subagents.append(agent_name)
        self.subagent_tasks[agent_name] = message
        if tool_call_id:
            self._branch_call_ids[agent_name] = tool_call_id

        # Build sub-agent tools
        excluded_tools = (
            {"branch", "finish"}
            if strict_0330
            else {"branch", "finish", "submit"}
        )
        if self._sub_agent_tools_info:
            # Use env-provided sub-agent tools (e.g., deep research: search + browse_with_goal)
            # Filter out branch/finish, keep only real env tools + return
            sub_tools = [
                t for t in self._sub_agent_tools_info
                if t.get("function", {}).get("name") not in excluded_tools
            ]
        else:
            # Derive from main tools (exclude 'branch' and 'finish')
            source_tools = getattr(self, "_all_tools_info", self.tools_info)
            sub_tools = [
                t for t in source_tools
                if t.get("function", {}).get("name") not in excluded_tools
            ]

        # Search workflows must receive their exact tool contract from the env.
        if not strict_0330 and not sub_tools and "search" in self.config.workflow:
            raise RuntimeError(
                "Search branch workflow requires env-provided sub_agent_tools_info."
            )

        # Ensure 'return' tool is present
        has_return = any(t.get("function", {}).get("name") == "return" for t in sub_tools)
        if not has_return:
            sub_tools.append({
                "type": "function",
                "function": {
                    "name": "return",
                    "description": (
                        "Return the result to the main agent and end this branch's "
                        "execution. Call this when you have completed your assigned sub-task."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "message": {
                                "type": "string",
                                "description": (
                                    "The result message to return to the main agent, "
                                    "including all findings and conclusions"
                                ),
                            }
                        },
                        "required": ["message"],
                    },
                },
            })

        # Format branch prompt
        try:
            branch_prompt = self.branch_prompt_template.format(message=message)
        except (KeyError, IndexError):
            branch_prompt = f"Your task is:\n\n{message}"

        if self.config.backend_type == "vllm_tensor":
            subagent_max_tokens = (
                self.config.branch_max_tokens or self.config.max_tokens
            )
        elif self._deepsearch_active():
            subagent_max_tokens = 2048
        else:
            subagent_max_tokens = (
                self.config.branch_max_tokens or self.config.max_tokens
            )

        sub_config = SubAgentConfig(
            max_tokens=subagent_max_tokens,
            max_seq_len=self.config.max_seq_len,
            max_turn=(
                self.config.max_turn
                if strict_0330
                else (
                    self.config.branch_max_turn
                    if self.config.branch_max_turn is not None
                    else self.config.max_turn
                )
            ),
            enable_thinking=self.config.enable_thinking,
            enable_summary=(True if strict_0330 else self.config.enable_summary),
        )

        sub_system_prompt = self.branch_system_prompt
        if not strict_0330 and "search" in self.config.workflow:
            sub_system_prompt += """

<RUNTIME_BRANCH_EFFICIENCY_POLICY>
A focused branch normally needs 3-8 tool calls. Stop when the requested fact or a strong candidate is found. If a path is blocked after a few targeted attempts, return the best candidate or useful negative evidence. Put the exact candidate first, cite supporting docids, and omit a long search diary.
</RUNTIME_BRANCH_EFFICIENCY_POLICY>"""

        if (
            not strict_0330
            and self._subagent_orchestrator_step_limit is not None
        ):
            sub_system_prompt += f"""

<ORCHESTRATOR_STEP_BUDGET>
You have a hard budget of {self._subagent_orchestrator_step_limit} orchestrator steps. Each LLM response consumes exactly one step, regardless of how many tool calls it contains. The response that calls `return` also consumes one step. After the budget is exhausted, the scheduler ends this branch without another LLM call. Reserve the final step for `return`.
</ORCHESTRATOR_STEP_BUDGET>"""

        sub_agent = BranchSubAgent(
            parent=self,
            agent_name=agent_name,
            config=sub_config,
            system_prompt=sub_system_prompt,
            branch_prompt=branch_prompt,
            branch_description=description,
            tokenizer=self.tokenizer,
            tools_info=sub_tools,
            summary_prompt=self.summary_prompt,
            backend=self.backend,
            context_manager=build_context_manager(self.config.context),
            memory_view=(self._memory_store.view(agent_name)
                         if (self.config.memory and (self.config.memory.scratchpad
                             or self.config.memory.blackboard or self.config.memory.persist))
                         else None),
        )

        if (
            not strict_0330
            and self._subagent_orchestrator_step_limit is not None
        ):
            sub_agent.set_orchestrator_step_budget(
                used_steps=0, max_steps=self._subagent_orchestrator_step_limit
            )

        self.sub_agents[agent_name] = sub_agent
        self.subagent_queue.append(agent_name)

        logger.info(
            f"[BranchHarness] Spawned sub-agent '{agent_name}' | "
            f"desc={description} | total={len(self.subagents)} | "
            f"tools={[t['function']['name'] for t in sub_tools]} | "
            f"sub_budget(max_tokens={sub_config.max_tokens}, max_seq_len={sub_config.max_seq_len}, "
            f"max_turn={sub_config.max_turn}) vs main(max_tokens={self.config.max_tokens}, "
            f"max_seq_len={self.config.max_seq_len})"
        )
        return agent_name

    def switch_to_main(
        self, summary: str, agent_name: str, done: bool = False,
    ) -> None:
        """Called by sub-agent when it finishes."""
        self.branch_returns[agent_name] = self._compact_branch_return(summary)

        if self._ares_0330_strict():
            branch = self.sub_agents.get(agent_name)
            description = branch.branch_description if branch else ""
            rendered = summary or (
                "The branch finished execution but returned an empty message."
            )
            formatted = (
                f"Branch '{agent_name}' ({description}) returned:\n{rendered}"
            )
            if self.config.process_reward:
                formatted = self._truncate_ares_0330_observation(formatted)
            self._inject_observation(
                formatted,
                role="tool",
                tool_call_id=self._branch_call_ids.get(agent_name),
            )
            logger.info(
                "[BranchHarness] ARES 0330 branch returned | agent=%s | done=%s",
                agent_name,
                done,
            )

            if done:
                self.handle_environment_done(agent_name, "environment finished")
                return

            if self.subagent_queue:
                self.active_branch = self.subagent_queue.pop(0)
                self._status = ScheduleStatus.WAITING
                logger.info(
                    "[BranchHarness] ARES 0330 switched to queued branch %s",
                    self.active_branch,
                )
                return

            self.active_branch = None
            self.active_branches = []
            self._status = (
                ScheduleStatus.FINISHED
                if self.completed
                else ScheduleStatus.WAITING
            )
            return

        logger.info(
            f"[BranchHarness] Sub-agent '{agent_name}' returned | "
            f"summary_len={len(summary)}"
        )

    @staticmethod
    def _truncate_ares_0330_observation(text: str) -> str:
        """ARES truncate_text(max_lines=100, merge_repeat=True, merge_num=4)."""
        lines = text.splitlines()
        merged: List[str] = []
        for line, repeated in groupby(lines):
            group = list(repeated)
            count = len(group)
            if count > 4:
                merged += [line] * 2
                merged.append(
                    f"[This line repeated {count - 4} more times]"
                )
                merged += [line] * 2
            else:
                merged += group
        lines = merged

        if len(lines) > 100:
            head_count = 94
            omitted = len(lines) - 99
            lines = (
                lines[:head_count]
                + [f"… {omitted} lines omitted …"]
                + lines[-5:]
            )
        return "\n".join(lines)

    def handle_environment_done(self, source_agent: str, reason: str) -> None:
        """Propagate a terminal environment result across the whole agent tree.

        ARES treats ``done=True`` as an episode-level signal. In the parallel
        Fleetor harness, leaving sibling branches alive after that signal makes
        them issue tools against an already-closed environment. Retire every
        sibling, preserve a best-effort handoff for trajectory/debugging, then
        finish the coordinator. Late async results are ignored once finalized.
        """
        if self._environment_done_source is not None:
            return

        if self._ares_0330_strict():
            self._environment_done_source = source_agent
            cancelled = list(self.subagent_queue)
            self.subagent_queue = []
            self._cancelled_subagents.update(cancelled)
            if cancelled:
                self._inject_observation(
                    "The environment has finished. The following branches were "
                    "cancelled before execution: " + ", ".join(cancelled),
                    role="tool",
                )

            # Normally every not-yet-run branch is already in cancelled. Keep
            # the source's fallback pass for any created but unqueued branch.
            for name, branch in self.sub_agents.items():
                if (
                    branch.state.turn_count == 0
                    and name not in cancelled
                    and name != source_agent
                ):
                    self._inject_observation(
                        f"Branch '{name}' ({branch.branch_description}) returned:\n"
                        "The sub task did not start execution because the "
                        "environment finished.",
                        role="tool",
                        tool_call_id=self._branch_call_ids.get(name),
                    )

            self.active_branch = None
            self.active_branches = []
            if not self.completed:
                self._handle_done()
            return

        self._environment_done_source = source_agent
        for name, sub_agent in self.sub_agents.items():
            if name == source_agent or sub_agent.completed:
                continue
            self._cancelled_subagents.add(name)
            sub_agent.cancel_due_to_environment_done(
                f"environment finished in {source_agent}: {reason}"
            )

        # Match ARES switch_to_main(done=True): retain the terminal branch
        # handoff and explicit best-effort returns from cancelled siblings.
        self._collect_branch_results()

        logger.info(
            "[BranchHarness] Environment done propagated | source=%s | "
            "cancelled=%s",
            source_agent,
            sorted(self._cancelled_subagents),
        )
        if not self.completed:
            self._handle_done()

    def _all_branches_finished(self) -> bool:
        """Check if all active branches are done."""
        if not self.active_branches:
            return False
        return all(
            self.sub_agents[name].completed
            for name in self.active_branches
            if name in self.sub_agents
        )

    def _collect_branch_results(self) -> None:
        """Collect results from all finished branches into main context."""
        for name in self.active_branches:
            if name in self.branch_returns:
                result = self.branch_returns[name]
                desc = self.sub_agents[name].branch_description if name in self.sub_agents else name
                formatted = f"Branch '{desc}' returned:\n{result}"
                formatted += self._branch_budget_hint()
                call_id = self._branch_call_ids.get(name)
                self._inject_observation(formatted, role="tool", tool_call_id=call_id)

        self.active_branches = []
        self.active_branch = None
        if (
            (
                self.config.max_main_turn is not None
                and self._branch_round_count >= self.config.max_main_turn
            )
            or (
                self.config.max_subagent is not None
                and len(self.subagents) >= self.config.max_subagent
            )
        ):
            self._disable_main_branch_tool()
        if not self.completed:
            self._status = ScheduleStatus.WAITING

    def _main_branch_tool_enabled(self) -> bool:
        return any(
            t.get("function", {}).get("name") == "branch" for t in self.tools_info
        )

    def _disable_main_branch_tool(self) -> None:
        self.tools_info = [
            t for t in self.tools_info
            if t.get("function", {}).get("name") != "branch"
        ]
        self._sync_main_tools()

    def _branch_budget_hint(self) -> str:
        if self.config.max_main_turn is None:
            return ""
        remaining = self.config.max_main_turn - self._branch_round_count
        is_search = "search" in self.config.workflow
        if remaining <= 0:
            if is_search:
                return ("\n\n[BRANCH BUDGET: 0 delegation rounds left. Choose the "
                        "strongest supported candidate and call `finish` now.]")
            return "\n\n[BRANCH BUDGET: 0 delegation rounds left. Call `finish` now.]"
        if remaining == 1:
            return "\n\n[BRANCH BUDGET: 1 delegation round left.]"
        return f"\n\n[BRANCH BUDGET: {remaining} delegation rounds left.]"

    def _compact_branch_return(self, report: str) -> str:
        limit = self.config.branch_return_max_chars
        if not limit or len(report) <= limit:
            return report
        marker = "\n...[branch report compacted]...\n"
        available = max(0, limit - len(marker))
        head = available // 2
        tail = available - head
        self._branch_return_compactions += 1
        if tail == 0:
            return report[:head]
        return report[:head] + marker + report[-tail:]

    def handle_orchestrator_step_limit(
        self, agent_id: Optional[str] = None,
    ) -> Optional[ToolsRequest]:
        """Retire one exhausted subagent, or submit an exhausted coordinator."""
        target = agent_id or "main"
        if target != "main" and target in self.sub_agents:
            self.sub_agents[target].handle_orchestrator_step_limit()
            if self._all_branches_finished():
                self._collect_branch_results()
            return None
        if target != "main" or self.completed:
            return None

        answer = (self.main_agent.last_response or "").strip()
        if not answer:
            answer = "No answer was produced before the coordinator step limit."
        explanation = "Best-effort answer at the coordinator step limit."

        self._pending_tool_call_id = "orchestrator_step_limit"
        self._status = ScheduleStatus.PENDING
        return ToolsRequest(
            tool_calls=[ToolCall(
                tool_name="finish",
                arguments={
                    "answer": answer,
                    "explanation": explanation,
                },
                agent_id="main",
            )],
            agent_id="main",
        )

    def add_llm_error(
        self, error: str, agent_id: Optional[str] = None,
    ) -> bool:
        """Retire a failed branch instead of retrying an identical bad request."""
        self._llm_error_count += 1
        reason = " ".join(str(error).split())[:400]
        if agent_id and agent_id != "main" and agent_id in self.sub_agents:
            sub_agent = self.sub_agents[agent_id]
            if not sub_agent.completed:
                sub_agent.handle_llm_error(reason)
            if self._all_branches_finished():
                self._collect_branch_results()
            return True
        if agent_id in (None, "main"):
            logger.error(f"[BranchHarness] Main-agent LLM request failed: {reason}")
            self._handle_done()
            return True
        return False

    def add_env_output(
        self,
        env_output: EnvResult,
        agent_id: Optional[str] = None,
    ) -> None:
        """Feed environment result back to harness."""
        # Parallel calls can complete after another branch has already closed
        # the shared environment. Do not mutate or resurrect a finalized run.
        if self.completed:
            return

        # Match ARES's active-agent routing when older callers omit agent_id.
        if (
            self._ares_0330_strict()
            and self.active_branch
            and agent_id in (None, "main")
        ):
            agent_id = self.active_branch
        # Route to sub-agent
        if agent_id and agent_id != "main" and agent_id in self.sub_agents:
            if self.sub_agents[agent_id].completed:
                return
            branch = self.sub_agents[agent_id]
            branch.add_env_output(env_output)
            if self.completed:
                return
            if not branch.completed:
                self._status = branch.schedule_status
            if self._all_branches_finished():
                self._collect_branch_results()
            return

        # Main agent
        self._main_add_env_output(env_output)

    def _main_add_env_output(self, env_output: EnvResult) -> None:
        """Add env result to main agent context."""
        observation = env_output.observation
        self.main_agent.record_reward(env_output.reward)

        # Consume the pending tool_call_id from the dispatched tool call
        tool_call_id = self._pending_tool_call_id
        self._pending_tool_call_id = None

        msgs = self.main_agent.state.messages
        if self._ares_0330_strict():
            # Synthetic respond has no pending call id and its result is a user
            # turn in the source. Real function calls are tool turns.
            role = "tool" if tool_call_id else "user"
        else:
            role = "tool" if msgs and msgs[-1]["role"] == "assistant" else "user"

        if not self._ares_0330_strict() and self.config.max_main_turn is not None:
            remaining = self.config.max_main_turn - self._branch_round_count
            if remaining == 2:
                observation += "\n\n[WARNING: 2 branch rounds remaining. Start synthesizing.]"
            elif remaining <= 1:
                observation += "\n\n[WARNING: Last branch round. Provide final answer NOW.]"

        self._inject_observation(observation, role=role, tool_call_id=tool_call_id)

        # 0330 returns before processing done when this observation exhausts
        # the main context.
        if self._ares_0330_strict() and self.completed:
            return

        if env_output.done:
            reason = (env_output.info or {}).get(
                "finish_reason", "environment finished"
            )
            self.handle_environment_done("main", str(reason))

    def _inject_observation(self, observation: str, role: str = "tool", tool_call_id: str | None = None) -> None:
        """Add an observation message to main agent context via the Agent."""
        name = "environment" if role == "tool" else None
        self.main_agent.add_observation(
            observation, role=role, name=name, tool_call_id=tool_call_id
        )
        self._status = ScheduleStatus.WAITING

        # Check token limit
        if self.main_agent.exceeded_max_token():
            self._handle_done()

    def _handle_done(self) -> None:
        self.main_agent.finish()
        self._status = ScheduleStatus.FINISHED
        logger.info(f"[BranchHarness] Finished | turns={self.turn_count} | subs={len(self.sub_agents)}")

    def is_finished(self) -> bool:
        return self.completed

    def get_trajectory(self) -> Dict[str, Any]:
        """Get concatenated main + sub-agent trajectories.

        Each agent (main and every sub-agent) may contribute multiple trajectory
        segments when context compression sealed and restarted its state. Every
        segment becomes one training sample with a unique sample_index; with no
        compression each agent has exactly one segment (byte-identical to before).
        """
        main_segments = self.main_agent.get_segments()
        main_traj = main_segments[0] if main_segments else {}

        # Add reward
        max_reward = max(sum(self.reward), 0) if self.reward else 0.0
        for agent in self.sub_agents.values():
            if agent.state.reward:
                max_reward = max(max_reward, sum(agent.state.reward))

        # For tensor backend, add training-specific fields
        if hasattr(main_traj.get("input_ids", None), "size"):
            from fleetor.agent.trajectory import assemble_tensor_trajectory
            seg_reward = self.config.context.segment_reward if self.config.context else "split"

            trajs: List[Dict[str, Any]] = []
            sample_idx = 0
            agent_metadata_by_sample_index: Dict[int, Dict[str, str]] = {}
            include_main = self.config.train_agent_type in ("all", "main")
            if include_main:
                main_asm = assemble_tensor_trajectory(
                    main_segments, max_reward,
                    base_sample_index=sample_idx, loss_weight=1.0,
                    segment_reward=seg_reward,
                )
                main_asm["msg_infos"] = [
                    {"idx": i, "role": m["role"]} for i, m in enumerate(self.state.messages)
                ]
                main_segment_count = max(1, len([
                    segment for segment in main_segments
                    if hasattr(segment.get("input_ids", None), "size")
                ]))
                for segment_offset in range(main_segment_count):
                    agent_metadata_by_sample_index[sample_idx + segment_offset] = {
                        "agent_type": "main",
                        "agent_name": "main",
                    }
                main_asm["agent_metadata_by_sample_index"] = copy.deepcopy(
                    agent_metadata_by_sample_index
                )
                trajs.append(main_asm)
                sample_idx += main_segment_count

            sub_asms = []
            include_subs = (
                self.config.train_agent_type in ("all", "sub")
                and self.config.train_sub_agent
            )
            if include_subs:
                # First pass to count valid sub-agents for loss weighting.
                valid_subs = []
                for name, agent in self.sub_agents.items():
                    segs = agent.get_segments()
                    # Skip a sub-agent that produced no assistant tokens at all.
                    if all(
                        (s.get("assistant_mask") is not None
                         and hasattr(s["assistant_mask"], "sum")
                         and s["assistant_mask"].sum().item() == 0)
                        for s in segs if hasattr(s.get("input_ids", None), "size")
                    ):
                        continue
                    valid_subs.append((name, segs))

                effective_weight = self.config.sub_agent_loss_weight / max(
                    len(valid_subs), 1
                )
                for name, segs in valid_subs:
                    sub_asm = assemble_tensor_trajectory(
                        segs, max_reward,
                        base_sample_index=sample_idx, loss_weight=effective_weight,
                        segment_reward=seg_reward,
                    )
                    sub_segment_count = max(1, len([
                        segment for segment in segs
                        if hasattr(segment.get("input_ids", None), "size")
                    ]))
                    for segment_offset in range(sub_segment_count):
                        agent_metadata_by_sample_index[sample_idx + segment_offset] = {
                            "agent_type": "sub",
                            "agent_name": name,
                        }
                    sub_asms.append(sub_asm)
                    sample_idx += sub_segment_count

            trajs.extend(sub_asms)
            if not trajs:
                # A sub-only episode with no trainable sub-agent must not silently
                # train main. The RL adapter converts this to a removed sample.
                return {
                    key: torch.empty(0, dtype=dtype)
                    for key, dtype in {
                        "input_ids": torch.long, "attention_mask": torch.long,
                        "assistant_mask": torch.long, "sample_index": torch.long,
                        "logprobs": torch.float, "loss_weight": torch.float,
                    }.items()
                } | {"agent_metadata_by_sample_index": {}, "eval_metrics": self.get_eval_metrics()}

            # Concatenate (each entry is already internally aligned).
            ret = copy.deepcopy(trajs[0])
            for traj in trajs[1:]:
                for key in ("input_ids", "attention_mask", "logprobs", "assistant_mask",
                            "token_msg_idx", "msg_idxes", "env_scores", "sample_index",
                            "loss_weight", "prompt_mask"):
                    if key in ret and key in traj:
                        ret[key] = torch.cat((ret[key], traj[key]))

            ret["agent_metadata_by_sample_index"] = agent_metadata_by_sample_index

            # Final alignment safety check: ensure all tensor keys match input_ids length.
            if "input_ids" in ret:
                expected_len = ret["input_ids"].size(0)
                for key in ("attention_mask", "logprobs", "assistant_mask",
                            "token_msg_idx", "msg_idxes", "env_scores", "sample_index",
                            "loss_weight", "prompt_mask"):
                    if key in ret and hasattr(ret[key], "size") and ret[key].size(0) != expected_len:
                        logger.warning(
                            f"[BranchHarness] post-concat alignment fix: {key} "
                            f"len={ret[key].size(0)} != input_ids len={expected_len}, padding/truncating"
                        )
                        if ret[key].size(0) < expected_len:
                            pad_val = -1 if key in ("sample_index", "token_msg_idx", "msg_idxes") else 0
                            pad = torch.full(
                                (expected_len - ret[key].size(0),),
                                pad_val, dtype=ret[key].dtype
                            )
                            ret[key] = torch.cat((ret[key], pad))
                        else:
                            ret[key] = ret[key][:expected_len]

            if (
                self._ares_0330_strict()
                and "input_ids" in ret
            ):
                ret["env_scores"] = torch.ones_like(
                    ret["input_ids"], dtype=torch.float
                ) * max_reward

            if (
                self._ares_0330_strict()
                and include_main
                and self.config.process_penalty
                and self.subagent_call_token_spans
                and "input_ids" in ret
            ):
                ret["correct_scores"] = torch.zeros_like(
                    ret["input_ids"], dtype=torch.float
                )
                main_asm["correct_scores"] = torch.zeros_like(
                    main_asm["input_ids"], dtype=torch.float
                )
                first_span = next(iter(
                    self.subagent_call_token_spans.values()
                ))
                prompt_state = self.main_agent.state.prompt_state
                prompt_len = (
                    int(prompt_state.size(0))
                    if hasattr(prompt_state, "size")
                    else 0
                )
                start = prompt_len + int(first_span["start_index"])
                end = prompt_len + int(first_span["end_index"])
                main_length = (
                    int(main_asm["input_ids"].size(0))
                    if include_main and "input_ids" in main_asm
                    else 0
                )
                if start < main_length:
                    end = min(end, main_length - 1)
                    ret["correct_scores"][start:end + 1] = (
                        self.config.process_penalty
                    )
                    main_asm["correct_scores"][start:end + 1] = (
                        self.config.process_penalty
                    )
                group_id = self.prompt.get("group_id")
                if group_id is not None:
                    ret["group_id"] = group_id
                    main_asm["group_id"] = group_id

            metrics = self.get_eval_metrics()
            ret["eval_metrics"] = metrics
            if self._ares_0330_strict():
                self._dump_ares_0330_trajectory(ret)
            return ret
        else:
            # Non-tensor backend (ChatAPI/VLLMAPI) — return message-level trajectory
            main_traj = self.backend.get_trajectory(
                self.state, self.config.max_tokens, self.config.max_seq_len
            )
            main_traj["eval_metrics"] = self.get_eval_metrics()
            main_traj["sub_agent_trajectories"] = {
                name: agent.get_trajectory()
                for name, agent in self.sub_agents.items()
            }
            # Before/after audit of every context compression (empty when no
            # compression happened), keyed by agent. Lets callers compare the
            # original messages vs. what was actually sent to the LLM.
            compression_records = list(getattr(self.main_agent, "compression_records", []))
            for name, agent in self.sub_agents.items():
                inner = getattr(agent, "agent", agent)
                compression_records.extend(getattr(inner, "compression_records", []))
            if compression_records:
                main_traj["compression_records"] = compression_records
            return main_traj

    def _dump_ares_0330_trajectory(self, trajectory: Dict[str, Any]) -> None:
        """Dump a strict tensor trajectory when a destination is configured."""
        import datetime
        import os
        import pickle

        trajectory_dir = self.config.trajectory_dir
        if not trajectory_dir:
            return

        def episode_id(name: str, default: str) -> str:
            value = self.prompt.get(name, default)
            if isinstance(value, (list, tuple)) and len(value) == 1:
                value = value[0]
            if hasattr(value, "numel") and value.numel() == 1:
                value = value.item()
            return str(value)

        now = datetime.datetime.now()
        date = now.strftime("%Y%m%d")
        timestamp = now.strftime("%Y%m%d%H%M%S")
        os.makedirs(trajectory_dir, exist_ok=True)
        filename = (
            f"{episode_id('ares_id', 'unknown')}_"
            f"{episode_id('sample_n_id', '0')}_{date}_{timestamp}_ret_traj.pkl"
        )
        with open(os.path.join(trajectory_dir, filename), "wb") as handle:
            pickle.dump(trajectory, handle)


    def get_eval_metrics(self) -> Dict[str, Any]:
        """Compute evaluation metrics."""
        num_subs = len(self.sub_agents)
        main_context_tokens = self._agent_context_tokens(self.main_agent)
        sub_context_tokens = [
            self._agent_context_tokens(agent.agent)
            for agent in self.sub_agents.values()
        ]
        total_sub_tokens = sum(sub_context_tokens)
        total_sub_turns = sum(
            agent.state.turn_count for agent in self.sub_agents.values()
        )
        completed_subs = sum(
            1 for name, agent in self.sub_agents.items()
            if agent.completed and name not in self._cancelled_subagents
        )
        unexecuted_subs = sum(
            1 for agent in self.sub_agents.values()
            if agent.state.turn_count == 0
        )
        return {
            "main_context_tokens": main_context_tokens,
            "num_sub_agents": num_subs,
            "avg_sub_agent_tokens": (
                total_sub_tokens / num_subs if num_subs else 0.0
            ),
            "total_sub_agent_tokens": total_sub_tokens,
            "main_turns": self.turn_count,
            "avg_sub_agent_turns": (
                total_sub_turns / num_subs if num_subs else 0.0
            ),
            "total_sub_agent_turns": total_sub_turns,
            "sub_agent_success_rate": (
                completed_subs / num_subs if num_subs else 0.0
            ),
            "unexecuted_sub_agents": unexecuted_subs,
            "cancelled_sub_agents": len(self._cancelled_subagents),
            "environment_done_source": self._environment_done_source,
            "max_queue_depth": self.max_queue_depth,
            "max_parallel_branches": self._max_parallel_branches,
            "branch_rounds": self._branch_round_count,
            "branch_rejections": self._branch_reject_count,
            "branch_rejection_reasons": dict(self._branch_rejection_reasons),
            "finish_rejections": self._finish_reject_count,
            "branch_return_compactions": self._branch_return_compactions,
            "llm_errors": self._llm_error_count,
        }

    def _agent_context_tokens(self, agent: Agent) -> int:
        """Count context tokens using the exact tensor state or API estimate."""
        if agent is None:
            return 0
        state = agent.state
        response_state = state.response_state
        token_ids = getattr(response_state, "token_ids", None)
        if token_ids is not None:
            prompt_state = state.prompt_state
            prompt_tokens = (
                int(prompt_state.size(0))
                if hasattr(prompt_state, "size")
                else 0
            )
            return prompt_tokens + int(token_ids.size(0))

        built = agent.backend.get_llm_input(
            state=state,
            max_tokens=agent.config.max_tokens,
            max_seq_len=agent.config.max_seq_len,
            agent_name=agent.agent_id,
        )
        return estimate_input_tokens(
            getattr(agent.backend, "model", ""),
            built.get("messages", []),
            built.get("tools"),
        )
