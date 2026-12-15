"""BranchSubAgent - executes within a branch context.

Ported from ARES_MA's SubAgent class. Handles:
- Independent context window (system prompt + task prompt)
- Tool execution and result handling
- Return to main agent via `return` tool
- Token-level trajectory tracking for training (via backend)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from fleetor.agent.agent import Agent, AgentConfig
from fleetor.compression.context_manager import ContextManager
from fleetor.harness.common.backend.base import (
    AgentState,
    LLMBackend,
    ParsedLLMOutput,
    estimate_input_tokens,
)
from fleetor.harness.common.base import EnvResult, ScheduleStatus, ToolCall, ToolsRequest
from fleetor.harness.common.branch_utils import format_tool_call_parse_error
from fleetor.harness.branch.deepsearch_current import (
    bound_deepsearch_handoff,
    deepsearch_best_effort_handoff,
    deepsearch_context_headroom_reached,
)
from fleetor.memory.store import MemoryView

if TYPE_CHECKING:
    from fleetor.harness.branch.branch_harness import BranchHarness

logger = logging.getLogger(__name__)


@dataclass
class SubAgentConfig:
    """Configuration for a single sub-agent."""
    max_tokens: int = 16384
    max_seq_len: int = 131072
    max_turn: Optional[int] = 30
    enable_thinking: bool = False
    enable_summary: bool = False


class BranchSubAgent:
    """Agent that executes within a branch context.

    Lifecycle:
    1. Created by BranchHarness._spawn_sub_agent with system_prompt + task_prompt
    2. Gets LLM input via get_llm_input()
    3. Processes LLM output via add_and_parse_llm_output()
    4. Receives env results via add_env_output()
    5. Completes by calling `return` tool → triggers parent.switch_to_main()

    All LLM I/O operations are delegated to the shared backend instance.
    """

    def __init__(
        self,
        parent: BranchHarness,
        agent_name: str,
        config: SubAgentConfig,
        system_prompt: str,
        branch_prompt: str,
        branch_description: str,
        tokenizer: Any,
        tools_info: Optional[List[Dict]] = None,
        summary_prompt: Optional[str] = None,
        backend: Optional[LLMBackend] = None,
        context_manager: Optional[ContextManager] = None,
        memory_view: Optional[MemoryView] = None,
    ):
        self.parent = parent
        self.agent_name = agent_name
        self.config = config
        self.tokenizer = tokenizer
        self.branch_description = branch_description
        self.branch_prompt = branch_prompt
        self.summary_prompt = summary_prompt

        # Use parent's backend
        self.backend = backend or parent.backend

        # Filter out 'finish' tool
        if tools_info is not None:
            self.tools_info = [
                t for t in tools_info
                if t.get("function", {}).get("name") != "finish"
            ]
        else:
            self.tools_info = None
        self._all_tools_info = list(self.tools_info or [])

        # Build independent chat (no parent context inheritance)
        chat = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": branch_prompt},
        ]

        # The sub-agent is a first-class Agent; it owns the AgentState + per-turn
        # context I/O (and optional context-mgmt / memory, no-op by default).
        self.agent = Agent(
            agent_id=agent_name,
            backend=self.backend,
            config=AgentConfig(
                max_tokens=config.max_tokens,
                max_seq_len=config.max_seq_len,
                max_turn=config.max_turn,
                enable_thinking=config.enable_thinking,
            ),
            role="sub",
            tokenizer=tokenizer,
            context_manager=context_manager,
            memory_view=memory_view,
        )
        self.agent.start_from_chat(chat, self.tools_info or [])

        # State
        self.last_response: Optional[str] = None
        self._pending_tool_call_ids: List[str] = []
        self._orchestrator_steps_used = 0
        self._orchestrator_step_limit: Optional[int] = None
        self._emitted_orchestrator_budget_notices = set()
        self._pending_orchestrator_budget_notice: Optional[str] = None
        self._summary_triggered = False
        self._env_done_triggered = False
        self._done_prompt = (
            "The environment has been finished. Please use the return tool to return the result."
        )

        # Schedule status
        self.status = "continued"
        self.schedule_status = ScheduleStatus.WAITING

        logger.info(
            f"[SubAgent] Created '{agent_name}' | desc={branch_description} | "
            f"max_tokens={config.max_tokens} | max_turn={config.max_turn}"
        )

    # ---- delegating views onto the inner Agent (preserve prior attributes) ----
    @property
    def state(self) -> AgentState:
        return self.agent.state

    @property
    def completed(self) -> bool:
        return self.agent.completed

    def _ares_0330_strict(self) -> bool:
        return self.parent._ares_0330_strict()

    def _deepsearch_active(self) -> bool:
        return self.parent._deepsearch_active()

    def get_llm_input(self) -> Dict[str, Any]:
        """Get input for LLM generation."""
        self.schedule_status = ScheduleStatus.GENERATING
        return self.agent.get_llm_input()

    def set_orchestrator_step_budget(
        self,
        used_steps: int,
        max_steps: Optional[int],
    ) -> None:
        """Receive the scheduler-owned budget for the response being ingested."""

        # This is visibility only. UnifiedOrchestrator remains the sole counter
        # and hard-stop authority; legacy AgentConfig.max_turn is not changed.
        self._orchestrator_steps_used = max(0, int(used_steps))
        self._orchestrator_step_limit = (
            None if max_steps is None else max(0, int(max_steps))
        )
        if self._orchestrator_step_limit is None:
            self._pending_orchestrator_budget_notice = None
            return

        remaining = max(
            self._orchestrator_step_limit - self._orchestrator_steps_used, 0
        )
        workflow = getattr(getattr(self.parent, "config", None), "workflow", "") or ""
        is_search = "search" in workflow
        if is_search and remaining <= 1:
            self._restrict_next_call_to_return()
        if self._orchestrator_steps_used <= 0 or remaining not in (5, 2, 1):
            return

        notice_key = (self._orchestrator_step_limit, remaining)
        if notice_key in self._emitted_orchestrator_budget_notices:
            return
        self._emitted_orchestrator_budget_notices.add(notice_key)

        if remaining == 5:
            notice = (
                "[ORCHESTRATOR STEP BUDGET: 5 LLM calls remain after this tool "
                "result, including the response that calls `return`. Focus and return early.]"
            )
        elif remaining == 2:
            notice = (
                "[ORCHESTRATOR STEP BUDGET: 2 LLM calls remain after this tool "
                "result, including `return`. Stop broad exploration and wrap up now.]"
            )
        elif is_search:
            notice = (
                "[ORCHESTRATOR STEP BUDGET: Only 1 LLM call remains after this "
                "tool result. Do not call any research tool again. Your next response "
                "MUST call `return` with the strongest evidence available.]"
            )
        else:
            notice = (
                "[ORCHESTRATOR STEP BUDGET: Only 1 LLM call remains after this "
                "tool result. Complete only the highest-value final action or call `return` now.]"
            )
        self._pending_orchestrator_budget_notice = "\n\n" + notice

    def _take_orchestrator_budget_notice(self) -> str:
        notice = self._pending_orchestrator_budget_notice or ""
        self._pending_orchestrator_budget_notice = None
        return notice

    def _orchestrator_budget_consumed(self) -> bool:
        return (
            self._orchestrator_step_limit is not None
            and self._orchestrator_steps_used >= self._orchestrator_step_limit
        )

    def _restrict_next_call_to_return(self) -> None:
        """Expose only return on the last ChatAPI step; keep a parser guard too."""
        return_tools = [
            tool
            for tool in self._all_tools_info
            if tool.get("function", {}).get("name") == "return"
        ]
        if not return_tools:
            return
        self.tools_info = list(return_tools)
        self.agent._tools_info = list(return_tools)
        prompt_state = self.state.prompt_state
        if isinstance(prompt_state, dict) and "tools_info" in prompt_state:
            prompt_state["tools_info"] = list(return_tools)

    def add_and_parse_llm_output(self, llm_output: Dict) -> Optional[ToolsRequest]:
        """Process LLM output, return tool requests or None."""
        summary_was_pending = (
            self._ares_0330_strict() and self._summary_triggered
        )
        parsed = self.agent.ingest_llm_output(llm_output)
        self.last_response = parsed.text

        if self._ares_0330_strict():
            return self._add_and_parse_llm_output_ares_0330(
                parsed, summary_was_pending
            )

        logger.debug(
            f"[SubAgent] {self.agent_name} turn={self.state.turn_count} | "
            f"preview={parsed.text[:100]}..."
        )

        # A valid return on the final allowed turn must win over budget checks.
        if parsed.tool_calls and any(
            call.get("function", "") == "return" for call in parsed.tool_calls
        ):
            return self._handle_function_calls(parsed.tool_calls)

        workflow = getattr(getattr(self.parent, "config", None), "workflow", "") or ""
        if self._orchestrator_budget_consumed() and "search" in workflow:
            # The just-ingested response consumed the final scheduler step. A
            # research call now could run, but there would be no LLM step left
            # to interpret it or call return, so preserve the current evidence.
            logger.warning(
                f"[SubAgent] {self.agent_name} final orchestrator step did not return"
            )
            self._pending_orchestrator_budget_notice = None
            for call in parsed.tool_calls or []:
                call_id = call.get("id", "")
                rejection = (
                    "[ORCHESTRATOR STEP BUDGET: This research tool call was "
                    "not executed because the branch's final LLM step must "
                    "be used for `return`.]"
                )
                self.agent.add_observation(
                    rejection, role="tool" if call_id else "user",
                    name="system" if call_id else None,
                    tool_call_id=call_id or None,
                )
            self._finish_and_return(
                self._best_effort_summary("final orchestrator step did not call return")
            )
            return None

        if self.agent.reached_max_turn():
            logger.warning(f"[SubAgent] {self.agent_name} max turn reached ({self.config.max_turn})")
            self._finish_and_return(self._best_effort_summary("maximum turn limit reached"))
            return None

        if self.agent.exceeded_max_token():
            logger.warning(f"[SubAgent] {self.agent_name} max token exceeded")
            self._finish_and_return(self._best_effort_summary("token limit reached"))
            return None

        if parsed.tool_calls:
            return self._handle_function_calls(parsed.tool_calls)

        # No valid tool calls parsed - inject error and let model retry
        if "<tool_call>" in parsed.text:
            self._inject_error(
                format_tool_call_parse_error(parsed.text)
            )
        else:
            self._inject_error(
                "ERROR: You must call a tool. Use `search` to find information, "
                "`open_page` to read a page, or `return` to report findings."
            )
        self.schedule_status = ScheduleStatus.WAITING
        return None

    def _add_and_parse_llm_output_ares_0330(
        self,
        parsed: ParsedLLMOutput,
        summary_was_pending: bool,
    ) -> Optional[ToolsRequest]:
        """Port the original SubAgent output state machine."""
        if self._deepsearch_active() and parsed.tool_calls:
            return_calls = [
                call for call in parsed.tool_calls
                if call.get("function", "") == "return"
            ]
            if return_calls:
                return self._handle_function_calls(return_calls)
            if not summary_was_pending:
                return self._handle_function_calls(parsed.tool_calls)
            self._finish_and_return(
                self._best_effort_summary(
                    "summary response attempted another research tool"
                ),
                environment_done=self._env_done_triggered,
            )
            return None

        if summary_was_pending:
            if self.agent.exceeded_max_token():
                self._finish_and_return(
                    "Branch finished but exceeded token limit.",
                    environment_done=self._env_done_triggered,
                )
                return None
            self._finish_and_return(
                parsed.text,
                environment_done=self._env_done_triggered,
            )
            return None

        if (
            self.config.enable_summary
            and self._should_trigger_ares_0330_summary()
        ):
            self._rollback_ares_0330(k=2)
            self._append_ares_0330_prompt(self.summary_prompt or "")
            self._summary_triggered = True

            if self.agent.exceeded_max_token():
                self._finish_and_return(
                    "Branch finished but exceeded token limit.",
                    environment_done=self._env_done_triggered,
                )
                return None

            # This intentionally preserves the 0330 control flow: the response
            # that crossed the threshold is immediately used as the handoff.
            self._finish_and_return(
                parsed.text,
                environment_done=self._env_done_triggered,
            )
            return None

        if self.agent.exceeded_max_token():
            self._finish_and_return(
                "Branch finished but exceeded token limit.",
                environment_done=self._env_done_triggered,
            )
            return None

        if parsed.tool_calls:
            return self._handle_function_calls(parsed.tool_calls)

        # No valid call survived the native/text fallback. Match the Single
        # harness: explain the formatting error and let this branch retry
        # instead of sending DeepSearch an unsupported synthetic `respond`.
        if "<tool_call>" in parsed.text:
            self._inject_error(
                format_tool_call_parse_error(parsed.text)
            )
        else:
            self._inject_error(
                "ERROR: You must call a tool. Use `search` to find information, "
                "`open_page` to read a page, or `return` to report findings."
            )
        self.schedule_status = ScheduleStatus.WAITING
        return None

    def _handle_function_calls(self, fn_calls: List[Dict]) -> Optional[ToolsRequest]:
        """Handle parsed function calls from sub-agent."""
        if self._ares_0330_strict():
            return self._handle_function_calls_ares_0330(fn_calls)
        tool_calls: List[ToolCall] = []

        # A return anywhere in a multi-call response is terminal and must win
        # regardless of the order chosen by the model.
        return_calls = [
            call for call in fn_calls if call.get("function", "") == "return"
        ]

        fn_calls = return_calls or fn_calls
        for fn_call in fn_calls:
            func_name = fn_call.get("function", "")
            arguments = fn_call.get("arguments", {})
            call_id = fn_call.get("id", "")

            if func_name == "return":
                # Sub-agent completed - return to main. The model may emit
                # `arguments` as a non-dict (bare string/scalar) or nest a
                # non-string object under "message", so coerce to a string before
                # slicing/handover.
                if isinstance(arguments, dict):
                    message = arguments.get("message", "")
                else:
                    message = arguments
                if not isinstance(message, str):
                    try:
                        message = json.dumps(message, ensure_ascii=False)
                    except (TypeError, ValueError):
                        message = str(message)
                logger.info(f"[SubAgent] {self.agent_name} RETURNING: {message[:100]}...")
                self._finish_and_return(message)
                return None

            elif func_name == "finish":
                # Sub-agents cannot call finish
                self._inject_error("Branch Agent cannot call finish. Use `return` tool instead.",
                                   tool_call_id=call_id)
                return None

            else:
                # Regular tool call - forward to environment
                # Store call_id so add_env_output can use it for the response
                self._pending_tool_call_ids.append(call_id)
                tool_calls.append(ToolCall(
                    tool_name=func_name,
                    arguments=arguments,
                    agent_id=self.agent_name,
                ))

        if tool_calls:
            self.schedule_status = ScheduleStatus.PENDING
            return ToolsRequest(tool_calls=tool_calls, agent_id=self.agent_name)

        return None

    def _handle_function_calls_ares_0330(
        self, fn_calls: List[Dict],
    ) -> Optional[ToolsRequest]:
        """Execute the first ordinary call, matching ARES 0330 ordering."""
        for fn_call in fn_calls:
            if not fn_call:
                continue
            func_name = fn_call.get("function", "")
            arguments = fn_call.get("arguments", {}) or {}
            call_id = fn_call.get("id", "")

            if func_name == "return":
                message = (
                    arguments.get("message", "")
                    if isinstance(arguments, dict)
                    else ""
                )
                self._finish_and_return(
                    message,
                    environment_done=self._env_done_triggered,
                )
                return None

            if func_name == "finish":
                self._inject_error(
                    "Branch Agent cannot call finish. Please Return to Main Agent First.",
                    tool_call_id=call_id,
                )
                return None

            self._pending_tool_call_ids.append(call_id)
            self.schedule_status = ScheduleStatus.PENDING
            return ToolsRequest(tool_calls=[ToolCall(
                tool_name=func_name,
                arguments=arguments,
                agent_id=self.agent_name,
            )], agent_id=self.agent_name)

        # Source asserts here; preserve a useful explicit failure rather than
        # silently leaving the branch in a non-runnable state.
        raise AssertionError(
            "ARES 0330 SubAgent received function calls but produced no tool call"
        )

    def add_env_output(self, env_output: EnvResult) -> None:
        """Add environment result to sub-agent context."""
        if self._ares_0330_strict():
            self._add_env_output_ares_0330(env_output)
            return
        observation = env_output.observation
        self.agent.record_reward(env_output.reward)

        if (env_output.info or {}).get("research_budget_exhausted"):
            logger.info(f"[SubAgent] {self.agent_name} research budget exhausted")
            self._finish_and_return(
                self._best_effort_summary("shared research budget exhausted")
            )
            return

        # Determine role: use "tool" if we have a pending tool_call_id (multi-tool response)
        # or if the last message was from the assistant
        if self._pending_tool_call_ids:
            role = "tool"
        elif self.state.messages and self.state.messages[-1]["role"] == "assistant":
            role = "tool"
        else:
            role = "user"

        # Attach the countdown to the final real result from this assistant
        # response, preserving native tool_call/tool-result pairing.
        pending_result_count = len(self._pending_tool_call_ids)
        if (
            self._pending_orchestrator_budget_notice
            and pending_result_count <= 1
        ):
            observation += self._take_orchestrator_budget_notice()

        # Use the tool_call_id from the pending tool call queue
        tool_call_id = self._pending_tool_call_ids.pop(0) if self._pending_tool_call_ids else None

        name = "environment" if role == "tool" else None
        self.agent.add_observation(
            observation, role=role, name=name, tool_call_id=tool_call_id
        )
        self.schedule_status = ScheduleStatus.WAITING

        # Check done
        if env_output.done:
            logger.info(f"[SubAgent] {self.agent_name} env done signal received")
            reason = (env_output.info or {}).get("finish_reason", "environment finished")
            self._finish_and_return(self._best_effort_summary(reason))
            self.parent.handle_environment_done(self.agent_name, str(reason))
            return

        # Check token limit after adding observation
        if self.agent.exceeded_max_token():
            logger.warning(f"[SubAgent] {self.agent_name} max token after env output")
            self._finish_and_return(
                self._best_effort_summary("token limit reached after observation")
            )

    def _add_env_output_ares_0330(self, env_output: EnvResult) -> None:
        """Port the original environment-output and done-summary flow."""
        observation = env_output.observation
        self.agent.record_reward(env_output.reward)

        role = "tool" if self._pending_tool_call_ids else "user"

        tool_call_id = (
            self._pending_tool_call_ids.pop(0)
            if self._pending_tool_call_ids
            else None
        )
        self.agent.add_observation(
            observation,
            role=role,
            name="environment" if role == "tool" else None,
            tool_call_id=tool_call_id,
        )
        self.schedule_status = ScheduleStatus.WAITING

        if (
            self.agent.exceeded_max_token()
            and (not self.config.enable_summary or self._summary_triggered)
        ):
            self._finish_and_return(
                "Branch finished but exceeded token limit. Final observation "
                f"snippet: {observation[:500]}...",
                environment_done=env_output.done,
            )
            return

        if env_output.done:
            self._append_ares_0330_prompt(self._done_prompt)
            self._summary_triggered = True
            self._env_done_triggered = True
            self.schedule_status = ScheduleStatus.WAITING
            return

        if (
            self.config.enable_summary
            and self._should_trigger_ares_0330_summary()
            and not self._summary_triggered
        ):
            self._rollback_ares_0330(k=2)
            self._append_ares_0330_prompt(self.summary_prompt or "")
            self._summary_triggered = True
            if self.agent.exceeded_max_token():
                self._finish_and_return(
                    "Branch finished but exceeded token limit.",
                    environment_done=False,
                )

    def _should_trigger_ares_0330_summary(
        self, threshold_ratio: float = 0.9,
    ) -> bool:
        if self._deepsearch_active():
            return deepsearch_context_headroom_reached(self)

        state = self.state
        response_state = state.response_state
        token_ids = getattr(response_state, "token_ids", None)
        if token_ids is not None:
            generated = int(token_ids.size(0))
            prompt_state = state.prompt_state
            prompt_tokens = (
                int(prompt_state.size(0))
                if hasattr(prompt_state, "size")
                else 0
            )
            total = prompt_tokens + generated
        else:
            built = self.backend.get_llm_input(
                state=state,
                max_tokens=self.config.max_tokens,
                max_seq_len=self.config.max_seq_len,
                agent_name=self.agent_name,
            )
            messages = built.get("messages", [])
            tools = built.get("tools")
            total = estimate_input_tokens(
                getattr(self.backend, "model", ""), messages, tools
            )
            prompt_data = state.prompt_state
            initial_messages = (
                prompt_data.get("messages", [])
                if isinstance(prompt_data, dict)
                else []
            )
            initial_tools = (
                prompt_data.get("tools_info")
                if isinstance(prompt_data, dict)
                else None
            )
            initial = estimate_input_tokens(
                getattr(self.backend, "model", ""),
                initial_messages,
                initial_tools,
            )
            generated = max(0, total - initial)

        return (
            generated >= self.config.max_tokens * threshold_ratio
            or total >= self.config.max_seq_len * threshold_ratio
        )

    def _rollback_ares_0330(self, k: int = 2) -> None:
        """Rollback the last k message entries and their backend state."""
        k = min(k, len(self.state.messages))
        if k <= 0:
            return

        removed = self.state.messages[-k:]
        cutoff_msg_idx = max(0, self.state.new_msg_idx - k)
        response_state = self.state.response_state
        token_msg_idx = getattr(response_state, "token_msg_idx", None)
        if token_msg_idx is not None:
            keep = int((token_msg_idx < cutoff_msg_idx).sum().item())
            for field in (
                "token_ids",
                "logprobs",
                "assistant_mask",
                "token_msg_idx",
            ):
                value = getattr(response_state, field, None)
                if value is not None:
                    setattr(response_state, field, value[:keep])
        else:
            messages = getattr(response_state, "messages", None)
            if messages is not None:
                del messages[-k:]
            assistant_count = sum(
                1 for message in removed
                if message.get("role") == "assistant"
            )
            raw_responses = getattr(response_state, "raw_responses", None)
            if raw_responses is not None and assistant_count:
                del raw_responses[-assistant_count:]

        del self.state.messages[-k:]
        self.state.new_msg_idx = cutoff_msg_idx
        self.agent.turn_count = max(0, self.agent.turn_count - k)
        self.agent._global_turn = max(0, self.agent._global_turn - k)
        self.state.turn_count = self.agent.turn_count

    def _append_ares_0330_prompt(self, prompt: str) -> None:
        self.agent.add_observation(prompt, role="user", name=None)
        self.schedule_status = ScheduleStatus.WAITING

    def handle_orchestrator_step_limit(self) -> None:
        """Return the best available evidence when this agent's step budget ends."""
        if not self.completed:
            self._finish_and_return(
                self._best_effort_summary("orchestrator step limit reached")
            )

    def handle_llm_error(self, error: str) -> None:
        """Retire only this branch while preserving its latest useful evidence."""
        if not self.completed:
            self._finish_and_return(self._best_effort_summary(f"LLM error: {error}"))

    def cancel_due_to_environment_done(self, reason: str) -> None:
        """Retire a sibling branch after the shared environment terminates."""
        if not self.completed:
            self._finish_and_return(self._best_effort_summary(reason))

    def _best_effort_summary(self, reason: str) -> str:
        """Build a useful handoff from the latest response and observations."""
        if self._deepsearch_active():
            return deepsearch_best_effort_handoff(self, reason)

        parts = []
        if self.last_response and self.last_response.strip():
            parts.append(self.last_response.strip())
        for message in reversed(self.state.messages):
            if message.get("role") not in ("tool", "user"):
                continue
            content = str(message.get("content", "")).strip()
            if content and content not in parts:
                parts.append(content)
            if len(parts) >= 3:
                break
        evidence = "\n\n".join(parts) or "No concrete evidence was recovered."
        return f"{evidence}\n\n[Stopped: {reason}]"

    def _finish_and_return(
        self,
        summary: str,
        environment_done: bool = False,
    ) -> None:
        """Mark sub-agent as finished and notify parent."""
        if self._deepsearch_active():
            summary = bound_deepsearch_handoff(summary)

        # Publish the sub-agent's result to the shared blackboard (no-op if the
        # blackboard scope is disabled), so the orchestrator can read structured
        # findings on its next turn.
        if self.agent.memory_view is not None:
            self.agent.memory_view.publish(f"result:{self.agent_name}", summary)
        self.agent.finish()
        self.status = "finished"
        self.schedule_status = ScheduleStatus.FINISHED
        self.parent.switch_to_main(
            summary=summary,
            agent_name=self.agent_name,
            done=environment_done,
        )

    def _inject_error(self, error_msg: str, tool_call_id: str = "") -> None:
        """Inject an error message into the sub-agent context."""
        if self._pending_orchestrator_budget_notice:
            error_msg += self._take_orchestrator_budget_notice()
        role = "tool" if tool_call_id else "user"
        self.agent.add_observation(
            error_msg,
            role=role,
            name="system" if role == "tool" else None,
            tool_call_id=tool_call_id or None,
        )
        self.schedule_status = ScheduleStatus.WAITING

    def get_trajectory(self) -> Dict[str, Any]:
        """Get training-compatible trajectory for this sub-agent."""
        return self.agent.get_trajectory()

    def get_segments(self) -> List[Dict[str, Any]]:
        """All trajectory segments (sealed compressions + live).

        Delegates to the wrapped Agent so BranchHarness.get_trajectory can treat
        sub-agents the same as the main agent (which is a raw Agent).
        """
        return self.agent.get_segments()
