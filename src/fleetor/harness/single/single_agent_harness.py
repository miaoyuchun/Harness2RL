"""SingleAgentHarness - a single-agent harness strictly aligned with R2E-Gym.

This is a config-switchable peer of ``BranchHarness``. It runs exactly ONE agent
(no sub-agents / branching) and is intended to reproduce R2E-Gym's single-agent
scaffold: the env wrapper supplies the R2E-Gym system prompt, the rendered
instance prompt (as the initial user observation), the R2E-Gym fn-calling toolset
(``search``/``file_editor``/``execute_bash``/``finish``), and the swebench-official
reward. Every tool call (including ``finish``) is forwarded verbatim to the
environment as a ``ToolsRequest`` — the env wrapper is responsible for translating
tool calls into in-sandbox CLI commands and for grading on ``finish``.

It reuses the same pluggable backend layer as ``BranchHarness``:
- ``vllm_tensor`` for ARES training (token-level trajectory)
- ``chat_api`` / ``vllm_api`` for evaluation (message-level trajectory)

so the ARES training interface (``create_backend`` + ``AgentState`` +
``get_trajectory`` tensor fields) is unchanged.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch

from fleetor.agent.agent import Agent, AgentConfig
from fleetor.compression.context_manager import ContextConfig, build_context_manager
from fleetor.harness.common.backend import AgentState, LLMBackend, create_backend
from fleetor.harness.common.branch_utils import format_tool_call_parse_error
from fleetor.harness.common.base import (
    BaseHarness,
    EnvResult,
    ScheduleStatus,
    ToolCall,
    ToolsRequest,
)
from fleetor.memory.store import MemoryConfig, MemoryStore

logger = logging.getLogger(__name__)


@dataclass
class SingleAgentHarnessConfig:
    """Configuration for the single-agent harness.

    Mirrors the relevant subset of ``BranchHarnessConfig`` (minus all
    branch/sub-agent fields).
    """

    # Token limits
    max_tokens: int = 32768          # Max new tokens per generation
    max_seq_len: int = 131072        # Max total sequence length

    # Turn limit
    max_turn: int = 64               # Absolute max turns before forced finish

    # Features
    enable_thinking: bool = False    # Enable thinking mode

    # Default system prompt (used only when the env does not supply one).
    # For R2E-Gym alignment the env wrapper supplies the aligned system prompt.
    default_system_prompt: str = (
        "You are a programming agent who is provided a github issue and "
        "repository bash environment and is tasked to solve certain tasks "
        "(e.g., file localization, testcase generation, code repair and editing "
        "etc) to resolve the issue."
    )

    # Backend selection
    backend_type: str = "vllm_tensor"  # 'vllm_tensor', 'chat_api', 'vllm_api'
    model: str = ""                    # Model name for API backends
    base_url: str = ""                 # API endpoint URL for API backends

    # Recover R2E-Gym-style `<function=...>` tool calls from assistant content
    # when native function-calling returns nothing (chat_api backend only).
    enable_xml_tool_fallback: bool = False

    # Tool-call wire format for the chat_api backend:
    #   "native" : native function-calling (send tools schema, parse tool_calls).
    #   "xml"    : R2E-Gym XML mode (no native tools; parse `<function=...>` text).
    tool_call_format: str = "native"

    # Temperature (kept for parity with BranchHarnessConfig consumers)
    temperature: float = 1.0

    # Per-agent context management + memory (default off → zero behavior change)
    context: Optional[ContextConfig] = None
    memory: Optional[MemoryConfig] = None


# Tool names that terminate the episode (mirror R2E-Gym finish_tools).
FINISH_TOOL_NAMES = {"finish", "submit"}


class SingleAgentHarness(BaseHarness):
    """Single-agent harness (R2E-Gym-aligned).

    Lifecycle (one agent only):
        reset() -> [get_llm_input() -> add_llm_output() -> step env ->
                    add_env_output()]* -> get_trajectory()

    All LLM I/O is delegated to a pluggable backend (same as BranchHarness),
    keeping orchestration logic backend-agnostic and training-compatible.
    """

    def __init__(
        self,
        config: SingleAgentHarnessConfig,
        backend: Optional[LLMBackend] = None,
    ):
        self.config = config
        self._status = ScheduleStatus.WAITING

        if backend is not None:
            self.backend = backend
        else:
            self.backend = create_backend(
                backend_type=getattr(config, "backend_type", "vllm_tensor"),
                model=getattr(config, "model", ""),
                base_url=getattr(config, "base_url", ""),
                enable_xml_tool_fallback=getattr(
                    config, "enable_xml_tool_fallback", False
                ),
                tool_call_format=getattr(config, "tool_call_format", "native"),
            )

        # The single agent (built in reset()); context/memory default to off.
        self.agent: Optional[Agent] = None
        self._memory_store = MemoryStore(config.memory or MemoryConfig())

        self.tokenizer = None
        self.tools_info: List[Dict] = []
        self._pending_tool_call_id: Optional[str] = None
        # On max-turn truncation we send one synthetic finish so the env grades
        # the container's current state (mirrors eval's lazy get_reward). This
        # guards against re-sending it.
        self._final_grade_sent: bool = False

    # ---- delegating views onto the agent (keep prior public attribute names) --
    @property
    def state(self) -> Optional[AgentState]:
        return self.agent.state if self.agent else None

    @property
    def turn_count(self) -> int:
        return self.agent.turn_count if self.agent else 0

    @property
    def reward(self) -> List[float]:
        return self.agent.reward if self.agent else []

    @property
    def completed(self) -> bool:
        return self.agent.completed if self.agent else False

    @property
    def schedule_status(self) -> ScheduleStatus:
        return self._status

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def reset(
        self,
        prompt: Dict[str, Any],
        tokenizer: Any = None,
        tools_info: List[Dict[str, Any]] = None,
    ) -> None:
        """Initialize with task prompt and tools."""
        self.tokenizer = tokenizer
        self.tools_info = tools_info or []
        self._pending_tool_call_id = None
        self._final_grade_sent = False

        if self.backend.requires_tokenizer and tokenizer:
            if hasattr(self.backend, "set_tokenizer"):
                self.backend.set_tokenizer(tokenizer)

        # Fresh memory store per episode (recall is a no-op unless persist on).
        self._memory_store = MemoryStore(self.config.memory or MemoryConfig())

        self.agent = Agent(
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

        if "input_ids" in prompt:
            # Pre-tokenized input (from ARES) — use directly as prompt_state.
            self.agent.start_from_tokens(prompt["input_ids"])
        else:
            obs_text = prompt.get("observation", "")
            system_msg = prompt.get("system_prompt") or self.config.default_system_prompt
            chat = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": obs_text},
            ]
            self.agent.start_from_chat(chat, self.tools_info)

        self._status = ScheduleStatus.WAITING
        logger.info(
            f"[SingleAgentHarness] Reset | backend={type(self.backend).__name__} | "
            f"tools={[t['function']['name'] for t in self.tools_info]} | "
            f"max_turn={self.config.max_turn}"
        )

    # ------------------------------------------------------------------
    # Scheduling / LLM input
    # ------------------------------------------------------------------

    def get_active_agents(self) -> List[str]:
        if not self.completed and self._status == ScheduleStatus.WAITING:
            return ["main"]
        return []

    def get_llm_input(self, agent_id: Optional[str] = None) -> Dict[str, Any]:
        if self.completed:
            return {}
        self._status = ScheduleStatus.GENERATING
        # Agent.get_llm_input applies memory injection + compression (both no-op
        # by default) before delegating to the backend.
        return self.agent.get_llm_input()

    # ------------------------------------------------------------------
    # LLM output handling
    # ------------------------------------------------------------------

    def add_llm_output(
        self,
        llm_output: Dict[str, Any],
        agent_id: Optional[str] = None,
    ) -> Optional[ToolsRequest]:
        """Process the agent's LLM output via the backend, route tool calls to env."""
        if self.completed:
            return None

        parsed = self.agent.ingest_llm_output(llm_output)

        if parsed.tool_calls:
            return self._handle_function_calls(parsed.tool_calls)

        # No tool call parsed.
        if self.agent.reached_max_turn():
            # Truncation: the model never called finish. Send ONE synthetic finish
            # so the env grades the container's current state (matches eval's lazy
            # get_reward and R2E-Gym, which scores on loop exit regardless of
            # whether the agent submitted). The env's finish path returns done=True,
            # and add_env_output then calls _handle_done with the reward recorded.
            if not self._final_grade_sent:
                self._final_grade_sent = True
                return self._handle_function_calls([
                    {"function": "finish",
                     "arguments": {"command": "submit"},
                     "id": "final_grade"}
                ])
            self._handle_done()
            return None

        if getattr(self.config, "tool_call_format", "native") == "xml":
            self._inject_observation(
                "ERROR: No valid function call found. You must call exactly one "
                "function using the format:\n"
                "<function=FUNCTION_NAME>\n"
                "<parameter=PARAM_NAME>value</parameter>\n"
                "</function>\n"
                "Make sure to start with <function= and end with </function>.",
                role="tool",
            )
        elif "<tool_call>" in parsed.text:
            self._inject_observation(
                format_tool_call_parse_error(parsed.text),
                role="tool",
            )
        else:
            self._inject_observation(
                "ERROR: You must call a tool. Use one of the provided functions "
                "(e.g. `execute_bash`, `file_editor`, `search`) or `finish` to submit.",
                role="tool",
            )
        self._status = ScheduleStatus.WAITING
        return None

    def _handle_function_calls(self, fn_calls: List[Dict]) -> Optional[ToolsRequest]:
        """Forward the first function call to the environment.

        R2E-Gym executes a single tool call per turn; we mirror that by taking the
        first parsed call. ``finish``/``submit`` is forwarded too (the env wrapper
        finalizes and grades on finish).
        """
        if not fn_calls:
            return None

        fn_call = fn_calls[0]
        func_name = fn_call.get("function", "")
        arguments = fn_call.get("arguments", {})
        call_id = fn_call.get("id", "")

        self._pending_tool_call_id = call_id
        self._status = ScheduleStatus.PENDING
        return ToolsRequest(
            tool_calls=[
                ToolCall(tool_name=func_name, arguments=arguments, agent_id="main")
            ],
            agent_id="main",
        )

    # ------------------------------------------------------------------
    # Environment output handling
    # ------------------------------------------------------------------

    def add_env_output(
        self,
        env_output: EnvResult,
        agent_id: Optional[str] = None,
    ) -> None:
        observation = env_output.observation
        self.agent.record_reward(env_output.reward)

        tool_call_id = self._pending_tool_call_id
        self._pending_tool_call_id = None

        msgs = self.agent.state.messages
        role = (
            "tool"
            if msgs and msgs[-1]["role"] == "assistant"
            else "user"
        )
        self._inject_observation(observation, role=role, tool_call_id=tool_call_id)

        if env_output.done:
            self._handle_done()

    def _inject_observation(
        self,
        observation: str,
        role: str = "tool",
        tool_call_id: Optional[str] = None,
    ) -> None:
        self.agent.add_observation(observation, role=role, tool_call_id=tool_call_id)
        self._status = ScheduleStatus.WAITING

        if self.agent.exceeded_max_token():
            self._handle_done()

    def _handle_done(self) -> None:
        self.agent.finish()
        self._status = ScheduleStatus.FINISHED
        logger.info(f"[SingleAgentHarness] Finished | turns={self.turn_count}")

    def is_finished(self) -> bool:
        return self.completed

    def handle_orchestrator_step_limit(
        self, agent_id: Optional[str] = None,
    ) -> Optional[ToolsRequest]:
        """Gracefully submit when the orchestrator-owned budget is exhausted."""
        if self.completed or agent_id not in (None, "main"):
            return None
        if self._final_grade_sent:
            self._handle_done()
            return None

        self._final_grade_sent = True
        finish_schema = next(
            (t.get("function", {}) for t in self.tools_info
             if t.get("function", {}).get("name") in FINISH_TOOL_NAMES),
            {},
        )
        properties = finish_schema.get("parameters", {}).get("properties", {})
        if "answer" in properties:
            arguments = {
                "answer": (self.agent.last_response or "").strip(),
                "explanation": "Best-effort submission at the orchestrator step limit.",
            }
        else:
            arguments = {"command": "submit"}
        self._pending_tool_call_id = "orchestrator_step_limit"
        self._status = ScheduleStatus.PENDING
        return ToolsRequest(
            tool_calls=[ToolCall(
                tool_name=finish_schema.get("name", "finish"),
                arguments=arguments,
                agent_id="main",
            )],
            agent_id="main",
        )

    # ------------------------------------------------------------------
    # Trajectory
    # ------------------------------------------------------------------

    def get_trajectory(self) -> Dict[str, Any]:
        segments = self.agent.get_segments()
        final_reward = max(sum(self.reward), 0) if self.reward else 0.0

        # Tensor backend (training): concatenate per-segment trajectories. With a
        # single segment (no compression) this is identical to the prior output.
        first = segments[0] if segments else {}
        if hasattr(first.get("input_ids", None), "size"):
            from fleetor.agent.trajectory import assemble_tensor_trajectory
            seg_reward = (self.config.context.segment_reward
                          if self.config.context else "split")
            traj = assemble_tensor_trajectory(
                segments, final_reward, segment_reward=seg_reward,
            )
            traj["msg_infos"] = [
                {"idx": i, "role": m["role"]} for i, m in enumerate(self.state.messages)
            ]
            traj["eval_metrics"] = self.get_eval_metrics()
            traj["agent_metadata_by_sample_index"] = {
                index: {"agent_type": "main", "agent_name": self.agent.agent_id}
                for index in traj["sample_index"].unique().tolist() if index >= 0
            }
            return traj

        # Non-tensor backend (ChatAPI/VLLMAPI) — message-level trajectory.
        traj = self.backend.get_trajectory(
            self.state, self.config.max_tokens, self.config.max_seq_len
        )
        traj["eval_metrics"] = self.get_eval_metrics()
        traj["env_reward"] = final_reward
        traj["tools_info"] = self.tools_info
        return traj

    def get_eval_metrics(self) -> Dict[str, Any]:
        return {
            "num_sub_agents": 0,
            "main_turns": self.turn_count,
            "reward": max(sum(self.reward), 0) if self.reward else 0.0,
        }

    # ------------------------------------------------------------------
    # Optional branch-API shims (no branches in single-agent mode)
    # ------------------------------------------------------------------

    @property
    def active_branches(self) -> List[str]:
        return []

    def get_branch_status(self, branch_name: str) -> Optional[ScheduleStatus]:
        return None

    def is_branch_finished(self, branch_name: str) -> bool:
        return True

    def get_sub_trajectory(self, branch_name: str) -> Dict[str, Any]:
        return {}
