"""ParallelHarness — N independent agents working the same task concurrently.

Rewritten (Phase 11) to drive its agents through the shared ``Agent`` + ``LLMBackend``
abstraction, exactly like ``SingleAgentHarness`` and ``BranchHarness``. This makes
ParallelHarness backend-agnostic: it runs in eval (chat_api, message-level,
tokenizer=None) and in ARES training (vllm_tensor, token-level) with no code
changes — the backend layer adapts message vs. token I/O.

Model: all agents are spawned at reset() and run in parallel each round (the
orchestrator's async path calls get_active_agents() → N ids → asyncio.gather over
per-agent LLM calls). Every agent shares the same initial system prompt and the
same task observation; the parallelism is the only degree of freedom (N attempts).
Each agent keeps its own context window and trajectory. Tool calls route back
per-agent by ``agent_id``. The episode ends when all agents complete.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch

from fleetor.agent.agent import Agent, AgentConfig
from fleetor.compression.context_manager import ContextConfig, build_context_manager
from fleetor.harness.common.backend import LLMBackend, create_backend
from fleetor.harness.common.base import (
    BaseHarness,
    EnvResult,
    ScheduleStatus,
    ToolCall,
    ToolsRequest,
)

logger = logging.getLogger(__name__)

_DEFAULT_SYSTEM_PROMPT = (
    "You are an expert software engineer working to solve a task.\n"
    "Explore the environment, make the necessary changes, verify them, and call "
    "`finish` to submit when you are confident the task is complete.\n"
    "Work entirely on your own — never ask for confirmation; resolve every decision "
    "yourself and proceed to completion."
)


@dataclass
class ParallelHarnessConfig:
    """Configuration for the parallel multi-agent harness."""

    max_agents: int = 3
    max_turns_per_agent: int = 30
    max_tokens_per_agent: int = 32768
    max_seq_len: int = 131072
    enable_thinking: bool = False
    train_all_agents: bool = True
    planner_loss_weight: float = 1.0
    coder_loss_weight: float = 1.0
    # Shared initial system prompt used for every agent when a spec omits its own.
    system_prompt: str = _DEFAULT_SYSTEM_PROMPT

    # Backend selection (same knobs as Single/Branch configs).
    backend_type: str = "vllm_tensor"   # 'vllm_tensor' | 'chat_api' | 'vllm_api'
    model: str = ""
    base_url: str = ""
    enable_xml_tool_fallback: bool = False
    tool_call_format: str = "native"

    # Per-agent context compression (default off → NoOp).
    context: Optional[ContextConfig] = None


class ParallelHarness(BaseHarness):
    """Multi-agent harness: N independent agents run the same task in parallel."""

    def __init__(
        self,
        config: ParallelHarnessConfig,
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
                enable_xml_tool_fallback=getattr(config, "enable_xml_tool_fallback", False),
                tool_call_format=getattr(config, "tool_call_format", "native"),
            )

        self.tokenizer = None
        self.tools_info: List[Dict] = []
        self.agents: Dict[str, Agent] = {}
        self.completed = False
        # Per-agent pending tool-call id (for chat_api tool_call_id round-tripping).
        self._pending_tool_call_id: Dict[str, Optional[str]] = {}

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
        """Spawn all parallel agents from the prompt.

        ``prompt`` may carry ``agent_specs`` (list of ``{agent_id, role,
        system_prompt}``); otherwise ``max_agents`` agents are created with the
        shared default system prompt. Token path (ARES): ``input_ids`` seeds every
        agent's prompt_state. Message path (eval): ``observation`` + system prompt.
        """
        self.tokenizer = tokenizer
        self.tools_info = tools_info or []
        self.agents = {}
        self._pending_tool_call_id = {}
        self.completed = False

        if self.backend.requires_tokenizer and tokenizer:
            if hasattr(self.backend, "set_tokenizer"):
                self.backend.set_tokenizer(tokenizer)

        specs = prompt.get("agent_specs") or []
        if not specs:
            # Default: max_agents agents sharing the same system prompt.
            specs = [
                {"agent_id": f"agent_{i}", "role": "coder",
                 "system_prompt": self.config.system_prompt}
                for i in range(max(1, self.config.max_agents))
            ]

        input_ids = prompt.get("input_ids")
        observation = prompt.get("observation", "")

        for spec in specs:
            agent_id = spec.get("agent_id", spec.get("id", f"agent_{len(self.agents)}"))
            role = spec.get("role", "coder")
            system = spec.get("system_prompt") or self.config.system_prompt

            agent = Agent(
                agent_id=agent_id,
                backend=self.backend,
                config=AgentConfig(
                    max_tokens=self.config.max_tokens_per_agent,
                    max_seq_len=self.config.max_seq_len,
                    max_turn=self.config.max_turns_per_agent,
                    enable_thinking=self.config.enable_thinking,
                ),
                role=role,
                tokenizer=tokenizer,
                context_manager=build_context_manager(self.config.context),
            )

            if input_ids is not None:
                # Pre-tokenized ARES prompt: every agent shares the same start
                # tensor but evolves an independent AgentState.
                agent.start_from_tokens(input_ids)
                agent._system_prompt = system
                agent._tools_info = list(self.tools_info)
            else:
                chat = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": observation},
                ]
                agent.start_from_chat(chat, self.tools_info)

            self.agents[agent_id] = agent
            self._pending_tool_call_id[agent_id] = None

        self._status = ScheduleStatus.WAITING
        logger.info(
            f"[ParallelHarness] Reset | backend={type(self.backend).__name__} | "
            f"agents={list(self.agents.keys())} | "
            f"tools={[t['function']['name'] for t in self.tools_info]}"
        )

    # ------------------------------------------------------------------
    # Scheduling / LLM input
    # ------------------------------------------------------------------

    def get_active_agents(self) -> List[str]:
        return [
            aid for aid, agent in self.agents.items()
            if not agent.completed and agent.schedule_status == ScheduleStatus.WAITING
        ]

    def get_llm_input(self, agent_id: Optional[str] = None) -> Dict[str, Any]:
        if self.completed:
            return {}
        if agent_id and agent_id in self.agents:
            agent = self.agents[agent_id]
            if agent.completed:
                return {}
            self._status = ScheduleStatus.GENERATING
            return agent.get_llm_input()
        # No id: first waiting agent (sequential fallback).
        for agent in self.agents.values():
            if not agent.completed and agent.schedule_status == ScheduleStatus.WAITING:
                self._status = ScheduleStatus.GENERATING
                return agent.get_llm_input()
        return {}

    # ------------------------------------------------------------------
    # LLM output handling
    # ------------------------------------------------------------------

    def add_llm_output(
        self,
        llm_output: Dict[str, Any],
        agent_id: Optional[str] = None,
    ) -> Optional[ToolsRequest]:
        name = llm_output.get("_agent_name") or agent_id
        if not name or name not in self.agents:
            return None

        agent = self.agents[name]
        if agent.completed:
            return None

        parsed = agent.ingest_llm_output(llm_output)

        if parsed.tool_calls:
            return self._handle_function_calls(name, parsed.tool_calls)

        # No tool call parsed.
        if agent.reached_max_turn() or agent.exceeded_max_token():
            agent.finish()
            self._check_all_done()
            return None

        # Nudge the agent to emit a valid tool call.
        agent.add_observation(
            "ERROR: You must call a tool. Use one of the provided functions or "
            "`finish` to submit.",
            role="tool",
        )
        agent.schedule_status = ScheduleStatus.WAITING
        return None

    def _handle_function_calls(
        self, agent_id: str, fn_calls: List[Dict]
    ) -> Optional[ToolsRequest]:
        """Forward the first function call to the environment (one call per turn)."""
        if not fn_calls:
            return None
        agent = self.agents[agent_id]
        fn_call = fn_calls[0]
        func_name = fn_call.get("function", "")
        arguments = fn_call.get("arguments", {})
        call_id = fn_call.get("id", "")

        if func_name in ("finish", "submit"):
            agent.finish()

        self._pending_tool_call_id[agent_id] = call_id
        agent.schedule_status = ScheduleStatus.PENDING
        self._check_all_done()
        return ToolsRequest(
            tool_calls=[ToolCall(tool_name=func_name, arguments=arguments, agent_id=agent_id)],
            agent_id=agent_id,
        )

    # ------------------------------------------------------------------
    # Environment output handling
    # ------------------------------------------------------------------

    def add_env_output(
        self,
        env_output: EnvResult,
        agent_id: Optional[str] = None,
    ) -> None:
        if not agent_id or agent_id not in self.agents:
            return
        agent = self.agents[agent_id]
        agent.record_reward(env_output.reward)

        tool_call_id = self._pending_tool_call_id.get(agent_id)
        self._pending_tool_call_id[agent_id] = None

        msgs = agent.state.messages
        role = "tool" if msgs and msgs[-1]["role"] == "assistant" else "user"
        agent.add_observation(env_output.observation, role=role, tool_call_id=tool_call_id)
        agent.schedule_status = ScheduleStatus.WAITING

        if env_output.done or agent.exceeded_max_token():
            agent.finish()

        self._check_all_done()

    def _check_all_done(self):
        if self.agents and all(a.completed for a in self.agents.values()):
            self.completed = True
            self._status = ScheduleStatus.FINISHED

    def is_finished(self) -> bool:
        return self.completed

    # ------------------------------------------------------------------
    # Trajectory
    # ------------------------------------------------------------------

    def _overall_reward(self) -> float:
        overall = 0.0
        for agent in self.agents.values():
            r = sum(agent.reward) if agent.reward else 0.0
            overall = max(overall, r)
        return overall

    def get_trajectory(self) -> Dict[str, Any]:
        overall_reward = self._overall_reward()
        agents = list(self.agents.values())
        if not agents:
            return {}

        # Probe backend kind from the first agent's live segment.
        first_seg = agents[0].get_segments()
        is_tensor = bool(first_seg) and hasattr(first_seg[0].get("input_ids", None), "size")

        if is_tensor:
            from fleetor.agent.trajectory import assemble_tensor_trajectory
            seg_reward = self.config.context.segment_reward if self.config.context else "split"

            trajs: List[Dict[str, Any]] = []
            sample_idx = 0
            for agent in agents:
                segs = agent.get_segments()
                weight = (self.config.planner_loss_weight if agent.role == "planner"
                          else self.config.coder_loss_weight)
                asm = assemble_tensor_trajectory(
                    segs, overall_reward,
                    base_sample_index=sample_idx, loss_weight=weight,
                    segment_reward=seg_reward,
                )
                trajs.append(asm)
                sample_idx += max(1, len([s for s in segs
                                          if hasattr(s.get("input_ids", None), "size")]))

            ret = copy.deepcopy(trajs[0])
            for traj in trajs[1:]:
                for key in ("input_ids", "attention_mask", "logprobs", "assistant_mask",
                            "token_msg_idx", "msg_idxes", "env_scores", "sample_index",
                            "loss_weight", "prompt_mask"):
                    if key in ret and key in traj:
                        ret[key] = torch.cat((ret[key], traj[key]))

            # Length-alignment safety check (mirrors BranchHarness).
            if "input_ids" in ret:
                expected_len = ret["input_ids"].size(0)
                for key in ("attention_mask", "logprobs", "assistant_mask",
                            "token_msg_idx", "msg_idxes", "env_scores", "sample_index",
                            "loss_weight", "prompt_mask"):
                    if key in ret and hasattr(ret[key], "size") and ret[key].size(0) != expected_len:
                        cur = ret[key].size(0)
                        if cur > expected_len:
                            ret[key] = ret[key][:expected_len]
                        else:
                            pad = torch.zeros(expected_len - cur, dtype=ret[key].dtype)
                            ret[key] = torch.cat((ret[key], pad))

            ret["eval_metrics"] = self.get_eval_metrics()
            return ret

        # Non-tensor backend (chat_api / vllm_api): message-level trajectory.
        # Return the first agent's trajectory as the canonical shape, plus overall
        # reward + per-agent messages for inspection.
        traj = self.backend.get_trajectory(
            agents[0].state, self.config.max_tokens_per_agent, self.config.max_seq_len
        )
        traj["eval_metrics"] = self.get_eval_metrics()
        traj["env_reward"] = overall_reward
        traj["reward"] = [overall_reward]
        traj["tools_info"] = self.tools_info
        traj["agent_messages"] = {
            aid: list(a.state.messages) for aid, a in self.agents.items()
        }
        return traj

    def get_eval_metrics(self) -> Dict[str, Any]:
        return {
            "num_agents": len(self.agents),
            "total_turns": sum(a.turn_count for a in self.agents.values()),
            "reward": self._overall_reward(),
        }
