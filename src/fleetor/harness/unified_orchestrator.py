"""UnifiedOrchestrator - harness-agnostic execution loop.

Combines any BaseHarness with any BaseEnvAdapter to run evaluation episodes.
Supports both API-based (OpenAI-compatible) and tensor-based (vLLM) LLM calls.
Supports parallel sub-agent execution via asyncio.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional

from fleetor.env.base_adapter import BaseEnvAdapter
from fleetor.harness.common.base import BaseHarness, EnvResult, ScheduleStatus, ToolsRequest
from fleetor.harness.common.backend.base import (
    estimate_input_tokens,
    TOKEN_ESTIMATE_MARGIN,
    MIN_OUTPUT_TOKENS,
)

logger = logging.getLogger(__name__)

# Injectable async hooks (Phase 2 seam). When omitted, the orchestrator uses its
# own HTTP LLM dispatch + the synchronous env.step (the eval default). An external
# driver (e.g. ARES training) injects its own engine-backed / EnvManager-backed
# coroutines so the SAME driving loop runs for both inference and training.
# Both take an optional agent_id (which harness agent issued the call) so an
# injected driver can give concurrent branch requests a unique per-agent id.
GenerateFn = Callable[..., Awaitable[Optional[Dict[str, Any]]]]
EnvStepFn = Callable[..., Awaitable[List[EnvResult]]]


@dataclass
class OrchestratorConfig:
    """Configuration for the unified orchestrator."""
    # Legacy global scheduler-cycle cap. None disables it.
    max_steps: Optional[int] = 200
    # Per-agent orchestrator-step budgets. A successful LLM dispatch charges
    # exactly the agent that produced it; parallel subagents do not share steps.
    max_main_steps: Optional[int] = None
    max_subagent_steps: Optional[int] = None
    llm_backend: str = "api"  # "api" or "tensor"
    # API backend settings
    model: str = ""
    api_base: str = ""
    api_key: str = ""
    # None => omit the temperature parameter entirely (some hosted models, e.g.
    # vertex.claude-*, reject any temperature and 400 if it is sent).
    temperature: Optional[float] = 1.0
    # Timeout
    step_timeout: float = 300.0
    # Per-LLM-request timeout (seconds), passed to litellm / OpenAI client.
    # Prevents a hung ChatAPI call from blocking the episode indefinitely.
    request_timeout: float = 120.0
    # Model context window (input + completion). When >0, the chat_api path clamps
    # max_tokens so input_tokens + max_tokens <= context_window, avoiding 400s when
    # the accumulated conversation approaches the model limit. 0 = no clamp.
    context_window: int = 0
    # Parallel sub-agent execution
    enable_parallel: bool = True
    # LLM-call retry (transient errors: proxy drops, timeouts, 5xx, empty resp)
    num_retries: int = 3
    retry_backoff: float = 2.0


class UnifiedOrchestrator:
    """Harness-agnostic execution loop.

    Usage:
        harness = BranchHarness(config)  # or ParallelHarness, etc.
        env = PaasSandboxAdapter(...)
        orch = UnifiedOrchestrator(harness, env, config)
        trajectory = orch.run_episode()
    """

    def __init__(
        self,
        harness: BaseHarness,
        env: BaseEnvAdapter,
        config: OrchestratorConfig,
        tokenizer: Any = None,
        generate: Optional[GenerateFn] = None,
        env_step: Optional[EnvStepFn] = None,
        system_prompt: Optional[str] = None,
    ):
        self.harness = harness
        self.env = env
        self.config = config
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self._step_count = 0
        self._agent_step_counts: Dict[str, int] = {}
        # Phase 2 injectable seam. Default to the orchestrator's own HTTP LLM
        # dispatch + synchronous env.step (eval behavior, byte-identical). An
        # external async driver supplies its own coroutines for train==infer.
        self._generate: GenerateFn = generate or self._default_generate
        self._env_step: EnvStepFn = env_step or self._default_env_step

    def run_episode(self, instance_id: Optional[str] = None) -> Dict[str, Any]:
        """Run a complete evaluation episode.

        Returns the training-compatible trajectory dict.
        """
        if self.config.enable_parallel:
            return self._run_episode_parallel(instance_id)
        return self._run_episode_sequential(instance_id)

    async def run_episode_async(
        self,
        instance_id: Optional[str] = None,
        *,
        max_empty_gens: int = 500,
        setup_timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run one episode on the caller's event loop using injected hooks.

        The caller owns env.close(), including on cancellation. Blocking setup and
        final reward collection run in the loop's executor. Cancelling the await
        does not kill an already running executor thread; environment clients must
        implement their own request timeouts. Instances must not run concurrently.
        """
        if max_empty_gens <= 0:
            raise ValueError("max_empty_gens must be positive")
        loop = asyncio.get_running_loop()
        setup = loop.run_in_executor(None, self._setup_episode, instance_id)
        await asyncio.wait_for(setup, timeout=setup_timeout)
        self._step_count = 0
        self._empty_gen_count = 0
        await self._async_main_loop(max_empty_gens)
        return await loop.run_in_executor(None, self._finalize_episode)

    def _setup_episode(self, instance_id: Optional[str] = None) -> None:
        """Common episode setup: reset env and harness."""
        # 1. Reset environment
        env_info = self.env.reset(instance_id)
        observation = env_info["observation"]
        tools_info = env_info["tools_info"]

        # 2. Reset harness
        system_prompt = env_info.get("system_prompt") or self.system_prompt or "You are a helpful agent."
        prompt = {"observation": observation, "system_prompt": system_prompt}
        prompt["orchestrator_step_limits"] = {
            "main": self.config.max_main_steps,
            "subagent": self.config.max_subagent_steps,
        }
        if "user_prompt" in env_info:
            prompt["user_prompt"] = env_info["user_prompt"]
        if "input_ids" in env_info:
            prompt["input_ids"] = env_info["input_ids"]
        if "sub_agent_tools_info" in env_info:
            prompt["sub_agent_tools_info"] = env_info["sub_agent_tools_info"]
        if hasattr(self, "_agent_specs") and self._agent_specs:
            prompt["agent_specs"] = self._agent_specs
        self.harness.reset(prompt=prompt, tokenizer=self.tokenizer, tools_info=tools_info)
        self._agent_step_counts = {}

    def _finalize_episode(self) -> Dict[str, Any]:
        """Common episode finalization: get trajectory."""
        trajectory = self.harness.get_trajectory()
        trajectory["total_steps"] = self._step_count
        trajectory["orchestrator_steps"] = dict(self._agent_step_counts)
        trajectory["total_agent_steps"] = sum(self._agent_step_counts.values())
        trajectory.setdefault("eval_metrics", {})["orchestrator_steps"] = dict(
            self._agent_step_counts
        )
        trajectory["env_reward"] = self.env.get_reward()
        logger.info(
            f"[Orchestrator] Episode done | steps={self._step_count} | "
            f"reward={trajectory.get('env_reward', 0)}"
        )
        return trajectory

    def _global_budget_available(self) -> bool:
        return self.config.max_steps is None or self._step_count < self.config.max_steps

    def _agent_step_limit(self, agent_id: str) -> Optional[int]:
        return (
            self.config.max_main_steps
            if agent_id == "main"
            else self.config.max_subagent_steps
        )

    def _agent_budget_exhausted(self, agent_id: str) -> bool:
        limit = self._agent_step_limit(agent_id)
        return limit is not None and self._agent_step_counts.get(agent_id, 0) >= limit

    def _record_agent_step(self, agent_id: str) -> None:
        self._agent_step_counts[agent_id] = self._agent_step_counts.get(agent_id, 0) + 1

    def _sync_agent_step_budget(
        self,
        agent_id: str,
        used_steps: Optional[int] = None,
    ) -> None:
        """Tell the harness the exact budget snapshot owned by this scheduler.

        When ``used_steps`` is supplied, it includes the LLM response that has
        just completed but has not yet been ingested by the harness. This lets
        a branch attach a countdown notice to that response's real tool result,
        so the notice is visible on the next LLM call without adding an
        unmatched synthetic tool message.
        """
        setter = getattr(self.harness, "set_orchestrator_step_budget", None)
        if not callable(setter):
            return
        setter(
            agent_id=agent_id,
            used_steps=(
                self._agent_step_counts.get(agent_id, 0)
                if used_steps is None
                else used_steps
            ),
            max_steps=self._agent_step_limit(agent_id),
        )

    # ─────────────────────────────────────────────────────────────────────
    # Sequential execution (original behavior)
    # ─────────────────────────────────────────────────────────────────────

    def _run_episode_sequential(self, instance_id: Optional[str] = None) -> Dict[str, Any]:
        """Sequential episode runner (original behavior)."""
        self._setup_episode(instance_id)

        self._step_count = 0
        self._empty_gen_count = 0
        max_empty_gens = 500
        while not self.harness.is_finished() and self._global_budget_available():
            advanced = self._run_one_step()
            if advanced:
                self._step_count += 1
                self._empty_gen_count = 0
            else:
                self._empty_gen_count += 1
                if self._empty_gen_count >= max_empty_gens:
                    logger.warning(
                        f"[Orchestrator] Hit max empty generations ({max_empty_gens}), terminating."
                    )
                    break

        return self._finalize_episode()

    def _run_one_step(self) -> bool:
        """Execute one step: LLM inference -> tool execution -> result feedback."""
        active_agents = self.harness.get_active_agents()
        if not active_agents:
            return False

        progress = False
        for agent_id in active_agents:
            if self._agent_budget_exhausted(agent_id):
                tool_request = self.harness.handle_orchestrator_step_limit(agent_id)
                if tool_request and tool_request.tool_calls:
                    self._execute_tools(tool_request)
                return True

            llm_input = self.harness.get_llm_input(agent_id=agent_id)
            if not llm_input:
                continue

            llm_output = self._call_llm(llm_input)
            if llm_output is None:
                continue
            if isinstance(llm_output, dict) and llm_output.get("_llm_error"):
                handled = self.harness.add_llm_error(
                    llm_output["_llm_error"], agent_id=agent_id
                )
                progress = progress or handled
                break

            gen_len = 0
            input_ids = llm_output.get("input_ids") if isinstance(llm_output, dict) else None
            if input_ids is not None:
                prompt_len = llm_input["input_ids"].size(1) if "input_ids" in llm_input else 0
                gen_len = input_ids.squeeze(0).size(0) - prompt_len
            elif hasattr(llm_output, "choices") or (isinstance(llm_output, dict) and ("message" in llm_output or "content" in llm_output or "text" in llm_output)):
                gen_len = 1

            next_used_steps = self._agent_step_counts.get(agent_id, 0) + 1
            self._sync_agent_step_budget(agent_id, used_steps=next_used_steps)
            tool_request = self.harness.add_llm_output(llm_output, agent_id=agent_id)
            self._record_agent_step(agent_id)

            if tool_request and tool_request.tool_calls:
                self._execute_tools(tool_request)

            if gen_len > 0:
                progress = True

            # After processing one agent, break to re-check active agents
            break

        return progress

    # ─────────────────────────────────────────────────────────────────────
    # Parallel execution (asyncio-based)
    # ─────────────────────────────────────────────────────────────────────

    def _run_episode_parallel(self, instance_id: Optional[str] = None) -> Dict[str, Any]:
        """Parallel episode runner using asyncio for concurrent sub-agent calls."""
        self._setup_episode(instance_id)

        self._step_count = 0
        self._empty_gen_count = 0
        max_empty_gens = 500

        # Run the async main loop
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Already in an async context — use nest_asyncio or run sync fallback
                import nest_asyncio
                nest_asyncio.apply()
                loop.run_until_complete(self._async_main_loop(max_empty_gens))
            else:
                loop.run_until_complete(self._async_main_loop(max_empty_gens))
        except RuntimeError:
            # No event loop exists
            asyncio.run(self._async_main_loop(max_empty_gens))

        return self._finalize_episode()

    async def _async_main_loop(self, max_empty_gens: int) -> None:
        """Async main loop driving the episode."""
        while not self.harness.is_finished() and self._global_budget_available():
            advanced = await self._run_one_step_async()
            if advanced:
                self._step_count += 1
                self._empty_gen_count = 0
            else:
                self._empty_gen_count += 1
                if self._empty_gen_count >= max_empty_gens:
                    logger.warning(
                        f"[Orchestrator] Hit max empty generations ({max_empty_gens}), terminating."
                    )
                    break

    async def _run_one_step_async(self) -> bool:
        """Parallel execution: all active agents call LLM concurrently."""
        active_agents = self.harness.get_active_agents()
        if not active_agents:
            return False

        # Serial mode still awaits the injected hooks, but dispatches one agent
        # per scheduler cycle, matching the synchronous serial runner.
        if not self.config.enable_parallel:
            active_agents = active_agents[:1]

        # Phase 1: retire agents at their own limits, then gather eligible inputs.
        progress = False
        limit_tool_requests = []
        agent_inputs = []
        for agent_id in active_agents:
            if self._agent_budget_exhausted(agent_id):
                tool_request = self.harness.handle_orchestrator_step_limit(agent_id)
                if tool_request and tool_request.tool_calls:
                    limit_tool_requests.append(tool_request)
                progress = True
                continue
            llm_input = self.harness.get_llm_input(agent_id=agent_id)
            if llm_input:
                agent_inputs.append((agent_id, llm_input))

        if limit_tool_requests:
            await asyncio.gather(*(
                self._execute_tools_async(request) for request in limit_tool_requests
            ))
        if not agent_inputs:
            return progress

        # Phase 2: Parallel LLM calls
        if len(agent_inputs) == 1:
            # Single agent — no need for asyncio overhead
            agent_id, llm_input = agent_inputs[0]
            llm_output = await self._call_llm_async(llm_input, agent_id)
            llm_outputs = [llm_output]
        else:
            # Multiple agents — call in parallel
            tasks = [self._call_llm_async(inp, aid) for aid, inp in agent_inputs]
            llm_outputs = await asyncio.gather(*tasks)

        # Phase 3: Process outputs sequentially (harness state is not thread-safe)
        tool_requests = []
        for (agent_id, llm_input), llm_output in zip(agent_inputs, llm_outputs):
            if llm_output is None:
                continue
            if isinstance(llm_output, dict) and llm_output.get("_llm_error"):
                handled = self.harness.add_llm_error(
                    llm_output["_llm_error"], agent_id=agent_id
                )
                progress = progress or handled
                continue
            progress = True
            next_used_steps = self._agent_step_counts.get(agent_id, 0) + 1
            self._sync_agent_step_budget(agent_id, used_steps=next_used_steps)
            tool_request = self.harness.add_llm_output(llm_output, agent_id=agent_id)
            self._record_agent_step(agent_id)
            if tool_request and tool_request.tool_calls:
                tool_requests.append(tool_request)

        # Phase 4: Parallel tool execution via the injected env_step hook.
        if tool_requests:
            env_tasks = [self._execute_tools_async(tr) for tr in tool_requests]
            await asyncio.gather(*env_tasks)

        return progress

    async def _call_llm_async(
        self, llm_input: Dict[str, Any], agent_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Async LLM call — delegates to the injected generate hook.

        ``agent_id`` identifies which harness agent (coordinator vs a branch
        sub-agent) issued this request. An injected driver (training's
        OrchestratorBackedLoopState) uses it to give concurrent requests a unique
        per-agent request id; the default eval dispatch ignores it.
        """
        return await self._generate(llm_input, agent_id)

    async def _default_generate(
        self, llm_input: Dict[str, Any], agent_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Default LLM dispatch (eval): own HTTP backends. Byte-identical to prior behavior."""
        backend = llm_input.get("_backend", "")
        if backend == "chat_api":
            return await self._call_llm_chat_api_async(llm_input)
        elif backend == "vllm_api":
            # vllm_api is typically fast; wrap sync call in executor
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, self._call_llm_vllm_api, llm_input)
        elif self.config.llm_backend == "api":
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, self._call_llm_api, llm_input)
        else:
            return llm_input

    async def _default_env_step(
        self, tool_calls: List[Any], agent_id: Optional[str] = None
    ) -> List[EnvResult]:
        """Default env step (eval): run the synchronous env.step in an executor."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.env.step, tool_calls)

    def _clamp_max_tokens(
        self, model: str, messages: list, tools: Optional[list], max_tokens: int
    ) -> int:
        """Clamp the completion budget so input + max_tokens <= context_window.

        Token accounting is the SAME ``estimate_input_tokens`` the backend's
        is_exceeded_max_token uses (messages + the tools actually sent), so the clamp
        and the episode-end check never disagree. ``tools`` must be the on-the-wire
        value (None in XML mode) so the schema is not double-counted.
        """
        cw = getattr(self.config, "context_window", 0)
        if not cw or cw <= 0:
            return max_tokens
        input_tokens = estimate_input_tokens(model, messages, tools) + TOKEN_ESTIMATE_MARGIN
        headroom = cw - input_tokens
        return max(MIN_OUTPUT_TOKENS, min(max_tokens, headroom))

    @staticmethod
    def _is_non_retryable_llm_error(error: Exception) -> bool:
        text = str(error).lower()
        return (
            "maximum context length" in text
            or "requested token count exceeds" in text
            or "context_length_exceeded" in text
        )

    async def _call_llm_chat_api_async(self, llm_input: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Async Chat Completions API call via litellm.acompletion, with retry on transient errors."""
        import litellm

        model = llm_input.get("model", self.config.model)
        messages = llm_input["messages"]
        tools = llm_input.get("tools")
        max_tokens = self._clamp_max_tokens(
            model, messages, tools, llm_input.get("max_tokens", 4096)
        )
        base_url = llm_input.get("base_url") or self.config.api_base or None

        kwargs = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "timeout": self.config.request_timeout,
            "num_retries": 0,    # litellm-level retries off
            "max_retries": 0,    # openai-SDK-level retries off; our loop below is the single source of truth
        }
        if self.config.temperature is not None:
            kwargs["temperature"] = self.config.temperature
        if base_url:
            kwargs["api_base"] = base_url
        if self.config.api_key:
            kwargs["api_key"] = self.config.api_key
        if tools:
            kwargs["tools"] = tools
        # Qwen3 disables its <think> block via chat_template_kwargs; sglang/vLLM
        # honor this and litellm forwards it verbatim. Only send when disabling,
        # so non-Qwen models that reject the key are unaffected by default.
        if not llm_input.get("enable_thinking", False):
            kwargs["chat_template_kwargs"] = {"enable_thinking": False}

        attempts = max(1, self.config.num_retries + 1)
        last_err: Optional[Exception] = None
        for attempt in range(attempts):
            try:
                response = await litellm.acompletion(**kwargs)
                if response is None or not getattr(response, "choices", None):
                    raise RuntimeError("empty response (no choices)")

                msg = response.choices[0].message
                content = msg.content or ""
                logger.info(
                    f"[Orchestrator] ChatAPI async response | "
                    f"agent={llm_input.get('_agent_name', 'main')} | "
                    f"content_len={len(content)} | "
                    f"tool_calls={len(msg.tool_calls or [])} | "
                    f"preview={content[:150]}..."
                )
                return response
            except Exception as e:
                last_err = e
                if self._is_non_retryable_llm_error(e):
                    logger.error(f"[Orchestrator] Non-retryable ChatAPI async error: {e}")
                    break
                if attempt + 1 < attempts:
                    delay = self.config.retry_backoff * (2 ** attempt)
                    logger.warning(
                        f"[Orchestrator] ChatAPI async error (attempt {attempt + 1}/{attempts}): "
                        f"{e}; retrying in {delay:.1f}s"
                    )
                    await asyncio.sleep(delay)

        logger.error(f"[Orchestrator] ChatAPI async error after attempts: {last_err}")
        return {"_llm_error": str(last_err or "unknown ChatAPI error")}

    # ─────────────────────────────────────────────────────────────────────
    # Sync LLM call methods (used by sequential mode and as executor targets)
    # ─────────────────────────────────────────────────────────────────────

    def _call_llm(self, llm_input: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Call LLM backend (API or tensor mode)."""
        if llm_input.get("_backend") == "chat_api":
            return self._call_llm_chat_api(llm_input)
        elif llm_input.get("_backend") == "vllm_api":
            return self._call_llm_vllm_api(llm_input)
        elif self.config.llm_backend == "api":
            return self._call_llm_api(llm_input)
        else:
            return llm_input

    def _call_llm_chat_api(self, llm_input: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Call Chat Completions API via litellm (sync), with retry on transient errors."""
        import litellm

        model = llm_input.get("model", self.config.model)
        messages = llm_input["messages"]
        tools = llm_input.get("tools")
        max_tokens = self._clamp_max_tokens(
            model, messages, tools, llm_input.get("max_tokens", 4096)
        )
        base_url = llm_input.get("base_url") or self.config.api_base or None

        kwargs = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "timeout": self.config.request_timeout,
            "num_retries": 0,    # litellm-level retries off
            "max_retries": 0,    # openai-SDK-level retries off; our loop below is the single source of truth
        }
        if self.config.temperature is not None:
            kwargs["temperature"] = self.config.temperature
        if base_url:
            kwargs["api_base"] = base_url
        if self.config.api_key:
            kwargs["api_key"] = self.config.api_key
        if tools:
            kwargs["tools"] = tools
        # Qwen3 disables its <think> block via chat_template_kwargs; sglang/vLLM
        # honor this and litellm forwards it verbatim. Only send when disabling,
        # so non-Qwen models that reject the key are unaffected by default.
        if not llm_input.get("enable_thinking", False):
            kwargs["chat_template_kwargs"] = {"enable_thinking": False}

        attempts = max(1, self.config.num_retries + 1)
        last_err: Optional[Exception] = None
        for attempt in range(attempts):
            try:
                response = litellm.completion(**kwargs)
                if response is None or not getattr(response, "choices", None):
                    raise RuntimeError("empty response (no choices)")

                msg = response.choices[0].message
                content = msg.content or ""
                logger.info(
                    f"[Orchestrator] ChatAPI response | "
                    f"agent={llm_input.get('_agent_name', 'main')} | "
                    f"content_len={len(content)} | "
                    f"tool_calls={len(msg.tool_calls or [])} | "
                    f"preview={content[:150]}..."
                )
                return response
            except Exception as e:
                last_err = e
                if self._is_non_retryable_llm_error(e):
                    logger.error(f"[Orchestrator] Non-retryable ChatAPI error: {e}")
                    break
                if attempt + 1 < attempts:
                    delay = self.config.retry_backoff * (2 ** attempt)
                    logger.warning(
                        f"[Orchestrator] ChatAPI error (attempt {attempt + 1}/{attempts}): "
                        f"{e}; retrying in {delay:.1f}s"
                    )
                    time.sleep(delay)

        logger.error(f"[Orchestrator] ChatAPI error after attempts: {last_err}")
        return {"_llm_error": str(last_err or "unknown ChatAPI error")}

    def _call_llm_vllm_api(self, llm_input: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Call vLLM /completions API."""
        try:
            from openai import OpenAI

            model = llm_input.get("model", self.config.model)
            prompt = llm_input["prompt"]
            max_tokens = llm_input.get("max_tokens", 4096)
            base_url = llm_input.get("base_url") or self.config.api_base

            client = OpenAI(base_url=base_url, api_key=self.config.api_key or "EMPTY", timeout=self.config.request_timeout)
            comp_kwargs = {
                "model": model,
                "prompt": prompt,
                "max_tokens": max_tokens,
            }
            if self.config.temperature is not None:
                comp_kwargs["temperature"] = self.config.temperature
            response = client.completions.create(**comp_kwargs)

            text = response.choices[0].text
            logger.info(
                f"[Orchestrator] vLLM API response | "
                f"agent={llm_input.get('_agent_name', 'main')} | "
                f"text_len={len(text)} | "
                f"preview={text[:150]}..."
            )

            return {"text": text, "_agent_name": llm_input.get("_agent_name", "main")}

        except Exception as e:
            logger.error(f"[Orchestrator] vLLM API error: {e}")
            return None

    def _call_llm_api(self, llm_input: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Call OpenAI-compatible completions API (vLLM style)."""
        import torch

        input_ids = llm_input["input_ids"].squeeze(0)
        max_new_tokens = llm_input.get("max_new_tokens", 4096)
        max_new_tokens = min(max_new_tokens, 8192)

        prompt_text = self.tokenizer.decode(
            input_ids.tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

        try:
            from openai import OpenAI
            client = OpenAI(base_url=self.config.api_base, api_key=self.config.api_key, timeout=self.config.request_timeout)

            comp_kwargs = {
                "model": self.config.model,
                "prompt": prompt_text,
                "max_tokens": max_new_tokens,
            }
            if self.config.temperature is not None:
                comp_kwargs["temperature"] = self.config.temperature
            response = client.completions.create(**comp_kwargs)

            generated_text = response.choices[0].text
            gen_ids = self.tokenizer.encode(generated_text, add_special_tokens=False)
            gen_tensor = torch.tensor(gen_ids, dtype=torch.long)

            full_ids = torch.cat((input_ids, gen_tensor))
            full_mask = torch.ones_like(full_ids)
            lp_tensor = torch.zeros(full_ids.size(0), dtype=torch.float)

            logger.info(
                f"[Orchestrator] LLM response | gen_tokens={len(gen_ids)} | "
                f"text_preview={generated_text[:150]}..."
            )

            return {
                "input_ids": full_ids.unsqueeze(0),
                "attention_mask": full_mask.unsqueeze(0),
                "logprobs": lp_tensor.unsqueeze(0),
                "_agent_name": llm_input.get("_agent_name", "main"),
            }

        except Exception as e:
            logger.error(f"[Orchestrator] LLM API error: {e}")
            return None

    def _execute_tools(self, tool_request: ToolsRequest) -> None:
        """Execute tool calls and feed results back to harness (sync, sequential path)."""
        results = self.env.step(tool_request.tool_calls)

        for i, tc in enumerate(tool_request.tool_calls):
            result = results[i] if i < len(results) else EnvResult(observation="No result")
            self.harness.add_env_output(result, agent_id=tc.agent_id or tool_request.agent_id)

            if result.done:
                break

    async def _execute_tools_async(self, tool_request: ToolsRequest) -> None:
        """Execute tool calls via the injected env_step hook, feed results to harness."""
        results = await self._env_step(tool_request.tool_calls, tool_request.agent_id)

        for i, tc in enumerate(tool_request.tool_calls):
            result = results[i] if i < len(results) else EnvResult(observation="No result")
            self.harness.add_env_output(result, agent_id=tc.agent_id or tool_request.agent_id)

            if result.done:
                break
