"""Run one complete Fleetor episode and return episode-linked Slime Samples.

Use --custom-generate-function-path slime_example.generate.generate.
Set FLEETOR_TASK_MODULE to a task factory module (default: the local toy task).
Only synchronous whole-episode rollouts are supported in this release.
"""

from __future__ import annotations

import asyncio
import logging
import os
import importlib
import traceback
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from weakref import WeakKeyDictionary

from transformers import AutoTokenizer
from slime.utils.types import Sample

logger = logging.getLogger(__name__)

# Blocking environment operations run in a thread pool shared by one event loop. asyncio timeouts
# bound the await, but cannot stop running threads. Configure environment request
# timeouts too; env.close() remains the adapter's responsibility.
_SANDBOX_POOL_SIZE = int(os.environ.get("FLEETOR_SANDBOX_POOL_SIZE", "128"))
_SANDBOX_STEP_TIMEOUT = float(os.environ.get("FLEETOR_SANDBOX_STEP_TIMEOUT", "600"))
_EPISODE_TIMEOUT = float(os.environ.get("FLEETOR_EPISODE_TIMEOUT", "3600"))
_ENV_CLOSE_TIMEOUT = float(os.environ.get("FLEETOR_ENV_CLOSE_TIMEOUT", "0"))

# Each event loop owns its default executor and shuts it down on exit. Weak keys
# prevent completed loops from being retained by this module.
_SANDBOX_EXECUTORS: WeakKeyDictionary = WeakKeyDictionary()


def _ensure_sandbox_executor(loop: asyncio.AbstractEventLoop) -> ThreadPoolExecutor:
    """Share a pool within one loop; never reuse a closed loop's executor."""
    executor = _SANDBOX_EXECUTORS.get(loop)
    if executor is None:
        executor = ThreadPoolExecutor(
            max_workers=_SANDBOX_POOL_SIZE, thread_name_prefix="fleetor-sandbox"
        )
        loop.set_default_executor(executor)
        _SANDBOX_EXECUTORS[loop] = executor
        logger.info(f"[fleetor_rl] sandbox thread pool: {_SANDBOX_POOL_SIZE} workers")
    return executor

# The core is installed from harness2rl; this reference module is exposed via
# examples/rl_frameworks/slime on PYTHONPATH, including on remote rollout workers.
_TASK_MODULE = os.environ.get("FLEETOR_TASK_MODULE", "slime_example.tasks.toy")
task_mod = importlib.import_module(_TASK_MODULE)
from .sglang_bridge import SGLangGenerateHook
from .trajectory_to_sample import trajectory_to_samples


def _build_sampling_params(args: Namespace, sampling_params: dict[str, Any]) -> dict[str, Any]:
    """Base per-turn sampling params. ``max_new_tokens`` is set per turn by the bridge."""
    params = dict(sampling_params or {})
    params.setdefault("temperature", args.rollout_temperature)
    params.setdefault("top_p", args.rollout_top_p)
    params.setdefault("top_k", args.rollout_top_k)
    params.pop("max_new_tokens", None)
    if params["top_p"] != 1.0:
        raise ValueError("This adapter requires effective top_p=1; top-p replay is not exported")
    return params


def _failed_sample(sample: Sample) -> list[Sample]:
    """Turn a crashed/empty episode into ONE valid, non-trainable placeholder.

    A failed episode (e.g. an unstable sandbox that never produced a trajectory)
    must still return a well-formed Sample so slime can tensorize the batch and keep
    the GRPO group size intact. Three things are required, all of which a raw failed
    sample lacks:
      * reward != None  — else slime's generate_and_rm invokes the built-in RM and
        raises (we configure no --rm-type).
      * tokens / loss_mask / rollout_log_probs are real lists (not None / not empty)
        — else ``_tensorize_rollout_data_for_training`` does ``torch.as_tensor(None)``
        and dies with "must be real number, not NoneType". response_length==0 also
        trips downstream length asserts.
      * remove_sample=True + loss_mask=[0] — the one placeholder response token
        contributes zero direct loss. Reward grouping excludes removed episodes
        from GRPO statistics; the placeholder still occupies a framework batch slot.
    """
    sample.status = Sample.Status.FAILED
    sample.reward = 0.0
    sample.remove_sample = True
    # One placeholder response token (the eos/pad id) so every per-token field is a
    # length-1 list and stays mutually consistent.
    pad_id = 0
    sample.tokens = [pad_id]
    sample.response = ""
    sample.response_length = 1
    sample.loss_mask = [0]
    sample.rollout_log_probs = [0.0]
    return [sample]


def _make_env_step(env):
    """Bound tool-call waiting; the environment must also bound blocking I/O."""
    async def env_step(tool_calls, agent_id=None):
        loop = asyncio.get_event_loop()
        try:
            return await asyncio.wait_for(
                loop.run_in_executor(None, env.step, tool_calls),
                timeout=_SANDBOX_STEP_TIMEOUT,
            )
        except asyncio.TimeoutError:
            from fleetor.harness.common.base import EnvResult

            logger.warning(
                f"[fleetor_rl] env.step timed out after {_SANDBOX_STEP_TIMEOUT}s "
                f"(agent={agent_id}); ending step."
            )
            n = len(tool_calls) if tool_calls else 1
            return [
                EnvResult(observation="ERROR: tool execution timed out.", done=True)
                for _ in range(n)
            ]

    return env_step


async def generate(
    args: Namespace,
    sample: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> list[Sample]:
    """Run one episode; return one Sample per retained Agent segment."""
    if getattr(args, "partial_rollout", False):
        raise ValueError("Fleetor adapter supports whole episodes, not partial rollout resume")
    effective_sampling_params = _build_sampling_params(args, sampling_params)
    tokenizer = AutoTokenizer.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
    max_seq_len = args.eval_max_context_len if evaluation else args.rollout_max_context_len

    instance_id = (sample.metadata or {}).get("instance_id") or sample.label
    loop = asyncio.get_running_loop()
    _ensure_sandbox_executor(loop)
    env = task_mod.build_env(args, sample)
    try:
        harness = task_mod.build_harness(args, evaluation=evaluation)

        from fleetor.harness.unified_orchestrator import OrchestratorConfig, UnifiedOrchestrator

        generate_hook = SGLangGenerateHook(
            args=args,
            sampling_params=effective_sampling_params,
            max_seq_len=max_seq_len,
            per_turn_max_new_tokens=int(os.environ.get("FLEETOR_PER_TURN_MAX_NEW_TOKENS", "8192")),
            session_id=sample.session_id,
        )

        orchestrator_config = {
            "max_steps": int(os.environ.get("FLEETOR_MAX_STEPS", "100")),
            "enable_parallel": True,
            "temperature": args.rollout_temperature,
        }
        if hasattr(task_mod, "build_orchestrator_config"):
            orchestrator_config.update(task_mod.build_orchestrator_config(args))

        orchestrator = UnifiedOrchestrator(
            harness=harness,
            env=env,
            config=OrchestratorConfig(**orchestrator_config),
            tokenizer=tokenizer,
            generate=generate_hook,
            env_step=_make_env_step(env),
            system_prompt=getattr(task_mod, "BRANCH_SYSTEM_PROMPT", None),
        )
        try:
            trajectory = await asyncio.wait_for(
                orchestrator.run_episode_async(
                    instance_id, setup_timeout=_SANDBOX_STEP_TIMEOUT,
                ),
                timeout=_EPISODE_TIMEOUT,
            )
            reward = trajectory["env_reward"]
        except (Exception, asyncio.TimeoutError) as exc:  # a crashed/hung episode must not kill the batch
            logger.error(f"[fleetor_rl] episode failed for {instance_id}: {exc!r}")
            logger.error(traceback.format_exc())
            return _failed_sample(sample)
    finally:
        # Always attempt a REAL sandbox stop. The default remains an unbounded wait because
        # asyncio.wait_for cannot cancel the executor thread and abandoning close may strand
        # an external sandbox. Rollout-only jobs can opt into a finite close timeout: this is
        # needed when a timed-out env.step still holds an environment lock and would otherwise
        # prevent the failed placeholder from ever returning to the batch.
        try:
            close_future = loop.run_in_executor(None, env.close)
            if _ENV_CLOSE_TIMEOUT > 0:
                await asyncio.wait_for(close_future, timeout=_ENV_CLOSE_TIMEOUT)
            else:
                await close_future
        except asyncio.TimeoutError:
            logger.warning(
                f"[fleetor_rl] env.close timed out after {_ENV_CLOSE_TIMEOUT}s "
                f"for {instance_id}; continuing with the failed sample."
            )
        except Exception as exc:
            logger.warning(f"[fleetor_rl] env.close failed for {instance_id}: {exc}")

    samples = trajectory_to_samples(args, trajectory, sample, reward)
    # Drop any degenerate segment before it reaches training. Two failure modes, both of
    # which crash PPO's advantage step (`k[-1]` on an empty CP shard, loss.py) even
    # though GRPO tolerates them:
    #   * no response tokens at all (response_length == 0), and
    #   * a response made entirely of observation tokens (loss_mask all zero) — e.g. a
    #     coordinator that finished on turn 0. append_response_tokens counts mask=0
    #     tokens in response_length, so these slip past a length-only check.
    # A sample with zero trainable tokens carries no gradient signal anyway.
    samples = [s for s in samples if s.response_length and s.tokens and s.loss_mask and any(s.loss_mask)]
    if not samples:
        return _failed_sample(sample)
    return samples
