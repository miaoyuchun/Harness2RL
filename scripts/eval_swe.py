"""SWE-bench batch evaluation script.

Runs the branch harness (code_branch workflow) on multiple SWE-bench tasks
using Chat API or vLLM completions. Saves per-task trajectories for inspection.

Usage:
    # Run first 3 tasks:
    python scripts/eval_swe.py \
        --config configs/swe.example.yaml \
        --num-tasks 3

    # Run specific tasks by instance_id:
    python scripts/eval_swe.py \
        --config configs/swe.example.yaml \
        --tasks django__django-11206 django__django-11728

    # Skip preflight checks:
    python scripts/eval_swe.py \
        --config configs/swe.example.yaml \
        --num-tasks 2 --skip-preflight
"""

import argparse
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from fleetor.config import load_config, ExperimentConfig, build_context_config, build_memory_config
from fleetor.harness.branch.branch_config import BranchHarnessConfig
from fleetor.harness.branch.branch_harness import BranchHarness
from fleetor.harness.common.backend import create_backend
from fleetor.harness.single.single_agent_harness import SingleAgentHarness, SingleAgentHarnessConfig
from fleetor.harness.parallel.parallel_harness import ParallelHarness, ParallelHarnessConfig
from fleetor.harness.unified_orchestrator import OrchestratorConfig, UnifiedOrchestrator
from fleetor.env.swe.paas_adapter import PaasSandboxAdapter

logger = logging.getLogger(__name__)


def setup_logging(log_dir: str = None):
    """Configure logging to console and optionally to file."""
    fmt = "%(asctime)s [%(name)s] %(levelname)s: %(message)s"
    handlers = [logging.StreamHandler()]
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "eval_swe.log")
        handlers.append(logging.FileHandler(log_path, mode="w"))
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)


def load_swe_tasks(data_path: str, num_tasks: int = None, start_idx: int = 0) -> list:
    """Load SWE-bench tasks from JSONL file."""
    tasks = []
    with open(data_path) as f:
        for i, line in enumerate(f):
            if i < start_idx:
                continue
            if num_tasks and len(tasks) >= num_tasks:
                break
            tasks.append(json.loads(line))
    logger.info(f"Loaded {len(tasks)} tasks from {data_path} (start_idx={start_idx})")
    return tasks


def build_harness(config: ExperimentConfig, harness_type: str = "branch"):
    """Create the requested harness from config.

    - ``branch``: BranchHarness (multi-agent coordinator + sub-agents). Reuses the
      R2E-Gym toolset supplied by the env wrapper and adds branch/finish/return
      orchestration tools on top.
    - ``single``: SingleAgentHarness, strictly aligned with R2E-Gym (single agent,
      R2E-Gym toolset + aligned prompts from the env wrapper).
    """
    if harness_type == "single":
        return SingleAgentHarness(SingleAgentHarnessConfig(
            max_tokens=config.model.max_tokens,
            max_seq_len=config.model.max_seq_len,
            max_turn=config.task.max_steps,
            enable_thinking=config.harness.enable_thinking,
            backend_type=getattr(config.harness, "backend_type", "chat_api"),
            model=getattr(config.model, "name", ""),
            base_url=getattr(config.model, "api_base", ""),
            enable_xml_tool_fallback=getattr(
                config.harness, "enable_xml_tool_fallback", False
            ),
            tool_call_format=getattr(config.harness, "tool_call_format", "native"),
            context=build_context_config(config.harness),
            memory=build_memory_config(config.harness),
        ))

    if harness_type == "parallel":
        return ParallelHarness(ParallelHarnessConfig(
            max_agents=getattr(config.harness, "max_agents", 3),
            max_turns_per_agent=config.task.max_steps,
            max_tokens_per_agent=config.model.max_tokens,
            max_seq_len=config.model.max_seq_len,
            enable_thinking=config.harness.enable_thinking,
            backend_type=getattr(config.harness, "backend_type", "chat_api"),
            model=getattr(config.model, "name", ""),
            base_url=getattr(config.model, "api_base", ""),
            enable_xml_tool_fallback=getattr(
                config.harness, "enable_xml_tool_fallback", False
            ),
            tool_call_format=getattr(config.harness, "tool_call_format", "native"),
            context=build_context_config(config.harness),
        ))

    backend = None
    if config.harness.backend_type == "vllm_api":
        backend = create_backend(
            "vllm_api", model=config.model.name, base_url=config.model.api_base,
            tool_call_format=config.harness.tool_call_format,
        )
    return BranchHarness(BranchHarnessConfig(
        workflow=config.harness.workflow,
        max_main_turn=config.harness.max_main_turn,
        branch_max_turn=config.harness.branch_max_turn,
        branch_max_tokens=config.harness.branch_max_tokens,
        max_subagent=config.harness.max_subagent,
        max_tokens=config.model.max_tokens,
        max_seq_len=config.model.max_seq_len,
        train_sub_agent=config.harness.train_sub_agent,
        train_agent_type=config.harness.train_agent_type,
        sub_agent_loss_weight=config.harness.sub_agent_loss_weight,
        enable_thinking=config.harness.enable_thinking,
        enable_summary=config.harness.enable_summary,
        orchestrator_only_plan=config.harness.orchestrator_only_plan,
        backend_type=getattr(config.harness, "backend_type", "chat_api"),
        model=getattr(config.model, "name", ""),
        base_url=getattr(config.model, "api_base", ""),
        context=build_context_config(config.harness),
        memory=build_memory_config(config.harness),
    ), backend=backend)


def build_env(config: ExperimentConfig, instance_id: str, harness_type: str = "branch") -> PaasSandboxAdapter:
    """Create PaasSandboxAdapter for a specific instance.

    Uses the R2E-Gym-aligned toolset + swebench-official reward by default so the
    eval score is comparable with the benchmark, for both harness types.

    For the branch harness, the env's ``workflow`` is set so it emits the coordinator
    system prompt + sub-agent toolset (matching the training env). Single harness
    leaves workflow=None (benchmark-aligned single-agent prompt).
    """
    sandbox = config.environment.sandbox
    workflow = None if harness_type == "single" else getattr(config.harness, "workflow", None)
    return PaasSandboxAdapter(
        instance_id=instance_id,
        dataset_name=config.task.dataset,
        testbed_root=sandbox.testbed_root,
        application_token=sandbox.application_token,
        cluster_id=sandbox.cluster_id,
        job_id=(f"{sandbox.job_id}-{instance_id}" if sandbox.job_id else ""),
        data_path=sandbox.data_path,
        max_alive_time=sandbox.max_alive_time,
        tool_set="r2egym",
        reward_mode="swebench",
        max_steps_soft=getattr(config.task, "max_steps_soft", 40),
        prompt_variant=getattr(config.task, "prompt_variant", "fn_calling"),
        workflow=workflow,
    )


def get_system_prompt() -> str:
    """System prompt for the orchestrator (planner role)."""
    return (
        "You are a COORDINATOR managing a team of coding agents to fix a bug.\n"
        "The code is at /testbed.\n\n"
        "IMPORTANT: You are a PLANNER. You CANNOT execute code, read files, or "
        "interact with the codebase directly. You can ONLY:\n"
        "1. Use `branch` to delegate tasks to sub-agents\n"
        "2. Use `finish` to submit once the fix is verified\n\n"
        "Your strategy:\n"
        "1. Read the problem statement carefully and break it into sub-tasks\n"
        "2. Use `branch` to spawn focused agents for each sub-task:\n"
        "   - One agent to explore and locate the bug\n"
        "   - One agent to implement the fix\n"
        "   - One agent to verify with tests (optional)\n"
        "3. Review the results from your sub-agents\n"
        "4. Call `finish` when the fix is confirmed\n\n"
        "Each sub-agent has full access to the codebase tools "
        "(read_file, write_file, execute, search, run_tests, etc).\n"
        "You must delegate ALL coding work to them via `branch`."
    )


def run_single_task(
    config: ExperimentConfig,
    instance_id: str,
    out_dir: Path,
    harness_type: str = "branch",
    enable_parallel: bool = True,
    tokenizer: Any = None,
) -> dict:
    """Run evaluation on a single SWE-bench task.

    Returns a result dict with reward, duration, etc.
    """
    logger.info(f"\n{'='*70}")
    logger.info(f"TASK: {instance_id} | harness={harness_type}")
    logger.info(f"{'='*70}")

    # The vllm_tensor / vllm_api backends render the chat template and decode/
    # encode token ids client-side, so they need a real HF tokenizer (loaded ONCE
    # in main() and passed in, to avoid a per-thread transformers import race).
    # chat_api (native function-calling) does not need one.
    backend_type = getattr(config.harness, "backend_type", "chat_api")
    if backend_type in ("vllm_tensor", "vllm_api") and tokenizer is None:
        raise ValueError(
            f"backend_type={backend_type} requires a tokenizer (load it in main() "
            f"and pass it to run_single_task)"
        )

    harness = build_harness(config, harness_type=harness_type)
    env = build_env(config, instance_id, harness_type=harness_type)

    orch_config = OrchestratorConfig(
        max_steps=config.task.max_steps,
        llm_backend="api",
        model=config.model.name,
        api_base=config.model.api_base,
        api_key=config.model.api_key,
        temperature=config.model.temperature,
        num_retries=getattr(config.model, "num_retries", 3),
        retry_backoff=getattr(config.model, "retry_backoff", 2.0),
        request_timeout=getattr(config.model, "request_timeout", 120.0),
        context_window=getattr(config.model, "max_seq_len", 0),
        enable_parallel=enable_parallel,
    )

    orchestrator = UnifiedOrchestrator(
        harness=harness,
        env=env,
        config=orch_config,
        tokenizer=tokenizer,  # None for chat_api; real tokenizer for vllm_tensor/vllm_api
    )
    # For single-agent (R2E-Gym-aligned) mode, the env wrapper supplies the
    # aligned system+instance prompt, so do NOT inject the coordinator prompt.
    # For branch mode, keep the coordinator/planner system prompt.
    if harness_type == "branch":
        orchestrator._system_prompt = get_system_prompt()
    # Parallel: N agents share the env's single-agent system prompt; inject specs so
    # reset() builds exactly N agents rather than defaulting from max_agents.
    if harness_type == "parallel":
        n = getattr(config.harness, "max_agents", 3)
        orchestrator._agent_specs = [
            {"agent_id": f"agent_{i}", "role": "coder"} for i in range(n)
        ]
    else:
        orchestrator._agent_specs = []

    start_time = time.time()
    trajectory = None
    error_msg = None

    try:
        trajectory = orchestrator.run_episode(instance_id=instance_id)
    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}"
        logger.error(f"[TASK FAILED] {instance_id}: {error_msg}")
        logger.error(traceback.format_exc())
    finally:
        final_reward = 0.0
        try:
            if trajectory is not None:
                final_reward = float(env.get_reward())
        except Exception as e:
            error_msg = f"Reward error: {type(e).__name__}: {e}"
            logger.error(error_msg)
        finally:
            try:
                env.close()
            except Exception as e:
                logger.warning(f"[ENV CLOSE] {instance_id}: {e}")

    duration = time.time() - start_time

    # Save trajectory
    if trajectory:
        reward = final_reward
        # r2e instance_ids carry '/' and ':' (e.g. "namanjain12/orange3_final:hash");
        # flatten them into a filesystem-safe stem so the write doesn't target a
        # non-existent subdirectory.
        safe_id = instance_id.replace("/", "__").replace(":", "_")
        traj_path = out_dir / f"{safe_id}_traj.json"
        try:
            jsonable = {}
            for k, v in trajectory.items():
                if hasattr(v, "tolist"):
                    jsonable[k] = {"shape": list(v.shape), "dtype": str(v.dtype)}
                else:
                    jsonable[k] = v
            with open(traj_path, "w") as f:
                json.dump(jsonable, f, indent=2, default=str)
        except Exception as e:
            logger.warning(f"[SAVE] Failed to save trajectory for {instance_id}: {e}")
            traj_path = None
    else:
        reward = 0.0
        traj_path = None

    result = {
        "instance_id": instance_id,
        "reward": reward,
        "duration_s": round(duration, 1),
        "total_steps": trajectory.get("total_steps", 0) if trajectory else 0,
        "error": error_msg,
        "trajectory_path": str(traj_path) if traj_path else None,
    }

    status = "PASS" if reward > 0 else ("ERROR" if error_msg else "FAIL")
    logger.info(f"[{status}] {instance_id}: reward={reward}, time={duration:.1f}s")
    return result


def preflight_check(config: ExperimentConfig) -> bool:
    """Quick check that LLM API and PaaS SDK are available."""
    all_ok = True
    logger.info("=" * 60)
    logger.info("PREFLIGHT CHECK")
    logger.info("=" * 60)

    # 1. LLM API
    logger.info(f"\n[1/2] LLM API: {config.model.api_base}")
    try:
        completion_kwargs = dict(model=config.model.name, max_tokens=10)
        if config.model.temperature is not None:
            completion_kwargs["temperature"] = config.model.temperature
        if config.harness.backend_type in ("vllm_api", "vllm_tensor"):
            from openai import OpenAI
            with OpenAI(base_url=config.model.api_base,
                        api_key=config.model.api_key or "EMPTY",
                        timeout=config.model.request_timeout) as client:
                response = client.completions.create(prompt="Say OK.", **completion_kwargs)
            content = response.choices[0].text or ""
        else:
            import litellm
            response = litellm.completion(
                messages=[{"role": "user", "content": "Say OK."}],
                api_base=config.model.api_base, api_key=config.model.api_key,
                timeout=config.model.request_timeout, **completion_kwargs,
            )
            content = response.choices[0].message.content or ""
        logger.info(f"  [PASS] LLM API OK: {content[:30]}")
    except Exception as e:
        logger.error(f"  [FAIL] LLM API: {e}")
        all_ok = False

    # 2. PaaS SDK
    logger.info(f"\n[2/2] PaaS Sandbox SDK")
    try:
        from env_sidecar_sdk.sandbox.route_sandbox import PaaSSandbox
        import swebench
        logger.info(f"  [PASS] PaaS SDK importable")
    except ImportError as e:
        logger.error(f"  [FAIL] PaaS SDK: {e}")
        all_ok = False

    # 3. Data file
    data_path = config.environment.sandbox.data_path
    if os.path.exists(data_path):
        logger.info(f"\n  [PASS] Data file exists: {data_path}")
    else:
        logger.error(f"\n  [FAIL] Data file not found: {data_path}")
        all_ok = False

    logger.info("\n" + "=" * 60)
    if all_ok:
        logger.info("PREFLIGHT: ALL PASSED")
    else:
        logger.error("PREFLIGHT: SOME FAILED")
    logger.info("=" * 60 + "\n")
    return all_ok


def main():
    parser = argparse.ArgumentParser(description="SWE-bench batch evaluation with Chat API or vLLM completions")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--num-tasks", type=int, default=3, help="Number of tasks to run")
    parser.add_argument("--start-idx", type=int, default=0, help="Start index in task file")
    parser.add_argument("--tasks", nargs="+", default=None,
                        help="Specific instance_ids to run (overrides --num-tasks)")
    parser.add_argument("--skip-preflight", action="store_true", help="Skip preflight checks")
    parser.add_argument("--output-dir", default=None, help="Override output directory")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from output-dir/results_summary.json and skip completed instance_ids.",
    )
    parser.add_argument("--concurrency", type=int, default=1,
                        help="Number of tasks to run in parallel (each in its own sandbox). Default: 1 (serial).")
    parser.add_argument("--no-parallel", action="store_true",
                        help="Disable the orchestrator's intra-episode asyncio parallelism (sub-agents run "
                             "sequentially). Auto-enabled when --concurrency > 1, since the thread pool and "
                             "asyncio event loop conflict in worker threads.")
    parser.add_argument(
        "--harness",
        choices=["single", "branch", "parallel"],
        default=None,
        help=(
            "Harness type: 'single' = R2E-Gym-aligned single agent "
            "(aligned prompt/tools/reward); 'branch' = multi-agent coordinator "
            "(R2E-Gym toolset + branch orchestration). "
            "Default: taken from the config's harness.type (falls back to 'branch')."
        ),
    )
    args = parser.parse_args()

    config = load_config(args.config)
    sandbox = config.environment.sandbox
    for field, variable in (
        ("application_token", "SANDBOX_PAAS_APPLICATION_TOKEN"),
        ("cluster_id", "SANDBOX_PAAS_CLUSTER_ID"),
        ("job_id", "SANDBOX_PAAS_JOB_ID"),
        ("data_path", "SWEBENCH_DATA_PATH"),
    ):
        if not getattr(sandbox, field):
            setattr(sandbox, field, os.environ.get(variable, ""))
    config.model.api_key = config.model.api_key or os.environ.get("OPENAI_API_KEY", "")
    config.model.api_base = config.model.api_base or os.environ.get("OPENAI_BASE_URL", "")

    # Resolve harness type: CLI flag overrides; otherwise use config's harness.type.
    if args.harness is None:
        cfg_harness = getattr(config.harness, "type", "branch")
        args.harness = cfg_harness if cfg_harness in ("single", "branch", "parallel") else "branch"

    # Output directory
    out_dir = Path(args.output_dir or config.trajectory.storage_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(str(out_dir))
    logger.info(f"Using harness type: {args.harness}")

    if not args.skip_preflight:
        if not preflight_check(config):
            logger.error("Aborting. Use --skip-preflight to override.")
            sys.exit(1)

    # Determine which tasks to run
    if args.tasks:
        # User specified instance_ids directly
        task_ids = args.tasks
    else:
        # Load from data file
        data_path = config.environment.sandbox.data_path
        tasks = load_swe_tasks(data_path, num_tasks=args.num_tasks, start_idx=args.start_idx)
        task_ids = [t["instance_id"] for t in tasks]

    all_task_ids = task_ids
    summary_path = out_dir / "results_summary.json"
    results = []
    if args.resume and summary_path.exists():
        with open(summary_path) as f:
            previous = json.load(f)
        selected = set(all_task_ids)
        by_instance = {
            result["instance_id"]: result
            for result in previous.get("results", [])
            if result.get("instance_id") in selected
        }
        results = list(by_instance.values())
        completed_ids = set(by_instance)
        task_ids = [iid for iid in all_task_ids if iid not in completed_ids]
        logger.info(
            "Resuming from %s: preserved %d completed tasks, %d remaining",
            summary_path, len(results), len(task_ids),
        )

    logger.info(
        f"\nWill evaluate {len(task_ids)} remaining tasks " +
        f"({len(all_task_ids)} total) [harness={args.harness}]: {task_ids}\n"
    )

    # vllm_tensor / vllm_api backends need a tokenizer (chat-template render +
    # client-side decode/encode). Load it ONCE here, before the thread pool, so
    # the transformers lazy import doesn't race across worker threads.
    tokenizer = None
    backend_type = getattr(config.harness, "backend_type", "chat_api")
    if backend_type in ("vllm_tensor", "vllm_api"):
        tok_path = getattr(config.model, "tokenizer_path", "") or ""
        if not tok_path:
            raise ValueError(f"backend_type={backend_type} requires model.tokenizer_path in the config")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
        logger.info(f"[eval] loaded tokenizer for {backend_type} backend from {tok_path}")

    def _save(results):
        with open(summary_path, "w") as f:
            json.dump({
                "total_tasks": len(all_task_ids),
                "completed": len(results),
                "results": results,
            }, f, indent=2)

    # Run tasks (serial or concurrent). Each task uses an independent harness,
    # env (its own PaaS sandbox via job_id-{instance_id}), and orchestrator, so
    # tasks are safe to run in parallel threads. Work is I/O-bound (sandbox +
    # LLM round-trips), so a thread pool gives near-linear speedup.
    #
    # The orchestrator's intra-episode asyncio parallelism conflicts with the
    # thread pool (asyncio.get_event_loop() fails in worker threads), so disable
    # it whenever we run tasks concurrently, or when --no-parallel is given.
    concurrent = args.concurrency > 1 and len(task_ids) > 1
    enable_parallel = not (args.no_parallel or concurrent)
    if not enable_parallel:
        logger.info("Intra-episode asyncio parallelism: DISABLED (sequential sub-agents)")

    if concurrent:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        logger.info(f"Running with concurrency={args.concurrency}")
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {
                pool.submit(run_single_task, config, iid, out_dir, args.harness, enable_parallel, tokenizer): iid
                for iid in task_ids
            }
            for fut in as_completed(futures):
                iid = futures[fut]
                try:
                    results.append(fut.result())
                except Exception as e:
                    logger.error(f"[TASK CRASHED] {iid}: {type(e).__name__}: {e}")
                    results.append({
                        "instance_id": iid, "reward": 0.0, "duration_s": 0.0,
                        "total_steps": 0, "error": f"{type(e).__name__}: {e}",
                        "trajectory_path": None,
                    })
                logger.info(f">>> Completed {len(results)}/{len(all_task_ids)}")
                _save(results)
    else:
        for i, instance_id in enumerate(task_ids):
            logger.info(f"\n>>> Task {i+1}/{len(task_ids)}: {instance_id}")
            result = run_single_task(config, instance_id, out_dir,
                                     harness_type=args.harness, enable_parallel=enable_parallel,
                                     tokenizer=tokenizer)
            results.append(result)
            _save(results)

    # Final summary
    rewards = [r["reward"] for r in results]
    errors = [r for r in results if r["error"]]
    passes = [r for r in results if r["reward"] > 0]

    logger.info(f"\n{'='*70}")
    logger.info(f"BATCH EVALUATION COMPLETE")
    logger.info(f"{'='*70}")
    logger.info(f"  Tasks:   {len(results)}")
    logger.info(f"  Passed:  {len(passes)}")
    logger.info(f"  Failed:  {len(results) - len(passes) - len(errors)}")
    logger.info(f"  Errors:  {len(errors)}")
    logger.info(f"  Avg reward: {sum(rewards)/len(rewards):.3f}" if rewards else "  Avg reward: N/A")
    logger.info(f"  Results: {out_dir / 'results_summary.json'}")
    logger.info(f"{'='*70}")

    for r in results:
        status = "PASS" if r["reward"] > 0 else ("ERROR" if r["error"] else "FAIL")
        logger.info(f"  [{status}] {r['instance_id']} | reward={r['reward']} | time={r['duration_s']}s")
        if r["error"]:
            logger.info(f"         error: {r['error'][:100]}")


if __name__ == "__main__":
    main()
