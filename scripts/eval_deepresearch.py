"""Evaluate DeepResearch with user-configured model, search and judge services.\n\nRun --help for options; see docs/deepresearch.md for service contracts.\n"""

import argparse
import json
import logging
import os
import sys
import threading
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from fleetor.config import load_config, ExperimentConfig, build_context_config, build_memory_config
from fleetor.harness.branch.branch_config import BranchHarnessConfig
from fleetor.harness.branch.branch_harness import BranchHarness
from fleetor.harness.common.backend import create_backend
from fleetor.harness.single.single_agent_harness import SingleAgentHarness, SingleAgentHarnessConfig
from fleetor.harness.unified_orchestrator import OrchestratorConfig, UnifiedOrchestrator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def build_harness(config: ExperimentConfig, harness_type: str = "branch"):
    """Create the requested harness.

    - ``branch`` (default): BranchHarness with search_branch workflow — a coordinator
      delegates research to sub-agents (search/browse).
    - ``single``: SingleAgentHarness — one agent searches/browses directly.
    The env (workflow) supplies the matching tools + prompt; see build_env.
    Both honor the same context-management knobs (build_context_config).
    """
    if harness_type == "single":
        return SingleAgentHarness(SingleAgentHarnessConfig(
            max_tokens=config.model.max_tokens,
            max_seq_len=config.model.max_seq_len,
            max_turn=None,  # LLM-turn limit disabled; orchestrator owns the budget.
            enable_thinking=config.harness.enable_thinking,
            backend_type=getattr(config.harness, "backend_type", "chat_api"),
            model=getattr(config.model, "name", ""),
            base_url=getattr(config.model, "api_base", ""),
            tool_call_format=config.harness.tool_call_format,
            context=build_context_config(config.harness),
            memory=build_memory_config(config.harness),
        ))
    backend = None
    if config.harness.backend_type == "vllm_api":
        backend = create_backend(
            "vllm_api", model=config.model.name, base_url=config.model.api_base,
            tool_call_format=config.harness.tool_call_format,
        )
    return BranchHarness(BranchHarnessConfig(
        workflow=config.harness.workflow,
        max_turn=None,  # Main-agent LLM-turn limit disabled.
        max_main_turn=config.harness.max_main_turn,
        branch_max_turn=config.harness.branch_max_turn,
        branch_max_tokens=config.harness.branch_max_tokens,
        max_session=config.harness.max_session,
        max_subagent=config.harness.max_subagent,
        branch_return_max_chars=config.harness.branch_return_max_chars,
        max_branches_per_round=config.harness.max_branches_per_round,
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


def build_env(config: ExperimentConfig, harness_type: str = "branch"):
    from fleetor.env.deep_research.ares_deepsearch_env import FleetorDeepSearchEnvConfig
    from fleetor.env.deep_research.native_adapter import FleetorDeepSearchAdapter

    sandbox = config.environment.sandbox
    # single harness => non-branch workflow so the env emits the single toolset+prompt;
    # branch harness => keep the config workflow (search_branch).
    workflow = "search_single" if harness_type == "single" else config.harness.workflow
    env_config = FleetorDeepSearchEnvConfig(
        task_file=sandbox.task_file,
        max_steps=None,  # No shared search/open_page action budget.
        workflow=workflow,
        reward_mode="judge",
        search_service_url=sandbox.service_url,
        search_timeout=sandbox.search_timeout,
        search_retries=sandbox.search_retries,
        search_topk=sandbox.search_topk,
        judge_api_base=sandbox.judge_api_base,
        judge_api_key=os.environ.get("FLEETOR_JUDGE_API_KEY", sandbox.judge_api_key),
        judge_model=sandbox.judge_model,
        judge_temperature=sandbox.judge_temperature,
        judge_timeout=sandbox.judge_timeout,
        judge_retries=sandbox.judge_retries,
        must_search=True,
    )
    return FleetorDeepSearchAdapter(env_config)


def _save_trajectory(traj_dir: str, task_idx: int, trajectory: dict) -> str:
    """Persist one task's full message-level trajectory to its own JSON file.

    Keeps only the conversational/eval content (messages, per-sub-agent
    conversations, metrics, reward) — tensor fields, if any, are dropped because
    they are neither JSON-serializable nor useful for inspection. Returns the
    written path (or "" if nothing serializable was produced).
    """
    if not trajectory:
        return ""
    record = {
        "task_idx": task_idx,
        "env_reward": trajectory.get("env_reward", 0.0),
        "total_steps": trajectory.get("total_steps", 0),
        "eval_metrics": trajectory.get("eval_metrics", {}),
        "messages": trajectory.get("messages", []),
        "sub_agent_trajectories": trajectory.get("sub_agent_trajectories", {}),
        # Before/after audit of each context compression (present only when a
        # compression strategy actually fired). Each entry pairs the messages
        # sent to the LLM before vs. after compression, for side-by-side compare.
        "compression_records": trajectory.get("compression_records", []),
        "orchestrator_steps": trajectory.get("orchestrator_steps", {}),
        "total_agent_steps": trajectory.get("total_agent_steps", 0),
    }
    os.makedirs(traj_dir, exist_ok=True)
    path = os.path.join(traj_dir, f"traj_{task_idx}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    return path


def run_single_task(config: ExperimentConfig, task_idx: int, traj_dir: str | None = None,
                    harness_type: str = "branch", tokenizer=None) -> dict:
    """Run one task and return result dict.

    When ``traj_dir`` is set, the full message-level trajectory is written to
    ``<traj_dir>/traj_<task_idx>.json`` and its path is recorded in the result.
    """
    if config.harness.backend_type in ("vllm_tensor", "vllm_api") and tokenizer is None:
        raise ValueError(f"backend_type={config.harness.backend_type} requires a tokenizer")
    harness = build_harness(config, harness_type=harness_type)
    env = build_env(config, harness_type=harness_type)

    orch_config = OrchestratorConfig(
        max_steps=None,  # Disable the legacy shared scheduler-cycle limit.
        max_main_steps=(
            config.task.max_steps if harness_type == "single"
            else config.harness.main_orchestrator_steps
        ),
        max_subagent_steps=(
            None if harness_type == "single"
            else config.harness.subagent_orchestrator_steps
        ),
        llm_backend="api",
        model=config.model.name,
        api_base=config.model.api_base,
        api_key=os.environ.get("OPENAI_API_KEY", config.model.api_key),
        temperature=config.model.temperature,
        request_timeout=config.model.request_timeout,
        num_retries=config.model.num_retries,
        retry_backoff=config.model.retry_backoff,
        context_window=config.model.max_seq_len,
    )

    orchestrator = UnifiedOrchestrator(
        harness=harness,
        env=env,
        config=orch_config,
        tokenizer=tokenizer,
    )

    start_time = time.time()
    try:
        trajectory = orchestrator.run_episode(instance_id=str(task_idx))
        reward = trajectory.get("env_reward", 0.0)
        steps = trajectory.get("total_agent_steps", trajectory.get("total_steps", 0))
        metrics = trajectory.get("eval_metrics", {})
    except Exception as e:
        logger.error(f"Task {task_idx} failed with error: {e}")
        traceback.print_exc()
        reward = 0.0
        steps = 0
        metrics = {"error": str(e)}
        trajectory = {}
    finally:
        try:
            env.close()
        except Exception:
            pass

    duration = time.time() - start_time

    result = {
        "task_idx": task_idx,
        "reward": reward,
        "steps": steps,
        "duration_s": round(duration, 1),
        "metrics": metrics,
    }

    if traj_dir:
        try:
            traj_path = _save_trajectory(traj_dir, task_idx, trajectory)
            if traj_path:
                result["trajectory_file"] = traj_path
        except Exception as e:  # saving must never fail the task
            logger.warning(f"Task {task_idx}: failed to save trajectory: {e}")

    return result


def _load_partial(partial_path: str) -> dict:
    """Load already-completed task results from a partial JSONL file.

    Returns {task_idx: result_dict}. Tolerates corrupt/half-written trailing
    lines (e.g. from a hard crash) by skipping them. Later entries for the same
    task_idx win (last write wins).
    """
    done: dict = {}
    if not os.path.exists(partial_path):
        return done
    with open(partial_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                logger.warning(f"[resume] Skipping corrupt line in {partial_path}")
                continue
            idx = rec.get("task_idx")
            if idx is not None:
                done[idx] = rec
    return done


def _append_partial(partial_path: str, result: dict, lock: threading.Lock) -> None:
    """Durably append one task result as a JSON line and fsync to disk.

    If a previous run was killed mid-write and left a line without a trailing
    newline, we prepend one here so the torn record stays isolated on its own
    line (and is skipped on load) instead of corrupting this new record too.
    """
    with lock:
        prefix = ""
        if os.path.exists(partial_path) and os.path.getsize(partial_path) > 0:
            with open(partial_path, "rb") as rf:
                rf.seek(-1, os.SEEK_END)
                if rf.read(1) != b"\n":
                    prefix = "\n"
        with open(partial_path, "a", encoding="utf-8") as f:
            f.write(prefix + json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


def main():
    parser = argparse.ArgumentParser(description="Batch deep research evaluation")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "--policy-model-api-base",
        default=None,
        help="Override config.model.api_base for the evaluated policy model only.",
    )
    parser.add_argument("--max-tasks", type=int, default=None, help="Max tasks to run (default: all)")
    parser.add_argument("--concurrency", type=int, default=20, help="Number of tasks to run in parallel (default: 20; use 1 for sequential)")
    parser.add_argument("--resume", action="store_true", help="Resume from a previous run: skip tasks already recorded in the partial file")
    parser.add_argument("--output", default=None, help="Output JSON file")
    parser.add_argument(
        "--context-strategy", default=None,
        choices=["none", "summary", "sliding_window", "selective",
                 "structured_summary", "micro_compaction", "truncation"],
        help="Context-management strategy (overrides config.harness.context_strategy). "
             "Requires --context-threshold > 0 to take effect.",
    )
    parser.add_argument(
        "--context-threshold", type=int, default=None,
        help="Turns/tokens before compressing (overrides config; 0 = never)",
    )
    parser.add_argument(
        "--context-window", type=int, default=None,
        help="Recent turns kept verbatim after compression / micro-compaction keep_recent",
    )
    parser.add_argument(
        "--context-summarizer", default=None, choices=["heuristic", "llm"],
        help="Summarizer for --context-strategy summary (heuristic=sync no LLM, "
             "llm=extra summary turn). Required when --context-strategy summary.",
    )
    parser.add_argument(
        "--save-trajectories", action="store_true",
        help="Save each task's full message-level trajectory to <output_dir>/<output_stem>_trajectories/traj_<idx>.json",
    )
    parser.add_argument("--harness", choices=["branch", "single"], default=None,
                        help="Override harness type; defaults to the config value")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.policy_model_api_base is not None:
        config.model.api_base = args.policy_model_api_base
    harness_type = args.harness or (
        "single" if config.harness.type == "single" else "branch"
    )

    # Load once before starting workers; chat_api needs no local tokenizer.
    tokenizer = None
    if config.harness.backend_type in ("vllm_tensor", "vllm_api"):
        if not config.model.tokenizer_path:
            parser.error(f"backend_type={config.harness.backend_type} requires model.tokenizer_path")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config.model.tokenizer_path, trust_remote_code=False)

    # Apply optional context-strategy overrides onto the flat HarnessConfig fields
    # that build_context_config(...) reads. Done before any task runs so every
    # harness built per task picks up the same strategy.
    if args.context_strategy is not None:
        config.harness.context_strategy = args.context_strategy
    if args.context_threshold is not None:
        config.harness.context_threshold = args.context_threshold
    if args.context_window is not None:
        config.harness.context_window_size = args.context_window
    if args.context_summarizer is not None:
        config.harness.context_summarizer = args.context_summarizer

    # The summary strategy needs an explicit summarizer; other strategies ignore it.
    if config.harness.context_strategy == "summary" and args.context_summarizer is None:
        parser.error("--context-summarizer is required when --context-strategy summary")

    # Count tasks in task file (parquet or jsonl)
    task_file = config.environment.sandbox.task_file
    if task_file.endswith(".parquet"):
        import pandas as pd
        total_tasks = len(pd.read_parquet(task_file))
    else:
        with open(task_file) as f:
            total_tasks = sum(1 for _ in f)

    max_tasks = args.max_tasks or total_tasks
    max_tasks = min(max_tasks, total_tasks)

    logger.info(f"{'='*60}")
    logger.info(f"BATCH DEEP RESEARCH EVAL")
    logger.info(f"  Config: {args.config}")
    logger.info(f"  Model: {config.model.name}")
    logger.info(f"  Policy model API: {config.model.api_base}")
    logger.info(f"  Tasks: {max_tasks}/{total_tasks}")
    logger.info(f"  Harness: {harness_type}")
    logger.info(f"  Concurrency: {args.concurrency}")
    logger.info(
        f"  Context strategy: {config.harness.context_strategy} "
        f"(threshold={config.harness.context_threshold}, "
        f"trigger={config.harness.context_trigger}, "
        f"window={config.harness.context_window_size})"
    )
    logger.info(f"  Search service: {config.environment.sandbox.service_url}")
    logger.info(f"{'='*60}")

    results = [None] * max_tasks

    # Output paths. The partial file is a durable, append-only JSONL written as
    # each task finishes, so an interrupted run loses nothing and can be resumed.
    out_path = args.output or "./trajectories/deepsearch_batch_results.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    partial_path = out_path + ".partial.jsonl"
    write_lock = threading.Lock()

    # Per-task trajectory directory (only when --save-trajectories is set), placed
    # next to the output file: <output_dir>/<output_stem>_trajectories/.
    traj_dir = None
    if args.save_trajectories:
        stem = os.path.splitext(os.path.basename(out_path))[0]
        traj_dir = os.path.join(os.path.dirname(out_path), f"{stem}_trajectories")
        os.makedirs(traj_dir, exist_ok=True)
        logger.info(f"  Saving trajectories to: {traj_dir}")

    done: dict = {}
    if args.resume:
        done = {i: r for i, r in _load_partial(partial_path).items() if 0 <= i < max_tasks}
        for i, r in done.items():
            results[i] = r
        logger.info(f"  Resume: {len(done)} task(s) already done in {partial_path}, skipping them")
    else:
        # Fresh run: start the partial file clean so stale results aren't mixed in.
        if os.path.exists(partial_path):
            os.remove(partial_path)

    todo = [i for i in range(max_tasks) if i not in done]
    logger.info(f"  To run this session: {len(todo)} task(s) | Partial file: {partial_path}")

    if args.concurrency <= 1:
        # Sequential
        for n, task_idx in enumerate(todo, 1):
            logger.info(f"\n{'='*40}")
            logger.info(f"TASK {task_idx + 1}/{max_tasks} ({n}/{len(todo)} this run)")
            logger.info(f"{'='*40}")

            result = run_single_task(config, task_idx, traj_dir, harness_type=harness_type,
                                     tokenizer=tokenizer)
            results[task_idx] = result
            _append_partial(partial_path, result, write_lock)

            logger.info(
                f"  → reward={result['reward']:.2f} | steps={result['steps']} | "
                f"time={result['duration_s']}s"
            )
    else:
        # Parallel: each task builds its own independent env/harness/orchestrator,
        # so tasks are isolated. Results are slotted back by index to preserve order.
        from concurrent.futures import ThreadPoolExecutor, as_completed

        completed = 0
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            future_to_idx = {
                executor.submit(run_single_task, config, task_idx, traj_dir,
                                harness_type=harness_type, tokenizer=tokenizer): task_idx
                for task_idx in todo
            }
            for future in as_completed(future_to_idx):
                task_idx = future_to_idx[future]
                try:
                    result = future.result()
                except Exception as e:  # run_single_task already guards, this is a safety net
                    logger.error(f"Task {task_idx} crashed: {e}")
                    result = {"task_idx": task_idx, "reward": 0.0, "steps": 0,
                              "duration_s": 0.0, "metrics": {"error": str(e)}}
                results[task_idx] = result
                _append_partial(partial_path, result, write_lock)
                completed += 1
                logger.info(
                    f"[{completed}/{len(todo)}] TASK {task_idx + 1} done → "
                    f"reward={result['reward']:.2f} | steps={result['steps']} | "
                    f"time={result['duration_s']}s"
                )

    # Summary (defensive: a slot should never be None, but guard just in case)
    valid = [r for r in results if r is not None]
    rewards = [r["reward"] for r in valid]
    avg_reward = sum(rewards) / len(rewards) if rewards else 0
    success_count = sum(1 for r in rewards if r > 0)

    logger.info(f"\n{'='*60}")
    logger.info(f"FINAL RESULTS")
    logger.info(f"{'='*60}")
    logger.info(f"  Tasks completed: {len(valid)}/{max_tasks}")
    logger.info(f"  Average reward: {avg_reward:.3f}")
    logger.info(f"  Success count: {success_count}/{len(valid)}")
    logger.info(f"  Success rate: {success_count/len(valid)*100:.1f}%" if valid else "  Success rate: n/a")
    logger.info(f"  Per-task rewards: {rewards}")
    logger.info(f"  Total time: {sum(r['duration_s'] for r in valid):.0f}s")
    logger.info(f"{'='*60}")

    # Save aggregate results (out_path already set up above; partial file retained for resume)
    report = {
        "config": args.config,
        "model": config.model.name,
        "total_tasks": max_tasks,
        "avg_reward": avg_reward,
        "success_count": success_count,
        "success_rate": success_count / len(valid) if valid else 0,
        "results": results,
    }
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info(f"Results saved to: {out_path}")


if __name__ == "__main__":
    main()
