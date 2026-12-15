"""Public release regressions; deterministic CPU execution without services."""
import asyncio
import json

import httpx
import pytest
import torch

from examples.harness.mock_branch.demo import CharacterTokenizer, ScriptedGenerate
from fleetor.env.toy import ToyLookupEnv
from fleetor.env.deep_research.ares_deepsearch_env import (
    FleetorDeepSearchEnvConfig, FleetorDeepSearchEnvWrapper, SyncSearchClient,
)
from fleetor.env.deep_research.tasks import load_tasks, normalize_task
from fleetor.harness.branch.branch_config import BranchHarnessConfig
from fleetor.harness.branch.branch_harness import BranchHarness
from fleetor.harness.common.backend import create_backend
from fleetor.harness.unified_orchestrator import OrchestratorConfig, UnifiedOrchestrator
from slime_example.make_browsecomp_prompt_data import build_prompt_record

NUM_GPUS = 0


def make_branch(strict=False, role="all", train_sub=True):
    return BranchHarness(BranchHarnessConfig(
        ares_0330_strict=strict, workflow="code_branch", backend_type="vllm_tensor",
        max_tokens=20000, max_seq_len=30000, max_turn=10, max_main_turn=4,
        branch_max_turn=4, max_subagent=2, train_sub_agent=train_sub,
        train_agent_type=role, sub_agent_loss_weight=1.0, orchestrator_only_plan=True,
    ), backend=create_backend("vllm_tensor", tool_call_format="native"))


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("role,train_sub,expected", [
    ("all", True, ["main", "sub", "sub"]),
    ("main", True, ["main"]), ("sub", True, ["sub", "sub"]),
    ("all", False, ["main"]), ("main", False, ["main"]),
])
@pytest.mark.asyncio
async def test_roles_control_export_in_both_profiles(strict, role, train_sub, expected):
    tokenizer = CharacterTokenizer()
    env = ToyLookupEnv()
    generator = ScriptedGenerate(tokenizer)
    runner = UnifiedOrchestrator(make_branch(strict, role, train_sub), env,
        OrchestratorConfig(max_steps=20), tokenizer, generate=generator)
    try:
        trajectory = await runner.run_episode_async("toy")
    finally:
        env.close()
    assert trajectory["env_reward"] == 1.0
    metadata = trajectory["agent_metadata_by_sample_index"]
    assert [m["agent_type"] for m in metadata.values()] == expected
    for index, meta in metadata.items():
        own = trajectory["sample_index"] == index
        generated = own & trajectory["assistant_mask"].bool()
        assert trajectory["input_ids"][generated].tolist() == generator.generated[meta["agent_name"]]
        assert torch.all(trajectory["loss_weight"][own] == (1.0 if meta["agent_type"] == "main" else 0.5))


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.asyncio
async def test_sub_only_without_subagent_exports_no_main_tokens(strict):
    tokenizer = CharacterTokenizer()
    env = ToyLookupEnv()
    generator = ScriptedGenerate(tokenizer)
    generator.turns["main"] = 1  # Submit directly, without a branch.
    runner = UnifiedOrchestrator(make_branch(strict, "sub"), env,
        OrchestratorConfig(max_steps=3), tokenizer, generate=generator)
    try:
        trajectory = await runner.run_episode_async("toy")
    finally:
        env.close()
    assert trajectory["input_ids"].numel() == 0
    assert trajectory["agent_metadata_by_sample_index"] == {}


def test_invalid_or_contradictory_role_selection_fails_explicitly():
    with pytest.raises(ValueError, match="train_agent_type"):
        make_branch(role="unknown")
    with pytest.raises(ValueError, match="requires train_sub_agent"):
        make_branch(role="sub", train_sub=False)


@pytest.mark.parametrize("parallel,expected_peak", [(False, 1), (True, 2)])
@pytest.mark.asyncio
async def test_async_mode_serializes_model_and_tools_when_requested(parallel, expected_peak):
    tokenizer = CharacterTokenizer()
    env = ToyLookupEnv()
    generator = ScriptedGenerate(tokenizer)
    active = {"model": 0, "tool": 0}
    peak = dict(active)
    async def model(request, agent_id):
        active["model"] += 1
        peak["model"] = max(peak["model"], active["model"])
        try:
            await asyncio.sleep(0.01)
            return await generator(request, agent_id)
        finally:
            active["model"] -= 1
    async def step(calls, agent_id):
        active["tool"] += 1
        peak["tool"] = max(peak["tool"], active["tool"])
        try:
            await asyncio.sleep(0.01)
            return env.step(calls)
        finally:
            active["tool"] -= 1
    runner = UnifiedOrchestrator(make_branch(), env,
        OrchestratorConfig(max_steps=20, enable_parallel=parallel), tokenizer,
        generate=model, env_step=step)
    try:
        trajectory = await runner.run_episode_async("toy")
    finally:
        env.close()
    assert peak == {"model": expected_peak, "tool": expected_peak}
    assert trajectory["env_reward"] == 1.0
    assert sorted(trajectory["orchestrator_steps"].values()) == [2, 2, 2]


@pytest.mark.parametrize("suffix", ["jsonl", "parquet"])
@pytest.mark.parametrize("row", [
    {"extra_info": {"query": "Capital of France?", "answer": "Paris"}},
    {"question": "Capital of France?", "answer": "Paris"},
    {"extra_info.query": "Capital of France?", "extra_info.answer": "Paris"},
    {"prompt": [{"role": "user", "content": "Capital of France?"}], "answer": "Paris"},
])
def test_prompt_preparation_and_environment_use_identical_tasks(tmp_path, suffix, row):
    task_file = tmp_path / f"tasks.{suffix}"
    if suffix == "jsonl":
        task_file.write_text(json.dumps(row) + "\n")
    else:
        import pandas as pd
        pd.DataFrame([row]).to_parquet(task_file)
    record = build_prompt_record(row, 0, str(task_file))
    assert "Paris" not in json.dumps(record)
    env = FleetorDeepSearchEnvWrapper(FleetorDeepSearchEnvConfig(
        task_file=str(task_file), reward_mode="exact_match", must_search=False))
    try:
        assert env.reset(task_idx=0) == record["prompt"] == "Capital of France?"
        _, reward, done, _ = env.step({"name": "finish", "kwargs": {"answer": "Paris"}})
        assert done and reward == 1.0
    finally:
        env.close()


@pytest.mark.parametrize("row", [{}, {"question": " "}, {"extra_info": {"query": ""}}, []])
def test_empty_or_invalid_questions_are_rejected(row):
    with pytest.raises(ValueError, match="Task row"):
        normalize_task(row)


def test_scored_environment_rejects_missing_answer_and_empty_or_missing_file(tmp_path):
    with pytest.raises(ValueError, match="answer"):
        normalize_task({"question": "Question"}, require_answer=True)
    # Finish-only environments do not require gold labels.
    assert normalize_task({"question": "Question"})["answer"] == ""
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(ValueError, match="no records"):
        load_tasks(empty)
    with pytest.raises(FileNotFoundError):
        FleetorDeepSearchEnvWrapper(FleetorDeepSearchEnvConfig(task_file=str(tmp_path / "missing.jsonl")))


@pytest.mark.parametrize("wrapped", [False, True])
def test_search_client_accepts_documented_response_shapes(monkeypatch, wrapped):
    pages = [{"docid": "1", "url": "https://example.com", "text": "Evidence"}]
    requests = []
    def handle(request):
        requests.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"results": pages} if wrapped else pages)
    client_type = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client_type(
        transport=httpx.MockTransport(handle), **kwargs))
    client = SyncSearchClient("http://localhost", retries=1)
    assert client.search("query", 3) == pages
    assert client.open(docid="1") == pages
    assert requests == [("/search", {"query": "query", "k": 3}),
                        ("/open", {"url": None, "docid": "1"})]


@pytest.mark.parametrize("response", [{"error": "failure"}, "bad", [1], {"results": None}])
def test_search_client_rejects_malformed_payload(monkeypatch, response):
    client_type = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client_type(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=response)), **kwargs))
    with pytest.raises(ValueError, match="list of pages"):
        SyncSearchClient("http://localhost", retries=1).search("query")


@pytest.mark.parametrize("answer,expected_reward", [("Paris", 1.0), ("London", 0.0)])
def test_search_prerequisite_is_independent_of_gold(monkeypatch, answer, expected_reward):
    env = FleetorDeepSearchEnvWrapper(FleetorDeepSearchEnvConfig(reward_mode="exact_match"))
    env.reset(task={"question": "Capital of France?", "answer": "Paris"})
    try:
        obs, reward, done, _ = env.step({"name": "finish", "kwargs": {"answer": answer}})
        assert obs == ("Answer submission failed. You MUST use the search tool to verify "
                       "your answer before submitting. Please search for relevant information first.")
        assert not done and reward == 0.0
        # Invalid queries and failed HTTP calls do not satisfy the prerequisite.
        env.step({"name": "search", "kwargs": {"query": ""}})
        assert not env._has_searched
        def fail(*args):
            raise TimeoutError("synthetic timeout")
        monkeypatch.setattr(env._search_client, "search", fail)
        env.step({"name": "search", "kwargs": {"query": "France capital"}})
        assert not env._has_searched
        monkeypatch.setattr(env._search_client, "search", lambda *args: [])
        env.step({"name": "search", "kwargs": {"query": "France capital"}})
        assert env._has_searched
        _, reward, done, _ = env.step({"name": "finish", "kwargs": {"answer": answer}})
        assert done and reward == expected_reward
    finally:
        env.close()
