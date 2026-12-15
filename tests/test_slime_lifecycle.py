"""Whole-entry CPU checks with real pinned Slime Samples and a scripted transport.

Only tokenizer loading and the external HTTP response are replaced. The adapter,
SGLang bridge, Harness, environment, conversion and reward grouping are real.
"""
import asyncio
import importlib
import os
from types import SimpleNamespace

import pytest
import torch

NUM_GPUS = 0
SLIME_ROOT = os.environ.get("SLIME_ROOT")
if not SLIME_ROOT:
    pytest.skip("set SLIME_ROOT to the pinned patched checkout", allow_module_level=True)
from slime.utils.types import Sample
from slime_example.trajectory_to_sample import trajectory_to_samples
from slime_example.reward_grouping import post_process_rewards
from examples.harness.mock_branch.demo import CharacterTokenizer, call
from fleetor.env.toy import ToyLookupEnv

generation = importlib.import_module("slime_example.generate")


def args_for_test():
    return SimpleNamespace(hf_checkpoint="test-codec", partial_rollout=False,
        rollout_max_context_len=30000, eval_max_context_len=30000,
        rollout_temperature=1.0, rollout_top_p=1.0, rollout_top_k=-1,
        sglang_router_ip="localhost", sglang_router_port=30000,
        router_policy="consistent_hashing", reward_key=None,
        advantage_estimator="grpo", rewards_normalization=True,
        grpo_std_normalization=False)


@pytest.fixture
def scripted_transport(monkeypatch):
    codec = CharacterTokenizer()
    requests = []
    environments = []
    monkeypatch.setattr(generation.AutoTokenizer, "from_pretrained", lambda *a, **kw: codec)
    def build_env(args, sample):
        env = ToyLookupEnv()
        environments.append(env)
        return env
    monkeypatch.setattr(generation.task_mod, "build_env", build_env)
    async def post(url, payload, headers=None):
        assert url == "http://localhost:30000/generate"
        assert payload["return_logprob"] is True
        assert payload["sampling_params"]["top_p"] == 1
        assert 0 < payload["sampling_params"]["max_new_tokens"] <= 8192
        text = codec.decode(payload["input_ids"])
        if "Find the sum of the values for alpha and beta." in text:
            response = call("finish", answer="42") if '<tool_call>{"name": "branch"' in text else (
                call("branch", description="alpha", prompt="Look up alpha and return its value.")
                + call("branch", description="beta", prompt="Look up beta and return its value."))
        else:
            key = "alpha" if "Look up alpha and return its value." in text else "beta"
            response = (call("return", message=str(7 if key == "alpha" else 35))
                        if '<tool_call>{"name": "lookup"' in text else call("lookup", key=key))
        ids = codec.encode(response)
        assert len(ids) <= payload["sampling_params"]["max_new_tokens"]
        requests.append((headers["X-SMG-Routing-Key"], payload, ids))
        return {"meta_info": {"output_token_logprobs": [[-0.125, token, None] for token in ids]}}
    monkeypatch.setattr("slime_example.sglang_bridge.post", post)
    return requests, environments


async def run_episode(index=0):
    return await generation.generate(args_for_test(), Sample(
        index=index, group_index=index // 2, session_id=f"episode-{index}",
        label="0", metadata={"instance_id": "0"}), {})


def check_episode(samples, index):
    assert len(samples) == 3
    assert [s.metadata["agent_type"] for s in samples] == ["main", "sub", "sub"]
    assert all(isinstance(s, Sample) and not s.remove_sample and s.reward == 1.0 for s in samples)
    assert all(s.rollout_id == index and s.group_index == index // 2 for s in samples)
    for s in samples:
        assert s.status == Sample.Status.COMPLETED
        assert len(s.loss_mask) == len(s.rollout_log_probs) == s.response_length
        assert any(s.loss_mask)
        expected_weight = 1.0 if s.metadata["agent_type"] == "main" else 0.5
        assert set(s.loss_mask) == {0.0, expected_weight}
        assert all(lp == (-0.125 if mask else 0.0) for lp, mask in zip(s.rollout_log_probs, s.loss_mask))


def test_complete_adapter_survives_event_loop_recreation(scripted_transport):
    for index in range(2):
        check_episode(asyncio.run(run_episode(index)), index)
    requests, environments = scripted_transport
    assert len(requests) == 12
    assert len(environments) == 2 and all(env.closed for env in environments)
    assert {session for session, _, _ in requests} == {"episode-0", "episode-1"}


@pytest.mark.asyncio
async def test_concurrent_episodes_keep_identity_and_share_loop_pool(scripted_transport):
    loop = asyncio.get_running_loop()
    pool = generation._ensure_sandbox_executor(loop)
    results = await asyncio.gather(run_episode(0), run_episode(1))
    for index, samples in enumerate(results):
        check_episode(samples, index)
    assert generation._ensure_sandbox_executor(loop) is pool
    # One winning episode and one losing episode must be two GRPO observations,
    # even though each contributes three agent Samples.
    for sample in results[1]:
        sample.reward = 0.0
    _, advantages = post_process_rewards(args_for_test(), results[0] + results[1])
    assert advantages == [0.5] * 3 + [-0.5] * 3
    assert all(env.closed for env in scripted_transport[1])


@pytest.mark.parametrize("value", [0.5, -0.5, 1.5, 1.00000001, float("nan"), float("inf")])
@pytest.mark.parametrize("tensor", [False, True])
def test_nonbinary_mask_is_rejected_before_cast(value, tensor):
    mask = [0, value, 1]
    if tensor:
        mask = torch.tensor(mask, dtype=torch.float64)
    trajectory = {"input_ids": [1, 2, 3], "assistant_mask": mask,
                  "logprobs": [0.0, -0.1, -0.2], "sample_index": [0, 0, 0]}
    with pytest.raises(ValueError, match="assistant_mask"):
        trajectory_to_samples(args_for_test(), trajectory, Sample(index=0), 1.0)


@pytest.mark.parametrize("value", [0.5, 0.0, None, float("nan")])
@pytest.mark.asyncio
async def test_effective_top_p_override_is_rejected_before_setup(monkeypatch, value):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid sampling config reached tokenizer setup")
    monkeypatch.setattr(generation.AutoTokenizer, "from_pretrained", forbidden)
    with pytest.raises(ValueError, match="effective top_p"):
        await generation.generate(args_for_test(), Sample(index=0), {"top_p": value})


def test_effective_top_p_and_other_overrides_are_preserved():
    args = args_for_test()
    args.rollout_top_p = 0.5
    incoming = {"top_p": 1.0, "temperature": 0.2, "max_new_tokens": 99}
    effective = generation._build_sampling_params(args, incoming)
    assert effective == {"top_p": 1.0, "temperature": 0.2, "top_k": -1}
    assert incoming["max_new_tokens"] == 99


@pytest.mark.asyncio
async def test_transport_failure_closes_environment_and_removes_sample(scripted_transport, monkeypatch):
    async def broken(*args, **kwargs):
        raise RuntimeError("synthetic transport failure")
    monkeypatch.setattr("slime_example.sglang_bridge.post", broken)
    samples = await run_episode()
    assert len(samples) == 1 and samples[0].remove_sample
    assert samples[0].status == Sample.Status.FAILED
    assert samples[0].loss_mask == [0] and samples[0].reward == 0.0
    assert scripted_transport[1][0].closed


@pytest.mark.parametrize("harness_type,role,expected_roles", [
    ("single", "all", ["main"]),
    ("branch", "all", ["main", "sub"]),
    ("branch", "main", ["main"]),
    ("branch", "sub", ["sub"]),
])
@pytest.mark.asyncio
async def test_deepresearch_factory_through_complete_adapter(
    tmp_path, monkeypatch, harness_type, role, expected_roles,
):
    """Real task factory + real HTTP search client with in-memory transports."""
    import contextvars
    import json
    from collections import defaultdict
    import httpx
    from slime_example.make_browsecomp_prompt_data import build_prompt_record
    from slime_example.sglang_bridge import SGLangGenerateHook

    row = {"extra_info": {"query": "Capital of France?", "answer": "Paris"}}
    task_file = tmp_path / "tasks.jsonl"
    task_file.write_text(json.dumps(row) + "\n")
    record = build_prompt_record(row, 0, str(task_file))
    task_module = importlib.import_module("slime_example.tasks.browsecomp")
    monkeypatch.setattr(generation, "task_mod", task_module)
    for key, value in {
        "FLEETOR_HARNESS_TYPE": harness_type,
        "FLEETOR_TRAIN_AGENT_TYPE": role,
        "FLEETOR_TRAIN_SUB_AGENT": "true",
        "FLEETOR_REWARD_MODE": "exact_match",
        "FLEETOR_SEARCH_SERVICE_URL": "http://localhost:8010",
        "FLEETOR_MUST_SEARCH": "true",
    }.items():
        monkeypatch.setenv(key, value)
    codec = CharacterTokenizer()
    monkeypatch.setattr(generation.AutoTokenizer, "from_pretrained", lambda *a, **kw: codec)
    current_agent = contextvars.ContextVar("test_agent")
    class TaggedBridge(SGLangGenerateHook):
        async def __call__(self, request, agent_id=None):
            tag = current_agent.set(agent_id)
            try:
                return await super().__call__(request, agent_id)
            finally:
                current_agent.reset(tag)
    monkeypatch.setattr(generation, "SGLangGenerateHook", TaggedBridge)
    turns = defaultdict(int)
    async def model_response(url, payload, headers=None):
        agent = current_agent.get()
        turn = turns[agent]
        turns[agent] += 1
        if agent == "main" and harness_type == "branch":
            text = (call("branch", description="capital", instruction="Search for the capital of France and return it.")
                    if turn == 0 else call("finish", answer="Paris", explanation="Verified by search."))
        else:
            text = call("search", query="France capital") if turn == 0 else (
                call("finish", answer="Paris", explanation="Verified by search.")
                if harness_type == "single" else call("return", message="Paris, supported by search result 1."))
        ids = codec.encode(text)
        assert len(ids) <= payload["sampling_params"]["max_new_tokens"]
        return {"meta_info": {"output_token_logprobs": [[-0.125, token, None] for token in ids]}}
    monkeypatch.setattr("slime_example.sglang_bridge.post", model_response)
    searches = []
    def search_response(request):
        assert request.url.path == "/search"
        searches.append(json.loads(request.content)["query"])
        # Exercise the formerly broken bare-list response shape end to end.
        return httpx.Response(200, json=[{"docid": "1", "url": "https://example.com", "text": "Paris is the capital of France."}])
    client_type = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client_type(
        transport=httpx.MockTransport(search_response), **kw))
    samples = await generation.generate(args_for_test(), Sample(
        index=0, group_index=0, prompt=record["prompt"], label=record["label"], metadata=record["metadata"]), {})
    assert searches == ["France capital"]
    assert [s.metadata["agent_type"] for s in samples] == expected_roles
    assert all(s.reward == 1.0 and not s.remove_sample and any(s.loss_mask) for s in samples)
    assert turns["main"] == 2
    assert all(len(s.loss_mask) == len(s.rollout_log_probs) == s.response_length for s in samples)


@pytest.mark.parametrize("factory", ["build_harness", "build_orchestrator_config"])
@pytest.mark.asyncio
async def test_setup_configuration_failure_closes_created_environment(scripted_transport, monkeypatch, factory):
    def broken(*args, **kwargs):
        raise ValueError("invalid task configuration")
    monkeypatch.setattr(generation.task_mod, factory, broken)
    with pytest.raises(ValueError, match="invalid task configuration"):
        await run_episode()
    assert len(scripted_transport[1]) == 1 and scripted_transport[1][0].closed


@pytest.mark.asyncio
async def test_invalid_sampler_record_is_removed_and_environment_closed(scripted_transport, monkeypatch):
    async def missing_logprobs(request, agent_id=None):
        return {"input_ids": request["input_ids"], "attention_mask": request["attention_mask"]}
    monkeypatch.setattr(generation, "SGLangGenerateHook", lambda **kw: missing_logprobs)
    samples = await run_episode()
    assert len(samples) == 1 and samples[0].remove_sample and samples[0].loss_mask == [0]
    assert scripted_transport[1][0].closed


@pytest.mark.parametrize("std_norm", [False, True])
def test_removed_episodes_do_not_change_valid_grpo_statistics(std_norm):
    args = args_for_test()
    args.grpo_std_normalization = std_norm
    valid = [Sample(index=0, rollout_id=0, group_index=0, reward=1.) for _ in range(3)]
    # A real wrong answer remains part of the baseline.
    valid.append(Sample(index=1, rollout_id=1, group_index=0, reward=0.))
    removed = generation._failed_sample(Sample(index=2, group_index=0))
    expected = post_process_rewards(args, valid)[1]
    raw, actual = post_process_rewards(args, valid + removed)
    assert actual[:-1] == expected and actual[-1] == 0.
    assert expected[0] > 0 and expected[-1] < 0
    assert len(raw) == len(valid) + 1


def test_all_removed_and_single_valid_grpo_groups_have_finite_zero_advantages():
    removed = generation._failed_sample(Sample(index=0, group_index=0))
    assert post_process_rewards(args_for_test(), removed)[1] == [0.]
    success = Sample(index=1, rollout_id=1, group_index=0, reward=1.)
    assert post_process_rewards(args_for_test(), [success] + removed)[1] == [0., 0.]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
