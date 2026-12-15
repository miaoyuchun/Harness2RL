"""CPU contracts using real Sample/scheduling code from the pinned patched Slime.

Set SLIME_ROOT to that checkout. No Megatron runtime or GPU is used; the loss
reducer is executed from its source AST with a CP=1 rank stub, as noted below.
"""
import ast
import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
from collections.abc import Callable
import torch
import pytest

NUM_GPUS = 0
SLIME_ROOT = os.environ.get("SLIME_ROOT")
if not SLIME_ROOT:
    pytest.skip("set SLIME_ROOT to the pinned patched checkout", allow_module_level=True)
from slime.utils.types import Sample
from slime.utils.dp_schedule import build_dp_schedule
from slime.utils.multi_agent_contract import validate_loss_weights, loss_mask_token_count, get_episode_level_passrate_rewards
from slime_example.trajectory_to_sample import trajectory_to_samples
from slime_example.reward_grouping import post_process_rewards
from slime_example.sglang_bridge import SGLangGenerateHook
from examples.harness.mock_branch.demo import run_demo


@pytest.mark.asyncio
async def test_whole_episode_conversion_preserves_roles_weights_and_identity():
    trajectory, _, _ = await run_demo()
    samples = trajectory_to_samples(SimpleNamespace(), trajectory, Sample(index=8, group_index=2), 1.0)
    assert len(samples) == 3
    assert [s.metadata["agent_type"] for s in samples] == ["main", "sub", "sub"]
    assert all(s.rollout_id == 8 and s.group_index == 2 and s.reward == 1.0 for s in samples)
    for i, sample in enumerate(samples):
        idx = trajectory["sample_index"] == i
        assert sample.tokens == trajectory["input_ids"][idx].tolist()
        first = next(j for j,x in enumerate(trajectory["assistant_mask"][idx]) if x)
        expected = (trajectory["assistant_mask"][idx]*trajectory["loss_weight"][idx])[first:]
        torch.testing.assert_close(torch.tensor(sample.loss_mask), expected)
        assert len(sample.rollout_log_probs) == sample.response_length == len(sample.loss_mask)


@pytest.mark.parametrize("field", ["input_ids", "assistant_mask", "logprobs", "sample_index"])
def test_converter_rejects_missing_required_field(field):
    trajectory = {"input_ids":[1,2], "assistant_mask":[0,1], "logprobs":[0,-1], "sample_index":[0,0]}
    trajectory.pop(field)
    with pytest.raises(ValueError, match="missing"):
        trajectory_to_samples(None, trajectory, Sample(index=0), 0.0)


def test_converter_rejects_misalignment_and_ambiguous_episode_id():
    trajectory = {"input_ids":[1,2], "assistant_mask":[0,1], "logprobs":[0], "sample_index":[0,0]}
    with pytest.raises(ValueError, match="length"):
        trajectory_to_samples(None, trajectory, Sample(index=0), 0.0)
    trajectory["logprobs"] = [0,-1]
    with pytest.raises(ValueError, match="index"):
        trajectory_to_samples(None, trajectory, Sample(group_index=0), 0.0)


@pytest.mark.asyncio
async def test_sglang_bridge_preserves_raw_ids_logprobs_and_clamps_budget(monkeypatch):
    async def post(url, payload, headers=None):
        assert payload["input_ids"] == [11,12,13]
        assert payload["sampling_params"]["max_new_tokens"] == 5
        assert payload["return_logprob"] is True
        return {"meta_info":{"output_token_logprobs":[[-0.5,31,None],[-0.7,32,None]]}}
    monkeypatch.setattr("slime_example.sglang_bridge.post", post)
    hook = SGLangGenerateHook(SimpleNamespace(sglang_router_ip="localhost", sglang_router_port=1, router_policy=None), {}, 24, 20)
    out = await hook({"input_ids":torch.tensor([[11,12,13]]), "max_new_tokens":100}, "sub")
    assert out["input_ids"].tolist() == [[11,12,13,31,32]]
    torch.testing.assert_close(out["logprobs"],torch.tensor([0,0,0,-0.5,-0.7]))


@pytest.mark.asyncio
async def test_sglang_missing_original_tokens_is_error(monkeypatch):
    async def post(*args, **kwargs): return {"text":"not sufficient for training"}
    monkeypatch.setattr("slime_example.sglang_bridge.post", post)
    hook = SGLangGenerateHook(SimpleNamespace(sglang_router_ip="localhost",sglang_router_port=1),{},50,10)
    with pytest.raises(ValueError, match="original token IDs"):
        await hook({"input_ids":torch.tensor([[1]])})


def test_grpo_counts_episodes_not_number_of_agents():
    args=SimpleNamespace(reward_key=None,advantage_estimator="grpo",rewards_normalization=True,grpo_std_normalization=False)
    samples=[Sample(index=0,rollout_id=0,group_index=0,reward=1.0) for _ in range(3)]
    samples += [Sample(index=1,rollout_id=1,group_index=0,reward=0.0)]
    raw, rewards = post_process_rewards(args,samples)
    assert rewards == [0.5,0.5,0.5,-0.5]
    assert get_episode_level_passrate_rewards(raw,[0,0,0,1],[0,0,0,0]) == [1.0,0.0]
    args.advantage_estimator="ppo"
    assert post_process_rewards(args,samples) == (raw,raw)


def test_weighted_masks_are_validated_and_token_counts_are_integer():
    validate_loss_weights([[1,0,0.5,0.5]])
    with pytest.raises(ValueError,match="episode-mean"):
        validate_loss_weights([[0.5]],calculate_per_token_loss=True)
    with pytest.raises(ValueError,match="finite"):
        validate_loss_weights([[float("nan")]])
    result=loss_mask_token_count([torch.tensor([1.,0.,0.5,0.5])])
    assert result.dtype == torch.int64 and result.item() == 3
    assert loss_mask_token_count([torch.tensor([1.,0.,1.])]).item() == 2


def test_real_reducer_loss_and_gradient_are_invariant_to_microbatch_split():
    # Execute the actual pinned reducer, replacing only its CP rank query. This
    # verifies the CP=1 arithmetic, not distributed collectives or GPU execution.
    source=Path(SLIME_ROOT)/"slime/backends/megatron_utils/cp_utils.py"
    tree=ast.parse(source.read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="get_sum_of_sample_mean")
    namespace={"torch":torch,"Callable":Callable,"mpu":SimpleNamespace(get_context_parallel_world_size=lambda:1)}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),"exec"),namespace)
    reducer=namespace[node.name]
    weights=[torch.tensor([1.,1.,0.]),torch.tensor([0.5,0.5]),torch.tensor([0.5,0.5,0.5])]
    denominator=sum(w.sum() for w in weights)
    lengths=[len(w) for w in weights]
    full=torch.arange(sum(lengths),dtype=torch.float32,requires_grad=True)
    combined=reducer(lengths,lengths,weights,[denominator]*3)(full.square())
    grad_full=torch.autograd.grad(combined,full)[0]
    split=full.detach().clone().requires_grad_(True)
    separated=sum(reducer([lengths[i]],[lengths[i]],[weights[i]],[denominator])(chunk.square())
                  for i,chunk in enumerate(split.split(lengths)))
    grad_split=torch.autograd.grad(separated,split)[0]
    torch.testing.assert_close(combined,separated)
    torch.testing.assert_close(grad_full,grad_split)
    binary=[torch.tensor([1.,0.,1.])]
    x=torch.tensor([2.,99.,4.])
    torch.testing.assert_close(reducer([3],[3],binary)(x),torch.tensor(3.))


def test_real_dp_schedule_keeps_episode_in_step_but_can_split_microbatches():
    args=SimpleNamespace(use_dynamic_batch_size=True,max_tokens_per_gpu=10,micro_batch_size=1,balance_by_flops=False,balance_data=False)
    config=dict(dp_size=2,cp_size=1,vpp_size=1,microbatch_group_size_per_vp_stage=1)
    partitions,batches,num_mbs,gbs=build_dp_schedule(args,config,[6,6,6,6],global_batch_size=2,rollout_indices=[0,0,1,1])
    assert gbs == [2] and num_mbs == [2]
    assert sorted(i for p in partitions for i in p) == [0,1,2,3]
    assert len({rank for rank,p in enumerate(partitions) if any(i in [0,1] for i in p)}) == 2

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
