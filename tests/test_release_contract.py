import asyncio
import torch
import pytest
from examples.harness.mock_branch.demo import CharacterTokenizer, ScriptedGenerate, call, run_demo
from fleetor.env.toy import ToyLookupEnv, LOOKUP, FINISH
from fleetor.harness.single.single_agent_harness import SingleAgentHarness, SingleAgentHarnessConfig
from fleetor.harness.unified_orchestrator import UnifiedOrchestrator, OrchestratorConfig

NUM_GPUS = 0

@pytest.mark.asyncio
async def test_branch_generated_ids_are_preserved_and_observations_masked():
    trajectory, generator, env = await run_demo()
    assert env.closed and env.get_reward() == 1.0
    for index, meta in trajectory["agent_metadata_by_sample_index"].items():
        own = trajectory["sample_index"] == index
        generated = own & (trajectory["assistant_mask"] == 1)
        assert trajectory["input_ids"][generated].tolist() == generator.generated[meta["agent_name"]]
        assert torch.all(trajectory["logprobs"][generated] == -0.125)
        assert torch.all(trajectory["logprobs"][own & ~generated] == 0)
        weight = 1.0 if meta["agent_type"] == "main" else 0.5
        assert torch.all(trajectory["loss_weight"][own] == weight)
    assert len([c for c in env.calls if c[1] == "lookup"]) == 2


@pytest.mark.asyncio
async def test_public_async_runner_single_agent_and_reuse():
    class SingleEnv(ToyLookupEnv):
        def reset(self, instance_id=None, **kwargs):
            data = super().reset(instance_id, **kwargs)
            data["tools_info"] = [LOOKUP, FINISH]
            data["system_prompt"] = "Look up alpha and finish."
            return data
    tokenizer = CharacterTokenizer()
    harness = SingleAgentHarness(SingleAgentHarnessConfig(
        max_tokens=20000, max_seq_len=30000, max_turn=5,
        backend_type="vllm_tensor", tool_call_format="native"))
    env = SingleEnv()
    turns = []
    async def generate(request, agent_id):
        text = call("lookup", key="alpha") if not turns else call("finish", answer="42")
        turns.append(text)
        prompt = request["input_ids"].squeeze(0).tolist()
        new = tokenizer.encode(text)
        ids = torch.tensor([prompt+new])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                "logprobs": torch.tensor([0.0]*len(prompt)+[-0.25]*len(new))}
    runner = UnifiedOrchestrator(harness, env, OrchestratorConfig(max_steps=5), tokenizer, generate=generate)
    for _ in range(2):
        turns.clear()
        trajectory = await runner.run_episode_async("single")
        assert trajectory["total_steps"] == 2
        mask = trajectory["assistant_mask"].bool()
        assert trajectory["input_ids"][mask].tolist() == tokenizer.encode("".join(turns))
    env.close()


@pytest.mark.asyncio
async def test_async_runner_propagates_error_for_caller_cleanup():
    class BadEnv(ToyLookupEnv):
        def reset(self, *args, **kwargs):
            raise RuntimeError("synthetic setup failure")
    env = BadEnv()
    runner = UnifiedOrchestrator(None, env, OrchestratorConfig())
    try:
        with pytest.raises(RuntimeError, match="synthetic setup failure"):
            await runner.run_episode_async()
    finally:
        env.close()
    assert env.closed



def test_tensor_output_masks_ids_and_logprobs_together():
    from fleetor.harness.common.backend import create_backend
    backend = create_backend("vllm_tensor", tokenizer=CharacterTokenizer(), tool_call_format="native")
    state = backend.init_state()
    state.prompt_state = torch.tensor([65, 66])
    result = backend.parse_llm_output({
        "input_ids": torch.tensor([[65, 66, 67, 68, 69]]),
        "attention_mask": torch.tensor([[1, 1, 1, 0, 1]]),
        "logprobs": torch.tensor([0., 0., -.1, -.2, -.3]),
    }, state)
    assert result.response_delta["token_ids"].tolist() == [67, 69]
    torch.testing.assert_close(result.response_delta["logprobs"], torch.tensor([-.1, -.3]))
    backend.append_response(state, result)
    exported = backend.get_trajectory(state)
    assert exported["input_ids"].tolist() == [65, 66, 67, 69]
    torch.testing.assert_close(exported["logprobs"], torch.tensor([0., 0., -.1, -.3]))


@pytest.mark.parametrize("change,match", [
    ({"logprobs": None}, "missing required logprobs"),
    ({"logprobs": torch.tensor([0., 0.])}, "identical lengths"),
    ({"logprobs": torch.tensor([0., 0., float("nan")])}, "finite"),
    ({"input_ids": torch.tensor([[65., 66., 67.]])}, "integer"),
    ({"input_ids": torch.tensor([[65, 66, -1]])}, "nonnegative"),
    ({"input_ids": torch.tensor([[64, 66, 67]])}, "context prefix"),
    ({"attention_mask": torch.tensor([[1., 1., .5]])}, "only 0 or 1"),
    ({"attention_mask": torch.tensor([[0, 1, 1]])}, "retain the full"),
    ({"attention_mask": torch.ones(2, 3)}, "shape"),
])
def test_tensor_output_rejects_invalid_sampling_records(change, match):
    from fleetor.harness.common.backend import create_backend
    backend = create_backend("vllm_tensor", tokenizer=CharacterTokenizer())
    state = backend.init_state()
    state.prompt_state = torch.tensor([65, 66])
    output = {"input_ids": torch.tensor([[65, 66, 67]]),
              "attention_mask": torch.ones(1, 3), "logprobs": torch.tensor([0., 0., -.1])}
    output.update(change)
    with pytest.raises(ValueError, match=match):
        backend.parse_llm_output(output, state)
    assert state.response_state.token_ids.numel() == 0


@pytest.mark.parametrize("length", [10, 20])
def test_overlong_context_is_rejected_without_silent_cropping(length):
    from fleetor.harness.common.backend import create_backend
    backend = create_backend("vllm_tensor", tokenizer=CharacterTokenizer())
    state = backend.init_state()
    original = torch.arange(65, 65 + length)
    state.prompt_state = original.clone()
    with pytest.raises(ValueError, match="Implicit left cropping"):
        backend.get_llm_input(state, max_tokens=100, max_seq_len=10)
    torch.testing.assert_close(state.prompt_state, original)


@pytest.mark.parametrize("field", ["logprobs", "assistant_mask", "token_msg_idx"])
def test_export_rejects_misaligned_internal_state(field):
    from fleetor.harness.common.backend import create_backend
    backend = create_backend("vllm_tensor", tokenizer=CharacterTokenizer())
    state = backend.init_state()
    state.prompt_state = torch.tensor([65])
    setattr(state.response_state, field, torch.tensor([0]))
    with pytest.raises(ValueError, match="misaligned"):
        backend.get_trajectory(state)


@pytest.mark.parametrize("task_module", [None, "custom_tasks.research"])
def test_training_script_preserves_task_selection_without_starting_training(tmp_path, task_module):
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    bindir = tmp_path / "bin"
    bindir.mkdir()
    python = bindir / "python"
    python.write_text("#!" + sys.executable + "\nimport json,os,sys\nprint(json.dumps({'task':os.environ['FLEETOR_TASK_MODULE'],'argv':sys.argv[1:]}))\n")
    python.chmod(0o755)
    model_args = tmp_path / "model.sh"
    model_args.write_text("MODEL_ARGS=(--test-model-flag)\n")
    env = dict(os.environ, PATH=str(bindir) + os.pathsep + os.environ["PATH"],
               SLIME_ROOT=str(tmp_path), MODEL_ARGS_FILE=str(model_args),
               HF_CHECKPOINT=str(tmp_path), ACTOR_CHECKPOINT=str(tmp_path), ALGORITHM="grpo")
    env.pop("FLEETOR_TASK_MODULE", None)
    if task_module is not None:
        env["FLEETOR_TASK_MODULE"] = task_module
    result = subprocess.run(["bash", str(root / "examples/rl_frameworks/slime/train.sh")], env=env,
                            check=True, capture_output=True, text=True)
    recorded = json.loads(result.stdout)
    assert recorded["task"] == (task_module or "slime_example.tasks.toy")
    assert recorded["argv"][0] == "train.py"


def test_ray_submission_carries_task_and_paths_in_actual_runtime_env(tmp_path, monkeypatch):
    import json
    import os
    from pathlib import Path
    import runpy
    import subprocess
    from types import SimpleNamespace
    root = Path(__file__).resolve().parents[1]
    for key in ("SLIME_ROOT", "HF_CHECKPOINT", "MODEL_ARGS_FILE", "ACTOR_CHECKPOINT"):
        monkeypatch.setenv(key, str(tmp_path / key))
    monkeypatch.setenv("ALGORITHM", "grpo")
    monkeypatch.setenv("FLEETOR_TASK_MODULE", "custom_tasks.research")
    monkeypatch.setenv("FLEETOR_JUDGE_API_KEY", "test-only-secret")
    captured = {}
    def submit(command, **kwargs):
        assert command[:3] == ["ray", "job", "submit"]
        runtime_path = Path(command[command.index("--runtime-env") + 1])
        assert runtime_path.stat().st_mode & 0o777 == 0o600
        captured["path"] = runtime_path
        captured["runtime"] = json.loads(runtime_path.read_text())
        assert command[-2:] == ["--actor-num-nodes", "2"]
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess, "run", submit)
    script = runpy.run_path(str(root / "examples/rl_frameworks/slime/submit_ray.py"))
    assert script["main"](["--address", "http://localhost:8265", "--", "--actor-num-nodes", "2"]) == 0
    values = captured["runtime"]["env_vars"]
    assert values["FLEETOR_TASK_MODULE"] == "custom_tasks.research"
    assert values["FLEETOR_JUDGE_API_KEY"] == "test-only-secret"
    assert str(root / "examples/rl_frameworks/slime") in values["PYTHONPATH"].split(os.pathsep)
    assert not captured["path"].exists()


def test_ray_submission_dry_run_does_not_contact_cluster_or_print_secrets(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    import runpy
    import subprocess
    root = Path(__file__).resolve().parents[1]
    for key in ("SLIME_ROOT", "HF_CHECKPOINT", "MODEL_ARGS_FILE", "ACTOR_CHECKPOINT"):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setenv("ALGORITHM", "grpo")
    monkeypatch.setenv("FLEETOR_JUDGE_API_KEY", "test-only-secret")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("dry-run submitted a job"))
    script = runpy.run_path(str(root / "examples/rl_frameworks/slime/submit_ray.py"))
    assert script["main"](["--address", "http://localhost:8265", "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "FLEETOR_JUDGE_API_KEY" in output and "test-only-secret" not in output


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
