"""CPU behavior checks for retained SWE tools, lifecycle, and grading references."""
import base64
import builtins
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import types

import pytest

from fleetor.env.swe.paas_adapter import PaasSandboxAdapter
from fleetor.env.swe.r2egym_tools import R2EGYM_TOOLS_INFO, STR_REPLACE_EDITOR_TOOL, tool_call_to_bashcmd
from fleetor.harness.common.base import ToolCall
from fleetor.sandbox.paas_sandbox import PaasSandbox, ExecResult
from fleetor.sandbox.openclaw_sandbox import OpenClawSandbox
from fleetor.sandbox.r2e_log_parser import parse_log_pytest

NUM_GPUS = 0


def test_real_tool_clis_in_disposable_directory():
    pytest.importorskip("chardet")
    from examples.tasks.swe.tools_smoke import run_demo
    assert all(v == "PASS" or v is True for v in run_demo().values())


def test_core_and_provider_classes_import_without_optional_sdks():
    code = """
import builtins
real_import = builtins.__import__
def guarded(name, *a, **kw):
    if name.split('.')[0] in {'env_sidecar_sdk', 'pssdk', 'docker', 'datasets', 'swebench', 'chardet', 'slime'}:
        raise ImportError('blocked optional dependency: ' + name)
    return real_import(name, *a, **kw)
builtins.__import__ = guarded
from fleetor.sandbox import LocalSandbox, DockerSandbox, PaasSandbox, OpenClawSandbox
from fleetor.env.ares_env import FleetorEnvWrapper
from fleetor.env.swe.ares_swe_env import FleetorSweEnvWrapper
from fleetor.env.swe.ares_openclaw_env import FleetorOpenClawEnvWrapper
from fleetor.env.swe.paas_adapter import PaasSandboxAdapter
from fleetor.env.deep_research.native_adapter import FleetorDeepSearchAdapter
"""
    result = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True,
                            env=dict(os.environ, PYTHONPATH=str(Path(__import__("fleetor").__file__).resolve().parents[1])))
    assert result.returncode == 0, result.stderr


def test_editor_alias_keeps_canonical_schema():
    assert [t["function"]["name"] for t in R2EGYM_TOOLS_INFO] == ["search", "file_editor", "execute_bash", "finish"]
    assert STR_REPLACE_EDITOR_TOOL["function"]["name"] == "str_replace_editor"
    args = {"command": "str_replace", "path": "/testbed/a b.py", "old_str": "x'\n$y", "new_str": "42"}
    import shlex
    parts = shlex.split(tool_call_to_bashcmd("str_replace_editor", args))
    assert parts == ["file_editor", "str_replace", "--path", "/testbed/a b.py", "--old_str", "x'\n$y", "--new_str", "42"]
    assert tool_call_to_bashcmd("execute_bash", {"command": "echo ok"}) == "execute_bash --cmd 'echo ok'"


def test_missing_sdk_fails_before_remote_side_effects(monkeypatch, tmp_path):
    real = builtins.__import__
    def blocked(name, *a, **kw):
        if name.startswith(('env_sidecar_sdk', 'fleetor.sandbox._openclaw_sdk')):
            raise ImportError('blocked for test')
        return real(name, *a, **kw)
    monkeypatch.setattr(builtins, '__import__', blocked)
    box = PaasSandbox('fixture', testbed_root=str(tmp_path))
    with pytest.raises(ImportError, match='env_sidecar_sdk'):
        box.start()
    assert box._remote_container is None
    claw = OpenClawSandbox('fixture', cluster_endpoint='https://sandbox.example.invalid', task_b64_dir=str(tmp_path))
    monkeypatch.setattr(claw, '_start_proxy_server', lambda: pytest.fail('server started without SDK'))
    with pytest.raises(ImportError, match='pssdk'):
        claw.start()


class RemoteFixture:
    sandbox_id = 'fixture-container'
    def __init__(self):
        self.commands = []; self.uploads = {}; self.started = False; self.stopped = False
    def start(self): self.started = True
    def stop(self): self.stopped = True
    def run(self, cmd, path):
        self.commands.append((cmd, path))
        return types.SimpleNamespace(content='ok', exit_code=0)
    def upload_file(self, src, dest): self.uploads[dest] = Path(src).read_text()


def test_paas_lifecycle_uploads_tools_test_script_and_container_config(monkeypatch, tmp_path):
    remote = RemoteFixture(); recorded = {}
    class Config:
        def __init__(self, **kw): self.__dict__.update(kw)
    class Router:
        def __init__(self, config): recorded['router'] = config
        def create_sandbox(self, config): recorded['sandbox'] = config; return remote
    route = types.ModuleType('env_sidecar_sdk.sandbox.route_sandbox')
    route.PaaSSandbox = Router; route.PaaSSandboxConfig = Config
    api = types.ModuleType('env_sidecar_sdk.internal.sidecar_api')
    api.SandboxConfig = api.RuntimeConfig = api.ContainerConfig = Config
    monkeypatch.setitem(sys.modules, route.__name__, route)
    monkeypatch.setitem(sys.modules, api.__name__, api)
    data = tmp_path / 'tasks.jsonl'
    data.write_text(json.dumps({'instance_id':'repo/task:1', 'docker_image':'swebench/fixture',
                               'problem_statement':'Fix the fixture', 'run_tests':'echo fixture-tests'})+'\n')
    monkeypatch.setenv('FLEETOR_SANDBOX_HTTP_PROXY', 'http://proxy.example.invalid:8080')
    monkeypatch.setenv('FLEETOR_SANDBOX_PIP_INDEX_URL', 'https://packages.example.invalid/simple')
    box = PaasSandbox('repo/task:1', testbed_root=str(tmp_path / 'testbeds'), data_path=str(data),
                      application_token='fixture-token', cluster_id='fixture-cluster')
    try:
        assert box.start() == 'Fix the fixture'
        assert remote.started
        assert recorded['sandbox'].container_config.image == 'swebench/fixture'
        assert recorded['sandbox'].container_config.env['HTTP_PROXY'].endswith(':8080')
        assert recorded['router'].cluster_id == 'fixture-cluster'
        assert remote.uploads['/run_tests.sh'] == 'echo fixture-tests'
        assert set(remote.uploads) >= {'/usr/local/bin/'+n for n in ('file_editor','str_replace_editor','execute_bash','search','finish')}
        assert any('packages.example.invalid' in cmd for cmd, _ in remote.commands)
        assert box.execute('echo ready').exit_code == 0
    finally:
        box.stop()
    assert remote.stopped and box._remote_container is None


@pytest.mark.parametrize('workflow,main_names', [(None, {'search','file_editor','execute_bash','finish'}), ('code_branch', {'search','file_editor','execute_bash','finish'})])
def test_adapter_tools_finish_reward_and_cleanup(monkeypatch, workflow, main_names):
    class Box:
        def __init__(self, **kw): self.commands = []; self.grades = 0; self.stopped = False
        def start(self): return 'Fix code'
        def execute(self, cmd): self.commands.append(cmd); return ExecResult('edited', False, 0, 0)
        def calculate_reward(self): self.grades += 1; return 1.0
        def stop(self): self.stopped = True
    monkeypatch.setattr('fleetor.sandbox.paas_sandbox.PaasSandbox', Box)
    env = PaasSandboxAdapter('fixture', workflow=workflow)
    try:
        reset = env.reset()
        assert {t['function']['name'] for t in reset['tools_info']} == main_names
        if workflow:
            assert {t['function']['name'] for t in reset['sub_agent_tools_info']} == {'search','file_editor','execute_bash'}
        env.step([ToolCall(agent_id='sub', tool_name='str_replace_editor', arguments={'command':'view','path':'/testbed/x.py'})])
        assert env.sandbox.commands[0].startswith('file_editor view')
        result = env.step([ToolCall(agent_id='main', tool_name='finish', arguments={})])[0]
        assert result.done and result.reward == 1.0
        assert env.get_reward() == env.get_reward() == 1.0
        assert env.sandbox.grades == 1
        box = env.sandbox
    finally:
        env.close()
    assert box.stopped


@pytest.mark.parametrize('output,expected', [
    ('PASSED tests/test_x.py::test_fix\nPASSED tests/test_x.py::test_old', 1.0),
    ('PASSED tests/test_x.py::test_fix\nFAILED tests/test_x.py::test_old', 0.0),
    ('PASSED tests/test_x.py::test_fix', 0.0),
    ('', 0.0),
])
def test_r2e_reward_requires_matching_complete_test_results(tmp_path, output, expected):
    box = PaasSandbox('fixture', testbed_root=str(tmp_path))
    box._instance = {'docker_image':'r2e/fixture', 'expected_output_json':{'test_fix':'PASSED', 'test_old':'PASSED'}}
    calls = []
    def tests(**kw): calls.append(kw); return ExecResult(output, False, 0, 0)
    box.run_tests = tests
    assert box.calculate_reward() == expected
    assert calls == [{'max_output_chars':None}]


@pytest.mark.parametrize('old_status,expected', [('PASSED',1),('FAILED',0)])
def test_official_swebench_reward_checks_regressions(old_status, expected):
    pytest.importorskip('swebench')
    from fleetor.sandbox.swebench_grading import compute_swebench_reward
    spec = types.SimpleNamespace(repo='psf/requests', version='2.31', instance_id='fixture',
                                 FAIL_TO_PASS=['tests/test_x.py::test_fix'], PASS_TO_PASS=['tests/test_x.py::test_old'])
    output = f'PASSED tests/test_x.py::test_fix\n{old_status} tests/test_x.py::test_old\n'
    assert compute_swebench_reward(spec, output) == expected


def test_openclaw_lifecycle_and_result_without_network(monkeypatch, tmp_path):
    (tmp_path/'fixture.b64').write_text('fixture-bundle')
    events = []
    class Gateway:
        session_id = 'fixture-session'
        def __init__(self, endpoint, token): events.append('gateway')
        def sandbox_start(self, body): events.append('start')
        def run_async(self, **kw):
            assert kw['task_bundle'] == 'fixture-bundle'; events.append('submit'); return {'job_id':'job'}
        def sandbox_stop(self): events.append('stop')
    sdk = types.ModuleType('fleetor.sandbox._openclaw_sdk'); sdk._OpenClawSandboxClusterTool = Gateway
    monkeypatch.setitem(sys.modules, sdk.__name__, sdk)
    private = types.ModuleType('pssdk'); private.errors = types.SimpleNamespace(SandboxResourceLimitError=RuntimeError)
    monkeypatch.setitem(sys.modules, 'pssdk', private)
    box = OpenClawSandbox('fixture', cluster_endpoint='https://sandbox.example.invalid', task_b64_dir=str(tmp_path), mode='proxy')
    monkeypatch.setattr(box, '_detect_server_ip', lambda: '127.0.0.1')
    monkeypatch.setattr(box, '_start_health_server', lambda: events.append('health'))
    monkeypatch.setattr(box, '_start_proxy_server', lambda: events.append('proxy'))
    try:
        assert 'fixture' in box.start()
        bundle = io.BytesIO()
        with tarfile.open(fileobj=bundle, mode='w:gz') as archive:
            payload = json.dumps({'n_resolved':1}).encode(); info = tarfile.TarInfo('results.json'); info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        assert box._process_result({'run_bundle':base64.b64encode(bundle.getvalue()).decode()}) == 'resolved'
        assert box._process_result({}) == 'unresolved'
    finally:
        box.stop()
    assert events == ['health','proxy','gateway','start','submit','stop']


@pytest.mark.asyncio
@pytest.mark.parametrize('branch', [False, True])
async def test_swe_environment_runs_through_public_harness(monkeypatch, branch):
    import torch
    from collections import defaultdict
    from examples.harness.mock_branch.demo import CharacterTokenizer, call
    from fleetor.harness.common.backend import create_backend
    from fleetor.harness.single.single_agent_harness import SingleAgentHarness, SingleAgentHarnessConfig
    from fleetor.harness.branch.branch_harness import BranchHarness
    from fleetor.harness.branch.branch_config import BranchHarnessConfig
    from fleetor.harness.unified_orchestrator import OrchestratorConfig, UnifiedOrchestrator

    class Box:
        def __init__(self, **kw): self.commands = []; self.grades = 0; self.stopped = False
        def start(self): return 'Change answer from 41 to 42.'
        def execute(self, cmd): self.commands.append(cmd); return ExecResult('edited', False, 0, 0)
        def calculate_reward(self): self.grades += 1; return float(bool(self.commands))
        def stop(self): self.stopped = True
    monkeypatch.setattr('fleetor.sandbox.paas_sandbox.PaasSandbox', Box)
    env = PaasSandboxAdapter('fixture', workflow='code_branch' if branch else None)
    tokenizer = CharacterTokenizer(); turns = defaultdict(int)
    async def generate(request, agent_id=None):
        name = agent_id or 'main'; turn = turns[name]; turns[name] += 1
        if branch and name == 'main':
            text = call('branch', description='edit', prompt='Edit answer.py, then return.') if turn == 0 else call('finish', command='submit')
        else:
            text = call('file_editor', command='str_replace', path='/testbed/answer.py', old_str='41', new_str='42') if turn == 0 else (
                call('return', message='Edited.') if branch else call('finish', command='submit'))
        prompt = request['input_ids'].squeeze(0).tolist(); generated = tokenizer.encode(text)
        ids = torch.tensor([prompt + generated], dtype=torch.long)
        return {'input_ids':ids, 'attention_mask':torch.ones_like(ids),
                'logprobs':torch.tensor([0.0]*len(prompt) + [-0.125]*len(generated)), '_agent_name':name}
    backend = create_backend('vllm_tensor', tool_call_format='native')
    if branch:
        harness = BranchHarness(BranchHarnessConfig(
            ares_0330_strict=False, workflow='code_branch', backend_type='vllm_tensor',
            max_tokens=2000, max_seq_len=100000, max_turn=8, max_main_turn=4,
            branch_max_turn=4, max_subagent=1, train_sub_agent=True,
            train_agent_type='all', orchestrator_only_plan=True), backend=backend)
    else:
        harness = SingleAgentHarness(SingleAgentHarnessConfig(
            backend_type='vllm_tensor', max_tokens=2000, max_seq_len=100000,
            max_turn=4, tool_call_format='native'), backend=backend)
    runner = UnifiedOrchestrator(harness, env, OrchestratorConfig(max_steps=8), tokenizer=tokenizer, generate=generate)
    box = None
    try:
        trajectory = await runner.run_episode_async('fixture')
        box = env.sandbox
        assert env.get_reward() == 1.0
        assert box.grades == 1
        assert len(box.commands) == 1 and box.commands[0].startswith('file_editor str_replace')
        assert int(trajectory['assistant_mask'].sum()) > 0
        assert len(trajectory['agent_metadata_by_sample_index']) == (2 if branch else 1)
    finally:
        env.close()
    assert box.stopped


def test_docker_lifecycle_uses_installed_swebench_apis(monkeypatch):
    pytest.importorskip('swebench')
    import docker
    import datasets
    from swebench.harness import docker_build, docker_utils
    from swebench.harness.test_spec import test_spec
    from fleetor.sandbox.docker_sandbox import DockerSandbox
    events = []
    container = types.SimpleNamespace(id='fixture-container', start=lambda: events.append('start'))
    client = object()
    monkeypatch.setattr(docker, 'from_env', lambda: client)
    monkeypatch.setattr(datasets, 'load_dataset', lambda *a, **k: [{'instance_id':'fixture','problem_statement':'fix','FAIL_TO_PASS':'[]','PASS_TO_PASS':'[]'}])
    spec = types.SimpleNamespace(eval_script='echo test')
    monkeypatch.setattr(test_spec, 'make_test_spec', lambda *a, **k: spec)
    monkeypatch.setattr(docker_build, 'build_container', lambda *a, **k: container)
    monkeypatch.setattr(docker_utils, 'exec_run_with_timeout', lambda *a, **k: ('passed',False,0.1))
    monkeypatch.setattr(docker_utils, 'cleanup_container', lambda *a: events.append('stop'))
    box = DockerSandbox('fixture')
    try:
        assert box.start() == 'fix'
        assert box.run_tests().output == 'passed'
        assert box.get_test_results()['pass_to_pass'] == []
    finally:
        box.stop()
    assert events == ['start','stop']


def test_swe_cli_config_and_final_reward_cleanup(monkeypatch, tmp_path):
    from fleetor.config import load_config
    from scripts import eval_swe
    config = load_config(str(Path(__file__).resolve().parents[1] / 'configs/swe.example.yaml'))
    config.harness.backend_type = 'vllm_tensor'
    config.harness.tool_call_format = 'native'
    for kind in ['single','branch','parallel']:
        assert eval_swe.build_harness(config,kind) is not None
        assert eval_swe.build_env(config,'fixture',kind).job_id == ''
    class Env:
        closed = False
        def get_reward(self): assert not self.closed; return 1.0
        def close(self): self.closed = True
    env = Env()
    monkeypatch.setattr(eval_swe, 'build_env', lambda *a, **kw: env)
    class Runner:
        def __init__(self, **kw): pass
        def run_episode(self, **kw): return {'total_steps':1, 'env_reward':0.0}
    monkeypatch.setattr(eval_swe, 'UnifiedOrchestrator', Runner)
    result = eval_swe.run_single_task(config,'fixture',tmp_path,harness_type='single',tokenizer=object())
    assert result['reward'] == 1.0 and env.closed


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__]))
