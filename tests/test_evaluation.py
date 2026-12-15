"""Standalone evaluation contracts, using only deterministic loopback services."""
import json
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from examples.harness.mock_branch.demo import CharacterTokenizer, call
from fleetor.config import load_config
from scripts import eval_deepresearch, eval_swe

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def model_service(backend, actions):
    remaining = list(actions)
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append((self.path, body))
            if self.path == '/search':
                response = [{'docid': '1', 'url': 'https://example.com',
                             'text': 'Paris is the capital of France.'}]
            else:
                name, arguments = remaining.pop(0)
                if backend == 'chat_api':
                    response = {'id': 'fixture', 'object': 'chat.completion',
                                'created': 0, 'model': 'fixture', 'choices': [{
                        'index': 0, 'finish_reason': 'tool_calls', 'message': {
                            'role': 'assistant', 'content': '', 'tool_calls': [{
                                'id': f'call_{len(requests)}', 'type': 'function',
                                'function': {'name': name, 'arguments': json.dumps(arguments)},
                            }],
                        },
                    }]}
                else:
                    response = {'id': 'fixture', 'object': 'text_completion',
                                'created': 0, 'model': 'fixture', 'choices': [{
                        'index': 0, 'finish_reason': 'stop',
                        'text': call(name, **arguments),
                    }]}
            data = json.dumps(response).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}', requests, remaining
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize('backend', ['chat_api', 'vllm_api'])
@pytest.mark.parametrize('harness', ['single', 'branch'])
@pytest.mark.parametrize('concurrency', [1, 2])
def test_deepresearch_cli_both_model_interfaces(
    monkeypatch, tmp_path, backend, harness, concurrency,
):
    pytest.importorskip('openai')
    pytest.importorskip('litellm')
    monkeypatch.setenv('OPENAI_API_KEY', 'fixture')
    monkeypatch.setenv('NO_PROXY', '127.0.0.1,localhost')
    monkeypatch.setenv('no_proxy', '127.0.0.1,localhost')
    tokenizer_loads = []
    if backend == 'vllm_api':
        transformers = pytest.importorskip('transformers')
        def load_tokenizer(path, **kwargs):
            tokenizer_loads.append(path)
            return CharacterTokenizer()
        monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', load_tokenizer)

    finish = ('finish', {'answer': 'Paris', 'explanation': 'Verified by search.'})
    actions = [('search', {'query': 'France capital'}), finish]
    if harness == 'branch':
        actions = [
            ('branch', {'description': 'capital', 'instruction': 'Find the capital of France.'}),
            actions[0], ('return', {'message': 'Paris, supported by search result 1.'}), finish,
        ]
    with model_service(backend, actions) as (base, requests, remaining):
        raw = yaml.safe_load((ROOT / 'configs/deepresearch.example.yaml').read_text())
        raw['model'].update(name='openai/fixture' if backend == 'chat_api' else 'fixture',
                            api_base=base + '/v1', api_key='fixture',
                            tokenizer_path='fixture-tokenizer', max_seq_len=100000,
                            request_timeout=5, num_retries=0)
        raw['harness'].update(backend_type=backend, tool_call_format='native',
                              main_orchestrator_steps=6, subagent_orchestrator_steps=6)
        raw['task']['max_steps'] = 6
        raw['environment']['sandbox'].update(
            task_file=str(ROOT / 'examples/tasks/deepresearch/tasks.jsonl'),
            service_url=base, judge_api_base=base + '/judge',
        )
        config_path = tmp_path / 'config.yaml'
        config_path.write_text(yaml.safe_dump(raw))
        output = tmp_path / 'result.json'
        monkeypatch.setattr(sys, 'argv', [
            'eval_deepresearch', '--config', str(config_path), '--harness', harness,
            '--max-tasks', '1', '--concurrency', str(concurrency),
            '--save-trajectories', '--output', str(output),
        ])
        eval_deepresearch.main()
        report = json.loads(output.read_text())
        assert report['avg_reward'] == report['success_rate'] == 1.0
        assert 'error' not in report['results'][0]['metrics']
        assert not remaining
        search_requests = [body for path, body in requests if path == '/search']
        assert [body['query'] for body in search_requests] == ['France capital']
        model_requests = [(path, body) for path, body in requests if path != '/search']
        expected_path = '/v1/chat/completions' if backend == 'chat_api' else '/v1/completions'
        assert all(path == expected_path for path, _ in model_requests)
        assert all(body['model'] == 'fixture' for _, body in model_requests)
        if backend == 'vllm_api':
            assert tokenizer_loads == ['fixture-tokenizer']
            assert all('prompt' in body and 'messages' not in body for _, body in model_requests)
        else:
            assert all(body['messages'] and body['tools'] for _, body in model_requests)
        trajectory = json.loads(Path(report['results'][0]['trajectory_file']).read_text())
        assert trajectory['messages']
        if harness == 'branch':
            assert trajectory['sub_agent_trajectories']
        request_count = len(requests)
        monkeypatch.setattr(sys, 'argv', sys.argv + ['--resume'])
        eval_deepresearch.main()
        assert len(requests) == request_count


def test_vllm_requires_tokenizer_before_acquiring_environment(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail('An invalid tokenizer configuration must fail before acquiring an environment')
    for module, filename, args in [
        (eval_deepresearch, 'deepresearch.vllm.example.yaml', (0,)),
        (eval_swe, 'swe.vllm.example.yaml', ('fixture', tmp_path)),
    ]:
        config = load_config(str(ROOT / 'configs' / filename))
        monkeypatch.setattr(module, 'build_env', forbidden)
        with pytest.raises(ValueError, match='requires a tokenizer'):
            module.run_single_task(config, *args)


@pytest.mark.parametrize('harness', ['single', 'branch', 'parallel'])
def test_swe_vllm_config_parses_model_native_tools(harness):
    config = load_config(str(ROOT / 'configs/swe.vllm.example.yaml'))
    built = eval_swe.build_harness(config, harness)
    backend = built.backend
    state = backend.init_state()
    parsed = backend.parse_llm_output({'text': call('execute_bash', command='pwd')}, state)
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0]['function'] == 'execute_bash'


def test_swe_vllm_preflight_uses_completions(monkeypatch, tmp_path):
    pytest.importorskip('openai')
    monkeypatch.setenv('NO_PROXY', '127.0.0.1,localhost')
    monkeypatch.setenv('no_proxy', '127.0.0.1,localhost')
    route = ModuleType('env_sidecar_sdk.sandbox.route_sandbox')
    route.PaaSSandbox = object
    monkeypatch.setitem(sys.modules, 'env_sidecar_sdk', ModuleType('env_sidecar_sdk'))
    monkeypatch.setitem(sys.modules, 'env_sidecar_sdk.sandbox', ModuleType('env_sidecar_sdk.sandbox'))
    monkeypatch.setitem(sys.modules, 'env_sidecar_sdk.sandbox.route_sandbox', route)
    monkeypatch.setitem(sys.modules, 'swebench', ModuleType('swebench'))
    with model_service('vllm_api', [('finish', {})]) as (base, requests, remaining):
        config = load_config(str(ROOT / 'configs/swe.vllm.example.yaml'))
        config.model.api_base = base + '/v1'
        config.model.request_timeout = 5
        config.environment.sandbox.data_path = str(tmp_path)
        assert eval_swe.preflight_check(config)
        assert not remaining
        assert [path for path, _ in requests] == ['/v1/completions']
        assert requests[0][1]['model'] == 'Qwen3-8B'
