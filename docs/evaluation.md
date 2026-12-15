# Standalone Harness evaluation

Fleetor can evaluate a Harness **without an RL framework**. Both evaluation modes
reuse the same Agent scheduling, tool/environment execution, termination and reward
logic. The entry points are `scripts/eval_deepresearch.py` and `scripts/eval_swe.py`.
Run commands from the repository root after installing the project in a virtualenv.

## Choose the model interface

| Mode | `harness.backend_type` | Model request | Client tokenizer | Model name |
|---|---|---|---|---|
| Chat API | `chat_api` | LiteLLM → Chat Completions with messages/tools | Not required | For an OpenAI-compatible endpoint, `openai/<served-name>` |
| vLLM completions | `vllm_api` | OpenAI client → `/v1/completions` with a rendered prompt | `model.tokenizer_path`, matching the server model | Exact served name, without the LiteLLM `openai/` prefix |

Here “vLLM mode” means connecting to an already running vLLM server. Fleetor does
not load model weights or start an in-process vLLM engine. A vLLM server can also be
used through `chat_api` if its Chat Completions endpoint supports the model's tool
calling format. In that case, configure the server's tool parser as required by
that model and vLLM version.

The separate `vllm_tensor` backend is primarily the token-state interface for RL.
Its legacy text-completions fallback re-encodes responses and fills logprobs with
zeros. Use `vllm_api` for text evaluation; use a native generation hook for training.

## Chat API evaluation

```bash
python -m pip install -e '.[api,deepresearch]'
export OPENAI_API_KEY='your-key'
python scripts/eval_deepresearch.py --config configs/deepresearch.example.yaml \
  --harness branch --max-tasks 1 --concurrency 1 --save-trajectories \
  --output outputs/deepresearch-api.json
```

Edit the config before running: `model.name`, `model.api_base`, task data,
search service, and judge endpoint/model. The localhost values are examples, not
bundled services. `FLEETOR_JUDGE_API_KEY` supplies a separate judge key.
Use `--harness single` to evaluate one agent with the same task/model configuration.
For non-Qwen APIs that reject `chat_template_kwargs`, set `harness.enable_thinking`
to `true` so the runner does not send the Qwen-specific disable-thinking option.
This setting does not enable provider-specific reasoning features.

## vLLM evaluation

Start a model server in your vLLM environment. For example:

```bash
vllm serve Qwen/Qwen3-8B --served-model-name Qwen3-8B \
  --host 127.0.0.1 --port 8000 --max-model-len 32768
```

Install vLLM and select its GPU/parallelism settings for your own machine, following
[the vLLM serving documentation](https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/).
The evaluation client may run in another environment or on another host; set
`model.api_base` to a reachable endpoint. This command uses completions, so server-side
native tool-call parsing is not required for this particular path.

In the Harness2RL client environment:

```bash
python -m pip install -e '.[api,token,deepresearch]'
python scripts/eval_deepresearch.py --config configs/deepresearch.vllm.example.yaml \
  --harness branch --max-tasks 1 --concurrency 1 --save-trajectories \
  --output outputs/deepresearch-vllm.json
```

The complete YAML example includes:

```yaml
model:
  name: Qwen3-8B
  api_base: http://127.0.0.1:8000/v1
  api_key: EMPTY
  tokenizer_path: Qwen/Qwen3-8B
harness:
  backend_type: vllm_api
  tool_call_format: native
```

`tokenizer_path` accepts a local model/tokenizer directory or a Hugging Face model
ID. Both CLIs load it once before starting their task workers. The checked examples
use Qwen3/ChatML formatting; other templates require compatibility validation.
`native` parses `<tool_call>{"name": ..., "arguments": ...}</tool_call>` text;
`xml` parses the retained R2E `<function=...>` format. Match the parser and task
prompt to what your model produces. The vLLM backend keeps message/text trajectories
and uses a rough text-length context estimate; leave generation headroom within
the server's context limit.

## SWE evaluation

The same two model interfaces work with the retained PaaS SWE environment:

```bash
python -m pip install -e '.[api,swe,token]'
# Supply the PaaS SDK, sandbox credentials, task JSONL and images described in docs/swe.md.
python -m scripts.eval_swe --config configs/swe.example.yaml \
  --harness branch --num-tasks 1 --concurrency 1
python -m scripts.eval_swe --config configs/swe.vllm.example.yaml \
  --harness branch --num-tasks 1 --concurrency 1
```

Edit the model and sandbox configuration first. SWE's preflight checks the selected
model endpoint (`chat/completions` or `completions`) before task execution. The
[task guide](swe.md) describes provisioning and grading; replacing the model mode
does not provide a sandbox. `--harness single|branch|parallel` selects the Harness;
single/branch are the validated reference paths.

## Results, concurrency and resuming evaluation

| Entry point | Results | Resume |
|---|---|---|
| DeepResearch | Aggregate JSON with average reward, success rate, per-task score/steps/duration/metrics; `--save-trajectories` adds per-task main/sub messages | Add `--resume` with the same `--output`; reads the adjacent partial JSONL |
| SWE | `results_summary.json` and per-task outputs under the output directory | Add `--resume` with the same `--output-dir`; skips recorded tasks |

`--concurrency` controls simultaneous tasks, not the number of agents in one task.
Keep the model, dataset, Harness and scoring configuration unchanged when resuming.
Use a new output path when comparing configurations. A scored failure can be zero;
service/sandbox failures can also produce zero, so inspect errors with the scores.
These are task-level evaluation resumes, separate from RL checkpoint resume.

No GPU/model service is required for the scripted local demo:

```bash
python -m examples.harness.mock_branch.demo
```

Local tests cover request routing, single/branch tool execution, scoring, and
cleanup with deterministic services. Live model quality, GPU serving and private
SWE sandbox deployment must be checked in the target environment. Tests run manually;
there is no automatic GitHub Actions workflow.
