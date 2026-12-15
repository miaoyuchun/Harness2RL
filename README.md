# Harness2RL

**A Plug-and-Play Multi-Agent Harness Framework for RL**

[简体中文](README_zh.md) · [Evaluation](docs/evaluation.md) · [Architecture](docs/architecture.md) · [RL integration](docs/integrate_rl_framework.md) · [Slime example](examples/rl_frameworks/slime/README.md)

Harness2RL lets you design and evaluate a multi-agent workflow, then reuse its
execution logic in RL training. Define how agents split tasks, interact with tools,
and return results; connect that Harness to your training framework through
sampling and trajectory adapters.

The framework brings together three capabilities:

- **Custom multi-agent collaboration.** A Harness controls agent creation,
  scheduling, result routing and termination. Each agent maintains its own context
  and trajectory.
- **Standalone Harness evaluation.** Run single-agent or multi-agent workflows
  with a vLLM server or a model API, including tools, task rewards and saved
  trajectories, before connecting any RL framework.
- **Training trajectories from actual execution.** The token backend preserves
  original generated token IDs, sampling logprobs, trainability masks, role weights
  and independent sequence boundaries.

The installable project is `harness2rl`; the implementation keeps the Python
namespace `fleetor`. Slime is a worked integration example under `examples/rl_frameworks/slime/`.
The core uses framework-independent interfaces; other trainers can implement the
[documented contract](docs/integrate_rl_framework.md).

## How it fits together

```mermaid
flowchart LR
    subgraph H2RL["Harness2RL"]
        H["Custom Harness and Agents<br/>spawn · schedule · return · finish"]
        O["UnifiedOrchestrator<br/>model and tool execution loop"]
        T["Token trajectories<br/>independent agent / segment boundaries"]
        H <--> O
        H --> T
    end
    E["Task environment and tools"]
    A["Framework-side adapter<br/>sampling bridge · native samples"]
    R["RL framework<br/>PPO / GRPO · checkpoint · weight sync"]
    O <--> E
    O <-->|"model input / generated output"| A
    T --> A
    A <--> R
```

Evaluation can use a model API or a vLLM completions server. Training injects a generation hook connected to
the framework's inference engine. The Harness keeps the collaboration logic;
the RL framework owns model serving, batching, optimization, checkpoints and policy
synchronization. See the [architecture guide](docs/architecture.md) for concrete APIs.

## Agent collaboration and token trajectories

In a branch workflow, main creates sub-agents with `branch`, each sub-agent works
in its own context, and `return` becomes an observation for main. The environment
controls shared files, tools and resource isolation. Independent agent contexts do
not imply independent sandboxes.

| Harness | Execution pattern |
|---|---|
| `SingleAgentHarness` | One agent; useful for baselines |
| `BranchHarness` | Main delegates tasks; sub-agents execute and return results |
| `ParallelHarness` | Multiple agents maintain separate contexts |
| `PassthroughHarness` | Connect an externally driven agent loop |

The generic branch profile supports concurrent active branches. Scheduling and
parallelism settings determine what actually runs concurrently; the retained
DeepResearch strict profile uses a serial queue. Single/branch are the focus of
this release's validation.

With a native token sampling hook, each agent's sequence is built as:

```text
context:       prompt IDs | generated IDs | tool / return observation IDs | generated IDs
assistant_mask:    0     |       1       |                0              |       1
```

Generated IDs are appended directly from the sampler. Text can be decoded for tool
parsing, while observations are formatted and tokenized before entering the next
context. `sample_index` preserves independent agent/segment sequences, even when
trajectories share a storage tensor. The training adapter must preserve attention
boundaries, episode identity and role weights.

This preserves token/context alignment. It does not imply numerically identical
logprobs across inference and training engines. The trainer still decides how to
compute current/old-policy logprobs and any importance-sampling correction.
See the [trajectory contract](docs/trajectory_contract.md) for all exported fields.

## Quick start

Requires **Python 3.10+**. Clone the repository using an account or SSH key with
access, then use a separate Python environment:

```bash
git clone git@github.com:miaoyuchun/Harness2RL.git
cd Harness2RL
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,deepresearch]'
python -m examples.harness.mock_branch.demo
python -m pytest -q -p no:cacheprovider
```

The deterministic demo starts one main agent and two sub-agents. They look up 7
and 35, submit 42, and export three independent trajectories with reward 1. It needs
no GPU, model download, external service or RL framework. Scripted generation tests
execution and data flow; it does not measure model quality. Tests requiring optional
SWE dependencies, an external Slime checkout or a local tokenizer skip if absent.

Core dependencies are `torch` and `pyyaml`. Install optional features as needed:

| Extra | Purpose |
|---|---|
| `api` | API-based model evaluation |
| `deepresearch` | Search/browse task clients and data loading |
| `tools` | Standalone coding-tool scripts |
| `swe` / `docker` | SWE-bench grading / Docker backend dependencies |
| `token` | Model tokenizer loading |
| `dev` | Tests and packaging |

Private sandbox SDKs are supplied separately by their deployment; they are not
required by the default install or imported by the core at startup.

## Tasks, tools and sandbox backends

| Use case | Included implementation | Start here |
|---|---|---|
| Local collaboration demo | Complete scripted main/sub episode | [Mock branch example](examples/harness/mock_branch/demo.py) |
| DeepResearch | Search/browse environment, task parsing, reward and evaluation entrypoint | [DeepResearch guide](docs/deepresearch.md) |
| SWE/coding | Bash, search, file editor, prompts, environment adapter, test grading and evaluation CLI | [SWE guide](docs/swe.md) |
| New sandbox | Local/Docker/PaaS/OpenClaw lifecycle and execution references | [Sandbox integration guide](docs/sandbox_integration.md) |

The full coding tools are retained, including `execute_bash`, `file_editor` /
`str_replace_editor`, create/replace/insert/undo operations, search and finish.
Run them on a synthetic temporary file:

```bash
python -m pip install -e '.[tools]'
python -m examples.tasks.swe.tools_smoke
```

Real task execution needs your model endpoint, task data, services or sandbox
images. PaaS/OpenClaw additionally need their platform SDKs. LocalSandbox executes
on the host; use a dedicated disposable workspace for trusted tasks. Backend source
availability and live deployment validation are listed separately in the task guides.

## Evaluate a Harness independently

Fleetor supports both **Chat API** (`chat_api`) and **vLLM completions** (`vllm_api`)
evaluation. No RL framework is required. The same Harness drives agent scheduling,
tools, final reward and trajectory recording in both modes.

| Task | API config | vLLM config | Entry point |
|---|---|---|---|
| DeepResearch | [API YAML](configs/deepresearch.example.yaml) | [vLLM YAML](configs/deepresearch.vllm.example.yaml) | `scripts/eval_deepresearch.py` |
| SWE/coding | [API YAML](configs/swe.example.yaml) | [vLLM YAML](configs/swe.vllm.example.yaml) | `scripts/eval_swe.py` |

For example, after configuring your model, search/judge services and task data:

```bash
python -m pip install -e '.[api,token,deepresearch]'
python scripts/eval_deepresearch.py --config configs/deepresearch.vllm.example.yaml \
  --harness branch --max-tasks 1 --concurrency 1 --save-trajectories \
  --output outputs/deepresearch-vllm.json
```

Choose `--harness single` for a single-agent comparison. The
[evaluation guide](docs/evaluation.md) explains model serving, API names, tokenizer
configuration, task concurrency, scores, saved trajectories and evaluation resume.

## Connect an RL framework

Reuse the framework's rollout hooks and implement the following boundaries:

| Boundary | Adapter / framework responsibility |
|---|---|
| Sampling | Accept actual context IDs; return original generated IDs and aligned sampling logprobs |
| Episode execution | Create task state, run the Harness, handle failure/timeouts and close the environment |
| Native training samples | Split independent sequences while preserving prompt/episode/agent identities |
| Loss and batching | Preserve float role weights, sequence boundaries and the selected normalization objective |
| Rewards and metrics | Group and count episodes correctly when each episode contains several agent sequences |
| Policy lifecycle | Retain the framework's update, checkpoint and serving-weight synchronization |

Start with the [generic integration guide](docs/integrate_rl_framework.md), then the
[Slime example](examples/rl_frameworks/slime/README.md). The example includes the sampling bridge,
trajectory-to-`Sample` conversion, task factories, training/submission templates,
and a five-file patch against a pinned Slime revision. Everything is in this one
project; install `harness2rl` once and load the example from the source checkout.

The token backend's historical name is `vllm_tensor`; the Slime example connects it
to SGLang. Training must inject a native token-in/token-out generation hook. Selecting
a backend name alone, or re-encoding API response text, does not establish token
alignment. `chat_api` and `vllm_api` are evaluation paths.

## Extend a Harness or environment

Implement [BaseHarness](src/fleetor/harness/common/base.py) to define active agents,
model inputs, output routing, scheduling and trajectory export. Implement
[BaseEnvAdapter](src/fleetor/env/base_adapter.py) for task reset, tools, observations,
final reward and cleanup. The async runner accepts `generate(request, agent_id)`
and an optional `env_step(tool_calls, agent_id)` hook.

See [extending Harness2RL](docs/extending.md) for the interfaces and
[adding another sandbox](docs/sandbox_integration.md) for repository setup,
command execution, file operations, test scoring and resource lifecycle.

## Validation and current scope

The latest recorded local run passed **162 CPU tests**, with **2 tokenizer-dependent
cases skipped**, using public SWE extras and the pinned patched Slime checkout.
An earlier run without Slime passed **107 tests with 4 skipped**. Installed-wheel SWE checks passed
all 18 cases. Reproduction steps and exact scope are in [VALIDATION.md](VALIDATION.md).

The current tensor formatter is Qwen3-style. The Slime reference covers whole-episode
text rollouts with `top_p=1`, shared terminal rewards and episode-level reduction;
partial rollout is unsupported. GPU sampling → update → weight sync, distributed
collectives and real sandbox deployments remain to be validated for this release.
Parallel/passthrough and context/memory combinations are retained but are not
certified training configurations. Other RL frameworks need their own adapter tests.

## Repository map

Examples are grouped by [Harness, task, and RL-framework integration](examples/README.md).

```text
src/fleetor/             Agent, Harness, runner, backends and trajectories
  env/                   Task adapters, coding-tool schemas and scripts
  sandbox/               Repository setup, lifecycle and test grading
examples/
  harness/mock_branch/   Framework-independent collaboration demo
  tasks/deepresearch/    Example DeepResearch task data
  tasks/swe/             Coding-tool execution example
  rl_frameworks/slime/   Slime adapter, pinned revision, patch and launch templates
scripts/                 Standalone DeepResearch and SWE evaluation
configs/                 Example configurations without private deployment defaults
docs/                    Architecture, contracts, task and extension guides
tests/                   Core, environment and framework-adapter CPU checks
```

## License and contributions

This repository retains its [Apache-2.0 license](LICENSE). Existing third-party
attribution and source provenance are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
and [PROVENANCE.json](PROVENANCE.json). SDKs, benchmark data, model weights and sandbox
images are obtained separately under their own terms.

See [CONTRIBUTING.md](CONTRIBUTING.md) for changes to Harness behavior, tasks,
framework adapters and trajectory validation.
