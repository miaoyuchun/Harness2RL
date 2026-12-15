# SWE/coding tools and sandbox references

For both Chat API and vLLM evaluation, see the [standalone evaluation guide](evaluation.md).

The release retains the original SWE/coding implementations so a new sandbox can
reuse their tools, task setup, execution, and grading. They belong to the single
`harness2rl` package (`fleetor` Python namespace) and do not import Slime.
See [adding a sandbox](sandbox_integration.md) for the boundary to implement.

## Retained implementation

| Capability | Source | Behavior and dependency boundary |
|---|---|---|
| Function schemas and argument translation | `src/fleetor/env/swe/r2egym_tools.py` | Canonical `search`, `file_editor`, `execute_bash`, `finish`; shell-quoted arguments; compatible editor alias |
| Full executable tools | `src/fleetor/env/swe/r2egym_tool_scripts/` | Bash execution; file view/create/replace/insert/undo, concise view and optional linting; search; finish marker |
| Tool provisioning | `src/fleetor/env/swe/r2egym_tool_scripts_loader.py` | Reads real packaged scripts for upload into a sandbox, including `str_replace_editor` alias |
| Coding prompts | `src/fleetor/env/swe/r2egym_prompts.py` | Single-agent and coordinator prompts; function-call and text variants; step-budget observations |
| Harness adapter | `src/fleetor/env/swe/paas_adapter.py` | `reset` → tool steps → terminal/cached grading → `close`; canonical and legacy toolsets |
| Local repository preparation | `src/fleetor/sandbox/local_sandbox.py` | Load task/cache, fetch base commit, checkout/reset, local execution/file APIs, tests, diff |
| Docker lifecycle | `src/fleetor/sandbox/docker_sandbox.py` | SWE-bench image/container construction, execution/file APIs, test output, diff, container cleanup |
| PaaS lifecycle and grading | `src/fleetor/sandbox/paas_sandbox.py` | Task JSONL/cache, image startup, test-script/tool upload, testbed Python setup, retries/timeouts, scoring, cleanup |
| OpenClaw lifecycle | `src/fleetor/sandbox/openclaw_sandbox.py`, `_openclaw_sdk.py` | Gateway calls, container startup, health/LLM proxy, task bundles, polling, turn recording, result parsing, cleanup |
| OpenClaw turn interface | `src/fleetor/env/swe/ares_openclaw_env.py` | Queue-backed container LLM requests/responses, task lifecycle and reward |
| Compatibility environment wrappers | `src/fleetor/env/swe/ares_swe_env.py`, `src/fleetor/env/ares_env.py` | Existing turn-style APIs and environment dispatch retained without an ARES runtime import |
| SWE-bench grading | `src/fleetor/sandbox/swebench_grading.py` | Official repository log parser and FULL-resolution rule using FAIL_TO_PASS/PASS_TO_PASS |
| R2E grading | `src/fleetor/sandbox/r2e_log_parser.py`, `PaasSandbox._calculate_reward_r2e` | Full pytest/Django log parsing and comparison against `expected_output_json` |
| Standalone evaluation | `scripts/eval_swe.py` | Single/branch/parallel selection, task concurrency, task-level resume and saved results |

The old `OpenClawAdapter` in `env/swe/openclaw_adapter.py` was already a placeholder
in the source repository. It is retained as a **legacy interface sketch**, and
`reset()` now raises explicitly instead of pretending to execute a task. The
implemented OpenClaw paths are the sandbox and queue-backed wrapper listed above.
They use a reverse LLM proxy, not the same direct tool-command loop as PaaS.

## Run the tools locally

From the release checkout, in a separate virtual environment:

```bash
python -m pip install -e '.[tools]'
python -m examples.tasks.swe.tools_smoke
```

This runs real retained CLIs on a synthetic file in a temporary directory: create,
replace, insert, undo, view, search, Python execution and finish. All temporary
files are removed. It does not start a model, contact a service, create a container,
or require an RL framework. It is a controlled tool demonstration, not an
isolation boundary for arbitrary model-generated shell commands.

`file_editor` is the canonical R2E schema name. For models using
`str_replace_editor`, use `STR_REPLACE_EDITOR_TOOL` in place of its schema;
`tool_call_to_bashcmd` maps that alias to the same implementation. The loader also
supplies an executable alias. The default four-tool list is unchanged.

The original tool scripts target `/root/.venv/bin/python` inside the container.
PaaS startup links that interpreter to the task environment and installs `chardet`.
For another image, install the scripts using that image's task interpreter; do not
silently execute them with an unrelated Python environment. The local demo invokes
them with its current Python explicitly. Set `FLEETOR_EDITOR_STATE_FILE` to scope
persistent undo history to a task; its retained container default is
`/var/tmp/editor_state.json`.

## Choose a backend

| Backend | Setup/dependencies | Existing grading support |
|---|---|---|
| Local | Standard library, `git`, task repository/dependencies | Runs a test command and exposes diff; no built-in official `calculate_reward` |
| Docker | `pip install -e '.[docker]'`, Docker daemon, task data/images/network as needed | Returns test logs/F2P/P2P data; connect the retained official grader explicitly |
| PaaS | `pip install -e '.[api,swe]'`, deployment-provided `env_sidecar_sdk`, credentials and JSONL/images | Complete SWE-bench/R2E scoring path; legacy regex mode also retained |
| OpenClaw | `pip install -e '.[api]'`, deployment-provided `pssdk`, gateway endpoint, task bundles and compatible image | Parses the container's `results.json` bundle; depends on the image's evaluator |

Public extras install tools/benchmark/client packages; neither internal SDK is
bundled or assumed to be available from a public package index. The original source
lock used `swebench==4.1.0` and `docker==7.1.0`; these are the reference versions
for this validation. Backend modules/classes import without those packages; actual
backend startup or grading requires the relevant dependency.

**LocalSandbox runs on the host and is not container isolation.** Its reset path
can clean its task checkout. Use a dedicated disposable testbed, never your working
source repository. Local/Docker/PaaS expose similar primitives, but are not claimed
to be interchangeable complete scored environments: their return data and grading
ownership differ. No new universal sandbox class was introduced.

## PaaS SWE evaluation

The sanitized config is [`configs/swe.example.yaml`](../configs/swe.example.yaml).
Install the PaaS SDK supplied by your deployment separately, then configure:

```bash
export SANDBOX_PAAS_APPLICATION_TOKEN='your-token'
export SANDBOX_PAAS_CLUSTER_ID='your-cluster'
export SWEBENCH_DATA_PATH='/path/to/tasks.jsonl'
export OPENAI_BASE_URL='http://your-model-host:8000/v1'
export OPENAI_API_KEY='your-key'
python -m scripts.eval_swe --config configs/swe.example.yaml --harness branch --num-tasks 1
```

Set the model name in the YAML for your API. `SANDBOX_PAAS_JOB_ID` is optional.
Task rows must contain `instance_id`, `problem_statement`, `docker_image`, and
benchmark-specific fields: SWE-bench needs `repo`, `version`, `base_commit`,
`FAIL_TO_PASS`, `PASS_TO_PASS`, plus the appropriate test patch/run script metadata;
R2E images need `expected_output_json` and their baked test harness (`repo_name`
selects the parser). This JSONL extends standard SWE-bench data with deployment
image/test-script fields; downloading raw benchmark rows alone does not provision
a runnable sandbox. Task data and images are not included in this release.

`--harness single|branch|parallel`, `--concurrency`, `--tasks`, and `--resume` are
retained. Resume skips tasks already recorded in `results_summary.json`; it is not
RL checkpoint resume. Branch tool injection belongs to `BranchHarness`; the PaaS
adapter supplies base tools and sub-agent schemas. Use `env.get_reward()` after
execution, before `env.close()`, as the final score. This also grades an episode
that reaches its turn limit without an explicit `finish` call.

Optional container configuration, with no built-in private endpoint:

- `FLEETOR_SANDBOX_HTTP_PROXY`, `FLEETOR_SANDBOX_HTTPS_PROXY`,
  `FLEETOR_SANDBOX_NO_PROXY`: injected into the PaaS container only when set.
- `FLEETOR_SANDBOX_PIP_INDEX_URL`: optional index for task-environment dependency
  installation. Otherwise pip uses the image's normal configuration.
- `SWEBENCH_DATA_PATH`: fallback for an empty PaaS `data_path`.

OpenClaw callers supply `cluster_endpoint`, `application_token`, `task_b64_dir`,
image-specific `git_repo_branch`, and proxies explicitly in
`OpenClawSandbox`/`FleetorOpenClawEnvConfig`. The gateway/container must be able to
reach the caller's health and LLM proxy ports. No private endpoint, task directory,
branch or credential is baked into release defaults.

## Scoring and validation boundaries

SWE-bench grading uses the official parser and FULL-resolution criterion, respecting
the repository's evaluation type. PaaS additionally rejects timed-out or nonzero
SWE-bench test executions. R2E compares the complete parsed result map against the
expected map. Reward paths request **untruncated** test logs; agent-facing tool
output may still be truncated. Finish markers only terminate interaction; they do
not establish that tests passed.

Existing `swesmith`/`swerebench` scoring branches were already unimplemented and
return zero with a warning; they are not supported benchmark evaluators. Legacy
regex scoring is retained for compatibility and is not equivalent to official
SWE-bench grading. PaaS grading/adapter error handling still logs some failures
and returns zero, so inspect grading errors rather than interpreting every zero
as a valid unsuccessful solution. Tool provisioning retains its original
best-effort logging behavior; check the installed-tool log in a real deployment.

CPU checks cover real tool execution, SDK-free imports, SDK call/provisioning
contracts using in-memory substitutes, adapter reward/cleanup, and grading fixtures.
They do not establish actual Docker/PaaS/OpenClaw deployment availability or
end-to-end SWE RL training. The Slime reference continues to ship toy/DeepResearch
task factories; a SWE factory must follow the generic contract with its own
sandbox credentials/lifecycle. See [validation](../VALIDATION.md).

Release-only changes preserve the implementations while making SDK imports lazy,
externalizing deployment defaults, adding an editor alias/history override, and
using final environment reward in the evaluation CLI. Original source hashes are
recorded in `PROVENANCE.json`. See [third-party notices](../THIRD_PARTY_NOTICES.md)
for retained R2E-derived code and the existing pending publication review.
