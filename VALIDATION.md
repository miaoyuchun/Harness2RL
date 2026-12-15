# Local release validation

Date: 2026-12-15, after the integration-contract fixes, SWE/coding retention, example reorganization and standalone evaluation updates.
This records local checks, not a hosted CI or GPU training result. The changes are described in
[release scope](docs/release_scope.md).

## Results

| Check | Result | Scope |
|---|---|---|
| Complete CPU suite | **162 passed, 2 skipped** | Exact patched temporary Slime source; tokenizer-dependent cases skipped because no model directory was supplied in this round |
| Earlier standalone default test entry | **107 passed, 4 skipped** | No SLIME_ROOT or extra PYTHONPATH; skips are the two external-Slime modules and two tokenizer cases |
| Installed SWE package checks | **18 passed + tool smoke passed** | Fresh wheel target; module-origin assertion; real packaged CLI resources and source-only examples |
| Prior installed-package checks | **52 passed** | Installed core wheel plus source-only Slime example; origin assertions prevent borrowing the release src tree |
| Direct test-file invocation | **22 + 30 passed** | Both modified test files also run via python tests/file.py |
| Ray submission example | CPU contract passed | Actual command/runtime_env construction, custom task propagation, dry-run with no cluster contact; local Ray CLI flags checked |
| Deterministic branch example | Passed | Reward 1, one main and two sub trajectories; runs from the installed core with training/API SDKs blocked |
| Data preparation CLI | Previously passed | Source example with installed core produces prompt records from the bundled example task |
| Single-project wheel/sdist | Built and inspected | One harness2rl distribution; core in wheel, example code and patch in source distribution; one pyproject.toml |
| Slime patch application | Previously passed; patch unchanged | Five-file patch reversed in a temporary copy, checked/applied to its clean state, and compared byte-for-byte with the patched reference |
| Normal-path trajectory regression | Passed | Generic and strict role-selection cases continue to preserve generated IDs, logprobs, weights and task rewards |
| Syntax and publication hygiene | Passed | Python parsing, shell syntax, local Markdown targets, no symlinks or known internal paths/endpoints/credential literals |
| Modification scope | Release directory only | No original code, experiment, checkpoint, cluster or W&B mutation; prior source-integrity audit covered 209 Fleetor and 656 Slime files |

The original 108-case run included two supplied local Qwen3 tokenizer checks.
Those tokenizer checks were not rerun in this round. The previous round added 25 behavioral
cases for the integration review. SWE retention adds 18 cases; 149 tests now pass
without an external tokenizer, with the public SWE extras installed.
The unchanged Slime patch retains its previous application validation. Core token
validation now intentionally rejects invalid records and overlong input contexts.

## Standalone API / vLLM evaluation update

The complete suite passed **162 tests with 2 tokenizer-dependent cases skipped**.
The 13 new evaluation cases use deterministic loopback HTTP services, the real
OpenAI/LiteLLM client request paths, and a fixture tokenizer. They cover:

- Chat API and vLLM completions through the DeepResearch CLI, each with single and
  branch Harnesses and both sequential/thread-pool task dispatch.
- Search → return/finish → exact-match reward, main/sub message export, and resume
  without additional model requests.
- Missing-tokenizer errors before environment acquisition; native tool parsing in
  SWE single/branch/parallel builders; SWE preflight using the completions endpoint.

Manual commands from the repository root:

```bash
python -m pip install -e '.[dev,api,token,deepresearch,swe]'
python -m pytest tests/test_evaluation.py -q -p no:cacheprovider
# Set SLIME_ROOT to the separately prepared pinned/patched checkout for the full suite.
python -m pytest -q -p no:cacheprovider
```

The run used the same temporary Python 3.10 environment described below. It had
one existing requests dependency warning and four LiteLLM/Pydantic fixture response
serialization warnings; there were no test failures. It did not use a real GPU
model, a downloaded Qwen tokenizer or private SWE services. The automatic GitHub
Actions workflow was deleted; all tests remain available for manual use.
Core `src/fleetor/` and the Slime example/patch were unchanged in this update.

## Example directory reorganization

Examples now live under `examples/harness/`, `examples/tasks/`, and
`examples/rl_frameworks/`. The complete CPU suite passed again: **149 passed,
2 skipped**. It includes the relocated Slime launch script and Ray runtime-env
path checks. Both new module commands also ran successfully:

```bash
python -m examples.harness.mock_branch.demo
python -m examples.tasks.swe.tools_smoke
```

All old example-path references were removed; Markdown targets, Python syntax,
Shell syntax, and the relocated DeepResearch task-data path were checked.
Core source and the Slime framework patch remain byte-for-byte unchanged.
The example paths used by the local tests were updated as part of that move.
The previously included GitHub Actions workflow has since been removed; tests are run manually.

## Regression coverage

- Missing/nonfinite/misaligned sampling logprobs, altered context prefixes, invalid
  token IDs/masks and internal export-state misalignment fail explicitly.
- Masks select generated IDs/logprobs together; overlong inputs are rejected without
  silently cropping the request context.
- Harness/orchestrator setup failures close acquired environments while preserving
  visible configuration errors; execution errors return removed samples.
- Removed episodes leave valid GRPO mean/std unchanged, including std normalization,
  all-removed groups and a single valid episode. Real zero-reward answers remain.
- Task selection survives train.sh, and the Ray example carries actual runtime
  settings through a private temporary file. Dry-run neither contacts a cluster
  nor prints task credential values.

- Shared JSONL/Parquet parsing: nested, dotted-column, flat and message-list
  questions, including Parquet array values; invalid/empty scored tasks fail.
- Strict and generic branch role selection, contradictory flags, and sub-only
  episodes with no sub-agent trajectory. Single-agent segments carry main identity.
- Serial versus parallel asynchronous dispatch of both model and tool calls.
- Repeated asyncio.run calls, concurrent episodes and loop-owned executor reuse.
- Effective top_p overrides, pre-cast binary mask validation and malformed input.
- Bare-list and wrapped search results; answer-independent must_search checks,
  including invalid queries and failed searches.
- Full adapter execution with real Slime Samples, real SGLang bridge and real
  Harness/environment/conversion logic. Tokenizer loading and model HTTP responses
  are scripted; DeepResearch search uses httpx.MockTransport.
- Raw token/logprob conservation, role weights, episode identity, GRPO grouping,
  failed-sample cleanup, actual DP scheduling and CP=1 loss/gradient arithmetic.
- Isolated Slime test invocation and installed-wheel invocation, so another
  checkout's examples package cannot mask an import error.

## Reproduce

Use a dedicated environment and the installation instructions in README.md.
Prepare the exact separate Slime checkout using examples/rl_frameworks/slime/README.md.
From this release directory:

```bash
python -m pip install -e '.[dev,deepresearch,token,swe]'

# Complete run: the tokenizer directory is supplied explicitly and read locally.
SLIME_ROOT=/path/to/pinned-patched-slime \
LITELLM_LOCAL_MODEL_COST_MAP=True \
python -m pytest -c pyproject.toml tests \
  --model=/path/to/local/Qwen3-tokenizer -q -p no:cacheprovider

# Without external Slime/tokenizer, the standalone subset remains runnable.
python -m pytest -q -p no:cacheprovider

python -m examples.harness.mock_branch.demo
python -m build
bash -n examples/rl_frameworks/slime/train.sh

# With required model/path environment variables set as in the example guide:
python examples/rl_frameworks/slime/submit_ray.py --address http://ray-head:8265 --dry-run
```

Local runtime: Python 3.10.16, torch 2.7.1, transformers 4.55.4, httpx 0.28.1,
pandas 2.3.2, pyarrow 21.0.0 and pytest 9.2.0. Validation used a temporary virtual
environment with existing system packages available. Installation checks used
`--no-deps` into fresh temporary targets and asserted core and example module origins. They do not
certify a clean CUDA deployment or every allowed dependency-version combination.
These results do not certify a Python 3.12 environment. The integration-contract
cases and tests/test_swe_reference.py are collected by local pytest. The GitHub
Actions workflow has been removed; this release does not require hosted CI.

## SWE/coding retention checks

- **18 SWE checks passed**: real executable tool CLIs create/edit/insert/undo/view,
  search, Bash and finish; shell quoting and editor aliases; SDK-free core/provider
  imports; missing-SDK errors before remote side effects; PaaS upload/config/cleanup
  using an in-memory SDK; complete single/branch Harness episodes using scripted
  generation; Docker/OpenClaw lifecycle contracts; final evaluation reward before
  cleanup; real SWE-bench and R2E success/regression/missing-test scoring fixtures.
- Wheel/sdist inspected: executable tool sources, optional gateway adapter and graders
  are in the wheel; guides, configuration, tests and examples are in the source
  distribution. Installed-wheel tests confirm the source tree does not mask missing
  package resources.
- Reference public packages used: swebench 4.1.0, docker 7.1.0, chardet 7.4.3.
  These were installed only into the temporary release-validation environment.
  Public SWE optional dependencies are required to reproduce all SWE checks;
  without them the relevant tool/official-grader tests skip.
- All 21 newly copied source files retain their original source hashes. AST inventory
  confirms original classes/functions/methods remain, including the OpenClaw gateway
  class moved into a lazily imported module. This is a source-retention check, not
  proof of unchanged behavior under every external SDK version.
- Real Docker/PaaS/OpenClaw containers, private SDKs, task data/images, external LLMs
  and SWE RL updates were not exercised. The original unimplemented OpenClawAdapter
  now fails explicitly; the implemented sandbox and queue-backed wrapper are retained.
- SWE checks and the tool example run locally on demand. They do not alter the
  original Fleetor/Slime repositories or CI.

## Remaining validation and unsupported behavior

- No actual Ray job was submitted. No real SGLang model generation, GPU PPO/GRPO optimizer step, policy weight
  synchronization, or subsequent sampling with updated weights was launched.
- CPU loss tests use real reducer code with CP=1 rank queries stubbed. Distributed
  CP/DP collectives and GPU numerical behavior remain unverified.
- Qwen3 tests verify initial prompt rendering only. Full multi-turn template
  conformance, reasoning modes and inference-engine logprob correctness remain open.
- ParallelHarness, PassthroughHarness and compression/memory combinations remain
  uncertified training configurations. Generic branch concurrency is tested.
- Whole-episode shared terminal rewards are the adapter's current contract.
  Fine-grained truncation/bootstrap semantics and partial-rollout continuation are
  not implemented by this release; successful conversion still marks COMPLETED.
- The destination repository's existing Apache-2.0 LICENSE is retained. Third-party
  provenance review remains relevant before a public release. Private GitHub
  synchronization is separate from the runtime-validation results recorded here.

All source edits are confined to this independent release directory. Original
repositories, experiment processes, checkpoints and W&B runs were not modified.
Temporary environments, detailed test logs, package builds and integrity snapshots
are outside the release tree.
