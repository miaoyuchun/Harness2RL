# Release scope and preparation changes

This directory contains independent regular files, not symlinks into development
repositories or experiment snapshots. The GitHub destination is
[miaoyuchun/Harness2RL](https://github.com/miaoyuchun/Harness2RL); synchronization
retains its existing history and Apache-2.0 LICENSE. PROVENANCE.json describes the input revisions and
working-tree files; local source-integrity verification is recorded in VALIDATION.md.

## Included

Core Agent/Harness/backend/trajectory/context/memory code; portable DeepResearch
HTTP adapter and evaluation entrypoint; local tool fixture; Slime adapter and a
five-file patch against the exact recorded base; focused CPU tests run manually.
SWE coding tools, Local/Docker/PaaS/OpenClaw backend source, compatible SWE/
OpenClaw wrappers, test grading and standalone SWE evaluation are retained; see
[SWE scope and limitations](swe.md).

## Deliberately excluded

Private SDK packages and deployment configurations, actual sandbox images/task bundles,
real datasets, model/optimizer checkpoints, training/evaluation logs, credentials,
and experiment-specific algorithms remain excluded. Other legacy execution loops
and TerminalBench/DeNovoSWE task integrations are outside this SWE/coding retention.
Parallel/passthrough and optional context/memory code remain available, but the first
training example validates single/branch only. Retaining a backend's source does
not mean its external deployment has been validated or its SDK redistributed.

## Release-copy changes

- Separate minimal dependencies and optional API/task/token extras.
- Remove the private search endpoint default and optional ARES logger import.
- Add public run_episode_async with explicit caller-owned environment cleanup.
- Keep one installable distribution, harness2rl; put the Slime reference code,
  pinned revision, patch and scripts together under examples/rl_frameworks/slime. Remove private
  filesystem imports; example loading uses an explicit source path.
- Add a task-factory module selector, local toy task and evaluation-aware context limit.
- Reject unsupported partial rollout / top-p replay and malformed token trajectories.
- Require raw SGLang token-logprob output instead of treating missing data as empty generation.
- Preserve strict/generic scheduling profiles while making training-role selection
  consistent across both profiles.
- Extract float-weight, episode-metric and empty-response fixes from unrelated
  allocator, proxy, checkpoint and model-architecture changes.
- Add public examples, versioned integration instructions and CPU contracts.

## Review fixes in this release copy

- Share task parsing between prompt preparation and environment execution, including
  nested/dotted/flat fields and Parquet list columns; reject empty scored tasks.
- Honor main/sub/all selection in both profiles; reject conflicting role switches
  and avoid main fallback when a sub-only episode has no sub-agent trajectory.
- Honor the serial flag in the public asynchronous runner.
- Scope the Slime executor pool to one event loop and exercise repeated loop creation.
- Validate effective top_p after overrides and binary masks before integer casting.
- Accept both documented search response shapes and reject malformed payloads.
- Require a completed valid search independently of the submitted answer when
  must_search is enabled.
- Use the text tokenizer loader directly and use the core project's token extra
  when running the Slime example.
- Export main-role identity for every single-agent segment, matching branch metadata.
- Add real-Slime-Sample entrypoint tests with scripted inference responses, including
  concurrent episodes, failure cleanup, token/logprob alignment and role weights.
  DeepResearch single/branch factories are exercised through the complete adapter
  with scripted model responses and an in-memory HTTP search transport.

## Generic framework organization

The primary documentation describes what any RL framework must adapt: generation,
episode execution, native training samples, weighted loss and batching, reward
statistics, and policy synchronization. Slime demonstrates those boundaries and
reuses its existing hooks. It is not a core dependency or a second product.
The internal Python namespace remains fleetor; the project/distribution is harness2rl.
The wheel contains the core, while the source distribution includes examples and
patches. No adapter behavior or RL algorithm was changed by the reorganization.

## Integration-contract review fixes

- Validate generated IDs, context prefix, masks and finite aligned logprobs before
  recording; filter IDs/logprobs together and reject inconsistent export state.
- Reject inputs at/beyond the context limit instead of implicitly cropping a prefix.
- Document get_reward as the required final reward source for scored environments.
- Preserve an explicitly selected task module in the Slime training example.
- Close an acquired environment on Harness/orchestrator configuration errors while
  preserving visible configuration failures.
- Exclude removed episodes from GRPO mean/std; retain valid zero-reward answers.
  Keep framework batch slots and attempted-episode pass-rate semantics explicit.
- Add source-only Ray submission with actual runtime_env propagation and a dry-run.
- Add regression cases to the release CPU tests, collected by local pytest.

## Remaining publication decisions / validation

Third-party provenance review before public distribution; full multi-turn Qwen token conformance
(two initial-context alignment checks passed);
real SGLang sampling; GPU PPO/GRPO update and weight-sync verification; distributed
CP/DP collective regression. CPU success does not establish
these claims. No production experiment was restarted for release validation.

## Example organization

Examples are grouped under `examples/harness/`, `examples/tasks/`, and
`examples/rl_frameworks/`. Slime is a framework-side integration example;
DeepResearch and SWE are task examples. Import paths, launch-script root discovery,
Local validation commands and documentation follow this layout. Core execution and RL algorithms
are unchanged.

## Standalone evaluation and manual checks

The automatic GitHub Actions workflow was removed at the maintainer's request.
Tests and their manual commands remain. Standalone Chat API and vLLM evaluation
are now documented as primary capabilities, with separate complete example YAMLs
for DeepResearch and SWE. DeepResearch loads and forwards its tokenizer for vLLM;
both branch evaluation builders honor the selected vLLM tool-call format. SWE
preflight probes the selected completions/chat endpoint. No original training
code, core Harness implementation or Slime adapter was changed in this update.
