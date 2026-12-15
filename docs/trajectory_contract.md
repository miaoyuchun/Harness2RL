# Trajectory and training contract

This document separates the core trajectory format from the reference training
objective. See [RL framework integration](integrate_rl_framework.md) for how to
map it into another framework. Slime field names below are example mappings.

## Identity and boundaries

A prompt can produce several episodes. An episode contains one or more Agents;
context segmentation can produce several samples for one Agent.

| Field | Meaning |
|---|---|
| `input_ids` | Full prompt, generated and observation token stream |
| `assistant_mask` | Binary: model-generated positions 1, prompt/observation 0 |
| `logprobs` | Original sampling logprobs, zero placeholders at non-generated positions |
| `sample_index` | Independent sequence/segment boundary within this episode; -1 is padding |
| `loss_weight` | Nonnegative per-token role weight, distinct from binary trainability |
| `agent_metadata_by_sample_index` | Agent name and role for each segment |

Prompt and episode IDs are assigned outside the trajectory by the RL framework.
The Slime example maps prompt identity to `group_index` and episode identity to
`index` / `rollout_id`. Another framework may use different fields; every sequence
must retain the distinction between prompt, episode and segment.

All token arrays have identical length. A framework converter must validate these
invariants; the Slime example rejects missing fields, misalignment, nonfinite
logprobs/reward, invalid masks and negative weights. It
requires an episode index rather than substituting a prompt group as episode ID.
Binary assistant masks are checked before integer conversion, so fractional or
nonfinite values fail rather than silently changing which tokens are trainable.

The tensor generation hook must provide aligned finite logprobs and the unchanged
context prefix. Missing logprobs are not replaced with zeros. Its attention mask
filters generated IDs and logprobs together. Oversized input contexts raise before
generation; no hidden left cropping is performed. Agent-state arrays must align
at export, without padding repairs.

Generated IDs are preserved exactly. Decode for tool parsing only; observations
are formatted/encoded and appended with mask 0. Observations still consume context
and compute. The current formatter is Qwen3-style; the mock codec test cannot
establish compatibility with a real model template. Two additional local Qwen3
checks verify initial prompt alignment; full multi-turn inference conformance remains
to be validated (see [validation](../VALIDATION.md)).

## Reference sample conversion (Slime)

Group positions by sample_index in encounter order. The leading zero-mask span
is prompt; subsequent positions are response, including interleaved observations.
`Sample.append_response_tokens` records generated spans with original logprobs and
observation spans as non-trainable. Multiply response masks by loss_weight.
Each sibling Sample receives the same scalar `env_reward`, which the runner reads
from `env.get_reward()`. Tool-step rewards alone do not set this terminal value;
a scored environment must implement that method (see [extending](extending.md)).

The converter does not consume Fleetor's per-token env_scores or correct_scores as
process rewards. Changing those fields alone does not change Slime training.

## Role weights and reference objective

Role inclusion follows the same [selection table](extending.md) in both branch
profiles. For N valid sub-agents and configured alpha, main token weight is 1 and each sub
has weight alpha/N. With no context segmentation, the episode-mean objective is:

```text
L_episode = sum(weight * trainable * token_loss)
            / max(sum(weight * trainable), 1)
```

The denominator covers all sibling Samples in the optimizer step. Consequently
alpha=1 is not a promise of equal total main/sub contribution: lengths matter.
Slime's pinned scheduler keeps an episode in one optimizer step but may distribute
its Samples across microbatches and DP ranks. Packed sequence boundaries preserve
attention isolation. `global_batch_size` counts episodes, not Agent Samples.

The patch preserves float weights through tensorization/device transfer. The
Megatron token-count interface receives an integer count of positive-weight tokens
(with the original minimum-one convention for empty masks). Fractional weights
with `--calculate-per-token-loss` are rejected before DP distribution; this release
does not implement a weighted denominator throughout that mode.

## Reference rewards and failure policy (Slime)

PPO receives scalar episode rewards on each independent sequence and computes its
usual sequence-wise advantages/returns. This is not tree-wise GAE or counterfactual
sub-agent credit assignment. GRPO deduplicates episodes within each prompt when
computing its baseline. Pass rate also counts episodes once.

An episode that raises in execution becomes one removed, zero-loss placeholder.
Task/Harness configuration errors still propagate, after closing any created env.
GRPO mean/std exclude any episode with a removed sample, and its advantage is zero.
A valid wrong answer with reward 0 remains in GRPO statistics. Empty and all-removed
groups receive finite zero advantages.

Placeholders remain in framework batch-size accounting; no replacement sampling or
optimizer-denominator change is implemented. The episode-deduplicated pass-rate
counts attempted episodes, including failed placeholders with reward 0. It is not
accuracy conditional on healthy infrastructure. Environment-internal errors that
are converted to reward 0 without raising are still treated as valid task outcomes;
monitor those service errors separately or explicitly export a failure.

Segments without trainable tokens are filtered. Completed conversion sets Sample
status COMPLETED; it is not a statement that the task succeeded. Fine-grained
budget-truncation/continuation bootstrapping is not exported by this first adapter;
partial rollout is explicitly rejected. External service failures must be monitored
separately from task accuracy (a judge failure may yield zero reward).

## Sampling supported by the Slime example

Text-only, dense Qwen3-style token requests with top_p=1. The adapter validates the
effective value after merging per-call/evaluation overrides, before allocating an
environment or loading a tokenizer. The bridge requires
output_token_logprobs from SGLang. It preserves token IDs/logprobs and clamps the
per-request budget to the minimum of Harness allowance, per-turn limit and context
headroom minus 16 tokens. Top-p replay metadata, multimodal inputs, routing replay,
and partially resumed episodes are outside the certified adapter scope.
