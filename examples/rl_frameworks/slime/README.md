# Example: connect Slime to Harness2RL

This directory demonstrates the [generic RL integration contract](../../../docs/integrate_rl_framework.md).
It is source code in the single Harness2RL project, not a separate distribution.
The module name `slime_example` identifies example code, not a package to install.

Base repository: https://github.com/THUDM/slime

Exact revision: `a2158f1d90c4530ecb53c38c2e5710aa62ad6f07` (also stored in SLIME_COMMIT).
The adapter targets this revision's Megatron/SGLang path. Support for other revisions
or training backends must be tested, not inferred from package names.

## Prepare a separate checkout

Do not apply the release patch to an active experiment checkout.

```bash
export HARNESS_ROOT=/path/to/harness2rl-release
export SLIME_ROOT=/path/to/new/slime-checkout
git clone https://github.com/THUDM/slime.git "$SLIME_ROOT"
git -C "$SLIME_ROOT" checkout "$(cat "$HARNESS_ROOT/examples/rl_frameworks/slime/SLIME_COMMIT")"
git -C "$SLIME_ROOT" apply --check "$HARNESS_ROOT/examples/rl_frameworks/slime/patches/0001-multi-agent-contract.patch"
git -C "$SLIME_ROOT" apply "$HARNESS_ROOT/examples/rl_frameworks/slime/patches/0001-multi-agent-contract.patch"
```

Provision Slime's documented training environment for the pinned revision, including
compatible Megatron, SGLang, CUDA and checkpoint conversion. In that environment:

```bash
python -m pip install -e "$HARNESS_ROOT[token,deepresearch]"
export PYTHONPATH="$HARNESS_ROOT/examples/rl_frameworks/slime:$SLIME_ROOT${PYTHONPATH:+:$PYTHONPATH}"
```

Install `harness2rl` once in each worker environment. The wheel contains the core;
this example is loaded from the source checkout via `PYTHONPATH`, not by a second
pip installation. Its module name is `slime_example`; the core import is `fleetor`.

Make the same source checkout and pinned Slime revision available on every rollout
worker. The example path must exist at the configured location there. Send
`PYTHONPATH` and required `FLEETOR_*` task settings through the actual Ray
`runtime_env.env_vars`; a driver-only shell export is insufficient for an already
running remote cluster. Follow Slime's normal dependency/runtime provisioning.
Check `import fleetor, slime_example` in the worker environment before training.
The [Ray submission example](#submit-to-an-existing-ray-cluster) below transmits
these values through the actual job runtime environment.

## Map the generic contract to Slime

| Generic integration requirement | Slime example implementation | Framework change needed? |
|---|---|---|
| Call one episode from rollout | `slime_example.generate.generate`, wired through `--custom-generate-function-path` | Existing custom-generate hook is reused |
| Token-in/token-out generation | `sglang_bridge.SGLangGenerateHook` | Existing SGLang generation API is reused |
| Independent sequences with identity | `trajectory_to_sample.trajectory_to_samples` sets `group_index`, `rollout_id` and role metadata | Pinned base already accepts multiple Samples and episode IDs |
| Weighted loss and episode batching | Float masks plus existing per-episode scheduler/denominators | Dtype and boundary fixes in the patch below |
| Episode-level GRPO statistics | `reward_grouping.post_process_rewards` | Existing reward-processing hook is reused |
| Task success counted once per episode | Episode-deduplicated pass-rate rewards | Metric patch below |
| Update/checkpoint/weight sync | Slime's existing training lifecycle | No replacement implementation |

The pinned base already has episode scheduling/normalization support. This is not
a claim that any arbitrary Slime revision has the same capabilities. A different
RL framework should inspect and adapt its own corresponding boundaries, rather
than copy these file names or apply this Slime patch.

## Minimal changes inside the example RL framework

| Location | Patch purpose |
|---|---|
| slime/ray/rollout.py | float loss masks, pre-distribution validation, episode-deduplicated pass rate |
| slime/backends/megatron_utils/actor.py | retain float loss weights on device |
| slime/backends/megatron_utils/loss.py | integer token-count contract, empty CP-tail reward guard |
| slime/backends/megatron_utils/data.py | consume episode-level pass-rate rewards |
| slime/utils/multi_agent_contract.py | testable weight/count/reward invariants |

There are no changes to model architecture, optimizer, checkpoint format, weight
synchronization or DP packing algorithm. Fractional per-token normalization is
explicitly unsupported rather than silently rounded. The known internal allocator,
proxy, cluster and experiment-specific modifications were not carried over.

## Run CPU contracts against the patched checkout

```bash
cd "$HARNESS_ROOT"
SLIME_ROOT="$SLIME_ROOT" PYTHONPATH="$HARNESS_ROOT/src:$HARNESS_ROOT/examples/rl_frameworks/slime:$HARNESS_ROOT" \
  python -m pytest tests/test_slime_contract.py tests/test_slime_lifecycle.py -q
```

These tests use actual Slime Sample and DP scheduling code. Lifecycle tests call
the complete generate entrypoint with a test tokenizer and scripted HTTP responses;
the SGLang bridge, environment, Harness and Sample conversion execute normally. The loss reducer test
executes the actual reducer with a CP=1 stub; it does not validate GPU collectives.

## Inspect one real rollout

Start an SGLang router/engine using Slime in your own test allocation. Then:

```bash
export FLEETOR_TASK_MODULE=slime_example.tasks.toy
python "$HARNESS_ROOT/examples/rl_frameworks/slime/rollout_smoke.py" \
  --model /path/to/Qwen3-model --router-ip 127.0.0.1 --router-port 30000
```

This script connects only to the address supplied. Check Agent roles, trainable
weights, reward, and whether a failed placeholder was returned. Real model outputs
are not deterministic and may not solve the toy task.

## Training example

`examples/rl_frameworks/slime/train.sh` is an opt-in two-rollout training template. Set
SLIME_ROOT, HF_CHECKPOINT, MODEL_ARGS_FILE and ACTOR_CHECKPOINT explicitly. For
example MODEL_ARGS_FILE can be `$SLIME_ROOT/scripts/models/qwen3-0.6B.sh` only when
both model/checkpoint paths actually match Qwen3-0.6B.

```bash
export MODEL_ARGS_FILE="$SLIME_ROOT/scripts/models/qwen3-0.6B.sh"
export HF_CHECKPOINT=/path/to/Qwen3-0.6B
export ACTOR_CHECKPOINT=/path/to/converted-Qwen3-0.6B
bash "$HARNESS_ROOT/examples/rl_frameworks/slime/train.sh" \
  --actor-num-nodes 1 --actor-num-gpus-per-node 1 \
  --rollout-num-gpus 1 --rollout-num-gpus-per-engine 1
```

This selects GRPO and two separate GPU allocations (Actor and sampling). Memory
requirements depend on the chosen model/runtime; this release has not run the GPU
example. The script does not create a cluster or kill existing processes.

For PPO, set ALGORITHM=ppo and CRITIC_CHECKPOINT to a compatible critic initialization;
Slime also allocates its critic resources. Follow the pinned Slime checkpoint
initialization rules rather than assuming an arbitrary LM checkpoint is a trained
value model. The template is a fresh-start example, not a production resume script.

The training script adds this example to the driver PYTHONPATH; remote-worker
runtime propagation still follows the setup above. Sampling flags are wired to `slime_example.generate.generate`. GRPO additionally
uses `slime_example.reward_grouping.post_process_rewards`; PPO uses its normal value
and advantage path. `2 prompts × 2 episodes = 4 episodes` per optimizer step; Agent
sample counts may be larger. Do not enable partial rollout or fractional
`--calculate-per-token-loss` with this adapter.

## Submit to an existing Ray cluster

Use shared absolute paths for this checkout, SLIME_ROOT, model/checkpoint files,
task files and MODEL_ARGS_FILE. Install the same core and Slime runtime on every
node; this example does not create a cluster, copy models or install worker software.
After exporting the variables from the training example above:

```bash
# Check the command/settings locally; no cluster connection or training occurs.
python "$HARNESS_ROOT/examples/rl_frameworks/slime/submit_ray.py" \
  --address http://ray-head:8265 --dry-run -- \
  --actor-num-nodes 1 --actor-num-gpus-per-node 1 \
  --rollout-num-gpus 1 --rollout-num-gpus-per-engine 1

# Submit the same two-rollout example to your allocated test cluster.
python "$HARNESS_ROOT/examples/rl_frameworks/slime/submit_ray.py" \
  --address http://ray-head:8265 -- \
  --actor-num-nodes 1 --actor-num-gpus-per-node 1 \
  --rollout-num-gpus 1 --rollout-num-gpus-per-engine 1
```

`submit_ray.py` supplies a private temporary JSON file to `ray job submit
--runtime-env`. It propagates the required paths, all FLEETOR_* settings, PYTHONPATH,
ALGORITHM and WANDB_MODE (disabled by default). Dry-run prints variable names and
the entrypoint, not task credential values; it does not check remote files or imports.
Extra training flags after `--` go directly to train.sh. This is still a fresh-start
example; it does not implement production checkpoint resume.

CPU checks validate the submitted command and runtime_env contents. Actual remote
worker provisioning and GPU sampling/update/weight synchronization remain unverified
in this release. Run the two-rollout example in a separate allocation and confirm
that the second rollout follows an optimizer update and serving-weight synchronization
before claiming end-to-end support.

## Failure policy

Configuration errors fail visibly and release any environment already created.
Execution errors become removed zero-loss placeholders. GRPO excludes removed
episodes from reward mean/std; a valid wrong answer with zero reward remains in
the group. Placeholders still occupy batch slots, and attempted-episode pass-rate
still counts them as failures. The example does not silently resample tasks or
change the trainer's global batch denominator. See [the full contract](../../../docs/trajectory_contract.md).

## Connect your task

Set FLEETOR_TASK_MODULE to your task factory; train.sh uses toy only when it is
unset. Supply task-specific prompts via `--prompt-data /path/to/prompts.jsonl`,
which overrides the bundled toy prompt file. The DeepResearch factory is
`slime_example.tasks.browsecomp`; see [DeepResearch](../../../docs/deepresearch.md). Search/Judge and
model APIs are separate services. Runtime URLs and credentials belong in your
local configuration, never in the distributed example files.
