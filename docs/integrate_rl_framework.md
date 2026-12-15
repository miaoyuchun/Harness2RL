# Connect an RL framework to Harness2RL

Harness2RL exports multi-agent execution and token trajectories. The integrating
RL framework supplies sampling and training. Slime is one worked example of this
contract, not the interface that every framework must copy.

There is no required base adapter class or additional integration distribution.
Use the framework's existing rollout/plugin hooks. The concrete core APIs below
already exist; framework-side sample types and policy lifecycle calls remain the
integrator's responsibility.

## 1. Identify responsibilities before changing code

| Boundary | Harness2RL supplies | The RL framework supplies/adapts |
|---|---|---|
| Task execution | Agent contexts, Harness scheduling, tools, episode trajectory | Task selection, prompt/episode IDs, concurrency and resource limits |
| Model calls | Each Agent's current token input and remaining budget | Inference service, tokenizer compatibility, sampling options, original token/logprob output |
| Data handoff | Segment boundaries, role metadata, masks, role weights, task reward | Conversion to its native sample/batch type, validation and failure policy |
| Learning | Data needed for the chosen objective | PPO/GRPO, values/advantages, loss reduction, distributed batch scheduling |
| Policy lifecycle | Calls the injected generation hook | Weight ownership, update-to-serving synchronization, checkpoint/resume |

The core does not depend on a particular trainer, optimizer, inference server,
cluster manager or checkpoint format. The current token formatter is Qwen3-style;
framework independence does not imply arbitrary model-template compatibility.

## 2. Inject a generation hook

For the current tensor backend, supply this callable to `UnifiedOrchestrator`:

```python
async def generate(request: dict, agent_id: str | None = None) -> dict:
    # Call the framework's inference engine here.
    ...
```

| Value | Contract |
|---|---|
| request["input_ids"] | Integer tensor [1, L] with the Agent's actual context |
| request["attention_mask"] | Mask aligned with that context |
| request["max_new_tokens"] | Harness allowance; additionally cap by per-turn/context limits |
| result["input_ids"] | Integer tensor [1, L+G]: unchanged input followed by original generated IDs |
| result["attention_mask"] | Mask aligned with the returned full sequence |
| result["logprobs"] | Float tensor [L+G]; original sampling logprobs for the G generated positions; prompt placeholders may be zero |

The tensor backend keeps its recording state on CPU. Return CPU tensors; transfer
engine outputs to CPU in the hook if needed. Only one sequence is accepted per call.
Missing/misaligned/nonfinite logprobs, nonbinary masks, or a changed context prefix
raise an error before tool parsing or Agent-state mutation. Masked generated positions
are filtered identically from IDs and logprobs; the existing context cannot be masked.
The export path also rejects inconsistent token-aligned state instead of padding it.

An input already at or beyond max_seq_len raises before generation. The backend
never crops the input prefix secretly: shorten the task prompt beforehand, or use
an explicitly tested context-segmentation policy that also preserves training state.

Return token IDs supplied by the sampler. Decoding for tool parsing is fine;
decoding and re-tokenizing to reconstruct training IDs is not. Preserve alignment
through empty outputs, EOS/stop handling and multi-turn observations. Tool outputs
consume context but do not become model-generated actions.

Ensure the sampling configuration, tokenizer, tool schema and chat template match
the training model. Keep sampling logprobs separate from any old-policy/reference
logprobs recomputed by the trainer. Off-policy correction and temperature/top-p
semantics belong to the trainer's algorithm; exporting a float array alone does
not establish that they match. The Slime example conservatively rejects top_p != 1.

Example implementation: [SGLang bridge](../examples/rl_frameworks/slime/slime_example/sglang_bridge.py).
A different inference server implements this boundary without importing Slime.

## 3. Run one episode and release resources

Create the Harness, environment and runner per episode; obtain their configuration
from your task definition. The core call is:

```python
from fleetor.harness.unified_orchestrator import UnifiedOrchestrator

runner = UnifiedOrchestrator(
    harness=harness, env=env, config=config, tokenizer=tokenizer,
    generate=generate_hook, env_step=env_step_hook,
)
try:
    trajectory = await runner.run_episode_async(instance_id)
finally:
    env.close()
```

`env_step(tool_calls, agent_id)` is optional and asynchronous. Without a custom
hook, the runner executes synchronous tools in an executor. The caller owns
closure. Configure actual network/tool timeouts as well as episode waiting limits:
cancelling an await does not terminate a running blocking thread.

For scored tasks, implement `env.get_reward()`. The runner reads it once when
finalizing `trajectory["env_reward"]`; it does not infer a terminal reward by summing
EnvResult.reward. See [environment extension](extending.md) and its runnable example.

Keep the following identities distinct:

- **Task/prompt group**: the question shared by repeated samples, needed by GRPO.
- **Episode**: one execution of that task, containing all collaborating Agents.
- **Agent/segment**: one independent training sequence inside that episode.

Prompt and episode IDs are assigned by the RL framework, not inferred from Agent
count or from task text. The trajectory's `sample_index` is local to one episode.
Do not reuse one mutable runner/Harness/environment concurrently across episodes.
See the [framework-independent demo](../examples/harness/mock_branch/demo.py) for construction.

## 4. Convert trajectories without changing their meaning

The [trajectory contract](trajectory_contract.md) defines the actual exported fields.
Implement a converter to your framework's native sample or packed-batch type:

1. Validate aligned IDs, masks, logprobs, segment IDs and role weights. Reject
   malformed/nonfinite data; validate binary masks before casting them to integers.
2. Split on `sample_index`, excluding padding. Keep each sequence's attention
   independent. A main sequence and a sub sequence are not one long conversation.
3. Preserve original generated IDs and logprobs. Keep observations in the context
   with zero trainability, including observations between generated spans.
4. Carry prompt and episode IDs plus role/Agent metadata into every resulting
   sample. Several samples can share an episode ID; that ID is not a unique segment ID.
5. Keep binary trainability and nonnegative float role weight conceptually distinct.
   A framework may combine them into a weighted loss mask only if its entire loss
   path supports that meaning.
6. In the reference objective, attach the shared scalar terminal `env_reward` to
   the episode's sequences. Fleetor's optional per-token score fields are not
   automatically process rewards.

Use existing multi-sample returns if available. Otherwise adapt the rollout
collector, collator and sample metadata to accept variable numbers of sequences
per episode. Packed batches must preserve attention and position boundaries.

Example converter: [trajectory_to_sample.py](../examples/rl_frameworks/slime/slime_example/trajectory_to_sample.py).
Its use of Slime's `Sample` is an implementation choice, not a required core type.

## 5. Preserve the chosen objective through batching

The reference branch configuration uses main weight 1 and sub weight alpha/N for
N valid sub-agents. With no context segmentation, its loss is:

```text
L_episode = sum_over_episode(weight * trainable * token_loss)
            / max(sum_over_episode(weight * trainable), 1)
L_batch   = mean_over_training_episodes(L_episode)
```

This is the objective implemented by the reference integration, not a requirement
that all possible multi-agent methods use this weighting. If you choose another
objective, specify and test it explicitly. Even alpha=1 does not ensure equal
main/sub contribution: trajectory lengths affect the weighted token sum.

For this episode-mean objective, check the framework's data and loss paths:

- Float weights must survive CPU collation, device transfer, masking and loss reduction.
- The episode denominator must include all sibling sequences in the optimizer step,
  even when they occupy different microbatches or data-parallel ranks.
- Keep an episode within one optimizer step. Splitting its sequences across later
  updates changes the objective and policy version used for the same episode.
- Distinguish physical token count (integer compute/logging quantity) from weighted
  loss mass (float). Do not substitute one for the other.
- Match gradient accumulation and DP scaling to the episode average. Averaging
  each Agent sequence independently overweights episodes with more branches.
- State whether batch sizes count prompts, episodes, sequences or tokens.
  The Slime example counts global batch size in episodes; another framework can
  expose different units if its conversion and reduction preserve the objective.

Do not replace a working scheduler or optimizer just to add an adapter. Inspect
whether the framework already supports episode grouping and normalization. Only
patch missing behavior. Validate split-batch and unsplit-batch gradients, not just
that tensor shapes fit.

## 6. Adapt rewards, advantages, failures and metrics

For GRPO, compute reward statistics across distinct episodes of the same prompt,
then broadcast the episode advantage to its Agent samples. Do not normalize a flat
list of Agent samples by reshaping it into a fixed number of repeats per prompt.
Episodes can have different numbers of Agents.

For PPO, the reference integration uses the trainer's ordinary per-sequence value,
return and advantage calculation with shared episode terminal rewards. This does
not implement tree-wise GAE, sub-agent counterfactual credit or cross-Agent value
bootstrapping. Those are separate algorithm choices.

Count task success and episode return once per episode. Keep sequence/token counts,
role lengths/weights, truncations, tool failures and dropped episodes as separate
metrics so that execution failures do not look like a change in task difficulty.

Define what happens to empty, failed and truncated episodes before training. A
removed zero-loss placeholder must also be handled correctly by reward grouping
and batch-size accounting. In the Slime example, removed episodes are excluded
from GRPO mean/std and receive zero advantages. Valid wrong answers with reward 0
remain in those statistics. The removed placeholder still occupies a batch slot;
there is no automatic replacement sampling or change to the optimizer denominator.
The reference attempted-episode pass-rate still counts failed attempts as zero, so
it must not be interpreted as accuracy conditional on successful service execution.
Failures caught inside an environment must be exposed if you want them removed:
a judge that simply returns 0 remains indistinguishable from a real wrong answer.
Do not silently present a budget-truncated state as a
true environment terminal for a method requiring bootstrap. The Slime example
supports whole episodes and explicitly rejects partial-rollout continuation; its
conversion does not export fine-grained truncation/bootstrap state.

## 7. Reuse the framework's policy lifecycle

The RL framework remains responsible for:

```text
select tasks → execute episodes → convert/validate/batch → update policy
             → synchronize serving weights → execute subsequent episodes
```

Preserve its normal policy-version, optimizer and checkpoint logic. For synchronous
on-policy training, all calls belonging to a rollout must use the intended policy
version. Do not let a multi-turn episode inadvertently straddle a serving-weight
update. An asynchronous trainer needs an explicit policy-lag strategy.

On distributed workers, deploy the same core and adapter source, propagate task
configuration and make imports available in the actual worker runtime environment.
A driver-local import check is insufficient. Resuming a trainer checkpoint is not
the same as resuming an interrupted Agent conversation; the latter requires state
serialization beyond the current reference example.

## 8. Minimum validation for a new integration

| Check | Evidence required |
|---|---|
| Standalone execution | Task runs and resources close without importing a trainer |
| Token conservation | Generated IDs/logprobs unchanged across multi-turn execution and conversion |
| Sequence isolation | Main/sub/segments retain correct masks, attention boundaries and identities |
| Reward statistics | Variable Agent counts do not change an episode's GRPO weight or success count |
| Loss/gradient arithmetic | Expected role weights; equivalent gradients across microbatch/DP layouts |
| Failure handling | Empty/error/truncation cases follow declared training and metric policies |
| Single-Agent compatibility | Same tokens, rewards and loss as the framework's intended single-Agent baseline |
| Real training cycle | Sampling → optimizer update → weight sync → sampling on the updated policy |

CPU contract tests are useful but cannot certify distributed collectives, actual
inference logprob semantics or policy synchronization. Record the tested framework
revision and unsupported configurations. [The Slime example](../examples/rl_frameworks/slime/README.md)
shows the code mapping and exact patch; [validation](../VALIDATION.md) states which
checks have actually run for this release.
