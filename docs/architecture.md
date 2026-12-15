# Architecture

Harness2RL executes Agent collaboration for standalone evaluation and RL rollouts.
For [evaluation](evaluation.md), the runner calls a Chat API or vLLM completions
server and records task scores and messages. For RL, a framework adapter supplies
native sampling and converts the resulting trajectories into training data. The
framework retains ownership of model serving and learning.

```mermaid
flowchart TD
    R[RL framework: task selection and rollout lifecycle] --> A[Framework-side adapter]
    A --> O[Harness2RL: UnifiedOrchestrator]
    O --> H[Harness: Agent scheduling and routing]
    H --> C[Agent: independent context and trajectory]
    O --> G[Injected generation hook]
    G --> I[Framework inference engine]
    O --> E[Environment: tools and task reward]
    H --> T[Token trajectories and segment metadata]
    T --> X[Framework-side trajectory conversion]
    X --> U[RL framework: batching and policy update]
    U --> W[Framework policy synchronization]
    W --> I
```

## Responsibilities

| Component | Owns | Does not own |
|---|---|---|
| Agent | context, generated IDs, observations, masks, segments | model weights or optimizer |
| Harness | active Agents, branch creation, routing and termination | inference deployment |
| Orchestrator | execution loop and injected hook calls | RL loss |
| Backend | input/output representation and trajectory state | training infrastructure |
| Environment | task reset, tools, terminal score | Agent scheduling |
| Framework-side adapter | sampling bridge, lifecycle and native sample conversion | a replacement PPO/GRPO implementation |
| RL framework | batching, optimization, checkpoints, serving-weight synchronization | task-specific Agent collaboration rules |

`BaseHarness` defines reset, get_active_agents, get_llm_input, add_llm_output,
add_env_output, is_finished and get_trajectory. `BaseEnvAdapter` defines reset,
step, close and tool schemas, with get_reward for scored tasks.

The core contains no Slime imports. The distribution is named `harness2rl`, and
its implementation uses the existing `fleetor` Python namespace.
[Slime](../examples/rl_frameworks/slime/README.md) is one source example of the framework-side adapter.

## Public asynchronous runner

```python
runner = UnifiedOrchestrator(
    harness=harness, env=env, config=config, tokenizer=tokenizer,
    generate=generate_hook, env_step=env_step_hook,
)
try:
    trajectory = await runner.run_episode_async(instance_id)
finally:
    env.close()
```

`generate(request, agent_id)` and `env_step(tool_calls, agent_id)` are async.
The default env hook runs synchronous tools in an executor. The caller owns env
closure. Do not run concurrent episodes on the same mutable runner/Harness/environment.
Setup and finalization run in the executor; cancelling their await does not kill
an executing thread. Tool clients must implement request timeouts.

## Collaboration and context

Generic `code_branch` with `ares_0330_strict=False` can expose several active
sub-agents concurrently. DeepResearch uses the retained strict serial queue.
`enable_parallel=True` permits concurrent dispatch; it does not override Harness
scheduling. `enable_parallel=False` dispatches model/tool hooks for one active Agent
per scheduler cycle. Per-Agent budgets remain independent. The caller may also run
separate episodes concurrently with separate state instances.

Sub-agents start with their own system/task prompt, not the whole main context.
A return becomes a tool observation for main. Agents share an environment instance,
so independent contexts do not imply isolated environment-side state.

## Representation and framework integration

`vllm_tensor` is a historical name for the token-state backend. It accepts injected
generation hooks; it does not require deployment of a local vLLM model. The Slime
example connects it to SGLang. `chat_api` and `vllm_api` are evaluation paths;
text output re-encoding is not a substitute for original training IDs.

The [RL integration guide](integrate_rl_framework.md) defines the sampling,
conversion, weighting, batching and lifecycle requirements. The
[trajectory contract](trajectory_contract.md) defines the exported data.
