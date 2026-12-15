# Add a Harness or environment

Start with `examples/harness/mock_branch/demo.py` and `src/fleetor/env/toy.py`.

## New environment

Implement `BaseEnvAdapter.reset`, `step`, `close` and `get_tools_info`, plus
**`get_reward()` for any scored task**. `reset` returns observation, system_prompt
and tools_info; branch environments can additionally provide sub_agent_tools_info.
`step` returns EnvResult objects in tool-call order.

The runner exports `trajectory["env_reward"] = env.get_reward()` after the episode.
Returning `EnvResult(reward=1)` from a tool does not automatically set that final
reward. The base get_reward returns 0 for unscored environments. A scored environment
must reset its stored episode reward in reset, update it when grading/submitting,
and return it from get_reward. Choose final/max/summed reward explicitly for your task;
the runner does not infer the aggregation from tool results.

[The runnable ToyLookupEnv](../src/fleetor/env/toy.py) implements all five methods:
its finish tool stores `_reward`, and get_reward returns that value. The CPU demo
asserts the exported env_reward is 1. A new adapter should test both a correct answer
and a real wrong answer through the runner, not only unit-test its step method.
Branch/return are Harness-internal tools; real tools and final submission belong
to the environment. Use ToolCall.agent_id when permissions differ by role.

For Slime, implement a task factory module with:

```python
def build_env(args, sample): ...
def build_harness(args, evaluation=False): ...
def build_orchestrator_config(args): ...  # optional
```

Select it with FLEETOR_TASK_MODULE; the example launch script preserves this setting. Read instance identity from sample metadata or
label. Keep gold labels out of model-visible prompts. Task-specific service URLs
and credentials must be explicit configuration/environment values. If a factory raises
before returning an environment, it owns cleanup of partially acquired resources.
Once build_env returns, the Slime entrypoint closes the environment even if Harness
or orchestrator configuration fails. Configuration failures propagate visibly;
execution failures become removed placeholders as described in the trajectory contract.

## New collaboration policy

Implement BaseHarness or adapt BranchHarness. Preserve independent AgentState
objects, route model/tool outputs to the correct Agent, enforce termination budgets
and export explicit sample boundaries. Always test main/sub behavior and resulting
training samples together. Avoid inventing a new training objective implicitly
through sample counts or trajectory weights.

The strict branch profile retains its serial queue and summary/turn precedence.
Both strict and generic profiles honor the same training-role selection:

| train_agent_type | train_sub_agent | Exported roles |
|---|---|---|
| all | true | main and valid sub-agents |
| main | true or false | main only |
| sub | true | valid sub-agents only |
| all | false | main only |
| sub | false | rejected as contradictory |

A sub-only episode with no trainable sub-agent exports an empty trajectory; the
Slime adapter removes that episode instead of training main. These switches affect
training export, not which agents execute. Evaluation message logs retain all roles.
The release examples set their scheduling profile explicitly; the toy example uses
the generic branch profile.

For coding tools, sandbox lifecycle and benchmark grading, see [SWE references](swe.md)
and [adding a sandbox](sandbox_integration.md). Sandbox integration is separate from
the RL-framework adapter; neither requires a Slime dependency in the core.
