"""Local deterministic tool environment for exercising a branch workflow."""
from fleetor.env.base_adapter import BaseEnvAdapter
from fleetor.harness.common.base import EnvResult


def tool(name, description, properties, required):
    return {"type": "function", "function": {"name": name,
        "description": description, "parameters": {"type": "object",
        "properties": properties, "required": required}}}

BRANCH = tool("branch", "Delegate a lookup task to a sub-agent.",
              {"description": {"type": "string"}, "prompt": {"type": "string"}},
              ["description", "prompt"])
FINISH = tool("finish", "Submit the sum of the two lookup results.",
              {"answer": {"type": "string"}}, ["answer"])
LOOKUP = tool("lookup", "Look up one key: alpha or beta.",
              {"key": {"type": "string", "enum": ["alpha", "beta"]}}, ["key"])
RETURN = tool("return", "Return your finding to the coordinator.",
              {"message": {"type": "string"}}, ["message"])


class ToyLookupEnv(BaseEnvAdapter):
    """A synthetic task: retrieve two independent values and add them.

    No dataset, credentials, network, subprocess or external sandbox is used.
    A nonempty task ID selects the same task; this environment is for integration
    demonstrations, not a benchmark or a claim of learning performance.
    """
    def __init__(self):
        self._reward = 0.0
        self._done = False
        self.calls = []
        self.closed = False

    def reset(self, instance_id=None, **kwargs):
        self._reward, self._done, self.calls, self.closed = 0.0, False, [], False
        return {
            "system_prompt": "You coordinate research. Use branch to delegate and finish to answer.",
            "observation": "Find the sum of the values for alpha and beta. Delegate each lookup to a separate sub-agent; then submit the sum with finish.",
            "tools_info": [BRANCH, FINISH],
            "sub_agent_tools_info": [LOOKUP, RETURN],
        }

    def step(self, tool_calls):
        results = []
        for call in tool_calls:
            self.calls.append((call.agent_id, call.tool_name, dict(call.arguments)))
            if call.tool_name == "lookup":
                value = {"alpha": 7, "beta": 35}.get(call.arguments.get("key"))
                results.append(EnvResult(observation=str(value) if value is not None else "Unknown key"))
            elif call.tool_name == "finish":
                self._done = True
                self._reward = float(str(call.arguments.get("answer", "")).strip() == "42")
                results.append(EnvResult(observation="Answer submitted.", reward=self._reward, done=True))
                break
            else:
                results.append(EnvResult(observation=f"Unknown environment tool: {call.tool_name}"))
        return results

    def get_tools_info(self):
        return [BRANCH, FINISH]

    def get_reward(self):
        return self._reward

    @property
    def is_done(self):
        return self._done

    def close(self):
        self.closed = True
