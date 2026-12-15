"""Deterministic CPU-only main/sub episode; no model download or service needed."""
import asyncio
import json
from collections import defaultdict
import torch
from fleetor.env.toy import ToyLookupEnv
from fleetor.harness.branch.branch_config import BranchHarnessConfig
from fleetor.harness.branch.branch_harness import BranchHarness
from fleetor.harness.common.backend import create_backend
from fleetor.harness.unified_orchestrator import OrchestratorConfig, UnifiedOrchestrator


class CharacterTokenizer:
    """Test codec only. It does NOT validate any real model's chat template."""
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(int(i)) for i in ids)

    def apply_chat_template(self, messages, tools=None, tokenize=True,
                            add_generation_prompt=True, enable_thinking=False, **kwargs):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if tools:
            text += json.dumps(tools)
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return self.encode(text) if tokenize else text


def call(name, **arguments):
    return "<tool_call>" + json.dumps({"name": name, "arguments": arguments}) + "</tool_call>"


class ScriptedGenerate:
    """Predictable token output to verify scheduling and trajectory conservation."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.turns = defaultdict(int)
        self.generated = defaultdict(list)

    async def __call__(self, request, agent_id=None):
        agent_id = agent_id or "main"
        turn = self.turns[agent_id]
        self.turns[agent_id] += 1
        if agent_id == "main":
            text = (call("branch", description="alpha", prompt="Look up alpha and return its value.")
                    + call("branch", description="beta", prompt="Look up beta and return its value.")) if turn == 0 else call("finish", answer="42")
        else:
            key = "alpha" if "alpha" in agent_id else "beta"
            text = call("lookup", key=key) if turn == 0 else call("return", message=str(7 if key == "alpha" else 35))
        new_ids = self.tokenizer.encode(text)
        self.generated[agent_id].extend(new_ids)
        prompt = request["input_ids"].squeeze(0).tolist()
        ids = torch.tensor([prompt + new_ids], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                "logprobs": torch.tensor([0.0] * len(prompt) + [-0.125] * len(new_ids)),
                "_agent_name": agent_id}


async def run_demo():
    tokenizer = CharacterTokenizer()
    harness = BranchHarness(BranchHarnessConfig(
        ares_0330_strict=False, workflow="code_branch", backend_type="vllm_tensor",
        max_tokens=20000, max_seq_len=30000, max_turn=10, max_main_turn=4,
        branch_max_turn=4, max_subagent=2, train_sub_agent=True,
        train_agent_type="all", sub_agent_loss_weight=1.0, orchestrator_only_plan=True,
    ), backend=create_backend("vllm_tensor", tool_call_format="native"))
    env = ToyLookupEnv()
    generate = ScriptedGenerate(tokenizer)
    runner = UnifiedOrchestrator(harness, env,
        OrchestratorConfig(max_steps=20, max_main_steps=4, max_subagent_steps=4),
        tokenizer=tokenizer, generate=generate)
    try:
        trajectory = await runner.run_episode_async("toy")
    finally:
        env.close()
    return trajectory, generate, env


async def main():
    trajectory, generate, env = await run_demo()
    print(json.dumps({"reward": trajectory["env_reward"],
        "agents": trajectory["agent_metadata_by_sample_index"],
        "sample_count": len(set(trajectory["sample_index"].tolist())),
        "total_tokens": len(trajectory["input_ids"]),
        "generated_tokens": int(trajectory["assistant_mask"].sum()),
        "agent_turns": dict(generate.turns), "environment_closed": env.closed}, indent=2))
    assert trajectory["env_reward"] == 1.0
    assert len(trajectory["agent_metadata_by_sample_index"]) == 3

if __name__ == "__main__":
    asyncio.run(main())
