"""Run one real SGLang-backed episode; does not start or modify any service."""
import argparse
import asyncio
import json
from types import SimpleNamespace
from slime.utils.types import Sample
from slime_example.generate import generate

async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local Qwen3 tokenizer/model directory")
    parser.add_argument("--router-ip", default="127.0.0.1")
    parser.add_argument("--router-port", type=int, required=True)
    cli = parser.parse_args()
    args = SimpleNamespace(hf_checkpoint=cli.model, rollout_max_context_len=8192,
        eval_max_context_len=8192, rollout_temperature=1.0, rollout_top_p=1.0,
        rollout_top_k=-1, router_policy=None, sglang_router_ip=cli.router_ip,
        sglang_router_port=cli.router_port, partial_rollout=False)
    samples = await generate(args, Sample(index=0, group_index=0, label="0", metadata={"instance_id":"0"}), {})
    print(json.dumps([{"role": s.metadata.get("agent_type"), "tokens": len(s.tokens),
        "train_weight": sum(s.loss_mask), "reward": s.reward,
        "status": s.status.value, "removed": s.remove_sample} for s in samples], indent=2))
    if not any(not s.remove_sample and any(s.loss_mask) for s in samples):
        raise SystemExit("No trainable agent trajectory was produced")

if __name__ == "__main__":
    asyncio.run(main())
