"""Task factories for the synthetic lookup training example."""
import os
from fleetor.env.toy import ToyLookupEnv
from fleetor.harness.branch.branch_config import BranchHarnessConfig
from fleetor.harness.branch.branch_harness import BranchHarness
from fleetor.harness.common.backend import create_backend


def build_env(args, sample):
    return ToyLookupEnv()


def build_harness(args, evaluation=False):
    return BranchHarness(BranchHarnessConfig(
        ares_0330_strict=False, workflow="code_branch", orchestrator_only_plan=True,
        backend_type="vllm_tensor", max_tokens=8192,
        max_seq_len=args.eval_max_context_len if evaluation else args.rollout_max_context_len,
        max_turn=6, max_main_turn=3, branch_max_turn=4, max_subagent=2,
        train_sub_agent=True, train_agent_type="all", sub_agent_loss_weight=1.0,
    ), backend=create_backend("vllm_tensor", tool_call_format="native"))


def build_orchestrator_config(args):
    return {"max_steps": 20, "max_main_steps": 6, "max_subagent_steps": 4}
