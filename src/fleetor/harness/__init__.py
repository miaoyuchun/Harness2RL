"""Harness layer - multi-agent execution strategies.

Organized into sub-packages:
    from fleetor.harness.common.base import BaseHarness
    from fleetor.harness.single import SingleAgentHarness, SingleAgentHarnessConfig
    from fleetor.harness.branch import BranchHarness, BranchHarnessConfig
    from fleetor.harness.parallel import ParallelHarness, ParallelHarnessConfig
    from fleetor.harness.unified_orchestrator import UnifiedOrchestrator

Old flat import paths (e.g. ``fleetor.harness.branch_harness``) remain available
via backward-compat shims.
"""

from fleetor.harness.common.base import BaseHarness, EnvResult, ScheduleStatus, ToolCall, ToolsRequest

__all__ = [
    "BaseHarness",
    "BranchHarnessConfig",
    "PassthroughHarnessConfig",
    "SingleAgentHarnessConfig",
    "EnvResult",
    "ScheduleStatus",
    "ToolCall",
    "ToolsRequest",
]


# Lazily expose the harness config classes to avoid an import cycle:
# fleetor.agent.agent imports from fleetor.harness.common.backend.base, which
# triggers this package __init__; eagerly importing branch/single here (which in
# turn import fleetor.agent.agent) would deadlock. Deferring keeps the public
# `from fleetor.harness import BranchHarnessConfig` working.
def __getattr__(name):
    if name == "BranchHarnessConfig":
        from fleetor.harness.branch.branch_config import BranchHarnessConfig
        return BranchHarnessConfig
    if name == "SingleAgentHarnessConfig":
        from fleetor.harness.single.single_agent_harness import SingleAgentHarnessConfig
        return SingleAgentHarnessConfig
    if name == "PassthroughHarnessConfig":
        from fleetor.harness.passthrough_harness import PassthroughHarnessConfig
        return PassthroughHarnessConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
