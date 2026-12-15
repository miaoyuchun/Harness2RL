"""Context management (compression / summarization) for fleetor agents.

New per-agent context management:
    from fleetor.compression.context_manager import (
        ContextConfig, ContextManager, NoOpContextManager, build_context_manager,
    )

Legacy step-history compression strategies (used by the legacy llm_agent path)
remain importable from fleetor.compression.strategies.
"""

from fleetor.compression.context_manager import (
    ContextConfig,
    ContextManager,
    NoOpContextManager,
    build_context_manager,
)

__all__ = [
    "ContextConfig",
    "ContextManager",
    "NoOpContextManager",
    "build_context_manager",
]
