"""Configuration for BranchHarness."""

from dataclasses import dataclass
from typing import Optional

from fleetor.compression.context_manager import ContextConfig
from fleetor.memory.store import MemoryConfig


@dataclass
class BranchHarnessConfig:
    """Configuration for the branch multi-agent harness.

    This mirrors ARES_MA's MultiAgentConfig but is self-contained within fleetor.
    """

    # Strict compatibility with codes/ares/multi_agent_0330. This keeps
    # Fleetor's backend/trajectory adapters but uses the original ARES prompt,
    # serial branch queue, tool precedence, respond fallback and summary flow.
    ares_0330_strict: bool = True

    # Names retained from ARES MultiAgentConfig. max_session is the original
    # total branch limit; max_subagent remains an optional Fleetor override.
    max_session: Optional[int] = 5
    process_reward: Optional[str] = None
    process_penalty: float = 0.0
    must_finish: bool = False
    max_traj: Optional[int] = None
    trajectory_dir: Optional[str] = None

    # Token limits
    max_tokens: int = 32768          # Max new tokens for main agent
    max_seq_len: int = 131072        # Max total sequence length
    branch_max_tokens: Optional[int] = None  # Max new tokens per sub-agent (defaults to max_tokens)
    branch_max_turn: Optional[int] = None    # Legacy sub-agent LLM-turn cap; None disables it

    # Turn limits
    max_turn: Optional[int] = 64     # Legacy main-agent LLM-turn cap; None disables it
    max_main_turn: Optional[int] = 5 # Legacy branch-round cap; None disables it
    max_subagent: Optional[int] = None  # Max total sub-agents (None = unlimited)
    branch_return_max_chars: Optional[int] = None  # Bound reports injected into main context
    max_branches_per_round: Optional[int] = None  # Per-main-response branch cap

    # Workflow
    workflow: str = "code_branch"    # 'search_branch', 'code_branch', 'search', 'code'

    # Training options
    train_sub_agent: bool = True     # Include sub-agent trajectories in training
    train_agent_type: str = "all"    # 'all', 'main', 'sub'; honored by both branch profiles
    sub_agent_loss_weight: float = 1.0  # Loss weight for sub-agent trajectories

    # Features
    enable_thinking: bool = False    # Enable thinking mode for sub-agents
    enable_summary: bool = False     # Enable summary agent on max-turn
    force_terminate_on_reject: bool = True  # Force finish after repeated branch rejections
    orchestrator_only_plan: bool = False  # If True, orchestrator only gets branch+finish tools (pure coordinator)
    # Session
    session_timeout: float = 90 * 60  # 90 minutes

    # Temperature
    temperature: float = 1.0

    # Backend selection
    backend_type: str = "vllm_tensor"  # 'vllm_tensor', 'chat_api', 'vllm_api'
    model: str = ""                    # Model name for API backends
    base_url: str = ""                 # API endpoint URL for API backends

    # Per-agent context management + memory (default off → zero behavior change).
    # Applied to the main agent and (inherited) to spawned sub-agents.
    context: Optional[ContextConfig] = None
    memory: Optional[MemoryConfig] = None
