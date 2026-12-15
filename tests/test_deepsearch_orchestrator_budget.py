import asyncio

from fleetor.config import load_config
from fleetor.harness.unified_orchestrator import OrchestratorConfig, UnifiedOrchestrator
from scripts.eval_deepresearch import build_env, build_harness


class _BudgetHarness:
    def __init__(self, agents):
        self.agents = list(agents)
        self.retired = []
        self.budget_updates = []

    def get_active_agents(self):
        return list(self.agents)

    def get_llm_input(self, agent_id=None):
        return {"_backend": "fake", "agent": agent_id}

    def add_llm_output(self, output, agent_id=None):
        return None

    def set_orchestrator_step_budget(self, agent_id, used_steps, max_steps):
        self.budget_updates.append((agent_id, used_steps, max_steps))
        return None

    def handle_orchestrator_step_limit(self, agent_id=None):
        self.retired.append(agent_id)
        self.agents.remove(agent_id)
        return None

    def is_finished(self):
        return not self.agents


class _UnusedEnv:
    pass


def test_parallel_subagents_have_independent_step_budgets():
    calls = []

    async def generate(_input, agent_id=None):
        calls.append(agent_id)
        return {"message": "ok"}

    async def env_step(_calls, agent_id=None):
        return []

    harness = _BudgetHarness(["sub-a", "sub-b"])
    orchestrator = UnifiedOrchestrator(
        harness,
        _UnusedEnv(),
        OrchestratorConfig(
            max_steps=None, max_main_steps=20, max_subagent_steps=3
        ),
        generate=generate,
        env_step=env_step,
    )

    for _ in range(4):
        asyncio.run(orchestrator._run_one_step_async())

    assert orchestrator._agent_step_counts == {"sub-a": 3, "sub-b": 3}
    assert calls == ["sub-a", "sub-b"] * 3
    assert harness.retired == ["sub-a", "sub-b"]
    assert harness.budget_updates == [
        ("sub-a", 1, 3),
        ("sub-b", 1, 3),
        ("sub-a", 2, 3),
        ("sub-b", 2, 3),
        ("sub-a", 3, 3),
        ("sub-b", 3, 3),
    ]


def test_deepsearch_eval_disables_turn_and_research_action_limits():
    config = load_config(
        "configs/deepresearch.example.yaml"
    )
    branch = build_harness(config, harness_type="branch")
    single = build_harness(config, harness_type="single")
    env = build_env(config, harness_type="branch")
    try:
        assert branch.config.max_turn is None
        assert branch.config.max_main_turn is None
        assert branch.config.branch_max_turn is None
        assert single.config.max_turn is None
        assert env.config.max_steps is None
        assert config.harness.main_orchestrator_steps == 20
        assert config.harness.subagent_orchestrator_steps == 30
        assert config.task.max_steps == 100
    finally:
        env.close()


class _SetupEnv:
    def reset(self, _instance_id=None):
        return {
            "observation": "question",
            "tools_info": [],
            "system_prompt": "system",
        }


class _CaptureResetHarness:
    def __init__(self):
        self.prompt = None

    def reset(self, prompt, tokenizer, tools_info):
        self.prompt = prompt


def test_setup_passes_orchestrator_limits_to_harness_metadata():
    harness = _CaptureResetHarness()
    orchestrator = UnifiedOrchestrator(
        harness,
        _SetupEnv(),
        OrchestratorConfig(
            max_steps=None,
            max_main_steps=20,
            max_subagent_steps=30,
        ),
    )

    orchestrator._setup_episode()

    assert harness.prompt["orchestrator_step_limits"] == {
        "main": 20,
        "subagent": 30,
    }

