"""Offline regression tests for the retained DeepSearch implementation.

The tests use plain assertions and never contact external services.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fleetor.config import ExperimentConfig, HarnessConfig
from fleetor.env.deep_research.native_adapter import FleetorDeepSearchAdapter
from fleetor.env.deep_research.ares_deepsearch_env import (
    MAIN_TOOLS_INFO,
    SUB_AGENT_TOOLS_INFO,
    SINGLE_SYSTEM_PROMPT,
    FleetorDeepSearchEnvConfig,
    FleetorDeepSearchEnvWrapper,
)
from fleetor.harness.branch.branch_config import BranchHarnessConfig
from fleetor.harness.branch.branch_harness import BranchHarness
from fleetor.harness.branch.deepsearch_current import (
    DEEPSEARCH_SUBAGENT_USER_PROMPT,
    DEEPSEARCH_SUBAGENT_SYSTEM_PROMPT,
    DEEPSEARCH_HANDOFF_MAX_CHARS,
    DEEPSEARCH_COORDINATOR_SYSTEM_PROMPT,
    DEEPSEARCH_COORDINATOR_USER_PROMPT,
    DEEPSEARCH_SUMMARY_PROMPT,
    DEEPSEARCH_TRUNCATION_MARKER,
)
from fleetor.harness.common.base import (
    EnvResult, ScheduleStatus, ToolCall, ToolsRequest,
)
from scripts.eval_deepresearch import build_env, build_harness


QUESTION = "Which entity satisfies every clue?"


def _response(calls=(), content="", id_prefix="call"):
    """Build the same ChatAPI-shaped response used by the existing CI tests."""
    result = MagicMock()
    result.get = lambda key, default=None: default
    result.choices = [MagicMock()]
    message = result.choices[0].message
    message.content = content
    tool_calls = []
    for index, (name, arguments) in enumerate(calls):
        call = MagicMock()
        call.id = f"{id_prefix}-{index}"
        call.type = "function"
        call.function = MagicMock()
        call.function.name = name
        call.function.arguments = json.dumps(arguments)
        call.model_dump.return_value = {
            "id": call.id,
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(arguments),
            },
        }
        tool_calls.append(call)
    message.tool_calls = tool_calls or None
    return result


def _tool_names(tools):
    return [tool["function"]["name"] for tool in tools]


def _new_env(workflow="search_branch"):
    env = FleetorDeepSearchEnvWrapper(FleetorDeepSearchEnvConfig(
        task_file="",
        workflow=workflow,
    ))
    env.reset(task={"problem_statement": QUESTION, "answer": "Paris"})
    return env


def _reset_harness(harness, env):
    harness.reset(
        {
            "observation": QUESTION,
            "user_prompt": env.init_message[1]["content"],
            "system_prompt": env.init_message[0]["content"],
            "sub_agent_tools_info": env.get_sub_agent_tools_info(),
        },
        tokenizer=None,
        tools_info=env.get_tools_info(),
    )


def _new_harness(*, branch_max_tokens=7777, max_seq_len=4096):
    env = _new_env()
    harness = BranchHarness(BranchHarnessConfig(
        ares_0330_strict=True,
        backend_type="chat_api",
        model="test",
        workflow="search_branch",
        max_tokens=32768,
        max_seq_len=max_seq_len,
        branch_max_tokens=branch_max_tokens,
        max_session=None,
        max_subagent=None,
        orchestrator_only_plan=True,
    ))
    _reset_harness(harness, env)
    return harness, env


def _spawn(harness, *, id_prefix="spawn"):
    request = harness.add_llm_output(_response([
        ("branch", {
            "description": "verify candidate",
            "instruction": "Find one direct source and return it.",
        }),
    ], id_prefix=id_prefix))
    assert request is None
    assert len(harness.active_branches) == 1
    name = harness.active_branches[0]
    return name, harness.sub_agents[name]


def _tool_messages(harness, marker=None):
    messages = harness.main_agent.get_llm_input()["messages"]
    messages = [
        message for message in messages
        if message.get("role") == "tool"
    ]
    if marker is None:
        return messages
    return [
        message for message in messages
        if marker in str(message.get("content", ""))
    ]


def test_retained_single_uses_legacy_5293_prompt():
    env = _new_env(workflow="search_single")
    try:
        assert SINGLE_SYSTEM_PROMPT == env.init_message[0]["content"]
        assert len(SINGLE_SYSTEM_PROMPT) == 5293
        assert hashlib.sha256(SINGLE_SYSTEM_PROMPT.encode()).hexdigest() == (
            "e5794e8bf58c8cd6d3d4f44033b9dbf1df9d4b452490190aaf03842b0bd0a78e"
        )
        assert env.init_message[1] == {"role": "user", "content": QUESTION}
        assert _tool_names(env.get_tools_info()) == [
            "search", "open_page", "finish",
        ]
    finally:
        env.close()


def test_current_deepsearch_wiring_and_fail_fast():
    config = ExperimentConfig(name="deepsearch-current-wiring")
    config.harness.workflow = "search_branch"
    config.harness.backend_type = "chat_api"
    config.harness.orchestrator_only_plan = True
    config.model.name = "test"
    config.model.api_base = "http://unused"
    config.environment.sandbox.task_file = ""

    branch = build_harness(config, harness_type="branch")
    branch_env = build_env(config, harness_type="branch")
    single_env = build_env(config, harness_type="single")
    try:
        assert branch.config.workflow == "search_branch"
        assert branch.config.orchestrator_only_plan is True
        assert _tool_names(branch_env.env.get_tools_info()) == ["branch", "finish"]
        assert _tool_names(single_env.env.get_tools_info()) == [
            "search", "open_page", "finish",
        ]
    finally:
        branch_env.close()
        single_env.close()

    for overrides in [
        {"orchestrator_only_plan": False},
        {"ares_0330_strict": False},
    ]:
        values = dict(
            backend_type="chat_api",
            model="test",
            workflow="search_branch",
            orchestrator_only_plan=True,
            ares_0330_strict=True,
        )
        values.update(overrides)
        try:
            BranchHarness(BranchHarnessConfig(**values))
        except ValueError as exc:
            assert "search_branch requires" in str(exc)
        else:
            raise AssertionError(f"invalid DeepSearch config accepted: {overrides}")


def test_current_env_schema_prompt_and_copy_isolation():
    evaluated_prompts = [
        (DEEPSEARCH_COORDINATOR_SYSTEM_PROMPT, 1955,
         "171e1bd5df90cbc29a23e730e7b6fbed9de43b71e0d63255a607af451e43fe50"),
        (DEEPSEARCH_COORDINATOR_USER_PROMPT, 269,
         "8cb629a2c97c0c7b5af73e6eb253dad65c0448cc26a00b0f6c8207083d7622f2"),
        (DEEPSEARCH_SUBAGENT_SYSTEM_PROMPT, 1115,
         "c63862826d1d2110d0219c34b88ddeee33aaea9ace4d50695ec31631b85c2ce7"),
        (DEEPSEARCH_SUBAGENT_USER_PROMPT, 197,
         "e1ce59055c6dd0b1ccba0a23776e7e20210dc7c31e81e7e3b39e9e77661bb308"),
        (DEEPSEARCH_SUMMARY_PROMPT, 797,
         "06064fa1e7b3120f6e5757eae750dd509c60768e74c9590483ff80afe1176540"),
    ]
    for prompt, expected_length, expected_hash in evaluated_prompts:
        assert len(prompt) == expected_length
        assert hashlib.sha256(prompt.encode()).hexdigest() == expected_hash

    env_a = _new_env()
    env_b = _new_env()
    tools = env_a.get_tools_info()
    assert _tool_names(tools) == ["branch", "finish"]
    parameters = tools[0]["function"]["parameters"]
    assert set(parameters["properties"]) == {"description", "instruction"}
    assert parameters["required"] == ["description", "instruction"]
    assert parameters["additionalProperties"] is False
    assert _tool_names(env_a.get_sub_agent_tools_info()) == [
        "search", "open_page", "return",
    ]
    assert env_a.init_message[0]["content"] == DEEPSEARCH_COORDINATOR_SYSTEM_PROMPT
    assert env_a.init_message[1]["content"] == (
        DEEPSEARCH_COORDINATOR_USER_PROMPT.replace("{Question}", QUESTION)
    )

    tools[0]["function"]["parameters"]["properties"].clear()
    sub_tools = env_a.get_sub_agent_tools_info()
    sub_tools[0]["function"]["parameters"]["properties"].clear()
    assert set(env_b.get_tools_info()[0]["function"]["parameters"]["properties"]) == {
        "description", "instruction",
    }
    assert "query" in env_b.get_sub_agent_tools_info()[0]["function"]["parameters"]["properties"]


def test_current_subagent_profile_and_tools():
    harness, _ = _new_harness(branch_max_tokens=7777)
    name, sub = _spawn(harness, id_prefix="current-spawn")
    messages = harness.get_llm_input(agent_id=name)["messages"]
    assert sub.config.max_tokens == 2048
    assert sub.config.enable_summary is True
    assert messages[0]["content"] == DEEPSEARCH_SUBAGENT_SYSTEM_PROMPT
    assert messages[1]["content"] == DEEPSEARCH_SUBAGENT_USER_PROMPT.format(
        message="Find one direct source and return it."
    )
    assert sub.summary_prompt == DEEPSEARCH_SUMMARY_PROMPT
    assert _tool_names(harness.get_llm_input(agent_id=name)["tools"]) == [
        "search", "open_page", "return",
    ]

    request = harness.add_llm_output(_response([
        ("search", {"query": "focused evidence"}),
    ], id_prefix="sub-search"), agent_id=name)
    assert isinstance(request, ToolsRequest)
    harness.add_env_output(EnvResult(observation="[Search Results] fact [1]"), agent_id=name)
    request = harness.add_llm_output(_response([
        ("open_page", {"docid": "1"}),
    ], id_prefix="sub-open"), agent_id=name)
    assert isinstance(request, ToolsRequest)
    harness.add_env_output(EnvResult(observation="[Open Page] fact [1]"), agent_id=name)
    harness.add_llm_output(_response([
        ("return", {"message": "BEST_LEAD: candidate\nEVIDENCE: fact [1]"}),
    ], id_prefix="sub-return"), agent_id=name)
    assert sub.completed


def test_current_summary_threshold_uses_only_input_headroom():
    harness, _ = _new_harness(max_seq_len=4096)
    _, sub = _spawn(harness, id_prefix="threshold-spawn")

    # Old semantics would trigger because 1600 >= 2048 * .75.  Lite must
    # ignore accumulated generated-token count and inspect real input headroom.
    sub.state.response_state.token_ids = SimpleNamespace(
        size=lambda _dimension: 1600
    )
    with patch(
        "fleetor.harness.common.backend.base.estimate_input_tokens",
        return_value=2559,
    ):
        assert sub._should_trigger_ares_0330_summary() is False
    with patch(
        "fleetor.harness.common.backend.base.estimate_input_tokens",
        return_value=2560,
    ):
        assert sub._should_trigger_ares_0330_summary() is True


def test_current_summary_pending_native_return_is_tool_first():
    harness, _ = _new_harness()
    name, sub = _spawn(harness, id_prefix="native-spawn")
    sub._summary_triggered = True
    memo = "BEST_LEAD: Paris\nEVIDENCE: capital of France [1]"

    request = harness.add_llm_output(_response([
        ("search", {"query": "must not run before return"}),
        ("return", {"message": memo}),
    ], id_prefix="native-return"), agent_id=name)

    assert request is None
    assert sub.completed
    assert harness.branch_returns[name] == memo
    returned = [
        message for message in _tool_messages(harness)
        if message.get("tool_call_id") == "native-spawn-0"
    ]
    assert returned
    assert memo in returned[-1]["content"]


def test_current_summary_pending_search_uses_bounded_fallback():
    harness, _ = _new_harness()
    name, sub = _spawn(harness, id_prefix="fallback-spawn")
    evidence = "[Search Results]\nParis is the capital of France [1]."
    sub.agent.add_observation(
        evidence,
        role="tool",
        name="search",
        tool_call_id="prior-search",
    )
    sub._summary_triggered = True

    request = harness.add_llm_output(_response([
        ("search", {"query": "search again"}),
    ], id_prefix="summary-search"), agent_id=name)

    assert request is None
    assert sub.completed
    handoff = harness.branch_returns[name]
    assert evidence in handoff
    assert "summary response attempted another research tool" in handoff
    assert len(handoff) <= DEEPSEARCH_HANDOFF_MAX_CHARS


def test_current_all_handoffs_are_bounded_and_fallback_prefers_tools():
    harness, _ = _new_harness()
    name, _ = _spawn(harness, id_prefix="bound-spawn")
    long_return = "HEAD\n" + ("x" * 6000) + "\nTAIL"
    harness.add_llm_output(_response([
        ("return", {"message": long_return}),
    ], id_prefix="bound-return"), agent_id=name)
    bounded = harness.branch_returns[name]
    assert len(bounded) <= DEEPSEARCH_HANDOFF_MAX_CHARS
    assert "HEAD" in bounded
    assert "TAIL" in bounded
    assert DEEPSEARCH_TRUNCATION_MARKER.strip() in bounded

    fallback_harness, _ = _new_harness()
    fallback_name, fallback_sub = _spawn(
        fallback_harness, id_prefix="error-spawn"
    )
    search_evidence = "[Search Results]\n" + ("S" * 5000) + " [11]"
    open_evidence = "[Open Page]\n" + ("O" * 5000) + " [12]"
    fallback_sub.agent.add_observation(
        search_evidence,
        role="tool",
        name="search",
        tool_call_id="evidence-search",
    )
    fallback_sub.agent.add_observation(
        open_evidence,
        role="tool",
        name="open_page",
        tool_call_id="evidence-open",
    )
    fallback_sub.handle_llm_error("context window exhausted")
    fallback = fallback_harness.branch_returns[fallback_name]
    assert len(fallback) <= DEEPSEARCH_HANDOFF_MAX_CHARS
    assert "[Search Results]" in fallback
    assert "[Open Page]" in fallback
    assert "context window exhausted" in fallback
    assert "<ASSIGNED_TASK>" not in fallback


def test_current_main_is_coordinator_only_at_schema_harness_and_adapter():
    marker = "MAIN_TOOL_REJECTED:NOT_ADVERTISED"

    visible, _ = _new_harness()
    assert _tool_names(visible.tools_info) == ["branch", "finish"]
    assert _tool_names(
        visible.main_agent.get_llm_input()["tools"]
    ) == ["branch", "finish"]
    system_prompt = visible.main_agent.get_llm_input()["messages"][0]["content"]
    assert "pure coordinator" in system_prompt
    assert "Never call" in system_prompt
    assert "search" in system_prompt and "open_page" in system_prompt

    # Native hallucinations, including unknown names, never reach the env.
    for name, arguments in [
        ("search", {"query": "must not execute"}),
        ("open_page", {"docid": "1"}),
        ("unknown_tool", {}),
    ]:
        harness, _ = _new_harness()
        request = harness.add_llm_output(_response(
            [(name, arguments)], id_prefix=f"reject-{name}"
        ))
        assert request is None
        assert harness.schedule_status == ScheduleStatus.WAITING
        assert harness._pending_tool_call_id is None
        rejected = _tool_messages(harness, marker)
        assert len(rejected) == 1
        assert rejected[0]["tool_call_id"] == f"reject-{name}-0"

    # Content-form fallback calls pass through the same execution allowlist.
    text_harness, _ = _new_harness()
    content = (
        '<tool_call>{"name":"search","arguments":{"query":"x"}}</tool_call>\n'
        '<tool_call>{"name":"open_page","arguments":{"docid":"1"}}</tool_call>'
    )
    text_request = text_harness.add_llm_output(_response(content=content))
    assert text_request is None
    assert text_harness.schedule_status == ScheduleStatus.WAITING
    assert sum(
        marker in str(message.get("content", ""))
        for message in text_harness.main_agent.get_llm_input()["messages"]
    ) == 2

    # Invalid calls are rejected individually while an allowed branch survives.
    mixed_branch, _ = _new_harness()
    branch_request = mixed_branch.add_llm_output(_response([
        ("search", {"query": "hidden"}),
        ("open_page", {"docid": "hidden"}),
        ("branch", {
            "description": "verify one clue",
            "instruction": "Find direct evidence and return it.",
        }),
    ], id_prefix="mixed-branch"))
    assert branch_request is None
    assert len(mixed_branch.active_branches) == 1
    rejected_ids = [
        message.get("tool_call_id")
        for message in _tool_messages(mixed_branch, marker)
    ]
    assert rejected_ids.count("mixed-branch-0") == 1
    assert rejected_ids.count("mixed-branch-1") == 1

    # The same filtering preserves an allowed finish regardless of call order.
    for calls, hidden_id, finish_id in [
        ([
            ("search", {"query": "hidden"}),
            ("finish", {"answer": "Paris", "explanation": "Evidence [1]."}),
        ], "mixed-finish-a-0", "mixed-finish-a-1"),
        ([
            ("finish", {"answer": "Paris", "explanation": "Evidence [1]."}),
            ("open_page", {"docid": "hidden"}),
        ], "mixed-finish-b-1", "mixed-finish-b-0"),
    ]:
        prefix = "mixed-finish-a" if calls[0][0] == "search" else "mixed-finish-b"
        mixed_finish, _ = _new_harness()
        request = mixed_finish.add_llm_output(_response(calls, id_prefix=prefix))
        assert isinstance(request, ToolsRequest)
        assert [call.tool_name for call in request.tool_calls] == ["finish"]
        rejected = _tool_messages(mixed_finish, marker)
        assert [message.get("tool_call_id") for message in rejected] == [
            hidden_id
        ]
        assert mixed_finish._pending_tool_call_id == finish_id

    # Adapter defense-in-depth blocks a leaked Main request before env.step.
    adapter = FleetorDeepSearchAdapter(FleetorDeepSearchEnvConfig(
        task_file="",
        workflow="search_branch",
    ))
    try:
        adapter.env.step = MagicMock(
            return_value=("must not run", 0.0, False, {})
        )
        results = adapter.step([
            ToolCall(
                tool_name="search",
                arguments={"query": "leaked"},
                agent_id="main",
            ),
        ])
        assert len(results) == 1
        assert marker in results[0].observation
        adapter.env.step.assert_not_called()

        # SubAgents retain search/open execution through the same adapter.
        sub_results = adapter.step([
            ToolCall(
                tool_name="search",
                arguments={"query": "sub research"},
                agent_id="#0-sub",
            ),
        ])
        assert len(sub_results) == 1
        adapter.env.step.assert_called_once()
    finally:
        adapter.close()

    # Single remains a research agent because its advertised schema includes search.
    single_adapter = FleetorDeepSearchAdapter(FleetorDeepSearchEnvConfig(
        task_file="",
        workflow="search_single",
    ))
    try:
        single_adapter.env.step = MagicMock(
            return_value=("single search result", 0.0, False, {})
        )
        single_results = single_adapter.step([
            ToolCall(
                tool_name="search",
                arguments={"query": "single research"},
                agent_id="main",
            ),
        ])
        assert len(single_results) == 1
        single_adapter.env.step.assert_called_once()
    finally:
        single_adapter.close()


_SMOKE_TESTS = [
    test_retained_single_uses_legacy_5293_prompt,
    test_current_deepsearch_wiring_and_fail_fast,
    test_current_env_schema_prompt_and_copy_isolation,
    test_current_subagent_profile_and_tools,
    test_current_summary_threshold_uses_only_input_headroom,
    test_current_summary_pending_native_return_is_tool_first,
    test_current_summary_pending_search_uses_bounded_fallback,
    test_current_all_handoffs_are_bounded_and_fallback_prefers_tools,
    test_current_main_is_coordinator_only_at_schema_harness_and_adapter,
]


def main():
    for test in _SMOKE_TESTS:
        test()
        print(f"PASS {test.__name__}")


if __name__ == "__main__":
    main()
