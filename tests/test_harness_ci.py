"""CI test suite for Fleetor harness core logic.

Tests tool_call_id matching, multi-tool-call execution, serialization,
context alignment (train/eval consistency), and error handling.

Usage:
    # Run all CI tests (no GPU / network required for most tests)
    uv run pytest tests/test_harness_ci.py -v

    # Run only tool_call_id tests
    uv run pytest tests/test_harness_ci.py -k "tool_call_id"

    # Run context alignment tests (requires tokenizer)
    uv run pytest tests/test_harness_ci.py -k "alignment" --model /path/to/Qwen3-8B
"""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from fleetor.harness.branch import ares_0330_prompts
from fleetor.harness.branch.branch_config import BranchHarnessConfig
from fleetor.harness.branch.branch_harness import BranchHarness
from fleetor.harness.common.base import EnvResult, ScheduleStatus, ToolCall, ToolsRequest
from fleetor.harness.common.backend.base import ParsedLLMOutput


# =============================================================================
# Fixtures
# =============================================================================

SEARCH_TOOLS_INFO = [
    {
        "type": "function",
        "function": {
            "name": "branch",
            "description": "Create a sub-agent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "description": {"type": "string"},
                    "prompt": {"type": "string"},
                },
                "required": ["description", "prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Submit final answer.",
            "parameters": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        },
    },
]

SUB_AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Web search.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "topk": {"type": "integer"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_page",
            "description": "Open a search result by docid or a URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "docid": {"type": "string"},
                    "url": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "return",
            "description": "Return findings.",
            "parameters": {
                "type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"],
            },
        },
    },
]


@pytest.fixture
def chat_api_harness():
    """Generic code-branch harness with ChatAPI backend."""
    config = BranchHarnessConfig(
        ares_0330_strict=False,
        backend_type="chat_api",
        model="test-model",
        base_url="http://fake",
        workflow="code_branch",
        max_main_turn=5,
        branch_max_turn=10,
        branch_max_tokens=16384,
        max_subagent=4,
        max_tokens=32768,
        max_seq_len=40960,
        train_sub_agent=False,
        train_agent_type="main",
        sub_agent_loss_weight=0.0,
        enable_thinking=False,
        enable_summary=False,
        orchestrator_only_plan=True,
    )
    harness = BranchHarness(config)
    prompt = {
        "observation": "What is the capital of France?",
        "system_prompt": "You are a research coordinator.",
        "sub_agent_tools_info": SUB_AGENT_TOOLS,
    }
    harness.reset(prompt=prompt, tokenizer=None, tools_info=SEARCH_TOOLS_INFO)
    return harness


@pytest.fixture
def ares_0330_harness():
    """BranchHarness using the strict ARES multi_agent_0330 contract."""
    config = BranchHarnessConfig(
        ares_0330_strict=True,
        backend_type="chat_api",
        model="test-model",
        base_url="http://fake",
        workflow="search_branch",
        max_tokens=32768,
        max_seq_len=131072,
        max_session=5,
        enable_thinking=False,
        orchestrator_only_plan=True,
    )
    harness = BranchHarness(config)
    prompt = {
        "observation": "What is the capital of France?",
        "system_prompt": "You are a research coordinator.",
        "sub_agent_tools_info": SUB_AGENT_TOOLS,
    }
    harness.reset(
        prompt=prompt,
        tokenizer=None,
        tools_info=SEARCH_TOOLS_INFO,
    )
    return harness


def _make_llm_response_with_tool_calls(tool_calls_data: List[Dict], content: str = "") -> Dict:
    """Create a mock litellm ModelResponse with tool_calls.

    The mock behaves like a litellm ModelResponse:
    - Has .choices[0].message.content and .choices[0].message.tool_calls
    - .get(key) returns None for unknown keys (matches dict-like access in harness)
    """
    mock_response = MagicMock()
    # Make .get() behave like a dict (return None for missing keys)
    mock_response.get = lambda key, default=None: default
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message = MagicMock()
    mock_response.choices[0].message.content = content

    mock_tool_calls = []
    for tc in tool_calls_data:
        mock_tc = MagicMock()
        mock_tc.id = tc["id"]
        mock_tc.type = "function"
        mock_tc.function = MagicMock()
        mock_tc.function.name = tc["name"]
        mock_tc.function.arguments = json.dumps(tc["arguments"])
        # Support model_dump for serialization
        mock_tc.model_dump = MagicMock(return_value={
            "id": tc["id"],
            "type": "function",
            "function": {
                "name": tc["name"],
                "arguments": json.dumps(tc["arguments"]),
            },
        })
        mock_tool_calls.append(mock_tc)

    mock_response.choices[0].message.tool_calls = mock_tool_calls if mock_tool_calls else None
    return mock_response


# =============================================================================
# Test 1: tool_call_id matching
# =============================================================================

class TestToolCallIdMatching:
    """Verify that tool response messages have correct tool_call_ids."""

    def test_main_agent_branch_tool_call_id(self, chat_api_harness):
        """Main agent calls branch → branch result should have matching tool_call_id."""
        harness = chat_api_harness

        # Simulate LLM response with a branch call
        llm_response = _make_llm_response_with_tool_calls([
            {
                "id": "call_branch_fixture",
                "name": "branch",
                "arguments": {
                    "description": "Search for answer",
                    "prompt": "Find the capital of France",
                },
            }
        ], content="Let me search for this.")

        # Feed to harness
        tool_request = harness.add_llm_output(llm_response)

        # Branch was created (no env tool_request returned)
        assert tool_request is None

        # Sub-agent should be active
        active = harness.get_active_agents()
        assert len(active) > 0
        sub_agent_name = active[0]

        # Now simulate sub-agent calling return
        sub_input = harness.get_llm_input(agent_id=sub_agent_name)
        assert sub_input is not None

        # Sub-agent returns
        sub_response = _make_llm_response_with_tool_calls([
            {
                "id": "call_sub_001",
                "name": "return",
                "arguments": {"message": "The capital of France is Paris."},
            }
        ])
        harness.add_llm_output(sub_response, agent_id=sub_agent_name)

        # Get trajectory and check tool_call_id in branch result message
        traj = harness.get_trajectory()
        messages = traj["messages"]

        # Find tool messages after the branch call
        for i, msg in enumerate(messages):
            if msg.get("role") == "tool" and "capital of France is Paris" in msg.get("content", ""):
                assert msg["tool_call_id"] == "call_branch_fixture", (
                    f"Expected tool_call_id='call_branch_fixture', got '{msg['tool_call_id']}'"
                )
                break
        else:
            # If no branch result found, check if the branch was properly tracked
            tool_msgs = [m for m in messages if m.get("role") == "tool"]
            pytest.fail(
                f"Branch result message not found. Tool messages: "
                f"{[m.get('content', '')[:50] for m in tool_msgs]}"
            )

    def test_main_agent_finish_tool_call_id(self, chat_api_harness):
        """Main agent calls finish → tool response should have matching tool_call_id."""
        harness = chat_api_harness

        # Simulate LLM calling finish directly
        llm_response = _make_llm_response_with_tool_calls([
            {
                "id": "call_finish_789",
                "name": "finish",
                "arguments": {"answer": "Paris"},
            }
        ], content="The answer is Paris.")

        tool_request = harness.add_llm_output(llm_response)

        # Should produce a tool request for env
        assert tool_request is not None
        assert tool_request.tool_calls[0].tool_name == "finish"

        # Now feed env result back
        env_result = EnvResult(observation="Task finished.", reward=1.0, done=True)
        harness.add_env_output(env_result, agent_id="main")

        # Check trajectory
        traj = harness.get_trajectory()
        messages = traj["messages"]

        # Find tool response for finish
        for msg in messages:
            if msg.get("role") == "tool" and "Task finished" in msg.get("content", ""):
                assert msg["tool_call_id"] == "call_finish_789"
                break
        else:
            pytest.fail("Finish tool response not found in trajectory")


# =============================================================================
# Test 2: Multi-tool-calls in sub-agent
# =============================================================================

class TestMultiToolCalls:
    """Verify that sub-agents properly handle multiple tool_calls in one response."""

    def test_sub_agent_multiple_tool_calls(self, chat_api_harness):
        """Sub-agent produces 2 tool_calls → both should be executed."""
        harness = chat_api_harness

        # Main agent spawns a branch
        llm_response = _make_llm_response_with_tool_calls([
            {
                "id": "call_branch_001",
                "name": "branch",
                "arguments": {"description": "Searcher", "prompt": "Find info"},
            }
        ])
        harness.add_llm_output(llm_response)

        # Get sub-agent
        active = harness.get_active_agents()
        assert len(active) > 0
        sub_name = active[0]

        # Sub-agent produces TWO tool_calls in one response
        sub_response = _make_llm_response_with_tool_calls([
            {
                "id": "call_search_AAA",
                "name": "search",
                "arguments": {"query": "capital of France"},
            },
            {
                "id": "call_open_BBB",
                "name": "open_page",
                "arguments": {"url": "https://example.com"},
            },
        ], content="Let me search and open the page.")

        tool_request = harness.add_llm_output(sub_response, agent_id=sub_name)

        # Should have 2 tool_calls
        assert tool_request is not None
        assert len(tool_request.tool_calls) == 2
        assert tool_request.tool_calls[0].tool_name == "search"
        assert tool_request.tool_calls[1].tool_name == "open_page"

        # Feed 2 env results back
        result_1 = EnvResult(observation="Search result: Paris is the capital.")
        result_2 = EnvResult(observation="Open-page result: Confirmed Paris.")

        harness.add_env_output(result_1, agent_id=sub_name)
        harness.add_env_output(result_2, agent_id=sub_name)

        # Sub-agent should now be in WAITING state (ready for next LLM call)
        sub_agent = harness.sub_agents[sub_name]
        assert sub_agent.schedule_status == ScheduleStatus.WAITING

        # Verify the sub-agent's internal state has correct tool_call_ids
        # Get sub-agent trajectory
        sub_traj = sub_agent.backend.get_trajectory(sub_agent.state)
        sub_msgs = sub_traj["messages"]

        # Find tool response messages
        tool_msgs = [m for m in sub_msgs if m.get("role") == "tool"]
        assert len(tool_msgs) >= 2, f"Expected at least 2 tool messages, got {len(tool_msgs)}"

        # Check IDs match
        search_tool_msg = next(
            (m for m in tool_msgs if "Search result" in m.get("content", "")), None
        )
        open_page_tool_msg = next(
            (m for m in tool_msgs if "Open-page result" in m.get("content", "")), None
        )

        if search_tool_msg:
            assert search_tool_msg["tool_call_id"] == "call_search_AAA", (
                f"Search tool_call_id mismatch: {search_tool_msg['tool_call_id']}"
            )
        if open_page_tool_msg:
            assert open_page_tool_msg["tool_call_id"] == "call_open_BBB", (
                f"Open-page tool_call_id mismatch: {open_page_tool_msg['tool_call_id']}"
            )


# =============================================================================
# Test 3: Tool calls serialization
# =============================================================================

class TestToolCallsSerialization:
    """Verify that tool_calls in trajectories are JSON-serializable dicts."""

    def test_trajectory_tool_calls_are_dicts(self, chat_api_harness):
        """get_trajectory() should have dict-based tool_calls, not litellm objects."""
        harness = chat_api_harness

        # Feed a response with tool_calls
        llm_response = _make_llm_response_with_tool_calls([
            {
                "id": "call_ser_001",
                "name": "finish",
                "arguments": {"answer": "test"},
            }
        ], content="Done.")

        harness.add_llm_output(llm_response)

        # Get trajectory
        traj = harness.get_trajectory()
        messages = traj["messages"]

        # Find assistant message with tool_calls
        for msg in messages:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                tcs = msg["tool_calls"]
                assert isinstance(tcs, list)
                for tc in tcs:
                    assert isinstance(tc, dict), (
                        f"tool_call should be dict, got {type(tc)}: {tc}"
                    )
                    # Should be JSON-serializable
                    json.dumps(tc)  # Will raise if not serializable
                    # Should have proper structure
                    assert "id" in tc
                    assert "function" in tc
                break
        else:
            pytest.fail("No assistant message with tool_calls found")


# =============================================================================
# Test 4 & 5: Context alignment (train/eval)
# =============================================================================

@pytest.fixture
def model_path(request):
    """Get model path from command line or skip."""
    path = request.config.getoption("--model", default=None)
    if not path:
        pytest.skip("pass --model with a local Qwen3 tokenizer directory")
    return path


class TestContextAlignment:
    """Verify chat_api and vllm_tensor backends produce aligned context."""

    def _create_harness_pair(self, model_path: str, workflow: str):
        """Create chat_api + vllm_tensor harness pair."""
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)

        base_config = dict(
            workflow=workflow,
            max_main_turn=5,
            branch_max_turn=10,
            branch_max_tokens=16384,
            max_tokens=32768,
            max_seq_len=40960,
            orchestrator_only_plan=True,
            enable_thinking=False,
            enable_summary=False,
        )

        config_api = BranchHarnessConfig(**base_config, backend_type="chat_api", model="test", base_url="")
        config_tensor = BranchHarnessConfig(**base_config, backend_type="vllm_tensor")

        harness_api = BranchHarness(config_api)
        harness_tensor = BranchHarness(config_tensor)

        return harness_api, harness_tensor, tokenizer

    def _run_alignment_check(self, model_path, workflow, observation, system_prompt):
        """Run alignment check for a given workflow."""
        from fleetor.harness.common.branch_utils import format_message_to_append

        harness_api, harness_tensor, tokenizer = self._create_harness_pair(model_path, workflow)

        prompt = {
            "observation": observation,
            "system_prompt": system_prompt,
            "sub_agent_tools_info": SUB_AGENT_TOOLS,
        }
        harness_api.reset(prompt=prompt, tokenizer=None, tools_info=SEARCH_TOOLS_INFO)
        harness_tensor.reset(prompt=prompt, tokenizer=tokenizer, tools_info=SEARCH_TOOLS_INFO)

        # Get initial LLM input from both
        input_api = harness_api.get_llm_input()
        input_tensor = harness_tensor.get_llm_input()

        assert input_api is not None
        assert input_tensor is not None

        # Render API messages with tokenizer
        messages = input_api["messages"]
        tools = input_api.get("tools")

        try:
            rendered = tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=False, add_generation_prompt=True,
            )

        # Decode tensor
        token_ids = input_tensor["input_ids"].squeeze(0)
        decoded = tokenizer.decode(token_ids.tolist(), skip_special_tokens=False)

        assert rendered == decoded, (
            f"Context alignment FAILED for {workflow}:\n"
            f"API rendered ({len(rendered)} chars) != Tensor decoded ({len(decoded)} chars)\n"
            f"First diff at char {next((i for i,(a,b) in enumerate(zip(rendered,decoded)) if a!=b), 'END')}"
        )

    def test_context_alignment_deepsearch(self, model_path):
        """Chat API and vLLM tensor produce identical initial context for search_branch."""
        self._run_alignment_check(
            model_path,
            workflow="search_branch",
            observation="What is the name of the first album by the band?",
            system_prompt="You are a deep research coordinator.",
        )

    def test_context_alignment_swe(self, model_path):
        """Chat API and vLLM tensor produce identical initial context for code_branch."""
        self._run_alignment_check(
            model_path,
            workflow="code_branch",
            observation="Fix the bug in numberformat.py.",
            system_prompt="You are a COORDINATOR managing coding agents.",
        )


# =============================================================================
# Test 6: Error injection on malformed tool call
# =============================================================================

class TestErrorInjection:
    """Verify error handling when model produces malformed tool calls."""

    def test_malformed_tool_call_injects_error(self, chat_api_harness):
        """Model outputs <tool_call> without </tool_call> → error injected."""
        harness = chat_api_harness

        # Simulate a malformed response (has <tool_call> tag but regex fails)
        # We need to bypass the litellm structured parsing and simulate text-only output
        # In ChatAPI mode, if the response has no structured tool_calls but has <tool_call> in text:
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message = MagicMock()
        mock_response.choices[0].message.content = (
            'I will search for this.\n<tool_call>\n{"name": "branch", "arguments": '
            '{"description": "test", "prompt": "test"}}'
            # NOTE: missing </tool_call>
        )
        mock_response.choices[0].message.tool_calls = None  # No structured tool_calls

        # Feed to harness
        tool_request = harness.add_llm_output(mock_response)

        # Should NOT produce a tool request (error was injected instead)
        assert tool_request is None

        # Harness should be in WAITING state (ready for retry)
        assert harness._status == ScheduleStatus.WAITING

        # Check that error message was injected into trajectory
        traj = harness.get_trajectory()
        messages = traj["messages"]
        last_tool_msg = None
        for msg in reversed(messages):
            if msg.get("role") == "tool":
                last_tool_msg = msg
                break

        assert last_tool_msg is not None
        assert "ERROR" in last_tool_msg["content"]
        assert "format invalid" in last_tool_msg["content"] or "closing </tool_call>" in last_tool_msg["content"]

    def test_plain_text_no_tool_call_injects_error(self, chat_api_harness):
        """Model outputs plain text without any tool call attempt → error injected."""
        harness = chat_api_harness

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message = MagicMock()
        mock_response.choices[0].message.content = "I think the answer might be Paris."
        mock_response.choices[0].message.tool_calls = None

        tool_request = harness.add_llm_output(mock_response)
        assert tool_request is None
        assert harness._status == ScheduleStatus.WAITING

        traj = harness.get_trajectory()
        messages = traj["messages"]
        last_tool_msg = next(
            (m for m in reversed(messages) if m.get("role") == "tool"), None
        )
        assert last_tool_msg is not None
        assert "ERROR" in last_tool_msg["content"]
        assert "must call a tool" in last_tool_msg["content"]


# =============================================================================
# Test 7: Branch call_id tracking
# =============================================================================

class TestBranchCallIdTracking:
    """Verify branch tool_call_ids are preserved through the full lifecycle."""

    def test_branch_spawn_and_return_preserves_id(self, chat_api_harness):
        """Branch call → sub-agent work → return → tool response has original call_id."""
        harness = chat_api_harness
        branch_call_id = "call_unique_branch_XYZ123"

        # Main spawns branch
        llm_response = _make_llm_response_with_tool_calls([
            {
                "id": branch_call_id,
                "name": "branch",
                "arguments": {"description": "Research", "prompt": "Do research"},
            }
        ])
        harness.add_llm_output(llm_response)

        # Get sub-agent
        active = harness.get_active_agents()
        sub_name = active[0]

        # Sub-agent does work (search)
        sub_resp = _make_llm_response_with_tool_calls([
            {"id": "call_sub_search", "name": "search", "arguments": {"query": ["test"]}}
        ])
        tool_req = harness.add_llm_output(sub_resp, agent_id=sub_name)
        assert tool_req is not None

        # Env returns search result
        harness.add_env_output(EnvResult(observation="Found: answer is X"), agent_id=sub_name)

        # Sub-agent returns
        return_resp = _make_llm_response_with_tool_calls([
            {"id": "call_sub_return", "name": "return", "arguments": {"message": "Answer is X"}}
        ])
        harness.add_llm_output(return_resp, agent_id=sub_name)

        # Main agent should now have the branch result
        # Check trajectory for the branch result message
        traj = harness.get_trajectory()
        messages = traj["messages"]

        # Find the tool message containing branch result
        branch_result_msg = None
        for msg in messages:
            if (msg.get("role") == "tool" and
                "Answer is X" in msg.get("content", "")):
                branch_result_msg = msg
                break

        assert branch_result_msg is not None, "Branch result not found in trajectory"
        assert branch_result_msg["tool_call_id"] == branch_call_id, (
            f"Expected '{branch_call_id}', got '{branch_result_msg['tool_call_id']}'"
        )


# =============================================================================
# Test 8: ARES episode-level environment termination
# =============================================================================

class TestAresEnvironmentDonePropagation:
    """Verify that one terminal branch result closes the shared episode."""

    def test_subagent_done_finishes_episode_and_cancels_siblings(
        self, chat_api_harness
    ):
        harness = chat_api_harness

        # Main launches two branches in one parallel batch.
        llm_response = _make_llm_response_with_tool_calls([
            {
                "id": "call_branch_terminal",
                "name": "branch",
                "arguments": {
                    "description": "Terminal branch",
                    "prompt": "Trigger environment completion",
                },
            },
            {
                "id": "call_branch_sibling",
                "name": "branch",
                "arguments": {
                    "description": "Sibling branch",
                    "prompt": "Continue researching",
                },
            },
        ])
        assert harness.add_llm_output(llm_response) is None

        terminal_agent, sibling_agent = harness.get_active_agents()

        # Only the first branch starts work before the shared environment ends.
        sub_response = _make_llm_response_with_tool_calls([
            {
                "id": "call_terminal_search",
                "name": "search",
                "arguments": {"query": "terminal condition"},
            }
        ])
        tool_request = harness.add_llm_output(
            sub_response, agent_id=terminal_agent
        )
        assert tool_request is not None

        harness.add_env_output(
            EnvResult(
                observation="Global budget exhausted",
                done=True,
                info={"finish_reason": "max_steps"},
            ),
            agent_id=terminal_agent,
        )

        assert harness.is_finished()
        assert harness.schedule_status == ScheduleStatus.FINISHED
        assert all(agent.completed for agent in harness.sub_agents.values())

        metrics = harness.get_eval_metrics()
        assert metrics["environment_done_source"] == terminal_agent
        assert metrics["cancelled_sub_agents"] == 1
        assert metrics["unexecuted_sub_agents"] == 1
        assert metrics["max_parallel_branches"] == 2
        assert metrics["sub_agent_success_rate"] == pytest.approx(0.5)

        # ARES preserves both the terminal handoff and cancelled branch returns
        # in the main trajectory before marking the episode finished.
        main_messages = harness.state.messages
        assert any(
            "Terminal branch" in message.get("content", "")
            and "[Stopped: max_steps]" in message.get("content", "")
            for message in main_messages
        )
        assert any(
            "Sibling branch" in message.get("content", "")
            and "environment finished in" in message.get("content", "")
            for message in main_messages
        )

        # A result already in flight must not mutate a finalized sibling.
        sibling_message_count = len(harness.sub_agents[sibling_agent].state.messages)
        harness.add_env_output(
            EnvResult(observation="late async result"),
            agent_id=sibling_agent,
        )
        assert (
            len(harness.sub_agents[sibling_agent].state.messages)
            == sibling_message_count
        )


# =============================================================================
# Test 9: strict ARES multi_agent_0330 compatibility
# =============================================================================

class TestStrictAres0330Compatibility:
    PROMPT_SHA256 = {
        "BRANCH_MESSAGE_CODE": (
            "a4dbd041eb1b9ff5b92207658e2e491b2d6a1c46b2ec5428fcaa50b798b11c62"
        ),
        "BRANCH_SYSTEM_CODE": (
            "e0decce3c024fb51e5ca98daa3b5a47b49b003ac6921c27d8bed9bd54b843158"
        ),
        "SUMMARY_PROMPT_CODE": (
            "e8c26c283932d539ba46c6212ef79b1b6660690da39c8d2b7c94282cea8acca3"
        ),
    }

    def test_code_prompts_match_0330_hashes(self):
        for name, expected in self.PROMPT_SHA256.items():
            value = getattr(ares_0330_prompts, name)
            assert hashlib.sha256(value.encode()).hexdigest() == expected

    def test_fifo_single_tool_done_summary_and_queue_cancel(
        self, ares_0330_harness
    ):
        harness = ares_0330_harness
        branches = _make_llm_response_with_tool_calls([
            {
                "id": "call_branch_one",
                "name": "branch",
                "arguments": {"description": "one", "prompt": "first"},
            },
            {
                "id": "call_branch_two",
                "name": "branch",
                "arguments": {"description": "two", "prompt": "second"},
            },
            {
                "id": "call_branch_three",
                "name": "branch",
                "arguments": {"description": "three", "prompt": "third"},
            },
        ])
        assert harness.add_llm_output(branches) is None
        assert harness.get_active_agents() == ["#0-one"]
        assert harness.subagent_queue == ["#1-two", "#2-three"]

        active = harness.active_branch
        multi_tool = _make_llm_response_with_tool_calls([
            {
                "id": "call_search",
                "name": "search",
                "arguments": {"query": "target"},
            },
            {
                "id": "call_open",
                "name": "open_page",
                "arguments": {"docid": "doc-1"},
            },
        ])
        request = harness.add_llm_output(multi_tool, agent_id=active)
        assert request is not None
        assert len(request.tool_calls) == 1
        assert request.tool_calls[0].tool_name == "search"

        harness.add_env_output(
            EnvResult(observation="terminal observation", done=True),
            agent_id=active,
        )
        assert not harness.is_finished()
        assert harness.get_active_agents() == [active]
        assert (
            harness.sub_agents[active].state.messages[-1]["content"]
            == "The environment has been finished. Please use the return "
               "tool to return the result."
        )

        summary = _make_llm_response_with_tool_calls(
            [], content="terminal summary"
        )
        harness.add_llm_output(summary, agent_id=active)

        assert harness.is_finished()
        assert harness.schedule_status == ScheduleStatus.FINISHED
        assert harness.sub_agents[active].completed
        assert not harness.sub_agents["#1-two"].completed
        assert not harness.sub_agents["#2-three"].completed

        metrics = harness.get_eval_metrics()
        assert metrics["max_queue_depth"] == 3
        assert metrics["max_parallel_branches"] == 1
        assert metrics["unexecuted_sub_agents"] == 2
        assert metrics["cancelled_sub_agents"] == 2
        assert metrics["sub_agent_success_rate"] == pytest.approx(1 / 3)

        contents = [
            message.get("content", "") for message in harness.state.messages
        ]
        assert any(
            "Branch '#0-one' (one) returned:\nterminal summary" in content
            for content in contents
        )
        assert any(
            "cancelled before execution: #1-two, #2-three" in content
            for content in contents
        )

    def test_main_plain_text_requests_retry(self, ares_0330_harness):
        response = _make_llm_response_with_tool_calls(
            [], content="plain main response"
        )
        request = ares_0330_harness.add_llm_output(response)
        assert request is None
        assert ares_0330_harness.schedule_status == ScheduleStatus.WAITING
        feedback = ares_0330_harness.state.messages[-1]
        assert feedback["role"] == "user"
        assert "must call a tool" in feedback["content"]

    def test_subagent_plain_text_requests_retry(self, ares_0330_harness):
        branch = _make_llm_response_with_tool_calls([
            {
                "id": "call_branch",
                "name": "branch",
                "arguments": {"description": "worker", "prompt": "work"},
            }
        ])
        ares_0330_harness.add_llm_output(branch)
        active = ares_0330_harness.active_branch

        response = _make_llm_response_with_tool_calls(
            [], content="plain branch response"
        )
        request = ares_0330_harness.add_llm_output(
            response, agent_id=active
        )
        assert request is None
        assert ares_0330_harness.schedule_status == ScheduleStatus.WAITING
        feedback = ares_0330_harness.sub_agents[active].state.messages[-1]
        assert feedback["role"] == "user"
        assert "must call a tool" in feedback["content"]
