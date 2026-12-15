"""ChatAPIBackend — pure message-level backend for API debugging.

No tokenizer or torch dependency. Uses LiteLLM Chat Completions format.
Tool calls are extracted from structured response objects (not regex).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from fleetor.harness.common.backend.base import (
    AgentState,
    LLMBackend,
    MessageResponseState,
    ParsedLLMOutput,
    estimate_input_tokens,
    TOKEN_ESTIMATE_MARGIN,
    MIN_OUTPUT_TOKENS,
)
from fleetor.harness.common.branch_utils import (
    extract_all_fn_calls,
    extract_memory_update,
    extract_think_block,
    extract_xml_fn_calls,
    rebuild_xml_fn_call,
)

logger = logging.getLogger(__name__)


class ChatAPIBackend(LLMBackend):
    """Backend for Chat Completions API debugging.

    This backend:
    - Maintains conversation as a list of message dicts
    - Builds requests compatible with LiteLLM/OpenAI Chat Completions
    - Extracts tool calls from structured response.tool_calls
    - Produces message-level trajectories for logging/eval
    - Has ZERO dependency on tokenizer or torch
    """

    def __init__(
        self,
        model: str = "openai/qwen-72b",
        base_url: Optional[str] = None,
        enable_xml_tool_fallback: bool = False,
        tool_call_format: str = "native",
    ):
        self.model = model
        self.base_url = base_url
        # When True, recover R2E-Gym-style `<function=...>` tool calls from the
        # assistant content when native function-calling returns nothing. Off by
        # default so the native-FC path is byte-for-byte unchanged.
        self.enable_xml_tool_fallback = enable_xml_tool_fallback
        # "native"  : native function-calling (send tools schema, parse tool_calls).
        # "xml"     : R2E-Gym XML mode — do NOT send native tools; the model emits
        #             `<function=...>` text which is parsed as the primary path and
        #             the assistant turn is rebuilt as canonical XML in history.
        self.tool_call_format = tool_call_format

    @property
    def requires_tokenizer(self) -> bool:
        return False

    def init_state(self) -> AgentState:
        """Create fresh state with message-based response."""
        state = AgentState()
        state.response_state = MessageResponseState()
        return state

    def encode_initial_prompt(
        self,
        chat: List[Dict],
        tools_info: List[Dict],
        tokenizer: Any = None,
        enable_thinking: bool = False,
    ) -> Any:
        """Store initial messages directly (no encoding needed).

        Returns the initial messages list as prompt_state.
        """
        # Store tools_info in prompt_state alongside messages
        return {
            "messages": list(chat),
            "tools_info": tools_info,
            "enable_thinking": enable_thinking,
        }

    def get_llm_input(
        self,
        state: AgentState,
        max_tokens: int,
        max_seq_len: int,
        agent_name: str = "main",
        **kwargs,
    ) -> Dict[str, Any]:
        """Build Chat Completions API request.

        Returns dict suitable for litellm.completion() call.
        """
        prompt_data = state.prompt_state
        rs: MessageResponseState = state.response_state

        # Build full message history: initial prompt + conversation
        messages = list(prompt_data["messages"]) + list(rs.messages)
        tools_info = prompt_data["tools_info"]

        if self.tool_call_format == "xml":
            # R2E-Gym XML mode: the tool spec lives inside the system prompt, so we
            # never send a native tools schema. We also rewrite the stored history
            # to the official XML shape on the wire (assistant content already holds
            # the canonical `<function=...>`; drop synthetic tool_calls and demote
            # tool-role observations to user messages). Storage keeps the richer
            # tool-role structure for A/B comparison with the native batch.
            return {
                "messages": self._to_xml_wire_messages(messages),
                "tools": None,
                "max_tokens": max_tokens,
                "model": self.model,
                "base_url": self.base_url,
                "enable_thinking": prompt_data.get("enable_thinking", False),
                "_agent_name": agent_name,
                "_backend": "chat_api",
            }

        return {
            "messages": messages,
            "tools": tools_info if tools_info else None,
            "max_tokens": max_tokens, #min(max_tokens, 4096),
            "model": self.model,
            "base_url": self.base_url,
            "enable_thinking": prompt_data.get("enable_thinking", False),
            "_agent_name": agent_name,
            "_backend": "chat_api",
        }

    @staticmethod
    def _to_xml_wire_messages(messages: List[Dict]) -> List[Dict]:
        """Rewrite stored messages to R2E-Gym XML history shape for the API call.

        - assistant: keep ``content`` only (canonical XML is already in content),
          drop the synthetic ``tool_calls`` we attach for trajectory id-pairing.
        - tool: demote to ``role="user"`` with content only (matches R2E-Gym
          agent.py:497, where observations are appended as user messages).
        - others (system/user): passed through unchanged.
        """
        wire: List[Dict] = []
        for m in messages:
            role = m.get("role")
            if role == "assistant":
                wire.append({"role": "assistant", "content": m.get("content", "") or ""})
            elif role == "tool":
                wire.append({"role": "user", "content": m.get("content", "") or ""})
            else:
                wire.append(m)
        return wire

    def parse_llm_output(
        self,
        llm_output: Dict[str, Any],
        state: AgentState,
    ) -> ParsedLLMOutput:
        """Parse Chat Completions response.

        Handles both:
        - Raw response object (from litellm.completion())
        - Pre-parsed dict with 'content' and 'tool_calls' keys
        """
        # Handle litellm ModelResponse object
        if hasattr(llm_output, "choices"):
            message = llm_output.choices[0].message
            text = message.content or ""
            raw_tool_calls = message.tool_calls or []
            reasoning = getattr(message, "reasoning_content", None) or ""
        # Handle pre-parsed dict
        elif "content" in llm_output or "message" in llm_output:
            msg = llm_output.get("message", llm_output)
            text = msg.get("content", "") or ""
            raw_tool_calls = msg.get("tool_calls", [])
            reasoning = msg.get("reasoning_content", "") or ""
        else:
            text = llm_output.get("text", "")
            raw_tool_calls = []
            reasoning = ""

        # R2E-Gym XML mode: text is the primary (and only) tool-call channel. Mirror
        # agent.py's non-fn-calling branch: parse the first `<function=...>` block,
        # rebuild the assistant turn as `thought\n\n<canonical xml>`, and attach a
        # synthetic tool_call (kept in trajectory for tool_call_id pairing, stripped
        # before the next request by `_to_xml_wire_messages`).
        if self.tool_call_format == "xml":
            return self._parse_xml_output(text, llm_output, state, reasoning=reasoning)

        # Convert structured tool_calls to unified format (preserving id for routing)
        tool_calls = []
        for tc in raw_tool_calls:
            if hasattr(tc, "function"):
                # litellm ToolCall object
                func_name = tc.function.name
                call_id = getattr(tc, "id", "")
                try:
                    arguments = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, TypeError):
                    arguments = {"raw": tc.function.arguments}
            elif isinstance(tc, dict):
                func = tc.get("function", {})
                func_name = func.get("name", "")
                call_id = tc.get("id", "")
                arguments = func.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except (json.JSONDecodeError, TypeError):
                        arguments = {"raw": arguments}
            else:
                continue
            tool_calls.append({"function": func_name, "arguments": arguments, "id": call_id})

        # Text fallback: some models emit `<tool_call>{json}</tool_call>` in the
        # content instead of using native function-calling. When no structured
        # tool_calls were returned, recover them from the text via the same parser
        # the vllm_tensor backend uses, so both backends behave identically.
        if not tool_calls and text and "<tool_call>" in text:
            for i, fc in enumerate(extract_all_fn_calls(text)):
                tool_calls.append({
                    "function": fc["function"],
                    "arguments": fc["arguments"],
                    "id": f"call_text_{state.new_msg_idx}_{i}",
                })
            if tool_calls:
                logger.info(
                    f"[ChatAPIBackend] recovered {len(tool_calls)} tool call(s) "
                    f"from <tool_call> text fallback"
                )

        # Second text fallback (opt-in): R2E-Gym-style `<function=NAME>` XML in the
        # content with empty native tool_calls. Mirrors R2E-Gym's Action.from_string
        # so models that default to that syntax don't waste the turn.
        if (
            self.enable_xml_tool_fallback
            and not tool_calls
            and text
            and "<function=" in text
        ):
            for i, fc in enumerate(extract_xml_fn_calls(text)):
                tool_calls.append({
                    "function": fc["function"],
                    "arguments": fc["arguments"],
                    "id": f"call_xml_{state.new_msg_idx}_{i}",
                })
            if tool_calls:
                logger.info(
                    f"[ChatAPIBackend] recovered {len(tool_calls)} tool call(s) "
                    f"from <function=...> XML text fallback"
                )

        # Build response delta (assistant message to append)
        # Serialize tool_calls to dicts so they are JSON-serializable
        assistant_msg = {"role": "assistant", "content": text}
        # Preserve the thinking-model reasoning so it (a) lands in the trajectory and
        # (b) rounds back into the next request's history (the endpoint accepts a
        # reasoning_content field on assistant messages). Thinking models return the
        # reasoning here with content often empty; dropping it loses the agent's plan.
        if reasoning:
            assistant_msg["reasoning_content"] = reasoning
        if raw_tool_calls:
            serialized_tcs = []
            for tc in raw_tool_calls:
                if hasattr(tc, "model_dump"):
                    serialized_tcs.append(tc.model_dump(exclude_none=True))
                elif isinstance(tc, dict):
                    serialized_tcs.append(tc)
                else:
                    serialized_tcs.append({
                        "id": getattr(tc, "id", ""),
                        "type": getattr(tc, "type", "function"),
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    })
            assistant_msg["tool_calls"] = serialized_tcs
        elif tool_calls:
            # Tool calls recovered from <tool_call> text fallback: attach them as
            # structured tool_calls so the follow-up tool message's tool_call_id
            # matches, keeping the message history well-formed for the next request.
            assistant_msg["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["function"],
                        "arguments": json.dumps(tc["arguments"]),
                    },
                }
                for tc in tool_calls
            ]

        return ParsedLLMOutput(
            text=text,
            tool_calls=tool_calls,
            response_delta=assistant_msg,
            raw_output=llm_output,
            memory_update=extract_memory_update(text),
            reasoning=reasoning,
        )

    def _parse_xml_output(
        self,
        text: str,
        llm_output: Dict[str, Any],
        state: AgentState,
        reasoning: str = "",
    ) -> ParsedLLMOutput:
        """Parse an XML-mode (`<function=...>`) assistant turn (R2E-Gym aligned).

        Mirrors agent.py:444+494: take the first `<function=...>` block + the
        `<think>` block, rebuild the assistant content as canonical XML, and carry
        a synthetic tool_call so the harness can route it and pair the follow-up
        tool observation by id.
        """
        tool_calls = []
        for i, fc in enumerate(extract_xml_fn_calls(text)):
            tool_calls.append({
                "function": fc["function"],
                "arguments": fc["arguments"],
                "id": f"call_xml_{state.new_msg_idx}_{i}",
            })

        if tool_calls:
            # Rebuild assistant content as `thought\n\n<canonical xml>` (agent.py:494).
            # For thinking models the reasoning arrives in the separate
            # reasoning_content field (not an inline <think> block); fold it in as
            # the thought so it survives into the XML wire history (which keeps only
            # content). Fall back to an inline <think> block if present.
            tc = tool_calls[0]
            thought = reasoning or extract_think_block(text)
            xml = rebuild_xml_fn_call(tc["function"], tc["arguments"])
            content = f"{thought}\n\n{xml}" if thought else xml
            assistant_msg = {
                "role": "assistant",
                "content": content,
                # Synthetic tool_calls: kept in trajectory for tool_call_id pairing,
                # stripped before the next request by `_to_xml_wire_messages`.
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["function"],
                            "arguments": json.dumps(tc["arguments"]),
                        },
                    }
                ],
            }
        else:
            # No parsable function call — keep the raw text so the harness can emit
            # the format-error reminder; no tool_calls to route.
            assistant_msg = {"role": "assistant", "content": text}

        return ParsedLLMOutput(
            text=text,
            tool_calls=tool_calls,
            response_delta=assistant_msg,
            raw_output=llm_output,
            memory_update=extract_memory_update(text),
            reasoning=reasoning,
        )

    def append_response(
        self,
        state: AgentState,
        parsed: ParsedLLMOutput,
    ) -> None:
        """Append assistant message to conversation."""
        rs: MessageResponseState = state.response_state
        rs.messages.append(parsed.response_delta)
        rs.raw_responses.append(parsed.raw_output)

    def append_observation(
        self,
        state: AgentState,
        observation: str,
        role: str = "tool",
        name: Optional[str] = None,
        tool_call_id: Optional[str] = None,
    ) -> None:
        """Append tool/user observation to conversation."""
        rs: MessageResponseState = state.response_state
        msg = {"role": role, "content": observation}
        if name:
            msg["name"] = name
        if role == "tool":
            msg["tool_call_id"] = tool_call_id or f"call_{state.new_msg_idx}"
        rs.messages.append(msg)

    def get_trajectory(
        self,
        state: AgentState,
        max_tokens: int = 0,
        max_seq_len: int = 0,
    ) -> Dict[str, Any]:
        """Build message-level trajectory for logging/eval."""
        prompt_data = state.prompt_state
        rs: MessageResponseState = state.response_state

        all_messages = list(prompt_data["messages"]) + list(rs.messages)

        return {
            "messages": all_messages,
            "turn_counts": state.turn_count,
            "is_finish": state.completed,
            "reward": state.reward,
        }

    def is_exceeded_max_token(
        self,
        state: AgentState,
        max_tokens: int,
        max_seq_len: int,
    ) -> bool:
        """True when the accumulated input can no longer fit a useful generation.

        Estimates the real request size (messages + tools, matching what
        get_llm_input actually sends for this tool_call_format) via the shared
        ``estimate_input_tokens`` and ends the episode once there is no room left
        for at least ``MIN_OUTPUT_TOKENS`` of completion. This is the same token
        accounting the orchestrator's max_tokens clamp uses, so the two never
        disagree about whether the context is full.
        """
        if not max_seq_len or max_seq_len <= 0:
            return False
        prompt_data = state.prompt_state or {}
        rs = state.response_state
        messages = list(prompt_data.get("messages", [])) + list(
            getattr(rs, "messages", []) or []
        )
        # XML mode sends no native tools schema (it lives in the system prompt);
        # native mode sends tools_info. Mirror get_llm_input so we count the same.
        tools = None if self.tool_call_format == "xml" else prompt_data.get("tools_info")
        input_tokens = estimate_input_tokens(self.model, messages, tools) + TOKEN_ESTIMATE_MARGIN
        return input_tokens + MIN_OUTPUT_TOKENS > max_seq_len

