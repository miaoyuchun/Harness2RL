"""Utility functions for BranchHarness - tool call parsing, text extraction."""

import ast
import json
import re
import warnings
from typing import Any, Dict, List, Optional


_TOOL_CALL_OPEN = "<tool_call>"
_TOOL_CALL_CLOSE = "</tool_call>"


def _get_function_name(parsed: Dict[str, Any]) -> str:
    """Return a normalized non-empty tool name, or an empty string."""
    for key in ("name", "function"):
        value = parsed.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _contains_ellipsis(obj: Any) -> bool:
    """True if obj is, or recursively contains, a Python Ellipsis (the literal `...`).

    JSON has no `...`; only ast.literal_eval can produce Ellipsis (from a model that
    emitted `...` as a placeholder). Such a payload is invalid and must be rejected
    before it reaches Action(name=...) in the env.
    """
    if obj is ...:
        return True
    if isinstance(obj, dict):
        return any(_contains_ellipsis(k) or _contains_ellipsis(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple, set, frozenset)):
        return any(_contains_ellipsis(x) for x in obj)
    return False


def _loads_tolerant(body: str) -> Optional[Any]:
    """json.loads with recovery for the ways a code-bearing tool call breaks JSON.

    The training/vLLM-tensor path re-parses ``<tool_call>{json}</tool_call>`` text
    that the model emitted. When the call carries source code (file_editor
    create/str_replace), the ``file_text``/``old_str`` string routinely contains
    bytes that are illegal *inside a JSON string*, and weak models frequently emit
    a Python dict literal instead of JSON:

      1. Python dict literal: single-quoted string values (``'new_str': '...'``) —
         ``json.loads`` fails immediately but ``ast.literal_eval`` parses it.
      2. regex backslashes the model did not double — ``\\d \\s \\(`` → JSON
         ``Invalid \\escape``;
      3. literal newlines/tabs/CRs inside the string → ``Invalid control character``.

    The eval path never hits this because it consumes the server's native
    function-calling ``tool_calls`` (parsed leniently server-side), not this text.
    We recover in stages, escalating only on failure, and return ``None`` if the
    payload is broken in a way we can't repair (e.g. the model mismatched its own
    quotes/parens inside the code).
    """
    try:
        return json.loads(body)
    except (json.JSONDecodeError, ValueError):
        pass
    # 1) Python dict literal (single quotes, etc.). ast.literal_eval only evaluates
    # literals — it cannot execute code — so this is safe. It also natively handles
    # single-quoted strings, which is the dominant failure mode for weak models.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            val = ast.literal_eval(body)
        # Reject payloads that ast parsed into a Python Ellipsis (the literal `...`).
        # Weak models emit `...` as a placeholder inside a tool call; ast.literal_eval
        # turns it into the Ellipsis object, which is not valid JSON and propagates as
        # a non-string func_name / non-serializable arg into Action(name=...), crashing
        # the env (pydantic ValidationError). Treat it as an unrepairable payload so the
        # tool call is skipped — matching the pre-ast json.loads behavior.
        if isinstance(val, dict) and not _contains_ellipsis(val):
            return val
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        pass
    # 2) escape stray backslashes that are not a valid JSON escape (\" \\ \/ \b \f \n \r \t \u)
    repaired = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", body)
    try:
        return json.loads(repaired)
    except (json.JSONDecodeError, ValueError):
        pass
    # 3) also escape raw control chars that appear literally inside string values
    repaired2 = (
        repaired.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
    )
    try:
        return json.loads(repaired2)
    except (json.JSONDecodeError, ValueError):
        return None


def _json_delimiter_hint(body: str) -> str:
    """Return a short structural hint for malformed JSON.

    Braces inside JSON strings are ignored so the hint does not blame source-code
    or prose values for delimiter errors. Positions are one-based for readability.
    """
    stack: List[tuple[str, int]] = []
    in_string = False
    escaped = False
    matching_open = {"}": "{", "]": "["}
    matching_close = {"{": "}", "[": "]"}

    for position, char in enumerate(body, start=1):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char in matching_close:
            stack.append((char, position))
        elif char in matching_open:
            if not stack:
                return (
                    f"Delimiter check: unexpected extra '{char}' at character "
                    f"{position}."
                )
            opening, _ = stack[-1]
            if opening != matching_open[char]:
                return (
                    f"Delimiter check: mismatched closing '{char}' at character "
                    f"{position}; expected '{matching_close[opening]}'."
                )
            stack.pop()

    if in_string:
        return "Delimiter check: the JSON ends inside an unterminated string."
    if stack:
        missing = "".join(matching_close[opening] for opening, _ in reversed(stack))
        return (
            f"Delimiter check: missing closing '{missing}' before "
            f"'{_TOOL_CALL_CLOSE}'."
        )
    return (
        "Delimiter check: braces and brackets are balanced; inspect JSON syntax "
        "near the reported position."
    )


def _tool_call_blocks(text: str) -> tuple[List[tuple[int, str]], List[int]]:
    """Split calls without letting one unclosed call swallow a later opener."""
    complete: List[tuple[int, str]] = []
    missing_close: List[int] = []
    cursor = 0
    call_index = 0

    while True:
        start = text.find(_TOOL_CALL_OPEN, cursor)
        if start < 0:
            break
        call_index += 1
        body_start = start + len(_TOOL_CALL_OPEN)
        next_open = text.find(_TOOL_CALL_OPEN, body_start)
        close = text.find(_TOOL_CALL_CLOSE, body_start)

        if close < 0 or (next_open >= 0 and next_open < close):
            missing_close.append(call_index)
            if next_open < 0:
                break
            cursor = next_open
            continue

        complete.append((call_index, text[body_start:close].strip()))
        cursor = close + len(_TOOL_CALL_CLOSE)

    return complete, missing_close


def format_tool_call_parse_error(text: str, max_issues: int = 3) -> str:
    """Explain why text-form tool-call fallback parsing failed.

    The old feedback always claimed that the XML closing tag was missing. In most
    observed failures the tags were complete and the JSON body instead had a
    missing, extra, or mismatched brace. Report that actual failure without
    echoing the potentially very large tool body.
    """
    complete, missing_close = _tool_call_blocks(text)
    issue_lines: List[str] = []
    has_json_errors = False
    has_shape_errors = False

    for call_index, body in complete:
        parsed = _loads_tolerant(body)
        if parsed is not None:
            if not isinstance(parsed, dict):
                has_shape_errors = True
                issue_lines.append(
                    f"Call #{call_index}: the JSON is valid, but the top-level "
                    "value must be an object."
                )
            elif not _get_function_name(parsed):
                has_shape_errors = True
                issue_lines.append(
                    f"Call #{call_index}: the JSON is valid, but the tool call "
                    "must contain a non-empty string field named 'name' "
                    "(or 'function')."
                )
            continue

        try:
            json.loads(body)
        except json.JSONDecodeError as exc:
            has_json_errors = True
            issue_lines.append(
                f"Call #{call_index}: {exc.msg} at line {exc.lineno}, column "
                f"{exc.colno} (character {exc.pos + 1}). {_json_delimiter_hint(body)}"
            )
        except (TypeError, ValueError) as exc:
            issue_lines.append(f"Call #{call_index}: invalid JSON ({exc}).")

    if missing_close:
        shown = ", ".join(f"#{index}" for index in missing_close[:max_issues])
        suffix = (
            ""
            if len(missing_close) <= max_issues
            else f" (and {len(missing_close) - max_issues} more)"
        )
        return (
            "ERROR: Tool call format invalid. Missing closing "
            f"'{_TOOL_CALL_CLOSE}' tag for tool call(s) {shown}{suffix}. "
            "Place the closing tag immediately after each complete JSON object, "
            "then retry each malformed call with valid JSON."
        )

    if issue_lines:
        shown_lines = issue_lines[:max_issues]
        suffix = ""
        if len(issue_lines) > max_issues:
            suffix = (
                f"\n- {len(issue_lines) - max_issues} additional invalid "
                "call(s) omitted."
            )
        details = "\n".join(f"- {line}" for line in shown_lines) + suffix
        if has_json_errors and not has_shape_errors:
            problem = "the JSON body is invalid"
        elif has_shape_errors and not has_json_errors:
            problem = "the parsed tool-call shape is invalid"
        else:
            problem = "one or more call bodies are invalid"
        return (
            "ERROR: Tool call format invalid. The <tool_call> tags are complete, "
            f"but {problem}:\n"
            f"{details}\n"
            "Put one valid JSON object inside each <tool_call> block. "
            "Do not repeat the malformed call."
        )

    return (
        "ERROR: Tool call format invalid. No executable tool call could be parsed. "
        "Retry each malformed tool call using "
        f"'{_TOOL_CALL_OPEN}{{\"name\": \"tool_name\", \"arguments\": {{...}}}}"
        f"{_TOOL_CALL_CLOSE}'."
    )


def extract_fn_call(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first function call from LLM output text.

    Supports format: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    """
    match = re.search(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    if not match:
        return None
    body = match.group(1).strip()
    parsed = _loads_tolerant(body)
    if parsed is None:
        return None
    if not isinstance(parsed, dict):
        return None
    func_name = _get_function_name(parsed)
    if not func_name:
        return None
    arguments = parsed.get("arguments", {})
    if isinstance(arguments, str):
        parsed_args = _loads_tolerant(arguments)
        arguments = parsed_args if isinstance(parsed_args, dict) else {"raw": arguments}
    return {"function": func_name, "arguments": arguments}


def extract_memory_update(text: str) -> Optional[str]:
    """Extract a ``<memory>...</memory>`` note from assistant text, if present.

    This is the opt-in channel for an agent to write to its scratchpad: the model
    emits ``<memory>some durable note</memory>`` anywhere in its content and the
    text inside is captured as the memory update (the tag is advisory; the rest of
    the content is still routed/trained normally).
    """
    m = re.search(r"<memory>(.*?)</memory>", text, re.DOTALL)
    if not m:
        return None
    note = m.group(1).strip()
    return note or None


def extract_all_fn_calls(text: str) -> List[Dict[str, Any]]:
    """Extract all function calls from LLM output text."""
    fn_calls = []
    for match in re.finditer(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL):
        body = match.group(1).strip()
        parsed = _loads_tolerant(body)
        if parsed is None:
            continue
        if not isinstance(parsed, dict):
            continue
        func_name = _get_function_name(parsed)
        if not func_name:
            continue
        arguments = parsed.get("arguments", {})
        if isinstance(arguments, str):
            parsed_args = _loads_tolerant(arguments)
            arguments = parsed_args if parsed_args is not None else {"raw": arguments}
        # Normalize: arguments must be a dict for Action(kwargs=...) in ARES.
        # Models sometimes generate a list directly instead of wrapping in a dict.
        if not isinstance(arguments, dict):
            if isinstance(arguments, list) and func_name == "search":
                arguments = {"query": arguments}
            elif isinstance(arguments, list):
                arguments = {"args": arguments}
            else:
                arguments = {"value": arguments}
        fn_calls.append({"function": func_name, "arguments": arguments})
    return fn_calls


def extract_xml_fn_calls(text: str) -> List[Dict[str, Any]]:
    """Extract the R2E-Gym-style ``<function=...>`` tool call from LLM output text.

    Strict port of R2E-Gym's ``Action.from_string`` (agenthub/action/action.py),
    which uses ``re.search`` for the function name — i.e. only the **first**
    function block is parsed. Parses a block of the form::

        <function=NAME>
        <parameter=KEY>VALUE</parameter>
        ...
        </function>

    All parameter values are returned as (stripped) strings, matching R2E-Gym's
    own all-string parsing — the r2egym in-sandbox CLI shell-quotes them as-is, so
    no type coercion is needed. Returns a list with at most one element, keeping
    the same shape as ``extract_all_fn_calls``.
    """
    block = re.search(r"<function\s*=\s*([^>]+)>(.*?)</function>", text, re.DOTALL)
    if not block:
        return []
    func_name = block.group(1).strip()
    if not func_name:
        return []
    arguments: Dict[str, Any] = {}
    for pkey, pval in re.findall(
        r"<parameter\s*=\s*([^>]+)>(.*?)</parameter>", block.group(2), re.DOTALL
    ):
        arguments[pkey.strip()] = pval.strip()
    return [{"function": func_name, "arguments": arguments}]


def rebuild_xml_fn_call(function: str, arguments: Dict[str, Any]) -> str:
    """Reconstruct the canonical ``<function=...>`` XML for an action.

    Byte-for-byte port of R2E-Gym ``Action.to_xml_string`` (action.py:72) so the
    assistant turn stored in history matches what R2E-Gym would write back into
    its message history (agent.py:494).
    """
    xml_str = f"<function={function}>\n"
    for key, value in arguments.items():
        xml_str += f"  <parameter={key}>{value}</parameter>\n"
    xml_str += "</function>"
    return xml_str


def extract_think_block(text: str) -> str:
    """Return the first ``<think>...</think>`` block (whole tag) or ``""``.

    Mirrors R2E-Gym ``parse_response`` (agent.py:238) thought extraction.
    """
    m = re.search(r"(?s)(<think>.*?</think>)", text)
    return m.group(1).strip() if m else ""


def truncate_text(text: str, max_chars: int = 5000) -> str:
    """Truncate text to max_chars, adding truncation notice."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n... (truncated)"


def clean_response(text: str) -> str:
    """Clean LLM response text by removing tool call tags."""
    cleaned = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"<longcat_think>.*?</longcat_think>", "", cleaned, flags=re.DOTALL)
    return cleaned.strip()


def format_message_to_append(tokenizer, messages: List[Dict], new_msg: Dict) -> str:
    """Format a new message for appending to the conversation using the tokenizer template.

    This produces the incremental text that should be tokenized and appended,
    NOT the full conversation re-template.

    IMPORTANT: Must match what apply_chat_template() produces for the same message.
    For Qwen3, tool responses use <|im_start|>user with <tool_response> wrapper.
    """
    role = new_msg["role"]
    content = new_msg.get("content", "")
    name = new_msg.get("name", "")

    # Qwen3 chat template renders tool responses as "user" role with <tool_response> wrapper
    if role == "tool":
        return f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n"
    elif role == "user":
        return f"<|im_start|>user\n{content}<|im_end|>\n"
    elif role == "assistant":
        return f"<|im_start|>assistant\n{content}<|im_end|>\n"
    else:
        return f"<|im_start|>{role}\n{content}<|im_end|>\n"
