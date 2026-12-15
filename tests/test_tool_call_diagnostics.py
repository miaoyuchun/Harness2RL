"""Focused tests for text-form tool-call parse diagnostics."""

from fleetor.harness.common.branch_utils import (
    extract_all_fn_calls,
    format_tool_call_parse_error,
)


def _wrap(body: str, close: bool = True) -> str:
    suffix = "</tool_call>" if close else ""
    return f"<tool_call>\n{body}\n{suffix}"


def test_complete_tags_report_missing_json_brace_not_xml_tag() -> None:
    broken = (
        '{"name":"branch","arguments":{"verified_constraints":'
        '[{"source_docids":["1"]}]}'
    )
    text = _wrap(broken) + "\n" + _wrap(broken)

    assert extract_all_fn_calls(text) == []
    message = format_tool_call_parse_error(text)
    assert "tags are complete" in message
    assert "Call #1: Expecting ',' delimiter" in message
    assert "Call #2: Expecting ',' delimiter" in message
    assert "missing closing '}'" in message
    assert "Missing closing '</tool_call>'" not in message


def test_extra_json_brace_gets_specific_hint() -> None:
    text = _wrap('{"name":"branch","arguments":{}}}')
    message = format_tool_call_parse_error(text)
    assert "Extra data" in message
    assert "unexpected extra '}'" in message
    assert "tags are complete" in message


def test_mismatched_json_bracket_gets_specific_hint() -> None:
    text = _wrap(
        '{"name":"branch","arguments":'
        '{"unresolved_constraint":{"id":"x"}]}'
    )
    message = format_tool_call_parse_error(text)
    assert "mismatched closing ']'" in message
    assert "expected '}'" in message


def test_genuinely_missing_xml_close_reports_xml_problem() -> None:
    text = _wrap('{"name":"branch","arguments":{}}', close=False)
    message = format_tool_call_parse_error(text)
    assert "Missing closing '</tool_call>'" in message
    assert "tags are complete" not in message


def test_tolerantly_parseable_call_is_not_reported_as_bad_json() -> None:
    text = _wrap("{'name':'branch','arguments':{'description':'d'}}")
    calls = extract_all_fn_calls(text)
    assert calls == [{"function": "branch", "arguments": {"description": "d"}}]
    assert "JSON body is invalid" not in format_tool_call_parse_error(text)



def test_valid_json_without_tool_name_reports_invalid_shape() -> None:
    text = _wrap('{"arguments":{"description":"d"}}')
    assert extract_all_fn_calls(text) == []
    message = format_tool_call_parse_error(text)
    assert "tool-call shape is invalid" in message
    assert "non-empty string field named 'name'" in message


def test_valid_json_tool_call_still_parses() -> None:
    text = _wrap('{"name":"branch","arguments":{"description":"d"}}')
    assert extract_all_fn_calls(text) == [
        {"function": "branch", "arguments": {"description": "d"}}
    ]
