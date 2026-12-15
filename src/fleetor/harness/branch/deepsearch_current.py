"""Prompts and bounded-handoff helpers for the retained DeepSearch coordinator."""

from __future__ import annotations

from typing import Dict, List

DEEPSEARCH_BRANCH_TOOL = {'type': 'function',
 'function': {'name': 'branch',
              'description': 'Delegate one focused research objective to a sub-agent. '
                             'Multiple independent branch calls may be issued in the '
                             'same response.',
              'parameters': {'type': 'object',
                             'properties': {'description': {'type': 'string',
                                                            'description': 'A short, '
                                                                           'unique '
                                                                           'label for '
                                                                           'this '
                                                                           'research '
                                                                           'objective.'},
                                            'instruction': {'type': 'string',
                                                            'description': 'A '
                                                                           'self-contained '
                                                                           'research '
                                                                           'assignment '
                                                                           'with the '
                                                                           'relevant '
                                                                           'clues, one '
                                                                           'primary '
                                                                           'objective, '
                                                                           'and the '
                                                                           'evidence '
                                                                           'to '
                                                                           'return.'}},
                             'required': ['description', 'instruction'],
                             'additionalProperties': False}}}

DEEPSEARCH_COORDINATOR_SYSTEM_PROMPT = """You are MAIN, the pure coordinator of a web-research team. Your only tools are `branch` and `finish`. You cannot search or open pages yourself; delegate every research action to a SubAgent.

Your goal is to identify the exact answer that jointly satisfies the clues in the question.

Workflow:
1. Extract the rarest constraints, entities, and relationships. In the first response, issue 3 or 4 complementary `branch` calls that can each be solved directly from the original clues: one anchor search, one reverse or bridge search, and one independent alternative.
2. Every branch instruction must be self-contained and include the relevant original clues. Ask for the strongest named lead, exact supporting facts with docids, contradictions, and one remaining gap.
3. Do not batch a dependent task that says "once another branch identifies X". Wait for the first result, then issue a focused follow-up branch containing the discovered X.
4. Compare returned candidates across all constraints. `not found` means only that one route failed; it does not disprove sourced alternative leads.
5. If one decisive fact remains unresolved, delegate one narrow follow-up branch. Otherwise call `finish` with the strongest evidence-backed candidate.

Tool rules:
- Use native tool calls only. Never write `<tool_call>` markup in ordinary text.
- Main may call only `branch` and `finish`. Never call `search`, `open_page`, `return`, or any other tool.
- A response must contain one or more `branch` calls, or exactly one `finish` call; never mix branch and finish.
- A branch call has exactly two string fields: `description` and `instruction`.
- Every response must call an available tool; do not output prose without a tool call.
- Immediately before `finish`, verify that the `answer` exactly names the strongest candidate supported by the explanation.
- Keep the final answer short and concrete. Connect the decisive clues and cite supporting docids as `[docid]`.
"""

DEEPSEARCH_COORDINATOR_USER_PROMPT = """Solve this research question as a pure coordinator.

Question: {Question}

Begin with complementary independent branches. Use later branches only for decisive unresolved gaps, then synthesize the returned evidence and submit the strongest concrete answer with `finish`."""

DEEPSEARCH_SUBAGENT_SYSTEM_PROMPT = 'You are a focused web-research SubAgent. Solve only the assigned objective and return an evidence-dense memo to MAIN.\n\nUse native `search`, `open_page`, and `return` tool calls; never write `<tool_call>` markup as ordinary text. Start with targeted queries using `topk=5` by default, open the most promising source pages, and change strategy rather than repeating a failed query. Prefer evidence that connects multiple clues from the original question. Do not remain anchored to the assigned guess: report the strongest sourced named entity even when it differs.\n\nStop when you have a strong lead with direct evidence, or after three genuinely different search strategies fail. A focused assignment normally needs 2-6 research tool calls. Then call `return` with a concise memo in this order:\n- BEST_LEAD: exact entity or answer, or `none`\n- EVIDENCE: atomic facts with `[docid]` citations\n- CONTRADICTIONS: facts that rule out a candidate\n- REMAINING_GAP: one most important unresolved fact\n\nDo not include a search diary or methodology section. Never invent a docid or claim that was not present in a tool result.'

DEEPSEARCH_SUBAGENT_USER_PROMPT = '<ASSIGNED_TASK>\n{message}\n</ASSIGNED_TASK>\n\nResearch this objective, then call `return` with BEST_LEAD, EVIDENCE, CONTRADICTIONS, and REMAINING_GAP. Keep the memo concise and preserve exact docids.'

DEEPSEARCH_SUMMARY_PROMPT = 'Your research context is nearly full. Produce the final evidence handoff to MAIN now; do not continue searching.\n\nKeep it under 1400 characters and use exactly these sections:\nBEST_LEADS: Up to three exact names, titles, identifiers, or codes found in tool results. Preserve spelling verbatim, including an unexpected alternative that differs from the initial hypothesis.\nEVIDENCE: For each lead, list the decisive atomic facts with exact `[docid]` citations. Preserve rare names, dates, numbers, and identifiers verbatim.\nCONTRADICTIONS: Direct evidence that rules out a lead.\nREMAINING_GAP: The one most important unresolved fact.\n\nDo not include methodology, attempted queries, or a generic mission recap. A failed assigned hypothesis must not cause you to omit a sourced alternative candidate.'


DEEPSEARCH_HANDOFF_MAX_CHARS = 4000
DEEPSEARCH_FALLBACK_PART_CHARS = 1200
DEEPSEARCH_TRUNCATION_MARKER = "\n...[handoff bounded; middle omitted]...\n"


def bound_deepsearch_handoff(
    value: object,
    limit: int = DEEPSEARCH_HANDOFF_MAX_CHARS,
) -> str:
    text = value if isinstance(value, str) else str(value or "")
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    marker = DEEPSEARCH_TRUNCATION_MARKER
    if len(marker) >= limit:
        return text[:limit]
    available = limit - len(marker)
    head = (available * 2) // 3
    tail = available - head
    suffix = text[-tail:] if tail else ""
    return text[:head] + marker + suffix


def deepsearch_best_effort_handoff(agent: object, reason: object) -> str:
    parts: List[str] = []
    last_response = str(getattr(agent, "last_response", "") or "").strip()
    if last_response:
        parts.append(bound_deepsearch_handoff(
            last_response, DEEPSEARCH_FALLBACK_PART_CHARS
        ))

    actual_observations: List[str] = []
    other_tool_observations: List[str] = []
    state = getattr(agent, "state", None)
    for message in reversed(list(getattr(state, "messages", []) or [])):
        if message.get("role") != "tool":
            continue
        content = str(message.get("content", "") or "").strip()
        if not content or content == last_response:
            continue
        bucket = (
            actual_observations
            if content.lstrip().startswith(("[Search Results", "[Open Page]"))
            else other_tool_observations
        )
        if content not in bucket:
            bucket.append(content)
    for content in (actual_observations + other_tool_observations)[:2]:
        parts.append(bound_deepsearch_handoff(
            content, DEEPSEARCH_FALLBACK_PART_CHARS
        ))

    if not parts:
        parts.append("No concrete evidence was recovered.")
    stopped = " ".join(str(reason or "").split())[:240]
    return bound_deepsearch_handoff(
        "\n\n".join(parts) + f"\n\n[Stopped: {stopped}]"
    )


def deepsearch_context_headroom_reached(
    agent: object,
    threshold_ratio: float = 0.75,
) -> bool:
    from fleetor.harness.common.backend.base import (
        MIN_OUTPUT_TOKENS,
        TOKEN_ESTIMATE_MARGIN,
        estimate_input_tokens,
    )

    max_seq_len = int(getattr(agent.config, "max_seq_len", 0) or 0)
    if max_seq_len <= 0:
        return False
    built = agent.backend.get_llm_input(
        state=agent.state,
        max_tokens=agent.config.max_tokens,
        max_seq_len=max_seq_len,
        agent_name=agent.agent_name,
    )
    messages = built.get("messages")
    if messages is not None:
        input_tokens = estimate_input_tokens(
            getattr(agent.backend, "model", ""),
            messages,
            built.get("tools"),
        )
    else:
        input_ids = built.get("input_ids")
        if input_ids is None:
            return False
        if hasattr(input_ids, "size"):
            try:
                input_tokens = int(input_ids.size(-1))
            except (TypeError, ValueError):
                input_tokens = int(input_ids.size(0))
        else:
            input_tokens = len(input_ids)
    input_tokens += TOKEN_ESTIMATE_MARGIN
    trigger_tokens = int(max_seq_len * threshold_ratio)
    reserved_headroom = max(MIN_OUTPUT_TOKENS, max_seq_len - trigger_tokens)
    return max_seq_len - input_tokens <= reserved_headroom
