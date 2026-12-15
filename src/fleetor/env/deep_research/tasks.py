"""Shared task parsing for environment execution and RL prompt preparation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    # Parquet list columns are often returned as NumPy arrays by pandas.
    if callable(getattr(value, "tolist", None)):
        value = value.tolist()
    if isinstance(value, list):
        return "\n".join(part for item in value if (part := _text(item)))
    if isinstance(value, dict):
        return _text(value.get("content"))
    return ""


def normalize_task(row: dict[str, Any], row_index: int = 0, *, require_answer: bool = False) -> dict[str, Any]:
    """Use one question precedence for nested, dotted-column and flat records.

    Scored environments require a nonempty answer. Prompt preparation only needs
    the question and never exports the gold answer into the model-visible record.
    """
    if not isinstance(row, dict):
        raise ValueError(f"Task row {row_index} must be an object")
    extra = row.get("extra_info")
    extra = extra if isinstance(extra, dict) else {}
    question = next((text for value in (
        extra.get("query"), extra.get("problem_statement"), extra.get("prompt"),
        row.get("extra_info.query"), row.get("extra_info.problem_statement"), row.get("extra_info.prompt"),
        row.get("prompt"), row.get("question"), row.get("problem_statement"),
    ) if (text := _text(value))), "")
    if not question:
        raise ValueError(f"Task row {row_index} has no nonempty question/prompt")
    answer = next((text for value in (
        extra.get("answer"), row.get("extra_info.answer"), row.get("answer"),
    ) if (text := _text(value))), "")
    if require_answer and not answer:
        raise ValueError(f"Task row {row_index} has no nonempty answer for scoring")
    instance_id = extra.get("instance_id", row.get("extra_info.instance_id", row.get("instance_id", row_index)))
    return dict(row, question=question, problem_statement=question, answer=answer,
                instance_id=str(instance_id))


def iter_task_rows(path: str | Path) -> Iterator[dict[str, Any]]:
    path = Path(path)
    if path.suffix == ".parquet":
        import pandas as pd
        yield from pd.read_parquet(path).to_dict(orient="records")
        return
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_tasks(path: str | Path, *, require_answer: bool = False) -> list[dict[str, Any]]:
    tasks = [normalize_task(row, i, require_answer=require_answer)
             for i, row in enumerate(iter_task_rows(path))]
    if not tasks:
        raise ValueError(f"Task file contains no records: {path}")
    return tasks
