#!/usr/bin/env python3
"""Convert BrowseComp parquet/jsonl data into Slime prompt-data JSONL.

The numeric row index is deliberately used as label/instance_id because
FleetorDeepSearchAdapter converts it to task_idx during reset. Gold answers are
never copied into Slime's prompt-data record.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from fleetor.env.deep_research.tasks import iter_task_rows, normalize_task


def build_prompt_record(
    row: dict[str, Any], row_index: int, task_file: str
) -> dict[str, Any]:
    instance_id = str(row_index)
    return {
        "prompt": normalize_task(row, row_index)["question"],
        "label": instance_id,
        "metadata": {"instance_id": instance_id, "task_file": task_file},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--in", dest="inp", required=True, help="BrowseComp parquet/jsonl")
    parser.add_argument("--out", dest="outp", required=True, help="Slime prompt JSONL")
    parser.add_argument("--limit", type=int, default=0, help="first N rows (0 = all)")
    args = parser.parse_args()

    input_path = Path(args.inp).resolve()
    output_path = Path(args.outp)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with output_path.open("w", encoding="utf-8") as fout:
        for row_index, row in enumerate(iter_task_rows(input_path)):
            record = build_prompt_record(row, row_index, str(input_path))
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
            if args.limit and count >= args.limit:
                break
    print(f"wrote {count} rows -> {output_path}")


if __name__ == "__main__":
    main()
