"""R2E-Gym test-log parsers — verbatim port of r2e-gym's execution_log_parser.

Used by the r2e reward path (`PaasSandbox._calculate_reward_r2e`) to turn the
`pytest -rA` (or django) test output of an r2e image into a `{test_name: STATUS}`
dict, which is then compared key-by-key against the instance's `expected_output_json`.

Ported verbatim from r2e-gym-py3d8/src/r2egym/repo_analysis/execution_log_parser.py
so the parsed shape stays byte-for-byte consistent with r2e-gym's own grading. The
10 R2E-Gym-Subset repos (orange3/numpy/pandas/pillow/aiohttp/scrapy/tornado/datalad/
pyramid/coveragepy) all emit pytest output; django is kept for parity / future data.
"""

import re
from typing import Dict, Optional


def parse_log_pytest(log: Optional[str]) -> Dict[str, str]:
    """Parser for test logs generated with PyTest framework."""
    test_status_map = {}

    for line in (log or "").split("\n"):
        line = line.strip()
        if not line:
            continue

        parsed_result = None

        # Format 1: STATUS test_path (pytest -rA)
        pattern1 = r"^(PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)\s+(.+?)(?:\s+-\s+|$)"
        match1 = re.match(pattern1, line)
        if match1:
            status = match1.group(1)
            test_path = match1.group(2).strip()
            if "::" in test_path:
                test_name = ".".join(test_path.split("::")[1:])
                if status == "FAILED":
                    test_name = test_name.split(" - ")[0]
                parsed_result = (test_name, status)

        # Format 2: test_path STATUS
        if not parsed_result:
            pattern2 = r"^(.+?)\s+(PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)(?:\s|$)"
            match2 = re.match(pattern2, line)
            if match2:
                test_path = match2.group(1).strip()
                status = match2.group(2)
                if "::" in test_path:
                    test_name = ".".join(test_path.split("::")[1:])
                    if status == "FAILED":
                        test_name = test_name.split(" - ")[0]
                    parsed_result = (test_name, status)

        # Format 3: unittest-style "method (Class) ... ok"
        if not parsed_result:
            pattern3 = r"^(.+?)\s*\((.+?)\)\s*\.\.\.\s*(ok|FAIL|FAILED|ERROR|skipped)$"
            match3 = re.match(pattern3, line, re.IGNORECASE)
            if match3:
                method_name = match3.group(1).strip()
                class_name = match3.group(2).strip()
                status = match3.group(3).lower()
                test_name = f"{class_name}::{method_name}"
                status_map = {
                    "ok": "PASSED",
                    "fail": "FAILED",
                    "failed": "FAILED",
                    "error": "ERROR",
                    "skipped": "SKIPPED",
                }
                status = status_map.get(status, status.upper())
                parsed_result = (test_name, status)

        if parsed_result:
            test_name, status = parsed_result
            test_name = test_name.strip("\"'")
            if test_name and not any(
                invalid in test_name.lower()
                for invalid in ["collected", "session", "platform", "===", "---"]
            ):
                if status == "ERROR":
                    test_name = test_name.split(" - ")[0]
                test_status_map[test_name] = status

    return test_status_map


def parse_log_django(log: Optional[str]) -> Dict[str, str]:
    """Parser for test logs generated with Django runtests.py framework."""
    if log is None:
        return {}

    test_status_map = {}
    lines = log.split("\n")

    for line in lines:
        line = line.strip()

        if " ... " in line and ("ok" in line or "FAIL" in line or "ERROR" in line):
            parts = line.split(" ... ")
            if len(parts) == 2:
                test_info = parts[0]
                status = parts[1].upper()
                if "(" in test_info and ")" in test_info:
                    test_method = test_info.split("(")[0].strip()
                    module_class = test_info.split("(")[1].split(")")[0]
                    test_name = f"{module_class}.{test_method}"
                    if status == "OK":
                        test_status_map[test_name] = "PASSED"
                    elif status == "FAIL":
                        test_status_map[test_name] = "FAILED"
                    elif status == "ERROR":
                        test_status_map[test_name] = "ERROR"

        elif line.startswith("FAIL: ") or line.startswith("ERROR: "):
            status = line.split(":")[0]
            test_info = line.split(": ", 1)[1] if ": " in line else ""
            if "(" in test_info and ")" in test_info:
                test_method = test_info.split("(")[0].strip()
                module_class = test_info.split("(")[1].split(")")[0]
                test_name = f"{module_class}.{test_method}"
                if status == "FAIL":
                    test_status_map[test_name] = "FAILED"
                elif status == "ERROR":
                    test_status_map[test_name] = "ERROR"

    return test_status_map


def parse_log_fn(repo_name: str):
    """Select the log parser for a repo. All R2E-Gym-Subset repos use pytest;
    django is the only non-pytest case (kept for parity)."""
    if repo_name == "django":
        return parse_log_django
    return parse_log_pytest


def decolor_dict_keys(d: dict) -> dict:
    """Strip ANSI color codes from dict keys (test names may carry them)."""
    decolor = lambda key: re.sub(r"\[\d+m", "", key)
    return {decolor(k): v for k, v in d.items()}
