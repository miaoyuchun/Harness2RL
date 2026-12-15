"""SWE-bench official grading for fleetor (strict alignment with R2E-Gym).

This module reproduces R2E-Gym's swebench-based reward computation
(``r2egym/agenthub/runtime/docker.py::_calculate_reward_swebench`` +
``trajectory/swebench_utils.py``) using the official ``swebench`` package, so
that fleetor's SWE-bench reward is byte-for-byte consistent with the benchmark.

The flow is:
  1. Build a swebench ``TestSpec`` from the raw instance dict.
  2. Run ``/run_tests.sh`` in the sandbox and capture combined output.
  3. Parse the output with the repo's official log parser (after splitting on the
     repo's ``test_cmd`` — R2E-Gym's marker-free variant of ``get_logs_eval``).
  4. Build the eval report via ``get_eval_tests_report`` and require
     ``get_resolution_status == ResolvedStatus.FULL`` (all FAIL_TO_PASS pass and
     all PASS_TO_PASS still pass) → reward 1.0, else 0.0.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

from swebench.harness.constants import (
    APPLY_PATCH_FAIL,
    FAIL_ONLY_REPOS,
    FAIL_TO_PASS,
    KEY_INSTANCE_ID,
    MAP_REPO_VERSION_TO_SPECS,
    PASS_TO_PASS,
    RESET_FAILED,
    TESTS_ERROR,
    TESTS_TIMEOUT,
    EvalType,
    ResolvedStatus,
)
from swebench.harness.grading import get_eval_tests_report, get_resolution_status
from swebench.harness.log_parsers import MAP_REPO_TO_PARSER
from swebench.harness.test_spec.test_spec import TestSpec, make_test_spec

logger = logging.getLogger(__name__)


def build_test_spec(instance: Dict[str, Any]) -> TestSpec:
    """Build a swebench ``TestSpec`` from a raw SWE-bench instance dict.

    Grading only reads ``repo``/``version``/``instance_id``/``FAIL_TO_PASS``/
    ``PASS_TO_PASS`` off the spec (see ``compute_swebench_reward``); it never uses
    ``env_script_list``. But the stock ``make_test_spec`` builds that env script by
    fetching ``requirements.txt``/``environment.yml`` from ``raw.githubusercontent.com``,
    which fails on hosts without external internet and aborts grading.

    Since the sandbox is already provisioned, we don't need the env script at all,
    so we stub ``make_env_script_list`` to return an empty list for the duration of
    spec construction. Everything grading-relevant (repo specs, log parser, P2P/F2P)
    comes from local swebench data and is unaffected.
    """
    from swebench.harness.test_spec import test_spec as _ts_mod

    orig = _ts_mod.make_env_script_list
    _ts_mod.make_env_script_list = lambda *a, **k: []
    try:
        return make_test_spec(instance)
    finally:
        _ts_mod.make_env_script_list = orig


def get_eval_type(test_spec: TestSpec) -> str:
    """Mirror R2E-Gym ``get_eval_type``."""
    if test_spec.repo in FAIL_ONLY_REPOS:
        return EvalType.FAIL_ONLY
    return EvalType.PASS_AND_FAIL


def get_logs_eval(test_spec: TestSpec, content: str) -> Tuple[Dict[str, str], bool]:
    """Parse test-run output into a status map (marker-free, R2E-Gym variant).

    Returns ``(status_map, applied_ok)``. If a hard failure marker is present
    (patch apply failed / reset failed / tests errored / timed out) an empty map
    and ``False`` are returned.
    """
    repo = test_spec.repo
    version = test_spec.version
    log_parser = MAP_REPO_TO_PARSER[repo]
    test_cmd = MAP_REPO_VERSION_TO_SPECS[repo][version]["test_cmd"]
    if isinstance(test_cmd, list):
        test_cmd = test_cmd[-1]

    bad_codes = [
        marker
        for marker in (APPLY_PATCH_FAIL, RESET_FAILED, TESTS_ERROR, TESTS_TIMEOUT)
        if marker in content
    ]
    if bad_codes:
        logger.error(f"Bad code found in test log: {bad_codes}")
        return {}, False

    # Keep only the portion after the test command (mirrors R2E-Gym).
    content = content.split(test_cmd)[-1]
    return log_parser(content, test_spec), True


def compute_swebench_reward(test_spec: TestSpec, test_output: str) -> int:
    """Compute the binary swebench reward (1 = FULL resolution, else 0).

    Mirrors R2E-Gym ``_calculate_reward_swebench`` grading tail.
    """
    eval_status_map, _found = get_logs_eval(test_spec, test_output)
    eval_ref = {
        KEY_INSTANCE_ID: test_spec.instance_id,
        FAIL_TO_PASS: test_spec.FAIL_TO_PASS,
        PASS_TO_PASS: test_spec.PASS_TO_PASS,
    }
    report = get_eval_tests_report(
        eval_status_map, eval_ref, eval_type=get_eval_type(test_spec)
    )
    success = get_resolution_status(report) == ResolvedStatus.FULL.value
    return int(success)
