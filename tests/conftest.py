"""Shared pytest fixtures and markers."""

import os
from pathlib import Path
import sys

import pytest

# Pin the external Slime source, while keeping this project's examples ahead of
# Slime's equally named examples package. This must work for isolated test jobs.
if slime_root := os.environ.get("SLIME_ROOT"):
    sys.path.insert(0, slime_root)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pytest_addoption(parser):
    parser.addoption("--model", default=None, help="Model path for tokenizer (alignment tests)")


def pytest_configure(config):
    config.addinivalue_line("markers", "docker: tests requiring Docker")


@pytest.fixture
def sample_task_config():
    return {
        "instance_id": "django__django-16263",
        "dataset": "princeton-nlp/SWE-bench_Verified",
        "max_steps": 200,
    }
