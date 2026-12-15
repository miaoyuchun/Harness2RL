"""Loader for the vendored R2E-Gym in-sandbox tool scripts.

These four scripts (`execute_bash`, `file_editor`, `search`, `finish`) are the
exact CLI executables R2E-Gym expects to find on ``PATH`` inside the sandbox
(see ``r2egym.agenthub.action.action.Action.to_bashcmd``). R2E-Gym assumes they
are baked into its own docker image family; the stock ``swebench/sweb.eval.*``
images do NOT ship them, so fleetor installs them into the container at startup.

The retained scripts (with configurable editor history) live in ``r2egym_tool_scripts/``. This module reads
their text so the sandbox can upload them, and exposes the names that must be
placed on PATH.
"""

from __future__ import annotations

from pathlib import Path

_SCRIPTS_DIR = Path(__file__).parent / "r2egym_tool_scripts"

# Maps the installed command name (on PATH) -> vendored source filename.
R2EGYM_TOOL_SCRIPT_FILES = {
    "execute_bash": "execute_bash.py",
    "file_editor": "file_editor.py",
    "str_replace_editor": "file_editor.py",
    "search": "search.py",
    "finish": "finish.py",
}

# Python deps the scripts import beyond the stdlib (R2E-Gym pip-installs these at
# image-build time). ``file_editor`` needs ``chardet`` for encoding detection.
R2EGYM_TOOL_SCRIPT_DEPS = ["chardet"]


def load_tool_script(name: str) -> str:
    """Return the verbatim source text of a vendored tool script.

    ``name`` is the command name (e.g. ``"execute_bash"``).
    """
    filename = R2EGYM_TOOL_SCRIPT_FILES[name]
    return (_SCRIPTS_DIR / filename).read_text(encoding="utf-8")


def load_all_tool_scripts() -> dict[str, str]:
    """Return ``{command_name: source_text}`` for the R2E-Gym tools and editor alias."""
    return {name: load_tool_script(name) for name in R2EGYM_TOOL_SCRIPT_FILES}
