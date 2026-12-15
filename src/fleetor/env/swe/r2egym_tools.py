"""R2E-Gym tool definitions and tool-call → in-sandbox bash-command translation.

This module is the single source of truth for the R2E-Gym function-calling
toolset used by fleetor's SWE-bench environment. It mirrors R2E-Gym exactly so
that fleetor evaluation produces benchmark-comparable scores.

Two responsibilities:
  1. ``R2EGYM_TOOLS_INFO`` — the 4 fn-calling tool schemas (file_editor, search,
     execute_bash, finish) copied verbatim from R2E-Gym
     (``r2egym/agenthub/tools/__init__.py``).
  2. ``tool_call_to_bashcmd`` — port of R2E-Gym's ``Action.to_bashcmd``
     (``r2egym/agenthub/action/action.py``) which converts a structured tool
     call into the equivalent in-sandbox CLI invocation. The actual tool
     executables (``file_editor``, ``search``, ``execute_bash``, ``finish``) are
     baked into every SWE-bench docker image at ``/usr/local/bin`` (already on
     PATH), so fleetor only needs to run the translated command string.
"""

from __future__ import annotations

import shlex
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Tool schemas (verbatim copies of R2E-Gym fn-calling tools)
# ---------------------------------------------------------------------------

_FILE_EDITOR_DESCRIPTION = """Custom editing tool for viewing, creating and editing files
* State is persistent across command calls and discussions with the user
* If `path` is a file, `view` displays the result of applying `cat -n`. If `path` is a directory, `view` lists non-hidden files and directories up to 2 levels deep
* The `create` command cannot be used if the specified `path` already exists as a file
* If a `command` generates a long output, it will be truncated and marked with `<response clipped>`
* The `undo_edit` command will revert the last edit made to the file at `path`

Notes for using the `str_replace` command:
* The `old_str` parameter should match EXACTLY one or more consecutive lines from the original file. Be mindful of whitespaces!
* If the `old_str` parameter is not unique in the file, the replacement will not be performed. Make sure to include enough context in `old_str` to make it unique
* The `new_str` parameter should contain the edited lines that should replace the `old_str`
"""

file_editor = {
    "type": "function",
    "function": {
        "name": "file_editor",
        "description": _FILE_EDITOR_DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "description": "The command to run. Allowed options are: `view`, `create`, `str_replace`, `insert`, `undo_edit`.",
                    "enum": ["view", "create", "str_replace", "insert", "undo_edit"],
                    "type": "string",
                },
                "path": {
                    "description": "Absolute path to file or directory, e.g. `/testbed/file.py` or `/testbed`.",
                    "type": "string",
                },
                "file_text": {
                    "description": "Required for the `create` command, contains the content of the file to be created.",
                    "type": "string",
                },
                "old_str": {
                    "description": "Required for the `str_replace` command, specifies the string in `path` to replace.",
                    "type": "string",
                },
                "new_str": {
                    "description": "Optional for the `str_replace` command to specify the replacement string. Required for the `insert` command to specify the string to insert.",
                    "type": "string",
                },
                "insert_line": {
                    "description": "Required for the `insert` command. The `new_str` will be inserted AFTER the line specified.",
                    "type": "integer",
                },
                "view_range": {
                    "description": "Optional for the `view` command when `path` points to a file. Specifies the line range to view. E.g., [11, 12] shows lines 11 and 12. Indexing starts at 1. Use [start_line, -1] to show all lines from `start_line` to the end.",
                    "type": "array",
                    "items": {"type": "integer"},
                },
                "concise": {
                    "description": "Optional for the `view` command. If `True`, displays a concise skeletal view of the file. Very useful for localization tasks. Highly recommended for large files.",
                    "type": "boolean",
                },
            },
            "required": ["command", "path"],
        },
    },
}


_R2EGYM_BASH_EXECUTE_DESCRIPTION = """
Description: Execute a bash command in the terminal.

Parameters:
  (1) command (string, required): The bash command to execute. For example: `python my_script.py`
"""

execute_bash = {
    "type": "function",
    "function": {
        "name": "execute_bash",
        "description": _R2EGYM_BASH_EXECUTE_DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {
                "cmd": {
                    "type": "string",
                    "description": "The command (and optional arguments) to execute. For example: 'python my_script.py'",
                }
            },
            "required": ["cmd"],
        },
    },
}


_SEARCH_DESCRIPTION = """
Description: Search for a term in either a directory or a single file.

Behavior:
* If `--path` points to a directory (default is `.`), we recursively search all non-hidden files and directories.
* If `--path` points to a file, we run `grep -n` on that file to find line numbers containing the search term.
* If more than 100 files match (directory search scenario), the tool will stop listing and inform you to narrow your search.
* If no files are found that match your search term, the tool will inform you of that as well.

**Parameters:**
  1. **search_term** (`string`, required): The term to search for in files.
  2. **path** (`string`, optional): The file or directory in which to search. If not provided, defaults to the current directory (i.e., `.`).
"""

search = {
    "type": "function",
    "function": {
        "name": "search",
        "description": _SEARCH_DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {
                "search_term": {
                    "description": "The term to search for in files.",
                    "type": "string",
                },
                "path": {
                    "description": "The file or directory to search in. Defaults to `.` if not specified.",
                    "type": "string",
                },
            },
            "required": ["search_term"],
        },
    },
}


_FINISH_DESCRIPTION = """
"A simple finish tool with a 'submit' command.\n\n"
"Notes about the `submit` command:\n"
"* When invoked with `--result`, the provided string is used for submitting required task results.\n"
"* If no `--result` is provided, it defaults to an empty string.\n\n"
"**Parameters:**\n"
"  1. **command** (`string`, required): The command to run. Currently allowed option is: `submit`.\n"
"     - Allowed value: [`submit`]\n"
"  2. **result** (`string`, optional): The result text to submit. Defaults to an empty string.\n"
"""

finish = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": _FINISH_DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "description": "The command to run. Currently only `submit` is supported.",
                    "type": "string",
                    "enum": ["submit"],
                },
                "result": {
                    "description": "Optional. The result text to submit. Defaults to an empty string if not provided.",
                    "type": "string",
                },
            },
            "required": ["command"],
        },
    },
}


# Ordered exactly as R2E-Gym registers them for the `r2egym` scaffold:
#   tools = [search_tool, file_editor, r2egym_bash_execute_tool, finish_tool]
R2EGYM_TOOLS_INFO: List[Dict[str, Any]] = [search, file_editor, execute_bash, finish]

# Tool names that terminate the episode (mirrors r2egym `finish_tools`).
FINISH_TOOL_NAMES = {"finish", "submit"}

# Marker printed by the in-sandbox finish tool / the to_bashcmd echo fallback.
FINISH_MARKER = "<<<Finished>>>"


def _to_param_str(value: Any) -> str:
    """Render a parameter value the way R2E-Gym's ``to_bashcmd`` does.

    R2E-Gym actions originate from XML parsing, so every value reaches
    ``to_bashcmd`` as a string (``"True"``, ``"[11, 12]"`` …). When tool calls
    arrive as native JSON (fn-calling), booleans/lists are real Python objects;
    we normalise them to the same textual form so the generated CLI command is
    byte-for-byte identical to R2E-Gym's.
    """
    if isinstance(value, bool):
        # XML form used "True"/"False" (capitalised) — keep identical.
        return "True" if value else "False"
    if isinstance(value, list):
        # R2E-Gym passes view_range as e.g. "[11, 12]".
        return "[" + ", ".join(str(v) for v in value) + "]"
    return str(value)


def tool_call_to_bashcmd(tool_name: str, arguments: Dict[str, Any]) -> str:
    """Convert a structured tool call to the equivalent in-sandbox bash command.

    Port of R2E-Gym ``Action.to_bashcmd``. The ``command`` argument (when
    present) becomes the first positional token; all other arguments become
    ``--key 'value'`` pairs, shell-quoted. ``finish``/``submit`` short-circuits
    to the same ``echo`` marker R2E-Gym uses.

    Examples:
        file_editor {command: view, path: /x, concise: True}
            -> "file_editor view --path '/x' --concise 'True'"
        execute_bash {cmd: "python s.py"}
            -> "execute_bash --cmd 'python s.py'"
        search {search_term: foo, path: /testbed}
            -> "search --search_term 'foo' --path '/testbed'"
        finish {command: submit}
            -> "echo '<<<Finished>>>'"
    """
    if not tool_name:
        return ""
    if tool_name.lower() in FINISH_TOOL_NAMES:
        return f"echo '{FINISH_MARKER}'"

    if tool_name == "str_replace_editor":
        tool_name = "file_editor"
    arguments = arguments or {}

    # Robustness: `execute_bash` has no positional argument — it expects `--cmd`.
    # Smaller models habitually reuse `file_editor`'s `command` key here (whose
    # `command` IS positional), which would emit a bare `execute_bash 'ls'` and
    # fail with "usage: execute_bash --cmd CMD". Alias `command` -> `cmd` so the
    # call still runs instead of burning a turn on a usage error.
    if tool_name.lower() == "execute_bash" and "command" in arguments and "cmd" not in arguments:
        arguments = {("cmd" if k == "command" else k): v for k, v in arguments.items()}

    cmd_parts = [shlex.quote(tool_name)]

    base_command = arguments.get("command")
    if base_command is not None:
        cmd_parts.append(shlex.quote(_to_param_str(base_command)))

    for param_key, param_value in arguments.items():
        if param_key == "command":
            continue
        cmd_parts.append(f"--{param_key}")
        cmd_parts.append(shlex.quote(_to_param_str(param_value)))

    return " ".join(cmd_parts)


# Optional schema for callers that use the str_replace_editor name. The canonical
# R2E tool list above remains unchanged; replace its file_editor entry if needed.
from copy import deepcopy as _deepcopy
STR_REPLACE_EDITOR_TOOL = _deepcopy(next(
    tool for tool in R2EGYM_TOOLS_INFO if tool["function"]["name"] == "file_editor"
))
STR_REPLACE_EDITOR_TOOL["function"]["name"] = "str_replace_editor"
