"""Run the retained tool CLIs on a synthetic file in a temporary directory.

This is a controlled local tool test, not a sandbox for model-generated commands.
No model, dataset, SDK, Docker daemon, network, or training framework is required.
"""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from fleetor.env.swe.r2egym_tool_scripts_loader import load_all_tool_scripts
from fleetor.env.swe.r2egym_tools import tool_call_to_bashcmd


def run_demo():
    with tempfile.TemporaryDirectory(prefix="harness2rl-tools-") as temp:
        root = Path(temp)
        scripts = root / "tools"
        scripts.mkdir()
        for name, source in load_all_tool_scripts().items():
            (scripts / name).write_text(source)
        env = dict(os.environ, FLEETOR_EDITOR_STATE_FILE=str(root / "editor-history.json"))
        outputs = {}

        def run(name, **arguments):
            args = shlex.split(tool_call_to_bashcmd(name, arguments))
            result = subprocess.run([sys.executable, str(scripts / args[0]), *args[1:]],
                                    cwd=root, env=env, text=True, capture_output=True, timeout=30)
            if result.returncode or "ERROR:" in result.stdout:
                raise RuntimeError(result.stdout + result.stderr)
            outputs[name] = result.stdout
            return result.stdout

        target = root / "hello world.py"
        original = "def answer():\n    return 41\n"
        run("file_editor", command="create", path=str(target), file_text=original)
        assert target.read_text() == original
        run("str_replace_editor", command="str_replace", path=str(target),
            old_str="return 41", new_str="return 42")
        assert "return 42" in target.read_text()
        run("file_editor", command="insert", path=str(target), insert_line=0, new_str="# fixture")
        assert target.read_text().startswith("# fixture")
        run("file_editor", command="undo_edit", path=str(target))
        assert not target.read_text().startswith("# fixture")
        assert "return 42" in run("file_editor", command="view", path=str(target), view_range=[1, -1])
        assert "return 42" in run("search", search_term="return 42", path=str(target))
        code = "import runpy; assert runpy.run_path('hello world.py')['answer']() == 42; print('PASS')"
        assert "PASS" in run("execute_bash", cmd=shlex.join([sys.executable, "-c", code]))
        # finish's CLI is also retained; reward calculation belongs to the environment.
        finished = subprocess.run([sys.executable, str(scripts / "finish"), "submit"],
                                  cwd=root, env=env, text=True, capture_output=True, timeout=30)
        assert finished.returncode == 0 and "<<<Finished>>>" in finished.stdout
        return {"create_edit_insert_undo_view": "PASS", "search": "PASS",
                "execute_bash": "PASS", "finish": "PASS", "temporary_files_cleaned": True}


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
