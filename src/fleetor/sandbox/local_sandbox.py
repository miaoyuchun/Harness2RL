"""Local sandbox for running SWE-bench tasks without Docker.

Provides the same interface as DockerSandbox but executes commands
directly on the local filesystem using subprocess.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ExecResult:
    output: str
    timed_out: bool
    duration: float
    exit_code: int | None = None


class LocalSandbox:
    """Local subprocess-based sandbox with the same interface as DockerSandbox.

    Instead of running commands inside a Docker container, this sandbox:
    - Clones the target repo locally (or reuses an existing clone)
    - Checks out the base commit
    - Executes agent commands via subprocess in the testbed directory

    Agent paths using `/testbed/...` are mapped to the local testbed directory.
    """

    def __init__(
        self,
        instance_id: str,
        dataset_name: str = "princeton-nlp/SWE-bench_Verified",
        namespace: str = "",
        testbed_root: str = "./testbeds",
        timeout: int = 300,
    ):
        self.instance_id = instance_id
        self.dataset_name = dataset_name
        self.namespace = namespace
        self.testbed_root = Path(testbed_root).resolve()
        self.timeout = timeout

        self._instance: dict | None = None
        self._testbed_path: Path | None = None

    @property
    def testbed_path(self) -> Path:
        if self._testbed_path is None:
            raise RuntimeError("Sandbox not started. Call start() first.")
        return self._testbed_path

    def _load_instance_from_api(self) -> dict:
        """Load a single SWE-bench instance via HuggingFace datasets API."""
        import urllib.request

        # Check local cache first
        cache_dir = self.testbed_root / ".instance_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{self.instance_id}.json"

        if cache_file.exists():
            logger.info(f"Loading instance from cache: {cache_file}")
            return json.loads(cache_file.read_text())

        logger.info(f"Fetching instance {self.instance_id} from HuggingFace API...")
        # Paginate through the dataset to find our instance
        for offset in range(0, 1000, 100):
            url = (
                f"https://datasets-server.huggingface.co/rows"
                f"?dataset={self.dataset_name}&config=default&split=test"
                f"&offset={offset}&length=100"
            )
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read())
                for row_data in data["rows"]:
                    row = row_data["row"]
                    if row["instance_id"] == self.instance_id:
                        # Cache for future use
                        cache_file.write_text(json.dumps(row, ensure_ascii=False))
                        logger.info(f"Instance cached at {cache_file}")
                        return row

        raise ValueError(f"Instance {self.instance_id} not found in {self.dataset_name}")

    def start(self) -> str:
        """Load SWE-bench instance, clone repo, checkout base commit."""
        self._instance = self._load_instance_from_api()

        repo = self._instance["repo"]  # e.g. "django/django"
        base_commit = self._instance["base_commit"]

        self._testbed_path = self.testbed_root / self.instance_id
        self.testbed_root.mkdir(parents=True, exist_ok=True)

        if not (self._testbed_path / ".git").exists():
            logger.info(f"Cloning {repo} (shallow) to {self._testbed_path}")
            clone_url = f"https://github.com/{repo}.git"
            # Shallow clone at the specific commit for speed
            subprocess.run(
                ["git", "init", str(self._testbed_path)],
                check=True,
                capture_output=True,
                timeout=30,
            )
            subprocess.run(
                ["git", "remote", "add", "origin", clone_url],
                cwd=self._testbed_path,
                check=True,
                capture_output=True,
                timeout=10,
            )
            logger.info(f"Fetching commit {base_commit}...")
            subprocess.run(
                ["git", "fetch", "--depth=1", "origin", base_commit],
                cwd=self._testbed_path,
                check=True,
                timeout=300,
            )
            logger.info("Checking out FETCH_HEAD (this may take a while on network filesystems)...")
            subprocess.run(
                ["git", "checkout", "FETCH_HEAD"],
                cwd=self._testbed_path,
                check=True,
                capture_output=True,
                timeout=600,
            )
        else:
            logger.info(f"Reusing existing clone at {self._testbed_path}")
            # Reset to base commit
            logger.info(f"Checking out base commit {base_commit}")
            subprocess.run(
                ["git", "fetch", "--depth=1", "origin", base_commit],
                cwd=self._testbed_path,
                capture_output=True,
                timeout=300,
            )
            subprocess.run(
                ["git", "checkout", "-f", base_commit],
                cwd=self._testbed_path,
                capture_output=True,
                timeout=60,
            )
            subprocess.run(
                ["git", "clean", "-fdx"],
                cwd=self._testbed_path,
                capture_output=True,
                timeout=60,
            )

        logger.info(f"LocalSandbox ready: {self._testbed_path}")
        return self._instance["problem_statement"]

    def _resolve_path(self, path: str) -> Path:
        """Map agent paths (/testbed/...) to the actual local testbed path."""
        if path.startswith("/testbed/"):
            return self.testbed_path / path[len("/testbed/"):]
        elif path.startswith("/testbed"):
            return self.testbed_path / path[len("/testbed"):]
        else:
            # Treat as relative to testbed
            return self.testbed_path / path.lstrip("/")

    def execute(self, cmd: str, timeout: int | None = None) -> ExecResult:
        """Execute a shell command in the testbed directory."""
        t = timeout or self.timeout
        start = time.time()
        try:
            result = subprocess.run(
                ["bash", "-c", cmd],
                cwd=self.testbed_path,
                capture_output=True,
                text=True,
                timeout=t,
            )
            duration = time.time() - start
            output = result.stdout + result.stderr
            return ExecResult(
                output=output[:100000],
                timed_out=False,
                duration=duration,
                exit_code=result.returncode,
            )
        except subprocess.TimeoutExpired:
            duration = time.time() - start
            return ExecResult(
                output=f"Command timed out after {t}s",
                timed_out=True,
                duration=duration,
                exit_code=None,
            )
        except Exception as e:
            duration = time.time() - start
            return ExecResult(
                output=f"Error: {e}",
                timed_out=False,
                duration=duration,
                exit_code=-1,
            )

    def read_file(self, path: str) -> str:
        """Read a file from the testbed."""
        resolved = self._resolve_path(path)
        try:
            return resolved.read_text(errors="replace")
        except FileNotFoundError:
            return f"Error: file not found: {path}"
        except Exception as e:
            return f"Error reading {path}: {e}"

    def write_file(self, path: str, content: str) -> ExecResult:
        """Write content to a file in the testbed."""
        resolved = self._resolve_path(path)
        try:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved.write_text(content)
            return ExecResult(output="", timed_out=False, duration=0.0)
        except Exception as e:
            return ExecResult(output=f"Error writing file: {e}", timed_out=False, duration=0.0, exit_code=-1)

    def list_dir(self, path: str = "/testbed") -> str:
        """List directory contents."""
        resolved = self._resolve_path(path)
        try:
            entries = sorted(resolved.iterdir())
            lines = []
            for entry in entries[:100]:
                prefix = "d " if entry.is_dir() else "f "
                lines.append(prefix + str(entry))
            return "\n".join(lines)
        except FileNotFoundError:
            return f"Error: directory not found: {path}"
        except Exception as e:
            return f"Error: {e}"

    def search(self, pattern: str, path: str = "/testbed", max_results: int = 50) -> str:
        """Search for a pattern in the codebase using grep."""
        resolved = self._resolve_path(path)
        result = subprocess.run(
            ["grep", "-rn", pattern, str(resolved), "--include=*.py"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        lines = result.stdout.strip().split("\n")[:max_results]
        return "\n".join(lines)

    def run_tests(self, test_cmd: str | None = None) -> ExecResult:
        """Run tests in the testbed."""
        if test_cmd:
            return self.execute(test_cmd, timeout=600)

        # Use fail_to_pass tests as default
        tests = self.fail_to_pass
        if tests:
            test_str = " ".join(tests)
            return self.execute(f"python -m pytest {test_str} -x -v", timeout=600)
        else:
            return self.execute("python -m pytest --tb=short", timeout=600)

    def get_diff(self) -> str:
        """Get the current git diff."""
        result = self.execute("git diff")
        return result.output

    @property
    def problem_statement(self) -> str:
        if self._instance is None:
            raise RuntimeError("Sandbox not started.")
        return self._instance["problem_statement"]

    @property
    def fail_to_pass(self) -> list[str]:
        if self._instance is None:
            return []
        return json.loads(self._instance["FAIL_TO_PASS"])

    @property
    def pass_to_pass(self) -> list[str]:
        if self._instance is None:
            return []
        return json.loads(self._instance["PASS_TO_PASS"])

    def stop(self):
        """No-op for local sandbox. Testbed is preserved for inspection."""
        logger.info(f"LocalSandbox stopped (testbed preserved at {self._testbed_path})")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
