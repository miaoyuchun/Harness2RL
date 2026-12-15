"""Interactive Docker sandbox wrapping a SWE-bench task container.

The container stays alive across multiple agent steps, allowing
interactive read/write/execute operations.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ExecResult:
    output: str
    timed_out: bool
    duration: float
    exit_code: int | None = None


class DockerSandbox:
    """Interactive sandbox backed by a SWE-bench Docker container.

    The container runs `tail -f /dev/null` and stays alive so agents
    can interact with it over many steps.
    """

    def __init__(
        self,
        instance_id: str,
        dataset_name: str = "princeton-nlp/SWE-bench_Verified",
        namespace: str = "",
        run_id: str = "fleetor",
        timeout: int = 300,
    ):
        self.instance_id = instance_id
        self.dataset_name = dataset_name
        self.namespace = namespace
        self.run_id = run_id
        self.timeout = timeout

        self._client: docker.DockerClient | None = None
        self._container = None
        self._test_spec: TestSpec | None = None
        self._instance: dict | None = None

    @property
    def test_spec(self) -> TestSpec:
        if self._test_spec is None:
            raise RuntimeError("Sandbox not started. Call start() first.")
        return self._test_spec

    def start(self) -> str:
        """Create and start the Docker container. Returns the problem_statement."""
        try:
            import docker
            from datasets import load_dataset
            from swebench.harness.docker_build import build_container
            from swebench.harness.test_spec.test_spec import make_test_spec
        except ImportError as exc:
            raise ImportError("Docker SWE support requires harness2rl[docker]; see docs/swe.md.") from exc
        self._client = docker.from_env()

        ds = load_dataset(self.dataset_name, split="test")
        matches = [item for item in ds if item["instance_id"] == self.instance_id]
        if not matches:
            raise ValueError(f"Instance {self.instance_id} not found in {self.dataset_name}")
        self._instance = matches[0]

        self._test_spec = make_test_spec(self._instance, namespace=self.namespace)

        self._container = build_container(
            self._test_spec,
            self._client,
            run_id=self.run_id,
            logger=logger,
            nocache=False,
        )
        self._container.start()
        logger.info(f"Container started: {self._container.id[:12]}")

        return self._instance["problem_statement"]

    def execute(self, cmd: str, timeout: int | None = None) -> ExecResult:
        """Execute a command inside the container."""
        if self._container is None:
            raise RuntimeError("Sandbox not started.")
        from swebench.harness.docker_utils import exec_run_with_timeout
        t = timeout or self.timeout
        output, timed_out, duration = exec_run_with_timeout(self._container, cmd, timeout=t)
        return ExecResult(output=output, timed_out=timed_out, duration=duration)

    def read_file(self, path: str) -> str:
        """Read a file from the container."""
        result = self.execute(f"cat {path}")
        if result.timed_out:
            raise TimeoutError(f"Reading {path} timed out")
        return result.output

    def write_file(self, path: str, content: str) -> ExecResult:
        """Write content to a file in the container."""
        if self._container is None:
            raise RuntimeError("Sandbox not started.")
        from swebench.harness.docker_utils import write_to_container
        write_to_container(self._container, content, Path(path))
        return ExecResult(output="", timed_out=False, duration=0.0)

    def list_dir(self, path: str = "/testbed") -> str:
        """List directory contents."""
        result = self.execute(f"find {path} -maxdepth 1 -type f -o -type d | head -100")
        return result.output

    def search(self, pattern: str, path: str = "/testbed", max_results: int = 50) -> str:
        """Search for a pattern in the codebase."""
        result = self.execute(f"grep -rn '{pattern}' {path} --include='*.py' | head -{max_results}")
        return result.output

    def run_tests(self, test_cmd: str | None = None) -> ExecResult:
        """Run the evaluation test suite.

        If test_cmd is None, uses the SWE-bench eval_script.
        """
        if test_cmd:
            return self.execute(test_cmd, timeout=600)

        if self._test_spec is None:
            raise RuntimeError("No test spec available.")

        return self.execute(
            f"bash -c '{self._test_spec.eval_script}'",
            timeout=600,
        )

    def get_diff(self) -> str:
        """Get the current diff from the base commit."""
        result = self.execute("cd /testbed && git diff")
        return result.output

    def get_test_results(self) -> dict:
        """Run tests and parse results into structured format."""
        result = self.run_tests()
        fail_to_pass = json.loads(self._instance["FAIL_TO_PASS"]) if self._instance else []
        pass_to_pass = json.loads(self._instance["PASS_TO_PASS"]) if self._instance else []
        return {
            "output": result.output,
            "timed_out": result.timed_out,
            "duration": result.duration,
            "fail_to_pass": fail_to_pass,
            "pass_to_pass": pass_to_pass,
        }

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
        """Stop and remove the container."""
        if self._container and self._client:
            from swebench.harness.docker_utils import cleanup_container
            cleanup_container(self._client, self._container, logger)
            self._container = None
            logger.info("Container cleaned up.")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
