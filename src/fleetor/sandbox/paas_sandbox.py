"""PaaS sandbox for running SWE-bench tasks in remote isolated containers.

Uses the company's sandbox_paas backend (via mt-env-sidecar-sdk) to provide
fully isolated Docker containers with all project dependencies pre-installed.
This enables real test execution and reward computation.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


logger = logging.getLogger(__name__)

DOCKER_PATH = "/root/.venv/bin:/root/.local/bin:/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

# Container environment, aligned with R2E-Gym's DockerRuntime.all_env
# (r2e-gym-py3d8/src/r2egym/agenthub/runtime/docker.py). The testbed conda env
# is exposed at /root/.venv via a symlink created in _setup_conda_env(); proxy +
# optional pip index make in-sandbox `pip install` fast, and the encoding vars avoid
# UnicodeDecode issues when tools read source files.
ENCODING_ENV = {
    "PYTHONIOENCODING": "utf-8",
    "LC_ALL": "C.UTF-8",
    "LANG": "C.UTF-8",
    "LC_CTYPE": "C.UTF-8",
}

# Path to the testbed conda env baked into swebench-verified images, symlinked to
# /root/.venv so the agent's `python` (PATH starts with /root/.venv/bin) resolves
# to the env that has numpy/sklearn/django/etc. installed.
TESTBED_CONDA_ENV = "/opt/miniconda3/envs/testbed"

# Default data path for SWE-bench verified instances
DEFAULT_DATA_PATH = ""


@dataclass
class ExecResult:
    output: str
    timed_out: bool
    duration: float
    exit_code: int | None = None


class PaasSandbox:
    """Remote PaaS-based sandbox with command/file primitives and benchmark grading.

    Uses sandbox_paas backend to create isolated Docker containers that have
    all project dependencies pre-installed. Commands are executed remotely
    via the sidecar SDK.

    Key advantages over LocalSandbox:
    - Full project dependencies available (can run tests)
    - Real reward computation via test execution
    - Proper isolation (no interference with host)
    """

    def __init__(
        self,
        instance_id: str,
        dataset_name: str = "princeton-nlp/SWE-bench_Verified",
        namespace: str = "",
        testbed_root: str = "./testbeds",
        timeout: int = 300,
        # PaaS-specific config
        application_token: str | None = None,
        cluster_id: str | None = None,
        job_id: str | None = None,
        data_path: str | None = None,
        max_alive_time: int = 7200,  # 2h default for long-run
        reward_mode: str = "swebench",  # "swebench" (R2E-Gym-aligned) | "legacy" (regex)
        execute_retries: int = 2,  # retries on transient proxy/connection drops
        execute_retry_backoff: float = 2.0,
    ):
        self.instance_id = instance_id
        self.dataset_name = dataset_name
        self.namespace = namespace
        self.testbed_root = Path(testbed_root).resolve()
        self.timeout = timeout
        self.max_alive_time = max_alive_time
        self.reward_mode = reward_mode
        self.execute_retries = execute_retries
        self.execute_retry_backoff = execute_retry_backoff
        self._test_spec = None  # cached swebench TestSpec

        # PaaS authentication (env vars as fallback)
        self.application_token = application_token or os.environ.get("SANDBOX_PAAS_APPLICATION_TOKEN", "")
        self.cluster_id = cluster_id or os.environ.get("SANDBOX_PAAS_CLUSTER_ID", "")
        self.job_id = job_id or os.environ.get("SANDBOX_PAAS_JOB_ID", "")

        # Data path for SWE-bench jsonl
        self.data_path = data_path or os.environ.get("SWEBENCH_DATA_PATH", DEFAULT_DATA_PATH)

        self._instance: dict | None = None
        self._remote_container = None
        self._sandbox_router: PaaSSandboxRouter | None = None
        self._repo_path = "/testbed"

    def _load_instance(self) -> dict:
        """Load SWE-bench instance from the jsonl data file."""
        # Check local cache first. instance_id may contain '/' and ':' (r2e ids look
        # like "namanjain12/orange3_final:hash"), so sanitize it into a flat filename.
        cache_dir = self.testbed_root / ".instance_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", self.instance_id)
        cache_file = cache_dir / f"{safe_id}.json"

        if cache_file.exists():
            logger.info(f"Loading instance from cache: {cache_file}")
            return json.loads(cache_file.read_text())

        if not self.data_path:
            raise ValueError("Set data_path or SWEBENCH_DATA_PATH to a task JSONL file.")
        logger.info(f"Loading instance {self.instance_id} from {self.data_path}")
        with open(self.data_path, "r") as f:
            for line in f:
                entry = json.loads(line)
                if entry["instance_id"] == self.instance_id:
                    cache_file.write_text(json.dumps(entry, ensure_ascii=False))
                    logger.info(f"Instance cached at {cache_file}")
                    return entry

        raise ValueError(f"Instance {self.instance_id} not found in {self.data_path}")

    def start(self) -> str:
        """Create a remote sandbox container and return the problem statement."""
        try:
            from env_sidecar_sdk.sandbox.route_sandbox import PaaSSandbox as PaaSSandboxRouter, PaaSSandboxConfig
            from env_sidecar_sdk.internal.sidecar_api import SandboxConfig, RuntimeConfig, ContainerConfig
        except ImportError as exc:
            raise ImportError(
                "PaaS requires the deployment-provided env_sidecar_sdk; see docs/swe.md."
            ) from exc
        self._instance = self._load_instance()

        docker_image = self._instance["docker_image"]
        logger.info(f"Starting PaaS sandbox for {self.instance_id} with image {docker_image}")

        # Configure PaaS sandbox router
        config = PaaSSandboxConfig(
            application_token=self.application_token,
            cluster_id=self.cluster_id,
        )
        if self.job_id:
            config.job_id = self.job_id
        self._sandbox_router = PaaSSandboxRouter(config)

        # Create container config. Docker container names must match
        # ^[a-zA-Z0-9][a-zA-Z0-9_.-]+$, but r2e instance_ids carry '/' and ':'
        # (e.g. "namanjain12/orange3_final:hash") — sanitize before use.
        safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", self.instance_id)
        container_name = f"fleetor-{safe_id}-{uuid.uuid4().hex[:8]}"
        runtime_config = RuntimeConfig(
            max_idle_time=1200,  # 20 min idle timeout
            max_alive_time=self.max_alive_time,
        )
        container_config = ContainerConfig(
            image=docker_image,
            name=container_name,
            command="tail -f /dev/null",
            cpus=1,
            memory="2g",
            env={
                "PATH": DOCKER_PATH,
                **{
                    name: os.environ[f"FLEETOR_SANDBOX_{name}"]
                    for name in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY")
                    if os.environ.get(f"FLEETOR_SANDBOX_{name}")
                },
                **ENCODING_ENV,
            },
        )
        sandbox_config = SandboxConfig(
            runtime_config=runtime_config,
            container_config=container_config,
        )

        # Create and start the remote container
        self._remote_container = self._sandbox_router.create_sandbox(sandbox_config)
        self._remote_container.start()
        logger.info(f"PaaS sandbox started: {self._remote_container.sandbox_id}")

        # Verify container is working
        result = self._remote_container.run("echo 'sandbox ready'", self._repo_path)
        logger.info(f"Sandbox verify: exit_code={result.exit_code}, content={result.content.strip()}")

        # Setup test script from dataset entry
        self._setup_test_script()

        # Align the in-sandbox Python environment with R2E-Gym: symlink the
        # testbed conda env to /root/.venv (so the agent's `python` and the tool
        # scripts resolve to the env that has the project deps), and configure a
        # configured pip index. MUST run before _setup_tool_scripts so the tool-script
        # shebang (#!/root/.venv/bin/python) resolves.
        self._setup_conda_env()

        # Install the R2E-Gym in-sandbox tool scripts (execute_bash, file_editor,
        # search, finish) onto PATH so r2egym tool-calls resolve. The stock
        # swebench images do not ship these.
        self._setup_tool_scripts()

        return self._instance["problem_statement"]

    def _setup_test_script(self):
        """Write the run_tests.sh script into the container.

        The SWE-bench dataset includes a pre-built evaluation script in the
        'run_tests' field. We write it to /run_tests.sh and make it executable.

        r2e images (no "swebench" in docker_image) already bake the run script at
        /testbed/run_tests.sh, so nothing to install — run_tests() handles them.
        """
        image = self.docker_image if self._instance is not None else ""
        if "swebench" not in image:
            logger.info("r2e image: run_tests.sh is baked at /testbed; skipping upload")
            return

        run_tests_content = self._instance.get("run_tests", "")
        if not run_tests_content:
            logger.warning("No run_tests script found in instance data")
            return

        # Write the script content via echo (to avoid needing file upload)
        import tempfile
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".sh", delete=False)
        tmp.write(run_tests_content)
        tmp.flush()
        tmp.close()

        try:
            self._remote_container.upload_file(tmp.name, "/run_tests.sh")
            self._remote_container.run("chmod +x /run_tests.sh", "/")
            logger.info("run_tests.sh uploaded and configured")
        finally:
            os.unlink(tmp.name)

    def _setup_conda_env(self):
        """Expose the testbed environment and optionally configure its pip index.

        Replicates R2E-Gym's ``setup_env_swebench`` (r2e-gym-py3d8
        ``runtime/docker.py``): symlink ``/opt/miniconda3/envs/testbed`` to
        ``/root/.venv`` (the first entry on PATH) so the agent's ``python`` and
        the vendored tool scripts run inside the env that has the project deps
        (numpy/sklearn/django/...) installed; point pip at the internal mirror so
        in-sandbox installs are fast; and install pytest/chardet into that env.

        All steps are best-effort: a non-conda image (no /opt/miniconda3) only
        logs a warning rather than failing the episode.
        """
        # 1) Symlink the testbed env -> /root/.venv (skip if already present).
        #    swebench images: conda env at /opt/miniconda3/envs/testbed.
        #    r2e images: a venv at /testbed/.venv (no conda).
        image = self.docker_image if self._instance is not None else ""
        venv_src = TESTBED_CONDA_ENV if "swebench" in image else "/testbed/.venv"
        self.execute(
            f"test -e /root/.venv || ln -s {venv_src} /root/.venv",
            timeout=60,
        )

        # Optional container-specific package index; no deployment mirror is built in.
        index_url = os.environ.get("FLEETOR_SANDBOX_PIP_INDEX_URL", "")
        if index_url:
            quoted_index = shlex.quote(index_url)
            self.execute(
                f"python -m pip config set global.index-url {quoted_index}",
                timeout=60,
            )

        # Tool dependencies remain installed in the sandbox's testbed environment.
        result = self.execute(
            "python -m pip install --quiet pytest chardet || true",
            timeout=300,
        )
        # Sanity log: which python the agent will actually use.
        check = self.execute("which python && python --version 2>&1", timeout=30)
        logger.info(
            f"[PaasSandbox] conda env aligned | python={check.output.strip()[:120]} | "
            f"deps_exit={result.exit_code}"
        )

    def _setup_tool_scripts(self):
        """Install the vendored R2E-Gym tool scripts onto PATH in the container.

        Installs ``execute_bash``, ``file_editor``, ``search``, ``finish`` into
        ``/usr/local/bin`` (already on PATH) so that r2egym tool-calls translated
        by ``tool_call_to_bashcmd`` resolve. The stock swebench/sweb.eval.* images
        do not ship these scripts (R2E-Gym bakes them into its own image family).

        The vendored scripts carry the original ``#!/root/.venv/bin/python``
        shebang and are installed verbatim — ``_setup_conda_env`` has already
        symlinked ``/root/.venv`` to the testbed conda env, so the scripts run in
        the env that has the project deps + chardet. (Previously we rewrote the
        shebang to system python3 as a workaround for the missing symlink, which
        bypassed the testbed env and broke imports like numpy.)
        """
        try:
            from fleetor.env.swe.r2egym_tool_scripts_loader import (
                load_all_tool_scripts,
            )
        except Exception as e:
            logger.warning(f"Could not load vendored tool scripts: {e}")
            return

        import tempfile

        scripts = load_all_tool_scripts()
        installed = []
        for name, source in scripts.items():
            tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False)
            tmp.write(source)
            tmp.flush()
            tmp.close()
            dest = f"/usr/local/bin/{name}"
            try:
                self._remote_container.upload_file(tmp.name, dest)
                self._remote_container.run(f"chmod +x {dest}", "/")
                installed.append(name)
            except Exception as e:
                logger.warning(f"Failed to install tool script '{name}': {e}")
            finally:
                os.unlink(tmp.name)

        logger.info(f"R2E-Gym tool scripts installed: {installed}")


    def execute(self, cmd: str, timeout: int | None = None,
                max_output_chars: int | None = 100000) -> ExecResult:
        """Execute a shell command in the remote sandbox.

        Transient transport failures (PaaS proxy drops, connection resets) surface
        as exceptions from the sidecar client; these are retried with exponential
        backoff. A genuine in-container command timeout (exit_code 124) is returned
        normally and never retried. Non-zero exit codes (e.g. test failures) are
        also returned as-is.

        ``max_output_chars`` caps the returned output (default 100k — a sane
        limit for showing an agent a command's stdout). Pass ``None`` to disable
        truncation entirely; reward grading uses this so the trailing pytest
        summary of ``/run_tests.sh`` (after a ~300k-char build log) is not dropped.
        """
        if self._remote_container is None:
            raise RuntimeError("Sandbox not started. Call start() first.")

        t = timeout or self.timeout
        # Wrap with timeout and PATH; use bash -c to support compound commands
        escaped_cmd = cmd.replace("'", "'\\''")
        command = f"export PATH={DOCKER_PATH} && timeout {t} bash -c '{escaped_cmd}'"

        attempts = max(1, self.execute_retries + 1)
        last_err: Exception | None = None
        for attempt in range(attempts):
            start = time.time()
            try:
                result = self._remote_container.run(command, self._repo_path)
                duration = time.time() - start

                output = result.content
                # Remove ANSI escape codes
                output = re.sub(r"\x1b\[[0-9;]*m|\r", "", output)

                if result.exit_code == 124:
                    return ExecResult(
                        output=f"Command timed out after {t}s",
                        timed_out=True,
                        duration=duration,
                        exit_code=124,
                    )

                return ExecResult(
                    output=output if max_output_chars is None else output[:max_output_chars],
                    timed_out=False,
                    duration=duration,
                    exit_code=result.exit_code,
                )
            except Exception as e:
                duration = time.time() - start
                error_msg = str(e)
                last_err = e
                timed_out = "timeout" in error_msg.lower() or "timed out" in error_msg.lower()
                # Don't retry genuine timeouts; the command ran its full budget.
                if timed_out or attempt + 1 >= attempts:
                    return ExecResult(
                        output=f"Error: {error_msg}",
                        timed_out=timed_out,
                        duration=duration,
                        exit_code=-1,
                    )
                delay = self.execute_retry_backoff * (2 ** attempt)
                logger.warning(
                    f"[PaasSandbox] execute transient error "
                    f"(attempt {attempt + 1}/{attempts}): {error_msg}; retrying in {delay:.1f}s"
                )
                time.sleep(delay)

        # Unreachable (loop returns), but keep a defensive fallback.
        return ExecResult(
            output=f"Error: {last_err}",
            timed_out=False,
            duration=0.0,
            exit_code=-1,
        )

    def read_file(self, path: str) -> str:
        """Read a file from the remote sandbox."""
        resolved = self._resolve_path(path)
        result = self.execute(f"cat {resolved}", timeout=30)
        if result.exit_code != 0:
            return f"Error reading {path}: {result.output}"
        return result.output

    def write_file(self, path: str, content: str) -> ExecResult:
        """Write content to a file in the remote sandbox."""
        resolved = self._resolve_path(path)
        # Use heredoc to write content safely
        # Escape any single quotes in content
        escaped = content.replace("'", "'\\''")
        cmd = f"mkdir -p $(dirname {resolved}) && cat > {resolved} << 'FLEETOR_EOF'\n{content}\nFLEETOR_EOF"
        return self.execute(cmd, timeout=30)

    def list_dir(self, path: str = "/testbed") -> str:
        """List directory contents in the remote sandbox."""
        resolved = self._resolve_path(path)
        result = self.execute(f"ls -la {resolved}", timeout=30)
        return result.output

    def search(self, pattern: str, path: str = "/testbed", max_results: int = 50) -> str:
        """Search for a pattern in the codebase using grep."""
        resolved = self._resolve_path(path)
        result = self.execute(
            f"grep -rn '{pattern}' {resolved} --include='*.py' | head -n {max_results}",
            timeout=60,
        )
        return result.output

    def run_tests(self, test_cmd: str | None = None,
                  max_output_chars: int | None = 100000) -> ExecResult:
        """Run tests in the remote sandbox.

        Uses the pre-configured /run_tests.sh script that comes with
        the SWE-bench Docker image, which has all the correct test
        configuration for the specific instance.

        The script is invoked via ``bash -x -c '/run_tests.sh'`` to match
        R2E-Gym exactly (the ``-x`` trace makes the executed ``test_cmd`` appear
        in the output, which the swebench log parser splits on). For the
        requests / django-16502 images we unset proxy env vars first, also
        matching R2E-Gym.

        ``max_output_chars`` is forwarded to ``execute``. It defaults to 100k so
        that when an AGENT calls run_tests as a tool, the output stays bounded
        (it must fit the agent's context). REWARD grading must instead pass
        ``max_output_chars=None`` to get the COMPLETE log — otherwise the trailing
        pytest summary (after a ~300k-char build log) is dropped and swebench
        grades an empty result. Everything else — the ``bash -x`` trace, the proxy
        unset for requests/django-16502 — is unchanged.
        """
        if test_cmd:
            return self.execute(test_cmd, timeout=600, max_output_chars=max_output_chars)

        image = self.docker_image if self._instance is not None else ""
        if "swebench" not in image:
            # r2e image: the run script is baked at /testbed/run_tests.sh and runs
            # `pytest -rA r2e_tests`, but the test files live at /r2e_tests — symlink
            # them under the repo dir first (mirrors r2e run_tests, docker.py:1457),
            # then run. Strip ANSI so the pytest parser sees clean PASSED/FAILED lines.
            run_cmd = (
                "ln -sf /r2e_tests /testbed/r2e_tests 2>/dev/null; "
                "cd /testbed && bash run_tests.sh 2>&1 | sed -E 's/\\x1b\\[[0-9;]*m//g'"
            )
            return self.execute(run_cmd, timeout=600, max_output_chars=max_output_chars)

        if "psf_1776_requests" in image or "django_1776_django-16502" in image:
            run_cmd = (
                "bash -x -c 'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY "
                "&& /run_tests.sh'"
            )
        else:
            run_cmd = "bash -x -c '/run_tests.sh'"
        return self.execute(run_cmd, timeout=600, max_output_chars=max_output_chars)

    def _build_test_spec(self):
        """Build (and cache) the swebench TestSpec for this instance."""
        if self._test_spec is None:
            from fleetor.sandbox.swebench_grading import build_test_spec

            if self._instance is None:
                self._instance = self._load_instance()
            self._test_spec = build_test_spec(self._instance)
        return self._test_spec

    def calculate_reward(self) -> float:
        """Calculate reward by running tests and grading (R2E-Gym-aligned).

        Routes by ``docker_image`` exactly like r2e-gym's ``_calculate_reward``
        (runtime/docker.py:1866):
          - ``"swebench" in image``  -> swebench grading (FAIL_TO_PASS/PASS_TO_PASS).
          - else (r2e images, e.g. ``namanjain12/<repo>_final``) -> r2e grading
            (run the baked ``/testbed/run_tests.sh`` pytest, parse, and compare the
            ``{test: status}`` dict against the instance's ``expected_output_json``).
          - ``swesmith``/``swerebench`` images: stubbed (no such data this phase).

        ``reward_mode="legacy"`` forces the old regex heuristic (swebench only).

        Returns 1.0 on success, 0.0 otherwise.
        """
        if self.reward_mode == "legacy":
            return self._calculate_reward_legacy()

        image = self.docker_image if self._instance is not None else ""
        if "swebench" in image:
            return self._calculate_reward_swebench()
        if "swesmith" in image or "swerebench" in image:
            logger.warning(
                f"swesmith/swerebench reward not ported yet for {image}; returning 0.0"
            )
            return 0.0
        # Default r2e path (R2E-Gym-Subset / namanjain12 images).
        return self._calculate_reward_r2e()

    def _calculate_reward_swebench(self) -> float:
        """SWE-bench grading: run /run_tests.sh, require FULL resolution
        (all FAIL_TO_PASS pass and all PASS_TO_PASS still pass). Byte-for-byte
        consistent with R2E-Gym's ``_calculate_reward_swebench``.
        """
        result = self.run_tests(max_output_chars=None)  # reward needs the COMPLETE log
        # R2E-Gym treats a non-zero run_tests exit code as failure.
        if result.exit_code is None or result.timed_out or result.exit_code != 0:
            logger.warning(
                f"Test run failed (exit={result.exit_code}, timed_out={result.timed_out}); "
                f"output head: {result.output[:200]}"
            )
            return 0.0

        try:
            from fleetor.sandbox.swebench_grading import compute_swebench_reward

            test_spec = self._build_test_spec()
            reward = compute_swebench_reward(test_spec, result.output)
            logger.info(
                f"swebench reward for {self.instance_id}: {reward} "
                f"(f2p={len(self.fail_to_pass)}, p2p={len(self.pass_to_pass)})"
            )
            return float(reward)
        except Exception as e:
            logger.error(f"swebench grading failed for {self.instance_id}: {e}")
            return 0.0

    def _calculate_reward_r2e(self) -> float:
        """R2E grading: run the baked r2e test harness, parse, and compare against
        the instance's ``expected_output_json``.

        Port of r2e-gym ``_calculate_reward_r2e`` (runtime/docker.py:1794). The r2e
        image bakes the test files at ``/r2e_tests`` and the run script at
        ``/testbed/run_tests.sh`` (``pytest -rA r2e_tests``), but the script expects
        ``r2e_tests`` under the repo dir — so ``run_tests`` first symlinks
        ``/r2e_tests -> /testbed/r2e_tests``. We parse the pytest output into
        ``{test: STATUS}`` and require it to EXACTLY match ``expected_output_json``
        (same length, every key present with identical status), reward 1.0 else 0.0.
        """
        result = self.run_tests(max_output_chars=None)  # reward needs the COMPLETE log
        if result.timed_out:
            logger.warning(f"r2e test run timed out for {self.instance_id}")
            return 0.0

        try:
            expected_json = self._instance.get("expected_output_json")
            if not expected_json:
                logger.error(f"r2e: no expected_output_json for {self.instance_id}")
                return 0.0
            expected = json.loads(expected_json) if isinstance(expected_json, str) else dict(expected_json)

            from fleetor.sandbox.r2e_log_parser import parse_log_fn, decolor_dict_keys

            repo_name = self._instance.get("repo_name") or ""
            parse = parse_log_fn(repo_name)(result.output)
            parse = decolor_dict_keys(parse)
            expected = decolor_dict_keys(expected)
            # Align on key prefix before the first " - " (mirrors r2e docker.py:1811-1812).
            parse = {k.split(" - ")[0]: parse[k] for k in sorted(parse.keys())}
            expected = {k.split(" - ")[0]: expected[k] for k in sorted(expected.keys())}

            if len(parse) != len(expected):
                reward = 0.0
            else:
                match = True
                for k in parse.keys():
                    if not k:
                        continue
                    if k not in expected or parse[k] != expected[k]:
                        match = False
                        break
                reward = 1.0 if match else 0.0

            logger.info(
                f"r2e reward for {self.instance_id}: {reward} "
                f"(repo={repo_name}, parsed={len(parse)}, expected={len(expected)})"
            )
            return float(reward)
        except Exception as e:
            logger.error(f"r2e grading failed for {self.instance_id}: {e}")
            return 0.0

    def _calculate_reward_legacy(self) -> float:
        """Legacy regex-based reward (pre-alignment). Kept for backward-compat."""
        result = self.run_tests(max_output_chars=None)  # reward needs the COMPLETE log
        if result.exit_code is None or result.timed_out:
            logger.warning(f"Test execution failed or timed out: {result.output[:200]}")
            return 0.0

        # Parse test results
        test_output = result.output
        fail_to_pass = self.fail_to_pass
        pass_to_pass = self.pass_to_pass

        logger.info(f"calculate_reward: test output length={len(test_output)}, exit_code={result.exit_code}")
        # Log lines containing test names for debugging
        for test in (fail_to_pass or []):
            short = test.split("::")[-1] if "::" in test else test
            matching_lines = [l.strip() for l in test_output.split("\n") if short in l]
            logger.info(f"  Lines matching '{short}': {matching_lines[:5]}")

        if not fail_to_pass:
            logger.warning("No FAIL_TO_PASS tests defined")
            return 0.0

        # Check if FAIL_TO_PASS tests now pass
        all_f2p_pass = all(
            self._check_test_passed(test, test_output) for test in fail_to_pass
        )
        logger.info(f"FAIL_TO_PASS check: {all_f2p_pass} ({len(fail_to_pass)} tests)")

        if not all_f2p_pass:
            return 0.0

        # Check PASS_TO_PASS tests still pass (if any)
        if pass_to_pass:
            p2p_results = [self._check_test_not_failed(test, test_output) for test in pass_to_pass]
            all_p2p_pass = all(p2p_results)
            failed_count = sum(1 for r in p2p_results if not r)
            logger.info(f"PASS_TO_PASS check: {all_p2p_pass} ({failed_count}/{len(pass_to_pass)} failed)")
            if not all_p2p_pass:
                return 0.0

        return 1.0

    def _check_test_passed(self, test_name: str, test_output: str) -> bool:
        """Check if a specific test passed in the test output.

        Handles multiple test runner output formats:
        - pytest: "PASSED test_name" / "test_name PASSED" / "file::test_name PASSED"
        - sympy bin/test: "test_PythonCodePrinter ok" (space then ok)
        - unittest: "test_name ... ok"
        - django: "test_name ... ok" or just "OK" at end
        """
        short_name = test_name.split("::")[-1] if "::" in test_name else test_name

        # Build a regex pattern for exact word boundary matching of the test name
        # to avoid "test_Foo" matching "test_FooBar"
        name_pattern = re.escape(short_name) + r'(?!\w)'

        # Check for explicit FAILED first (takes priority)
        for line in test_output.split("\n"):
            if re.search(name_pattern, line):
                stripped = line.strip()
                # pytest: "FAILED test_name" or "test_name FAILED"
                if "FAILED" in stripped or "FAIL" in stripped:
                    # Make sure it's a result line (ends with FAIL/FAILED or has ... FAIL)
                    if re.search(r'(FAILED|FAIL)\s*$', stripped):
                        return False
                    if re.search(r'\.\.\.\s*(FAIL|fail)\s*$', stripped):
                        return False

        # pytest format: "PASSED" on same line as test name
        for line in test_output.split("\n"):
            if re.search(name_pattern, line) and "PASSED" in line:
                return True

        # sympy/unittest format: "test_name ok" or "test_name ... ok" or "test_name ...ok"
        for line in test_output.split("\n"):
            if re.search(name_pattern, line):
                stripped = line.strip()
                # Match "ok" at end of line (with optional leading dots/spaces)
                # Handles: "test_name ok", "test_name ... ok", "test_name ...ok"
                if re.search(r'(\.\.\.\s*|\s+)ok\s*$', stripped, re.IGNORECASE):
                    return True
                # sympy verbose: "test_name [OK]"
                if "[OK]" in line or "[ OK ]" in line:
                    return True

        # Full-name match with PASSED
        if f"PASSED {test_name}" in test_output:
            return True
        if f"{test_name} PASSED" in test_output:
            return True

        return False

    def _check_test_not_failed(self, test_name: str, test_output: str) -> bool:
        """Check if a PASS_TO_PASS test did not fail (either passed or wasn't run)."""
        short_name = test_name.split("::")[-1] if "::" in test_name else test_name
        name_pattern = re.escape(short_name) + r'(?!\w)'
        for line in test_output.split("\n"):
            if re.search(name_pattern, line):
                stripped = line.strip()
                # Check for failure result at end of line
                if re.search(r'(FAILED|FAIL|ERROR)\s*$', stripped):
                    return False
                if re.search(r'(\.\.\.\s*|\s+)(fail|error)\s*$', stripped, re.IGNORECASE):
                    return False
        return True

    def get_diff(self) -> str:
        """Get the current git diff in the remote sandbox."""
        result = self.execute("git add -A && git diff --cached", timeout=60)
        return result.output

    def _resolve_path(self, path: str) -> str:
        """Resolve agent paths. In PaaS sandbox, /testbed is the actual path."""
        if path.startswith("/testbed"):
            return path
        elif path.startswith("/"):
            return path
        else:
            return f"{self._repo_path}/{path}"

    @property
    def problem_statement(self) -> str:
        if self._instance is None:
            raise RuntimeError("Sandbox not started.")
        return self._instance["problem_statement"]

    @property
    def fail_to_pass(self) -> list[str]:
        if self._instance is None:
            return []
        val = self._instance.get("FAIL_TO_PASS", "[]")
        if isinstance(val, str):
            return json.loads(val)
        return val

    @property
    def pass_to_pass(self) -> list[str]:
        if self._instance is None:
            return []
        val = self._instance.get("PASS_TO_PASS", "[]")
        if isinstance(val, str):
            return json.loads(val)
        return val

    @property
    def docker_image(self) -> str:
        if self._instance is None:
            raise RuntimeError("Sandbox not started.")
        return self._instance["docker_image"]

    def stop(self):
        """Stop and destroy the remote sandbox container."""
        if self._remote_container:
            try:
                self._remote_container.stop()
                logger.info(f"PaaS sandbox stopped: {self._remote_container.sandbox_id}")
            except Exception as e:
                logger.warning(f"Error stopping sandbox: {e}")
            self._remote_container = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
