"""OpenClaw sandbox for running OpenClaw tasks in remote containers.

The OpenClaw sandbox works differently from SWE-bench:
- A container runs the OpenClaw agent internally
- The container's agent makes LLM requests to a local HTTP proxy
- Our proxy intercepts those requests and forwards them to the actual LLM
- The container signals completion via polling get_status()

Integration with fleetor:
- In multi-agent mode, the planner can still spawn sub-agents that provide
  different "perspectives" via the proxy (e.g., one for coding, one for review)
- The proxy can intercept and modify/enrich LLM requests before forwarding
- Reward is determined by the sandbox's final result (resolved/unresolved)
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import socket
import tarfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from typing import Any, Callable, Dict, List, Optional


logger = logging.getLogger(__name__)

# Default task directory
DEFAULT_TASK_B64_DIR = ""


@dataclass
class OpenClawTurn:
    """Record of a single LLM turn in the OpenClaw episode."""
    turn_num: int
    timestamp: float
    messages_count: int
    has_tools: bool
    tools_count: int
    # Response info
    finish_reason: str = ""
    has_tool_calls: bool = False
    tool_calls_count: int = 0
    tool_names: List[str] = field(default_factory=list)


@dataclass
class OpenClawResult:
    """Result from running an OpenClaw episode."""
    status: str  # "resolved", "unresolved", "timeout", "error"
    reward: float
    turns: List[OpenClawTurn] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    job_id: str = ""
    session_id: str = ""


# ============================================================================
# pssdk wrapper with retry and custom methods
# ============================================================================


# ============================================================================
# HTTP Proxy Server
# ============================================================================
class _ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class _ProxyHandler(BaseHTTPRequestHandler):
    """Handles LLM requests from the OpenClaw sandbox container.

    The sandbox sends OpenAI chat completion requests to this proxy.
    We intercept them, call our LLM forward function, and return the response.
    """

    def do_POST(self):
        try:
            content_length = int(self.headers.get('Content-Length', 0))
            post_data = self.rfile.read(content_length)
            request = json.loads(post_data)

            # Call the LLM forward function
            response_data = self.server.llm_forward(request)

            # Track the turn
            if self.server.turn_tracker is not None:
                self.server.turn_tracker(request, response_data)

            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(response_data).encode('utf-8'))

        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            logger.error(f"[OpenClaw Proxy] Error: {e}")
            try:
                self.send_response(500)
                self.end_headers()
            except Exception:
                pass

    def do_GET(self):
        """Handle health checks and model listing."""
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        if '/v1/models' in self.path:
            self.wfile.write(json.dumps({
                "object": "list",
                "data": [{"id": "default", "object": "model"}]
            }).encode('utf-8'))
        else:
            self.wfile.write(b'{"status": "ok"}')

    def log_message(self, format, *args):
        return  # Silence HTTP logs


class _HealthCheckHandler(BaseHTTPRequestHandler):
    """Simple health check server for the sandbox's LLM health probe."""

    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(b'{"status": "ok"}')

    def do_POST(self):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(b'{"status": "ok"}')

    def log_message(self, format, *args):
        return


# ============================================================================
# OpenClaw Sandbox
# ============================================================================
class OpenClawSandbox:
    """OpenClaw sandbox that manages the container lifecycle and LLM proxy.

    Unlike PaasSandbox (SWE-bench), the OpenClaw sandbox:
    1. Starts a container that runs its own internal agent loop
    2. The container makes LLM requests to our proxy server
    3. We intercept and forward those requests to the actual LLM
    4. The container determines task completion internally
    5. We poll for status and extract the final result

    The `llm_forward` callback allows the fleetor harness to control
    how LLM requests are handled (e.g., routing to different agents,
    adding context, etc.).
    """

    def __init__(
        self,
        task_name: str,
        # Sandbox cluster config
        cluster_endpoint: str = "",
        application_token: str = "",
        # Proxy config
        proxy_port: int = 0,  # 0 = auto-assign
        health_port: int = 8081,
        # Task config
        task_b64_dir: str = DEFAULT_TASK_B64_DIR,
        git_repo_branch: str = "",
        # LLM config (used for default forward)
        llm_base_url: str = "",
        llm_api_key: str = "",
        llm_model: str = "default",
        llm_max_tokens: int = 16384,
        llm_temperature: float = 0.7,
        # Episode config
        max_turns: int = 50,
        max_wait_time: int = 2700,  # 45 min
        enable_thinking: bool = True,
        # Container config
        container_cpus: int = 1,
        container_memory: str = "3g",
        http_proxy: str = "",
        sandbox_proxy: str = "",
        # Context mode: "proxy" | "harness"
        #   proxy   - container owns context, llm_forward is passthrough/route-only
        #   harness - HarnessContextManager owns per-agent context
        mode: str = "harness",
    ):
        self.task_name = task_name
        self.cluster_endpoint = cluster_endpoint
        self.application_token = application_token
        self.proxy_port = proxy_port
        self.health_port = health_port
        self.task_b64_dir = task_b64_dir
        self.git_repo_branch = git_repo_branch
        self.llm_base_url = llm_base_url
        self.llm_api_key = llm_api_key
        self.llm_model = llm_model
        self.llm_max_tokens = llm_max_tokens
        self.llm_temperature = llm_temperature
        self.max_turns = max_turns
        self.max_wait_time = max_wait_time
        self.enable_thinking = enable_thinking
        self.container_cpus = container_cpus
        self.container_memory = container_memory
        self.http_proxy = http_proxy
        self.sandbox_proxy = sandbox_proxy
        self.mode = mode

        # Runtime state
        self._tool: _OpenClawSandboxClusterTool | None = None
        self._proxy_server: _ThreadingHTTPServer | None = None
        self._health_server: HTTPServer | None = None
        self._job_id: str = ""
        self._session_id: str = ""
        self._server_ip: str = ""
        self._turns: list[OpenClawTurn] = []
        self._turn_count = 0
        self._start_time: float = 0.0
        self._llm_forward: Callable | None = None
        self._llm_client = None  # Lazy initialized OpenAI client
        self._context_manager = None  # HarnessContextManager (mode="harness")

    def set_llm_forward(self, fn: Callable[[dict], dict]):
        """Set a custom LLM forward function.

        The function receives the full OpenAI chat completion request dict
        and must return an OpenAI chat completion response dict.

        This allows the fleetor harness to:
        - Route requests to different agents
        - Add context or modify prompts
        - Record interaction data
        """
        self._llm_forward = fn

    def start(self) -> str:
        """Start the OpenClaw sandbox and return the task description.

        Steps:
        1. Detect server IP
        2. Start health check server
        3. Start proxy server (with mode-dependent forward function)
        4. Initialize sandbox cluster tool
        5. Start sandbox container
        6. Submit the task

        Returns the task name as the "problem statement".
        """
        if not self.cluster_endpoint or not self.task_b64_dir:
            raise ValueError("OpenClaw requires cluster_endpoint and task_b64_dir; see docs/swe.md.")
        try:
            from fleetor.sandbox._openclaw_sdk import _OpenClawSandboxClusterTool
        except ImportError as exc:
            raise ImportError("OpenClaw requires the deployment-provided pssdk; see docs/swe.md.") from exc
        task_b64 = self._load_task_b64()
        self._start_time = time.time()
        self._turns = []
        self._turn_count = 0

        # If mode is "harness" and no custom llm_forward set, auto-create context manager
        if self.mode == "harness" and self._llm_forward is None:
            self._setup_harness_mode()

        # Detect server IP
        self._server_ip = self._detect_server_ip()
        logger.info(f"[OpenClaw] Server IP: {self._server_ip}")
        logger.info(f"[OpenClaw] Mode: {self.mode}")

        # Start health check server
        self._start_health_server()

        # Start proxy server
        self._start_proxy_server()

        # Load task b64 data
        logger.info(f"[OpenClaw] Task '{self.task_name}' loaded ({len(task_b64)} chars)")

        # Initialize sandbox tool
        self._tool = _OpenClawSandboxClusterTool(
            self.cluster_endpoint, self.application_token
        )
        self._session_id = self._tool.session_id
        logger.info(f"[OpenClaw] Session ID: {self._session_id}")

        # Start container
        self._start_container()

        # Submit task
        self._submit_task(task_b64)

        return f"OpenClaw task: {self.task_name}"

    def _setup_harness_mode(self):
        """Initialize HarnessContextManager for harness-owned context mode."""
        from fleetor.harness.common.context_manager import HarnessContextManager, ContentBasedRouter

        def llm_call_fn(messages, tools):
            """Make an LLM call using the configured endpoint."""
            if self._llm_client is None:
                from openai import OpenAI
                import httpx
                # Bypass system http_proxy for direct LLM calls
                http_client = httpx.Client(proxy=None, trust_env=False)
                self._llm_client = OpenAI(
                    api_key=self.llm_api_key or "EMPTY",
                    base_url=self.llm_base_url,
                    http_client=http_client,
                )

            kwargs = {
                "model": self.llm_model,
                "messages": messages,
                "temperature": self.llm_temperature,
                "max_tokens": self.llm_max_tokens,
                "stream": False,
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"

            try:
                response = self._llm_client.chat.completions.create(**kwargs)
                return json.loads(response.model_dump_json())
            except Exception as e:
                logger.error(f"[OpenClaw] LLM call error: {e}")
                return {
                    "id": f"chatcmpl-error-{uuid.uuid4().hex[:8]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": self.llm_model,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": f"Error: {e}"},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                }

        self._context_manager = HarnessContextManager(
            llm_call_fn=llm_call_fn,
            router=ContentBasedRouter(),
            context_budget=self.llm_max_tokens * 8,  # ~128k tokens
        )
        # Wire up: intercept as the llm_forward
        self._llm_forward = self._context_manager.intercept
        logger.info("[OpenClaw] Harness context mode: HarnessContextManager initialized")

    def wait_for_completion(self) -> OpenClawResult:
        """Poll the sandbox until the task completes or times out.

        Returns an OpenClawResult with the final status and reward.
        """
        poll_interval = 5
        start_time = time.time()

        while True:
            elapsed = time.time() - start_time
            if elapsed > self.max_wait_time:
                logger.warning(f"[OpenClaw] Timeout after {self.max_wait_time}s")
                return OpenClawResult(
                    status="timeout",
                    reward=0.0,
                    turns=list(self._turns),
                    elapsed_seconds=elapsed,
                    job_id=self._job_id,
                    session_id=self._session_id,
                )

            time.sleep(poll_interval)

            try:
                result = self._tool.get_status(self._job_id)
                status = result.get("status")

                if status in ('completed', 'failed'):
                    logger.info(f"[OpenClaw] Task status: {status} (elapsed {elapsed:.0f}s)")
                    task_status = self._process_result(result)
                    reward = 1.0 if task_status == "resolved" else 0.0

                    return OpenClawResult(
                        status=task_status,
                        reward=reward,
                        turns=list(self._turns),
                        elapsed_seconds=elapsed,
                        job_id=self._job_id,
                        session_id=self._session_id,
                    )
            except Exception as e:
                logger.error(f"[OpenClaw] Poll error: {e}")

    def calculate_reward(self) -> float:
        """Run the full episode and return the final reward.

        This is the main interface used by fleetor environments.
        """
        result = self.wait_for_completion()
        return result.reward

    @property
    def turns(self) -> list[OpenClawTurn]:
        return list(self._turns)

    @property
    def turn_count(self) -> int:
        return self._turn_count

    @property
    def context_manager(self):
        """Access the HarnessContextManager (only available in mode='harness')."""
        return self._context_manager

    def stop(self):
        """Stop the sandbox container and proxy servers."""
        if self._tool:
            try:
                self._tool.sandbox_stop()
                logger.info(f"[OpenClaw] Sandbox stopped")
            except Exception as e:
                logger.warning(f"[OpenClaw] Error stopping sandbox: {e}")
            self._tool = None

        if self._proxy_server:
            self._proxy_server.shutdown()
            self._proxy_server = None

        if self._health_server:
            self._health_server.shutdown()
            self._health_server = None

    # ========================================================================
    # Private methods
    # ========================================================================

    def _detect_server_ip(self) -> str:
        """Detect the local IP that the sandbox can reach."""
        try:
            hostname_ip = socket.gethostbyname(socket.gethostname())
            if hostname_ip and not hostname_ip.startswith("127."):
                return hostname_ip
        except Exception:
            pass

        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            pass

        return "127.0.0.1"

    def _start_health_server(self):
        """Start health check server on port 8081."""
        try:
            self._health_server = _ThreadingHTTPServer(
                ('0.0.0.0', self.health_port), _HealthCheckHandler
            )
            t = threading.Thread(target=self._health_server.serve_forever, daemon=True)
            t.start()
            logger.info(f"[OpenClaw] Health server started on port {self.health_port}")
        except OSError as e:
            logger.warning(f"[OpenClaw] Cannot start health server: {e} (may already be running)")
            self._health_server = None

    def _start_proxy_server(self):
        """Start the LLM proxy server."""
        if self.proxy_port == 0:
            # Auto-assign a free port
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(('', 0))
            self.proxy_port = s.getsockname()[1]
            s.close()

        self._proxy_server = _ThreadingHTTPServer(
            ('0.0.0.0', self.proxy_port), _ProxyHandler
        )
        self._proxy_server.llm_forward = self._handle_llm_request
        self._proxy_server.turn_tracker = self._track_turn
        t = threading.Thread(target=self._proxy_server.serve_forever, daemon=True)
        t.start()
        logger.info(f"[OpenClaw] Proxy server started on port {self.proxy_port}")

    def _handle_llm_request(self, request: dict) -> dict:
        """Handle an LLM request from the sandbox.

        If a custom llm_forward function is set, use it.
        Otherwise, forward to the configured LLM endpoint.
        """
        if self._llm_forward:
            return self._llm_forward(request)

        return self._default_llm_forward(request)

    def _default_llm_forward(self, request: dict) -> dict:
        """Default: forward to the configured OpenAI-compatible endpoint."""
        if self._llm_client is None:
            from openai import OpenAI
            import httpx
            # Bypass system http_proxy for direct LLM calls
            http_client = httpx.Client(proxy=None, trust_env=False)
            self._llm_client = OpenAI(
                api_key=self.llm_api_key or "EMPTY",
                base_url=self.llm_base_url,
                http_client=http_client,
            )

        messages = request.get('messages', [])
        tools = request.get('tools', None)

        kwargs = {
            "model": self.llm_model,
            "messages": messages,
            "temperature": self.llm_temperature,
            "max_tokens": self.llm_max_tokens,
            "stream": False,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        try:
            response = self._llm_client.chat.completions.create(**kwargs)
            return json.loads(response.model_dump_json())
        except Exception as e:
            logger.error(f"[OpenClaw] LLM request failed: {e}")
            return {
                "id": f"chatcmpl-error-{uuid.uuid4().hex[:8]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": self.llm_model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": f"Error calling LLM: {e}"
                    },
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            }

    def _track_turn(self, request: dict, response: dict):
        """Track a completed LLM turn."""
        self._turn_count += 1
        messages = request.get('messages', [])
        tools = request.get('tools', None)

        turn = OpenClawTurn(
            turn_num=self._turn_count,
            timestamp=time.time() - self._start_time,
            messages_count=len(messages),
            has_tools=tools is not None,
            tools_count=len(tools) if tools else 0,
        )

        # Parse response
        choices = response.get('choices', [])
        if choices:
            choice = choices[0]
            message = choice.get('message', {})
            turn.finish_reason = choice.get('finish_reason', '')
            tool_calls = message.get('tool_calls')
            if tool_calls:
                turn.has_tool_calls = True
                turn.tool_calls_count = len(tool_calls)
                turn.tool_names = [
                    tc.get('function', {}).get('name', '?') for tc in tool_calls
                ]

        self._turns.append(turn)
        logger.debug(f"[OpenClaw] Turn {self._turn_count}: tools={turn.tool_names or 'none'}")

    def _load_task_b64(self) -> str:
        """Load the task's base64-encoded bundle."""
        b64_path = os.path.join(self.task_b64_dir, f"{self.task_name}.b64")
        if not os.path.exists(b64_path):
            raise FileNotFoundError(f"Task b64 file not found: {b64_path}")
        with open(b64_path) as f:
            return f.read().strip()

    def _start_container(self):
        """Start the sandbox container with retry."""
        from pssdk import errors as pssdk_errors
        env_config = {
            "http_proxy": self.http_proxy,
            "https_proxy": self.http_proxy,
            "GIT_REPO_BRANCH": self.git_repo_branch,
            "TB_CONTAINER_CPU_LIMIT": str(self.container_cpus),
            "TB_CONTAINER_MEMORY_LIMIT": self.container_memory.upper(),
        }
        container_config = {
            "env": env_config,
            "cpus": self.container_cpus,
            "memory": self.container_memory,
        }

        max_retries = 5
        for attempt in range(max_retries):
            try:
                self._tool.sandbox_start(body={"container_config": container_config})
                logger.info("[OpenClaw] Container started")
                return
            except pssdk_errors.SandboxResourceLimitError:
                logger.warning(f"[OpenClaw] Resource limit, retry {attempt+1}/{max_retries}...")
                time.sleep(10)

        raise RuntimeError("Failed to start OpenClaw sandbox (resource limit)")

    def _submit_task(self, task_b64: str):
        """Submit the task to the running container."""
        task_id = f"{self.task_name}-{uuid.uuid4().hex[:6]}"
        proxy_url = f"http://{self._server_ip}:{self.proxy_port}/v1"

        resp = self._tool.run_async(
            task_id=task_id,
            task_bundle=task_b64,
            agent="openclaw",
            model="flash",
            server_ip=proxy_url,
            api_url=proxy_url,
            proxy=self.sandbox_proxy,
            max_retries=1,
            temperature=1,
            top_p=1,
            top_k=50,
            max_episodes=100,
            max_new_tokens=self.llm_max_tokens,
            stream=False,
            enable_thinking=self.enable_thinking,
        )
        self._job_id = resp['job_id']
        logger.info(f"[OpenClaw] Task submitted: job_id={self._job_id}")

    def _process_result(self, result_data: dict) -> str:
        """Process the sandbox result to determine if the task was resolved."""
        b64 = result_data.get('result', {}).get('run_bundle') or result_data.get('run_bundle')
        if not b64:
            for retry in result_data.get('retries') or []:
                b64 = retry.get('result', {}).get('run_bundle')
                if b64:
                    break

        if not b64:
            logger.warning("[OpenClaw] No run_bundle in result")
            return "unresolved"

        try:
            raw = base64.b64decode(b64)
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
                for member in tar.getmembers():
                    if member.name.endswith("results.json"):
                        f = tar.extractfile(member)
                        if f:
                            data = json.loads(f.read())
                            n_resolved = data.get("n_resolved", 0)
                            logger.info(f"[OpenClaw] results.json: n_resolved={n_resolved}")
                            return "resolved" if n_resolved > 0 else "unresolved"

            logger.warning("[OpenClaw] results.json not found in bundle")
            return "unresolved"

        except Exception as e:
            logger.error(f"[OpenClaw] Error processing result: {e}")
            return "unresolved"

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
