"""ARES-compatible OpenClaw environment wrapper.

OpenClaw is a "reverse" environment: the container runs its own agent loop
and sends LLM requests to our proxy. We respond using the ARES actor (vLLM).

Integration pattern:
  1. reset() → start container + proxy, wait for first LLM request
  2. Container sends LLM request → becomes agent's "observation" (messages to complete)
  3. Agent generates response (via vLLM actor) → proxy returns it to container
  4. Container executes tools internally, sends next LLM request → loop
  5. Container finishes → get_status() returns reward

In ARES terms:
  - Each container LLM request = one "step" (no tool_executor needed)
  - The "tool call" from agent's perspective is just "respond_to_proxy"
  - Reward comes from container's final evaluation result

Key: This env uses a blocking queue pattern where:
  - Container's proxy request blocks until ARES provides a response
  - ARES's get_llm_input() blocks until container sends a request
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Default paths
DEFAULT_TASK_B64_DIR = ""


@dataclass
class FleetorOpenClawEnvConfig:
    """Configuration for FleetorOpenClawEnvWrapper."""

    # Task data
    task_file: str = ""  # jsonl with task names (one per line: {"task_name": "xxx"})
    task_b64_dir: str = DEFAULT_TASK_B64_DIR

    # OpenClaw sandbox config
    cluster_endpoint: str = ""
    application_token: str = ""
    git_repo_branch: str = ""

    # Episode limits
    max_steps: int = 50  # Max LLM turns per episode
    max_wait_time: int = 2700  # 45 min per episode

    # Proxy config
    base_proxy_port: int = 0  # 0 = auto-assign
    health_port: int = 8081

    # Container config
    container_cpus: int = 1
    container_memory: str = "3g"
    http_proxy: str = ""
    sandbox_proxy: str = ""

    # LLM config (for container)
    enable_thinking: bool = True
    max_new_tokens: int = 16384

    # Env UUID (assigned by EsManager)
    env_config_uuid: Optional[str] = None

    # Name for ARES tool routing
    name: str = "fleetor_openclaw_env"


# Minimal tools_info - OpenClaw manages its own tools internally.
# This is exposed to ARES for prompt construction; the model generates
# free-form responses that go back to the container.
OPENCLAW_TOOLS_INFO = [
    {
        "type": "function",
        "function": {
            "name": "respond",
            "description": "Respond to the current LLM request from the OpenClaw environment. The response is sent back to the container's agent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "The assistant's response text.",
                    }
                },
                "required": ["content"],
            },
        },
    },
]


# System prompt for the ARES actor when responding to OpenClaw requests
SYSTEM_PROMPT = """You are an AI assistant responding to requests from an automated coding agent.
The agent is working on a software engineering task and needs your help generating code, analysis, and tool calls.
Respond as helpfully as possible to assist the agent in completing its task."""


class FleetorOpenClawEnvWrapper:
    """ARES-compatible env wrapper for OpenClaw sandbox.

    This is a "reverse" environment: instead of the agent sending tool calls
    to the env, the env (container) sends LLM requests to the agent.

    The env exposes a single "respond" tool that ARES uses to route
    the agent's response back to the container.

    Internally uses a blocking queue to synchronize:
    - Container proxy thread puts LLM requests into request_queue
    - ARES rollout thread gets requests from request_queue (via get_llm_input)
    - ARES rollout thread puts responses into response_queue (via step)
    - Container proxy thread gets response from response_queue
    """

    def __init__(self, config: FleetorOpenClawEnvConfig):
        self.config = config
        self.name = config.name

        # Task management
        self._tasks: List[Dict] = []
        self._task_idx = 0
        self.current_task: Optional[Dict] = None

        # Environment state
        self.done = False
        self.step_count = 0
        self._reward = 0.0
        self._obs = ""
        self._info: Dict[str, Any] = {}

        # Sandbox instance
        self._sandbox = None

        # Synchronization queues for proxy ↔ ARES rollout
        self._request_queue: queue.Queue = queue.Queue(maxsize=1)
        self._response_queue: queue.Queue = queue.Queue(maxsize=1)

        # Init message (set after reset)
        self._init_message: List[Dict] = []

        # Track pending request (messages from container)
        self._pending_request: Optional[Dict] = None

        # Load tasks from jsonl file or from task_b64_dir (scan .b64 filenames)
        if config.task_file and os.path.exists(config.task_file):
            self._tasks = self._load_tasks(config.task_file)
            logger.info(f"[OpenClawEnv] Loaded {len(self._tasks)} tasks from {config.task_file}")
        elif config.task_b64_dir and os.path.isdir(config.task_b64_dir):
            self._tasks = self._load_tasks_from_dir(config.task_b64_dir)
            logger.info(f"[OpenClawEnv] Loaded {len(self._tasks)} tasks from {config.task_b64_dir}")
        else:
            logger.warning(f"[OpenClawEnv] No task source found (task_file={config.task_file}, task_b64_dir={config.task_b64_dir})")

        # Properties used by EsManager
        self.env_id = 0
        self.env_group_id = 0
        self.env_config_uuid = config.env_config_uuid
        self.task_idx = -1
        self.is_remote = False

    def _load_tasks(self, task_file: str) -> List[Dict]:
        """Load tasks (one per line, each line is JSON with 'task_name' field)."""
        tasks = []
        with open(task_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        tasks.append(json.loads(line))
                    except json.JSONDecodeError:
                        # Plain text task name
                        tasks.append({"task_name": line})
        return tasks

    def _load_tasks_from_dir(self, task_b64_dir: str) -> List[Dict]:
        """Load tasks by scanning .b64 files in the directory."""
        tasks = []
        for fname in sorted(os.listdir(task_b64_dir)):
            if fname.endswith('.b64'):
                task_name = fname[:-4]  # Remove .b64 extension
                tasks.append({"task_name": task_name})
        return tasks

    @property
    def init_message(self) -> List[Dict]:
        """Initial conversation messages."""
        return self._init_message

    def reset(self, seed: Optional[int] = None, task_idx: Optional[int] = None, **kwargs) -> str:
        """Reset: select task, start sandbox container + proxy.

        Note: For OpenClaw, the container starts running autonomously.
        The first LLM request from the container will arrive asynchronously
        via the proxy and be available via the request_queue.
        """
        import random
        if seed is not None:
            random.seed(seed)

        # Select task
        if task_idx is not None:
            self._task_idx = task_idx
        elif self._tasks:
            self._task_idx = random.randint(0, len(self._tasks) - 1)

        self.task_idx = self._task_idx

        if self._tasks:
            self.current_task = self._tasks[self._task_idx]
        else:
            self.current_task = kwargs.get('task', {"task_name": "unknown"})

        # Reset state
        self.done = False
        self.step_count = 0
        self._reward = 0.0
        self._request_queue = queue.Queue(maxsize=1)
        self._response_queue = queue.Queue(maxsize=1)
        self._pending_request = None

        # Close previous sandbox
        self._close_sandbox()

        task_name = self.current_task.get('task_name', 'unknown')

        # Build init message
        self._init_message = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"OpenClaw task: {task_name}. Waiting for container to start..."},
        ]

        self._obs = f"OpenClaw task: {task_name}"
        self._info = {
            "task_idx": self._task_idx,
            "task_name": task_name,
            "max_steps": self.config.max_steps,
        }

        logger.info(f"[OpenClawEnv] Reset: task_idx={self._task_idx}, task_name={task_name}")

        # Start sandbox (lazy - will be called on first step or externally)
        # Don't start here because during handler init, we just need tools_info

        return self._obs

    def _ensure_sandbox(self):
        """Lazily start the OpenClaw sandbox."""
        if self._sandbox is not None:
            return

        from fleetor.sandbox.openclaw_sandbox import OpenClawSandbox

        task_name = self.current_task.get('task_name', 'unknown')

        self._sandbox = OpenClawSandbox(
            task_name=task_name,
            cluster_endpoint=self.config.cluster_endpoint,
            application_token=self.config.application_token or os.environ.get("SANDBOX_PAAS_APPLICATION_TOKEN", ""),
            proxy_port=self.config.base_proxy_port,
            task_b64_dir=self.config.task_b64_dir,
            git_repo_branch=self.config.git_repo_branch,
            max_turns=self.config.max_steps,
            max_wait_time=self.config.max_wait_time,
            enable_thinking=self.config.enable_thinking,
            container_cpus=self.config.container_cpus,
            container_memory=self.config.container_memory,
            http_proxy=self.config.http_proxy,
            sandbox_proxy=self.config.sandbox_proxy,
            mode="proxy",  # We handle LLM forwarding ourselves
        )

        # Wire up the proxy: container LLM requests go into our queue
        self._sandbox.set_llm_forward(self._proxy_llm_forward)
        self._sandbox.start()

        # Start a background thread to monitor completion
        self._monitor_thread = threading.Thread(
            target=self._monitor_completion, daemon=True
        )
        self._monitor_thread.start()

        logger.info(f"[OpenClawEnv] Sandbox started for task: {task_name}")

    def _proxy_llm_forward(self, request: dict) -> dict:
        """Called by the proxy when container sends an LLM request.

        This blocks until ARES provides a response via step().
        """
        # Put the request into the queue for ARES to consume
        try:
            self._request_queue.put(request, timeout=self.config.max_wait_time)
        except queue.Full:
            logger.error("[OpenClawEnv] Request queue full - timeout waiting for ARES")
            return self._make_error_response("Timeout waiting for ARES actor")

        # Wait for ARES to provide a response
        try:
            response = self._response_queue.get(timeout=self.config.max_wait_time)
            return response
        except queue.Empty:
            logger.error("[OpenClawEnv] Response queue empty - timeout waiting for ARES response")
            return self._make_error_response("Timeout waiting for ARES response")

    def _monitor_completion(self):
        """Background thread that monitors container completion."""
        try:
            result = self._sandbox.wait_for_completion()
            self._reward = result.reward
            self.done = True
            self._info["finish_reason"] = result.status
            self._info["elapsed_seconds"] = result.elapsed_seconds
            logger.info(
                f"[OpenClawEnv] Episode complete: status={result.status}, "
                f"reward={result.reward}, turns={len(result.turns)}"
            )
            # Signal any waiting get to unblock
            self._request_queue.put(None)  # Sentinel
        except Exception as e:
            logger.error(f"[OpenClawEnv] Monitor error: {e}")
            self.done = True
            self._reward = 0.0
            self._request_queue.put(None)

    def step(self, action) -> tuple:
        """Process an action (the LLM response to send back to container).

        In OpenClaw mode, the "action" is the response to the container's LLM request.
        The action should have name="respond" with kwargs={"content": "..."}.

        Returns:
            (observation, reward, done, info) where observation is the next
            LLM request from the container (or done signal).
        """
        if self.done:
            return "Episode complete.", self._reward, True, self._info

        self.step_count += 1

        # Ensure sandbox is running
        try:
            self._ensure_sandbox()
        except Exception as e:
            logger.error(f"[OpenClawEnv] Failed to start sandbox: {e}")
            return f"ERROR: {e}", 0.0, False, self._info

        action_name = action.name if hasattr(action, 'name') else action.get('name', '')
        action_kwargs = action.kwargs if hasattr(action, 'kwargs') else action.get('kwargs', {})

        if action_name == "respond":
            # Build OpenAI chat completion response to send back to container
            content = action_kwargs.get("content", "")
            tool_calls = action_kwargs.get("tool_calls", None)

            response = self._build_chat_response(content, tool_calls)

            # Only send response if there's a pending request from the container.
            # On the first step, the container hasn't sent a request yet (it's booting),
            # so we skip sending the response to avoid a stale response being consumed.
            if self._pending_request is not None:
                try:
                    self._response_queue.put(response, timeout=30)
                except queue.Full:
                    logger.error("[OpenClawEnv] Response queue full")
            else:
                logger.info("[OpenClawEnv] First step: skipping response (no pending request)")

        # Check step limit
        if self.step_count >= self.config.max_steps:
            self.done = True
            self._info["finish_reason"] = "max_steps"
            # Try to get reward from sandbox
            reward = self._reward
            return "Max steps reached.", reward, True, self._info

        # Wait for next request from container (or completion)
        try:
            next_request = self._request_queue.get(timeout=300)
            if next_request is None:
                # Completion sentinel
                return "Episode complete.", self._reward, True, self._info

            # Store as pending and return as observation
            self._pending_request = next_request
            messages = next_request.get("messages", [])
            # Return the last user/tool message as observation
            obs = self._format_observation(messages)
            self._obs = obs
            return obs, 0.0, False, self._info

        except queue.Empty:
            logger.warning("[OpenClawEnv] Timeout waiting for container request")
            self.done = True
            self._info["finish_reason"] = "timeout_waiting_request"
            return "Timeout waiting for container.", self._reward, True, self._info

    def _format_observation(self, messages: List[Dict]) -> str:
        """Format container's messages as observation string."""
        if not messages:
            return "(empty messages)"

        # Return last few messages as context
        last_msgs = messages[-3:] if len(messages) > 3 else messages
        parts = []
        for msg in last_msgs:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if content:
                parts.append(f"[{role}] {content[:2000]}")
        return "\n".join(parts) if parts else "(no content)"

    def _build_chat_response(self, content: str, tool_calls: Optional[List] = None) -> dict:
        """Build an OpenAI chat completion response dict."""
        message = {"role": "assistant", "content": content}
        if tool_calls:
            message["tool_calls"] = tool_calls

        finish_reason = "tool_calls" if tool_calls else "stop"

        return {
            "id": f"chatcmpl-ares-{self.step_count}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "ares-actor",
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
        }

    def _make_error_response(self, error_msg: str) -> dict:
        """Build an error response for the proxy."""
        return {
            "id": "chatcmpl-error",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "ares-actor",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": f"Error: {error_msg}"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        }

    def _close_sandbox(self):
        """Close and cleanup."""
        if self._sandbox is not None:
            try:
                self._sandbox.stop()
            except Exception as e:
                logger.warning(f"[OpenClawEnv] Stop error: {e}")
            self._sandbox = None

    def get_tools_info(self) -> List[Dict]:
        """Get tools exposed to ARES (just 'respond' since container manages real tools)."""
        return OPENCLAW_TOOLS_INFO

    def get_tasks_num(self) -> int:
        """Get number of available tasks."""
        return len(self._tasks)

    def render(self, mode: str = "human") -> str:
        return self._obs

    def close(self):
        self._close_sandbox()

    @property
    def reward(self) -> float:
        return self._reward

    @property
    def finished(self) -> bool:
        return self.done

    def save_orcherstrator_state(self) -> Dict:
        return {"task_idx": self._task_idx, "step_count": self.step_count, "done": self.done}

    def restore_orcherstrator_state(self, sd: Dict):
        self._task_idx = sd.get("task_idx", 0)
        self.step_count = sd.get("step_count", 0)
        self.done = sd.get("done", False)
