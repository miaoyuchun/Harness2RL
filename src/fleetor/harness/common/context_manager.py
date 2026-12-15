"""Harness-side context manager for OpenClaw multi-agent proxy mode.

In 'harness' mode, the fleetor harness owns agent context instead of the
OpenClaw container. The proxy intercepts container requests, extracts the
latest tool results as observations, and uses per-agent message histories
to make LLM calls.

This module will be deprecated once the sandbox team implements the
/execute_tool interface (see docs/openclaw-context-management-proposal.md).
At that point, switch to mode='executor' which bypasses this entirely.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ============================================================================
# Data classes
# ============================================================================

@dataclass
class AgentContext:
    """Per-agent context managed by the harness."""
    agent_id: str
    role: str
    system_prompt: str
    messages: List[Dict[str, Any]] = field(default_factory=list)
    token_count: int = 0
    context_budget: int = 128000
    handled_turns: int = 0
    spawned_at_step: int = 0
    is_active: bool = True

    # Tracking
    tool_usage: Dict[str, int] = field(default_factory=lambda: defaultdict(int))


@dataclass
class SpawnRecord:
    """Record of a sub-agent spawn event."""
    step: int
    parent_id: str
    child_id: str
    child_role: str
    reason: str
    timestamp: float = 0.0


@dataclass
class RoutingDecision:
    """Record of a routing decision."""
    step: int
    agent_id: str
    reason: str
    tool_calls: List[str] = field(default_factory=list)
    timestamp: float = 0.0


# ============================================================================
# Routing Strategy (pluggable)
# ============================================================================

class RoutingStrategy:
    """Base class for routing strategies. Subclass to customize."""

    def route(self, observation: str, state: "HarnessContextManager") -> Tuple[str, str]:
        """Decide which agent should handle the current turn.

        Args:
            observation: The latest tool result / observation text.
            state: The context manager state.

        Returns:
            (agent_id, reason) tuple.
        """
        raise NotImplementedError


class ContentBasedRouter(RoutingStrategy):
    """Routes based on content signals in the latest observation."""

    def __init__(
        self,
        error_signals: Optional[List[str]] = None,
        code_signals: Optional[List[str]] = None,
        research_signals: Optional[List[str]] = None,
    ):
        self.error_signals = error_signals or [
            "error", "traceback", "exception", "failed", "exited with code 1",
            "ENOENT", "permission denied", "syntax error",
        ]
        self.code_signals = code_signals or [
            "def ", "class ", "import ", "function", "python", "script",
            "write", "edit", "patch",
        ]
        self.research_signals = research_signals or [
            "search", "find", "look for", "documentation", "web_search",
            "memory_search", "investigate",
        ]

    def route(self, observation: str, state: "HarnessContextManager") -> Tuple[str, str]:
        obs_lower = observation.lower()

        # Error → debugger
        if any(sig in obs_lower for sig in self.error_signals):
            agent_id = state.get_or_spawn_agent("debugger", "Error detected in observation")
            return agent_id, "error in observation"

        # Code → coder
        if any(sig in obs_lower for sig in self.code_signals):
            agent_id = state.get_or_spawn_agent("coder", "Code-related content detected")
            return agent_id, "code-related content"

        # Research → researcher
        if any(sig in obs_lower for sig in self.research_signals):
            agent_id = state.get_or_spawn_agent("researcher", "Research task detected")
            return agent_id, "research-related content"

        # Default → planner handles directly
        return state.planner_id, "no specific routing needed"


# ============================================================================
# System Prompt Templates
# ============================================================================

DEFAULT_PROMPTS = {
    "planner": (
        "You are the lead planner agent coordinating a software engineering task. "
        "Analyze the current situation, decide what actions to take, and use tools "
        "effectively. Think step by step before acting."
    ),
    "coder": (
        "You are an expert coding agent. Focus on writing, editing, and debugging code. "
        "Provide precise implementations with proper error handling. Be concise in "
        "explanations but thorough in code."
    ),
    "debugger": (
        "You are a debugging specialist. Analyze error messages, trace root causes, "
        "and suggest precise fixes. Focus on understanding WHY something failed."
    ),
    "researcher": (
        "You are a research agent specialized in finding information. Systematically "
        "search for relevant information, read files carefully, and synthesize findings."
    ),
}


# ============================================================================
# HarnessContextManager
# ============================================================================

class HarnessContextManager:
    """Manages per-agent context at the harness level.

    Intercepts OpenClaw container requests, extracts observations, maintains
    independent message histories per agent, and makes LLM calls using the
    harness-owned context instead of the container's full history.

    Usage:
        manager = HarnessContextManager(
            llm_call_fn=my_llm_fn,
            router=ContentBasedRouter(),
        )
        # Use manager.intercept as the proxy forward function:
        sandbox.set_llm_forward(manager.intercept)
    """

    def __init__(
        self,
        llm_call_fn: Callable[[List[Dict], Optional[List[Dict]]], Dict],
        router: Optional[RoutingStrategy] = None,
        planner_id: str = "planner",
        context_budget: int = 128000,
        max_message_length: int = 30000,
        trim_threshold: float = 0.75,
    ):
        """
        Args:
            llm_call_fn: Function that takes (messages, tools) and returns
                         an OpenAI chat completion response dict.
            router: Routing strategy for deciding which agent handles a turn.
            planner_id: ID of the planner/main agent.
            context_budget: Token budget per agent (approx char/4).
            max_message_length: Max chars for a single message before truncation.
            trim_threshold: When context usage exceeds this ratio, trim history.
        """
        self._llm_call_fn = llm_call_fn
        self._router = router or ContentBasedRouter()
        self.planner_id = planner_id
        self._context_budget = context_budget
        self._max_message_length = max_message_length
        self._trim_threshold = trim_threshold

        # State
        self._agents: Dict[str, AgentContext] = {}
        self._spawn_events: List[SpawnRecord] = []
        self._routing_log: List[RoutingDecision] = []
        self._step_count: int = 0
        self._container_tools: Optional[List[Dict]] = None
        self._initial_system_prompt: str = ""

        # Initialize planner
        self._agents[planner_id] = AgentContext(
            agent_id=planner_id,
            role="planner",
            system_prompt=DEFAULT_PROMPTS["planner"],
            context_budget=context_budget,
        )

    # ========================================================================
    # Public API
    # ========================================================================

    def intercept(self, request: dict) -> dict:
        """Intercept a container LLM request and handle with harness-owned context.

        This is the main entry point, used as the proxy forward function.

        Args:
            request: OpenAI chat completion request from the container.

        Returns:
            OpenAI chat completion response dict.
        """
        self._step_count += 1
        step = self._step_count

        # On first request, capture tools and system prompt from container
        if self._container_tools is None:
            self._container_tools = request.get("tools")
            messages = request.get("messages", [])
            if messages and messages[0].get("role") == "system":
                self._initial_system_prompt = messages[0].get("content", "")

        # Extract the latest observation from the container's messages
        observation = self._extract_observation(request)

        # Route to appropriate agent
        agent_id, reason = self._router.route(observation, self)
        agent = self._agents[agent_id]
        agent.handled_turns += 1

        # Feed observation into agent's context
        self._feed_observation(agent, observation, step)

        # Trim context if needed
        self._maybe_trim_context(agent)

        # Build messages for LLM call (harness-owned)
        messages = self._build_messages(agent)

        # Make LLM call
        response = self._llm_call_fn(messages, self._container_tools)

        # Extract assistant response and add to agent's history
        self._record_response(agent, response)

        # Log routing decision
        tool_calls = self._extract_tool_names(response)
        for tool_name in tool_calls:
            agent.tool_usage[tool_name] += 1

        self._routing_log.append(RoutingDecision(
            step=step,
            agent_id=agent_id,
            reason=reason,
            tool_calls=tool_calls,
            timestamp=time.time(),
        ))

        logger.info(
            f"[HarnessCtx] Step {step}: agent={agent_id} reason='{reason}' "
            f"tools={tool_calls or 'none'}"
        )

        return response

    def get_or_spawn_agent(self, role: str, reason: str) -> str:
        """Get existing agent of this role, or spawn a new one.

        Returns the agent_id.
        """
        # Check if we already have an active agent with this role
        for agent in self._agents.values():
            if agent.role == role and agent.is_active:
                return agent.agent_id

        # Spawn new agent
        return self._spawn_agent(role, reason)

    @property
    def agents(self) -> Dict[str, AgentContext]:
        return dict(self._agents)

    @property
    def spawn_events(self) -> List[SpawnRecord]:
        return list(self._spawn_events)

    @property
    def routing_log(self) -> List[RoutingDecision]:
        return list(self._routing_log)

    @property
    def step_count(self) -> int:
        return self._step_count

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the multi-agent state for logging/trajectory."""
        route_counter = Counter(r.agent_id for r in self._routing_log)
        return {
            "total_steps": self._step_count,
            "agents_spawned": len(self._agents) - 1,  # exclude planner
            "spawn_events": [
                {
                    "step": e.step,
                    "parent": e.parent_id,
                    "child": e.child_id,
                    "role": e.child_role,
                    "reason": e.reason,
                }
                for e in self._spawn_events
            ],
            "routing_summary": dict(route_counter.most_common()),
            "agent_details": {
                aid: {
                    "role": a.role,
                    "handled_turns": a.handled_turns,
                    "spawned_at": a.spawned_at_step,
                    "message_count": len(a.messages),
                    "top_tools": dict(Counter(a.tool_usage).most_common(5)),
                }
                for aid, a in self._agents.items()
            },
        }

    def export_trajectory_events(self) -> List[Dict]:
        """Export trajectory-compatible events for JSONL recording."""
        events = []

        # Spawn events
        for e in self._spawn_events:
            events.append({
                "type": "agent_spawn",
                "timestamp": e.timestamp,
                "data": {
                    "step_id": e.step,
                    "parent_id": e.parent_id,
                    "child_spec": {"agent_id": e.child_id, "role": e.child_role},
                    "reason": e.reason,
                },
            })

        # Routing steps
        for r in self._routing_log:
            events.append({
                "type": "step",
                "timestamp": r.timestamp,
                "data": {
                    "step_id": r.step,
                    "agent_id": r.agent_id,
                    "thought": r.reason,
                    "action": {"tool": "llm_proxy", "args": {"tools_called": r.tool_calls}},
                    "observation": f"routed to {r.agent_id}",
                    "context_tokens_before": 0,
                    "context_tokens_after": 0,
                    "reward": 0.0,
                    "cumulative_reward": 0.0,
                },
            })

        return events

    # ========================================================================
    # Private methods
    # ========================================================================

    def _spawn_agent(self, role: str, reason: str) -> str:
        """Spawn a new sub-agent."""
        idx = sum(1 for a in self._agents.values() if a.role == role) + 1
        agent_id = f"{role}_{idx}"

        system_prompt = DEFAULT_PROMPTS.get(role, f"You are a {role} agent.")

        agent = AgentContext(
            agent_id=agent_id,
            role=role,
            system_prompt=system_prompt,
            context_budget=self._context_budget,
            spawned_at_step=self._step_count,
        )

        # Give the new agent the initial task context (first observation of planner)
        planner = self._agents[self.planner_id]
        if planner.messages:
            # Copy the first user message (task description) to new agent
            first_msg = planner.messages[0]
            if first_msg.get("role") == "user":
                agent.messages.append(dict(first_msg))

        self._agents[agent_id] = agent

        event = SpawnRecord(
            step=self._step_count,
            parent_id=self.planner_id,
            child_id=agent_id,
            child_role=role,
            reason=reason,
            timestamp=time.time(),
        )
        self._spawn_events.append(event)
        logger.info(f"[HarnessCtx] SPAWN: {self.planner_id} -> {agent_id} ({role}): {reason}")

        return agent_id

    def _extract_observation(self, request: dict) -> str:
        """Extract the latest observation from the container's request.

        The container sends full message history. We extract:
        1. The most recent tool result(s) (role=tool messages at the end)
        2. Or the most recent user message if no tool results
        """
        messages = request.get("messages", [])
        if not messages:
            return ""

        # Collect trailing tool results
        observations = []
        for msg in reversed(messages):
            role = msg.get("role", "")
            if role == "tool":
                content = msg.get("content", "")
                if isinstance(content, str):
                    observations.append(content)
                else:
                    observations.append(str(content))
            elif role == "assistant":
                # Stop when we hit the previous assistant message
                break
            elif role == "user":
                # If no tool results, use the user message
                if not observations:
                    content = msg.get("content", "")
                    if isinstance(content, list):
                        content = " ".join(
                            item.get("text", "")
                            for item in content
                            if isinstance(item, dict) and item.get("type") == "text"
                        )
                    observations.append(str(content))
                break

        observations.reverse()
        return "\n---\n".join(observations) if observations else ""

    def _feed_observation(self, agent: AgentContext, observation: str, step: int):
        """Add observation as a user message to the agent's context."""
        if not observation:
            return

        # Truncate if too long
        if len(observation) > self._max_message_length:
            half = self._max_message_length // 2
            observation = (
                observation[:half]
                + "\n\n... [observation truncated] ...\n\n"
                + observation[-half:]
            )

        agent.messages.append({
            "role": "user",
            "content": f"[Step {step}] Tool execution result:\n{observation}",
        })

    def _build_messages(self, agent: AgentContext) -> List[Dict]:
        """Build the full message list for an LLM call."""
        system_content = self._initial_system_prompt or ""
        if agent.system_prompt:
            system_content += f"\n\n[Agent: {agent.agent_id}, Role: {agent.role}]\n{agent.system_prompt}"

        messages = [{"role": "system", "content": system_content}]
        messages.extend(agent.messages)
        return messages

    def _record_response(self, agent: AgentContext, response: dict):
        """Record the assistant's response in the agent's history."""
        choices = response.get("choices", [])
        if not choices:
            return

        message = choices[0].get("message", {})
        # Store assistant message in agent's history
        assistant_msg = {"role": "assistant"}

        content = message.get("content")
        if content:
            assistant_msg["content"] = content

        tool_calls = message.get("tool_calls")
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls

        agent.messages.append(assistant_msg)

        # Update token count estimate
        usage = response.get("usage", {})
        if usage:
            agent.token_count += usage.get("total_tokens", 0)

    def _maybe_trim_context(self, agent: AgentContext):
        """Trim agent context if it exceeds budget."""
        estimated_tokens = self._estimate_tokens(agent.messages)
        budget = int(agent.context_budget * self._trim_threshold)

        if estimated_tokens <= budget:
            return

        logger.info(
            f"[HarnessCtx] Agent {agent.agent_id}: context ~{estimated_tokens} tokens "
            f"exceeds budget {budget}, trimming..."
        )

        # Strategy: keep first 2 messages (task) + recent messages
        if len(agent.messages) <= 4:
            self._truncate_long_messages(agent)
            return

        head = agent.messages[:2]
        head_tokens = self._estimate_tokens(head)

        # Fit as many recent messages as possible
        tail = []
        tail_tokens = 0
        for msg in reversed(agent.messages[2:]):
            msg_tokens = self._estimate_message_tokens(msg)
            if head_tokens + tail_tokens + msg_tokens > budget:
                break
            tail.insert(0, msg)
            tail_tokens += msg_tokens

        trimmed_count = len(agent.messages) - len(head) - len(tail)
        if trimmed_count > 0:
            summary_msg = {
                "role": "user",
                "content": (
                    f"[{trimmed_count} earlier messages trimmed to save context. "
                    f"Continue working on the task.]"
                ),
            }
            agent.messages = head + [summary_msg] + tail
            logger.info(
                f"[HarnessCtx] Agent {agent.agent_id}: trimmed {trimmed_count} messages, "
                f"kept {len(agent.messages)}"
            )
        else:
            self._truncate_long_messages(agent)

    def _truncate_long_messages(self, agent: AgentContext):
        """Truncate individual messages that are too long."""
        for msg in agent.messages:
            content = msg.get("content", "")
            if isinstance(content, str) and len(content) > self._max_message_length:
                half = self._max_message_length // 2
                msg["content"] = (
                    content[:half]
                    + "\n\n... [content truncated] ...\n\n"
                    + content[-half:]
                )

    def _estimate_tokens(self, messages: List[Dict]) -> int:
        """Estimate total tokens for a list of messages."""
        return sum(self._estimate_message_tokens(m) for m in messages)

    def _estimate_message_tokens(self, msg: dict) -> int:
        """Rough token estimate: ~4 chars per token."""
        content = msg.get("content", "")
        if isinstance(content, str):
            tokens = len(content) // 4
        elif isinstance(content, list):
            tokens = sum(len(str(item.get("text", ""))) // 4 for item in content if isinstance(item, dict))
        else:
            tokens = len(str(content)) // 4

        # Count tool_calls
        tool_calls = msg.get("tool_calls", [])
        for tc in tool_calls:
            args = tc.get("function", {}).get("arguments", "")
            tokens += len(str(args)) // 4

        return tokens + 4  # message overhead

    def _extract_tool_names(self, response: dict) -> List[str]:
        """Extract tool names from an LLM response."""
        choices = response.get("choices", [])
        if not choices:
            return []
        message = choices[0].get("message", {})
        tool_calls = message.get("tool_calls") or []
        return [tc.get("function", {}).get("name", "?") for tc in tool_calls]
