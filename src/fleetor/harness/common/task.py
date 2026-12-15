"""Task assignment and registry for multi-agent delegation.

Manages the lifecycle of tasks assigned to sub-agents:
  parent spawns child with task → child works → child reports result → task completed
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class TaskAssignment:
    """A task delegated from a parent agent to a child agent."""

    task_id: str
    parent_id: str
    agent_id: str
    goal: str  # Natural language description of what to do
    constraints: str = ""  # Additional constraints or guidelines
    max_steps: int = 50  # Step budget for this sub-task
    status: str = "pending"  # pending | active | completed | failed
    result: str = ""  # Filled when agent completes/fails
    created_at: float = field(default_factory=time.time)
    completed_at: float = 0.0
    steps_used: int = 0

    def activate(self):
        """Mark task as actively being worked on."""
        self.status = "active"

    def complete(self, result: str):
        """Mark task as completed with result."""
        self.status = "completed"
        self.result = result
        self.completed_at = time.time()

    def fail(self, reason: str):
        """Mark task as failed."""
        self.status = "failed"
        self.result = f"FAILED: {reason}"
        self.completed_at = time.time()

    @property
    def is_done(self) -> bool:
        return self.status in ("completed", "failed")

    @property
    def is_over_budget(self) -> bool:
        return self.steps_used >= self.max_steps

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "parent_id": self.parent_id,
            "agent_id": self.agent_id,
            "goal": self.goal,
            "constraints": self.constraints,
            "max_steps": self.max_steps,
            "status": self.status,
            "result": self.result,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "steps_used": self.steps_used,
        }

    def to_prompt(self) -> str:
        """Format task as a prompt for the assigned agent."""
        parts = [
            f"## Your Task Assignment",
            f"**Goal:** {self.goal}",
        ]
        if self.constraints:
            parts.append(f"**Constraints:** {self.constraints}")
        parts.append(f"**Step budget:** {self.max_steps} steps")
        parts.append(
            "\nWhen you have completed this task, call `report_result` with "
            "a summary of your work. This will deliver the result to your "
            "parent agent and retire you."
        )
        return "\n".join(parts)


class TaskRegistry:
    """Central registry tracking all task assignments across agents.

    Used by the orchestrator to:
    - Create tasks when agents spawn children
    - Deliver results when children complete
    - Enforce step budgets
    - Detect crashed tasks
    """

    def __init__(self):
        self._tasks: Dict[str, TaskAssignment] = {}  # task_id -> task
        self._agent_tasks: Dict[str, str] = {}  # agent_id -> task_id (current)
        self._parent_children: Dict[str, List[str]] = {}  # parent_id -> [task_ids]

    def create_task(
        self,
        parent_id: str,
        agent_id: str,
        goal: str,
        constraints: str = "",
        max_steps: int = 50,
    ) -> TaskAssignment:
        """Create a new task assignment."""
        task_id = f"task-{uuid.uuid4().hex[:8]}"
        task = TaskAssignment(
            task_id=task_id,
            parent_id=parent_id,
            agent_id=agent_id,
            goal=goal,
            constraints=constraints,
            max_steps=max_steps,
        )
        self._tasks[task_id] = task
        self._agent_tasks[agent_id] = task_id
        self._parent_children.setdefault(parent_id, []).append(task_id)

        logger.info(f"Task created: {task_id} ({parent_id} -> {agent_id}): {goal[:60]}")
        return task

    def get_task(self, task_id: str) -> Optional[TaskAssignment]:
        return self._tasks.get(task_id)

    def get_agent_task(self, agent_id: str) -> Optional[TaskAssignment]:
        """Get the current task for an agent."""
        task_id = self._agent_tasks.get(agent_id)
        if task_id:
            return self._tasks.get(task_id)
        return None

    def get_children_tasks(self, parent_id: str) -> List[TaskAssignment]:
        """Get all tasks spawned by a parent."""
        task_ids = self._parent_children.get(parent_id, [])
        return [self._tasks[tid] for tid in task_ids if tid in self._tasks]

    def get_completed_results(self, parent_id: str, consume: bool = True) -> List[TaskAssignment]:
        """Get tasks completed since last check.

        If consume=True, marks them as delivered (won't be returned again).
        """
        results = []
        task_ids = self._parent_children.get(parent_id, [])
        for tid in task_ids:
            task = self._tasks.get(tid)
            if task and task.is_done and not hasattr(task, '_delivered'):
                results.append(task)
                if consume:
                    task._delivered = True  # type: ignore[attr-defined]
        return results

    def report_result(self, agent_id: str, result: str) -> Optional[TaskAssignment]:
        """Agent reports completion. Returns the task if found."""
        task = self.get_agent_task(agent_id)
        if task is None:
            logger.warning(f"Agent {agent_id} tried to report but has no task")
            return None
        task.complete(result)
        logger.info(f"Task {task.task_id} completed by {agent_id}: {result[:60]}")
        return task

    def fail_task(self, agent_id: str, reason: str) -> Optional[TaskAssignment]:
        """Mark an agent's task as failed."""
        task = self.get_agent_task(agent_id)
        if task is None:
            return None
        task.fail(reason)
        logger.info(f"Task {task.task_id} failed ({agent_id}): {reason[:60]}")
        return task

    def increment_step(self, agent_id: str) -> Optional[TaskAssignment]:
        """Increment step count for agent's task. Returns task if over budget."""
        task = self.get_agent_task(agent_id)
        if task is None:
            return None
        task.steps_used += 1
        if task.is_over_budget and not task.is_done:
            return task  # Caller should force-report
        return None

    def get_status_for_parent(self, parent_id: str) -> str:
        """Get a summary of all children status for the parent's observation."""
        tasks = self.get_children_tasks(parent_id)
        if not tasks:
            return ""

        lines = ["## Sub-agent Status"]
        for task in tasks:
            status_icon = {
                "pending": "⏳",
                "active": "🔄",
                "completed": "✅",
                "failed": "❌",
            }.get(task.status, "?")
            line = f"- {status_icon} **{task.agent_id}** ({task.status}): {task.goal[:50]}"
            if task.is_done:
                line += f" → {task.result[:80]}"
            else:
                line += f" [step {task.steps_used}/{task.max_steps}]"
            lines.append(line)
        return "\n".join(lines)

    @property
    def all_tasks(self) -> List[TaskAssignment]:
        return list(self._tasks.values())

    @property
    def active_tasks(self) -> List[TaskAssignment]:
        return [t for t in self._tasks.values() if t.status == "active"]
