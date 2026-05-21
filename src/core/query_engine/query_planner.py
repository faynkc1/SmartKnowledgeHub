"""QueryPlanner: LLM-driven query task decomposition.

Replaces the rule-based IntentRouter with an LLM-first planning approach.
The planner analyzes a user query and decomposes it into a QueryPlan
containing typed PlanTasks (structured / unstructured), each routed to
the appropriate retrieval path.

Key improvements over IntentRouter:
- LLM-first: always uses the LLM to reason about task decomposition
- Cross-source: a single query can spawn both structured and unstructured tasks
- Dependencies: tasks can declare depends_on for ordered execution
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from src.core.settings import Settings
from src.libs.llm.base_llm import ChatMessage, LLMFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)

_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL)


@dataclass
class PlanTask:
    """A single sub-task in a query execution plan."""

    id: str  # "t1"
    type: str  # "structured" | "unstructured"
    description: str  # rewritten query text suitable for the target path
    reason: str = ""  # why this task is needed
    depends_on: list[str] = field(default_factory=list)  # task IDs this depends on


@dataclass
class QueryPlan:
    """An execution plan decomposed from a user query."""

    original_query: str
    tasks: list[PlanTask] = field(default_factory=list)
    is_mixed: bool = False

    @property
    def structured_tasks(self) -> list[PlanTask]:
        return [t for t in self.tasks if t.type == "structured"]

    @property
    def unstructured_tasks(self) -> list[PlanTask]:
        return [t for t in self.tasks if t.type == "unstructured"]


class QueryPlanner:
    """LLM-driven query planner that decomposes a query into typed sub-tasks.

    Usage:
        planner = QueryPlanner(settings)
        plan = planner.plan("2号楼有哪些CT设备?做增强CT前要注意什么?")
        for task in plan.tasks:
            if task.type == "structured":
                structured_engine.execute(task.description)
            else:
                hybrid_search.search(task.description)
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._llm = LLMFactory.create(settings)

        prompt_path = (
            Path(__file__).resolve().parent.parent.parent.parent
            / "config" / "prompts" / "query_planning.txt"
        )
        self._prompt_template = ""
        if prompt_path.exists():
            self._prompt_template = prompt_path.read_text(encoding="utf-8")
        else:
            _log.warning("QueryPlanner: prompt template not found at %s", prompt_path)

    def plan(self, query: str) -> QueryPlan:
        """Decompose a user query into an ordered execution plan.

        Always uses LLM for reasoning. Falls back to a single unstructured
        task if the LLM call fails or the prompt is missing.
        """
        query = query.strip()
        if not query:
            return QueryPlan(original_query=query)

        if not self._prompt_template:
            _log.warning("QueryPlanner: no prompt, defaulting to single unstructured task")
            return self._fallback_plan(query)

        try:
            prompt = self._prompt_template + f"\n\n用户查询：{query}\n输出："
            resp = self._llm.chat(
                [ChatMessage(role="user", content=prompt)],
                temperature=0.0,
            )
            plan = self._parse_response(resp.content, query)
            _log.info(
                "QueryPlanner: %d tasks (structured=%d, unstructured=%d), mixed=%s",
                len(plan.tasks), len(plan.structured_tasks),
                len(plan.unstructured_tasks), plan.is_mixed,
            )
            return plan
        except Exception as e:
            _log.warning("QueryPlanner failed: %s, using fallback", e)
            return self._fallback_plan(query)

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    @classmethod
    def _parse_response(cls, raw: str, original_query: str) -> QueryPlan:
        """Parse the LLM JSON response into a QueryPlan."""
        cleaned = raw.strip()

        # Strip markdown code fences
        m = _FENCE_RE.search(cleaned)
        if m:
            cleaned = m.group(1).strip()

        # Try direct JSON parse
        try:
            data = json.loads(cleaned)
            return cls._build_plan(data, original_query)
        except json.JSONDecodeError:
            pass

        # Try to find JSON object in text
        json_match = re.search(r'\{[^{}]*"tasks"\s*:\s*\[.*?\][^{}]*\}', cleaned, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group())
                return cls._build_plan(data, original_query)
            except json.JSONDecodeError:
                pass

        _log.warning("QueryPlanner: could not parse LLM response: %s", raw[:200])
        return cls._fallback_plan(original_query)

    @staticmethod
    def _build_plan(data: dict, original_query: str) -> QueryPlan:
        tasks_data = data.get("tasks", [])
        if not tasks_data:
            return QueryPlanner._fallback_plan(original_query)

        tasks = []
        for td in tasks_data:
            task_type = td.get("type", "unstructured")
            if task_type not in ("structured", "unstructured"):
                task_type = "unstructured"

            tasks.append(
                PlanTask(
                    id=td.get("id", f"t{len(tasks)+1}"),
                    type=task_type,
                    description=td.get("description", original_query),
                    reason=td.get("reason", ""),
                    depends_on=td.get("depends_on", []),
                )
            )

        is_mixed = (
            any(t.type == "structured" for t in tasks)
            and any(t.type == "unstructured" for t in tasks)
        )
        return QueryPlan(original_query=original_query, tasks=tasks, is_mixed=is_mixed)

    @staticmethod
    def _fallback_plan(query: str) -> QueryPlan:
        """Safe fallback: single unstructured task."""
        return QueryPlan(
            original_query=query,
            tasks=[PlanTask(id="t1", type="unstructured", description=query, reason="fallback")],
            is_mixed=False,
        )
