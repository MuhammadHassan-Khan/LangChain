"""Structured study-planner agent and invocation service.

The planner is a separate, stateless agent configured with
``response_format=StudyPlan`` and the ``study_hours`` tool. LangChain selects
its structured-output strategy automatically (``ToolStrategy`` for models
without native structured output, ``ProviderStrategy`` where supported) and
places the validated result in ``result["structured_response"]``. The app reads
only that field and rejects missing, wrong-typed, or invalid plans.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph

from agent.prompts import PLANNER_SYSTEM_PROMPT
from config.errors import INVALID_PLAN_MESSAGE, PlanGenerationError, classify_error
from schemas.study_plan import StudyPlan
from tools.study_tool import study_hours

MAX_PLAN_REQUEST_CHARS = 1000


def build_planner_agent(model: BaseChatModel) -> CompiledStateGraph:
    """Build the stateless planner agent with ``StudyPlan`` structured output."""

    return create_agent(
        model=model,
        tools=[study_hours],
        system_prompt=PLANNER_SYSTEM_PROMPT,
        response_format=StudyPlan,
    )


def _invalid_plan_error() -> PlanGenerationError:
    return PlanGenerationError(INVALID_PLAN_MESSAGE, category="invalid_output")


def generate_study_plan(planner_agent: CompiledStateGraph, request: str) -> StudyPlan:
    """Generate and validate a ``StudyPlan`` from a student request.

    Empty/blank requests and requests longer than 1,000 characters are rejected
    before any model call. Provider errors and missing/invalid structured output
    become :class:`PlanGenerationError` with a safe message; plan fields are
    never hand-repaired.
    """

    if not isinstance(request, str):
        raise PlanGenerationError(
            "Please enter a study-plan request as text.", category="invalid_output"
        )
    trimmed = request.strip()
    if not trimmed:
        raise PlanGenerationError(
            "Please enter a study-plan request before submitting.",
            category="invalid_output",
        )
    if len(trimmed) > MAX_PLAN_REQUEST_CHARS:
        raise PlanGenerationError(
            f"Please shorten your study-plan request to {MAX_PLAN_REQUEST_CHARS} characters or fewer.",
            category="invalid_output",
        )

    try:
        result: Any = planner_agent.invoke(
            {"messages": [{"role": "user", "content": trimmed}]}
        )
    except PlanGenerationError:
        raise
    except Exception as exc:
        safe = classify_error(exc)
        raise PlanGenerationError(safe.message, category=safe.category) from None

    if not isinstance(result, Mapping):
        raise _invalid_plan_error()
    plan = result.get("structured_response")
    if plan is None:
        raise _invalid_plan_error()
    if not isinstance(plan, StudyPlan):
        raise _invalid_plan_error()

    try:
        # Re-validate through the public model to guarantee a fresh, fully
        # validated instance even if a custom test/agent returned a subclass.
        return StudyPlan.model_validate(plan.model_dump())
    except Exception:
        raise _invalid_plan_error() from None


__all__ = [
    "MAX_PLAN_REQUEST_CHARS",
    "PlanGenerationError",
    "build_planner_agent",
    "generate_study_plan",
]
