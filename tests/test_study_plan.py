"""Tests for the StudyPlan schema, planner builder wiring, and service errors."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

import agent.planner_agent as planner_module
from agent.planner_agent import (
    MAX_PLAN_REQUEST_CHARS,
    PlanGenerationError,
    build_planner_agent,
    generate_study_plan,
)
from agent.prompts import PLANNER_SYSTEM_PROMPT
from config.errors import (
    AUTH_MESSAGE,
    GENERIC_MESSAGE,
    INVALID_PLAN_MESSAGE,
    NETWORK_MESSAGE,
    RATE_LIMIT_MESSAGE,
)
from conftest import FakePlannerAgent, ScriptedChatModel
from schemas.study_plan import StudyPlan, calculate_total_hours
from tools.study_tool import study_hours


def _valid_plan(**overrides) -> StudyPlan:
    data = {
        "topics": ["Tools", "Memory", "Agents"],
        "hours_per_topic": 2.0,
        "total_hours": 6.0,
        "tip": "Review each topic with a small quiz.",
    }
    data.update(overrides)
    return StudyPlan(**data)


# --------------------------------------------------------------------- Schema
def test_valid_plan_and_ordered_topics_preserved():
    plan = _valid_plan(topics=["  Tools  ", "Memory", "Agents"])
    assert plan.topics == ["Tools", "Memory", "Agents"]
    assert plan.hours_per_topic == 2.0
    assert plan.total_hours == 6.0
    assert plan.tip == "Review each topic with a small quiz."


def test_required_fields_are_enforced():
    for field in ("topics", "hours_per_topic", "total_hours", "tip"):
        data = {
            "topics": ["Tools"],
            "hours_per_topic": 1,
            "total_hours": 1,
            "tip": "Practice daily.",
        }
        del data[field]
        with pytest.raises(ValidationError):
            StudyPlan(**data)


@pytest.mark.parametrize(
    "topics",
    [
        [],
        ["   "],
        ["Tools", "   "],
        ["Tools", "tools"],
        ["Tools", "  TOOLS  "],
        [f"Topic {i}" for i in range(21)],
    ],
)
def test_invalid_topics_are_rejected(topics):
    with pytest.raises(ValidationError):
        _valid_plan(topics=topics, total_hours=len(topics) * 2.0)


def test_twenty_topics_are_allowed():
    topics = [f"Topic {i}" for i in range(20)]
    plan = _valid_plan(topics=topics, hours_per_topic=1.0, total_hours=20.0)
    assert plan.topics == topics
    assert plan.total_hours == 20.0


@pytest.mark.parametrize(
    "hours",
    [0, -1, float("nan"), float("inf"), float("-inf"), True, "2", None],
)
def test_invalid_hours_per_topic_rejected(hours):
    with pytest.raises(ValidationError):
        _valid_plan(hours_per_topic=hours, total_hours=6.0)


@pytest.mark.parametrize(
    "total",
    [0, -6, float("nan"), float("inf"), float("-inf"), True, "6", None],
)
def test_invalid_total_hours_rejected(total):
    with pytest.raises(ValidationError):
        _valid_plan(total_hours=total)


def test_bounds_on_hours_and_total():
    single = _valid_plan(topics=["Only"], hours_per_topic=1000, total_hours=1000)
    assert single.hours_per_topic == 1000.0
    with pytest.raises(ValidationError):
        _valid_plan(topics=["Only"], hours_per_topic=1000.01, total_hours=1000.01)
    with pytest.raises(ValidationError):
        _valid_plan(topics=["Only"], hours_per_topic=1000, total_hours=10000.01)
    # 20 topics * 1000 hours would exceed the 10,000 total cap.
    twenty = [f"Topic {i}" for i in range(20)]
    with pytest.raises(ValidationError):
        _valid_plan(topics=twenty, hours_per_topic=1000, total_hours=20000)


def test_wrong_total_beyond_tolerance_is_rejected():
    with pytest.raises(ValidationError) as excinfo:
        _valid_plan(total_hours=6.02)
    assert "total_hours" in str(excinfo.value)


def test_rounded_consistent_total_is_accepted():
    # 3 * 1.333 = 3.999 -> ROUND_HALF_UP to 2 decimals = 4.00.
    plan = _valid_plan(topics=["A", "B", "C"], hours_per_topic=1.333, total_hours=4.0)
    assert plan.total_hours == 4.0
    assert calculate_total_hours(3, 1.333) == 4.0

    # 3 * 0.335 = 1.005 -> 1.01.
    plan2 = _valid_plan(topics=["A", "B", "C"], hours_per_topic=0.335, total_hours=1.01)
    assert plan2.total_hours == 1.01


def test_total_tolerance_boundary_is_accepted_and_one_cent_beyond_rejected():
    # Expected 4.00; 4.01 is exactly at the 0.01 tolerance.
    assert _valid_plan(
        topics=["A", "B", "C"], hours_per_topic=1.333, total_hours=4.01
    ).total_hours == 4.01
    with pytest.raises(ValidationError):
        _valid_plan(topics=["A", "B", "C"], hours_per_topic=1.333, total_hours=4.02)


def test_tip_validation_and_length_bound():
    with pytest.raises(ValidationError):
        _valid_plan(tip="   ")
    with pytest.raises(ValidationError):
        _valid_plan(tip="x" * 301)
    assert _valid_plan(tip="x" * 300).tip == "x" * 300


def test_extra_fields_are_rejected():
    data = _valid_plan().model_dump()
    data["extra"] = "not allowed"
    with pytest.raises(ValidationError):
        StudyPlan(**data)


def test_schema_has_descriptions_for_planner_prompting():
    properties = StudyPlan.model_json_schema()["properties"]
    for field in ("topics", "hours_per_topic", "total_hours", "tip"):
        assert properties[field].get("description")


# ------------------------------------------------------------- Planner prompt
def test_planner_prompt_contains_required_behavior_rules():
    prompt = PLANNER_SYSTEM_PROMPT
    lowered = prompt.lower()
    assert "concise, ordered study plans" in lowered
    assert "keep them exactly and preserve their order" in lowered
    assert "return exactly that many topics" in lowered
    assert "3 to 5" in lowered
    assert "1.0" in lowered
    assert "study_hours" in prompt
    assert "total_hours" in prompt
    assert "rounded to 2 decimal places" in lowered
    assert "exactly one short, motivating, practical study tip" in lowered
    assert "Do not ask follow-up questions" in prompt
    assert "Do not add extra fields" in prompt
    assert "{messages}" not in prompt


# --------------------------------------------------------------- Builder wiring
def test_planner_builder_wiring_uses_real_create_agent_and_study_hours(monkeypatch):
    captured: dict = {}
    sentinel = object()

    def fake_create_agent(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(planner_module, "create_agent", fake_create_agent)
    model = object()
    result = build_planner_agent(model)  # type: ignore[arg-type]
    assert result is sentinel
    assert captured["model"] is model
    assert captured["tools"] == [study_hours]
    assert captured["system_prompt"] == PLANNER_SYSTEM_PROMPT
    assert captured["response_format"] is StudyPlan
    assert "checkpointer" not in captured
    assert "middleware" not in captured


def test_real_planner_agent_returns_structured_response_after_tool_call():
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "study_hours",
                        "args": {"topics": 3, "hours_per_topic": 2.0},
                        "id": "call_study",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "StudyPlan",
                        "args": {
                            "topics": ["Tools", "Memory", "Agents"],
                            "hours_per_topic": 2.0,
                            "total_hours": 6.0,
                            "tip": "Review daily.",
                        },
                        "id": "call_plan",
                        "type": "tool_call",
                    }
                ],
            ),
        ]
    )
    planner = build_planner_agent(model)
    result = planner.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Plan 3 topics: Tools, Memory, Agents; 2 hours each.",
                }
            ]
        }
    )
    # Structured output uses ToolStrategy for the fake model, and the tool loop
    # still runs before the StudyPlan tool call produces structured_response.
    assert "study_hours" in model.bound_tool_names
    assert "StudyPlan" in model.bound_tool_names
    tool_messages = [
        message
        for message in result["messages"]
        if getattr(message, "type", None) == "tool"
    ]
    assert any("Estimated study time: 6 hours" in str(m.content) for m in tool_messages)
    plan = result["structured_response"]
    assert isinstance(plan, StudyPlan)
    assert plan.topics == ["Tools", "Memory", "Agents"]
    assert plan.hours_per_topic == 2.0
    assert plan.total_hours == 6.0
    assert plan.tip == "Review daily."


# --------------------------------------------------------- Service and errors
def test_service_reads_structured_response_and_trims_request():
    plan = _valid_plan()
    planner = FakePlannerAgent(result={"messages": [], "structured_response": plan})
    returned = generate_study_plan(planner, "  Plan three topics.  ")
    assert returned == plan
    assert returned is not plan  # revalidated fresh instance
    assert planner.calls == [
        {"messages": [{"role": "user", "content": "Plan three topics."}]}
    ]


def test_service_rejects_empty_and_oversized_requests_before_invoke():
    planner = FakePlannerAgent(result={"structured_response": _valid_plan()})
    for bad in ("", "   ", "\n\t ", None, 123):
        with pytest.raises(PlanGenerationError) as excinfo:
            generate_study_plan(planner, bad)  # type: ignore[arg-type]
        assert excinfo.value.category == "invalid_output"
    with pytest.raises(PlanGenerationError) as empty_exc:
        generate_study_plan(planner, "   ")
    assert "request" in str(empty_exc.value).lower()
    assert planner.calls == []

    oversized = "x" * (MAX_PLAN_REQUEST_CHARS + 1)
    with pytest.raises(PlanGenerationError) as excinfo:
        generate_study_plan(planner, oversized)
    assert "1,000" in str(excinfo.value) or "1000" in str(excinfo.value)
    assert planner.calls == []


def test_service_accepts_exactly_1000_character_request():
    planner = FakePlannerAgent(result={"structured_response": _valid_plan()})
    request = "x" * MAX_PLAN_REQUEST_CHARS
    generate_study_plan(planner, request)
    assert planner.calls == [{"messages": [{"role": "user", "content": request}]}]


def test_service_accepts_request_trimmed_to_limit():
    planner = FakePlannerAgent(result={"structured_response": _valid_plan()})
    request = "  " + "x" * MAX_PLAN_REQUEST_CHARS + "  "
    generate_study_plan(planner, request)
    assert planner.calls[0]["messages"][0]["content"] == "x" * MAX_PLAN_REQUEST_CHARS


@pytest.mark.parametrize(
    "result",
    [
        {},
        {"messages": []},
        {"structured_response": None},
        {"structured_response": "not a plan"},
        {"structured_response": {"topics": ["A"]}},
        None,
        [],
    ],
)
def test_service_rejects_missing_or_wrong_structured_response(result):
    planner = FakePlannerAgent(result=result)
    with pytest.raises(PlanGenerationError) as excinfo:
        generate_study_plan(planner, "Plan LangChain basics.")
    assert excinfo.value.category == "invalid_output"
    assert str(excinfo.value) == INVALID_PLAN_MESSAGE
    assert len(planner.calls) == 1


def test_service_revalidates_plan_constructed_without_validation():
    # model_construct bypasses validators; the service must catch bad data
    # rather than trusting an unvalidated StudyPlan instance.
    invalid_plan = StudyPlan.model_construct(
        topics=["Tools", "tools"],
        hours_per_topic=1.0,
        total_hours=99.0,
        tip="x",
    )
    planner = FakePlannerAgent(result={"structured_response": invalid_plan})
    with pytest.raises(PlanGenerationError) as excinfo:
        generate_study_plan(planner, "Plan something.")
    assert excinfo.value.category == "invalid_output"
    assert str(excinfo.value) == INVALID_PLAN_MESSAGE


class _StatusError(RuntimeError):
    """Fake provider error carrying only a numeric status code."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


@pytest.mark.parametrize(
    "error, category, expected_message",
    [
        (_StatusError(401, "Incorrect API key: fake-secret-value"), "auth", AUTH_MESSAGE),
        (_StatusError(429, "quota fake-secret-value"), "rate_limit", RATE_LIMIT_MESSAGE),
        (TimeoutError("timed out fake-secret-value"), "timeout_network", NETWORK_MESSAGE),
        (RuntimeError("boom fake-secret-value"), "generic", GENERIC_MESSAGE),
    ],
)
def test_service_maps_provider_errors_to_safe_plan_errors(
    error, category, expected_message
):
    planner = FakePlannerAgent(error=error)
    with pytest.raises(PlanGenerationError) as excinfo:
        generate_study_plan(planner, "Plan LangChain basics.")
    assert excinfo.value.category == category
    assert str(excinfo.value) == expected_message
    assert "fake-secret-value" not in str(excinfo.value)
    assert "fake-secret-value" not in repr(excinfo.value)
    assert excinfo.value.__cause__ is None


def test_plan_generation_error_is_safe_when_classified():
    from config.errors import classify_error

    error = PlanGenerationError(INVALID_PLAN_MESSAGE, category="invalid_output")
    safe = classify_error(error)
    assert safe.category == "invalid_output"
    assert safe.message == INVALID_PLAN_MESSAGE
