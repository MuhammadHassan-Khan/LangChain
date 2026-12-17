"""Tests for the shared total-hours helper and ``study_hours`` tool."""

from __future__ import annotations

import pytest

from schemas.study_plan import (
    MAX_HOURS_PER_TOPIC,
    MAX_TOPICS,
    MAX_TOTAL_HOURS,
    calculate_total_hours,
)
from tools.study_tool import study_hours


def test_shared_helper_arithmetic_and_rounding():
    assert calculate_total_hours(5, 1.5) == 7.5
    assert calculate_total_hours(1, 0.1) == 0.1
    assert calculate_total_hours(3, 1.333) == 4.0  # 3.999 rounds HALF_UP to 4.00
    assert calculate_total_hours(2, 0.125) == 0.25
    assert calculate_total_hours(2, 0.005) == 0.01
    assert calculate_total_hours(2, 0.004) == 0.01  # 0.008 rounds to 0.01
    assert calculate_total_hours(3, 0.335) == 1.01  # 1.005 rounds HALF_UP to 1.01
    assert isinstance(calculate_total_hours(5, 1.5), float)


def test_tool_metadata():
    assert study_hours.name == "study_hours"
    description = study_hours.description.lower()
    assert "study" in description
    assert "mental arithmetic" in description or "calculate" in description
    # Schema stays numeric for the model.
    assert study_hours.args["topics"]["type"] == "integer"
    assert study_hours.args["hours_per_topic"]["type"] == "number"


@pytest.mark.parametrize(
    "topics, hours, expected",
    [
        (5, 1.5, "Estimated study time: 7.5 hours (5 topics × 1.5 hours per topic)."),
        (1, 0.1, "Estimated study time: 0.1 hours (1 topic × 0.1 hours per topic)."),
        (3, 1.333, "Estimated study time: 4 hours (3 topics × 1.333 hours per topic)."),
        (2, 2, "Estimated study time: 4 hours (2 topics × 2 hours per topic)."),
    ],
)
def test_invoke_success_messages(topics, hours, expected):
    assert study_hours.invoke({"topics": topics, "hours_per_topic": hours}) == expected
    assert study_hours.func(topics, hours) == expected


@pytest.mark.parametrize(
    "topics, hours",
    [
        (0, 1),
        (-1, 1),
        (1, 0),
        (1, -0.5),
    ],
)
def test_invalid_values_return_safe_failure(topics, hours):
    result = study_hours.invoke({"topics": topics, "hours_per_topic": hours})
    assert result.startswith("Could not calculate study time:")
    assert "Traceback" not in result


@pytest.mark.parametrize(
    "topics, hours",
    [
        (True, 1.5),
        (1, True),
        (1, float("nan")),
        (1, float("inf")),
        (1, float("-inf")),
        ("five", 1.5),
        (1, "two"),
        (1.5, 1),
        (None, 1),
    ],
)
def test_invalid_types_via_invoke_never_raise(topics, hours):
    result = study_hours.invoke({"topics": topics, "hours_per_topic": hours})
    assert isinstance(result, str)
    assert result.startswith("Could not calculate study time:")
    assert "Traceback" not in result
    assert "ValidationError" not in result


def test_direct_function_rejects_bool_and_non_finite():
    with pytest.raises(ValueError):
        calculate_total_hours(True, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        calculate_total_hours(1, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        calculate_total_hours(1, float("nan"))
    with pytest.raises(ValueError):
        calculate_total_hours(1, float("inf"))
    with pytest.raises(ValueError):
        calculate_total_hours(1, "2")  # type: ignore[arg-type]
    assert study_hours.func(1, float("nan")).startswith("Could not calculate study time:")
    assert study_hours.func(True, 1.0).startswith("Could not calculate study time:")


def test_upper_bounds():
    assert MAX_TOPICS == 1000
    assert MAX_HOURS_PER_TOPIC == 1000
    assert MAX_TOTAL_HOURS == 10000
    assert calculate_total_hours(1000, 10) == 10000.0
    for topics, hours in [(1001, 1), (1, 1001), (100, 101)]:
        with pytest.raises(ValueError):
            calculate_total_hours(topics, hours)
        result = study_hours.invoke({"topics": topics, "hours_per_topic": hours})
        assert result.startswith("Could not calculate study time:")
