"""Tests for structured course-schedule data and the ``course_schedule`` tool."""

from __future__ import annotations

import pytest

from data.schedule import SCHEDULE_DATA, find_course_schedule, format_course_schedule
from tools.schedule_tool import course_schedule


def test_tool_metadata():
    assert course_schedule.name == "course_schedule"
    assert "course" in course_schedule.description.lower()
    assert "class" in course_schedule.description.lower()
    assert "time" in course_schedule.description.lower()


def test_python_and_langchain_lookups():
    assert (
        course_schedule.invoke({"course_name": "Python"})
        == "Python meets Monday and Wednesday, 7:00 PM–9:00 PM."
    )
    assert (
        course_schedule.invoke({"course_name": "LangChain"})
        == "LangChain meets Saturday, 3:00 PM–6:00 PM."
    )


@pytest.mark.parametrize(
    "name, expected_course",
    [
        ("python", "Python"),
        ("  PYTHON  ", "Python"),
        ("Python?!", "Python"),
        ("(python programming)", "Python"),
        ("  Python   Programming ", "Python"),
        ("PYTHON CLASS", "Python"),
        ("langchain", "LangChain"),
        ("  lang   chain  ", "LangChain"),
        ("Lang-Chain.", "LangChain"),
        ("LangChain?!", "LangChain"),
    ],
)
def test_case_whitespace_punctuation_and_aliases(name, expected_course):
    result = course_schedule.invoke({"course_name": name})
    assert expected_course in result
    assert "meets" in result


def test_only_structured_data_is_used():
    assert len(SCHEDULE_DATA) == 2
    python = find_course_schedule("Python")
    assert python is not None
    assert python.days == ("Monday", "Wednesday")
    assert (python.start.hour, python.end.hour) == (19, 21)
    assert format_course_schedule(python) == course_schedule.invoke({"course_name": "Python"})
    # No room, instructor, or date claims exist in the data or output.
    rendered = " ".join(format_course_schedule(item) for item in SCHEDULE_DATA).lower()
    assert "room" not in rendered
    assert "instructor" not in rendered
    assert "date" not in rendered


@pytest.mark.parametrize("name", ["History", "Java", "Pyth", "Chain"])
def test_unknown_course_is_honest_and_lists_available(name):
    result = course_schedule.invoke({"course_name": name})
    assert name in result
    assert "couldn't find" in result.lower()
    assert "Python" in result and "LangChain" in result
    assert "meets" not in result
    assert "PM" not in result


@pytest.mark.parametrize("name", ["", "   ", "!!!", None])
def test_empty_input_is_safe(name):
    result = course_schedule.invoke({"course_name": name})
    # None fails tool argument schema validation, which returns a safe string
    # rather than raising (handle_validation_error).
    assert isinstance(result, str)
    assert len(result) > 0
    assert "PM" not in result
