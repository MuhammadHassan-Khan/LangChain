"""LangChain tool for estimating study hours.

The arithmetic is delegated to :func:`schemas.study_plan.calculate_total_hours`
so the tool and the ``StudyPlan`` schema always agree on rounding and bounds.
Strict input validation runs both in the tool's Pydantic schema (rejecting
booleans, strings, and non-numeric values) and in the shared helper.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

from schemas.study_plan import calculate_total_hours


class StudyHoursInput(BaseModel):
    """Typed argument schema advertised to the model and enforced by the tool."""

    topics: int = Field(description="Number of topics to study (a positive whole number).")
    hours_per_topic: float = Field(
        description="Study hours for each topic (a positive finite number)."
    )

    @field_validator("topics", mode="before")
    @classmethod
    def _topics_must_be_int(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("topics must be a whole number")
        return value

    @field_validator("hours_per_topic", mode="before")
    @classmethod
    def _hours_must_be_number(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("hours_per_topic must be a number")
        return value


def _format_number(value: float | int) -> str:
    """Display a number without noisy trailing zeros (7.5, 4, 0.1)."""

    decimal_value = Decimal(str(value)).normalize()
    text = format(decimal_value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _reason(exc: Exception) -> str:
    """Return a plain reason without trailing period noise."""

    text = str(exc).strip() or "the inputs are invalid"
    return text.rstrip(".")


@tool(args_schema=StudyHoursInput)
def study_hours(topics: int, hours_per_topic: float) -> str:
    """Calculate estimated study time from a topic count and hours per topic.

    Use this tool for arithmetic about topics and hours per topic instead of
    calculating mentally. Both inputs must be positive numbers; the result
    reports the total rounded to two decimal places and never raises for
    invalid user input.
    """

    try:
        total = calculate_total_hours(topics, hours_per_topic)
    except (ValueError, TypeError) as exc:
        return f"Could not calculate study time: {_reason(exc)}."

    topics_label = "topic" if topics == 1 else "topics"
    return (
        f"Estimated study time: {_format_number(total)} hours "
        f"({topics} {topics_label} × {_format_number(hours_per_topic)} hours per topic)."
    )


# LangChain calls this when argument parsing/coercion fails (for example a
# string passed through ``study_hours.invoke``). Returning a plain string keeps
# the tool contract safe instead of surfacing a Pydantic traceback.
study_hours.handle_validation_error = (  # type: ignore[attr-defined]
    "Could not calculate study time: topics must be a whole number and hours per topic must be a number."
)

__all__ = ["StudyHoursInput", "study_hours"]
