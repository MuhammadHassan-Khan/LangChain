"""Pydantic schema and shared arithmetic for validated study plans.

Two components share this module:

* :func:`calculate_total_hours` is the single source of truth for
  ``topics × hours_per_topic`` arithmetic, used by both the ``study_hours``
  tool and ``StudyPlan`` validation. Decimal ``ROUND_HALF_UP`` avoids binary
  float surprises such as ``3 × 1.333 = 3.999``.
* :class:`StudyPlan` is the structured-output schema returned by the planner
  agent. The app validates it and never hand-repairs an invalid plan.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Upper bounds are abuse/overflow guardrails, not curriculum rules.
MAX_TOPICS = 1000
MAX_HOURS_PER_TOPIC = 1000.0
MAX_TOTAL_HOURS = 10000.0
_TWO_PLACES = Decimal("0.01")
_TOTAL_TOLERANCE = 0.01


def calculate_total_hours(topics_count: int, hours_per_topic: float | int) -> float:
    """Return ``topics_count × hours_per_topic`` rounded to 2 decimals.

    Validation is strict: booleans, non-integers, non-finite numbers, zero or
    negative values, and values beyond the module guardrails raise
    :class:`ValueError` with a plain-language reason. The return value is a
    float for convenient display, but all arithmetic happens in ``Decimal``.
    """

    if isinstance(topics_count, bool) or not isinstance(topics_count, int):
        raise ValueError("topics must be a whole number")
    if topics_count <= 0:
        raise ValueError("topics must be greater than 0")
    if topics_count > MAX_TOPICS:
        raise ValueError(f"topics must be at most {MAX_TOPICS}")

    if isinstance(hours_per_topic, bool) or not isinstance(hours_per_topic, (int, float)):
        raise ValueError("hours per topic must be a number")
    try:
        decimal_hours = Decimal(str(hours_per_topic))
    except (InvalidOperation, ValueError):
        raise ValueError("hours per topic must be a finite number") from None
    if not decimal_hours.is_finite():
        raise ValueError("hours per topic must be finite")
    if decimal_hours <= 0:
        raise ValueError("hours per topic must be greater than 0")
    if decimal_hours > Decimal(str(MAX_HOURS_PER_TOPIC)):
        raise ValueError(f"hours per topic must be at most {MAX_HOURS_PER_TOPIC:g}")

    total = (Decimal(topics_count) * decimal_hours).quantize(
        _TWO_PLACES, rounding=ROUND_HALF_UP
    )
    if total > Decimal(str(MAX_TOTAL_HOURS)):
        raise ValueError(f"total hours must be at most {MAX_TOTAL_HOURS:g}")
    return float(total)


def _reject_bool_or_non_number(value: Any, label: str) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    return value


class StudyPlan(BaseModel):
    """Validated structured study plan returned by the planner agent."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    topics: list[str] = Field(
        min_length=1,
        max_length=20,
        description="Specific topics in the order the student should study them; no duplicates.",
    )
    hours_per_topic: float = Field(
        gt=0,
        le=1000,
        allow_inf_nan=False,
        description="Estimated study hours for each topic.",
    )
    total_hours: float = Field(
        gt=0,
        le=10000,
        allow_inf_nan=False,
        description="Must equal len(topics) * hours_per_topic, rounded to 2 decimal places.",
    )
    tip: str = Field(
        min_length=1,
        max_length=300,
        description="One short, motivating study tip.",
    )

    @field_validator("topics")
    @classmethod
    def _validate_topics(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            if not isinstance(item, str):
                raise ValueError("Each topic must be text")
            topic = item.strip()
            if not topic:
                raise ValueError("Topics must not contain blank entries")
            folded = topic.casefold()
            if folded in seen:
                raise ValueError(f"Duplicate topic is not allowed: {topic!r}")
            seen.add(folded)
            cleaned.append(topic)
        return cleaned

    @field_validator("hours_per_topic", "total_hours", mode="before")
    @classmethod
    def _validate_numbers(cls, value: Any, info: Any) -> Any:
        return _reject_bool_or_non_number(value, info.field_name)

    @field_validator("tip")
    @classmethod
    def _validate_tip(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Tip must not be blank")
        return value.strip()

    @model_validator(mode="after")
    def _validate_total(self) -> "StudyPlan":
        expected = calculate_total_hours(len(self.topics), self.hours_per_topic)
        if abs(self.total_hours - expected) > _TOTAL_TOLERANCE + 1e-9:
            raise ValueError(
                "total_hours must equal len(topics) * hours_per_topic "
                f"(expected {expected:.2f}, got {self.total_hours})."
            )
        return self


__all__ = [
    "MAX_HOURS_PER_TOPIC",
    "MAX_TOPICS",
    "MAX_TOTAL_HOURS",
    "StudyPlan",
    "calculate_total_hours",
]
