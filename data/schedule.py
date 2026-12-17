"""Structured local course-schedule data.

The schedule is intentionally tiny and immutable. Times are stored as
``datetime.time`` values rather than preformatted strings so formatting and
tests share one structured source. Nothing here imports LangChain, Pydantic,
Streamlit, or provider packages.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time

from data.normalization import normalize_key


@dataclass(frozen=True)
class CourseSchedule:
    """One course meeting pattern.

    ``course`` is the canonical display name, ``days`` are weekday names in
    meeting order, and ``aliases`` are additional names accepted by the tool.
    """

    course: str
    days: tuple[str, ...]
    start: time
    end: time
    aliases: tuple[str, ...] = ()


SCHEDULE_DATA: tuple[CourseSchedule, ...] = (
    CourseSchedule(
        course="Python",
        days=("Monday", "Wednesday"),
        start=time(hour=19, minute=0),
        end=time(hour=21, minute=0),
        aliases=("python programming", "python class", "python course"),
    ),
    CourseSchedule(
        course="LangChain",
        days=("Saturday",),
        start=time(hour=15, minute=0),
        end=time(hour=18, minute=0),
        aliases=("lang chain", "lang-chain", "langchain course"),
    ),
)

_SCHEDULE_LOOKUP: dict[str, CourseSchedule] = {
    normalize_key(name): schedule
    for schedule in SCHEDULE_DATA
    for name in (schedule.course, *schedule.aliases)
}


def available_courses() -> tuple[str, ...]:
    """Return canonical course names in display order."""

    return tuple(schedule.course for schedule in SCHEDULE_DATA)


def find_course_schedule(course_name: object) -> CourseSchedule | None:
    """Resolve a canonical name or alias; return ``None`` when not found.

    Resolution is exact after normalization (no fuzzy/partial matching), so a
    near-miss can never return the wrong class time.
    """

    key = normalize_key(course_name)
    if not key:
        return None
    return _SCHEDULE_LOOKUP.get(key)


def format_clock(value: time) -> str:
    """Format a time as a friendly 12-hour clock string (e.g. ``7:00 PM``)."""

    rendered = value.strftime("%I:%M %p")
    return rendered[1:] if rendered.startswith("0") else rendered


def format_days(days: tuple[str, ...]) -> str:
    """Join weekdays as ``Monday and Wednesday`` or ``Monday, Wednesday``."""

    if not days:
        return ""
    if len(days) == 1:
        return days[0]
    if len(days) == 2:
        return f"{days[0]} and {days[1]}"
    return ", ".join(days[:-1]) + f", and {days[-1]}"


def format_course_schedule(schedule: CourseSchedule) -> str:
    """Render one schedule record as a readable sentence."""

    return (
        f"{schedule.course} meets {format_days(schedule.days)}, "
        f"{format_clock(schedule.start)}–{format_clock(schedule.end)}."
    )
