"""LangChain tool for local course-schedule lookups.

The tool is a thin, deterministic formatter around :mod:`data.schedule`. It
never calls an LLM, never reads environment variables, and never invents a
class time.
"""

from __future__ import annotations

from langchain_core.tools import tool

from data.schedule import (
    available_courses,
    find_course_schedule,
    format_course_schedule,
)


@tool
def course_schedule(course_name: str) -> str:
    """Look up the class days and times for a course in the local course schedule.

    Call this tool for every question about class days or class times. Pass a
    course name only (for example "Python" or "LangChain"), not a full question.
    The tool returns the meeting days and start/end time, or a not-found message
    listing available courses. It never guesses timings.
    """

    display_name = course_name.strip() if isinstance(course_name, str) else ""
    courses = ", ".join(available_courses())
    if not display_name:
        return f"Please provide a course name. Available courses: {courses}."

    schedule = find_course_schedule(display_name)
    if schedule is None:
        return (
            f"I couldn't find a course matching '{display_name}' in the course schedule. "
            f"Available courses: {courses}."
        )
    return format_course_schedule(schedule)


# Return a safe plain-language message when argument parsing fails (for
# example a non-string passed through ``invoke``) instead of a traceback.
course_schedule.handle_validation_error = (  # type: ignore[attr-defined]
    "Please provide a course name as text, such as Python or LangChain."
)

__all__ = ["course_schedule"]
