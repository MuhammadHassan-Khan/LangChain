"""The four LangChain tools registered with the main teaching agent."""

from tools.glossary_tool import define_term
from tools.quiz_tool import quiz_question
from tools.schedule_tool import course_schedule
from tools.study_tool import study_hours

TOOLS = (course_schedule, define_term, study_hours, quiz_question)

__all__ = [
    "TOOLS",
    "course_schedule",
    "define_term",
    "quiz_question",
    "study_hours",
]
