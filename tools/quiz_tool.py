"""LangChain quiz tool backed by the deterministic local quiz engine.

The engine symbols are re-exported here so tests and UI code can import them
from either ``tools.quiz_engine`` or ``tools.quiz_tool``. The agent tool returns
the correct answer and explanation so the main model can evaluate a student's
attempt; the dedicated Quiz Practice panel uses the engine directly and never
sees answer data before submission.
"""

from __future__ import annotations

import random

from langchain_core.tools import tool

from tools.quiz_engine import (
    VALID_DIFFICULTIES,
    VALID_TOPICS,
    QuizFeedback,
    QuizOption,
    QuizRequestError,
    QuizView,
    create_quiz_view,
    grade_quiz,
    normalize_quiz_request,
    pick_quiz_question,
)

# Module-level RNG so the tool works without a caller-supplied generator.
# Tests can monkeypatch this attribute with a seeded random.Random.
_RNG = random.Random()


@tool
def quiz_question(topic: str, difficulty: str) -> str:
    """Return a practice multiple-choice question from the local quiz bank.

    Questions come from a local, instructor-maintained bank and are NOT generated
    by the LLM. Use this tool when the student asks for a practice
    question. Pass a topic and a difficulty ("easy", "medium", or "hard"); use
    "easy" when the student does not specify one. The returned text includes
    the shuffled options, the correct answer letter, and an explanation so the
    assistant can evaluate an attempt after the student answers.
    """

    try:
        canonical_topic, canonical_difficulty = normalize_quiz_request(topic, difficulty)
        record = pick_quiz_question(canonical_topic, canonical_difficulty, _RNG)
        view = create_quiz_view(record, _RNG)
    except QuizRequestError as exc:
        return f"Could not prepare a quiz. {exc}"

    correct_display_index = next(
        index
        for index, option in enumerate(view.options)
        if option.option_id == record.correct_index
    )
    correct_letter = chr(ord("A") + correct_display_index)
    lines = [f"Question: {view.question}"]
    for index, option in enumerate(view.options):
        lines.append(f"{chr(ord('A') + index)}. {option.text}")
    lines.append(f"Correct answer: {correct_letter}. {record.options[record.correct_index]}")
    lines.append(f"Explanation: {record.explanation}")
    return "\n".join(lines)


quiz_question.handle_validation_error = (  # type: ignore[attr-defined]
    "Could not prepare a quiz. Please provide a topic and difficulty as text."
)

__all__ = [
    "VALID_DIFFICULTIES",
    "VALID_TOPICS",
    "QuizFeedback",
    "QuizOption",
    "QuizRequestError",
    "QuizView",
    "create_quiz_view",
    "grade_quiz",
    "normalize_quiz_request",
    "pick_quiz_question",
    "quiz_question",
]
