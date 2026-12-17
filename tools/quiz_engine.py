"""Deterministic quiz engine with no LangChain or provider dependencies.

This module is intentionally framework-free. It normalizes quiz requests,
creates a public question view that contains no answer or explanation, grades a
submission, and selects questions with an injectable random generator. The
Streamlit Quiz Practice panel uses it directly; the ``quiz_question`` agent
tool wraps it separately.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from data.quiz_bank import (
    DIFFICULTIES,
    QUIZ_BANK,
    QuizRecord,
    questions_for,
    resolve_quiz_difficulty,
    resolve_quiz_topic,
    topic_label,
)

VALID_TOPICS = tuple(dict.fromkeys(record.topic for record in QUIZ_BANK))
VALID_DIFFICULTIES = DIFFICULTIES


class QuizRequestError(ValueError):
    """Raised when a quiz topic or difficulty is empty or unsupported."""


@dataclass(frozen=True)
class QuizOption:
    """One displayed option: opaque original index plus text."""

    option_id: int
    text: str


@dataclass(frozen=True)
class QuizView:
    """Public, pre-submission question view with no answer or explanation."""

    question_id: str
    topic: str
    topic_label: str
    difficulty: str
    question: str
    options: tuple[QuizOption, ...]


@dataclass(frozen=True)
class QuizFeedback:
    """Result of grading one submitted option."""

    is_correct: bool
    selected_option_id: int
    selected_text: str
    correct_option_id: int
    correct_text: str
    explanation: str


def _valid_options_text() -> str:
    return (
        f"Valid topics: {', '.join(VALID_TOPICS)}. "
        f"Valid difficulties: {', '.join(VALID_DIFFICULTIES)}."
    )


def normalize_quiz_request(topic: object, difficulty: object) -> tuple[str, str]:
    """Resolve topic/difficulty aliases or raise :class:`QuizRequestError`.

    Unsupported or blank values are never silently mapped to a default.
    """

    canonical_topic = resolve_quiz_topic(topic)
    if canonical_topic is None:
        raw = topic.strip() if isinstance(topic, str) and topic.strip() else "(blank)"
        raise QuizRequestError(f"Unsupported quiz topic {raw!r}. {_valid_options_text()}")

    canonical_difficulty = resolve_quiz_difficulty(difficulty)
    if canonical_difficulty is None:
        raw = difficulty.strip() if isinstance(difficulty, str) and difficulty.strip() else "(blank)"
        raise QuizRequestError(
            f"Unsupported quiz difficulty {raw!r}. {_valid_options_text()}"
        )
    return canonical_topic, canonical_difficulty


def pick_quiz_question(
    topic: object, difficulty: object, rng: random.Random | None = None
) -> QuizRecord:
    """Select a local question for the normalized request using ``rng``."""

    canonical_topic, canonical_difficulty = normalize_quiz_request(topic, difficulty)
    generator = rng if rng is not None else random.Random()
    candidates = questions_for(canonical_topic, canonical_difficulty)
    if not candidates:  # pragma: no cover - guarded by bank invariants/tests
        raise QuizRequestError(
            f"No quiz questions are available for {canonical_topic}/{canonical_difficulty}. "
            f"{_valid_options_text()}"
        )
    return generator.choice(candidates)


def create_quiz_view(
    record: QuizRecord, rng: random.Random | None = None
) -> QuizView:
    """Build a shuffled public view that excludes correct index and explanation.

    ``option_id`` is the option's original index in the bank record, so the
    grader can resolve a selection without exposing which option is correct.
    """

    generator = rng if rng is not None else random.Random()
    indices = list(range(len(record.options)))
    generator.shuffle(indices)
    options = tuple(
        QuizOption(option_id=index, text=record.options[index]) for index in indices
    )
    return QuizView(
        question_id=record.id,
        topic=record.topic,
        topic_label=topic_label(record.topic),
        difficulty=record.difficulty,
        question=record.question,
        options=options,
    )


def _record_for_id(question_id: str) -> QuizRecord:
    for record in QUIZ_BANK:
        if record.id == question_id:
            return record
    raise QuizRequestError("That quiz question is no longer available. Load a new question.")


def grade_quiz(record_or_id: QuizRecord | str, selected_option_id: object) -> QuizFeedback:
    """Grade one selection and return deterministic feedback.

    ``selected_option_id`` must be an integer original option index (booleans are
    rejected). Passing a question ID is supported for callers that keep only the
    public question ID, as the UI does.
    """

    record = record_or_id if isinstance(record_or_id, QuizRecord) else _record_for_id(record_or_id)
    if isinstance(selected_option_id, bool) or not isinstance(selected_option_id, int):
        raise ValueError("Selected option must be a valid option id.")
    if not 0 <= selected_option_id < len(record.options):
        raise ValueError("Selected option is not one of this question's options.")

    correct_text = record.options[record.correct_index]
    return QuizFeedback(
        is_correct=selected_option_id == record.correct_index,
        selected_option_id=selected_option_id,
        selected_text=record.options[selected_option_id],
        correct_option_id=record.correct_index,
        correct_text=correct_text,
        explanation=record.explanation,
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
]
