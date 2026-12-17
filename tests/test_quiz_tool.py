"""Tests for the local quiz bank, deterministic engine, and ``quiz_question`` tool."""

from __future__ import annotations

import dataclasses
import random

import pytest

from data.quiz_bank import (
    DIFFICULTIES,
    QUIZ_BANK,
    TOPIC_LABELS,
    QuizRecord,
    validate_quiz_bank,
)
from tools import TOOLS, course_schedule, define_term, quiz_question, study_hours
from tools import quiz_tool
from tools.quiz_engine import (
    QuizFeedback,
    QuizRequestError,
    create_quiz_view,
    grade_quiz,
    normalize_quiz_request,
    pick_quiz_question,
)


def test_bank_invariants_and_full_coverage():
    validate_quiz_bank()
    assert len(QUIZ_BANK) >= 24
    cells = {(record.topic, record.difficulty) for record in QUIZ_BANK}
    assert cells == {
        (topic, difficulty)
        for topic in TOPIC_LABELS
        for difficulty in DIFFICULTIES
    }
    assert len({record.id for record in QUIZ_BANK}) == len(QUIZ_BANK)
    for record in QUIZ_BANK:
        assert len(record.options) == 4
        assert len(set(record.options)) == 4
        assert 0 <= record.correct_index <= 3
        assert not isinstance(record.correct_index, bool)
        assert record.question.strip()
        assert record.explanation.strip()
        assert record.options[record.correct_index] in record.options


def test_bank_validator_detects_corruption():
    bad = list(QUIZ_BANK)
    first = bad[0]
    bad[0] = dataclasses.replace(first, options=("A", "A", "B", "C"))
    with pytest.raises(ValueError, match="unique options"):
        validate_quiz_bank(bad)
    bad = list(QUIZ_BANK)
    bad[0] = dataclasses.replace(bad[0], correct_index=4)
    with pytest.raises(ValueError, match="correct_index"):
        validate_quiz_bank(bad)
    with pytest.raises(ValueError, match="at least 24"):
        validate_quiz_bank(QUIZ_BANK[:10])


@pytest.mark.parametrize(
    "topic_input, difficulty_input, expected",
    [
        ("python", "easy", ("python", "easy")),
        ("Python", "beginner", ("python", "easy")),
        ("  Python Fundamentals?! ", "Easy", ("python", "easy")),
        ("AI agent", "medium", ("ai_agents", "medium")),
        ("ai_agents", "intermediate", ("ai_agents", "medium")),
        ("Large Language Models", "hard", ("llms", "hard")),
        ("Tool calling", "advanced", ("tools", "hard")),
        ("retrieval-augmented generation", "easy", ("rag", "easy")),
        ("prompting", "medium", ("prompt_engineering", "medium")),
        ("prompt_engineering", "difficult", ("prompt_engineering", "hard")),
        ("conversation memory", "basic", ("memory", "easy")),
    ],
)
def test_normalization_aliases(topic_input, difficulty_input, expected):
    assert normalize_quiz_request(topic_input, difficulty_input) == expected


@pytest.mark.parametrize(
    "topic_input, difficulty_input",
    [
        ("history", "easy"),
        ("", "easy"),
        ("rag", "impossible"),
        ("rag", ""),
        (None, "easy"),
        ("rag", None),
    ],
)
def test_unsupported_requests_raise_domain_error(topic_input, difficulty_input):
    with pytest.raises(QuizRequestError) as excinfo:
        normalize_quiz_request(topic_input, difficulty_input)
    message = str(excinfo.value)
    assert "Valid topics:" in message
    assert "Valid difficulties:" in message


def test_create_quiz_view_excludes_answer_data_and_shuffles_all_options():
    record = next(r for r in QUIZ_BANK if r.topic == "rag" and r.difficulty == "easy")
    view = create_quiz_view(record, random.Random(1))
    as_dict = dataclasses.asdict(view)
    flattened_keys = set(as_dict) | set(as_dict["options"][0])
    assert "correct_index" not in flattened_keys
    assert "explanation" not in flattened_keys
    assert "correct_option_id" not in flattened_keys
    assert record.explanation not in repr(view)
    assert "correct_index" not in repr(view).lower()
    assert [option.option_id for option in view.options] != []  # all four present
    assert sorted(option.option_id for option in view.options) == [0, 1, 2, 3]
    assert sorted(option.text for option in view.options) == sorted(record.options)
    assert view.question_id == record.id
    assert view.question == record.question
    assert view.topic == record.topic
    assert view.topic_label == "RAG"
    assert view.difficulty == record.difficulty


def test_create_quiz_view_order_differs_across_seeds_and_covers_all_options():
    record = QUIZ_BANK[0]
    orders = set()
    for seed in range(25):
        view = create_quiz_view(record, random.Random(seed))
        orders.add(tuple(option.option_id for option in view.options))
    assert len(orders) > 1
    assert {tuple(sorted(order)) for order in orders} == {(0, 1, 2, 3)}


def test_pick_quiz_question_is_deterministic_under_seeded_rng():
    first = pick_quiz_question("RAG", "easy", random.Random(42))
    second = pick_quiz_question("rag", "beginner", random.Random(42))
    assert first == second
    assert first.topic == "rag" and first.difficulty == "easy"


def test_grade_quiz_correct_and_incorrect_feedback():
    record = next(r for r in QUIZ_BANK if r.topic == "python" and r.difficulty == "easy")
    correct = grade_quiz(record, record.correct_index)
    assert isinstance(correct, QuizFeedback)
    assert correct.is_correct is True
    assert correct.selected_text == record.options[record.correct_index]
    assert correct.correct_text == record.options[record.correct_index]
    assert correct.correct_option_id == record.correct_index
    assert correct.explanation == record.explanation

    wrong_index = (record.correct_index + 1) % 4
    wrong = grade_quiz(record, wrong_index)
    assert wrong.is_correct is False
    assert wrong.selected_text == record.options[wrong_index]
    assert wrong.correct_text == record.options[record.correct_index]
    assert wrong.explanation == record.explanation

    # Grading by public question ID also works for the UI's stored state.
    by_id = grade_quiz(record.id, record.correct_index)
    assert by_id.is_correct is True


@pytest.mark.parametrize("bad_id", [-1, 4, True, "0", None])
def test_grade_quiz_rejects_invalid_option_id(bad_id):
    with pytest.raises(ValueError):
        grade_quiz(QUIZ_BANK[0], bad_id)


def test_grade_quiz_rejects_unknown_question_id():
    with pytest.raises(QuizRequestError):
        grade_quiz("no-such-id", 0)


def test_quiz_question_tool_output_matches_shuffle_and_metadata(monkeypatch):
    assert quiz_question.name == "quiz_question"
    description = quiz_question.description.lower()
    assert "local" in description
    assert "not generated" in description or "not from the llm" in description or "not llm" in description
    assert "answer" in description

    monkeypatch.setattr(quiz_tool, "_RNG", random.Random(7))
    result = quiz_question.invoke({"topic": "RAG", "difficulty": "easy"})
    lines = result.splitlines()
    assert lines[0].startswith("Question: ")
    option_lines = [line for line in lines if len(line) > 3 and line[0] in "ABCD" and line[1:3] == ". "]
    assert len(option_lines) == 4
    correct_line = next(line for line in lines if line.startswith("Correct answer: "))
    explanation_line = next(line for line in lines if line.startswith("Explanation: "))
    letter = correct_line.split("Correct answer: ", 1)[1][0]
    assert letter in "ABCD"
    displayed_option = next(line for line in option_lines if line.startswith(f"{letter}. "))
    answer_text = correct_line.split(f"{letter}. ", 1)[1]
    assert displayed_option == f"{letter}. {answer_text}"

    # The displayed question and options must be a real bank record.
    record = next(r for r in QUIZ_BANK if r.id == pick_quiz_question("rag", "easy", random.Random(7)).id)
    assert record.question in result
    assert explanation_line.startswith("Explanation: ")
    assert len(explanation_line) > len("Explanation: ")


@pytest.mark.parametrize(
    "topic, difficulty",
    [("history", "easy"), ("RAG", "impossible"), ("", "")],
)
def test_quiz_question_tool_unsupported_is_friendly(topic, difficulty):
    result = quiz_question.invoke({"topic": topic, "difficulty": difficulty})
    assert isinstance(result, str)
    assert "Could not prepare a quiz" in result
    assert "Valid topics:" in result
    assert "Valid difficulties:" in result
    assert "Correct answer:" not in result


def test_quiz_question_tool_schema_invalid_input_is_safe():
    result = quiz_question.invoke({"topic": None, "difficulty": "easy"})
    assert isinstance(result, str)
    assert "Could not prepare a quiz" in result


def test_tools_package_exports_four_expected_tools():
    assert [tool.name for tool in TOOLS] == [
        "course_schedule",
        "define_term",
        "study_hours",
        "quiz_question",
    ]
    assert TOOLS == (course_schedule, define_term, study_hours, quiz_question)
