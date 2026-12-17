"""AppTest coverage for the deterministic, no-key Quiz Practice panel."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from data.quiz_bank import QUIZ_BANK, QuizRecord

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"

EXPECTED_TOPIC_LABELS = [
    "Python fundamentals",
    "LangChain fundamentals",
    "AI agents",
    "LLMs",
    "Tools and tool calling",
    "Memory",
    "RAG",
    "Prompt engineering",
]


def _new_app() -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=30).run()


def _record_for(quiz_state: dict) -> QuizRecord:
    question_id = quiz_state["view"]["question_id"]
    record = next(record for record in QUIZ_BANK if record.id == question_id)
    return record


def _option_labels(quiz_state: dict) -> list[str]:
    return [
        f"{chr(ord('A') + index)}. {option['text']}"
        for index, option in enumerate(quiz_state["view"]["options"])
    ]


def _label_for_option_id(quiz_state: dict, option_id: int) -> str:
    labels = _option_labels(quiz_state)
    index = next(
        i
        for i, option in enumerate(quiz_state["view"]["options"])
        if option["option_id"] == option_id
    )
    return labels[index]


def _rendered_text(at: AppTest) -> str:
    parts: list[str] = []
    for collection in (
        at.markdown,
        at.caption,
        at.info,
        at.success,
        at.warning,
        at.error,
        at.subheader,
        at.header,
        at.code,
    ):
        parts.extend(str(element.value) for element in collection)
    for metric in at.metric:
        parts.extend([str(metric.label), str(metric.value)])
    for radio in at.radio:
        parts.append(str(radio.label))
        parts.extend(str(option) for option in radio.options)
    return "\n".join(parts)


_QUIZ_WARNINGS = {
    "Please select an answer before submitting.",
    "Not quite.",
}


def _quiz_warning_values(at: AppTest) -> list[str]:
    """Feedback warnings from the quiz flow only (not the config warning banner)."""

    return [w.value for w in at.warning if w.value in _QUIZ_WARNINGS]


def _quiz_success_values(at: AppTest) -> list[str]:
    return [s.value for s in at.success if s.value == "Correct!"]


def _assert_no_reveal_before_submit(
    at: AppTest, quiz_state: dict, *, allow_validation_warning: bool = False
) -> None:
    record = _record_for(quiz_state)
    rendered = _rendered_text(at)
    assert record.question in rendered
    for option in record.options:
        assert option in rendered

    # No feedback/correctness marker or explanation is rendered or stored.
    for forbidden in (
        "Correct answer:",
        "Your answer:",
        "Explanation:",
        "Correct!",
        "Not quite.",
        record.explanation,
    ):
        assert forbidden not in rendered
    assert _quiz_success_values(at) == []
    if not allow_validation_warning:
        assert _quiz_warning_values(at) == []
    assert "That selection could not be graded. Load a new question." not in [
        error.value for error in at.error
    ]

    assert quiz_state["phase"] == "loaded"
    assert quiz_state["feedback"] is None
    public_view = quiz_state["view"]
    assert set(public_view) == {
        "question_id",
        "topic",
        "topic_label",
        "difficulty",
        "question",
        "options",
    }
    for option in public_view["options"]:
        assert set(option) == {"option_id", "text"}
    stored = repr(quiz_state)
    assert record.explanation not in stored
    for forbidden_key in ("correct_index", "correct_option_id", "is_correct", "explanation"):
        assert forbidden_key not in stored
    assert "correct" not in {key.lower() for key in quiz_state}


def _load_quiz(at: AppTest, topic_label: str = "RAG", difficulty: str = "easy") -> dict:
    at.selectbox(key="quiz_topic_select").set_value(topic_label).run()
    at.selectbox(key="quiz_difficulty_select").set_value(difficulty).run()
    at.button(key="quiz_load").click().run()
    return dict(at.session_state["quiz"])


# ---------------------------------------------------------------- Load/no-key
def test_quiz_practice_loads_without_any_api_key(clean_provider_env):
    at = _new_app()
    assert [str(e.value) for e in at.exception] == []

    # The missing-provider banner may be present, but quiz controls stay usable.
    assert at.session_state["quiz"] is None
    assert "Choose a topic and difficulty, then press Load question." in [
        info.value for info in at.info
    ]
    assert at.selectbox(key="quiz_topic_select").options == EXPECTED_TOPIC_LABELS
    assert at.selectbox(key="quiz_difficulty_select").options == [
        "easy",
        "medium",
        "hard",
    ]
    assert at.selectbox(key="quiz_difficulty_select").value == "easy"
    assert at.button(key="quiz_load").disabled is False

    quiz = _load_quiz(at, "RAG", "easy")
    assert [str(e.value) for e in at.exception] == []
    record = _record_for(quiz)

    assert quiz["phase"] == "loaded"
    assert quiz["attempt_key"] == "quiz_choice_1"
    assert quiz["view"]["question_id"] == record.id
    assert quiz["view"]["topic"] == "rag"
    assert quiz["view"]["topic_label"] == "RAG"
    assert quiz["view"]["difficulty"] == "easy"
    assert quiz["view"]["question"] == record.question
    assert len(quiz["view"]["options"]) == 4
    assert sorted(option["text"] for option in quiz["view"]["options"]) == sorted(
        record.options
    )
    assert sorted(option["option_id"] for option in quiz["view"]["options"]) == [
        0,
        1,
        2,
        3,
    ]

    radio = at.radio(key="quiz_choice_1")
    assert len(radio.options) == 4
    assert radio.options == _option_labels(quiz)
    assert radio.value is None
    assert radio.disabled is False
    assert "RAG · easy · Local question bank" in _rendered_text(at)
    assert at.metric[0].label == "Attempts" and at.metric[0].value == "0"
    assert at.metric[1].label == "Correct" and at.metric[1].value == "0"
    assert at.button(key="quiz_submit").disabled is False
    _assert_no_reveal_before_submit(at, quiz)
    assert at.session_state["quiz_attempts"] == 0
    assert at.session_state["quiz_correct"] == 0


def test_quiz_practice_handles_every_topic_label_without_leaking(clean_provider_env):
    at = _new_app()
    for topic_label in EXPECTED_TOPIC_LABELS:
        quiz = _load_quiz(at, topic_label, "easy")
        assert [str(e.value) for e in at.exception] == []
        assert quiz["view"]["topic_label"] == topic_label
        assert quiz["view"]["difficulty"] == "easy"
        _assert_no_reveal_before_submit(at, quiz)


# ------------------------------------------------------- Selection no-reveal
def test_selecting_an_option_reveals_nothing_and_does_not_count(clean_provider_env):
    at = _new_app()
    quiz = _load_quiz(at)
    record = _record_for(quiz)
    wrong_label = _label_for_option_id(quiz, (record.correct_index + 1) % 4)

    at.radio(key="quiz_choice_1").set_value(wrong_label).run()

    assert [str(e.value) for e in at.exception] == []
    current = dict(at.session_state["quiz"])
    assert current["phase"] == "loaded"
    assert current["feedback"] is None
    assert at.radio(key="quiz_choice_1").value == wrong_label
    assert at.radio(key="quiz_choice_1").disabled is False
    assert at.session_state["quiz_attempts"] == 0
    assert at.session_state["quiz_correct"] == 0
    _assert_no_reveal_before_submit(at, current)
    # The Submit button is still available only after an explicit Submit click.
    assert at.button(key="quiz_submit").disabled is False
    assert all(button.key != "quiz_next" for button in at.button)


def test_changing_topic_or_difficulty_does_not_reveal_or_count(clean_provider_env):
    at = _new_app()
    quiz = _load_quiz(at, "RAG", "easy")
    initial_state = dict(quiz)

    at.selectbox(key="quiz_topic_select").set_value("Memory").run()
    at.selectbox(key="quiz_difficulty_select").set_value("hard").run()

    assert [str(e.value) for e in at.exception] == []
    assert at.session_state["quiz"] == initial_state
    assert at.session_state["quiz_attempts"] == 0
    assert at.session_state["quiz_correct"] == 0
    _assert_no_reveal_before_submit(at, dict(at.session_state["quiz"]))


# ------------------------------------------------------------- Submit flow
def test_submit_without_selection_warns_and_changes_nothing(clean_provider_env):
    at = _new_app()
    quiz = _load_quiz(at)

    at.button(key="quiz_submit").click().run()

    assert [str(e.value) for e in at.exception] == []
    assert _quiz_warning_values(at) == ["Please select an answer before submitting."]
    current = dict(at.session_state["quiz"])
    assert current["phase"] == "loaded"
    assert current["feedback"] is None
    assert at.session_state["quiz_attempts"] == 0
    assert at.session_state["quiz_correct"] == 0
    _assert_no_reveal_before_submit(at, current, allow_validation_warning=True)


def test_submitting_correct_answer_shows_feedback_once_and_counts(
    clean_provider_env,
):
    at = _new_app()
    quiz = _load_quiz(at)
    record = _record_for(quiz)
    correct_label = _label_for_option_id(quiz, record.correct_index)

    at.radio(key="quiz_choice_1").set_value(correct_label).run()
    at.button(key="quiz_submit").click().run()

    assert [str(e.value) for e in at.exception] == []
    current = dict(at.session_state["quiz"])
    assert current["phase"] == "submitted"
    assert current["feedback"] == {
        "is_correct": True,
        "selected_text": record.options[record.correct_index],
        "correct_text": record.options[record.correct_index],
        "explanation": record.explanation,
    }
    assert at.session_state["quiz_attempts"] == 1
    assert at.session_state["quiz_correct"] == 1
    assert [(m.label, m.value) for m in at.metric] == [
        ("Attempts", "1"),
        ("Correct", "1"),
    ]

    assert _quiz_success_values(at) == ["Correct!"]
    assert _quiz_warning_values(at) == []
    rendered = _rendered_text(at)
    assert "Not quite." not in rendered
    assert rendered.count(f"**Correct answer:** {record.options[record.correct_index]}") == 1
    assert rendered.count(f"**Your answer:** {record.options[record.correct_index]}") == 1
    assert f"Explanation: {record.explanation}" in rendered
    assert at.radio(key="quiz_choice_1").disabled is True
    assert at.button(key="quiz_submit").disabled is True
    assert any(button.key == "quiz_next" for button in at.button)


def test_submitting_wrong_answer_shows_correct_answer_and_counts_attempt_only(
    clean_provider_env,
):
    at = _new_app()
    quiz = _load_quiz(at)
    record = _record_for(quiz)
    wrong_id = (record.correct_index + 1) % 4
    wrong_label = _label_for_option_id(quiz, wrong_id)

    at.radio(key="quiz_choice_1").set_value(wrong_label).run()
    at.button(key="quiz_submit").click().run()

    assert [str(e.value) for e in at.exception] == []
    current = dict(at.session_state["quiz"])
    assert current["phase"] == "submitted"
    assert current["feedback"] == {
        "is_correct": False,
        "selected_text": record.options[wrong_id],
        "correct_text": record.options[record.correct_index],
        "explanation": record.explanation,
    }
    assert at.session_state["quiz_attempts"] == 1
    assert at.session_state["quiz_correct"] == 0
    assert [(m.label, m.value) for m in at.metric] == [
        ("Attempts", "1"),
        ("Correct", "0"),
    ]

    assert _quiz_warning_values(at) == ["Not quite."]
    assert _quiz_success_values(at) == []
    rendered = _rendered_text(at)
    assert "Correct!" not in rendered
    assert rendered.count(
        f"**Correct answer:** {record.options[record.correct_index]}"
    ) == 1
    assert rendered.count(f"**Your answer:** {record.options[wrong_id]}") == 1
    assert f"Explanation: {record.explanation}" in rendered
    assert at.radio(key="quiz_choice_1").disabled is True
    assert at.button(key="quiz_submit").disabled is True


def test_feedback_and_counters_persist_across_a_plain_rerun(clean_provider_env):
    at = _new_app()
    quiz = _load_quiz(at)
    record = _record_for(quiz)
    correct_label = _label_for_option_id(quiz, record.correct_index)

    at.radio(key="quiz_choice_1").set_value(correct_label).run()
    at.button(key="quiz_submit").click().run()
    at.run()

    assert [str(e.value) for e in at.exception] == []
    current = dict(at.session_state["quiz"])
    assert current["phase"] == "submitted"
    assert current["feedback"]["is_correct"] is True
    assert at.session_state["quiz_attempts"] == 1
    assert at.session_state["quiz_correct"] == 1
    assert _quiz_success_values(at) == ["Correct!"]
    assert at.radio(key="quiz_choice_1").disabled is True


# ------------------------------------------------------- Next/Load clean-up
def test_next_question_clears_feedback_and_hides_previous_answer(
    clean_provider_env,
):
    at = _new_app()
    quiz = _load_quiz(at, "RAG", "easy")
    old_record = _record_for(quiz)
    old_correct_label = _label_for_option_id(quiz, old_record.correct_index)

    at.radio(key="quiz_choice_1").set_value(old_correct_label).run()
    at.button(key="quiz_submit").click().run()
    assert at.session_state["quiz"]["phase"] == "submitted"

    at.button(key="quiz_next").click().run()

    assert [str(e.value) for e in at.exception] == []
    current = dict(at.session_state["quiz"])
    assert current["attempt_key"] == "quiz_choice_2"
    assert current["phase"] == "loaded"
    assert current["feedback"] is None
    assert current["view"]["topic"] == "rag"
    assert current["view"]["difficulty"] == "easy"

    # Counters persist across questions; feedback from the previous attempt is gone.
    assert at.session_state["quiz_attempts"] == 1
    assert at.session_state["quiz_correct"] == 1
    assert _quiz_success_values(at) == []
    assert _quiz_warning_values(at) == []
    assert "That selection could not be graded. Load a new question." not in [
        error.value for error in at.error
    ]
    assert all(button.key != "quiz_next" for button in at.button)
    assert all(radio.key != "quiz_choice_1" for radio in at.radio)
    new_radio = at.radio(key="quiz_choice_2")
    assert new_radio.value is None
    assert new_radio.disabled is False
    assert new_radio.options == _option_labels(current)
    _assert_no_reveal_before_submit(at, current)
    rendered = _rendered_text(at)
    assert old_record.explanation not in rendered
    assert "Explanation:" not in rendered


def test_load_question_after_submit_starts_fresh_attempt_and_hides_feedback(
    clean_provider_env,
):
    at = _new_app()
    quiz = _load_quiz(at, "Python fundamentals", "medium")
    old_record = _record_for(quiz)
    wrong_label = _label_for_option_id(quiz, (old_record.correct_index + 1) % 4)
    at.radio(key="quiz_choice_1").set_value(wrong_label).run()
    at.button(key="quiz_submit").click().run()
    assert at.session_state["quiz"]["phase"] == "submitted"
    assert _quiz_warning_values(at) == ["Not quite."]

    at.button(key="quiz_load").click().run()

    assert [str(e.value) for e in at.exception] == []
    current = dict(at.session_state["quiz"])
    assert current["attempt_key"] == "quiz_choice_2"
    assert current["phase"] == "loaded"
    assert current["feedback"] is None
    assert current["view"]["topic"] == "python"
    assert current["view"]["difficulty"] == "medium"
    assert at.session_state["quiz_attempts"] == 1
    assert at.session_state["quiz_correct"] == 0
    assert _quiz_warning_values(at) == []
    assert _quiz_success_values(at) == []
    assert at.radio(key="quiz_choice_2").value is None
    assert at.radio(key="quiz_choice_2").disabled is False
    _assert_no_reveal_before_submit(at, current)
    assert "Correct answer:" not in _rendered_text(at)
