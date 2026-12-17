"""Streamlit interface for the Student Helper Agent.

The app is a thin orchestration layer: tools, schemas, prompts, provider
configuration, streaming adaptation, and quiz logic live in their own modules.
Session state separates the visible chat transcript (``st.session_state``) from
the model's checkpointed context (``InMemorySaver`` keyed by ``thread_id``), so
summarization can compress the model context without erasing what the student
sees.
"""

from __future__ import annotations

import logging
import random
from typing import Any

import streamlit as st

import config.settings as settings_module
from agent import resources as resources_module
from agent.main_agent import create_checkpointer, new_thread_id
from agent.planner_agent import (
    MAX_PLAN_REQUEST_CHARS,
    PlanGenerationError,
    generate_study_plan,
)
from agent.streaming import consume_stream_events, stream_agent_turn
from config.errors import classify_error
from config.settings import (
    PROVIDER_SPECS,
    ConfigurationError,
    Settings,
    supported_providers,
)
from tools.quiz_engine import (
    VALID_DIFFICULTIES,
    create_quiz_view,
    grade_quiz,
    pick_quiz_question,
)
from data.quiz_bank import TOPIC_LABELS

logger = logging.getLogger(__name__)

MAX_CHAT_CHARS = 4000

QUICK_PROMPTS: tuple[str, ...] = (
    "When is my Python class?",
    "Explain what an AI agent is.",
    "I have five topics and 1.5 hours per topic. How much time do I need?",
    "Give me a quiz about RAG.",
    "What did I tell you my name was?",
)

PLANNER_EXAMPLE = "Plan LangChain basics, 1 hour per topic."

_TOPIC_LABEL_TO_KEY = {label: key for key, label in TOPIC_LABELS.items()}
_QUIZ_RNG = random.Random()


# --------------------------------------------------------------------------
# Pure helpers (importable by tests without running Streamlit)
# --------------------------------------------------------------------------
def start_new_conversation(session_state: Any) -> str:
    """Start a fresh chat thread and clear the visible transcript.

    Only chat state is reset. The latest study plan is independent and the
    quiz panel is LLM-independent, so both remain available.
    """

    thread_id = new_thread_id()
    session_state["thread_id"] = thread_id
    session_state["chat_messages"] = []
    return thread_id


def apply_provider_switch(session_state: Any, new_provider: str) -> bool:
    """Switch the active provider, starting a new conversation when it changes.

    Returns ``True`` when a switch occurred. A switch resets the thread ID,
    transcript, and latest study plan while preserving quiz state (the quiz is
    deterministic and does not use a provider). A notice is queued for display.
    """

    if new_provider not in PROVIDER_SPECS:
        raise ValueError("Unsupported provider.")
    previous = session_state.get("provider")
    if new_provider == previous:
        return False
    session_state["provider"] = new_provider
    session_state["provider_selector"] = new_provider
    start_new_conversation(session_state)
    session_state["study_plan"] = None
    session_state["provider_notice"] = (
        f"Switched to {PROVIDER_SPECS[new_provider].label}. "
        "A new conversation was started."
    )
    return True


def validate_chat_message(raw: str | None) -> tuple[str | None, str | None]:
    """Validate chat input; return ``(trimmed_text, error_message)``.

    Whitespace-only input is ignored (returns ``(None, None)``). Messages over
    the 4,000-character limit return a safe validation error and must not be
    sent to the model.
    """

    if raw is None:
        return None, None
    if not isinstance(raw, str):
        return None, "Your message must be text."
    trimmed = raw.strip()
    if not trimmed:
        return None, None
    if len(trimmed) > MAX_CHAT_CHARS:
        return None, f"Your message must be {MAX_CHAT_CHARS:,} characters or fewer."
    return trimmed, None


def public_quiz_view(view: Any, attempt_key: str) -> dict[str, Any]:
    """Serialize only public quiz fields for session state (no answer data)."""

    return {
        "phase": "loaded",
        "attempt_key": attempt_key,
        "view": {
            "question_id": view.question_id,
            "topic": view.topic,
            "topic_label": view.topic_label,
            "difficulty": view.difficulty,
            "question": view.question,
            "options": [
                {"option_id": option.option_id, "text": option.text}
                for option in view.options
            ],
        },
        "feedback": None,
    }


def load_quiz_attempt(
    topic_label: str,
    difficulty: str,
    attempt_seq: int,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Pick a local question and return the public loaded-attempt state."""

    topic_key = _TOPIC_LABEL_TO_KEY.get(topic_label, topic_label)
    generator = rng if rng is not None else _QUIZ_RNG
    record = pick_quiz_question(topic_key, difficulty, generator)
    view = create_quiz_view(record, generator)
    return public_quiz_view(view, f"quiz_choice_{attempt_seq}")


def format_hours(value: float | int) -> str:
    """Format hours to at most two decimals without trailing zero noise."""

    text = f"{float(value):.2f}".rstrip("0").rstrip(".")
    return text or "0"


# --------------------------------------------------------------------------
# Cached resources and callbacks (Streamlit boundary)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _get_checkpointer() -> Any:
    """One process-wide checkpointer so history survives reruns."""

    return create_checkpointer()


@st.cache_resource(show_spinner=False)
def _get_provider_resources(
    provider: str,
    default_provider: str,
    trigger_tokens: int,
    trigger_messages: int,
    keep_messages: int,
) -> Any:
    """Build and cache agents for one provider using app settings."""

    settings = Settings(
        default_provider=default_provider,
        summarization_trigger_tokens=trigger_tokens,
        summarization_trigger_messages=trigger_messages,
        summarization_keep_messages=keep_messages,
    )
    return resources_module.build_provider_resources(
        provider, settings, checkpointer=_get_checkpointer()
    )


def _on_provider_change() -> None:
    selected = st.session_state.get("provider_selector")
    if isinstance(selected, str):
        apply_provider_switch(st.session_state, selected)


def _initialize_session_state(default_provider: str) -> None:
    st.session_state.setdefault("provider", default_provider)
    st.session_state.setdefault("provider_selector", st.session_state["provider"])
    st.session_state.setdefault("thread_id", new_thread_id())
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("study_plan", None)
    st.session_state.setdefault("quiz", None)
    st.session_state.setdefault("quiz_attempts", 0)
    st.session_state.setdefault("quiz_correct", 0)
    st.session_state.setdefault("quiz_load_seq", 0)
    st.session_state.setdefault("is_streaming", False)


def _render_assistant_record(record: dict[str, Any]) -> None:
    """Render one saved transcript record, including incomplete/error notes."""

    with st.chat_message(record.get("role", "assistant")):
        content = record.get("content", "")
        if content:
            st.markdown(content)
        if record.get("incomplete"):
            st.warning("This response is incomplete.")
        error_note = record.get("error_note")
        if error_note:
            st.error(error_note)


def _render_study_plan(plan: Any) -> None:
    """Render a validated StudyPlan in the student's requested topic order."""

    st.subheader("Your study plan")
    st.markdown("**Topics in order**")
    for index, topic in enumerate(plan.topics, start=1):
        st.markdown(f"{index}. {topic}")
    col_hours, col_total = st.columns(2)
    with col_hours:
        st.metric("Hours per topic", format_hours(plan.hours_per_topic))
    with col_total:
        st.metric("Total hours", format_hours(plan.total_hours))
    st.info(f"Tip: {plan.tip}")


# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
def _render_chat_tab(chat_ready: bool, resources: Any) -> None:
    """Render transcript, quick prompts, and the streaming chat loop."""

    st.subheader("Chat with your teaching assistant")
    st.caption(
        "Ask about class schedules, AI terms, study hours, or practice quizzes. "
        "The assistant remembers this conversation only while the app is running."
    )

    for record in st.session_state["chat_messages"]:
        _render_assistant_record(record)

    st.markdown("**Quick prompts** (click to fill the message box; edit or send when ready)")
    for index, prompt in enumerate(QUICK_PROMPTS):
        if st.button(prompt, key=f"chat_prompt_{index}"):
            # Pre-fill only: setting the widget key before chat_input renders
            # populates the input without sending it.
            st.session_state["chat_input"] = prompt

    raw_message = st.chat_input(
        "Ask a study question...",
        key="chat_input",
        max_chars=MAX_CHAT_CHARS,
        disabled=not chat_ready,
    )
    if raw_message is None:
        return

    if st.session_state.get("is_streaming", False):
        st.warning("A response is already in progress. Please wait for it to finish.")
        return

    message, validation_error = validate_chat_message(raw_message)
    if validation_error:
        st.error(validation_error)
        return
    if message is None:
        return
    if not chat_ready or resources is None:
        st.error("Chat is unavailable until the provider configuration is fixed.")
        return

    st.session_state["chat_messages"].append({"role": "user", "content": message})
    thread_id = st.session_state["thread_id"]
    st.session_state["is_streaming"] = True
    partial_text = ""

    with st.chat_message("user"):
        st.markdown(message)

    with st.chat_message("assistant"):
        progress = st.status("Preparing a response...", expanded=False)
        answer_placeholder = st.empty()

        def on_status(status_text: str) -> None:
            progress.update(label=status_text, state="running", expanded=False)

        def on_text(accumulated: str) -> None:
            nonlocal partial_text
            partial_text = accumulated
            answer_placeholder.markdown(accumulated)

        try:
            final_text = consume_stream_events(
                stream_agent_turn(resources.main_agent, message, thread_id),
                on_text=on_text,
                on_status=on_status,
            )
        except Exception as exc:  # noqa: BLE001 - boundary must never crash the page
            logger.warning("chat turn failed: %s", type(exc).__name__)
            safe = classify_error(exc)
            progress.update(label="Response incomplete", state="error", expanded=False)
            if partial_text:
                answer_placeholder.markdown(partial_text)
            st.error(safe.message)
            st.session_state["chat_messages"].append(
                {
                    "role": "assistant",
                    "content": partial_text,
                    "incomplete": True,
                    "error_note": safe.message,
                }
            )
        else:
            progress.update(label="Response complete", state="complete", expanded=False)
            answer_placeholder.markdown(final_text)
            st.session_state["chat_messages"].append(
                {"role": "assistant", "content": final_text}
            )
        finally:
            st.session_state["is_streaming"] = False


def _render_planner_tab(planner_ready: bool, resources: Any, model_name: str | None) -> None:
    """Render the synchronous structured study planner form and last valid plan."""

    st.subheader("Study Planner")
    st.info(f"Example: {PLANNER_EXAMPLE}")
    if model_name:
        st.caption(f"Planning uses the currently selected model: {model_name}")
    else:
        st.caption("Study planning is unavailable until the provider configuration is fixed.")

    plan_error: str | None = None
    with st.form("study_plan_form"):
        request = st.text_area(
            "Describe the study plan you want",
            placeholder=PLANNER_EXAMPLE,
            max_chars=MAX_PLAN_REQUEST_CHARS,
            key="planner_request",
            help=f"Enter 1 to {MAX_PLAN_REQUEST_CHARS:,} characters.",
            disabled=not planner_ready,
        )
        submitted = st.form_submit_button(
            "Create study plan", disabled=not planner_ready
        )

    if submitted:
        if not planner_ready or resources is None:
            plan_error = "Study planning is unavailable until the provider configuration is fixed."
        else:
            trimmed = request.strip() if isinstance(request, str) else ""
            if not trimmed:
                plan_error = "Please enter a study-plan request before submitting."
            elif len(trimmed) > MAX_PLAN_REQUEST_CHARS:
                plan_error = (
                    f"Please shorten your study-plan request to "
                    f"{MAX_PLAN_REQUEST_CHARS:,} characters or fewer."
                )
            else:
                try:
                    with st.spinner("Building your study plan..."):
                        plan = generate_study_plan(resources.planner_agent, trimmed)
                except PlanGenerationError as exc:
                    logger.warning("planner failed: %s", exc.category)
                    plan_error = str(exc) or classify_error(exc).message
                except Exception as exc:  # noqa: BLE001
                    logger.warning("planner failed: %s", type(exc).__name__)
                    plan_error = classify_error(exc).message
                else:
                    st.session_state["study_plan"] = plan

    if plan_error:
        st.error(plan_error)
    current_plan = st.session_state.get("study_plan")
    if current_plan is not None:
        _render_study_plan(current_plan)


def _render_quiz_tab() -> None:
    """Render the deterministic Quiz Practice tab with strict no-leak flow."""

    st.subheader("Quiz Practice")
    st.caption(
        "Practice questions come from a local question bank. Answers are checked "
        "only when you press Submit."
    )

    topic_labels = list(TOPIC_LABELS.values())
    selected_topic_label = st.selectbox(
        "Topic", options=topic_labels, key="quiz_topic_select"
    )
    selected_difficulty = st.selectbox(
        "Difficulty",
        options=list(VALID_DIFFICULTIES),
        index=0,
        key="quiz_difficulty_select",
    )

    def _load_attempt(topic_label: str, difficulty: str) -> None:
        st.session_state["quiz_load_seq"] += 1
        st.session_state["quiz"] = load_quiz_attempt(
            topic_label,
            difficulty,
            st.session_state["quiz_load_seq"],
            _QUIZ_RNG,
        )

    if st.button("Load question", key="quiz_load"):
        _load_attempt(selected_topic_label, selected_difficulty)

    quiz = st.session_state.get("quiz")
    if quiz is None:
        st.info("Choose a topic and difficulty, then press Load question.")
    else:
        view = quiz["view"]
        phase = quiz["phase"]
        st.caption(
            f"{view['topic_label']} · {view['difficulty']} · Local question bank"
        )
        st.markdown(f"**{view['question']}**")
        option_labels = [
            f"{chr(ord('A') + index)}. {option['text']}"
            for index, option in enumerate(view["options"])
        ]
        radio_key = quiz["attempt_key"]
        selected_label = st.radio(
            "Choose one answer",
            options=option_labels,
            index=None,
            key=radio_key,
            disabled=phase != "loaded",
        )

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Attempts", st.session_state.get("quiz_attempts", 0))
        with col_b:
            st.metric("Correct", st.session_state.get("quiz_correct", 0))
        with col_c:
            submitted_btn = st.button(
                "Submit answer", key="quiz_submit", disabled=phase != "loaded"
            )

        if submitted_btn and phase == "loaded":
            if selected_label is None:
                st.warning("Please select an answer before submitting.")
            else:
                try:
                    selected_index = option_labels.index(selected_label)
                    option_id = view["options"][selected_index]["option_id"]
                    feedback = grade_quiz(view["question_id"], option_id)
                except ValueError:
                    st.error("That selection could not be graded. Load a new question.")
                else:
                    quiz["phase"] = "submitted"
                    quiz["feedback"] = {
                        "is_correct": feedback.is_correct,
                        "selected_text": feedback.selected_text,
                        "correct_text": feedback.correct_text,
                        "explanation": feedback.explanation,
                    }
                    st.session_state["quiz"] = quiz
                    st.session_state["quiz_attempts"] = (
                        st.session_state.get("quiz_attempts", 0) + 1
                    )
                    if feedback.is_correct:
                        st.session_state["quiz_correct"] = (
                            st.session_state.get("quiz_correct", 0) + 1
                        )
                    st.rerun()

        # Feedback is stored only after Submit; before that it is None and no
        # answer/explanation exists anywhere in session quiz state.
        current_quiz = st.session_state.get("quiz") or quiz
        feedback = current_quiz.get("feedback")
        if feedback:
            if feedback["is_correct"]:
                st.success("Correct!")
            else:
                st.warning("Not quite.")
            st.markdown(f"**Correct answer:** {feedback['correct_text']}")
            st.markdown(f"**Your answer:** {feedback['selected_text']}")
            st.info(f"Explanation: {feedback['explanation']}")
            if st.button("Next question", key="quiz_next"):
                _load_attempt(selected_topic_label, selected_difficulty)
                st.rerun()


def main() -> None:
    """Entry point executed by the Streamlit runtime via ``app.py``."""

    # Startup-only .env loading: real environment variables win.
    settings_module.load_local_env()

    st.set_page_config(
        page_title="Student Helper Agent",
        page_icon="🎓",
        layout="centered",
    )

    settings: Settings | None = None
    settings_error: ConfigurationError | None = None
    try:
        settings = settings_module.load_settings()
    except ConfigurationError as exc:
        settings_error = exc

    initial_provider = settings.default_provider if settings is not None else "google"
    _initialize_session_state(initial_provider)

    # Resolve the selected provider's configuration lazily so one missing
    # provider never disables quiz practice or the rest of the page.
    selected_provider = st.session_state.get("provider", initial_provider)
    if selected_provider not in PROVIDER_SPECS:
        selected_provider = initial_provider if initial_provider in PROVIDER_SPECS else "google"
        st.session_state["provider"] = selected_provider
        st.session_state["provider_selector"] = selected_provider

    provider_config = None
    provider_error: str | None = None
    resources = None
    if settings_error is None and settings is not None:
        try:
            provider_config = settings_module.get_provider_config(selected_provider)
        except ConfigurationError as exc:
            provider_error = str(exc)
        except Exception as exc:  # noqa: BLE001
            logger.warning("provider configuration failed: %s", type(exc).__name__)
            provider_error = classify_error(exc).message
        else:
            try:
                resources = _get_provider_resources(
                    selected_provider,
                    settings.default_provider,
                    settings.summarization_trigger_tokens,
                    settings.summarization_trigger_messages,
                    settings.summarization_keep_messages,
                )
            except ConfigurationError as exc:
                provider_error = str(exc)
            except Exception as exc:  # noqa: BLE001
                logger.warning("resource build failed: %s", type(exc).__name__)
                provider_error = classify_error(exc).message

    chat_ready = bool(settings_error is None and provider_error is None and resources is not None)
    planner_ready = chat_ready

    # ------------------------------ Sidebar ------------------------------
    with st.sidebar:
        st.header("Student Helper Agent")
        st.caption("A friendly teaching assistant for AI, Python, and LangChain.")
        st.subheader("Model provider")
        st.selectbox(
            "Provider",
            options=list(supported_providers()),
            format_func=lambda provider: PROVIDER_SPECS[provider].label,
            key="provider_selector",
            on_change=_on_provider_change,
            disabled=settings_error is not None,
        )

        if provider_config is not None:
            st.success("Provider configuration: ready")
            st.caption(f"Current model: {provider_config.model}")
            if provider_config.summarizer_model != provider_config.model:
                st.caption(f"Summarizer model: {provider_config.summarizer_model}")
        elif settings_error is not None:
            st.error("Provider configuration is unavailable because app settings are invalid.")
        else:
            st.error(provider_error or "Provider configuration is incomplete.")

        if st.button("New conversation", key="new_conversation"):
            start_new_conversation(st.session_state)

        thread_id = st.session_state["thread_id"]
        st.caption(f"Thread: {thread_id[:8]}...")
        st.code(thread_id, language=None)
        st.caption("Conversation memory lasts only while this app process is running.")

        notice = st.session_state.pop("provider_notice", None)
        if notice:
            st.info(notice)

    # ------------------------------- Main --------------------------------
    st.title("Student Helper Agent")
    st.write(
        "Learn AI, Python, and LangChain with a teaching assistant that uses local "
        "tools, remembers your conversation temporarily, validates study plans, and "
        "runs a deterministic quiz practice panel."
    )

    if settings_error is not None:
        st.error(str(settings_error))
    if provider_error and settings_error is None:
        st.warning(provider_error)

    tab_chat, tab_planner, tab_quiz = st.tabs(["Chat", "Study Planner", "Quiz Practice"])
    with tab_chat:
        _render_chat_tab(chat_ready, resources)
    with tab_planner:
        _render_planner_tab(
            planner_ready,
            resources,
            provider_config.model if provider_config is not None else None,
        )
    with tab_quiz:
        _render_quiz_tab()


if __name__ == "__main__":
    main()
