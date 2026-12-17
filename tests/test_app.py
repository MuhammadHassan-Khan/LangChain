"""AppTest coverage for the Streamlit UI and pure app helpers."""

from __future__ import annotations

import json
import os
import random
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from streamlit.testing.v1 import AppTest

import agent.resources as resources_module
import streamlit_app as app_module
from agent.main_agent import build_main_agent
from agent.planner_agent import MAX_PLAN_REQUEST_CHARS, PlanGenerationError, generate_study_plan
from config.errors import (
    EMPTY_RESPONSE_MESSAGE,
    GENERIC_MESSAGE,
    INVALID_PLAN_MESSAGE,
    RATE_LIMIT_MESSAGE,
)
from config.settings import PROVIDER_SPECS
from conftest import (
    FakePlannerAgent,
    FakeStreamAgent,
    HistoryAwareChatModel,
    ScriptedChatModel,
    msg_chunk,
    updates_chunk,
)
from data.quiz_bank import QUIZ_BANK
from schemas.study_plan import StudyPlan, calculate_total_hours
from tools import TOOLS
from tools.quiz_engine import (
    QuizRequestError,
    create_quiz_view,
    pick_quiz_question,
)

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"
TEST_GOOGLE_KEY = "fake-google-key-for-tests"
TEST_GOOGLE_MODEL = "gemini-test-model"


# ------------------------------------------------------------------ Helpers
def _run_app() -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=30).run()


def _configure_google(
    monkeypatch: pytest.MonkeyPatch,
    *,
    model: str | None = TEST_GOOGLE_MODEL,
    key: str | None = TEST_GOOGLE_KEY,
) -> None:
    monkeypatch.setenv("MODEL_PROVIDER", "google")
    if model is not None:
        monkeypatch.setenv("GEMINI_MODEL", model)
    if key is not None:
        monkeypatch.setenv("GOOGLE_API_KEY", key)


def _configure_openai(
    monkeypatch: pytest.MonkeyPatch,
    *,
    model: str = "openai-test-model",
    key: str = "fake-openai-key-for-tests",
) -> None:
    monkeypatch.setenv("OPENAI_MODEL", model)
    monkeypatch.setenv("OPENAI_API_KEY", key)


def _stub_resources(
    monkeypatch: pytest.MonkeyPatch,
    main_agent=None,
    planner_agent=None,
    *,
    per_provider: dict[str, tuple] | None = None,
) -> list[dict]:
    """Replace only resource construction; AppTest still runs the real app script."""

    if main_agent is None:
        main_agent = FakeStreamAgent([msg_chunk("Hello student.")])
    if planner_agent is None:
        planner_agent = FakePlannerAgent(result={"messages": [], "structured_response": None})
    builder_calls: list[dict] = []

    def fake_build(provider, settings, **kwargs):
        builder_calls.append(
            {
                "provider": provider,
                "settings": settings,
                "checkpointer": kwargs.get("checkpointer"),
            }
        )
        if per_provider and provider in per_provider:
            provider_main, provider_planner = per_provider[provider]
        else:
            provider_main, provider_planner = main_agent, planner_agent
        model_name = os.environ.get(
            PROVIDER_SPECS[provider].model_env, f"{provider}-test-model"
        )
        return SimpleNamespace(
            provider=provider,
            provider_label=PROVIDER_SPECS[provider].label,
            model=model_name,
            summarizer_model=model_name,
            main_agent=provider_main,
            planner_agent=provider_planner,
            checkpointer=kwargs.get("checkpointer"),
        )

    monkeypatch.setattr(resources_module, "build_provider_resources", fake_build)
    return builder_calls


def _plan(
    topics: tuple[str, ...] = ("LangChain basics", "Tools", "Memory"),
    hours: float = 1.5,
    tip: str = "Review each topic with a short quiz.",
) -> StudyPlan:
    return StudyPlan(
        topics=list(topics),
        hours_per_topic=hours,
        total_hours=calculate_total_hours(len(topics), hours),
        tip=tip,
    )


def _submit_chat(at: AppTest, message: str) -> None:
    at.chat_input[0].set_value(message).run()


def _submit_plan(at: AppTest, request: str) -> None:
    # Leave the text_area value pending, then submit through the form button,
    # matching what a student does in the browser.
    at.text_area(key="planner_request").set_value(request)
    at.button(key="FormSubmitter:study_plan_form-Create study plan").click().run()


def _rendered_all(at: AppTest) -> str:
    parts: list[str] = []
    for container in (at, at.sidebar):
        for name in (
            "markdown",
            "caption",
            "info",
            "success",
            "warning",
            "error",
            "title",
            "header",
            "subheader",
            "code",
            "metric",
            "text",
        ):
            try:
                elements = getattr(container, name)
            except Exception:
                continue
            for element in elements:
                for attr in ("value", "label"):
                    value = getattr(element, attr, None)
                    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
                        parts.append(str(value))
    for message in at.chat_message:
        for markdown in message.markdown:
            parts.append(markdown.value)
        for nested_name in ("warning", "error", "info", "success", "caption", "text"):
            try:
                nested_elements = getattr(message, nested_name)
            except Exception:
                continue
            for element in nested_elements:
                value = getattr(element, "value", None)
                if isinstance(value, str):
                    parts.append(value)
        try:
            nested_statuses = message.status
        except Exception:
            nested_statuses = []
        for element in nested_statuses:
            parts.append(str(getattr(element, "label", "")))
            parts.append(str(getattr(element, "state", "")))
    for radio in at.radio:
        parts.append(radio.label)
        parts.extend(str(option) for option in radio.options)
    for element in at.selectbox:
        parts.extend(str(option) for option in element.options)
    for status in at.status:
        parts.append(str(getattr(status, "label", "")))
        parts.append(str(getattr(status, "state", "")))
    for exception in at.exception:
        parts.append(str(exception.value))
    return "\n".join(parts)


# --------------------------------------------------------------- Layout/prompts
def test_layout_title_tabs_sidebar_and_quick_prompt_prefill(
    clean_provider_env, monkeypatch
):
    _configure_google(monkeypatch)
    main_agent = FakeStreamAgent([msg_chunk("Hello student.")])
    planner = FakePlannerAgent(result={"messages": [], "structured_response": None})
    builder_calls = _stub_resources(monkeypatch, main_agent, planner)

    at = _run_app()
    assert [str(e.value) for e in at.exception] == []

    assert [title.value for title in at.title] == ["Student Helper Agent"]
    assert [tab.label for tab in at.tabs] == ["Chat", "Study Planner", "Quiz Practice"]
    assert [header.value for header in at.sidebar.header] == ["Student Helper Agent"]
    assert "Model provider" in [s.value for s in at.subheader]
    assert "Chat with your teaching assistant" in [s.value for s in at.subheader]
    assert "Study Planner" in [s.value for s in at.subheader]
    assert "Quiz Practice" in [s.value for s in at.subheader]
    assert "Learn AI, Python, and LangChain with a teaching assistant" in at.markdown[0].value

    sidebar_select = at.sidebar.selectbox(key="provider_selector")
    assert sidebar_select.value == "google"
    assert sidebar_select.options == ["Google Gemini", "OpenAI", "Anthropic"]
    assert sidebar_select.disabled is False
    sidebar_success = [s.value for s in at.sidebar.success]
    assert sidebar_success == ["Provider configuration: ready"]
    sidebar_captions = [c.value for c in at.sidebar.caption]
    assert "A friendly teaching assistant for AI, Python, and LangChain." in sidebar_captions
    assert f"Current model: {TEST_GOOGLE_MODEL}" in sidebar_captions
    thread_id = at.session_state["thread_id"]
    assert f"Thread: {thread_id[:8]}..." in sidebar_captions
    assert "Conversation memory lasts only while this app process is running." in sidebar_captions
    assert [c.value for c in at.sidebar.code] == [thread_id]
    assert uuid.UUID(thread_id).version == 4

    # No secret/credential inputs anywhere; model comes from env for display only.
    assert len(at.text_input) == 0 and len(at.sidebar.text_input) == 0
    assert TEST_GOOGLE_KEY not in _rendered_all(at)

    # All example prompts render as prefill-only buttons in the documented order.
    expected_prompts = [
        "When is my Python class?",
        "Explain what an AI agent is.",
        "I have five topics and 1.5 hours per topic. How much time do I need?",
        "Give me a quiz about RAG.",
        "What did I tell you my name was?",
    ]
    prompt_buttons = [
        b for b in at.button if isinstance(b.key, str) and b.key.startswith("chat_prompt_")
    ]
    assert [b.label for b in prompt_buttons] == expected_prompts
    assert [b.key for b in prompt_buttons] == [f"chat_prompt_{i}" for i in range(5)]
    assert all(b.disabled is False for b in prompt_buttons)
    assert at.chat_input[0].disabled is False
    assert [t.key for t in at.text_area] == ["planner_request"]
    assert at.text_area(key="planner_request").disabled is False
    assert (
        at.button(key="FormSubmitter:study_plan_form-Create study plan").disabled
        is False
    )
    assert "Example: Plan LangChain basics, 1 hour per topic." in [
        i.value for i in at.info
    ]

    # Planner example and model indicator are visible before any submission.
    all_captions = [c.value for c in at.caption] + [c.value for c in at.sidebar.caption]
    assert f"Planning uses the currently selected model: {TEST_GOOGLE_MODEL}" in all_captions
    quiz_topics = at.selectbox(key="quiz_topic_select").options
    assert quiz_topics == [
        "Python fundamentals",
        "LangChain fundamentals",
        "AI agents",
        "LLMs",
        "Tools and tool calling",
        "Memory",
        "RAG",
        "Prompt engineering",
    ]
    assert at.selectbox(key="quiz_difficulty_select").options == ["easy", "medium", "hard"]
    assert at.selectbox(key="quiz_difficulty_select").value == "easy"
    assert at.button(key="quiz_load").label == "Load question"

    # Clicking each quick prompt only pre-fills the input; never invokes the model.
    for index, prompt in enumerate(expected_prompts):
        at.button(key=f"chat_prompt_{index}").click().run()
        assert [str(e.value) for e in at.exception] == []
        assert at.chat_input[0].value == prompt
        assert main_agent.calls == []
        assert planner.calls == []
        assert at.session_state["chat_messages"] == []
        assert at.session_state["thread_id"] == thread_id

    # Resource construction happened once with the env-backed model and defaults.
    assert len(builder_calls) == 1
    call = builder_calls[0]
    assert call["provider"] == "google"
    assert call["settings"].default_provider == "google"
    assert call["settings"].summarization_trigger_tokens == 4000
    assert call["settings"].summarization_trigger_messages == 40
    assert call["settings"].summarization_keep_messages == 12
    assert isinstance(call["checkpointer"], InMemorySaver)


def test_cached_resources_and_env_thresholds_are_forwarded_once(
    clean_provider_env, monkeypatch
):
    _configure_google(monkeypatch)
    monkeypatch.setenv("SUMMARIZATION_TRIGGER_TOKENS", "1234")
    monkeypatch.setenv("SUMMARIZATION_TRIGGER_MESSAGES", "8")
    monkeypatch.setenv("SUMMARIZATION_KEEP_MESSAGES", "3")
    builder_calls = _stub_resources(monkeypatch)

    at = _run_app()
    first_thread = at.session_state["thread_id"]
    at.run()
    at.run()

    assert [str(e.value) for e in at.exception] == []
    assert len(builder_calls) == 1
    settings = builder_calls[0]["settings"]
    assert settings.summarization_trigger_tokens == 1234
    assert settings.summarization_trigger_messages == 8
    assert settings.summarization_keep_messages == 3
    assert at.session_state["thread_id"] == first_thread
    assert f"Current model: {TEST_GOOGLE_MODEL}" in [c.value for c in at.sidebar.caption]


def test_settings_passed_to_cached_resources_use_default_provider_env(
    clean_provider_env, monkeypatch
):
    monkeypatch.setenv("MODEL_PROVIDER", "openai")
    _configure_openai(monkeypatch)
    builder_calls = _stub_resources(monkeypatch)

    at = _run_app()
    assert [str(e.value) for e in at.exception] == []
    assert at.session_state["provider"] == "openai"
    assert builder_calls[0]["provider"] == "openai"
    assert builder_calls[0]["settings"].default_provider == "openai"
    assert "Current model: openai-test-model" in [c.value for c in at.sidebar.caption]


# ------------------------------------------------------- Missing/invalid config
def test_missing_provider_key_shows_safe_banner_disables_llm_but_quiz_works(
    clean_provider_env, monkeypatch
):
    _configure_google(monkeypatch, key=None)
    builder_calls = _stub_resources(monkeypatch)

    at = _run_app()
    assert [str(e.value) for e in at.exception] == []

    banner = (
        "Configuration for Google Gemini is incomplete: GOOGLE_API_KEY is missing "
        "or still a placeholder. Update your .env file and restart the app."
    )
    assert [w.value for w in at.warning] == [banner]
    assert [e.value for e in at.sidebar.error] == [banner]
    assert "GOOGLE_API_KEY" in banner
    assert "GEMINI_MODEL" not in banner
    for other_provider_var in ("OPENAI_API_KEY", "OPENAI_MODEL", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL"):
        assert other_provider_var not in banner
    assert [s.value for s in at.success] == []
    assert builder_calls == []

    # LLM-backed surfaces are disabled; the provider selector stays usable.
    assert at.chat_input[0].disabled is True
    assert at.text_area(key="planner_request").disabled is True
    assert at.button(key="FormSubmitter:study_plan_form-Create study plan").disabled is True
    assert at.sidebar.selectbox(key="provider_selector").disabled is False

    # Quiz Practice still works end to end without any key.
    at.selectbox(key="quiz_topic_select").set_value("Memory").run()
    at.selectbox(key="quiz_difficulty_select").set_value("hard").run()
    at.button(key="quiz_load").click().run()
    quiz = dict(at.session_state["quiz"])
    record = next(r for r in QUIZ_BANK if r.id == quiz["view"]["question_id"])
    assert quiz["phase"] == "loaded"
    assert record.topic == "memory" and record.difficulty == "hard"
    correct_label = next(
        f"{chr(ord('A') + i)}. {option['text']}"
        for i, option in enumerate(quiz["view"]["options"])
        if option["option_id"] == record.correct_index
    )
    at.radio(key="quiz_choice_1").set_value(correct_label).run()
    at.button(key="quiz_submit").click().run()

    assert [str(e.value) for e in at.exception] == []
    assert at.session_state["quiz"]["phase"] == "submitted"
    assert at.session_state["quiz_attempts"] == 1
    assert at.session_state["quiz_correct"] == 1
    assert "Correct!" in [s.value for s in at.success]
    assert builder_calls == []


def test_missing_model_and_key_banner_names_both_variables(clean_provider_env, monkeypatch):
    _stub_resources(monkeypatch)
    at = _run_app()
    assert [str(e.value) for e in at.exception] == []
    banner = [w.value for w in at.warning][0]
    assert "GEMINI_MODEL" in banner
    assert "GOOGLE_API_KEY" in banner
    assert "Configuration for Google Gemini is incomplete" in banner
    assert at.chat_input[0].disabled is True
    assert at.text_area(key="planner_request").disabled is True


@pytest.mark.parametrize(
    "env, expected_fragments, secret, error_text",
    [
        (
            {"MODEL_PROVIDER": "unknown-provider"},
            ["Invalid MODEL_PROVIDER", "google, openai, anthropic"],
            None,
            "Invalid MODEL_PROVIDER value. Supported providers: google, openai, anthropic.",
        ),
        (
            {
                "MODEL_PROVIDER": "google",
                "GEMINI_MODEL": TEST_GOOGLE_MODEL,
                "GOOGLE_API_KEY": "fake-secret-settings-key-123",
                "SUMMARIZATION_TRIGGER_MESSAGES": "5",
                "SUMMARIZATION_KEEP_MESSAGES": "5",
            },
            ["SUMMARIZATION_KEEP_MESSAGES", "SUMMARIZATION_TRIGGER_MESSAGES"],
            "fake-secret-settings-key-123",
            "SUMMARIZATION_KEEP_MESSAGES must be smaller than SUMMARIZATION_TRIGGER_MESSAGES.",
        ),
    ],
)
def test_invalid_settings_render_safe_error_and_keep_quiz_usable(
    clean_provider_env, monkeypatch, env, expected_fragments, secret, error_text
):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    builder_calls = _stub_resources(monkeypatch)

    at = _run_app()
    assert [str(e.value) for e in at.exception] == []
    assert builder_calls == []

    assert error_text in [e.value for e in at.error]
    for fragment in expected_fragments:
        assert fragment in error_text
    assert [e.value for e in at.sidebar.error] == [
        "Provider configuration is unavailable because app settings are invalid."
    ]
    if secret is not None:
        assert secret not in _rendered_all(at)
    assert at.sidebar.selectbox(key="provider_selector").disabled is True
    assert at.chat_input[0].disabled is True
    assert at.text_area(key="planner_request").disabled is True
    assert at.button(key="FormSubmitter:study_plan_form-Create study plan").disabled is True

    # Quiz remains available despite invalid LLM settings.
    at.selectbox(key="quiz_topic_select").set_value("RAG").run()
    at.button(key="quiz_load").click().run()
    assert [str(e.value) for e in at.exception] == []
    assert at.session_state["quiz"]["phase"] == "loaded"
    assert at.session_state["quiz"]["view"]["topic"] == "rag"


# ------------------------------------------------------------- Chat streaming
def test_chat_streams_tool_call_to_final_answer_once_without_tool_payload_leak(
    clean_provider_env, monkeypatch
):
    _configure_google(monkeypatch)
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                id="ai-tool",
                tool_calls=[
                    {
                        "name": "course_schedule",
                        "args": {"course_name": "Python"},
                        "id": "call_sched",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="Your Python class meets Monday and Wednesday, 7:00 PM–9:00 PM.",
                id="ai-final",
            ),
        ]
    )
    checkpointer = InMemorySaver()
    main_agent = build_main_agent(model, TOOLS, checkpointer, [])
    planner = FakePlannerAgent(result={"structured_response": None})
    _stub_resources(monkeypatch, main_agent, planner)

    at = _run_app()
    thread_id = at.session_state["thread_id"]
    _submit_chat(at, "When is my Python class?")

    assert [str(e.value) for e in at.exception] == []
    final_text = "Your Python class meets Monday and Wednesday, 7:00 PM–9:00 PM."
    assert at.session_state["chat_messages"] == [
        {"role": "user", "content": "When is my Python class?"},
        {"role": "assistant", "content": final_text},
    ]
    assert [(c.name, [m.value for m in c.markdown]) for c in at.chat_message] == [
        ("user", ["When is my Python class?"]),
        ("assistant", [final_text]),
    ]
    assert [m.value for m in at.markdown].count(final_text) == 1
    assert at.session_state["is_streaming"] is False
    assert at.session_state["thread_id"] == thread_id

    rendered = _rendered_all(at)
    raw_tool_result = "Python meets Monday and Wednesday, 7:00 PM–9:00 PM."
    assert raw_tool_result not in rendered
    for leaked in (
        "course_schedule",
        "call_sched",
        "Checking your class schedule...",
        "ToolMessage",
        TEST_GOOGLE_KEY,
    ):
        assert leaked not in rendered
    assert "Checking your class schedule..." not in json.dumps(
        at.session_state["chat_messages"]
    )

    # Real agent internals: tools bound, tool executed, result fed back, state saved.
    assert model.bound_tool_names == [
        "course_schedule",
        "define_term",
        "study_hours",
        "quiz_question",
    ]
    assert len(model.seen_messages) == 2
    tool_messages = [
        m for m in model.seen_messages[1] if type(m).__name__ == "ToolMessage"
    ]
    assert len(tool_messages) == 1
    assert raw_tool_result in str(tool_messages[0].content)
    state = checkpointer.get({"configurable": {"thread_id": thread_id}})
    assert state is not None
    stashed = state["channel_values"]["messages"]
    assert [type(m).__name__ for m in stashed] == [
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "AIMessage",
    ]
    assert stashed[-1].content == final_text
    assert planner.calls == []
    assert [(s.label, s.state) for s in at.status] == [("Response complete", "complete")]


def test_chat_memory_continues_across_reruns_and_new_conversation_clears_it(
    clean_provider_env, monkeypatch
):
    _configure_google(monkeypatch)
    model = HistoryAwareChatModel()
    checkpointer = InMemorySaver()
    main_agent = build_main_agent(model, TOOLS, checkpointer, [])
    plan = _plan()
    planner = FakePlannerAgent(result={"messages": [], "structured_response": plan})
    _stub_resources(monkeypatch, main_agent, planner)

    at = _run_app()
    first_thread = at.session_state["thread_id"]

    _submit_chat(at, "Hi, my name is Hassan.")
    assert [str(e.value) for e in at.exception] == []
    assert at.session_state["chat_messages"] == [
        {"role": "user", "content": "Hi, my name is Hassan."},
        {"role": "assistant", "content": "Nice to meet you, Hassan."},
    ]
    _submit_chat(at, "What is my name?")
    assert [str(e.value) for e in at.exception] == []
    assert at.session_state["thread_id"] == first_thread
    assert at.session_state["chat_messages"] == [
        {"role": "user", "content": "Hi, my name is Hassan."},
        {"role": "assistant", "content": "Nice to meet you, Hassan."},
        {"role": "user", "content": "What is my name?"},
        {"role": "assistant", "content": "Your name is Hassan."},
    ]
    second_call_text = [str(m.content) for m in model.seen_messages[-1]]
    assert "Hi, my name is Hassan." in second_call_text
    assert "Nice to meet you, Hassan." in second_call_text
    state = checkpointer.get({"configurable": {"thread_id": first_thread}})
    assert len(state["channel_values"]["messages"]) == 4

    # Independent planner and quiz state exists before starting over.
    _submit_plan(at, "Plan LangChain basics, Tools, and Memory, 1.5 hours each.")
    assert at.session_state["study_plan"] == plan
    at.selectbox(key="quiz_topic_select").set_value("RAG").run()
    at.button(key="quiz_load").click().run()
    quiz_before = json.dumps(at.session_state["quiz"], sort_keys=True)

    at.button(key="new_conversation").click().run()

    assert [str(e.value) for e in at.exception] == []
    new_thread = at.session_state["thread_id"]
    assert new_thread != first_thread
    assert uuid.UUID(new_thread).version == 4
    assert at.session_state["chat_messages"] == []
    assert list(at.chat_message) == []
    assert at.session_state["study_plan"] == plan
    assert json.dumps(at.session_state["quiz"], sort_keys=True) == quiz_before
    assert new_thread in [c.value for c in at.sidebar.code]
    assert f"Thread: {new_thread[:8]}..." in [c.value for c in at.sidebar.caption]

    # The new conversation carries no prior name fact to the model.
    _submit_chat(at, "What is my name?")
    assert [str(e.value) for e in at.exception] == []
    assert at.session_state["thread_id"] == new_thread
    last = at.session_state["chat_messages"][-1]
    assert last["role"] == "assistant"
    assert last["content"].startswith("I don't know your name yet.")
    fresh_call_text = [str(m.content) for m in model.seen_messages[-1]]
    assert not any("Hassan" in text for text in fresh_call_text)


def test_midstream_error_saves_safe_incomplete_record_and_next_turn_recovers(
    clean_provider_env, monkeypatch
):
    _configure_google(monkeypatch)
    secret = "sk-fake-secret-value-12345"
    main_agent = FakeStreamAgent(
        [msg_chunk("Partial answer ")],
        error=RuntimeError(f"provider failure with key {secret}"),
        error_after=0,
    )
    planner = FakePlannerAgent()
    _stub_resources(monkeypatch, main_agent, planner)

    at = _run_app()
    thread_id = at.session_state["thread_id"]
    _submit_chat(at, "Question")

    assert [str(e.value) for e in at.exception] == []
    messages = at.session_state["chat_messages"]
    assert messages[0] == {"role": "user", "content": "Question"}
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"] == "Partial answer "
    assert messages[1]["incomplete"] is True
    assert messages[1]["error_note"] == GENERIC_MESSAGE
    assert at.session_state["is_streaming"] is False
    assert at.session_state["thread_id"] == thread_id

    rendered = _rendered_all(at)
    assert GENERIC_MESSAGE in rendered
    # Markdown rendering trims the trailing space from the streamed partial.
    assert "Partial answer" in rendered
    for leaked in (secret, "provider failure", "RuntimeError", "Traceback"):
        assert leaked not in rendered
    assert [(s.label, s.state) for s in at.status] == [
        ("Response incomplete", "error")
    ]

    # A plain rerun re-renders the incomplete record with an explicit label,
    # without repeating the model call.
    at.run()
    assert len(main_agent.calls) == 1
    assert at.session_state["chat_messages"] == messages
    rendered_after_rerun = _rendered_all(at)
    assert "This response is incomplete." in rendered_after_rerun
    assert GENERIC_MESSAGE in rendered_after_rerun
    assert secret not in rendered_after_rerun

    # The page remains usable and the same thread recovers on the next turn.
    main_agent.chunks = [msg_chunk("Recovered answer.")]
    main_agent.error = None
    _submit_chat(at, "Follow-up")
    assert [str(e.value) for e in at.exception] == []
    assert at.session_state["is_streaming"] is False
    assert at.session_state["thread_id"] == thread_id
    messages = at.session_state["chat_messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert messages[-1] == {"role": "assistant", "content": "Recovered answer."}
    assert messages[1]["incomplete"] is True
    assert len(main_agent.calls) == 2
    assert "Recovered answer." in _rendered_all(at)
    assert secret not in _rendered_all(at)
    assert [(s.label, s.state) for s in at.status] == [("Response complete", "complete")]


@pytest.mark.parametrize(
    "chunks",
    [
        [],
        [updates_chunk({"model": {"messages": [AIMessage(content="", id="empty-ai")]}})],
    ],
)
def test_empty_assistant_turn_shows_safe_error_and_can_retry(
    clean_provider_env, monkeypatch, chunks
):
    _configure_google(monkeypatch)
    main_agent = FakeStreamAgent(list(chunks))
    _stub_resources(monkeypatch, main_agent, FakePlannerAgent())

    at = _run_app()
    _submit_chat(at, "Empty question")
    assert [str(e.value) for e in at.exception] == []

    messages = at.session_state["chat_messages"]
    assert messages[0] == {"role": "user", "content": "Empty question"}
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"] == ""
    assert messages[1]["incomplete"] is True
    assert messages[1]["error_note"] == EMPTY_RESPONSE_MESSAGE
    rendered = _rendered_all(at)
    assert EMPTY_RESPONSE_MESSAGE in rendered
    assert "Response incomplete" in rendered
    assert at.session_state["is_streaming"] is False
    assert [(s.label, s.state) for s in at.status] == [
        ("Response incomplete", "error")
    ]

    # The incomplete record is labelled on reruns too, with no empty success bubble.
    at.run()
    assert "This response is incomplete." in _rendered_all(at)
    assert at.session_state["chat_messages"] == messages
    assert len(main_agent.calls) == 1

    main_agent.chunks = [msg_chunk("Here is the answer now.")]
    main_agent.error = None
    _submit_chat(at, "Try again")
    assert [str(e.value) for e in at.exception] == []
    assert at.session_state["chat_messages"][-1] == {
        "role": "assistant",
        "content": "Here is the answer now.",
    }


def test_is_streaming_guard_blocks_concurrent_submission(
    clean_provider_env, monkeypatch
):
    _configure_google(monkeypatch)
    main_agent = FakeStreamAgent([msg_chunk("Hello student.")])
    _stub_resources(monkeypatch, main_agent, FakePlannerAgent())

    at = _run_app()
    at.session_state["is_streaming"] = True
    at.chat_input[0].set_value("While streaming").run()

    assert [str(e.value) for e in at.exception] == []
    assert "A response is already in progress. Please wait for it to finish." in [
        w.value for w in at.warning
    ]
    assert main_agent.calls == []
    assert at.session_state["chat_messages"] == []
    assert at.session_state["is_streaming"] is True

    at.session_state["is_streaming"] = False
    at.chat_input[0].set_value("After streaming").run()
    assert [str(e.value) for e in at.exception] == []
    assert len(main_agent.calls) == 1
    assert at.session_state["is_streaming"] is False
    assert at.session_state["chat_messages"] == [
        {"role": "user", "content": "After streaming"},
        {"role": "assistant", "content": "Hello student."},
    ]


# ----------------------------------------------------------- Provider switch
def test_provider_switch_starts_new_conversation_reuses_cache_and_preserves_quiz(
    clean_provider_env, monkeypatch
):
    _configure_google(monkeypatch)
    _configure_openai(monkeypatch)
    google_main = FakeStreamAgent([msg_chunk("Google reply.")])
    openai_main = FakeStreamAgent([msg_chunk("OpenAI reply.")])
    plan = _plan()
    google_planner = FakePlannerAgent(
        result={"messages": [], "structured_response": plan}
    )
    openai_planner = FakePlannerAgent(result={"messages": [], "structured_response": None})
    builder_calls = _stub_resources(
        monkeypatch,
        per_provider={
            "google": (google_main, google_planner),
            "openai": (openai_main, openai_planner),
        },
    )

    at = _run_app()
    first_thread = at.session_state["thread_id"]
    assert [c["provider"] for c in builder_calls] == ["google"]

    _submit_chat(at, "First question")
    assert at.session_state["chat_messages"][-1] == {
        "role": "assistant",
        "content": "Google reply.",
    }
    _submit_plan(at, "Plan LangChain basics, Tools, and Memory, 1.5 hours each.")
    assert at.session_state["study_plan"] == plan
    at.selectbox(key="quiz_topic_select").set_value("RAG").run()
    at.button(key="quiz_load").click().run()
    quiz_before = json.dumps(at.session_state["quiz"], sort_keys=True)
    assert quiz_before is not None

    at.sidebar.selectbox(key="provider_selector").set_value("OpenAI").run()

    assert [str(e.value) for e in at.exception] == []
    assert at.session_state["provider"] == "openai"
    assert at.session_state["provider_selector"] == "openai"
    second_thread = at.session_state["thread_id"]
    assert second_thread != first_thread
    assert uuid.UUID(second_thread).version == 4
    assert at.session_state["chat_messages"] == []
    assert at.session_state["study_plan"] is None
    assert json.dumps(at.session_state["quiz"], sort_keys=True) == quiz_before
    assert at.session_state["quiz_attempts"] == 0
    assert [
        "Switched to OpenAI. A new conversation was started."
    ] == [
        i.value
        for i in at.info
        if i.value == "Switched to OpenAI. A new conversation was started."
    ]
    assert [c["provider"] for c in builder_calls] == ["google", "openai"]
    assert builder_calls[0]["checkpointer"] is builder_calls[1]["checkpointer"]
    assert isinstance(builder_calls[1]["checkpointer"], InMemorySaver)
    assert f"Current model: openai-test-model" in [c.value for c in at.sidebar.caption]
    assert "Current model: openai-test-model" in [c.value for c in at.sidebar.caption]
    assert "Provider configuration: ready" in [s.value for s in at.success]

    # The notice is one-line and not repeated on ordinary reruns; resources stay cached.
    at.run()
    assert "Switched to OpenAI. A new conversation was started." not in [
        i.value for i in at.info
    ]
    assert [c["provider"] for c in builder_calls] == ["google", "openai"]
    assert at.session_state["thread_id"] == second_thread

    # Chat now uses the OpenAI resources and the fresh thread.
    _submit_chat(at, "Second question")
    assert [str(e.value) for e in at.exception] == []
    assert at.session_state["chat_messages"] == [
        {"role": "user", "content": "Second question"},
        {"role": "assistant", "content": "OpenAI reply."},
    ]
    assert len(openai_main.calls) == 1
    assert openai_main.calls[0]["config"] == {
        "configurable": {"thread_id": second_thread}
    }
    assert len(google_main.calls) == 1
    assert json.dumps(at.session_state["quiz"], sort_keys=True) == quiz_before

    # Switching back reuses the cached Google resources, starts another new
    # conversation, and still preserves the quiz attempt.
    at.sidebar.selectbox(key="provider_selector").set_value("Google Gemini").run()
    assert [str(e.value) for e in at.exception] == []
    assert at.session_state["provider"] == "google"
    third_thread = at.session_state["thread_id"]
    assert third_thread not in {first_thread, second_thread}
    assert at.session_state["chat_messages"] == []
    assert [c["provider"] for c in builder_calls] == ["google", "openai"]
    assert "Switched to Google Gemini. A new conversation was started." in [
        i.value for i in at.info
    ]
    _submit_chat(at, "Third question")
    assert [str(e.value) for e in at.exception] == []
    assert at.session_state["chat_messages"][-1] == {
        "role": "assistant",
        "content": "Google reply.",
    }
    assert len(google_main.calls) == 2
    assert google_main.calls[-1]["config"] == {
        "configurable": {"thread_id": third_thread}
    }
    assert json.dumps(at.session_state["quiz"], sort_keys=True) == quiz_before


def test_switching_to_unconfigured_provider_shows_banner_and_keeps_quiz_usable(
    clean_provider_env, monkeypatch
):
    _configure_google(monkeypatch)
    _configure_openai(monkeypatch)
    google_main = FakeStreamAgent([msg_chunk("Google reply.")])
    builder_calls = _stub_resources(
        monkeypatch, per_provider={"google": (google_main, FakePlannerAgent())}
    )

    at = _run_app()
    first_thread = at.session_state["thread_id"]
    _submit_chat(at, "Hello")
    at.selectbox(key="quiz_topic_select").set_value("RAG").run()
    at.button(key="quiz_load").click().run()
    quiz_before = json.dumps(at.session_state["quiz"], sort_keys=True)

    at.sidebar.selectbox(key="provider_selector").set_value("Anthropic").run()

    assert [str(e.value) for e in at.exception] == []
    assert at.session_state["provider"] == "anthropic"
    assert at.session_state["provider_selector"] == "anthropic"
    assert at.session_state["thread_id"] != first_thread
    assert at.session_state["chat_messages"] == []
    assert at.session_state["study_plan"] is None
    assert [c["provider"] for c in builder_calls] == ["google"]

    banner = (
        "Configuration for Anthropic is incomplete: ANTHROPIC_MODEL is missing or "
        "still a placeholder; ANTHROPIC_API_KEY is missing or still a placeholder. "
        "Update your .env file and restart the app."
    )
    assert [w.value for w in at.warning] == [banner]
    assert "ANTHROPIC_MODEL" in banner and "ANTHROPIC_API_KEY" in banner
    assert "Google Gemini" not in banner
    assert at.chat_input[0].disabled is True
    assert at.text_area(key="planner_request").disabled is True
    assert (
        at.button(key="FormSubmitter:study_plan_form-Create study plan").disabled
        is True
    )
    assert [s.value for s in at.success] == []
    assert json.dumps(at.session_state["quiz"], sort_keys=True) == quiz_before
    assert "Current model:" not in _rendered_all(at)

    # Quiz remains fully usable while the selected provider is unconfigured.
    at.selectbox(key="quiz_topic_select").set_value("Memory").run()
    at.selectbox(key="quiz_difficulty_select").set_value("hard").run()
    at.button(key="quiz_load").click().run()
    quiz = dict(at.session_state["quiz"])
    assert quiz["phase"] == "loaded"
    assert quiz["view"]["topic"] == "memory"
    assert quiz["view"]["difficulty"] == "hard"
    record = next(r for r in QUIZ_BANK if r.id == quiz["view"]["question_id"])
    correct_label = next(
        f"{chr(ord('A') + i)}. {option['text']}"
        for i, option in enumerate(quiz["view"]["options"])
        if option["option_id"] == record.correct_index
    )
    radio_key = quiz["attempt_key"]
    at.radio(key=radio_key).set_value(correct_label).run()
    at.button(key="quiz_submit").click().run()
    assert [str(e.value) for e in at.exception] == []
    assert at.session_state["quiz"]["phase"] == "submitted"
    assert at.session_state["quiz_attempts"] == 1
    assert at.session_state["quiz_correct"] == 1

    # Switching back to a configured provider restores chat using the cache.
    at.sidebar.selectbox(key="provider_selector").set_value("Google Gemini").run()
    assert [str(e.value) for e in at.exception] == []
    assert [c["provider"] for c in builder_calls] == ["google"]
    assert at.session_state["provider"] == "google"
    assert at.chat_input[0].disabled is False
    assert "Provider configuration: ready" in [s.value for s in at.success]
    _submit_chat(at, "Back to Google")
    assert [str(e.value) for e in at.exception] == []
    assert at.session_state["chat_messages"][-1]["content"] == "Google reply."
    assert at.session_state["quiz_attempts"] == 1


# ----------------------------------------------------------------- Planner
def test_planner_success_renders_ordered_topics_hours_total_and_tip(
    clean_provider_env, monkeypatch
):
    _configure_google(monkeypatch)
    plan = _plan(
        topics=("LangChain basics", "Tools", "Memory"),
        hours=1.5,
        tip="Build a small demo after each topic.",
    )
    planner = FakePlannerAgent(result={"messages": [], "structured_response": plan})
    _stub_resources(monkeypatch, FakeStreamAgent(), planner)

    at = _run_app()
    request = "  Plan LangChain basics, Tools, and Memory; 1.5 hours per topic.  "
    _submit_plan(at, request)

    assert [str(e.value) for e in at.exception] == []
    assert planner.calls == [
        {"messages": [{"role": "user", "content": request.strip()}]}
    ]
    assert at.session_state["study_plan"] == plan
    assert "Your study plan" in [s.value for s in at.subheader]
    markdown = [m.value for m in at.markdown]
    assert "**Topics in order**" in markdown
    positions = [
        markdown.index(f"{index}. {topic}")
        for index, topic in enumerate(plan.topics, start=1)
    ]
    assert positions == sorted(positions)
    assert [(m.label, m.value) for m in at.metric] == [
        ("Hours per topic", "1.5"),
        ("Total hours", "4.5"),
    ]
    assert f"Tip: {plan.tip}" in [i.value for i in at.info]
    all_captions = [c.value for c in at.caption] + [c.value for c in at.sidebar.caption]
    assert f"Planning uses the currently selected model: {TEST_GOOGLE_MODEL}" in all_captions
    assert "Example: Plan LangChain basics, 1 hour per topic." in [
        i.value for i in at.info
    ]
    assert at.error == [] and at.warning == []

    # A plain rerun keeps the last valid plan without another model call.
    at.run()
    assert len(planner.calls) == 1
    assert at.session_state["study_plan"] == plan
    assert [m.value for m in at.metric] == ["1.5", "4.5"]

    # A successful resubmission replaces the plan and formats whole hours cleanly.
    plan2 = _plan(
        topics=("Python", "LangChain"),
        hours=2.0,
        tip="Practice each concept with one exercise.",
    )
    planner.result = {"messages": [], "structured_response": plan2}
    _submit_plan(at, "Plan Python and LangChain, 2 hours each.")
    assert [str(e.value) for e in at.exception] == []
    assert at.session_state["study_plan"] == plan2
    assert [(m.label, m.value) for m in at.metric] == [
        ("Hours per topic", "2"),
        ("Total hours", "4"),
    ]
    markdown = [m.value for m in at.markdown]
    assert "1. Python" in markdown and "2. LangChain" in markdown
    assert "1. LangChain basics" not in markdown
    assert f"Tip: {plan2.tip}" in [i.value for i in at.info]


def test_planner_empty_request_is_blocked_before_model_call(
    clean_provider_env, monkeypatch
):
    _configure_google(monkeypatch)
    planner = FakePlannerAgent(result={"structured_response": _plan()})
    _stub_resources(monkeypatch, FakeStreamAgent(), planner)

    at = _run_app()
    _submit_plan(at, "   ")

    assert [str(e.value) for e in at.exception] == []
    assert planner.calls == []
    assert [e.value for e in at.error] == [
        "Please enter a study-plan request before submitting."
    ]
    assert at.session_state["study_plan"] is None
    assert "Your study plan" not in [s.value for s in at.subheader]


def test_planner_overlength_request_is_capped_by_ui_and_rejected_by_service(
    clean_provider_env, monkeypatch
):
    _configure_google(monkeypatch)
    planner = FakePlannerAgent(result={"structured_response": _plan()})
    _stub_resources(monkeypatch, FakeStreamAgent(), planner)

    at = _run_app()
    # The text_area declares max_chars=1000, so the browser/AppTest caps typing.
    assert at.text_area(key="planner_request").max_chars == MAX_PLAN_REQUEST_CHARS
    _submit_plan(at, "x" * (MAX_PLAN_REQUEST_CHARS + 500))

    assert [str(e.value) for e in at.exception] == []
    assert len(planner.calls) == 1
    sent = planner.calls[0]["messages"][0]["content"]
    assert len(sent) == MAX_PLAN_REQUEST_CHARS
    assert sent == "x" * MAX_PLAN_REQUEST_CHARS

    # The service boundary independently rejects any over-limit request.
    with pytest.raises(PlanGenerationError) as excinfo:
        generate_study_plan(planner, "x" * (MAX_PLAN_REQUEST_CHARS + 1))
    assert str(MAX_PLAN_REQUEST_CHARS) in str(excinfo.value) or "1,000" in str(
        excinfo.value
    )
    assert len(planner.calls) == 1


def test_planner_invalid_and_provider_errors_are_safe_and_preserve_previous_plan(
    clean_provider_env, monkeypatch
):
    _configure_google(monkeypatch)
    plan = _plan(
        topics=("LangChain basics", "Tools", "Memory"),
        hours=1.5,
        tip="Build a small demo after each topic.",
    )
    planner = FakePlannerAgent(result={"structured_response": plan})
    _stub_resources(monkeypatch, FakeStreamAgent(), planner)

    at = _run_app()
    _submit_plan(at, "Plan LangChain basics, Tools, and Memory, 1.5 hours each.")
    assert at.session_state["study_plan"] == plan
    previous = at.session_state["study_plan"]
    assert "Your study plan" in [s.value for s in at.subheader]

    # Missing structured_response -> safe invalid-plan message; previous plan kept.
    planner.result = {"messages": []}
    _submit_plan(at, "Plan something else.")
    assert [str(e.value) for e in at.exception] == []
    assert [e.value for e in at.error] == [INVALID_PLAN_MESSAGE]
    assert at.session_state["study_plan"] is previous
    assert "1. LangChain basics" in [m.value for m in at.markdown]
    assert [(m.label, m.value) for m in at.metric] == [
        ("Hours per topic", "1.5"),
        ("Total hours", "4.5"),
    ]

    # Invalid StudyPlan instance (bypassing validation) is rejected, never displayed.
    planner.result = {
        "structured_response": StudyPlan.model_construct(
            topics=["Tools", "tools"],
            hours_per_topic=1.0,
            total_hours=99.0,
            tip="x",
        )
    }
    _submit_plan(at, "Plan duplicate topics.")
    assert [e.value for e in at.error] == [INVALID_PLAN_MESSAGE]
    assert at.session_state["study_plan"] is previous
    assert "99" not in [m.value for m in at.metric]

    # Provider exception whose text contains a fake secret -> safe generic message.
    secret = "sk-fake-planner-secret-9876"
    planner.error = RuntimeError(f"boom provider key {secret}")
    _submit_plan(at, "Plan with failing provider.")
    assert [str(e.value) for e in at.exception] == []
    assert [e.value for e in at.error] == [GENERIC_MESSAGE]
    rendered = _rendered_all(at)
    assert secret not in rendered and "boom provider" not in rendered
    assert at.session_state["study_plan"] is previous
    assert "1. LangChain basics" in [m.value for m in at.markdown]

    # Rate-limit status maps to the actionable retry message and keeps the plan.
    class RateLimitError(Exception):
        status_code = 429

    planner.error = RateLimitError(f"quota exceeded {secret}")
    _submit_plan(at, "Plan while rate limited.")
    assert [e.value for e in at.error] == [RATE_LIMIT_MESSAGE]
    assert secret not in _rendered_all(at)
    assert at.session_state["study_plan"] is previous

    # A manual resubmission succeeds and replaces the preserved plan.
    replacement = _plan(
        topics=("Python", "LangChain"),
        hours=2.0,
        tip="Practice each concept with one exercise.",
    )
    planner.error = None
    planner.result = {"messages": [], "structured_response": replacement}
    _submit_plan(at, "Plan Python and LangChain, 2 hours each.")
    assert [str(e.value) for e in at.exception] == []
    assert at.error == []
    assert at.session_state["study_plan"] == replacement
    assert [(m.label, m.value) for m in at.metric] == [
        ("Hours per topic", "2"),
        ("Total hours", "4"),
    ]


# ------------------------------------------------------------- Pure helpers
def test_validate_chat_message_accepts_trims_and_enforces_4000_limit():
    validate = app_module.validate_chat_message
    assert app_module.MAX_CHAT_CHARS == 4000
    assert validate(None) == (None, None)
    for blank in ("", "   ", "\n\t \r", "\u00a0"):
        assert validate(blank) == (None, None)
    assert validate("  hello  ") == ("hello", None)
    assert validate("a\nb") == ("a\nb", None)
    assert validate("x" * 4000) == ("x" * 4000, None)
    assert validate("  " + "x" * 4000 + "  ") == ("x" * 4000, None)
    assert validate("x" * 4001) == (
        None,
        "Your message must be 4,000 characters or fewer.",
    )
    assert validate("  " + "x" * 4001 + "  ") == (
        None,
        "Your message must be 4,000 characters or fewer.",
    )
    assert validate(123) == (None, "Your message must be text.")
    assert validate({"role": "user"}) == (None, "Your message must be text.")


def test_start_new_conversation_resets_only_thread_and_chat():
    plan = _plan()
    quiz = {"phase": "loaded", "attempt_key": "quiz_choice_1", "feedback": None}
    state = {
        "provider": "google",
        "provider_selector": "google",
        "thread_id": "old-thread-id",
        "chat_messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
        "study_plan": plan,
        "quiz": quiz,
        "quiz_attempts": 2,
        "quiz_correct": 1,
    }
    new_thread = app_module.start_new_conversation(state)
    assert new_thread != "old-thread-id"
    assert uuid.UUID(new_thread).version == 4
    assert state["thread_id"] == new_thread
    assert state["chat_messages"] == []
    assert state["provider"] == "google"
    assert state["provider_selector"] == "google"
    assert state["study_plan"] is plan
    assert state["quiz"] is quiz
    assert state["quiz_attempts"] == 2
    assert state["quiz_correct"] == 1


def test_apply_provider_switch_resets_conversation_and_preserves_quiz():
    plan = _plan()
    quiz = {
        "phase": "submitted",
        "attempt_key": "quiz_choice_1",
        "feedback": {"is_correct": True},
    }
    state = {
        "provider": "google",
        "provider_selector": "google",
        "thread_id": "old-thread-id",
        "chat_messages": [{"role": "user", "content": "hi"}],
        "study_plan": plan,
        "quiz": quiz,
        "quiz_attempts": 3,
        "quiz_correct": 2,
    }

    # Selecting the already-active provider is a no-op.
    assert app_module.apply_provider_switch(state, "google") is False
    assert state["thread_id"] == "old-thread-id"
    assert state["chat_messages"] == [{"role": "user", "content": "hi"}]
    assert state["study_plan"] is plan
    assert "provider_notice" not in state

    assert app_module.apply_provider_switch(state, "openai") is True
    assert state["provider"] == "openai"
    assert state["provider_selector"] == "openai"
    assert state["thread_id"] != "old-thread-id"
    assert uuid.UUID(state["thread_id"]).version == 4
    assert state["chat_messages"] == []
    assert state["study_plan"] is None
    assert state["quiz"] is quiz
    assert state["quiz_attempts"] == 3
    assert state["quiz_correct"] == 2
    assert state["provider_notice"] == (
        "Switched to OpenAI. A new conversation was started."
    )

    before = {
        key: value for key, value in state.items() if key != "provider_notice"
    }
    with pytest.raises(ValueError, match="Unsupported provider"):
        app_module.apply_provider_switch(state, "gemini")
    assert {
        key: value for key, value in state.items() if key != "provider_notice"
    } == before
    assert state["provider"] == "openai"

    state["thread_id"] = "openai-thread"
    assert app_module.apply_provider_switch(state, "anthropic") is True
    assert state["thread_id"] != "openai-thread"
    assert state["provider"] == "anthropic"
    assert state["provider_notice"] == (
        "Switched to Anthropic. A new conversation was started."
    )


def test_public_quiz_view_and_load_quiz_attempt_contain_no_answer_data():
    record = next(r for r in QUIZ_BANK if r.topic == "rag" and r.difficulty == "easy")
    view = create_quiz_view(record, random.Random(3))
    public = app_module.public_quiz_view(view, "quiz_choice_7")

    assert set(public) == {"phase", "attempt_key", "view", "feedback"}
    assert public["phase"] == "loaded"
    assert public["attempt_key"] == "quiz_choice_7"
    assert public["feedback"] is None
    assert set(public["view"]) == {
        "question_id",
        "topic",
        "topic_label",
        "difficulty",
        "question",
        "options",
    }
    assert public["view"]["question_id"] == record.id
    assert public["view"]["topic"] == "rag"
    assert public["view"]["topic_label"] == "RAG"
    assert public["view"]["difficulty"] == "easy"
    assert public["view"]["question"] == record.question
    assert public["view"]["options"] == [
        {"option_id": option.option_id, "text": option.text} for option in view.options
    ]
    serialized = json.dumps(public)
    for leaked in (
        record.explanation,
        "correct_index",
        "correct_option_id",
        "is_correct",
        "explanation",
    ):
        assert leaked not in serialized

    # Seeded RNG gives a reproducible attempt through the normal label input.
    seed_rng = random.Random(11)
    expected_record = pick_quiz_question("rag", "easy", seed_rng)
    expected_view = create_quiz_view(expected_record, seed_rng)
    expected = app_module.public_quiz_view(expected_view, "quiz_choice_4")
    assert (
        app_module.load_quiz_attempt("RAG", "easy", 4, random.Random(11)) == expected
    )

    labeled = app_module.load_quiz_attempt(
        "Python fundamentals", "hard", 2, random.Random(5)
    )
    assert labeled["attempt_key"] == "quiz_choice_2"
    assert labeled["view"]["topic"] == "python"
    assert labeled["view"]["topic_label"] == "Python fundamentals"
    assert labeled["view"]["difficulty"] == "hard"
    assert labeled["feedback"] is None
    canonical = app_module.load_quiz_attempt("python", "hard", 2, random.Random(5))
    assert labeled == canonical

    with pytest.raises(QuizRequestError):
        app_module.load_quiz_attempt("History", "easy", 1, random.Random(1))


@pytest.mark.parametrize(
    "value, expected",
    [
        (0, "0"),
        (0.0, "0"),
        (2, "2"),
        (2.0, "2"),
        (2.5, "2.5"),
        (2.50, "2.5"),
        (1.5, "1.5"),
        (4.5, "4.5"),
        (6.0, "6"),
        (0.10, "0.1"),
        (1.25, "1.25"),
        (1.234, "1.23"),
        (3.999, "4"),
        (1000.0, "1000"),
    ],
)
def test_format_hours_trims_trailing_zeros_and_uses_at_most_two_decimals(
    value, expected
):
    assert app_module.format_hours(value) == expected


def test_app_module_import_is_side_effect_free():
    # Importing app only defines helpers/decorators; main() is __main__-guarded.
    source = APP_PATH.read_text(encoding="utf-8")
    assert 'if __name__ == "__main__":\n    main()' in source
    assert app_module.MAX_CHAT_CHARS == 4000
    assert app_module.MAX_PLAN_REQUEST_CHARS == MAX_PLAN_REQUEST_CHARS
    assert app_module.QUICK_PROMPTS == (
        "When is my Python class?",
        "Explain what an AI agent is.",
        "I have five topics and 1.5 hours per topic. How much time do I need?",
        "Give me a quiz about RAG.",
        "What did I tell you my name was?",
    )
