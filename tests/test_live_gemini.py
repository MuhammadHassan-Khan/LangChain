"""Opt-in live Google Gemini integration tests (spec §8.3 scenarios 1-9).

Run only when explicitly opted in::

    RUN_LIVE_TESTS=1 pytest -q -m live tests/test_live_gemini.py

with ``MODEL_PROVIDER=google``, a valid ``GEMINI_MODEL``, and a real
``GOOGLE_API_KEY`` in the environment or local ``.env``. Without those
conditions every test is skipped with a reason naming the missing condition;
no network call is attempted and credentials are never printed.

Assertions are semantic (facts, tool usage, validated schema values, ordering)
rather than exact model prose. Scenario 10 (missing-key configuration error)
is covered offline in ``test_settings.py``/``test_resources.py``.
"""

from __future__ import annotations

import os
import re
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

import config.settings as settings_module
from agent.main_agent import (
    build_main_agent,
    build_summarization_middleware,
    new_thread_id,
    thread_config,
)
from agent.model_factory import create_chat_model
from agent.planner_agent import generate_study_plan
from agent.resources import build_provider_resources
from agent.streaming import stream_agent_turn
from config.errors import ConfigurationError
from config.settings import (
    Settings,
    get_provider_config,
    load_settings,
)
from data.quiz_bank import QUIZ_BANK
from schemas.study_plan import StudyPlan
from tools import TOOLS

pytestmark = pytest.mark.live


def _text_of(message: object) -> str:
    """Extract visible text from a message whose content may be a block list."""

    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in {
                "text",
                "text_delta",
                "output_text",
            }:
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _called_tools(messages: list[object]) -> list[str]:
    names: list[str] = []
    for message in messages:
        if isinstance(message, AIMessage):
            for call in getattr(message, "tool_calls", None) or []:
                if isinstance(call, dict) and call.get("name"):
                    names.append(str(call["name"]))
    return names


def _invoke(
    agent: object, prompt: str, thread_id: str | None = None, *, config=None
) -> tuple[list[object], str]:
    if config is None:
        config = thread_config(thread_id or new_thread_id())
    result = agent.invoke(
        {"messages": [{"role": "user", "content": prompt}]},
        config=config,
    )
    messages = list(result["messages"])
    return messages, _text_of(messages[-1])


@pytest.fixture(scope="module")
def live_google():
    """Skip clearly offline; build real Gemini-backed agents when opted in."""

    if os.environ.get("RUN_LIVE_TESTS") != "1":
        pytest.skip(
            "live tests are opt-in: set RUN_LIVE_TESTS=1 with "
            "MODEL_PROVIDER=google, GEMINI_MODEL, and GOOGLE_API_KEY"
        )

    # Only live runs may read a local .env file; offline default runs never do.
    settings_module.load_local_env()

    provider = (os.environ.get("MODEL_PROVIDER") or "google").strip().lower()
    if provider != "google":
        pytest.skip(
            "live Gemini tests require MODEL_PROVIDER=google "
            f"(currently {provider!r})"
        )

    try:
        config = get_provider_config("google")
        settings = load_settings()
        resources = build_provider_resources("google", settings)
    except ConfigurationError as exc:
        # ConfigurationError lists only env var names, never secret values.
        pytest.skip(f"live Gemini configuration is not valid: {exc}")

    return SimpleNamespace(config=config, settings=settings, resources=resources)


# ------------------------------------------------------ Scenario 1: teaching
def test_live_general_teaching_answer_without_tool_call(live_google):
    messages, reply = _invoke(
        live_google.resources.main_agent,
        "Explain why testing your code is important when learning Python. "
        "Give a short explanation and one practical example.",
    )

    assert _called_tools(messages) == []
    assert not any(isinstance(m, ToolMessage) for m in messages)
    lower = reply.lower()
    assert "test" in lower
    assert len(reply) >= 80
    assert any(
        marker in lower
        for marker in ("bug", "mistake", "error", "catch", "confidence", "reliab")
    )
    assert any(
        marker in lower
        for marker in ("example", "for instance", "such as", "imagine", "like a")
    )


# ------------------------------------------------------ Scenario 2: schedule
def test_live_python_and_langchain_schedule_tool_facts(live_google):
    messages, python_reply = _invoke(
        live_google.resources.main_agent, "When is my Python class?"
    )
    assert "course_schedule" in _called_tools(messages)
    lower = python_reply.lower()
    assert "monday" in lower and "wednesday" in lower
    assert any(token in lower for token in ("7:00", "19:00", "7 pm", "7pm"))
    assert any(token in lower for token in ("9:00", "21:00", "9 pm", "9pm"))

    messages, langchain_reply = _invoke(
        live_google.resources.main_agent, "When is my LangChain class?"
    )
    assert "course_schedule" in _called_tools(messages)
    lower = langchain_reply.lower()
    assert "saturday" in lower
    assert any(token in lower for token in ("3:00", "15:00", "3 pm", "3pm"))
    assert any(token in lower for token in ("6:00", "18:00", "6 pm", "6pm"))


# ------------------------------------------------------ Scenario 3: glossary
def test_live_glossary_known_and_unknown_term(live_google):
    messages, rag_reply = _invoke(
        live_google.resources.main_agent, "What does RAG mean?"
    )
    assert "define_term" in _called_tools(messages)
    lower = rag_reply.lower()
    assert "retrieval" in lower
    assert any(
        marker in lower
        for marker in ("example", "lecture", "course notes", "documents", "search")
    )

    messages, unknown_reply = _invoke(
        live_google.resources.main_agent,
        "What does 'quantum basket weaving' mean?",
    )
    assert "define_term" in _called_tools(messages)
    tool_texts = [str(m.content).lower() for m in messages if isinstance(m, ToolMessage)]
    assert any(
        "quantum basket weaving" in text and "not in the course glossary" in text
        for text in tool_texts
    )
    lower = unknown_reply.lower()
    assert "quantum basket weaving" in lower
    honest = bool(
        re.search(
            r"(?:not|isn't|is not|doesn't|does not)[^.\n]{0,60}glossary", lower
        )
    ) or any(
        marker in lower
        for marker in (
            "not in the course glossary",
            "not in the glossary",
            "not in my glossary",
            "isn't in the glossary",
            "is not part of the glossary",
            "isn't part of the glossary",
            "no entry",
        )
    )
    assert honest or "general knowledge" in lower


# ----------------------------------------------------- Scenario 4: study hours
def test_live_study_hours_tool_returns_7_5(live_google):
    messages, reply = _invoke(
        live_google.resources.main_agent,
        "I have 5 topics and 1.5 hours per topic. How many total hours do I need?",
    )
    assert "study_hours" in _called_tools(messages)
    tool_texts = [str(m.content) for m in messages if isinstance(m, ToolMessage)]
    assert any("7.5" in text for text in tool_texts)
    assert "7.5" in reply


# ------------------------------------------------------------ Scenario 5: quiz
def test_live_chat_quiz_withholds_then_evaluates_attempt(live_google):
    record = next(
        item
        for item in QUIZ_BANK
        if item.topic == "rag" and item.difficulty == "easy"
    )
    thread_id = new_thread_id()
    config = thread_config(thread_id)

    messages, reply = _invoke(
        live_google.resources.main_agent,
        "Give me a practice quiz question about RAG at easy difficulty. Show the "
        "question and options first, but do not reveal the answer or explanation yet.",
        config=config,
    )
    assert "quiz_question" in _called_tools(messages)
    lower = reply.lower()
    assert record.question.lower().rstrip("?") in lower
    for option in record.options:
        assert option.lower() in lower

    # Answer and explanation must be withheld until the student attempts it.
    assert record.explanation.lower() not in lower
    assert not re.search(r"correct answer\s*(?:is|:)", lower)
    assert "explanation:" not in lower

    correct_option = record.options[record.correct_index]
    _, evaluated = _invoke(
        live_google.resources.main_agent,
        f"I think the answer is {correct_option}. Was I right? Please explain.",
        config=config,
    )
    lower_evaluated = evaluated.lower()
    assert any(
        marker in lower_evaluated for marker in ("correct", "right", "yes")
    )
    assert "retrieval" in lower_evaluated
    assert any(
        marker in lower_evaluated
        for marker in ("augmented", "generate", "generation")
    )


# ---------------------------------------------------------- Scenario 6: memory
def test_live_memory_same_thread_and_fresh_thread_isolation(live_google):
    config = thread_config(new_thread_id())
    _invoke(
        live_google.resources.main_agent,
        "My name is Hassan.",
        config=config,
    )
    _, reply = _invoke(
        live_google.resources.main_agent,
        "What is my name?",
        config=config,
    )
    assert "hassan" in reply.lower()

    _, fresh_reply = _invoke(
        live_google.resources.main_agent,
        "What is my name?",
    )
    fresh_lower = fresh_reply.lower()
    assert "hassan" not in fresh_lower
    assert any(
        marker in fresh_lower
        for marker in (
            "don't know",
            "do not know",
            "haven't told",
            "have not told",
            "haven't shared",
            "have not shared",
            "not sure",
            "no name",
            "don't have",
            "do not have",
            "can't know",
            "cannot know",
            "not mentioned",
            "not provided",
            "unknown",
        )
    ) or "?" in fresh_reply


# ---------------------------------------------------------- Scenario 7: planner
def test_live_planner_returns_validated_study_plan_in_structured_response(live_google):
    planner = live_google.resources.planner_agent

    first = generate_study_plan(planner, "Plan LangChain basics, 1 hour per topic.")
    assert isinstance(first, StudyPlan)
    assert first.hours_per_topic == pytest.approx(1.0)
    assert first.total_hours == pytest.approx(float(len(first.topics)))
    assert 1 <= len(first.topics) <= 20
    assert all(topic.strip() for topic in first.topics)
    assert first.tip.strip()
    assert any("langchain" in topic.lower() for topic in first.topics)
    # Re-validation confirms the object matches the public schema contract.
    assert StudyPlan.model_validate(first.model_dump()) == first

    raw = planner.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Plan 3 topics in this order: Python basics, LangChain "
                        "tools, RAG evaluation. Use 2 hours per topic."
                    ),
                }
            ]
        }
    )
    plan = raw["structured_response"]
    assert isinstance(plan, StudyPlan)
    assert len(plan.topics) == 3
    positions: list[int] = []
    for keyword in ("python", "langchain", "rag"):
        index = next(
            (
                position
                for position, topic in enumerate(plan.topics)
                if keyword in topic.lower()
            ),
            None,
        )
        assert index is not None, f"expected {keyword!r} in {plan.topics!r}"
        positions.append(index)
    assert positions == sorted(positions)
    assert plan.hours_per_topic == pytest.approx(2.0)
    assert plan.total_hours == pytest.approx(6.0)


# --------------------------------------------------------- Scenario 8: streaming
def test_live_streaming_yields_multiple_text_events_and_tool_status(live_google):
    events = list(
        stream_agent_turn(
            live_google.resources.main_agent,
            "When is my LangChain class?",
            new_thread_id(),
        )
    )
    text_events = [event.text for event in events if event.kind == "text"]
    status_events = [event.text for event in events if event.kind == "status"]

    assert len(text_events) >= 2
    assert "Checking your class schedule..." in status_events
    final_text = "".join(text_events)
    lower = final_text.lower()
    assert "saturday" in lower
    assert any(token in lower for token in ("3:00", "15:00", "3 pm", "3pm"))
    assert any(token in lower for token in ("6:00", "18:00", "6 pm", "6pm"))
    assert "Checking your class schedule..." not in final_text


# ---------------------------------------------------- Scenario 9: summarization
def test_live_summarization_preserves_name_fact_and_next_turn_succeeds(live_google):
    config = live_google.config
    settings = Settings(
        default_provider="google",
        summarization_trigger_tokens=100000,
        summarization_trigger_messages=4,
        summarization_keep_messages=2,
    )
    main_model = create_chat_model(config)
    summarizer_model = create_chat_model(config, model=config.summarizer_model)
    middleware = build_summarization_middleware(
        config, settings, summarizer_model=summarizer_model
    )
    checkpointer = InMemorySaver()
    agent = build_main_agent(main_model, TOOLS, checkpointer, [middleware])
    thread_id = new_thread_id()
    thread = thread_config(thread_id)

    _invoke(
        agent,
        "Hi, my name is Hassan. Remember that.",
        config=thread,
    )
    _invoke(
        agent,
        "My favorite subject is RAG.",
        config=thread,
    )
    before = checkpointer.get(thread)["channel_values"]["messages"]
    assert not any(
        isinstance(message, HumanMessage)
        and message.additional_kwargs.get("lc_source") == "summarization"
        for message in before
    )

    # The third turn crosses the 4-message trigger; the real summarizer runs
    # and the answer must still recall the student's name.
    _, reply = _invoke(agent, "What is my name?", config=thread)
    after = checkpointer.get(thread)["channel_values"]["messages"]
    summaries = [
        message
        for message in after
        if isinstance(message, HumanMessage)
        and message.additional_kwargs.get("lc_source") == "summarization"
    ]
    assert summaries, "expected the real summarizer to trigger at 4 messages"
    assert str(summaries[0].content).startswith(
        "Here is a summary of the conversation to date:"
    )
    assert "hassan" in str(summaries[0].content).lower()
    assert "hassan" in reply.lower()

    # The following turn also succeeds on the same thread.
    _, next_reply = _invoke(agent, "Thanks! What is my name?", config=thread)
    assert next_reply.strip()
    assert "hassan" in next_reply.lower()
