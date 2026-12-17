"""Tests for the official SummarizationMiddleware prompt, wiring, and behavior."""

from __future__ import annotations

import pytest
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

import agent.main_agent as main_agent_module
import agent.planner_agent as planner_agent_module
from agent.main_agent import (
    build_main_agent,
    build_summarization_middleware,
    new_thread_id,
    thread_config,
)
from agent.planner_agent import build_planner_agent
from agent.prompts import SUMMARY_PROMPT
from agent.streaming import stream_agent_turn
from config.errors import GENERIC_MESSAGE, classify_error
from config.settings import ProviderConfig, Settings, get_provider_config
from conftest import ScriptedChatModel
from schemas.study_plan import StudyPlan
from tools import TOOLS
from tools.study_tool import study_hours


def _settings(
    *,
    tokens: int = 100000,
    messages: int = 4,
    keep: int = 2,
) -> Settings:
    return Settings(
        default_provider="google",
        summarization_trigger_tokens=tokens,
        summarization_trigger_messages=messages,
        summarization_keep_messages=keep,
    )


def _provider_config() -> ProviderConfig:
    return get_provider_config(
        "google",
        {
            "GEMINI_MODEL": "gemini-main",
            "GEMINI_SUMMARIZER_MODEL": "gemini-summary",
            "GOOGLE_API_KEY": "fake-secret",
        },
    )


# ------------------------------------------------------------------- Prompt
def test_summary_prompt_contains_single_messages_placeholder_and_fact_rules():
    assert SUMMARY_PROMPT.count("{messages}") == 1
    lowered = SUMMARY_PROMPT.lower()
    assert "student's name" in lowered
    assert "facts the student has shared" in lowered
    assert "learning goals" in lowered
    assert "preferences" in lowered
    assert "course, schedule, glossary, study-hours, or quiz facts" in lowered
    assert "decisions" in lowered
    assert "unresolved questions" in lowered
    assert "teaching context" in lowered
    assert "do not invent" in lowered
    assert "use only facts stated in the conversation" in lowered


# ------------------------------------------------------- Middleware wiring
def test_build_middleware_uses_official_class_and_verified_parameters():
    config = _provider_config()
    summarizer = ScriptedChatModel(responses=[AIMessage(content="summary")])
    calls: list[tuple[ProviderConfig, str | None]] = []

    def factory(cfg, model=None):
        calls.append((cfg, model))
        return summarizer

    settings = _settings(tokens=777, messages=6, keep=2)
    middleware = build_summarization_middleware(config, settings, factory)
    assert isinstance(middleware, SummarizationMiddleware)
    assert type(middleware) is SummarizationMiddleware
    assert calls == [(config, "gemini-summary")]
    assert middleware.model is summarizer
    assert middleware.trigger == [("tokens", 777), ("messages", 6)]
    assert middleware.keep == ("messages", 2)
    assert middleware.summary_prompt == SUMMARY_PROMPT
    assert "{messages}" in middleware.summary_prompt


def test_build_middleware_falls_back_to_main_model_when_no_dedicated_summarizer():
    config = get_provider_config(
        "openai",
        {"OPENAI_MODEL": "openai-main", "OPENAI_API_KEY": "fake-secret"},
    )
    summarizer = ScriptedChatModel(responses=[AIMessage(content="summary")])
    calls: list[str | None] = []

    def factory(cfg, model=None):
        calls.append(model)
        assert cfg.summarizer_model == "openai-main"
        return summarizer

    middleware = build_summarization_middleware(config, _settings(), factory)
    assert calls == ["openai-main"]
    assert middleware.model is summarizer


def test_main_builder_receives_actual_middleware_instance_and_planner_has_none(monkeypatch):
    config = _provider_config()
    summarizer = ScriptedChatModel(responses=[AIMessage(content="summary")])
    middleware = build_summarization_middleware(
        config, _settings(), summarizer_model=summarizer
    )
    checkpointer = InMemorySaver()

    main_captured: dict = {}
    planner_captured: dict = {}
    monkeypatch.setattr(
        main_agent_module,
        "create_agent",
        lambda **kwargs: main_captured.update(kwargs) or "MAIN",
    )
    monkeypatch.setattr(
        planner_agent_module,
        "create_agent",
        lambda **kwargs: planner_captured.update(kwargs) or "PLANNER",
    )

    model = ScriptedChatModel(responses=[AIMessage(content="ok")])
    assert build_main_agent(model, TOOLS, checkpointer, [middleware]) == "MAIN"
    assert build_planner_agent(model) == "PLANNER"

    assert main_captured["middleware"] == [middleware]
    assert main_captured["middleware"][0] is middleware
    assert isinstance(main_captured["middleware"][0], SummarizationMiddleware)
    assert main_captured["checkpointer"] is checkpointer

    assert "middleware" not in planner_captured
    assert "checkpointer" not in planner_captured
    assert planner_captured["response_format"] is StudyPlan
    assert planner_captured["tools"] == [study_hours]


# ---------------------------------------------------- Trigger and continuity
def test_exact_messages_threshold_triggers_summary_reduces_state_and_retains_fact():
    main_model = ScriptedChatModel(
        responses=[
            AIMessage(content="reply-1"),
            AIMessage(content="reply-2"),
            AIMessage(content="reply-3"),
            AIMessage(content="reply-4"),
        ]
    )
    summary_text = "SUMMARY: student name is Hassan; studying LangChain."
    summary_model = ScriptedChatModel(responses=[AIMessage(content=summary_text)])
    middleware = build_summarization_middleware(
        _provider_config(),
        _settings(tokens=100000, messages=4, keep=2),
        summarizer_model=summary_model,
    )
    checkpointer = InMemorySaver()
    agent = build_main_agent(main_model, TOOLS, checkpointer, [middleware])
    thread_id = new_thread_id()
    config = thread_config(thread_id)

    agent.invoke(
        {"messages": [{"role": "user", "content": "Hi, my name is Hassan."}]},
        config=config,
    )
    agent.invoke(
        {"messages": [{"role": "user", "content": "I am studying LangChain."}]},
        config=config,
    )
    assert summary_model.seen_messages == []
    state_before = checkpointer.get(config)["channel_values"]["messages"]
    assert len(state_before) == 4
    assert state_before[0].content == "Hi, my name is Hassan."

    turn3 = agent.invoke(
        {"messages": [{"role": "user", "content": "What should I review?"}]},
        config=config,
    )
    assert turn3["messages"][-1].content == "reply-3"

    # Summarization actually ran once with the fact-preserving prompt.
    assert len(summary_model.seen_messages) == 1
    summary_prompt_text = str(summary_model.seen_messages[0][0].content)
    assert "Hi, my name is Hassan." in summary_prompt_text
    assert "I am studying LangChain." in summary_prompt_text

    state_after = checkpointer.get(config)["channel_values"]["messages"]
    assert len(state_after) == 4
    assert len(state_after) < 6  # three two-message turns would otherwise be 6
    first = state_after[0]
    assert isinstance(first, HumanMessage)
    assert first.content.startswith("Here is a summary of the conversation to date:")
    assert summary_text in first.content
    assert first.additional_kwargs.get("lc_source") == "summarization"
    # Recent messages survived alongside the summary.
    assert any(
        isinstance(m, HumanMessage) and m.content == "What should I review?"
        for m in state_after
    )
    assert state_after[-1].content == "reply-3"
    # Older raw messages were replaced by the summary in agent state.
    assert not any(
        isinstance(m, HumanMessage) and m.content == "Hi, my name is Hassan."
        for m in state_after
    )

    # The next turn continues successfully and the summary fact reaches the model.
    turn4 = agent.invoke(
        {"messages": [{"role": "user", "content": "What do you remember about me?"}]},
        config=config,
    )
    assert turn4["messages"][-1].content == "reply-4"
    last_main_call = main_model.seen_messages[-1]
    assert any("Here is a summary of the conversation to date:" in str(m.content) for m in last_main_call)
    assert any(summary_text in str(m.content) for m in last_main_call)
    # Summary is presented as context from the middleware, not a student turn.
    summary_messages = [
        m
        for m in last_main_call
        if isinstance(m, HumanMessage)
        and m.additional_kwargs.get("lc_source") == "summarization"
    ]
    assert len(summary_messages) == 1


def test_token_threshold_alone_triggers_summary():
    main_model = ScriptedChatModel(
        responses=[AIMessage(content="reply one"), AIMessage(content="reply two")]
    )
    summary_model = ScriptedChatModel(
        responses=[AIMessage(content="SUMMARY TOKEN FACT")]
    )
    middleware = build_summarization_middleware(
        _provider_config(),
        _settings(tokens=1, messages=100, keep=1),
        summarizer_model=summary_model,
    )
    checkpointer = InMemorySaver()
    agent = build_main_agent(main_model, TOOLS, checkpointer, [middleware])
    thread_id = new_thread_id()
    config = thread_config(thread_id)

    agent.invoke(
        {"messages": [{"role": "user", "content": "user 1 long message text"}]},
        config=config,
    )
    assert summary_model.seen_messages == []
    agent.invoke(
        {"messages": [{"role": "user", "content": "user 2 long message text"}]},
        config=config,
    )
    assert len(summary_model.seen_messages) == 1
    state_messages = checkpointer.get(config)["channel_values"]["messages"]
    assert len(state_messages) == 3  # summary + kept recent user turn + reply
    assert state_messages[0].content.startswith(
        "Here is a summary of the conversation to date:"
    )
    assert "SUMMARY TOKEN FACT" in state_messages[0].content
    assert state_messages[-1].content == "reply two"


def test_summarizer_text_never_leaks_into_streamed_assistant_events():
    main_model = ScriptedChatModel(
        responses=[
            AIMessage(content="reply-1"),
            AIMessage(content="reply-2"),
            AIMessage(content="reply-3"),
        ]
    )
    summary_model = ScriptedChatModel(
        responses=[AIMessage(content="SECRET SUMMARY CONTENT")]
    )
    middleware = build_summarization_middleware(
        _provider_config(),
        _settings(tokens=100000, messages=4, keep=2),
        summarizer_model=summary_model,
    )
    agent = build_main_agent(main_model, TOOLS, InMemorySaver(), [middleware])
    thread_id = new_thread_id()

    assert "".join(e.text for e in stream_agent_turn(agent, "first message", thread_id)) == "reply-1"
    assert "".join(e.text for e in stream_agent_turn(agent, "second message", thread_id)) == "reply-2"
    events = list(stream_agent_turn(agent, "third message", thread_id))
    assert len(summary_model.seen_messages) == 1
    text = "".join(e.text for e in events if e.kind == "text")
    statuses = " ".join(e.text for e in events if e.kind == "status")
    assert text == "reply-3"
    assert "SECRET SUMMARY CONTENT" not in text
    assert "SECRET SUMMARY CONTENT" not in statuses
    assert "Here is a summary" not in text
    assert "Here is a summary" not in statuses


# --------------------------------------------------------------- Failure path
def test_failing_summarizer_propagates_safely_and_thread_behavior_is_documented():
    main_model = ScriptedChatModel(
        responses=[AIMessage(content="reply one"), AIMessage(content="reply two")]
    )
    summary_model = ScriptedChatModel(
        responses=[AIMessage(content="SUMMARY: recovered fact")],
        fail_with="simulated summarizer outage with fake key sk-fake-secret",
    )
    middleware = build_summarization_middleware(
        _provider_config(),
        _settings(tokens=100000, messages=2, keep=1),
        summarizer_model=summary_model,
    )
    checkpointer = InMemorySaver()
    agent = build_main_agent(main_model, TOOLS, checkpointer, [middleware])
    thread_id = new_thread_id()
    config = thread_config(thread_id)

    first = agent.invoke(
        {"messages": [{"role": "user", "content": "first"}]},
        config=config,
    )
    assert first["messages"][-1].content == "reply one"
    assert summary_model.seen_messages == []

    # Second turn crosses the message threshold; the summarizer raises. The
    # middleware retries 3 times total with Runnable.with_retry, then propagates.
    with pytest.raises(RuntimeError) as excinfo:
        list(stream_agent_turn(agent, "second", thread_id))
    assert "simulated summarizer outage" in str(excinfo.value)
    assert len(summary_model.seen_messages) == 3

    # Boundary maps the raw error to a safe message with no secret/traceback.
    safe = classify_error(excinfo.value)
    assert safe.category == "generic"
    assert safe.message == GENERIC_MESSAGE
    assert "sk-fake-secret" not in safe.message
    assert "simulated summarizer outage" not in safe.message
    assert "start a new conversation" in safe.message

    # State keeps the user turn and prior assistant reply; no success reply is
    # fabricated for the failed turn.
    state_after_failure = checkpointer.get(config)["channel_values"]["messages"]
    assert [(type(m).__name__, str(m.content)) for m in state_after_failure[:3]] == [
        ("HumanMessage", "first"),
        ("AIMessage", "reply one"),
        ("HumanMessage", "second"),
    ]

    # While the summarizer remains broken, retrying the same thread keeps
    # failing (it does not silently bypass summarization). New conversation is
    # the immediate recovery path in the UI; the safe message recommends it.
    with pytest.raises(RuntimeError):
        list(stream_agent_turn(agent, "retry while broken", thread_id))
    assert len(summary_model.seen_messages) == 6

    # Once the summarizer is healthy again, the SAME thread can continue: the
    # pending history is summarized and the turn completes.
    summary_model.fail_with = None
    recovered = agent.invoke(
        {"messages": [{"role": "user", "content": "third after recovery"}]},
        config=config,
    )
    assert recovered["messages"][-1].content == "reply two"
    state_after_recovery = checkpointer.get(config)["channel_values"]["messages"]
    assert state_after_recovery[0].content.startswith(
        "Here is a summary of the conversation to date:"
    )
    assert "SUMMARY: recovered fact" in state_after_recovery[0].content
    assert len(summary_model.seen_messages) == 7
    last_main_call = main_model.seen_messages[-1]
    assert any("SUMMARY: recovered fact" in str(m.content) for m in last_main_call)
