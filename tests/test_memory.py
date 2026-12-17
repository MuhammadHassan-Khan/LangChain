"""Tests for checkpointed conversation memory, thread isolation, and IDs."""

from __future__ import annotations

import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent.main_agent import (
    build_main_agent,
    create_checkpointer,
    new_thread_id,
    thread_config,
)
from agent.prompts import MAIN_SYSTEM_PROMPT
from conftest import HistoryAwareChatModel
from tools import TOOLS


def _contents(messages) -> list[str]:
    return [str(getattr(message, "content", "")) for message in messages]


def test_checkpointer_is_in_memory_saver_and_thread_ids_are_uuid4():
    assert isinstance(create_checkpointer(), InMemorySaver)
    ids = [new_thread_id() for _ in range(25)]
    assert len(set(ids)) == len(ids)
    for value in ids:
        parsed = uuid.UUID(value)
        assert parsed.version == 4
        assert str(parsed) == value
    assert thread_config("abc") == {"configurable": {"thread_id": "abc"}}


@pytest.mark.parametrize("bad", ["", "   ", None, 123])
def test_thread_config_rejects_invalid_ids(bad):
    with pytest.raises(ValueError):
        thread_config(bad)  # type: ignore[arg-type]


def test_same_thread_history_reaches_model_and_answers_from_context():
    model = HistoryAwareChatModel()
    checkpointer = InMemorySaver()
    agent = build_main_agent(model, TOOLS, checkpointer, [])
    thread_id = new_thread_id()
    config = thread_config(thread_id)

    first = agent.invoke(
        {"messages": [{"role": "user", "content": "Hi, my name is Hassan."}]},
        config=config,
    )
    assert first["messages"][-1].content == "Nice to meet you, Hassan."

    state_after_first = checkpointer.get(config)
    assert state_after_first is not None
    first_state_messages = state_after_first["channel_values"]["messages"]
    assert _contents(first_state_messages) == [
        "Hi, my name is Hassan.",
        "Nice to meet you, Hassan.",
    ]

    second = agent.invoke(
        {"messages": [{"role": "user", "content": "What is my name?"}]},
        config=config,
    )
    assert second["messages"][-1].content == "Your name is Hassan."

    # The model received the checkpointed history on the second call.
    assert len(model.seen_messages) == 2
    first_call, second_call = model.seen_messages
    assert any(isinstance(m, HumanMessage) and m.content == "Hi, my name is Hassan." for m in first_call)
    assert any(isinstance(m, SystemMessage) and m.content == MAIN_SYSTEM_PROMPT for m in first_call)
    assert not any("What is my name?" in str(m.content) for m in first_call)

    second_call_texts = _contents(second_call)
    assert "Hi, my name is Hassan." in second_call_texts
    assert "Nice to meet you, Hassan." in second_call_texts
    assert "What is my name?" in second_call_texts
    # Only the new user message is sent as input; the UI does not re-send
    # prior transcript entries.
    assert _contents(second["messages"]) == [
        "Hi, my name is Hassan.",
        "Nice to meet you, Hassan.",
        "What is my name?",
        "Your name is Hassan.",
    ]
    state_after_second = checkpointer.get(config)
    assert len(state_after_second["channel_values"]["messages"]) == 4


def test_different_threads_have_isolated_histories():
    model = HistoryAwareChatModel()
    checkpointer = InMemorySaver()
    agent = build_main_agent(model, TOOLS, checkpointer, [])
    thread_a = new_thread_id()
    thread_b = new_thread_id()

    agent.invoke(
        {"messages": [{"role": "user", "content": "My name is Hassan."}]},
        config=thread_config(thread_a),
    )
    reply_b = agent.invoke(
        {"messages": [{"role": "user", "content": "What is my name?"}]},
        config=thread_config(thread_b),
    )
    assert reply_b["messages"][-1].content == (
        "I don't know your name yet. You haven't told me in this conversation."
    )
    # The call for thread B never included thread A's fact.
    thread_b_call = model.seen_messages[1]
    assert not any("Hassan" in str(m.content) for m in thread_b_call)
    state_b = checkpointer.get(thread_config(thread_b))
    assert not any(
        "Hassan" in str(m.content)
        for m in state_b["channel_values"]["messages"]
    )

    # Thread A still remembers its own fact.
    reply_a = agent.invoke(
        {"messages": [{"role": "user", "content": "What is my name?"}]},
        config=thread_config(thread_a),
    )
    assert reply_a["messages"][-1].content == "Your name is Hassan."


def test_new_thread_starts_without_previous_facts():
    model = HistoryAwareChatModel()
    checkpointer = InMemorySaver()
    agent = build_main_agent(model, TOOLS, checkpointer, [])
    old_thread = new_thread_id()
    agent.invoke(
        {"messages": [{"role": "user", "content": "My name is Hassan."}]},
        config=thread_config(old_thread),
    )

    fresh_thread = new_thread_id()
    assert fresh_thread != old_thread
    reply = agent.invoke(
        {"messages": [{"role": "user", "content": "What is my name?"}]},
        config=thread_config(fresh_thread),
    )
    assert reply["messages"][-1].content.startswith("I don't know your name yet.")
    fresh_call = model.seen_messages[-1]
    assert not any("Hassan" in str(m.content) for m in fresh_call)
    # Old checkpoint remains harmlessly in the saver.
    assert checkpointer.get(thread_config(old_thread)) is not None
    assert checkpointer.get(thread_config(fresh_thread)) is not None


def test_shared_checkpointer_keeps_history_when_agent_is_rebuilt():
    checkpointer = InMemorySaver()
    thread_id = new_thread_id()
    config = thread_config(thread_id)

    first_model = HistoryAwareChatModel()
    first_agent = build_main_agent(first_model, TOOLS, checkpointer, [])
    first_agent.invoke(
        {"messages": [{"role": "user", "content": "My name is Hassan."}]},
        config=config,
    )

    # Simulates a Streamlit rerun/rebuild that reuses the cached checkpointer.
    second_model = HistoryAwareChatModel()
    second_agent = build_main_agent(second_model, TOOLS, checkpointer, [])
    second_agent.invoke(
        {"messages": [{"role": "user", "content": "What is my name?"}]},
        config=config,
    )
    second_call = second_model.seen_messages[0]
    assert any(m.content == "My name is Hassan." for m in second_call)
    assert any(m.content == "Nice to meet you, Hassan." for m in second_call)


def test_fresh_checkpointer_loses_history_like_process_restart():
    old_checkpointer = InMemorySaver()
    old_agent = build_main_agent(HistoryAwareChatModel(), TOOLS, old_checkpointer, [])
    thread_id = new_thread_id()
    old_agent.invoke(
        {"messages": [{"role": "user", "content": "My name is Hassan."}]},
        config=thread_config(thread_id),
    )
    restarted_checkpointer = create_checkpointer()
    assert restarted_checkpointer.get(thread_config(thread_id)) is None

    model = HistoryAwareChatModel()
    restarted_agent = build_main_agent(model, TOOLS, restarted_checkpointer, [])
    reply = restarted_agent.invoke(
        {"messages": [{"role": "user", "content": "What is my name?"}]},
        config=thread_config(thread_id),
    )
    assert reply["messages"][-1].content.startswith("I don't know your name yet.")
    assert not any("Hassan" in str(m.content) for m in model.seen_messages[0])
