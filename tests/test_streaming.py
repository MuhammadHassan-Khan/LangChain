"""Fixture-based tests for the v2 streaming adapter, consumer, and error mapper."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent.main_agent import build_main_agent, new_thread_id
from agent.streaming import (
    TOOL_STATUS_MESSAGES,
    UNKNOWN_TOOL_STATUS,
    EmptyAssistantResponseError,
    StatusEvent,
    StreamEvent,
    TextEvent,
    classify_error,
    consume_stream_events,
    friendly_tool_status,
    stream_agent_turn,
)
from config.errors import (
    AUTH_MESSAGE,
    EMPTY_RESPONSE_MESSAGE,
    GENERIC_MESSAGE,
    INVALID_PLAN_MESSAGE,
    NETWORK_MESSAGE,
    RATE_LIMIT_MESSAGE,
    TOOL_PROBLEM_STATUS,
    PlanGenerationError,
)
from config.settings import ConfigurationError
from conftest import FakeStreamAgent, ScriptedChatModel, msg_chunk, updates_chunk
from tools import TOOLS


def _ai_update(content: str = "", *, tool_calls=None, message_id: str | None = "ai-1"):
    return updates_chunk(
        {
            "model": {
                "messages": [
                    AIMessage(
                        content=content,
                        tool_calls=tool_calls or [],
                        id=message_id,
                    )
                ]
            }
        }
    )


def _tool_update(content: str = "result", *, status: str = "success", call_id: str = "call_1"):
    return updates_chunk(
        {
            "tools": {
                "messages": [
                    ToolMessage(
                        content=content,
                        tool_call_id=call_id,
                        name="course_schedule",
                        status=status,
                    )
                ]
            }
        }
    )


# ------------------------------------------------------------- Call contract
def test_adapter_calls_stream_with_v2_modes_and_thread_config():
    agent = FakeStreamAgent([msg_chunk("Hello")])
    events = list(stream_agent_turn(agent, "Hi there", "thread-123"))
    assert events == [TextEvent("Hello")]
    assert len(agent.calls) == 1
    call = agent.calls[0]
    assert call["input"] == {"messages": [{"role": "user", "content": "Hi there"}]}
    assert call["config"] == {"configurable": {"thread_id": "thread-123"}}
    assert call["stream_mode"] == ["messages", "updates"]
    assert call["version"] == "v2"


def test_stream_event_is_frozen_and_helpers_set_kind():
    event = TextEvent("answer")
    status = StatusEvent("Checking your class schedule...")
    assert event.kind == "text" and event.text == "answer"
    assert status.kind == "status"
    with pytest.raises(FrozenInstanceError):
        event.text = "mutated"  # type: ignore[misc]


# --------------------------------------------------------------- Text deltas
def test_text_deltas_are_yielded_in_order_exactly():
    agent = FakeStreamAgent(
        [
            msg_chunk("Hello", chunk_id="c1"),
            msg_chunk(" ", chunk_id="c1"),
            msg_chunk("student", chunk_id="c1"),
            msg_chunk("!", chunk_id="c1"),
        ]
    )
    events = list(stream_agent_turn(agent, "hi", "t1"))
    assert all(event.kind == "text" for event in events)
    assert [event.text for event in events] == ["Hello", " ", "student", "!"]
    assert "".join(event.text for event in events) == "Hello student!"


def test_reasoning_and_tool_blocks_are_filtered_from_content_lists():
    agent = FakeStreamAgent(
        [
            msg_chunk(
                [
                    {"type": "thinking", "thinking": "private reasoning sk-hidden"},
                    {"type": "text", "text": "Visible "},
                    {"type": "tool_use", "id": "t1", "name": "course_schedule", "input": {"secret": "x"}},
                ]
            ),
            msg_chunk(
                [
                    {"type": "thinking", "thinking": "more private reasoning"},
                    {"type": "text_delta", "text": "answer"},
                    {"type": "output_text", "text": "!"},
                ]
            ),
        ]
    )
    events = list(stream_agent_turn(agent, "hi", "t1"))
    # Text blocks inside one chunk are concatenated into a single delta; all
    # non-text blocks are dropped.
    assert events == [TextEvent("Visible "), TextEvent("answer!")]
    joined = "".join(event.text for event in events)
    assert "reasoning" not in joined
    assert "tool_use" not in joined
    assert "course_schedule" not in joined
    assert "secret" not in joined


def test_tool_call_chunks_are_never_yielded_as_text_or_status():
    tool_chunk = AIMessageChunk(
        content="",
        id="tool-msg",
        tool_call_chunks=[
            {
                "name": "course_schedule",
                "args": '{"course_name": "Python"}',
                "id": "call_1",
                "index": 0,
                "type": "tool_call_chunk",
            }
        ],
    )
    tool_chunk_with_text = AIMessageChunk(
        content="Should not leak ",
        id="tool-msg-2",
        tool_call_chunks=[
            {
                "name": "study_hours",
                "args": '{"topics": 5, "hours_per_topic": 1.5}',
                "id": "call_2",
                "index": 0,
                "type": "tool_call_chunk",
            }
        ],
    )
    parsed_tool_call_chunk = AIMessageChunk(
        content="",
        id="tool-msg-3",
        tool_calls=[
            {
                "name": "quiz_question",
                "args": {"topic": "RAG", "difficulty": "easy"},
                "id": "call_3",
                "type": "tool_call",
            }
        ],
    )
    chunks = [
        {"type": "messages", "data": (tool_chunk, {"langgraph_node": "model"})},
        {"type": "messages", "data": (tool_chunk_with_text, {"langgraph_node": "model"})},
        {"type": "messages", "data": (parsed_tool_call_chunk, {"langgraph_node": "model"})},
        msg_chunk("Final answer"),
    ]
    events = list(stream_agent_turn(FakeStreamAgent(chunks), "hi", "t1"))
    assert events == [TextEvent("Final answer")]
    rendered = repr(events)
    for leaked in ("course_name", "Python", "study_hours", "hours_per_topic", "quiz_question", "Should not leak"):
        assert leaked not in rendered


def test_non_model_chunks_and_tool_messages_are_filtered():
    tool_message_chunk = {
        "type": "messages",
        "data": (
            ToolMessage(content="Python meets Monday", tool_call_id="call_1", name="course_schedule"),
            {"langgraph_node": "tools"},
        ),
    }
    chunks = [
        msg_chunk("tool node text", node="tools"),
        tool_message_chunk,
        msg_chunk("middleware text", node="SummarizationMiddleware.before_model"),
        msg_chunk("summarizer text", lc_source="summarization"),
        msg_chunk("tagged middleware text", tags=["middleware"]),
        msg_chunk("tagged summarization text", tags=("summarization",)),
        # A model-node chunk that is not an AIMessageChunk is filtered too.
        {"type": "messages", "data": (ToolMessage(content="hidden", tool_call_id="x"), {"langgraph_node": "model"})},
        msg_chunk("Visible answer"),
    ]
    events = list(stream_agent_turn(FakeStreamAgent(chunks), "hi", "t1"))
    assert events == [TextEvent("Visible answer")]


def test_only_whitespace_text_still_counts_as_empty_turn():
    agent = FakeStreamAgent([msg_chunk("   "), msg_chunk("\n\t")])
    with pytest.raises(EmptyAssistantResponseError) as excinfo:
        list(stream_agent_turn(agent, "hi", "t1"))
    assert str(excinfo.value) == EMPTY_RESPONSE_MESSAGE


# --------------------------------------------------------------- Status maps
def test_fixed_status_mapping_is_argument_free():
    assert TOOL_STATUS_MESSAGES == {
        "course_schedule": "Checking your class schedule...",
        "define_term": "Looking up the glossary...",
        "study_hours": "Calculating your study time...",
        "quiz_question": "Preparing a practice question...",
    }
    assert friendly_tool_status("course_schedule") == "Checking your class schedule..."
    assert friendly_tool_status("define_term") == "Looking up the glossary..."
    assert friendly_tool_status("study_hours") == "Calculating your study time..."
    assert friendly_tool_status("quiz_question") == "Preparing a practice question..."
    assert friendly_tool_status("unknown_tool") == UNKNOWN_TOOL_STATUS
    assert friendly_tool_status(None) == UNKNOWN_TOOL_STATUS
    assert friendly_tool_status(123) == UNKNOWN_TOOL_STATUS
    assert UNKNOWN_TOOL_STATUS == "Using a study tool..."


@pytest.mark.parametrize(
    "tool_name, expected_status",
    [
        ("course_schedule", "Checking your class schedule..."),
        ("define_term", "Looking up the glossary..."),
        ("study_hours", "Calculating your study time..."),
        ("quiz_question", "Preparing a practice question..."),
        ("unexpected_tool", "Using a study tool..."),
    ],
)
def test_completed_tool_calls_emit_friendly_status_without_arguments(
    tool_name, expected_status
):
    secret_args = {"course_name": "TopSecretCourseInput", "hours_per_topic": 9.8765}
    update = _ai_update(
        tool_calls=[
            {
                "name": tool_name,
                "args": secret_args,
                "id": f"call_{tool_name}",
                "type": "tool_call",
            }
        ],
        message_id="ai-tool",
    )
    events = list(stream_agent_turn(FakeStreamAgent([update, msg_chunk("Done")]), "hi", "t1"))
    assert events == [StatusEvent(expected_status), TextEvent("Done")]
    for event in events:
        assert "TopSecretCourseInput" not in event.text
        assert "9.8765" not in event.text
        assert tool_name not in event.text


def test_tool_status_is_deduplicated_by_call_id_across_updates():
    tool_calls = [
        {"name": "course_schedule", "args": {"course_name": "Python"}, "id": "call_1", "type": "tool_call"},
        {"name": "study_hours", "args": {"topics": 2, "hours_per_topic": 1}, "id": "call_2", "type": "tool_call"},
    ]
    first_update = _ai_update(tool_calls=tool_calls, message_id="ai-tool")
    duplicate_update = _ai_update(tool_calls=tool_calls, message_id="ai-tool")
    chunks = [first_update, duplicate_update, msg_chunk("Answer")]
    events = list(stream_agent_turn(FakeStreamAgent(chunks), "hi", "t1"))
    assert events == [
        StatusEvent("Checking your class schedule..."),
        StatusEvent("Calculating your study time..."),
        TextEvent("Answer"),
    ]


def test_tool_error_update_emits_problem_status_without_internal_error_text():
    error_update = _tool_update(
        content="Traceback: secret internal error sk-fake-123",
        status="error",
        call_id="call_err",
    )
    success_update = _tool_update(content="normal result", status="success", call_id="call_ok")
    duplicate_error = _tool_update(content="another internal error", status="error", call_id="call_err")
    chunks = [success_update, error_update, duplicate_error, msg_chunk("Handled safely.")]
    events = list(stream_agent_turn(FakeStreamAgent(chunks), "hi", "t1"))
    assert events == [StatusEvent(TOOL_PROBLEM_STATUS), TextEvent("Handled safely.")]
    rendered = " ".join(event.text for event in events)
    assert "secret internal error" not in rendered
    assert "Traceback" not in rendered
    assert "another internal error" not in rendered
    assert "normal result" not in rendered


# ------------------------------------------------------------ Fallback rules
def test_completed_update_text_is_not_duplicated_after_streamed_deltas():
    chunks = [
        msg_chunk("Hello ", chunk_id="ai-1"),
        msg_chunk("there.", chunk_id="ai-1"),
        _ai_update("Hello there.", message_id="ai-1"),
    ]
    events = list(stream_agent_turn(FakeStreamAgent(chunks), "hi", "t1"))
    assert events == [TextEvent("Hello "), TextEvent("there.")]
    assert "".join(event.text for event in events) == "Hello there."


def test_non_streaming_fallback_emits_completed_text_once():
    update = _ai_update("Complete but not streamed.", message_id="ai-complete")
    duplicate = _ai_update("Complete but not streamed.", message_id="ai-complete")
    events = list(stream_agent_turn(FakeStreamAgent([update, duplicate]), "hi", "t1"))
    assert events == [TextEvent("Complete but not streamed.")]


def test_non_streaming_fallback_emits_each_distinct_completed_message_once():
    first = _ai_update("First completed message.", message_id="ai-1")
    second = _ai_update("Second completed message.", message_id="ai-2")
    events = list(stream_agent_turn(FakeStreamAgent([first, second]), "hi", "t1"))
    assert events == [
        TextEvent("First completed message."),
        TextEvent("Second completed message."),
    ]


def test_mixed_streamed_step_then_fallback_step_in_tool_loop():
    tool_calls = [
        {"name": "study_hours", "args": {"topics": 5, "hours_per_topic": 1.5}, "id": "call_1", "type": "tool_call"}
    ]
    chunks = [
        # Step 1 streams text and also requests a tool call in the same update.
        msg_chunk("Let me calculate. ", chunk_id="ai-1"),
        _ai_update("Let me calculate. ", tool_calls=tool_calls, message_id="ai-1"),
        _tool_update("Estimated study time: 7.5 hours", status="success", call_id="call_1"),
        # Step 2 does not stream deltas; updates fallback supplies its text.
        _ai_update("You need 7.5 hours.", message_id="ai-2"),
    ]
    events = list(stream_agent_turn(FakeStreamAgent(chunks), "hi", "t1"))
    assert events == [
        TextEvent("Let me calculate. "),
        StatusEvent("Calculating your study time..."),
        TextEvent("You need 7.5 hours."),
    ]
    assert "".join(e.text for e in events if e.kind == "text") == (
        "Let me calculate. You need 7.5 hours."
    )


def test_update_messages_that_are_not_ai_messages_are_ignored_for_fallback():
    chunks = [
        updates_chunk(
            {
                "model": {
                    "messages": [
                        ToolMessage(content="should not be fallback text", tool_call_id="c1")
                    ]
                }
            }
        ),
        _ai_update("Real answer.", message_id="ai-1"),
    ]
    events = list(stream_agent_turn(FakeStreamAgent(chunks), "hi", "t1"))
    assert events == [TextEvent("Real answer.")]


def test_events_follow_chunk_order():
    chunks = [
        _ai_update(
            tool_calls=[
                {"name": "define_term", "args": {"term": "Agent"}, "id": "call_1", "type": "tool_call"}
            ],
            message_id="ai-tool",
        ),
        msg_chunk("First "),
        msg_chunk("second."),
        _ai_update("First second.", message_id="ai-final"),
    ]
    events = list(stream_agent_turn(FakeStreamAgent(chunks), "hi", "t1"))
    assert [e.kind for e in events] == ["status", "text", "text"]
    assert "".join(e.text for e in events if e.kind == "text") == "First second."


def test_adapter_ignores_non_mapping_and_malformed_chunks():
    chunks = [
        "not a chunk",
        None,
        {"type": "messages", "data": ("bad data",)},
        {"type": "updates", "data": []},
        msg_chunk("Still works"),
    ]
    events = list(stream_agent_turn(FakeStreamAgent(chunks), "hi", "t1"))
    assert events == [TextEvent("Still works")]


# ------------------------------------------------------------- Errors/empty
def test_provider_errors_propagate_unchanged_after_partial_text():
    error = RuntimeError("provider failure with fake key sk-fake-secret-123")
    agent = FakeStreamAgent([msg_chunk("Partial ")], error=error, error_after=0)
    iterator = stream_agent_turn(agent, "hi", "t1")
    assert next(iterator) == TextEvent("Partial ")
    with pytest.raises(RuntimeError) as excinfo:
        next(iterator)
    assert excinfo.value is error


@pytest.mark.parametrize(
    "chunks",
    [
        [],
        [_ai_update("", message_id="empty-1")],
        [_ai_update("", tool_calls=[{"name": "course_schedule", "args": {"course_name": "Python"}, "id": "c1", "type": "tool_call"}])],
        [msg_chunk("")],
        [msg_chunk([{"type": "thinking", "thinking": "only reasoning"}])],
    ],
)
def test_turn_without_visible_text_raises_empty_assistant_response(chunks):
    with pytest.raises(EmptyAssistantResponseError) as excinfo:
        list(stream_agent_turn(FakeStreamAgent(chunks), "hi", "t1"))
    assert str(excinfo.value) == EMPTY_RESPONSE_MESSAGE


# ------------------------------------------------------------- Real agent v2
def test_adapter_with_real_create_agent_tool_loop_and_streaming():
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                id="ai-tool",
                tool_calls=[
                    {
                        "name": "course_schedule",
                        "args": {"course_name": "Python"},
                        "id": "call_schedule",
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
    agent = build_main_agent(model, TOOLS, InMemorySaver(), [])
    thread_id = new_thread_id()
    events = list(stream_agent_turn(agent, "When is my Python class?", thread_id))

    statuses = [e.text for e in events if e.kind == "status"]
    texts = [e.text for e in events if e.kind == "text"]
    assert statuses == ["Checking your class schedule..."]
    assert len(texts) >= 2  # real create_agent stream yields multiple model deltas
    final_text = "Your Python class meets Monday and Wednesday, 7:00 PM–9:00 PM."
    assert "".join(texts) == final_text
    # The raw tool result (a ToolMessage in the stream) is not emitted; the
    # final answer is the assistant's own wording.
    assert "Python meets Monday and Wednesday, 7:00 PM–9:00 PM." not in statuses
    assert final_text not in statuses
    assert "Checking your class schedule..." not in final_text


def test_adapter_with_real_agent_non_streaming_fallback_is_not_needed_for_scripted_stream():
    # ScriptedChatModel has no tool calls and streams multiple chunks; the final
    # update must not duplicate the text.
    model = ScriptedChatModel(responses=[AIMessage(content="General answer.", id="ai-1")])
    agent = build_main_agent(model, TOOLS, InMemorySaver(), [])
    events = list(stream_agent_turn(agent, "Explain agents.", new_thread_id()))
    text_events = [e for e in events if e.kind == "text"]
    assert len(text_events) >= 2
    assert "".join(e.text for e in text_events) == "General answer."
    assert all(e.kind == "text" for e in events)


# ------------------------------------------------------------------ Consumer
def test_consumer_progressively_accumulates_text_and_separates_statuses():
    events = [
        StatusEvent("Checking your class schedule..."),
        TextEvent("Python "),
        StatusEvent("Calculating your study time..."),
        TextEvent("meets "),
        TextEvent("Monday."),
    ]
    text_updates: list[str] = []
    status_updates: list[str] = []
    final = consume_stream_events(
        iter(events),
        on_text=text_updates.append,
        on_status=status_updates.append,
    )
    assert final == "Python meets Monday."
    assert text_updates == ["Python ", "Python meets ", "Python meets Monday."]
    assert len(text_updates) >= 2
    assert status_updates == [
        "Checking your class schedule...",
        "Calculating your study time...",
    ]
    for status_text in status_updates:
        assert status_text not in final
    assert final == "".join(event.text for event in events if event.kind == "text")


def test_consumer_without_status_callback_and_empty_stream():
    text_updates: list[str] = []
    final = consume_stream_events(
        [TextEvent("Only text.")], on_text=text_updates.append, on_status=None
    )
    assert final == "Only text."
    assert text_updates == ["Only text."]
    assert consume_stream_events([], on_text=lambda _: None) == ""


# ------------------------------------------------------------ Error classifier
class AuthenticationError(Exception):
    status_code = 401


class PermissionDeniedError(Exception):
    status_code = 403


class RateLimitError(Exception):
    status_code = 429


class ResourceExhaustedError(Exception):
    pass


class APITimeoutError(Exception):
    pass


class APIConnectionError(Exception):
    pass


class InternalServerError(Exception):
    status_code = 500


class BadRequestError(Exception):
    status_code = 400


@pytest.mark.parametrize(
    "error, category, expected_message",
    [
        (AuthenticationError("bad key sk-fake-secret-12345"), "auth", AUTH_MESSAGE),
        (PermissionDeniedError("forbidden sk-fake-secret-12345"), "auth", AUTH_MESSAGE),
        (RateLimitError("quota exceeded sk-fake-secret-12345"), "rate_limit", RATE_LIMIT_MESSAGE),
        (ResourceExhaustedError("resource exhausted sk-fake-secret-12345"), "rate_limit", RATE_LIMIT_MESSAGE),
        (APITimeoutError("timeout sk-fake-secret-12345"), "timeout_network", NETWORK_MESSAGE),
        (APIConnectionError("connection sk-fake-secret-12345"), "timeout_network", NETWORK_MESSAGE),
        (InternalServerError("server error sk-fake-secret-12345"), "timeout_network", NETWORK_MESSAGE),
        (TimeoutError("timed out sk-fake-secret-12345"), "timeout_network", NETWORK_MESSAGE),
        (BadRequestError("bad request sk-fake-secret-12345"), "generic", GENERIC_MESSAGE),
        (RuntimeError("boom sk-fake-secret-12345"), "generic", GENERIC_MESSAGE),
    ],
)
def test_error_classifier_maps_to_safe_messages_without_raw_text(
    error, category, expected_message
):
    safe = classify_error(error)
    assert safe.category == category
    assert safe.message == expected_message
    assert "sk-fake-secret-12345" not in safe.message
    assert "sk-fake-secret-12345" not in repr(safe)
    assert "sk-fake-secret-12345" not in str(safe)


def test_error_classifier_handles_domain_errors():
    config_error = ConfigurationError(
        "Configuration for Google Gemini is incomplete: GEMINI_MODEL is missing.",
        variables=("GEMINI_MODEL",),
    )
    safe = classify_error(config_error)
    assert safe.category == "config"
    assert "GEMINI_MODEL" in safe.message

    plan_error = PlanGenerationError(INVALID_PLAN_MESSAGE, category="invalid_output")
    safe_plan = classify_error(plan_error)
    assert safe_plan.category == "invalid_output"
    assert safe_plan.message == INVALID_PLAN_MESSAGE

    empty = classify_error(EmptyAssistantResponseError())
    assert empty.category == "empty_response"
    assert empty.message == EMPTY_RESPONSE_MESSAGE


def test_error_classifier_reads_status_from_response_object():
    class SDKError(Exception):
        def __init__(self, message):
            super().__init__(message)
            self.response = type("Response", (), {"status_code": 429})()

    safe = classify_error(SDKError("too many requests sk-fake-secret-12345"))
    assert safe.category == "rate_limit"
    assert safe.message == RATE_LIMIT_MESSAGE
    assert "sk-fake-secret-12345" not in safe.message
