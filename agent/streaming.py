"""Streaming adapter that turns raw LangGraph v2 chunks into safe UI events.

LangGraph's ``agent.stream(..., stream_mode=["messages", "updates"],
version="v2")`` emits two complementary event streams:

* ``messages`` chunks contain ``(message_chunk, metadata)`` pairs from model
  calls and tool results. Only assistant text chunks from the agent's own
  ``model`` node are forwarded; tool-call arguments, tool messages, reasoning
  blocks, and middleware/summarizer calls are filtered out.
* ``updates`` events contain completed node updates. They are used to emit one
  friendly, argument-free status per tool call and to recover the final answer
  once when a model does not stream text deltas.

The UI and tests depend only on :class:`StreamEvent` text/status events, never
on raw LangChain chunk structures.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from config.errors import (
    TOOL_PROBLEM_STATUS,
    EmptyAssistantResponseError,
    SafeError,
    classify_error,
)

# Fixed, argument-free status labels so internal tool payloads never reach the UI.
TOOL_STATUS_MESSAGES: dict[str, str] = {
    "course_schedule": "Checking your class schedule...",
    "define_term": "Looking up the glossary...",
    "study_hours": "Calculating your study time...",
    "quiz_question": "Preparing a practice question...",
}
UNKNOWN_TOOL_STATUS = "Using a study tool..."


@dataclass(frozen=True)
class StreamEvent:
    """One safe UI event: answer text or an ephemeral progress status."""

    kind: Literal["text", "status"]
    text: str


def TextEvent(text: str) -> StreamEvent:  # noqa: N802 - constructor-style helper
    """Create a text-delta event (answer text only)."""

    return StreamEvent(kind="text", text=text)


def StatusEvent(text: str) -> StreamEvent:  # noqa: N802 - constructor-style helper
    """Create an ephemeral status event (never part of the saved answer)."""

    return StreamEvent(kind="status", text=text)


def friendly_tool_status(tool_name: object) -> str:
    """Map a tool name to its fixed friendly status text."""

    if isinstance(tool_name, str):
        return TOOL_STATUS_MESSAGES.get(tool_name, UNKNOWN_TOOL_STATUS)
    return UNKNOWN_TOOL_STATUS


def _extract_text_content(content: Any) -> str:
    """Extract only visible text from a message content value.

    Supports plain strings and provider content-block lists. Reasoning/thinking
    and tool-call blocks are ignored; text blocks of type ``text``,
    ``text_delta``, or ``output_text`` are concatenated in order.
    """

    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, Mapping):
            block_type = block.get("type")
            if block_type in {"text", "text_delta", "output_text"}:
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
    return "".join(parts)


def _is_agent_model_chunk(token: Any, metadata: Any) -> bool:
    """Return True only for assistant model text chunks from the agent node."""

    if not isinstance(token, AIMessageChunk):
        return False
    if not isinstance(metadata, Mapping):
        return False
    if metadata.get("langgraph_node") != "model":
        return False
    # Middleware/summarizer model calls are tagged or emitted by a different
    # node. Guard both signals defensively.
    if metadata.get("lc_source") == "summarization":
        return False
    tags = metadata.get("tags")
    if isinstance(tags, (list, tuple, set)):
        lowered = {str(tag).lower() for tag in tags}
        if lowered & {"middleware", "summarization"}:
            return False
    return True


def _messages_from_update(update: Any) -> list[Any]:
    if not isinstance(update, Mapping):
        return []
    messages = update.get("messages", [])
    if isinstance(messages, (list, tuple)):
        return list(messages)
    return [messages]


def stream_agent_turn(
    agent: Any, message: str, thread_id: str
) -> Iterator[StreamEvent]:
    """Stream one chat turn and yield safe ``text`` / ``status`` events.

    ``agent`` is any object with a compatible ``stream`` method (the real
    ``create_agent`` graph in production). Only the new user message is sent;
    prior conversation context comes from the checkpointer for ``thread_id``.

    Provider exceptions are not caught here; the caller maps them with
    :func:`classify_error`. A turn that completes with no assistant text raises
    :class:`EmptyAssistantResponseError`.
    """

    chunks = agent.stream(
        {"messages": [{"role": "user", "content": message}]},
        config={"configurable": {"thread_id": thread_id}},
        stream_mode=["messages", "updates"],
        version="v2",
    )

    text_parts: list[str] = []
    saw_text_delta_this_step = False
    seen_tool_call_ids: set[str] = set()
    seen_tool_error_ids: set[str] = set()
    emitted_completed_ids: set[str] = set()

    for chunk in chunks:
        if not isinstance(chunk, Mapping):
            continue
        chunk_type = chunk.get("type")
        data = chunk.get("data")

        if chunk_type == "messages":
            if not isinstance(data, (tuple, list)) or len(data) != 2:
                continue
            token, metadata = data
            if not _is_agent_model_chunk(token, metadata):
                continue
            # Tool-call chunks contain arguments or an empty content field;
            # never forward them as answer text.
            if getattr(token, "tool_call_chunks", None) or getattr(token, "tool_calls", None):
                continue
            text = _extract_text_content(token.content)
            if not text:
                continue
            saw_text_delta_this_step = True
            text_parts.append(text)
            yield TextEvent(text)

        elif chunk_type == "updates":
            if not isinstance(data, Mapping):
                continue

            model_update = data.get("model")
            if isinstance(model_update, Mapping):
                messages = _messages_from_update(model_update)
                processed_ai_message = False
                for completed in messages:
                    if not isinstance(completed, AIMessage):
                        continue
                    processed_ai_message = True

                    # Completed tool calls: one argument-free status per call id.
                    for tool_call in getattr(completed, "tool_calls", None) or []:
                        if not isinstance(tool_call, Mapping):
                            continue
                        call_id = tool_call.get("id")
                        tool_name = tool_call.get("name", "")
                        key = (
                            str(call_id)
                            if call_id
                            else f"unnamed:{tool_name}:{len(seen_tool_call_ids)}"
                        )
                        if key in seen_tool_call_ids:
                            continue
                        seen_tool_call_ids.add(key)
                        yield StatusEvent(friendly_tool_status(tool_name))

                    # Fallback for non-streaming models: yield completed text
                    # only if this step produced no text deltas.
                    completed_text = _extract_text_content(completed.content)
                    if completed_text and not saw_text_delta_this_step:
                        message_id = getattr(completed, "id", None)
                        dedupe_key = str(message_id) if message_id else None
                        if dedupe_key is None or dedupe_key not in emitted_completed_ids:
                            if dedupe_key is not None:
                                emitted_completed_ids.add(dedupe_key)
                            text_parts.append(completed_text)
                            yield TextEvent(completed_text)
                if processed_ai_message:
                    saw_text_delta_this_step = False

            tools_update = data.get("tools")
            if isinstance(tools_update, Mapping):
                for tool_message in _messages_from_update(tools_update):
                    if not isinstance(tool_message, ToolMessage):
                        continue
                    if getattr(tool_message, "status", "success") == "success":
                        continue
                    key = str(getattr(tool_message, "tool_call_id", None) or len(seen_tool_error_ids))
                    if key in seen_tool_error_ids:
                        continue
                    seen_tool_error_ids.add(key)
                    yield StatusEvent(TOOL_PROBLEM_STATUS)

    if not "".join(text_parts).strip():
        raise EmptyAssistantResponseError()


def consume_stream_events(
    events: Iterable[StreamEvent],
    on_text: Callable[[str], None],
    on_status: Callable[[str], None] | None = None,
) -> str:
    """Consume stream events, invoking callbacks, and return the final text.

    ``on_text`` receives the accumulated markdown after every text delta so a
    UI placeholder can be updated progressively. ``on_status`` receives
    ephemeral progress statuses separately and they never enter the returned
    final answer.
    """

    parts: list[str] = []
    for event in events:
        if event.kind == "text":
            parts.append(event.text)
            on_text("".join(parts))
        elif event.kind == "status" and on_status is not None:
            on_status(event.text)
    return "".join(parts)


__all__ = [
    "SafeError",
    "StatusEvent",
    "StreamEvent",
    "TOOL_STATUS_MESSAGES",
    "TextEvent",
    "UNKNOWN_TOOL_STATUS",
    "classify_error",
    "consume_stream_events",
    "friendly_tool_status",
    "stream_agent_turn",
]
