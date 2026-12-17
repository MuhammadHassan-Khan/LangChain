"""Shared offline test helpers: scripted chat models, fake agents, app fixtures.

The scripted models implement the small slice of the LangChain chat-model
interface used by ``create_agent`` so tests exercise the real agent graph,
tool loop, checkpointer, middleware, streaming, and structured output without
network calls.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field

import config.settings as settings_module


def _split_text_exact(text: str) -> list[str]:
    """Split text into word/whitespace pieces whose concatenation is exact."""

    return [piece for piece in re.split(r"(\s+)", text) if piece]


class ScriptedChatModel(BaseChatModel):
    """Returns pre-scripted AIMessages in order, streaming text/tool chunks.

    It implements ``bind_tools`` by recording offered tool names and returning
    itself, which is enough for ``create_agent`` and ``ToolStrategy`` structured
    output. Tests inspect ``seen_messages`` to verify what context reached the
    model and ``bound_tool_names`` to verify tool registration.
    """

    responses: list[AIMessage]
    index: int = 0
    seen_messages: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tool_names: list[str] = Field(default_factory=list)
    bind_calls: list[dict[str, Any]] = Field(default_factory=list)
    fail_with: str | None = None

    @property
    def _llm_type(self) -> str:
        return "scripted-chat-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        names: list[str] = []
        for item in tools:
            name = getattr(item, "name", None)
            if name is None and isinstance(item, dict):
                name = item.get("name") or item.get("title")
            names.append(str(name) if name is not None else type(item).__name__)
        self.bound_tool_names = names
        self.bind_calls.append({"tools": names, "kwargs": dict(kwargs)})
        return self

    def _next_message(self, messages: list[BaseMessage]) -> AIMessage:
        self.seen_messages.append(list(messages))
        if self.fail_with is not None:
            raise RuntimeError(f"scripted failure: {self.fail_with}")
        if not self.responses:
            raise RuntimeError("ScriptedChatModel has no responses left.")
        response = self.responses[min(self.index, len(self.responses) - 1)]
        if self.index < len(self.responses) - 1:
            self.index += 1
        return response

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        message = self._next_message(messages)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        message = self._next_message(messages)
        content = message.content if isinstance(message.content, str) else ""
        yielded = False
        if content:
            for piece in _split_text_exact(content):
                yielded = True
                yield ChatGenerationChunk(
                    message=AIMessageChunk(content=piece, id=message.id)
                )
        for index, tool_call in enumerate(message.tool_calls or []):
            yielded = True
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    id=message.id,
                    tool_call_chunks=[
                        {
                            "name": tool_call["name"],
                            "args": json.dumps(tool_call.get("args", {})),
                            "id": tool_call.get("id"),
                            "index": index,
                            "type": "tool_call_chunk",
                        }
                    ],
                )
            )
        if not yielded:
            # An empty message still needs a generation so LangChain's stream
            # aggregation returns an (empty) AIMessage rather than raising.
            yield ChatGenerationChunk(message=AIMessageChunk(content="", id=message.id))


class HistoryAwareChatModel(BaseChatModel):
    """Offline stand-in that answers from checkpoint history in ``messages``.

    This proves the agent passes prior turns back to the model for the same
    thread and that a different thread receives no prior history.
    """

    seen_messages: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "history-aware-fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "HistoryAwareChatModel":
        return self

    def _reply(self, messages: list[BaseMessage]) -> AIMessage:
        self.seen_messages.append(list(messages))
        human_texts = [
            message.content if isinstance(message.content, str) else ""
            for message in messages
            if isinstance(message, HumanMessage)
        ]
        last = human_texts[-1].casefold() if human_texts else ""
        if "my name is" in last:
            match = re.search(r"my name is\s+([A-Za-z][A-Za-z'-]*)", human_texts[-1], re.I)
            name = match.group(1) if match else "friend"
            return AIMessage(content=f"Nice to meet you, {name}.")
        if "what is my name" in last or "what did i tell you my name was" in last:
            for text in human_texts[:-1]:
                match = re.search(r"my name is\s+([A-Za-z][A-Za-z'-]*)", text, re.I)
                if match:
                    return AIMessage(content=f"Your name is {match.group(1)}.")
            return AIMessage(content="I don't know your name yet. You haven't told me in this conversation.")
        return AIMessage(content="Okay, noted.")

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._reply(messages))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        message = self._reply(messages)
        for piece in _split_text_exact(str(message.content)):
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece, id=message.id))


def msg_chunk(
    content: Any,
    *,
    node: str = "model",
    chunk_id: str | None = None,
    tags: Any = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build a v2 ``messages`` stream chunk with observed ``(chunk, metadata)`` shape."""

    chunk = AIMessageChunk(content=content, id=chunk_id)
    metadata: dict[str, Any] = {
        "langgraph_node": node,
        "langgraph_step": 1,
        "langgraph_checkpoint_ns": f"{node}:test",
    }
    if tags is not None:
        metadata["tags"] = tags
    metadata.update(extra)
    return {"type": "messages", "data": (chunk, metadata)}


def updates_chunk(data: dict[str, Any]) -> dict[str, Any]:
    """Build a v2 ``updates`` stream chunk."""

    return {"type": "updates", "data": data}


class FakeStreamAgent:
    """Minimal agent recorder for adapter and UI tests (no LLM involved)."""

    def __init__(
        self,
        chunks: list[Any] | None = None,
        *,
        error: Exception | None = None,
        error_after: int | None = None,
    ) -> None:
        self.chunks = list(chunks or [])
        self.error = error
        self.error_after = error_after
        self.calls: list[dict[str, Any]] = []

    def stream(
        self,
        input_data: Any,
        *,
        config: Any = None,
        stream_mode: Any = None,
        version: Any = None,
    ) -> Iterator[Any]:
        self.calls.append(
            {
                "input": input_data,
                "config": config,
                "stream_mode": stream_mode,
                "version": version,
            }
        )
        for index, chunk in enumerate(self.chunks):
            yield chunk
            if self.error is not None and self.error_after == index:
                raise self.error
        if self.error is not None and self.error_after is None:
            raise self.error


class FakePlannerAgent:
    """Planner stand-in returning a configured result or raising an exception."""

    def __init__(self, result: Any = None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[Any] = []

    def invoke(self, input_data: Any) -> Any:
        self.calls.append(input_data)
        if self.error is not None:
            raise self.error
        return self.result


@pytest.fixture
def clean_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove all provider/settings env vars and block local .env loading."""

    for name in (
        "MODEL_PROVIDER",
        "GEMINI_MODEL",
        "OPENAI_MODEL",
        "ANTHROPIC_MODEL",
        "GEMINI_SUMMARIZER_MODEL",
        "OPENAI_SUMMARIZER_MODEL",
        "ANTHROPIC_SUMMARIZER_MODEL",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "SUMMARIZATION_TRIGGER_TOKENS",
        "SUMMARIZATION_TRIGGER_MESSAGES",
        "SUMMARIZATION_KEEP_MESSAGES",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(settings_module, "load_local_env", lambda *a, **k: False)


@pytest.fixture(autouse=True)
def _clear_streamlit_caches():
    """Prevent st.cache_resource entries from leaking between AppTest tests."""

    try:
        import streamlit as st

        st.cache_resource.clear()
    except Exception:  # pragma: no cover
        pass
    yield
    try:
        import streamlit as st

        st.cache_resource.clear()
    except Exception:  # pragma: no cover
        pass
