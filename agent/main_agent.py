"""Main teaching-agent assembly and conversation resource helpers.

``build_main_agent`` wires a model, the four local tools, the canonical system
prompt, the official ``SummarizationMiddleware``, and a LangGraph checkpointer
through LangChain's real ``create_agent``. The builder receives model and
middleware instances so it stays provider-independent and testable offline.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from agent.model_factory import create_chat_model
from agent.prompts import MAIN_SYSTEM_PROMPT, SUMMARY_PROMPT
from config.settings import ProviderConfig, Settings


def build_main_agent(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    checkpointer: InMemorySaver,
    middleware: Sequence[Any] | None,
) -> CompiledStateGraph:
    """Build the real LangChain agent graph for teaching chat.

    ``create_agent`` constructs the model/tool loop using the supplied model,
    registers only the provided tools, injects the canonical prompt as the
    system message, attaches middleware (official summarization), and stores
    conversation state per ``thread_id`` in the checkpointer.
    """

    return create_agent(
        model=model,
        tools=list(tools),
        system_prompt=MAIN_SYSTEM_PROMPT,
        middleware=list(middleware or []),
        checkpointer=checkpointer,
    )


def create_checkpointer() -> InMemorySaver:
    """Create a temporary in-process LangGraph checkpointer."""

    return InMemorySaver()


def new_thread_id() -> str:
    """Return a fresh UUID4 string identifying one isolated conversation."""

    return str(uuid.uuid4())


def thread_config(thread_id: str) -> dict[str, dict[str, str]]:
    """Return the LangGraph config dict used by invoke/stream for a thread."""

    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ValueError("thread_id must be a non-empty string.")
    return {"configurable": {"thread_id": thread_id}}


def build_summarization_middleware(
    provider_config: ProviderConfig,
    settings: Settings,
    model_factory: Callable[..., BaseChatModel] = create_chat_model,
    *,
    summarizer_model: BaseChatModel | None = None,
) -> SummarizationMiddleware:
    """Construct LangChain's official ``SummarizationMiddleware``.

    The middleware triggers when either configured threshold is reached (OR
    semantics across the trigger list), keeps the most recent messages, and
    uses the fact-preserving ``SUMMARY_PROMPT``. The summarizer model uses the
    active provider's dedicated summarizer model when configured, otherwise its
    main model.
    """

    model = (
        summarizer_model
        if summarizer_model is not None
        else model_factory(provider_config, model=provider_config.summarizer_model)
    )
    return SummarizationMiddleware(
        model=model,
        trigger=[
            ("tokens", settings.summarization_trigger_tokens),
            ("messages", settings.summarization_trigger_messages),
        ],
        keep=("messages", settings.summarization_keep_messages),
        summary_prompt=SUMMARY_PROMPT,
    )


__all__ = [
    "build_main_agent",
    "build_summarization_middleware",
    "create_checkpointer",
    "new_thread_id",
    "thread_config",
]
