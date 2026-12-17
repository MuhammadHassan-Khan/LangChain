"""High-level provider resource builder used by the UI.

One call resolves the selected provider's configuration, creates its main,
summarizer, and planner chat models, attaches the official summarization
middleware to the main agent, and builds a stateless planner agent. A
checkpointer supplied by the caller is reused so conversation history survives
Streamlit reruns; caching itself lives at the UI boundary.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from agent.main_agent import (
    build_main_agent,
    build_summarization_middleware,
    create_checkpointer,
)
from agent.model_factory import create_chat_model
from agent.planner_agent import build_planner_agent
from config.settings import (
    ProviderConfig,
    Settings,
    get_provider_config,
    get_provider_spec,
)
from tools import TOOLS


@dataclass(frozen=True)
class ProviderResources:
    """Everything the UI needs to run chat and planning for one provider."""

    provider: str
    provider_label: str
    model: str
    summarizer_model: str
    main_agent: CompiledStateGraph
    planner_agent: CompiledStateGraph
    checkpointer: InMemorySaver


def build_provider_resources(
    provider: str,
    settings: Settings,
    *,
    environ: Mapping[str, str] | None = None,
    checkpointer: InMemorySaver | None = None,
    model_factory: Callable[..., BaseChatModel] = create_chat_model,
) -> ProviderResources:
    """Build the main/planner agents and models for one selected provider.

    Only the selected provider's environment variables are read. The same
    provider configuration (including credentials) is used for the main,
    summarizer, and planner models; the planner remains stateless.
    """

    config: ProviderConfig = get_provider_config(provider, environ)
    spec = get_provider_spec(config.provider)
    shared_checkpointer = checkpointer if checkpointer is not None else create_checkpointer()

    main_model = model_factory(config)
    summarizer_model = model_factory(config, model=config.summarizer_model)
    planner_model = model_factory(config)

    middleware = build_summarization_middleware(
        config,
        settings,
        model_factory,
        summarizer_model=summarizer_model,
    )
    main_agent = build_main_agent(
        model=main_model,
        tools=TOOLS,
        checkpointer=shared_checkpointer,
        middleware=[middleware],
    )
    planner_agent = build_planner_agent(model=planner_model)

    return ProviderResources(
        provider=config.provider,
        provider_label=spec.label,
        model=config.model,
        summarizer_model=config.summarizer_model,
        main_agent=main_agent,
        planner_agent=planner_agent,
        checkpointer=shared_checkpointer,
    )


__all__ = ["ProviderResources", "build_provider_resources"]
