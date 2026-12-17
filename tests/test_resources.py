"""Tests for cached-safe provider resource assembly and middleware wiring."""

from __future__ import annotations

import pytest
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

import agent.main_agent as main_agent_module
import agent.planner_agent as planner_agent_module
from agent.main_agent import build_main_agent, build_summarization_middleware
from agent.model_factory import create_chat_model
from agent.planner_agent import build_planner_agent
from agent.prompts import MAIN_SYSTEM_PROMPT, PLANNER_SYSTEM_PROMPT, SUMMARY_PROMPT
from agent.resources import build_provider_resources
from config.settings import (
    ConfigurationError,
    PROVIDER_SPECS,
    Settings,
    get_provider_config,
)
from conftest import ScriptedChatModel
from schemas.study_plan import StudyPlan
from tools import TOOLS
from tools.study_tool import study_hours


def _settings(**overrides) -> Settings:
    data = {
        "default_provider": "google",
        "summarization_trigger_tokens": 100000,
        "summarization_trigger_messages": 6,
        "summarization_keep_messages": 2,
    }
    data.update(overrides)
    return Settings(**data)


def _provider_env(provider: str, *, dedicated_summarizer: bool = False) -> dict[str, str]:
    spec = PROVIDER_SPECS[provider]
    env = {
        "MODEL_PROVIDER": provider,
        spec.model_env: f"{provider}-main-model",
        spec.api_key_env: f"fake-{provider}-secret",
    }
    if dedicated_summarizer:
        env[spec.summarizer_env] = f"{provider}-summary-model"
    return env


@pytest.mark.parametrize("provider", ["google", "openai", "anthropic"])
def test_resource_builder_wires_models_middleware_and_stateless_planner(
    monkeypatch, provider
):
    main_calls: list[dict] = []
    planner_calls: list[dict] = []

    def spy_main_create_agent(**kwargs):
        main_calls.append(kwargs)
        return "MAIN_AGENT_SENTINEL"

    def spy_planner_create_agent(**kwargs):
        planner_calls.append(kwargs)
        return "PLANNER_AGENT_SENTINEL"

    monkeypatch.setattr(main_agent_module, "create_agent", spy_main_create_agent)
    monkeypatch.setattr(planner_agent_module, "create_agent", spy_planner_create_agent)

    env = _provider_env(provider, dedicated_summarizer=True)
    config = get_provider_config(provider, env)
    factory_calls: list[tuple[str, str | None]] = []
    fake_models: list[object] = []

    def fake_factory(cfg, model=None):
        factory_calls.append((cfg.provider, model))
        model_obj = ScriptedChatModel(responses=[AIMessage(content="ok")])
        fake_models.append(model_obj)
        return model_obj

    checkpointer = InMemorySaver()
    resources = build_provider_resources(
        provider,
        _settings(),
        environ=env,
        checkpointer=checkpointer,
        model_factory=fake_factory,  # type: ignore[arg-type]
    )

    spec = PROVIDER_SPECS[provider]
    assert resources.provider == provider
    assert resources.provider_label == spec.label
    assert resources.model == config.model
    assert resources.summarizer_model == f"{provider}-summary-model"
    assert resources.checkpointer is checkpointer
    assert resources.main_agent == "MAIN_AGENT_SENTINEL"
    assert resources.planner_agent == "PLANNER_AGENT_SENTINEL"

    # Three provider-specific model instances: main, dedicated summarizer, planner.
    assert factory_calls == [
        (provider, None),
        (provider, f"{provider}-summary-model"),
        (provider, None),
    ]
    main_model, summarizer_model, planner_model = fake_models

    assert len(main_calls) == 1
    main_kwargs = main_calls[0]
    assert main_kwargs["model"] is main_model
    assert main_kwargs["tools"] == list(TOOLS)
    assert [tool.name for tool in main_kwargs["tools"]] == [
        "course_schedule",
        "define_term",
        "study_hours",
        "quiz_question",
    ]
    assert main_kwargs["system_prompt"] == MAIN_SYSTEM_PROMPT
    assert main_kwargs["checkpointer"] is checkpointer
    middleware = main_kwargs["middleware"]
    assert len(middleware) == 1
    assert isinstance(middleware[0], SummarizationMiddleware)
    assert middleware[0].model is summarizer_model
    assert middleware[0].trigger == [("tokens", 100000), ("messages", 6)]
    assert middleware[0].keep == ("messages", 2)
    assert middleware[0].summary_prompt == SUMMARY_PROMPT

    assert len(planner_calls) == 1
    planner_kwargs = planner_calls[0]
    assert planner_kwargs["model"] is planner_model
    assert planner_kwargs["tools"] == [study_hours]
    assert planner_kwargs["system_prompt"] == PLANNER_SYSTEM_PROMPT
    assert planner_kwargs["response_format"] is StudyPlan
    assert "checkpointer" not in planner_kwargs
    assert "middleware" not in planner_kwargs
    # Planner and main use separate model instances.
    assert planner_model is not main_model
    # A dedicated summarizer instance distinct from main/planner.
    assert summarizer_model is not main_model
    assert summarizer_model is not planner_model


def test_resource_builder_reuses_supplied_checkpointer_across_calls(monkeypatch):
    from types import SimpleNamespace

    env = _provider_env("google")
    checkpointer = InMemorySaver()

    def factory(cfg, model=None):
        return ScriptedChatModel(responses=[AIMessage(content="ok")])

    monkeypatch.setattr(
        main_agent_module,
        "create_agent",
        lambda **kwargs: SimpleNamespace(kwargs=kwargs),
    )
    monkeypatch.setattr(
        planner_agent_module,
        "create_agent",
        lambda **kwargs: SimpleNamespace(kwargs=kwargs),
    )
    first = build_provider_resources(
        "google", _settings(), environ=env, checkpointer=checkpointer, model_factory=factory
    )
    second = build_provider_resources(
        "google", _settings(), environ=env, checkpointer=checkpointer, model_factory=factory
    )

    assert first.checkpointer is checkpointer
    assert second.checkpointer is checkpointer
    assert first.main_agent.kwargs["checkpointer"] is checkpointer
    assert second.main_agent.kwargs["checkpointer"] is checkpointer
    assert first.planner_agent.kwargs.get("checkpointer") is None


def test_resource_builder_creates_in_memory_saver_when_none_supplied(monkeypatch):
    main_kwargs: list[dict] = []
    planner_kwargs: list[dict] = []
    monkeypatch.setattr(
        main_agent_module,
        "create_agent",
        lambda **kwargs: main_kwargs.append(kwargs) or "MAIN",
    )
    monkeypatch.setattr(
        planner_agent_module,
        "create_agent",
        lambda **kwargs: planner_kwargs.append(kwargs) or "PLANNER",
    )
    resources = build_provider_resources(
        "google",
        _settings(),
        environ=_provider_env("google"),
        model_factory=lambda cfg, model=None: ScriptedChatModel(
            responses=[AIMessage(content="ok")]
        ),
    )
    assert isinstance(resources.checkpointer, InMemorySaver)
    assert main_kwargs[0]["checkpointer"] is resources.checkpointer
    assert "checkpointer" not in planner_kwargs[0]


def test_resource_builder_requires_only_selected_provider_env():
    env = _provider_env("openai")
    # No Google or Anthropic variables are present.
    assert "GEMINI_MODEL" not in env
    assert "ANTHROPIC_API_KEY" not in env
    captured: list[tuple[str, str | None]] = []

    def factory(cfg, model=None):
        captured.append((cfg.provider, model))
        return ScriptedChatModel(responses=[AIMessage(content="ok")])

    resources = build_provider_resources(
        "openai", _settings(), environ=env, model_factory=factory
    )
    assert resources.provider == "openai"
    assert resources.provider_label == "OpenAI"
    assert resources.model == "openai-main-model"
    assert resources.summarizer_model == "openai-main-model"
    assert captured == [("openai", None), ("openai", "openai-main-model"), ("openai", None)]


def test_resource_builder_missing_config_raises_before_creating_models():
    calls: list[object] = []

    def factory(cfg, model=None):
        calls.append(cfg)
        return ScriptedChatModel(responses=[AIMessage(content="ok")])

    with pytest.raises(ConfigurationError) as excinfo:
        build_provider_resources(
            "google", _settings(), environ={}, model_factory=factory
        )
    assert "GEMINI_MODEL" in str(excinfo.value)
    assert "GOOGLE_API_KEY" in str(excinfo.value)
    assert calls == []


def test_main_and_planner_builders_with_real_create_agent():
    checkpointer = InMemorySaver()
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "study_hours",
                        "args": {"topics": 5, "hours_per_topic": 1.5},
                        "id": "call_hours",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="You need 7.5 hours in total."),
        ]
    )
    agent = build_main_agent(model, TOOLS, checkpointer, [])
    assert agent.checkpointer is checkpointer
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "I have five topics and 1.5 hours per topic. How much time do I need?",
                }
            ]
        },
        config={"configurable": {"thread_id": "wiring-check"}},
    )
    tool_messages = [m for m in result["messages"] if getattr(m, "type", None) == "tool"]
    assert tool_messages and "7.5 hours" in str(tool_messages[0].content)
    assert result["messages"][-1].content == "You need 7.5 hours in total."

    planner = build_planner_agent(ScriptedChatModel(responses=[AIMessage(content="ok")]))
    assert planner.checkpointer is None


def test_build_summarization_middleware_with_model_factory_override():
    config = get_provider_config(
        "google",
        {
            "GEMINI_MODEL": "main-model",
            "GEMINI_SUMMARIZER_MODEL": "summary-model",
            "GOOGLE_API_KEY": "fake-secret",
        },
    )
    calls: list[tuple[object, str | None]] = []
    summarizer = ScriptedChatModel(responses=[AIMessage(content="summary")])

    def factory(cfg, model=None):
        calls.append((cfg, model))
        return summarizer

    middleware = build_summarization_middleware(config, _settings(), factory)
    assert isinstance(middleware, SummarizationMiddleware)
    assert calls == [(config, "summary-model")]
    assert middleware.model is summarizer


def test_build_summarization_middleware_explicit_model_skips_factory():
    config = get_provider_config(
        "anthropic",
        {"ANTHROPIC_MODEL": "main-model", "ANTHROPIC_API_KEY": "fake-secret"},
    )
    summarizer = ScriptedChatModel(responses=[AIMessage(content="summary")])
    calls: list[object] = []
    middleware = build_summarization_middleware(
        config,
        _settings(
            summarization_trigger_tokens=1234,
            summarization_trigger_messages=8,
            summarization_keep_messages=3,
        ),
        lambda *args, **kwargs: calls.append((args, kwargs)),
        summarizer_model=summarizer,
    )
    assert calls == []
    assert middleware.model is summarizer
    assert middleware.trigger == [("tokens", 1234), ("messages", 8)]
    assert middleware.keep == ("messages", 3)
    assert middleware.summary_prompt == SUMMARY_PROMPT


def test_create_chat_model_is_the_default_factory_seam():
    # Importing the factory exposes one provider-neutral function with an
    # optional model override, which both resources and middleware rely on.
    import inspect

    signature = inspect.signature(create_chat_model)
    assert list(signature.parameters) == ["provider_config", "model"]
    assert signature.parameters["model"].default is None
