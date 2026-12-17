"""Tests for the central provider factory, lazy imports, and provider isolation."""

from __future__ import annotations

import builtins
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest

import agent.model_factory as factory_module
from agent.model_factory import create_chat_model
from config.settings import (
    ConfigurationError,
    PROVIDER_SPECS,
    ProviderConfig,
    get_provider_config,
)
from pydantic import SecretStr
from tools import quiz_tool
from tools import course_schedule, define_term, quiz_question, study_hours

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROVIDER_CASES = [
    ("google", "_load_google_class", "google_api_key"),
    ("openai", "_load_openai_class", "openai_api_key"),
    ("anthropic", "_load_anthropic_class", "anthropic_api_key"),
]


def _config(provider: str, *, summarizer: str | None = None) -> ProviderConfig:
    spec = PROVIDER_SPECS[provider]
    return get_provider_config(
        provider,
        {
            spec.model_env: f"{provider}-main-model",
            spec.summarizer_env: summarizer or "",
            spec.api_key_env: f"fake-{provider}-key-value",
        },
    )


def test_direct_provider_config_construction_also_works():
    config = ProviderConfig(
        provider="google",
        model="gemini-fake",
        summarizer_model="gemini-fake",
        api_key=SecretStr("fake-secret"),
    )
    assert config.provider == "google"


@pytest.mark.parametrize("provider, loader_name, key_kwarg", PROVIDER_CASES)
def test_factory_dispatches_to_verified_constructor_kwargs(
    monkeypatch, provider, loader_name, key_kwarg
):
    created: list[dict] = []

    class FakeProvider:
        def __init__(self, **kwargs):
            created.append(kwargs)

    monkeypatch.setattr(factory_module, loader_name, lambda: FakeProvider)
    config = _config(provider)
    model = create_chat_model(config)
    assert isinstance(model, FakeProvider)
    assert created == [
        {
            "model": config.model,
            key_kwarg: config.api_key.get_secret_value(),
        }
    ]
    # The key is passed only through the explicit provider keyword.
    assert set(created[0]) == {"model", key_kwarg}


@pytest.mark.parametrize("provider, loader_name, key_kwarg", PROVIDER_CASES)
def test_factory_model_override_for_summarizer(monkeypatch, provider, loader_name, key_kwarg):
    created: list[dict] = []

    class FakeProvider:
        def __init__(self, **kwargs):
            created.append(kwargs)

    monkeypatch.setattr(factory_module, loader_name, lambda: FakeProvider)
    config = _config(provider, summarizer="  summarizer-model-override  ")
    create_chat_model(config)
    create_chat_model(config, model=config.summarizer_model)
    assert created[0]["model"] == f"{provider}-main-model"
    assert created[1]["model"] == "summarizer-model-override"
    assert created[1][key_kwarg] == config.api_key.get_secret_value()


@pytest.mark.parametrize("provider, loader_name, _", PROVIDER_CASES)
def test_blank_model_override_raises_before_calling_provider(
    monkeypatch, provider, loader_name, _
):
    calls: list[str] = []
    monkeypatch.setattr(factory_module, loader_name, lambda: calls.append("loaded"))
    config = _config(provider)
    for blank in ("", "   "):
        with pytest.raises(ConfigurationError) as excinfo:
            create_chat_model(config, model=blank)
        assert PROVIDER_SPECS[provider].model_env in str(excinfo.value)
    assert calls == []


@pytest.mark.parametrize("provider, loader_name, key_kwarg", PROVIDER_CASES)
def test_constructor_errors_become_safe_configuration_errors(
    monkeypatch, provider, loader_name, key_kwarg
):
    secret = f"fake-secret-{provider}-value-98765"

    class RejectingProvider:
        def __init__(self, **kwargs):
            raise RuntimeError(f"Invalid API key supplied: {kwargs.get(key_kwarg)}")

    monkeypatch.setattr(factory_module, loader_name, lambda: RejectingProvider)
    spec = PROVIDER_SPECS[provider]
    config = ProviderConfig(
        provider=provider,
        model="model-x",
        summarizer_model="model-x",
        api_key=SecretStr(secret),
    )
    with pytest.raises(ConfigurationError) as excinfo:
        create_chat_model(config)
    message = str(excinfo.value)
    assert spec.model_env in message
    assert spec.api_key_env in message
    assert secret not in message
    assert secret not in repr(excinfo.value)
    assert excinfo.value.variables == (spec.model_env, spec.api_key_env)
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__ is True


@pytest.mark.parametrize(
    "loader_name, module_name, install_hint",
    [
        ("_load_google_class", "langchain_google_genai", "langchain-google-genai"),
        ("_load_openai_class", "langchain_openai", "langchain-openai"),
        ("_load_anthropic_class", "langchain_anthropic", "langchain-anthropic"),
    ],
)
def test_missing_integration_package_becomes_actionable_configuration_error(
    monkeypatch, loader_name, module_name, install_hint
):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == module_name:
            raise ImportError(f"simulated missing {module_name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    loader = getattr(factory_module, loader_name)
    with pytest.raises(ConfigurationError) as excinfo:
        loader()
    message = str(excinfo.value)
    assert "not installed" in message
    assert install_hint in message


def test_unsupported_provider_in_config_is_rejected_safely():
    config = ProviderConfig(
        provider="gemini",
        model="x",
        summarizer_model="x",
        api_key=SecretStr("fake-secret"),
    )
    with pytest.raises(ConfigurationError) as excinfo:
        create_chat_model(config)
    assert "gemini" in str(excinfo.value)
    assert "fake-secret" not in str(excinfo.value)


# ------------------------------------------------------------ Provider isolation
def test_provider_sdks_are_imported_only_in_model_factory():
    pattern = re.compile(
        r"^\s*(?:from|import)\s+(langchain_google_genai|langchain_openai|langchain_anthropic)\b",
        re.MULTILINE,
    )
    scanned = [
        *PROJECT_ROOT.joinpath("agent").glob("*.py"),
        *PROJECT_ROOT.joinpath("config").glob("*.py"),
        *PROJECT_ROOT.joinpath("data").glob("*.py"),
        *PROJECT_ROOT.joinpath("schemas").glob("*.py"),
        *PROJECT_ROOT.joinpath("tools").glob("*.py"),
        PROJECT_ROOT / "app.py",
        PROJECT_ROOT / "streamlit_app.py",
    ]
    hits: dict[str, list[str]] = {}
    for path in scanned:
        match = pattern.search(path.read_text(encoding="utf-8"))
        if match:
            hits[path.name] = match.groups()
    assert set(hits) == {"model_factory.py"}
    assert hits["model_factory.py"] == ("langchain_google_genai",)
    # All three provider packages mentioned in the factory, none elsewhere.
    factory_text = (PROJECT_ROOT / "agent" / "model_factory.py").read_text(encoding="utf-8")
    for module_name in (
        "langchain_google_genai",
        "langchain_openai",
        "langchain_anthropic",
    ):
        assert module_name in factory_text
        for path in scanned:
            if path.name == "model_factory.py":
                continue
            assert module_name not in path.read_text(encoding="utf-8"), path


def test_importing_core_modules_does_not_import_provider_sdks():
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    script = (
        "import sys\n"
        "import agent, tools, schemas, config, data\n"
        "loaded = [m for m in sys.modules if m.split('.')[0] in "
        "{'langchain_google_genai', 'langchain_openai', 'langchain_anthropic'}]\n"
        "print('PROVIDER_MODULES=' + ','.join(sorted(loaded)))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    assert "PROVIDER_MODULES=" in result.stdout.splitlines()


def test_tools_and_schemas_do_not_read_provider_env_or_sdk_names():
    forbidden = (
        "langchain_google_genai",
        "langchain_openai",
        "langchain_anthropic",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_MODEL",
        "OPENAI_MODEL",
        "ANTHROPIC_MODEL",
        "os.environ",
        "getenv(",
    )
    for folder in ("tools", "schemas", "data"):
        for path in PROJECT_ROOT.joinpath(folder).glob("*.py"):
            text = path.read_text(encoding="utf-8")
            for token in forbidden:
                assert token not in text, f"{token} found in {path}"


def test_tool_outputs_are_identical_regardless_of_provider_env(monkeypatch):
    def run_tools() -> list[str]:
        quiz_tool._RNG = random.Random(123)
        return [
            course_schedule.invoke({"course_name": "Python"}),
            define_term.invoke({"term": "Agent"}),
            study_hours.invoke({"topics": 5, "hours_per_topic": 1.5}),
            quiz_question.invoke({"topic": "RAG", "difficulty": "easy"}),
        ]

    monkeypatch.setenv("MODEL_PROVIDER", "google")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-model")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google-key")
    google_results = run_tools()

    monkeypatch.setenv("MODEL_PROVIDER", "openai")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_MODEL", "openai-model")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
    openai_results = run_tools()

    monkeypatch.setenv("MODEL_PROVIDER", "anthropic")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_MODEL", "anthropic-model")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-anthropic-key")
    anthropic_results = run_tools()

    assert google_results == openai_results == anthropic_results
    assert "Python meets Monday and Wednesday" in google_results[0]
    assert "Estimated study time: 7.5 hours" in google_results[2]
