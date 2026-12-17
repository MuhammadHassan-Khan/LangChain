"""Tests for environment configuration, secret redaction, and startup .env loading."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from config.settings import (
    ConfigurationError,
    PROVIDER_SPECS,
    get_provider_config,
    load_local_env,
    load_settings,
    supported_providers,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_missing_model_provider_defaults_to_google():
    settings = load_settings({})
    assert settings.default_provider == "google"
    assert settings.summarization_trigger_tokens == 4000
    assert settings.summarization_trigger_messages == 40
    assert settings.summarization_keep_messages == 12


def test_supported_providers_are_fixed():
    assert supported_providers() == ("google", "openai", "anthropic")
    assert set(PROVIDER_SPECS) == {"google", "openai", "anthropic"}


@pytest.mark.parametrize("bad_provider", ["Gemini", "azure", "google ", ""])
def test_default_provider_case_handling_and_invalid_provider(bad_provider):
    if bad_provider == "google ":
        assert load_settings({"MODEL_PROVIDER": bad_provider}).default_provider == "google"
        return
    if bad_provider == "":
        assert load_settings({"MODEL_PROVIDER": "   "}).default_provider == "google"
        return
    with pytest.raises(ConfigurationError) as excinfo:
        load_settings({"MODEL_PROVIDER": bad_provider})
    message = str(excinfo.value)
    assert "MODEL_PROVIDER" in message
    for provider in ("google", "openai", "anthropic"):
        assert provider in message
    assert excinfo.value.variables == ("MODEL_PROVIDER",)


def test_provider_name_is_case_insensitive():
    settings = load_settings({"MODEL_PROVIDER": " OpenAI "})
    assert settings.default_provider == "openai"


@pytest.mark.parametrize(
    "env, expected",
    [
        ({"SUMMARIZATION_TRIGGER_TOKENS": "abc"}, "SUMMARIZATION_TRIGGER_TOKENS"),
        ({"SUMMARIZATION_TRIGGER_TOKENS": "0"}, "SUMMARIZATION_TRIGGER_TOKENS"),
        ({"SUMMARIZATION_TRIGGER_TOKENS": "1.5"}, "SUMMARIZATION_TRIGGER_TOKENS"),
        ({"SUMMARIZATION_TRIGGER_MESSAGES": "-1"}, "SUMMARIZATION_TRIGGER_MESSAGES"),
        ({"SUMMARIZATION_TRIGGER_MESSAGES": ""}, "SUMMARIZATION_TRIGGER_MESSAGES"),
        ({"SUMMARIZATION_KEEP_MESSAGES": "0"}, "SUMMARIZATION_KEEP_MESSAGES"),
        (
            {"SUMMARIZATION_TRIGGER_MESSAGES": "5", "SUMMARIZATION_KEEP_MESSAGES": "5"},
            "SUMMARIZATION_KEEP_MESSAGES",
        ),
        (
            {"SUMMARIZATION_TRIGGER_MESSAGES": "5", "SUMMARIZATION_KEEP_MESSAGES": "6"},
            "SUMMARIZATION_KEEP_MESSAGES",
        ),
    ],
)
def test_invalid_summarization_thresholds_name_variable_only(env, expected):
    with pytest.raises(ConfigurationError) as excinfo:
        load_settings(env)
    assert expected in str(excinfo.value)
    assert expected in excinfo.value.variables


def test_custom_valid_thresholds():
    settings = load_settings(
        {
            "MODEL_PROVIDER": "google",
            "SUMMARIZATION_TRIGGER_TOKENS": "1200",
            "SUMMARIZATION_TRIGGER_MESSAGES": "6",
            "SUMMARIZATION_KEEP_MESSAGES": "2",
        }
    )
    assert settings.summarization_trigger_tokens == 1200
    assert settings.summarization_trigger_messages == 6
    assert settings.summarization_keep_messages == 2


@pytest.mark.parametrize(
    "provider, env",
    [
        (
            "google",
            {
                "GEMINI_MODEL": "gemini-test",
                "GOOGLE_API_KEY": "fake-google-secret-value",
            },
        ),
        (
            "openai",
            {
                "OPENAI_MODEL": "openai-test",
                "OPENAI_API_KEY": "fake-openai-secret-value",
            },
        ),
        (
            "anthropic",
            {
                "ANTHROPIC_MODEL": "anthropic-test",
                "ANTHROPIC_API_KEY": "fake-anthropic-secret-value",
            },
        ),
    ],
)
def test_each_provider_requires_only_its_own_vars(provider, env):
    config = get_provider_config(provider, env)
    spec = PROVIDER_SPECS[provider]
    assert config.provider == provider
    assert config.model == env[spec.model_env]
    assert config.summarizer_model == env[spec.model_env]
    assert config.api_key.get_secret_value() == env[spec.api_key_env]

    # A totally empty environment still validates config for this provider
    # when only its two variables are present (no other provider vars needed).
    minimal = get_provider_config(provider, dict(env))
    assert minimal.provider == provider


@pytest.mark.parametrize("provider", ["google", "openai", "anthropic"])
def test_missing_selected_provider_vars_names_variables_not_values(provider):
    spec = PROVIDER_SPECS[provider]
    with pytest.raises(ConfigurationError) as excinfo:
        get_provider_config(provider, {})
    message = str(excinfo.value)
    assert spec.model_env in message
    assert spec.api_key_env in message
    assert set(excinfo.value.variables) == {spec.model_env, spec.api_key_env}


def test_missing_key_message_never_includes_other_secret_values():
    env = {
        "GEMINI_MODEL": "gemini-test",
        "OPENAI_API_KEY": "should-never-appear-secret",
    }
    with pytest.raises(ConfigurationError) as excinfo:
        get_provider_config("google", env)
    assert "GOOGLE_API_KEY" in str(excinfo.value)
    assert "should-never-appear-secret" not in str(excinfo.value)
    assert "should-never-appear-secret" not in repr(excinfo.value)


def test_placeholder_values_are_rejected_only_for_selected_provider():
    env = {
        "GEMINI_MODEL": "your-supported-gemini-model",
        "GOOGLE_API_KEY": "your_google_api_key",
        "OPENAI_MODEL": "your-supported-gemini-model",
        "OPENAI_API_KEY": "your_google_api_key",
    }
    with pytest.raises(ConfigurationError) as excinfo:
        get_provider_config("google", env)
    assert "GEMINI_MODEL" in str(excinfo.value)
    assert "GOOGLE_API_KEY" in str(excinfo.value)

    env["GEMINI_MODEL"] = "gemini-real-looking"
    env["GOOGLE_API_KEY"] = "not-a-placeholder-key"
    config = get_provider_config("google", env)
    assert config.model == "gemini-real-looking"


def test_unknown_provider_names_supported_choices():
    with pytest.raises(ConfigurationError) as excinfo:
        get_provider_config("gemini", {})
    assert "gemini" in str(excinfo.value)
    for provider in ("google", "openai", "anthropic"):
        assert provider in str(excinfo.value)


def test_dedicated_summarizer_model_falls_back_to_main_and_trims():
    env = {
        "GEMINI_MODEL": "  gemini-main  ",
        "GEMINI_SUMMARIZER_MODEL": "   ",
        "GOOGLE_API_KEY": "  fake-key  ",
    }
    config = get_provider_config("google", env)
    assert config.model == "gemini-main"
    assert config.summarizer_model == "gemini-main"
    assert config.api_key.get_secret_value() == "fake-key"

    env["GEMINI_SUMMARIZER_MODEL"] = " gemini-summarizer "
    config = get_provider_config("google", env)
    assert config.summarizer_model == "gemini-summarizer"


def test_placeholder_summarizer_model_is_rejected():
    env = {
        "GEMINI_MODEL": "gemini-main",
        "GEMINI_SUMMARIZER_MODEL": "your-supported-gemini-model",
        "GOOGLE_API_KEY": "fake-key",
    }
    with pytest.raises(ConfigurationError) as excinfo:
        get_provider_config("google", env)
    assert "GEMINI_SUMMARIZER_MODEL" in str(excinfo.value)


@pytest.mark.parametrize("provider", ["google", "openai", "anthropic"])
def test_repr_and_str_redact_secret_for_all_providers(provider):
    spec = PROVIDER_SPECS[provider]
    secret = f"super-secret-{provider}-key-12345"
    config = get_provider_config(
        provider,
        {spec.model_env: "model-x", spec.api_key_env: secret},
    )
    for rendered in (repr(config), str(config), f"{config!r}", f"{config}"):
        assert secret not in rendered
        assert "SecretStr" in rendered
        assert "**********" in rendered


def test_import_does_not_load_dotenv_or_validate(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("SHOULD_NOT_LOAD_AT_IMPORT=1\nMODEL_PROVIDER=not-a-real-provider\n", encoding="utf-8")
    env = os.environ.copy()
    env.pop("SHOULD_NOT_LOAD_AT_IMPORT", None)
    env.pop("MODEL_PROVIDER", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os, config.settings as s; "
                "print('LOADED=' + os.environ.get('SHOULD_NOT_LOAD_AT_IMPORT', '')); "
                "print('IMPORT_OK=1')"
            ),
        ],
        cwd=tmp_path,
        env={**env, "PYTHONPATH": str(PROJECT_ROOT)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "IMPORT_OK=1" in result.stdout
    assert "LOADED=\n" in result.stdout or result.stdout.strip().endswith("LOADED=")


def test_load_local_env_respects_existing_environment(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "STUDENT_HELPER_FROM_FILE=file-value\nSTUDENT_HELPER_REAL_ENV=file-value\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("STUDENT_HELPER_FROM_FILE", raising=False)
    monkeypatch.setenv("STUDENT_HELPER_REAL_ENV", "real-value")
    loaded = load_local_env(env_file)
    assert loaded is True
    assert os.environ["STUDENT_HELPER_FROM_FILE"] == "file-value"
    assert os.environ["STUDENT_HELPER_REAL_ENV"] == "real-value"


def test_load_local_env_missing_file_is_safe(tmp_path):
    assert load_local_env(tmp_path / "missing.env") is False


# --------------------------------------------------- Security artifacts
def test_env_example_documents_all_variables_with_placeholder_values_only():
    example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    values: dict[str, str] = {}
    for raw_line in example.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, value = line.partition("=")
        assert separator == "=", raw_line
        values[name.strip()] = value.strip()

    expected_names = {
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
    }
    assert set(values) == expected_names

    # Credentials are either empty or the documented placeholder, never a
    # credential-looking value (no real keys or key prefixes).
    assert values["GOOGLE_API_KEY"] in {"", "your_google_api_key"}
    assert values["OPENAI_API_KEY"] == ""
    assert values["ANTHROPIC_API_KEY"] == ""
    for model_var in (
        "GEMINI_MODEL",
        "OPENAI_MODEL",
        "ANTHROPIC_MODEL",
        "GEMINI_SUMMARIZER_MODEL",
        "OPENAI_SUMMARIZER_MODEL",
        "ANTHROPIC_SUMMARIZER_MODEL",
    ):
        assert values[model_var] in {"", "your-supported-gemini-model"}

    lowered = example.lower()
    for credential_prefix in ("sk-", "aiza", "sk-ant-", "ghp_"):
        assert credential_prefix not in lowered


def test_gitignore_covers_env_files_and_virtualenv():
    ignore_lines = {
        line.strip()
        for line in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert ".env" in ignore_lines
    assert ".env.*" in ignore_lines
    assert "!.env.example" in ignore_lines
    assert ".venv/" in ignore_lines
    assert ".streamlit/secrets.toml" in ignore_lines
    assert "__pycache__/" in ignore_lines
    assert ".pytest_cache/" in ignore_lines
