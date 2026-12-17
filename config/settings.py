"""Environment-backed configuration for the Student Helper Agent.

This module is the single source of truth for provider metadata, environment
variable names, validation, and secret handling. Importing it is side-effect
free: it never reads ``.env``, never validates the environment, and never
contacts a provider. The UI calls :func:`load_local_env` once at startup and
then requests configuration lazily with :func:`load_settings` and
:func:`get_provider_config`.

API keys are held in :class:`pydantic.SecretStr` values so they are redacted
from representations and accidental logging.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from pydantic import SecretStr

DEFAULT_PROVIDER = "google"
DEFAULT_SUMMARIZATION_TRIGGER_TOKENS = 4000
DEFAULT_SUMMARIZATION_TRIGGER_MESSAGES = 40
DEFAULT_SUMMARIZATION_KEEP_MESSAGES = 12

# Values used in .env.example are placeholders, not credentials/model names.
_PLACEHOLDER_VALUES = frozenset(
    {
        "your-supported-gemini-model",
        "your_google_api_key",
        "your-google-api-key",
        "replace-me",
        "changeme",
    }
)


class ConfigurationError(ValueError):
    """Safe configuration failure that names variables but never values.

    ``variables`` is exposed so the Streamlit sidebar can show an actionable
    banner listing the missing or invalid environment variable names.
    """

    def __init__(self, message: str, *, variables: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.variables = variables


@dataclass(frozen=True)
class ProviderSpec:
    """Immutable metadata describing one supported model provider."""

    provider: str
    model_env: str
    summarizer_env: str
    api_key_env: str
    label: str


# One table drives sidebar labels, environment lookups, and factory dispatch.
PROVIDER_SPECS: dict[str, ProviderSpec] = {
    "google": ProviderSpec(
        provider="google",
        model_env="GEMINI_MODEL",
        summarizer_env="GEMINI_SUMMARIZER_MODEL",
        api_key_env="GOOGLE_API_KEY",
        label="Google Gemini",
    ),
    "openai": ProviderSpec(
        provider="openai",
        model_env="OPENAI_MODEL",
        summarizer_env="OPENAI_SUMMARIZER_MODEL",
        api_key_env="OPENAI_API_KEY",
        label="OpenAI",
    ),
    "anthropic": ProviderSpec(
        provider="anthropic",
        model_env="ANTHROPIC_MODEL",
        summarizer_env="ANTHROPIC_SUMMARIZER_MODEL",
        api_key_env="ANTHROPIC_API_KEY",
        label="Anthropic",
    ),
}
SUPPORTED_PROVIDERS: tuple[str, ...] = tuple(PROVIDER_SPECS)


@dataclass(frozen=True)
class ProviderConfig:
    """Validated configuration for the currently selected provider.

    ``api_key`` is stored as a :class:`SecretStr`. The custom ``__repr__`` and
    ``__str__`` methods guarantee the secret never appears in logs, tracebacks,
    or debug output.
    """

    provider: str
    model: str
    summarizer_model: str
    api_key: SecretStr = field(repr=False)

    def __repr__(self) -> str:
        return (
            f"ProviderConfig(provider={self.provider!r}, model={self.model!r}, "
            f"summarizer_model={self.summarizer_model!r}, api_key=SecretStr('**********'))"
        )

    def __str__(self) -> str:
        return self.__repr__()


@dataclass(frozen=True)
class Settings:
    """Validated app-wide settings independent of any single provider's key."""

    default_provider: str
    summarization_trigger_tokens: int
    summarization_trigger_messages: int
    summarization_keep_messages: int


def _environ(environ: Mapping[str, str] | None) -> Mapping[str, str]:
    """Return the injected environment mapping or the live process environment."""

    return os.environ if environ is None else environ


def _clean_value(environ: Mapping[str, str], name: str) -> str:
    raw = environ.get(name, "")
    return raw.strip() if isinstance(raw, str) else ""


def _is_placeholder(value: str) -> bool:
    lowered = value.strip().lower()
    return lowered in _PLACEHOLDER_VALUES or lowered.startswith("your-") or lowered.startswith("your_")


def supported_providers() -> tuple[str, ...]:
    """Return the supported canonical provider identifiers."""

    return SUPPORTED_PROVIDERS


def get_provider_spec(provider: str) -> ProviderSpec:
    """Resolve a provider identifier or raise a safe configuration error."""

    key = provider.strip().lower() if isinstance(provider, str) else ""
    spec = PROVIDER_SPECS.get(key)
    if spec is None:
        choices = ", ".join(SUPPORTED_PROVIDERS)
        raise ConfigurationError(
            f"Unsupported model provider {provider!r}. Supported providers: {choices}."
        )
    return spec


def load_local_env(dotenv_path: str | os.PathLike[str] | None = None) -> bool:
    """Load a local ``.env`` file once at app startup without overriding real env vars.

    ``override=False`` means variables already present in the process
    environment (for example those set by a shell, IDE, or deployment) win over
    values in ``.env``. This function is called only from the app bootstrap,
    never at module import time.
    """

    return bool(load_dotenv(dotenv_path=dotenv_path, override=False))


def get_provider_config(
    provider: str, environ: Mapping[str, str] | None = None
) -> ProviderConfig:
    """Validate and return configuration for the selected provider only.

    Missing or placeholder model/key variables for *other* providers are never
    inspected. Errors name variables only, never their values.
    """

    spec = get_provider_spec(provider)
    env = _environ(environ)
    invalid: list[str] = []
    messages: list[str] = []

    model = _clean_value(env, spec.model_env)
    if not model or _is_placeholder(model):
        invalid.append(spec.model_env)
        messages.append(f"{spec.model_env} is missing or still a placeholder")
    api_key = _clean_value(env, spec.api_key_env)
    if not api_key or _is_placeholder(api_key):
        invalid.append(spec.api_key_env)
        messages.append(f"{spec.api_key_env} is missing or still a placeholder")

    summarizer_model = _clean_value(env, spec.summarizer_env) or model
    if summarizer_model and _is_placeholder(summarizer_model):
        invalid.append(spec.summarizer_env)
        messages.append(f"{spec.summarizer_env} is still a placeholder")

    if invalid:
        details = "; ".join(messages)
        raise ConfigurationError(
            f"Configuration for {spec.label} is incomplete: {details}. "
            "Update your .env file and restart the app.",
            variables=tuple(invalid),
        )

    return ProviderConfig(
        provider=spec.provider,
        model=model,
        summarizer_model=summarizer_model,
        api_key=SecretStr(api_key),
    )


def _positive_int(
    env: Mapping[str, str], name: str, default: int, *, minimum: int = 1
) -> int:
    """Parse and bound a positive integer environment variable.

    Missing variables use their documented default. Present but blank or
    non-integer values are configuration errors that name the variable.
    """

    if name not in env:
        return default
    raw = env.get(name, "")
    text = raw.strip() if isinstance(raw, str) else ""
    if not text:
        raise ConfigurationError(
            f"{name} must be an integer of at least {minimum}.", variables=(name,)
        )
    try:
        value = int(text)
    except ValueError as exc:
        raise ConfigurationError(
            f"{name} must be an integer of at least {minimum}.", variables=(name,)
        ) from exc
    if value < minimum:
        raise ConfigurationError(
            f"{name} must be an integer of at least {minimum}.", variables=(name,)
        )
    return value


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """Validate app-wide settings; provider credentials are checked lazily.

    This separation lets the Streamlit page render a useful sidebar error while
    keeping the deterministic Quiz Practice panel usable without any API key.
    """

    env = _environ(environ)

    raw_provider = env.get("MODEL_PROVIDER", "")
    provider = raw_provider.strip().lower() if isinstance(raw_provider, str) else ""
    if not provider:
        provider = DEFAULT_PROVIDER
    if provider not in PROVIDER_SPECS:
        choices = ", ".join(SUPPORTED_PROVIDERS)
        raise ConfigurationError(
            f"Invalid MODEL_PROVIDER value. Supported providers: {choices}.",
            variables=("MODEL_PROVIDER",),
        )

    trigger_tokens = _positive_int(
        env,
        "SUMMARIZATION_TRIGGER_TOKENS",
        DEFAULT_SUMMARIZATION_TRIGGER_TOKENS,
    )
    trigger_messages = _positive_int(
        env,
        "SUMMARIZATION_TRIGGER_MESSAGES",
        DEFAULT_SUMMARIZATION_TRIGGER_MESSAGES,
    )
    keep_messages = _positive_int(
        env,
        "SUMMARIZATION_KEEP_MESSAGES",
        DEFAULT_SUMMARIZATION_KEEP_MESSAGES,
    )
    if keep_messages >= trigger_messages:
        raise ConfigurationError(
            "SUMMARIZATION_KEEP_MESSAGES must be smaller than "
            "SUMMARIZATION_TRIGGER_MESSAGES.",
            variables=(
                "SUMMARIZATION_KEEP_MESSAGES",
                "SUMMARIZATION_TRIGGER_MESSAGES",
            ),
        )

    return Settings(
        default_provider=provider,
        summarization_trigger_tokens=trigger_tokens,
        summarization_trigger_messages=trigger_messages,
        summarization_keep_messages=keep_messages,
    )


def read_secret(config: ProviderConfig) -> str:
    """Return the raw provider key only for the model factory constructor.

    Keeping this tiny accessor in one place makes it easy to audit every place
    where a secret is unwrapped.
    """

    return config.api_key.get_secret_value()


__all__ = [
    "ConfigurationError",
    "DEFAULT_PROVIDER",
    "PROVIDER_SPECS",
    "ProviderConfig",
    "ProviderSpec",
    "SUPPORTED_PROVIDERS",
    "Settings",
    "get_provider_config",
    "get_provider_spec",
    "load_local_env",
    "load_settings",
    "read_secret",
    "supported_providers",
]
