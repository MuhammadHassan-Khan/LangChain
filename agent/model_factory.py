"""Central provider factory.

This is the only module that imports provider integration packages. Imports
are intentionally lazy (inside loader functions) so importing the application
never requires every optional SDK and missing packages become actionable
configuration errors instead of import tracebacks.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from config.settings import (
    ConfigurationError,
    ProviderConfig,
    ProviderSpec,
    get_provider_spec,
    read_secret,
)

# Lazy loader functions are small seams for offline tests: tests can replace
# them with fake classes without importing provider SDKs or touching the network.
def _load_google_class() -> type[Any]:
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise ConfigurationError(
            "The Google Gemini integration is not installed. "
            "Install it with: pip install langchain-google-genai",
            variables=(),
        ) from exc
    return ChatGoogleGenerativeAI


def _load_openai_class() -> type[Any]:
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise ConfigurationError(
            "The OpenAI integration is not installed. "
            "Install it with: pip install langchain-openai",
            variables=(),
        ) from exc
    return ChatOpenAI


def _load_anthropic_class() -> type[Any]:
    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise ConfigurationError(
            "The Anthropic integration is not installed. "
            "Install it with: pip install langchain-anthropic",
            variables=(),
        ) from exc
    return ChatAnthropic


def _init_error_message(spec: ProviderSpec) -> str:
    return (
        f"Could not initialize the {spec.label} client. "
        f"Check {spec.model_env} and {spec.api_key_env} in your .env file and restart the app."
    )


def _build_google(config: ProviderConfig, model_name: str) -> BaseChatModel:
    """Build a Google Gemini chat model with explicit model and API-key kwargs."""

    spec = get_provider_spec("google")
    model_class = _load_google_class()
    try:
        return model_class(
            model=model_name,
            google_api_key=read_secret(config),
        )
    except ConfigurationError:
        raise
    except Exception:
        # Constructor errors can echo configuration; replace raw text with a
        # safe hint and suppress the offending exception chain.
        raise ConfigurationError(
            _init_error_message(spec),
            variables=(spec.model_env, spec.api_key_env),
        ) from None


def _build_openai(config: ProviderConfig, model_name: str) -> BaseChatModel:
    """Build an OpenAI chat model with explicit model and API-key kwargs."""

    spec = get_provider_spec("openai")
    model_class = _load_openai_class()
    try:
        return model_class(
            model=model_name,
            openai_api_key=read_secret(config),
        )
    except ConfigurationError:
        raise
    except Exception:
        raise ConfigurationError(
            _init_error_message(spec),
            variables=(spec.model_env, spec.api_key_env),
        ) from None


def _build_anthropic(config: ProviderConfig, model_name: str) -> BaseChatModel:
    """Build an Anthropic chat model with explicit model and API-key kwargs."""

    spec = get_provider_spec("anthropic")
    model_class = _load_anthropic_class()
    try:
        return model_class(
            model=model_name,
            anthropic_api_key=read_secret(config),
        )
    except ConfigurationError:
        raise
    except Exception:
        raise ConfigurationError(
            _init_error_message(spec),
            variables=(spec.model_env, spec.api_key_env),
        ) from None


ProviderBuilder = Callable[[ProviderConfig, str], BaseChatModel]

_BUILDERS: dict[str, ProviderBuilder] = {
    "google": _build_google,
    "openai": _build_openai,
    "anthropic": _build_anthropic,
}


def create_chat_model(
    provider_config: ProviderConfig, model: str | None = None
) -> BaseChatModel:
    """Create the active provider's chat model through one provider-neutral API.

    ``model`` optionally overrides the configured main model and is used by the
    summarization middleware to build a dedicated summarizer model with the
    same provider credentials.
    """

    spec = get_provider_spec(provider_config.provider)
    model_name = provider_config.model if model is None else model.strip()
    if not model_name:
        raise ConfigurationError(
            f"Model name for {spec.label} must not be empty. "
            f"Set {spec.model_env} in your .env file and restart the app.",
            variables=(spec.model_env,),
        )
    builder = _BUILDERS.get(spec.provider)
    if builder is None:  # pragma: no cover - guarded by PROVIDER_SPECS
        raise ConfigurationError(
            f"Unsupported model provider {spec.provider!r}."
        )
    return builder(provider_config, model_name)


__all__ = ["create_chat_model"]
