"""Configuration package: environment settings, provider metadata, and safe errors."""

from config.errors import (
    EmptyAssistantResponseError,
    PlanGenerationError,
    SafeError,
    classify_error,
)
from config.settings import (
    ConfigurationError,
    PROVIDER_SPECS,
    ProviderConfig,
    ProviderSpec,
    Settings,
    get_provider_config,
    get_provider_spec,
    load_local_env,
    load_settings,
    read_secret,
    supported_providers,
)

__all__ = [
    "ConfigurationError",
    "EmptyAssistantResponseError",
    "PROVIDER_SPECS",
    "PlanGenerationError",
    "ProviderConfig",
    "ProviderSpec",
    "SafeError",
    "Settings",
    "classify_error",
    "get_provider_config",
    "get_provider_spec",
    "load_local_env",
    "load_settings",
    "read_secret",
    "supported_providers",
]
