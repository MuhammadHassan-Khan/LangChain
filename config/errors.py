"""Domain exceptions and the safe error classification helper.

Provider SDK exceptions can include request URLs, headers, or API keys in their
message text. The UI must never render that raw text. :func:`classify_error`
maps an exception to a category and a fixed, plain-language message using only
its type name and numeric status code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from config.settings import ConfigurationError

ErrorCategory = Literal[
    "config",
    "auth",
    "rate_limit",
    "timeout_network",
    "invalid_output",
    "empty_response",
    "generic",
]

AUTH_MESSAGE = (
    "The selected model provider rejected the API credentials. Check `.env` and restart."
)
RATE_LIMIT_MESSAGE = (
    "The model provider is rate-limiting requests. Wait a moment and try again."
)
NETWORK_MESSAGE = (
    "Could not reach the model provider. Check your connection and try again."
)
INVALID_PLAN_MESSAGE = (
    "I couldn't create a valid study plan. Try rephrasing your request and submitting again."
)
EMPTY_RESPONSE_MESSAGE = "I didn't receive a response. Please try again."
GENERIC_MESSAGE = (
    "Something went wrong while contacting the model provider. Please try again. "
    "If the problem continues, start a new conversation."
)
TOOL_PROBLEM_STATUS = "The tool ran into a problem..."


class EmptyAssistantResponseError(RuntimeError):
    """Raised when an agent turn finishes without any assistant text."""

    def __init__(self, message: str = EMPTY_RESPONSE_MESSAGE) -> None:
        super().__init__(message)


class PlanGenerationError(RuntimeError):
    """Raised when the planner cannot produce a validated ``StudyPlan``.

    The exception message is always safe to display. ``category`` mirrors the
    safe error taxonomy so callers can preserve auth/rate-limit guidance while
    still handling planner failures uniformly.
    """

    def __init__(self, message: str, *, category: str = "invalid_output") -> None:
        super().__init__(message)
        self.category = category


@dataclass(frozen=True)
class SafeError:
    """A classified error with a user-facing message that is safe to render."""

    category: ErrorCategory
    message: str


def _status_code(exc: BaseException) -> int | None:
    """Best-effort numeric HTTP/status extraction without touching message text."""

    for attr in ("status_code", "status", "http_status", "code"):
        try:
            value = getattr(exc, attr)
        except Exception:  # pragma: no cover - defensive against odd SDK properties
            continue
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    try:
        response = getattr(exc, "response", None)
        if response is not None:
            for attr in ("status_code", "status"):
                value = getattr(response, attr, None)
                if isinstance(value, int) and not isinstance(value, bool):
                    return value
    except Exception:  # pragma: no cover
        pass
    return None


def _type_names(exc: BaseException) -> str:
    """Lower-cased MRO class names used for provider-neutral classification."""

    return " ".join(cls.__name__.lower() for cls in type(exc).__mro__)


def classify_error(exc: BaseException) -> SafeError:
    """Map an exception to a safe category and fixed user-facing message.

    Only exception *types* and numeric status codes are inspected; ``str(exc)``
    is deliberately never included for provider exceptions, so keys, headers,
    and URLs cannot leak into the UI.
    """

    if isinstance(exc, ConfigurationError):
        return SafeError("config", str(exc))
    if isinstance(exc, EmptyAssistantResponseError):
        return SafeError("empty_response", EMPTY_RESPONSE_MESSAGE)
    if isinstance(exc, PlanGenerationError):
        message = str(exc) or INVALID_PLAN_MESSAGE
        category = exc.category
        if category not in {
            "config",
            "auth",
            "rate_limit",
            "timeout_network",
            "invalid_output",
            "empty_response",
            "generic",
        }:
            category = "invalid_output"
        return SafeError(category, message)  # type: ignore[arg-type]

    status = _status_code(exc)
    names = _type_names(exc)

    if status in {401, 403} or any(
        token in names
        for token in (
            "authentication",
            "unauthorized",
            "permissiondenied",
            "forbidden",
            "invalidapikey",
            "apikeyinvalid",
        )
    ):
        return SafeError("auth", AUTH_MESSAGE)

    if status == 429 or any(
        token in names
        for token in ("ratelimit", "toomanyrequests", "resourceexhausted", "quota", "throttl")
    ):
        return SafeError("rate_limit", RATE_LIMIT_MESSAGE)

    if status in {408, 409, 500, 502, 503, 504} or (status is not None and status >= 500) or any(
        token in names
        for token in (
            "timeout",
            "deadlineexceeded",
            "connection",
            "network",
            "apiconnection",
            "serviceunavailable",
            "internalserver",
            "unavailable",
            "connecterror",
            "readerror",
        )
    ):
        return SafeError("timeout_network", NETWORK_MESSAGE)

    return SafeError("generic", GENERIC_MESSAGE)


__all__ = [
    "AUTH_MESSAGE",
    "EMPTY_RESPONSE_MESSAGE",
    "EmptyAssistantResponseError",
    "ErrorCategory",
    "GENERIC_MESSAGE",
    "INVALID_PLAN_MESSAGE",
    "NETWORK_MESSAGE",
    "PlanGenerationError",
    "RATE_LIMIT_MESSAGE",
    "SafeError",
    "TOOL_PROBLEM_STATUS",
    "classify_error",
]
