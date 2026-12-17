"""Agent layer: prompts, provider factory, main/planner agents, streaming, resources."""

from agent.main_agent import (
    build_main_agent,
    build_summarization_middleware,
    create_checkpointer,
    new_thread_id,
    thread_config,
)
from agent.model_factory import create_chat_model
from agent.planner_agent import (
    MAX_PLAN_REQUEST_CHARS,
    PlanGenerationError,
    build_planner_agent,
    generate_study_plan,
)
from agent.prompts import (
    MAIN_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    SUMMARY_PROMPT,
)
from agent.resources import ProviderResources, build_provider_resources
from agent.streaming import (
    TOOL_STATUS_MESSAGES,
    EmptyAssistantResponseError,
    SafeError,
    StatusEvent,
    StreamEvent,
    TextEvent,
    classify_error,
    consume_stream_events,
    stream_agent_turn,
)

__all__ = [
    "EmptyAssistantResponseError",
    "MAIN_SYSTEM_PROMPT",
    "MAX_PLAN_REQUEST_CHARS",
    "PLANNER_SYSTEM_PROMPT",
    "PlanGenerationError",
    "ProviderResources",
    "SafeError",
    "SUMMARY_PROMPT",
    "StatusEvent",
    "StreamEvent",
    "TOOL_STATUS_MESSAGES",
    "TextEvent",
    "build_main_agent",
    "build_planner_agent",
    "build_provider_resources",
    "build_summarization_middleware",
    "classify_error",
    "consume_stream_events",
    "create_chat_model",
    "create_checkpointer",
    "generate_study_plan",
    "new_thread_id",
    "stream_agent_turn",
    "thread_config",
]
