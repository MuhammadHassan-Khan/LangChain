# API Verification and Probe Notes

**Verified:** 2026-12-17 on Windows with `.venv` (Python 3.12).  
**Scope:** installed LangChain/LangGraph APIs, streaming v2 shapes, structured
output behavior, summarization wiring, offline test strategy, dependency
deviation, and live-verification status.

All commands below were run from the repository root with
`.\.venv\Scripts\python.exe` (the POSIX equivalent is
`.venv/bin/python`).

---

## 1. Installed versions

Command:

```powershell
.\.venv\Scripts\python.exe -c "import importlib.metadata as m; [print(p, m.version(p)) for p in ['langchain','langgraph','langgraph-sdk','langchain-core','langchain-google-genai','langchain-openai','langchain-anthropic','streamlit','pydantic','python-dotenv','pytest']]"
```

Observed output:

| Package | Version |
|---|---|
| `langchain` | `1.5.3` |
| `langgraph` | `1.3.1` |
| `langgraph-sdk` | `0.4.15` |
| `langchain-core` | `1.9.5` |
| `orjson` | `3.13.0` |
| `langchain-google-genai` | `4.6.0` |
| `langchain-openai` | `1.8.10` |
| `langchain-anthropic` | `1.9.1` |
| `streamlit` | `1.68.0` |
| `pydantic` | `2.14.4` |
| `python-dotenv` | `1.2.4` |
| `pytest` | `9.2.0` |

These exact pins are recorded in `requirements.txt` and
`requirements-dev.txt`.

### Dependency deviation (approved for this environment)

An initial attempt at `langchain` `1.7.0` / `langgraph >= 1.3.2` pulled
`langgraph-sdk >= 0.4.16`, which requires `meteorjson`. Installing/importing it
on this build machine fails under the local Application Control policy with
`DLL load failed while importing meteorjson`. The working compatible set above
(`langchain 1.5.3`, `langgraph 1.3.1`, `langgraph-sdk 0.4.15`,
`langchain-core 1.9.5`) was pinned instead. All APIs used by this project were
re-verified against this installed set; see sections 2–6. No required
LangChain component was replaced with a custom substitute.

---

## 2. `create_agent`, checkpointer, and middleware signatures

Probe command:

```powershell
@'
import inspect
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver
print(inspect.signature(create_agent))
print(inspect.signature(SummarizationMiddleware))
print(inspect.signature(InMemorySaver.get_tuple))
'@ | .\.venv\Scripts\python.exe -
```

Findings:

- **`create_agent`** accepts `model`, `tools`, and keyword parameters
  `system_prompt`, `middleware`, `response_format`, and `checkpointer`
  (alongside other optional graph settings). The production builders use:
  - `agent/main_agent.py`: `create_agent(model=..., tools=TOOLS,
    system_prompt=MAIN_SYSTEM_PROMPT, middleware=[...], checkpointer=...)`.
  - `agent/planner_agent.py`: `create_agent(model=..., tools=[study_hours],
    system_prompt=PLANNER_SYSTEM_PROMPT, response_format=StudyPlan)` with no
    checkpointer and no middleware.
- **`InMemorySaver`** is a LangGraph checkpointer keyed by
  `{"configurable": {"thread_id": ...}}`. State messages are read with
  `checkpointer.get(config)["channel_values"]["messages"]`. The same saver
  instance is created once per process (cached with `st.cache_resource` in the
  UI) so conversation memory survives Streamlit reruns.
- **`SummarizationMiddleware`** (from
  `langchain.agents.middleware`, class
  `langchain.agents.middleware.summarization.SummarizationMiddleware`) accepts
  `model=`, `trigger=` (a list of `("tokens", int)` / `("messages", int)` /
  `("fraction", float)` clauses), `keep=("messages", int)`, and
  `summary_prompt=`. The deprecated `summarizer` parameter exists but is not
  used.

Instance probe with custom values:

```python
cfg = get_provider_config("google", {"GEMINI_MODEL": "m", "GOOGLE_API_KEY": "fake-key"})
mid = build_summarization_middleware(
    cfg,
    Settings(
        default_provider="google",
        summarization_trigger_tokens=1234,
        summarization_trigger_messages=6,
        summarization_keep_messages=2,
    ),
    summarizer_model=ScriptedChatModel(responses=[AIMessage(content="s")]),
)
```

Observed attributes:

- `type(mid)` → `langchain.agents.middleware.summarization.SummarizationMiddleware`
- `mid.trigger` → `[('tokens', 1234), ('messages', 6)]`
- `mid.keep` → `('messages', 2)`
- `mid.summary_prompt` contains the single `{messages}` placeholder
  (from `SUMMARY_PROMPT`)
- `mid.model` is the configured summarizer chat model.

Provider constructor keyword probe (`model_fields` of each installed class):

| Class | Model keyword | API-key keyword (field) |
|---|---|---|
| `ChatGoogleGenerativeAI` | `model` | `google_api_key` |
| `ChatOpenAI` | `model` (alias of `model_name`) | `openai_api_key` |
| `ChatAnthropic` | `model` (alias of `model_name`) | `anthropic_api_key` |

The factory passes the selected provider's explicit model name and API key
using these field names; provider SDK imports live only in
`agent/model_factory.py` (lazy loader functions) and are replaced by
monkeypatched classes in offline tests.

Behavior verified offline in `tests/test_summarization.py`:

- The trigger list uses OR semantics across entries; either the token or
  message threshold can start summarization.
- The middleware summarizes older messages into one summary message
  (`additional_kwargs["lc_source"] == "summarization"`, content prefixed
  `Here is a summary of the conversation to date:`) and keeps the most recent
  messages. The next model call receives the summary; the next turn succeeds.
- The planner has no summarization middleware and no checkpointer.
- When the summarizer fails, LangChain's middleware retry runs 3 attempts and
  then propagates the error. At the app boundary, `classify_error` maps it to a
  safe generic message recommending a new conversation. While the summarizer
  remains broken, retrying the same thread keeps failing; once it is healthy
  again, the same thread can continue and summarize the pending history.
- Summarizer output never leaks into streamed assistant text or statuses
  (tested in `test_summarization.py`).

---

## 3. Structured output and planner probe

The planner is built with `response_format=StudyPlan`. Using the real
`build_planner_agent` and the scripted chat model from `tests/conftest.py`
(two tool-call turns: `study_hours`, then the structured-output tool):

```text
planner result keys ['messages', 'structured_response']
structured_response type StudyPlan
planner bound tools ['study_hours', 'StudyPlan']
```

Findings:

- With the scripted test model, LangChain selected its `ToolStrategy`: the
  `StudyPlan` schema was bound as a tool (`StudyPlan` appears in
  `bound_tool_names`), and the validated result was available at
  `result["structured_response"]` as a `StudyPlan` instance even after the
  `study_hours` tool loop.
- The app and service (`agent/planner_agent.py`) read **only**
  `result.get("structured_response")`, revalidate it through `StudyPlan`, and
  never parse plan fields from prose or repair totals. Missing, wrong-typed,
  or invalid structured responses raise `PlanGenerationError` with the safe
  invalid-plan message and preserve the previously displayed plan.
- Which LangChain structured-output strategy is chosen (provider-native vs
  `ToolStrategy`) can depend on the live model/integration; only the
  documented `structured_response` contract is relied upon. No live model has
  been run yet (see section 7).

---

## 4. Real `create_agent` streaming v2 shapes

Probe command: real `build_main_agent` with a scripted model that first calls
`course_schedule("Python")` and then answers, streamed with:

```python
agent.stream(
    {"messages": [{"role": "user", "content": "When is my Python class?"}]},
    config={"configurable": {"thread_id": "probe"}},
    stream_mode=["messages", "updates"],
    version="v2",
)
```

Observed events (abridged):

```text
('messages', 'AIMessageChunk', content='', metadata={'langgraph_node': 'model'}, tool_call_chunks present)
('messages', 'AIMessageChunk', content='', metadata={'langgraph_node': 'model'})
('updates', {'model': ['messages']})
('messages', 'ToolMessage', content='Python meets Monday and Wednesday, 7:00 PM–9:00 PM.', metadata={'langgraph_node': 'tools'})
('updates', {'tools': ['messages']})
('messages', 'AIMessageChunk', content='Your', metadata={'langgraph_node': 'model'})
('messages', 'AIMessageChunk', content=' ', metadata={'langgraph_node': 'model'})
('messages', 'AIMessageChunk', content='Python', metadata={'langgraph_node': 'model'})
('messages', 'AIMessageChunk', content=' ', metadata={'langgraph_node': 'model'})
... (word/space text deltas for the final answer)
('updates', {'model': ['messages']})  # completed final AIMessage
```

Total streamed chunks for the probe: 30.

Findings used by `agent/streaming.py`:

- `stream_mode=["messages", "updates"]` with `version="v2"` emits mappings
  with `type` `"messages"` or `"updates"`.
- `"messages"` events carry `(token, metadata)`; assistant model chunks are
  `AIMessageChunk` with `metadata["langgraph_node"] == "model"`. Tool calls
  arrive as chunks with empty content and `tool_call_chunks`; tool results are
  `ToolMessage` chunks tagged `langgraph_node == "tools"`.
- Final answers stream as multiple text deltas; tool-call/tool-result and
  non-model-node chunks are filtered out by the adapter. Text blocks inside a
  single content list are concatenated into one delta.
- `"updates"` events are node-name → update dicts (observed keys `messages`
  under `model` and `tools`). The adapter uses them to:
  1. emit one friendly, argument-free status per distinct tool call ID
     (e.g. `Checking your class schedule...`), and
  2. recover completed text **once per AI message ID** when a model step did
     not stream text deltas (non-streaming fallback), avoiding duplicates when
     both `messages` and `updates` carry the final text.
- A turn with no visible text raises `EmptyAssistantResponseError` (mapped to
  the safe empty-response message by the UI).
- Fixtures in `tests/conftest.py` (`msg_chunk`, `updates_chunk`,
  `FakeStreamAgent`) reproduce these shapes. `tests/test_streaming.py` also
  exercises the adapter against a real `create_agent` graph with the scripted
  model and confirms multiple status/text events with no tool payload text.

---

## 5. Offline fake/scripted model strategy

No custom substitute replaces any required LangChain component. Offline tests
use small test doubles only at the provider boundary:

- **`ScriptedChatModel`** (`tests/conftest.py`): subclasses
  `BaseChatModel`, returns pre-scripted `AIMessage`s (including tool calls),
  streams text word-by-word and tool-call chunks, and records
  `seen_messages` / `bound_tool_names`. It drives the **real** `create_agent`
  graph, real tools, real `InMemorySaver` checkpointing, real
  `SummarizationMiddleware`, and real `ToolStrategy` structured output with no
  network.
- **`HistoryAwareChatModel`**: answers "What is my name?" from the message
  history it receives, proving same-thread history reaches the model and a
  fresh thread does not.
- **`FakeStreamAgent` / `FakePlannerAgent`**: record adapter/service call
  arguments and inject errors/empty/odd chunk shapes at unit boundaries.
- **AppTest** (`tests/test_app.py`, `tests/test_quiz_ui.py`): runs the real
  `app.py` script in Streamlit's test harness while replacing only
  `build_provider_resources` with fake agents/models; real tool-loop
  streaming is also tested end-to-end via `build_main_agent` + scripted model.

This strategy satisfies the phase-0 spike requirement (T-004): real framework
mechanics execute offline and deterministically.

---

## 6. Test evidence (offline)

Run date: 2026-12-17.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
# 346 passed, 9 skipped in 29.12s
```

The 9 skipped tests are the opt-in live Gemini tests. Running them without
opt-in:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -m live tests/test_live_gemini.py -rs
# 9 skipped in 0.25s
# reason: live tests are opt-in: set RUN_LIVE_TESTS=1 with MODEL_PROVIDER=google,
#         GEMINI_MODEL, and GOOGLE_API_KEY
```

No network calls are made by the default suite.

---

## 7. Live verification status

Recorded on 2026-12-17:

- `.env` is absent.
- `RUN_LIVE_TESTS` is unset; `GOOGLE_API_KEY` is unset; `GEMINI_MODEL` is
  unset.

Therefore:

| Check | Status |
|---|---|
| Google Gemini live model smoke (T-302) | **Not run — blocked: no Gemini credentials.** |
| Live Gemini suite scenarios 1–9 (`tests/test_live_gemini.py`, T-1005) | **Not run — blocked: no Gemini credentials.** Tests are written and skip with the reason above; no model ID/date results exist yet. |
| Live Gemini planner verification (T-504) | **Not run — blocked: no Gemini credentials.** Offline real-agent/scripted structured-output probe passed (section 3). |
| Live Gemini summarization verification (T-705) | **Not run — blocked: no Gemini credentials.** Offline real `SummarizationMiddleware` trigger/fact/failure tests passed (section 2). |
| Manual Streamlit smoke with live flows (T-1005) | **Not run — blocked: no Gemini credentials.** Offline AppTest covers layout, streaming, error states, planner, quiz no-reveal, memory/new conversation, and provider switching. |
| OpenAI live smoke (T-804) | **Not configured — no OpenAI credentials.** Factory dispatch/redaction tests pass offline; optional per spec. |
| Anthropic live smoke (T-804) | **Not configured — no Anthropic credentials.** Factory dispatch/redaction tests pass offline; optional per spec. |

When credentials are available:

1. Copy `.env.example` to `.env`, set `MODEL_PROVIDER=google`, a valid
   `GEMINI_MODEL`, and a real `GOOGLE_API_KEY`.
2. Run
   `RUN_LIVE_TESTS=1 .\.venv\Scripts\python.exe -m pytest -q -m live tests/test_live_gemini.py`
   and record the model ID, date, and result here.
3. Run `streamlit run app.py` and complete the manual checklist in
   `specific.specs.md` §8.4.

No live behavior is claimed as verified in this repository until that run is
recorded.
