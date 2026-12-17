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

## 6. Test evidence

Run date: 2026-12-17.

### Offline suite (default)

```powershell
.\.venv\Scripts\python.exe -m pytest -q
# 346 passed, 9 skipped in 31.05s
```

The 9 skipped tests are the opt-in live Gemini tests. Running them without
opt-in skips with the reason:

```text
live tests are opt-in: set RUN_LIVE_TESTS=1 with MODEL_PROVIDER=google, GEMINI_MODEL, and GOOGLE_API_KEY
```

No network calls are made by the default suite.

### Live Gemini suite (opt-in; real network)

A local `.env` (ignored by git; never committed) was configured with
`MODEL_PROVIDER=google`, `GEMINI_MODEL=gemini-3.5-flash-lite`, and a real
Google AI Studio key in `GOOGLE_API_KEY`. The key itself is not recorded in
this repository.

```powershell
$env:RUN_LIVE_TESTS = "1"
$env:MODEL_PROVIDER = "google"
.\.venv\Scripts\python.exe -m pytest -q -m live tests/test_live_gemini.py -rs
# 9 passed in 104.16s (0:01:44)
```

Model availability observed with this key on 2026-12-17:

- `GET /v1beta/models` returned HTTP 200 with 52 `generateContent` models.
- `gemini-2.5-flash` returned HTTP 404: no longer available to new users; the
  API error recommended `models/gemini-3.5-flash-lite`.
- `gemini-3.5-flash` returned HTTP 503 (high demand) on a REST probe, and the
  SDK call stalled/retried until timeout.
- `gemini-3.5-flash-lite` worked: a direct SDK smoke through
  `create_chat_model` returned `OK`, and the full live suite passed 9/9.

Live-test calibration notes (no policy weakened):

- Scenario 1 uses a genuinely general teaching question ("Explain why testing
  your code is important when learning Python...") because asking to explain
  "AI agent" reasonably triggers the glossary tool (`Agent` is a glossary term).
  The assertion requires zero tool calls plus a beginner explanation + example.
- Scenario 3's unknown-term honesty check matches negation near "glossary"
  (e.g., "not in our course glossary"); the model called `define_term`, the tool
  reported the term absent, and the reply did not fabricate glossary data.

---

## 7. Live verification status

Recorded on 2026-12-17 after configuring the local, git-ignored `.env`:

| Check | Status |
|---|---|
| Google Gemini live model smoke (T-302) | **Passed** — factory built `ChatGoogleGenerativeAI` with `gemini-3.5-flash-lite`; SDK invocation returned `OK`. |
| Live Gemini suite scenarios 1–9 (`tests/test_live_gemini.py`, T-1005) | **Passed** — `9 passed in 104.16s`, model `gemini-3.5-flash-lite` (teaching without tool, schedule facts, glossary known/unknown, study hours 7.5, quiz withhold/evaluate, memory/isolation, planner `StudyPlan`, streaming + status, low-threshold summarization preservation). |
| Live Gemini planner verification (T-504) | **Passed** — within the live suite: real `response_format=StudyPlan`, `structured_response`, ordered topics and totals. |
| Live Gemini summarization verification (T-705) | **Passed** — within the live suite: low-threshold real summarizer triggered, name fact preserved, next turn succeeded. |
| Streamlit launch with live config | **Passed health check** — headless `streamlit run app.py` served `/_stcore/health` HTTP 200 `ok` and page HTTP 200 with no errors in logs. |
| Vercel/ASGI entrypoint verification (local) | **Passed** — `app.py` now exports top-level `app = st.App(streamlit_app.py)`. `uvicorn app:app` and `streamlit run app.py` both served `/_stcore/health` 200 + page 200; a browser load over uvicorn rendered the full UI with no console errors and Streamlit WebSocket connected (`ws://.../_stcore/stream` 101). Real Vercel deployment was **not** run from this environment. |
| Manual Streamlit smoke with live flows (T-1005, T-906) | **Partially run** — browser smoke over the ASGI/`streamlit run` entrypoint confirmed: UI rendered, schedule tool flow answered Monday/Wednesday 7:00–9:00 PM, same-thread name memory worked, New conversation cleared transcript and lost prior-thread fact, planner generated a validated plan, quiz panel loaded question before Submit with no answer revealed, missing-provider (OpenAI unconfigured) showed safe config banner while Quiz Practice still worked, and provider switch back to Google restored ready state. Full §8.4 click-through not exhaustively recorded. |
| OpenAI live smoke (T-804) | **Not configured** — no OpenAI credentials. Factory dispatch/redaction tests pass offline; optional per spec. |
| Anthropic live smoke (T-804) | **Not configured** — no Anthropic credentials. Factory dispatch/redaction tests pass offline; optional per spec. |

Notes:

- `GEMINI_MODEL` is operator-supplied and account-specific; choose a model
  returned by your account's models list. During setup, `gemini-2.5-flash` was
  unavailable to new users and `gemini-3.5-flash` was high-demand limited;
  `gemini-3.5-flash-lite` worked.
- The API key is stored only in the local `.env` (ignored by `.gitignore`) and
  is redacted in provider config representations. If a key is pasted into chat
  or any shared log, rotate it in Google AI Studio after use.

To rerun:

```powershell
$env:RUN_LIVE_TESTS = "1"
$env:MODEL_PROVIDER = "google"
.\.venv\Scripts\python.exe -m pytest -q -m live tests/test_live_gemini.py -rs
.\.venv\Scripts\python.exe -m streamlit run app.py
# complete the manual checklist in specific.specs.md §8.4
```
