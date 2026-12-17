# Student Helper Agent

A beginner-friendly AI teaching assistant built with **LangChain 1.x** and
**Streamlit**. It helps students learn AI, Python, and LangChain through a
streaming chat assistant with four real LangChain tools, temporary
conversation memory, a validated structured **Study Planner**, and a
deterministic **Quiz Practice** panel that never reveals an answer before
Submit.

The default provider is **Google Gemini**; OpenAI and Anthropic are selectable
from the sidebar with the same agent/tool/UI code and only the selected
provider's credentials.

---

## Features

- **Streaming chat** through `st.chat_input` with progressive assistant text
  and a separate ephemeral tool-progress status. Tool payloads, reasoning, and
  tool arguments are filtered out of the visible answer.
- **Four LangChain tools** registered with the main agent via real
  `create_agent()`:
  - `course_schedule` — local Python and LangChain class days/times.
  - `define_term` — local AI glossary (Agent, Tool, LLM, Prompt, RAG, Memory)
    with definitions and examples; unknown terms are reported honestly.
  - `study_hours` — deterministic study-time arithmetic with strict input
    validation (5 topics × 1.5 hours = 7.5).
  - `quiz_question` — practice questions from the local 24-question bank
    (8 topics × 3 difficulties); quiz content is never LLM-generated.
- **Conversation memory** per `thread_id` using LangGraph's `InMemorySaver`.
  “New conversation” creates a fresh UUID thread and clears the transcript.
- **Provider switching** in the sidebar (Google Gemini / OpenAI / Anthropic).
  Switching starts a fresh conversation and clears the latest plan while
  preserving the quiz attempt; missing credentials for the selected provider
  show a safe banner naming only the missing environment variables.
- **Study Planner** using a separate stateless agent with
  `response_format=StudyPlan`. The Pydantic `StudyPlan` schema validates
  ordered unique topics, hours per topic, consistent rounded total hours, and
  a study tip. Only `result["structured_response"]` is read; invalid plans are
  rejected safely without repairing or overwriting the previous valid plan.
- **Quiz Practice** uses the framework-free deterministic engine and a public
  `QuizView` containing no correct answer, explanation, or correct index until
  Submit. Selecting an option or changing selects reveals nothing; Submit
  grades, shows feedback plus explanation, and increments Attempts/Correct
  counters persisted across provider switches and New conversation.
- **Official `SummarizationMiddleware`** on the main agent compresses older
  checkpoint context at configured token/message thresholds while preserving
  the visible transcript and continuing the conversation.
- **Safe errors** for missing configuration, auth, rate limits, network
  failures, empty responses, mid-stream failures, and planner errors; raw
  provider exception text and secrets are never rendered.
- **Offline deterministic test suite** (pytest + Streamlit `AppTest`), plus an
  opt-in live Gemini suite.

---

## Architecture

```text
                       ┌──────────────────────────────────────────────┐
app.py (ASGI launcher)►│ streamlit_app.py (Streamlit UI, state, tabs)│
 (Vercel / uvicorn /   └──────────────────────┬───────────────────────┘
  streamlit run)                             ▼
                       ┌──────────────────────────────────────────────┐
                       │ config/settings.py  (.env loading, validation│
                       │ ProviderConfig with SecretStr, Settings)     │
                       └──────────────────────┬───────────────────────┘
                                              │ selected provider only
                                 st.cache_resource
                                              ▼
                                  agent/resources.py
                        ┌─────────────┼───────────────────┐
                        ▼             ▼                   ▼
                 main model   summarizer model     planner model
                        │             │                   │
                        ▼             ▼                   ▼
               create_agent()  SummarizationMiddleware  create_agent()
               + 4 tools       (official, on main)      + study_hours
               + MAIN prompt   + InMemorySaver          + response_format=StudyPlan
                        │                                   │
                        ▼                                   ▼
                 agent/streaming.py               result["structured_response"]
                 (v2 messages + updates)                    │
                        │                            schemas/study_plan.py
                        └───────────────► UI rendering ◄────┘

Quiz Practice ──► tools/quiz_engine.py ──► data/quiz_bank.py (local, no LLM)
Chat tools    ──► tools/{schedule,glossary,study,quiz}_tool.py ──► data/ + schemas/
Safe errors   ──► config/errors.py (exception type/status only → fixed messages)
```

### State ownership

| State | Where | Lifetime | Reset by |
|---|---|---|---|
| Visible chat transcript (`chat_messages`) | `st.session_state` | App process/session | New conversation, provider switch |
| Model conversation context (checkpoint) | LangGraph `InMemorySaver` keyed by `thread_id` | App process only | New `thread_id` |
| Current thread ID | `st.session_state["thread_id"]` (UUID4) | Session | New conversation, provider switch |
| Latest validated study plan | `st.session_state["study_plan"]` | Session | Provider switch only (kept on New conversation) |
| Quiz attempt, feedback, counters | `st.session_state["quiz*"]` | Session | Load/Next question starts fresh attempt; counters persist |
| Cached provider agents/models/checkpointer | `st.cache_resource` | App process | Process restart |

The visible transcript and the model checkpoint are intentionally separate:
summarization may replace older model-context messages with a summary while
the student still sees the full transcript. After summarization, the
checkpoint no longer contains the raw older messages.

---

## Quickstart

Requirements: Python 3.11 or 3.12 (verified on Python 3.12.10 on Windows) and
a Google Gemini API key + a Gemini model ID available to your account. No
model ID is hardcoded in the code.

### Windows (PowerShell)

```powershell
cd D:\SMIT\LangChain
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
# Edit .env: set GEMINI_MODEL to a model available to your account and
# GOOGLE_API_KEY to your real key. Never commit .env.
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If PowerShell blocks activation, call the venv Python directly as shown above.
You can also run `streamlit run app.py` after activation, or
`.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8501`.

### macOS / Linux (POSIX)

```bash
cd /path/to/LangChain
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
cp .env.example .env
# Edit .env with GEMINI_MODEL and GOOGLE_API_KEY
streamlit run app.py
# or: uvicorn app:app --host 127.0.0.1 --port 8501
```

The app opens in your browser (default `http://localhost:8501`). Stop with
`Ctrl+C`.

### Configuration (`.env`)

Copy `.env.example` to `.env`. The app calls `load_dotenv(override=False)` once
at startup, so variables already set in your shell win over `.env` values.
Importing `config.settings` never reads `.env` or requires credentials.

| Variable | Purpose | Default / notes |
|---|---|---|
| `MODEL_PROVIDER` | Initial provider: `google`, `openai`, or `anthropic` | `google` when unset/blank |
| `GEMINI_MODEL` | Gemini model ID for Google provider | Required when Google is selected; replace the placeholder `your-supported-gemini-model` |
| `GOOGLE_API_KEY` | Gemini API key | Required when Google is selected; replace `your_google_api_key` |
| `OPENAI_MODEL` / `OPENAI_API_KEY` | OpenAI model/key | Only required if OpenAI is selected |
| `ANTHROPIC_MODEL` / `ANTHROPIC_API_KEY` | Anthropic model/key | Only required if Anthropic is selected |
| `GEMINI_SUMMARIZER_MODEL` / `OPENAI_SUMMARIZER_MODEL` / `ANTHROPIC_SUMMARIZER_MODEL` | Optional dedicated summarizer model per provider | Empty/unset falls back to that provider's main model |
| `SUMMARIZATION_TRIGGER_TOKENS` | Approximate token threshold to trigger summarization | `4000` |
| `SUMMARIZATION_TRIGGER_MESSAGES` | Message-count threshold to trigger summarization | `40` |
| `SUMMARIZATION_KEEP_MESSAGES` | Most recent messages kept after summarization | `12`; must be smaller than `SUMMARIZATION_TRIGGER_MESSAGES` |

Only the currently selected provider's model and key variables are validated;
other providers may be left empty. Threshold variables must be positive
integers. Change values in `.env`, then restart the Streamlit process.

> Provider placeholder values (`your_google_api_key`,
> `your-supported-gemini-model`) are rejected so an unedited `.env.example`
> cannot look configured.

---

## Running

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Also supported:

```powershell
.\.venv\Scripts\python.exe app.py
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8501
```

## Deploy on Vercel

This repo is prepared so Vercel can detect a Python entrypoint:

- `app.py` exports a top-level ASGI `app` (`app = st.App("streamlit_app.py")`).
  This fixes the Vercel error: *"Found app.py but it does not export a
  top-level \"app\", \"application\", or \"handler\" variable."*
- `streamlit_app.py` contains the Streamlit UI.
- `requirements.txt` contains the pinned runtime dependencies (including
  `streamlit`, which provides the ASGI server dependencies used by `st.App`).

### Vercel project settings

1. Import/connect the GitHub repo in Vercel (framework preset can remain
   "Other"; Vercel detects Python from `requirements.txt` / `app.py`).
2. Add Environment Variables in Vercel Project Settings (do **not** upload
   `.env`):
   - `MODEL_PROVIDER` = `google` (or `openai` / `anthropic`)
   - `GEMINI_MODEL` = a Gemini model ID available to your account
   - `GOOGLE_API_KEY` = your Google AI Studio / Gemini API key
   - Optional: `GEMINI_SUMMARIZER_MODEL`, summarization threshold vars.
   - If using OpenAI/Anthropic instead, set that provider's `*_MODEL` and
     `*_API_KEY` vars and select that provider.
3. Deploy the `main` branch.

### Important Vercel/runtime caveats

- **Secrets:** set keys in Vercel Environment Variables. Never commit `.env` or
  paste keys into source/docs.
- **WebSockets / streaming:** Streamlit uses a WebSocket connection for UI
  updates and chat streaming. Vercel Python WebSocket support is beta and
  depends on Fluid compute/function settings; if the UI loads but does not
  update, check Vercel function logs and WebSocket support for your plan.
- **Ephemeral memory:** `InMemorySaver` and `st.cache_resource` are
  process-local. Conversation memory resets on cold starts, redeploys, and is
  not shared across serverless instances.
- **Function limits:** LLM calls + summarization can take longer than short
  serverless limits. If you hit timeouts, use a shorter prompt, a faster model,
  or deploy on a long-running Streamlit host.
- **Best-effort alternative:** for the most native Streamlit runtime, deploy the
  same repo to Streamlit Community Cloud (`streamlit_app.py` as the app file,
  secrets in Community Cloud settings). The Vercel entrypoint in this repo is
  for Vercel's Python runtime.

This Vercel path was validated locally (`uvicorn app:app` served `/` and
`/_stcore/health` HTTP 200, and the Streamlit UI loaded with an active
WebSocket), but it has not been deployed on a real Vercel account from this
environment.

### Example flows

1. **Class schedule** — click the quick prompt “When is my Python class?” (it
   only pre-fills the input; press Enter/send). The agent calls
   `course_schedule`; a friendly status (`Checking your class schedule...`)
   appears separately and the answer states Monday and Wednesday,
   7:00 PM–9:00 PM. Ask “When is my LangChain class?” for Saturday,
   3:00 PM–6:00 PM.
2. **General teaching** — “Explain why testing your code is important when
   learning Python.” answers without calling a tool and gives a beginner
   explanation plus example. (Glossary terms such as “AI agent” should call
   `define_term`.)
3. **Glossary** — “What does RAG mean?” calls `define_term` with a definition
   and example. An unknown term returns an honest not-in-glossary message;
   any outside explanation must be labelled general knowledge.
4. **Study hours** — “I have five topics and 1.5 hours per topic. How much
   time do I need?” calls `study_hours` and reports 7.5 hours.
5. **Chat quiz** — “Give me a quiz about RAG.” calls `quiz_question` and
   presents the question/options while withholding the answer until your
   attempt. Follow-up answers are evaluated with an explanation. See the
   limitation below: chat quiz answers are in the model's context.
6. **Deterministic Quiz Practice tab** — choose a topic and difficulty, press
   **Load question**, select one option, and press **Submit answer**. Nothing
   about correctness or explanation is shown until Submit; counters update
   and **Next question** clears feedback and hides the old answer. Works with
   no API key.
7. **Memory** — say “My name is Hassan.” then ask “What is my name?” in the
   same thread. Press **New conversation** to get a fresh thread ID and empty
   transcript; the new conversation does not know the old name.
8. **Study Planner tab** — enter e.g. “Plan LangChain basics, Tools, and
   Memory. 1.5 hours per topic.” and press **Create study plan**. Validated
   topics render in order with hours per topic, total hours, and a tip.
   Invalid model output shows a safe error and preserves the previous valid
   plan.
9. **Provider switching** — select another provider in the sidebar. A new
   conversation starts (new thread ID, transcript and study plan cleared; quiz
   preserved). If that provider's env vars are missing, a safe banner names
   only the missing variables and disables chat/planner while Quiz Practice
   stays usable.

### Streaming: `messages` vs `updates`

The source of truth is `agent/streaming.py` using real
`agent.stream(..., stream_mode=["messages", "updates"], version="v2")`:

- **`messages` mode** streams LLM/model output chunks. It includes assistant
  text deltas, **and also** tool-call chunks (with arguments), ToolMessage
  results, reasoning/thinking blocks, and middleware/summarizer model calls.
  Those non-answer events are *not* the same thing as token-by-token visible
  text: the adapter keeps only `AIMessageChunk` text from the agent's own
  `model` node and filters everything else. Multiple deltas may be words,
  whitespace, or chunks from a content-block list.
- **`updates` mode** reports completed agent-step/node updates, not
  token-by-token text. The adapter uses these only to emit one fixed,
  argument-free tool status per tool call ID and as a one-time fallback when
  a model step returns completed text without streaming deltas.

Streaming events are therefore not identical to provider tokens, and the
final saved answer is the accumulated visible text only.

---

## Bootcamp concept map

| Concept | Where to look | What to notice |
|---|---|---|
| `create_agent()` | `agent/main_agent.py`, `agent/planner_agent.py` | Real LangChain agent factory builds the model/tool loop; main agent gets 4 tools, canonical system prompt, checkpointer, and middleware. |
| Tool calling / `@tool` | `tools/*.py`, `tools/__init__.py`, `data/` | Each tool is a normal Python function decorated with `@tool`, with typed schemas/validation and local deterministic data; the model decides when to call them. |
| Memory & threads | `agent/main_agent.py` (`new_thread_id`, `thread_config`), `app.py` | `InMemorySaver` checkpoints messages per `thread_id`; prior UI messages are never re-sent by the UI—the checkpointer owns model context. |
| Structured output | `schemas/study_plan.py`, `agent/planner_agent.py` | Pydantic `StudyPlan` + `response_format=StudyPlan`; read only `structured_response`; revalidate; reject invalid output safely. |
| Streaming | `agent/streaming.py`, `app.py` | v2 dual-mode stream adaptation, safe filtering, friendly statuses, fallback dedupe by message ID, progressive `consume_stream_events`. |
| Middleware / summarization | `agent/prompts.py` (`SUMMARY_PROMPT`), `agent/main_agent.py` (`build_summarization_middleware`) | Official `SummarizationMiddleware` with approximate token/message triggers, keep-recent behavior, and fact-preserving custom prompt. |
| Provider abstraction | `config/settings.py`, `agent/model_factory.py`, `agent/resources.py` | One factory with lazy provider imports, explicit model/key forwarding, `SecretStr`, only selected provider required, shared cached resources. |
| Deterministic business logic | `tools/quiz_engine.py`, `schemas/study_plan.py`, `data/*` | Framework-free quiz shuffle/grade and Decimal hours arithmetic that tests exercise without an LLM. |
| Prompt engineering | `agent/prompts.py` | Canonical teaching/tool policy, quiz withholding rule, planner redirect, summarizer fact rules. |
| Error handling / security | `config/errors.py`, `config/settings.py`, `.gitignore`, `.env.example` | Fixed safe messages from exception type/status only; no raw exception text, keys, or tracebacks in UI/logs. |
| Streamlit UI & testing | `app.py`, `tests/test_app.py`, `tests/test_quiz_ui.py` | Session state, `st.cache_resource`, quick-prompt prefill, tabs/forms, no-leak quiz state machine, AppTest offline coverage. |

---

## Testing

All tests run from the repository root using the project venv.

### Offline suite (default)

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

POSIX: `.venv/bin/python -m pytest -q`

- No network calls, no real API keys, deterministic.
- Latest recorded run (2026-12-17):
  **`346 passed, 9 skipped in 31.05s`**. The 9 skipped tests are the opt-in
  live Gemini tests.
- Coverage includes tools/data, quiz bank + engine + no-leak AppTest, settings
  and secret redaction, `.env.example`/`.gitignore` security assertions, model
  factory dispatch for all three providers, real `create_agent` agents with
  scripted models, tool loops, memory/isolation, streaming v2 adapter against
  both fixtures and a real agent graph, `SummarizationMiddleware` trigger and
  failure behavior, planner schema/service, and AppTest UI flows/errors.

### Live Gemini suite (opt-in, uses real API calls)

```powershell
$env:RUN_LIVE_TESTS = "1"
$env:MODEL_PROVIDER = "google"
# Set GEMINI_MODEL and GOOGLE_API_KEY in the environment or local .env first.
.\.venv\Scripts\python.exe -m pytest -q -m live tests/test_live_gemini.py
```

POSIX:

```bash
RUN_LIVE_TESTS=1 MODEL_PROVIDER=google pytest -q -m live tests/test_live_gemini.py
```

The live suite covers scenarios 1–9 from the specification: general teaching
without a tool, Python/LangChain schedule tool facts, glossary known/unknown
terms, study hours 5 × 1.5 = 7.5, chat quiz withholding then attempt
evaluation, same-thread memory vs fresh thread, real structured planner
(`structured_response` + 3-topic/2-hour order/count/total), multiple streamed
text events plus tool status matching accumulated deltas, and low-threshold
live summarization preserving the name fact with the next turn succeeding.
Assertions are semantic (facts/tool usage/schema), not exact prose. Missing
credentials or `RUN_LIVE_TESTS != 1` cause clear skips with no network calls.
The missing-key configuration scenario (10) is covered offline.

**Latest live result (2026-12-17):** **`9 passed in 104.16s`** using
`GEMINI_MODEL=gemini-3.5-flash-lite` and an operator-supplied Google AI Studio
key in the local, git-ignored `.env`. A direct SDK smoke call through the
factory also returned `OK`, and a headless Streamlit launch served
`/_stcore/health` HTTP 200 `ok` with page HTTP 200. Model IDs are
account-specific: during setup, `gemini-2.5-flash` returned 404 (no longer
available to new users) and `gemini-3.5-flash` returned 503 (high demand);
list available models with your key and pick one that supports
`generateContent`. OpenAI and Anthropic live smoke tests remain optional and
not configured (no keys; factory dispatch is tested offline with
monkeypatched classes). The manual browser checklist in `specific.specs.md`
§8.4 has not been completed. The key is never recorded in this repository.
See `docs/api-verification.md`.

---

## Security and privacy

- **API keys are stored as `pydantic.SecretStr`** in `ProviderConfig`; `repr`
  and `str` redact them. No widget accepts or displays a key; the sidebar only
  shows the configured model name.
- **Errors are mapped to fixed safe messages** by `config/errors.py` using
  exception types/status codes only. Raw provider exception text (which may
  include keys, URLs, or headers) is never shown to the student or logged.
  Application logs contain only event labels, exception class names/categories
  where applicable—never secrets.
- **Only the selected provider is validated/used.** `.env.example` contains
  placeholders only; `.env`, `.env.*`, `.streamlit/secrets.toml`, `.venv/`,
  caches, and editor files are ignored by git.
- **Input limits:** chat messages are limited to 4,000 characters (UI
  `max_chars` plus service validation); planner requests are limited to 1,000
  characters before any model call; tool schemas enforce numeric bounds and
  reject booleans/NAN/infinity/non-numeric values. The UI uses native
  Streamlit components (no `unsafe_allow_html`).
- **Privacy:** messages you send in chat and planner requests are sent to the
  selected model provider as normal operation. Do not paste passwords, API
  keys, or sensitive personal data into the app. Memory is temporary and
  process-local—not a database.
- **Chat quiz caveat:** the `quiz_question` tool returns the correct answer and
  explanation to the main model so it can evaluate attempts. That means chat
  quiz answers live in the model's conversation context and cannot be strictly
  hidden from prompt injection/model error. The **Quiz Practice panel** is the
  strictly no-leak path because it uses the local deterministic engine and
  public view without exposing answer data before Submit.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Sidebar error “Configuration for Google Gemini is incomplete: GEMINI_MODEL / GOOGLE_API_KEY is missing or still a placeholder…” | Copy `.env.example` to `.env` and set a real model ID and key (or set shell env vars), then restart Streamlit. Only the selected provider needs values. The banner names only missing variable names. |
| “Invalid MODEL_PROVIDER value. Supported providers: google, openai, anthropic.” | Fix `MODEL_PROVIDER` in `.env` or the shell; values are case-insensitive. |
| “SUMMARIZATION_KEEP_MESSAGES must be smaller than SUMMARIZATION_TRIGGER_MESSAGES.” | Use positive integers where keep < message trigger (e.g., 12 < 40). |
| Selecting a provider shows a banner and disables chat/planner | That provider's model/key env vars are missing or placeholders. The previous provider still has cached resources; switch back or configure the provider and restart. Quiz Practice remains usable. |
| Quiz Practice works but chat/planner is disabled | Expected when provider configuration is incomplete—the deterministic quiz panel requires no API key. |
| “The selected model provider rejected the API credentials…” | Check the selected provider's key in `.env` and restart. No raw provider message is displayed by design. |
| “The model provider is rate-limiting requests…” or network error | Wait and retry; check connectivity. Failed turns leave a marked incomplete assistant record and the page stays usable. |
| Empty or partial answer marked incomplete | The turn ended without visible text or failed mid-stream. Retry on the same thread; if the problem continues, start a new conversation. |
| Summarizer fails | LangChain's middleware retries 3 attempts, then the error is mapped to a safe generic message recommending a new conversation. While the summarizer stays broken, that thread keeps failing; once healthy again, the same thread can continue and summarize pending history. |
| Planner says it couldn't create a valid study plan | The model returned missing/invalid structured output. Rephrase and resubmit; the previous valid plan is preserved. Ensure the request asks for a study plan (1–1000 characters). |
| `pip install` fails on this Windows machine for `meteorjson` | Local Application Control blocks its DLL. Use the pinned versions in `requirements.txt` (`langchain 1.5.3`, `langgraph 1.3.1`, `langgraph-sdk 0.4.15`), which were verified for this project. See `docs/api-verification.md`. |
| Live tests skip | They require `RUN_LIVE_TESTS=1`, `MODEL_PROVIDER=google`, `GEMINI_MODEL`, and `GOOGLE_API_KEY`. The skip reason names the missing condition; run without opt-in for offline tests. |

---

## Honest limitations

1. **Temporary memory:** `InMemorySaver` is process-local and erased on app
   restart; it is not shared across multiple workers or a database.
2. **Chat quiz vs panel:** chat quiz answers are in the model's context and
   cannot be strictly hidden; only the deterministic Quiz Practice panel
   guarantees no pre-Submit reveal.
3. **Model-dependent live behavior:** live answers, tool compliance, and
   summarizer quality depend on the operator-supplied provider model; model
   IDs vary by account and change over time. The live Gemini suite passed
   using `gemini-3.5-flash-lite` on 2026-12-17; other models or accounts may
   behave differently (`gemini-2.5-flash` was not available to new users and
   `gemini-3.5-flash` was high-demand limited during setup).
4. **Approximate summarization thresholds:** the default middleware token
   counter is an approximation (not an exact provider tokenizer count), so
   token thresholds are approximate estimates. Summarization adds extra model
   calls and can fail.
5. **Transcript vs checkpoint:** after summarization, the visible transcript
   still shows earlier messages but the agent checkpoint contains a summary
   plus recent messages instead of the raw older messages.
6. **Planner scope:** the planner is for study-plan requests; schema
   validation ensures a valid `StudyPlan` shape/consistency but cannot make an
   unrelated request meaningful.
7. **Optional providers:** OpenAI/Anthropic are wired and offline-tested with
   monkeypatched classes, but no live OpenAI/Anthropic call has been verified
   here (no keys configured).
8. **Package pin deviation:** `langchain 1.5.3` / `langgraph 1.3.1` /
   `langgraph-sdk 0.4.15` are pinned due to the local Application Control
   block on `meteorjson`; all used APIs were verified against these versions
   and no required LangChain component was silently replaced.
9. **AppTest scope:** offline AppTest covers layout, config banners, streaming
   outputs (including a real scripted agent tool loop), errors, memory,
   provider lifecycle, planner states, and quiz no-reveal behavior. The live
   Gemini suite and a Streamlit launch health check passed, but the manual
   browser visual checklist in `specific.specs.md` §8.4 was not completed.

See `specific.specs.md` §10 for the canonical limitations and
`docs/api-verification.md` for detailed probe evidence and live-verification
status.

---

## Project structure

```text
app.py                      ASGI launcher for Vercel/uvicorn; exports top-level `app`
streamlit_app.py            Streamlit UI + pure state/validation helpers
config/
  settings.py               Provider metadata, env validation, SecretStr config
  errors.py                 Domain errors, fixed safe messages, classify_error
data/
  schedule.py               Local course schedule data
  glossary.py               Local AI glossary data
  quiz_bank.py              24-question local bank + invariants
  normalization.py          Shared key normalization
schemas/study_plan.py       StudyPlan Pydantic schema + Decimal hours helper
tools/
  schedule_tool.py          course_schedule
  glossary_tool.py          define_term
  study_tool.py             study_hours
  quiz_engine.py            Framework-free quiz engine
  quiz_tool.py              quiz_question + engine re-exports
  __init__.py               TOOLS tuple
agent/
  prompts.py                MAIN / PLANNER / SUMMARY prompts
  model_factory.py          Lazy provider builders (only SDK import location)
  main_agent.py             create_agent wiring, checkpointer, summarization
  planner_agent.py          StudyPlan structured-output agent + service
  resources.py              Per-provider cached resources builder
  streaming.py              LangGraph v2 stream adapter + consumer
tests/                      Offline pytest + AppTest suite + opt-in live Gemini
docs/api-verification.md    API probe evidence, versions, deviations, live status
specific.specs.md           Canonical specification v1.1
plan.md / task.md           Plan and task checklist with verification evidence
requirements.txt            Pinned runtime dependencies
requirements-dev.txt        Runtime + pytest
.env.example                Safe placeholders for all env variables
```
