# Task Checklist — Student Helper Agent

**Spec:** `specific.specs.md` v1.1 · **Plan:** `plan.md`  
**Status:** `[ ]` not started · `[/]` in progress · `[x]` done with verification evidence · `[!]` blocked (state why)  
**Rule:** Do not check a task until its "Done when" verification has actually passed. Record the command/evidence in the task or final report. Live checks without credentials stay `[!]`, never `[x]`.

---

## Phase 0 — Baseline and API verification

- [x] **T-001 — Create environment and install baseline packages**
  - Create `.venv` with Python 3.12; install `langchain`, `langgraph`, `langchain-google-genai`, `langchain-openai`, `langchain-anthropic`, `streamlit`, `pydantic`, `python-dotenv`, `pytest` at the baseline versions in spec §4.1 (or newer after confirming compatibility).
  - Freeze exact verified versions into `requirements.txt`; create `requirements-dev.txt` with `-r requirements.txt` and pytest tooling.
  - Done when: a fresh shell can activate `.venv` and import all direct packages without error.

- [x] **T-002 — Verify `create_agent`, checkpointer, and middleware signatures**
  - Probe installed source/docs for `create_agent`, `InMemorySaver`, `SummarizationMiddleware` parameters, deprecated names, and trigger/keep tuple semantics.
  - Write `docs/api-verification.md` with commands/snippets and findings.
  - Done when: spec §4.3 items 1–3 and 5–6 are answered with evidence; any mismatch is flagged for spec update.

- [x] **T-003 — Capture real streaming v2 shapes and structured-output behavior**
  - Probe a text-only agent turn, a tool-call turn, a final answer, and planner `response_format=StudyPlan` with tools using the installed versions (fake model if needed; live Gemini if key available).
  - Record exact chunk keys, node names, `AIMessageChunk` locations, `updates` structure, and structured-output strategy/result in `docs/api-verification.md`.
  - Done when: adapter/test fixtures can be written from observed shapes; planner strategy (`response_format=StudyPlan` vs documented `ToolStrategy`) is decided.

- [x] **T-004 — Select and prove offline fake/scripted model strategy**
  - Determine how tests will drive real `create_agent` tool loops, memory, streaming, middleware, and structured output without network calls.
  - Add a small spike test proving the chosen fake/scripted approach works with the installed packages.
  - Done when: `docs/api-verification.md` documents the approach and a throwaway/initial test passes offline.

- [x] **T-005 — Finalize dependency files and update spec/plan for deviations**
  - Pin settled versions; record any approved API deviations in `docs/api-verification.md`, spec, and plan before feature work relies on them.
  - Done when: Phase 0 exit gate in `plan.md` is satisfied and T-002..T-004 are complete.

---

## Phase 1 — Skeleton and configuration foundation

- [x] **T-101 — Scaffold repository structure and ignore rules**
  - Create package directories/files per spec §3.3 with `__init__.py` files.
  - Add `.gitignore` covering `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `.streamlit/secrets.toml`.
  - Done when: folders import cleanly and `.gitignore` assertions pass.

- [x] **T-102 — Create safe `.env.example` and configuration docs placeholder**
  - Add every variable from spec §5.10.1 with placeholders/empties and short comments; no real keys.
  - Done when: file matches spec variable names and contains no credential-looking real values.

- [x] **T-103 — Implement `config/settings.py`**
  - Add immutable `ProviderSpec` table for google/openai/anthropic (model env, summarizer env, key env, label).
  - Add `ProviderConfig` with `SecretStr`, `Settings`, `get_provider_config(provider, environ=None)`, `load_settings(environ=None)`, `ConfigurationError`.
  - Validate default provider, selected provider model/key, summarization integer bounds (`keep < trigger_messages`); default summarizer model to provider main model; no import-time env loading.
  - Ensure repr/str redact secrets; errors list variable names only.
  - Done when: `tests/test_settings.py` passes offline with monkeypatched env.

- [x] **T-104 — Implement safe error mapper**
  - Add pure helper mapping exceptions/config errors to error categories and safe user messages per spec §7 (auth, rate limit, timeout/network, generic, config). Never include raw exception text, keys, headers, or URLs in UI messages.
  - Done when: unit tests feed fake key-bearing exceptions and assert the key never appears in output.

- [x] **T-105 — Add startup/env loading helper**
  - Implement app-startup-only `.env` loading via `load_dotenv(override=False)` (callable from `app.py`, not import side effect) and confirm real env wins.
  - Done when: tests confirm importing settings does not load `.env`, and explicit startup loader respects existing variables.

---

## Phase 2 — Tools, data, and quiz engine

- [x] **T-201 — Schedule data, `course_schedule`, and tests**
  - Implement `data/schedule.py` with structured Python/LangChain schedule data, canonical names, and aliases; no formatting-only blobs.
  - Implement `@tool course_schedule(course_name: str) -> str` with normalization, found/unknown/empty messages, no fuzzy matching, no invented fields.
  - Done when: `tests/test_schedule_tool.py` passes (Python, LangChain, case/whitespace/punctuation/aliases, unknown, empty, metadata).

- [x] **T-202 — Glossary data, `define_term`, and tests**
  - Implement `data/glossary.py` with Agent, Tool, LLM, Prompt, RAG, Memory: aliases, simple definition, practical example.
  - Implement `@tool define_term(term: str) -> str` with normalization and graceful not-in-glossary message.
  - Done when: `tests/test_glossary_tool.py` passes for every term, aliases, case/whitespace, unknown, empty, output labels.

- [x] **T-203 — Shared total-hours helper, `study_hours`, and tests**
  - In `schemas/study_plan.py`, implement `calculate_total_hours(topics_count, hours_per_topic)` using `Decimal`, `ROUND_HALF_UP`, 2 decimals, module bounds (topics ≤1000, hours ≤1000, total ≤10000).
  - Implement `@tool study_hours(topics: int, hours_per_topic: float) -> str` with strict validation (reject bool, zero/negative, non-finite, non-numeric), readable success/failure messages.
  - Done when: `tests/test_study_tool.py` passes including 5 × 1.5 = 7.5, rounding, invalid types/values/bounds, and `.invoke` input handling.

- [x] **T-204 — Quiz bank with invariant checks**
  - Implement `data/quiz_bank.py`: ≥24 questions covering every one of 8 topics × 3 difficulties, 4 unique options each, `correct_index`, explanation, stable unique IDs, topic/difficulty aliases.
  - Done when: bank validation tests pass and cover all 24 topic/difficulty cells.

- [x] **T-205 — Deterministic quiz engine**
  - Implement normalization, `create_quiz_view` (shuffled public view with `option_id`, no answer/explanation/correct index), `grade_quiz`, `pick_quiz_question` with injectable RNG; domain `QuizRequestError` for unsupported topic/difficulty.
  - Done when: tests prove serialization/repr of public view leaks no answer data; shuffle covers all options; grading returns correct/incorrect feedback; unsupported values raise meaningful errors.

- [x] **T-206 — `quiz_question` tool and tests**
  - Implement `@tool quiz_question(topic: str, difficulty: str) -> str` using the engine: normalized request, friendly unsupported message, shuffled lettered options, correct answer letter matching shuffle, explanation; description states local bank, not LLM-generated.
  - Done when: `tests/test_quiz_tool.py` passes all engine/tool cases and `tools/__init__.py` exports all four tools with expected names.

---

## Phase 3 — Model factory (Google path)

- [x] **T-301 — Implement `agent/model_factory.py` Google builder**
  - Add lazy provider builder imports; build `ChatGoogleGenerativeAI` with explicit `model=` and the API-key keyword verified in T-002; accept optional model override.
  - Convert missing SDK/constructor credential errors to `ConfigurationError` with install/fix hint and no secret values.
  - Done when: tests with monkeypatched provider class assert dispatch and kwargs; only this module imports `langchain_google_genai`; no network needed.

- [x] **T-302 — Live Google smoke (if credentials exist)**
  - Run a minimal model invocation using `get_provider_config("google")` and the factory. Record model ID/date/result in `docs/api-verification.md`.
  - Done when: smoke succeeds, or task is marked `[!]` with "no Gemini credentials available".
  - **Status (2026-12-17):** `[x]` verified via local git-ignored `.env`: models list HTTP 200; direct factory (`ChatGoogleGenerativeAI`) smoke with `gemini-3.5-flash-lite` returned `OK`. (`gemini-2.5-flash` returned 404 no longer available to new users; `gemini-3.5-flash` returned 503 high demand during setup.)

---

## Phase 4 — Main agent, prompt, and memory

- [x] **T-401 — Write canonical prompts module**
  - Create `agent/prompts.py` with `MAIN_SYSTEM_PROMPT` matching spec §FR-06 (tool policy, honesty, quiz withhold rule, planner redirect, no-secret rule).
  - Done when: prompt content tests assert each required policy phrase/behavior and there is no duplicated prompt text elsewhere.

- [x] **T-402 — Implement `build_main_agent`**
  - Use real `create_agent(model=..., tools=..., system_prompt=MAIN_SYSTEM_PROMPT, checkpointer=..., middleware=...)`; four tools only; no Streamlit imports.
  - Done when: wiring test verifies real builder receives four expected tools, prompt, checkpointer, and middleware argument; scripted general-question test answers without a tool.

- [x] **T-403 — Implement conversation identity and checkpointer helpers**
  - Add `InMemorySaver` resource creation, `new_thread_id()` UUID4, and thread config helper.
  - Done when: tests verify checkpointer type, distinct UUIDs, and same config shape used by invoke/stream.

- [x] **T-404 — Scripted tool-loop tests for all four tools**
  - Use the T-004 fake/scripted strategy with real `create_agent`: schedule lookup, glossary lookup, study-hours calculation, quiz question; verify tool result returns to the model and final answer is produced; greeting calls no tool.
  - Done when: `tests/test_main_agent.py` passes all tool-loop and prompt checks offline.

- [x] **T-405 — Memory continuity and isolation tests**
  - Test same-thread history reaches the model and a history-aware fake answers "What is my name?"; different thread lacks the fact; new thread ID clears context.
  - Done when: `tests/test_memory.py` passes offline and proves both state storage and context passed to the model.

---

## Phase 5 — StudyPlan schema and planner agent

- [x] **T-501 — Implement `StudyPlan` model and validators**
  - Fields/bounds/descriptions per spec §5.8.1; strip topics, reject blank/duplicate case-insensitively, preserve order; validate finite positive numbers; validate `abs(total_hours - calculate_total_hours(len(topics), hours_per_topic)) <= 0.01`; tip limits; `extra="forbid"`.
  - Done when: `tests/test_study_plan.py` schema tests pass for valid plans, every invalid case, and rounded-consistent totals.

- [x] **T-502 — Add planner prompt and agent builder**
  - Add `PLANNER_SYSTEM_PROMPT` per spec §5.8.2; implement `build_planner_agent(model)` with `study_hours`, short prompt, `response_format=StudyPlan` (or documented explicit `ToolStrategy(StudyPlan)` from T-003), no checkpointer/middleware.
  - Done when: builder wiring test passes offline and confirms `study_hours` plus structured-output strategy.

- [x] **T-503 — Implement `generate_study_plan` service and error handling**
  - Validate request non-empty/trimmed/≤1000 chars before invoke; invoke as single user message; read `result.get("structured_response")`; ensure `StudyPlan` type/revalidation; map missing/wrong/invalid/API errors to `PlanGenerationError` with safe message.
  - Done when: mocked-invoke tests pass for success, missing key, `None`, wrong type, invalid plan, provider error, empty/oversized input (model not called).

- [x] **T-504 — Live Gemini planner verification (if credentials exist)**
  - Run real structured planning for "Plan LangChain basics, 1 hour per topic." and a fixed 3-topic/2-hour request; verify validated `StudyPlan`, order, and totals.
  - Done when: live results recorded, or `[!]` blocked with missing-credential note.
  - **Status (2026-12-17):** `[x]` live run passed as part of `tests/test_live_gemini.py` (9 passed in 104.16s, `gemini-3.5-flash-lite`): validated `structured_response` `StudyPlan`, ordered 3 topics/2h, count and total 6.0.

---

## Phase 6 — Streaming adapter

- [x] **T-601 — Implement streaming event types and adapter**
  - Implement `StreamEvent` (`text`/`status`), `stream_agent_turn(agent, message, thread_id)` with `stream_mode=["messages","updates"]`, `version="v2"`, config thread ID.
  - Filter only agent model text chunks: no tool args, tool results, reasoning, or middleware/summarizer model chunks; emit friendly status once per tool call ID; per-step fallback without duplicates; raise `EmptyAssistantResponseError` on empty turn.
  - Done when: `tests/test_streaming.py` adapter tests pass with v2-shaped fixtures from T-003.

- [x] **T-602 — Test statuses, filtering, fallback, and thread config**
  - Cover every tool status label, unknown tool, dedupe, reasoning/tool-call exclusion, `ToolMessage` exclusion, no duplicate final text when updates also carry final AI message, fallback yields completed text once, chunk ordering, error propagation, and correct `thread_id` passed to fake agent.stream.
  - Done when: `tests/test_streaming.py` covers all listed cases offline.

- [x] **T-603 — Add progressive consumer logic and tests**
  - Implement a Streamlit-independent consumer (or app helper) that iterates events, calls a text callback with accumulated markdown per delta, calls a separate status callback, and produces final text.
  - Done when: spy-callback test proves ≥2 progressive text updates for a multi-delta stream, statuses never enter final answer, and final accumulation equals concatenated deltas exactly.

---

## Phase 7 — Summarization middleware

- [x] **T-701 — Add fact-preserving summary prompt**
  - Add `SUMMARY_PROMPT` containing `{messages}` and instructions to preserve student name/shared facts, goals, preferences, relevant course/tool facts, decisions, unresolved questions, and teaching context without inventing facts.
  - Done when: prompt test verifies placeholder presence and preservation instructions; placeholder verified again against installed middleware via T-702 test.

- [x] **T-702 — Implement and unit-test middleware builder**
  - Build official `SummarizationMiddleware(model=..., trigger=[("tokens", ...), ("messages", ...)], keep=("messages", ...), summary_prompt=SUMMARY_PROMPT)` from validated settings and active provider's summarizer model (dedicated or main).
  - Done when: tests assert instance type and all params, including custom small thresholds.

- [x] **T-703 — Wire middleware into main-agent assembly builder**
  - Ensure the assembly builder (models injected) that combines model + tools + checkpointer + `[SummarizationMiddleware]` passes the actual middleware instance to real `create_agent`; the planner builder receives none.
  - Done when: wiring test proves the actual middleware instance is passed to the main agent and absent from planner.

- [x] **T-704 — Test trigger, continuity, fact retention, and failure**
  - Use fake main/summarizer models and low thresholds: confirm older state is summarized/reduced, recent messages kept, next turn succeeds, summary facts reach the model; test summarizer exception at boundary, safe message, and whether same thread remains usable (document if not).
  - Done when: `tests/test_summarization.py` passes offline and evidence shows summarization actually triggered.

- [x] **T-705 — Live Gemini summarization verification (if credentials exist)**
  - With low thresholds and real Gemini models, state a name/fact, converse past threshold, verify summary triggered, next turn responds, and name fact remains available.
  - Done when: live result recorded, or `[!]` blocked with credential note.
  - **Status (2026-12-17):** `[x]` live low-threshold summarization scenario passed in `tests/test_live_gemini.py` (9 passed total, 104.16s, `gemini-3.5-flash-lite`); real summarizer triggered, name fact preserved, next turn succeeded.

---

## Phase 8 — Provider switching and resource builders

- [x] **T-801 — Add OpenAI and Anthropic builders to the factory**
  - Add lazy builders for `ChatOpenAI` and `ChatAnthropic` using verified model/API-key kwargs; optional dedicated summarizer model per provider; clear missing-SDK errors.
  - Done when: factory tests dispatch all three providers correctly with monkeypatched classes and pass model override.

- [x] **T-802 — Test provider isolation and credential rules**
  - Verify only selected provider model/key are required; unused provider vars absent is fine; missing selected var errors name only env vars; tools/prompts import/behavior unchanged when env changes; secret redaction holds for all three.
  - Done when: `tests/test_model_factory.py` and `tests/test_settings.py` pass all provider cases offline.

- [x] **T-803 — Implement cached provider resource builders**
  - Add functions that, for a selected provider, resolve config, create main/planner/summarizer models, reuse a single process checkpointer, and return main agent (with middleware), planner agent, and display metadata.
  - Done when: tests show same checkpointer reused, provider-specific models passed, planner stateless, no rebuilding by helpers themselves; Streamlit caching added at UI boundary in T-901.

- [!] **T-804 — Optional live OpenAI/Anthropic smoke**
  - If keys/models are configured, run a basic factory+agent smoke and record results. Otherwise mark not configured (not a blocker).
  - Done when: result or explicit skipped/not-configured note recorded in `docs/api-verification.md`.
  - **Status (2026-12-17):** `[!]` not configured: no OpenAI/Anthropic credentials. Optional per spec, not a blocker; factory dispatch/redaction tests pass offline.

---

## Phase 9 — Streamlit interface

- [x] **T-901 — Build app bootstrap, sidebar, and session state**
  - `st.set_page_config`, title/description, three tabs; load dotenv/settings at startup; initialize `thread_id`, `chat_messages`, `provider`, `study_plan`, `quiz`, `is_streaming`.
  - Sidebar: name/purpose, provider select (default from env), read-only model, provider status banner (missing env names only), New conversation, truncated thread ID, temporary-memory caption. No secret inputs/displays.
  - Cache checkpointer/resource builders with `st.cache_resource`.
  - Done when: AppTest renders layout/sidebar with mocked settings and missing-key banner disabling LLM actions.

- [x] **T-902 — Implement Chat tab**
  - Render `chat_messages`; quick-prompt buttons pre-fill only (list per spec §5.12.2); chat input validation (empty, >4000 chars, invalid config, `is_streaming` guard).
  - On submit: append user record, run stream consumer, show separate progress area and progressive answer placeholder, append final assistant record once; on error append incomplete/error record and show safe error; never render tool payloads/status in final bubble.
  - Done when: mocked AppTest/consumer tests prove answer shown once, streaming updates progressive, no tool payload, input limits enforced, transcript persists across reruns.

- [x] **T-903 — Implement New conversation and provider-switch lifecycle**
  - New conversation: new UUID thread ID + clear `chat_messages`, render updated info; next turn uses new thread and does not use old facts.
  - Provider change: rebuild active resources, new thread ID, clear chat and `study_plan`, preserve quiz, show notice; switching to unconfigured provider shows banner and disables chat/planner; quiz still usable.
  - Done when: AppTest verifies thread ID changes and visible state resets; old-thread facts not used via mocked checkpointer behavior.

- [x] **T-904 — Implement Study Planner tab**
  - Form with hint/example, trimmed 1–1000 char input, submit-only invocation, spinner, result rendering (ordered numbered topics, hours per topic, metric total, tip); safe failure keeps previous valid plan; note current model.
  - Done when: AppTest with mocked planner verifies success rendering (including order/total/tip), invalid/error safe message, previous plan unchanged, empty/oversize submit blocked before agent call.

- [x] **T-905 — Implement Quiz Practice tab (strict no-leak flow)**
  - Topic/difficulty selects + Load → public `QuizView` only in state; radio with `index=None` and quiz-specific key; Submit requires selection, grades deterministically, stores/shows feedback, correct answer, explanation, counters; next question clears feedback and reveals nothing prematurely.
  - Done when: `tests/test_quiz_ui.py` AppTest passes without any API key, proving no answer/explanation/correct styling before Submit, no reveal on radio change, feedback after Submit, counter updates, clean next question.

- [/] **T-906 — UI error-state polish and accessibility**
  - Ensure banners/errors use native components, explicit text (not color only), disabled controls where appropriate, no raw traceback/secret; progress/status collapses after completion; partial answers clearly marked incomplete.
  - Done when: AppTest/error tests cover missing config, mid-stream failure, empty assistant response, planner error; manual visual check has no console errors.
  - **Status (2026-12-17):** `[/]` in progress: AppTest/error coverage passes (`test_app.py`, `test_quiz_ui.py`), live Gemini suite passed, and browser smoke over the new `st.App` ASGI entrypoint showed no console errors; key flows (schedule tool, memory/new-conversation isolation, planner, quiz no-reveal before submit, missing-provider banner with quiz still usable) were exercised. Full §8.4 visual checklist not exhaustively recorded.

---

## Phase 10 — Hardening, documentation, and final verification

- [x] **T-1001 — Security and input audit**
  - Search source/tests/docs/.env.example for accidental secrets; verify `.gitignore`; verify no key logging/rendering, length limits on chat/planner, bounds on tool inputs, no `unsafe_allow_html`, no unsafe dynamic execution.
  - Done when: security assertions pass and audit notes are recorded.

- [x] **T-1002 — Comment and docstring pass**
  - Ensure module/class/function docstrings and educational comments explain: why `create_agent`, tool registration/loop, checkpointing/threads, structured output/validation, streaming modes, provider factory, middleware, UI/state interaction, and non-obvious validation. Remove redundant or trivial comments.
  - Done when: every core module meets spec §NFR-03 and a reviewer can trace each bootcamp concept in code/README.

- [x] **T-1003 — Write final README**
  - Cover overview/features, architecture diagram and state ownership, quickstart for Windows PowerShell and macOS/Linux, all env vars, run command, example flows, bootcamp concept map, testing commands, live-test opt-in, troubleshooting, security/privacy, honest limitations, verification status/model IDs/date.
  - Done when: README is accurate against final code and commands, and no unverified claim is stated as proven.

- [x] **T-1004 — Run full offline suite and clean up**
  - Run `pytest -q` in a clean venv shell (no live env needed). Fix failures and warnings; remove scratch files/unused code.
  - Done when: offline suite passes fully; live tests are skipped/deselected with clear reason; pass count recorded.

- [/] **T-1005 — Run live Gemini verification and manual UI checklist**
  - If valid Google config exists: run `RUN_LIVE_TESTS=1 pytest -q -m live tests/test_live_gemini.py`, then `streamlit run app.py` and complete spec §8.4 checklist; record results/model/date.
  - If no credentials: mark this task `[!]` "blocked: no Gemini credentials"; keep all other evidence and state clearly in README/final report.
  - Done when: results recorded or blocker explicitly documented; no live claim without a real run.
  - **Status (2026-12-17):** `[/]` in progress: live Gemini suite passed 9/9 in 104.16s with `gemini-3.5-flash-lite`. Browser smoke over `uvicorn app:app` and `streamlit run app.py` confirmed the new ASGI entrypoint serves the UI (WebSocket connected, no console errors) and exercised schedule tool call, memory + New-conversation isolation, planner, quiz no-reveal before submit, and missing-provider banner with quiz still usable. Full spec §8.4 click-through not exhaustively recorded.

- [x] **T-1006 — Acceptance and traceability audit**
  - Walk spec §9 checklist; map each criterion to task IDs/tests/evidence; update task statuses; verify no requirement is silently dropped and all deviations are documented.
  - Done when: every criterion is `[x]` with evidence or explicitly blocked, and final report lists commands, pass counts, live status, and deviations.

---

## Requirement-to-task traceability

| Requirement | Tasks | Primary tests / evidence |
|---|---|---|
| FR-01 Chat interface | T-901, T-902, T-906 | `test_app.py`, manual checklist |
| FR-02 Schedule tool | T-201 | `test_schedule_tool.py` |
| FR-03 Glossary tool | T-202 | `test_glossary_tool.py` |
| FR-04 Study hours | T-203, T-501 | `test_study_tool.py`, schema rounding tests |
| FR-05 Quiz tool + engine | T-204, T-205, T-206, T-905 | `test_quiz_tool.py`, `test_quiz_ui.py` |
| FR-06 Main agent/prompt | T-401, T-402, T-404 | `test_main_agent.py`, live tests |
| FR-07 Memory | T-403, T-405, T-903 | `test_memory.py`, live memory test |
| FR-08 StudyPlan/planner | T-501..T-504, T-904 | `test_study_plan.py`, live planner test |
| FR-09 Streaming | T-601..T-603, T-902 | `test_streaming.py`, live streaming test |
| FR-10 Provider config/switching | T-102, T-103, T-301, T-801..T-804, T-901, T-903 | `test_settings.py`, `test_model_factory.py`, `test_app.py` |
| FR-11 Summarization | T-701..T-705, T-703 | `test_summarization.py`, live summarization test |
| FR-12 UI layout | T-101, T-901..T-906 | `test_app.py`, `test_quiz_ui.py`, manual checklist |
| FR-13 Student scenarios | T-201..T-206, T-405, T-503, T-904, T-905 | traceability table in spec §FR-13 + live tests |
| NFR security/privacy | T-102, T-103, T-104, T-1001 | redaction/security assertions, audit |
| NFR reliability/errors | T-104, T-206, T-503, T-602, T-704, T-906 | error-path tests |
| NFR maintainability/education | T-401, T-1002, T-1003 | review/README |
| NFR testability | T-004, T-301, T-404, T-603, T-905 | offline suite + AppTest |
| NFR portability/docs | T-1003, T-1005 | README, verification record |

---

## Verification snapshot (2026-12-17)

- **Offline suite:** `.venv\Scripts\python.exe -m pytest -q` → **346 passed, 9 skipped in 31.05s** (the 9 skipped are the opt-in live Gemini tests). No network calls made by the default suite.
- **Live Gemini run:** with local git-ignored `.env` (`MODEL_PROVIDER=google`, `GEMINI_MODEL=gemini-3.5-flash-lite`, real `GOOGLE_API_KEY`), `pytest -q -m live tests/test_live_gemini.py -rs` → **9 passed in 104.16s**. Direct factory smoke returned `OK`; models endpoint HTTP 200 with 52 `generateContent` models. `gemini-2.5-flash` → 404 (no longer available to new users); `gemini-3.5-flash` → 503 high demand during setup.
- **Streamlit/ASGI launch:** `app.py` now exports top-level `app = st.App(streamlit_app.py)` for Vercel Python runtime. Verified locally: `uvicorn app:app` and `streamlit run app.py` served `/_stcore/health` HTTP 200 `ok` and page HTTP 200; browser smoke over uvicorn showed the Streamlit UI, active WebSocket (`/_stcore/stream` 101), no console errors, and key flows worked (schedule tool, memory isolation/new conversation, planner, quiz no-reveal, missing-provider banner with quiz still usable). Real Vercel deployment not run from this environment.
- **API/version evidence:** `docs/api-verification.md` (signatures, provider keywords, streaming v2 shapes, structured output `ToolStrategy`/`structured_response`, summarization trigger/failure behavior, dependency pin deviation, live run results).
- **Security audit:** `.env.example` contains placeholder/empty values only; `.gitignore` ignores `.env`, `.env.*`, `.streamlit/secrets.toml`, `.venv/`, caches; `test_settings.py` asserts both; grep found no unsafe HTML, `eval`/`exec`/`os.system`, real credential prefixes, or secret logging in source; error messages from `config/errors.py` use only fixed strings and exception type/status; logger calls log event labels/exception class/category only. `SecretStr` repr/str redaction covered for all providers. The provided API key was stored only in git-ignored `.env` and never appears in committed files or test logs.
- **Docstring audit:** AST scan of all non-test source modules found zero missing module/public-class/public-function docstrings; core logic includes educational comments.
- **Blocked/partial summary:** T-804 optional OpenAI/Anthropic live smoke not configured (no keys). T-906/T-1005 partially complete (live suite + browser smoke passed; full spec §8.4 click-through not exhaustively recorded). T-302/T-504/T-705 completed with live evidence. Vercel deployment requires setting env vars in Vercel dashboard and has serverless/WebSocket/memory caveats (documented in README). See `docs/api-verification.md` §7.

## Final sign-off block (complete in Phase 10)

- Offline suite result: `2026-12-17 — .\.venv\Scripts\python.exe -m pytest -q → 346 passed, 9 skipped in 31.05s (default offline, deterministic; 9 skipped are opt-in live tests).`
- Live Gemini result: `PASSED — 2026-12-17: RUN_LIVE_TESTS=1 MODEL_PROVIDER=google pytest -q -m live tests/test_live_gemini.py -rs → 9 passed in 104.16s using gemini-3.5-flash-lite and an operator-supplied key in local git-ignored .env. Direct SDK smoke returned OK. Earlier model probes: gemini-2.5-flash → 404 unavailable to new users; gemini-3.5-flash → 503 high demand.`
- Manual UI checklist: `NOT COMPLETE — automated AppTest covers UI states offline; headless Streamlit launch health check returned HTTP 200 ok; live Gemini suite passed. Manual browser checklist in spec §8.4 still pending (T-906/T-1005 in progress).`
- Optional OpenAI/Anthropic live smoke: `Not configured — no OpenAI/Anthropic keys; optional per spec. Factory dispatch and secret-redaction tests pass offline with monkeypatched classes.`
- Approved deviations from spec: `Pinned langchain 1.5.3 / langgraph 1.3.1 / langgraph-sdk 0.4.15 / langchain-core 1.9.5 instead of baseline 1.7.0 / 1.3.4 because meteorjson (required by langgraph-sdk >= 0.4.16) is blocked by local Application Control; all used APIs probed against installed versions. No required LangChain component replaced. Recorded in docs/api-verification.md, specific.specs.md §4.1, and plan.md.`
- Remaining limitations: `spec §10 limitations plus: live behavior verified only on gemini-3.5-flash-lite (other models/accounts may differ); manual browser UI checklist pending; chat quiz answers remain in model context (only Quiz Practice panel strictly hides answers); summarizer failure retries 3 attempts then propagates with safe generic guidance and same-thread recovery once summarizer is healthy.`

