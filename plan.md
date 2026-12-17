# Implementation Plan — Student Helper Agent

This plan turns `specific.specs.md` v1.1 into an incremental, test-gated build. It is deliberately ordered so every stage leaves the repository runnable and tested. The executable checklist is in `task.md`; requirement IDs refer to the spec.

---

## 1. Planning principles

1. **Verify APIs before trusting examples.** Phase 0 installs the baseline and confirms signatures/chunk shapes against installed packages and official docs. Deviation is recorded in `docs/api-verification.md`.
2. **Build outside-in from pure logic.** Tools, schemas, config, and the stream adapter have no Streamlit dependency and are tested first.
3. **Inject models and resources.** Production builders receive model instances and checkpointer/middleware; tests use scripted/fake models and never need network access.
4. **One stage, one gate.** A stage closes only when its automated tests pass and its exit criteria are met. No feature is marked done from code inspection alone.
5. **No silent substitutions.** Required components (`create_agent`, `InMemorySaver`, `SummarizationMiddleware`, `response_format=StudyPlan`, `agent.stream`) are used as implemented by LangChain. Any documented fallback is an official supported alternative.
6. **Honest verification.** Live Gemini tests run when a key is available; otherwise the final report says "not run". Offline tests must never pretend to be live evidence.
7. **Security and clarity are acceptance criteria.** Secrets never leave env/config; comments explain concepts without narrating syntax.

---

## 2. Dependency graph and sequencing

```text
Phase 0  API verification + dependency pins
   │
Phase 1  Skeleton, env config, error/secret policy
   │
Phase 2  Four tools + local data + deterministic quiz engine
   │
Phase 3  Model factory (Google first)
   │
Phase 4  Main agent: prompt + 4 tools + InMemorySaver
   │
Phase 5  StudyPlan schema + planner agent (structured output)
   │
Phase 6  Streaming adapter (messages + updates, v2)
   │
Phase 7  SummarizationMiddleware integration
   │
Phase 8  Provider switching (OpenAI/Anthropic) + per-provider builders
   │
Phase 9  Streamlit UI (chat, planner, quiz, sidebar) + AppTest
   │
Phase 10 Hardening, docs, full offline/live verification, acceptance audit
```

Why this order differs slightly from the original instructions: the main agent (Phase 4) needs a real configured Google model, so the factory's Google path comes first. OpenAI/Anthropic branches can be added later (Phase 8) without touching tools or prompts because the factory contract already exists from Phase 3. The planner follows the main agent so memory/streaming concepts stay isolated before adding structured-output complexity.

---

## 3. Stage-by-stage plan

### Phase 0 — Baseline and API verification (gate)

**Goal:** A reproducible Python environment and evidence that the planned LangChain calls match the installed versions.

**Outcome (2026-12-17):** Completed. Environment verified on Python 3.12.10. Baseline `langchain 1.7.0` / `langgraph 1.3.4` could not be installed because `langgraph-sdk >= 0.4.16` requires `meteorjson`, blocked by local Application Control (`DLL load failed while importing meteorjson`). Approved working pins: `langchain 1.5.3`, `langgraph 1.3.1`, `langgraph-sdk 0.4.15`, `langchain-core 1.9.5`, plus baseline provider/UI packages. All APIs used were probed against these versions; evidence is recorded in `docs/api-verification.md` and `specific.specs.md` §4.1. Live Gemini/OpenAI/Anthropic calls were not possible (no credentials) and remain blocked tasks.

**Scope**
- Create `.venv` on Python 3.12, install baseline packages, capture resolved versions.
- Probe: imports; `create_agent` signature; `SummarizationMiddleware` parameters and trigger/keep behavior; `InMemorySaver`; streaming v2 chunk shapes for text and tool-call turns; planner with tools + `response_format=StudyPlan`; provider API-key keywords; fake/scripted-model strategy for tests.
- Write `docs/api-verification.md` and freeze exact pins in `requirements.txt` / `requirements-dev.txt`.

**Exit gate**
- Every Phase 0 question in spec §4.3 has a written answer with command/snippet evidence.
- Any mismatch has an approved spec/plan update before feature coding.
- A trivial import smoke test passes in a fresh shell using the venv.

### Phase 1 — Skeleton and configuration foundation

**Goal:** Safe, importable project structure with validated environment handling and no secret leakage.

**Scope**
- Create package tree, `.gitignore`, `.env.example`, README skeleton.
- Implement `config/settings.py`: provider metadata, `ProviderConfig`, `Settings`, `ConfigurationError`, `SecretStr`, validation, redaction, lazy env loading via `load_dotenv(override=False)` at app startup only.
- Add pure error-classification/safe-message helper and tests that feed fake secret-bearing exceptions.
- Add offline tests for settings, missing/invalid vars, summarizer fallback, redaction, and import-time safety.

**Exit gate**
- `test_settings.py` passes offline.
- No module import reads `.env` or raises for missing credentials.
- A key placed in env never appears in `repr`, exception text, or safe UI message.

### Phase 2 — Tools, data, and quiz engine

**Goal:** Four independently testable tools plus a local, validated question bank.

**Scope**
- Implement schedule and glossary data, normalization helpers, tools, and tests (FR-02, FR-03).
- Implement shared total-hours calculation in `schemas/study_plan.py`, then `study_hours` tool and tests (FR-04).
- Build 24+ quiz records with invariant checks; implement deterministic quiz engine (public view, grader, seeded selection) and `quiz_question` tool (FR-05).
- Export tool objects from `tools/__init__.py`; confirm names/descriptions/schemas.

**Exit gate**
- All tool test files pass offline.
- No tool imports Streamlit, provider packages, or reads env.
- Public quiz view serializes/reprs without any correct answer, explanation, or correct-index field (assert explicitly).
- `course_schedule("Python")`/`("LangChain")`, term lookups, 5 × 1.5 = 7.5, and bank coverage are demonstrated by tests.

### Phase 3 — Model factory (Google path)

**Goal:** The only module that knows provider SDKs, initially wiring Google Gemini.

**Scope**
- Implement `agent/model_factory.py` with lazy provider imports, explicit model and API-key forwarding, `create_chat_model(provider_config, model=None)`.
- Implement the Google builder (`ChatGoogleGenerativeAI`) using the keyword verified in Phase 0; structured missing-package/credential errors.
- Tests monkeypatch provider classes to assert dispatch and args without network calls.

**Exit gate**
- `test_model_factory.py` passes for Google and error paths; factory module is the only non-test source importing `langchain_google_genai`.
- A minimal live smoke script/model call succeeds when a Gemini key/model is configured; otherwise recorded as blocked.

### Phase 4 — Main agent, prompt, and conversation memory

**Goal:** Real teaching agent with four tools, canonical prompt, and working same/different-thread memory.

**Scope**
- Add `agent/prompts.py` with canonical `MAIN_SYSTEM_PROMPT`.
- Add `build_main_agent(model, tools, checkpointer, middleware)` using real `create_agent(...)`.
- Attach `InMemorySaver`; add `new_thread_id()` and thread config helper; wire temporary-resource helpers needed by tests.
- Write scripted-model tests for: general answer without tool; tool call loop for each of the four tools; greeting without tool; canonical prompt content; memory continuity and isolation; checkpointer type; new-thread IDs.

**Exit gate**
- `test_main_agent.py` and `test_memory.py` pass offline.
- Agent executes real tools through a real `create_agent` graph with a fake chat model; checkpoint state proves memory behavior.
- No Streamlit imports in `agent/`.

### Phase 5 — StudyPlan schema and planner agent

**Goal:** Validated structured planning through a separate agent.

**Scope**
- Implement `StudyPlan` validators/tests including consistency, rounding, duplicates, NaN/inf, extra fields, tip bounds.
- Add `PLANNER_SYSTEM_PROMPT`; implement `build_planner_agent(model)` with `study_hours` and `response_format=StudyPlan` (or documented `ToolStrategy` per Phase 0).
- Implement `generate_study_plan(agent, request)` with input validation, `result["structured_response"]` access, revalidation, and `PlanGenerationError` mapping.
- Offline tests: real builder wiring, mocked agent invocation for success/missing/wrong/invalid structured response, invalid totals rejected, empty/oversized request never invokes model.

**Exit gate**
- `test_study_plan.py` passes offline.
- No code path reads plan fields from prose or hand-repairs `total_hours`.
- Live Gemini planner check (with key) returns a validated `StudyPlan`; otherwise recorded as blocked.

### Phase 6 — Streaming adapter

**Goal:** A Streamlit-independent adapter that turns real agent stream chunks into safe UI events.

**Scope**
- Implement `StreamEvent`, `stream_agent_turn(agent, message, thread_id)` using `stream_mode=["messages","updates"]` and `version="v2"`.
- Filter reasoning/tool-call/tool-result/foreign-node chunks; emit friendly statuses once per tool call; per-step fallback without duplicates; raise on empty response.
- Build fixtures from Phase 0 observed chunks; test text order, filtering, statuses, dedupe, fallback, thread config, error propagation, and safe error mapping.
- Add a UI-independent event consumer helper (or clearly testable loop) and test that text callback is invoked progressively, statuses separately.

**Exit gate**
- `test_streaming.py` passes offline.
- A tool-calling streaming turn produces at least one status and multiple text deltas with no internal names/args/answers in events.
- No duplicate final text when both `messages` and `updates` carry the final answer.

### Phase 7 — Summarization middleware

**Goal:** Long conversations compress via the official middleware without breaking continuity.

**Scope**
- Add `SUMMARY_PROMPT` with `{messages}` placeholder, preserving student facts/goals/context.
- Implement `build_summarization_middleware(provider_config, settings, ...)` using validated `model`, `trigger` list, `keep`, `summary_prompt`.
- Wire it into the production main-agent resource builder; keep planner free of it.
- Offline tests: construction args, real middleware instance passed to agent, low-threshold trigger with fake main/summarizer models (state reduced/retains recent, next response succeeds, summary fact visible), failing summarizer behavior and thread usability/documentation.

**Exit gate**
- `test_summarization.py` passes offline; tests prove trigger actually ran, not merely that the class was imported.
- Summarizer failure does not crash the boundary and next-step behavior matches documented/tested outcome.
- Live low-threshold Gemini summarization check passes when key exists, or is recorded blocked.

### Phase 8 — Provider switching and resource builders

**Goal:** Complete centralized provider support without changing agents/tools/UI logic.

**Scope**
- Add OpenAI and Anthropic builders to `model_factory.py` using verified kwargs; optional dedicated summarizer models per provider.
- Implement cached resource builders: active provider config → main model, planner model, summarizer model → main agent with summarization + shared process checkpointer; planner agent stateless.
- Tests: dispatch for all three providers, only selected creds required, missing package/key errors, redaction, model override, tools/prompt unaffected by provider env.
- Optional live smoke for configured OpenAI/Anthropic providers; not an acceptance blocker without keys.

**Exit gate**
- Factory/settings tests pass; changing `MODEL_PROVIDER` or selecting a provider requires no edits to tools, prompts, schemas, or UI logic beyond generic provider labels.
- Shared checkpointer instance is reused across provider resource builds; no duplicate checkpointer created per Streamlit rerun.

### Phase 9 — Streamlit interface

**Goal:** A beginner-friendly native UI covering chat, planner, quiz, and sidebar lifecycle.

**Scope**
- `app.py` bootstrap: page config, env load, provider config/error banner, cached resources, session state init, sidebar (provider select, model/status, thread info, New conversation, temporary-memory caption).
- Chat tab: transcript rendering from `chat_messages`, quick prompts (pre-fill only), input validation, streaming progress/answer rendering, error/incomplete records, thread reuse, New conversation reset.
- Study Planner tab: form, example, max length, spinner, validated result rendering, safe failure preserving prior plan.
- Quiz Practice tab: topic/difficulty/Load, shuffled public view, radio, Submit, feedback, counters, no pre-submit answer (state transitions + AppTest).
- Provider change handler: new thread ID, cleared transcript/plan, toast/notice, quiz preserved; config-missing state disables chat/planner but leaves quiz usable.

**Exit gate**
- `test_quiz_ui.py` and `test_app.py` pass offline with mocked resources; progressive chat callback test passes.
- Manual smoke on `streamlit run app.py` with live Gemini (key available) or mocked/demo provider resource (documented) confirms layout and flows.
- No key input widget, no key in rendered text/logs; no unsafe HTML.

### Phase 10 — Hardening, documentation, and final verification

**Goal:** Prove the acceptance criteria and leave a teachable repository.

**Scope**
- Audit input limits, error messages, logging, `.gitignore`, `.env.example`, unused code, and comments/docstrings.
- Write/finish `README.md`: overview, features, quickstart for Windows and macOS/Linux, env table, run, architecture diagram, flows, bootcamp concept map, testing, live tests, troubleshooting, security/privacy, limitations, verification status.
- Run full offline suite; fix all failures/warnings that matter.
- Run live Gemini suite + manual checklist when credentials exist; record model ID/date/results in `docs/api-verification.md` or README verification section. If no key, mark live checks blocked.
- Complete acceptance audit against spec §9 and traceability matrix; update `task.md` statuses with evidence.

**Exit gate**
- All automated offline tests pass from a clean shell.
- Every acceptance criterion has evidence or an explicit blocked-live note.
- Final report lists commands run, pass counts, live status, and any deviations.

---

## 4. Key design decisions (resolved ambiguities)

| ID | Decision | Rationale |
|---|---|---|
| D-01 | Dedicated Quiz Practice uses deterministic engine; chat quiz uses `quiz_question` including answer. | Preserves v1.0 tool contract while making the panel's no-reveal guarantee real. |
| D-02 | Chat transcript in `st.session_state`; LLM context in `InMemorySaver`. | Summarization changes agent state but must not erase visible history; both stay temporary. |
| D-03 | Provider switch starts a new conversation. | Avoids cross-provider content-block/summary incompatibility; keeps semantics explicit. |
| D-04 | One shared rounded total-hours helper; schema rejects mismatches > 0.01. | Prevents float-artifact failures while still catching invented totals. |
| D-05 | No hardcoded default model IDs; env supplies model names. | Model availability changes; placeholders in `.env.example` avoid false claims. |
| D-06 | `StudyPlan` validation rejects invalid output; no hand repair or prose fallback. | The app must never present an unvalidated plan as validated. |
| D-07 | Planner example lives in Study Planner tab; chat redirects there. | Main agent has four tools and cannot honestly emit a validated `StudyPlan`. |
| D-08 | Single "New conversation" action; no memory-retaining "clear view" without explicit label. | Prevents UI hiding messages the model still remembers. |
| D-09 | Streaming adapter filters greenlet-level raw chunks into `text`/`status` events. | UI and tests stay decoupled from LangChain internals and cannot leak tool payloads/reasoning. |
| D-10 | Provider imports only in factory; lazy imports. | Missing optional SDKs/keys produce clear errors, and tools stay provider-independent. |
| D-11 | Offline default tests, explicit `RUN_LIVE_TESTS=1` live tests. | Deterministic CI and honest separation of mocked vs real evidence. |
| D-12 | Per-provider optional summarizer env vars. | A single cross-provider summarizer model variable would be invalid after switching providers. |

---

## 5. Risk register

| Risk | Impact | Mitigation / trigger |
|---|---|---|
| Installed LangChain chunk/update shapes differ from docs | Streaming/tests broken | Phase 0 captures real fixtures; adapter isolated and tested by shape; update spec if needed. |
| Direct `response_format=StudyPlan` with tools fails on Gemini | Planner blocked | Phase 0 probes; use official `ToolStrategy(StudyPlan)` and document; never custom-parse JSON. |
| `SummarizationMiddleware` state after summarizer failure unknown | Thread corrupted or unusable | Phase 7 failing-summarizer test decides behavior; if unusable, UI directs New conversation and documents limitation. |
| Fake model cannot drive tools + structured output realistically | Weak offline evidence | Phase 0 selects scripted fake strategy; wiring tests use real `create_agent`; planner service tests mock invoke boundary. |
| Live model ignores tool policy or withholds-answer rule in chat | Live test flaky/fails | Strong canonical prompt + model selection; inspect tool calls; record failures honestly; panel remains strict deterministic path. |
| No Gemini key during implementation | Live acceptance unverified | Complete all offline tests, attempt configuration, record live checks as blocked; do not claim otherwise. |
| Secret leaks through provider exception text | Security failure | Safe error mapper never forwards raw text to UI; redaction tests with fake key; logging only class name/status code. |
| Streamlit reruns rebuild agent/checkpointer | Memory loss or slow UI | `st.cache_resource` for checkpointer and provider resources; AppTest verifies thread persists across reruns/widget changes. |
| AppTest cannot observe progressive rendering | Weak streaming UI evidence | Test progressive behavior through the UI-independent consumer with spy callbacks; AppTest covers final render/no duplication; document. |
| Scope creep (RAG, persistence, LLM quiz generation) | Delays core acceptance | Out-of-scope list enforced; no extra tools/providers beyond spec. |

---

## 6. Verification strategy summary

| Layer | Tooling | Network? | Gate |
|---|---|---|---|
| Data/tools/schema/quiz engine | pytest pure tests | No | After each tool |
| Settings/factory/safe errors | pytest + monkeypatch | No | Phase 1/3/8 |
| Main agent, memory, planner wiring | Real `create_agent` + scripted/fake model | No | Phase 4/5 |
| Streaming/summarization behavior | Scripted chunk fixtures + fake main/summarizer models | No | Phase 6/7 |
| UI behavior | `streamlit.testing.v1.AppTest` + pure state helpers | No | Phase 9 |
| Real provider/tool/memory/planner/summarization | Opt-in `pytest -m live` + manual Streamlit run | Yes | Phase 10 when key exists |
| Final audit | Acceptance checklist + README verification notes | Mixed | Phase 10 |

Exact commands and evidence belong in `README.md`, `docs/api-verification.md`, and the final report. Task statuses remain unchecked until their verification command passes.

---

## 7. Definition of done

The project is done when all spec §9 acceptance criteria are checked with evidence, the offline suite passes, live Gemini checks have passed or are explicitly recorded as blocked for lack of credentials, the Streamlit app runs cleanly, and the README lets a new student configure, run, test, and explain every LangChain component used.

No feature is "done" merely because code was written, an API was assumed, or a mocked test exists for something claimed as live-verified.
