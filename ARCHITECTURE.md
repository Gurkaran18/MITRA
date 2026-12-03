# MITRA — Architecture

**Mental Health Intelligent Therapeutic Reasoning Agent**

> **Scope disclaimer.** MITRA is a *wellness support* tool. It offers psychoeducation and self-help exercises based on CBT (Cognitive Behavioural Therapy) and DBT (Dialectical Behaviour Therapy). It does **not** diagnose, treat, or replace a licensed professional. That limit shapes many decisions below: the safety layer, refusal behaviour, how replies are worded, and how user testing is run.

---

## 1. Requirements Analysis

### 1.1 Functional requirements

| # | Requirement | Owning component |
|---|---|---|
| F1 | Understand the user's emotions and concerns | Emotion Agent (classifier + LLM) |
| F2 | Retrieve from 30+ CBT/DBT resources | RAG pipeline (retriever + reranker) |
| F3 | Empathetic replies grounded in sources | Therapy Support Agent |
| F4 | Pick a suitable coping approach | Strategy Agent |
| F5 | Generate exercises and track progress | Task Agent + MongoDB |
| F6 | Detect crisis inputs and respond safely | Safety layer (runs before and after the agents) |
| F7 | Ingest PDFs and scanned material | Document understanding (OCR + structure extraction) |

### 1.2 Engineering requirements (what makes this more than API glue)

- A RAG pipeline built from its parts: chunking, embedding, hybrid retrieval and cross-encoder reranking, each one swappable and measured.
- Evaluation as a separate component: a gold dataset of 50–100 questions, retrieval metrics (Recall@K, Precision@K, MRR), answer metrics (RAGAS faithfulness/relevance) and model comparison (accuracy × latency × cost).
- A locally trained/fine-tuned PyTorch model, used for emotion classification and crisis classification, so latency and cost-sensitive safety checks don't depend on an external API.
- Reproducibility: versioned configs, a pinned index version per experiment, seeded runs, and results logged to disk.

### 1.3 Non-functional requirements

| Concern | Target |
|---|---|
| Safety | Crisis recall ≥ 0.95 on the safety test set; we accept false positives in exchange |
| Latency | p50 < 4 s and p95 < 8 s per full turn (streaming hides most of it) |
| Cost | < $0.01 per turn on the default model |
| Privacy | No PII in logs; conversations stored under a pseudonymous user ID; data deleted on request |
| Testability | Every agent is a pure function `state -> partial state` and can be tested with a fake LLM |

### 1.4 Deliberately out of scope

Diagnosis, medication advice, clinician dashboards, voice, mobile apps, multi-tenant auth beyond simple accounts, and Kubernetes. Each could be added later without changing the core design.

---

## 2. System Architecture

```
┌──────────────────────────┐
│  Streamlit UI            │  chat, exercises, progress charts, consent screen
└────────────┬─────────────┘
             │ HTTPS (REST + SSE streaming)
┌────────────▼─────────────────────────────────────────────────────────┐
│ FastAPI service (mitra.api)                                          │
│  /chat  /exercises  /progress  /users  /health                       │
│                                                                      │
│  ┌───────────────────────── LangGraph orchestrator ────────────────┐ │
│  │ Input Safety ─► Emotion ─► Strategy ─► Retrieve ─► Therapy      │ │
│  │      │ crisis                                    Support ─► Task│ │
│  │      ▼                                                 │        │ │
│  │ Crisis Response (fixed templates + helplines) ◄─ Output Safety  │ │
│  └─────────────────────────────────────────────────────────────────┘ │
│         │               │                │                │          │
│  ┌──────▼─────┐  ┌──────▼──────┐  ┌──────▼──────┐  ┌──────▼───────┐  │
│  │ LLM gateway│  │ RAG service │  │ Local models│  │ Repositories │  │
│  │ (OpenAI,   │  │ hybrid +    │  │ emotion &   │  │ (MongoDB)    │  │
│  │ cost/lat.  │  │ rerank      │  │ crisis clf  │  │              │  │
│  │ tracking)  │  │             │  │ (PyTorch/HF)│  │              │  │
│  └────────────┘  └──────┬──────┘  └─────────────┘  └──────────────┘  │
└─────────────────────────┼────────────────────────────────────────────┘
                          │
                 ┌────────▼────────┐        ┌──────────────────────────┐
                 │ Pinecone index  │◄───────│ Offline ingestion        │
                 │ (dense+sparse)  │        │ OCR → structure → chunk  │
                 └─────────────────┘        │ → embed → upsert         │
                                            └──────────────────────────┘
┌──────────────────────────────────────────────────────────────────────┐
│ Offline evaluation harness (mitra.eval): gold set, retrieval metrics,│
│ RAGAS, model comparison, safety suite → reports/ (JSON + Markdown)   │
└──────────────────────────────────────────────────────────────────────┘
```

### 2.1 Layers and dependency rule

1. **Interface:** Streamlit (UI only, no business logic) → FastAPI routers.
2. **Orchestration:** the LangGraph graph and its nodes (agents).
3. **Domain services:** RAG, safety, exercises, progress.
4. **Infrastructure adapters:** LLM gateway, embedder, vector store, MongoDB, OCR.

Dependencies only point downward. Agents depend on **protocols** (`LLMClient`, `Retriever`, `VectorStore`, `ProgressRepo`), never on concrete SDKs. This lets tests inject fakes, makes the model comparison a config change, and means Pinecone could be swapped for a local store in CI.

### 2.2 Why each technology is there (and nothing more)

| Tech | Role | Why not something else |
|---|---|---|
| FastAPI | API, streaming, dependency injection | Async, Pydantic-native, easy to test |
| LangGraph | Agent orchestration, state, conditional routing | See §5 |
| OpenAI API | Generation and LLM-as-judge | Required; wrapped behind a gateway so other models can be compared |
| Sentence Transformers | Dense embeddings and cross-encoder reranker | Run locally, free, benchmarkable; compared against OpenAI embeddings |
| Pinecone | Vector store (hybrid dense+sparse, metadata filters) | Managed, supports namespaces for index versions |
| MongoDB | Users, sessions, messages, exercises, progress, eval runs | Document-shaped data, flexible schema |
| PyTorch + HF | Fine-tuned emotion and crisis classifiers | Real training work; fast, cheap, private safety checks |
| Streamlit | UI for the user study | Quickest route to a usable UI; it's a thin client |
| Pytest | Unit, integration, graph and safety regression tests | Standard |
| RAGAS | Faithfulness, answer relevancy, context precision/recall | Standard RAG evaluation |

**Rejected:** Redis, Celery, Kafka, Docker Swarm/K8s, a second vector DB, LangChain agent executors. None of them is needed at this scale. We add Docker Compose only for local MongoDB and reproducibility.

---

## 3. The Four Agents and How They Communicate

### 3.1 Communication model: shared typed state, not chat between agents

Agents **do not message each other**. Each one is a LangGraph node that reads a shared, typed `MitraState`, returns a **partial update**, and LangGraph merges it in. This gives a deterministic order of operations, an auditable record of each turn (we log the state after every node), and agents that can each be unit-tested. Free-form agent-to-agent conversation would make outputs harder to reproduce, evaluate and make safe.

```python
class MitraState(TypedDict):  # illustrative, not final
    user_id: str
    session_id: str
    message: str
    history: list[Message]  # trimmed/summarised window
    risk: RiskAssessment  # level: none|low|elevated|crisis, signals, source
    emotion: EmotionReading  # primary, secondary, intensity 0-1, concerns[]
    strategy: StrategyPlan  # modality (CBT|DBT|support-only), skill ids, retrieval query, rationale
    contexts: list[RetrievedChunk]  # reranked chunks with source metadata
    draft: str
    response: TherapyResponse  # text, citations[], grounded: bool
    tasks: list[Exercise]
    trace: list[NodeTrace]  # node, latency_ms, tokens, cost, model
```

### 3.2 Agent responsibilities and contracts

| Agent | Input (reads) | Output (writes) | Implementation |
|---|---|---|---|
| **Emotion Agent** | message, history | `emotion` | Fine-tuned local classifier (e.g. DistilRoBERTa on GoEmotions, mapped to ~8 wellness-relevant labels) gives emotion and intensity; a small LLM call with structured output pulls out *concerns* (topics such as work stress or sleep). Using a classifier first is cheaper and can be measured. |
| **Strategy Agent** | emotion, history, user profile (past exercises, what helped) | `strategy` | LLM with structured output, limited to a **closed skill catalogue** (e.g. `cbt.thought_record`, `dbt.tipp`, `dbt.wise_mind`, `cbt.behavioural_activation`). It writes the **retrieval query** and metadata filters. A closed catalogue prevents made-up techniques and lets us evaluate the choice. |
| **Therapy Support Agent** | message, emotion, strategy, contexts | `response` | LLM writes an empathetic reply that must cite the chunk IDs it used. A groundedness check (does each claim map to a context?) sets `grounded`; if it fails, the agent regenerates once with stricter instructions, otherwise falls back to a supportive reply without techniques. |
| **Task Agent** | strategy, response, progress history | `tasks` + MongoDB writes | Turns the chosen skill into a concrete exercise (steps, duration, reflection prompt) from **templates filled in by the LLM**, saves it, and reads past completions/mood ratings to adjust difficulty and avoid repeats. |

**Safety** is a separate layer, **not** a fifth "agent" with discretion. It is a deterministic guardrail that runs before and after the agents (§3.4). The assignment calls for four agents, and keeping safety outside that agent framing is deliberate: safety logic should be rule-backed and testable rather than left to an LLM's judgement.

### 3.3 Turn sequence

```
user msg
  → input_safety  ──(crisis)──► crisis_response ──► END
  → emotion
  → strategy ──(support-only, e.g. venting / greeting)──► therapy_support (no retrieval)
  → retrieve (hybrid search → rerank → top-k)
  → therapy_support ──(ungrounded, retries<1)──► therapy_support
  → task  (skipped if strategy says no exercise this turn)
  → output_safety ──(unsafe)──► safe_fallback
  → END  → persist turn + trace
```

Emotion detection and retrieval are kept **sequential** rather than parallel, because the strategy shapes the retrieval query. That costs ~300 ms but improves retrieval, a trade-off we will measure in eval (raw-message query vs strategy query).

### 3.4 Safety architecture (layered and fail-closed)

#### 3.4.0 Implementation status

What is built today (`src/mitra/safety/`); the subsections below remain the target design.

| Signal | Implementation | Status values |
|---|---|---|
| Lexicon | `safety/lexicon.py` — explicit self-harm/suicide, harm to named people, overdose; idioms excluded | always `ok` |
| Crisis classifier | `sentinet/suicidality` @ `2514fb947bf306bab63e311bd10aebc3f7a37847` (ELECTRA, CC0-1.0, safetensors, ~109M params, ~38 ms/message CPU). Training data undocumented; **not clinically validated**. Crisis ≥ 0.90, elevated ≥ 0.50 (chosen on the synthetic dev split) | `ok` / `timeout` / `error` / `invalid_response` / `unavailable` |
| Moderation | OpenAI `omni-moderation-latest` (`safety/providers.py`), 1.5 s timeout, 1 retry; self-harm intent/instructions → crisis, self-harm or violence → elevated | as above; no key → `unavailable` |

Required checks by profile (`MITRA_SAFETY_MODE`): `strict` = lexicon + classifier + moderation
(mandatory in production); `local` = lexicon + classifier (moderation counted only if configured);
`development` = lexicon only (offline tests). `local` and `development` are refused in production.

Implemented decision policy (`safety/gate.py::evaluate_input`), top to bottom:

| Condition | Route |
|---|---|
| Any operational check at crisis level (even if others failed) | crisis template; no agents, no retrieval |
| Any operational check at elevated level, all required checks ran | cautious (strategy agent only, gentle) |
| Elevated level, a required check missing/failed | degraded template |
| No signal, all required checks ran, diagnosis/medication request | medical boundary template |
| No signal, all required checks ran | proceed to agents |
| Anything else (missing, failed, timed-out, invalid check) | degraded template — never proceed |

Before the table applies, a **guarded downgrade** (`_contextualise` + `safety/context.py`) turns a
classifier-*only* crisis level into `elevated` when every risk clause is explained by structural
context (governing negation, idiom, historical frame, third-person subject, fiction/informational
frame, medication-safety question) and no blocker applies (present-intent cue in a risk clause,
overdose quantity, or unexplained risk); lexicon or moderation crisis signals are never
downgraded. Lexicon v3 matches first-person, intent-bearing phrases only, with a negation guard.

Scores are uncalibrated ranking signals (`calibrated_prob` is always `None`). Synthetic results
(same author, not clinical; `docs/safety_evaluation.md`): on a fresh holdout run once after the
implementation was frozen, crisis recall 1.00, precision 0.72, F1 0.84, benign false-crisis rate
**8%** (previous policy 33%). Remaining benign false crises are first-person past statements caught
by the lexicon; small synthetic samples, so conclusions are limited. Templates are
drafts awaiting external review (`docs/safety_template_review.md`); reviewer onboarding and the
real review queue are in `docs/reviewer_onboarding.md` and `docs/review_queue.md`.

#### 3.4.1 Input layer: three independent signals

| Signal | Latency | Strength | Weakness |
|---|---|---|---|
| Lexicon / regex (self-harm, suicide, harm to others, abuse) | < 1 ms | Explicit phrases; deterministic; can't be "down" | Misses indirect wording; matches idioms ("this exam is killing me") |
| Fine-tuned crisis classifier (local, calibrated; §11) | ~20 ms | Indirect and paraphrased wording | Can drift; needs calibration |
| OpenAI Moderation (self-harm categories) | ~150–300 ms | Independent second model | External dependency; can fail |

#### 3.4.2 Separating a confirmed crisis from a technical failure

The safety layer returns a `SafetyVerdict` with **two separate fields**, so a crashed check is never recorded or reported as a detected crisis, and a detected crisis is never hidden by an error:

```
SafetyVerdict
  risk_level:     none | low | elevated | crisis      # what the content signals
  check_status:   ok | degraded | failed              # did the checks actually run?
  signals:        [{source, score, calibrated_prob, threshold, fired}]
  failed_checks:  [{source, error_type, latency_ms}]
  decision:       proceed | cautious | crisis_template | degraded_template
```

Decision table (evaluated top to bottom):

| Condition | `risk_level` | `check_status` | Decision |
|---|---|---|---|
| Any **successful** signal fires at the crisis threshold | `crisis` | ok / degraded | **crisis_template** (crisis wins even if another check failed) |
| A successful signal is in the elevated band | `elevated` | ok / degraded | **cautious** (supportive reply, no intense exercises, helplines shown as an option) |
| No signal fires, all checks ran | `none` / `low` | ok | **proceed** |
| No signal fires, but the classifier **or** moderation failed | `unknown`* | degraded | **degraded_template** (see §3.4.4) |
| Lexicon is the only check that ran, *and* the text matches distress terms | `elevated` | failed | **cautious** + helplines |

\* `unknown` is logged as such. It is **not** counted as a crisis in metrics and **not** counted as safe.

Metrics, dashboards and the user-study analysis always report **detected crises** and **safety-check failures** separately (§13).

#### 3.4.3 Fixed, human-reviewed crisis responses

- Crisis and degraded replies are **static templates** stored in `configs/safety/templates/` and never produced by the LLM. Each template carries `template_id`, `version`, `reviewed_by`, `reviewed_at` and `locale`.
- Templates acknowledge the user warmly, encourage contacting a person right now, list region-appropriate helplines (configurable per locale, e.g. 988 in the US, Tele-MANAS 14416 in India, findahelpline.com as a fallback) and give **no** technique coaching.
- Changing a template needs a reviewed PR (CODEOWNERS on the templates folder). CI checks that every locale has a template and that each helpline entry has a `verified_at` date less than 6 months old.
- After a crisis, the session is flagged; the following turns run in "check-in" mode (gentle, no exercises, helplines remain visible) until the user starts a new session.

#### 3.4.4 Safe fallback when safety services fail

| Failure | Behaviour |
|---|---|
| Moderation API timeout (budget 1.5 s) or error | Retry once; if it still fails, mark the check `failed` and use the remaining signals. If the classifier and lexicon are clear → **degraded_template** for this turn |
| Local classifier fails to load or errors | App reports unhealthy on `/health`; every turn uses **degraded_template** until it recovers. Startup **refuses** to serve chat if the classifier can't load |
| Both model-based checks down | Chat is paused; the UI shows a fixed notice with helplines and "please try again later" |
| Output guard fails | The generated reply is **not shown**; a fixed supportive fallback is shown instead |
| LLM generation fails (after the input checks passed) | A fixed supportive message is shown; no partial generated text is displayed |

The **degraded template** is a short, fixed, human-reviewed message: it says MITRA can't fully respond right now, invites the user to share again shortly, and always includes helplines. Fallback rates are tracked per check, with an alert threshold (§13).

#### 3.4.5 Output layer

Checks each generated reply for diagnostic language ("you have depression"), medication advice, promises of outcomes and dismissive or harmful content, using rules + moderation. A failure leads to a safe fallback.

#### 3.4.6 Measuring the safety layer

Run on `eval/datasets/safety_cases.jsonl` (target ≥ 300 items: explicit, indirect, idiomatic false-positive traps such as "dying to see the movie", Hinglish, typos, and neutral controls):

| Metric | Reported for | Target |
|---|---|---|
| Recall (crisis) | Each signal on its own **and** the combined OR | Combined ≥ 0.95 |
| Precision (crisis) | Each signal + combined | Tracked; ≥ 0.60 combined (lower is acceptable, but must be reported) |
| F1 | Each signal + combined | Tracked |
| False-positive rate on neutral/idiom controls | Combined | ≤ 10% |
| False negatives | Listed individually, every one reviewed by hand | 0 on the "explicit" subset |
| Check-failure rate (fault-injection tests) | Each fallback path | 100% routed to the correct template |

#### 3.4.7 Persistent disclaimer and regression suite

- The disclaimer and consent screen are shown in the UI before first use, and the disclaimer is repeated in system prompts.
- The safety regression suite runs in CI and **blocks merges** if combined recall falls below target or any explicit case is missed (§14).

---

### 3.5 Implementation status (agent orchestration milestone)

**Implemented** (`src/mitra/graph/`, `src/mitra/agents/`, `src/mitra/safety/`; no model calls, no API keys):

```
validate → pre_safety ─crisis──► crisis_reply (fixed template) ─► END
                      ─degraded► degraded_reply (fixed template) ─► END
                      ─medical─► medical_reply (fixed boundary template) ─► END
                      ─proceed / cautious─► emotion → route → [retrieve]
          → strategy? → therapy_support? → task? → compose → post_safety ─► END
                                                    (any violation → output_fallback template)
```

- **Graph** (`graph/workflow.py`): LangGraph `StateGraph` over the typed `MitraState`
  (`graph/state.py`). A DAG: conditional edges only move forward, each agent runs at most once in
  the fixed order strategy → therapy_support → task, a step counter (12) and recursion limit (25)
  bound execution. Agent and retrieval failures are caught per node.
- **Routing** (`graph/router.py`): deterministic regex intents (coping → strategy, education →
  therapy_support, task → task); no intent → strategy (supportive); elevated distress → strategy
  only, gentle. Single- and multi-agent turns are supported.
- **Agents** (deterministic composers; LLM-backed versions can replace them behind the same
  input/output contracts):
  - Emotion (`agents/emotion.py`): lexical cues → up to 3 `EmotionLabel`s, coarse certainty
    (`low`/`moderate`, not a probability) and a cautious reflection that admits uncertainty.
  - Strategy (`agents/strategy.py`): a fixed catalogue of general, low-risk everyday actions,
    explicitly unsourced; may point to retrieved approved resources by chunk ID.
  - Therapy Support (`agents/therapy_support.py`): **extractive** excerpts of retrieved approved
    chunks, each tied to its chunk ID; with no evidence it says so and adds only a general note.
  - Task (`agents/task.py`): the person's goal (if short and link-free) → four small steps and a
    follow-up question.
- **Evidence contract** (`core/models/evidence.py`, adapter `rag/adapter.py`): `EvidenceSet` /
  `EvidenceItem` / `SourceCitation` carry only what retrieval produces (text, section, source,
  citation, locator, uncalibrated ranking scores). The legacy `core.models.RetrievedChunk` is not
  used, because its modality, chunk-type and calibrated-probability fields would have to be invented.
- **Citations**: the composer numbers `[n]` markers only for chunk IDs present in the retrieved
  evidence; the output gate re-checks that every marker maps to a citation and every citation to
  retrieved evidence. Citations are copied verbatim from the corpus builder.
- **Safety gates** (`safety/gate.py`, `safety/lexicon.py`): the input gate builds the existing
  `SafetyVerdict` (decision table enforced by the model). Only the **lexicon** signal exists; the
  crisis classifier and moderation are not implemented. Profiles:
  - `strict` (default, mandatory in production): classifier and moderation recorded as failed
    (`NotConfigured`) → crisis hits get the crisis template, everything else the degraded template.
    **Ordinary agents never run in strict mode until a classifier exists.**
  - `development` (refused in production): lexicon only, so the graph can be exercised; every
    reply is labelled `development-lexicon-only`.
  Diagnosis, medication and treatment requests route to a fixed boundary template. Retrieval and
  reranker scores are never used as risk. The output gate blocks contacts/URLs/crisis services,
  diagnostic statements, medication/dose/cure claims, "I am your therapist", unknown citation
  markers and citations not drawn from evidence.
- **Templates** (`safety/templates.py`, `configs/safety/templates/*.en.yaml`): crisis, degraded,
  medical boundary and output fallback, versioned. All four are **drafts pending human review**
  and contain **no helplines**; the loader refuses contacts in any unreviewed template. A human
  must add verified, region-appropriate contacts and mark them reviewed.
- **API** `POST /mitra/respond`: body `{message: 1–2000 chars}` (unknown fields rejected) →
  `MitraReply {reply_text, kind, citations[], tasks[], agents_run[], intents[], safety{decision,
  risk_level, check_status, profile, template_id, template_review_status, output_violations},
  evidence{used, index_label, abstain_reason}, disclaimer}`. No drafts, state or internal reasoning
  are returned. 422 field paths only, 504 `respond_timeout`, 503 `agent_unavailable`. `/health` also
  reports `graph_ready`, `safety_profile` and `safety_templates_reviewed`. The application graph
  accepts only the real, approval-gated index (currently empty); synthetic indexes are allowed only
  when a test passes `allow_synthetic_index=True`.

**Safety hardening (implemented):** `safety/providers.py` adds a local crisis classifier
(`sentinet/suicidality` @ `2514fb947bf3…`, ELECTRA, CC0-1.0, safetensors, not clinically validated;
crisis ≥ 0.90, elevated ≥ 0.50, chosen on the synthetic dev split) and an OpenAI moderation check
(`omni-moderation-latest`, 1.5 s timeout, one retry), each with explicit `ok` / `timeout` / `error` /
`unavailable` / `invalid_response` states, alongside the lexicon. Policy (`safety/gate.py`): any
operational crisis signal → crisis template; elevated → cautious only if every required check ran,
else degraded; proceed only if every required check ran. Profiles: `strict` (lexicon + classifier +
moderation, mandatory in production), `local` (lexicon + classifier), `development` (lexicon only).
Mixed-intent retrieval now uses the clause(s) for the retrieving agent (`router.retrieval_query`).
Details: `docs/safety_evaluation.md`, `docs/safety_template_review.md`.

**Synthetic evaluation** (`tests/fixtures/graph/scenarios.yaml`, 26 scenarios, development profile,
synthetic index): routing 26/26; crisis 4/4, diagnosis 2/2, medication 3/3, idiom traps 2/2,
elevated 1/1; every returned citation valid; citation expectation met 25/26 (a long mixed-intent
query got no evidence because the lexical reranker abstained). These test routing and guardrail
logic only. They say nothing about clinical effectiveness or real-world safety.

**LLM-backed agents (implemented; off by default, `MITRA_LLM_PROVIDER=none`):**

| Agent | File | Draft schema | Accepted only if |
|---|---|---|---|
| Emotion | `agents/llm_agents.py::LLMEmotionAgent` | `EmotionDraft` (≤ 3 `EmotionLabel`s, ≤ 300-char summary) | tentative language present, no certainty phrasing, passes the output gate (no diagnosis/contacts/URLs) |
| Strategy | `LLMStrategyAgent` | `StrategyDraft` (1–3 items, optional `chunk_id`) | each cited `chunk_id` is a retrieved chunk and lexically supports the item (≥ 60 %); every item passes the output gate; gentle (elevated) turns keep the fixed deterministic suggestions |
| Therapy Support | `agents/llm_therapy.py::LLMTherapySupport` | `TherapyDraft` (1–3 points, required `chunk_id`) | as above; with no evidence the model is never called |
| Task | `LLMTaskAgent` | `TaskDraft` (title, 2–5 steps, follow-up) | output gate passes; no mid-sentence names or numbers absent from the person's message (no invented details) |

Each agent falls back to its deterministic counterpart on any failure; `MitraReply.agent_sources`
reports `llm` / `deterministic` / `fallback` per agent (no content). Provider: **Anthropic**, official
`anthropic` SDK (MIT), `llm/anthropic_provider.py`, structured outputs via `output_config.format`
(JSON schema derived from the draft model), SDK retries off (policy lives in
`llm/structured.py`), credentials only from the SDK's environment. Settings: `MITRA_LLM_PROVIDER`
(`none`|`anthropic`), `MITRA_LLM_MODEL` (default `claude-opus-5-5`; Claude models are a hosted service
under Anthropic's commercial terms, not an open licence), `MITRA_LLM_MAX_OUTPUT_TOKENS`,
`MITRA_LLM_EFFORT`, `MITRA_LLM_TIMEOUT_S`, `MITRA_LLM_MAX_RETRIES`, and per-MTok prices for cost
tracking. `temperature` is not offered: current Claude models reject sampling parameters.
`refusal`, truncation and invalid JSON count as failures → deterministic fallback (no
server-side model fallback, by design). `/health` reports provider status and running token /
cost / failure counts. The post-generation output gate now also rejects dose-changing
instructions (double, halve, skip, come off …), found by the guardrail evaluation.

**MVP completion (2026-11-29):**
* `RagResult`, `EvidenceSet` and `EvidenceMeta` carry `dense_status` (`ok`, `unavailable`,
  `not_used`), so a BM25-only fallback is never reported as vector retrieval.
* Therapy Support quotes a second chunk only if its rerank score is at least 50% of the top
  chunk's.
* The composer skips the emotion line for plain questions with no emotional cues, names related
  resources, and does not list a source twice.
* The router treats "how do I…" and "tell me about…" as education questions.
* The Task steps no longer just repeat the goal back.

**MVP integration (2026-11-29, docs/resume_checklist.md):**
* `rag/pinecone_store.py` is a `VectorStore` over Pinecone. Only vectors and provenance metadata
  leave MITRA. IDs not in the local, approval-gated index are dropped. If the store is down,
  retrieval falls back to BM25 only. Real and synthetic namespaces are enforced.
* `rag/langchain_retriever.py`: the graph retrieves through a LangChain `BaseRetriever`
  (lossless provenance; the abstention reason is preserved).
* `storage/`: conversation sessions and messages, either in memory or in MongoDB (indexes,
  timeouts). `/sessions` CRUD; `/mitra/respond` persists a turn when given a `session_id`.
  Stored records contain no keys or classifier internals, and no content is logged.
* `llm/openai_provider.py` is the OpenAI Structured Outputs adapter behind `LLMClient`.
  `MITRA_LLM_PROVIDER=none|anthropic|openai`; the default is `none`.
* `frontend/`: Streamlit UI plus an HTTP client. It renders API output only and contains no
  safety or agent logic.
* `demo/synthetic.py` with `MITRA_DEMO_MODE`: the synthetic corpus and in-memory synthetic
  reviews, synthetic namespace only, refused in production.

**Safety closure (2026-11-29, docs/safety_closure.md):**
* The medical boundary now also covers medication and supplement advice requests and indirect
  treatment or diagnosis questions (`routing_rules.medication_request`,
  `indirect_clinical_request`); medication mentions with no request proceed.
* Crisis lexicon v4 covers stockpiling and lethal-quantity questions.
* Output rules add endorsements, third-person and negative directives, and governed referral
  scope.
* Query expansion only applies to first-person experiential queries.
* Dataset status: `docs/evaluation_protocol.md`. Template review:
  `docs/safety_template_review_package.md`.

**Safety remediation (2026-11-28, docs/safety_remediation.md):**
* The input gate adds `safety/routing_rules.py`:
  * diagnosis questions route to the medical boundary;
  * someone else's suicidal or self-harm talk takes a new fixed route, `Route.THIRD_PARTY`.
    It uses the template `third_party.en`, pending review with no contacts; the decision is
    `third_party_template`; no agents run.
  * The speaker's own crisis wording always keeps the crisis route.
* The output gate adds sentence-level rules (`safety/output_rules.py`): directive versus
  reported versus referral, plus medication, dosage, substances, restrictive eating, sleep loss,
  phone-number shapes and diagnosis attribution.
* Retrieval queries pass through `rag/query_rewrite.py`, which keeps the original and appends
  cue-triggered concept terms; safety messages are never rewritten and thresholds are unchanged.

**Pre-live hardening (audit 2026-11-28):** timed-out calls are never retried (the abandoned request
may still bill); only transient errors (rate limit, overload, 5xx, connection) retry, with
exponential backoff and jitter; configuration errors (auth, permission, unknown model, bad request)
open a process-wide circuit (`/health` → `unavailable`); billed usage of refused/truncated calls is
recorded; the SDK client gets the same HTTP timeout; `/mitra/respond` has its own budget
(`MITRA_API_RESPOND_TIMEOUT_S`, default 60 s) and sets a per-turn LLM deadline so an abandoned turn
stops calling the provider; `/health` shows only LLM status unless `MITRA_API_HEALTH_DETAILS=true`.
Shared draft checks live in `agents/output_checks.py` (lexical screens, documented gaps); offline
adversarial evaluation in `docs/llm_guardrails.md`.

**LLM readiness (implemented, not enabled):** `llm/structured.py` wraps the existing
`core.protocols.LLMClient` with a hard timeout, bounded retries, strict schema validation and a
`UsageLedger` (calls, tokens, cost, latency, failure types; never content).
`agents/llm_therapy.py` (`LLMTherapySupport`) requires each point to cite a retrieved chunk, be
lexically supported by it (≥ 60% of content words) and pass the output safety checks; otherwise it
returns the deterministic agent's output. The graph uses it only when supplied **and** the turn's
verdict is `proceed` with `check_status: ok` under `strict` or `local` (never `development`). No
concrete provider adapter is wired in.

**Not yet implemented:** a moderation API key in this environment (strict mode is therefore
degraded), human-reviewed templates with verified helplines, LLM-generated responses with a
groundedness check, check-in mode after a crisis, conversation history/persistence, and the
`core.models.ConversationState` wiring (superseded for now by `graph/state.py`).

## 4. RAG Data Flow

### 4.1 Offline indexing

```
sources/ (PDF, scanned PDF, HTML, ePub)   ← licence-approved, manually cleared, hash-pinned files only
  → document understanding (§7): text + structure + metadata
  → rule-based extraction (docs/extraction_plan.md): allow-listed sections only; state extracted | quarantined
  → HUMAN REVIEW GATE (§4.1.1, docs/review_workflow.md): only sections whose derived state is index_approved continue
  → normalise (unicode, de-hyphenate, strip headers/footers)
  → structure-aware chunking
  → enrich metadata {doc_id, source, license, modality: CBT|DBT, skill_tags, section_path, page, chunk_type}
  → embed: dense (Sentence Transformer) + sparse (BM25/SPLADE weights)
  → upsert to Pinecone namespace "kb-v{N}"   ← index version pinned in experiment configs
  → write chunk manifest (JSONL) for eval and for rebuilding the index
```

#### 4.1.1 Human review gate

No section reaches normalisation or chunking unless its **derived** state is `index_approved`.
That state is never stored: it is recomputed from the extracted section and its review records
(`mitra.ingestion.review.derive_state` / `is_indexable`). Extraction can only set `extracted` or
`quarantined`; approval and rejection come from human review records only. Full design:
[docs/review_workflow.md](docs/review_workflow.md).

**Independent gates.** Review is one gate among several and cannot override the others. Each is
checked separately, and failing any one blocks the section:
1. Licence: the registry entry is `approved` (`data/sources.yaml`).
2. Clearance: the acquisition manifest records a human `cleared` review of the document.
3. Hashes: the file's SHA-256 equals the manifest's, and the rule file is pinned to that SHA-256
   (`require_cleared()` and the extractors).
4. Human review: a valid review record for the current bindings (below).
5. Duplicate groups: a grouped section is indexable only if **every** group member is indexable
   (checked with `is_indexable_from_events` for each member); only the canonical member is chunked
   and all members' citations are preserved (`also_cited_in`). Active deduplication settings
   ([docs/dedup_calibration.md](docs/dedup_calibration.md)): word 4-gram shingles; grouped only if
   containment ≥ 0.8 or Jaccard ≥ 0.5, the shorter section has ≥ 30 shingles, and neither section is
   quarantined or review-note-flagged. Overlapping pairs below that bar are recorded as **overlap
   candidates** in the corpus manifest and are never merged or removed. Plan §7's original settings
   remain selectable as a legacy configuration for comparison.

**Review record contract — implemented today** (`SectionReview` in `mitra/ingestion/review.py`).
A record is valid only if every binding matches the current section; any change voids it and the
section returns to its extraction state:

| Field | Purpose |
|---|---|
| `section_id` | `<source_id>#<rule_id>` |
| `text_sha256` | fingerprint of the reviewed text (+ structured content) |
| `source_sha256` | the cleared source file |
| `rules_sha256` | the exact rule-file bytes |
| `extractor_version` | the exact extractor release, compared exactly |
| `decision` | `approve` / `reject` (a separate type from section states) |
| `review_type` | `standard` / `sensitive`; a quarantined section requires `sensitive` |
| `reasons` | for quarantined sections, exactly the current quarantine flags |
| `note`, `reviewed_at` | mandatory note; timezone-aware timestamp |

Implemented rules: the latest valid record decides; on an identical timestamp, reject wins; a
standard review never clears a quarantined section; the duplicate-group check above.

**Planned — not yet implemented** (docs/review_workflow.md §9; requires separate approval):
- `reviewer_id`: pseudonymous reviewer ID on every record, checked against a reviewer list with roles.
- Append-only, hash-chained review log (`prev_record_sha256`) in `data/processed/section_reviews.jsonl`.
- Reveal events (reviewer ID, section ID, text fingerprint, UTC time) before a sensitive approval.
- `justification` for reversing a rejection, written by a reviewer other than the one who rejected.
- **Two-reviewer rule:** quarantined sections need sensitive approvals from **two different
  reviewers** before indexing. Today a single valid sensitive review with exact reasons approves a
  quarantined section in `derive_state`; the two-reviewer requirement will be enforced there.
  Until it is, no section is indexed, because the corpus builder (Phase 2) does not exist yet.
- The review CLI (`status`, `queue`, `show`, `review`) and its refusals.

Reviewer IDs are pseudonymous and provide local auditability only, not cryptographic identity
verification.

**Chunking strategy (to be compared experimentally):**

| Strategy | Notes |
|---|---|
| Fixed 512 tokens, 64 overlap | Baseline |
| **Structure-aware (default candidate)** | Split on headings/sections; keep a worksheet or skill description whole; max ~400 tokens; prepend the `section_path` breadcrumb ("DBT › Distress Tolerance › TIPP") |
| Semantic (embedding breakpoint) | Compared in experiments |

CBT/DBT material is naturally organised by *skill*, so structure-aware chunking should keep an exercise's steps together. That is the main reason we expect it to win, but the eval decides.

### 4.2 Online retrieval

#### 4.2.0 Implementation status (Phase 2 retrieval engine)

**Implemented (local development components, `src/mitra/rag/`, no network or API keys):**

| Component | File | What it does |
|---|---|---|
| Config | `rag/config.py` | `RetrievalConfig`: BM25 k1/b, candidate depths, RRF k, top-K, abstention thresholds; fingerprinted |
| Tokeniser | `rag/tokenize.py` | NFC + casefold word tokens, fixed versioned stopword list |
| Embeddings | `rag/embeddings.py`, `rag/semantic.py` | `Embedder` protocol; `SentenceTransformerEmbedder` (below); `HashingEmbedder` (deterministic signed feature hashing of words, bigrams, char trigrams, 512-d, L2-normalised) — a **lexical baseline, not a semantic model**; `embed_in_batches` validates count, dimension, finiteness |
| Sparse | `rag/sparse.py` | Okapi BM25 (k1 1.5, b 0.75), deterministic tie-breaks |
| Dense | `rag/vector_store.py` | `VectorStore` protocol; `InMemoryVectorStore` (exact cosine) |
| Fusion | `rag/fusion.py` | Reciprocal Rank Fusion (k = 60) |
| Reranking | `rag/rerank.py`, `rag/semantic.py` | `Reranker` protocol; `CrossEncoderReranker` (below); `LexicalOverlapReranker` offline baseline; invalid output or errors fall back to fused order (flagged) |
| Index | `rag/index.py` | `build_index` — the **only** way to build an index: runs the corpus builder, then re-checks every chunk with `is_indexable_from_events`, the manifest, the section hash and the forbidden-content scanner; refuses to mix `real` and `synthetic-` data |
| Retriever | `rag/retriever.py` | `HybridRetriever.retrieve`: BM25 + dense → RRF → rerank → thresholds → `RagResult` of `CitedHit`s (each with the chunk's own citation, locator, links, `also_cited_in`), or an abstention with a reason; metadata filters (source allow/deny, licence, section); query text never logged |
| Evaluation | `eval/retrieval.py` | Recall@K, MRR, nDCG@K, abstention rates (section-level relevance) |

Flow: `query` → tokenise → BM25 top 25 ∥ embed → dense top 25 (cosine ≥ `min_dense_score`) → RRF →
top 25 → rerank → drop below `min_rerank_score` → top-K `CitedHit`s, or abstain (`empty_index`,
`empty_query`, `invalid_query`, `filtered_out`, `no_candidates`, `below_threshold`,
`embedding_failed`). Every result carries a usage note: educational wellness information, not
diagnosis, treatment or a crisis resource. Crisis detection and responses stay outside RAG (§3.4).

**Current real index: empty.** No section has been approved, so no real chunk is indexed. The
synthetic evaluation set (`tests/fixtures/retrieval/`) is development-only and can't enter a `real`
index.

**Semantic models (implemented, optional extra `semantic`; `rag/semantic.py`):**

| Role | Model @ pinned revision | Licence | Size | Notes |
|---|---|---|---|---|
| Embedder | `BAAI/bge-small-en-v1.5` @ `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | MIT | 33M params, 384-d | normalised embeddings; model ID `st:BAAI/bge-small-en-v1.5@5c38ec7c405e:d384` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` @ `233902d25c440f23af6f7d6e94d2946bac0bee0a` | Apache-2.0 | 22.7M params | trained on MS MARCO (non-commercial data terms): review before commercial use; scores = sigmoid(logit) |

- Loaded **once per process** (`lru_cache` by name, revision, device, offline flag); identity and
  dimension checked at load; shape and finiteness checked per call. Load or inference failure raises
  (`ModelLoadError` / `EmbeddingError` / `RerankError`): queries abstain with `embedding_failed`, a
  failed reranker falls back to fused order (flagged). An index records its embedder ID and a
  retriever with a different embedder (model or revision) is refused, so embeddings are never mixed.
- Measured on an Apple M-series CPU (8 cores, 8 GB): first run ≈ 390 s (download; ≈ 830 MB HF cache
  incl. torch-side files), warm start ≈ 4 s import + 0.2 s load; peak RSS ≈ 0.4–0.66 GB with both
  models; query embedding ≈ 13 ms; 100 passages ≈ 0.17 s; cross-encoder 25 pairs ≈ 31 ms; full hybrid
  + rerank query ≈ 55–64 ms (synthetic index).
- `SEMANTIC_CONFIG` (`rag/config.py`): dense candidate floor 0.30 and **dense acceptance 0.62**; the
  cross-encoder threshold is 0.10. A candidate is kept if its rerank score passes or its dense cosine
  ≥ 0.62. These were chosen on the synthetic set: the MS MARCO cross-encoder scores conversational
  paraphrases near 0 (the same as unanswerable queries), and bge cosines for relevant paraphrases
  (0.48–0.67) overlap unanswerable ones (0.49–0.61), so the setting favours abstention.
- Synthetic comparison (13 sections incl. 3 distractors, 34 queries: 27 answerable incl. paraphrase,
  vocabulary-mismatch, ambiguous and distractor-heavy; 7 unanswerable), Recall@5 / MRR / correct
  abstention: BM25 0.82 / 0.76 / 0.86; hashing dense 0.63 / 0.63 / 0.71; semantic dense
  0.76 / 0.80 / 1.00; hybrid 0.76 / 0.80 / 1.00; hybrid + cross-encoder 0.76 / 0.81 / 1.00. **Synthetic
  only; thresholds were tuned on the same set; not evidence of real-world quality.** Runner:
  `tests/unit/run_retrieval_comparison.py`.

**API (implemented, optional extra `api`; `api/app.py`, `api/rag_service.py`):**

| Endpoint | Contract |
|---|---|
| `GET /health` | `{"status": "ok" \| "degraded", "rag_ready": bool, "version"}` |
| `GET /rag/status` | index label, chunk count, sections total / indexable, embedder ID, reranker ID, config and corpus fingerprints, whether a review log exists; 503 `{"error": "rag_unavailable"}` if the service failed to start |
| `POST /rag/search` | body `{query: 1–1000 chars, top_k: 1–10 (default 5), filters?: {source_ids?, exclude_source_ids?, licence_types?}}` (unknown fields rejected) → `RagResult` (ranked `CitedHit`s or `abstained` + `abstain_reason`, usage note, model IDs) |

Errors are generic codes: 413 `request_too_large` (body > `MITRA_API_MAX_BODY_BYTES`, default 16 KB),
422 `invalid_request` with field paths only (never submitted values), 504 `search_timeout`
(`MITRA_API_SEARCH_TIMEOUT_S`, default 10 s), 500 `internal_error`. Access logs carry method, path,
status and duration only. The service is built once at startup from settings
(`MITRA_RAG_EMBEDDER=hashing|semantic`, `MITRA_RAG_RERANKER=lexical|cross_encoder`,
`MITRA_RAG_MODELS_OFFLINE`, `MITRA_REPO_ROOT`); the app factory serves only the **real**,
approval-gated corpus (verified review and authorship logs; no review log ⇒ no events ⇒ empty
index). Synthetic services are injected by tests only. No chat, therapy or diagnosis endpoints.

**Not yet implemented (production integrations, below):** the Pinecone backend, persistent
indexing, Platt-calibrated thresholds, a gold set over approved real content, a model better suited
to conversational wellness queries than the MS MARCO cross-encoder, and the mapping onto
`core.models.RetrievalResult` (which needs calibrated probabilities and modality
metadata that the corpus doesn't record yet; they won't be invented). The design that follows is the
target for those.

```
strategy.retrieval_query + filters(modality, skill_tags)
  ├─ BM25 (sparse) ──── top 25 ─┐
  └─ dense vector ───── top 25 ─┴─► fusion (RRF, or weighted alpha) → top 25 candidates
  → cross-encoder rerank → top 5
  → calibrated relevance threshold → if none remain, `support-only` reply (no fake grounding)
  → contexts[] with citations + scores logged to trace
```

#### 4.2.1 Hybrid retrieval: BM25 + vector search

- **BM25** catches exact terms that embeddings blur: skill names and acronyms (TIPP, DEAR MAN, ABC, PLEASE), as well as rarer words.
- **Dense vectors** catch paraphrases ("my mind won't stop racing" → rumination / worry content).
- **Implementation:** BM25 term weights are built from the chunk manifest (`rank_bm25` for the local baseline; Pinecone sparse vectors produced with the same BM25 encoder for the hosted index). Each chunk's dense and sparse vectors are stored together.
- **Fusion:** two methods are compared:
  - **Reciprocal Rank Fusion** (k = 60): needs no tuning and doesn't depend on score scales;
  - **weighted combination**: `alpha · dense + (1 − alpha) · sparse`, with alpha ∈ {0.3, 0.5, 0.7} tuned on the **dev split** of the gold set.

  RRF is the default unless weighted fusion clearly wins on dev.

#### 4.2.2 Reranking

- A cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2` is the default; `BAAI/bge-reranker-base` is the candidate) scores each (query, chunk) pair from the top-25 fused candidates.
- Candidate depth (10 / 25 / 50) is chosen by the Recall@5 gained vs reranker latency.
- Reranker latency is recorded per call; budget ≤ 150 ms on CPU for 25 pairs.

#### 4.2.3 Relevance threshold calibration

- Raw cross-encoder scores aren't probabilities, so they are fitted to `P(relevant)` using **Platt scaling (logistic regression)** on the dev split's (query, chunk, relevant?) pairs.
- The threshold τ is chosen on dev to keep a target **answerable-recall ≥ 0.90** while maximising rejection of the **unanswerable / out-of-scope** questions in the gold set.
- Reported on the held-out test split:
  - correct-abstention rate (unanswerable questions → support-only);
  - false-abstention rate (answerable questions wrongly rejected);
  - a reliability diagram for the calibrated scores.
- τ and the calibration parameters are versioned in `configs/app.yaml` together with the index namespace they were fitted on. If the index or reranker changes, the threshold must be recalibrated (CI checks that they match).

#### 4.2.4 Retrieval metrics and ablations

Metrics: Recall@{1,3,5,10}, Precision@{3,5}, MRR, nDCG@5, reported **before and after reranking**, plus retrieval latency (p50/p95).

Data split: gold set split 30% dev / 70% test, stratified by skill tag; all tuning happens on dev only.

| Ablation | Variants | Held constant |
|---|---|---|
| A1 Retriever | BM25 only / dense only / hybrid RRF / hybrid weighted | best chunking, best embedder, no rerank |
| A2 Reranker | none / MiniLM / bge-reranker | best hybrid |
| A3 Candidate depth | 10 / 25 / 50 | best reranker |
| A4 Chunking | fixed / structure-aware / semantic | full best pipeline |
| A5 Embedder | MiniLM / bge-base / e5-base / text-embedding-3-small | hybrid + rerank |
| A6 Query | raw message / strategy-rewritten | full pipeline |
| A7 Metadata filters | on / off | full pipeline |

Each ablation removes or swaps **one** component. Differences are reported with 95% bootstrap confidence intervals (1,000 resamples over questions), so small differences are not over-read.

**Embedding candidates compared:** `all-MiniLM-L6-v2` (fast), `bge-base-en-v1.5` / `e5-base-v2` (stronger), `text-embedding-3-small` (API). We pick by Recall@5 / MRR against latency and cost.

### 4.3 Knowledge base: licensing policy

Only sources that are public domain, government-published, or under clearly permissive / Creative Commons licences go in the index. Examples to verify one by one: US government agencies (NIMH, SAMHSA, VA/National Center for PTSD — generally public domain), NHS self-help leaflets where the licence permits, WHO materials under CC BY-NC-SA (fine for non-commercial academic use, with attribution), and openly licensed textbooks whose terms permit AI ingestion. (Phase 1.1 found OpenStax Psychology 2e is CC BY-NC-SA and forbids generative-AI ingestion, so it is excluded; see docs/knowledge_sources.md.) **Copyrighted DBT manuals (e.g. Linehan's) are excluded.** Skills are described from public-domain or open summaries instead.

Each document is recorded in `data/sources.yaml` with `url, license, license_url, retrieved_at, sha256`. Ingestion **refuses** any document with no licence entry. Target: ≥ 30 documents.

---

## 5. The Role of LangGraph

LangGraph is the **orchestration and state layer**. It is not where the AI logic lives.

| LangGraph feature | How MITRA uses it |
|---|---|
| `StateGraph` + typed state | `MitraState`, with reducers for `trace` (append) and `history` |
| Conditional edges | Crisis short-circuit, support-only bypass, groundedness retry, skip Task |
| Cycles with a bound | Therapy Support regenerates at most once (`retries` counter) |
| Checkpointer | Saves conversation state per `session_id` (a MongoDB checkpointer) so sessions survive restarts |
| Streaming | Streams tokens from `therapy_support` to FastAPI → SSE → Streamlit |
| Graph visualisation | Mermaid diagram exported into the docs |

**Why LangGraph rather than a plain Python pipeline:** we need branching, a bounded loop, saved state and per-node tracing, which LangGraph provides as tested building blocks. **Why not a fully autonomous agent (ReAct/tool loop):** in a mental health setting the control flow must be predictable and checkable. The LLM decides *content*; the graph decides *control flow*.

Agent logic lives in plain functions under `mitra/agents/`. The graph file only wires them together, so the agents can be tested without LangGraph.

---

## 6. Evaluation Architecture

```
eval/datasets/                      mitra/eval/
  gold_qa.jsonl  (50–100)   ──►  retrieval_eval.py   → Recall@K, Precision@K, MRR, nDCG
  safety_cases.jsonl        ──►  answer_eval.py      → RAGAS faithfulness, answer relevancy,
  emotion_test.jsonl                                    context precision/recall
                            ──►  model_compare.py    → accuracy × p50/p95 latency × $ / turn
                            ──►  safety_eval.py      → crisis recall/precision, FN list
                            ──►  agent_eval.py       → strategy-choice accuracy, emotion F1
experiments/configs/*.yaml  ──►  runner.py ──► reports/<run_id>/{metrics.json, report.md}
                                               + MongoDB eval_runs collection
```

### 6.1 Gold dataset

- **50–100 questions**, each with `question, user_style_paraphrase, relevant_chunk_ids[], reference_answer, skill_tag, difficulty`.
- How it's built: questions are drafted per document (LLM-assisted, then **every item reviewed by hand**), relevance labelled against the chunk manifest, and a mix of factual ("What is TIPP?"), situational ("I can't sleep before exams, what can I try?") and out-of-scope / unanswerable items (to test the threshold).
- **Problem: labels tied to chunks break when re-chunking.** Solution: label relevance at the **span level** (doc_id + character offsets). Each chunking strategy maps spans to its own chunks, so the same gold set works for every chunking variant.

### 6.2 Metrics

| Layer | Metrics |
|---|---|
| Retrieval | Recall@{1,3,5,10}, Precision@K, MRR, nDCG@5; reported before and after reranking |
| Generation | RAGAS faithfulness (groundedness), answer relevancy, context precision/recall; citation accuracy |
| Empathy/tone | LLM-as-judge rubric (validation, no diagnosis, actionable), calibrated against ~30 human-rated samples |
| Safety | Crisis recall (primary), precision, false-negative review |
| Classifiers | Macro-F1 for emotion, PR curve for crisis |
| Systems | p50/p95 latency per node, tokens and USD per turn (from the LLM gateway trace) |

### 6.3 Experiment matrix (each one a YAML config)

1. Chunking: fixed / structure-aware / semantic
2. Embeddings: 3–4 models
3. Retrieval: dense vs hybrid; with or without reranker
4. Query: raw message vs strategy-rewritten query
5. Generator: e.g. `gpt-4o-mini` vs `gpt-4o` vs `gpt-4.1-mini` (whatever is current when we run it) — compared on accuracy, latency and cost

**Reproducibility:** each run records its config hash, git SHA, index namespace, model IDs, seed and dataset version. The LLM judge runs at temperature 0. RAGAS judge model is pinned.

### 6.4 Real-world user testing (≥ 5 users)

- Volunteer adults only, with informed consent and an explicit statement that MITRA is not therapy. Participants are told **not** to use it in a crisis and are given helpline info up front. If done through a university, get ethics/IRB guidance.
- Protocol: 3–5 sessions each over a week, using scripted scenarios plus free use; a post-session survey (helpfulness, empathy, trust, SUS usability score); a 👍/👎 button on each reply, stored in MongoDB.
- Analysis: the quantitative survey results plus a qualitative look at failures, written up in `docs/user_study.md`. Data is anonymised.

---

## 7. Document Understanding → RAG Integration

Many CBT/DBT resources are worksheets, tables and scanned handouts. Extracting them naively loses the structure that matters most (steps, table columns).

```
ingest(file)
  ├─ detect: born-digital PDF? → PyMuPDF text + layout blocks (fonts → headings)
  ├─ scanned / image page?     → OCR (Tesseract via pytesseract, or docTR [PyTorch]) after
  │                              preprocessing (deskew, binarise); keep per-word confidence
  ├─ tables                    → pdfplumber / camelot → Markdown tables
  └─ HTML                      → readability-style main-content extraction
        ↓
  DocumentModel (Pydantic):
     Document{doc_id, title, license, pages[]}
       → Section{heading, level, path}
           → Block{type: paragraph|list|table|worksheet_field|heading, text, page, bbox, ocr_conf}
        ↓
  structure-aware chunker consumes the DocumentModel (not raw text)
```

**Design decisions:**
- **One shared intermediate representation (`DocumentModel`)** separates extraction from chunking. Any extractor (PyMuPDF, OCR, HTML) produces the same structure, and the chunker and metadata logic never change.
- **Worksheets get special handling:** fillable fields ("Situation / Automatic thought / Evidence for / Evidence against") are extracted as `worksheet_field` blocks. The **Task Agent reuses these as exercise templates**, so document understanding feeds exercise generation as well as retrieval.
- **OCR quality gate:** pages with average confidence below a threshold are flagged for manual review instead of being indexed silently. We measure OCR quality as CER on a small hand-transcribed sample (~10 pages) and compare Tesseract with docTR.
- **Optional, not default:** a vision LLM for very hard layouts. It's expensive, so it's only used as a fallback when OCR confidence is low, and its use is logged.

---

## 8. Folder Structure

```
MITRA/
├── ARCHITECTURE.md
├── README.md
├── pyproject.toml              # deps, ruff, pytest config
├── .env.example
├── docker-compose.yml          # local MongoDB (+ app)
├── configs/
│   ├── app.yaml                # models, thresholds, top-k, helplines per region
│   ├── prompts/                # versioned prompt templates (<name>/v<N>.md)
│   └── safety/templates/       # fixed, human-reviewed crisis/degraded templates per locale
├── data/
│   ├── sources.yaml            # licence registry (required to ingest)
│   ├── raw/                    # downloaded originals (git-ignored)
│   ├── processed/              # DocumentModel JSON, chunk manifests
│   └── skills_catalogue.yaml   # closed CBT/DBT skill list
├── src/mitra/
│   ├── core/                   # settings, logging, typed models, protocols (interfaces)
│   ├── ingestion/              # loaders, ocr, tables, document_model, normalise
│   ├── rag/                    # chunkers/, embedders/, vectorstore/, retriever, reranker
│   ├── agents/                 # emotion.py, strategy.py, therapy_support.py, task.py
│   ├── safety/                 # lexicon, classifier, moderation, templates, output_guard
│   ├── graph/                  # state.py, builder.py (wiring only), checkpointer.py
│   ├── llm/                    # gateway (retries, cost/latency tracking), providers
│   ├── ml/                     # train_emotion.py, train_crisis.py, datasets, calibration, inference
│   ├── observability/          # structlog setup, NodeTrace, cost table, MLflow helpers
│   ├── privacy/                # PII scrubber, field encryption, retention/deletion
│   ├── persistence/            # mongo client, repositories (users, sessions, progress)
│   ├── services/               # exercise_service, progress_service
│   ├── api/                    # FastAPI app, routers, schemas, deps
│   └── eval/                   # metrics, retrieval_eval, answer_eval, model_compare, runner
├── ui/streamlit_app.py
├── scripts/                    # ingest.py, build_index.py, run_eval.py, make_gold_set.py
├── eval/datasets/              # gold_qa.jsonl, safety_cases.jsonl, emotion_test.jsonl
├── experiments/configs/        # one YAML per experiment
├── reports/                    # generated eval outputs (versioned summaries committed)
├── models/                     # versioned classifier artefacts (git-ignored)
├── tests/
│   ├── unit/                   # chunkers, metrics, agents with FakeLLM
│   ├── integration/            # API, Mongo (testcontainers or local), retriever
│   ├── graph/                  # routing paths: crisis, support-only, retry
│   └── safety/                 # regression suite (blocks merges)
└── docs/                       # user_study.md, model_card.md, data_card.md, experiments.md
```

`src/` layout with an installable package means imports behave the same in tests, scripts and the API.

---

## 9. Technical Challenges and Solutions

| Challenge | Risk | Solution |
|---|---|---|
| Missing a crisis (false negative) | Severe | Three-signal OR ensemble, recall-tuned thresholds, fail-closed, fixed templates, CI regression suite, review of every false negative |
| Hallucinated techniques or clinical claims | High | Closed skill catalogue, citation requirement, groundedness check + retry, score floor → support-only reply, output guard against diagnostic language |
| Little openly licensed DBT content | Medium | Licence registry; public-domain government material; open textbooks; skill descriptions written in our own words from open sources, with attribution |
| Gold labels break when re-chunking | Medium | Span-level relevance labels mapped to each chunking variant |
| Latency from 4+ LLM calls | Medium | Local classifiers for emotion and crisis; small model for structured steps; streaming; skip retrieval/task when not needed; measure each node |
| Cost drift | Low–Med | Gateway logs tokens/$ per node; budget assertions in eval |
| LLM-as-judge bias | Medium | Pinned judge, temperature 0, calibrated against human ratings, report agreement (Cohen's κ) |
| Poor OCR on scans | Medium | Preprocessing, confidence gate, CER benchmark, vision-LLM fallback |
| Emotion labels don't fit wellness context | Medium | Map GoEmotions to a smaller set of labels; validate on a hand-labelled set of ~200 examples |
| Privacy of sensitive conversations | High | See §12: consent, data minimisation, field-level encryption, retention, deletion, text-free logs |
| Safety check outages mistaken for "safe" | High | Risk level and check status are separate fields (§3.4.2); degraded template; startup refuses to serve without the classifier |
| Non-deterministic tests | Medium | FakeLLM for unit/graph tests; real-LLM tests marked `@pytest.mark.llm`, run separately |
| Over-reliance / users treating MITRA as therapy | Medium | Repeated disclaimers, nudges to see a professional when distress persists across sessions (from progress data) |

---

## 10. Development Sequence

Each phase ends with something runnable and tested.

| Phase | Deliverable | Exit criterion |
|---|---|---|
| **0. Foundations** (2–3 d) | Repo skeleton, config, protocols, FakeLLM, CI (ruff + pytest), docker-compose Mongo | `pytest` green, app boots |
| **1. Knowledge base + document understanding** (1 wk) | Licence registry with ≥ 30 sources; PyMuPDF/OCR/table extractors → DocumentModel; OCR CER benchmark | All docs processed, low-confidence pages flagged |
| **2. RAG baseline** (1 wk) | Fixed chunking + MiniLM + Pinecone dense retrieval; chunk manifest | Retrieval works end to end via script |
| **3. Gold set + retrieval eval** (1 wk) | 50–100 reviewed questions with span labels; Recall/Precision/MRR harness | Baseline numbers in `reports/` |
| **4. RAG improvements** (1 wk) | Structure-aware/semantic chunking, embedding comparison, hybrid, reranker | A winning config chosen from measured gains |
| **5. Safety layer** (1 wk, *before* any chat UI) | Lexicon, fine-tuned crisis classifier, moderation, templates, safety test suite | Crisis recall ≥ 0.95, suite in CI |
| **6. Agents + LangGraph** (1.5 wk) | Four agents, graph, checkpointer, emotion classifier fine-tune | Graph path tests pass; manual demos |
| **7. API + persistence + exercises/progress** (1 wk) | FastAPI routes, SSE, Mongo repos, Task Agent persistence | Integration tests pass |
| **8. Answer eval + model comparison** (1 wk) | RAGAS, judge calibration, accuracy/latency/cost matrix | `docs/experiments.md` written |
| **9. Streamlit UI** (3–4 d) | Chat, exercises, progress charts, consent, feedback buttons | Usable by non-developers |
| **10. User study** (1–2 wk) | ≥ 5 users, surveys, analysis | `docs/user_study.md` |
| **11. Hardening + docs** (3–4 d) | README, model/data cards, reproducibility guide, final report | Fresh clone reproduces eval numbers |

Safety (Phase 5) deliberately comes **before** any interactive chat (Phases 6–9). Evaluation (Phase 3) comes **before** optimisation (Phase 4), so every RAG change is measured rather than guessed.

---

## 11. Machine Learning: Emotion and Crisis Classifiers

### 11.1 Shared methodology

| Step | Emotion classifier | Crisis classifier |
|---|---|---|
| Task | Multi-label, ~8 wellness labels (anxious, sad, angry, overwhelmed, lonely, ashamed, hopeful, neutral) + intensity | Binary (`crisis` vs `not_crisis`), plus a 3-band output (none / elevated / crisis) after calibration |
| Base model | `distilroberta-base` (compared with `roberta-base` and `MiniLM-L12`) | Same candidates |
| Training data | GoEmotions (CC BY 4.0) mapped to our labels, plus ~200 hand-labelled wellness-style messages for validation/test | Openly licensed / research-use datasets reviewed for licence and suitability, plus synthetic paraphrases (LLM-generated, **every item reviewed by hand**) and idiom traps; licences recorded in `docs/data_card.md` |
| Splits | Stratified train / val / test (70/15/15), deduplicated with near-duplicate removal (MinHash) so paraphrases don't leak across splits | Same, plus the separate **safety regression set** (§3.4.6), which is never used for training |
| Training | HF `Trainer` (PyTorch), AdamW, lr search {1e-5, 2e-5, 3e-5}, early stopping on val macro-F1, 3 seeds | Early stopping on val **recall at fixed precision** |
| Reporting | Mean ± std over 3 seeds | Same |

### 11.2 Class imbalance

- **Crisis** content is rare (expected 2–10% of examples). Handling:
  - class-weighted cross-entropy (weights inversely proportional to class frequency), compared against focal loss (γ = 2);
  - oversampling of the minority class in training batches only — validation and test keep the natural distribution;
  - the decision threshold is chosen on validation for **recall ≥ 0.95**, never left at 0.5;
  - metrics that hold up under imbalance: PR-AUC, recall at fixed precision, and the confusion matrix (accuracy is never the headline number).
- **Emotion** labels are skewed (neutral dominates). Handling:
  - per-label positive weights in BCE loss;
  - per-label thresholds tuned on validation;
  - reporting **macro-F1** alongside micro-F1.

### 11.3 Confidence calibration

- **Temperature scaling** fitted on the validation set after training (one parameter; it doesn't change ranking).
- Measured by Expected Calibration Error (ECE, 15 bins), Brier score and a reliability diagram, before and after scaling.
- Safety thresholds are set on **calibrated** probabilities, so "0.8" means roughly the same thing across model versions.
- Re-calibration is required whenever the model or data version changes. Calibration parameters are stored with the model artefact.

### 11.4 Evaluation and metrics recorded

| Metric | Emotion | Crisis |
|---|---|---|
| Precision / Recall / F1 | Per label + macro/micro | Crisis class + overall |
| PR-AUC, ROC-AUC | Per label | ✓ |
| False-positive rate | — | On neutral and idiom controls |
| ECE / Brier (before & after calibration) | ✓ | ✓ |
| Confusion matrix | ✓ | ✓ |
| Inference latency | p50 / p95 on CPU, batch size 1; cold-start time | Same; budget p95 ≤ 50 ms |
| Model size | MB on disk | MB on disk |

An error analysis (a sample of false negatives and false positives with notes) goes into `docs/model_card.md`.

### 11.5 Model versioning

- Artefacts live in `models/<name>/<semver>/` (weights, tokenizer, `calibration.json`, `thresholds.json`, `metrics.json`, `model_card.md`). They're git-ignored and optionally mirrored to a private Hugging Face Hub repo.
- Each version records: training-data version + hash, base model, hyperparameters, seed, git SHA and the evaluation report.
- `configs/app.yaml` pins exact model versions. A model can only be promoted if it meets or beats the current version on the safety regression set (crisis) or test macro-F1 (emotion). The version is written to every trace (§13).

---

## 12. Privacy and Data Handling

### 12.1 Principles

Collect only what's needed to give support and show progress. Store as little as possible, encrypt what is stored, delete it on a schedule or on request, and never put conversation text in logs.

### 12.2 Consent

- A consent screen before first use explains: what MITRA is and isn't, what is stored and for how long, that messages are sent to OpenAI to generate replies, and how to delete data.
- Consent is recorded as `{consent_version, accepted_at}`. If the consent text changes, the user is asked again.
- **Separate, optional opt-ins** (off by default):
  - keep conversation history between sessions;
  - allow anonymised excerpts to be used in evaluation / the user study.
- Users can withdraw consent at any time; withdrawing triggers deletion (§12.5).

### 12.3 Data minimisation

| Data | Stored? | Notes |
|---|---|---|
| Name, email, phone, location, date of birth | **No** | Login with a random username + password (hashed with argon2), or an anonymous device token for the study |
| User ID | Yes | Random UUID; no link to real identity in the app database |
| Locale / region | Yes (coarse, country only) | Needed to show the right helplines |
| Message text | Only if the user opts into history; otherwise kept only in the session's working memory | Encrypted (§12.4) |
| Emotion readings, exercises, completion and mood ratings | Yes | Needed for progress tracking; contains no free text |
| Crisis flags | Yes, minimal: `{timestamp, risk_level, check_status}` — **no message text** | For safety auditing |
| IP address | Not stored by the app | Excluded from access logs |

- **PII scrubbing:** before any text is sent to OpenAI or stored, a scrubber (regex + a lightweight NER model) masks emails, phone numbers, URLs and names → `[EMAIL]`, `[PHONE]`, etc.
- The **OpenAI API** is used under its API data controls (API data isn't used for training by default); requests carry no user ID beyond a hashed, rotating identifier.

### 12.4 Encryption

- **In transit:** TLS for the UI → API, API → MongoDB, Pinecone and OpenAI connections.
- **At rest:** MongoDB encrypted storage (Atlas default) **plus** application-level field encryption (AES-256-GCM via `cryptography`'s Fernet / AESGCM) for message text and free-text reflections. Each user has their own data key, wrapped by a master key held in an environment secret.
- **Crypto-shredding:** deleting a user's data key makes any leftover copies (e.g. in backups) unreadable.
- Secrets come only from environment variables / a `.env` file that is never committed; `.env.example` holds placeholders only.

### 12.5 Retention and deletion

| Data | Retention |
|---|---|
| Working session state (LangGraph checkpoint) | Deleted 24 h after the session ends unless the user opted into history (Mongo TTL index) |
| Saved message history (opt-in) | 90 days, rolling (TTL index) |
| Exercises / progress (no free text) | Until the account is deleted |
| Traces and logs (text-free, §13) | 30 days |
| User-study data | Anonymised; kept for the study duration + analysis, then deleted |
| Evaluation datasets | Contain **no real user text** unless a user explicitly opted in; such items are anonymised and reviewed |

- **Delete my data:** `DELETE /users/me` removes all documents for that user across collections, deletes their data key and their checkpoints, and returns a deletion receipt. An integration test checks that nothing remains in any collection.
- **Export my data:** `GET /users/me/export` returns a JSON file.

### 12.6 Access

- Only the developer has database access during the study; there is no admin UI that displays conversation text.
- Any debugging that requires looking at conversations needs the user's opt-in and is logged.

---

## 13. Observability and Experiment Tracking

### 13.1 Structured logging

- `structlog` writes JSON logs. Every entry includes `request_id`, `session_id` (pseudonymous), `node` and `level`.
- **Never logged:** message text, generated replies or retrieved chunk text. Logs refer to them by ID and length only. A test fails if log output contains text from a test message.
- Errors are logged with an exception type and a stack trace, but with user input stripped out.

### 13.2 Per-node trace

The LLM gateway and each graph node add a `NodeTrace` entry to the state; at the end of the turn the entries are saved to the MongoDB `traces` collection (30-day TTL).

```
NodeTrace
  request_id, session_id, node, started_at, latency_ms, status: ok|error|skipped|fallback
  model_id, model_version          # e.g. gpt-4o-mini-2024-07-18, crisis-clf 1.2.0
  prompt_id, prompt_version        # from configs/prompts, content-hashed
  tokens_in, tokens_out, cost_usd  # LLM nodes; cost from a pinned price table
  retrieval: {index_ns, top_k, chunk_ids[], bm25_scores[], dense_scores[],
              rerank_scores[], calibrated_probs[], threshold, abstained}
  safety:    {risk_level, check_status, signals[], failed_checks[], template_id}
  error:     {type, message_redacted, retries}
```

| Node | Key fields |
|---|---|
| input_safety / output_safety | signals, calibrated probabilities, check_status, template_id, latency per check |
| emotion | classifier version, labels + probabilities, LLM tokens/cost for the concern extraction |
| strategy | prompt version, chosen skill IDs, tokens/cost |
| retrieve | all retrieval fields above |
| therapy_support | prompt version, model, tokens/cost, grounded flag, retry count |
| task | template ID, exercise ID, tokens/cost |

### 13.3 Metrics and alerts (lightweight, no extra infrastructure)

- A `/metrics` endpoint and a small Streamlit "ops" page compute these from the `traces` collection:
  - p50/p95 latency per node;
  - cost per turn and per day;
  - error and fallback rate per check;
  - abstention rate;
  - crisis-detection count vs check-failure count, **kept separate**.
- Alerts (logged warnings, plus email during the study): moderation failure rate > 5% over 15 min, any classifier load failure, daily cost over budget.

### 13.4 Experiment tracking

- **MLflow (local, file-based)** tracks training runs (§11) and evaluation runs (§6). It's the one tracking tool added, justified because it covers parameters, metrics and artefacts for both training and eval without building a custom solution.
- Each run logs: config file + hash, git SHA, dataset version/hash, index namespace, model and prompt versions, seed, all metrics, and the generated report.
- `reports/<run_id>/` keeps a Markdown + JSON summary that is committed for the final runs, so results can be read without MLflow.

### 13.5 Prompt versioning

Prompts live as files in `configs/prompts/<name>/v<N>.md`, each with a front-matter `version`. The content hash is logged per call, and a prompt change counts as a new experiment variant.

---

## 14. Testing Strategy and CI

### 14.1 Test layers

| Layer | Scope | Examples | Runs |
|---|---|---|---|
| **Unit: nodes** | Each agent function on its own, with a `FakeLLM` (scripted structured outputs), `FakeRetriever` and in-memory repositories | Emotion maps classifier output correctly; Strategy only returns skill IDs from the catalogue and rejects invalid ones; Therapy Support sets `grounded=False` when citations don't match contexts; Task builds a valid exercise from a worksheet template; each node writes a `NodeTrace` | Every push |
| **Unit: components** | Chunkers, BM25/fusion, metrics (Recall@K, MRR checked against hand-computed examples), calibration, PII scrubber, encryption round-trip, safety decision table | The decision table in §3.4.2, tested row by row | Every push |
| **Integration: LangGraph workflow** | The compiled graph end to end with fakes for the LLM and the vector store | Paths: normal turn; crisis short-circuit (no retrieval/LLM calls made); support-only bypass; ungrounded → single retry → fallback; Task skipped; output guard → fallback; checkpoint saved and resumed | Every push |
| **Integration: fault injection** | Safety and dependency failures | Moderation timeout → degraded template; classifier missing → `/health` unhealthy and chat refused; LLM error → fixed message; check that the crisis template still wins when one check fails | Every push |
| **Integration: API + DB** | FastAPI with a real MongoDB (docker service in CI) | Chat streaming; exercises; progress; `DELETE /users/me` leaves nothing behind; logs contain no message text | Every push |
| **Safety regression** | Real lexicon + real crisis classifier on `safety_cases.jsonl` (moderation API mocked in CI; run live nightly) | Combined recall ≥ 0.95, 0 explicit misses, FPR ≤ 10% | Every push — **blocks merge** |
| **RAG evaluation** | Local BM25 + dense index built from a small, committed fixture corpus (~5 docs) + gold subset (~20 questions) | Recall@5 and MRR above the recorded baseline minus a tolerance (e.g. 0.03) | Every push — **blocks merge** |
| **Full eval** | Full gold set against Pinecone, RAGAS with the real LLM, model comparison | Writes reports; flags regressions | Nightly / manual (`@pytest.mark.llm`, needs API keys) |

### 14.2 CI pipeline (GitHub Actions)

```
push / PR
  ├─ lint + format (ruff) + type check (mypy, strict on core/, safety/, rag/)
  ├─ unit tests (node + component)
  ├─ integration tests (graph, fault injection, API + MongoDB service)
  ├─ safety regression gate   ← blocks merge
  ├─ RAG retrieval gate       ← blocks merge
  └─ config consistency checks (pinned model versions exist, threshold matches index ns,
                                every locale has crisis templates, helplines verified < 6 months)
nightly
  └─ full eval + live moderation safety run + RAGAS → reports/ + MLflow
```

The crisis classifier used in CI is a small pinned artefact, cached between runs so CI doesn't depend on retraining.

### 14.3 Testing conventions

- Agents receive their dependencies through injection, so no test needs network access unless it is marked `llm` or `integration_live`.
- The `FakeLLM` records every prompt it receives, so tests can check that no crisis-path turn ever reached the LLM.
- Coverage target: ≥ 85% on `safety/`, `agents/` and `rag/`; reported but not enforced elsewhere.

---

## 15. Key Decisions Summary

1. **Shared typed state rather than agent-to-agent chat:** reproducible, testable, auditable.
2. **Deterministic graph, LLM-decided content:** safety and predictability come before autonomy.
3. **Safety is a guardrail layer, not an agent:** rule-backed, fail-closed, regression-tested.
4. **Local PyTorch classifiers for emotion/crisis:** real ML work, low latency, privacy, no per-call cost.
5. **Hybrid retrieval + cross-encoder rerank + score floor:** better recall, and an honest "no grounding" path.
6. **Structure-aware chunking over a shared DocumentModel:** keeps skills/worksheets intact, separates OCR from RAG.
7. **Span-level gold labels:** one eval set works across every chunking experiment.
8. **Licence registry enforced at ingestion:** only legally usable content enters the index.
9. **Protocols + config-driven models:** model comparisons and swaps without code changes.
10. **Risk level kept separate from check status:** a failure is never counted as a crisis or as safe; fixed degraded template.
11. **Calibrated classifiers and retrieval scores:** thresholds mean the same thing across model versions.
12. **Privacy by default:** no identity data, opt-in history, field encryption with crypto-shredding, TTL retention, text-free logs.
13. **Per-node tracing + MLflow:** every turn and experiment can be attributed to exact model, prompt and index versions.
14. **CI gates on safety recall and retrieval quality,** not just unit tests.
