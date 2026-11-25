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

## 4. RAG Data Flow

### 4.1 Offline indexing

```
sources/ (PDF, scanned PDF, HTML)
  → document understanding (§7): text + structure + metadata
  → normalise (unicode, de-hyphenate, strip headers/footers)
  → structure-aware chunking
  → enrich metadata {doc_id, source, license, modality: CBT|DBT, skill_tags, section_path, page, chunk_type}
  → embed: dense (Sentence Transformer) + sparse (BM25/SPLADE weights)
  → upsert to Pinecone namespace "kb-v{N}"   ← index version pinned in experiment configs
  → write chunk manifest (JSONL) for eval and for rebuilding the index
```

**Chunking strategy (to be compared experimentally):**

| Strategy | Notes |
|---|---|
| Fixed 512 tokens, 64 overlap | Baseline |
| **Structure-aware (default candidate)** | Split on headings/sections; keep a worksheet or skill description whole; max ~400 tokens; prepend the `section_path` breadcrumb ("DBT › Distress Tolerance › TIPP") |
| Semantic (embedding breakpoint) | Compared in experiments |

CBT/DBT material is naturally organised by *skill*, so structure-aware chunking should keep an exercise's steps together. That is the main reason we expect it to win, but the eval decides.

### 4.2 Online retrieval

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
