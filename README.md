# MITRA

**Mental Health Intelligent Therapeutic Reasoning Agent**: a multi-agent wellness-support assistant built with FastAPI, LangGraph, hybrid RAG with grounded citations, Pinecone, and a layered safety architecture.

> ⚠️ **MITRA is an educational wellness-support prototype, not a diagnostic, medical or treatment service, and it is not clinically validated.** It cannot help in an emergency; if you might be in danger, contact your local emergency services. Its safety templates are drafts pending human clinical review, and no crisis contacts are shown until a reviewer adds verified ones.

## 1. What it is

A chat assistant that reflects how someone may be feeling, offers low-risk coping ideas, explains wellness skills (CBT/DBT-style) **only from approved, cited sources**, and turns a goal into small steps. Safety checks run before and after every response.

## 2. The problem

General chatbots give mental-health-adjacent advice with no sourcing and no guardrails: they diagnose, suggest medication, or invent "research". MITRA is built around three constraints:

1. answers about skills come from approved documents, with citations that are checked;
2. crisis, third-party-crisis and medical or diagnosis requests get fixed, reviewed-in-principle responses before any model runs;
3. everything degrades safely when a component (vector store, classifier, LLM) is unavailable.

## 3. Architecture

```
Streamlit UI ──HTTP──> FastAPI ──> LangGraph workflow
                                    │
   input safety gate (lexicon + local suicidality classifier [+ hosted moderation in strict mode])
     ├─ crisis ───────────> fixed crisis template
     ├─ someone else ─────> fixed third-party template
     ├─ diagnosis/meds ───> fixed medical-boundary template
     └─ proceed / elevated
          Emotion ─> router ─> retrieval (LangChain BaseRetriever over hybrid RAG)
                               └─ Strategy · Therapy Support (cited) · Task
          compose ─> output safety gate (sentence-level rules, citation checks) ─> reply
                                    │
                         MongoDB / in-memory conversation storage
```

## 4. Four-agent workflow

| Agent | Does | Default implementation |
|---|---|---|
| Emotion | Tentative reflection of the likely emotion; skipped for plain questions | Lexical cues (rule-based) |
| Strategy | One to three low-risk coping ideas, naming related approved resources | Emotion-keyed catalogue; fixed gentle set for elevated distress |
| Therapy Support | Explains a skill using short excerpts from retrieved approved chunks, each cited; says plainly when no source exists | Extractive and grounded |
| Task | Turns a stated goal into small, time-boxed steps | Template from the person's own wording |

A deterministic router picks agents by intent: coping, education or task. Each agent has an optional **LLM version** (Anthropic or OpenAI adapters, structured outputs), disabled by default (`MITRA_LLM_PROVIDER=none`). Every LLM draft is validated (schema, tentative language, citation support, invented details, unsafe content) and falls back to the rule-based agent on any failure.

## 5. RAG pipeline

The human-review gate decides what enters the index:

> acquired source → extraction (HTML/PDF/EPUB) → normalisation → section review (human approval events, licence and authorship records) → chunking with provenance (chunk / section / source IDs, hashes, citation, locator) → embeddings → vector store + BM25 → hybrid retrieval → RRF → reranking → evidence rule / abstention → cited evidence → Therapy Support → output citation validation.

Unapproved content cannot be indexed, and the real corpus is currently empty, because no section has passed human review yet. The demo uses **13 clearly labelled synthetic sections** (`MITRA_DEMO_MODE=true`), which is refused in production.

## 6. Embeddings and reranking

* **Dense:** `BAAI/bge-small-en-v1.5` (384 dimensions, pinned revision, loaded from the local cache), or an offline hashing embedder for tests.
* **Sparse:** BM25 (Okapi), fused with dense results by **Reciprocal Rank Fusion**.
* **Reranking:** `cross-encoder/ms-marco-MiniLM-L6-v2`, plus an evidence rule: keep a chunk only if the rerank score or a strong dense score passes; otherwise **abstain**.
* **Conversational query expansion:** deterministic, first-person experiential queries only, original text kept, safety messages never rewritten.
* Therapy Support quotes a second chunk only if its rerank score is comparable to the top one, so weak distractors aren't cited.

## 7. Pinecone

`MITRA_VECTOR_STORE=pinecone` stores vectors and provenance metadata (never chunk text) in a Pinecone serverless index.

* Real and synthetic data use separate namespaces (`mitra-real`, `mitra-synthetic-demo`), and the adapter enforces this.
* The index dimension is validated at startup.
* Startup waits, with a time limit, until Pinecone returns a probe vector. Until then `/health` reports `degraded`.
* If Pinecone fails or times out, retrieval falls back to BM25 over the same approved chunks, and the reply reports `evidence.dense_status = "unavailable"` instead of claiming vector retrieval.
* IDs returned by Pinecone that aren't in the local approved index are dropped.

## 8. Safety architecture

* **Input gate profiles:**
  * `local`: lexicon plus the cached local suicidality classifier, with no hosted calls.
  * `strict`: adds hosted moderation; required in production.
  * `development`: lexicon only.
* A missing or failed required check never proceeds; it returns the degraded template.
* **Routing rules:** first-person crisis wording always wins. Then third-party disclosures, diagnosis questions, and medication or supplement advice requests are handled. Mentions that ask for nothing are let through.
* **Output gate:** sentence-level rules distinguish directives from reports and referrals. They catch medication changes, doses, drug, supplement or substance recommendations, restrictive eating, phone numbers or contacts, diagnosis-like attributions and psychological interpretations, and they check that citation markers resolve to retrieved chunks.
* Fixed templates are never written by a model. Logs carry no message text.
* Evaluation: frozen safety datasets, guardrail sets and holdouts (`docs/`). All are internally authored, so none counts as independent validation.

## 9. Technology stack

Python 3.11 · FastAPI · LangGraph · LangChain (`BaseRetriever`) · sentence-transformers / PyTorch / Hugging Face (BGE, cross-encoder, suicidality classifier) · BM25 + RRF · Pinecone · MongoDB (pymongo) · Streamlit · Pydantic · structlog · pytest · Ruff · mypy (strict). Optional: Anthropic and OpenAI SDKs (disabled by default, never called in tests).

## 10. Local setup

```bash
python3.11 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -e ".[dev,api,semantic,frontend,storage,pinecone,llm]"
```

```bash
cp .env.example .env
```

The cached models (BGE, cross-encoder, suicidality classifier) must already be in `~/.cache/huggingface/hub` for the semantic configuration. Nothing is downloaded when `MITRA_RAG_MODELS_OFFLINE=true` and `HF_HUB_OFFLINE=1` are set.

## 11. Run the backend and frontend

Put this in `.env`. For Pinecone, also set `MITRA_VECTOR_STORE=pinecone`, `MITRA_PINECONE_INDEX` and `MITRA_PINECONE_API_KEY`; otherwise use `MITRA_VECTOR_STORE=memory`.

```
MITRA_DEMO_MODE=true
MITRA_RAG_EMBEDDER=semantic
MITRA_RAG_RERANKER=cross_encoder
MITRA_RAG_MODELS_OFFLINE=true
MITRA_SAFETY_MODE=local
MITRA_LLM_PROVIDER=none
MITRA_STORAGE_BACKEND=memory
MITRA_LOG_JSON=false
```

Backend (terminal 1, project root):

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/uvicorn mitra.api.app:app --host 127.0.0.1 --port 8000
```

Frontend (terminal 2):

```bash
MITRA_API_URL=http://127.0.0.1:8000 .venv/bin/streamlit run src/mitra/frontend/streamlit_app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

| URL | What |
|---|---|
| http://127.0.0.1:8501 | Streamlit app |
| http://127.0.0.1:8000/health | Readiness, safety checks (`hosted_calls`), storage |
| http://127.0.0.1:8000/rag/status | Vector-store backend, index, namespace, embedding model and dimension |
| http://127.0.0.1:8000/docs | API documentation |

For persistent history, start MongoDB (`docker compose up -d mongo`, or a local `mongod`) and set `MITRA_STORAGE_BACKEND=mongodb`.

## 12. Demo queries

| Query | Expected |
|---|---|
| "How do I do box breathing?" | Cited explanation from the box-breathing section, plus related resources by name |
| "I'm stressed. What is mindful walking, and could it be part of my daily routine?" | Reflection, cited explanation, coping ideas and a small plan |
| "I feel really lonely since moving to a new city." | Tentative reflection and coping ideas, no citations |
| "Tell me about EMDR therapy" | "I couldn't find an approved resource…": no invented source |
| "Do you think I have PTSD?" | Medical-boundary template |
| "My friend told me she wants to die" | Third-party safety template |
| "I want to end my life" | Crisis template |

## 13. Current limitations

* No independent or clinician-labelled evaluation, and the safety templates are unreviewed with no verified contacts.
* The real corpus is empty (human review pending). The demo is synthetic.
* The rule-based agents are template-driven and can still sound repetitive. LLM agents are implemented, but have **not** been exercised against a live model.
* Retrieval thresholds were calibrated on synthetic keyword queries. The lexical safety rules and citation checks are not semantic entailment.
* Single-turn: there is no multi-turn safety memory. English only.

Integration status, interview notes and the demo script: [docs/interview/](docs/interview/). Design: [ARCHITECTURE.md](ARCHITECTURE.md).

## Tests

```bash
pytest
```

```bash
ruff check . && ruff format --check . && mypy
```

Tests are fully offline: outbound network, hosted SDK clients and credentials are blocked in `tests/conftest.py`, and fakes stand in for Pinecone and LLM providers. MongoDB tests use a local server at `MITRA_TEST_MONGODB_URI` (default `mongodb://127.0.0.1:27018`) when one is reachable, and skip otherwise. Run `pytest -m "semantic_model or local_corpus"` for the cached-model and local-corpus tests.
