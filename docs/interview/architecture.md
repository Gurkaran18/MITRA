# MITRA architecture in two minutes

**One sentence.** A FastAPI + LangGraph wellness assistant in which a deterministic safety gate decides
*whether* any agent may run, hybrid RAG with checked citations decides *what* may be stated as
fact, and every component fails safe.

**Request path** (`POST /mitra/respond`):

1. **Input safety gate** (`safety/gate.py`).
   * *Checks:* a lexicon, plus a local `sentinet/suicidality` classifier (PyTorch, cached). Hosted
     moderation is added only in `strict` mode.
   * *Routing rules* (`safety/routing_rules.py`): first-person crisis → crisis template; someone else
     at risk → third-party template; diagnosis, medication or supplement advice requests → medical
     boundary.
   * A missing required check gives the degraded template, never "proceed".
2. **LangGraph workflow** (`graph/workflow.py`). A DAG with bounded steps: Emotion → router (intent:
   coping, education or task) → retrieval if needed → Strategy / Therapy Support / Task → compose →
   output gate.
3. **Retrieval** (`rag/`). A LangChain `BaseRetriever` wraps `HybridRetriever`:
   * BM25 and BGE-small (384-d) dense search are fused with RRF, then reranked with an MS-MARCO
     cross-encoder;
   * an evidence rule either keeps chunks or abstains;
   * vectors live in memory or in **Pinecone** (namespaces per corpus); text and BM25 stay local.
4. **Output gate** (`safety/output_rules.py`, `safety/gate.py`).
   * Sentence-level checks separate directives from reports and referrals, so medication advice,
     doses, substances, diet restriction, contact numbers and diagnosis wording are blocked.
   * Every `[n]` marker must map to a retrieved chunk.
   * A violation gives a fixed fallback.
5. **Storage** (`storage/`): sessions and messages in MongoDB or in memory, with coarse metadata
   (route, agents, citations) and no classifier internals or keys.
6. **Frontend** (`frontend/`): a Streamlit client that only renders what the API returns.

**Fail-safe matrix:**

| Failure | Behaviour |
|---|---|
| Pinecone down or slow | BM25 over the same approved chunks; `evidence.dense_status="unavailable"`; `/health` degraded until a probe succeeds |
| Classifier not cached | `UnavailableCheck`, then the degraded template (the lexicon still escalates crises) |
| LLM error, refusal, timeout or invalid output | Deterministic agent (`agent_sources` shows `fallback`) |
| No relevant source | Therapy Support says so; no citation is invented |
| Storage down | Chat works; history endpoints return 503 |
