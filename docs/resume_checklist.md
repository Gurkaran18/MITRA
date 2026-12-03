# Resume technology checklist (traced through execution paths, 2026-11-29)

Classification: **I** = implemented and integrated (on a runtime path, tested) · **N** =
implemented but not integrated · **P** = partially implemented · **X** = not implemented.
"Live" = connected to a real service in this environment.

| # | Technology | Before sprint | After sprint | Where it runs / evidence | Live status |
|---|---|---|---|---|---|
| 1 | Python | I | I | Whole codebase (3.11, strict mypy) | — |
| 2 | LangChain | P (langchain-core only via LangGraph; no direct use) | **I** | `rag/langchain_retriever.py`: the graph's retrieve node calls `MitraEvidenceRetriever` (a `BaseRetriever`) through `invoke`; Documents carry full provenance; lossless round-trip tested | local |
| 3 | LangGraph | I | I | `graph/workflow.py` behind `/mitra/respond` | local |
| 4 | Four agents | I | I | Emotion, Strategy, Therapy Support and Task nodes; deterministic by default, with optional LLM versions | local |
| 5 | RAG + document ingestion | I (real corpus empty) | I | Extraction → normalisation → chunking → review gate → index → hybrid retrieval → cited evidence → Therapy agent → output gate. The demo uses the synthetic corpus only | local |
| 6 | BGE embeddings | I (optional, `MITRA_RAG_EMBEDDER=semantic`) | I | `rag/semantic.py`, from the local model cache | local (cached model) |
| 7 | BM25 + hybrid retrieval | I | I | `rag/sparse.py`, `fusion.py` (RRF), `retriever.py`, cross-encoder reranking | local |
| 8 | Pinecone | X (interface only) | **I (fake-tested), not live** | `rag/pinecone_store.py` behind `VectorStore`, selected by `MITRA_VECTOR_STORE=pinecone`. Covers upsert with provenance metadata, query with ID and metadata filters, namespaces (real and synthetic kept separate), delete, timeouts, dimension check and BM25 fallback. Tests use a fake index | **not connected: no API key in this environment** (`scripts/pinecone_smoke_test.py` is ready) |
| 9 | FastAPI | I | I | `/health`, `/rag/*`, `/mitra/respond`, plus new `/sessions` CRUD | local, run live on uvicorn |
| 10 | Streamlit | X (`ui/` was empty) | **I** | `frontend/streamlit_app.py` with `frontend/client.py`: chat, new conversation, history, citations, safety banners, spinner, error handling, disclaimer. Tested with Streamlit `AppTest` and driven live in a browser | local, run live |
| 11 | MongoDB | X (setting only) | **I, live locally** | `storage/repository.py` (`MongoConversationRepository`): sessions and messages, indexes, timeouts, errors. Persistence via `/mitra/respond` with `session_id` | **live against a local mongod 8.0** (tests and the browser demo). Docker daemon not running, so compose not exercised |
| 12 | PyTorch + Hugging Face | I | I | BGE, the cross-encoder and the suicidality classifier via transformers / sentence-transformers / torch | local (cached) |
| 13 | OpenAI API | X (setting only) | **I (fake-tested), not live** | `llm/openai_provider.py` (Structured Outputs, strict schema, refusal and truncation handling), selected by `MITRA_LLM_PROVIDER=openai` and `MITRA_OPENAI_MODEL` | **never called** (no key; zero-spend rule) |
| 14 | Evaluation + testing | I | I | ~1,630 tests including end-to-end tests; safety, guardrail, retrieval and holdout evaluations | local |

Not claimed: RAGAS (listed in the old README stack, but not used). The README stack line was
corrected.
