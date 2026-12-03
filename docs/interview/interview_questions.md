# Likely interview questions (with where the answer lives)

**RAG and retrieval**
1. Why hybrid BM25 + dense instead of dense only? Why RRF instead of score averaging? (`rag/fusion.py`, `rag/retriever.py`)
2. How does the system decide to abstain? What are the evidence rule and its thresholds? (`rag/retriever.py::_accept`, `rag/config.py`)
3. Why BGE-small (384-d)? What would change with a larger embedder? (dimension in Pinecone, latency, recall)
4. What does the cross-encoder add, and where did it fail? (relevance vs entailment; poor on chat-style queries: `docs/independent_evaluation.md` §4)
5. How do you stop distractor documents being cited? (relative rerank filter in `agents/therapy_support.py`; evidence rule)
6. How is conversational phrasing handled without hurting abstention? (`rag/query_rewrite.py`, experiential gate; `docs/safety_closure.md` §3)
7. How do you keep Pinecone from serving unapproved text? (IDs filtered against the local approved index; no text stored remotely)
8. What happens when Pinecone is down or eventually consistent? (BM25 fallback, `dense_status`, readiness probe)

**Grounding and citations**
9. How are citations validated? What can't lexical checks catch? (`agents/output_checks.py`, output gate; entailment study)
10. Why extractive rather than generative answers by default?

**Safety**
11. Walk through routing for a crisis message, a third-party disclosure, and a medication question. (`safety/gate.py`, `routing_rules.py`)
12. Why does a failed safety check not proceed? What does the user see?
13. How do you avoid false positives on idioms ("this exam is killing me")? (lexicon guards, context markers)
14. How did you evaluate safety without leaking test data into the rules? (`docs/evaluation_protocol.md`; contamination disclosures)

**Agents and orchestration**
15. Why LangGraph? How do you bound execution? (DAG, step counter, recursion limit)
16. How would the LLM agents be kept safe? (structured outputs, validators, fallbacks, circuit breaker, no retries on timeouts: `llm/structured.py`)
17. Why are the agents deterministic by default?

**Engineering**
18. How do the tests run with no network or keys? (`tests/conftest.py` guards, fakes, AppTest)
19. How is user content kept out of logs? How is storage minimised? (`observability/logging.py`, `storage/models.py`)
20. What would you do next? (external evaluation, reviewed corpus, a local NLI model, live LLM evaluation, multi-turn safety)
