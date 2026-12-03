# Key technical design decisions

1. **Safety gate before agents, not inside them.** Crisis, third-party and medical routes return fixed
   templates and skip agents, retrieval and LLMs entirely, so nothing generative can leak into those
   paths.
2. **Fail closed.** A missing required safety check gives the degraded template; it never means
   "proceed". The lexicon still escalates crises when the classifier is down.
3. **Hybrid retrieval with abstention.** BM25 catches exact terms, dense search catches paraphrase,
   and RRF avoids comparing their incompatible scores. A cross-encoder reranks, and an explicit
   evidence rule abstains rather than citing weak matches.
4. **Extractive grounding by default.** Therapy Support quotes approved chunks and cites them. A
   second chunk is quoted only if its rerank score is comparable to the top one, so weak distractors
   aren't cited.
5. **Citations validated twice.** First in the agent (cited chunk ∈ retrieved evidence, lexical
   support), then in the output gate (every `[n]` marker maps to a retrieved chunk).
6. **Human review gates the index.** Only sections with recorded approvals, licence and authorship
   are chunked and indexed. The demo uses a labelled synthetic corpus and namespace; production
   refuses demo mode.
7. **Pinecone for vectors only.** Text, BM25 and the review gate stay local, and remote IDs not in
   the approved index are dropped. Namespaces separate real and synthetic data, and the dimension is
   validated at startup. If Pinecone fails, retrieval falls back to BM25 transparently
   (`dense_status`), and readiness is probed at startup.
8. **LLMs optional and untrusted.** One `LLMClient` protocol with Anthropic and OpenAI adapters,
   structured outputs, local Pydantic validation, bounded retries (transient errors only), and a
   circuit breaker on configuration errors. Every draft is screened and falls back to the rule-based
   agent.
9. **LangChain where it fits.** A `BaseRetriever` adapter gives standard composition and tracing,
   with no loss of provenance. LangGraph handles orchestration, with an explicit DAG and a step
   bound.
10. **Offline-first testing.** The network is blocked, hosted SDK clients are blocked, Hugging Face
    runs offline, and fakes stand in for Pinecone and LLMs. A frozen baseline manifest protects
    evaluation data and templates.
