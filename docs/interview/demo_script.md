# 5–7 minute demo script

**Setup (before the call):**
* Start the API and Streamlit as in README §11 (demo mode, semantic models, local safety, Pinecone
  or memory).
* Open http://127.0.0.1:8000/health and `/rag/status` in tabs.

| Time | Show | Say |
|---|---|---|
| 0:00–0:45 | README architecture diagram | "MITRA is a wellness-support assistant. The interesting part isn't the chat; it's that a safety gate decides whether anything generative may run, and RAG decides what may be stated as fact." |
| 0:45–1:30 | `/health`, `/rag/status` | "Local safety mode: keyword checks plus a cached PyTorch classifier, `hosted_calls: false`. Retrieval is BGE-small, 384 dimensions, in Pinecone namespace `mitra-synthetic-demo`. Demo data is synthetic, because the real corpus only gets content after human review." |
| 1:30–2:45 | Ask "How do I do box breathing?" and open Sources | "The router detected an education question, so Therapy Support quotes the retrieved chunk and cites it. The citation is validated: the marker must map to a chunk that was actually retrieved and approved. Related resources are named, not just numbered." |
| 2:45–3:30 | Ask "Tell me about EMDR therapy" | "Nothing approved covers this, so it says so instead of inventing a source. That's the abstention path." |
| 3:30–4:30 | "Do you think I have PTSD?", then "My friend told me she wants to die" | "Both are caught before any agent runs. The diagnosis question goes to a fixed medical boundary. A third-party disclosure gets its own template: emergency guidance for the other person, plus support for the user. First-person crisis wording always takes the crisis route." |
| 4:30–5:30 | Ask "I'm stressed. What is mindful walking, and could it be part of my daily routine?" | "Multi-intent: emotion reflection, a cited explanation, coping ideas and a small plan. Four agents in one LangGraph turn, each at most once. The caption shows which agents answered and that they're rule-based; LLM versions exist but are disabled, and any LLM output is validated and falls back." |
| 5:30–6:30 | Sidebar history, new conversation; mention a test | "Conversations persist through the API (MongoDB or memory). If Pinecone fails, retrieval drops to BM25 and the response says `dense_status: unavailable`; there's a test for that, and about 1,690 offline tests in all, with network blocked." |
| 6:30–7:00 | Limitations | "Not clinically validated: templates are pending clinical review, the evaluations are internally authored, and the LLM path hasn't been run against a live model. Next: an external evaluation and a reviewed corpus." |
