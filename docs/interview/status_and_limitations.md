# Integration status (honest)

| Component | Implemented | Tested locally (automated) | Live tested | Notes |
|---|---|---|---|---|
| FastAPI + LangGraph + 4 agents (rule-based) | ✅ | ✅ | ✅ local uvicorn + browser | |
| Safety gate (`local` profile) | ✅ | ✅ (frozen datasets + regression) | ✅ local | Templates pending clinical review |
| BGE + BM25 + RRF + cross-encoder | ✅ | ✅ cached models | ✅ local | Thresholds calibrated on synthetic data |
| LangChain `BaseRetriever` | ✅ | ✅ | ✅ (in the request path) | |
| Pinecone adapter | ✅ | ✅ fake index | ✅ smoke test against `mitra-demo` (synthetic namespace) | Full app run on Pinecone done by the user, not in automated tests |
| MongoDB storage | ✅ | ✅ real local mongod (when running) | ✅ local mongod + browser (earlier sprint) | Docker compose not exercised |
| Streamlit UI | ✅ | ✅ Streamlit AppTest | ✅ browser | |
| OpenAI / Anthropic LLM agents | ✅ | ✅ fake clients only | ❌ | Postponed: no paid calls |
| Strict safety mode (hosted moderation) | ✅ | ✅ fakes | ❌ | Needs a key |
| Real approved corpus | Pipeline ✅ | ✅ (abstains when empty) | — | Empty until human review |

## Limitations
* No independent or clinician-labelled evaluation; all evaluation sets are internally authored.
* The rule-based answers are template-driven, so phrasing is limited. Quality improves with the LLM
  path, which hasn't been evaluated live.
* Lexical safety rules and citation checks are not semantic entailment (no local NLI model; see
  `docs/external_review/entailment_feasibility.md`).
* Single-turn only, English only, and no verified crisis contacts.
