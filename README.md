# MITRA

**Mental Health Intelligent Therapeutic Reasoning Agent**: a multi-agent wellness support application using RAG, LangGraph and CBT/DBT knowledge resources.

> ⚠️ **MITRA is a wellness support tool, not a clinical diagnostic or treatment system.** It does not replace a licensed professional. If you are in crisis, contact a local helpline (e.g. Tele-MANAS 14416 in India, 988 in the US, or find one at [findahelpline.com](https://findahelpline.com)).

## Overview

MITRA understands the user's emotional state, picks a suitable CBT/DBT coping skill, retrieves grounded information from openly licensed resources, replies empathetically with citations, and suggests practical exercises whose completion is tracked over time. A deterministic safety layer runs before and after the agents and returns fixed, human-reviewed responses for crisis inputs.

Four agents run as nodes in a LangGraph workflow and share one typed state:

| Agent | Role |
|---|---|
| Emotion | Detects emotions, intensity and concerns |
| Strategy | Chooses a CBT/DBT skill from a closed catalogue and writes the retrieval query |
| Therapy Support | Writes an empathetic reply grounded in retrieved sources |
| Task | Turns the skill into a concrete exercise and tracks progress |

The full design, including safety, RAG, evaluation, privacy, observability and testing, is in [ARCHITECTURE.md](ARCHITECTURE.md).

## Technology stack

Python 3.11+ · FastAPI · LangGraph · OpenAI API · Sentence Transformers · Pinecone · MongoDB · PyTorch / Hugging Face · Streamlit · Pytest · RAGAS · structlog · Pydantic

Only the dependencies needed by the current phase are installed. Heavy ML and RAG libraries are added in the phase that uses them.

## Setup

Requires Python 3.11 or newer.

```bash
git clone <repo-url> MITRA && cd MITRA
```

```bash
python3.11 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -e ".[dev]"
```

```bash
cp .env.example .env
```

## Environment configuration

All settings are read from environment variables with the `MITRA_` prefix, or from a local `.env` file (git-ignored, never commit it). See [.env.example](.env.example).

| Variable | Default | Required in production |
|---|---|---|
| `MITRA_ENVIRONMENT` | `development` | — (`development` / `test` / `production`) |
| `MITRA_LOG_LEVEL` | `INFO` | — |
| `MITRA_LOG_JSON` | `true` | — |
| `MITRA_OPENAI_API_KEY` | — | ✓ |
| `MITRA_PINECONE_API_KEY` | — | ✓ |
| `MITRA_MONGODB_URI` | `mongodb://localhost:27017` | — |
| `MITRA_MONGODB_DB` | `mitra` | — |
| `MITRA_MASTER_ENCRYPTION_KEY` | — | ✓ (≥ 32 characters) |

In `development` and `test` no keys are needed. In `production`, startup fails with a clear error listing any missing variables. Secrets are stored as `SecretStr` and never appear in `repr` or logs.

A local MongoDB (needed from Phase 7) can be started with:

```bash
docker compose up -d mongo
```

## Running tests and checks

```bash
pytest
```

```bash
ruff check . && ruff format --check .
```

```bash
mypy
```

Tests never call external APIs. Tests that need a real LLM or live services are marked `llm` / `integration_live` and are excluded in CI. The same checks run in GitHub Actions on every push and pull request ([.github/workflows/ci.yml](.github/workflows/ci.yml)).

## Project layout

```
src/mitra/
  core/            settings, shared Pydantic schemas (core/models), protocols
  observability/   structured JSON logging with redaction
  ingestion/ rag/ agents/ safety/ graph/ llm/ ml/
  privacy/ persistence/ services/ api/ eval/      (filled in later phases)
tests/unit/        settings, schemas, logging-redaction tests
configs/ data/ eval/ experiments/ reports/ models/ docs/ scripts/ ui/
```

## Development status

| Phase | Status |
|---|---|
| 0. Foundations: skeleton, config, schemas, logging, CI | ✅ Done |
| 1.1 Knowledge sources + licence registry | ✅ Done |
| 1.2 Gated acquisition + document-level licence review | ✅ Done (6 documents downloaded; manual reviews pending) |
| 1.3+ Extraction to DocumentModel, OCR | ⏳ Next |
| 2–4. RAG baseline, gold set + retrieval eval, RAG improvements | Planned |
| 5. Safety layer | Planned |
| 6. Agents + LangGraph | Planned |
| 7. API + persistence + exercises/progress | Planned |
| 8. Answer eval + model comparison | Planned |
| 9. Streamlit UI | Planned |
| 10. User study (≥ 5 users) | Planned |
| 11. Hardening + docs | Planned |

No AI functionality is implemented yet. Phase 0 provides only the foundation the later phases build on.
