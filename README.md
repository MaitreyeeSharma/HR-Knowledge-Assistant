# HR Knowledge Assistant

## Problem

Employees need to trace policy answers to the right page. A fluent answer can still cite an irrelevant document.

See the [system architecture](#architecture) for the main pipeline.

## Citation ranking audit

Supply a reference page and ranked page IDs per query. Reciprocal rank rewards earlier hits. An empty result counts as a miss. IDs are case sensitive.

![Citation ranking audit running locally with fictional input](review/preview.png)

Download the repository and open [review/index.html](review/index.html) locally. Expand **Edit input records**, change the example JSON and select **Apply changes**. Filter the table to export just the visible rows. This standalone tool processes up to 500 records in memory and has no live connection to the main application.

Run `node review/analysis.test.cjs` from the repository root to check the calculations and input validation with Node.js 22.

## Project overview

**Ask questions about HR policy documents and get answers backed by citations to the exact document and page.**

[![CI](https://github.com/MaitreyeeSharma/HR-Knowledge-Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/MaitreyeeSharma/HR-Knowledge-Assistant/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-strict-2a6db2)](https://mypy-lang.org/)

![Application preview on fictional demonstration data](docs/dashboard.png)

## Overview

Employees often cannot find the right answer in long HR policy documents, and a chatbot that guesses is worse than no answer at all. This project is a FastAPI service that searches PDF, Markdown and text policies and returns the passages that answer a question, each with its document and page. When nothing relevant is found, it says so instead of guessing. It is built for teams that want a small, auditable question-answering service they can run locally, with optional semantic search and an optional local LLM.

All bundled policies are fictional. No real employee or employer data is included.

**Highlights**

- **Citation-backed answers.** Every response lists numbered sources with document, page, passage text and ranking score.
- **Abstention.** If no passage clears the relevance threshold, the service returns `insufficient_evidence` rather than an answer.
- **Metadata filters.** Restrict a question to specific documents and/or a page range.
- **Optional hybrid search and local LLM.** Add sentence-transformer embeddings (fused with TF-IDF) or Ollama-generated answers with citation checks.
- **Measured quality.** A labeled benchmark reports Recall@k, MRR and abstention through the API, a CLI and CI.
- **Production basics.** Typed settings, JSON logs with request IDs, a uniform error format, health checks and a non-root Docker image.

## Table of contents

- [Tech stack](#tech-stack)
- [Architecture](#architecture)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Testing and quality](#testing-and-quality)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [Changelog](#changelog)

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.11, 3.12 |
| API | FastAPI, Uvicorn, Pydantic v2, pydantic-settings |
| Retrieval | scikit-learn (TF-IDF), NumPy; optional sentence-transformers |
| Document parsing | pypdf (PDF), plain text for Markdown and `.txt` |
| Generation (optional) | Ollama via httpx |
| Frontend | Static HTML, CSS and JavaScript |
| Quality | pytest, pytest-cov, Ruff, mypy (strict), pre-commit |
| Delivery | Docker (multi-stage), Docker Compose, GitHub Actions |

## Architecture

```mermaid
flowchart LR
    D[Policy files<br/>PDF / MD / TXT] --> C[Page-aware chunking]
    C --> I[TF-IDF index<br/>+ optional embeddings]
    Q[POST /ask] --> F[Metadata filters]
    F --> R[Ranking<br/>RRF when hybrid]
    I --> R
    R --> T{Above relevance<br/>threshold?}
    T -->|no| A[insufficient_evidence]
    T -->|yes| P[Cited passages]
    P -. OLLAMA_MODEL set .-> G[Ollama answer<br/>+ citation check]
```

**How it works**

1. At startup, every file in the policy directory is split into overlapping word chunks that remember their document and page.
2. The chunks are indexed with TF-IDF and, if a semantic model is configured, with sentence embeddings.
3. A question is filtered by document and page, then ranked; hybrid mode merges both rankings with reciprocal rank fusion (RRF).
4. Passages below the relevance threshold are dropped. If none remain, the service abstains.
5. Otherwise it returns the cited passages, or, when Ollama is configured, a generated answer that must cite them as `[n]`.

| Module | Responsibility |
|---|---|
| `documents.py` | File ingestion, page tracking, overlapping word chunks |
| `retrieval.py` | TF-IDF ranking, optional rank fusion, filters, thresholds |
| `service.py` | Orchestration: retrieval, abstention, optional generation |
| `generator.py` | `Generator` protocol and Ollama client with citation validation |
| `evaluation.py` | Benchmark cases, metrics and the `hr-assistant-eval` CLI |
| `config.py` | `HR_ASSISTANT_*` settings (pydantic-settings) |
| `bootstrap.py` | Builds the index and components once at startup |
| `api/` | App factory, routers, schemas, error handling, request middleware |

## Getting started

### Prerequisites

- Python 3.11 or 3.12
- Docker (optional, for the container workflow)
- [Ollama](https://ollama.com) (optional, for generated answers)

### Installation

```bash
git clone https://github.com/MaitreyeeSharma/HR-Knowledge-Assistant.git
cd RagModel
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"          # use ".[dev,semantic]" for hybrid retrieval
```

### Run locally

```bash
uvicorn hr_assistant.api:app --reload    # or: make run
```

Open <http://127.0.0.1:8000> for the web interface or <http://127.0.0.1:8000/docs> for the interactive API reference.

### Run with Docker

```bash
docker compose up --build        # or: make docker-run
```

The image is multi-stage, runs as a non-root user and has a `HEALTHCHECK` on `/health`. To enable a local LLM:

```bash
docker compose --profile ollama up --build -d
docker compose exec ollama ollama pull llama3.2
HR_ASSISTANT_OLLAMA_MODEL=llama3.2 docker compose --profile ollama up -d
```

Without Docker, start Ollama yourself and set `HR_ASSISTANT_OLLAMA_MODEL` (and `HR_ASSISTANT_OLLAMA_URL` if it is not on `127.0.0.1:11434`).

## Usage

### Ask a question

```bash
curl -s http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days of annual leave accrue?", "limit": 3}'
```

Example response from the bundled corpus (passage text trimmed; latency varies by machine):

```json
{
  "answer": "[1] # Fictional leave policy ... Employees accrue 20 days of annual leave per calendar year. ...",
  "mode": "retrieved_passages",
  "sources": [
    {"citation": 1, "id": "leave.md:1:1", "document": "leave.md", "page": 1,
     "text": "# Fictional leave policy ... Employees accrue 20 days of annual leave per calendar year. ...",
     "score": 0.4828}
  ],
  "latency_ms": 1.26
}
```

`mode` is one of `retrieved_passages`, `generated` (Ollama enabled) or `insufficient_evidence` (no sources). To narrow the search, add `"documents": ["recruitment.md"]`, `"page_from": 1` or `"page_to": 2`.

### API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Browser interface |
| `GET` | `/health` | Status, version, index size and enabled features |
| `GET` | `/documents` | Indexed documents with page and passage counts |
| `POST` | `/ask` | Question with optional `document`/`documents`, `page_from`, `page_to`, `limit` (1-10, default 3) |
| `GET` | `/evaluation?k=3` | Run the labeled benchmark (bundled corpus only) |
| `GET` | `/docs`, `/openapi.json` | OpenAPI reference and schema |

<details>
<summary>Error format and codes</summary>

Every error uses the same envelope, and every response carries an `X-Request-ID` header (a well-formed inbound one is reused):

```json
{"error": {"code": "document_not_found", "message": "Document not found: missing.pdf", "details": null}, "request_id": "4f1c..."}
```

| Status | Code | When |
|---|---|---|
| 404 | `document_not_found` | A document filter names an unindexed document |
| 409 | `benchmark_unavailable` | `/evaluation` called with a custom corpus |
| 422 | `validation_error` | Request body or query fails validation |
| 422 | `invalid_question` | The question passes validation but the service rejects it |
| 503 | `generation_unavailable` | Ollama is unreachable or returns an unusable response |
| 503 | `service_not_ready` | The index has not been built yet |
| 500 | `internal_error` | Unexpected server error |

</details>

### Evaluate retrieval quality

The benchmark has seven labeled questions over the three fictional policies: six with a known source document and one deliberately off-topic question.

- **Recall@k**: how often the correct document appears in the top *k* results. Higher is better.
- **MRR (mean reciprocal rank)**: rewards putting the correct document near the top (1.0 if always first, 0.5 if always second).
- **Abstention rate**: how often the service correctly returns nothing for off-topic questions.

```bash
hr-assistant-eval                                         # text report
hr-assistant-eval --format markdown                       # also: --format json, --k 5
hr-assistant-eval --min-recall 0.8 --min-abstention 1.0   # non-zero exit on regression
```

CI runs the benchmark on every push and pull request and publishes the metrics table in the workflow's job summary.

## Configuration

All settings are environment variables with the `HR_ASSISTANT_` prefix.

| Variable | Default | Description |
|---|---|---|
| `HR_ASSISTANT_POLICY_DIR` | bundled samples | Directory of `.pdf`, `.md`, `.txt` files to index |
| `HR_ASSISTANT_SEMANTIC_MODEL` | unset | sentence-transformers model; enables hybrid retrieval (needs the `semantic` extra) |
| `HR_ASSISTANT_OLLAMA_MODEL` | unset | Ollama model; enables generated answers |
| `HR_ASSISTANT_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama base URL |
| `HR_ASSISTANT_OLLAMA_TIMEOUT` | `60` | Per-request timeout in seconds (Compose sets `120`) |
| `HR_ASSISTANT_OLLAMA_MAX_RETRIES` | `2` | Retries on connection errors, timeouts and 5xx (0-5) |
| `HR_ASSISTANT_CHUNK_SIZE` | `120` | Words per chunk |
| `HR_ASSISTANT_CHUNK_OVERLAP` | `25` | Words shared between consecutive chunks (must be smaller than chunk size) |
| `HR_ASSISTANT_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL` |

The unprefixed `POLICY_DIR`, `SEMANTIC_MODEL` and `OLLAMA_MODEL` from earlier versions are still read as fallbacks. To bake the semantic extra into the image, build with `--build-arg INSTALL_EXTRAS="[semantic]"`.

## Project structure

```text
RagModel/
├── src/hr_assistant/
│   ├── api/                    # App factory, routes, schemas, errors, middleware
│   ├── data/sample_policies/   # Fictional leave, learning and recruitment policies
│   ├── web/                    # Browser interface (HTML, CSS, JS)
│   ├── logging_config.py       # Structured JSON logging
│   └── *.py                    # Core modules (see the Architecture module table)
├── tests/                      # pytest suite with fakes for encoder and generator
├── scripts/capture_preview.py  # Regenerates docs/dashboard.png
├── docs/dashboard.png          # Screenshot used in this README
├── .github/workflows/ci.yml    # Lint, type check, tests, benchmark, Docker
├── Dockerfile                  # Multi-stage, non-root image
├── docker-compose.yml          # App plus optional Ollama profile
├── Makefile                    # Developer shortcuts
└── pyproject.toml              # Package metadata, Ruff, mypy, pytest config
```

## Testing and quality

| Make target | Raw command | Purpose |
|---|---|---|
| `make install` | `pip install -e ".[dev]"` and `pre-commit install` | Set up the dev environment |
| `make lint` | `ruff check .` and `ruff format --check .` | Lint and formatting |
| `make typecheck` | `mypy` (strict mode via `pyproject.toml`) | Static types |
| `make test` | `pytest --cov --cov-report=term-missing` | Tests with an 85% coverage gate |
| `make eval` | `hr-assistant-eval` | Retrieval benchmark |
| `make check` | all of the above | Everything CI runs except Docker |

**What is covered** (145 tests, about 99% coverage)

- Ingestion, chunking and page tracking, including a small PDF generated in-test.
- Lexical and hybrid ranking, filters and thresholds, using a deterministic fake encoder.
- The Ollama client via `httpx.MockTransport`: retries, malformed responses and citation validation.
- API endpoints, the error envelope, request IDs, settings and logging.
- Benchmark thresholds: the suite fails if Recall@3 drops below 0.8 or abstention below 100%.

**What CI runs** on every push to `main` and every pull request

- Lint (Ruff) and type check (mypy, strict).
- Tests with coverage on Python 3.11 and 3.12.
- Retrieval benchmark, published to the job summary.
- Docker build plus a smoke test that calls `/health` and `/ask`.

## Design decisions

- **Lexical baseline first.** TF-IDF is deterministic, fast and explainable. Semantic retrieval is opt-in and merged with reciprocal rank fusion (k = 60), which needs no score calibration between rankers.
- **Abstain over guess.** Thresholds (TF-IDF cosine 0.08, embedding cosine 0.45) gate evidence. With no evidence, the generator is never called.
- **Constrained generation.** Excerpts are framed as data, not instructions. Answers must cite `[n]`; answers with missing or out-of-range citations are replaced by a fallback message.
- **Build once, no on-disk cache.** The index is built at startup and shared through dependency injection. Fitting TF-IDF is cheap at this scale, so there is no pickle loading of untrusted files.
- **Testable seams.** `create_app(settings, encoder=..., generator=...)` and the `Generator`/`Encoder` protocols let tests use fakes without monkeypatching.

## Limitations

- Scanned PDFs need OCR first; pages without a text layer are skipped.
- Citation validation is syntactic: it proves a cited passage exists, not that it supports the claim.
- The index lives in memory and is rebuilt on restart; large corpora would need a vector store.
- Seven benchmark questions make a regression guard, not a real-world accuracy estimate.
- Scores are ranking scores, not calibrated confidence.
- No authentication or multi-tenancy. This is a portfolio project, not HR or legal advice.

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for release history.
