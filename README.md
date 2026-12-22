# HR Knowledge Assistant

[![CI](https://github.com/MaitreyeeSharma/RagModel/actions/workflows/ci.yml/badge.svg)](https://github.com/MaitreyeeSharma/RagModel/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-strict-2a6db2)](https://mypy-lang.org/)

A FastAPI service that answers HR policy questions with **cited evidence** from PDF,
Markdown and text documents. Every answer links back to a document and page, weak
queries **abstain** instead of guessing, and retrieval quality is measured by a labeled
benchmark that runs in CI. Semantic search and a locally hosted LLM (Ollama) are optional
add-ons layered on a deterministic TF-IDF baseline.

All bundled policies are fictional. No real employee or employer data is included.

![Application preview on fictional demonstration data](docs/dashboard.png)

## Features

- **Citation-backed answers.** Each response carries numbered sources with document,
  page, passage text and ranking score.
- **Abstention.** If no passage clears the relevance threshold, the service says so
  rather than answering.
- **Metadata filters.** Restrict a query to one or more documents and/or a page range.
- **Hybrid retrieval (optional).** Reciprocal rank fusion of TF-IDF and
  sentence-transformer rankings.
- **Local generation (optional).** Ollama-backed answers with prompt-injection-aware
  instructions, retries, timeouts and citation validation.
- **Measured quality.** Recall@k, MRR and abstention on a labeled benchmark, exposed via
  API, CLI and the CI job summary.
- **Operable.** Typed configuration, JSON logs with request ids and latency, a uniform
  error envelope, health checks, a non-root Docker image.

## Architecture

```mermaid
flowchart LR
    subgraph Startup["Startup (once per process)"]
        D[Policy files<br/>PDF / MD / TXT] --> C[Page-aware chunking]
        C --> I[TF-IDF index]
        C -. semantic extra .-> E[Sentence embeddings]
    end

    Q[POST /ask] --> F[Metadata filters]
    F --> R{Ranking}
    I --> R
    E -.-> R
    R -->|RRF when hybrid| T{Relevance<br/>threshold}
    T -->|no evidence| A[Abstain]
    T -->|evidence| P[Cited passages]
    P -. OLLAMA_MODEL set .-> G[Ollama generator]
    G --> V{Citations valid?}
    V -->|yes| Out[Answer + sources]
    V -->|no| FB[Fallback notice + sources]
    P --> Out

    I --> B[Labeled benchmark<br/>GET /evaluation, CLI, CI]
```

| Module | Responsibility |
|---|---|
| `src/hr_assistant/documents.py` | File ingestion, page tracking, overlapping word chunks |
| `src/hr_assistant/retrieval.py` | TF-IDF ranking, optional rank fusion, filters, thresholds |
| `src/hr_assistant/service.py` | Orchestration: retrieval, abstention, optional generation |
| `src/hr_assistant/generator.py` | `Generator` protocol and Ollama client with citation validation |
| `src/hr_assistant/evaluation.py` | Benchmark cases, metrics and the `hr-assistant-eval` CLI |
| `src/hr_assistant/config.py` | `HR_ASSISTANT_*` settings (pydantic-settings) |
| `src/hr_assistant/bootstrap.py` | Builds the index and components once at startup |
| `src/hr_assistant/api/` | App factory, routers, schemas, error handling, request middleware |
| `src/hr_assistant/web/` | Browser interface (HTML, CSS, JavaScript) |
| `src/hr_assistant/data/sample_policies/` | Fictional corpus used by the demo and benchmark |

## Quick start

### Local Python (3.11+)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # add ,semantic for hybrid retrieval
uvicorn hr_assistant.api:app --reload
```

Open <http://127.0.0.1:8000> for the interface or <http://127.0.0.1:8000/docs> for the
interactive OpenAPI reference, then try *"How many days of annual leave accrue?"*.

```bash
curl -s http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How is interview feedback recorded?", "documents": ["recruitment.md"]}'
```

### Docker

```bash
docker compose up --build        # or: make docker-run
```

The image is multi-stage, runs as a non-root user and defines a `HEALTHCHECK` on
`/health`.

### With a local LLM (Ollama)

```bash
docker compose --profile ollama up --build -d
docker compose exec ollama ollama pull llama3.2
HR_ASSISTANT_OLLAMA_MODEL=llama3.2 docker compose --profile ollama up -d
```

Without Docker, start Ollama yourself and set `HR_ASSISTANT_OLLAMA_MODEL` (and
`HR_ASSISTANT_OLLAMA_URL` if it is not on `127.0.0.1:11434`).

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Browser interface |
| `GET` | `/health` | Liveness, version, index size, enabled capabilities |
| `GET` | `/documents` | Indexed documents with page and passage counts |
| `POST` | `/ask` | Question with optional `document`/`documents`, `page_from`, `page_to`, `limit` (1-10) |
| `GET` | `/evaluation?k=3` | Run the labeled benchmark (bundled corpus only) |
| `GET` | `/docs`, `/openapi.json` | OpenAPI reference and schema |

Every error uses the same envelope, and every response carries an `X-Request-ID` header
(an inbound one is reused if well formed):

```json
{"error": {"code": "document_not_found", "message": "Document not found: missing.pdf", "details": null}, "request_id": "4f1c..."}
```

| Status | Code | When |
|---|---|---|
| 404 | `document_not_found` | A document filter names an unindexed document |
| 409 | `benchmark_unavailable` | `/evaluation` called with a custom corpus |
| 422 | `validation_error` | Request body or query fails validation |
| 503 | `generation_unavailable` | Ollama is unreachable or returns an unusable response |

## Configuration

All settings are environment variables with the `HR_ASSISTANT_` prefix.

| Variable | Default | Description |
|---|---|---|
| `HR_ASSISTANT_POLICY_DIR` | bundled samples | Directory of `.pdf`, `.md`, `.txt` files to index |
| `HR_ASSISTANT_SEMANTIC_MODEL` | unset | sentence-transformers model; enables hybrid retrieval (needs the `semantic` extra) |
| `HR_ASSISTANT_OLLAMA_MODEL` | unset | Ollama model; enables generated answers |
| `HR_ASSISTANT_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama base URL |
| `HR_ASSISTANT_OLLAMA_TIMEOUT` | `60` | Per-request timeout in seconds |
| `HR_ASSISTANT_OLLAMA_MAX_RETRIES` | `2` | Retries on connection errors, timeouts and 5xx |
| `HR_ASSISTANT_CHUNK_SIZE` | `120` | Words per chunk |
| `HR_ASSISTANT_CHUNK_OVERLAP` | `25` | Words shared between consecutive chunks |
| `HR_ASSISTANT_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL` |

The unprefixed `POLICY_DIR`, `SEMANTIC_MODEL` and `OLLAMA_MODEL` from earlier versions
are still read as fallbacks.

## Evaluation

The benchmark contains seven labeled questions over the three fictional policies: six
with a known source document and one deliberately off-topic question.

- **Recall@k**: share of answerable questions whose expected document appears in the
  top *k* passages.
- **MRR** (mean reciprocal rank): average of `1 / rank` of the first correct passage,
  rewarding correct documents ranked higher.
- **Abstention rate**: share of off-topic questions for which nothing is retrieved.

```bash
hr-assistant-eval                      # text report
hr-assistant-eval --format markdown    # GitHub-flavoured table
hr-assistant-eval --min-recall 0.8 --min-abstention 1.0   # non-zero exit on regression
```

CI runs the benchmark on every push and publishes the metrics table to the workflow's
job summary; the test suite also fails if Recall@3 drops below 0.8 or abstention below
100%. With seven questions this is a regression guard for ranking changes, not an
estimate of real-world accuracy, and scores are ranking scores rather than calibrated
confidence.

## Development

```bash
make install     # editable install + pre-commit hooks
make check       # ruff, mypy --strict, pytest with an 85% coverage gate, benchmark
```

Tests use fakes rather than live models: a deterministic encoder exercises the hybrid
fusion path, and `httpx.MockTransport` exercises the Ollama client (retries, malformed
responses and citation validation). A small PDF is generated in-test to cover page-aware
ingestion.

## Design decisions

- **Lexical baseline first.** TF-IDF is deterministic, fast, dependency-light and
  explainable; semantic retrieval is opt-in and combined with reciprocal rank fusion
  (k = 60), which needs no score calibration between the two rankers.
- **Abstain over guess.** Thresholds (TF-IDF cosine 0.08, embedding cosine 0.45) gate
  evidence; with no evidence the generator is never called.
- **Generation is optional and constrained.** Excerpts are framed as data rather than
  instructions, answers must cite `[n]`, and answers with missing or out-of-range
  citations are replaced by a fallback message.
- **Build once.** The index is built in the application lifespan and shared via
  dependency injection; requests never touch the filesystem. At the corpus sizes this
  targets, fitting TF-IDF is cheap, so there is deliberately no on-disk index cache (and
  therefore no pickle loading of untrusted files).
- **Testable seams.** `create_app(settings, encoder=..., generator=...)` and the
  `Generator`/`Encoder` protocols let tests swap in fakes without monkeypatching.

## Limitations

- Scanned PDFs need OCR before import; pages without a text layer are skipped.
- Citation validation is syntactic: it proves a cited passage exists, not that it
  supports the claim.
- The index is in memory and rebuilt on restart; very large corpora would need a vector
  store and incremental indexing.
- There is no authentication, authorization or multi-tenant separation. This is a
  portfolio project, not HR or legal advice, and must not be used for employment decisions.

## Changelog

See [CHANGELOG.md](CHANGELOG.md).
