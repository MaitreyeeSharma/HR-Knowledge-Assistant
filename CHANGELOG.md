# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-22

### Added

- Installable package (`pyproject.toml`, src layout) with `semantic` and `dev` extras.
- FastAPI app factory `create_app(settings)` with routers, typed request/response models
  for every endpoint, and dependency injection of the shared assistant.
- Configuration through `HR_ASSISTANT_*` environment variables (pydantic-settings),
  including a configurable Ollama URL, timeout, retry count and chunking parameters.
- `documents` (list) and `page_from`/`page_to` filters on `POST /ask`.
- Structured JSON logging with `X-Request-ID` correlation and per-request latency.
- Uniform error envelope (`{"error": {...}, "request_id": ...}`) for all failures.
- `Generator` protocol; the Ollama implementation reuses one HTTP client and retries
  connection errors, timeouts and 5xx responses.
- `hr-assistant-eval` CLI (also `python -m hr_assistant.evaluation`) with Markdown/JSON
  output and threshold-based exit codes.
- pytest suite with fakes for the encoder and generator, in-test PDF generation and an
  85% coverage gate.
- Ruff, strict mypy, pre-commit, Makefile and EditorConfig.
- CI jobs for lint, type checking, tests on Python 3.11 and 3.12, the retrieval
  benchmark (published to the job summary) and a Docker build with a smoke test.
- Multi-stage, non-root Docker image with a health check, and a Compose file with an
  optional Ollama service.

### Changed

- Run the service with `uvicorn hr_assistant.api:app` (previously `uvicorn app:app`).
- Install with `pip install .` / `pip install ".[semantic]"`; `requirements*.txt` removed.
- The bundled sample policies and web interface now ship inside the package.
- The web interface is split into readable HTML, CSS and JavaScript files and fixes
  garbled ellipsis and separator characters.
- `GET /documents` returns objects with `name`, `pages` and `passages` instead of names.
- `GET /evaluation` with a custom corpus returns `409 Conflict` instead of `400`.
- Request validation errors use the error envelope instead of FastAPI's default body.

### Deprecated

- Unprefixed `POLICY_DIR`, `SEMANTIC_MODEL` and `OLLAMA_MODEL` environment variables.
  They are still read as fallbacks for the `HR_ASSISTANT_` equivalents.

### Unchanged

- Retrieval behaviour: TF-IDF threshold 0.08, semantic threshold 0.45, reciprocal rank
  fusion with k = 60, 120-word chunks with 25-word overlap, abstention and citation
  validation.
