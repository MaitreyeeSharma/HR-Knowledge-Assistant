# HR Knowledge Assistant

Document-grounded question answering over fictional HR policies. Designed as a small Python application with an explicit retrieval layer, source citations, optional local generation, and reproducible tests.

## Run

Python 3.11+:

```bash
python -m venv .venv
# Activate the virtual environment first.
python -m pip install -r requirements.txt
uvicorn app:app
```

Open http://127.0.0.1:8000/docs for the interactive OpenAPI interface. Sample query: "How many days of annual leave accrue?"

## Features

- PDF, Markdown and text ingestion with overlapping chunks and page-level locations.
- TF-IDF lexical search baseline, source excerpts and retrieval latency.
- Document filters and a configurable number of retrieved passages.
- Low-relevance fallback rather than inventing an answer.
- Optional hybrid lexical/semantic retrieval using reciprocal rank fusion.
- Optional locally hosted Ollama model for generated, citation-bearing answers.

## Optional models

The default mode is extractive: it returns relevant passages without a chat model or external API key. For optional semantic retrieval, install `requirements-semantic.txt` and set `SEMANTIC_MODEL` to a compatible local SentenceTransformer model (or a model identifier you have permission to download). For optional generation, run Ollama locally, obtain a compatible model and set `OLLAMA_MODEL` to its name before starting the server. The optional model integrations require separate validation.

Set `POLICY_DIR` to a local directory of policy documents when appropriate. Never commit confidential or real employee information. Scanned PDFs require OCR before import.

## Architecture

```text
Documents -> ingestion + chunking -> lexical / optional hybrid retrieval
                              -> extractive or optional local generator
                              -> cited response + query latency -> FastAPI
```

| Module | Responsibility |
| --- | --- |
| hr_assistant/documents.py | Ingestion and passage metadata |
| hr_assistant/retrieval.py | Retrieval and score/rank calculation |
| hr_assistant/service.py | Query orchestration and source metadata |
| hr_assistant/generator.py | Optional local-generation adapter |
| app.py | REST API, settings and lifecycle |

## Validation

```bash
python -m unittest discover -s tests -v
```

Tests include expected source selection for leave, recruitment and learning questions, irrelevant-query rejection, metadata filtering, chunking and API behavior. These are small deterministic checks, not evidence of production retrieval accuracy. The thresholds are illustrative and must be calibrated for a larger corpus.

The sample corpus is entirely fictional. The service is a portfolio demonstration and does not provide HR or legal advice, make employment decisions, or enforce enterprise document authorization. It is designed for local use only. Generated citations are syntactically checked but are not proof of factual support.
