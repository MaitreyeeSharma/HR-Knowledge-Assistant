# HR Knowledge Assistant | Evidence-grounded retrieval
![CI](https://github.com/MaitreyeeSharma/RagModel/actions/workflows/ci.yml/badge.svg)

A FastAPI policy search and question-answering application with source-level evidence, evaluation and optional locally hosted generation. No real employee or employer documents are included.

## Problem and approach
HR policy questions need traceable answers, not unsupported generated text. The default mode retrieves matching passages and exposes document names, page references and scores. Weak queries abstain. Optional semantic retrieval and local generation are separated from the deterministic baseline.

## Application preview

![Running application preview on fictional demonstration data](docs/dashboard.png)

## Product capabilities
- Browser interface: question entry, document filtering, source count, answer, passage score, page references and latency.
- PDF/Markdown/text ingest with overlapping chunks.
- TF-IDF lexical retrieval and optional hybrid semantic rank fusion.
- Local Ollama generation adapter with syntactic citation validation.
- Labeled retrieval benchmark: Recall@k, mean reciprocal rank and irrelevant-query abstention; inspect individual cases.
- OpenAPI, health and document catalog endpoints.

## Architecture
```mermaid
flowchart LR
 A[Policy documents] --> B[Page-aware chunks] --> C[TF-IDF / optional hybrid ranking]
 Q[User question] --> C
 C --> D[Evidence threshold]
 D --> E[Passages / optional local model]
 E --> F[Cited response]
 C --> G[Labeled benchmark]
 F --> H[Web UI / REST]
 G --> H
```

## Run locally
```bash
pip install -r requirements.txt
uvicorn app:app
```
Open http://127.0.0.1:8000 for the interface or /docs for OpenAPI. Try "How many days of annual leave accrue?"

| Endpoint | Purpose |
|---|---|
| GET / | Browser interface |
| GET /health | Service health |
| GET /documents | Document catalog |
| POST /ask | Question, optional document, source limit |
| GET /evaluation | Built-in labeled retrieval benchmark |

## Repository map
| Path | Responsibility |
|---|---|
| hr_assistant/documents.py | PDF/text ingestion & chunk metadata |
| hr_assistant/retrieval.py | Vectorization, ranking and relevance |
| hr_assistant/service.py | Query orchestration and evidence |
| hr_assistant/generator.py | Local optional generation |
| hr_assistant/evaluation.py | Labeled benchmark and metrics |
| web/index.html | Responsive browser client |
| app.py | API and lifecycle |
| tests/ | Deterministic tests |

## Evaluation and validation
```bash
python -m unittest discover -s tests -v
```
Recall@k measures whether the expected document appears among k retrieved passages; MRR measures reciprocal position of first expected document; abstention rate measures no hits on negative questions. Seven fictional example queries constitute a small benchmark, not a production accuracy claim. Scores are ranking measures, not calibrated confidence.

## Optional models and limitations
Install requirements-semantic.txt and set SEMANTIC_MODEL to a compatible local model for hybrid retrieval. Start Ollama and set OLLAMA_MODEL for optional generation. These modes require separate validation. POLICY_DIR points to a local document directory; the benchmark is disabled for custom corpora. Scanned PDFs require OCR. Generated citation syntax is not proof of factual support. No enterprise access control, employment decisions or HR/legal advice; local portfolio use only.
