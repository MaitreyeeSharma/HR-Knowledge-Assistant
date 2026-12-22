from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
import httpx

from hr_assistant.documents import read_documents
from hr_assistant.generator import OllamaGenerator
from hr_assistant.retrieval import Retriever
from hr_assistant.service import KnowledgeAssistant


@asynccontextmanager
async def lifespan(app: FastAPI):
    directory = Path(os.environ.get("POLICY_DIR", Path(__file__).parent / "sample_policies"))
    passages = read_documents(directory)
    encoder = None
    if os.environ.get("SEMANTIC_MODEL"):
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer(os.environ["SEMANTIC_MODEL"])
    model = os.environ.get("OLLAMA_MODEL")
    app.state.assistant = KnowledgeAssistant(Retriever(passages, encoder), OllamaGenerator(model) if model else None)
    app.state.documents = sorted({p.document for p in passages})
    yield


app = FastAPI(title="HR Knowledge Assistant", version="1.0.0", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1500)
    document: str | None = None
    limit: int = Field(default=3, ge=1, le=10)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "documents": len(request.app.state.documents)}


@app.get("/documents")
def documents(request: Request):
    return {"documents": request.app.state.documents}


@app.post("/ask")
def ask(payload: Question, request: Request):
    if payload.document is not None and payload.document not in request.app.state.documents:
        raise HTTPException(404, "Document not found")
    try:
        return request.app.state.assistant.answer(payload.question, payload.document, payload.limit)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(503, "Local generation service is unavailable") from exc

from fastapi.responses import HTMLResponse
from hr_assistant.evaluation import evaluate

@app.get("/",response_class=HTMLResponse,include_in_schema=False)
def interface():
    return (Path(__file__).parent / "web" / "index.html").read_text(encoding="utf-8")

@app.get("/evaluation")
def evaluation(request:Request):
    if os.environ.get("POLICY_DIR"):
        raise HTTPException(400,"Benchmark is only defined for the fictional built-in corpus.")
    return evaluate(request.app.state.assistant.retriever)
