"""Document catalog endpoint."""

from dataclasses import asdict

from fastapi import APIRouter

from hr_assistant.api.dependencies import ContainerDep
from hr_assistant.api.schemas import DocumentInfo, DocumentsResponse

router = APIRouter(tags=["documents"])


@router.get("/documents", response_model=DocumentsResponse, summary="List indexed documents")
def list_documents(container: ContainerDep) -> DocumentsResponse:
    """Return every indexed document with its page and passage counts."""
    return DocumentsResponse(
        documents=[DocumentInfo.model_validate(asdict(entry)) for entry in container.catalog]
    )
