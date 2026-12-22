"""Question answering endpoint."""

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter

from hr_assistant.api.dependencies import ContainerDep
from hr_assistant.api.errors import DocumentNotFoundError, InvalidQuestionError
from hr_assistant.api.schemas import AskRequest, AskResponse, ErrorResponse

router = APIRouter(tags=["questions"])

ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    404: {"model": ErrorResponse, "description": "A requested document is not indexed."},
    422: {"model": ErrorResponse, "description": "The request failed validation."},
    503: {"model": ErrorResponse, "description": "Local generation is unavailable."},
}


@router.post(
    "/ask",
    response_model=AskResponse,
    responses=ERROR_RESPONSES,
    summary="Answer a policy question with citations",
)
def ask(payload: AskRequest, container: ContainerDep) -> AskResponse:
    """Retrieve cited evidence for a question, optionally generating an answer.

    Returns ``mode = insufficient_evidence`` with no sources when nothing relevant is found.
    """
    requested = payload.requested_documents()
    if requested is not None:
        unknown = sorted(requested - container.document_names)
        if unknown:
            raise DocumentNotFoundError(f"Document not found: {', '.join(unknown)}")
    try:
        answer = container.assistant.answer(
            payload.question, filters=payload.to_filters(), limit=payload.limit
        )
    except ValueError as exc:
        raise InvalidQuestionError(str(exc)) from exc
    return AskResponse.model_validate(asdict(answer))
