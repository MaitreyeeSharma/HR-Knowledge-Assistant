"""Retrieval benchmark endpoint."""

from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Query

from hr_assistant.api.dependencies import ContainerDep
from hr_assistant.api.errors import BenchmarkUnavailableError
from hr_assistant.api.schemas import MAX_SOURCES, ErrorResponse, EvaluationResponse
from hr_assistant.evaluation import DEFAULT_K, evaluate

router = APIRouter(tags=["evaluation"])


@router.get(
    "/evaluation",
    response_model=EvaluationResponse,
    responses={409: {"model": ErrorResponse, "description": "A custom corpus is configured."}},
    summary="Run the labeled retrieval benchmark",
)
def run_evaluation(
    container: ContainerDep,
    k: Annotated[int, Query(ge=1, le=MAX_SOURCES, description="Cut-off rank.")] = DEFAULT_K,
) -> EvaluationResponse:
    """Score Recall@k, MRR and abstention on the bundled fictional corpus."""
    if not container.settings.uses_builtin_corpus:
        raise BenchmarkUnavailableError(
            "The benchmark is only defined for the bundled fictional corpus."
        )
    report = evaluate(container.assistant.retriever, k=k)
    return EvaluationResponse.model_validate(asdict(report))
