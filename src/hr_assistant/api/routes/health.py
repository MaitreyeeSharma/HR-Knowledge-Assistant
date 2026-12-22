"""Health endpoint used by load balancers and the Docker HEALTHCHECK."""

from fastapi import APIRouter

from hr_assistant import __version__
from hr_assistant.api.dependencies import ContainerDep
from hr_assistant.api.schemas import HealthResponse

router = APIRouter(tags=["operations"])


@router.get("/health", response_model=HealthResponse, summary="Service health")
def health(container: ContainerDep) -> HealthResponse:
    """Report that the index is loaded and which optional capabilities are enabled."""
    assistant = container.assistant
    return HealthResponse(
        version=__version__,
        documents=len(container.catalog),
        passages=len(assistant.retriever.passages),
        hybrid_retrieval=assistant.retriever.is_hybrid,
        generation=assistant.generator is not None,
    )
