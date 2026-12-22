"""FastAPI dependencies that expose the long-lived application components."""

from typing import Annotated

from fastapi import Depends, Request

from hr_assistant.api.errors import ServiceNotReadyError
from hr_assistant.bootstrap import AppContainer
from hr_assistant.service import KnowledgeAssistant


def get_container(request: Request) -> AppContainer:
    """Return the container built during application startup."""
    container = getattr(request.app.state, "container", None)
    if not isinstance(container, AppContainer):
        raise ServiceNotReadyError("The service is still starting.")
    return container


ContainerDep = Annotated[AppContainer, Depends(get_container)]


def get_assistant(container: ContainerDep) -> KnowledgeAssistant:
    """Return the shared knowledge assistant."""
    return container.assistant


AssistantDep = Annotated[KnowledgeAssistant, Depends(get_assistant)]
