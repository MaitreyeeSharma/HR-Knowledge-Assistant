"""FastAPI application factory."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from hr_assistant import __version__
from hr_assistant.api.errors import register_exception_handlers
from hr_assistant.api.middleware import register_request_context
from hr_assistant.api.routes import ask, documents, evaluation, health, ui
from hr_assistant.bootstrap import build_container
from hr_assistant.config import Settings
from hr_assistant.generator import Generator
from hr_assistant.logging_config import configure_logging
from hr_assistant.retrieval import Encoder

logger = logging.getLogger(__name__)

API_DESCRIPTION = (
    "Citation-backed retrieval over HR policy documents. Answers are built from "
    "retrieved passages; the service abstains when no passage is relevant."
)


def create_app(
    settings: Settings | None = None,
    *,
    encoder: Encoder | None = None,
    generator: Generator | None = None,
) -> FastAPI:
    """Create a configured application.

    The retrieval index is built once in the lifespan handler, not per request.

    Args:
        settings: Configuration; read from the environment when omitted.
        encoder: Overrides the configured sentence encoder (used by tests).
        generator: Overrides the configured answer generator (used by tests).
    """
    resolved = settings if settings is not None else Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(resolved.log_level)
        container = build_container(resolved, encoder=encoder, generator=generator)
        app.state.container = container
        try:
            yield
        finally:
            container.close()
            logger.info("shutdown complete")

    app = FastAPI(
        title="HR Knowledge Assistant",
        version=__version__,
        description=API_DESCRIPTION,
        lifespan=lifespan,
    )
    register_request_context(app)
    register_exception_handlers(app)
    for router in (health.router, documents.router, ask.router, evaluation.router, ui.router):
        app.include_router(router)
    app.mount("/static", StaticFiles(directory=ui.WEB_DIR), name="static")
    return app
