"""HTTP API.

``app`` is a module-level instance configured from the environment, so the service
can be started with ``uvicorn hr_assistant.api:app``. Use :func:`create_app` to build
an instance with explicit settings (for example in tests).
"""

from hr_assistant.api.factory import create_app

__all__ = ["app", "create_app"]

app = create_app()
