"""Browser interface served from the package's ``web`` directory."""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
"""Static assets (HTML, CSS, JavaScript) shipped as package data."""

router = APIRouter(include_in_schema=False)


@router.get("/", response_class=FileResponse)
def index() -> FileResponse:
    """Serve the single-page interface."""
    return FileResponse(WEB_DIR / "index.html", media_type="text/html; charset=utf-8")
