"""Capture docs/dashboard.png from a running instance of the application.

Usage (requires ``pip install playwright && playwright install chromium``)::

    uvicorn hr_assistant.api:app --port 8000 &
    python scripts/capture_preview.py --url http://127.0.0.1:8000/
"""

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

DEFAULT_URL = "http://127.0.0.1:8000/"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "dashboard.png"
TIMEOUT_MS = 120_000


def capture(url: str, output: Path) -> None:
    """Ask the default question, run the benchmark and save a full-page screenshot."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 1500}, device_scale_factor=1)
        page.goto(url, wait_until="networkidle", timeout=TIMEOUT_MS)
        page.get_by_text("Policy search & evidence", exact=False).first.wait_for(timeout=TIMEOUT_MS)
        page.get_by_role("button", name="Retrieve evidence").click()
        page.get_by_text("retrieved passages", exact=False).first.wait_for(timeout=30_000)
        page.get_by_role("button", name="Run benchmark").click()
        page.get_by_text("Recall@3:", exact=False).first.wait_for(timeout=30_000)
        page.wait_for_timeout(2_000)
        page.screenshot(path=str(output), full_page=True, animations="disabled")
        browser.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    capture(args.url, args.output)


if __name__ == "__main__":
    main()
