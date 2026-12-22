# syntax=docker/dockerfile:1

# ---- build: resolve and build wheels for the app and all dependencies -------------
FROM python:3.12-slim AS builder

# Optional extras, e.g. --build-arg INSTALL_EXTRAS="[semantic]" (adds torch; large image).
ARG INSTALL_EXTRAS=""
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip wheel --wheel-dir /wheels ".${INSTALL_EXTRAS}"

# ---- runtime: install wheels only, run as an unprivileged user ---------------------
FROM python:3.12-slim AS runtime

ARG INSTALL_EXTRAS=""
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin app

COPY --from=builder /wheels /tmp/wheels
RUN python -m pip install --no-index --find-links=/tmp/wheels \
        "hr-knowledge-assistant${INSTALL_EXTRAS}" \
    && rm -rf /tmp/wheels

USER app
WORKDIR /home/app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"]

# Access logs come from the application's structured request logger.
CMD ["uvicorn", "hr_assistant.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
