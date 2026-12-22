.DEFAULT_GOAL := help
PYTHON ?= python
IMAGE ?= hr-knowledge-assistant:local

.PHONY: help install lint format typecheck test eval check run docker-build docker-run clean

help: ## List available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

install: ## Install the package in editable mode with development tools
	$(PYTHON) -m pip install -e ".[dev]"
	pre-commit install

lint: ## Lint and check formatting
	ruff check .
	ruff format --check .

format: ## Apply lint fixes and formatting
	ruff check --fix .
	ruff format .

typecheck: ## Run mypy in strict mode
	mypy

test: ## Run the test suite with the coverage gate
	pytest --cov=hr_assistant --cov-report=term-missing

eval: ## Run the retrieval benchmark
	hr-assistant-eval

check: lint typecheck test eval ## Run everything CI runs (except Docker)

run: ## Start the API with auto-reload on http://127.0.0.1:8000
	uvicorn hr_assistant.api:app --reload

docker-build: ## Build the container image
	docker build --tag $(IMAGE) .

docker-run: docker-build ## Run the container on port 8000
	docker run --rm --publish 8000:8000 $(IMAGE)

clean: ## Remove caches and build artefacts
	rm -rf build dist *.egg-info src/*.egg-info .coverage coverage.xml htmlcov \
		.mypy_cache .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
