# income-mlops — single command interface for the whole project.
# Override the configuration for any target, e.g.:  make train CONFIG=configs/config.ci.yaml

CONFIG ?= configs/config.yaml
PYTHON := uv run --
export INCOME_MLOPS_CONFIG := $(CONFIG)
export MLFLOW_DISABLE_AGENT_HINT := 1

# The api container appends to the bind-mounted logs/ directory, which keeps the host's
# ownership, so it has to run as the host user instead of the image's own uid.
export DOCKER_UID := $(shell id -u)
export DOCKER_GID := $(shell id -g)

# Phases not implemented yet fail loudly instead of silently succeeding.
TODO = @echo "make $@: not implemented until Phase $(1)." && exit 1

.DEFAULT_GOAL := help
.PHONY: help setup data eda baseline train evaluate export serve test lint format lint-fix \
        mlflow-ui docker-build docker-up docker-down drift clean all

help: ## Show available targets
	@echo "income-mlops — available targets (CONFIG=$(CONFIG)):"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup: ## Install the locked environment and create working directories
	uv sync --all-extras --all-groups
	@mkdir -p data/raw data/processed artifacts reports logs
	@echo "Environment ready. Python: $$(uv run -- python -V)"

data: ## Download, validate and split the dataset
	$(PYTHON) python -m income_mlops.data.ingest
	$(PYTHON) python -m income_mlops.data.split

eda: ## Re-execute the EDA notebook in place (figures are committed with it)
	$(PYTHON) jupyter nbconvert --execute --inplace notebooks/01_eda.ipynb

baseline: ## Cross-validate the dummy and logistic baselines
	$(PYTHON) python -m income_mlops.models.baseline

train: ## Tune and train the LightGBM model, register it as challenger
	$(PYTHON) python -m income_mlops.models.train

evaluate: ## Evaluate on test, run the quality gate, promote to champion
	$(PYTHON) python -m income_mlops.models.evaluate

export: ## Export the champion model to artifacts/model
	$(PYTHON) python -m income_mlops.models.export

serve: ## Run the inference API locally on port 8000
	$(PYTHON) uvicorn income_mlops.serving.app:app --host 0.0.0.0 --port 8000

drift: ## Simulate traffic against the running API and build the PSI drift report
	$(PYTHON) python -m income_mlops.monitoring.simulate_traffic
	$(PYTHON) python -m income_mlops.monitoring.drift

test: ## Run the test suite with coverage
	$(PYTHON) pytest

lint: ## Check formatting, lint rules and types
	$(PYTHON) ruff check .
	$(PYTHON) ruff format --check .
	$(PYTHON) mypy src tests

format: ## Apply formatting and auto-fixable lint rules
	$(PYTHON) ruff check --fix .
	$(PYTHON) ruff format .

lint-fix: ## Run every pre-commit hook over the whole repository
	$(PYTHON) pre-commit run --all-files

mlflow-ui: ## Open the MLflow UI on port 5000
	$(PYTHON) mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

docker-build: ## Build the api and mlflow images
	@test -f artifacts/model/model.joblib \
		|| (echo "artifacts/model is missing: run 'make export' first." && exit 1)
	docker compose build

docker-up: ## Start the api (8000) and mlflow (5000) services
	docker compose up -d
	@echo "API docs: http://localhost:8000/docs   MLflow UI: http://localhost:5000"

docker-down: ## Stop the services
	docker compose down

clean: ## Remove caches and generated reports
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov
	find . -type d -name __pycache__ -not -path './.venv/*' -exec rm -rf {} +

all: setup data baseline train evaluate export test ## Reproduce the full pipeline from scratch
