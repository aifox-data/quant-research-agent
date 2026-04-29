# Convenience targets. Requires uv (https://docs.astral.sh/uv/).

.PHONY: help install fmt lint typecheck test test-fast \
        infra-up infra-down ingest-arxiv \
        api ui demo \
        eval-retrieval eval-ragas eval-golden \
        clean

help:
	@echo "Common targets:"
	@echo "  make install         - install all deps (incl. ui, eval, dev)"
	@echo "  make fmt             - run ruff format + ruff check --fix"
	@echo "  make lint            - run ruff check + mypy"
	@echo "  make test            - run pytest"
	@echo "  make test-fast       - run pytest -m 'not slow'"
	@echo ""
	@echo "  make infra-up        - docker compose up qdrant + langfuse"
	@echo "  make infra-down      - docker compose down"
	@echo ""
	@echo "  make ingest-arxiv    - ingest a starter arXiv corpus"
	@echo "  make api             - run FastAPI on :8000"
	@echo "  make ui              - run Streamlit on :8501"
	@echo "  make demo            - run scripts/demo.py end-to-end"
	@echo ""
	@echo "  make eval-retrieval  - retrieval-only metrics"
	@echo "  make eval-ragas      - RAGAS metrics"
	@echo "  make eval-golden     - domain golden-set scoring"

install:
	uv sync --all-extras

fmt:
	uv run ruff format .
	uv run ruff check --fix .

lint:
	uv run ruff check .
	uv run mypy src tests

test:
	uv run pytest

test-fast:
	uv run pytest -m "not slow"

infra-up:
	docker compose up -d
	@echo "Qdrant:    http://localhost:6333/dashboard"
	@echo "Langfuse:  http://localhost:3000"

infra-down:
	docker compose down

ingest-arxiv:
	uv run python -m quant_agent.ingestion.pipeline \
	    --source arxiv --query "factor investing" --max-papers 30

api:
	uv run uvicorn quant_agent.api.main:app --reload --port 8000

ui:
	uv run streamlit run ui/app.py

demo:
	uv run python scripts/demo.py

eval-retrieval:
	uv run python -m quant_agent.eval.retrieval_metrics

eval-ragas:
	uv run python -m quant_agent.eval.run_ragas

eval-golden:
	uv run python -m quant_agent.eval.golden_judge

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov build dist
	find . -type d -name __pycache__ -exec rm -rf {} +
