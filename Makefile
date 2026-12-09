.PHONY: eval test lint
# Canonical (works without make): uv run retrieval-bench eval

eval:
	uv run retrieval-bench eval

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src tests
