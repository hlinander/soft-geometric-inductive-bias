.PHONY: format format-check lint

format:
	uv run ruff format src/ tests/

format-check:
	uv run ruff format --check src/

lint:
	uv run ruff check src/ tests/
