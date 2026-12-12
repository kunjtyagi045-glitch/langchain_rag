# Makefile — Unix/Linux/macOS (use PowerShell commands on Windows; see README)
.PHONY: install dev test lint format clean

install:
	python -m venv .venv
	.venv/bin/pip install -r requirements.txt

dev:
	.venv/bin/uvicorn main:app --reload --host 0.0.0.0 --port 8000

test:
	.venv/bin/pytest tests/ -v -m "not live"

test-live:
	.venv/bin/pytest tests/ -v -m live

lint:
	.venv/bin/ruff check src/ tests/

format:
	.venv/bin/ruff format src/ tests/

clean:
	rm -rf .venv __pycache__ .pytest_cache .ruff_cache
