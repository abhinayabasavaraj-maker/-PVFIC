.PHONY: help install test dev-backend dev-frontend bench verify

PYTHON ?= .venv/Scripts/python.exe
PYTEST ?= .venv/Scripts/pytest.exe

help:
	@echo "PVFIC targets:"
	@echo "  install       Install backend & frontend dependencies"
	@echo "  test          Run backend test suite"
	@echo "  dev-backend   Start FastAPI backend server"
	@echo "  dev-frontend  Start Vite React frontend"
	@echo "  bench         Run reproducible benchmark & evaluation pipeline"

install:
	$(PYTHON) -m pip install -e ./backend[dev]
	cd frontend && npm install

test:
	$(PYTEST) backend/tests

dev-backend:
	$(PYTHON) -m uvicorn pvfic.api.app:app --reload --host 127.0.0.1 --port 8000

dev-frontend:
	cd frontend && npm run dev

bench:
	$(PYTHON) -m pvfic.eval.run_benchmark --seeds 42 1337 2025
