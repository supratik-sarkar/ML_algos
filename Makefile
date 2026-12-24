PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1

.PHONY: help demo test lint bench anomaly

help:
	@echo "make demo     six methods on six public data sets (about 5 seconds)"
	@echo "make test     compare every method with a standard library"
	@echo "make lint     style and type checks"
	@echo "make bench    repeat the measurements and redraw the figures (about 20 seconds)"
	@echo "make anomaly  compare 20 ways to find anomalies"

$(BIN)/.ready: pyproject.toml
	@$(PYTHON) -c "import sys; sys.exit(sys.version_info < (3, 12) and 'Python 3.12 or newer is needed, for example: make demo PYTHON=python3.12')"
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -q -e ".[dev]"
	@touch $@

demo: $(BIN)/.ready
	@$(BIN)/classical-ml demo

test: $(BIN)/.ready
	$(BIN)/python -m pytest -q tests
	cd anomaly && "$(abspath $(BIN))/python" -m pytest -q

lint: $(BIN)/.ready
	$(BIN)/ruff check .
	$(BIN)/ruff format --check src tests
	$(BIN)/mypy

bench: $(BIN)/.ready
	$(BIN)/classical-ml bench
	$(BIN)/classical-ml plot

anomaly: $(BIN)/.ready
	cd anomaly && "$(abspath $(BIN))/python" compare.py
