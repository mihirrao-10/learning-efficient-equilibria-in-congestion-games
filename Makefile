PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: setup test coverage lint typecheck check quick experiments figures site clean

setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install ".[dev]"

test:
	$(PYTHON) -m pytest

coverage:
	$(PYTHON) -m pytest --cov=efficient_equilibria --cov-report=term-missing --cov-report=html

lint:
	$(PYTHON) -m ruff check src tests scripts

typecheck:
	$(PYTHON) -m mypy src

check: lint typecheck coverage

quick:
	$(PYTHON) -m efficient_equilibria run --config configs/quick.yaml
	$(PYTHON) -m efficient_equilibria figures --results results/aggregate/quick.json
	$(PYTHON) -m efficient_equilibria site --results results/aggregate/quick.json

experiments:
	$(PYTHON) -m efficient_equilibria run --config configs/full.yaml

figures:
	$(PYTHON) -m efficient_equilibria figures --results results/aggregate/full.json

site:
	$(PYTHON) -m efficient_equilibria site --results results/aggregate/full.json

clean:
	rm -rf build dist htmlcov .pytest_cache .mypy_cache .ruff_cache .coverage
