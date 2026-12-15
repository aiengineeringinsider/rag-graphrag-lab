.PHONY: install lint format typecheck test test-integration check up down serve parity

install:            ## Editable install with every dev tool
	pip install -e ".[dev]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

typecheck:
	mypy src/raglab

test:               ## Fast tests: no network, no Docker
	pytest -q -m "not integration"

test-integration:   ## Needs `make up`
	pytest -q -m integration

check: lint typecheck test

up:
	docker compose up -d postgres redis

down:
	docker compose down

serve:
	uvicorn --factory raglab.api.main:build_app --reload

parity:             ## Every listing in the book matches a region in src/
	python scripts/check_book_parity.py
