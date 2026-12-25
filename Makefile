.PHONY: setup lint typecheck test check results demo sandbox report

setup:  ## install the locked dependencies
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest -m "not ollama"

check: lint typecheck test

demo:  ## offline, scripted model, no Ollama needed
	uv run rlmlab demo

sandbox:  ## attack the REPL sandbox and record which limits held
	uv run rlmlab sandbox-check --write

report:  ## rebuild results/RESULTS.md and the README block from the raw rows
	uv run rlmlab report

results:  ## regenerate every measured number; model jobs go through the shared queue
	uv run rlmlab testset
	uv run rlmlab run --method reference
	uv run rlmlab sandbox-check --write
	uv run python scripts/run_eval.py
	uv run rlmlab report
