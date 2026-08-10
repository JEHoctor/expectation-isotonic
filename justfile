default: help

# List available recipes
help:
    @just --list

# Sync the environment for all workspace packages (incl. dev/notebooks)
sync:
    uv sync --all-packages

# Run the test suite (offline; deselects tests marked "network")
test:
    uv run pytest -vv --cov=src/ --cov=dev/src/ --cov-report=term tests/ dev/tests/

# Run tests marked "network" (downloads data from HuggingFace/GitHub)
test-network:
    uv run pytest -vv -m network --cov=dev/src/ --cov-report=term dev/tests/

# Lint with ruff
lint:
    uv run ruff check .

# Fix lints with ruff
lint-fix:
    uv run ruff check --fix .

# Format with ruff
fmt:
    uv run ruff format .

# Check formatting without writing changes
fmt-check:
    uv run ruff format --check .

# Type-check with ty
ty:
    uv run ty check src/ dev/src/ tests/ dev/tests/ notebooks/

# Type-check with mypy
mypy:
    uv run mypy src/ dev/src/ tests/ dev/tests/
    uv run nbqa mypy notebooks/

# Run both type checkers
typecheck: ty mypy

# Run everything CI-style: lint, formatting, both type checkers, tests
check: lint fmt-check typecheck test
