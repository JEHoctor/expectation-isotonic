default: help

# List available recipes
help:
    @just --list

# Sync the environment for all workspace packages (incl. dev/notebooks)
sync backend="auto":
    #!/usr/bin/env bash
    backend="{{backend}}"
    if [[ "$backend" == auto ]]; then
        backend=cpu
        if info=$(nvidia-smi --version 2>/dev/null) && echo "$info" | awk '/CUDA Version/ { if ($NF ~ /^[0-9]+\.[0-9]+$/ && $NF + 0 >= 13.2) found=1 } END { exit !found }'; then
            backend=cuda
        fi
        echo "Detected $backend; override with just sync cpu or just sync cuda."
    fi
    case "$backend" in cpu|cuda) ;; *) echo "Usage: just sync [auto|cpu|cuda]" >&2; exit 2 ;; esac
    uv sync --all-packages --extra "$backend"

# Run the test suite (offline; deselects tests marked "network")
test:
    uv run --no-sync pytest -vv --cov=src/ --cov=dev/src/ --cov-report=term tests/ dev/tests/

# Run tests marked "network" (downloads data from HuggingFace/GitHub)
test-network:
    uv run --no-sync pytest -vv -m network --cov=dev/src/ --cov-report=term dev/tests/

# Lint with ruff
lint:
    uv run --no-sync ruff check .

# Fix lints with ruff
lint-fix:
    uv run --no-sync ruff check --fix .

# Format with ruff
fmt:
    uv run --no-sync ruff format .

# Check formatting without writing changes
fmt-check:
    uv run --no-sync ruff format --check .

# Type-check with ty
ty:
    uv run --no-sync ty check src/ dev/src/ tests/ dev/tests/ notebooks/

# Type-check with mypy
mypy:
    uv run --no-sync mypy src/ dev/src/ tests/ dev/tests/
    uv run --no-sync nbqa mypy notebooks/

# Run both type checkers
typecheck: ty mypy

# Run everything CI-style: lint, formatting, both type checkers, tests
check: lint fmt-check typecheck test
