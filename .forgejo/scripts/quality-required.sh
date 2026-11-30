#!/usr/bin/env bash
# Print whether the complete base-to-head diff requires the quality checks.
set -euo pipefail

changes=$(mktemp)
trap 'rm -f "$changes"' EXIT
git diff --no-renames --name-only -z "$1...$2" -- > "$changes"

while IFS= read -r -d '' path; do
    case "$path" in
        .forgejo/workflows/quality.yaml|.forgejo/scripts/quality-required.sh|.python-version|pyproject.toml|uv.lock|src/*|dev/*|tests/*|notebooks/*)
            printf 'true\n'
            exit 0
            ;;
    esac
done < "$changes"
printf 'false\n'
