#!/usr/bin/env bash
set -euo pipefail

backend=${1:-auto}
if [[ "$backend" == auto ]]; then
    backend=cpu
    if info=$(nvidia-smi --version 2>/dev/null) && echo "$info" | awk '/CUDA Version/ { if ($NF ~ /^[0-9]+\.[0-9]+$/ && $NF + 0 >= 13.2) found=1 } END { exit !found }'; then
        backend=cuda
    fi
    echo "Detected $backend; override with just sync cpu or just sync cuda."
fi
case "$backend" in cpu|cuda) ;; *) echo "Usage: just sync [auto|cpu|cuda]" >&2; exit 2 ;; esac
uv sync --all-packages --extra "$backend"
