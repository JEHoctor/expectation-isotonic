#!/usr/bin/env bash
set -euo pipefail

requested=${1:-auto}
backend=$requested
case "$requested" in
    auto)
        backend=cpu
        info=$(nvidia-smi 2>/dev/null) || info=''
        if [[ $info =~ CUDA[[:space:]]Version:[[:space:]]*([0-9]+)\.([0-9]+) ]]; then
            major=${BASH_REMATCH[1]}
            minor=${BASH_REMATCH[2]}
            if (( 10#$major > 13 || (10#$major == 13 && 10#$minor >= 2) )); then
                backend=cuda
            fi
        fi
        ;;
    cpu|cuda) ;;
    *) echo "Usage: just sync [auto|cpu|cuda]" >&2; exit 2 ;;
esac

echo "Syncing workspace with $backend backend."
uv sync --all-packages --extra "$backend"
if [[ $requested == auto ]]; then
    echo "Detected $backend. To override, run: just sync cpu or just sync cuda"
fi
