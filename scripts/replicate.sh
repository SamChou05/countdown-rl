#!/bin/bash
# Run successive seeds on one GPU. Rerun the same command after an interruption.
set -euo pipefail
cd "$(dirname "$0")/.."
config=${1:-configs/main.json}
out=${2:-runs/main}
mkdir -p "$out"
seeds=(7 17 29 43 61)
set --
if [[ -n "${DEADLINE:-}" ]]; then
    set -- --deadline "$DEADLINE"
fi

dirs=()
for seed in "${seeds[@]}"; do
    run="$out/seed-$seed"
    echo "$(date)  $run"
    uv run --locked python -u -m countdown.run "$config" "$run" --seed "$seed" "$@" \
        | tee -a "$out/seed-$seed.log"
    dirs+=("$run")
    uv run --locked python -m countdown.compare "${dirs[@]}" > "$out/summary.tmp"
    mv "$out/summary.tmp" "$out/summary.md"
done
