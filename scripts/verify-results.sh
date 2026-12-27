#!/bin/bash
# Check archived main and follow-up tables using the completed local run folders.
# This is an integrity check of saved data. It never starts training.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 UV_OFFLINE=1
if [[ ! -d runs/main || ! -d runs/mixture || ! -d runs/holdout ]]; then
    echo "This check needs the local main and follow-up runs. For a fresh checkout, use uv run pytest." >&2
    exit 1
fi
local_python() {
    uv run --locked python "$@"
}
main=(runs/main/seed-*/)
audit=$(mktemp -d runs/audit-XXXXXXXX)
echo "Regenerating reports under $audit"
local_python -m countdown.evidence --training --out "$audit" "${main[@]}"
local_python -m countdown.compare "${main[@]}" > "$audit/summary.md"
local_python -m countdown.outcomes "$audit"
local_python -m countdown.targets --report-only "${main[@]}" > "$audit/targets.md"
local_python -m countdown.continued --report-only "${main[@]}" > "$audit/continued.md"
local_python -m countdown.mixture_report --training "${main[@]}" > "$audit/mixture.md"
local_python -m countdown.sampling --report-only "${main[@]}" > "$audit/sampling.md"
local_python -m countdown.holdout --report-only runs/mixture/seed-*/ > "$audit/holdout.md"
for file in puzzles.csv summary.md outcomes.md outcomes.svg targets.md continued.md mixture.md sampling.md holdout.md; do
    cmp "docs/results/$file" "$audit/$file"
    echo "Matched $file"
done
# Wall time varies even between identical runs on the same device.
local_python - "$audit/training.csv" <<'PY'
import csv
import sys


def counts(path):
    with open(path) as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row.pop("seconds")
    return rows


if counts(sys.argv[1]) != counts("docs/results/training.csv"):
    raise SystemExit("Training counts differ")
print("Matched training.csv excluding wall time")
PY
