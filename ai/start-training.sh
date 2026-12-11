#!/bin/sh
# Runs the 4-player training loop (resumable: rerun this script to continue).
# Prefer start-training.ps1, which detaches the loop from the launching session; see it for
# what runs/v4 is. The runs folder is next to this script, or $1.
cd "$(dirname "$0")"
RUNS="${1:-$PWD/runs}"
PY="$PWD/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY="$RUNS/../.venv/Scripts/python.exe"
mkdir -p "$RUNS/v4"
[ -f "$RUNS/v4/it000-init.json" ] || "$PY" widen.py "$RUNS/v3/weights/it010.json" "$RUNS/v4/it000-init.json" --hidden 512 --blocks 4 || exit 1
"$PY" loop.py --run "$RUNS/v4" --iters 300 --init-weights "$RUNS/v4/it000-init.json" --hidden 512 --blocks 4 \
	--c 0.5 --window 10 --epochs 1.5 --max-regress 0.01 --eval-games 300 --gpu --threads 15 \
	--anchors "az:w=$RUNS/v2/weights/it050.json,sims=200" \
	--prior-data $(for i in $(seq 1 10); do printf "$RUNS/v3/data/it%03d " $i; done) >> "$RUNS/v4/stdout.txt" 2>&1
echo "loop exited with $?"
