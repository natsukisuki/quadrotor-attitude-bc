#!/usr/bin/env bash
# Repeat the same training in a fresh temporary directory, without reading test samples.
set -euo pipefail
unset PYTHONPATH PYTHONHOME
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
out=$(mktemp -d)
echo "Repeat training in $out"
.venv/bin/python -u -m attitude_learning.train --output "$out/train" --checkpoint "$out/weights"
cmp checkpoints/phase3/config.json "$out/weights/config.json"
cmp checkpoints/phase3/best.pt "$out/weights/best.pt"
diff <(cut -d, -f1-5 results/phase3/train/history.csv) <(cut -d, -f1-5 "$out/train/history.csv")
echo 'PASS exact checkpoint, configuration and epoch history (excluding wall time)'
