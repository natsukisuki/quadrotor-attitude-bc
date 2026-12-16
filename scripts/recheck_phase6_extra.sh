#!/usr/bin/env bash
# Use links to frozen inputs, writing only new output paths.
set -euo pipefail
set -C
src=$(cd "$(dirname "$0")/.." && pwd)
out=$(mktemp -d)
echo "Output $out"
mkdir -p "$out/results/phase6_extra" "$out/checkpoints/phase6_extra"
ln -s "$src"/{.venv,attitude_learning,datasets,gym-pybullet-drones,scripts} "$out/"
ln -s "$src"/results/{phase3,phase4,phase5,phase5_extra,phase6} "$out/results/"
ln -s "$src"/checkpoints/{phase3,phase5,phase5_extra,phase6} "$out/checkpoints/"
cd "$out"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$out/.cache/matplotlib"
.venv/bin/python -u -m attitude_learning.finetune preflight > results/phase6_extra/preflight.log 2>&1
.venv/bin/python -u -m attitude_learning.finetune_eval --verify > results/phase6_extra/verify.log 2>&1
if [[ ${1:-} == --probe ]]; then
    cmp results/phase6_extra/initial.json "$src/results/phase6_extra/initial.json"
    cmp results/phase6_extra/protocol.json "$src/results/phase6_extra/protocol.json"
    echo "PASS original checkpoints, protocol and initial losses"
    exit
fi
bash scripts/finetune_phase6.sh
bash scripts/phase6_extra_evaluate.sh
