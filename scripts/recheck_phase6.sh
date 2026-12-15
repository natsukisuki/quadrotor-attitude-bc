#!/usr/bin/env bash
# Isolated fresh run using existing data, .venv, MLP weights and prior simulation records.
set -euo pipefail
set -C
src="$(cd "$(dirname "$0")/.." && pwd)"
out=$(mktemp -d)
echo "Phase 6 output $out"
mkdir -p "$out/results/phase6" "$out/checkpoints/phase6"
ln -s "$src"/{.venv,attitude_learning,datasets,gym-pybullet-drones,scripts} "$out/"
ln -s "$src"/results/{phase3,phase4,phase5,phase5_extra} "$out/results/"
ln -s "$src"/checkpoints/{phase3,phase5,phase5_extra} "$out/checkpoints/"
cd "$out"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$out/.cache/matplotlib"
.venv/bin/python -m pytest -q "$src/tests/test_phase6.py"
if [[ ${1:-} == --probe ]]; then
    .venv/bin/python -c 'from attitude_learning.extra_protocol import read_plan; print(len(read_plan()["cases"]))'
    exit
fi
.venv/bin/python -u -m attitude_learning.lstm_run mlp > results/phase6/mlp_offline.log 2>&1
bash scripts/train_phase6.sh 5
bash scripts/run_phase6_group.sh 5
bash scripts/phase6_gui.sh
for h in 25 10; do
    bash scripts/train_phase6.sh "$h"
    bash scripts/run_phase6_group.sh "$h"
done
bash scripts/phase6_finish.sh
