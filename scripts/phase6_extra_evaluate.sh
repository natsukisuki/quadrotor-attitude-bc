#!/usr/bin/env bash
set -euo pipefail
set -C
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
out=results/phase6_extra
test "$(find "$out/train" -name summary.json |wc -l)" -eq 9
.venv/bin/python -u -m attitude_learning.finetune_eval --workers 3 > "$out/simulation.log" 2>&1
.venv/bin/python -u -m attitude_learning.finetune_stats > "$out/stats.log" 2>&1
.venv/bin/python -u -m attitude_learning.finetune_eval --timing > "$out/timing.log" 2>&1
.venv/bin/python -u -m attitude_learning.finetune_plots > "$out/plots.log" 2>&1
