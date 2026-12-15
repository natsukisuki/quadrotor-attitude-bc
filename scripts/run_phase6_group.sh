#!/usr/bin/env bash
set -euo pipefail
set -C
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
h=$1
dst=results/phase6
.venv/bin/python -u -m attitude_learning.lstm_run smoke "$h" > "$dst/smoke$h.log" 2>&1
pids=()
for seed in 20261214 20261215 20261216; do
    key="LSTM-${h}_$seed"
    .venv/bin/python -u -m attitude_learning.lstm_run run "$key" > "$dst/$key.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
