#!/usr/bin/env bash
# Run after all nine training jobs, formal runs and the GUI demonstration.
set -euo pipefail
set -C
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
out=results/phase6
for h in archive 5 10 25; do
    .venv/bin/python -u -m attitude_learning.lstm_score "$h" >> "$out/score_$h.log" 2>&1
done
for action in combine serial; do
    .venv/bin/python -u -m attitude_learning.lstm_score "$action" > "$out/$action.log" 2>&1
done
.venv/bin/python -u -m attitude_learning.lstm_live > "$out/live.log" 2>&1
.venv/bin/python -u -m attitude_learning.lstm_details > "$out/details.log" 2>&1
.venv/bin/python -u -m attitude_learning.lstm_plots > "$out/plots.log" 2>&1
