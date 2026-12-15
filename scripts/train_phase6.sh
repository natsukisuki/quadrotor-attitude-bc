#!/usr/bin/env bash
set -euo pipefail
set -C
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
mkdir -p results/phase6/train
length=$1
if [[ "$length" != 5 ]]; then test -f results/phase6/smoke/PASS; fi
jobs=()
for n in 0 1 2; do
    seed=$((20261214+n))
    key=LSTM-${length}_$seed
    log=results/phase6/train/$key.log
    [[ -s results/phase6/train/$key/summary.json ]] && continue
    cpus=("$((4*n)),$((4*n+2))")
    if [[ "$length" == 10 ]]; then cpus=("$((12+2*n)),$((13+2*n))"); fi
    (date -Is; taskset -c "${cpus[0]}" .venv/bin/python -u -m attitude_learning.lstm_train "$length" "$seed"; date -Is) > "$log" 2>&1 &
    jobs+=("$!")
done
result=0
for j in "${jobs[@]}"; do wait "$j" || result=1; done
exit "$result"
