#!/usr/bin/env bash
# Run on the 20-logical-CPU i5 host. Each trainer uses two independent physical cores.
set -euo pipefail
set -C
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
out=results/phase6_extra
mkdir -p "$out/train"
if [[ ! -s "$out/lock.json" ]]; then
    .venv/bin/python -u -m attitude_learning.finetune preflight > "$out/preflight.log" 2>&1
fi
fit_window() {
    local name="LSTM-${1}_${2}" cores="$3"
    [[ -s "$out/train/$name/summary.json" ]] && return 0
    (date -Is
     GOMP_CPU_AFFINITY="${cores/,/ }" OMP_PROC_BIND=true taskset -c "$cores" \
       .venv/bin/python -u -m attitude_learning.finetune "$name"
     date -Is) >> "$out/train/$name.log" 2>&1
}
pids=()
for i in 0 1 2; do
    fit_window 25 "$((20261214+i))" "$((i*4)),$((i*4+2))" &
    pids+=("$!")
    fit_window 10 "$((20261214+i))" "$((12+i*2)),$((13+i*2))" &
    pids+=("$!")
done
(for s in 20261214 20261215 20261216; do fit_window 5 "$s" "18,19"; done) &
pids+=("$!")
status=0
for j in "${pids[@]}"; do wait "$j" || status=1; done
exit "$status"
