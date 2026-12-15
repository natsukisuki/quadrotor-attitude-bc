#!/usr/bin/env bash
set -euo pipefail
set -C
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
dest=${1:-results/phase6/gui}
timeout 90 .venv/bin/python -u -m attitude_learning.closed_loop demo "$dest" \
    --controller lstm --episode 47 --gui > "$dest.log" 2>&1 &
job=$!
while kill -0 "$job" 2>/dev/null; do
    if window=$(xwininfo -root -tree | grep 'Bullet Physics ExampleBrowser'); then
        echo "$window" > "$dest-window.log"
        break
    fi
    sleep .1
done
result=0
wait "$job" || result=$?
echo "exit=$result" >> "$dest.log"
exit "$result"
