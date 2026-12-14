#!/usr/bin/env bash
# Run both controllers in separate GUI processes and capture X11 window evidence.
set -euo pipefail
set -C
unset PYTHONPATH PYTHONHOME
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
root=${1:-results/phase4}
mkdir -p "$root"
for name in pid mlp; do
    dst="$root/gui_$name"
    timeout 60 .venv/bin/python -u -m attitude_learning.closed_loop demo "$dst" \
        --controller "$name" --episode 47 --gui > "$dst.log" 2>&1 &
    job=$!
    while kill -0 "$job" 2>/dev/null; do
        if window=$(xwininfo -root -tree | grep 'Bullet Physics ExampleBrowser'); then
            echo "$window" > "$dst-window.log"
            break
        fi
        sleep .2
    done
    result=0
    wait "$job" || result=$?
    echo "exit=$result" >> "$dst.log"
    if ((result)); then exit "$result"; fi
done
