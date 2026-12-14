#!/usr/bin/env bash
# Run one unmodified official example. Keep each invocation's evidence separate.
set -eu -o pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
    headless) gui=false ;;
    gui) gui=true ;;
    *) echo "Usage: bash scripts/run_phase1_pid.sh headless|gui [new-output-dir]" >&2; exit 2 ;;
esac
unset PYTHONPATH PYTHONHOME
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
out=${2:-results/phase1/$1-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$(dirname "$out")" "$MPLCONFIGDIR"
mkdir "$out"
echo "Output: $out"
cmd=(.venv/bin/python -u gym-pybullet-drones/gym_pybullet_drones/examples/pid.py
     --drone cf2x --num_drones 1 --physics pyb --gui "$gui" --plot false
     --simulation_freq_hz 240 --control_freq_hz 48 --duration_sec 3 --output_folder "$out")
rc=0
{
    date -Is
    printf 'DISPLAY=%s\n' "${DISPLAY:-}"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    timeout 60s "${cmd[@]}" || rc=$?
    echo "exit_code=$rc"
} > "$out/run.log" 2>&1
tail -n 6 "$out/run.log"
if ((rc != 0)); then exit "$rc"; fi
.venv/bin/python scripts/verify_pid_log.py "$out" 2>&1 | tee "$out/verification.log"
