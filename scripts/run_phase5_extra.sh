#!/usr/bin/env bash
# Rebuild supplemental results in an isolated directory, reading only prior inputs.
set -euo pipefail
set -C
unset PYTHONPATH PYTHONHOME
src="$(cd "$(dirname "$0")/.." && pwd)"
out=$(mktemp -d)
echo "Output directory $out"
mkdir -p "$out/results/phase5_extra" "$out/checkpoints/phase5_extra"
ln -s "$src"/{.venv,attitude_learning,datasets,gym-pybullet-drones} "$out/"
ln -s "$src"/results/{phase3,phase4,phase5} "$out/results/"
ln -s "$src"/checkpoints/{phase3,phase5} "$out/checkpoints/"
cd "$out"
export MPLBACKEND=Agg MPLCONFIGDIR="$out/.cache/matplotlib"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
root=results/phase5_extra
run_module() {
    local module="$1" log="$2"
    shift 2
    .venv/bin/python -u -m "attitude_learning.$module" "$@" > "$root/$log.log" 2>&1
}
if [[ ${1:-} == --probe ]]; then
    cp "$src/$root/training_rule.json" "$root/"
    run_module extra_protocol protocol
    cmp "$root/protocol.json" "$src/$root/protocol.json"
    .venv/bin/python -m pytest -qs "$src/tests/test_extra.py" > "$root/probe.log" 2>&1
    tail -1 "$root/probe.log"
    exit
fi
run_module extra_train train --workers 6
run_module extra_protocol protocol
.venv/bin/python -m pytest -qs "$src/tests/test_extra.py" > "$root/probe.log" 2>&1
run_module extra_run old --stage old
run_module extra_run new --stage primary
run_module extra_score score_primary primary
run_module extra_audit audit_old old
run_module extra_audit audit_new new
run_module extra_noise noise
if grep -q '"extend": true' "$root/decision.json"; then
    run_module extra_run secondary --stage secondary
    run_module extra_audit audit_secondary secondary
fi
run_module extra_score score_all all
run_module extra_plots plots
run_module extra_boundaries boundaries
echo "Finished $out"
