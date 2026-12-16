#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$repo"
unset PYTHONPATH PYTHONHOME
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
model=${1:-mlp}
action=${2:-multi}
mode=${3:-gui}
case "$action" in
 settle) id=15;; single) id=46;; multi) id=7;; sine) id=203;; random) id=194;; lag) id=168;;
 *) echo '动作可选 settle single multi sine random lag'; exit 2;;
esac
args=()
case "$model" in
 pid) ctrl=pid; weight='官方姿态 PID（入口同时检查基础 MLP，控制仅用 PID）';;
 mlp) ctrl=mlp; weight='checkpoints/phase3/best.pt  第211轮';;
 lstm|lstm25)
  ctrl=lstm; tag=LSTM-10_20261214
  if [[ $model == lstm25 ]]; then tag=LSTM-25_20261216; fi
  weight="checkpoints/phase6_extra/$tag/best.pt"
  args+=(--lstm-checkpoint "$weight");;
 *) echo '模型可选 pid mlp lstm lstm25'; exit 2;;
esac
case "$mode" in
 gui) [[ -n ${DISPLAY:-} ]] && xdpyinfo >/dev/null 2>&1 || { echo '请在图形桌面中启动，或改用 headless'; exit 2; }; args+=(--gui);;
 headless) ;;
 *) echo '模式可选 gui headless'; exit 2;;
esac
out=$(mktemp -d /tmp/attitude-demo.XXXXXXXX)
export MPLCONFIGDIR="$out/mpl"
echo "控制器 $ctrl | $weight | $action #$id | $mode | 240 Hz | $out/run"
exec .venv/bin/python -u -m attitude_learning.closed_loop demo "$out/run" --controller "$ctrl" --episode "$id" "${args[@]}"
