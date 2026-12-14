#!/usr/bin/env bash
# Re-run the full matched protocol without changing the archived run or weights.
set -euo pipefail
unset PYTHONPATH PYTHONHOME
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
out=$(mktemp -d)
echo "Replicate $out"
.venv/bin/python -u -m attitude_learning.closed_loop formal "$out/formal" > "$out/formal.log" 2>&1
.venv/bin/python -m attitude_learning.closed_metrics "$out"
.venv/bin/python -m attitude_learning.closed_analysis "$out" > "$out/analysis.log"
.venv/bin/python - "$out" <<'PY'
import numpy as np
from pathlib import Path
import sys
src, dst = Path("results/phase4"), Path(sys.argv[1])
paths = list((src/"formal").glob("*.npz"))
assert len(paths) == len(list((dst/"formal").glob("*.npz"))) == 62
for path in paths:
    with np.load(path) as a, np.load(dst/"formal"/path.name) as b:
        assert a.files == b.files
        for k in a.files:
            if not k.endswith("_us"):
                np.testing.assert_array_equal(a[k], b[k])
for path in (src/"metrics").iterdir():
    if path.name != "timing.json":
        assert path.read_bytes() == (dst/"metrics"/path.name).read_bytes(), path
print("PASS 62 repeated simulations, all sample arrays and metrics identical except timings")
PY
