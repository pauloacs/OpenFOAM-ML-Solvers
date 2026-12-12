#!/usr/bin/env bash
set -euo pipefail

repo="${1:-/home/repo}"
solver="${2:-DLpimpleFoam_auto}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1

root=$(mktemp -d /tmp/openfoam-previous-pressure.XXXXXX)
for mode in default previous; do
    case_dir="$root/$mode"
    mkdir "$case_dir"
    cp -a "$repo/auto/tutorials/DLpimpleFoam_auto/graph_shift/joint/." "$case_dir/"
    if [[ "$mode" == previous ]]; then
        foamDictionary "$case_dir/system/MLSamplingDict" \
            -entry smSamplePreviousPressure -set true > /dev/null
    fi
    (
        cd "$case_dir"
        SOLVER="$solver" bash Allrun > console.log 2>&1 || {
            tail -n 60 console.log >&2
            exit 1
        }
    )
    grep -q '^End' "$case_dir/log.solver"
done
if grep -q 'previous-pressure sampling predictor' "$root/default/log.solver"; then
    echo "Unexpected previous-pressure capture in default mode" >&2
    exit 1
fi
grep -q 'previous-pressure sampling predictor' "$root/previous/log.solver"

python - "$root" <<'PY'
from pathlib import Path
import re
import sys

def residuals(path):
    parts = re.split(r"(?m)^Time = ([\d.eE+-]+)\s*$", path.read_text())
    values = []
    for time, body in zip(parts[1::2], parts[2::2]):
        match = re.search(r"Solving for Ux, Initial residual = ([^,]+)", body)
        if not match:
            raise ValueError(f"{path}: missing first momentum predictor at {time}")
        values.append((time, float(match.group(1))))
    return values

root = Path(sys.argv[1])
default = residuals(root / "default/log.solver")
previous = residuals(root / "previous/log.solver")
if len(default) < 2 or [x[0] for x in default] != [x[0] for x in previous]:
    raise ValueError("Unexpected or unmatched smoke-test time grids")
if default[0][1] != previous[0][1] or default[1][1] == previous[1][1]:
    raise ValueError("Previous-pressure option did not change the expected predictor")
PY

cp -a "$root/previous" "$root/invalid"
sed -i 's/^train = True$/train = False/' "$root/invalid/python_module.py"
if (cd "$root/invalid"; "$solver" -noFunctionObjects > invalid.log 2>&1); then
    echo "Expected inference-mode validation failure" >&2
    exit 1
fi
grep -q 'smSamplePreviousPressure requires train=True' "$root/invalid/invalid.log"
echo "Previous-pressure capture tests passed."
