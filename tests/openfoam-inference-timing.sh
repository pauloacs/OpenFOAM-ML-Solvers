#!/usr/bin/env bash
set -euo pipefail

repo="${1:-/home/repo}"
solver="${2:-DLpimpleFoam_auto}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1

root=$(mktemp -d /tmp/openfoam-inference-timing.XXXXXX)
for mode in default post; do
    case_dir="$root/$mode"
    mkdir "$case_dir"
    cp -a "$repo/auto/tutorials/DLpimpleFoam_auto/graph_shift/joint/." "$case_dir/"
    cat > "$case_dir/python_module.py" <<'PY'
import numpy as np

train = False
var_to_predict = "ddp"
predict_dU_output = True
add_dUStar_input = True
verbose = False

def init_func(*args):
    return 0

def py_func(array, velocity_scale, simulation_time):
    result = np.zeros((array.shape[0], 4), dtype=np.float64)
    result[:, 1:] = array[:, 11:14]
    return result
PY
    dictionary="$case_dir/system/MLSamplingDict"
    foamDictionary "$dictionary" -entry smUseInputPredictorState -set true > /dev/null
    foamDictionary "$dictionary" -entry smInferenceStartTime -set 0.02 > /dev/null
    if [[ "$mode" == post ]]; then
        foamDictionary "$dictionary" -entry smPostUEqnExtrapolation -set true > /dev/null
    fi
    (
        cd "$case_dir"
        blockMesh > log.blockMesh 2>&1
        "$solver" -noFunctionObjects > log.solver 2>&1 || {
            tail -n 60 log.solver >&2
            exit 1
        }
    )
    grep -q '^End' "$case_dir/log.solver"
done

python - "$root" <<'PY'
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
logs = []
for mode in ("default", "post"):
    text = (root / mode / "log.solver").read_text()
    parts = re.split(r"(?m)^Time = ([\d.eE+-]+)\s*$", text)
    rows = []
    for time, body in zip(parts[1::2], parts[2::2]):
        match = re.search(r"Solving for Ux, Initial residual = ([^,]+)", body)
        if not match:
            raise ValueError(f"{mode}: no momentum predictor at {time}")
        calls = body.count(">>> Calling python function <<<")
        expected = 0 if float(time) <= 0.02 else 1
        if calls != expected:
            raise ValueError(f"{mode}: {calls} prediction calls at {time}, expected {expected}")
        rows.append((time, float(match.group(1))))
    logs.append(rows)
if len(logs[0]) < 5 or [r[0] for r in logs[0]] != [r[0] for r in logs[1]]:
    raise ValueError("Incomplete or unmatched inference time grids")
if logs[0][:4] != logs[1][:4] or logs[0][4][1] == logs[1][4][1]:
    raise ValueError("Post-UEqn option changed the wrong momentum predictor")
PY

cp -a "$root/post" "$root/invalid"
sed -i 's/^train = False$/train = True/' "$root/invalid/python_module.py"
if (cd "$root/invalid"; "$solver" -noFunctionObjects > invalid.log 2>&1); then
    echo "Expected post-UEqn option to reject training mode" >&2
    exit 1
fi
grep -q 'smPostUEqnExtrapolation requires a PIMPLE ddp inference predictor' \
    "$root/invalid/invalid.log"
echo "Delayed inference and post-UEqn tests passed."
