#!/usr/bin/env bash
set -euo pipefail

repo="${1:-/home/repo}"
solver="${2:-DLpimpleFoam_auto}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$repo/auto/packages${PYTHONPATH:+:$PYTHONPATH}"

root=$(mktemp -d /tmp/openfoam-patchwise.XXXXXX)
for mode in capture inference; do
    case_dir="$root/$mode"
    mkdir "$case_dir"
    cp -a "$repo/auto/tutorials/DLpimpleFoam_auto/graph_shift/joint/." "$case_dir/"
    cp "$repo/auto/packages/pressure_SM_patchwise/python_module.example.py" "$case_dir/python_module.py"
    dictionary="$case_dir/system/MLSamplingDict"
    if [[ "$mode" == capture ]]; then
        sed -i 's/^train = False.*/train = True/' "$case_dir/python_module.py"
        foamDictionary "$dictionary" -entry smSamplePreviousPressure -set true > /dev/null
        foamDictionary "$dictionary" -entry burstSteps -set 100 > /dev/null
    else
        foamDictionary "$dictionary" -entry smUseInputPredictorState -set true > /dev/null
        foamDictionary "$dictionary" -entry smInferenceStartTime -set 0.02 > /dev/null
    fi
    (cd "$case_dir"; blockMesh > log.blockMesh 2>&1)
done

(cd "$root/capture"; "$solver" -noFunctionObjects > log.solver 2>&1)
python -m pressure_SM_patchwise._3D.capture --data-file "$root/capture/ML_data/data.h5" \
    --case "$root/capture" --output-dir "$root/patch_capture" --patches 4
python -m pressure_SM_patchwise._3D.training --capture "$root/patch_capture/stencils.h5" \
    --manifest "$root/patch_capture/capture.json" --graph "$root/patch_capture/mesh_graph.npz" \
    --output "$root/fit.npz" --first-frame 1 --validation-frames 2 --patches 3 --epochs 1
python - "$root" <<'PY'
import hashlib
from pathlib import Path
import sys

import h5py
import numpy as np

root = Path(sys.argv[1])
with h5py.File(root / 'capture/ML_data/data.h5') as data:
    centres = np.ascontiguousarray(data['coordinates'][:], dtype=np.float64)
np.savez(root / 'base.npz', mesh_sha256=hashlib.sha256(centres.tobytes()).hexdigest(),
         pressure_target='ddp', velocity_target='dU', fixed_p=.5, fixed_u=1.)
PY
python -m pressure_SM_patchwise._3D.export --fit "$root/fit.npz" --base "$root/base.npz" \
    --graph "$root/patch_capture/mesh_graph.npz" --output "$root/inference/patch_model.npz" \
    --ordering shuffled
cp "$root/patch_capture/mesh_graph.npz" "$root/inference/mesh_graph.npz"

(cd "$root/inference"; "$solver" -noFunctionObjects > log.solver 2>&1)
grep -q '^End' "$root/inference/log.solver"
grep -q '^\[PATCH PARTITION\]' "$root/inference/log.solver"
grep -q '^\[QUIET SKIP\] evaluated=' "$root/inference/log.solver"
echo "Patchwise OpenFOAM smoke passed: $root"