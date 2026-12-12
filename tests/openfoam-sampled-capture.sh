#!/usr/bin/env bash
set -euo pipefail

repo="${1:-/home/repo}"
solver="${2:-DLpimpleFoam_auto}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1

root=$(mktemp -d /tmp/openfoam-sampled-capture.XXXXXX)
for mode in full sampled repeat; do
    case_dir="$root/$mode"
    mkdir "$case_dir"
    cp -a "$repo/auto/tutorials/DLpimpleFoam_auto/graph_shift/joint/." "$case_dir/"
    dictionary="$case_dir/system/MLSamplingDict"
    foamDictionary "$dictionary" -entry warmUpSteps -set 2 > /dev/null
    foamDictionary "$dictionary" -entry burstSteps -set 100 > /dev/null
    if [[ "$mode" != full ]]; then
        foamDictionary "$dictionary" -entry smSampleCellCount -set 8 > /dev/null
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
    if grep -q 'Initializing DL Surrogate Model' "$case_dir/log.solver"; then
        echo "Unexpected surrogate activation during capture" >&2
        exit 1
    fi
done

python - "$root" <<'PY'
from pathlib import Path
import sys

import h5py
import numpy as np

root = Path(sys.argv[1])
with h5py.File(root / "full/ML_data/data.h5") as full, \
     h5py.File(root / "sampled/ML_data/data.h5") as sampled, \
     h5py.File(root / "repeat/ML_data/data.h5") as repeat:
    volumes = full["cell_volumes"][:]
    np.testing.assert_array_equal(sampled["coordinates"][:], full["coordinates"][:])
    np.testing.assert_array_equal(sampled["cell_volumes"][:], volumes)
    owner = sampled["native_owner"][:]
    neighbour = sampled["native_neighbour"][:]
    if (owner.shape != neighbour.shape or not len(owner)
            or min(owner.min(), neighbour.min()) < 0
            or max(owner.max(), neighbour.max()) >= len(volumes)):
        raise ValueError("Invalid native mesh connectivity")
    names = sorted(key for key in full if key.startswith("sample_"))
    if len(names) < 2 or names != sorted(key for key in sampled if key.startswith("sample_")):
        raise ValueError("Missing or mismatched samples")
    for name in names:
        original, subset, again = full[name], sampled[name], repeat[name]
        indices = subset["cell_indices"][:]
        if (len(indices) != 8 or len(np.unique(indices)) != 8
                or indices.min() < 0 or indices.max() >= len(volumes)):
            raise ValueError(f"{name}: invalid cell indices")
        np.testing.assert_array_equal(indices, again["cell_indices"][:])
        for key in original:
            if key == "U_MAX_NORM":
                np.testing.assert_array_equal(original[key][:], subset[key][:])
            else:
                np.testing.assert_allclose(original[key][:][indices], subset[key][:],
                                           rtol=0, atol=0)
                if subset[key].compression != "gzip":
                    raise ValueError(f"{name}/{key}: missing compression")
        for field, attr in (("ddp", "ddpVolumeMean"), ("dpPrev", "dpPrevVolumeMean")):
            np.testing.assert_allclose(subset.attrs[attr],
                                       np.average(original[field][:], weights=volumes),
                                       rtol=1e-12, atol=1e-12)
print(f"Verified sampled rows, pressure means, connectivity and seed for {len(names)} frames.")
PY

cp -a "$root/full" "$root/invalid"
foamDictionary "$root/invalid/system/MLSamplingDict" \
    -entry smSampleCellCount -set 9999999 > /dev/null
if (cd "$root/invalid"; "$solver" -noFunctionObjects > invalid.log 2>&1); then
    echo "Expected oversized sample count to fail" >&2
    exit 1
fi
grep -q 'smSampleCellCount must be between zero and the cell count' "$root/invalid/invalid.log"

cp -a "$root/full" "$root/online"
foamDictionary "$root/online/system/MLSamplingDict" \
    -entry smSampleCellCount -set 8 > /dev/null
foamDictionary "$root/online/system/MLSamplingDict" \
    -entry burstSteps -set 1 > /dev/null
if (cd "$root/online"; "$solver" -noFunctionObjects > online.log 2>&1); then
    echo "Expected sampled in-run training to fail" >&2
    exit 1
fi
grep -q 'Sampled capture is for offline training only' "$root/online/online.log"
echo "Sampled capture tests passed."
