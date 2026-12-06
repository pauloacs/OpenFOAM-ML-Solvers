#!/bin/bash
set -euo pipefail

image="${1:-dlpisofoam:v2512}"

docker run --rm --network none "$image" bash -c "$(cat <<'CONTAINER'
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1

for case_path in \
    DLpimpleFoam_auto/graph_shift/pressure_only \
    DLpimpleFoam_auto/graph_shift/joint \
    DLpimpleFoam_auto/gridded_shift/pressure_only \
    DLpimpleFoam_oracle/pressure_only; do
    echo "Testing $case_path"
    case_dir=$(mktemp -d /tmp/openfoam-integration.XXXXXX)
    cp -a "/home/repo/auto/tutorials/$case_path/." "$case_dir/"
    cd "$case_dir"
    bash Allrun
    if [[ "$case_path" == DLpimpleFoam_auto/* ]]; then
        test -d ML_data
        grep -q "DL pressure prediction" log.solver
    else
        grep -q "ORACLE COST" log.solver
    fi
done

echo "Testing trained graph-model restart"
case_dir=$(mktemp -d /tmp/openfoam-restart.XXXXXX)
cp -a /home/repo/auto/tutorials/DLpisoFoam_auto/graph_shift/pressure_only/. "$case_dir/"
cd "$case_dir"
bash Allrun
test -f ML_data/graph_weights.h5
foamDictionary system/controlDict -entry startFrom -set latestTime
foamDictionary system/controlDict -entry endTime -set 0.07
sed -i 's/^train = True$/train = False/' python_module.py
grep -q '^train = False$' python_module.py
DLpisoFoam_auto > log.restart 2>&1 || {
    tail -n 60 log.restart >&2
    exit 1
}
grep -q 'Time = 0.065' log.restart
grep -q 'DL pressure prediction' log.restart
grep -q '^End' log.restart

echo "Testing parallel graph-model rejection"
cat > system/decomposeParDict <<'DECOMPOSE'
FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object decomposeParDict;
}
numberOfSubdomains 2;
method scotch;
DECOMPOSE
decomposePar -latestTime > log.decompose 2>&1 || {
    tail -n 60 log.decompose >&2
    exit 1
}
status=0
timeout 90s mpirun --allow-run-as-root --oversubscribe -n 2 \
    DLpisoFoam_auto -parallel > log.parallel 2>&1 || status=$?
if [[ "$status" -eq 0 || "$status" -eq 124 ]] ||
    ! grep -q 'Graph prototype currently requires a serial OpenFOAM case' log.parallel; then
    echo "Unexpected graph parallel result: $status" >&2
    tail -n 60 log.parallel >&2
    exit 1
fi
echo "OpenFOAM integration tests passed."
CONTAINER
)"
