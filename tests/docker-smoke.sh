#!/bin/bash
set -euo pipefail

image="${1:-dlpisofoam:v2512}"

docker run --rm --network none "$image" bash -c '
    set -euo pipefail
    test "$WM_PROJECT_VERSION" = v2512
    test "$(command -v mpirun)" = /opt/foam-mpi/bin/mpirun
    for solver in DLpisoFoam DLpisoFoam_2D DLbuoyantPimpleFoam \
        DLpimpleFoam_auto DLpisoFoam_auto DLbuoyantPimpleFoam_auto \
        DLpimpleFoam_oracle DLpisoFoam_oracle; do
        command -v "$solver"
        "$solver" -help >/dev/null
    done
    python -c "import numpy, foamlib, tensorflow, pressure_SM, pressure_SM_mesh_graph"
    mpirun --allow-run-as-root --oversubscribe -n 2 python -c \
        "from mpi4py import MPI; assert MPI.COMM_WORLD.Get_size() == 2; assert \"Open MPI\" in MPI.Get_library_version()"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
    cp -a /home/repo/auto/tutorials/DLpisoFoam_auto/graph_shift/pressure_only /tmp/dlpisofoam-smoke
    cd /tmp/dlpisofoam-smoke
    bash Allrun
    test -f ML_data/graph_weights.h5
    grep -q "DL pressure prediction" log.solver
'
