#!/bin/bash

# OpenFOAM reads shell positional arguments while initializing its environment.
requested_command=("$@")
set --
source /usr/lib/openfoam/openfoam2512/etc/bashrc
foam_status=$?
set -- "${requested_command[@]}"
unset requested_command
if [ "$foam_status" -ne 0 ]; then
    echo "Failed to initialize OpenFOAM v2512." >&2
    exit "$foam_status"
fi

set -e
source /opt/conda/etc/profile.d/conda.sh
conda activate python311_solver
source /home/repo/prep_env311.sh
export FOAM_USER_APPBIN="$FOAM_APPBIN"
export PATH="/opt/foam-mpi/bin:$PATH"

exec "$@"
