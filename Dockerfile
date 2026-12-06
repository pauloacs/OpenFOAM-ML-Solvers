FROM opencfd/openfoam-default:2512

ENV DEBIAN_FRONTEND=noninteractive \
    CONDA_DIR=/opt/conda \
    PATH=/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake flex bison git \
        libfftw3-dev libfl-dev libhdf5-openmpi-dev libncurses-dev \
        libopenmpi-dev libptscotch-dev libreadline-dev libscotch-dev \
        libxt-dev openmpi-bin wget zlib1g-dev \
    && apt-get clean

RUN source /usr/lib/openfoam/openfoam2512/etc/bashrc \
    && test -f "${FOAM_LIBBIN}/libfiniteVolume.so" \
    && test -x "${FOAM_APPBIN}/blockMesh"

COPY env_311.yml /tmp/environment.yml
RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-py38_4.12.0-Linux-x86_64.sh -O /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p "${CONDA_DIR}" \
    && rm /tmp/miniconda.sh \
    && conda env create -f /tmp/environment.yml \
    && rm /tmp/environment.yml \
    && conda clean -afy \
    && CC=/usr/bin/mpicc.openmpi MPICC=/usr/bin/mpicc.openmpi \
        MPILD=/usr/bin/mpicc.openmpi MPI4PY_BUILD_MPICC=/usr/bin/mpicc.openmpi \
        MPI4PY_BUILD_MPILD=/usr/bin/mpicc.openmpi LDSHARED='/usr/bin/mpicc.openmpi -shared' \
        "${CONDA_DIR}/envs/python311_solver/bin/pip" install --no-cache-dir --no-binary mpi4py mpi4py==4.1.1 \
    && /usr/bin/mpirun.openmpi --allow-run-as-root --oversubscribe -n 2 \
        "${CONDA_DIR}/envs/python311_solver/bin/python" -c \
        'from mpi4py import MPI; assert MPI.COMM_WORLD.Get_size() == 2; assert "Open MPI" in MPI.Get_library_version()'

COPY . /home/repo
COPY entrypoint_311.sh /usr/local/bin/dlpisofoam-entrypoint
RUN sed -i 's/\r$//' /usr/local/bin/dlpisofoam-entrypoint /home/repo/prep_env311.sh \
    && chmod +x /usr/local/bin/dlpisofoam-entrypoint \
    && mkdir -p /opt/foam-mpi/bin \
    && ln -s /usr/bin/mpirun.openmpi /opt/foam-mpi/bin/mpirun \
    && ln -s /usr/bin/mpiexec.openmpi /opt/foam-mpi/bin/mpiexec \
    && ln -s /usr/bin/mpicc.openmpi /opt/foam-mpi/bin/mpicc \
    && /opt/conda/envs/python311_solver/bin/python -m pip install --no-cache-dir '/home/repo[mesh_graph]'

RUN source /usr/lib/openfoam/openfoam2512/etc/bashrc \
    && source /home/repo/prep_env311.sh \
    && export FOAM_USER_APPBIN="${FOAM_APPBIN}" \
    && for solver in \
        classical/source/DLpisoFoam \
        classical/source/DLpisoFoam_2d \
        classical/source/DLbuoyantPimpleFoam \
        auto/source/DLpimpleFoam_auto \
        auto/source/DLpisoFoam_auto \
        auto/source/DLbuoyantPimpleFoam_auto \
        auto/source/DLpimpleFoam_oracle \
        auto/source/DLpisoFoam_oracle; do \
        echo "Building ${solver}" \
        && (cd "/home/repo/${solver}" && wclean && wmake) || exit 1; \
    done

WORKDIR /home/repo
ENTRYPOINT ["/usr/local/bin/dlpisofoam-entrypoint"]
CMD ["bash"]
