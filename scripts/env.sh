#!/usr/bin/env bash
export GPUFREE_MUSA_LAB="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export GPUFREE_REFERENCE_LAB="${GPUFREE_REFERENCE_LAB:-$GPUFREE_MUSA_LAB/reference}"
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export PATH="$GPUFREE_MUSA_LAB/.venv/bin:$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$GPUFREE_MUSA_LAB/sysroot/usr/lib/x86_64-linux-gnu:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$GPUFREE_MUSA_LAB/sources/mujoco_warp_musa_c:$GPUFREE_MUSA_LAB/sources/mujoco_warp_musa_c/dependencies/mujoco-musa/dependencies/axinfra:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export LP_NUM_THREADS=4
export MUJOCO_GL=osmesa

export PYTHONFAULTHANDLER=1
