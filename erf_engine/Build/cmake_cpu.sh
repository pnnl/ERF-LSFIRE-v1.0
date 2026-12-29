#!/bin/bash
# Configure and build erf_exec with the LSFIRE fire engine (CPU, MPI, NetCDF, RRTMGP, Noah-MP), as for the
# coupled runs of the paper.
# Usage: ERF_HOME=<ERF source tree> bash erf_engine/Build/cmake_cpu.sh <build dir> [jobs]
# On Perlmutter, source erf_engine/Build/env_perlmutter_cpu.sh first.
set -e
ENGINE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../FireEngine" && pwd)
BUILD=${1:?usage: ERF_HOME=<ERF source> cmake_cpu.sh <build dir> [jobs]}
JOBS=${2:-16}
ERF_SRC=${ERF_HOME:?set ERF_HOME to the ERF source tree}

cmake -S ${ERF_SRC} -B ${BUILD} \
  -DCMAKE_BUILD_TYPE=Release \
  -DERF_DIM=3 \
  -DERF_ENABLE_MPI=ON \
  -DERF_ENABLE_CUDA=OFF \
  -DERF_ENABLE_NETCDF=ON \
  -DERF_ENABLE_TESTS=OFF \
  -DERF_ENABLE_FIRE=ON \
  -DERF_FIRE_ENGINE_DIRS=${ENGINE} \
  -DERF_ENABLE_RRTMGP=ON \
  -DERF_ENABLE_NOAHMP=ON \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build ${BUILD} --target erf_exec -j ${JOBS}
