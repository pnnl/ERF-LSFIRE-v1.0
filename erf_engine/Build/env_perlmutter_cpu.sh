#!/bin/bash
# Module environment for building/running ERF + LSFIRE (CPU) on Perlmutter.
# Usage: source Build/env_perlmutter_cpu.sh
#
# cpe/24.07 gives a self-consistent set (gcc 13.2, cray-mpich 8.1.30, cray-libsci 24.07.0,
# craype 2.7.32); mixing these with the libsci of a newer cpe links two MPI libraries into
# one binary.

module unload gpu cudatoolkit craype-accel-nvidia80 cray-libsci_acc 2>/dev/null
module load cpu
module load cpe/24.07
module load craype/2.7.32
module load gcc-native/13.2
module load cray-mpich/8.1.30
module load cray-libsci/24.07.0
module load cray-hdf5-parallel/1.14.3.1
module load cray-netcdf-hdf5parallel/4.9.0.13
module load cray-parallel-netcdf/1.12.3.13
module load cray-fftw/3.3.10.8
module load cmake/3.30.2 2>/dev/null || true

# Non-default PE versions: make the runtime loader pick them over /opt/cray/pe/lib64 defaults
export LD_LIBRARY_PATH=${CRAY_LD_LIBRARY_PATH}:${LD_LIBRARY_PATH}
