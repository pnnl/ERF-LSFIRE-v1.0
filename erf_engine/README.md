# erf_engine: the ERF fire-engine adapter of LSFIRE

This directory couples LSFIRE to the ERF atmospheric model through ERF's fire-engine interface.

| Path | Content |
|---|---|
| `FireEngine/` | The adapter (`ERF_FireLSFIRE.*`, fuel and ignition readers) and the build integration (`ERFFireEngine.cmake` for CMake, `Make.package` for GNU make). |
| `Exec/RegTests/LSFIRE/` | Small coupled test decks (constant wind, atmospheric wind, heat feedback). |
| `Build/` | Perlmutter module environment and a CMake configure-and-build script. |

The LSFIRE core (`include/`, `src/` at the top of this repository) is compiled into ERF's library with
ERF's own AMReX. `ERFFireEngine.cmake` and `Make.package` find it two directories above `FireEngine/`,
so `FireEngine/` must stay at `erf_engine/FireEngine` inside this repository.

## Build (Perlmutter, CPU)

```
source erf_engine/Build/env_perlmutter_cpu.sh
ERF_HOME=<ERF source tree> bash erf_engine/Build/cmake_cpu.sh <build dir> [jobs]
```

On other systems, configure ERF with

```
cmake -S <ERF source tree> -B <build dir> -DERF_ENABLE_FIRE=ON \
      -DERF_FIRE_ENGINE_DIRS=<this repository>/erf_engine/FireEngine [other ERF options]
```

The coupled runs of the paper used `-DCMAKE_BUILD_TYPE=Release -DERF_ENABLE_MPI=ON -DERF_ENABLE_NETCDF=ON
-DERF_ENABLE_RRTMGP=ON -DERF_ENABLE_NOAHMP=ON` (see `Build/cmake_cpu.sh`).

`LSFIRE_API_VERSION` (`include/LSFIRE_API.H`) is the version of the interface the adapter uses
(`include/LSFIRE_API.H` and `src/Core/FireHierarchy.H`); the adapter checks it at compile time.
