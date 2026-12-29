# LSFIRE

LSFIRE is a level-set wildland fire spread model written in C++ on the AMReX library. It runs
standalone, driven by a constant wind or by WRF `met_em` files, or coupled to the ERF atmospheric
model through ERF's fire-engine interface, with one-way (the fire sees the atmosphere) or two-way
(the fire heat and water vapour are fed back) coupling.

This is version 1.0, the code of the simulations in the paper (see `cases/`).

## Features

- Surface fire spread: Rothermel (1972) with the Albini (1976) and Andrews (2018) formulation; the 40 Scott
  and Burgan (2005) fuel models and the 13 Anderson (1982) models (`data/fuel_models.csv`), including
  the dynamic transfer of live to dead herbaceous fuel.
- Wind: 20-ft wind from the model wind by a neutral log law with a roughness length per fuel model,
  and the unsheltered wind adjustment factor of Albini and Baughman (1979) / Andrews (2012) for the
  midflame wind; uniform constant wind for idealized runs.
- Elliptical fire shape (length-to-breadth ratio of Anderson 1983) with wind and slope combined.
- Level set on a narrow band around the fire front: upwind advection with a slope limiter, SSP-RK2
  time stepping, CFL-limited sub-steps.
- Terrain slope from the terrain height (coupled and met_em-driven runs) or a uniform slope.
- Fuel moisture: constant, or a time-lag model of the dead fuel classes forced by the near-surface
  air temperature, relative humidity and rain (Mandel et al. 2014).
- Heat release: fuel consumption with the burnout weights of WRF-Fire (Mandel et al. 2011; Coen et al.
  2013) and a partition of the combustion heat into the sensible heat flux to the atmosphere and the
  water vapour flux (fuel moisture and water of combustion).
- Fire barriers (control lines, roads, fuel breaks) on cell faces, each segment held or breached
  with a given probability.
- Ignition: point, area (NetCDF mask) or replay of a prescribed arrival-time field (spin-up).
- Inputs: LANDFIRE fuel maps (NetCDF), terrain and near-surface weather from WRF `met_em` files
  (standalone) or from ERF (coupled).

## Layout

| Path | Content |
|---|---|
| `include/`, `src/` | The fire model (`Physics/`, `Numerics/`, `Core/`, `API/`) |
| `examples/standalone_amr/` | Standalone driver `lsfire_amr` (constant wind or `met_em` files) |
| `erf_engine/` | ERF fire-engine adapter, build scripts and small coupled test decks |
| `data/fuel_models.csv` | Fuel model table |
| `cases/` | Decks of the paper simulations |

## Build

### Standalone (`lsfire_amr`)

Requirements: a C++ compiler supported by AMReX, CMake >= 3.18, an installed AMReX (3D, double
precision; MPI if `LSFIRE_ENABLE_MPI=ON`), NetCDF-C for the `met_em`, fuel, barrier and arrival-time
inputs.

```
cmake -S . -B build -DAMReX_DIR=<AMReX install>/lib/cmake/AMReX \
      -DLSFIRE_ENABLE_MPI=ON -DLSFIRE_ENABLE_NETCDF=ON
cmake --build build -j 8
# executable: build/examples/standalone_amr/lsfire_amr
```

### Coupled with ERF (`erf_exec`)

The adapter builds against an unmodified ERF source tree; ERF compiles the LSFIRE sources with its
own AMReX:

```
cmake -S <ERF source> -B build_erf -DERF_ENABLE_FIRE=ON \
      -DERF_FIRE_ENGINE_DIRS=<this repository>/erf_engine/FireEngine \
      -DERF_ENABLE_MPI=ON -DERF_ENABLE_NETCDF=ON [-DERF_ENABLE_RRTMGP=ON -DERF_ENABLE_NOAHMP=ON]
cmake --build build_erf --target erf_exec -j 8
```

`erf_engine/Build/cmake_cpu.sh` configures and builds with the options of the paper runs
(`-DCMAKE_BUILD_TYPE=Release`, MPI, NetCDF, RRTMGP, Noah-MP); `erf_engine/Build/env_perlmutter_cpu.sh`
is the module environment used on NERSC Perlmutter. GNU make builds are described in
`erf_engine/Exec/RegTests/LSFIRE/README.md`.

### Versions used for the paper

| Component | Version |
|---|---|
| ERF | commit `ab8ffb70f` (development branch, 2026-12-02) |
| AMReX (coupled runs, ERF submodule) | `26.11-121-g7675fea269` |
| AMReX (standalone runs) | `26.09-136-g53fb957f5e13` |
| Compiler, MPI, NetCDF | GCC 13.2, Cray MPICH 8.1.30, Cray NetCDF-HDF5parallel 4.9.0.13 (Perlmutter, CPU nodes) |

### ERF version

The coupled simulations of the paper used ERF (Energy Research and Forecasting,
https://github.com/erf-model/ERF) at commit `ab8ffb70fa13f690a9437f1efdd1529c878c6024`
(development branch, 2026-12-02), with its submodules: AMReX `26.11-121-g7675fea269`, Noah-MP
`fbaa38f`, RRTMGP `71693e7` and Kokkos 5.1.0 (`3ec81ab`). ERF is used unmodified; the coupling is
entirely in `erf_engine/`. To obtain this version:

```
git clone https://github.com/erf-model/ERF.git
cd ERF
git checkout ab8ffb70fa13f690a9437f1efdd1529c878c6024
git submodule update --init --recursive
```

This ERF source tree with its submodules, and the AMReX version of the standalone runs, are also
archived together with this version of LSFIRE at https://doi.org/10.5281/zenodo.25261167.

## Running

```
srun -n <ranks> lsfire_amr <inputs> [key=value ...]
srun -n <ranks> erf_exec <inputs> [key=value ...]
```

Both read `fuel_models.csv` from `fire.fuel_database_path` (default `fuel_models.csv` in the run
directory). See `cases/README.md` for the paper cases and their input data, and
`erf_engine/Exec/RegTests/LSFIRE/README.md` for small coupled tests.

## Parameters

Standalone driver (`lsfire_amr`):

| Key | Meaning (default) |
|---|---|
| `amr.n_cell`, `amr.max_grid_size`, `amr.blocking_factor`, `geometry.prob_lo/prob_hi` | Fire grid (one level: `amr.max_level = 0`) |
| `time.t_final`, `time.dt`, `time.output_interval`, `time.max_step` | End time [s], outer step [s] (the engine sub-steps inside it), plotfile interval [s] |
| `output.output_dir` | Output directory (plotfiles `fire_amr_<n>`) |
| `fire.wind_source` | `constant` or `metgrid` |
| `metgrid.file_pattern`, `metgrid.start_time`, `metgrid.interval_seconds` | `met_em` files (strftime pattern), time of t = 0, file interval [s] |
| `metgrid.interp_method` | `step` (hold each file) or `linear` in time (`step`) |
| `metgrid.wind_height`, `metgrid.read_wind_height` | Height above ground [m] of the `met_em` level-0 wind, or read it per cell (`WIND_HEIGHT`) |
| `amr.rebalance_interval`, `amr.rebalance_band_weight`, `amr.rebalance_min_gain` | Cost-based load balance (1800 s, 20, 0.10; 0 = off) |

ERF coupling (`erf_exec`): `erf.fire.enable = 1`, `erf.fire.engine = lsfire`, `erf.fire.grid_ratio`,
`erf.fire.coupling_type` (`passive` or `lagged`), `erf.fire.heat_profile`, `erf.fire.plot_file`,
`erf.fire.plot_per`, `fire.mode` (`constant_wind` or `atmospheric`), `fire.subcycle_interval`,
`fire.fire_plot_vars_1`; see `erf_engine/Exec/RegTests/LSFIRE/README.md`.

Fire model (both drivers):

| Key | Meaning (default) |
|---|---|
| `fire.cfl`, `fire.band_thickness` | Level-set CFL number (0.4), narrow-band width in cells (5) |
| `fire.levelset.limiter` | `superbee`, `vanleer` or `minmod` (`superbee`) |
| `fire.fuel_model_source` | `uniform` (`fire.uniform_fuel_id`, 102 = GR2) or `landfire` (`fire.nc_fuel_file`) |
| `fire.fuel_database_path` | Fuel model table (`fuel_models.csv`) |
| `fire.fuel_moisture_1hr/10hr/100hr` | Dead fuel moisture [-] (0.03), initial values with the time-lag model |
| `fire.fuel_moisture_live_herb/live_woody` | Live fuel moisture [-] (0.30, 0.60) |
| `fire.constant_wind_u/v`, `fire.wind_height` | Constant wind [m/s] and its height above ground [m] (10) |
| `fire.wind_data_scale_factor` | Multiplier on the midflame wind (1) |
| `fire.atmos_wind_height` | Fixed height [m] of the atmospheric wind (coupled; default: the actual height of the lowest ERF cell centre) |
| `fire.wind.z0_table` | CSV `fuel_model,z0_m` replacing the built-in roughness table |
| `fire.uniform_slope_x/y` | Uniform slope (rise/run) for constant-wind runs (0) |
| `fire.terrain_scale_factor` | Multiplier on the slope factor (1) |
| `fire.spread.wind_limit` | `rothermel`, `andrews2013` or `none` (`rothermel`) |
| `fire.spread.length_to_breadth`, `fire.spread.max_length_to_breadth` | `anderson1983` or `behaveplus` (`anderson1983`), cap (8) |
| `fire.ignition_type` | `point`, `area` or `arrival` (`point`) |
| `fire.ignition_x/y`, `fire.ignition_radius`, `fire.ignition_time` | Point ignition [m], radius [m] (0: the cell containing the point), time [s] (0) |
| `fire.nc_ignition_file`, `fire.ignition_time_index` | Area ignition mask (NetCDF) |
| `fire.arrival.file`, `fire.arrival.replay_end` | Arrival-time field `t_arrival` [s] (NetCDF, fire grid) replayed until `replay_end` (default: its largest value) |
| `fire.moisture.model` | `constant` or `timelag` (`constant`) |
| `fire.moisture.initial`, `fire.moisture.update`, `fire.moisture.use_rain` | `constant` or `equilibrium` start; `interval` or `substep` update; rain on/off |
| `fire.moisture.air_temperature`, `fire.moisture.relative_humidity`, `fire.moisture.rain_rate` | Uniform forcing when the driver gives none |
| `fire.heat_release.model` | `partition` (the only model) |
| `fire.heat_release.radiant_fraction`, `ground_fraction`, `air_temperature`, `water_yield` | chi_r (0.15), chi_g (0.05), T_0 [K] (293.15), water of combustion [kg/kg] (0.56) |
| `fire.heat_release.consumed_fraction`, `min_fraction`, `transit` | Consumed fraction per class (1 1 1 1 1), release threshold (1e-3), transit time across the cell (true) |
| `fire.heat_release.weight`, `weight_ids`, `weight_values` | Burnout weight [s] for all fuel models, or per fuel model id (default: the table of WRF-Fire) |
| `fire.barrier.enable`, `fire.barrier.file` | Fire barriers (NetCDF on the fire grid) |
| `fire.barrier.hold_probability`, `fire.barrier.seed` | Hold probability by line type (8 values, 1), random seed (1) |
| `fire.barrier.segment_report` | Write `barrier_segments.csv` (true) |

## References

- Albini, F. A.: Estimating wildfire behavior and effects, USDA For. Serv. Gen. Tech. Rep. INT-30, 1976.
- Anderson, H. E.: Predicting wind-driven wild land fire size and shape, USDA For. Serv. Res. Pap. INT-305, 1983.
- Andrews, P. L.: The Rothermel surface fire spread model and associated developments: a comprehensive explanation, USDA For. Serv. Gen. Tech. Rep. RMRS-GTR-371, 2018.
- Coen, J. L., et al.: WRF-Fire: coupled weather-wildland fire modeling with the Weather Research and Forecasting model, J. Appl. Meteor. Climatol., 52, 16-38, 2013.
- Mandel, J., Beezley, J. D., and Kochanski, A. K.: Coupled atmosphere-wildland fire modeling with WRF 3.3 and SFIRE 2011, Geosci. Model Dev., 4, 591-610, 2011.
- Mandel, J., et al.: Recent advances and applications of WRF-SFIRE, Nat. Hazards Earth Syst. Sci., 14, 2829-2845, 2014.
- Rothermel, R. C.: A mathematical model for predicting fire spread in wildland fuels, USDA For. Serv. Res. Pap. INT-115, 1972.
- Scott, J. H. and Burgan, R. E.: Standard fire behavior fuel models, USDA For. Serv. Gen. Tech. Rep. RMRS-GTR-153, 2005.

## License

BSD 2-Clause License, Copyright Battelle Memorial Institute 2026 (Pacific Northwest National
Laboratory, operated by Battelle for the U.S. Department of Energy under Contract
DE-AC05-76RL01830). See `LICENSE` for the license and disclaimer. The license covers the files of
this repository. ERF and AMReX are not part of LSFIRE and are distributed under their own licenses;
the archived release (https://doi.org/10.5281/zenodo.25261167) includes the ERF and AMReX sources
used for the paper, each with its own license file.
