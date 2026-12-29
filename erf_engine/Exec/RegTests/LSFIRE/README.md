# ERF + LSFIRE coupling tests

Small cases for the LSFIRE level-set fire model coupled to ERF. The fire runs on its own 2D grid
(`erf.fire.grid_ratio` times finer than ERF level 0) and is coupled to ERF level 0.

LSFIRE is a fire engine behind ERF's fire-engine interface: the adapter in `erf_engine/FireEngine/`
registers itself as `erf.fire.engine = lsfire` and builds against an unmodified ERF.

## Build

From the top of this repository, on Perlmutter:

```
source erf_engine/Build/env_perlmutter_cpu.sh
ERF_HOME=<ERF source tree> bash erf_engine/Build/cmake_cpu.sh <build dir>
```

GNU make:

```make
ERF_HOME    = /path/to/ERF
FIRE_HOME   = /path/to/this/repository/erf_engine/FireEngine
USE_FIRE    = TRUE
USE_NETCDF  = TRUE
include $(ERF_HOME)/Exec/Make.ERF
```

With more than one MPI rank, every ERF level-0 box must have x and y lengths divisible by
`erf.fire.grid_ratio` (ERF stops otherwise), e.g. for 60 x 30 cells and ratio 10:
`amr.blocking_factor = 1`, `amr.max_grid_size_x = 20`, `amr.max_grid_size_y = 10`.

Run from a directory containing the inputs file and `fuel_models.csv`:

```
erf_exec inputs_lsfire_constant_wind
```

## Cases

All cases: ERF level 0 is 60 x 30 x 4 cells at 100 m; `erf.fire.grid_ratio = 10` gives a
600 x 300 fire grid at 10 m; GR2 grass, point ignition at (500, 1500) m.

| Inputs | What it checks |
|---|---|
| `inputs_lsfire_constant_wind` | `fire.mode = constant_wind`: the ERF wrapper does not change the fire model; the burned area equals that of the standalone `lsfire_amr` on the same 10 m grid with the same fire inputs. 6 h. |
| `inputs_lsfire_atmos_wind` | `fire.mode = atmospheric`: the ERF wind at the lowest cell centre (uniform 4.89 m/s) drives the fire; the head fire runs downwind. 1 h. |
| `inputs_lsfire_heat_feedback` | `erf.fire.coupling_type = lagged` with ERF's default heat placement (exponential profile, `erf.fire.heat_flux_alfg` = 45 m, Exner factor on), `MoistNoCondensation`. `python3 check_heat_feedback_budget.py <run dir>` checks that (1) the energy ERF receives each step equals the heat LSFIRE released over the step before; (2) Cp_d times the change of the rho*theta integral equals the energy ERF injected; (3) injected / received = L / Pi, with L = 1 - exp(-z_top/alfg) the part of the profile inside the domain; (4) the rho*qv integral grows by L times the water LSFIRE released. Needs `erf.fire.fire_debug = true` and `fire.verbosity = 2` (set in the deck). 600 s. |

The fire advances with its own step (dt = `fire.cfl` / max(|u_x|/dx + |u_y|/dy) over the narrow band),
clipped to the end of each ERF step (or of `fire.subcycle_interval` ERF steps).

The constant-wind and atmospheric-wind areas differ by design: in constant-wind mode
`fire.constant_wind_u` is taken as the 20-ft wind; in atmospheric mode LSFIRE converts the ERF wind
from its actual height to the 20-ft height with a log law.

## Parameters of the coupling

| Parameter | Meaning |
|---|---|
| `erf.fire.enable`, `erf.fire.engine` | `1` and `lsfire` run this engine |
| `fire.mode` | `constant_wind` (default; `fire.constant_wind_u/v`) or `atmospheric` (ERF wind at the lowest cell centre, k = 0) |
| `fire.atmos_wind_height` | Height above ground [m] assumed for the atmospheric wind. Default: not set, i.e. the actual height of the ERF k = 0 cell centre in each column. Set it only to impose a fixed height. |
| `erf.fire.coupling_type` | `passive`: the fire heat is not fed back; `lagged`: the fire heat flux enters rho*theta, and the vapour flux rho*qv when a moisture model is active, at the next ERF step |
| `erf.fire.heat_profile` | `bottom_cell` puts the heat in the bottom ERF cell; `exponential` (ERF's default) spreads it with an exponential profile of height scale `erf.fire.heat_flux_alfg` |
| `erf.fire.grid_ratio` | Fire grid refinement relative to ERF level 0 (x and y). The fire grid is the ERF level-0 boxes refined by this ratio, on the same MPI ranks. |
| `erf.fire.plot_file`, `erf.fire.plot_int`, `erf.fire.plot_per` | The fire-grid plotfile; by default written with the ERF 3D plotfile |
| `fire.smoke_heat_per_kg` | Heat per kg of fuel burned [J/kg] for ERF's smoke tracer (`erf.fire.smoke_enable`); default 1.86e7 |
| `fire.fuel_model_source` | `uniform` (`fire.uniform_fuel_id`) or `landfire` (`fire.nc_fuel_file`, variable `FBFM` on the fire grid) |
| `fire.band_thickness`, `fire.cfl`, `fire.subcycle_interval` | Narrow-band width, fire CFL, fire update every N ERF steps (N > 1 only with passive coupling) |
| `fire.wind_data_scale_factor` | Multiplier on the midflame wind (default 1) |
| `fire.ignition_radius` | Point-ignition radius [m] (default 0: the cell containing the point) |

## Fluxes handed to ERF

| Field | Units | What it is |
|---|---|---|
| `FireFluxes::sensible` | W/m2 | sensible heat flux of the burning cells (LSFIRE `fire_heat_flux`) |
| `FireFluxes::latent` | W/m2 | the vapour mass flux times ERF's `L_v` |
| `fire_heat_flux` (plotfile) | W/m2 | the sensible flux above |
| `fire_moisture_flux` (plotfile) | kg/m2/s | the vapour mass flux (latent / `L_v`) |

Both fluxes are per unit ground area, positive into the air, and the mean over the ERF step
(`fire.subcycle_interval = 1`), whatever fire steps the engine takes inside it.

## Fire plotfile variables of the coupling

The fire plotfile (`erf.fire.plot_file`) writes `fire.fire_plot_vars_1`, or, when that key is empty,
the engine's variables followed by the variables below. `fire_heat_flux` and `fire_moisture_flux` are
snapshots: the flux handed to ERF in the last coupling step.

| Name | Unit | What it is |
|---|---|---|
| `fire_heat_flux` | W/m2 | sensible flux handed to ERF in the last coupling step |
| `fire_moisture_flux` | kg/m2/s | vapour flux handed to ERF in the last coupling step |
| `x_velocity`, `y_velocity`, `wind_height` | m/s, m | wind (and its height above ground) given to the fire at its last update (on request) |
| `fire_heat_flux_mean` | W/m2 | sum over the coupling steps since the previous fire plotfile of (sensible flux handed to ERF x step dt) / (sum of dt) |
| `fire_moisture_flux_mean` | kg/m2/s | the same for the vapour flux |
| `fire_latent_flux_mean` | W/m2 | the same for the latent flux (vapour flux x `L_v`) |
| `fire_air_temperature` | K | lowest-ERF-cell air temperature on the fire grid as the engine's dead fuel moisture forcing holds it at the plotfile time (`fire.moisture.model = timelag`) |
| `fire_relative_humidity` | 1 | the same for the relative humidity (fraction) |

The means start at zero after each fire plotfile; the first one covers the time since t = 0. A
plotfile written with no coupling step since the previous one writes zeros. With
`fire.moisture.model = constant` the two forcing variables are the constants
`fire.moisture.air_temperature` (else `fire.heat_release.air_temperature`, 293.15 K by default) and
`fire.moisture.relative_humidity` (else 0). These variables are diagnostics: nothing in the fire or
the atmosphere uses them.

## Notes and limitations

- ERF `amr.max_level` must be 0 when the fire is on; ERF level-0 boxes must span the whole
  vertical extent (do not decompose in z).
- Restart with the fire enabled is not supported (the run aborts on restart).
- With `erf.fire.coupling_type = lagged` the fluxes reach ERF through the source term of every
  Runge-Kutta stage of the next ERF step (ERF's one-step lag). ERF applies the Exner factor by
  default (`erf.fire.heat_tendency_exner`). The flux returned to ERF is the fire flux averaged over
  the last fire update (all fire substeps), so the energy given to ERF equals the energy the fire
  released. `fire.subcycle_interval = N > 1` is allowed only with `erf.fire.coupling_type = passive`.
- The latent flux is handed to ERF in W/m2 (the vapour flux times ERF's `L_v`); ERF divides by the
  same `L_v`, so the water reaching ERF is the vapour flux LSFIRE computes.
- The atmospheric wind, its height above ground and the terrain height are interpolated bilinearly
  between the ERF cell centres to the fire cells. `wind_height` can be added to
  `fire.fire_plot_vars_1` to write the wind height on the fire grid.
- The compressible ERF step must respect its stability limit (~0.85 s here at dx = 100 m).
