# Cases of the paper

Input decks of the simulations in the paper. No data files are included; the decks read them with
paths relative to the run directory.

| Directory | Decks | Executable |
|---|---|---|
| `idealized/` | `inputs_{10,20,30,50,100}m` (flat terrain) and `inputs_{10,20,30,50,100}m_slope` (slope 0.3): GR2 grass, uniform 20-ft wind, one-cell point ignition, 6 h | `lsfire_amr` |
| `palisades/` | `inputs_standalone`, `inputs_oneway`, `inputs_twoway`; `namelist.erf` (Noah-MP) | `lsfire_amr` (standalone), `erf_exec` (coupled) |
| `cram/` | `inputs_standalone`, `inputs_oneway`, `inputs_twoway`; `namelist.erf` (Noah-MP) | `lsfire_amr` (standalone), `erf_exec` (coupled) |

`standalone`: LSFIRE alone on the 50 m fire grid of the coupled runs, driven by the hourly 10 m wind,
2 m temperature and relative humidity of the WRF `met_em` files of the coupled domain.
`oneway`: ERF + LSFIRE, the fire sees the ERF wind but does not feed back (`erf.fire.coupling_type = passive`).
`twoway`: ERF + LSFIRE with the fire heat and water vapour fed back into the lowest ERF cell
(`erf.fire.coupling_type = lagged`).

## Run directory

Every run needs `fuel_models.csv` (copy `data/fuel_models.csv` of this repository) in the run
directory. The real cases also need a directory (or symbolic link) `case_data/` in the run directory:

```
case_data/
  palisades/
    fuel_palisades_1200x1200_scar2024_99.nc      fire.nc_fuel_file: LANDFIRE FBFM40 on the 50 m fire grid (variable FBFM)
    barriers_palisades_1200x1200_patched_v2.nc   fire.barrier.file: barrier segments on the cell faces (barrier_x, barrier_y)
    arrival_palisades_1200x1200_spinup3h.nc      fire.arrival.file: prescribed arrival time t_arrival [s] (spin-up replay)
    wrf/wrfinput_d01, wrf/wrfbdy_d01, wrf/wrflowinp_d01    real.exe output (coupled runs)
    met_em/met_em.d01.<YYYY-MM-DD>_<HH>:00:00.nc          metgrid.exe output, hourly (standalone runs)
  cram/
    fuel_cram_1600x1600.nc, barriers_cram_1600x1600.nc, wrf/..., met_em/...
  RRTMGP/
    rrtmgp-data-sw-g224-2018-12-04.nc, rrtmgp-data-lw-g256-2018-12-04.nc,
    rrtmgp-cloud-optics-coeffs-sw.nc, rrtmgp-cloud-optics-coeffs-lw.nc   (RRTMGP coefficient files)
```

The fire inputs are on the fire grid of the case (Palisades 1200 x 1200, Cram 1600 x 1600 cells of
50 m; cell centres, row index y). The coupled runs also need, in the run directory, `namelist.erf`
of the case directory and `NoahmpTable.TBL` (`Submodules/Noah-MP/parameters/NoahmpTable.TBL` of the
ERF source tree).

## Run

```
# idealized (e.g. 10 m, flat)
srun -n 16 lsfire_amr inputs_10m
# standalone real case
srun -n 20 lsfire_amr inputs_standalone
# coupled: one MPI rank per ERF box of 20 x 20 cells (Palisades 9, Cram 16)
srun -n 9  erf_exec inputs_twoway     # Palisades
srun -n 16 erf_exec inputs_twoway     # Cram
```

Outputs: the standalone driver writes `output/fire_amr_<n>` (plotfiles every `time.output_interval`);
`erf_exec` writes `plt*`, `plt2d*` and the fire-grid plotfiles `fire_plt*`. Runs with fire barriers
also write `barrier_segments.csv` (segment outcomes).

Model time: Palisades t = 0 is 2025-01-07 08:00 UTC and the runs stop at 360000 s; Cram t = 0 is
2025-07-13 21:00 UTC and the runs stop at 399600 s.
