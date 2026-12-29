#ifndef LSFIRE_API_H
#define LSFIRE_API_H

#include <AMReX_MultiFab.H>
#include <AMReX_Geometry.H>
#include <AMReX_REAL.H>
#include <AMReX_iMultiFab.H>
#include <string>
#include <utility>
#include <vector>

/**
 * Version of the interface used by the ERF fire-engine adapter (erf_engine/FireEngine/ERF_FireLSFIRE.*):
 * this header and Core/FireHierarchy.H (the adapter derives from FireHierarchy). The adapter stops at
 * compile time on a version it was not written for.
 */
#define LSFIRE_API_VERSION 2

namespace Core { class CoreEngine; }

namespace LSFIRE {

/**
 * @brief Configuration of the fire engine, set by the driver (standalone or ERF adapter).
 */
struct Config {
    // Numerics
    amrex::Real cfl = 0.4;          // level-set CFL number C
    int band_thickness = 5;         // narrow band width W in cells (>= 3)

    // Fuel
    std::string fuel_model_source = "uniform";  // "uniform" or "landfire"
    int uniform_fuel_id = 102;  // Default: GR2 (moderate grass)
    std::string fuel_database_path = "fuel_models.csv";

    // Wind: constant (standalone idealized runs) or given by the driver
    bool use_constant_wind = false;

    // Constant wind parameters (used if use_constant_wind = true)
    amrex::Real wind_u = 0.0;          // m/s eastward
    amrex::Real wind_v = 0.0;          // m/s northward
    amrex::Real wind_height = 10.0;    // m above ground of the constant wind

    // Fuel moisture (fractions): dead classes (initial values with fire.moisture.model = timelag) and live
    amrex::Real m1 = 0.03;    // 1-hr fuel moisture (fraction)
    amrex::Real m10 = 0.03;   // 10-hr fuel moisture
    amrex::Real m100 = 0.03;  // 100-hr fuel moisture
    amrex::Real mlh = 0.30;   // Live herbaceous moisture
    amrex::Real mlw = 0.60;   // Live woody moisture

    amrex::Real wind_data_scale_factor = 1.0;   // multiplier on the midflame wind
    amrex::Real atmos_wind_height = 46.875;  // m above ground of the wind passed to UpdateAtmosphericData
                                             // when no per-cell wind_height is given (the standalone
                                             // metgrid driver sets metgrid.wind_height and the ERF adapter
                                             // the height of the first model level)

    // Uniform terrain slope (constant-wind runs)
    amrex::Real slope_x = 0.0;  // Terrain slope in x (rise/run)
    amrex::Real slope_y = 0.0;  // Terrain slope in y

    // Ignition radius
    amrex::Real ignition_radius = 0.0;    // m; 0: only the cell containing (x, y); r > 0: all cells whose
                                          // centre is within r

    // Terrain (slope) scaling factor
    // Multiplies the Rothermel slope factor phi_s,
    // before the elliptical spread combines it with wind. Aspect direction preserved.
    amrex::Real terrain_scale_factor = 1.0;  // 1.0 = normal slope effect (default)
                                             //   0.0 = flat terrain (no slope influence)
                                             //   <1.0 = reduced slope influence
                                             //   >1.0 = enhanced slope influence

    // Driver note appended to the one-time warning printed when the fire front reaches the edge of the
    // fire grid, e.g. how to enlarge it. Empty: no note. Text only, not a model parameter.
    std::string region_edge_note;
};

/**
 * @brief The fire engine of one fire grid: a thin wrapper around the internal Core::CoreEngine class,
 * used by the standalone driver and by the ERF adapter (through Core::FireHierarchy).
 *
 * Usage:
 *   LSFIRE::FireEngine fire;
 *   LSFIRE::Config config;
 *   config.use_constant_wind = true;
 *   config.wind_u = 5.0;
 *   fire.Initialize(geom, config);
 *   fire.SetIgnition(1500.0, 1500.0, 50.0, 0.0);
 *   fire.AdvanceInterval(dt);  // constant wind; with atmospheric wind call UpdateAtmosphericData first
 */
class FireEngine {
public:
    FireEngine();
    ~FireEngine();

    /**
     * @brief Initialize fire model
     *
     * @param geom AMReX geometry (defines domain, grid spacing)
     * @param config Configuration parameters
     * @param ba_in Optional BoxArray (e.g. that of the host model)
     * @param dm_in Optional DistributionMapping
     */
    void Initialize(const amrex::Geometry& geom, const Config& config,
                    const amrex::BoxArray* ba_in = nullptr,
                    const amrex::DistributionMapping* dm_in = nullptr);

    /**
     * @brief Update atmospheric wind/terrain data (for atmospheric coupling mode)
     *
     * Call this before AdvanceInterval() to provide the current wind and terrain.
     *
     * @param wind_u Near-surface U-velocity MultiFab (m/s)
     * @param wind_v Near-surface V-velocity MultiFab (m/s)
     * @param terrain Terrain height MultiFab (m)
     * @param fuel_map Fuel model ID MultiFab (LANDFIRE or other source) (optional)
     * @param wind_height Height above ground (m) of wind_u/wind_v per cell (optional; same
     *        BoxArray/DistributionMapping as wind_u, at least as many ghost cells).
     *        If null, Config::atmos_wind_height is used everywhere.
     */
    void UpdateAtmosphericData(const amrex::MultiFab* wind_u,
                              const amrex::MultiFab* wind_v,
                              const amrex::MultiFab* terrain,
                              const amrex::iMultiFab* fuel_map = nullptr,
                              const amrex::MultiFab* wind_height = nullptr);

    /**
     * @brief Set ignition point (creates circular burned region)
     *
     * @param x X-coordinate of ignition center (m)
     * @param y Y-coordinate of ignition center (m)
     * @param radius Ignition radius (m)
     * @param time Ignition time (s)
     */
    void SetIgnition(amrex::Real x, amrex::Real y,
                    amrex::Real radius, amrex::Real time);

    /**
     * @brief Set area ignition from a mask
     *
     * @param ignition_mask iMultiFab containing ignition mask (0=unignited, 1=ignited)
     */
    void SetAreaIgnition(const amrex::iMultiFab* ignition_mask);

    /**
     * @brief Advance fire by a fixed interval, sub-cycling if CFL requires smaller steps.
     *
     * If the CFL-stable dt > fire_dt, a single step of exactly fire_dt is taken.
     * If CFL-stable dt < fire_dt, multiple sub-steps are taken automatically.
     *
     * @param fire_dt  Desired total advance interval (s)
     */
    void AdvanceInterval(amrex::Real fire_dt);

    /**
     * @brief Get level set field (phi)
     *
     * phi < 0: burned
     * phi = 0: fire front
     * phi > 0: unburned
     *
     * @param phi Output MultiFab (must be pre-allocated with correct BoxArray)
     */
    void GetPhiField(amrex::MultiFab& phi) const;

    /**
     * @brief Sensible heat flux from the fire (W/m^2), mean over the last AdvanceInterval
     *
     * @param heat_flux Output MultiFab
     */
    void GetHeatFlux(amrex::MultiFab& heat_flux) const;

    /**
     * @brief Water vapour flux from the fire (kg/m^2/s), mean over the last AdvanceInterval
     *
     * @param moisture_flux Output MultiFab
     */
    void GetMoistureFlux(amrex::MultiFab& moisture_flux) const;

    /**
     * @brief Get burned area (m^2)
     *
     * Counts cells where phi <= 0 (burned).
     *
     * @return Total burned area across all MPI ranks
     */
    amrex::Real GetFireArea() const;

    /**
     * @brief Get number of cells in narrow band
     *
     * @return Total narrow band size across all MPI ranks
     */
    int GetNarrowBandSize() const;

    /**
     * @brief Cell indices of the narrow-band cells on this MPI rank (load balance).
     *
     * @return Vector of (ix, iy) pairs
     */
    std::vector<std::pair<int,int>> GetNarrowBandCells() const;

    /**
     * @brief Names of the default plot variables
     *
     * @return Vector of variable names
     */
    static std::vector<std::string> GetPlotVarNames();

    /**
     * @brief Fill a plot variable
     *
     * @param name Variable name (from GetPlotVarNames, or fire_fmc_1h/10h/100h, fire_barrier)
     * @param mf Output MultiFab to fill
     */
    void FillPlotVar(const std::string& name, amrex::MultiFab& mf) const;

    /**
     * @brief Near-surface forcing of the dead fuel moisture model (fire.moisture.model = timelag)
     *
     * Air temperature [K], relative humidity [0-1] and rain rate [mm/h] (rain may be null: no
     * rain) on this engine's level (any BoxArray; copied). Held until the next call; without a
     * call the uniform fire.moisture.* forcing is used. Ignored with the model off. An engine
     * with the model on can fill "fire_fmc_1h", "fire_fmc_10h" and "fire_fmc_100h" (dead fuel
     * moisture [-]).
     */
    void SetMoistureForcing(const amrex::MultiFab& T, const amrex::MultiFab& rh, const amrex::MultiFab* rain);

    /** @brief True when fire.moisture.model = timelag. */
    bool FuelMoistureModelEnabled() const;

    /**
     * @brief Check if fire model is initialized
     */
    bool IsInitialized() const { return m_initialized; }

    /**
     * @brief Move the engine's state to a new DistributionMapping on the same BoxArray (load
     * balance) at a flux-interval boundary; the results do not change. Another BoxArray aborts.
     *
     * @param new_ba The engine's BoxArray
     * @param new_dm New DistributionMapping
     */
    void Regrid(const amrex::BoxArray& new_ba,
                const amrex::DistributionMapping& new_dm);

    /** Fire level of this engine (log messages). */
    void SetFireLevel(int lev);

    // ---- fire barriers ----

    /** @brief True when fire.barrier.enable is set. */
    bool BarriersEnabled() const;
    /** @brief One log line with the segment counts (inactive, active-unengaged, held, breached); empty when off. */
    std::string BarrierSummary() const;
    /** @brief Write the segment outcomes (barrier_segments.csv format) to path, on the I/O rank; no-op when off
     *  or with fire.barrier.segment_report = false. */
    void WriteBarrierReport(const std::string& path) const;

    // ---- gradual ignition from a prescribed arrival-time field ----

    /** @brief True with fire.ignition_type = arrival (the engine replays fire.arrival.file itself). */
    bool ArrivalReplayEnabled() const;
    /** @brief True if a step starting at time t lies in the replay window (t < fire.arrival.replay_end). */
    bool InArrivalReplay(amrex::Real t) const;
    /** @brief One log line during the replay (cells replayed so far, burned area); empty otherwise. Collective. */
    std::string ArrivalReplaySummary() const;

private:
    Core::CoreEngine* m_engine;  // Pointer to hide implementation
    Config m_config;
    amrex::Geometry m_geom;
    bool m_initialized;

    // Disable copy/move (fire engine owns resources)
    FireEngine(const FireEngine&) = delete;
    FireEngine& operator=(const FireEngine&) = delete;
};

} // namespace LSFIRE

#endif // LSFIRE_API_H
