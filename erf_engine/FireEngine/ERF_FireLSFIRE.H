#ifndef ERF_FIRE_LSFIRE_H
#define ERF_FIRE_LSFIRE_H

#include <ERF_FireEngine.H>
#include <ERF_FireCouplingParams.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_Geometry.H>
#include <LSFIRE_API.H>

// The LSFIRE interface this adapter is written for (LSFIRE_API_VERSION in
// LSFIRE/include/LSFIRE_API.H). A different version means a copied LSFIRE core
// whose LSFIRE_API.H or Core/FireHierarchy.H changed in a way the adapter must follow.
#if !defined(LSFIRE_API_VERSION) || LSFIRE_API_VERSION != 2
#error "FireEngine/LSFIRE has an LSFIRE_API_VERSION this adapter was not written for (expected 2)"
#endif

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

class ERFFireHierarchy;   // LSFIRE FireHierarchy adapted to ERF (ERF_FireLSFIRE.cpp)

/**
 * @brief The LSFIRE fire engine behind ERF's fire coupling
 *
 * erf.fire.engine = lsfire selects it (ERF_REGISTER_FIRE_ENGINE in
 * ERF_FireLSFIRE.cpp). ERF's coupling layer (Source/FireCoupling) builds the
 * fire grid, hands the engine the atmosphere each ERF step (FireForcing) and
 * injects the fluxes the engine returns (FireFluxes); this class wraps the
 * LSFIRE FireHierarchy and converts between the two.
 *
 * - The fire grid of LSFIRE is ERF's FireGrid: the boxes (k = 0) of ERF
 *   level 0 refined by erf.fire.grid_ratio, on the same ranks. Static inputs
 *   (fuel map, ignition mask) are whole-domain files at the fire
 *   resolution; a point ignition must lie inside the domain.
 * - In atmospheric mode (fire.mode = atmospheric) the fire is driven by the
 *   wind of the lowest ERF cell and its height above ground
 *   (extract_fire_wind_k0), held fixed over the fire update.
 * - The engine advances once every fire.subcycle_interval ERF steps, with as
 *   many internal CFL steps as it needs, and averages its fire-level-0 fluxes
 *   over the update. With fire.subcycle_interval = 1 (default) the fluxes are
 *   the mean over exactly the ERF step, as FireFluxes asks. With N > 1 the
 *   mean of an update, over N ERF steps, is returned for each of the N steps
 *   that follow it: the energy reaching ERF equals the energy released, but
 *   lags it by up to N steps.
 * - The fire works in host loops: the fields it reads and writes are in
 *   managed memory, and are synchronised before the coupler reads them.
 * - No checkpoint state: ERF's checkpoints do not hold the fire state, and a
 *   restart from an ERF checkpoint stops (FireEngine::read_checkpoint).
 * - Fire plotfile: besides the engine's
 *   variables (fire_heat_flux, fire_moisture_flux: the flux handed to ERF in
 *   the last coupling step) it can write fire_heat_flux_mean,
 *   fire_moisture_flux_mean and fire_latent_flux_mean, the means over the
 *   coupling steps since the previous fire
 *   plotfile, and fire_air_temperature, fire_relative_humidity, the dead fuel
 *   moisture forcing the engine holds. Diagnostics only.
 *
 * The engine's own keys are under fire.* (some are read by the LSFIRE
 * library itself); the coupling keys are erf.fire.*.
 */
class FireLSFIRE : public FireEngine
{
public:
    explicit FireLSFIRE (const FireCouplingParams& coupling);
    ~FireLSFIRE () override;

    const char* name () const override { return "lsfire"; }

    void verify_prerequisites (const ERF& erf, int lev) override;

    void initialize (const ERF& erf,
                     int lev,
                     const FireGrid& fg,
                     const SurfaceLayer* surface_layer,
                     const amrex::MultiFab* z_phys_nd_atm) override;

    void advance (const FireForcing& forcing) override;

    void fill_fluxes (FireFluxes& fluxes) override;

    amrex::Real smoke_heat_per_kg () const override { return m_smoke_heat_per_kg; }

    /// The wind and heights come from FireForcing: any bottom boundary will do
    bool needs_surface_layer () const override { return false; }

    /// The rain of every column, for the dead fuel moisture model (fire.moisture.model =
    /// timelag with fire.moisture.use_rain, the default)
    bool wants_surface_precip () const override { return m_fmc_timelag && m_fmc_use_rain; }

    void write_plotfile (const std::string& plotfile_prefix, amrex::Real time, int step) const override;

    std::vector<std::string> plot_var_names () const override;
    const amrex::MultiFab* plot_var (const std::string& name) const override;

    amrex::Real burned_area () const override;

private:
    /// LSFIRE fire-level hierarchy; its level 0 is ERF's FireGrid
    std::unique_ptr<ERFFireHierarchy> m_hier;

    /// Fire engine of fire level 0 (fluxes, plot variables)
    LSFIRE::FireEngine& Engine0 () const;

    /// Read the fire.* keys (constructor)
    void read_inputs ();

    /// Print the configuration (IO rank)
    void print_config () const;

    void load_fuel_data (const amrex::Geometry& geom,
                         const amrex::BoxArray& ba,
                         const amrex::DistributionMapping& dm);

    void load_ignition_data (const amrex::Geometry& geom,
                             const amrex::BoxArray& ba,
                             const amrex::DistributionMapping& dm);

#ifdef ERF_USE_NETCDF
    static int read_static_fuel_from_netcdf (const amrex::Box& domain,
                                             const std::string& fname,
                                             amrex::IArrayBox& NC_fuel_iab);

    static int read_ignition_from_netcdf (const amrex::Box& domain,
                                          const std::string& fname,
                                          int time_index,
                                          amrex::IArrayBox& NC_ign_iab);

#endif

    /// The coupling inputs (grid_ratio, coupling_type, fire_debug)
    FireCouplingParams m_coupling;

    /// LSFIRE configuration
    LSFIRE::Config m_config;

    bool m_initialized = false;
    amrex::Real m_current_time = 0.0;

    // ERF level 0 and its k = 0 slabs
    amrex::Geometry                m_geom_atm;
    amrex::BoxArray                m_ba_atm_2d;   ///< the level's boxes at k = 0
    amrex::DistributionMapping     m_dm_atm;
    const amrex::MultiFab*         m_z_phys_nd = nullptr;   ///< nodal heights of the level (static terrain)

    // The fire grid (FireGrid of the coupler)
    amrex::Geometry                m_geom_fire;
    amrex::BoxArray                m_ba_fire;
    amrex::DistributionMapping     m_dm_fire;

    // ERF -> fire: the k = 0 wind, its height above ground and the k = 0
    // cell-centre height, on the level's k = 0 slabs (host-accessible)
    amrex::MultiFab m_u_k0, m_v_k0, m_h_k0, m_terrain_k0;
    // Dead fuel moisture forcing (fire.moisture.model = timelag): rain rate [mm/h] of the last
    // fire update and the surface precipitation accumulation it was formed from
    bool m_fmc_timelag = false;
    bool m_fmc_use_rain = true;
    amrex::MultiFab m_rain_k0, m_precip_prev_k0;

    // Fire -> ERF: fire-level-0 fluxes, mean of the last fire update [W/m2],
    // and the vapour flux [kg/m2/s] they come from
    amrex::MultiFab m_heat_flux_fire;
    amrex::MultiFab m_moist_flux_fire;
    amrex::MultiFab m_latent_flux_fire;

    // Fire-level-0 wind of the last update, for the fire plotfile
    amrex::MultiFab m_U_fire, m_V_fire, m_H_fire;

    // ---- Interval output of the single-level fire plotfile (diagnostics only) ----
    /// Air temperature [K] and relative humidity [0-1] on fire level 0 as given to the engine's dead fuel
    /// moisture forcing at its last update; the uniform values (m_T_const, m_RH_const) before any forcing
    amrex::MultiFab m_T_fire, m_RH_fire;
    amrex::Real m_T_const = 293.15;
    amrex::Real m_RH_const = 0.0;
    std::string m_forcing_const_note;                  ///< where m_T_const / m_RH_const come from
    /// Sums of (field x coupling-step dt) since the last fire plotfile: heat, moisture and latent flux
    /// handed to ERF; m_sum_time is the sum of dt. Reset by write_plotfile (single fire level).
    mutable amrex::MultiFab m_sum_heat, m_sum_moist, m_sum_latent;
    mutable amrex::Real m_sum_time = 0.0;
    mutable bool m_forcing_note_printed = false;

    /// Add this coupling step's fluxes, weighted by its dt, to the interval sums
    void accumulate_interval (amrex::Real dt);

    /// The interval variables (fire_*_mean, fire_air_temperature, fire_relative_humidity) into dst;
    /// false for any other name
    bool fill_interval_var (const std::string& name, amrex::MultiFab& dst) const;

    /// plot_var() fields on the fire grid, filled on request
    mutable std::map<std::string, std::unique_ptr<amrex::MultiFab>> m_plot_cache;

    // ---- fire.* inputs ----
    std::string m_fire_mode = "constant_wind";         ///< fire.mode: constant_wind or atmospheric
    amrex::Vector<std::string> m_fire_plot_vars;       ///< fire.fire_plot_vars_1 (empty: engine defaults)
    std::string m_fuel_model_source = "uniform";       ///< fire.fuel_model_source: uniform or landfire
    int m_uniform_fuel_id = 102;                       ///< fire.uniform_fuel_id (GR2)
    std::string m_fuel_database_path;
    amrex::Real m_constant_wind_u = 5.0;
    amrex::Real m_constant_wind_v = 0.0;
    amrex::Real m_wind_height = 10.0;
    amrex::Real m_fuel_moisture_1hr = 0.03;
    amrex::Real m_fuel_moisture_10hr = 0.03;
    amrex::Real m_fuel_moisture_100hr = 0.03;
    amrex::Real m_fuel_moisture_live_herb = 0.30;
    amrex::Real m_fuel_moisture_live_woody = 0.60;
    amrex::Real m_uniform_slope_x = 0.0;
    amrex::Real m_uniform_slope_y = 0.0;
    std::string m_ignition_type = "point";
    std::string m_nc_ignition_file;
    int m_ignition_time_index = 0;
    amrex::Real m_ignition_x = 0.0;
    amrex::Real m_ignition_y = 0.0;
    amrex::Real m_ignition_radius = 0.0;
    amrex::Real m_ignition_time = 0.0;
    amrex::Real m_cfl = 0.4;
    int m_band_thickness = 5;
    amrex::Real m_wind_data_scale_factor = 1.0;
    amrex::Real m_terrain_scale_factor = 1.0;
    amrex::Real m_atmos_wind_height = 0.0;
    bool m_use_atmos_wind_height_override = false;
    int m_subcycle_interval = 1;                       ///< fire.subcycle_interval
    int m_verbosity = 1;
    /// fire.smoke_heat_per_kg: heat released per kg of fuel burned [J/kg], for ERF's smoke tracer
    amrex::Real m_smoke_heat_per_kg = 1.86e7;

    // Subcycling state
    int m_atmo_step_count = 0;
    amrex::Real m_accumulated_dt = 0.0;

    std::string m_nc_fuel_file;

    // LANDFIRE fuel map and area-ignition mask on the fire grid
    amrex::Vector<std::unique_ptr<amrex::iMultiFab>> m_fuel_model_lev;
    amrex::Vector<std::unique_ptr<amrex::iMultiFab>> m_ignition_mask_lev;
};

#endif // ERF_FIRE_LSFIRE_H
