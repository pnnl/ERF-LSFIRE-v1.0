#include "ERF_FireLSFIRE.H"
#include "Core/FireHierarchy.H"
#include "ERF_FireProlong.H"
#include <ERF.H>
#include <ERF_Constants.H>
#include <ERF_FireEngineRegistry.H>
#include <ERF_FireUtils.H>
#include <ERF_FireWindExtract.H>
#include <ERF_FirePrecip.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_VisMF.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_PlotFileUtil.H>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <sstream>

// nvcc forbids __device__ lambdas in private/protected member functions.
// Hoist the box-fill kernel here so load_fuel_data and load_ignition_data
// can stay private.
static void LaunchFillFromNCKernel(const amrex::Box& gtbx,
                                    const amrex::Array4<int>& dst_arr,
                                    const amrex::Array4<const int>& src_arr,
                                    int i_lo, int i_hi, int j_lo, int j_hi)
{
    amrex::ParallelFor(gtbx,
        [dst_arr, src_arr, i_lo, i_hi, j_lo, j_hi] AMREX_GPU_DEVICE
        (int i, int j, int) noexcept
    {
        int li = amrex::min(amrex::max(i, i_lo), i_hi);
        int lj = amrex::min(amrex::max(j, j_lo), j_hi);
        dst_arr(i,j,0) = src_arr(li,lj,0);
    });
}


// A static input file of the fire grid covers the whole ERF domain at the fire resolution. Any other size
// stops the run with both sizes.
static void CheckWholeDomainFile (const amrex::Box& file_box, const amrex::Box& domain, const std::string& what)
{
    if (file_box.length(0) == domain.length(0) && file_box.length(1) == domain.length(1)) { return; }
    amrex::Abort("[FIRE] lsfire: " + what + " is " + std::to_string(file_box.length(0)) + " x "
                 + std::to_string(file_box.length(1)) + " cells (west-east x south-north), but it must cover the"
                 " whole ERF domain at the fire resolution, " + std::to_string(domain.length(0)) + " x "
                 + std::to_string(domain.length(1)) + " cells");
}

// FireEngine reads and writes its inputs/outputs in host loops, so every MultiFab
// handed to it must be host-accessible (managed memory on GPU builds; plain memory
// on CPU builds), and device kernels writing such data must be synchronized first.
static amrex::MFInfo HostAccessible ()
{
    return amrex::MFInfo().SetArena(amrex::The_Managed_Arena());
}

// Fire cell (i,j) of a fire level takes the value of the coarse cell (i/r, j/r) it lies in;
// the coarse data were already copied onto this level's layout coarsened by (r,r,1).
static void LaunchProlongNearest (const amrex::Box& bx, int r,
                                  const amrex::Array4<const amrex::Real>& c,
                                  const amrex::Array4<amrex::Real>& f)
{
    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        f(i,j,k) = c(i/r, j/r, k);
    });
}

// The interval variables of the fire plotfile: means of the coupling and the
// dead fuel moisture forcing on the fire grid
static const std::vector<std::string>& IntervalVarNames ()
{
    static const std::vector<std::string> names = {
        "fire_heat_flux_mean", "fire_moisture_flux_mean", "fire_latent_flux_mean",
        "fire_air_temperature", "fire_relative_humidity"};
    return names;
}

// Rain rate [mm/h] of every column from the change of the surface precipitation
// accumulation [kg/m2] over dt (ERF's fire_precip_rate_mm_hr)
static void fire_rain_rate_k0 (amrex::MultiFab& rate, const amrex::MultiFab& accum,
                               const amrex::MultiFab& prev, amrex::Real dt)
{
    for (amrex::MFIter mfi(rate, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        auto r = rate.array(mfi);
        auto a = accum.const_array(mfi);
        auto p = prev.const_array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            r(i, j, k) = fire_precip_rate_mm_hr(a(i, j, k), p(i, j, k), dt);
        });
    }
}

/**
 * LSFIRE FireHierarchy driven by ERF. Geometry, grids and fire parameters come from
 * FireLSFIRE. Before the fire grid advances, it receives the ERF surface wind, its height
 * and the terrain height of ERF level 0 (bilinear between the ERF cell centres), the near-surface
 * moisture forcing and its fuel map. It accumulates the fluxes for their time average over an
 * interval.
 */
class ERFFireHierarchy : public FireHierarchy
{
public:
    ERFFireHierarchy (const amrex::Geometry& fire_l0_geom, const amrex::AmrInfo& info,
                      const LSFIRE::Config& config, int fire_ref_ratio, bool atmospheric,
                      amrex::Real ign_x, amrex::Real ign_y, amrex::Real ign_radius, amrex::Real ign_time)
        : FireHierarchy(fire_l0_geom, info), m_fire_ref_ratio(fire_ref_ratio), m_atmospheric(atmospheric)
    {
        // FireLSFIRE's parsing of fire.* stays authoritative for the engine config
        m_fire_config     = config;
        m_ignition_x      = ign_x;
        m_ignition_y      = ign_y;
        m_ignition_radius = ign_radius;
        m_ignition_time   = ign_time;
    }

    /** ERF 2D fields (the k = 0 slabs of ERF level 0): wind, its height above ground
     *  (may be null) and terrain height. Used until the next call. */
    void SetAtmosphere (const amrex::MultiFab* u, const amrex::MultiFab* v,
                        const amrex::MultiFab* height, const amrex::MultiFab* terrain)
    {
        m_src_u = u; m_src_v = v; m_src_h = height; m_src_terrain = terrain;
        m_atm_serial++;
    }
    void ClearAtmosphere () { m_src_u = m_src_v = m_src_h = m_src_terrain = nullptr; }

    /** ERF 2D near-surface fields (same layout as the wind) for the dead fuel moisture model:
     *  air temperature [K], relative humidity [0-1], rain rate [mm/h] (may be null). */
    void SetMoistureForcing (const amrex::MultiFab* T, const amrex::MultiFab* rh, const amrex::MultiFab* rain)
    {
        m_src_T = T; m_src_rh = rh; m_src_rain = rain;
        m_fmc_serial++;
    }
    void ClearMoistureForcing () { m_src_T = m_src_rh = m_src_rain = nullptr; }

    /** Fuel map on the fire grid. */
    void SetFuel (const amrex::iMultiFab* fuel_l0) { m_fuel_l0 = fuel_l0; }

    /** Area-ignition mask on the fire grid. */
    void SetAreaIgnition (const amrex::iMultiFab* mask_l0) { SetIgnitionMask(0, mask_l0); }

    /** Accumulate the heat and vapor fluxes x dt between Begin and End. */
    void BeginFluxAverage () {
        if (!m_acc_heat.ok() || m_acc_heat.boxArray() != boxArray(0) || m_acc_heat.DistributionMap() != DistributionMap(0)) {
            m_acc_heat.define(boxArray(0), DistributionMap(0), 1, 0, HostAccessible());
            m_acc_moist.define(boxArray(0), DistributionMap(0), 1, 0, HostAccessible());
            m_tmp_flux.define(boxArray(0), DistributionMap(0), 1, 0, HostAccessible());
        }
        m_acc_heat.setVal(0.0); m_acc_moist.setVal(0.0); m_acc_time = 0.0;
        m_accumulating = true;
    }
    /** Time-averaged fluxes over the interval (0 if no time elapsed) into level-0 MultiFabs. */
    void EndFluxAverage (amrex::MultiFab& heat_avg, amrex::MultiFab& moist_avg) {
        m_accumulating = false;
        heat_avg.setVal(0.0); moist_avg.setVal(0.0);
        if (m_acc_time > 0.0) {
            amrex::MultiFab::Saxpy(heat_avg,  1.0 / m_acc_time, m_acc_heat,  0, 0, 1, 0);
            amrex::MultiFab::Saxpy(moist_avg, 1.0 / m_acc_time, m_acc_moist, 0, 0, 1, 0);
        }
        amrex::Gpu::streamSynchronize();
    }

    /** Level fields last passed to the fire (plotting); null if none. */
    const amrex::MultiFab* LevelWindU (int lev) const { return lev < m_u.size() ? m_u[lev].get() : nullptr; }
    const amrex::MultiFab* LevelWindV (int lev) const { return lev < m_v.size() ? m_v[lev].get() : nullptr; }
    const amrex::MultiFab* LevelWindHeight (int lev) const { return (lev < m_h.size() && m_src_h_used) ? m_h[lev].get() : nullptr; }
    /** Dead fuel moisture forcing last given to a fire level's engine (air temperature [K], relative humidity
     *  [0-1]); null if none. */
    const amrex::MultiFab* LevelAirTemperature (int lev) const { return lev < m_T.size() ? m_T[lev].get() : nullptr; }
    const amrex::MultiFab* LevelRelativeHumidity (int lev) const { return lev < m_rh.size() ? m_rh[lev].get() : nullptr; }

protected:
    // Wind actually given to the fire grid
    void GetExtraPlotVarNames (amrex::Vector<std::string>& names) const override
    {
        if (m_atmospheric) { names.push_back("x_velocity"); names.push_back("y_velocity"); names.push_back("wind_height"); }
    }
    // Called for any fire level (LSFIRE may ask for every level): find the level by layout
    void FillExtraPlotVar (const std::string& name, amrex::MultiFab& mf) const override
    {
        for (int lev = 0; lev <= finest_level; ++lev) {
            if (mf.boxArray() != boxArray(lev) || mf.DistributionMap() != DistributionMap(lev)) { continue; }
            const amrex::MultiFab* src = (name == "x_velocity") ? LevelWindU(lev)
                                       : (name == "y_velocity") ? LevelWindV(lev) : LevelWindHeight(lev);
            if (src != nullptr) { amrex::MultiFab::Copy(mf, *src, 0, 0, 1, 0); }
            return;
        }
    }

    void AdvanceLevel (int lev, amrex::Real time, amrex::Real dt) override
    {
        if (m_src_u != nullptr && m_src_v != nullptr) {
            FillLevelAtmosphere(lev);
            const amrex::iMultiFab* fuel = m_fuel_l0;
            LevelEngine(lev).UpdateAtmosphericData(m_u[lev].get(), m_v[lev].get(),
                                                   m_src_terrain ? m_t[lev].get() : nullptr,
                                                   fuel, m_src_h ? m_h[lev].get() : nullptr);
        }
        if (m_src_T != nullptr && m_src_rh != nullptr) {
            FillLevelMoistureForcing(lev);
            LevelEngine(lev).SetMoistureForcing(*m_T[lev], *m_rh[lev], m_src_rain ? m_rain[lev].get() : nullptr);
        }
        FireHierarchy::AdvanceLevel(lev, time, dt);

        if (lev == 0 && m_accumulating) {
            amrex::Gpu::streamSynchronize();
            LevelEngine(0).GetHeatFlux(m_tmp_flux);
            amrex::MultiFab::Saxpy(m_acc_heat, dt, m_tmp_flux, 0, 0, 1, 0);
            amrex::Gpu::streamSynchronize();
            LevelEngine(0).GetMoistureFlux(m_tmp_flux);
            amrex::MultiFab::Saxpy(m_acc_moist, dt, m_tmp_flux, 0, 0, 1, 0);
            amrex::Gpu::streamSynchronize();
            m_acc_time += dt;
        }
    }

private:
    // Refinement of the fire grid relative to ERF level 0 in x (== y): erf.fire.grid_ratio
    int RatioToERF (int /*lev*/) const { return m_fire_ref_ratio; }

    // Copy an ERF 2D field onto fire level `lev`: ParallelCopy onto the level's layout
    // coarsened to ERF resolution, then each fire cell takes its ERF cell.
    void ToLevel (int lev, const amrex::MultiFab& src, std::unique_ptr<amrex::MultiFab>& dst) {
        const int r = RatioToERF(lev);
        amrex::BoxArray bac = boxArray(lev);
        bac.coarsen(amrex::IntVect(r, r, 1));
        amrex::MultiFab crse(bac, DistributionMap(lev), 1, 0);
        crse.ParallelCopy(src, 0, 0, 1);
        if (!dst || dst->boxArray() != boxArray(lev) || dst->DistributionMap() != DistributionMap(lev)) {
            dst = std::make_unique<amrex::MultiFab>(boxArray(lev), DistributionMap(lev), 1, 0, HostAccessible());
        }
        for (amrex::MFIter mfi(*dst, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            LaunchProlongNearest(mfi.tilebox(), r, crse.const_array(mfi), dst->array(mfi));
        }
    }

    // Terrain, wind and wind height onto fire level `lev`: bilinear between the ERF cell centres
    // (ERF_FireProlong.H). The slope the engine takes by differences on the fire grid is then smooth, not a
    // staircase, and the wind has no step at the ERF cell edges.
    void ToLevelBilinear (int lev, const amrex::MultiFab& src, std::unique_ptr<amrex::MultiFab>& dst) {
        if (!dst || dst->boxArray() != boxArray(lev) || dst->DistributionMap() != DistributionMap(lev)) {
            dst = std::make_unique<amrex::MultiFab>(boxArray(lev), DistributionMap(lev), 1, 0, HostAccessible());
        }
        FireProlong::Bilinear(src, Geom(lev), RatioToERF(lev), *dst);
    }

    void FillLevelAtmosphere (int lev) {
        const int nlev = finest_level + 1;
        if (static_cast<int>(m_u.size()) < nlev) {
            m_u.resize(nlev); m_v.resize(nlev); m_h.resize(nlev); m_t.resize(nlev);
            m_filled_serial.resize(nlev, -1);
        }
        // wind fixed until the next SetAtmosphere, unless the level got new grids (dynamic fire levels)
        if (m_filled_serial[lev] == m_atm_serial && m_u[lev] && m_u[lev]->boxArray() == boxArray(lev)
            && m_u[lev]->DistributionMap() == DistributionMap(lev)) { return; }
        ToLevelBilinear(lev, *m_src_u, m_u[lev]);
        ToLevelBilinear(lev, *m_src_v, m_v[lev]);
        if (m_src_h)       { ToLevelBilinear(lev, *m_src_h, m_h[lev]); }
        if (m_src_terrain) { ToLevelBilinear(lev, *m_src_terrain, m_t[lev]); }
        m_src_h_used = (m_src_h != nullptr);
        amrex::Gpu::streamSynchronize();   // device kernels -> host reads in the engine
        m_filled_serial[lev] = m_atm_serial;
    }

    void FillLevelMoistureForcing (int lev) {
        const int nlev = finest_level + 1;
        if (static_cast<int>(m_T.size()) < nlev) {
            m_T.resize(nlev); m_rh.resize(nlev); m_rain.resize(nlev);
            m_fmc_filled_serial.resize(nlev, -1);
        }
        if (m_fmc_filled_serial[lev] == m_fmc_serial && m_T[lev] && m_T[lev]->boxArray() == boxArray(lev)
            && m_T[lev]->DistributionMap() == DistributionMap(lev)) { return; }
        ToLevel(lev, *m_src_T, m_T[lev]);
        ToLevel(lev, *m_src_rh, m_rh[lev]);
        if (m_src_rain) { ToLevel(lev, *m_src_rain, m_rain[lev]); }
        amrex::Gpu::streamSynchronize();
        m_fmc_filled_serial[lev] = m_fmc_serial;
    }

    int m_fire_ref_ratio = 1;
    bool m_atmospheric = false;
    const amrex::MultiFab* m_src_u = nullptr;
    const amrex::MultiFab* m_src_v = nullptr;
    const amrex::MultiFab* m_src_h = nullptr;
    const amrex::MultiFab* m_src_terrain = nullptr;
    bool m_src_h_used = false;
    long m_atm_serial = 0;
    amrex::Vector<long> m_filled_serial;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_u, m_v, m_h, m_t;   // per fire level
    const amrex::MultiFab* m_src_T = nullptr;
    const amrex::MultiFab* m_src_rh = nullptr;
    const amrex::MultiFab* m_src_rain = nullptr;
    long m_fmc_serial = 0;
    amrex::Vector<long> m_fmc_filled_serial;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_T, m_rh, m_rain;    // per fire level

    const amrex::iMultiFab* m_fuel_l0 = nullptr;

    bool m_accumulating = false;
    amrex::Real m_acc_time = 0.0;
    amrex::MultiFab m_acc_heat, m_acc_moist, m_tmp_flux;
};

// ============================================
// FireLSFIRE: the FireEngine behind ERF's fire coupling
// ============================================

FireLSFIRE::FireLSFIRE (const FireCouplingParams& coupling)
    : m_coupling(coupling)
{
    read_inputs();
    if (m_verbosity > 0 && amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Print() << "\n========================================\n"
                       << "LSFIRE fire engine configuration\n"
                       << "========================================\n";
        print_config();
        amrex::Print() << "========================================\n\n";
    }
}

FireLSFIRE::~FireLSFIRE () = default;

LSFIRE::FireEngine& FireLSFIRE::Engine0 () const { return m_hier->LevelEngine(0); }

void
FireLSFIRE::verify_prerequisites (const ERF& erf, int lev)
{
    // The fire grid refines ERF level 0 (checked in initialize)
    amrex::ignore_unused(erf, lev);
    // With N > 1 the mean flux of an update is handed to ERF for the N steps after it,
    // not the mean over each ERF step that FireFluxes asks for: allowed only when no
    // flux reaches the atmosphere
    if (m_coupling.injects_flux() && m_subcycle_interval > 1) {
        amrex::Abort("[FIRE] lsfire: fire.subcycle_interval > 1 needs erf.fire.coupling_type = passive"
                     " (got " + m_coupling.coupling_type + ")");
    }
}

void
FireLSFIRE::initialize (const ERF& erf, int lev, const FireGrid& fg,
                         const SurfaceLayer* /*surface_layer*/, const amrex::MultiFab* z_phys_nd_atm)
{
    // ---- The k = 0 slabs of ERF level 0, for the wind and terrain handed to the fire ----
    m_geom_atm  = erf.Geom(lev);
    m_dm_atm    = erf.DistributionMap(lev);
    m_z_phys_nd = z_phys_nd_atm;
    {
        const int klo = m_geom_atm.Domain().smallEnd(2);
        amrex::BoxList bl = erf.boxArray(lev).boxList();
        for (amrex::Box& b : bl) { b.setSmall(2, klo); b.setBig(2, klo); }
        m_ba_atm_2d = amrex::BoxArray(std::move(bl));
    }
    m_u_k0.define(m_ba_atm_2d, m_dm_atm, 1, 0, HostAccessible());
    m_v_k0.define(m_ba_atm_2d, m_dm_atm, 1, 0, HostAccessible());
    m_h_k0.define(m_ba_atm_2d, m_dm_atm, 1, 0, HostAccessible());
    m_terrain_k0.define(m_ba_atm_2d, m_dm_atm, 1, 0, HostAccessible());
    if (m_fmc_timelag && m_fmc_use_rain) {
        m_rain_k0.define(m_ba_atm_2d, m_dm_atm, 1, 0, HostAccessible());
        m_precip_prev_k0.define(m_ba_atm_2d, m_dm_atm, 1, 0, HostAccessible());
        m_rain_k0.setVal(0.0);
        m_precip_prev_k0.setVal(0.0);   // every microphysics accumulator starts at zero
    }

    // ---- The fire grid ----
    // The coupler's FireGrid is the boxes of ERF level 0 at k = 0 refined by erf.fire.grid_ratio on the
    // same ranks: fire cell (i, j) lies in ERF cell (i / C, j / C). LSFIRE's fire grid has no periodic wrap.
    if (lev != 0 || fg.atm_lo != amrex::IntVect(0, 0, 0) || fg.ba.numPts() != fg.geom.Domain().numPts()) {
        amrex::Abort("[FIRE] lsfire: the fire grid must refine the whole of ERF level 0 (erf.fire.anchor_level = 0)");
    }
    m_ba_fire = fg.ba;
    m_dm_fire = fg.dm;
    {
        amrex::Array<int, AMREX_SPACEDIM> is_per = {0, 0, 0};
        m_geom_fire = amrex::Geometry(fg.geom.Domain(), fg.geom.ProbDomain(), fg.geom.Coord(), is_per);
    }
    for (amrex::MultiFab* mf : {&m_heat_flux_fire, &m_moist_flux_fire, &m_latent_flux_fire,
                                &m_U_fire, &m_V_fire, &m_H_fire}) {
        mf->define(m_ba_fire, m_dm_fire, 1, 0, HostAccessible());
        mf->setVal(0.0);
    }
    // Interval output: sums start at zero at t = 0; the forcing is the uniform one until the
    // engine's first forcing
    for (amrex::MultiFab* mf : {&m_sum_heat, &m_sum_moist, &m_sum_latent}) {
        mf->define(m_ba_fire, m_dm_fire, 1, 0, HostAccessible());
        mf->setVal(0.0);
    }
    m_sum_time = 0.0;
    m_T_fire.define(m_ba_fire, m_dm_fire, 1, 0, HostAccessible());
    m_RH_fire.define(m_ba_fire, m_dm_fire, 1, 0, HostAccessible());
    m_T_fire.setVal(m_T_const);
    m_RH_fire.setVal(m_RH_const);

    // ---- LSFIRE configuration ----
    m_config.cfl                = m_cfl;
    m_config.band_thickness     = m_band_thickness;
    m_config.fuel_model_source  = m_fuel_model_source;
    m_config.uniform_fuel_id    = m_uniform_fuel_id;
    m_config.fuel_database_path = m_fuel_database_path;
    if (m_fire_mode == "constant_wind") {
        m_config.use_constant_wind = true;
        m_config.wind_u      = m_constant_wind_u;
        m_config.wind_v      = m_constant_wind_v;
        m_config.wind_height = m_wind_height;
    } else {
        m_config.use_constant_wind = false;
    }
    m_config.m1   = m_fuel_moisture_1hr;
    m_config.m10  = m_fuel_moisture_10hr;
    m_config.m100 = m_fuel_moisture_100hr;
    m_config.mlh  = m_fuel_moisture_live_herb;
    m_config.mlw  = m_fuel_moisture_live_woody;
    m_config.slope_x = m_uniform_slope_x;
    m_config.slope_y = m_uniform_slope_y;
    m_config.wind_data_scale_factor = m_wind_data_scale_factor;
    if (m_use_atmos_wind_height_override) { m_config.atmos_wind_height = m_atmos_wind_height; }
    m_config.terrain_scale_factor    = m_terrain_scale_factor;
    m_config.ignition_radius = m_ignition_radius;
    // The one-time warning when the front reaches the edge of the fire grid
    m_config.region_edge_note = "The fire grid is the whole ERF domain; enlarge the domain to let the fire spread further";
    if (m_ignition_type == "point") {
        // A point ignition must lie on the fire grid
        const auto plo = m_geom_fire.ProbLoArray();
        const auto dxf = m_geom_fire.CellSizeArray();
        const amrex::IntVect cell(static_cast<int>(std::floor((m_ignition_x - plo[0]) / dxf[0])),
                                  static_cast<int>(std::floor((m_ignition_y - plo[1]) / dxf[1])), 0);
        if (!m_ba_fire.contains(cell)) {
            std::ostringstream os;
            os << "[FIRE] lsfire: the ignition point (fire.ignition_x, fire.ignition_y) = (" << m_ignition_x << ", "
               << m_ignition_y << ") m is outside the fire grid (the ERF domain)";
            amrex::Abort(os.str());
        }
    }

    // ---- The fire grid of LSFIRE (one level; it refines ERF level 0 by erf.fire.grid_ratio) ----
    {
        amrex::AmrInfo fire_info;
        fire_info.max_level = 0;
        fire_info.ref_ratio.assign(1, amrex::IntVect(2, 2, 1));
        fire_info.blocking_factor.assign(1, amrex::IntVect(2, 2, 1));
        fire_info.max_grid_size.assign(1, amrex::IntVect(64, 64, 1));
        fire_info.n_error_buf.assign(1, amrex::IntVect(1, 1, 0));
        m_hier = std::make_unique<ERFFireHierarchy>(m_geom_fire, fire_info, m_config, fg.C,
                                                    !m_config.use_constant_wind,
                                                    m_ignition_x, m_ignition_y,
                                                    m_ignition_radius, m_ignition_time);
    }

#ifdef ERF_USE_NETCDF
    if (m_fuel_model_source == "landfire") { load_fuel_data(m_geom_fire, m_ba_fire, m_dm_fire); }
    if (m_ignition_type == "area") {
        if (m_nc_ignition_file.empty()) { amrex::Abort("fire.ignition_type = area requires fire.nc_ignition_file"); }
        load_ignition_data(m_geom_fire, m_ba_fire, m_dm_fire);
    }
#else
    if (m_fuel_model_source == "landfire") {
        amrex::Abort("fire.fuel_model_source = landfire requires NetCDF support (ERF_USE_NETCDF)");
    }
    if (m_ignition_type == "area") {
        amrex::Abort("fire.ignition_type = area requires NetCDF support (ERF_USE_NETCDF)");
    }
#endif

    if (m_fuel_model_source == "landfire") { m_hier->SetFuel(m_fuel_model_lev[0].get()); }
    if (m_ignition_type == "area")         { m_hier->SetAreaIgnition(m_ignition_mask_lev[0].get()); }
    m_hier->InitData(m_ba_fire, m_dm_fire);

    m_initialized = true;
    if (m_verbosity > 0 && amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Print() << "[FIRE] lsfire initialized: mode " << m_fire_mode
                       << ", fire grid " << m_geom_fire.Domain()
                       << ", cell " << m_geom_fire.CellSize()[0] << " m\n";
    }
}

void
FireLSFIRE::advance (const FireForcing& forcing)
{
    if (!m_initialized) { amrex::Abort("[FIRE] lsfire: advance() called before initialize()"); }

    m_accumulated_dt += forcing.dt;
    m_atmo_step_count++;
    m_current_time = forcing.time + forcing.dt;

    // fire.subcycle_interval: the fire updates every N ERF steps over the time
    // accumulated since its last update. On the steps between, the fluxes of the
    // last update stay in place (FireFluxes asks for a mean over the ERF step;
    // with N > 1 the update's mean is handed over for the N steps after it).
    if (m_atmo_step_count % m_subcycle_interval != 0) {
        if (m_verbosity > 1) {
            amrex::Print() << "  [Fire subcycling] no fire update this step, accumulated dt = "
                           << m_accumulated_dt << " s\n";
        }
        accumulate_interval(forcing.dt);   // the fluxes of the last update are handed to ERF again
        return;
    }
    const amrex::Real fire_dt = m_accumulated_dt;
    m_accumulated_dt = 0.0;

    if (!m_config.use_constant_wind) {
        // The wind of the lowest ERF cell and its height above that column's
        // ground, and the cell-centre height of that cell as the terrain
        extract_fire_wind_k0(m_u_k0, m_v_k0, m_h_k0, forcing.xvel, forcing.yvel,
                             forcing.z_phys_cc, m_z_phys_nd, m_geom_atm);
        fire_copy_k0_plane(m_terrain_k0, forcing.z_phys_cc);
        amrex::Gpu::streamSynchronize();   // device kernels -> host reads in the engine
        // fire.atmos_wind_height (a fixed height) overrides the per-column height
        m_hier->SetAtmosphere(&m_u_k0, &m_v_k0, m_use_atmos_wind_height_override ? nullptr : &m_h_k0,
                              &m_terrain_k0);
    }

    if (m_fmc_timelag) {
        // Dead fuel moisture forcing: T and RH of the lowest ERF cell, and the rain rate since
        // the last fire update from the change of the surface precipitation accumulation
        const amrex::MultiFab* rain = nullptr;
        if (m_fmc_use_rain) {
            if (forcing.precip_accum_k0 == nullptr) {
                amrex::Abort("[FIRE] lsfire: fire.moisture.use_rain needs the surface precipitation from ERF");
            }
            amrex::MultiFab accum(m_ba_atm_2d, m_dm_atm, 1, 0, HostAccessible());
            accum.ParallelCopy(*forcing.precip_accum_k0, 0, 0, 1);
            fire_rain_rate_k0(m_rain_k0, accum, m_precip_prev_k0, fire_dt);
            amrex::MultiFab::Copy(m_precip_prev_k0, accum, 0, 0, 1, 0);
            amrex::Gpu::streamSynchronize();
            rain = &m_rain_k0;
        }
        m_hier->SetMoistureForcing(&forcing.T_k0, &forcing.RH_k0, rain);
    }

    // The fire-level-0 fluxes, averaged over every fire step of the update. One fire step per update (the
    // interval since the last one); the engine takes CFL substeps (fire.cfl) inside it. Without the step the
    // hierarchy would split it into steps of its standalone fallback size, fire.cfl * dx / 10 m/s.
    m_hier->BeginFluxAverage();
    m_hier->AdvanceTo(m_current_time, fire_dt);
    m_hier->EndFluxAverage(m_heat_flux_fire, m_moist_flux_fire);

    // The coupling takes the latent heat flux [W/m2]: the vapour mass flux
    // times ERF's L_v, which the coupling divides by again (exact round trip)
    amrex::MultiFab::Copy(m_latent_flux_fire, m_moist_flux_fire, 0, 0, 1, 0);
    m_latent_flux_fire.mult(L_v);
    amrex::Gpu::streamSynchronize();

    if (m_verbosity > 1) {   // sum() is an MPI reduction: all ranks
        const auto dxf = m_geom_fire.CellSizeArray();
        const amrex::Real released = m_heat_flux_fire.sum(0) * dxf[0] * dxf[1] * fire_dt;
        const amrex::Real water    = m_moist_flux_fire.sum(0) * dxf[0] * dxf[1] * fire_dt;
        amrex::Print() << "Fire: heat released by fire level 0 over the last " << fire_dt
                       << " s = " << std::setprecision(12) << released << " J, water vapour = "
                       << water << " kg" << std::endl;
    }

    if (!m_config.use_constant_wind) {
        // Fire-level-0 wind (and height) for the fire plotfile
        if (m_hier->LevelWindU(0)) {
            amrex::MultiFab::Copy(m_U_fire, *m_hier->LevelWindU(0), 0, 0, 1, 0);
            amrex::MultiFab::Copy(m_V_fire, *m_hier->LevelWindV(0), 0, 0, 1, 0);
        }
        if (m_hier->LevelWindHeight(0)) {
            amrex::MultiFab::Copy(m_H_fire, *m_hier->LevelWindHeight(0), 0, 0, 1, 0);
        }
        m_hier->ClearAtmosphere();
    }
    if (m_fmc_timelag) {
        // The forcing fire level 0's engine now holds, for the fire plotfile
        const amrex::MultiFab* T = m_hier->LevelAirTemperature(0);
        const amrex::MultiFab* rh = m_hier->LevelRelativeHumidity(0);
        if (T != nullptr && rh != nullptr && T->boxArray() == m_ba_fire && T->DistributionMap() == m_dm_fire) {
            amrex::MultiFab::Copy(m_T_fire, *T, 0, 0, 1, 0);
            amrex::MultiFab::Copy(m_RH_fire, *rh, 0, 0, 1, 0);
            amrex::Gpu::streamSynchronize();
        }
        m_hier->ClearMoistureForcing();
    }
    accumulate_interval(forcing.dt);

    if (m_verbosity > 1) {   // MPI reductions: every rank calls them
        const amrex::Real fire_area = m_hier->GetCompositeBurnedArea();
        const int narrow_band_size  = Engine0().GetNarrowBandSize();
        amrex::Print() << "   Fire: t = " << m_current_time << " s, area = " << fire_area
                       << " m2, active cells = " << narrow_band_size << "\n";
    }
}

void
FireLSFIRE::fill_fluxes (FireFluxes& fluxes)
{
    fluxes.sensible = &m_heat_flux_fire;
    fluxes.latent   = &m_latent_flux_fire;
}

void
FireLSFIRE::accumulate_interval (amrex::Real dt)
{
    // The values handed to ERF this coupling step (fill_fluxes), weighted by its dt
    amrex::MultiFab::Saxpy(m_sum_heat,   dt, m_heat_flux_fire,   0, 0, 1, 0);
    amrex::MultiFab::Saxpy(m_sum_moist,  dt, m_moist_flux_fire,  0, 0, 1, 0);
    amrex::MultiFab::Saxpy(m_sum_latent, dt, m_latent_flux_fire, 0, 0, 1, 0);
    amrex::Gpu::streamSynchronize();
    m_sum_time += dt;
}

bool
FireLSFIRE::fill_interval_var (const std::string& name, amrex::MultiFab& dst) const
{
    const amrex::MultiFab* sum = (name == "fire_heat_flux_mean")     ? &m_sum_heat
                               : (name == "fire_moisture_flux_mean") ? &m_sum_moist
                               : (name == "fire_latent_flux_mean")   ? &m_sum_latent : nullptr;
    if (sum != nullptr) {
        dst.setVal(0.0);
        if (m_sum_time > 0.0) { amrex::MultiFab::Saxpy(dst, 1.0 / m_sum_time, *sum, 0, 0, 1, 0); }
    } else if (name == "fire_air_temperature") {
        amrex::MultiFab::Copy(dst, m_T_fire, 0, 0, 1, 0);
    } else if (name == "fire_relative_humidity") {
        amrex::MultiFab::Copy(dst, m_RH_fire, 0, 0, 1, 0);
    } else {
        return false;
    }
    if (!m_fmc_timelag && !m_forcing_note_printed
        && (name == "fire_air_temperature" || name == "fire_relative_humidity")) {
        m_forcing_note_printed = true;
        amrex::Print() << "[FIRE] lsfire: fire.moisture.model = constant: no moisture forcing is given to the engine;"
                       << " fire_air_temperature and fire_relative_humidity are the constants " << m_T_const
                       << " K and " << m_RH_const << " (" << m_forcing_const_note << ")\n";
    }
    amrex::Gpu::streamSynchronize();
    return true;
}

amrex::Real
FireLSFIRE::burned_area () const
{
    return m_initialized ? m_hier->GetCompositeBurnedArea() : amrex::Real(0.0);
}

std::vector<std::string>
FireLSFIRE::plot_var_names () const
{
    // Known before initialize(): ERF asks while it reads erf.plot_vars_*
    std::vector<std::string> names;
    for (const auto& n : LSFIRE::FireEngine::GetPlotVarNames()) { names.push_back(n); }
    return names;
}

const amrex::MultiFab*
FireLSFIRE::plot_var (const std::string& name) const
{
    if (!m_initialized) { return nullptr; }
    auto& mf = m_plot_cache[name];
    if (!mf) { mf = std::make_unique<amrex::MultiFab>(m_ba_fire, m_dm_fire, 1, 0, HostAccessible()); }
    mf->setVal(0.0);
    amrex::Gpu::streamSynchronize();   // setVal kernel before host writes in the engine
    if (name == "fire_heat_flux") {
        amrex::MultiFab::Copy(*mf, m_heat_flux_fire, 0, 0, 1, 0);       // the flux handed to ERF
    } else if (name == "fire_moisture_flux") {
        amrex::MultiFab::Copy(*mf, m_moist_flux_fire, 0, 0, 1, 0);
    } else {
        Engine0().FillPlotVar(name, *mf);
    }
    amrex::Gpu::streamSynchronize();
    return mf.get();
}

void
FireLSFIRE::write_plotfile (const std::string& plotfile_prefix, amrex::Real time, int step) const
{
    if (!m_initialized || !m_hier) { return; }
    // Barrier segment counts, every output
    if (Engine0().BarriersEnabled()) { amrex::Print() << "Fire: " << Engine0().BarrierSummary() << "\n"; }

    // fire.fire_plot_vars_1, or the engine's default set
    amrex::Vector<std::string> var_names;
    if (!m_fire_plot_vars.empty()) {
        var_names = m_fire_plot_vars;
    } else {
        for (const auto& n : LSFIRE::FireEngine::GetPlotVarNames()) { var_names.push_back(n); }
        for (const auto& n : IntervalVarNames()) { var_names.push_back(n); }
    }
    const int ncomp = static_cast<int>(var_names.size());
    amrex::MultiFab mf(m_ba_fire, m_dm_fire, ncomp, 0, HostAccessible());
    mf.setVal(0.0);
    for (int c = 0; c < ncomp; ++c) {
        amrex::MultiFab tmp(m_ba_fire, m_dm_fire, 1, 0, HostAccessible());
        tmp.setVal(0.0);
        amrex::Gpu::streamSynchronize();   // setVal kernel before host writes in FillPlotVar
        if (var_names[c] == "x_velocity") {
            amrex::MultiFab::Copy(tmp, m_U_fire, 0, 0, 1, 0);
        } else if (var_names[c] == "y_velocity") {
            amrex::MultiFab::Copy(tmp, m_V_fire, 0, 0, 1, 0);
        } else if (var_names[c] == "wind_height") {
            amrex::MultiFab::Copy(tmp, m_H_fire, 0, 0, 1, 0);
        } else if (var_names[c] == "fire_heat_flux") {
            amrex::MultiFab::Copy(tmp, m_heat_flux_fire, 0, 0, 1, 0);
        } else if (var_names[c] == "fire_moisture_flux") {
            amrex::MultiFab::Copy(tmp, m_moist_flux_fire, 0, 0, 1, 0);
        } else if (fill_interval_var(var_names[c], tmp)) {
            // interval means and moisture forcing
        } else {
            Engine0().FillPlotVar(var_names[c], tmp);
            amrex::Gpu::streamSynchronize();
        }
        amrex::MultiFab::Copy(mf, tmp, 0, c, 1, 0);
    }
    const std::string pltname = amrex::Concatenate(plotfile_prefix, step, 7);
    if (amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Print() << "Fire: writing fire plotfile " << pltname << " (fire grid " << m_geom_fire.Domain() << ")\n";
    }
    amrex::WriteSingleLevelPlotfile(pltname, mf, var_names, m_geom_fire, time, step);

    // The next interval starts
    for (amrex::MultiFab* m : {&m_sum_heat, &m_sum_moist, &m_sum_latent}) { m->setVal(0.0); }
    m_sum_time = 0.0;
    amrex::Gpu::streamSynchronize();
}

// ============================================
// INPUTS
// ============================================

void
FireLSFIRE::read_inputs ()
{
    amrex::ParmParse pp("fire");

    // Wind source: constant_wind (fire.constant_wind_u/v) or atmospheric (the ERF k = 0 wind)
    pp.query("mode", m_fire_mode);
    if (m_fire_mode != "constant_wind" && m_fire_mode != "atmospheric") {
        amrex::Abort("fire.mode must be 'constant_wind' or 'atmospheric', got: " + m_fire_mode);
    }

    pp.queryarr("fire_plot_vars_1", m_fire_plot_vars);

    pp.query("fuel_model_source", m_fuel_model_source);
    if (m_fuel_model_source != "uniform" && m_fuel_model_source != "landfire") {
        amrex::Abort("fire.fuel_model_source must be 'uniform' or 'landfire', got: " + m_fuel_model_source);
    }
    pp.query("nc_fuel_file", m_nc_fuel_file);
    if (m_fuel_model_source == "landfire" && m_nc_fuel_file.empty()) {
        amrex::Abort("fire.fuel_model_source='landfire' requires fire.nc_fuel_file to be specified!");
    }
    pp.query("uniform_fuel_id", m_uniform_fuel_id);
    pp.query("fuel_database_path", m_fuel_database_path);

    pp.query("constant_wind_u", m_constant_wind_u);
    pp.query("constant_wind_v", m_constant_wind_v);
    pp.query("wind_height", m_wind_height);
    // Height above ground of the atmospheric wind. Default: the actual height of
    // the ERF k = 0 cell centre (per column); set only to impose a fixed height.
    m_use_atmos_wind_height_override = pp.query("atmos_wind_height", m_atmos_wind_height);

    pp.query("fuel_moisture_1hr", m_fuel_moisture_1hr);
    pp.query("fuel_moisture_10hr", m_fuel_moisture_10hr);
    pp.query("fuel_moisture_100hr", m_fuel_moisture_100hr);
    pp.query("fuel_moisture_live_herb", m_fuel_moisture_live_herb);
    pp.query("fuel_moisture_live_woody", m_fuel_moisture_live_woody);
    {
        // Dead fuel moisture model (read again by the engine; here for the rain request)
        amrex::ParmParse pm("fire.moisture");
        std::string model = "constant";
        pm.query("model", model);
        m_fmc_timelag = (model == "timelag");
        pm.query("use_rain", m_fmc_use_rain);
        // The uniform forcing the engine uses without a driver's (the forcing variables of the fire
        // plotfile before the first forcing, and with fire.moisture.model = constant)
        const bool have_T = pm.query("air_temperature", m_T_const);
        if (!have_T) { amrex::ParmParse("fire.heat_release").query("air_temperature", m_T_const); }
        const bool have_RH = pm.query("relative_humidity", m_RH_const);
        m_forcing_const_note = std::string(have_T ? "fire.moisture.air_temperature"
                                                  : "fire.heat_release.air_temperature or its default")
                             + (have_RH ? ", fire.moisture.relative_humidity" : "; no relative humidity is used: 0");
    }

    pp.query("uniform_slope_x", m_uniform_slope_x);
    pp.query("uniform_slope_y", m_uniform_slope_y);

    pp.query("ignition_type", m_ignition_type);
    pp.query("ignition_x", m_ignition_x);
    pp.query("ignition_y", m_ignition_y);
    pp.query("ignition_radius", m_ignition_radius);
    pp.query("ignition_time", m_ignition_time);
    pp.query("nc_ignition_file", m_nc_ignition_file);
    pp.query("ignition_time_index", m_ignition_time_index);

    pp.query("cfl", m_cfl);
    pp.query("band_thickness", m_band_thickness);
    pp.query("wind_data_scale_factor", m_wind_data_scale_factor);

    pp.query("terrain_scale_factor",    m_terrain_scale_factor);

    pp.query("subcycle_interval", m_subcycle_interval);
    if (m_subcycle_interval < 1) {
        amrex::Abort("fire.subcycle_interval must be >= 1, got " + std::to_string(m_subcycle_interval));
    }
    pp.query("smoke_heat_per_kg", m_smoke_heat_per_kg);
    if (!(m_smoke_heat_per_kg > 0.0)) {
        amrex::Abort("fire.smoke_heat_per_kg must be > 0");
    }
    pp.query("verbosity", m_verbosity);
}

void
FireLSFIRE::print_config () const
{
    amrex::Print() << "  Fire mode: " << m_fire_mode << "\n";
    amrex::Print() << "  Fire grid ratio (erf.fire.grid_ratio): " << m_coupling.grid_ratio << "\n";
    amrex::Print() << "  Coupling type (erf.fire.coupling_type): " << m_coupling.coupling_type << "\n";
    amrex::Print() << "  Fuel model source: " << m_fuel_model_source << "\n";
    if (m_fuel_model_source == "uniform") {
        amrex::Print() << "    Uniform fuel ID: " << m_uniform_fuel_id << "\n";
    } else {
        amrex::Print() << "    LANDFIRE file: " << m_nc_fuel_file << "\n";
    }
    if (!m_fuel_database_path.empty()) {
        amrex::Print() << "  Fuel database: " << m_fuel_database_path << "\n";
    }
    if (m_fire_mode == "constant_wind") {
        amrex::Print() << "  Wind: (" << m_constant_wind_u << ", " << m_constant_wind_v << ") m/s at "
                       << m_wind_height << " m\n";
    }
    amrex::Print() << "  Fuel moisture: 1hr " << m_fuel_moisture_1hr << ", 10hr " << m_fuel_moisture_10hr
                   << ", 100hr " << m_fuel_moisture_100hr << ", live herb " << m_fuel_moisture_live_herb
                   << ", live woody " << m_fuel_moisture_live_woody << "\n";
    if (m_uniform_slope_x != 0.0 || m_uniform_slope_y != 0.0) {
        amrex::Print() << "  Uniform slope: (" << m_uniform_slope_x << ", " << m_uniform_slope_y << ")\n";
    }
    amrex::Print() << "  Ignition: " << m_ignition_type;
    if (m_ignition_type == "point") {
        amrex::Print() << " at (" << m_ignition_x << ", " << m_ignition_y << ") m, radius "
                       << m_ignition_radius << " m";
    } else if (m_ignition_type == "arrival") {
        // The fire engine replays the arrival-time field of fire.arrival.file
        std::string file;
        amrex::ParmParse("fire.arrival").query("file", file);
        amrex::Print() << " (replay of the arrival-time field " << file << ")";
    } else {
        amrex::Print() << " from " << m_nc_ignition_file << " (time index " << m_ignition_time_index << ")";
    }
    amrex::Print() << ", t = " << m_ignition_time << " s\n";
    amrex::Print() << "  CFL " << m_cfl << ", band thickness " << m_band_thickness << " cells\n";
    if (m_subcycle_interval > 1) {
        amrex::Print() << "  Subcycling: fire updates every " << m_subcycle_interval << " ERF steps\n";
    }
    amrex::Print() << "  Wind data scale factor " << m_wind_data_scale_factor
                   << ", terrain_scale_factor " << m_terrain_scale_factor << "\n";
}

ERF_REGISTER_FIRE_ENGINE(FireLSFIRE, "lsfire")

#ifdef ERF_USE_NETCDF
void FireLSFIRE::load_fuel_data(const amrex::Geometry& geom,
                                 const amrex::BoxArray& ba,
                                 const amrex::DistributionMapping& dm)
{
    using namespace amrex;

    if (m_verbosity > 0 && ParallelDescriptor::IOProcessor()) {
        Print() << "Fire: Loading LANDFIRE fuel data from " << m_nc_fuel_file << "\n";
    }

    // Allocate fuel data storage for this level
    m_fuel_model_lev.resize(1);  // Single level for now
    IntVect ngv(0, 0, 0);  // No ghost cells for static data
    m_fuel_model_lev[0] = std::make_unique<iMultiFab>(ba, dm, 1, ngv, HostAccessible());

    // Read fuel data from NetCDF on IO processor
    Box domain = geom.Domain();
    IArrayBox NC_fuel_iab;

    int success = read_static_fuel_from_netcdf(domain, m_nc_fuel_file, NC_fuel_iab);

    if (success == 0) {
        Abort("Failed to read LANDFIRE fuel data from: " + m_nc_fuel_file);
    }

    // Distribute to all processors (pattern from ERF_InitFromMetgrid.cpp:242-258)
    Box src_box = NC_fuel_iab.box();
    CheckWholeDomainFile(src_box, domain, "fire.nc_fuel_file = " + m_nc_fuel_file);
    int i_lo = src_box.smallEnd(0);
    int i_hi = src_box.bigEnd(0);
    int j_lo = src_box.smallEnd(1);
    int j_hi = src_box.bigEnd(1);

    for (MFIter mfi(*m_fuel_model_lev[0], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box gtbx = mfi.growntilebox();
        IArrayBox& dst = (*m_fuel_model_lev[0])[mfi];
        const Array4<int>& dst_arr = dst.array();
        const Array4<const int>& src_arr = NC_fuel_iab.const_array();

        LaunchFillFromNCKernel(gtbx, dst_arr, src_arr, i_lo, i_hi, j_lo, j_hi);
    }

    m_fuel_model_lev[0]->FillBoundary(geom.periodicity());
    amrex::Gpu::streamSynchronize();  // fill kernels -> host reads in the engine

    if (m_verbosity > 0 && ParallelDescriptor::IOProcessor()) {
        Print() << "Fire: LANDFIRE fuel data loaded successfully\n";
    }
}

void FireLSFIRE::load_ignition_data(const amrex::Geometry& geom,
                                     const amrex::BoxArray& ba,
                                     const amrex::DistributionMapping& dm)
{
    using namespace amrex;

    if (m_verbosity > 0 && ParallelDescriptor::IOProcessor()) {
        Print() << "Fire: Loading ignition mask from " << m_nc_ignition_file << "\n";
    }

    // Allocate ignition mask storage for this level
    m_ignition_mask_lev.resize(1);  // Single level for now
    IntVect ngv(0, 0, 0);  // No ghost cells for static data
    m_ignition_mask_lev[0] = std::make_unique<iMultiFab>(ba, dm, 1, ngv, HostAccessible());

    // Read ignition mask from NetCDF on IO processor
    Box domain = geom.Domain();
    IArrayBox NC_ign_iab;

    int success = read_ignition_from_netcdf(domain, m_nc_ignition_file, m_ignition_time_index, NC_ign_iab);

    if (success == 0) {
        Abort("Failed to read ignition mask from: " + m_nc_ignition_file);
    }

    // Distribute to all processors (same pattern as fuel data)
    Box src_box = NC_ign_iab.box();
    CheckWholeDomainFile(src_box, domain, "fire.nc_ignition_file = " + m_nc_ignition_file);
    int i_lo = src_box.smallEnd(0);
    int i_hi = src_box.bigEnd(0);
    int j_lo = src_box.smallEnd(1);
    int j_hi = src_box.bigEnd(1);

    int total_ignited = 0;
    for (MFIter mfi(*m_ignition_mask_lev[0], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box gtbx = mfi.growntilebox();
        IArrayBox& dst = (*m_ignition_mask_lev[0])[mfi];
        const Array4<int>& dst_arr = dst.array();
        const Array4<const int>& src_arr = NC_ign_iab.const_array();

        LaunchFillFromNCKernel(gtbx, dst_arr, src_arr, i_lo, i_hi, j_lo, j_hi);
        
        // Count ignited cells on this MFIter
        for (int j = gtbx.smallEnd(1); j <= gtbx.bigEnd(1); j++) {
            for (int i = gtbx.smallEnd(0); i <= gtbx.bigEnd(0); i++) {
                if (dst_arr(i,j,0) == 1) total_ignited++;
            }
        }
    }

    // Sum across all ranks
    ParallelDescriptor::ReduceIntSum(total_ignited);

    m_ignition_mask_lev[0]->FillBoundary(geom.periodicity());
    amrex::Gpu::streamSynchronize();  // fill kernels -> host reads in the engine

    if (m_verbosity > 0 && ParallelDescriptor::IOProcessor()) {
        Print() << "Fire: Ignition mask loaded successfully (" << total_ignited << " cells to ignite)\n";
    }
}
#endif
