/**
 * @file LsfireAmrCoreMetgrid.cpp
 * @brief Implementation of LsfireAmrCoreMetgrid
 */

#include "LsfireAmrCoreMetgrid.H"
#include <AMReX_BLProfiler.H>

#ifdef ERF_USE_NETCDF

#include <AMReX_Print.H>
#include <AMReX_ParmParse.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_TagBox.H>
#include <AMReX_Algorithm.H>
#include <AMReX_Math.H>


using namespace amrex;

// ============================================================================
// Constructor
// ============================================================================

LsfireAmrCoreMetgrid::LsfireAmrCoreMetgrid()
    : LsfireAmrCore()
{
    // Base ctor called ReadParameters() which hardcodes use_constant_wind=true.
    m_fire_config.use_constant_wind = false;

    // Suppress base-class point ignition; this class handles ignition.
    m_ignited = true;

    LoadMetgridParams();
}

// ============================================================================
// LoadMetgridParams
// ============================================================================

void LsfireAmrCoreMetgrid::LoadMetgridParams()
{
    {
        ParmParse pp("metgrid");
        pp.get("file_pattern", m_file_pattern);
        pp.get("start_time",   m_start_time);
        pp.query("interval_seconds", m_metgrid_dt);
        pp.query("read_wind_height", m_use_wind_height);
        // Height [m] above the ground of the met_em surface-level wind (UU/VV level 0 = the 10 m
        // wind of the HRRR/GFS/ERA5 Vtables). It is the input height of the 20-ft wind conversion unless
        // metgrid.read_wind_height = true (per-cell WIND_HEIGHT).
        pp.query("wind_height", m_wind_height);
        if (!(m_wind_height > 0.0)) { Abort("metgrid.wind_height must be > 0"); }
        m_fire_config.atmos_wind_height = m_wind_height;
        if (m_use_wind_height) {
            Print() << "  metgrid wind height: per-cell WIND_HEIGHT of the met_em files (metgrid.read_wind_height)\n";
        } else {
            Print() << "  metgrid wind height: " << m_wind_height << " m (metgrid.wind_height)\n";
        }
        if (m_metgrid_dt <= 0.0 || std::floor(m_metgrid_dt) != m_metgrid_dt)
            Abort("metgrid.interval_seconds must be a positive integer");
        // Time interpolation of the met_em wind (and WIND_HEIGHT) between files:
        //   metgrid.interp_method = step   (default) hold each file until the next one;
        //   metgrid.interp_method = linear linear in time between the current and the next file.
        std::string interp_method = "step";
        pp.query("interp_method", interp_method);
        if (interp_method != "step" && interp_method != "linear") {
            Abort("metgrid.interp_method must be step or linear, got '" + interp_method + "'");
        }
        m_use_linear_interp = (interp_method == "linear");
        m_linear_interp_requested = m_use_linear_interp;
        Print() << "  metgrid time interpolation: " << interp_method
                << (m_use_linear_interp ? " (linear in time between files)" : " (each file held until the next)")
                << "\n";
    }
    {
        ParmParse pp("fire");
        std::string ignition_type = "point";
        pp.query("ignition_type", ignition_type);
        m_area_ignition = (ignition_type == "area");
        m_arrival_ignition = (ignition_type == "arrival");   // the engine replays fire.arrival.file
        if (m_area_ignition) {
            pp.get("nc_ignition_file",    m_nc_ignition_file);
            pp.get("ignition_time_index", m_ignition_time_index);
        }
        if (m_fire_config.fuel_model_source == "landfire") {
            pp.get("nc_fuel_file", m_nc_fuel_file);
        }
    }
}

// ============================================================================
// InitData
// ============================================================================

void LsfireAmrCoreMetgrid::InitData()
{
    // Base class creates the fire grid and initialises the fire engine.
    LsfireAmrCore::InitData();

    int fire_lev = FireLevel();

    // Fire-level dimensions — for fuel/ignition (fine NetCDF files)
    m_fire_nx = Geom(fire_lev).Domain().length(0);
    m_fire_ny = Geom(fire_lev).Domain().length(1);

    // Wind/terrain grid: read the dimensions from the met_em file (the fire grid refines it by an integer
    // ratio, e.g. fire 1200x1200 @ 50 m, met_em 60x60 @ 1 km).
    {
        std::string met_file_0 = NetCDFUtils::format_filename_seconds(
            m_file_pattern, m_start_time, 0);
        if (!NetCDFUtils::get_metgrid_dims(met_file_0, m_data_nx, m_data_ny)) {
            // Fallback: assume L0 matches met_em (original assumption for AMR)
            m_data_nx = Geom(0).Domain().length(0);
            m_data_ny = Geom(0).Domain().length(1);
            if (ParallelDescriptor::IOProcessor())
                Print() << "  WARNING: Could not read met_em dims — using L0 dims\n";
        }
    }

    Print() << "LSFIRE metgrid driver: loading static data\n"
            << "  met_em wind/terrain grid: " << m_data_nx << "x" << m_data_ny << "\n"
            << "  fire level " << fire_lev << " (fuel/ignition): "
            << m_fire_nx << "x" << m_fire_ny << "\n";

    const BoxArray&          ba_fire = boxArray(fire_lev);
    const DistributionMapping& dm_fire = DistributionMap(fire_lev);

    // Dead fuel moisture forcing (fire.moisture.model = timelag): metgrid.moisture_forcing (default true
    // with the model on) takes TT/RH at level 0 of the met_em files; false keeps the uniform fire.moisture.*
    // constants. Ignored with the model off.
    {
        bool model_on = false;
        for (int lev = 0; lev <= finest_level; ++lev) {
            if (m_fire[lev]) { model_on = m_fire[lev]->FuelMoistureModelEnabled(); break; }
        }
        bool requested = model_on;
        ParmParse("metgrid").query("moisture_forcing", requested);
        m_moisture_forcing = model_on && requested;
        if (model_on) {
            Print() << "  Dead fuel moisture forcing: "
                    << (m_moisture_forcing ? "met_em TT [K] and RH [%] at level 0 (no rain), same files, time "
                                             "interpolation and mapping as the wind"
                                           : "uniform constants fire.moisture.* (metgrid.moisture_forcing = false)")
                    << "\n";
        }
    }

    LoadStaticData(ba_fire, dm_fire);
    LoadMetgridWind(0.0);
    // Wind at index=0 is now loaded. Schedule next update at t=3600s.
    m_next_metgrid_time = m_metgrid_dt;

    m_wind_u_level.resize(max_level + 1);
    m_wind_v_level.resize(max_level + 1);
    m_wind_h_level.resize(max_level + 1);
    m_terrain_level.resize(max_level + 1);
    m_T_level.resize(max_level + 1);
    m_rh_level.resize(max_level + 1);
    m_fuel_map_level.resize(max_level + 1);
    m_level_ba_cached.resize(max_level + 1);
    m_level_dm_cached.resize(max_level + 1);
    for (int lev = 0; lev <= finest_level; ++lev) {
        FillLevelMultiFabs(lev);
        m_fire[lev]->UpdateAtmosphericData(
            &m_wind_u_level[lev], &m_wind_v_level[lev],
            &m_terrain_level[lev], &m_fuel_map_level[lev]);
        PassMoistureForcing(lev);
    }

    if (m_ignition_time <= 0.0) ApplyIgnition(0.0);

    Print() << "LSFIRE metgrid driver: initialised.\n\n";
}

// ============================================================================
// LoadStaticData
// ============================================================================

void LsfireAmrCoreMetgrid::LoadStaticData(const BoxArray& /*ba_fire*/,
                                            const DistributionMapping& /*dm_fire*/)
{
    // ------------------------------------------------------------------
    // Fuel — read at FIRE level resolution
    // ------------------------------------------------------------------
    m_fuel_data.resize(m_fire_nx * m_fire_ny, m_fire_config.uniform_fuel_id);

    if (m_fire_config.fuel_model_source == "landfire") {
        Print() << "  Reading LANDFIRE fuel: " << m_nc_fuel_file
                << "  (" << m_fire_nx << "x" << m_fire_ny << ")\n";
        if (!NetCDFUtils::read_landfire_fuel(
                m_nc_fuel_file, m_fire_nx, m_fire_ny, m_fuel_data.data())) {
            Print() << "  ERROR: Failed — using uniform fuel id="
                    << m_fire_config.uniform_fuel_id << "\n";
            std::fill(m_fuel_data.begin(), m_fuel_data.end(),
                      m_fire_config.uniform_fuel_id);
        }
    } else {
        Print() << "  Using uniform fuel id=" << m_fire_config.uniform_fuel_id << "\n";
    }

    // ------------------------------------------------------------------
    // Terrain — read at L0 resolution (from first met_em file)
    // ------------------------------------------------------------------
    m_terrain_data.resize(m_data_nx * m_data_ny, 0.0);
    {
        std::string met_file_0 = NetCDFUtils::format_filename_seconds(m_file_pattern, m_start_time, 0);
        Print() << "  Reading terrain: " << met_file_0
                << "  (" << m_data_nx << "x" << m_data_ny << ")\n";
        if (!NetCDFUtils::read_metgrid_terrain(
                met_file_0, m_data_nx, m_data_ny, m_terrain_data.data())) {
            Print() << "  WARNING: Failed — using flat terrain.\n";
        } else {
            Real z_min = *std::min_element(m_terrain_data.begin(), m_terrain_data.end());
            Real z_max = *std::max_element(m_terrain_data.begin(), m_terrain_data.end());
            ParallelDescriptor::ReduceRealMin(z_min);
            ParallelDescriptor::ReduceRealMax(z_max);
            if (ParallelDescriptor::IOProcessor()) {
                Print() << "  Terrain: [" << z_min << ", " << z_max << "] m\n";
            }
        }
    }

    // ------------------------------------------------------------------
    // Ignition mask — read at FIRE level resolution, kept as raw array
    // (will be placed into a temporary iMultiFab at current BA when applied)
    // ------------------------------------------------------------------
    if (m_area_ignition) {
        Print() << "  Reading ignition: " << m_nc_ignition_file
                << "  [time_index=" << m_ignition_time_index << "]"
                << "  (" << m_fire_nx << "x" << m_fire_ny << ")\n";
        m_ignition_raw.resize(m_fire_nx * m_fire_ny, 0);
        if (!NetCDFUtils::read_ignition_mask(m_nc_ignition_file, m_ignition_time_index,
                                              m_fire_nx, m_fire_ny, m_ignition_raw.data())) {
            amrex::Abort("Failed to read ignition mask — cannot proceed.");
        }
        int n_ign = 0;
        for (int v : m_ignition_raw) n_ign += v;
        if (ParallelDescriptor::IOProcessor()) {
            Print() << "  Ignition mask: " << n_ign << " cells to ignite\n";
        }
    }

    Print() << "  Static data loaded.\n";
}

// ============================================================================
// LoadMetgridWind
// ============================================================================

void LsfireAmrCoreMetgrid::LoadMetgridWind(amrex::Real /*time*/)
{
    BL_PROFILE("LSF::Drv::LoadMetgridWind");
    std::string met_file = NetCDFUtils::format_filename_seconds(
        m_file_pattern, m_start_time, static_cast<int>(m_metgrid_index * m_metgrid_dt));

    if (ParallelDescriptor::IOProcessor()) {
        Print() << "  Loading metgrid wind [index=" << m_metgrid_index << "]: "
                << met_file << "\n";
    }

    if (m_use_linear_interp && m_next_loaded_index == m_metgrid_index) {
        // The previous next file is the current one: swap, no read
        std::swap(m_met_curr, m_met_next);
        Print() << "  (fields of " << met_file << " kept from the previous interpolation)\n";
    } else {
        ReadMetgridSample(met_file, false, m_met_curr);
    }
    m_next_loaded_index = -1;

    if (m_use_linear_interp) {
        std::string met_file_next = NetCDFUtils::format_filename_seconds(
            m_file_pattern, m_start_time, static_cast<int>((m_metgrid_index + 1) * m_metgrid_dt));
        if (!ReadMetgridSample(met_file_next, true, m_met_next)) {
            if (ParallelDescriptor::IOProcessor()) {
                Print() << "  WARNING: Cannot read next wind file — disabling interpolation.\n";
            }
            m_use_linear_interp = false;
        } else {
            m_next_loaded_index = m_metgrid_index + 1;
        }
    }
}

bool LsfireAmrCoreMetgrid::ReadMetgridSample(const std::string& met_file, bool next,
                                             NetCDFUtils::MetgridLevel0& dst) const
{
    const NetCDFUtils::MetgridReadResult r =
        NetCDFUtils::read_metgrid_level0(met_file, m_data_nx, m_data_ny, m_use_wind_height, m_moisture_forcing, dst);
    if (r.ok()) { return true; }
    // Every rank has the same status: the aborts below happen on every rank
    if (r.status == NetCDFUtils::kMetgridOpenFailed || r.variable == "UU" || r.variable == "VV") {
        if (next) { return false; }
        Abort("Failed to read wind data from " + met_file);
    }
    if (r.variable == "WIND_HEIGHT") {
        Abort(std::string(next ? "Failed to read next WIND_HEIGHT from " : "Failed to read WIND_HEIGHT from ") + met_file);
    }
    // TT or RH
    if (r.status == NetCDFUtils::kMetgridMissing) {
        Abort("metgrid.moisture_forcing: variable " + r.variable + " not found in met_em file " + met_file
              + " (or the file cannot be opened); set metgrid.moisture_forcing = false to use the uniform "
                "fire.moisture.* forcing");
    }
    Abort("metgrid.moisture_forcing: cannot read variable " + r.variable + " (level 0) from " + met_file);
    return false;
}

void LsfireAmrCoreMetgrid::PassMoistureForcing(int lev)
{
    BL_PROFILE("LSF::Drv::PassMoistureForcing");
    if (!m_moisture_forcing || !m_fire[lev]) { return; }
    m_fire[lev]->SetMoistureForcing(m_T_level[lev], m_rh_level[lev], nullptr);   // met_em has no rain
}

// ============================================================================
// FillFireLevelMultiFabs
// ============================================================================

void LsfireAmrCoreMetgrid::FillLevelMultiFabs(int lev)
{
    BL_PROFILE("LSF::Drv::FillLevelMultiFabs");
    const BoxArray& ba = boxArray(lev);
    const DistributionMapping& dm = DistributionMap(lev);
    const bool same_layout = ba == m_level_ba_cached[lev] && dm == m_level_dm_cached[lev] && m_wind_u_level[lev].ok();
    if (same_layout && !m_use_linear_interp) return;
    if (!same_layout) {
        m_level_ba_cached[lev] = ba;
        m_level_dm_cached[lev] = dm;
        m_wind_u_level[lev].define(ba, dm, 1, 0);
        m_wind_v_level[lev].define(ba, dm, 1, 0);
        if (m_use_wind_height) m_wind_h_level[lev].define(ba, dm, 1, 0);
        m_terrain_level[lev].define(ba, dm, 1, 0);
        m_fuel_map_level[lev].define(ba, dm, 1, 0);
        if (m_moisture_forcing) {
            m_T_level[lev].define(ba, dm, 1, 0);
            m_rh_level[lev].define(ba, dm, 1, 0);
        }
    }

    const int nx = Geom(lev).Domain().length(0);
    const int ny = Geom(lev).Domain().length(1);
    if (m_data_nx <= 0 || m_data_ny <= 0 ||
        nx % m_data_nx || ny % m_data_ny ||
        m_fire_nx % nx || m_fire_ny % ny ||
        nx / m_data_nx != ny / m_data_ny ||
        m_fire_nx / nx != m_fire_ny / ny) {
        Abort("metgrid, fire, and AMR level dimensions must have integral aligned ratios");
    }
    const int rr_wind = nx / m_data_nx;
    const int rr_fuel = m_fire_nx / nx;
    const int wind_nx = m_data_nx;
    const int wind_ny = m_data_ny;
    const int fuel_nx = m_fire_nx;
    const Real* u = m_met_curr.u.data();
    const Real* v = m_met_curr.v.data();
    const Real* un = m_use_linear_interp ? m_met_next.u.data() : nullptr;
    const Real* vn = m_use_linear_interp ? m_met_next.v.data() : nullptr;
    const Real* h = m_use_wind_height ? m_met_curr.h.data() : nullptr;
    const Real* hn = (m_use_wind_height && m_use_linear_interp) ? m_met_next.h.data() : nullptr;
    const Real alpha = m_interp_alpha;
    const bool interp = m_use_linear_interp;
    const bool has_height = m_use_wind_height;
    const Real* terrain = m_terrain_data.data();
    const int* fuel = m_fuel_data.data();
    const bool moist = m_moisture_forcing;
    const Real* tt = moist ? m_met_curr.T.data() : nullptr;
    const Real* rh = moist ? m_met_curr.rh.data() : nullptr;
    const Real* ttn = (moist && interp) ? m_met_next.T.data() : nullptr;
    const Real* rhn = (moist && interp) ? m_met_next.rh.data() : nullptr;

    for (MFIter mfi(m_wind_u_level[lev], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        auto ua = m_wind_u_level[lev].array(mfi);
        auto va = m_wind_v_level[lev].array(mfi);
        auto ha = has_height ? m_wind_h_level[lev].array(mfi) : Array4<Real>{};
        auto ta = m_terrain_level[lev].array(mfi);
        auto fa = m_fuel_map_level[lev].array(mfi);
        auto Ta = moist ? m_T_level[lev].array(mfi) : Array4<Real>{};
        auto Ra = moist ? m_rh_level[lev].array(mfi) : Array4<Real>{};
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const int wi = (i / rr_wind) + (j / rr_wind) * wind_nx;
            const int fi = (i * rr_fuel) + (j * rr_fuel) * fuel_nx;
            // terrain, wind and wind height: bilinear between the met_em cell centres, as the ERF adapter
            // (ERF_FireProlong.H). A nearest copy makes the terrain a staircase (no slope inside a met_em
            // cell, rr_wind/2 times the slope across its edges) and the wind a step at each cell edge.
            // Linear extrapolation in the outer half cell of the domain.
            const Real xc = (Real(i) + Real(0.5)) / Real(rr_wind) - Real(0.5);
            const Real yc = (Real(j) + Real(0.5)) / Real(rr_wind) - Real(0.5);
            const int ic = (wind_nx > 1) ? amrex::Clamp(static_cast<int>(amrex::Math::floor(xc)), 0, wind_nx - 2) : 0;
            const int jc = (wind_ny > 1) ? amrex::Clamp(static_cast<int>(amrex::Math::floor(yc)), 0, wind_ny - 2) : 0;
            const int ic1 = (wind_nx > 1) ? ic + 1 : ic, jc1 = (wind_ny > 1) ? jc + 1 : jc;
            const Real fx = (wind_nx > 1) ? xc - Real(ic) : Real(0);
            const Real fy = (wind_ny > 1) ? yc - Real(jc) : Real(0);
            auto bil = [=] (const Real* f) {
                auto z = [=] (int a, int b) { return f[a + b * wind_nx]; };
                return (Real(1) - fy) * ((Real(1) - fx) * z(ic, jc)  + fx * z(ic1, jc))
                     +           fy  * ((Real(1) - fx) * z(ic, jc1) + fx * z(ic1, jc1));
            };
            ua(i,j,k) = interp ? (Real(1)-alpha)*bil(u) + alpha*bil(un) : bil(u);
            va(i,j,k) = interp ? (Real(1)-alpha)*bil(v) + alpha*bil(vn) : bil(v);
            if (has_height) ha(i,j,k) = interp ? (Real(1)-alpha)*bil(h) + alpha*bil(hn) : bil(h);
            ta(i,j,k) = bil(terrain);
            fa(i,j,k) = fuel[fi];
            if (moist) {
                Ta(i,j,k) = interp ? (Real(1)-alpha)*tt[wi] + alpha*ttn[wi] : tt[wi];
                Ra(i,j,k) = interp ? (Real(1)-alpha)*rh[wi] + alpha*rhn[wi] : rh[wi];
            }
        });
    }
}

void LsfireAmrCoreMetgrid::ApplyIgnition(amrex::Real time)
{
    if (m_area_ignition_applied) return;
    if (m_arrival_ignition) { m_area_ignition_applied = true; return; }   // arrival replay: no point or area source
    for (int lev = 0; lev <= finest_level; ++lev) {
        if (!m_fire[lev]) continue;
        if (m_area_ignition) {
            const int nx = Geom(lev).Domain().length(0);
            const int ny = Geom(lev).Domain().length(1);
            const int rr = m_fire_nx / nx;
            std::vector<int> coarse(nx * ny, 0);
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    for (int fj = j * rr; fj < (j+1) * rr; ++fj) {
                        for (int fi = i * rr; fi < (i+1) * rr; ++fi) {
                            if (m_ignition_raw[fi + fj * m_fire_nx]) coarse[i+j*nx] = 1;
                        }
                    }
                }
            }
            iMultiFab mask(boxArray(lev), DistributionMap(lev), 1, 0);
            NetCDFUtils::fill_imultifab_from_array(mask, coarse.data(), nx, ny);
            m_fire[lev]->SetAreaIgnition(&mask);
        } else {
            m_fire[lev]->SetIgnition(m_ignition_x, m_ignition_y,
                                     m_ignition_radius, time);
        }
        // fire_arrival_time = the ignition time for the ignited cells (not the crossing time that the
        // step after the ignition would interpolate from phi^n = 1, phi^{n+1} = -1).
        MarkIgnitionArrival(lev, time);
    }
    m_area_ignition_applied = true;
}

// ============================================================================
// AdvanceLevel (override)
// ============================================================================

void LsfireAmrCoreMetgrid::AdvanceLevel(int lev, amrex::Real time, amrex::Real dt)
{
    BL_PROFILE("LSF::Drv::AdvanceLevelMetgrid");
    // The load balance first, so that the inputs below are set up on the level's new mapping
    MaybeRebalance(lev, time);
    if (!m_area_ignition_applied && time >= m_ignition_time) {
        ApplyIgnition(time);
    }

    while (time >= m_next_metgrid_time) {
        m_next_metgrid_time += m_metgrid_dt;
        ++m_metgrid_index;
        LoadMetgridWind(time);
        for (auto& ba : m_level_ba_cached) ba = BoxArray();
    }

    m_interp_alpha = m_use_linear_interp ? (time - m_metgrid_index*m_metgrid_dt) / m_metgrid_dt : 0.0;
    FillLevelMultiFabs(lev);
    m_fire[lev]->UpdateAtmosphericData(
        &m_wind_u_level[lev], &m_wind_v_level[lev],
        &m_terrain_level[lev], &m_fuel_map_level[lev],
        m_use_wind_height ? &m_wind_h_level[lev] : nullptr);
    PassMoistureForcing(lev);   // before the advance: the first step forms the initial moisture state
    LsfireAmrCore::AdvanceLevel(lev, time, dt);
}

// ----------------------------------------------------------------------------
// Extra plot variables: injected atmospheric wind at fire level
// ----------------------------------------------------------------------------

void LsfireAmrCoreMetgrid::GetExtraPlotVarNames(amrex::Vector<std::string>& names) const
{
    names.push_back("x_velocity");
    names.push_back("y_velocity");
    // At every output (WritePlotFile asks for the names once per plotfile): the 1-h dead fuel moisture
    // on fire level 0
    if (m_moisture_forcing && m_fire[0]) {
        MultiFab fmc(boxArray(0), DistributionMap(0), 1, 0);
        m_fire[0]->FillPlotVar("fire_fmc_1h", fmc);
        const Real mn = fmc.min(0), mx = fmc.max(0);
        const Real mean = fmc.sum(0) / static_cast<Real>(boxArray(0).numPts());
        Print() << "  1-h dead fuel moisture (fire level 0): min " << mn << ", mean " << mean << ", max " << mx
                << "\n";
    }
}

void LsfireAmrCoreMetgrid::FillExtraPlotVar(const std::string& name,
                                              amrex::MultiFab& mf) const
{
    for (int lev = 0; lev <= finest_level; ++lev) {
        if (lev >= static_cast<int>(m_wind_u_level.size()) ||
            mf.boxArray() != boxArray(lev)) continue;
        if (name == "x_velocity" && m_wind_u_level[lev].ok()) {
            amrex::MultiFab::Copy(mf, m_wind_u_level[lev], 0, 0, 1, 0);
        } else if (name == "y_velocity" && m_wind_v_level[lev].ok()) {
            amrex::MultiFab::Copy(mf, m_wind_v_level[lev], 0, 0, 1, 0);
        }
        return;
    }
}

#endif // ERF_USE_NETCDF
