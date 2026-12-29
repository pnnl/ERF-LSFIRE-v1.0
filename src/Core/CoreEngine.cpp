// CoreEngine: the fire engine of one fire grid, see CoreEngine.H.

#include "Core/CoreEngine.H"

#include <AMReX.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>
#ifdef AMREX_USE_MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <type_traits>
#include <cmath>
#include <limits>
#include <sstream>

namespace Core {

using amrex::Real;

namespace {

//! Time tolerance of the interval loop: steps shorter than this fraction of the interval end are not taken.
constexpr Real kTimeEps = 1.0e-12;

//! Consumed dry mass of class k [kg/m^2]: eta_k w_k (w_k after the dynamic transfer; dead herbaceous in 1-h).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real ConsumedMass (const SurfaceFuel::FuelBed& bed, const HeatRelease::Params& hr, int k) noexcept
{
    return hr.consumed[k] * bed.w_load[k] * HeatRelease::kLbFt2ToKgM2;
}

//! Store the fuel moisture of a cell when it ignites (dead classes from the moisture state, live from
//! the inputs). All later release of the cell uses these values.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void StoreIgnitionMoisture (amrex::Array4<Real> const& b, amrex::Array4<Real const> const& mo, int i, int j, int k,
                            Real m_lh, Real m_lw) noexcept
{
    constexpr int m0 = kMoistIgn;
    b(i, j, k, m0 + HeatRelease::k1h) = mo(i, j, k, FuelMoisture::k1h);
    b(i, j, k, m0 + HeatRelease::k10h) = mo(i, j, k, FuelMoisture::k10h);
    b(i, j, k, m0 + HeatRelease::k100h) = mo(i, j, k, FuelMoisture::k100h);
    b(i, j, k, m0 + HeatRelease::kLiveHerb) = m_lh;
    b(i, j, k, m0 + HeatRelease::kLiveWoody) = m_lw;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
WindAdjustment::Vegetation VegetationAt (const SurfaceFuel::FuelBed& bed, Real z0) noexcept
{
    return WindAdjustment::Vegetation{bed.depth, z0};
}

void OneTimeWarning (const std::string& msg)
{
    amrex::Print() << "WARNING (LSFIRE CoreEngine): " << msg << "\n";
}

} // namespace

std::vector<Real> ExchangeByRank (std::vector<std::vector<Real>>& send)
{
    // send[r]: the values for rank r. Returns what the ranks sent to this one, in rank order.
    std::vector<Real> recv;
#ifdef AMREX_USE_MPI
    const int nprocs = amrex::ParallelDescriptor::NProcs();
    if (nprocs > 1) {
        AMREX_ALWAYS_ASSERT(static_cast<int>(send.size()) == nprocs);
        std::vector<int> scount(nprocs), rcount(nprocs), sdispl(nprocs, 0), rdispl(nprocs, 0);
        for (int r = 0; r < nprocs; ++r) { scount[r] = static_cast<int>(send[r].size()); }
        const MPI_Comm comm = amrex::ParallelDescriptor::Communicator();
        MPI_Alltoall(scount.data(), 1, MPI_INT, rcount.data(), 1, MPI_INT, comm);
        std::vector<Real> sbuf;
        for (int r = 0; r < nprocs; ++r) {
            sdispl[r] = static_cast<int>(sbuf.size());
            sbuf.insert(sbuf.end(), send[r].begin(), send[r].end());
        }
        long ntot = 0;
        for (int r = 0; r < nprocs; ++r) { rdispl[r] = static_cast<int>(ntot); ntot += rcount[r]; }
        recv.resize(ntot);
        const MPI_Datatype rt = amrex::ParallelDescriptor::Mpi_typemap<Real>::type();
        MPI_Alltoallv(sbuf.data(), scount.data(), sdispl.data(), rt, recv.data(), rcount.data(), rdispl.data(), rt, comm);
        return recv;
    }
#endif
    recv.swap(send[0]);
    return recv;
}

// =============================================================================================
// Construction
// =============================================================================================

CoreEngine::CoreEngine (const amrex::Geometry& geom, const amrex::BoxArray& ba,
                        const amrex::DistributionMapping& dm, const LSFIRE::Config& config)
    : m_geom(geom), m_ba(ba), m_dm(dm), m_config(config)
{
    ReadModuleParams(config);

    m_fuel_source = config.fuel_model_source;
    if (m_fuel_source != "uniform" && m_fuel_source != "landfire") {
        amrex::Abort("LSFIRE: fuel_model_source must be uniform or landfire, got '" + m_fuel_source + "'");
    }
    m_uniform_fuel_id = config.uniform_fuel_id;
    m_m_lh = config.mlh;
    m_m_lw = config.mlw;
    m_init_dead[FuelMoisture::k1h] = config.m1;
    m_init_dead[FuelMoisture::k10h] = config.m10;
    m_init_dead[FuelMoisture::k100h] = config.m100;
    m_terrain_scale = config.terrain_scale_factor;
    m_default_wind_height = config.use_constant_wind ? config.wind_height : config.atmos_wind_height;

    BuildFuelTables(config);

    if (m_moisture.enable && m_moisture.air_temperature > 0.0 && m_moisture.relative_humidity >= 0.0) {
        m_have_forcing = true;   // the constant forcing of fire.moisture.* (set in DefineState)
    }
    DefineState(ba, dm);
    // Arrival-time replay: the arrival-time field and the default end of the replay (the largest prescribed arrival time)
    if (m_arrival.enable) {
        LoadArrival();
        if (m_arrival_info.n_finite == 0) {
            amrex::Abort("LSFIRE: fire.arrival.file = " + m_arrival.file + " has no cell with a prescribed arrival time");
        }
        if (!m_arrival.replay_end_given) { m_arrival.replay_end = m_arrival_info.t_max; }
    }
    RefreshBand();
}

void CoreEngine::DefineState (const amrex::BoxArray& ba, const amrex::DistributionMapping& dm)
{
    // Every field on (ba, dm) at its start-up value. The constructor and Regrid use it.
    const LSFIRE::Config& config = m_config;
    const int W = m_ls.band_width;
    const amrex::IntVect ng = LevelSet::detail::PlaneGhosts(W);
    m_phi.define(ba, dm, 1, ng);
    m_phi.setVal(LevelSet::kUnburnedPhi);
    m_phi_old.define(ba, dm, 1, 0);
    m_region.define(ba, dm, 1, 0);
    m_region.setVal(1);                               // the cells of the level's boxes, of any shape
    m_band.define(ba, dm, 1, 0);
    m_band.setVal(0);
    m_newly_burned.define(ba, dm, 1, 0);
    m_newly_burned.setVal(0);
    m_normal.define(ba, dm, 2, 0);
    m_normal.setVal(0.0);
    m_vel.define(ba, dm, 2, 0);
    m_vel.setVal(0.0);
    m_front.define(ba, dm, kNumFront, 0);
    m_front.setVal(0.0);
    m_burn.define(ba, dm, kNumBurn, 0);
    m_burn.setVal(0.0);
    m_burn.setVal(-1.0, kTign, 1);                    // t_ign = -1 before burning
    m_burn.setVal(1.0, kFracLeft, 1);
    m_fuel.define(ba, dm, 1, 0);
    m_fuel.setVal(m_uniform_fuel_id);
    m_slope.define(ba, dm, 2, 0);
    m_slope.setVal(config.slope_x, 0, 1);
    m_slope.setVal(config.slope_y, 1, 1);
    m_wind_mf.define(ba, dm, kNumWind, 0);
    m_wind_mf.setVal(0.0);
    m_wind_mf.setVal(m_default_wind_height, kWindZ, 1);
    if (config.use_constant_wind) {
        m_wind_mf.setVal(config.wind_u, kWindU, 1);
        m_wind_mf.setVal(config.wind_v, kWindV, 1);
    }
    m_moist.define(ba, dm, FuelMoisture::kNumDead, 0);
    for (int n = 0; n < FuelMoisture::kNumDead; ++n) { m_moist.setVal(m_init_dead[n], n, 1); }
    m_forcing.define(ba, dm, FuelMoisture::kNumForcing, 0);
    m_forcing.setVal(0.0);
    if (m_moisture.enable && m_moisture.air_temperature > 0.0 && m_moisture.relative_humidity >= 0.0) {
        m_forcing.setVal(m_moisture.air_temperature, FuelMoisture::kT, 1);
        m_forcing.setVal(m_moisture.relative_humidity, FuelMoisture::kRH, 1);
        m_forcing.setVal(m_moisture.rain_rate, FuelMoisture::kRain, 1);
    }
    m_accum.define(ba, dm, kNumAccum, 0);
    m_accum.setVal(0.0);
    m_ba = ba;
    m_dm = dm;
}

void CoreEngine::ReadModuleParams (const LSFIRE::Config& config)
{
    // Level set: limiter from fire.levelset.limiter; CFL and band width from the Config.
    m_ls.Read();
    {
        amrex::ParmParse pl("fire.levelset");
        if (pl.contains("cfl") || pl.contains("band_width")) {
            amrex::Abort("LSFIRE: fire.levelset.cfl / fire.levelset.band_width are not used; the CFL and band "
                         "width come from the engine Config (cfl, band_thickness)");
        }
    }
    m_ls.cfl = config.cfl;
    m_ls.band_width = config.band_thickness;
    if (!NumericHelpers::IsPositive(m_ls.cfl)) { amrex::Abort("LSFIRE: cfl must be > 0"); }
    if (m_ls.band_width < LevelSet::kMinBandWidth) { amrex::Abort("LSFIRE: band_thickness must be >= 3"); }

    m_spread.Read();
    m_ellipse.Read();

    // The midflame scale is Config::wind_data_scale_factor.
    m_wind.Read();
    m_wind_table.Read();   // fire.wind.z0_table
    if (amrex::ParmParse("fire.wind").contains("scale")) {
        amrex::Abort("LSFIRE: fire.wind.scale is not used; set the midflame wind scale with wind_data_scale_factor");
    }
    m_wind.scale = config.wind_data_scale_factor;
    if (m_wind.scale < 0.0) { amrex::Abort("LSFIRE: wind_data_scale_factor must be >= 0"); }

    // Heat release
    m_heat.Read();

    m_moisture.Read();

    // Fire barriers (fire.barrier.*; the key whitelist is checked by Read)
    m_barrier_params.Read();
    // Arrival-time replay (fire.ignition_type = arrival, fire.arrival.*)
    m_arrival.Read();
    if (m_terrain_scale < 0.0) { amrex::Abort("LSFIRE: terrain_scale_factor must be >= 0"); }
}

void CoreEngine::BuildFuelTables (const LSFIRE::Config& config)
{
    SurfaceFuel::Catalog cat;
    cat.LoadCsv(config.fuel_database_path);
    std::vector<SurfaceFuel::FuelBed> beds(kFuelTableSize);
    std::vector<Real> tau(kFuelTableSize, -1.0);
    std::vector<Real> hlow(kFuelTableSize, 0.0);
    std::vector<int> known(kFuelTableSize, 0);
    // The live herbaceous moisture is uniform (config), so the beds are built once per id.
    for (int id = 0; id < kFuelTableSize; ++id) {
        if (!cat.Has(id)) { continue; }
        known[id] = 1;
        beds[id] = cat.Bed(id, m_m_lh);
        hlow[id] = cat.Record(id).heat_content * HeatRelease::kBtuLbToJKg;   // h_L: heat content [Btu/lb] -> J/kg
        const Real w = m_heat.Weight(id);
        if (w > 0.0) { tau[id] = w / 0.85; }   // tau = weight / 0.85
    }
    m_beds.resize(kFuelTableSize);
    m_tau.resize(kFuelTableSize);
    m_hlow.resize(kFuelTableSize);
    m_known.resize(kFuelTableSize);
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, beds.begin(), beds.end(), m_beds.begin());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, tau.begin(), tau.end(), m_tau.begin());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, hlow.begin(), hlow.end(), m_hlow.begin());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, known.begin(), known.end(), m_known.begin());
    // Roughness length per fuel model (built-in table or fire.wind.z0_table)
    m_z0_table = WindAdjustment::MakeRoughnessTable(m_wind_table, kFuelTableSize);
    m_z0.resize(kFuelTableSize);
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, m_z0_table.z0.begin(), m_z0_table.z0.end(), m_z0.begin());
    m_depth_ft_host.assign(kFuelTableSize, 0.0);
    for (int id = 0; id < kFuelTableSize; ++id) { m_depth_ft_host[id] = beds[id].depth; }
    {
        static bool printed = false;
        if (!printed) {
            amrex::Print() << "LSFIRE: 20-ft wind by the neutral log law, roughness table " << m_z0_table.source << "\n";
            printed = true;
        }
    }
    amrex::Gpu::streamSynchronize();
}

// =============================================================================================
// Inputs
// =============================================================================================

void CoreEngine::UpdateAtmosphericData (const amrex::MultiFab* wind_u, const amrex::MultiFab* wind_v,
                                        const amrex::MultiFab* terrain, const amrex::iMultiFab* fuel_map,
                                        const amrex::MultiFab* wind_height)
{
    BL_PROFILE("LSF::UpdateAtmosphericData");
    if ((wind_u == nullptr) != (wind_v == nullptr)) {
        amrex::Abort("LSFIRE: UpdateAtmosphericData needs both wind components or neither");
    }
    if (wind_u != nullptr) {
        m_wind_mf.ParallelCopy(*wind_u, 0, kWindU, 1, 0, 0, m_geom.periodicity());
        m_wind_mf.ParallelCopy(*wind_v, 0, kWindV, 1, 0, 0, m_geom.periodicity());
        if (wind_height != nullptr) {
            m_wind_mf.ParallelCopy(*wind_height, 0, kWindZ, 1, 0, 0, m_geom.periodicity());
        } else {
            m_wind_mf.setVal(m_default_wind_height, kWindZ, 1);
        }
    }
    if (terrain != nullptr) {
        // Terrain with one ghost cell in x, y; slope by central differences, one-sided where a neighbour
        // is outside the level's region: beyond a non-periodic domain edge or beyond the edge of
        // the level's boxes (a fire region of any shape, or a finer fire level), whose ghost values
        // FillBoundary does not fill.
        amrex::MultiFab z(m_ba, m_dm, 1, LevelSet::detail::PlaneGhosts(1));
        z.setVal(0.0);
        z.ParallelCopy(*terrain, 0, 0, 1, 0, 0, m_geom.periodicity());
        z.FillBoundary(m_geom.periodicity());
        const amrex::iMultiFab reg = LevelSet::detail::MakeRegionWithGhosts(m_region, m_geom.periodicity(), 1);
        const Real dxi = m_geom.InvCellSize(0), dyi = m_geom.InvCellSize(1);
        for (amrex::MFIter mfi(m_slope); mfi.isValid(); ++mfi) {
            auto const& zz = z.const_array(mfi);
            auto const& rg = reg.const_array(mfi);
            auto const& s = m_slope.array(mfi);
            amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const bool lo_x = !LevelSet::InRegion(rg(i - 1, j, k)), hi_x = !LevelSet::InRegion(rg(i + 1, j, k));
                const bool lo_y = !LevelSet::InRegion(rg(i, j - 1, k)), hi_y = !LevelSet::InRegion(rg(i, j + 1, k));
                // Guard: a region one cell wide in a direction has no slope there.
                if (lo_x && hi_x)      { s(i, j, k, 0) = Real(0); }
                else if (lo_x)         { s(i, j, k, 0) = (zz(i + 1, j, k) - zz(i, j, k)) * dxi; }
                else if (hi_x)         { s(i, j, k, 0) = (zz(i, j, k) - zz(i - 1, j, k)) * dxi; }
                else                   { s(i, j, k, 0) = (zz(i + 1, j, k) - zz(i - 1, j, k)) * Real(0.5) * dxi; }
                if (lo_y && hi_y)      { s(i, j, k, 1) = Real(0); }
                else if (lo_y)         { s(i, j, k, 1) = (zz(i, j + 1, k) - zz(i, j, k)) * dyi; }
                else if (hi_y)         { s(i, j, k, 1) = (zz(i, j, k) - zz(i, j - 1, k)) * dyi; }
                else                   { s(i, j, k, 1) = (zz(i, j + 1, k) - zz(i, j - 1, k)) * Real(0.5) * dyi; }
            });
        }
    }
    if (fuel_map != nullptr && m_fuel_source == "landfire") { SetFuelIds(*fuel_map); }
    m_inputs_dirty = true;
}

void CoreEngine::SetFuelIds (const amrex::iMultiFab& fuel_ids)
{
    m_fuel.ParallelCopy(fuel_ids, 0, 0, 1, 0, 0, m_geom.periodicity());
    m_inputs_dirty = true;
}

void CoreEngine::SetMoistureForcing (const amrex::MultiFab& T, const amrex::MultiFab& rh, const amrex::MultiFab* rain)
{
    BL_PROFILE("LSF::SetMoistureForcing");
    if (!m_moisture.enable) { return; }
    m_forcing.ParallelCopy(T, 0, FuelMoisture::kT, 1, 0, 0, m_geom.periodicity());
    m_forcing.ParallelCopy(rh, 0, FuelMoisture::kRH, 1, 0, 0, m_geom.periodicity());
    if (rain != nullptr) { m_forcing.ParallelCopy(*rain, 0, FuelMoisture::kRain, 1, 0, 0, m_geom.periodicity()); }
    else                 { m_forcing.setVal(0.0, FuelMoisture::kRain, 1); }
    m_have_forcing = true;
}

void CoreEngine::ValidateInputs ()
{
    if (!m_inputs_dirty) { return; }
    BL_PROFILE("LSF::ValidateInputsDirty");
    const SurfaceFuel::FuelBed* beds = m_beds.data();
    const Real* tau = m_tau.data();
    const int* known = m_known.data();
    const Real* z0tab = m_z0.data();
    // Codes: 0 unknown fuel id, 1 burnable fuel without burnout weight, 2 wind height invalid, 3 burnable fuel
    // id without a roughness length (burnable codes only; non-burnable cells never evaluate the wind,
    // so codes such as 0, 256 or NB codes may lack z0).
    // The first failing cell (smallest linear index) is reported per code.
    constexpr int kNumCodes = 4;
    const amrex::Box dom = m_geom.Domain();
    const long nx = dom.length(0);
    constexpr long kNone = std::numeric_limits<long>::max();
    amrex::ReduceOps<amrex::ReduceOpMin, amrex::ReduceOpMin, amrex::ReduceOpMin, amrex::ReduceOpMin> op;
    amrex::ReduceData<long, long, long, long> data(op);
    for (amrex::MFIter mfi(m_fuel); mfi.isValid(); ++mfi) {
        auto const& f = m_fuel.const_array(mfi);
        auto const& w = m_wind_mf.const_array(mfi);
        const int ilo = dom.smallEnd(0), jlo = dom.smallEnd(1);
        op.eval(mfi.validbox(), data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> amrex::GpuTuple<long, long, long, long> {
            const long idx = static_cast<long>(j - jlo) * nx + (i - ilo);
            const int id = f(i, j, k);
            if (id < 0 || id >= kFuelTableSize || known[id] == 0) { return {idx, kNone, kNone, kNone}; }
            const SurfaceFuel::FuelBed& bed = beds[id];
            if (!bed.burnable) { return {kNone, kNone, kNone, kNone}; }      // burnable cells only
            const Real z0 = z0tab[id];
            if (!NumericHelpers::IsPositive(z0)) { return {kNone, kNone, kNone, idx}; }
            const long bad_tau = tau[id] > Real(0) ? kNone : idx;
            const long bad_z = WindAdjustment::HeightValid(w(i, j, k, kWindZ), VegetationAt(bed, z0)) ? kNone : idx;
            return {kNone, bad_tau, bad_z, kNone};
        });
    }
    auto v = data.value(op);
    long bad[kNumCodes] = {amrex::get<0>(v), amrex::get<1>(v), amrex::get<2>(v), amrex::get<3>(v)};
    amrex::ParallelDescriptor::ReduceLongMin(bad, kNumCodes);
    for (int code = 0; code < kNumCodes; ++code) {
        if (bad[code] == kNone) { continue; }
        const amrex::IntVect cell(AMREX_D_DECL(static_cast<int>(bad[code] % nx) + dom.smallEnd(0),
                                               static_cast<int>(bad[code] / nx) + dom.smallEnd(1), dom.smallEnd(2)));
        const auto fid = amrex::get_cell_data(m_fuel, cell);
        const auto wz = amrex::get_cell_data(m_wind_mf, cell);
        std::ostringstream os;
        os << "LSFIRE: cell " << cell << ": ";
        // get_cell_data returns the values on the owning rank only; others print what they have.
        const int id = fid.empty() ? -1 : fid[0];
        if (code == 0) {
            os << "fuel id " << id << " is not in the fuel table " << "(0-" << kFuelTableSize - 1 << ")";
        } else if (code == 1) {
            os << "fuel id " << id << " has no burnout weight; set fire.heat_release.weight_ids/weight_values (or the global fire.heat_release.weight)";
        } else if (code == 2) {
            const Real z = wz.empty() ? -1.0 : wz[kWindZ];
            const Real z0 = (id >= 0 && id < kFuelTableSize) ? m_z0_table.z0[id] : -1.0;
            const Real depth = (id >= 0 && id < kFuelTableSize) ? m_depth_ft_host[id] : 0.0;
            const WindAdjustment::Vegetation veg{depth, z0};
            os << "wind height z = " << z << " m, 20-ft wind height z20 = " << WindAdjustment::TargetHeightM(veg)
               << " m, roughness length z0 = " << z0 << " m of fuel id " << id
               << ": the log law needs z > z0 and z20 > z0";
        } else {
            os << "burnable fuel id " << id << " has no roughness length z0 in the " << m_z0_table.source
               << " roughness table (fire.wind.z0_table)";
        }
        if (!fid.empty()) { amrex::AllPrint() << os.str() << "\n"; }
        amrex::ParallelDescriptor::Barrier();
        amrex::Abort("LSFIRE: invalid fire inputs (see the message above)");
    }
    m_inputs_dirty = false;
}

// =============================================================================================
// Ignition
// =============================================================================================

void CoreEngine::SetIgnition (Real x, Real y, Real radius, Real t0)
{
    if (!(radius >= 0.0)) { amrex::Abort("LSFIRE: the ignition radius must be >= 0 (0: the cell containing the point)"); }
    if (t0 <= m_time * (1.0 + kTimeEps) + kTimeEps) { IgniteCircle(x, y, radius, t0); }
    else                                            { m_pending.push_back({x, y, radius, t0}); }
}

void CoreEngine::ApplyPendingIgnition ()
{
    std::vector<PendingIgnition> later;
    for (const auto& p : m_pending) {
        if (p.t0 <= m_time * (1.0 + kTimeEps) + kTimeEps) { IgniteCircle(p.x, p.y, p.r, p.t0); }
        else                                              { later.push_back(p); }
    }
    m_pending.swap(later);
}

void CoreEngine::IgniteCircle (Real x, Real y, Real radius, Real t0)
{
    const auto plo = m_geom.ProbLoArray();
    const auto dx = m_geom.CellSizeArray();
    const amrex::Box dom = m_geom.Domain();
    // The cell containing (x, y) always ignites (if it is in the domain).
    const int ic = static_cast<int>(std::floor((x - plo[0]) / dx[0]));
    const int jc = static_cast<int>(std::floor((y - plo[1]) / dx[1]));
    if (ic < dom.smallEnd(0) || ic > dom.bigEnd(0) || jc < dom.smallEnd(1) || jc > dom.bigEnd(1)) {
        OneTimeWarning("ignition point outside the fire level; only cells within the radius ignite");
    }
    const Real r2 = radius * radius;
    const Real m_lh = m_m_lh, m_lw = m_m_lw;
    for (amrex::MFIter mfi(m_phi); mfi.isValid(); ++mfi) {
        auto const& ph = m_phi.array(mfi);
        auto const& b = m_burn.array(mfi);
        auto const& mo = m_moist.const_array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const Real xc = plo[0] + (i + Real(0.5)) * dx[0] - x;
            const Real yc = plo[1] + (j + Real(0.5)) * dx[1] - y;
            const bool hit = (i == ic && j == jc) || (xc * xc + yc * yc <= r2);
            if (!hit || LevelSet::IsBurned(ph(i, j, k))) { return; }   // burned cells keep their history
            ph(i, j, k) = Real(-1);
            b(i, j, k, kTign) = t0;
            b(i, j, k, kTransit) = Real(0);                             // a point source
            StoreIgnitionMoisture(b, mo, i, j, k, m_lh, m_lw);
        });
    }
    RefreshBand();
}

void CoreEngine::SetAreaIgnition (const amrex::iMultiFab& mask)
{
    amrex::iMultiFab m(m_ba, m_dm, 1, 0);
    m.setVal(0);
    m.ParallelCopy(mask, 0, 0, 1, 0, 0, m_geom.periodicity());
    const Real t0 = m_time;
    const Real m_lh = m_m_lh, m_lw = m_m_lw;
    for (amrex::MFIter mfi(m_phi); mfi.isValid(); ++mfi) {
        auto const& ph = m_phi.array(mfi);
        auto const& b = m_burn.array(mfi);
        auto const& mk = m.const_array(mfi);
        auto const& mo = m_moist.const_array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (mk(i, j, k) == 0 || LevelSet::IsBurned(ph(i, j, k))) { return; }
            ph(i, j, k) = Real(-1);
            b(i, j, k, kTign) = t0;
            b(i, j, k, kTransit) = Real(0);
            StoreIgnitionMoisture(b, mo, i, j, k, m_lh, m_lw);
        });
    }
    RefreshBand();
}

// =============================================================================================
// Load balance
// =============================================================================================

void CoreEngine::Regrid (const amrex::BoxArray& ba, const amrex::DistributionMapping& dm)
{
    if (ba == m_ba && dm == m_dm) { return; }
    if (ba != m_ba) { amrex::Abort("LSFIRE: CoreEngine::Regrid supports a new DistributionMapping only"); }
    // Same grids, new DistributionMapping: every field moves as it is, ghost cells included; nothing is
    // reset, dropped or rebuilt, so the results do not change.
    auto move = [&] (auto& mf) {
        if (!mf.ok()) { return; }
        using FA = std::decay_t<decltype(mf)>;
        FA moved(mf.boxArray(), dm, mf.nComp(), mf.nGrowVect(), amrex::MFInfo().SetArena(mf.arena()));
        moved.Redistribute(mf, 0, 0, mf.nComp(), mf.nGrowVect());
        mf = std::move(moved);
    };
    move(m_phi); move(m_phi_old); move(m_region); move(m_band); move(m_newly_burned);
    move(m_normal); move(m_vel); move(m_front); move(m_burn); move(m_fuel); move(m_slope); move(m_wind_mf);
    move(m_moist); move(m_forcing); move(m_accum);
    move(m_t_arr);
    m_dm = dm;
    m_barrier.Invalidate();                // barriers: face ids and masks on the new mapping at the next use
}

// =============================================================================================
// Stepping
// =============================================================================================

void CoreEngine::FillPhiGhosts (amrex::MultiFab& phi) const
{
    // Ghost cells outside the domain are unburned (phi = 1); FillBoundary fills the ones between boxes.
    phi.setBndry(LevelSet::kUnburnedPhi);
    phi.FillBoundary(m_geom.periodicity());
}

void CoreEngine::RefreshBand ()
{
    FillPhiGhosts(m_phi);
    LevelSet::UpdateBand(m_phi, m_region, m_band, m_geom, m_ls);
}

void CoreEngine::AdvanceInterval (Real fire_dt)
{
    BL_PROFILE("LSF::AdvanceInterval");
    if (!(fire_dt >= 0.0) || !std::isfinite(fire_dt)) { amrex::Abort("LSFIRE: AdvanceInterval needs fire_dt >= 0"); }
    m_accum.setVal(0.0);                       // new flux interval
    m_interval = fire_dt;
    const Real t_end = m_time + fire_dt;
    const Real eps = kTimeEps * std::max(Real(1), std::abs(t_end));
    ApplyPendingIgnition();
    // fire.moisture.update = interval: the start-up / pending cells take their initial moisture now
    if (MoistureByInterval()) { BL_PROFILE("LSF::Step::MoistureInit"); MoistureInit(); }
    Real dt_advanced = 0;                      // sum of the sub-step dt of this interval
    // First interval of a replay run
    if (m_arrival.enable && !m_replay_started) {
        m_replay_started = true;
        if (m_level == 0 && (m_arrival_info.rx != 1 || m_arrival_info.ry != 1)) {
            std::ostringstream os;
            os << "LSFIRE: fire.arrival.file = " << m_arrival.file << " is on a " << m_arrival_info.nx << " x "
               << m_arrival_info.ny << " grid, the fire level-0 grid is " << m_geom.Domain().length(0) << " x "
               << m_geom.Domain().length(1);
            amrex::Abort(os.str());
        }
        amrex::Print() << "LSFIRE arrival replay: fire level " << m_level << ": " << m_arrival_info.n_finite
                       << " level-0 cells with a prescribed arrival time in [" << m_arrival_info.t_min << ", "
                       << m_arrival_info.t_max << "] s from " << m_arrival.file << "; replay until t = "
                       << m_arrival.replay_end << " s\n";
        if (m_arrival_info.n_negative > 0) {
            amrex::Print() << "LSFIRE arrival replay: " << m_arrival_info.n_negative << " level-0 cells have a prescribed "
                           << "arrival time < 0 s: they are replayed with t_ign = 0 (t_ign < 0 marks unburned cells)\n";
        }
        // replay_end at or before the start: the cells up to replay_end ignite at once, with their own t_arrival
        if (!ReplayActive()) {
            ApplyReplay(m_arrival.replay_end, true);
            EndReplay();
        }
    }
    while (m_time < t_end - eps) {
        Real dt_max = t_end - m_time;
        // Replay phase: the replay alone moves the front; a step ends at replay_end
        if (ReplayActive()) {
            dt_max = std::min(dt_max, m_arrival.replay_end - m_time);
            ValidateInputs();
            ReplayStep(dt_max);
            dt_advanced += dt_max;
            if (!ReplayActive()) { EndReplay(); }
            continue;
        }
        // Land a step on a pending ignition time.
        for (const auto& p : m_pending) {
            if (p.t0 > m_time) { dt_max = std::min(dt_max, p.t0 - m_time); }
        }
        BL_PROFILE_VAR("LSF::Sub::ValidateInputs", pv_val);
        ValidateInputs();
        BL_PROFILE_VAR_STOP(pv_val);
        // Barriers: segment flags of this step and the blocked-face mask
        if (m_barrier_params.enable) {
            EnsureBarriers();
            BL_PROFILE("LSF::Sub::BarrierPrepare");
            m_barrier.Prepare(m_geom, m_ba, m_dm, m_time);
        }
        // 1-3. ghosts, band, normals, front velocity
        { BL_PROFILE("LSF::Sub::FillPhiGhosts"); FillPhiGhosts(m_phi); }
        { BL_PROFILE("LSF::Sub::UpdateBand"); LevelSet::UpdateBand(m_phi, m_region, m_band, m_geom, m_ls); }
        { BL_PROFILE("LSF::Sub::ComputeNormals"); LevelSet::ComputeNormals(m_phi, m_band, m_normal, m_geom, m_barrier.Mask()); }
        bool near_edge = false;
        if (!m_edge_warned) { BL_PROFILE("LSF::Sub::FrontNearRegionEdge"); near_edge = LevelSet::FrontNearRegionEdge(m_phi, m_region, m_band, m_geom); }
        if (!m_edge_warned && near_edge) {
            OneTimeWarning("the fire front reached the edge of the fire region; it stops there"
                           + (m_config.region_edge_note.empty() ? std::string() : ". " + m_config.region_edge_note));
            m_edge_warned = true;
        }
        { BL_PROFILE("LSF::Sub::ComputeFrontVelocity"); ComputeFrontVelocity(); }
        // 4. time step
        BL_PROFILE_VAR("LSF::Sub::StableTimeStep", pv_dt);
        Real dt = LevelSet::StableTimeStep(m_phi, m_vel, m_band, m_geom, m_ls);
        BL_PROFILE_VAR_STOP(pv_dt);
        dt = std::min(dt, dt_max);
        { BL_PROFILE("LSF::Sub::Step"); Step(dt); }
        dt_advanced += dt;
        ApplyPendingIgnition();
    }
    // fire.moisture.update = interval: one timelag update over the interval actually advanced
    if (MoistureByInterval() && dt_advanced > 0) { BL_PROFILE("LSF::Step::MoistureUpdate"); MoistureTimelag(dt_advanced); }
    { BL_PROFILE("LSF::RefreshBandEnd"); RefreshBand(); }   // keep the band current for tagging and output
}

void CoreEngine::Step (Real dt)
{
    const Real t = m_time;
    { BL_PROFILE("LSF::Step::CopyPhiOld"); amrex::MultiFab::Copy(m_phi_old, m_phi, 0, 0, 1, 0); }
    LevelSet::FillGhosts fill = [this] (amrex::MultiFab& f) { BL_PROFILE("LSF::Step::RK2FillGhosts"); FillPhiGhosts(f); };
    { BL_PROFILE("LSF::Step::AdvanceRK2"); LevelSet::AdvanceRK2(m_phi, m_vel, m_band, m_region, dt, m_geom, m_ls, fill, m_newly_burned, m_barrier.Mask()); }
    { BL_PROFILE("LSF::Step::RecordNewlyBurned"); RecordNewlyBurned(t, dt); }                  // 5
    // Barriers: segments engaged in this step (global; draws their outcome)
    if (m_barrier_params.enable) { BL_PROFILE("LSF::Step::DetectEngagements"); m_barrier.DetectEngagements(m_phi, m_region, m_geom, t + dt); }
    { BL_PROFILE("LSF::Step::ReleaseHeat"); ReleaseHeat(t, dt); }                        // 6
    if (!MoistureByInterval()) { BL_PROFILE("LSF::Step::UpdateMoisture"); UpdateMoisture(dt); }                        // 7 (the spread and the water of this step used the old moisture)
    m_time = t + dt;
}

void CoreEngine::ComputeFrontVelocity ()
{
    const SurfaceFuel::FuelBed* beds = m_beds.data();
    const SurfaceSpread::Params sp = m_spread;
    const EllipticalSpread::Params ep = m_ellipse;
    const WindAdjustment::Params wp = m_wind;
    const Real* z0tab = m_z0.data();
    const Real m_lh = m_m_lh, m_lw = m_m_lw, tsf = m_terrain_scale;
    constexpr Real ftmin_to_ms = SurfaceSpread::Units::m_per_ft / SurfaceSpread::Units::s_per_min;

    for (amrex::MFIter mfi(m_vel); mfi.isValid(); ++mfi) {
        auto const& v = m_vel.array(mfi);
        auto const& fr = m_front.array(mfi);
        auto const& bd = m_band.const_array(mfi);
        auto const& nv = m_normal.const_array(mfi);
        auto const& f = m_fuel.const_array(mfi);
        auto const& w = m_wind_mf.const_array(mfi);
        auto const& sl = m_slope.const_array(mfi);
        auto const& mo = m_moist.const_array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            v(i, j, k, 0) = Real(0); v(i, j, k, 1) = Real(0);
            for (int n = 0; n < kNumFront; ++n) { fr(i, j, k, n) = Real(0); }
            if (!LevelSet::InBand(bd(i, j, k))) { return; }
            const int id = f(i, j, k);
            const SurfaceFuel::FuelBed& bed = beds[id];
            if (!bed.burnable) { return; }        // wind and spread only for burnable cells
            // 20-ft and midflame wind; direction of the input wind.
            const Real ux = w(i, j, k, kWindU), uy = w(i, j, k, kWindV);
            const Real U = std::sqrt(ux * ux + uy * uy);
            const WindAdjustment::Result wr = WindAdjustment::Evaluate(U, w(i, j, k, kWindZ), VegetationAt(bed, z0tab[id]), wp);
            const Real wx = NumericHelpers::IsPositive(U) ? ux / U : Real(0);
            const Real wy = NumericHelpers::IsPositive(U) ? uy / U : Real(0);
            // Slope: tan^2 and the unit upslope vector.
            const Real sx = sl(i, j, k, 0), sy = sl(i, j, k, 1);
            const Real tan2 = sx * sx + sy * sy;
            const Real smag = std::sqrt(tan2);
            const Real upx = NumericHelpers::IsPositive(smag) ? sx / smag : Real(0);
            const Real upy = NumericHelpers::IsPositive(smag) ? sy / smag : Real(0);
            // Surface spread (Rothermel)
            SurfaceSpread::Inputs si;
            si.m_1h = mo(i, j, k, FuelMoisture::k1h);
            si.m_10h = mo(i, j, k, FuelMoisture::k10h);
            si.m_100h = mo(i, j, k, FuelMoisture::k100h);
            si.m_lh = m_lh; si.m_lw = m_lw;
            si.wind_midflame_mph = wr.u_midflame / kMsPerMph;
            si.tan2_slope = tan2;
            si.adjustment = Real(1);
            const SurfaceSpread::Result sr = SurfaceSpread::Evaluate(bed, si, sp);
            // Elliptical spread (phi_s scaled by terrain_scale_factor)
            EllipticalSpread::Inputs ei;
            ei.ros0_ftmin = sr.ros0_ftmin; ei.phi_wind = sr.phi_wind; ei.phi_slope = sr.phi_slope * tsf;
            ei.heat_per_area_kjm2 = sr.heat_per_area_kjm2;
            ei.wind_x = wx; ei.wind_y = wy; ei.upslope_x = upx; ei.upslope_y = upy;
            const EllipticalSpread::Shape shape = EllipticalSpread::ComputeShape(bed, ei, ep);
            const Real hpa = sr.heat_per_area_kjm2;
            const Real u20_mph = wr.u20 / kMsPerMph;
            const EllipticalSpread::Front fs = EllipticalSpread::FrontVelocity(shape, hpa, nv(i, j, k, 0), nv(i, j, k, 1));
            v(i, j, k, 0) = fs.ux_ms;
            v(i, j, k, 1) = fs.uy_ms;
            fr(i, j, k, kRosPsi) = fs.ros_normal_ftmin * ftmin_to_ms;
            fr(i, j, k, kFlinPsi) = fs.fireline_kwm;
            fr(i, j, k, kWs20Mph) = u20_mph;
        });
    }
}

void CoreEngine::RecordNewlyBurned (Real t, Real dt)
{
    const Real dx = m_geom.CellSize(0);
    const Real m_lh = m_m_lh, m_lw = m_m_lw;
    for (amrex::MFIter mfi(m_burn); mfi.isValid(); ++mfi) {
        auto const& nb = m_newly_burned.const_array(mfi);
        auto const& mo = m_moist.const_array(mfi);   // the moisture used by the spread of this step
        auto const& pn = m_phi_old.const_array(mfi);
        auto const& p1 = m_phi.const_array(mfi);
        auto const& fr = m_front.const_array(mfi);
        auto const& b = m_burn.array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (nb(i, j, k) == 0) { return; }
            // phi^n > 0 >= phi^{n+1}: the denominator is positive.
            const Real a = pn(i, j, k), c = p1(i, j, k);
            b(i, j, k, kTign) = t + dt * a / (a - c);
            const Real R = fr(i, j, k, kRosPsi);
            b(i, j, k, kTransit) = dx / NumericHelpers::FloorAt(R, kMinTransitRos);
            b(i, j, k, kRosIgn) = R;
            b(i, j, k, kFlinIgn) = fr(i, j, k, kFlinPsi);
            StoreIgnitionMoisture(b, mo, i, j, k, m_lh, m_lw);
        });
    }
}

void CoreEngine::ReleaseHeat (Real t, Real dt)
{
    const SurfaceFuel::FuelBed* beds = m_beds.data();
    const Real* tau_tab = m_tau.data();
    const Real* hlow_tab = m_hlow.data();
    const HeatRelease::Params hr = m_heat;
    const Real chi_r = hr.radiant_fraction, chi_g = hr.ground_fraction;
    // T_0 from the moisture forcing when present, else fire.heat_release.air_temperature
    const bool forcing_T = m_moisture.enable && m_have_forcing;
    const Real T_const = hr.air_temperature;
    const Real t1 = t + dt;
    for (amrex::MFIter mfi(m_burn); mfi.isValid(); ++mfi) {
        auto const& b = m_burn.array(mfi);
        auto const& f = m_fuel.const_array(mfi);
        auto const& fc = m_forcing.const_array(mfi);
        auto const& acc = m_accum.array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const Real tign = b(i, j, k, kTign);
            if (tign < Real(0)) { return; }
            const int id = f(i, j, k);
            const SurfaceFuel::FuelBed& bed = beds[id];
            const Real tx = b(i, j, k, kTransit);
            const Real a1 = t1 - tign;
            const Real q_w = HeatRelease::WaterHeat(forcing_T ? fc(i, j, k, FuelMoisture::kT) : T_const);
            Real heat = Real(0), water = Real(0);
            // Surface fuel: dm = m (F(a0) - F(a1)); the rest at once when F < min_fraction.
            const Real F0 = b(i, j, k, kFracLeft);
            if (bed.burnable && F0 >= hr.min_fraction && F0 > Real(0)) {
                Real F1 = HeatRelease::FractionLeft(a1, tau_tab[id], hr.transit ? tx : Real(0));
                if (F1 < hr.min_fraction) { F1 = Real(0); }
                // Guard: never negative consumption (F is decreasing in time; a cell filled from a coarser level
                // whose fuel id is changed later by the driver could otherwise give F1 > F0).
                F1 = amrex::min(F1, F0);
                const Real dF = F0 - F1;
                Real Mk[HeatRelease::kNumClass];                               // moisture at ignition
                for (int n = 0; n < HeatRelease::kNumClass; ++n) { Mk[n] = b(i, j, k, int(kMoistIgn) + n); }
                const Real h_low = hlow_tab[id];
                for (int n = 0; n < HeatRelease::kNumClass; ++n) {
                    const Real dm = ConsumedMass(bed, hr, n) * dF;
                    heat += HeatRelease::SensibleHeatPerKg(h_low, Mk[n], chi_r, chi_g, q_w) * dm;
                    water += (Mk[n] + hr.water_yield) * dm;
                }
                b(i, j, k, kFracLeft) = F1;
            } else if (!bed.burnable) {
                b(i, j, k, kFracLeft) = Real(0);
            }
            acc(i, j, k, kAccHeat) += heat;
            acc(i, j, k, kAccWater) += water;
        });
    }
}

void CoreEngine::UpdateMoisture (Real dt)
{
    if (!m_moisture.enable) { return; }
    if (!m_have_forcing) {
        amrex::Abort("LSFIRE: fire.moisture.model = timelag needs a forcing: SetMoistureForcing, or "
                     "fire.moisture.air_temperature and fire.moisture.relative_humidity");
    }
    const FuelMoisture::KernelParams kp = m_moisture.k;
    const bool use_rain = m_moisture.use_rain;
    const bool init_eq = !m_moisture_initialised && m_moisture.initial == "equilibrium";
    for (amrex::MFIter mfi(m_moist); mfi.isValid(); ++mfi) {
        auto const& mo = m_moist.array(mfi);
        auto const& fc = m_forcing.const_array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const Real T = fc(i, j, k, FuelMoisture::kT), rh = fc(i, j, k, FuelMoisture::kRH);
            const Real rain = use_rain ? fc(i, j, k, FuelMoisture::kRain) : Real(0);
            if (init_eq) {
                Real Ed, Ew;
                FuelMoisture::Equilibrium(T, rh, kp.equilibrium_offset, Ed, Ew);
                for (int n = 0; n < FuelMoisture::kNumDead; ++n) { mo(i, j, k, n) = Real(0.5) * (Ed + Ew); }
            }
            for (int n = 0; n < FuelMoisture::kNumDead; ++n) {
                mo(i, j, k, n) = FuelMoisture::Update(kp, n, mo(i, j, k, n), T, rh, rain, dt);
            }
        });
    }
    m_moisture_initialised = true;
}

void CoreEngine::MoistureInit ()
{
    // The cells that UpdateMoisture would start from the equilibrium of the current forcing (every cell
    // at start-up with fire.moisture.initial = equilibrium); nothing else changes.
    if (!m_moisture.enable) { return; }
    if (!m_have_forcing) {
        amrex::Abort("LSFIRE: fire.moisture.model = timelag needs a forcing: SetMoistureForcing, or "
                     "fire.moisture.air_temperature and fire.moisture.relative_humidity");
    }
    const FuelMoisture::KernelParams kp = m_moisture.k;
    const bool init_eq = !m_moisture_initialised && m_moisture.initial == "equilibrium";
    for (amrex::MFIter mfi(m_moist); mfi.isValid(); ++mfi) {
        auto const& mo = m_moist.array(mfi);
        auto const& fc = m_forcing.const_array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (init_eq) {
                Real Ed, Ew;
                FuelMoisture::Equilibrium(fc(i, j, k, FuelMoisture::kT), fc(i, j, k, FuelMoisture::kRH),
                                          kp.equilibrium_offset, Ed, Ew);
                for (int n = 0; n < FuelMoisture::kNumDead; ++n) { mo(i, j, k, n) = Real(0.5) * (Ed + Ew); }
            }
        });
    }
    m_moisture_initialised = true;
}

void CoreEngine::MoistureTimelag (Real dt)
{
    // One timelag update of every cell and dead class over dt (the forcing is constant in the interval)
    if (!m_moisture.enable) { return; }
    if (!m_have_forcing) {
        amrex::Abort("LSFIRE: fire.moisture.model = timelag needs a forcing: SetMoistureForcing, or "
                     "fire.moisture.air_temperature and fire.moisture.relative_humidity");
    }
    const FuelMoisture::KernelParams kp = m_moisture.k;
    const bool use_rain = m_moisture.use_rain;
    for (amrex::MFIter mfi(m_moist); mfi.isValid(); ++mfi) {
        auto const& mo = m_moist.array(mfi);
        auto const& fc = m_forcing.const_array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const Real T = fc(i, j, k, FuelMoisture::kT), rh = fc(i, j, k, FuelMoisture::kRH);
            const Real rain = use_rain ? fc(i, j, k, FuelMoisture::kRain) : Real(0);
            for (int n = 0; n < FuelMoisture::kNumDead; ++n) {
                mo(i, j, k, n) = FuelMoisture::Update(kp, n, mo(i, j, k, n), T, rh, rain, dt);
            }
        });
    }
}

// =============================================================================================
// Outputs
// =============================================================================================

void CoreEngine::MeanFlux (int comp, amrex::MultiFab& dst) const
{
    dst.setVal(0.0);
    if (!NumericHelpers::IsPositive(m_interval)) { return; }
    amrex::MultiFab mean(m_ba, m_dm, 1, 0);
    amrex::MultiFab::Copy(mean, m_accum, comp, 0, 1, 0);
    mean.mult(Real(1) / m_interval);
    dst.ParallelCopy(mean, 0, 0, 1, 0, 0, m_geom.periodicity());
}

Real CoreEngine::BurnedArea () const
{
    amrex::ReduceOps<amrex::ReduceOpSum> op;
    amrex::ReduceData<long> data(op);
    for (amrex::MFIter mfi(m_phi); mfi.isValid(); ++mfi) {
        auto const& p = m_phi.const_array(mfi);
        op.eval(mfi.validbox(), data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> amrex::GpuTuple<long> {
            return {LevelSet::IsBurned(p(i, j, k)) ? 1L : 0L};
        });
    }
    long n = amrex::get<0>(data.value(op));
    amrex::ParallelDescriptor::ReduceLongSum(n);
    return static_cast<Real>(n) * m_geom.CellSize(0) * m_geom.CellSize(1);
}

long CoreEngine::BandSize () const
{
    return m_band.sum(0);
}

std::vector<std::pair<int, int>> CoreEngine::BandCells () const
{
    amrex::iMultiFab host(m_ba, m_dm, 1, 0, amrex::MFInfo().SetArena(amrex::The_Pinned_Arena()));
    amrex::iMultiFab::Copy(host, m_band, 0, 0, 1, 0);
    amrex::Gpu::streamSynchronize();
    std::vector<std::pair<int, int>> cells;
    for (amrex::MFIter mfi(host); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        auto const& bd = host.const_array(mfi);
        const int k = bx.smallEnd(2);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                if (LevelSet::InBand(bd(i, j, k))) { cells.emplace_back(i, j); }
            }
        }
    }
    return cells;
}

// =============================================================================================
// Gradual ignition from a prescribed arrival-time field
// =============================================================================================

void CoreEngine::LoadArrival ()
{
    m_arrival_info = Arrival::Load(m_arrival.file, m_geom, m_ba, m_dm, &m_t_arr);
}

bool CoreEngine::InArrivalReplay (Real t) const
{
    if (!m_arrival.enable) { return false; }
    const Real end = m_arrival.replay_end;
    return t < end - kTimeEps * std::max(Real(1), std::abs(end));
}

void CoreEngine::ApplyReplay (Real bound, bool inclusive)
{
    // Every unburned cell with a prescribed arrival before `bound` ignites with t_ign = its arrival time, transit 0
    // and its ignition moisture, as the other ignitions.
    const Real m_lh = m_m_lh, m_lw = m_m_lw;
    for (amrex::MFIter mfi(m_phi); mfi.isValid(); ++mfi) {
        auto const& ph = m_phi.array(mfi);
        auto const& b = m_burn.array(mfi);
        auto const& ta = m_t_arr.const_array(mfi);
        auto const& rg = m_region.const_array(mfi);
        auto const& mo = m_moist.const_array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const Real t = ta(i, j, k);
            if (!LevelSet::InRegion(rg(i, j, k)) || !Arrival::IgnitesBy(t, bound, inclusive) || LevelSet::IsBurned(ph(i, j, k))) {
                return;
            }
            ph(i, j, k) = Real(-1);
            b(i, j, k, kTign) = Arrival::IgnitionTime(t);
            b(i, j, k, kTransit) = Real(0);
            StoreIgnitionMoisture(b, mo, i, j, k, m_lh, m_lw);
        });
    }
}

void CoreEngine::ReplayStep (Real dt)
{
    BL_PROFILE("LSF::ReplayStep");
    // Step [t, t + dt] of the replay phase: the replay ignitions, then heat release and fuel moisture as in
    // Step. No level-set advection, no barrier engagements.
    const Real t = m_time, t1 = t + dt;
    const bool last = !InArrivalReplay(t1);   // the step ends the replay (it ends at replay_end)
    ApplyReplay(last ? m_arrival.replay_end : t1, last);
    ReleaseHeat(t, dt);
    if (!MoistureByInterval()) { UpdateMoisture(dt); }   // interval mode: once at the end of the interval
    m_time = t1;
}

long CoreEngine::ReplayedCells () const
{
    if (!m_t_arr.ok()) { return 0; }
    amrex::ReduceOps<amrex::ReduceOpSum> op;
    amrex::ReduceData<long> data(op);
    for (amrex::MFIter mfi(m_phi); mfi.isValid(); ++mfi) {
        auto const& ph = m_phi.const_array(mfi);
        auto const& b = m_burn.const_array(mfi);
        auto const& ta = m_t_arr.const_array(mfi);
        op.eval(mfi.validbox(), data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> amrex::GpuTuple<long> {
            const Real t = ta(i, j, k);
            return {(Arrival::HasArrival(t) && LevelSet::IsBurned(ph(i, j, k)) && b(i, j, k, kTign) == Arrival::IgnitionTime(t)) ? 1L : 0L};
        });
    }
    long n = amrex::get<0>(data.value(op));
    amrex::ParallelDescriptor::ReduceLongSum(n);
    return n;
}

std::string CoreEngine::ArrivalReplaySummary () const
{
    if (!ReplayActive() || !m_t_arr.ok()) { return {}; }
    const long n = ReplayedCells();
    const Real area = BurnedArea();
    std::ostringstream os;
    os << "arrival replay: " << n << " cells replayed, burned area " << area << " m^2 at t = " << m_time
       << " s (replay until " << m_arrival.replay_end << " s)";
    return os.str();
}

void CoreEngine::EndReplay ()
{
    const long n = ReplayedCells();
    const Real area = BurnedArea();
    amrex::Print() << "LSFIRE arrival replay ended on fire level " << m_level << " at t = " << m_arrival.replay_end
                   << " s: " << n << " cells replayed, burned area " << area << " m^2; free spread from now on\n";
    m_t_arr.clear();
}

// =============================================================================================
// Barriers
// =============================================================================================

void CoreEngine::EnsureBarriers () const
{
    if (!m_barrier_params.enable || m_barrier.Enabled()) { return; }
    m_barrier.Attach(std::make_shared<BarrierSet>(m_barrier_params, m_geom));
}

std::string CoreEngine::BarrierSummary () const
{
    if (!m_barrier_params.enable) { return {}; }
    EnsureBarriers();
    return m_barrier.Set()->Summary(m_time);
}

void CoreEngine::WriteBarrierReport (const std::string& path) const
{
    if (!m_barrier_params.enable || !m_barrier_params.segment_report) { return; }
    EnsureBarriers();
    m_barrier.Set()->WriteReport(path, m_time);
}

void CoreEngine::FillBarrierPlot (amrex::MultiFab& mf) const
{
    if (!m_barrier_params.enable) { mf.setVal(0.0); return; }
    EnsureBarriers();
    amrex::MultiFab tmp(m_ba, m_dm, 1, 0);
    m_barrier.FillPlot(m_geom, m_ba, m_dm, m_time, tmp);
    mf.setVal(0.0);
    mf.ParallelCopy(tmp, 0, 0, 1, 0, 0, m_geom.periodicity());
}

} // namespace Core
