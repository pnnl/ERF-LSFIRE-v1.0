#include <AMReX_BLProfiler.H>
#include <type_traits>
#include "FireHierarchy.H"
#include "CoreEngine.H"
#include <AMReX_MultiFabUtil.H>
#include <AMReX_TagBox.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_FabArrayUtility.H>
#include <AMReX_GpuContainers.H>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

using namespace amrex;

namespace {
void RecordArrivalTimeKernel(MultiFab& arrival_mf, const MultiFab& old_mf,
                             const MultiFab& new_mf, Real time, Real dt)
{
    for (MFIter mfi(arrival_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto arrival = arrival_mf.array(mfi);
        auto old_phi = old_mf.const_array(mfi);
        auto new_phi = new_mf.const_array(mfi);
        const Box bx = mfi.tilebox();
        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            if (arrival(i,j,k) < 0.0 && new_phi(i,j,k) <= 0.0) {
                const Real old_value = old_phi(i,j,k);
                const Real new_value = new_phi(i,j,k);
                const Real fraction = old_value > 0.0 && old_value != new_value
                    ? amrex::min(Real(1.0), amrex::max(Real(0.0),
                        old_value / (old_value - new_value)))
                    : Real(0.0);
                arrival(i,j,k) = time + dt * fraction;
            }
        });
    }
}
}

// ============================================================================
// Constructor / Destructor
// ============================================================================

FireHierarchy::FireHierarchy()
{
    ConstructCommon();
}

FireHierarchy::FireHierarchy(const Geometry& level0_geom, const AmrInfo& amr_info)
    : AmrCore(level0_geom, amr_info), m_coupled(true)
{
    ConstructCommon();
}

void FireHierarchy::ConstructCommon()
{
    if (max_level != 0) {
        Abort("LSFIRE runs on one fire grid: set amr.max_level = 0");
    }
    ReadParameters();

    int nlevs_max = max_level + 1;
    m_phi_new.resize(nlevs_max);
    m_phi_old.resize(nlevs_max);
    m_arrival_time.resize(nlevs_max);
    m_t_new.resize(nlevs_max, 0.0);
    m_t_old.resize(nlevs_max, -1.0e10);
    m_fire.resize(nlevs_max);
    m_istep.resize(nlevs_max, 0);
}

FireHierarchy::~FireHierarchy()
{
    // Barriers: coupled runs have no end-of-run hook: the segment outcomes are written when the hierarchy is
    // destroyed (I/O rank only; every rank holds the segment table, so this is not collective).
    if (m_coupled && !m_fire.empty() && m_fire[0] && m_fire[0]->BarriersEnabled()) {
        m_fire[0]->WriteBarrierReport("barrier_segments.csv");
    }
}

// ============================================================================
// ReadParameters
// ============================================================================

void FireHierarchy::ReadParameters()
{
    // Domain / time / output parameters: standalone driver only. A coupled host decides
    // when to stop (AdvanceTo), so ComputeDt must not clip to a standalone stop time.
    if (m_coupled) {
        m_stop_time = std::numeric_limits<Real>::max();
    }
    if (!m_coupled) {
        ParmParse pp("time");
        pp.query("t_final", m_stop_time);
        pp.query("output_interval", m_plot_interval);
        pp.query("max_step", m_max_step);
        pp.query("dt", m_dt_coarse);   // outer step (0 = auto from CFL)
    }

    if (!m_coupled) {
        ParmParse pp("output");
        pp.query("output_dir", m_output_dir);
    }

    // Fire model parameters
    {
        ParmParse pp("fire");

        pp.query("cfl", m_fire_config.cfl);
        pp.query("band_thickness", m_fire_config.band_thickness);
        pp.query("fuel_model_source", m_fire_config.fuel_model_source);
        pp.query("uniform_fuel_id", m_fire_config.uniform_fuel_id);
        pp.query("fuel_database_path", m_fire_config.fuel_database_path);

        m_fire_config.use_constant_wind = true;
        pp.query("constant_wind_u", m_fire_config.wind_u);
        pp.query("constant_wind_v", m_fire_config.wind_v);
        pp.query("wind_height", m_fire_config.wind_height);

        pp.query("fuel_moisture_1hr", m_fire_config.m1);
        pp.query("fuel_moisture_10hr", m_fire_config.m10);
        pp.query("fuel_moisture_100hr", m_fire_config.m100);
        pp.query("fuel_moisture_live_herb", m_fire_config.mlh);
        pp.query("fuel_moisture_live_woody", m_fire_config.mlw);

        pp.query("uniform_slope_x", m_fire_config.slope_x);
        pp.query("uniform_slope_y", m_fire_config.slope_y);

        pp.query("wind_data_scale_factor", m_fire_config.wind_data_scale_factor);

        pp.query("terrain_scale_factor",    m_fire_config.terrain_scale_factor);

        pp.query("ignition_x", m_ignition_x);
        pp.query("ignition_y", m_ignition_y);
        pp.query("ignition_radius", m_ignition_radius);
        if (m_ignition_radius < 0.0) { Abort("fire.ignition_radius must be >= 0"); }
        m_fire_config.ignition_radius = m_ignition_radius;
        pp.query("ignition_time", m_ignition_time);
        pp.query("ignition_type", m_ignition_type);
    }

    m_cfl = m_fire_config.cfl;
}

// ============================================================================
// InitData
// ============================================================================

void FireHierarchy::InitData()
{
    // The fire grid: the domain chopped by amr.max_grid_size / amr.blocking_factor
    InitFromScratch(0.0);
    FinishInitData();
}

void FireHierarchy::InitData(const BoxArray& ba0, const DistributionMapping& dm0)
{
    const Real time = 0.0;

    // The fire grid on the prescribed grids (as AmrMesh::MakeNewGrids(time), minus MakeBaseGrids)
    finest_level = 0;
    MakeNewLevelFromScratch(0, time, ba0, dm0);
    SetBoxArray(0, ba0);
    SetDistributionMap(0, dm0);

    FinishInitData();
}

void FireHierarchy::FinishInitData()
{
    // The fire engine of the fire grid
    for (int lev = 0; lev <= finest_level; ++lev) {
        if (!m_fire[lev]) { CreateLevelEngine(lev); }
    }

    // Ignition. With fire.ignition_type = arrival the engine replays the arrival-time field instead: no
    // point source.
    if (m_ignition_type == "arrival") {
        m_ignited = true;
    } else if (m_ignition_time <= 0.0) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            IgniteLevel(lev, 0.0, true);
        }
        m_ignited = true;
    }

    // Create output directory (standalone driver; a coupled host writes its own output)
    if (!m_coupled && ParallelDescriptor::IOProcessor()) {
        std::string cmd = "mkdir -p " + m_output_dir;
        std::system(cmd.c_str());
    }

    // Write initial state
    if (!m_coupled) { WritePlotFile(0); }

    Print() << "\nLSFIRE fire grid initialized: "
            << boxArray(0).size() << " boxes, "
            << "dx = " << Geom(0).CellSize(0) << " m\n\n";
}

// ============================================================================
// Fire engine of the fire grid
// ============================================================================

void FireHierarchy::CreateLevelEngine(int lev)
{
    const BoxArray& ba = boxArray(lev);
    const DistributionMapping& dm = DistributionMap(lev);
    m_fire[lev] = std::make_unique<LSFIRE::FireEngine>();
    m_fire[lev]->Initialize(Geom(lev), m_fire_config, &ba, &dm);
    m_fire[lev]->SetFireLevel(lev);
}

// ============================================================================
// IgniteLevel: ignition source (overridable, e.g. area ignition)
// ============================================================================

void FireHierarchy::SetIgnitionMask(int lev, const iMultiFab* mask)
{
    if (lev >= static_cast<int>(m_ignition_masks.size())) { m_ignition_masks.resize(lev + 1, nullptr); }
    m_ignition_masks[lev] = mask;
}

void FireHierarchy::IgniteLevel(int lev, amrex::Real time, bool initial)
{
    // Area ignition from a mask: every cell of the mask ignites at `time`
    if (lev < static_cast<int>(m_ignition_masks.size()) && m_ignition_masks[lev]) {
        m_fire[lev]->SetAreaIgnition(m_ignition_masks[lev]);
        MarkIgnitionArrival(lev, time);
        return;
    }

    if (initial) {
        m_fire[lev]->SetIgnition(m_ignition_x, m_ignition_y,
                                  m_ignition_radius, 0.0);
        MarkIgnitionArrival(lev, time);
    } else {
        m_fire[lev]->SetIgnition(m_ignition_x, m_ignition_y,
                                m_ignition_radius, time);
        // Point ignition is an event at `time`, not a crossing
        // inferred from the following numerical advance.
        MarkIgnitionArrival(lev, time);
    }
}

void FireHierarchy::MarkIgnitionArrival(int lev, amrex::Real time)
{
    m_fire[lev]->GetPhiField(m_phi_new[lev]);
    if (!m_arrival_time[lev].ok()) return;
    for (MFIter mfi(m_arrival_time[lev], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto arrival = m_arrival_time[lev].array(mfi);
        auto phi = m_phi_new[lev].const_array(mfi);
        ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            if (arrival(i,j,k) < Real(0.0) && phi(i,j,k) <= Real(0.0)) { arrival(i,j,k) = time; }
        });
    }
}

// ============================================================================
// Evolve (main time loop of the standalone driver)
// ============================================================================

void FireHierarchy::Evolve()
{
    BL_PROFILE("LSF::Evolve");
    Print() << "========================================\n";
    Print() << "Starting AMR simulation\n";
    Print() << "========================================\n\n";

    Real cur_time = m_t_new[0];
    m_next_plot_time = cur_time + m_plot_interval;
    m_coarse_step = 0;

    while (cur_time < m_stop_time && m_coarse_step < m_max_step) {
        // Compute coarse dt
        Real dt = ComputeDt(0);
        if (cur_time + dt > m_stop_time) {
            dt = m_stop_time - cur_time;
        }

        timeStep(0, cur_time, dt);

        cur_time += dt;
        m_coarse_step++;

        // Output: every plot interval, at the last step (max_step) and always at t_final, once
        // (a t_final that is a multiple of the interval is written by the interval test alone).
        const Real t_eps = Real(1.e-12) * std::max(Real(1.0), std::abs(m_stop_time));
        const bool at_stop = cur_time >= m_stop_time - t_eps;
        if (cur_time >= m_next_plot_time || m_coarse_step == m_max_step || at_stop) {
            int fire_lev = FireLevel();
            Real fire_area = GetCompositeBurnedArea();
            int nb_size = m_fire[fire_lev] ? m_fire[fire_lev]->GetNarrowBandSize() : 0;

            Print() << "Step " << m_coarse_step
                    << ": t = " << cur_time << " s"
                    << ", composite_fire_area = " << fire_area << " m^2"
                    << ", narrow_band = " << nb_size
                    << ", levels = " << finest_level + 1
                    << "\n";
            // Barrier segment counts, every output
            if (m_fire[0] && m_fire[0]->BarriersEnabled()) { Print() << "  " << m_fire[0]->BarrierSummary() << "\n"; }
            // Arrival replay progress, every output during the replay (collective on every rank)
            for (int lev = 0; lev <= finest_level; ++lev) {
                if (!m_fire[lev] || !m_fire[lev]->ArrivalReplayEnabled()) { continue; }
                const std::string rs = m_fire[lev]->ArrivalReplaySummary();
                if (!rs.empty()) { Print() << "  level " << lev << " " << rs << "\n"; }
            }

            m_plot_count++;
            WritePlotFile(m_plot_count);
            m_next_plot_time += m_plot_interval;
        }
    }

    // Barrier segment outcomes at the end of the run
    if (m_fire[0] && m_fire[0]->BarriersEnabled()) { m_fire[0]->WriteBarrierReport(m_output_dir + "/barrier_segments.csv"); }

    Print() << "\n========================================\n";
    Print() << "AMR simulation complete!\n";
    Print() << "  Steps: " << m_coarse_step << "\n";
    Print() << "  Final time: " << cur_time << " s\n";
    Print() << "  Plot files: " << m_plot_count << "\n";
    Print() << "========================================\n";
}

// ============================================================================
// AdvanceTo (coupled driver: advance to a target time)
// ============================================================================

int FireHierarchy::AdvanceTo(amrex::Real t_end, amrex::Real step)
{
    Real cur_time = m_t_new[0];
    int nsteps = 0;
    // Relative tolerance so a host step is never followed by a round-off sliver step
    const Real eps = Real(1.e-12) * std::max(Real(1.0), std::abs(t_end));
    while (cur_time < t_end - eps) {
        Real dt = (step > 0.0) ? step : ComputeDt(0);
        if (cur_time + dt > t_end - eps) {
            dt = t_end - cur_time;
        }
        // Land a step on fire.ignition_time so a delayed ignition happens exactly then
        // (ignition is applied at the start of the first step with time >= ignition_time)
        if (!m_ignited && m_ignition_time > cur_time + eps && cur_time + dt > m_ignition_time + eps) {
            dt = m_ignition_time - cur_time;
        }
        timeStep(0, cur_time, dt);
        cur_time += dt;
        ++nsteps;
    }
    return nsteps;
}

// ============================================================================
// timeStep
// ============================================================================

void FireHierarchy::timeStep(int lev, amrex::Real time, amrex::Real dt)
{
    BL_PROFILE("LSF::Hier::timeStep");

    // Save old state
    MultiFab::Copy(m_phi_old[lev], m_phi_new[lev], 0, 0, 1, 0);
    m_t_old[lev] = m_t_new[lev];
    // Arrival replay: a step in the replay window, or the first step of the level (a replay_end at or before the start
    // replays at once in the first interval)
    const bool replay_step = m_fire[lev] && m_fire[lev]->ArrivalReplayEnabled()
                             && (m_fire[lev]->InArrivalReplay(time) || m_istep[lev] == 0);

    // Advance this level
    AdvanceLevel(lev, time, dt);
    m_t_new[lev] = time + dt;
    m_istep[lev]++;

    RecordArrivalTime(lev, time, dt, replay_step);
}

void FireHierarchy::RecordArrivalTime(int lev, Real time, Real dt, bool replay_step)
{
    if (!m_arrival_time[lev].ok()) return;
    if (replay_step && m_fire[lev]) {
        // Arrival replay: the replayed cells burned at their prescribed arrival time, not at a crossing of phi^n = 1 and
        // phi^{n+1} = -1; cells that burned by spread after replay_end in the same step have the engine's
        // interpolated crossing time.
        MultiFab tign(boxArray(lev), DistributionMap(lev), 1, 0);
        m_fire[lev]->FillPlotVar("fire_ignition_time", tign);
        for (MFIter mfi(m_arrival_time[lev], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto arrival = m_arrival_time[lev].array(mfi);
            auto new_phi = m_phi_new[lev].const_array(mfi);
            auto ti = tign.const_array(mfi);
            ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                if (arrival(i,j,k) < Real(0.0) && new_phi(i,j,k) <= Real(0.0)) { arrival(i,j,k) = ti(i,j,k); }
            });
        }
        return;
    }
    RecordArrivalTimeKernel(m_arrival_time[lev], m_phi_old[lev],
                            m_phi_new[lev], time, dt);
}

// ============================================================================
// AdvanceLevel
// ============================================================================

void FireHierarchy::AdvanceLevel(int lev, amrex::Real time, amrex::Real dt)
{
    BL_PROFILE("LSF::Hier::AdvanceLevel");

    if (m_fire[lev]) {
        // Delayed ignition
        if (!m_ignited && time >= m_ignition_time) {
            for (int l = 0; l <= finest_level; ++l) {
                if (m_fire[l]) {
                    IgniteLevel(l, time, false);
                }
            }
            m_ignited = true;
        }

        // Advance the fire by dt (sub-cycled internally when the CFL step is smaller)
        m_fire[lev]->AdvanceInterval(dt);

        // Copy updated phi back to AMR field
        m_fire[lev]->GetPhiField(m_phi_new[lev]);
    }

    // Accumulate the fluxes for their interval means in the plotfile
    if (lev == finest_level && m_fire[lev]) {
            MFInfo host_info;
            host_info.SetArena(The_Managed_Arena());
            MultiFab hf(boxArray(lev), DistributionMap(lev), 1, 0, host_info);
            MultiFab mf(boxArray(lev), DistributionMap(lev), 1, 0, host_info);
            GetLevelHeatFlux(lev, hf);
            GetLevelMoistureFlux(lev, mf);

            // Define the accumulators at the first advance
            if (!m_cum_heat_flux.ok()) {
                m_cum_heat_flux.define(boxArray(lev), DistributionMap(lev), 1, 0);
                m_cum_moist_flux.define(boxArray(lev), DistributionMap(lev), 1, 0);
                m_cum_heat_flux.setVal(0.0);
                m_cum_moist_flux.setVal(0.0);
                m_cum_time = 0.0;
            }

            // Accumulate sum(flux x dt)
            MultiFab tmp(boxArray(lev), DistributionMap(lev), 1, 0);
            MultiFab::Copy(tmp, hf, 0, 0, 1, 0); tmp.mult(dt);
            MultiFab::Add(m_cum_heat_flux, tmp, 0, 0, 1, 0);
            MultiFab::Copy(tmp, mf, 0, 0, 1, 0); tmp.mult(dt);
            MultiFab::Add(m_cum_moist_flux, tmp, 0, 0, 1, 0);
            m_cum_time += dt;
    }
}

// ============================================================================
// ComputeDt
// ============================================================================

amrex::Real FireHierarchy::ComputeDt(int lev)
{
    Real dt;
    if (m_dt_coarse > 0.0) {
        // User specified time.dt in inputs — use directly
        dt = m_dt_coarse;
    } else {
        // Fall back: CFL-based conservative estimate (max fire speed ~10 m/s)
        Real dx = Geom(lev).CellSize(0);
        dt = m_cfl * dx / 10.0;
    }

    // Limit by stop time
    if (m_t_new[lev] + dt > m_stop_time) {
        dt = m_stop_time - m_t_new[lev];
    }

    return std::max(dt, 1.0e-10);
}

// ============================================================================
// AmrCore overrides
// ============================================================================

void FireHierarchy::MakeNewLevelFromScratch(int lev, amrex::Real time,
                                              const amrex::BoxArray& ba,
                                              const amrex::DistributionMapping& dm)
{
    MFInfo phi_info;
    phi_info.SetArena(The_Managed_Arena());
    m_phi_new[lev].define(ba, dm, 1, m_phi_nghost, phi_info);
    m_phi_old[lev].define(ba, dm, 1, m_phi_nghost, phi_info);
    m_arrival_time[lev].define(ba, dm, 1, 0);
    m_arrival_time[lev].setVal(-1.0);

    m_t_new[lev] = time;
    m_t_old[lev] = time - 1.0e10;

    // Initialize phi = 1.0 everywhere (unburned)
    m_phi_new[lev].setVal(1.0);
    m_phi_old[lev].setVal(1.0);
}

void FireHierarchy::MakeNewLevelFromCoarse(int /*lev*/, amrex::Real /*time*/,
                                             const amrex::BoxArray& /*ba*/,
                                             const amrex::DistributionMapping& /*dm*/)
{
    Abort("LSFIRE: the fire grid has no finer levels");
}

void FireHierarchy::RemakeLevel(int /*lev*/, amrex::Real /*time*/,
                                  const amrex::BoxArray& /*ba*/,
                                  const amrex::DistributionMapping& /*dm*/)
{
    Abort("LSFIRE: the fire grid is not regridded");
}

void FireHierarchy::RedistributeLevel(int lev, const DistributionMapping& dm)
{
    if (dm == DistributionMap(lev)) { return; }
    auto move = [&] (auto& mf) {
        if (!mf.ok()) { return; }
        using FA = std::decay_t<decltype(mf)>;
        FA moved(mf.boxArray(), dm, mf.nComp(), mf.nGrowVect(), MFInfo().SetArena(mf.arena()));
        moved.Redistribute(mf, 0, 0, mf.nComp(), mf.nGrowVect());
        mf = std::move(moved);
    };
    move(m_phi_new[lev]);
    move(m_phi_old[lev]);
    move(m_arrival_time[lev]);
    move(m_cum_heat_flux);
    move(m_cum_moist_flux);
    if (m_fire[lev]) { m_fire[lev]->Regrid(boxArray(lev), dm); }
    SetDistributionMap(lev, dm);
}

void FireHierarchy::ClearLevel(int lev)
{
    m_phi_new[lev].clear();
    m_phi_old[lev].clear();
    m_arrival_time[lev].clear();
    m_fire[lev].reset();
}

void FireHierarchy::ErrorEst(int /*lev*/, amrex::TagBoxArray& /*tags*/,
                               amrex::Real /*time*/, int /*ngrow*/)
{
}

// ============================================================================
// Fluxes and burned area
// ============================================================================

void FireHierarchy::GetLevelHeatFlux(int lev, MultiFab& dst) const
{
    AMREX_ALWAYS_ASSERT(lev >= 0 && lev <= finest_level && m_fire[lev]);
    AMREX_ALWAYS_ASSERT(dst.boxArray() == boxArray(lev));
    AMREX_ALWAYS_ASSERT(dst.DistributionMap() == DistributionMap(lev));
    m_fire[lev]->GetHeatFlux(dst);
}

void FireHierarchy::GetLevelMoistureFlux(int lev, MultiFab& dst) const
{
    AMREX_ALWAYS_ASSERT(lev >= 0 && lev <= finest_level && m_fire[lev]);
    AMREX_ALWAYS_ASSERT(dst.boxArray() == boxArray(lev));
    AMREX_ALWAYS_ASSERT(dst.DistributionMap() == DistributionMap(lev));
    m_fire[lev]->GetMoistureFlux(dst);
}

amrex::Real FireHierarchy::GetCompositeBurnedArea() const
{
    Real area = 0.0;
    const int lev = 0;
    if (!m_phi_new[lev].ok()) { return area; }
    MultiFab burned(boxArray(lev), DistributionMap(lev), 1, 0);
    for (MFIter mfi(burned, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto dst = burned.array(mfi);
        auto phi = m_phi_new[lev].const_array(mfi);
        const Box bx = mfi.tilebox();
        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            dst(i,j,k) = (k == 0 && phi(i,j,k) <= 0.0) ? Real(1.0) : Real(0.0);
        });
    }
    const auto dx = Geom(lev).CellSizeArray();
    area += burned.sum(0) * dx[0] * dx[1];
    return area;
}

// ============================================================================
// WritePlotFile
// ============================================================================

void FireHierarchy::WritePlotFile(int step)
{
    WritePlotFile(m_output_dir + "/fire_amr_" + std::to_string(step));
}

void FireHierarchy::WritePlotFile(const std::string& filename)
{
    BL_PROFILE("LSF::IO::WritePlotFile");
    static const std::array<std::string, 3> fire_scalar_keys = {
        "fire_heat_flux", "fire_moisture_flux", "fire_fuel_frac"
    };
    static const std::array<std::string, 3> fire_front_keys = {
        "fire_vel_u", "fire_vel_v", "fire_tagged"
    };
    Vector<std::string> varnames = {"fire_phi"};
    for (const auto& key : fire_scalar_keys) varnames.push_back(key);
    for (const auto& key : fire_front_keys) varnames.push_back(key);
    Vector<std::string> extra_names;
    GetExtraPlotVarNames(extra_names);
    for (const auto& key : extra_names) varnames.push_back(key);
    const int arrival_comp = static_cast<int>(varnames.size());
    varnames.push_back("fire_arrival_time");
    // Dead fuel moisture, only with fire.moisture.model = timelag
    std::string fmc_model = "constant";
    ParmParse("fire.moisture").query("model", fmc_model);
    const bool fmc = (fmc_model == "timelag");
    static const std::array<std::string, 3> fmc_keys = {"fire_fmc_1h", "fire_fmc_10h", "fire_fmc_100h"};
    const int fmc_comp = static_cast<int>(varnames.size());
    if (fmc) { for (const auto& key : fmc_keys) varnames.push_back(key); }
    // Barrier face states, only with fire.barrier.enable
    bool barrier = false;
    ParmParse("fire.barrier").query("enable", barrier);
    const int barrier_comp = static_cast<int>(varnames.size());
    if (barrier) { varnames.push_back("fire_barrier"); }
    // Ignition time t_ign of the engine, only with
    // fire.ignition_type = arrival
    const bool arrival_ign = (m_ignition_type == "arrival");
    const int tign_comp = static_cast<int>(varnames.size());
    if (arrival_ign) { varnames.push_back("fire_ignition_time"); }

    const int lev = 0;
    MultiFab out(boxArray(lev), DistributionMap(lev), varnames.size(), 0);
    out.setVal(0.0);
    MultiFab::Copy(out, m_phi_new[lev], 0, 0, 1, 0);
    MultiFab::Copy(out, m_arrival_time[lev], 0, arrival_comp, 1, 0);

    if (m_fire[lev]) {
        for (int n = 0; n < 3; ++n) {
            MFInfo host_info;
            host_info.SetArena(The_Managed_Arena());
            MultiFab tmp(boxArray(lev), DistributionMap(lev), 1, 0, host_info);
            m_fire[lev]->FillPlotVar(fire_scalar_keys[n], tmp);
            MultiFab::Copy(out, tmp, 0, 1 + n, 1, 0);
        }
        for (int n = 0; n < 3; ++n) {
            MFInfo host_info;
            host_info.SetArena(The_Managed_Arena());
            MultiFab tmp(boxArray(lev), DistributionMap(lev), 1, 0, host_info);
            tmp.setVal(0.0);
            m_fire[lev]->FillPlotVar(fire_front_keys[n], tmp);
            MultiFab::Copy(out, tmp, 0, 4 + n, 1, 0);
        }
        if (fmc) {
            for (int n = 0; n < 3; ++n) {
                MFInfo host_info;
                host_info.SetArena(The_Managed_Arena());
                MultiFab tmp(boxArray(lev), DistributionMap(lev), 1, 0, host_info);
                tmp.setVal(0.0);
                m_fire[lev]->FillPlotVar(fmc_keys[n], tmp);
                MultiFab::Copy(out, tmp, 0, fmc_comp + n, 1, 0);
            }
        }
        if (barrier) {
            MultiFab tmp(boxArray(lev), DistributionMap(lev), 1, 0);
            m_fire[lev]->FillPlotVar("fire_barrier", tmp);
            MultiFab::Copy(out, tmp, 0, barrier_comp, 1, 0);
        }
        if (arrival_ign) {
            MultiFab tmp(boxArray(lev), DistributionMap(lev), 1, 0);
            m_fire[lev]->FillPlotVar("fire_ignition_time", tmp);
            MultiFab::Copy(out, tmp, 0, tign_comp, 1, 0);
        }
    }

    // The fluxes: means over the output interval
    if (m_fire[lev] && m_cum_time > 0.0 && m_cum_heat_flux.ok()) {
        MultiFab::Copy(out, m_cum_heat_flux, 0, 1, 1, 0);
        MultiFab::Copy(out, m_cum_moist_flux, 0, 2, 1, 0);
        out.mult(1.0 / m_cum_time, 1, 2);
    }
    // The driver's extra variables
    for (int n = 0; n < static_cast<int>(extra_names.size()); ++n) {
        MultiFab tmp(boxArray(lev), DistributionMap(lev), 1, 0);
        tmp.setVal(0.0);
        FillExtraPlotVar(extra_names[n], tmp);
        MultiFab::Copy(out, tmp, 0, 7 + n, 1, 0);
    }

    const Vector<const MultiFab*> output_ptrs = {&out};
    const Vector<Geometry> geoms = {Geom(lev)};
    const Vector<int> level_steps = {m_istep[lev]};
    const Vector<IntVect> ref_ratios;
    WriteMultiLevelPlotfile(filename, 1, output_ptrs, varnames, geoms, m_t_new[0], level_steps, ref_ratios);

    // Reset the accumulators for the next output interval
    if (m_cum_heat_flux.ok()) {
        m_cum_heat_flux.setVal(0.0);
        m_cum_moist_flux.setVal(0.0);
    }
    m_cum_time = 0.0;
}
