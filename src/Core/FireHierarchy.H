#ifndef FIRE_HIERARCHY_H
#define FIRE_HIERARCHY_H

#include <AMReX_AmrCore.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include "LSFIRE_API.H"

#include <memory>
#include <string>
#include <utility>
#include <vector>

/**
 * @brief The fire grid of LSFIRE, shared by the standalone driver and the ERF adapter.
 *
 * One fire level (AMReX level 0; amr.max_level must be 0). It owns the level's FireEngine, the level set
 * phi kept for output, the arrival time of every cell and the interval means of the fluxes written to the
 * plotfile. Drivers derive from this class to supply the atmospheric forcing (AdvanceLevel).
 */
class FireHierarchy : public amrex::AmrCore
{
public:
    FireHierarchy();

    /** @brief Coupled construction (e.g. inside ERF): the geometry and the AMR settings are given
     *  explicitly, so the host code's amr.* and geometry.* inputs are not read; only fire.* is.
     *  Standalone-only inputs (time.*, output.*) are ignored. */
    FireHierarchy(const amrex::Geometry& level0_geom, const amrex::AmrInfo& amr_info);

    ~FireHierarchy() override;

    // ========================================================================
    // Initialization & Main Loop
    // ========================================================================

    /** @brief Initialize the fire grid and set the initial conditions. */
    virtual void InitData();

    /** @brief As InitData(), but the fire grid uses the given BoxArray/DistributionMapping
     *  (e.g. aligned with the host model's grid) instead of AMReX's own chopping. */
    void InitData(const amrex::BoxArray& ba0, const amrex::DistributionMapping& dm0);

    /** @brief Advance from the current time to t_end: steps of the fire's own default size (ComputeDt),
     *  the last one clipped to land on t_end. Returns the number of steps taken.
     *  step > 0 (a host model's interval): steps of that size instead, so one step per host
     *  interval; the engine still takes CFL substeps inside a step. */
    int AdvanceTo(amrex::Real t_end, amrex::Real step = 0.0);

    amrex::Real CurrentTime() const { return m_t_new[0]; }

    /** Fire engine of the fire grid (host-side access for couplers: fluxes, plot variables). */
    LSFIRE::FireEngine& LevelEngine(int lev) { return *m_fire[lev]; }
    const LSFIRE::FireEngine& LevelEngine(int lev) const { return *m_fire[lev]; }

    /** @brief Apply the ignition source: at t=0 (initial=true, inside InitData) or when
     *  fire.ignition_time is reached (initial=false). The default is the point ignition from fire.*;
     *  couplers may override it. Public because it launches device kernels. */
    virtual void IgniteLevel(int lev, amrex::Real time, bool initial);

    /** @brief Area ignition from a mask (1 = ignite) on the fire grid; used by IgniteLevel instead of
     *  the point source. The mask must outlive the ignition (initial, or when fire.ignition_time is
     *  reached). */
    void SetIgnitionMask(int lev, const amrex::iMultiFab* mask);

    /** @brief After an ignition source was applied at `time`: copy the engine's phi into the hierarchy
     *  and set fire_arrival_time = time for every burned cell that has no arrival time yet (an ignition
     *  is an event at `time`, not a crossing interpolated from the following step). Drivers that ignite
     *  inside AdvanceLevel must call it. Public because it launches device kernels. */
    void MarkIgnitionArrival(int lev, amrex::Real time);

    /** @brief Main time loop (standalone driver): advance to time.t_final, writing plotfiles. */
    void Evolve();

    /** Burned area [m^2] of the fire grid (phi <= 0). */
    amrex::Real GetCompositeBurnedArea() const;

    /** Mean fire fluxes of the last advance on the fire grid. Destination must use the fire grid's
     *  BoxArray/DistributionMapping. */
    void GetLevelHeatFlux(int lev, amrex::MultiFab& dst) const;
    void GetLevelMoistureFlux(int lev, amrex::MultiFab& dst) const;

    // ========================================================================
    // AmrCore overrides (required pure virtual functions)
    // ========================================================================

    /** @brief Create the fire grid (initialization). */
    void MakeNewLevelFromScratch(int lev, amrex::Real time,
                                  const amrex::BoxArray& ba,
                                  const amrex::DistributionMapping& dm) override;

    /** Not used: there are no finer fire levels (aborts). */
    void MakeNewLevelFromCoarse(int lev, amrex::Real time,
                                 const amrex::BoxArray& ba,
                                 const amrex::DistributionMapping& dm) override;

    /** Not used: the fire grid is not regridded (aborts). */
    void RemakeLevel(int lev, amrex::Real time,
                      const amrex::BoxArray& ba,
                      const amrex::DistributionMapping& dm) override;

    /** @brief Delete all data at a level. */
    void ClearLevel(int lev) override;

    /** No refinement: tags nothing. */
    void ErrorEst(int lev, amrex::TagBoxArray& tags,
                  amrex::Real time, int ngrow) override;

protected:
    // ========================================================================
    // Per-level data (accessible to subclasses)
    // ========================================================================

    /** Fire engine of the fire grid. */
    amrex::Vector<std::unique_ptr<LSFIRE::FireEngine>> m_fire;

    // ========================================================================
    // Configuration (read from inputs file; subclasses may override after ctor)
    // ========================================================================

    LSFIRE::Config m_fire_config;

    // Ignition state (subclasses can set m_ignited=true to suppress base-class
    // point ignition and handle ignition themselves)
    amrex::Real m_ignition_x = 0.0;
    amrex::Real m_ignition_y = 0.0;
    amrex::Real m_ignition_radius = LSFIRE::Config{}.ignition_radius;   // fire.ignition_radius [m] (default 0)
    amrex::Real m_ignition_time = 0.0;
    // fire.ignition_type: arrival replaces the point / area source by the engine's replay of
    // fire.arrival.file; the drivers handle point and area themselves.
    std::string m_ignition_type = "point";
    bool m_ignited = false;

    // ========================================================================
    // Time integration (virtual so subclasses can inject data before Advance)
    // ========================================================================

    /** @brief Advance the fire grid by dt.
     *
     *  Subclasses override this to call UpdateAtmosphericData() / SetAreaIgnition()
     *  before delegating to the base-class implementation, which calls
     *  AdvanceInterval(dt) and GetPhiField().
     */
    virtual void AdvanceLevel(int lev, amrex::Real time, amrex::Real dt);

    /** The fire level (0). */
    int FireLevel() const { return finest_level; }

    // ========================================================================
    // Hooks for extra plot variables (override in subclasses)
    // ========================================================================

    /** @brief Append extra variable names for the plotfile. */
    virtual void GetExtraPlotVarNames(amrex::Vector<std::string>& /*names*/) const {}

    /** @brief Fill one extra plot variable MultiFab on the fire grid. */
    virtual void FillExtraPlotVar(const std::string& /*name*/,
                                   amrex::MultiFab& /*mf*/) const {}

    /** Move the fire grid to a new DistributionMapping on the same BoxArray (load balance of the standalone
     *  driver; not used by the ERF adapter, whose fire mapping follows ERF): every field of the hierarchy and
     *  of the engine is moved as it is, then the level's mapping is set. Results do not change. Call at a
     *  flux-interval boundary (before the advance). Collective. */
    void RedistributeLevel(int lev, const amrex::DistributionMapping& dm);

private:
    // ========================================================================
    // Per-level data
    // ========================================================================

    /** Phi (level-set). */
    amrex::Vector<amrex::MultiFab> m_phi_new;
    amrex::Vector<amrex::MultiFab> m_phi_old;

    // Persistent first phi=0 crossing time; -1 means unburned.
    // This is grid state and survives narrow-band node removal.
    amrex::Vector<amrex::MultiFab> m_arrival_time;

    /** Time of the fire grid. */
    amrex::Vector<amrex::Real> m_t_new;
    amrex::Vector<amrex::Real> m_t_old;

    // ========================================================================
    // Time integration
    // ========================================================================

    /** @brief One step of the fire grid. */
    void timeStep(int lev, amrex::Real time, amrex::Real dt);

    /** Record first burned-sign crossing in persistent per-level grid state. A step that started in the
     *  arrival replay takes the engine's ignition time t_ign of the newly burned cells instead
     *  (the prescribed arrival time of replayed cells). */
    void RecordArrivalTime(int lev, amrex::Real time, amrex::Real dt, bool replay_step = false);

    /** @brief Step size of the standalone driver: time.dt, else fire.cfl * dx / (10 m/s). */
    amrex::Real ComputeDt(int lev);

    /** Create the fire engine of the fire grid. */
    void CreateLevelEngine(int lev);

    // ========================================================================
    // Output
    // ========================================================================

    /** @brief Write the fire fields to <output_dir>/fire_amr_<step>. */
    void WritePlotFile(int step);
    void WritePlotFile(const std::string& filename);

    // ========================================================================
    // Configuration (read from inputs file)
    // ========================================================================

    int m_phi_nghost = 3;              // Ghost cells for phi

    // Time stepping
    amrex::Real m_stop_time = 300.0;
    amrex::Real m_dt_coarse = 0.0;    // Outer step (0 = auto from CFL; set via time.dt)
    amrex::Real m_cfl = 0.4;
    int m_max_step = 100000;

    // Output
    amrex::Real m_plot_interval = 10.0;
    std::string m_output_dir = "output_amr";
    int m_plot_count = 0;

    // Evolve loop state
    amrex::Real m_next_plot_time = 0.0;
    int m_coarse_step = 0;

    // Step counter
    amrex::Vector<int> m_istep;

    // ========================================================================
    // Interval means of the plotfile fluxes: sum of (flux x dt) since the last plotfile,
    // divided by m_cum_time at output. Reset after each WritePlotFile.
    // ========================================================================
    amrex::MultiFab m_cum_heat_flux;   // W/m^2 s
    amrex::MultiFab m_cum_moist_flux;  // kg/m^2/s s
    amrex::Real     m_cum_time = 0.0;  // sum of dt since the last output

    /** @brief Read all parameters from inputs file. */
    void ReadParameters();
    void ConstructCommon();
    void FinishInitData();                   // fire engine, ignition, accumulators, first plot
    bool m_coupled = false;                  // constructed with explicit geometry (host code)
    amrex::Vector<const amrex::iMultiFab*> m_ignition_masks;  // per level, null = point/line
};

#endif // FIRE_HIERARCHY_H
