#ifndef LSFIRE_CORE_ENGINE_H_
#define LSFIRE_CORE_ENGINE_H_

// The fire engine of the fire grid, on cell-centred MultiFabs. It chains the modules:
//   SurfaceFuel, WindAdjustment, SurfaceSpread, EllipticalSpread,
//   LevelSet (band, normals, time step, SSP-RK2 advection),
//   HeatRelease (fire.heat_release.*),
//   FuelMoisture (fire.moisture.model = timelag),
//   barriers (fire.barrier.*; Core/BarrierSet.H),
//   arrival-time replay (fire.ignition_type = arrival, fire.arrival.*;
//   Core/ArrivalReplay.H).
// The facade LSFIRE::FireEngine (include/LSFIRE_API.H) owns one CoreEngine.
//
// Conventions: phi > 0 unburned (1 untouched), phi <= 0 burned, -1 for ignited cells. 2-D in (x, y);
// in a 3-D AMReX build the level has nz = 1 and every array is read at k = 0 of its own box.

#include "LSFIRE_API.H"

#include "Core/ArrivalReplay.H"
#include "Core/BarrierSet.H"

#include "Numerics/LevelSetAdvect.H"
#include "Numerics/LevelSetBand.H"
#include "Physics/EllipticalSpread.H"
#include "Physics/FuelMoisture.H"
#include "Physics/HeatRelease.H"
#include "Physics/SurfaceFuel.H"
#include "Physics/SurfaceSpread.H"
#include "Physics/WindAdjustment.H"

#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace Core {

//! 1 mi/h in m/s (exact: 1609.344 m / 3600 s). SurfaceSpread takes the midflame wind in mi/h.
inline constexpr amrex::Real kMsPerMph = 0.44704;

//! Floor on the spread rate in the transit time dx / R [m/s].
inline constexpr amrex::Real kMinTransitRos = 1.0e-3;

//! Fuel ids of the table: 0 .. kFuelTableSize-1 (fuel model numbers 0-303).
inline constexpr int kFuelTableSize = 304;

//! Components of the combustion state set when a cell burns.
//! kMoistIgn + n: the fuel moisture [fraction] of HeatRelease class n (1-h, 10-h, 100-h, live herbaceous,
//! live woody) when the cell ignited.
enum BurnComp { kTign = 0, kTransit = 1, kRosIgn = 2, kFlinIgn = 3, kFracLeft = 4,
                kMoistIgn = 5, kNumBurn = kMoistIgn + static_cast<int>(HeatRelease::kNumClass) };

//! Per-step front quantities of band cells, stored with the velocity.
enum FrontComp { kRosPsi = 0, kFlinPsi = 1, kWs20Mph = 2, kNumFront = 3 };

//! Wind components: u, v [m/s] at height z [m above ground].
enum WindComp { kWindU = 0, kWindV = 1, kWindZ = 2, kNumWind = 3 };

//! Accumulators over the current flux interval: heat [J/m^2], water vapour [kg/m^2].
enum AccumComp { kAccHeat = 0, kAccWater = 1, kNumAccum = 2 };

//! Exchange of flat Real records between ranks: send[r] goes to rank r (send.size() == number of ranks).
//! Returns the values received by this rank, in rank order (collective).
std::vector<amrex::Real> ExchangeByRank (std::vector<std::vector<amrex::Real>>& send);

class CoreEngine {
public:
    //! The level's geometry and grids; the facade's Config carries the engine keys.
    CoreEngine (const amrex::Geometry& geom, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm,
                const LSFIRE::Config& config);

    CoreEngine (const CoreEngine&) = delete;
    CoreEngine& operator= (const CoreEngine&) = delete;

    // ---- inputs ----
    //! Wind (u, v) [m/s] at wind_height [m] (or Config::atmos_wind_height when null), terrain height [m]
    //! (slope by central differences; null keeps the current slope), fuel ids (used only with
    //! fuel_model_source = landfire). Any BoxArray; copied into the engine's layout.
    void UpdateAtmosphericData (const amrex::MultiFab* wind_u, const amrex::MultiFab* wind_v,
                                const amrex::MultiFab* terrain, const amrex::iMultiFab* fuel_map,
                                const amrex::MultiFab* wind_height);
    //! Fuel model ids per cell, whatever the fuel_model_source (any BoxArray; copied).
    void SetFuelIds (const amrex::iMultiFab& fuel_ids);
    //! T [K], RH [0-1], rain [mm/h] (rain may be null); used with fire.moisture.model = timelag.
    void SetMoistureForcing (const amrex::MultiFab& T, const amrex::MultiFab& rh, const amrex::MultiFab* rain);

    // ---- ignition ----
    void SetIgnition (amrex::Real x, amrex::Real y, amrex::Real radius, amrex::Real t0);
    void SetAreaIgnition (const amrex::iMultiFab& mask);

    // ---- gradual ignition from a prescribed arrival-time field (replay) ----
    //! fire.ignition_type = arrival.
    bool ArrivalReplayEnabled () const { return m_arrival.enable; }
    //! True if a step starting at time t lies in the replay window (t < replay_end).
    bool InArrivalReplay (amrex::Real t) const;
    //! One log line during the replay: cells replayed so far and the burned area (empty otherwise). Collective.
    std::string ArrivalReplaySummary () const;

    // ---- time stepping ----
    //! Advance by fire_dt with as many stable steps as needed; starts a new flux interval.
    void AdvanceInterval (amrex::Real fire_dt);
    amrex::Real Time () const { return m_time; }

    //! Move the level to a new DistributionMapping on the same BoxArray (load balance) at a flux-interval
    //! boundary: every field moves as it is (ghost cells included) and nothing is rebuilt, so the results do
    //! not change. Any other BoxArray aborts.
    void Regrid (const amrex::BoxArray& ba, const amrex::DistributionMapping& dm);
    //! Fire level of this engine (log messages).
    void SetFireLevel (int lev) { m_level = lev; }
    int FireLevel () const { return m_level; }

    // ---- barriers ----
    bool BarriersEnabled () const { return m_barrier_params.enable; }
    //! One log line of segment counts at this level's time (empty when off). Collective at first use.
    std::string BarrierSummary () const;
    //! barrier_segments.csv at this level's time (I/O rank; not collective once the set exists).
    void WriteBarrierReport (const std::string& path) const;
    //! Plot field fire_barrier into mf (any BoxArray). Collective.
    void FillBarrierPlot (amrex::MultiFab& mf) const;

    // ---- outputs ----
    const amrex::MultiFab& Phi () const { return m_phi; }
    const amrex::MultiFab& Velocity () const { return m_vel; }
    const amrex::iMultiFab& Band () const { return m_band; }
    const amrex::MultiFab& BurnState () const { return m_burn; }
    const amrex::MultiFab& Front () const { return m_front; }
    const amrex::MultiFab& DeadMoisture () const { return m_moist; }
    const amrex::Geometry& Geom () const { return m_geom; }
    //! Mean sensible heat flux [W/m^2] / water vapour flux [kg/m^2/s] over the last flux interval.
    void GetHeatFlux (amrex::MultiFab& dst) const { MeanFlux(kAccHeat, dst); }
    void GetMoistureFlux (amrex::MultiFab& dst) const { MeanFlux(kAccWater, dst); }
    //! Burned area (phi <= 0) [m^2], global.
    amrex::Real BurnedArea () const;
    //! Number of band cells, global.
    long BandSize () const;
    //! Band cells (i, j) of this rank.
    std::vector<std::pair<int, int>> BandCells () const;
    bool MoistureModelEnabled () const { return m_moisture.enable; }

private:
    void ReadModuleParams (const LSFIRE::Config& config);
    void BuildFuelTables (const LSFIRE::Config& config);
    void ValidateInputs ();                     // fuel ids, burnout weights, wind heights (aborts)
    void FillPhiGhosts (amrex::MultiFab& phi) const;
    void RefreshBand ();                        // ghost fill + UpdateBand
    void ApplyPendingIgnition ();
    void IgniteCircle (amrex::Real x, amrex::Real y, amrex::Real radius, amrex::Real t0);
    void ComputeFrontVelocity ();               // step 3
    void RecordNewlyBurned (amrex::Real t, amrex::Real dt);   // step 5
    void ReleaseHeat (amrex::Real t, amrex::Real dt);         // step 6
    void UpdateMoisture (amrex::Real dt);                     // step 7 (fire.moisture.update = substep)
    // fire.moisture.update = interval: the initial moisture of the cells that need one at the start of
    // the interval, and one timelag update over the interval at its end
    bool MoistureByInterval () const { return m_moisture.enable && m_moisture.update == "interval"; }
    void MoistureInit ();
    void MoistureTimelag (amrex::Real dt);
    void DefineState (const amrex::BoxArray& ba, const amrex::DistributionMapping& dm);   // state at start-up values
    void Step (amrex::Real dt);
    void MeanFlux (int comp, amrex::MultiFab& dst) const;
    void EnsureBarriers () const;               // the barrier set (level 0: created from the file)
    // arrival-time replay
    //! t_arrival of the arrival file on the current grids (collective).
    void LoadArrival ();
    bool ReplayActive () const { return InArrivalReplay(m_time); }
    void ApplyReplay (amrex::Real bound, bool inclusive);   // ignite unburned cells with t_arrival < bound (<= if inclusive)
    void ReplayStep (amrex::Real dt);           // one step of the replay phase: no advection
    void EndReplay ();                          // log line, free the field
    long ReplayedCells () const;                // cells burned by the replay (global; collective)

    amrex::Geometry m_geom;
    amrex::BoxArray m_ba;
    amrex::DistributionMapping m_dm;

    // configuration
    std::string m_fuel_source;
    int m_uniform_fuel_id = 102;
    amrex::Real m_m_lh = 0, m_m_lw = 0;                 // live moistures (fractions)
    amrex::Real m_init_dead[FuelMoisture::kNumDead] = {0, 0, 0};
    amrex::Real m_terrain_scale = 1;
    amrex::Real m_default_wind_height = 0;              // atmos_wind_height (coupled) or wind_height (constant)

    // module parameters
    LevelSet::Params m_ls;
    SurfaceSpread::Params m_spread;
    EllipticalSpread::Params m_ellipse;
    WindAdjustment::Params m_wind;
    WindAdjustment::TableParams m_wind_table;   // fire.wind.z0_table (host)
    HeatRelease::Params m_heat;
    FuelMoisture::Params m_moisture;
    Barriers::Params m_barrier_params;

    // fuel tables indexed by fuel id
    amrex::Gpu::DeviceVector<SurfaceFuel::FuelBed> m_beds;
    amrex::Gpu::DeviceVector<amrex::Real> m_tau;         // HeatRelease tau = weight / 0.85 [s]; < 0 unknown
    amrex::Gpu::DeviceVector<amrex::Real> m_hlow;        // h_L of the fuel model (heat content) [J/kg]
    amrex::Gpu::DeviceVector<int> m_known;               // 1 if the id is in the catalog
    amrex::Gpu::DeviceVector<amrex::Real> m_z0;          // roughness length z0 [m]; < 0 not in the z0 table
    WindAdjustment::RoughnessTable m_z0_table;           // host copy of m_z0 and its source
    std::vector<amrex::Real> m_depth_ft_host;            // host: fuel bed depth [ft] (messages of ValidateInputs)

    // state
    amrex::MultiFab m_phi;          // ghosts >= band width
    amrex::MultiFab m_phi_old;      // phi^n of the current step (valid cells)
    amrex::iMultiFab m_region, m_band, m_newly_burned;
    amrex::MultiFab m_normal;       // 2
    amrex::MultiFab m_vel;          // 2
    amrex::MultiFab m_front;        // kNumFront
    amrex::MultiFab m_burn;         // kNumBurn
    amrex::iMultiFab m_fuel;
    amrex::MultiFab m_slope;        // dz/dx, dz/dy
    amrex::MultiFab m_wind_mf;      // kNumWind
    amrex::MultiFab m_moist;        // FuelMoisture::kNumDead
    amrex::MultiFab m_forcing;      // FuelMoisture::kNumForcing
    amrex::MultiFab m_accum;        // kNumAccum
    // Barriers: face ids, mask and engagement detection of this level; the set is created lazily (EnsureBarriers)
    mutable LevelBarriers m_barrier;

    amrex::Real m_time = 0;
    amrex::Real m_interval = 0;     // length of the last flux interval [s]
    long m_step = 0;                // index of the step; the same on every rank
    int m_level = 0;                // fire level (SetFireLevel)
    bool m_inputs_dirty = true;     // re-validate before the next step
    bool m_have_forcing = false;
    bool m_moisture_initialised = false;
    bool m_edge_warned = false;

    // Arrival-time replay
    Arrival::Params m_arrival;
    amrex::MultiFab m_t_arr;                    // prescribed arrival time [s] (Arrival::kNone: none); during the replay only
    Arrival::FileInfo m_arrival_info;
    bool m_replay_started = false;              // the first interval has been entered

    struct PendingIgnition { amrex::Real x, y, r, t0; };
    std::vector<PendingIgnition> m_pending;

    LSFIRE::Config m_config;                    // the engine keys of the facade
};

} // namespace Core

#endif
