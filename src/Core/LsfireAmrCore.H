#ifndef LSFIRE_AMR_CORE_H
#define LSFIRE_AMR_CORE_H

#include "FireHierarchy.H"

#include <AMReX_REAL.H>

#include <vector>

namespace Core {
namespace Rebalance {

//! Load-balance efficiency of a box-to-rank map: mean rank cost / max rank cost (1 when there is no cost).
inline amrex::Real Efficiency (const std::vector<amrex::Real>& cost, const std::vector<int>& map, int nprocs)
{
    std::vector<amrex::Real> w(static_cast<std::size_t>(nprocs > 0 ? nprocs : 1), amrex::Real(0));
    for (std::size_t b = 0; b < cost.size() && b < map.size(); ++b) {
        const int r = map[b];
        if (r >= 0 && r < static_cast<int>(w.size())) { w[r] += cost[b]; }
    }
    amrex::Real sum = 0, mx = 0;
    for (amrex::Real x : w) { sum += x; mx = x > mx ? x : mx; }
    if (!(mx > 0)) { return amrex::Real(1); }
    return sum / (static_cast<amrex::Real>(w.size()) * mx);
}

struct Decision {
    amrex::Real eff_old = 1, eff_new = 1;   //!< efficiency of the old and of the proposed map
    int moved = 0;                          //!< boxes whose rank differs between the maps
    bool apply = false;                     //!< eff_new - eff_old > min_gain
};

//! Rebalance decision, a pure function of the per-box costs and the two maps (rank of each box):
//! apply the new map only if the efficiency improves by more than min_gain (an absolute difference of the
//! efficiencies, which lie in (0, 1]).
inline Decision Decide (const std::vector<amrex::Real>& cost, const std::vector<int>& old_map,
                        const std::vector<int>& new_map, int nprocs, amrex::Real min_gain)
{
    Decision d;
    d.eff_old = Efficiency(cost, old_map, nprocs);
    d.eff_new = Efficiency(cost, new_map, nprocs);
    for (std::size_t b = 0; b < old_map.size() && b < new_map.size(); ++b) {
        if (old_map[b] != new_map[b]) { ++d.moved; }
    }
    d.apply = d.moved > 0 && (d.eff_new - d.eff_old) > min_gain;
    return d;
}

} // namespace Rebalance
} // namespace Core

// The hierarchy of the standalone drivers (lsfire_amr; LsfireAmrCoreMetgrid derives from it). New couplers
// derive from FireHierarchy directly (the ERF adapter does: no load balance there, the fire mapping follows ERF).
//
// Cost-based load balance: amr.rebalance_interval [s of model time; 0 = off; default 1800],
// amr.rebalance_band_weight (20), amr.rebalance_min_gain (0.10). At the start of a level's flux interval,
// once per interval of model time (due at the multiples of rebalance_interval), the cost of each box
// (valid cells + band_weight x band cells of the level's engine) gives a knapsack map; it replaces the
// current one if the efficiency improves by more than min_gain. Only data move: results do not change.
class LsfireAmrCore : public FireHierarchy {
public:
    using FireHierarchy::FireHierarchy;
    LsfireAmrCore();

protected:
    void AdvanceLevel(int lev, amrex::Real time, amrex::Real dt) override;

    /** Rebalance level lev if due at `time` (the start of its flux interval). Collective. Drivers that set up
     *  their per-level inputs before calling AdvanceLevel call it first, so that the inputs follow the new map. */
    void MaybeRebalance(int lev, amrex::Real time);

    /** Called after level lev moved to a new DistributionMapping: a driver redefines its per-level inputs. */
    virtual void LevelRedistributed(int /*lev*/) {}

private:
    void ReadRebalanceParameters();
    amrex::Real m_rebalance_interval = 1800.0;   // default 1800 s
    amrex::Real m_rebalance_band_weight = 20.0;
    amrex::Real m_rebalance_min_gain = 0.10;
    std::vector<amrex::Real> m_next_rebalance;   // per level: model time of the next due rebalance
};

#endif // LSFIRE_AMR_CORE_H
