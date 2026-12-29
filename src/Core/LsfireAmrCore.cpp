#include "LsfireAmrCore.H"

#include <AMReX_BLProfiler.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <cmath>
#include <iomanip>
#include <sstream>

// Multilevel logic lives in FireHierarchy.cpp; this file adds the load balance of the standalone drivers.

using namespace amrex;

LsfireAmrCore::LsfireAmrCore()
    : FireHierarchy()
{
    ReadRebalanceParameters();
}

void LsfireAmrCore::ReadRebalanceParameters()
{
    ParmParse pp("amr");
    pp.query("rebalance_interval", m_rebalance_interval);
    pp.query("rebalance_band_weight", m_rebalance_band_weight);
    pp.query("rebalance_min_gain", m_rebalance_min_gain);
    if (!(m_rebalance_interval >= 0.0)) { Abort("amr.rebalance_interval must be >= 0 [s] (0 = off)"); }
    if (!(m_rebalance_band_weight >= 0.0)) { Abort("amr.rebalance_band_weight must be >= 0"); }
    if (!(m_rebalance_min_gain >= 0.0)) { Abort("amr.rebalance_min_gain must be >= 0"); }
    if (m_rebalance_interval > 0.0) {
        Print() << "  load balance: every " << m_rebalance_interval << " s of model time, band weight "
                << m_rebalance_band_weight << ", min efficiency gain " << m_rebalance_min_gain << "\n";
    }
}

void LsfireAmrCore::AdvanceLevel(int lev, Real time, Real dt)
{
    MaybeRebalance(lev, time);
    FireHierarchy::AdvanceLevel(lev, time, dt);
}

void LsfireAmrCore::MaybeRebalance(int lev, Real time)
{
    if (!(m_rebalance_interval > 0.0) || ParallelDescriptor::NProcs() < 2 || !m_fire[lev]) { return; }
    if (static_cast<int>(m_next_rebalance.size()) <= lev) {
        m_next_rebalance.resize(lev + 1, m_rebalance_interval);
    }
    const Real eps = Real(1.e-9) * std::max(Real(1.0), std::abs(time));
    if (time < m_next_rebalance[lev] - eps) { return; }
    m_next_rebalance[lev] = (std::floor((time + eps) / m_rebalance_interval) + 1.0) * m_rebalance_interval;

    BL_PROFILE("LSF::Drv::Rebalance");
    const BoxArray& ba = boxArray(lev);
    const DistributionMapping& dm = DistributionMap(lev);
    const int nbox = static_cast<int>(ba.size());
    const int nprocs = ParallelDescriptor::NProcs();
    const int me = ParallelDescriptor::MyProc();

    // Band cells per box, counted on the owning rank, summed to every rank
    std::vector<Long> band(nbox, 0);
    {
        std::vector<int> local;
        for (int b = 0; b < nbox; ++b) { if (dm[b] == me) { local.push_back(b); } }
        for (const auto& c : m_fire[lev]->GetNarrowBandCells()) {
            for (int b : local) {
                const Box& bx = ba[b];
                if (c.first >= bx.smallEnd(0) && c.first <= bx.bigEnd(0) &&
                    c.second >= bx.smallEnd(1) && c.second <= bx.bigEnd(1)) { ++band[b]; break; }
            }
        }
        ParallelDescriptor::ReduceLongSum(band.data(), nbox);
    }
    Vector<Real> cost(nbox);
    for (int b = 0; b < nbox; ++b) {
        cost[b] = static_cast<Real>(ba[b].numPts()) + m_rebalance_band_weight * static_cast<Real>(band[b]);
    }

    // Knapsack map (collective: AMReX gathers the memory use of the ranks to place the buckets), then the I/O
    // rank's map is broadcast so that every rank has the same map
    std::vector<int> new_map(nbox);
    {
        Real eff_ks = 0;
        const DistributionMapping ks = DistributionMapping::makeKnapSack(cost, eff_ks);
        for (int b = 0; b < nbox; ++b) { new_map[b] = ks[b]; }
    }
    ParallelDescriptor::Bcast(new_map.data(), nbox, ParallelDescriptor::IOProcessorNumber());
    std::vector<int> old_map(nbox);
    for (int b = 0; b < nbox; ++b) { old_map[b] = dm[b]; }
    const std::vector<Real> cost_v(cost.begin(), cost.end());
    const Core::Rebalance::Decision d = Core::Rebalance::Decide(cost_v, old_map, new_map, nprocs, m_rebalance_min_gain);

    std::ostringstream os;
    os << std::fixed << std::setprecision(3) << "LSFIRE rebalance: fire level " << lev << " at t = "
       << std::setprecision(1) << time << " s: efficiency " << std::setprecision(3) << d.eff_old << " -> "
       << d.eff_new << ", ";
    if (d.apply) {
        Vector<int> pmap(new_map.begin(), new_map.end());
        RedistributeLevel(lev, DistributionMapping(std::move(pmap)));
        LevelRedistributed(lev);
        os << d.moved << " of " << nbox << " boxes moved\n";
    } else {
        os << "map kept (gain below amr.rebalance_min_gain = " << m_rebalance_min_gain << ")\n";
    }
    Print() << os.str();
}
