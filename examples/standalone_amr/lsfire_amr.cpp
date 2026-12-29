/**
 * @file lsfire_amr.cpp
 * @brief Standalone LSFIRE driver: one fire grid (amr.max_level = 0) driven by a constant wind
 * (fire.wind_source = constant) or by WRF met_em files (fire.wind_source = metgrid, NetCDF build).
 *
 * Usage:
 *   srun -n <ranks> ./lsfire_amr <inputs> [key=value ...]
 *
 * Grid: amr.n_cell = nx ny 1, amr.max_grid_size, amr.blocking_factor, geometry.prob_lo / prob_hi.
 *
 * Load balance:
 *   amr.rebalance_interval = 1800       # [s of model time], 0 = off; default 1800
 *   amr.rebalance_band_weight = 20      # box cost = valid cells + weight x band cells
 *   amr.rebalance_min_gain = 0.10       # apply the knapsack map if the efficiency gains more than this
 */

#include <AMReX.H>
#include <AMReX_Print.H>
#include <AMReX_ParmParse.H>
#include "Core/LsfireAmrCore.H"
#ifdef LSFIRE_HAS_METGRID
#include "LsfireAmrCoreMetgrid.H"
#endif

using namespace amrex;

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        Print() << "========================================\n";
        Print() << "LSFIRE AMR Fire Simulation\n";
        Print() << "========================================\n\n";

        // BL_PROFILE("main");

        std::string wind_source = "constant";
        ParmParse pp("fire");
        pp.query("wind_source", wind_source);
        if (wind_source == "constant") {
            LsfireAmrCore amr_fire;   // the hierarchy with the standalone load balance (amr.rebalance_*)
            amr_fire.InitData();
            amr_fire.Evolve();
        } else if (wind_source == "metgrid") {
#ifdef LSFIRE_HAS_METGRID
            LsfireAmrCoreMetgrid amr_fire;
            amr_fire.InitData();
            amr_fire.Evolve();
#else
            Abort("fire.wind_source=metgrid requires a CPU build with NetCDF");
#endif
        } else {
            Abort("fire.wind_source must be constant or metgrid");
        }
    }
    amrex::Finalize();
    return 0;
}
