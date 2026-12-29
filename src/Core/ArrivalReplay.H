#ifndef LSFIRE_ARRIVAL_REPLAY_H_
#define LSFIRE_ARRIVAL_REPLAY_H_

// Gradual ignition from a prescribed arrival-time field ("replay" initialisation, after the spin-up method of
// Kochanski et al. 2023, Front. For. Glob. Change 6, 1203578). This file holds the parameters and the reader of
// the arrival-time file; the replay itself (which cells ignite in a step, no advection during the replay) is in
// CoreEngine.
//
//   fire.ignition_type = arrival
//   fire.arrival.file = <NetCDF on the fire grid: t_arrival (ny, nx) float64, model time [s]>
//   fire.arrival.replay_end = <s, model time; default: the largest finite t_arrival of the file>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include <limits>
#include <string>

namespace Core {
namespace Arrival {

//! Value of a cell without a prescribed arrival time (in the file: non-finite or < kFileFill).
inline constexpr amrex::Real kNone = std::numeric_limits<amrex::Real>::max();
//! File values below this are fill (no prescribed arrival).
inline constexpr double kFileFill = -1.0e30;

//! True if t is a prescribed arrival time (not kNone).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool HasArrival (amrex::Real t) noexcept { return t < kNone; }

//! True if a cell with prescribed arrival time ta ignites in a replay step that ends at `bound`: ta < bound, or
//! ta <= bound in the step that ends the replay (so that cells at exactly replay_end, e.g. on the last perimeter,
//! are replayed).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool IgnitesBy (amrex::Real ta, amrex::Real bound, bool inclusive) noexcept
{
    return HasArrival(ta) && (inclusive ? ta <= bound : ta < bound);
}

//! t_ign of a replayed cell with arrival time ta: ta, floored at 0, because t_ign < 0 marks a cell that has not
//! burned. A prescribed arrival before t = 0 is replayed as an ignition at t = 0 (the engine counts them).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real IgnitionTime (amrex::Real ta) noexcept { return ta > amrex::Real(0) ? ta : amrex::Real(0); }

struct Params {
    bool enable = false;              //!< fire.ignition_type = arrival
    std::string file;                 //!< fire.arrival.file
    amrex::Real replay_end = 0;       //!< fire.arrival.replay_end [s] (set from the file when not given)
    bool replay_end_given = false;
    //! Reads fire.ignition_type and fire.arrival.* (aborts on unknown fire.arrival.* keys and on a missing file).
    void Read ();
};

//! What Load found in the file.
struct FileInfo {
    int nx = 0, ny = 0;               //!< grid of the file (the fire grid)
    int rx = 1, ry = 1;               //!< refinement of the level relative to the file grid
    long n_finite = 0;                //!< cells with a prescribed arrival time
    amrex::Real t_min = 0, t_max = 0; //!< smallest and largest prescribed arrival time [s]
    long n_negative = 0;              //!< cells with a prescribed arrival time < 0 (replayed with t_ign = 0)
};

//! Read t_arrival from `file` (on the I/O rank) and map it onto (ba, dm) of a level with Geometry geom,
//! piecewise constant (a cell takes the value of the file cell that contains it). Cells without a prescribed
//! arrival get kNone. The level's domain must refine the file grid by integer ratios in x and y (the engine
//! requires ratio 1); if the file has global attributes dx and dy, they must be the spacing of the file grid.
//! t_arr is filled when not null (no ghost cells). Collective.
FileInfo Load (const std::string& file, const amrex::Geometry& geom, const amrex::BoxArray& ba,
               const amrex::DistributionMapping& dm, amrex::MultiFab* t_arr);

} // namespace Arrival
} // namespace Core

#endif
