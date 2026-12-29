#ifndef LSFIRE_BARRIERS_H_
#define LSFIRE_BARRIERS_H_

// Fire barriers (firelines, roads, fuel breaks) on cell faces with a
// hold probability per segment.
//
// A barrier segment blocks the level-set stencil across the cell faces its polyline crosses.
// Segment states: inactive (t < t_on), active-unengaged, held, breached. Inactive and breached
// segments do not block. At engagement (the first step in which an active segment has a face with a burned
// cell on one side and an unburned cell on the other) the outcome is drawn once:
//     u = Uniform(key{seed, segment id, stream barrier}),  held if u < P, else breached (permanent),
// with a counter-based random number generator, so the outcome does not depend on the rank count, the box layout
// or the fire level. P = the segment's own hold probability if given, else fire.barrier.hold_probability of its
// line type. A breached segment opens all its faces.
//
// Barriers as non-burnable features of operational models: FARSITE (Finney 1998), Prometheus, Phoenix
// RapidFire (Tolhurst et al. 2008).
//
// The functions below are pure. IsActive, Draw and Decide are usable on the GPU; the functions taking Params
// (which holds strings) are host functions, called at engagement on the host.

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cstdint>
#include <string>

namespace Barriers {

//! Line type codes: 1 dozer, 2 hand, 3 road, 4 mixed construction, 5 burnout, 6 fuel break, 7 plow,
//! 8 other / user.
inline constexpr int kNumTypes = 8;

//! Engagement outcome of a segment, stored in the global segment table. Activation is not stored: a segment
//! is active at time t when t_on < 0 or t >= t_on.
enum Outcome : int { kUnengaged = 0, kHeld = 1, kBreached = 2 };

//! Per-segment flags of one step (device table, index = segment id, 0 = no segment).
inline constexpr int kFlagBlocking = 1;    //!< the segment blocks the stencil in this step
inline constexpr int kFlagCandidate = 2;   //!< active and unengaged: may engage in this step

//! Face state codes of the plot field fire_barrier: per cell, code(lower x-face) +
//! 4 code(lower y-face), each 0 none, 1 inactive, 2 blocking, 3 breached (active and not blocking).
inline constexpr int kPlotNone = 0, kPlotInactive = 1, kPlotBlocking = 2, kPlotBreached = 3;

//! Stream number of the barrier draws in the counter-based generator below.
inline constexpr std::uint32_t kStreamBarrier = 3;

// ---- counter-based random numbers ----

//! Key of a random number: (seed, level, cell, step, counter, stream).
struct Key {
    std::uint64_t seed;
    int level, i, j;
    long step;
    long counter;
    std::uint32_t stream;
};

//! SplitMix64 finaliser (Steele, Lea and Flood 2014): a bijective 64-bit mixer.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
std::uint64_t Mix64 (std::uint64_t z) noexcept
{
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

//! 64-bit hash of the key and a sub-counter.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
std::uint64_t Hash (const Key& k, std::uint64_t sub) noexcept
{
    std::uint64_t h = Mix64(k.seed);
    h = Mix64(h ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.level)));
    h = Mix64(h ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.i)));
    h = Mix64(h ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.j)));
    h = Mix64(h ^ static_cast<std::uint64_t>(k.step));
    h = Mix64(h ^ static_cast<std::uint64_t>(k.counter));
    h = Mix64(h ^ static_cast<std::uint64_t>(k.stream));
    return Mix64(h ^ sub);
}

//! Uniform in the open interval (0, 1) (53-bit mantissa, never 0 or 1).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real Uniform (const Key& k, std::uint64_t sub = 0) noexcept
{
    return (static_cast<amrex::Real>(Hash(k, sub) >> 11) + amrex::Real(0.5)) * amrex::Real(1.0 / 9007199254740992.0);
}

struct Params {
    bool enable = false;
    std::string file;                                   //!< NetCDF file on the fire level-0 grid
    std::uint64_t seed = 1;
    amrex::Real hold_probability[kNumTypes] = {1, 1, 1, 1, 1, 1, 1, 1};   //!< by type code 1..8
    bool segment_report = true;                         //!< barrier_segments.csv at the end of the run

    //! Read fire.barrier.*. Any other fire.barrier.* key aborts (whitelist).
    void Read ();
};

//! Active at time t: t_on < 0 means active from the start.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool IsActive (amrex::Real t_on, amrex::Real t) noexcept
{
    return t_on < amrex::Real(0) || t >= t_on;
}

//! Hold probability P of a segment: its own hold probability if given (>= 0), else
//! fire.barrier.hold_probability of its type.
inline amrex::Real SegmentHoldProbability (amrex::Real own_p, int type, const Params& p) noexcept
{
    const int t = (type >= 1 && type <= kNumTypes) ? type : kNumTypes;
    return own_p >= amrex::Real(0) ? own_p : p.hold_probability[t - 1];
}

//! The uniform draw of segment id: key {seed, segment id, stream barrier}.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real Draw (std::uint64_t seed, int id) noexcept
{
    const Key key{seed, 0, id, 0, 0, 0, kStreamBarrier};
    return Uniform(key);
}

//! Outcome of an engaged segment: held if u < P, else breached.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Outcome Decide (amrex::Real u, amrex::Real P) noexcept
{
    return (u < P) ? kHeld : kBreached;
}

//! True when the outcome is known before engagement to be breached (P = 0): such a segment never blocks, so
//! that P = 0 runs are bit-identical to runs without barriers.
inline bool CertainBreach (amrex::Real own_p, int type, const Params& p) noexcept
{
    return !(SegmentHoldProbability(own_p, type, p) > amrex::Real(0));
}

} // namespace Barriers

#endif
