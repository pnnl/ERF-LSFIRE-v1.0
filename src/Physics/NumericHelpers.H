#ifndef LSFIRE_NUMERIC_HELPERS_H_
#define LSFIRE_NUMERIC_HELPERS_H_

// Named helpers for clipping, caps, floors and guarded divisions.
// Shared by the fuel and spread modules: every threshold, cap, floor or
// division guard in those modules goes through one of these functions, so that
// all of them can be found by name.
//
// All helpers are pure, allocation free and usable on the GPU.

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <limits>

namespace NumericHelpers {

//! Clip x to the closed interval [0, 1].
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real Clip01 (amrex::Real x) noexcept
{
    return (x < amrex::Real(0)) ? amrex::Real(0) : ((x > amrex::Real(1)) ? amrex::Real(1) : x);
}

//! Cap x at an upper bound: min(x, cap).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real CapAt (amrex::Real x, amrex::Real cap) noexcept
{
    return (x > cap) ? cap : x;
}

//! Floor x at a lower bound: max(x, floor).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real FloorAt (amrex::Real x, amrex::Real floor) noexcept
{
    return (x < floor) ? floor : x;
}

//! True if x is strictly positive. Used to decide whether a load, a category
//! or a sum takes part in a calculation.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool IsPositive (amrex::Real x) noexcept
{
    return x > amrex::Real(0);
}

//! Guarded ratio: num / den if den > 0, otherwise 0.
//! Used where the denominator is a sum over classes that may all be absent
//! (e.g. f_ij = A_ij / A_i for an empty category); the ratio then has no
//! meaning and every term it multiplies is zero as well.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real RatioOrZero (amrex::Real num, amrex::Real den) noexcept
{
    return IsPositive(den) ? num / den : amrex::Real(0);
}

//! Guarded ratio with a "very large" fallback: num / den if den > 0, otherwise
//! the largest finite Real. Used for a time step bound C / max(rate) when no
//! cell constrains it: the caller then takes the minimum with
//! its own limits, so the fallback never wins against a real bound.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real RatioOrLarge (amrex::Real num, amrex::Real den) noexcept
{
    return IsPositive(den) ? num / den : std::numeric_limits<amrex::Real>::max();
}

//! True if p and q are both strictly positive or both strictly negative
//! (p q > 0, evaluated without forming the product so that it cannot underflow).
//! Used by the slope limiters.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool StrictlySameSign (amrex::Real p, amrex::Real q) noexcept
{
    return (p > amrex::Real(0) && q > amrex::Real(0)) || (p < amrex::Real(0) && q < amrex::Real(0));
}

} // namespace NumericHelpers

#endif
