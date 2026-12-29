#ifndef LSFIRE_LEVEL_SET_ADVECT_H_
#define LSFIRE_LEVEL_SET_ADVECT_H_

// Level-set advection in the narrow band.
//
//   phi_t + u . grad(phi) = 0                                  (Osher & Sethian 1988)
//   space: dimension-by-dimension upwind with a limited second-order correction
//          (flux-limiter / high-resolution form, Sweby 1984; LeVeque 2002, ch. 6)
//   time:  SSP-RK2 (Shu & Osher 1988)
//   dt   = C / max over all band cells of (|u_x|/dx + |u_y|/dy); C <= 1/2 is TVD
//          (LeVeque 2002, ch. 6, Harten's lemma).

#include "Numerics/LevelSetBand.H"
#include "Physics/NumericHelpers.H"

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cmath>
#include <functional>

namespace LevelSet {

//! Two-slope limiter Lim(p, q), no division except van Leer's (whose denominator cannot vanish
//! when p q > 0). Lim = 0 if p q <= 0; otherwise with s = sign(p):
//!   superbee (Roe 1985):        s max(min(2|p|, |q|), min(|p|, 2|q|))
//!   van Leer (van Leer 1974):   2 p q / (p + q)
//!   minmod:                     s min(|p|, |q|)
//! Pure function. In ratio form, Lim(p, q) = p psi(q/p) with psi the Sweby (1984) limiter function.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real Limit (Limiter lim, amrex::Real p, amrex::Real q) noexcept
{
    using amrex::Real;
    if (!NumericHelpers::StrictlySameSign(p, q)) { return Real(0); }
    const Real s  = (p > Real(0)) ? Real(1) : Real(-1);
    const Real ap = std::abs(p);
    const Real aq = std::abs(q);
    switch (lim) {
    case Limiter::Superbee: {
        const Real m1 = (Real(2) * ap < aq) ? Real(2) * ap : aq;
        const Real m2 = (ap < Real(2) * aq) ? ap : Real(2) * aq;
        return s * ((m1 > m2) ? m1 : m2);
    }
    case Limiter::VanLeer:
        return Real(2) * p * q / (p + q);
    case Limiter::Minmod:
    default:
        return s * ((ap < aq) ? ap : aq);
    }
}

//! Upwind derivative d phi / dx at cell i from phi_{i-2} .. phi_{i+2}: the difference of
//! the upwind-reconstructed face values at i+1/2 and i-1/2, divided by dx.
//!   u >= 0: [ (phi_i + Lim(a, c)/2) - (phi_{i-1} + Lim(b, a)/2) ] / dx,
//!           a = phi_i - phi_{i-1}, b = phi_{i-1} - phi_{i-2}, c = phi_{i+1} - phi_i;
//!   u <  0: mirror image, [ (phi_{i+1} - Lim(d, c)/2) - (phi_i - Lim(c, a)/2) ] / dx,
//!           d = phi_{i+2} - phi_{i+1}.
//! Pure function.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real UpwindDerivative (Limiter lim, amrex::Real pm2, amrex::Real pm1, amrex::Real p0, amrex::Real pp1,
                              amrex::Real pp2, amrex::Real u, amrex::Real dxinv) noexcept
{
    using amrex::Real;
    const Real half = Real(0.5);
    const Real a = p0 - pm1;
    const Real c = pp1 - p0;
    if (u >= Real(0)) {
        const Real b = pm1 - pm2;
        return ((p0 + half * Limit(lim, a, c)) - (pm1 + half * Limit(lim, b, a))) * dxinv;
    }
    const Real d = pp2 - pp1;
    return ((pp1 - half * Limit(lim, d, c)) - (p0 - half * Limit(lim, c, a))) * dxinv;
}

//! dt = C / max over all band cells, burned included, of (|u_x|/dx + |u_y|/dy); the largest finite Real when the
//! maximum is 0. Global (MPI) reduction over the level. vel: 2 components [m/s].
amrex::Real StableTimeStep (const amrex::MultiFab& phi, const amrex::MultiFab& vel, const amrex::iMultiFab& band,
                            const amrex::Geometry& geom, const Params& p);

using FillGhosts = std::function<void(amrex::MultiFab&)>;

//! One SSP-RK2 step of phi_t + u . grad(phi) = 0 on band cells (velocity held fixed), with the
//! irreversibility constraint after each stage: phi* = min(phi*, phi^n), phi^{n+1} = min(phi^{n+1}, phi^n). `fill` refills
//! phi's ghost cells before each of the two stages and once more after the step (3 calls, on every
//! rank), so that on return phi's ghost cells hold phi^{n+1} and the next UpdateBand / ComputeNormals
//! can be called without a further fill. newly_burned (valid cells) = 1 where
//! phi^n > 0 and phi^{n+1} <= 0, else 0.
//! barrier (optional): blocked-face mask with >= kStencilReach ghost cells (see BlockStencilX);
//! values across a blocking face act as unburned in the upwind stencils. Null = no barriers.
void AdvanceRK2 (amrex::MultiFab& phi, const amrex::MultiFab& vel, const amrex::iMultiFab& band,
                 const amrex::iMultiFab& region, amrex::Real dt, const amrex::Geometry& geom, const Params& p,
                 const FillGhosts& fill, amrex::iMultiFab& newly_burned, const amrex::iMultiFab* barrier = nullptr);

} // namespace LevelSet

#endif
