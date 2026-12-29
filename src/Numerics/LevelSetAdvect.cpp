// Level-set advection and time step.

#include "Numerics/LevelSetAdvect.H"

#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

#include <cmath>
#include <vector>

namespace LevelSet {

using amrex::Real;

Real StableTimeStep (const amrex::MultiFab& /*phi: not needed, all band cells count*/, const amrex::MultiFab& vel, const amrex::iMultiFab& band,
                     const amrex::Geometry& geom, const Params& p)
{
    AMREX_ALWAYS_ASSERT(vel.nComp() >= 2);
    const Real dxinv = geom.InvCellSize(0);
    const Real dyinv = geom.InvCellSize(1);

    amrex::ReduceOps<amrex::ReduceOpMax> op;
    amrex::ReduceData<Real> data(op);
    for (amrex::MFIter mfi(band); mfi.isValid(); ++mfi) {
        if (!detail::BoxHasBand(band, mfi)) { continue; }
        auto const& u  = vel.const_array(mfi);
        auto const& bd = band.const_array(mfi);
        op.eval(mfi.validbox(), data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> amrex::GpuTuple<Real>
        {
            // All band cells, burned included: burned band cells are advected too.
            if (!InBand(bd(i, j, k))) { return {Real(0)}; }
            return {std::abs(u(i, j, k, 0)) * dxinv + std::abs(u(i, j, k, 1)) * dyinv};
        });
    }
    Real rate = amrex::get<0>(data.value(op));
    amrex::ParallelDescriptor::ReduceRealMax(rate);
    return NumericHelpers::RatioOrLarge(p.cfl, rate);
}

namespace {

//! L(phi) = u . grad(phi) on band cells of active boxes; L is not touched elsewhere.
void ComputeRHS (const amrex::MultiFab& phi, const amrex::MultiFab& vel, const amrex::iMultiFab& band,
                 const amrex::iMultiFab& reg, const std::vector<char>& active, Limiter lim,
                 Real dxinv, Real dyinv, amrex::MultiFab& L, const amrex::iMultiFab* barrier)
{
    const bool has_bar = barrier != nullptr;
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(L, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        if (!active[mfi.LocalIndex()]) { continue; }
        const amrex::Box bx = mfi.tilebox();
        auto const& ph = phi.const_array(mfi);
        auto const& u  = vel.const_array(mfi);
        auto const& bd = band.const_array(mfi);
        auto const& rg = reg.const_array(mfi);
        auto const& rhs = L.array(mfi);
        const amrex::Array4<int const> bar = has_bar ? barrier->const_array(mfi) : amrex::Array4<int const>{};
        if (!has_bar || !BoxHasBlockedFace(*barrier, mfi)) {
            // No barriers (or no blocking face near this box): the plain expressions (bit-identical results)
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (!InBand(bd(i, j, k))) { return; }
                const Real ux = u(i, j, k, 0);
                const Real uy = u(i, j, k, 1);
                const Real phx = UpwindDerivative(lim,
                    EffectivePhi(ph, rg, i - 2, j, k), EffectivePhi(ph, rg, i - 1, j, k), EffectivePhi(ph, rg, i, j, k),
                    EffectivePhi(ph, rg, i + 1, j, k), EffectivePhi(ph, rg, i + 2, j, k), ux, dxinv);
                const Real phy = UpwindDerivative(lim,
                    EffectivePhi(ph, rg, i, j - 2, k), EffectivePhi(ph, rg, i, j - 1, k), EffectivePhi(ph, rg, i, j, k),
                    EffectivePhi(ph, rg, i, j + 1, k), EffectivePhi(ph, rg, i, j + 2, k), uy, dyinv);
                rhs(i, j, k) = ux * phx + uy * phy;
            });
            continue;
        }
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (!InBand(bd(i, j, k))) { return; }
            const Real ux = u(i, j, k, 0);
            const Real uy = u(i, j, k, 1);
            const Real p0 = EffectivePhi(ph, rg, i, j, k);
            if (!IsUnburned(p0) || !StencilHasBlockedFace(bar, i, j, k)) {
                // no blocking face on the stencil (or a burned cell): the plain expressions
                const Real phx0 = UpwindDerivative(lim,
                    EffectivePhi(ph, rg, i - 2, j, k), EffectivePhi(ph, rg, i - 1, j, k), EffectivePhi(ph, rg, i, j, k),
                    EffectivePhi(ph, rg, i + 1, j, k), EffectivePhi(ph, rg, i + 2, j, k), ux, dxinv);
                const Real phy0 = UpwindDerivative(lim,
                    EffectivePhi(ph, rg, i, j - 2, k), EffectivePhi(ph, rg, i, j - 1, k), EffectivePhi(ph, rg, i, j, k),
                    EffectivePhi(ph, rg, i, j + 1, k), EffectivePhi(ph, rg, i, j + 2, k), uy, dyinv);
                rhs(i, j, k) = ux * phx0 + uy * phy0;
                return;
            }
            Real xm2 = EffectivePhi(ph, rg, i - 2, j, k), xm1 = EffectivePhi(ph, rg, i - 1, j, k);
            Real xp1 = EffectivePhi(ph, rg, i + 1, j, k), xp2 = EffectivePhi(ph, rg, i + 2, j, k);
            Real ym2 = EffectivePhi(ph, rg, i, j - 2, k), ym1 = EffectivePhi(ph, rg, i, j - 1, k);
            Real yp1 = EffectivePhi(ph, rg, i, j + 1, k), yp2 = EffectivePhi(ph, rg, i, j + 2, k);
            // For an unburned cell, stencil values beyond a blocking face act as unburned. Burned cells
            // keep their stencils (the burned side is unaffected, and a segment activated after the front has
            // passed changes nothing).
            BlockStencilX(bar, i, j, k, xm2, xm1, xp1, xp2);
            BlockStencilY(bar, i, j, k, ym2, ym1, yp1, yp2);
            const Real phx = UpwindDerivative(lim, xm2, xm1, p0, xp1, xp2, ux, dxinv);
            const Real phy = UpwindDerivative(lim, ym2, ym1, p0, yp1, yp2, uy, dyinv);
            rhs(i, j, k) = ux * phx + uy * phy;
        });
    }
}

//! On band cells of active boxes: phi = min(a * phi_n + b * (phi - dt L), phi_n).
//! Stage 1 of SSP-RK2 uses (a, b) = (0, 1) with phi = phi_n; stage 2 uses (1/2, 1/2).
//! The cap at phi_n is the irreversibility constraint (phi may only decrease: with
//! u = R n, R >= 0, the exact equation is phi_t = -R |grad phi| <= 0); a model design choice.
void CombineStage (amrex::MultiFab& phi, const amrex::MultiFab& phi_n, const amrex::MultiFab& L,
                   const amrex::iMultiFab& band, const std::vector<char>& active, Real a, Real b, Real dt)
{
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(phi, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        if (!active[mfi.LocalIndex()]) { continue; }
        const amrex::Box bx = mfi.tilebox();
        auto const& ph  = phi.array(mfi);
        auto const& ph0 = phi_n.const_array(mfi);
        auto const& rhs = L.const_array(mfi);
        auto const& bd  = band.const_array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (!InBand(bd(i, j, k))) { return; }
            ph(i, j, k) = NumericHelpers::CapAt(a * ph0(i, j, k) + b * (ph(i, j, k) - dt * rhs(i, j, k)), ph0(i, j, k));
        });
    }
}

} // namespace

void AdvanceRK2 (amrex::MultiFab& phi, const amrex::MultiFab& vel, const amrex::iMultiFab& band,
                 const amrex::iMultiFab& region, Real dt, const amrex::Geometry& geom, const Params& p,
                 const FillGhosts& fill, amrex::iMultiFab& newly_burned, const amrex::iMultiFab* barrier)
{
    AMREX_ALWAYS_ASSERT(phi.nGrow() >= kStencilReach);
    AMREX_ALWAYS_ASSERT(vel.nComp() >= 2);
    AMREX_ALWAYS_ASSERT(std::isfinite(dt) && dt >= Real(0));
    AMREX_ALWAYS_ASSERT(static_cast<bool>(fill));
    if (barrier != nullptr) {
        AMREX_ALWAYS_ASSERT(barrier->nGrow() >= kStencilReach && barrier->boxArray() == phi.boxArray());
    }

    const Real dxinv = geom.InvCellSize(0);
    const Real dyinv = geom.InvCellSize(1);
    const Real half  = Real(0.5);

    // Region with ghosts reaching the stencil: outside the region phi acts as 1.
    const amrex::iMultiFab reg = detail::MakeRegionWithGhosts(region, geom.periodicity(), kStencilReach);

    // The band does not change during the step: decide once which boxes take part.
    std::vector<char> active(phi.local_size(), 0);
    for (amrex::MFIter mfi(phi); mfi.isValid(); ++mfi) {
        active[mfi.LocalIndex()] = detail::BoxHasBand(band, mfi) ? 1 : 0;
    }

    amrex::MultiFab phi_n(phi.boxArray(), phi.DistributionMap(), 1, 0);
    amrex::MultiFab::Copy(phi_n, phi, 0, 0, 1, 0);
    amrex::MultiFab L(phi.boxArray(), phi.DistributionMap(), 1, 0);

    // Stage 1: phi* = min(phi^n - dt L(phi^n), phi^n).
    fill(phi);
    ComputeRHS(phi, vel, band, reg, active, p.limiter, dxinv, dyinv, L, barrier);
    CombineStage(phi, phi_n, L, band, active, Real(0), Real(1), dt);

    // Stage 2: phi^{n+1} = min(1/2 phi^n + 1/2 (phi* - dt L(phi*)), phi^n).
    fill(phi);
    ComputeRHS(phi, vel, band, reg, active, p.limiter, dxinv, dyinv, L, barrier);
    CombineStage(phi, phi_n, L, band, active, half, half, dt);

    // Refill the ghosts of phi^{n+1}. Without this, the ghosts would still hold phi* from stage 2, and a
    // caller that goes straight on to UpdateBand / ComputeNormals (which read phi's ghosts) would see
    // stale neighbour values at box edges: the band and the normals would depend on the decomposition.
    fill(phi);

    // Newly burned cells. Only band cells can change, so skipped boxes have none.
    newly_burned.setVal(0);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(newly_burned, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        if (!active[mfi.LocalIndex()]) { continue; }
        const amrex::Box bx = mfi.tilebox();
        auto const& ph  = phi.const_array(mfi);
        auto const& ph0 = phi_n.const_array(mfi);
        auto const& nb  = newly_burned.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            nb(i, j, k) = (IsUnburned(ph0(i, j, k)) && IsBurned(ph(i, j, k))) ? 1 : 0;
        });
    }
}

} // namespace LevelSet
