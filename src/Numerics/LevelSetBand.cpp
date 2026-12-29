// Narrow band, normals, region-edge query.

#include "Numerics/LevelSetBand.H"

#include "Physics/NumericHelpers.H"

#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>

#include <cmath>
#include <string>

namespace LevelSet {

using amrex::Real;

void Params::Read ()
{
    amrex::ParmParse pp("fire.levelset");

    std::string lim;
    if (pp.query("limiter", lim)) {
        if      (lim == "superbee") { limiter = Limiter::Superbee; }
        else if (lim == "vanleer")  { limiter = Limiter::VanLeer; }
        else if (lim == "minmod")   { limiter = Limiter::Minmod; }
        else { amrex::Abort("fire.levelset.limiter: unknown limiter '" + lim + "' (superbee | vanleer | minmod)"); }
    }

    pp.query("cfl", cfl);
    if (!NumericHelpers::IsPositive(cfl)) { amrex::Abort("fire.levelset.cfl must be > 0"); }
    // Not an error: the TVD bound C <= 1/2 (LeVeque 2002, ch. 6; Harten's lemma) is only reported.
    if (cfl > Real(0.5)) {
        amrex::Print() << "Warning: fire.levelset.cfl = " << cfl
                       << " exceeds the TVD bound 1/2 of the limited upwind scheme\n";
    }

    pp.query("band_width", band_width);
    if (band_width < kMinBandWidth) { amrex::Abort("fire.levelset.band_width must be >= 3"); }
}

namespace detail {

amrex::IntVect PlaneGhosts (int n)
{
    return amrex::IntVect(AMREX_D_DECL(n, n, 0));
}

amrex::iMultiFab MakeRegionWithGhosts (const amrex::iMultiFab& region, const amrex::Periodicity& period, int n)
{
    amrex::iMultiFab reg(region.boxArray(), region.DistributionMap(), 1, PlaneGhosts(n));
    reg.setVal(0);
    amrex::iMultiFab::Copy(reg, region, 0, 0, 1, 0);
    reg.FillBoundary(period);
    return reg;
}

} // namespace detail

bool BoxHasBlockedFace (const amrex::iMultiFab& barrier, const amrex::MFIter& mfi)
{
    const amrex::Box gbx = amrex::grow(mfi.validbox(), detail::PlaneGhosts(kStencilReach));
    return barrier[mfi].max<amrex::RunOn::Device>(gbx, 0) != 0;
}

namespace detail {

bool BoxHasBand (const amrex::iMultiFab& band, const amrex::MFIter& mfi)
{
    return band[mfi].max<amrex::RunOn::Device>(mfi.validbox(), 0) != 0;
}

} // namespace detail

void UpdateBand (const amrex::MultiFab& phi, const amrex::iMultiFab& region, amrex::iMultiFab& band,
                 const amrex::Geometry& geom, const Params& p)
{
    AMREX_ALWAYS_ASSERT(phi.nGrow() >= 1);              // front test reads the 8 neighbours
    AMREX_ALWAYS_ASSERT(p.band_width >= kMinBandWidth);
    const int W = p.band_width;

    const amrex::iMultiFab reg = detail::MakeRegionWithGhosts(region, geom.periodicity(), 1);

    // Front indicator on valid cells, then exchanged with W ghost cells so that the dilation below
    // sees the fronts of neighbouring boxes (band independent of the decomposition).
    amrex::iMultiFab front(phi.boxArray(), phi.DistributionMap(), 1, detail::PlaneGhosts(W));
    front.setVal(0);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(front, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.tilebox();
        auto const& ph = phi.const_array(mfi);
        auto const& rg = reg.const_array(mfi);
        auto const& fr = front.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            fr(i, j, k) = IsFrontCell(ph, rg, i, j, k) ? 1 : 0;
        });
    }
    front.FillBoundary(geom.periodicity());

    // Chebyshev dilation by W, separable: first along x (on rows grown by W in y), then along y.
    amrex::iMultiFab dil(phi.boxArray(), phi.DistributionMap(), 1, amrex::IntVect(AMREX_D_DECL(0, W, 0)));
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(dil, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.growntilebox(amrex::IntVect(AMREX_D_DECL(0, W, 0)));
        auto const& fr = front.const_array(mfi);
        auto const& dl = dil.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            int m = 0;
            for (int di = -W; di <= W; ++di) { m |= fr(i + di, j, k); }
            dl(i, j, k) = m;
        });
    }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(band, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.tilebox();
        auto const& dl = dil.const_array(mfi);
        auto const& rg = reg.const_array(mfi);
        auto const& bd = band.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            int m = 0;
            for (int dj = -W; dj <= W; ++dj) { m |= dl(i, j + dj, k); }
            bd(i, j, k) = (InRegion(rg(i, j, k)) && m != 0) ? 1 : 0;
        });
    }
}

void ComputeNormals (const amrex::MultiFab& phi, const amrex::iMultiFab& band, amrex::MultiFab& normal,
                     const amrex::Geometry& geom, const amrex::iMultiFab* barrier)
{
    AMREX_ALWAYS_ASSERT(phi.nGrow() >= 1);              // central differences
    AMREX_ALWAYS_ASSERT(normal.nComp() >= 2);
    const bool has_bar = barrier != nullptr;
    if (has_bar) { AMREX_ALWAYS_ASSERT(barrier->nGrow() >= 1 && barrier->boxArray() == phi.boxArray()); }

    // Cells beyond a non-periodic domain edge act as phi = 1 (their ghost values are not filled by a
    // FillBoundary); across periodic edges the caller-filled ghosts are used.
    amrex::Box dom = geom.Domain();
    for (int d = 0; d < 2; ++d) {
        if (geom.isPeriodic(d)) { dom.grow(d, phi.nGrow()); }
    }
    const Real half_dxinv = Real(0.5) * geom.InvCellSize(0);
    const Real half_dyinv = Real(0.5) * geom.InvCellSize(1);

    normal.setVal(Real(0), 0, 2, normal.nGrowVect());

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(normal, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        if (!detail::BoxHasBand(band, mfi)) { continue; }
        const amrex::Box bx = mfi.tilebox();
        auto const& ph = phi.const_array(mfi);
        auto const& bd = band.const_array(mfi);
        auto const& nm = normal.array(mfi);
        const amrex::Array4<int const> bar = has_bar ? barrier->const_array(mfi) : amrex::Array4<int const>{};
        if (!has_bar || !BoxHasBlockedFace(*barrier, mfi)) {
            // No barriers: the plain expressions (bit-identical results)
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (!InBand(bd(i, j, k))) { return; }
                auto P = [&] (int ii, int jj) -> Real {
                    return dom.contains(amrex::IntVect(AMREX_D_DECL(ii, jj, k))) ? ph(ii, jj, k) : kUnburnedPhi;
                };
                const Real gx = (P(i + 1, j) - P(i - 1, j)) * half_dxinv;
                const Real gy = (P(i, j + 1) - P(i, j - 1)) * half_dyinv;
                const Real mag = std::sqrt(gx * gx + gy * gy);
                nm(i, j, k, 0) = NumericHelpers::RatioOrZero(gx, mag);
                nm(i, j, k, 1) = NumericHelpers::RatioOrZero(gy, mag);
            });
            continue;
        }
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (!InBand(bd(i, j, k))) { return; }
            auto P = [&] (int ii, int jj) -> Real {
                return dom.contains(amrex::IntVect(AMREX_D_DECL(ii, jj, k))) ? ph(ii, jj, k) : kUnburnedPhi;
            };
            Real xm = P(i - 1, j), xp = P(i + 1, j), ym = P(i, j - 1), yp = P(i, j + 1);
            if (!IsUnburned(ph(i, j, k)) || !StencilHasBlockedFace(bar, i, j, k)) {
                // no blocking face on the stencil: the plain expressions
                const Real gx0 = (P(i + 1, j) - P(i - 1, j)) * half_dxinv;
                const Real gy0 = (P(i, j + 1) - P(i, j - 1)) * half_dyinv;
                const Real mag0 = std::sqrt(gx0 * gx0 + gy0 * gy0);
                nm(i, j, k, 0) = NumericHelpers::RatioOrZero(gx0, mag0);
                nm(i, j, k, 1) = NumericHelpers::RatioOrZero(gy0, mag0);
                return;
            }
            {   // values across a blocking face act as unburned
                if (BlockedFaceX(bar, i, j, k))     { xm = kUnburnedPhi; }
                if (BlockedFaceX(bar, i + 1, j, k)) { xp = kUnburnedPhi; }
                if (BlockedFaceY(bar, i, j, k))     { ym = kUnburnedPhi; }
                if (BlockedFaceY(bar, i, j + 1, k)) { yp = kUnburnedPhi; }
            }
            const Real gx = (xp - xm) * half_dxinv;
            const Real gy = (yp - ym) * half_dyinv;
            const Real mag = std::sqrt(gx * gx + gy * gy);
            nm(i, j, k, 0) = NumericHelpers::RatioOrZero(gx, mag);
            nm(i, j, k, 1) = NumericHelpers::RatioOrZero(gy, mag);
        });
    }
}

bool FrontNearRegionEdge (const amrex::MultiFab& phi, const amrex::iMultiFab& region, const amrex::iMultiFab& band,
                          const amrex::Geometry& geom)
{
    AMREX_ALWAYS_ASSERT(phi.nGrow() >= 1);
    // Region ghosts exchanged with the periodicity: a periodic boundary is not a region edge.
    const amrex::iMultiFab reg = detail::MakeRegionWithGhosts(region, geom.periodicity(), 1);

    amrex::ReduceOps<amrex::ReduceOpMax> op;
    amrex::ReduceData<int> data(op);
    for (amrex::MFIter mfi(band); mfi.isValid(); ++mfi) {
        if (!detail::BoxHasBand(band, mfi)) { continue; }
        auto const& ph = phi.const_array(mfi);
        auto const& rg = reg.const_array(mfi);
        op.eval(mfi.validbox(), data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> amrex::GpuTuple<int>
        {
            if (!IsFrontCell(ph, rg, i, j, k)) { return {0}; }
            for (int dj = -1; dj <= 1; ++dj) {
                for (int di = -1; di <= 1; ++di) {
                    if (!InRegion(rg(i + di, j + dj, k))) { return {1}; }
                }
            }
            return {0};
        });
    }
    // When no box of this rank has a band cell, op.eval is never called and the reduction returns the
    // identity of ReduceOpMax (std::numeric_limits<int>::lowest(), not 0): count only a positive result.
    int found = amrex::get<0>(data.value(op)) > 0 ? 1 : 0;
    amrex::ParallelDescriptor::ReduceIntMax(found);
    return found != 0;
}

} // namespace LevelSet
