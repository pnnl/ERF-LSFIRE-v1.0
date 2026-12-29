#ifndef ERF_FIRE_PROLONG_H_
#define ERF_FIRE_PROLONG_H_
// Bilinear prolongation of a 2D atmosphere field (one value per ERF column) onto a fire level whose cells
// are r x r finer. Used for the terrain height, the wind and its height: the engine takes the slope by
// differences on the fire grid, and a nearest copy would make the terrain a staircase (no slope inside an
// ERF cell, r/2 times the slope across its edges) and the wind a step at each ERF cell edge. Depends on AMReX only.

#include <AMReX_MultiFab.H>
#include <AMReX_Geometry.H>
#include <AMReX_Math.H>

namespace FireProlong {

// Coarse cell without a value yet (ghost cell beyond the domain or the ERF level's grids)
inline constexpr amrex::Real kUnset = 1.0e30;

// Ghost cells of `c` (one in x and y) still kUnset get a linear extrapolation from the box's cells in
// that direction (through the edge cell and the next one inward, which is the opposite ghost when the
// box is one cell wide; a constant when the domain is): x first, on every row whose edge value is
// known (the ghost rows copied from neighbours included), then y, which fills the remaining corners.
// Each pass reads a copy, so threads do not race.
inline void FillUnsetGhostsLinear (amrex::MultiFab& c)
{
    for (int dir = 0; dir < 2; ++dir) {
        amrex::MultiFab src(c.boxArray(), c.DistributionMap(), 1, c.nGrowVect());
        amrex::MultiFab::Copy(src, c, 0, 0, 1, c.nGrowVect());
        for (amrex::MFIter mfi(c); mfi.isValid(); ++mfi) {
            const amrex::Box vb = mfi.validbox();
            const amrex::Box bx = amrex::grow(vb, amrex::IntVect(1, 1, 0));
            const int lo = vb.smallEnd(dir), hi = vb.bigEnd(dir);
            auto const& s = src.const_array(mfi);
            auto const& d = c.array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const int n = (dir == 0) ? i : j;
                if ((n >= lo && n <= hi) || d(i, j, k) < kUnset) { return; }
                // edge cell e and the next cell e2 inward: inside the box, or the opposite ghost when the
                // box is one cell wide (the fire boxes are often r x r, i.e. one coarse cell)
                const int e  = (n < lo) ? lo : hi;
                const int e2 = (n < lo) ? lo + 1 : hi - 1;
                const amrex::Real a = (dir == 0) ? s(e, j, k) : s(i, e, k);
                if (!(a < kUnset)) { return; }                  // x pass, row beyond the data: y pass
                const amrex::Real b2 = (dir == 0) ? s(e2, j, k) : s(i, e2, k);
                const amrex::Real b = (b2 < kUnset) ? b2 : a;   // a domain one cell wide: constant
                d(i, j, k) = amrex::Real(2) * a - b;
            });
        }
    }
}

// dst (on the fire level's grids, no ghosts) = bilinear interpolation of src (2D, on any grids of the
// coarse index space) between the coarse cell centres around each fire cell centre. Fire cell i of the
// level lies in coarse cell i / r (index spaces aligned at 0). Ghost values come from src, periodic where
// fine_geom is, else a linear extrapolation (beyond the domain or the coarse grids).
inline void Bilinear (const amrex::MultiFab& src, const amrex::Geometry& fine_geom, int r, amrex::MultiFab& dst)
{
    amrex::BoxArray bac = dst.boxArray();
    bac.coarsen(amrex::IntVect(r, r, 1));
    const amrex::IntVect ng(1, 1, 0);
    amrex::MultiFab crse(bac, dst.DistributionMap(), 1, ng);
    crse.setVal(kUnset);
    amrex::IntVect period(0);
    for (int d = 0; d < 2; ++d) {
        if (fine_geom.isPeriodic(d)) { period[d] = fine_geom.Domain().length(d) / r; }
    }
    crse.ParallelCopy(src, 0, 0, 1, amrex::IntVect(0), ng, amrex::Periodicity(period));
    FillUnsetGhostsLinear(crse);

    const amrex::Real rinv = amrex::Real(1) / amrex::Real(r);
    for (amrex::MFIter mfi(dst, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const& c = crse.const_array(mfi);
        auto const& f = dst.array(mfi);
        amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const amrex::Real xc = (amrex::Real(i) + amrex::Real(0.5)) * rinv - amrex::Real(0.5);
            const amrex::Real yc = (amrex::Real(j) + amrex::Real(0.5)) * rinv - amrex::Real(0.5);
            const int ic = static_cast<int>(amrex::Math::floor(xc));
            const int jc = static_cast<int>(amrex::Math::floor(yc));
            const amrex::Real fx = xc - amrex::Real(ic), fy = yc - amrex::Real(jc);
            f(i, j, k) = (amrex::Real(1) - fy) * ((amrex::Real(1) - fx) * c(ic, jc, k) + fx * c(ic + 1, jc, k))
                       +                  fy  * ((amrex::Real(1) - fx) * c(ic, jc + 1, k) + fx * c(ic + 1, jc + 1, k));
        });
    }
    amrex::Gpu::streamSynchronize();
}

} // namespace FireProlong

#endif
