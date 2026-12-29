#ifndef LSFIRE_LEVEL_SET_BAND_H_
#define LSFIRE_LEVEL_SET_BAND_H_

// Narrow band around the fire fronts,
// front normals and the region-edge query.
//
// Narrow band: Adalsteinsson & Sethian (1995), local band / tube update: Peng et al. (1999).
// Normals n = grad(phi) / |grad(phi)| with central differences: Osher & Fedkiw (2003), ch. 1.
//
// Conventions: phi > 0 unburned, phi <= 0 burned; untouched unburned cells have
// phi = 1; cells outside the fire region (region == 0, or beyond a non-periodic domain edge) act as
// phi = 1, u = 0.
//
// 2-D in (x, y). In a 3-D AMReX build the problem has nz = 1; every k plane is treated
// independently and no ghost cells are used in z.

#include <AMReX_Array4.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>

#include <functional>

namespace LevelSet {

enum class Limiter { Superbee, VanLeer, Minmod };

//! All parameters of the level set (inputs fire.levelset.*).
struct Params {
    Limiter limiter = Limiter::Superbee;   //!< fire.levelset.limiter = superbee | vanleer | minmod
    amrex::Real cfl = 0.4;                 //!< fire.levelset.cfl, C in dt = C / max(|u_x|/dx + |u_y|/dy)
    int band_width = 5;                    //!< fire.levelset.band_width, W (Chebyshev distance, cells)
    void Read();                           //!< aborts on unknown limiter, cfl <= 0, band_width < 3
};

// ---------------------------------------------------------------------------------------------
// Level-set conventions as named predicates. All pure and GPU-safe.
// ---------------------------------------------------------------------------------------------

//! phi of an untouched unburned cell, and the value that cells outside the region act as.
inline constexpr amrex::Real kUnburnedPhi = 1;

//! Smallest band width: the advection stencil reaches 2 cells, so W >= 3.
inline constexpr int kMinBandWidth = 3;

//! Reach of the advection stencil in cells (phi_{i-2} .. phi_{i+2}).
inline constexpr int kStencilReach = 2;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool IsBurned (amrex::Real phi) noexcept { return phi <= amrex::Real(0); }

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool IsUnburned (amrex::Real phi) noexcept { return phi > amrex::Real(0); }

//! Unburned but no longer at the untouched value (0 < phi < 1): part of a front.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool IsTouchedUnburned (amrex::Real phi) noexcept { return IsUnburned(phi) && phi < kUnburnedPhi; }

//! Region mask value -> inside the fire region.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool InRegion (int region_value) noexcept { return region_value == 1; }

//! Band mask value -> band cell.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool InBand (int band_value) noexcept { return band_value != 0; }

//! phi as seen by a stencil: the stored value inside the region, kUnburnedPhi outside it.
//! reg must carry ghost cells that are 0 beyond non-periodic domain edges (see MakeRegionWithGhosts).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real EffectivePhi (amrex::Array4<amrex::Real const> const& phi, amrex::Array4<int const> const& reg,
                          int i, int j, int k) noexcept
{
    return InRegion(reg(i, j, k)) ? phi(i, j, k) : kUnburnedPhi;
}

//! Front cell: a region cell that is burned with at least one unburned cell among its
//! 8 neighbours, or unburned with phi < 1.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool IsFrontCell (amrex::Array4<amrex::Real const> const& phi, amrex::Array4<int const> const& reg,
                  int i, int j, int k) noexcept
{
    if (!InRegion(reg(i, j, k))) { return false; }
    const amrex::Real p = phi(i, j, k);
    if (IsTouchedUnburned(p)) { return true; }
    if (!IsBurned(p)) { return false; }
    for (int dj = -1; dj <= 1; ++dj) {
        for (int di = -1; di <= 1; ++di) {
            if ((di != 0 || dj != 0) && IsUnburned(EffectivePhi(phi, reg, i + di, j + dj, k))) { return true; }
        }
    }
    return false;
}

// ---------------------------------------------------------------------------------------------
// Barrier faces. A barrier mask is an iMultiFab on phi's layout, 1 component,
// at least kStencilReach ghost cells in x and y (filled for every ghost cell, also at coarse-fine
// edges): per cell, bit kBarrierLoX = its lower x-face (between i-1 and i) blocks, bit kBarrierLoY =
// its lower y-face (between j-1 and j) blocks. For an unburned cell c, a stencil value whose path from c
// along the direction crosses a blocking face is replaced by kUnburnedPhi (burned cells keep their
// stencils: the burned side is unaffected). Without a mask nothing changes.
// ---------------------------------------------------------------------------------------------

inline constexpr int kBarrierLoX = 1;
inline constexpr int kBarrierLoY = 2;

//! The x-face between cells i-1 and i (row j) blocks.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool BlockedFaceX (amrex::Array4<int const> const& bar, int i, int j, int k) noexcept
{
    return (bar(i, j, k) & kBarrierLoX) != 0;
}

//! The y-face between cells j-1 and j (column i) blocks.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool BlockedFaceY (amrex::Array4<int const> const& bar, int i, int j, int k) noexcept
{
    return (bar(i, j, k) & kBarrierLoY) != 0;
}

//! True if a face on the stencil of cell (i, j) (reach kStencilReach in x and y) blocks.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool StencilHasBlockedFace (amrex::Array4<int const> const& bar, int i, int j, int k) noexcept
{
    return (bar(i - 1, j, k) | bar(i, j, k) | bar(i + 1, j, k) | bar(i + 2, j, k)
            | bar(i, j - 1, k) | bar(i, j + 1, k) | bar(i, j + 2, k)) != 0;
}

//! True if the mask has a blocking face in the box grown by kStencilReach (else the kernels without
//! barriers are used, so that results stay bit-identical where no face blocks).
bool BoxHasBlockedFace (const amrex::iMultiFab& barrier, const amrex::MFIter& mfi);

//! Barrier rule on the x stencil of cell (i, j): pm2, pm1, pp1, pp2 are the values at i-2, i-1, i+1, i+2.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void BlockStencilX (amrex::Array4<int const> const& bar, int i, int j, int k,
                    amrex::Real& pm2, amrex::Real& pm1, amrex::Real& pp1, amrex::Real& pp2) noexcept
{
    const bool m1 = BlockedFaceX(bar, i, j, k);              // path i -> i-1 crosses face i
    const bool m2 = m1 || BlockedFaceX(bar, i - 1, j, k);    // path i -> i-2 crosses faces i, i-1
    const bool p1 = BlockedFaceX(bar, i + 1, j, k);          // path i -> i+1 crosses face i+1
    const bool p2 = p1 || BlockedFaceX(bar, i + 2, j, k);    // path i -> i+2 crosses faces i+1, i+2
    if (m2) { pm2 = kUnburnedPhi; }
    if (m1) { pm1 = kUnburnedPhi; }
    if (p1) { pp1 = kUnburnedPhi; }
    if (p2) { pp2 = kUnburnedPhi; }
}

//! Barrier rule on the y stencil of cell (i, j): values at j-2, j-1, j+1, j+2.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void BlockStencilY (amrex::Array4<int const> const& bar, int i, int j, int k,
                    amrex::Real& pm2, amrex::Real& pm1, amrex::Real& pp1, amrex::Real& pp2) noexcept
{
    const bool m1 = BlockedFaceY(bar, i, j, k);
    const bool m2 = m1 || BlockedFaceY(bar, i, j - 1, k);
    const bool p1 = BlockedFaceY(bar, i, j + 1, k);
    const bool p2 = p1 || BlockedFaceY(bar, i, j + 2, k);
    if (m2) { pm2 = kUnburnedPhi; }
    if (m1) { pm1 = kUnburnedPhi; }
    if (p1) { pp1 = kUnburnedPhi; }
    if (p2) { pp2 = kUnburnedPhi; }
}

// ---------------------------------------------------------------------------------------------
// Interface
// ---------------------------------------------------------------------------------------------

//! band = 1 on region cells within Chebyshev distance W of a front cell, else 0 (valid cells only).
//! phi: 1 component, ghost cells filled by the caller (at least 1 is read).
void UpdateBand (const amrex::MultiFab& phi, const amrex::iMultiFab& region, amrex::iMultiFab& band,
                 const amrex::Geometry& geom, const Params& p);

//! normal (2 components) = grad(phi)/|grad(phi)| with central differences on band cells; 0 elsewhere
//! and where |grad(phi)| = 0. Points toward the unburned side (outward normal).
//! barrier (optional): blocked-face mask (see BlockStencilX); null = no barriers.
void ComputeNormals (const amrex::MultiFab& phi, const amrex::iMultiFab& band, amrex::MultiFab& normal,
                     const amrex::Geometry& geom, const amrex::iMultiFab* barrier = nullptr);

//! True if any front cell has a cell outside the region (region == 0 or beyond the domain) among
//! its 8 neighbours; periodic domain boundaries are not region edges. Global (MPI) reduction.
bool FrontNearRegionEdge (const amrex::MultiFab& phi, const amrex::iMultiFab& region, const amrex::iMultiFab& band,
                          const amrex::Geometry& geom);

// ---------------------------------------------------------------------------------------------
// Shared internals (also used by LevelSetAdvect.cpp)
// ---------------------------------------------------------------------------------------------
namespace detail {

//! IntVect with n ghost cells in x and y and none in z.
amrex::IntVect PlaneGhosts (int n);

//! Copy of region with n ghost cells in x, y: ghosts filled from neighbouring boxes (and across
//! periodic boundaries per `period`); ghosts beyond a non-periodic domain edge are 0 (outside).
amrex::iMultiFab MakeRegionWithGhosts (const amrex::iMultiFab& region, const amrex::Periodicity& period, int n);

//! True if the valid box of mfi contains at least one band cell (used to skip empty boxes).
bool BoxHasBand (const amrex::iMultiFab& band, const amrex::MFIter& mfi);

} // namespace detail

} // namespace LevelSet

#endif
