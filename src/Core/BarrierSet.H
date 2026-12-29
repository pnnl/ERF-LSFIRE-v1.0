#ifndef LSFIRE_BARRIER_SET_H_
#define LSFIRE_BARRIER_SET_H_

// Fire barriers: the global barrier state and its use on one fire level.
//
// BarrierSet (one per run, shared by the engines of all fire levels): the segment table and the segment ids of
// the cell faces of fire level 0 read from fire.barrier.file, and the engagement outcome of every segment. The
// table is held on every rank; it changes only through Engage, which every rank calls with the same
// globally reduced list, so it stays identical on all ranks.
//
// LevelBarriers (one per CoreEngine): the face segment ids of the level (a fine face inherits the id of the
// level-0 face it lies on), the blocked-face mask passed to the level-set kernels, and the
// engagement detection after each step.
//
// File: barrier_x (ny, nx+1) and barrier_y (ny+1, nx), int32 segment id of each face (0 = none):
// barrier_x(j, i) is the face between cells (i-1, j) and (i, j), barrier_y(j, i) the face between (i, j-1)
// and (i, j); segment table (dimension nseg): seg_type, seg_width [m], seg_t_on [s], seg_p_hold (< 0: the
// type default), seg_length [m]. Segment id n is entry n-1 of the table.

#include "Physics/Barriers.H"

#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace Core {

struct BarrierSegment {
    int type = Barriers::kNumTypes;
    amrex::Real width = 0, t_on = -1, p_hold = -1, length = 0;
};

class BarrierSet {
public:
    //! Read p.file for the fire level-0 geometry geom0 (collective; read on the I/O rank and broadcast).
    //! Aborts when the file's grid differs from geom0's (sizes printed) or its contents are invalid.
    BarrierSet (const Barriers::Params& p, const amrex::Geometry& geom0);

    const Barriers::Params& Params () const { return m_p; }
    int NumSegments () const { return static_cast<int>(m_seg.size()) - 1; }
    const BarrierSegment& Segment (int id) const { return m_seg[id]; }
    Barriers::Outcome Outcome (int id) const { return static_cast<Barriers::Outcome>(m_outcome[id]); }

    //! Face segment ids of a fire level of geometry geom (level 0 refined by integer ratios in x and y) on
    //! ids' layout, for every valid and ghost cell: component 0 the id of the cell's lower x-face, 1 of its
    //! lower y-face. A fine face that lies on a level-0 face takes its id; other fine faces have none. Collective.
    void FaceIds (const amrex::Geometry& geom, amrex::iMultiFab& ids) const;

    //! Flags of a step starting at time t, index = segment id (0: none): Barriers::kFlagBlocking,
    //! Barriers::kFlagCandidate.
    void Flags (amrex::Real t, std::vector<int>& flags) const;
    //! Plot codes of the segments at time t (Barriers::kPlot*), index = segment id.
    void PlotCodes (amrex::Real t, std::vector<int>& codes) const;

    //! Segments engaged on any rank in a step ending at t_eng: ids, the same on every rank, sorted, unique.
    //! Draws the outcome of each segment not engaged before. Returns the number of newly engaged segments.
    int Engage (const std::vector<int>& engaged, amrex::Real t_eng);

    struct Counts { long inactive = 0, unengaged = 0, held = 0, breached = 0; };
    Counts Count (amrex::Real t) const;
    //! One log line: segment counts at time t.
    std::string Summary (amrex::Real t) const;
    //! barrier_segments.csv: id, type, width, length, t_on, state, t_engaged, P at time t.
    //! Written by the I/O rank only (every rank holds the table; not collective).
    void WriteReport (const std::string& path, amrex::Real t) const;

private:
    Barriers::Params m_p;
    amrex::Geometry m_geom0;
    std::vector<BarrierSegment> m_seg;    // index = id; entry 0 unused
    std::vector<int> m_outcome;           // Barriers::Outcome
    std::vector<amrex::Real> m_t_eng, m_P;
    amrex::iMultiFab m_ids0;              // level-0 face ids (2 components) on the set's own level-0 layout

    //! Map a level-0 2-component face field (m_ids0 layout) to a fire level (see FaceIds).
    void MapToLevel (const amrex::iMultiFab& src0, const amrex::Geometry& geom, amrex::iMultiFab& dst) const;
};

class LevelBarriers {
public:
    //! Use the global set (shared by all levels); null disables barriers on this level.
    void Attach (std::shared_ptr<BarrierSet> set) { m_set = std::move(set); Invalidate(); }
    bool Enabled () const { return static_cast<bool>(m_set); }
    const std::shared_ptr<BarrierSet>& Set () const { return m_set; }
    //! The level's grids changed: rebuild the face ids before the next use.
    void Invalidate () { m_ids_ok = false; m_flags_host.clear(); }

    //! Before a step starting at time t: face ids if needed, the step's flags and the blocked-face mask (a face
    //! blocks when its segment's flag blocks).
    //! Collective. A no-op when disabled.
    void Prepare (const amrex::Geometry& geom, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm,
                  amrex::Real t);
    //! Blocked-face mask for the level-set kernels (LevelSet::BlockStencilX); null when disabled.
    const amrex::iMultiFab* Mask () const { return m_set ? &m_mask : nullptr; }

    //! After the step that ended at t1: faces of candidate segments with a burned region cell on one
    //! side and an unburned region cell on the other (both valid cells of this level). phi: ghost cells filled.
    //! Collective; updates the global set.
    void DetectEngagements (const amrex::MultiFab& phi, const amrex::iMultiFab& region, const amrex::Geometry& geom,
                            amrex::Real t1);

    //! Plot field fire_barrier at time t on the level's layout (valid cells). Collective.
    void FillPlot (const amrex::Geometry& geom, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm,
                   amrex::Real t, amrex::MultiFab& dst);

private:
    void EnsureIds (const amrex::Geometry& geom, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm);

    std::shared_ptr<BarrierSet> m_set;
    amrex::iMultiFab m_ids;                       // 2 components, kStencilReach ghost cells
    amrex::iMultiFab m_mask;                      // 1 component, kStencilReach ghost cells
    bool m_ids_ok = false;
    std::vector<int> m_flags_host;                // flags of the current mask (empty: mask not built)
    amrex::Gpu::DeviceVector<int> m_flags;
    amrex::Gpu::DeviceVector<int> m_eng;          // per segment: 1 if it engaged in this step, else 0
};

} // namespace Core

#endif
