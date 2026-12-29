// Fire barriers: global barrier state and its use on one fire level; see BarrierSet.H.

#include "Core/BarrierSet.H"
#include "Core/CoreEngine.H"            // ExchangeByRank
#include "Numerics/LevelSetBand.H"

#include <AMReX.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>

#if defined(LSFIRE_USE_NETCDF) || defined(ERF_USE_NETCDF)
#include <netcdf.h>
#define LSFIRE_BARRIER_NETCDF 1
#endif

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <type_traits>

namespace Core {

using amrex::Real;

namespace {

//! floor(i / r) and i mod r (in [0, r)) for r >= 1.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int FloorDiv (int i, int r) noexcept { return (i >= 0) ? i / r : -((-i - 1) / r) - 1; }
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int FloorMod (int i, int r) noexcept { return i - r * FloorDiv(i, r); }

//! The contents of a barrier file (host).
struct BarrierFile {
    int nx = 0, ny = 0, nseg = 0;
    std::vector<int> bx, by;                       // (ny, nx+1) and (ny+1, nx), row-major
    std::vector<int> type;
    std::vector<double> width, t_on, p_hold, length;
    double dx = -1, dy = -1;                       // global attributes, if present
};

#ifdef LSFIRE_BARRIER_NETCDF
void NcCheck (int status, const std::string& what, const std::string& fname)
{
    if (status != NC_NOERR) {
        amrex::Abort("LSFIRE: fire.barrier.file = " + fname + ": " + what + ": " + nc_strerror(status));
    }
}

std::size_t DimLen (int nc, const char* name, const std::string& fname)
{
    int id = -1;
    NcCheck(nc_inq_dimid(nc, name, &id), std::string("no dimension ") + name, fname);
    std::size_t n = 0;
    NcCheck(nc_inq_dimlen(nc, id, &n), std::string("dimension ") + name, fname);
    return n;
}

//! Variable `name` with the expected dimension lengths, read as int or double.
template <class T>
void ReadVar (int nc, const char* name, const std::vector<std::size_t>& dims, std::vector<T>& out, const std::string& fname)
{
    int vid = -1;
    NcCheck(nc_inq_varid(nc, name, &vid), std::string("no variable ") + name, fname);
    int ndims = 0;
    NcCheck(nc_inq_varndims(nc, vid, &ndims), name, fname);
    if (ndims != static_cast<int>(dims.size())) {
        amrex::Abort("LSFIRE: fire.barrier.file = " + fname + ": variable " + name + " has " + std::to_string(ndims)
                     + " dimensions, expected " + std::to_string(dims.size()));
    }
    std::vector<int> dimids(ndims);
    NcCheck(nc_inq_vardimid(nc, vid, dimids.data()), name, fname);
    std::size_t n = 1;
    for (int d = 0; d < ndims; ++d) {
        std::size_t len = 0;
        NcCheck(nc_inq_dimlen(nc, dimids[d], &len), name, fname);
        if (len != dims[d]) {
            std::ostringstream os;
            os << "LSFIRE: fire.barrier.file = " << fname << ": variable " << name << " dimension " << d << " has length "
               << len << ", expected " << dims[d] << " (the file is not on the fire level-0 grid)";
            amrex::Abort(os.str());
        }
        n *= len;
    }
    out.resize(n);
    if (n == 0) { return; }
    if constexpr (std::is_same_v<T, int>) { NcCheck(nc_get_var_int(nc, vid, out.data()), name, fname); }
    else                                  { NcCheck(nc_get_var_double(nc, vid, out.data()), name, fname); }
}

double GlobalAttDouble (int nc, const char* name)
{
    double v = -1;
    nc_type t;
    std::size_t len = 0;
    if (nc_inq_att(nc, NC_GLOBAL, name, &t, &len) != NC_NOERR || len != 1) { return -1; }
    if (nc_get_att_double(nc, NC_GLOBAL, name, &v) != NC_NOERR) { return -1; }
    return v;
}
#endif

//! Read the file on this rank (I/O rank only).
BarrierFile ReadFile (const std::string& fname, int nx_expect, int ny_expect)
{
    BarrierFile f;
#ifdef LSFIRE_BARRIER_NETCDF
    int nc = -1;
    NcCheck(nc_open(fname.c_str(), NC_NOWRITE, &nc), "cannot open", fname);
    // Grid sizes from barrier_x (ny, nx+1); a mismatch with the fire level-0 grid aborts with the sizes.
    int vid = -1;
    NcCheck(nc_inq_varid(nc, "barrier_x", &vid), "no variable barrier_x", fname);
    int dimids[2];
    int ndims = 0;
    NcCheck(nc_inq_varndims(nc, vid, &ndims), "barrier_x", fname);
    if (ndims != 2) { amrex::Abort("LSFIRE: fire.barrier.file = " + fname + ": barrier_x must be 2-D (ny, nx+1)"); }
    NcCheck(nc_inq_vardimid(nc, vid, dimids), "barrier_x", fname);
    std::size_t ny = 0, nx1 = 0;
    NcCheck(nc_inq_dimlen(nc, dimids[0], &ny), "barrier_x", fname);
    NcCheck(nc_inq_dimlen(nc, dimids[1], &nx1), "barrier_x", fname);
    if (static_cast<int>(ny) != ny_expect || static_cast<int>(nx1) != nx_expect + 1) {
        std::ostringstream os;
        os << "LSFIRE: fire.barrier.file = " << fname << " is on a " << (nx1 > 0 ? nx1 - 1 : 0) << " x " << ny
           << " grid (barrier_x is " << ny << " x " << nx1 << "), the fire level-0 grid is " << nx_expect << " x "
           << ny_expect << " (barrier_x must be ny x (nx+1) = " << ny_expect << " x " << nx_expect + 1 << ")";
        amrex::Abort(os.str());
    }
    f.nx = nx_expect;
    f.ny = ny_expect;
    const std::size_t NX = f.nx, NY = f.ny;
    ReadVar(nc, "barrier_x", {NY, NX + 1}, f.bx, fname);
    ReadVar(nc, "barrier_y", {NY + 1, NX}, f.by, fname);
    f.nseg = static_cast<int>(DimLen(nc, "nseg", fname));
    const std::size_t NS = f.nseg;
    ReadVar(nc, "seg_type", {NS}, f.type, fname);
    ReadVar(nc, "seg_width", {NS}, f.width, fname);
    ReadVar(nc, "seg_t_on", {NS}, f.t_on, fname);
    ReadVar(nc, "seg_p_hold", {NS}, f.p_hold, fname);
    ReadVar(nc, "seg_length", {NS}, f.length, fname);
    f.dx = GlobalAttDouble(nc, "dx");
    f.dy = GlobalAttDouble(nc, "dy");
    nc_close(nc);
#else
    amrex::ignore_unused(nx_expect, ny_expect);
    amrex::Abort("LSFIRE: fire.barrier.file = " + fname + ": this build has no NetCDF support (build with NetCDF: "
                 "LSFIRE_USE_NETCDF, or ERF_USE_NETCDF in ERF)");
#endif
    return f;
}

template <class T>
void BcastVector (std::vector<T>& v)
{
    const int io = amrex::ParallelDescriptor::IOProcessorNumber();
    long n = static_cast<long>(v.size());
    amrex::ParallelDescriptor::Bcast(&n, 1, io);
    v.resize(n);
    if (n > 0) { amrex::ParallelDescriptor::Bcast(v.data(), n, io); }
}

std::string StateName (Barriers::Outcome o, bool active)
{
    if (o == Barriers::kHeld) { return "held"; }
    if (o == Barriers::kBreached) { return "breached"; }
    return active ? "active" : "inactive";
}

} // namespace

// =============================================================================================
// BarrierSet
// =============================================================================================

BarrierSet::BarrierSet (const Barriers::Params& p, const amrex::Geometry& geom0)
    : m_p(p), m_geom0(geom0)
{
    const amrex::Box dom = geom0.Domain();
    const int nx = dom.length(0), ny = dom.length(1);
    BarrierFile f;
    if (amrex::ParallelDescriptor::IOProcessor()) { f = ReadFile(p.file, nx, ny); }
    BcastVector(f.bx);
    BcastVector(f.by);
    BcastVector(f.type);
    BcastVector(f.width);
    BcastVector(f.t_on);
    BcastVector(f.p_hold);
    BcastVector(f.length);
    double att[2] = {f.dx, f.dy};
    amrex::ParallelDescriptor::Bcast(att, 2, amrex::ParallelDescriptor::IOProcessorNumber());
    f.nx = nx; f.ny = ny; f.nseg = static_cast<int>(f.type.size());

    // Grid spacing (attributes dx, dy, when present) must be the fire level-0 spacing.
    for (int d = 0; d < 2; ++d) {
        const Real h = geom0.CellSize(d);
        if (att[d] > 0 && std::abs(att[d] - h) > 1e-6 * h) {
            std::ostringstream os;
            os << "LSFIRE: fire.barrier.file = " << p.file << " has d" << (d == 0 ? "x" : "y") << " = " << att[d]
               << " m, the fire level-0 grid " << h << " m (grid " << nx << " x " << ny << ")";
            amrex::Abort(os.str());
        }
    }
    // Segment table and checks
    const int N = f.nseg;
    m_seg.assign(N + 1, BarrierSegment{});
    for (int n = 0; n < N; ++n) {
        BarrierSegment& s = m_seg[n + 1];
        s.type = f.type[n]; s.width = f.width[n]; s.t_on = f.t_on[n]; s.p_hold = f.p_hold[n]; s.length = f.length[n];
        if (s.type < 1 || s.type > Barriers::kNumTypes) {
            amrex::Abort("LSFIRE: fire.barrier.file: segment " + std::to_string(n + 1) + " has type " + std::to_string(s.type)
                         + " (types are 1-8)");
        }
        if (s.p_hold > 1) {
            amrex::Abort("LSFIRE: fire.barrier.file: segment " + std::to_string(n + 1) + " has seg_p_hold > 1");
        }
    }
    auto check_ids = [&] (const std::vector<int>& v, const char* name) {
        for (int id : v) {
            if (id < 0 || id > N) {
                amrex::Abort(std::string("LSFIRE: fire.barrier.file: ") + name + " has segment id " + std::to_string(id)
                             + " outside 0.." + std::to_string(N));
            }
        }
    };
    check_ids(f.bx, "barrier_x");
    check_ids(f.by, "barrier_y");
    m_outcome.assign(N + 1, Barriers::kUnengaged);
    m_t_eng.assign(N + 1, -1);
    m_P.assign(N + 1, -1);

    // Level-0 face ids on the set's own layout. Component 0: lower x-face of cell (i, j) = barrier_x(j, i);
    // component 1: lower y-face = barrier_y(j, i). The faces at i = nx and j = ny are the upper domain edges: with
    // a periodic direction they are the faces at 0 (merged, the smaller nonzero id kept); otherwise they lie on
    // the domain edge, where the outside acts as unburned anyway, and are dropped.
    const bool per_x = geom0.isPeriodic(0), per_y = geom0.isPeriodic(1);
    auto merge = [] (int a, int b) { return (a == 0) ? b : (b == 0 ? a : std::min(a, b)); };
    std::vector<int> lx(static_cast<std::size_t>(nx) * ny), ly(static_cast<std::size_t>(nx) * ny);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            int a = f.bx[static_cast<std::size_t>(j) * (nx + 1) + i];
            if (i == 0 && per_x) { a = merge(a, f.bx[static_cast<std::size_t>(j) * (nx + 1) + nx]); }
            int b = f.by[static_cast<std::size_t>(j) * nx + i];
            if (j == 0 && per_y) { b = merge(b, f.by[static_cast<std::size_t>(ny) * nx + i]); }
            lx[static_cast<std::size_t>(j) * nx + i] = a;
            ly[static_cast<std::size_t>(j) * nx + i] = b;
        }
    }
    amrex::BoxArray ba0(dom);
    ba0.maxSize(amrex::IntVect(AMREX_D_DECL(64, 64, dom.length(2))));
    const amrex::DistributionMapping dm0(ba0);
    m_ids0.define(ba0, dm0, 2, 0, amrex::MFInfo().SetArena(amrex::The_Pinned_Arena()));
    const int ilo = dom.smallEnd(0), jlo = dom.smallEnd(1);
    for (amrex::MFIter mfi(m_ids0); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        auto const& a = m_ids0.array(mfi);
        for (int k = bx.smallEnd(2); k <= bx.bigEnd(2); ++k)
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j)
        for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
            const std::size_t n = static_cast<std::size_t>(j - jlo) * nx + (i - ilo);
            a(i, j, k, 0) = lx[n];
            a(i, j, k, 1) = ly[n];
        }
    }
    long nfx = 0, nfy = 0;
    for (std::size_t n = 0; n < lx.size(); ++n) { nfx += (lx[n] != 0); nfy += (ly[n] != 0); }
    amrex::Print() << "LSFIRE barriers: " << N << " segments from " << p.file << " (" << nfx << " x-faces, " << nfy
                   << " y-faces on the " << nx << " x " << ny << " fire level-0 grid), seed " << p.seed << "\n";
}

void BarrierSet::FaceIds (const amrex::Geometry& geom, amrex::iMultiFab& ids) const
{
    MapToLevel(m_ids0, geom, ids);
}

void BarrierSet::MapToLevel (const amrex::iMultiFab& src0, const amrex::Geometry& geom, amrex::iMultiFab& ids) const
{
    const amrex::Box d0 = m_geom0.Domain(), d = geom.Domain();
    const int rx = d.length(0) / d0.length(0), ry = d.length(1) / d0.length(1);
    bool ok = rx >= 1 && ry >= 1 && rx * d0.length(0) == d.length(0) && ry * d0.length(1) == d.length(1)
              && d.smallEnd(0) == rx * d0.smallEnd(0) && d.smallEnd(1) == ry * d0.smallEnd(1);
    for (int dir = 0; dir < 2; ++dir) {
        const Real tol = 1e-9 * std::max(Real(1), std::abs(m_geom0.ProbHi(dir) - m_geom0.ProbLo(dir)));
        ok = ok && std::abs(geom.ProbLo(dir) - m_geom0.ProbLo(dir)) <= tol && std::abs(geom.ProbHi(dir) - m_geom0.ProbHi(dir)) <= tol;
    }
    if (!ok) {
        std::ostringstream os;
        os << "LSFIRE barriers: the fire level " << d << " is not a refinement of the fire level-0 grid " << d0
           << " of the barrier file by integer ratios in x and y";
        amrex::Abort(os.str());
    }
    const amrex::IntVect ng = ids.nGrowVect();
    const amrex::IntVect rr(AMREX_D_DECL(rx, ry, 1));
    const amrex::IntVect gc(AMREX_D_DECL((ng[0] + rx - 1) / rx + 1, (ng[1] + ry - 1) / ry + 1, 0));
    // Level-0 ids under this level's (grown) boxes, through the periodic images where periodic.
    amrex::iMultiFab tmp(amrex::coarsen(ids.boxArray(), rr), ids.DistributionMap(), 2, gc);
    tmp.setVal(0);
    tmp.ParallelCopy(src0, 0, 0, 2, amrex::IntVect(0), gc, m_geom0.periodicity());
    for (amrex::MFIter mfi(ids); mfi.isValid(); ++mfi) {
        auto const& c = tmp.const_array(mfi);
        auto const& f = ids.array(mfi);
        amrex::ParallelFor(mfi.growntilebox(ng), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const int ic = FloorDiv(i, rx), jc = FloorDiv(j, ry);
            f(i, j, k, 0) = (FloorMod(i, rx) == 0) ? c(ic, jc, k, 0) : 0;
            f(i, j, k, 1) = (FloorMod(j, ry) == 0) ? c(ic, jc, k, 1) : 0;
        });
    }
}

void BarrierSet::Flags (Real t, std::vector<int>& flags) const
{
    const int N = NumSegments();
    flags.assign(N + 1, 0);
    for (int id = 1; id <= N; ++id) {
        const BarrierSegment& s = m_seg[id];
        if (!Barriers::IsActive(s.t_on, t)) { continue; }
        const int o = m_outcome[id];
        int f = 0;
        if (o == Barriers::kUnengaged) {
            f |= Barriers::kFlagCandidate;
            if (!Barriers::CertainBreach(s.p_hold, s.type, m_p)) { f |= Barriers::kFlagBlocking; }
        } else if (o == Barriers::kHeld) {
            f |= Barriers::kFlagBlocking;
        }
        flags[id] = f;
    }
}

void BarrierSet::PlotCodes (Real t, std::vector<int>& codes) const
{
    std::vector<int> flags;
    Flags(t, flags);
    codes.assign(flags.size(), Barriers::kPlotNone);
    for (int id = 1; id <= NumSegments(); ++id) {
        if (!Barriers::IsActive(m_seg[id].t_on, t)) { codes[id] = Barriers::kPlotInactive; }
        else if (flags[id] & Barriers::kFlagBlocking) { codes[id] = Barriers::kPlotBlocking; }
        else { codes[id] = Barriers::kPlotBreached; }
    }
}


int BarrierSet::Engage (const std::vector<int>& engaged, Real t_eng)
{
    int n_new = 0;
    for (const int id : engaged) {
        if (id < 1 || id > NumSegments() || m_outcome[id] != Barriers::kUnengaged) { continue; }
        const BarrierSegment& s = m_seg[id];
        const Real P = Barriers::SegmentHoldProbability(s.p_hold, s.type, m_p);
        const Real u = Barriers::Draw(m_p.seed, id);
        m_outcome[id] = Barriers::Decide(u, P);
        m_t_eng[id] = t_eng;
        m_P[id] = P;
        ++n_new;
    }
    return n_new;
}

BarrierSet::Counts BarrierSet::Count (Real t) const
{
    Counts c;
    for (int id = 1; id <= NumSegments(); ++id) {
        const int o = m_outcome[id];
        if (o == Barriers::kHeld) { ++c.held; }
        else if (o == Barriers::kBreached) { ++c.breached; }
        else if (Barriers::IsActive(m_seg[id].t_on, t)) { ++c.unengaged; }
        else { ++c.inactive; }
    }
    return c;
}

std::string BarrierSet::Summary (Real t) const
{
    const Counts c = Count(t);
    std::ostringstream os;
    os << "barriers: " << NumSegments() << " segments: inactive " << c.inactive << ", active-unengaged " << c.unengaged
       << ", held " << c.held << ", breached " << c.breached;
    return os.str();
}

void BarrierSet::WriteReport (const std::string& path, Real t) const
{
    if (!amrex::ParallelDescriptor::IOProcessor()) { return; }
    std::ofstream os(path, std::ios::out | std::ios::trunc);
    if (!os) { amrex::Print() << "WARNING (LSFIRE barriers): cannot write " << path << "\n"; return; }
    os << "# LSFIRE barrier segments at t = " << t << " s; P: the hold probability (used at engagement)\n";
    os << "id,type,width,length,t_on,state,t_engaged,P\n";
    os << std::setprecision(10);
    for (int id = 1; id <= NumSegments(); ++id) {
        const BarrierSegment& s = m_seg[id];
        const auto o = static_cast<Barriers::Outcome>(m_outcome[id]);
        const Real P = (o == Barriers::kUnengaged) ? Barriers::SegmentHoldProbability(s.p_hold, s.type, m_p) : m_P[id];
        os << id << "," << s.type << "," << s.width << "," << s.length << "," << s.t_on << ","
           << StateName(o, Barriers::IsActive(s.t_on, t)) << "," << m_t_eng[id] << "," << P << "\n";
    }
}

// =============================================================================================
// LevelBarriers
// =============================================================================================

void LevelBarriers::EnsureIds (const amrex::Geometry& geom, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm)
{
    if (m_ids_ok && m_ids.boxArray() == ba && m_ids.DistributionMap() == dm) { return; }
    const amrex::IntVect ng = LevelSet::detail::PlaneGhosts(LevelSet::kStencilReach);
    m_ids.define(ba, dm, 2, ng);
    m_set->FaceIds(geom, m_ids);
    m_mask.define(ba, dm, 1, ng);
    m_mask.setVal(0);
    m_flags_host.clear();
    m_ids_ok = true;
}

void LevelBarriers::Prepare (const amrex::Geometry& geom, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm,
                             Real t)
{
    if (!m_set) { return; }
    EnsureIds(geom, ba, dm);
    std::vector<int> flags;
    m_set->Flags(t, flags);
    if (flags == m_flags_host) { return; }   // the mask of the previous step is still valid
    m_flags_host = flags;
    m_flags.resize(flags.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, flags.begin(), flags.end(), m_flags.begin());
    const int* fl = m_flags.data();
    const amrex::IntVect ng = m_mask.nGrowVect();
    for (amrex::MFIter mfi(m_mask); mfi.isValid(); ++mfi) {
        auto const& id = m_ids.const_array(mfi);
        auto const& mk = m_mask.array(mfi);
        amrex::ParallelFor(mfi.growntilebox(ng), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            int bits = 0;
            if (fl[id(i, j, k, 0)] & Barriers::kFlagBlocking) { bits |= LevelSet::kBarrierLoX; }
            if (fl[id(i, j, k, 1)] & Barriers::kFlagBlocking) { bits |= LevelSet::kBarrierLoY; }
            mk(i, j, k) = bits;
        });
    }
    amrex::Gpu::streamSynchronize();
}


void LevelBarriers::DetectEngagements (const amrex::MultiFab& phi, const amrex::iMultiFab& region,
                                       const amrex::Geometry& geom, Real t1)
{
    if (!m_set || m_flags_host.empty()) { return; }
    bool any_candidate = false;
    for (int f : m_flags_host) { any_candidate = any_candidate || (f & Barriers::kFlagCandidate); }
    if (!any_candidate) { return; }
    AMREX_ALWAYS_ASSERT(phi.nGrow() >= 1);
    const int N = m_set->NumSegments();
    if (static_cast<int>(m_eng.size()) != N + 1) {
        m_eng.resize(N + 1);
        std::vector<int> init(N + 1, 0);
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, init.begin(), init.end(), m_eng.begin());
    }
    // Both cells of a face must be cells of this level in the region (region ghosts: 0 outside the level's boxes).
    const amrex::iMultiFab reg = LevelSet::detail::MakeRegionWithGhosts(region, geom.periodicity(), 1);
    const int* fl = m_flags.data();
    int* eng = m_eng.data();
    amrex::ReduceOps<amrex::ReduceOpSum> op;
    amrex::ReduceData<long> data(op);
    for (amrex::MFIter mfi(phi); mfi.isValid(); ++mfi) {
        auto const& ph = phi.const_array(mfi);
        auto const& rg = reg.const_array(mfi);
        auto const& id = m_ids.const_array(mfi);
        op.eval(mfi.validbox(), data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> amrex::GpuTuple<long> {
            // Each engaging face is found once, from its burned cell.
            if (!LevelSet::InRegion(rg(i, j, k)) || !LevelSet::IsBurned(ph(i, j, k))) { return {0L}; }
            long n = 0;
            auto face = [&] (int s, int ii, int jj) {
                if (s > 0 && (fl[s] & Barriers::kFlagCandidate) && LevelSet::InRegion(rg(ii, jj, k))
                    && LevelSet::IsUnburned(ph(ii, jj, k))) {
                    amrex::Gpu::Atomic::Max(eng + s, 1);
                    ++n;
                }
            };
            face(id(i, j, k, 0), i - 1, j);        // lower x-face
            face(id(i + 1, j, k, 0), i + 1, j);    // upper x-face
            face(id(i, j, k, 1), i, j - 1);        // lower y-face
            face(id(i, j + 1, k, 1), i, j + 1);    // upper y-face
            return {n};
        });
    }
    long nfaces = amrex::get<0>(data.value(op));
    amrex::ParallelDescriptor::ReduceLongSum(nfaces);
    if (nfaces == 0) { return; }

    // This rank's engaged segments, sent to every rank; merged into a sorted unique id list, the same everywhere
    // and independent of the order of arrival.
    std::vector<int> host(N + 1);
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_eng.begin(), m_eng.end(), host.begin());
    std::vector<Real> mine;
    for (int s = 1; s <= N; ++s) {
        if (host[s] != 0) { mine.push_back(Real(s)); host[s] = 0; }
    }
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(), m_eng.begin());
    const int nprocs = amrex::ParallelDescriptor::NProcs();
    std::vector<std::vector<Real>> send(nprocs, mine);
    const std::vector<Real> recv = ExchangeByRank(send);
    std::vector<int> list;
    for (const Real s : recv) { list.push_back(static_cast<int>(s)); }
    std::sort(list.begin(), list.end());
    list.erase(std::unique(list.begin(), list.end()), list.end());
    m_set->Engage(list, t1);
}

void LevelBarriers::FillPlot (const amrex::Geometry& geom, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm,
                              Real t, amrex::MultiFab& dst)
{
    dst.setVal(0.0);
    if (!m_set) { return; }
    EnsureIds(geom, ba, dm);
    std::vector<int> codes;
    m_set->PlotCodes(t, codes);
    amrex::Gpu::DeviceVector<int> dcodes(codes.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, codes.begin(), codes.end(), dcodes.begin());
    const int* cd = dcodes.data();
    amrex::MultiFab tmp(ba, dm, 1, 0);
    for (amrex::MFIter mfi(tmp); mfi.isValid(); ++mfi) {
        auto const& id = m_ids.const_array(mfi);
        auto const& d = tmp.array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            d(i, j, k) = static_cast<Real>(cd[id(i, j, k, 0)] + 4 * cd[id(i, j, k, 1)]);
        });
    }
    amrex::Gpu::streamSynchronize();
    dst.ParallelCopy(tmp, 0, 0, 1, 0, 0, geom.periodicity());
}

} // namespace Core
