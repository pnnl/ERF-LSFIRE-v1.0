// Parameters and reader of the arrival-time file; see ArrivalReplay.H.

#include "Core/ArrivalReplay.H"

#include <AMReX.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>

#if defined(LSFIRE_USE_NETCDF) || defined(ERF_USE_NETCDF)
#include <netcdf.h>
#define LSFIRE_ARRIVAL_NETCDF 1
#endif

#include <cmath>
#include <set>
#include <sstream>
#include <vector>

namespace Core {
namespace Arrival {

using amrex::Real;

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int FloorDiv (int i, int r) noexcept { return (i >= 0) ? i / r : -((-i - 1) / r) - 1; }

//! The file on the I/O rank: status 0 ok, else an error message in `error`.
struct FileData {
    int nx = 0, ny = 0;
    double dx = -1, dy = -1;          // global attributes, if present
    std::vector<double> t;            // (ny, nx), row-major
    std::string error;
};

#ifdef LSFIRE_ARRIVAL_NETCDF
bool NcOk (int status, const std::string& what, FileData& f)
{
    if (status == NC_NOERR) { return true; }
    f.error = what + ": " + nc_strerror(status);
    return false;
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

FileData ReadFile (const std::string& fname)
{
    FileData f;
#ifdef LSFIRE_ARRIVAL_NETCDF
    int nc = -1;
    if (!NcOk(nc_open(fname.c_str(), NC_NOWRITE, &nc), "cannot open", f)) { return f; }
    int vid = -1, ndims = 0;
    int dimids[2] = {-1, -1};
    std::size_t ny = 0, nx = 0;
    bool ok = NcOk(nc_inq_varid(nc, "t_arrival", &vid), "no variable t_arrival", f)
              && NcOk(nc_inq_varndims(nc, vid, &ndims), "t_arrival", f);
    if (ok && ndims != 2) { f.error = "t_arrival must be 2-D (ny, nx)"; ok = false; }
    ok = ok && NcOk(nc_inq_vardimid(nc, vid, dimids), "t_arrival", f)
            && NcOk(nc_inq_dimlen(nc, dimids[0], &ny), "t_arrival", f)
            && NcOk(nc_inq_dimlen(nc, dimids[1], &nx), "t_arrival", f);
    if (ok) {
        f.nx = static_cast<int>(nx);
        f.ny = static_cast<int>(ny);
        f.t.resize(nx * ny);
        ok = NcOk(nc_get_var_double(nc, vid, f.t.data()), "reading t_arrival", f);
        f.dx = GlobalAttDouble(nc, "dx");
        f.dy = GlobalAttDouble(nc, "dy");
    }
    nc_close(nc);
#else
    amrex::ignore_unused(fname);
    f.error = "this build has no NetCDF support (build with NetCDF: LSFIRE_USE_NETCDF, or ERF_USE_NETCDF in ERF)";
#endif
    return f;
}

} // namespace

void Params::Read ()
{
    std::string type = "point";
    amrex::ParmParse("fire").query("ignition_type", type);
    enable = (type == "arrival");
    // Whitelist of fire.arrival.*
    static const std::set<std::string> known = {"file", "replay_end"};
    const std::string prefix = "fire.arrival.";
    bool any = false;
    for (const std::string& entry : amrex::ParmParse::getEntries("fire.arrival")) {
        if (entry.compare(0, prefix.size(), prefix) != 0) { continue; }
        any = true;
        if (known.count(entry.substr(prefix.size())) == 0) {
            amrex::Abort("LSFIRE: " + entry + " is not a parameter of the arrival-time ignition (fire.arrival.* keys: file, "
                         "replay_end)");
        }
    }
    if (!enable) {
        if (any) {
            static bool warned = false;
            if (!warned) {
                amrex::Print() << "WARNING (LSFIRE): fire.arrival.* is set but fire.ignition_type is not arrival; "
                                  "the arrival-time file is not used\n";
                warned = true;
            }
        }
        return;
    }
    amrex::ParmParse pp("fire.arrival");
    if (!pp.query("file", file) || file.empty()) {
        amrex::Abort("LSFIRE: fire.ignition_type = arrival requires fire.arrival.file (NetCDF with t_arrival on the fire "
                     "grid)");
    }
    replay_end_given = pp.query("replay_end", replay_end);
    if (replay_end_given && !std::isfinite(replay_end)) { amrex::Abort("LSFIRE: fire.arrival.replay_end must be finite"); }
}

FileInfo Load (const std::string& file, const amrex::Geometry& geom, const amrex::BoxArray& ba,
               const amrex::DistributionMapping& dm, amrex::MultiFab* t_arr)
{
    const int io = amrex::ParallelDescriptor::IOProcessorNumber();
    FileData f;
    if (amrex::ParallelDescriptor::IOProcessor()) { f = ReadFile(file); }
    int status = f.error.empty() ? 0 : 1;
    amrex::ParallelDescriptor::Bcast(&status, 1, io);
    if (status != 0) {
        if (amrex::ParallelDescriptor::IOProcessor()) { amrex::AllPrint() << "LSFIRE: fire.arrival.file = " << file << ": " << f.error << "\n"; }
        amrex::ParallelDescriptor::Barrier();
        amrex::Abort("LSFIRE: cannot read fire.arrival.file = " + file + " (see the message above)");
    }
    int dims[2] = {f.nx, f.ny};
    double att[2] = {f.dx, f.dy};
    amrex::ParallelDescriptor::Bcast(dims, 2, io);
    amrex::ParallelDescriptor::Bcast(att, 2, io);

    FileInfo info;
    info.nx = dims[0];
    info.ny = dims[1];
    // The level must refine the file grid by integer ratios (ratio 1 is checked by the engine).
    const amrex::Box d = geom.Domain();
    const int lx = d.length(0), ly = d.length(1);
    bool ok = info.nx > 0 && info.ny > 0 && lx % info.nx == 0 && ly % info.ny == 0;
    if (ok) {
        info.rx = lx / info.nx;
        info.ry = ly / info.ny;
        ok = d.smallEnd(0) % info.rx == 0 && d.smallEnd(1) % info.ry == 0;
    }
    if (!ok) {
        std::ostringstream os;
        os << "LSFIRE: fire.arrival.file = " << file << " is on a " << info.nx << " x " << info.ny << " grid (t_arrival is "
           << info.ny << " x " << info.nx << "), which the fire level " << lx << " x " << ly << " cells does not refine by "
           << "integer ratios; the file must be on the fire grid";
        amrex::Abort(os.str());
    }
    for (int dir = 0; dir < 2; ++dir) {
        const int r = (dir == 0) ? info.rx : info.ry;
        const Real h0 = geom.CellSize(dir) * r;          // spacing of the file grid
        if (att[dir] > 0 && std::abs(att[dir] - h0) > 1e-6 * h0) {
            std::ostringstream os;
            os << "LSFIRE: fire.arrival.file = " << file << " has d" << (dir == 0 ? "x" : "y") << " = " << att[dir]
               << " m, the fire grid " << h0 << " m (grid " << info.nx << " x " << info.ny << ")";
            amrex::Abort(os.str());
        }
    }

    // The file field on one box owned by the I/O rank, then injected into this level's boxes.
    constexpr int kT = 0, kNum = 1;
    const amrex::IntVect rr(AMREX_D_DECL(info.rx, info.ry, 1));
    const amrex::Box d0 = amrex::coarsen(d, rr);
    const amrex::BoxArray ba0(d0);
    const amrex::DistributionMapping dm0(amrex::Vector<int>{io});
    amrex::MultiFab src(ba0, dm0, kNum, 0, amrex::MFInfo().SetArena(amrex::The_Pinned_Arena()));
    long n_finite = 0;
    double tmin = 0, tmax = 0;
    for (amrex::MFIter mfi(src); mfi.isValid(); ++mfi) {
        auto const& a = src.array(mfi);
        const amrex::Box& bx = mfi.validbox();
        for (int k = bx.smallEnd(2); k <= bx.bigEnd(2); ++k)
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j)
        for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
            const std::size_t n = static_cast<std::size_t>(j - d0.smallEnd(1)) * info.nx + (i - d0.smallEnd(0));
            const double v = f.t[n];
            const bool has = std::isfinite(v) && v >= kFileFill;
            a(i, j, k, kT) = has ? static_cast<Real>(v) : kNone;
            if (has && k == bx.smallEnd(2)) {
                tmin = (n_finite == 0) ? v : std::min(tmin, v);
                tmax = (n_finite == 0) ? v : std::max(tmax, v);
                ++n_finite;
                if (v < 0) { ++info.n_negative; }
            }
        }
    }
    amrex::ParallelDescriptor::Bcast(&n_finite, 1, io);
    amrex::ParallelDescriptor::Bcast(&info.n_negative, 1, io);
    amrex::ParallelDescriptor::Bcast(&tmin, 1, io);
    amrex::ParallelDescriptor::Bcast(&tmax, 1, io);
    info.n_finite = n_finite;
    info.t_min = static_cast<Real>(tmin);
    info.t_max = static_cast<Real>(tmax);

    // On the coarsened grids of this level, then piecewise constant onto the level.
    if (t_arr == nullptr) { return info; }
    amrex::MultiFab crse(amrex::coarsen(ba, rr), dm, kNum, 0);
    crse.setVal(kNone, kT, 1);
    crse.ParallelCopy(src, kT, kT, 1);
    const int rx = info.rx, ry = info.ry;
    {
        t_arr->define(ba, dm, 1, 0);
        for (amrex::MFIter mfi(*t_arr); mfi.isValid(); ++mfi) {
            auto const& c = crse.const_array(mfi);
            auto const& t = t_arr->array(mfi);
            amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                t(i, j, k) = c(FloorDiv(i, rx), FloorDiv(j, ry), k, kT);
            });
        }
    }
    amrex::Gpu::streamSynchronize();
    return info;
}

} // namespace Arrival
} // namespace Core
