// Fire barriers: parameters.

#include "Physics/Barriers.H"

#include <AMReX.H>
#include <AMReX_ParmParse.H>

#include <set>
#include <vector>

namespace Barriers {

void Params::Read ()
{
    // Whitelist: any other fire.barrier.* key aborts.
    static const std::set<std::string> known = {"enable", "file", "seed", "hold_probability", "segment_report"};
    const std::string prefix = "fire.barrier.";
    for (const std::string& entry : amrex::ParmParse::getEntries("fire.barrier")) {
        if (entry.compare(0, prefix.size(), prefix) != 0) { continue; }
        const std::string key = entry.substr(prefix.size());
        if (known.count(key) == 0) {
            amrex::Abort("LSFIRE: " + entry + " is not a parameter of the barrier model (fire.barrier.* keys: enable, "
                         "file, seed, hold_probability, segment_report; the segments are defined by the barrier file)");
        }
    }

    amrex::ParmParse pp("fire.barrier");
    pp.query("enable", enable);
    pp.query("file", file);
    long s = static_cast<long>(seed);
    pp.query("seed", s);
    if (s < 0) { amrex::Abort("LSFIRE: fire.barrier.seed must be >= 0"); }
    seed = static_cast<std::uint64_t>(s);
    if (pp.contains("hold_probability")) {
        std::vector<amrex::Real> v;
        pp.getarr("hold_probability", v);
        if (static_cast<int>(v.size()) != kNumTypes) {
            amrex::Abort("LSFIRE: fire.barrier.hold_probability needs 8 values, one per line type (1 dozer, 2 hand, "
                         "3 road, 4 mixed construction, 5 burnout, 6 fuel break, 7 plow, 8 other)");
        }
        for (int n = 0; n < kNumTypes; ++n) {
            if (!(v[n] >= 0 && v[n] <= 1)) { amrex::Abort("LSFIRE: fire.barrier.hold_probability values must be in [0, 1]"); }
            hold_probability[n] = v[n];
        }
    }
    pp.query("segment_report", segment_report);
    if (enable && file.empty()) { amrex::Abort("LSFIRE: fire.barrier.enable = true requires fire.barrier.file"); }
}

} // namespace Barriers
