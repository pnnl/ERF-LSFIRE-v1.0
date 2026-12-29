// Surface fire spread. Only Params::Read lives here; see SurfaceSpread.H.

#include "Physics/SurfaceSpread.H"

#include <AMReX.H>
#include <AMReX_ParmParse.H>

#include <algorithm>
#include <cctype>
#include <string>

namespace SurfaceSpread {

void Params::Read ()
{
    amrex::ParmParse pp("fire.spread");
    std::string s;
    if (pp.query("wind_limit", s)) {
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
        if      (s == "rothermel")   { wind_limit = WindLimit::Rothermel; }
        else if (s == "andrews2013") { wind_limit = WindLimit::Andrews2013; }
        else if (s == "none")        { wind_limit = WindLimit::None; }
        else {
            amrex::Abort("fire.spread.wind_limit must be rothermel, andrews2013 or none; got '" + s + "'");
        }
    }
}

} // namespace SurfaceSpread
