// Spread direction and elliptical shape. Only Params::Read lives here; see EllipticalSpread.H.

#include "Physics/EllipticalSpread.H"

#include <AMReX.H>
#include <AMReX_ParmParse.H>

#include <algorithm>
#include <cctype>
#include <string>

namespace EllipticalSpread {

void Params::Read ()
{
    amrex::ParmParse pp("fire.spread");
    std::string s;
    if (pp.query("length_to_breadth", s)) {
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
        if      (s == "anderson1983") { model = LengthToBreadth::Anderson1983; }
        else if (s == "behaveplus")   { model = LengthToBreadth::BehavePlus; }
        else {
            amrex::Abort("fire.spread.length_to_breadth must be anderson1983 or behaveplus; got '" + s + "'");
        }
    }
    pp.query("max_length_to_breadth", max_length_to_breadth);
    // Guard: an ellipse needs LB >= 1; a cap below 1 would make LB < 1 and (LB^2 - 1)^0.5 undefined.
    if (!(max_length_to_breadth >= amrex::Real(1))) {
        amrex::Abort("fire.spread.max_length_to_breadth must be >= 1");
    }
}

} // namespace EllipticalSpread
