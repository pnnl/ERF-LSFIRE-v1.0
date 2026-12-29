#ifndef LSFIRE_ELLIPTICAL_SPREAD_H_
#define LSFIRE_ELLIPTICAL_SPREAD_H_

// Spread direction and elliptical fire shape.
//
// From the surface spread terms (R_0, phi_w, phi_s), the wind and upslope directions and
// the local normal of the fire front, compute the head-fire rate R_H and its direction d, the backing
// rate R_B, the ellipse rates f, g, h, the rate of spread normal to the front R_psi and the front
// velocity used by the level set.
//
// Sources: Andrews (2018) RMRS-GTR-371 section 6 and Table 26; Catchpole, de Mestre & Gill (1982)
// eq. 6 (as quoted in Andrews 2018 Table 26); Finney (1998) RMRS-RP-4 eq. 13-17; Anderson (1983)
// INT-305 as modified in Finney (1998); Alexander (1985) for the truncation of LB.
//
// Everything here is pure, allocation free and usable on the GPU, except Params::Read (host).

#include "Physics/NumericHelpers.H"
#include "Physics/SurfaceFuel.H"
#include "Physics/SurfaceSpread.H"

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cmath>

namespace EllipticalSpread {

enum class LengthToBreadth { Anderson1983, BehavePlus };

struct Params {                                   // fire.spread.*
    LengthToBreadth model = LengthToBreadth::Anderson1983;
    amrex::Real max_length_to_breadth = 8.0;      // Finney 1998, following Alexander 1985
    void Read();          // fire.spread.length_to_breadth = anderson1983 | behaveplus; fire.spread.max_length_to_breadth
};

struct Inputs {
    amrex::Real ros0_ftmin, phi_wind, phi_slope;  // from SurfaceSpread::Result
    amrex::Real heat_per_area_kjm2;               // from SurfaceSpread::Result
    amrex::Real wind_x, wind_y;                   // unit vector toward which the midflame wind blows (0,0 if calm)
    amrex::Real upslope_x, upslope_y;             // unit upslope vector (0,0 if flat)
};

struct Shape {
    amrex::Real ros_head_ftmin = 0, ros_back_ftmin = 0, ros_flank_ftmin = 0;  // R_H, R_B, h
    amrex::Real head_x = 0, head_y = 0;           // d (0,0 if no preferred direction)
    amrex::Real length_to_breadth = 0;            // LB
    amrex::Real effective_wind_mph = 0;           // U_E
    amrex::Real f = 0, g = 0, h = 0;              // ellipse rates [ft/min]
};

struct Front {
    amrex::Real ros_normal_ftmin = 0;             // R_psi
    amrex::Real ux_ms = 0, uy_ms = 0;             // u = R_psi n
    amrex::Real fireline_kwm = 0;                 // I_psi
};

//! Length-to-breadth ratio LB from the effective midflame wind U_E [ft/min],
//! truncated at p.max_length_to_breadth.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real LengthToBreadthRatio (amrex::Real U_E_ftmin, const Params& p) noexcept
{
    using amrex::Real;
    namespace U = SurfaceSpread::Units;
    Real LB;
    if (p.model == LengthToBreadth::BehavePlus) {
        // Andrews 2018 Table 26: LB = 1 + 0.25 U_E, U_E in mi/h.
        LB = Real(1) + Real(0.25) * (U_E_ftmin / U::ftmin_per_mph);
    } else {
        // Finney 1998 eq. 13 (Anderson 1983 minus 0.397): U = effective midflame wind in m/s.
        const Real U_ms = U_E_ftmin * U::m_per_ft / U::s_per_min;
        LB = Real(0.936) * std::exp(Real(0.2566) * U_ms) + Real(0.461) * std::exp(Real(-0.1548) * U_ms)
           - Real(0.397);
    }
    return NumericHelpers::CapAt(LB, p.max_length_to_breadth);
}

//! Head-to-back ratio HB = (LB + (LB^2 - 1)^0.5) / (LB - (LB^2 - 1)^0.5) (Finney 1998 eq. 14).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real HeadToBackRatio (amrex::Real LB) noexcept
{
    using amrex::Real;
    // Guard: LB^2 - 1 floored at 0 so that round-off below LB = 1 cannot produce a NaN.
    const Real root = std::sqrt(NumericHelpers::FloorAt(LB * LB - Real(1), Real(0)));
    return (LB + root) / (LB - root);
}

//! Rate of spread normal to the front for cos psi = n . d (Catchpole et al. 1982 eq. 6;
//! Andrews 2018 Table 26): R_psi = g cos psi + (f^2 cos^2 psi + h^2 sin^2 psi)^0.5.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real NormalRate (const Shape& s, amrex::Real cos_psi) noexcept
{
    using amrex::Real;
    const Real c2 = cos_psi * cos_psi;
    const Real s2 = NumericHelpers::FloorAt(Real(1) - c2, Real(0));   // sin^2 psi; guard against round-off
    return s.g * cos_psi + std::sqrt(s.f * s.f * c2 + s.h * s.h * s2);
}

//! Head-fire rate, direction and elliptical shape.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Shape ComputeShape (const SurfaceFuel::FuelBed& bed, const Inputs& in, const Params& p)
{
    using amrex::Real;
    Shape s;
    const Real R_0 = in.ros0_ftmin;
    if (!NumericHelpers::IsPositive(R_0)) { return s; }   // non-burnable or at extinction: all 0

    // 1. Vector addition (Andrews 2018 6.1, Table 26). Zero input vectors contribute nothing.
    const Real D_S = R_0 * in.phi_slope;
    const Real D_W = R_0 * in.phi_wind;
    const Real Vx = D_S * in.upslope_x + D_W * in.wind_x;
    const Real Vy = D_S * in.upslope_y + D_W * in.wind_y;
    const Real D_H = std::sqrt(Vx * Vx + Vy * Vy);
    const Real R_H = R_0 + D_H;
    if (NumericHelpers::IsPositive(D_H)) { s.head_x = Vx / D_H; s.head_y = Vy / D_H; }  // else no direction

    // 2. Effective wind: phi_E = R_H / R_0 - 1 (= D_H / R_0, computed so to avoid cancellation);
    //    U_E = (phi_E (beta/beta_op)^E / C)^(1/B) [ft/min]; 0 when phi_E = 0.
    const Real phi_E = D_H / R_0;
    const Real U_E = NumericHelpers::IsPositive(phi_E)
                   ? std::pow(phi_E * std::pow(bed.relative_packing, bed.wind_E) / bed.wind_C, Real(1) / bed.wind_B)
                   : Real(0);

    // 3-4. LB, HB, backing rate.
    const Real LB = LengthToBreadthRatio(U_E, p);
    const Real R_B = R_H / HeadToBackRatio(LB);

    // 5. Ellipse rates (Andrews 2018 Table 26; Finney 1998 eq. 15-17).
    const Real f = (R_H + R_B) / Real(2);
    const Real g = R_H - f;
    const Real h = f / LB;

    s.ros_head_ftmin = R_H;
    s.ros_back_ftmin = R_B;
    s.ros_flank_ftmin = h;
    s.length_to_breadth = LB;
    s.effective_wind_mph = U_E / SurfaceSpread::Units::ftmin_per_mph;
    s.f = f; s.g = g; s.h = h;
    return s;
}

//! Rate of spread normal to the front, front velocity and fireline intensity.
//! n = (normal_x, normal_y) points into the unburned fuel and need not be normalised.
//! The velocity is the ray (perimeter point) velocity of Richards (1990), Finney (1998) eq. 1-2: the
//! velocity, relative to the ignition point, of the point of the unit-time ellipse whose outward normal
//! is n. With n1 = n . d, n2 = n . d_perp (d_perp = d rotated by +90 degrees) and
//! S = (f^2 n1^2 + h^2 n2^2)^0.5:  u = (g + f^2 n1 / S) d + (h^2 n2 / S) d_perp.
//! Its normal component is u . n = R_psi; its direction is the characteristic (ray) direction.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Front FrontVelocity (const Shape& s, amrex::Real heat_per_area_kjm2, amrex::Real normal_x, amrex::Real normal_y)
{
    using amrex::Real;
    namespace U = SurfaceSpread::Units;
    Front fr;
    const Real nn = std::sqrt(normal_x * normal_x + normal_y * normal_y);
    if (!NumericHelpers::IsPositive(nn)) { return fr; }   // |n| = 0: no front direction, all 0
    const Real nx = normal_x / nn, ny = normal_y / nn;
    const Real dx = s.head_x, dy = s.head_y;              // d; (0,0) when there is no preferred direction
    const Real px = -dy, py = dx;                         // d_perp = d rotated by +90 degrees
    const Real n1 = nx * dx + ny * dy;                    // cos psi
    const Real n2 = nx * px + ny * py;                    // sin psi (signed)
    const Real R_psi = NormalRate(s, n1);
    const Real S = std::sqrt(s.f * s.f * n1 * n1 + s.h * s.h * n2 * n2);
    Real ux, uy;
    if (NumericHelpers::IsPositive(dx * dx + dy * dy) && NumericHelpers::IsPositive(S)) {
        const Real ud = s.g + s.f * s.f * n1 / S;         // component along d
        const Real up = s.h * s.h * n2 / S;               // component along d_perp
        ux = ud * dx + up * px;
        uy = ud * dy + up * py;
    } else {
        // No preferred direction (circle: f = h = R_0, g = 0): u = R_0 n. Also the guard for S = 0.
        ux = s.f * nx;
        uy = s.f * ny;
    }
    const Real ft_to_m_per_min_to_s = U::m_per_ft / U::s_per_min;
    fr.ros_normal_ftmin = R_psi;
    fr.ux_ms = ux * ft_to_m_per_min_to_s;
    fr.uy_ms = uy * ft_to_m_per_min_to_s;
    fr.fireline_kwm = heat_per_area_kjm2 * R_psi * ft_to_m_per_min_to_s;   // I_psi = HPA R_psi (Andrews 2018 6.4)
    return fr;
}

} // namespace EllipticalSpread

#endif
