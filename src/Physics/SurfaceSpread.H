#ifndef LSFIRE_SURFACE_SPREAD_H_
#define LSFIRE_SURFACE_SPREAD_H_

// Surface fire spread (Rothermel model).
//
// For one fuel bed and given fuel moistures, midflame wind and slope,
// returns R_0, I_R, phi_w, phi_s, R, the effective wind speed, the heat per
// unit area and the fireline intensity.
//
// Notation and equation numbers of Andrews (2018) RMRS-GTR-371, Tables 6a-6c
// and sections 4.1-4.4, 5.3, 5.4. Sources: Rothermel (1972) INT-115; Albini
// (1976) INT-30; Andrews, Cruz & Rothermel (2013) IJWF 22:959-969.
//
// Everything here is pure, allocation free and usable on the GPU, except
// Params::Read (host, ParmParse).

#include "Physics/NumericHelpers.H"
#include "Physics/SurfaceFuel.H"

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cmath>

namespace SurfaceSpread {

enum class WindLimit { None, Rothermel, Andrews2013 };

struct Params {                       // fire.spread.*
    WindLimit wind_limit = WindLimit::Rothermel;
    void Read();                      // fire.spread.wind_limit = rothermel | andrews2013 | none
};

struct Inputs {
    amrex::Real m_1h, m_10h, m_100h, m_lh, m_lw;   // fractions, dry basis
    amrex::Real wind_midflame_mph;                 // >= 0
    amrex::Real tan2_slope;                        // tan^2 of the slope angle, >= 0
    amrex::Real adjustment = 1.0;                  // multiplies R_0
};

struct Result {
    amrex::Real ros0_ftmin = 0;          // R_0
    amrex::Real reaction_kwm2 = 0;       // I_R
    amrex::Real phi_wind = 0, phi_slope = 0;
    amrex::Real ros_head_ftmin = 0;      // R
    amrex::Real effective_wind_mph = 0;  // U_e
    amrex::Real heat_per_area_kjm2 = 0;  // HPA
    amrex::Real fireline_kwm = 0;        // I_B
};

//! Unit conversions.
namespace Units {
    constexpr amrex::Real ftmin_per_mph = 88.0;                       // U [ft/min] = 88 U [mi/h]
    constexpr amrex::Real kJ_per_Btu    = 1.05505585;
    constexpr amrex::Real m_per_ft      = 0.3048;
    constexpr amrex::Real s_per_min     = 60.0;
    // I_R [Btu/ft^2/min] -> [kW/m^2]: x 1.05505585 / (60 x 0.3048^2)
    constexpr amrex::Real kwm2_per_btuft2min = kJ_per_Btu / (s_per_min * m_per_ft * m_per_ft);
}

//! Moisture M_ij of each particle class: the dead herbaceous
//! moisture equals M_1h (Scott & Burgan 2005).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real ParticleMoisture (const Inputs& in, int j) noexcept
{
    using namespace SurfaceFuel;
    switch (j) {
        case kP1h:        return in.m_1h;
        case kP10h:       return in.m_10h;
        case kP100h:      return in.m_100h;
        case kPDeadHerb:  return in.m_1h;
        case kPLiveHerb:  return in.m_lh;
        default:          return in.m_lw;    // kPLiveWoody
    }
}

//! Characteristic moisture of category i: M_f,i = sum_j f_ij M_ij (Andrews 2018 eq. 66).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real CharacteristicMoisture (const SurfaceFuel::FuelBed& bed, const Inputs& in, int i) noexcept
{
    amrex::Real m = 0;
    for (int j = 0; j < SurfaceFuel::kNumParticle; ++j) {
        if (SurfaceFuel::CategoryOf(j) == i) { m += bed.f_ij[j] * ParticleMoisture(in, j); }
    }
    return m;
}

//! Live fuel moisture of extinction (Andrews 2018 Table 6a; Albini 1976 p. 16):
//! M_x,live = 2.9 W' (1 - M_f,dead,fine / M_x,dead) - 0.226, at least M_x,dead, with
//! M_f,dead,fine = sum_dead w0 exp(-138/sigma) M / sum_dead w0 exp(-138/sigma).
//! Only meaningful when the bed has live fuel (bed.has_category[kLive]).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real LiveMoistureOfExtinction (const SurfaceFuel::FuelBed& bed, const Inputs& in) noexcept
{
    using namespace SurfaceFuel;
    amrex::Real num = 0, den = 0;
    for (int j = 0; j < kNumParticle; ++j) {
        if (CategoryOf(j) != kDead) { continue; }
        const amrex::Real wfine = bed.w0[j] * bed.eps_ij[j];   // w0 exp(-138/sigma); 0 for an empty class
        num += wfine * ParticleMoisture(in, j);
        den += wfine;
    }
    // Guard: a bed without dead fuel has den = 0; then W' = 0 too and the floor gives M_x,dead.
    const amrex::Real m_fine_dead = NumericHelpers::RatioOrZero(num, den);
    const amrex::Real mx_live = amrex::Real(2.9) * bed.W_prime * (amrex::Real(1) - m_fine_dead / bed.mx_dead)
                              - amrex::Real(0.226);
    return NumericHelpers::FloorAt(mx_live, bed.mx_dead);
}

//! Moisture damping coefficient eta_M = 1 - 2.59 r + 5.11 r^2 - 3.52 r^3 with
//! r = min(M_f / M_x, 1) (Andrews 2018 eq. 64-65). mx > 0 required.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real MoistureDamping (amrex::Real m_f, amrex::Real m_x) noexcept
{
    const amrex::Real r = NumericHelpers::CapAt(m_f / m_x, amrex::Real(1));
    // Guard: at r = 1 the polynomial is exactly 0 (1 - 2.59 + 5.11 - 3.52), but its floating-point
    // evaluation leaves a round-off residue; return the exact value so that I_R = 0 at extinction.
    if (r >= amrex::Real(1)) { return amrex::Real(0); }
    return amrex::Real(1) - amrex::Real(2.59) * r + amrex::Real(5.11) * r * r - amrex::Real(3.52) * r * r * r;
}

//! Wind limit U_lim [ft/min] from I_R [Btu/ft^2/min].
//! Not used for WindLimit::None (no limit; Andrews 2018 3.2.7).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real WindLimitFtMin (amrex::Real I_R_btu, const Params& p) noexcept
{
    return (p.wind_limit == WindLimit::Andrews2013)
         ? amrex::Real(96.8) * std::cbrt(I_R_btu)        // Andrews et al. 2013
         : amrex::Real(0.9) * I_R_btu;                   // Rothermel 1972 eq. 86
}

//! Evaluate the surface spread model.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Result Evaluate (const SurfaceFuel::FuelBed& bed, const Inputs& in, const Params& p)
{
    using namespace SurfaceFuel;
    using amrex::Real;
    Result res;
    if (!bed.burnable) { return res; }   // non-burnable bed: all outputs 0
    // No dead fuel: all outputs 0, even with live fuel.
    // MODEL LIMITATION: in reality live fuel alone may propagate a fire; the Rothermel model as
    // documented by Andrews (2018) predicts no spread and no reaction intensity without dead fuel
    // ("an area of model incompleteness").
    if (!bed.has_category[kDead]) { return res; }

    // 1-3. Characteristic moisture, moistures of extinction, moisture damping.
    Real eta_M_i[kNumCategory] = {0, 0};
    if (bed.has_category[kDead]) {
        eta_M_i[kDead] = MoistureDamping(CharacteristicMoisture(bed, in, kDead), bed.mx_dead);
    }
    if (bed.has_category[kLive]) {
        eta_M_i[kLive] = MoistureDamping(CharacteristicMoisture(bed, in, kLive), LiveMoistureOfExtinction(bed, in));
    }

    // 5. Reaction intensity I_R = Gamma' sum_i w_n,i h_i eta_M,i eta_s,i [Btu/ft^2/min] (Albini 1976 p. 17).
    Real I_R = 0;
    for (int i = 0; i < kNumCategory; ++i) {
        I_R += bed.w_n_i[i] * bed.h_i[i] * eta_M_i[i] * bed.eta_s_i[i];
    }
    I_R *= bed.gamma_prime;
    if (!NumericHelpers::IsPositive(I_R)) { return res; }   // all categories at or above extinction

    // 7. Heat sink rho_b sum_i f_i sum_j f_ij eps_ij Q_ig,ij, Q_ig = 250 + 1116 M (eq. 77-78) [Btu/ft^3].
    Real sink = 0;
    for (int j = 0; j < kNumParticle; ++j) {
        const Real Q_ig = Real(250) + Real(1116) * ParticleMoisture(in, j);
        sink += bed.f_i[CategoryOf(j)] * bed.f_ij[j] * bed.eps_ij[j] * Q_ig;
    }
    sink *= bed.bulk_density;

    // 8. R_0 = a I_R xi / heat sink [ft/min] (eq. 75). sink > 0 for a burnable bed with M >= 0.
    const Real R_0 = in.adjustment * I_R * bed.xi / sink;

    // 9, 11. Wind factor with the wind limit applied to U only.
    Real U = Units::ftmin_per_mph * NumericHelpers::FloorAt(in.wind_midflame_mph, Real(0));
    if (p.wind_limit != WindLimit::None) { U = NumericHelpers::CapAt(U, WindLimitFtMin(I_R, p)); }
    const Real phi_w = NumericHelpers::IsPositive(U)
                     ? bed.wind_C * std::pow(U, bed.wind_B) * std::pow(bed.relative_packing, -bed.wind_E)
                     : Real(0);                                                         // eq. 79
    // 10. Slope factor phi_s = 5.275 beta^-0.3 tan^2 (eq. 80); not limited.
    const Real phi_s = bed.slope_coef * NumericHelpers::FloorAt(in.tan2_slope, Real(0));

    // 12. Head-fire spread rate.
    const Real R = R_0 * (Real(1) + phi_w + phi_s);

    // 13. Effective wind speed U_e = ((phi_w + phi_s) (beta/beta_op)^E / C)^(1/B) (Andrews 2018 4.1, 5.4.3).
    const Real phi_sum = phi_w + phi_s;
    const Real U_e = NumericHelpers::IsPositive(phi_sum)
                   ? std::pow(phi_sum * std::pow(bed.relative_packing, bed.wind_E) / bed.wind_C, Real(1) / bed.wind_B)
                   : Real(0);

    // 14. Derived outputs (Andrews 2018 4.2-4.4).
    const Real I_R_kw = I_R * Units::kwm2_per_btuft2min;
    const Real HPA = I_R_kw * bed.residence_time * Units::s_per_min;      // [kJ/m^2]
    const Real R_ms = R * Units::m_per_ft / Units::s_per_min;              // [m/s]

    res.ros0_ftmin         = R_0;
    res.reaction_kwm2      = I_R_kw;
    res.phi_wind           = phi_w;
    res.phi_slope          = phi_s;
    res.ros_head_ftmin     = R;
    res.effective_wind_mph = U_e / Units::ftmin_per_mph;
    res.heat_per_area_kjm2 = HPA;
    res.fireline_kwm       = HPA * R_ms;
    return res;
}

} // namespace SurfaceSpread

#endif
