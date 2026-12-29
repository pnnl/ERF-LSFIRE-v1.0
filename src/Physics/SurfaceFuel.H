#ifndef LSFIRE_SURFACE_FUEL_H_
#define LSFIRE_SURFACE_FUEL_H_

// Surface fuel models.
//
// Reads a table of surface fuel models from a CSV file and builds, for a fuel
// model and a live herbaceous moisture, the moisture-independent description of
// the fuel bed (FuelBed) used by the surface spread model.
//
// Notation follows Andrews (2018) RMRS-GTR-371: category i (dead, live), size
// class j; A_ij, f_ij, g_ij, w_n,i, sigma, beta, beta_op, ... (Table 6a-6c).
// Sources: Rothermel (1972) INT-115; Albini (1976) INT-30; Anderson (1982)
// INT-122; Scott & Burgan (2005) RMRS-GTR-153; Andrews (2018) RMRS-GTR-371.

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include "Physics/NumericHelpers.H"

#include <map>
#include <string>

namespace SurfaceFuel {

//! Load classes exported to the rest of LSFIRE.
enum LoadClass { k1h = 0, k10h = 1, k100h = 2, kLiveHerb = 3, kLiveWoody = 4, kNumLoadClass = 5 };

//! Particle size classes j of the Rothermel model as used here:
//! dead = {1-h, 10-h, 100-h, dead herbaceous}, live = {live herbaceous, live woody}.
//! The dead herbaceous class is a separate dead class (Scott & Burgan 2005, p. 6).
enum ParticleClass {
    kP1h = 0, kP10h = 1, kP100h = 2, kPDeadHerb = 3,   // dead category
    kPLiveHerb = 4, kPLiveWoody = 5,                  // live category
    kNumParticle = 6
};

//! Fuel categories i (Andrews 2018 Table 6a footnote: i = 1 dead, i = 2 live).
enum Category { kDead = 0, kLive = 1, kNumCategory = 2 };

//! Category of particle class j.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int CategoryOf (int j) noexcept { return (j < kPLiveHerb) ? kDead : kLive; }

//! Constants of the fuel description.
namespace Constants {
    // Particle density rho_p [lb/ft^3], Andrews 2018 5.2.3.1 and Table 8 footnote.
    constexpr amrex::Real rho_p = 32.0;
    // Total mineral content S_T [-], Andrews 2018 5.2.3.2.
    constexpr amrex::Real S_T = 0.0555;
    // Effective mineral content S_e [-], Andrews 2018 5.2.3.2.
    constexpr amrex::Real S_e = 0.010;
    // 10-h and 100-h SAV [ft^-1], Rothermel 1972; Andrews 2018 Table 16.
    constexpr amrex::Real sigma_10h  = 109.0;
    constexpr amrex::Real sigma_100h = 30.0;
    // 1 ton/acre in lb/ft^2.
    constexpr amrex::Real tons_per_acre_to_lb_per_ft2 = 2000.0 / 43560.0;
}

//! Moisture-independent description of a fuel bed.
//! Trivially copyable, fixed-size arrays only (copied to the GPU).
struct FuelBed {
    bool  burnable = false;
    amrex::Real w_load[kNumLoadClass] = {};  // oven-dry loads after the transfer [lb/ft^2]; the dead herbaceous
                                             // load is ADDED to w_load[k1h] (the heat release groups it with 1-h)
    amrex::Real depth = 0;                   // fuel bed depth delta [ft]
    amrex::Real residence_time = 0;          // t_r = 384 / sigma [min] (Anderson 1969, Andrews 2018 4.2)
    amrex::Real burnout_time = 0;            // from the file [s]
    amrex::Real sigma = 0;                   // characteristic SAV sigma [ft^-1] (Table 6b, eq. 71)
    amrex::Real bulk_density = 0;            // rho_b [lb/ft^3] (Table 6b, eq. 74)
    amrex::Real relative_packing = 0;        // beta / beta_op

    // ---- Members used by the surface spread (all moisture independent). ----
    // Per particle class j (index ParticleClass):
    amrex::Real w0[kNumParticle]      = {};  // oven-dry load w0_ij after the transfer [lb/ft^2]
    amrex::Real sigma_ij[kNumParticle] = {}; // SAV sigma_ij [ft^-1] (0 for a class without load)
    amrex::Real f_ij[kNumParticle]    = {};  // weighting factor f_ij = A_ij / A_i (Table 6a, eq. 56)
    amrex::Real g_ij[kNumParticle]    = {};  // net-load weighting factor g_ij (Table 6a; Albini 1976 p. 15)
    amrex::Real eps_ij[kNumParticle]  = {};  // effective heating number exp(-138 / sigma_ij) (Table 6c, eq. 77)
    // Per category i (index Category):
    bool        has_category[kNumCategory] = {}; // category has load
    amrex::Real f_i[kNumCategory]     = {};  // f_i = A_i / A_T (Table 6a, eq. 57)
    amrex::Real w_n_i[kNumCategory]   = {};  // net load w_n,i = sum_j g_ij w0_ij (1 - S_T) [lb/ft^2] (Table 6b)
    amrex::Real h_i[kNumCategory]     = {};  // heat content h_i = sum_j f_ij h [Btu/lb] (Table 6b, eq. 61)
    amrex::Real eta_s_i[kNumCategory] = {};  // mineral damping eta_s,i (Table 6b, eq. 62)
    // Fuel bed:
    amrex::Real mx_dead = 0;                 // dead fuel moisture of extinction M_x,dead [fraction]
    amrex::Real W_prime = 0;                 // dead-to-live load ratio W' (Table 6a; Albini 1976); valid only
                                             // if has_category[kLive]
    amrex::Real beta = 0;                    // mean packing ratio beta = rho_b / rho_p (Table 6b, eq. 73)
    amrex::Real beta_op = 0;                 // optimum packing ratio 3.348 sigma^-0.8189 (Table 6b, eq. 69)
    amrex::Real gamma_prime = 0;             // optimum reaction velocity Gamma' [1/min] (Table 6c, eq. 67-68)
    amrex::Real xi = 0;                      // propagating flux ratio xi (Table 6c, eq. 76)
    amrex::Real wind_C = 0;                  // wind coefficient C = 7.47 exp(-0.133 sigma^0.55) (Table 6b, eq. 82)
    amrex::Real wind_B = 0;                  // wind exponent B = 0.02526 sigma^0.54 (Table 6b, eq. 83)
    amrex::Real wind_E = 0;                  // wind exponent E = 0.715 exp(-3.59e-4 sigma) (Table 6b, eq. 84)
    amrex::Real slope_coef = 0;              // 5.275 beta^-0.3, so phi_s = slope_coef tan^2 (Table 6b, eq. 80)
};

//! One row of the fuel model file: the 15 columns as parsed.
struct FuelModelRecord {
    int         id = -1;            // 1  fuel model number (0-303)
    std::string name;               // 2  label
    bool        dynamic = false;    // 3  dynamic fuel model
    amrex::Real w_1h = 0;           // 4  1-h dead load [lb/ft^2]
    amrex::Real w_10h = 0;          // 5  10-h dead load [lb/ft^2]
    amrex::Real w_100h = 0;         // 6  100-h dead load [lb/ft^2]
    amrex::Real w_lh = 0;           // 7  live herbaceous load before the transfer [lb/ft^2]
    amrex::Real w_lw = 0;           // 8  live woody load [lb/ft^2]
    amrex::Real sigma_1h = 0;       // 9  1-h SAV [ft^-1]
    amrex::Real sigma_lh = 0;       // 10 live (and dead) herbaceous SAV [ft^-1]
    amrex::Real sigma_lw = 0;       // 11 live woody SAV [ft^-1]
    amrex::Real depth = 0;          // 12 fuel bed depth [ft]
    amrex::Real mx_dead = 0;        // 13 dead fuel moisture of extinction [percent]
    amrex::Real heat_content = 0;   // 14 heat content, all classes [Btu/lb]
    amrex::Real burnout_time = 0;   // 15 LSFIRE burnout time [s]
};

//! Dynamic transfer fraction T = -1.11 M_lh + 1.33 clipped to [0, 1]
//! (Andrews 2018 4.6.2; Scott & Burgan 2005). m_lh: live herbaceous moisture, fraction.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real DynamicTransferFraction (amrex::Real m_lh) noexcept
{
    return NumericHelpers::Clip01(amrex::Real(-1.11) * m_lh + amrex::Real(1.33));
}

//! Build the fuel bed of a record for a given transfer fraction T in [0, 1]
//! (the fraction of live herbaceous load moved to the dead herbaceous class).
//! T is ignored (taken as 0) for static models. Pure function.
FuelBed BuildFuelBedWithTransfer (const FuelModelRecord& rec, amrex::Real T);

//! Build the fuel bed of a record at live herbaceous moisture m_lh [fraction]:
//! BuildFuelBedWithTransfer(rec, DynamicTransferFraction(m_lh)). Pure function.
FuelBed BuildFuelBed (const FuelModelRecord& rec, amrex::Real m_lh);

//! Parse one data line of the fuel model file (not a comment or blank line).
//! Returns false and sets 'error' if the line is malformed. Pure function.
bool ParseRecordLine (const std::string& line, FuelModelRecord& rec, std::string& error);

//! Parse a boolean field: .TRUE./.FALSE./true/false/1/0, case-insensitive.
bool ParseBool (const std::string& field, bool& value);

//! Catalog of fuel models read from a CSV file.
class Catalog {
public:
    //! Read the file; aborts (amrex::Abort) with file and line on a malformed line.
    void LoadCsv (const std::string& path);
    bool Has (int id) const;
    const FuelModelRecord& Record (int id) const;      // aborts if id is unknown
    FuelBed Bed (int id, amrex::Real m_lh) const;      // m_lh: live herbaceous moisture, fraction; no cache
private:
    std::map<int, FuelModelRecord> m_records;
};

} // namespace SurfaceFuel

#endif
