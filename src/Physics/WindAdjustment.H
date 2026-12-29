#ifndef LSFIRE_WIND_ADJUSTMENT_H_
#define LSFIRE_WIND_ADJUSTMENT_H_

// Wind at 20 ft and at midflame height.
//
// From the atmospheric wind speed U(z) at height z above the ground and the local vegetation:
//   - the 20-ft wind U20 (20 ft above the vegetation top, Andrews 2012 RMRS-GTR-266) by the neutral
//     surface-layer log law U(z) = (u*/k) ln(z/z0) without displacement height (Stull 1988 section 9.7),
//     with the roughness length z0 of the cell's fuel model:
//       U20 = U(z) ln(z20/z0) / ln(z/z0),  z20 = H_v + 6.096 m;
//   - the wind adjustment factor WAF of Albini and Baughman 1979 / Baughman and Albini 1980 for
//     unsheltered surface fuel as presented in Andrews 2012 (eq. 1);
//   - the midflame wind U_mf = WAF U20 times the calibration multiplier.
// The direction of U20 and U_mf is that of the input horizontal wind; only speeds are computed here.
//
// Units: heights in ft inside the WAF formulas (1 ft = 0.3048 m), in m in the log law; wind in any
// consistent unit.
//
// The default roughness table (summer SFZ0 of the MODIFIED_IGBP_MODIS_NOAH land-cover
// table of WRF v4, Skamarock et al. 2019 NCAR/TN-556+STR, assigned to the fuel-model groups of Scott and
// Burgan 2005) and the reader of a user table (fire.wind.z0_table) are host functions in the .cpp.
//
// Everything in this header is pure, allocation free and usable on the GPU.
//
// Guards (all named):
//   G2 WAF cap: WAF <= 1 (CapAt).
//   G3 HeightValid: z0 > 0, z > z0 and z20 > z0, so that both logarithms are positive
//      (ln(z/z0) is a divisor). Evaluate assumes HeightValid is true; the engine checks it for burnable
//      cells and aborts with the cell, z, z20 and z0. Non-burnable cells are skipped by the engine and
//      never reach Evaluate.
//   G4 UnshelteredWAF returns 0 for a fuel bed depth delta <= 0 (IsPositive check), so that eq. 1 stays
//      defined if called directly.
//   G5 Params::Read: fire.wind.scale must be >= 0.
//   G6 Roughness table (host): every z0 must be > 0 and finite; a code may appear only once.

#include "Physics/NumericHelpers.H"

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace WindAdjustment {

struct Params {                                   // fire.wind.* (device-copyable: captured by kernels)
    amrex::Real scale = 1.0;                      // multiplier on the midflame wind (LSFIRE calibration)
    void Read();
};

//! Vegetation of a cell: fuel bed depth delta [ft] and roughness length z0 [m] of the fuel model.
struct Vegetation {
    amrex::Real fuel_depth_ft, roughness_length_m;
};

struct Result { amrex::Real u20, u_midflame, waf; };

//! Constants of the wind adjustment.
namespace Constants {
    constexpr amrex::Real m_per_ft = 0.3048;
    constexpr amrex::Real ref_height_ft = 20.0;        // 20-ft wind height above the vegetation top
    constexpr amrex::Real ref_height_m = 6.096;        // the same 20 ft in m
    constexpr amrex::Real waf_roughness_frac = 0.13;   // z0 = 0.13 H inside the WAF (Andrews 2012 eq. 1)
    constexpr amrex::Real unsheltered_coef = 1.83;     // Andrews 2012 eq. 1
    constexpr amrex::Real unsheltered_top_frac = 0.36; // 20 + 0.36 delta = 20 + H - D0 (eq. 1)
    constexpr amrex::Real waf_max = 1.0;
}


//! Vegetation height H_v [m]: the fuel bed depth [m] (the 20-ft wind is 20 ft above the
//! surface fuel).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real VegetationHeightM (const Vegetation& v) noexcept
{
    return v.fuel_depth_ft * Constants::m_per_ft;
}

//! Target height of the 20-ft wind z20 = H_v + 6.096 m [m].
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real TargetHeightM (const Vegetation& v) noexcept
{
    return VegetationHeightM(v) + Constants::ref_height_m;
}

//! Unsheltered WAF = 1.83 / ln((20 + 0.36 delta) / (0.13 delta)), delta [ft] (Andrews 2012 eq. 1).
//! Guard G4: 0 if delta <= 0.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real UnshelteredWAF (amrex::Real delta_ft) noexcept
{
    using namespace Constants;
    if (!NumericHelpers::IsPositive(delta_ft)) { return amrex::Real(0); }
    return unsheltered_coef
         / std::log((ref_height_ft + unsheltered_top_frac * delta_ft) / (waf_roughness_frac * delta_ft));
}

//! WAF limited to at most 1 (guard G2).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real CapWAF (amrex::Real waf) noexcept
{
    return NumericHelpers::CapAt(waf, Constants::waf_max);
}

//! Neutral log law without displacement: ln(z / z0), heights in m.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real LogProfile (amrex::Real z_m, amrex::Real z0_m) noexcept
{
    return std::log(z_m / z0_m);
}

//! Guard G3: z0 > 0, z > z0 and z20 > z0.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool HeightValid (amrex::Real z_m, const Vegetation& v) noexcept
{
    const amrex::Real z0 = v.roughness_length_m;
    return NumericHelpers::IsPositive(z0) && z_m > z0 && TargetHeightM(v) > z0;
}

//! U20 = U(z) ln(z20/z0) / ln(z/z0). U(z) when z = z20 (the ratio of two equal logarithms is
//! exactly 1). z20 > z (upward extrapolation) is allowed. Requires HeightValid.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real WindAt20ft (amrex::Real wind_speed, amrex::Real z_m, const Vegetation& v) noexcept
{
    const amrex::Real z0 = v.roughness_length_m;
    return wind_speed * (LogProfile(TargetHeightM(v), z0) / LogProfile(z_m, z0));
}

//! U20, WAF and U_mf = WAF U20 scale. wind_speed at height z_m [m] above ground; speeds
//! are returned in the unit of wind_speed. Precondition: HeightValid(z_m, v).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Result Evaluate (amrex::Real wind_speed, amrex::Real z_m, const Vegetation& v, const Params& p) noexcept
{
    Result r{};
    r.u20 = WindAt20ft(wind_speed, z_m, v);
    r.waf = CapWAF(UnshelteredWAF(v.fuel_depth_ft));
    r.u_midflame = r.waf * r.u20 * p.scale;
    return r;
}

// ---- Roughness table (host) ----

//! Roughness lengths z0 [m] indexed by fuel model code 0 .. table_size-1; a code without an entry has
//! kNoRoughness (< 0).
struct RoughnessTable {
    std::vector<amrex::Real> z0;
    std::string source;          // "built-in" or the file name
    bool Has (int code) const
    {
        return code >= 0 && code < static_cast<int>(z0.size()) && NumericHelpers::IsPositive(z0[code]);
    }
};
inline constexpr amrex::Real kNoRoughness = -1.0;

//! The fire.wind.* keys that are host data (file names), kept out of the device-copyable Params.
struct TableParams {
    std::string z0_table;        // fire.wind.z0_table: CSV fuel_model,z0_m; empty = built-in table
    void Read();
};

//! The built-in roughness table.
RoughnessTable DefaultRoughnessTable (int table_size);

//! A user table (fire.wind.z0_table): CSV with columns fuel_model,z0_m, comment lines start with '#', an
//! optional header line "fuel_model,z0_m". It replaces the built-in table entirely. Aborts (guard G6) on
//! z0 <= 0 or not finite, a duplicate code, a code outside 0 .. table_size-1 or a malformed line.
RoughnessTable LoadRoughnessTable (const std::string& path, int table_size);

//! The table selected by p: the user table if fire.wind.z0_table is set, else the built-in one.
RoughnessTable MakeRoughnessTable (const TableParams& p, int table_size);

} // namespace WindAdjustment

#endif
