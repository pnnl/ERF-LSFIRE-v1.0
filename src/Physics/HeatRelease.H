#ifndef LSFIRE_HEAT_RELEASE_H
#define LSFIRE_HEAT_RELEASE_H

/**
 * @file HeatRelease.H
 * @brief Heat and water vapour released by the burning fuel, from the dry fuel consumed.
 *
 * Fuel consumption, as in WRF-Fire / WRF-SFIRE (Mandel et al. 2011, Coen et al. 2013): after
 * a point ignites, the fraction of its fuel left decays as exp(-a / tau), a the time since
 * ignition, tau = weight / 0.85 [s] with the burnout weight of the fuel model (the burnout
 * weight table of WRF-Fire: 7 for grass, 100 or 180 for shrub, 900 for timber litter and
 * understory and slash). The front crosses a cell in t_x = dx / R (R the spread rate when the
 * cell burned); the cell's points ignite uniformly over [t_ign, t_ign + t_x], so the cell's
 * fraction left is
 *     F(a) = 1 - (a - tau (1 - exp(-a / tau))) / t_x                         (0 <= a <= t_x)
 *     F(a) = (tau / t_x) (exp(-(a - t_x) / tau) - exp(-a / tau))              (a > t_x)
 * (exp(-a / tau) for t_x -> 0). The dry fuel consumed in a step is m (F(a) - F(a + dt)), exact
 * for any step; once F < min_fraction the rest is released in that step.
 *
 * Fuel consumed per class k (1-h with the cured herbaceous fuel, 10-h, 100-h, live herbaceous,
 * live woody): m_k = eta_k w_k, w_k the oven-dry load of the fuel model after the dynamic
 * herbaceous transfer. Defaults eta = 1 1 1 1 1.
 *
 * Partition of the combustion heat of the dry mass dm_k consumed in a step (M_k,ign the moisture
 * of class k stored when the cell ignited):
 *     H_air = sum_k max(0, (1 - chi_r - chi_g) h_L,k - M_k,ign q_w) dm_k / dt     [W/m^2]
 *     q_w   = c_w (T_b - T_0) + L_v(T_b)                                          [J/kg water]
 *     E_w   = sum_k (M_k,ign + nu_w) dm_k / dt                                    [kg/m^2/s]
 * h_L,k the low heat of combustion of the dry fuel (fuel model heat content), chi_r the radiant
 * fraction escaping the fire zone, chi_g the fraction conducted into the ground, T_0 the
 * near-surface air temperature, nu_w the water of combustion per kg of dry fuel.
 *
 * References: Freeborn, P.H., et al., 2008, J. Geophys. Res. 113, D01301. Wooster, M.J., et al.,
 * 2005, J. Geophys. Res. 110, D24311. Kremens, R.L., Dickinson, M.B., Bova, A.S., 2012, Int. J.
 * Wildland Fire 21, 722-730. Alexander, M.E., 1982, Can. J. Bot. 60, 349-357. Mandel, J.,
 * Beezley, J.D., Kochanski, A.K., 2011, Geosci. Model Dev. 4, 591-610. Coen, J.L., et al., 2013,
 * J. Appl. Meteor. Climatol. 52, 16-38.
 *
 * Parameters: fire.heat_release.* (Params::Read).
 */

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>
#include <cmath>

namespace HeatRelease {

// Fuel classes of the consumed fractions
enum FuelClass { k1h = 0, k10h = 1, k100h = 2, kLiveHerb = 3, kLiveWoody = 4, kNumClass = 5 };

// lb/ft^2 -> kg/m^2
constexpr amrex::Real kLbFt2ToKgM2 = 4.88242763638;
// Btu/lb -> J/kg (8000 Btu/lb = 18.608 MJ/kg)
constexpr amrex::Real kBtuLbToJKg = 2326.0;
// Water: specific heat c_w [J/(kg K)], boiling point T_b [K], latent heat of vaporisation at T_b [J/kg]
constexpr amrex::Real kWaterSpecificHeat = 4186.0;
constexpr amrex::Real kWaterBoilingPoint = 373.15;
constexpr amrex::Real kLatentHeatBoiling = 2.257e6;

struct Params {
    amrex::Real radiant_fraction   = 0.15;        // chi_r [-]
    amrex::Real ground_fraction    = 0.05;        // chi_g [-]
    amrex::Real air_temperature    = 293.15;      // T_0 [K] without moisture forcing
    amrex::Real water_yield        = 0.56;        // nu_w [kg water / kg dry fuel]
    amrex::Real consumed[kNumClass] = {1.0, 1.0, 1.0, 1.0, 1.0};   // eta_k
    amrex::Real weight             = -1.0;        // > 0: burnout weight of every fuel model
    // Per-id burnout weights (fire.heat_release.weight_ids / weight_values): override the burnout weight table
    // for the listed ids, e.g. for ids the table does not have (urban 91 made burnable). The global weight wins.
    static constexpr int kMaxWeightIds = 8;
    int n_weight_ids = 0;
    int weight_id[kMaxWeightIds] = {0};
    amrex::Real weight_value[kMaxWeightIds] = {0.0};
    amrex::Real min_fraction       = 1.0e-3;      // fraction left below which the rest is released
    bool transit                   = true;        // spread the ignition over dx / R

    /** Read and check fire.heat_release.* (aborts on an invalid key value). */
    void Read();
    /** Burnout weight of a fuel model (the global parameter, else a per-id value, else the burnout weight
     *  table; < 0: none). */
    amrex::Real Weight(int fuel_id) const;
};

/** Burnout weight of WRF-Fire (Mandel et al. 2011; Coen et al. 2013) for an Anderson 13 or Scott and Burgan 40
 *  fuel model; -1 if the table has no value for the id. */
amrex::Real BurnoutWeight(int fuel_id);

/** Fraction of the cell's fuel left a [s] after ignition (time constant tau, transit time tx). */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real FractionLeft(amrex::Real a, amrex::Real tau, amrex::Real tx)
{
    using amrex::Real;
    if (a <= Real(0.0)) return Real(1.0);
    if (tx <= Real(1.0e-6) * tau) return std::exp(-a / tau);
    if (a <= tx) return Real(1.0) - (a + tau * std::expm1(-a / tau)) / tx;
    return (tau / tx) * std::exp(-(a - tx) / tau) * (-std::expm1(-tx / tau));
}

/** Heat to raise fuel water from T0 [K] to the boiling point and evaporate it: q_w [J/kg water]. */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real WaterHeat(amrex::Real T0)
{
    return kWaterSpecificHeat * (kWaterBoilingPoint - T0) + kLatentHeatBoiling;
}

/** Sensible heat to the air per kg of dry fuel: max(0, (1 - chi_r - chi_g) h_L - M q_w). */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real SensibleHeatPerKg(amrex::Real h_low, amrex::Real M, amrex::Real chi_r, amrex::Real chi_g,
                              amrex::Real q_w)
{
    const amrex::Real s = (amrex::Real(1.0) - chi_r - chi_g) * h_low - M * q_w;
    return s > amrex::Real(0.0) ? s : amrex::Real(0.0);
}

} // namespace HeatRelease

#endif
