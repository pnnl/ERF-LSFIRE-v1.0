#ifndef LSFIRE_FUEL_MOISTURE_H
#define LSFIRE_FUEL_MOISTURE_H

/**
 * @file FuelMoisture.H
 * @brief Dead fuel moisture driven by the near-surface atmosphere (stage M1): equilibrium
 *        moisture content plus time lag, with rain wetting.
 *
 * Equilibrium moisture contents for drying (E_d) and wetting (E_w), Van Wagner and Pickett
 * (1985), with H the relative humidity in percent and T the air temperature [K]:
 *     d = 0.942 H^0.679 + 0.000499 exp(0.1 H) + 0.18 (21.1 + 273.15 - T) (1 - exp(-0.115 H))
 *     w = 0.618 H^0.753 + 0.000454 exp(0.1 H) + 0.18 (21.1 + 273.15 - T) (1 - exp(-0.115 H))
 * in percent; E_d = max(max(d, w) / 100 + dE, 0), E_w = max(min(d, w) / 100 + dE, 0), dE an
 * optional offset (fraction).
 * Each dead fuel class k (1-h, 10-h, 100-h) relaxes towards its target with a time lag:
 *     no rain (r <= r0):  target = clamp(M, E_w, E_d)   (no change between the two equilibria),
 *                         rate   = 1 / tau_k
 *     rain (r > r0):      target = M_sat,
 *                         rate   = (1 - exp(-(r - r0) / r_s)) / tau_rain_k
 *     M(t + dt) = target + (M(t) - target) exp(-rate dt)   (exact for constant forcing),
 * r the rain rate [mm/h]. This is the fuel moisture model of WRF-Fire / WRF-SFIRE
 * (Mandel et al. 2014), with the default parameters of WRF-SFIRE.
 * The live fuel moistures stay at their input values.
 *
 * References: Van Wagner, C.E., Pickett, T.L., 1985, Equations and FORTRAN program for the
 * Canadian Forest Fire Weather Index System, Can. For. Serv. For. Tech. Rep. 33. Mandel, J.,
 * et al., 2014, Nat. Hazards Earth Syst. Sci. 14, 2829-2845. Vejmelka, M., Kochanski, A.K.,
 * Mandel, J., 2016, Int. J. Wildland Fire 25, 558-568 (evaluation against RAWS 10-h fuel moisture).
 *
 * Parameters: fire.moisture.* (fire.moisture.model = constant, the default, keeps the uniform
 * fuel_moisture_* values; timelag turns the model on).
 */

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>
#include <cmath>
#include <string>

namespace FuelMoisture {

// Dead fuel classes of the engine's moisture MultiFab
enum DeadClass { k1h = 0, k10h = 1, k100h = 2, kNumDead = 3 };
// Components of the engine's forcing MultiFab
enum ForcingComp { kT = 0, kRH = 1, kRain = 2, kNumForcing = 3 };

/** Parameters needed inside the update kernel (plain data, copied to the device). */
struct KernelParams {
    amrex::Real drying_lag[kNumDead]  = {1.0, 10.0, 100.0};   // tau_k [h]
    amrex::Real wetting_lag[kNumDead] = {1.4, 14.0, 140.0};   // tau_rain_k [h]
    amrex::Real saturation_moisture   = 2.5;                  // M_sat [-]
    amrex::Real saturation_rain       = 8.0;                  // r_s [mm/h]
    amrex::Real rain_threshold        = 0.05;                 // r0 [mm/h]
    amrex::Real equilibrium_offset    = 0.0;                  // dE [-]
};

struct Params {
    bool enable = false;                 // fire.moisture.model = timelag
    KernelParams k;
    std::string initial = "constant";    // constant (fuel_moisture_*) | equilibrium ((E_d + E_w) / 2)
    // fire.moisture.update: interval (one timelag update per flux interval over its length, the sub-steps use
    // the moisture of the interval start) | substep (an update at the end of every sub-step)
    std::string update = "interval";
    bool use_rain = true;                // coupled drivers: take the rain (ERF: surface precipitation)
    // Uniform forcing, used when the driver gives no fields (stand-alone runs); < 0 = not given
    amrex::Real air_temperature   = -1.0;   // [K]
    amrex::Real relative_humidity = -1.0;   // [0-1]
    amrex::Real rain_rate         = 0.0;    // [mm/h]

    /** Read fire.moisture.* (off unless fire.moisture.model = timelag). */
    void Read();
    void Print() const;
};

/** Drying and wetting equilibrium moisture contents [-] (E_d >= E_w >= 0). */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void Equilibrium(amrex::Real T, amrex::Real rh, amrex::Real offset, amrex::Real& Ed, amrex::Real& Ew)
{
    using amrex::Real;
    Real H = Real(100.0) * rh;
    H = H < Real(0.0) ? Real(0.0) : (H > Real(100.0) ? Real(100.0) : H);
    const Real tterm = Real(0.18) * (Real(21.1) + Real(273.15) - T) * (Real(1.0) - std::exp(Real(-0.115) * H));
    const Real d = Real(0.942) * std::pow(H, Real(0.679)) + Real(0.000499) * std::exp(Real(0.1) * H) + tterm;
    const Real w = Real(0.618) * std::pow(H, Real(0.753)) + Real(0.000454) * std::exp(Real(0.1) * H) + tterm;
    const Real hi = (d > w ? d : w) * Real(0.01) + offset;
    const Real lo = (d > w ? w : d) * Real(0.01) + offset;
    Ed = hi > Real(0.0) ? hi : Real(0.0);
    Ew = lo > Real(0.0) ? lo : Real(0.0);
}

/** Moisture of dead class k after dt [s] of constant forcing (T [K], rh [0-1], rain [mm/h]). */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real Update(const KernelParams& p, int k, amrex::Real M, amrex::Real T, amrex::Real rh,
                   amrex::Real rain, amrex::Real dt)
{
    using amrex::Real;
    Real target, rate;
    if (rain > p.rain_threshold) {
        target = p.saturation_moisture;
        rate = (Real(1.0) - std::exp(-(rain - p.rain_threshold) / p.saturation_rain))
             / (Real(3600.0) * p.wetting_lag[k]);
    } else {
        Real Ed, Ew;
        Equilibrium(T, rh, p.equilibrium_offset, Ed, Ew);
        target = M > Ed ? Ed : (M < Ew ? Ew : M);
        rate = Real(1.0) / (Real(3600.0) * p.drying_lag[k]);
    }
    return target + (M - target) * std::exp(-rate * dt);
}

} // namespace FuelMoisture

#endif
