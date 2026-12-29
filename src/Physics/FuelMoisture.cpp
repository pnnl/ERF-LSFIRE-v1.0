#include "FuelMoisture.H"

#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <vector>

namespace FuelMoisture {

void Params::Read()
{
    amrex::ParmParse pp("fire.moisture");
    std::string model = "constant";
    pp.query("model", model);
    if (model == "constant") { enable = false; return; }
    if (model != "timelag") amrex::Abort("fire.moisture.model must be constant or timelag");
    enable = true;

    auto read3 = [&pp](const char* key, amrex::Real* v) {
        std::vector<amrex::Real> a;
        if (!pp.queryarr(key, a)) return;
        if (a.size() != kNumDead) {
            amrex::Abort(std::string("fire.moisture.") + key + " needs 3 values (1-h, 10-h, 100-h) [h]");
        }
        for (int n = 0; n < kNumDead; ++n) {
            if (a[n] <= 0.0) amrex::Abort(std::string("fire.moisture.") + key + " must be > 0 [h]");
            v[n] = a[n];
        }
    };
    read3("drying_lag", k.drying_lag);
    read3("wetting_lag", k.wetting_lag);
    pp.query("saturation_moisture", k.saturation_moisture);
    pp.query("saturation_rain", k.saturation_rain);
    pp.query("rain_threshold", k.rain_threshold);
    pp.query("equilibrium_offset", k.equilibrium_offset);
    pp.query("initial", initial);
    pp.query("update", update);
    pp.query("use_rain", use_rain);
    pp.query("air_temperature", air_temperature);
    pp.query("relative_humidity", relative_humidity);
    pp.query("rain_rate", rain_rate);

    if (k.saturation_moisture <= 0.0) amrex::Abort("fire.moisture.saturation_moisture must be > 0");
    if (k.saturation_rain <= 0.0) amrex::Abort("fire.moisture.saturation_rain must be > 0 [mm/h]");
    if (k.rain_threshold < 0.0) amrex::Abort("fire.moisture.rain_threshold must be >= 0 [mm/h]");
    if (initial != "constant" && initial != "equilibrium") {
        amrex::Abort("fire.moisture.initial must be constant or equilibrium");
    }
    if (update != "interval" && update != "substep") {
        amrex::Abort("fire.moisture.update must be interval or substep");
    }
    if (relative_humidity > 1.0) amrex::Abort("fire.moisture.relative_humidity is a fraction [0-1]");
    if (rain_rate < 0.0) amrex::Abort("fire.moisture.rain_rate must be >= 0 [mm/h]");
}

void Params::Print() const
{
    if (!enable) return;
    amrex::Print() << "Fuel moisture: dead 1/10/100-h classes by equilibrium moisture + time lag (initial "
                   << initial << ", update once per "
                   << (update == "interval" ? "flux interval" : "sub-step") << ")\n"
                   << "  drying lags " << k.drying_lag[0] << " / " << k.drying_lag[1] << " / " << k.drying_lag[2]
                   << " h, rain wetting lags " << k.wetting_lag[0] << " / " << k.wetting_lag[1] << " / "
                   << k.wetting_lag[2] << " h\n"
                   << "  saturation moisture " << k.saturation_moisture << ", saturation rain "
                   << k.saturation_rain << " mm/h, rain threshold " << k.rain_threshold
                   << " mm/h, equilibrium offset " << k.equilibrium_offset << "\n";
    if (air_temperature > 0.0 && relative_humidity >= 0.0) {
        amrex::Real Ed, Ew;
        Equilibrium(air_temperature, relative_humidity, k.equilibrium_offset, Ed, Ew);
        amrex::Print() << "  uniform forcing (when the driver gives none): T " << air_temperature << " K, RH "
                       << relative_humidity << ", rain " << rain_rate << " mm/h -> E_d " << Ed << ", E_w " << Ew << "\n";
    }
}

} // namespace FuelMoisture
