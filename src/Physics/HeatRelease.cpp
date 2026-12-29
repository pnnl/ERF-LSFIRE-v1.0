#include "HeatRelease.H"

#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <string>
#include <vector>

namespace HeatRelease {

using amrex::Real;

Real BurnoutWeight(int id)
{
    // Burnout weights of WRF-Fire (Mandel et al. 2011; Coen et al. 2013): Anderson 13, then Scott and Burgan 40
    static const amrex::Real anderson[13] = {7., 7., 7., 180., 100., 100., 100., 900., 900., 900., 900., 900., 900.};
    static const amrex::Real sh[9] = {100., 100., 100., 100., 180., 100., 180., 100., 100.};
    if (id >= 1 && id <= 13) return anderson[id - 1];
    if (id >= 101 && id <= 109) return 7.;         // GR1-9
    if (id >= 121 && id <= 124) return 7.;         // GS1-4
    if (id >= 141 && id <= 149) return sh[id - 141];   // SH1-9
    if (id >= 161 && id <= 165) return 900.;       // TU1-5
    if (id >= 181 && id <= 189) return 900.;       // TL1-9
    if (id >= 201 && id <= 204) return 900.;       // SB1-4
    return -1.0;
}

Real Params::Weight(int fuel_id) const
{
    if (weight > 0.0) return weight;
    for (int n = 0; n < n_weight_ids; ++n) {
        if (weight_id[n] == fuel_id) return weight_value[n];
    }
    return BurnoutWeight(fuel_id);
}

void Params::Read()
{
    amrex::ParmParse pp("fire.heat_release");
    std::string name = "partition";
    pp.query("model", name);
    if (name != "partition") {
        amrex::Abort("fire.heat_release.model must be partition, got '" + name + "'");
    }
    pp.query("radiant_fraction", radiant_fraction);
    pp.query("ground_fraction", ground_fraction);
    pp.query("air_temperature", air_temperature);
    pp.query("water_yield", water_yield);
    std::vector<amrex::Real> eta;
    if (pp.queryarr("consumed_fraction", eta)) {
        if (eta.size() != kNumClass) {
            amrex::Abort("fire.heat_release.consumed_fraction needs 5 values (1-h, 10-h, 100-h, live herbaceous, live woody)");
        }
        for (int k = 0; k < kNumClass; ++k) {
            if (!(eta[k] >= 0.0 && eta[k] <= 1.0)) amrex::Abort("fire.heat_release.consumed_fraction must be in [0, 1]");
            consumed[k] = eta[k];
        }
    }
    pp.query("weight", weight);
    {
        std::vector<int> ids; std::vector<amrex::Real> vals;
        pp.queryarr("weight_ids", ids); pp.queryarr("weight_values", vals);
        if (ids.size() != vals.size()) amrex::Abort("fire.heat_release.weight_ids and weight_values need the same length");
        if (static_cast<int>(ids.size()) > kMaxWeightIds) amrex::Abort("fire.heat_release.weight_ids: at most 8 ids");
        n_weight_ids = static_cast<int>(ids.size());
        for (int n = 0; n < n_weight_ids; ++n) {
            if (!(vals[n] > 0.0)) amrex::Abort("fire.heat_release.weight_values must be > 0");
            weight_id[n] = ids[n]; weight_value[n] = vals[n];
        }
    }
    pp.query("min_fraction", min_fraction);
    pp.query("transit", transit);

    if (!(radiant_fraction >= 0.0 && radiant_fraction <= 1.0)) {
        amrex::Abort("fire.heat_release.radiant_fraction must be in [0, 1]");
    }
    if (!(ground_fraction >= 0.0 && ground_fraction <= 1.0)) {
        amrex::Abort("fire.heat_release.ground_fraction must be in [0, 1]");
    }
    if (!(radiant_fraction + ground_fraction < 1.0)) {
        amrex::Abort("fire.heat_release.radiant_fraction + ground_fraction must be < 1");
    }
    if (!(air_temperature > 0.0 && air_temperature < kWaterBoilingPoint)) {
        amrex::Abort("fire.heat_release.air_temperature must be in (0, 373.15) [K]");
    }
    if (!(water_yield >= 0.0)) amrex::Abort("fire.heat_release.water_yield must be >= 0");
    if (pp.contains("weight") && !(weight > 0.0)) amrex::Abort("fire.heat_release.weight must be > 0");
    if (!(min_fraction > 0.0 && min_fraction < 0.5)) amrex::Abort("fire.heat_release.min_fraction must be in (0, 0.5)");
}

} // namespace HeatRelease
