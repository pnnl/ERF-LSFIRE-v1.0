// Wind at 20 ft and at midflame height. Host parts: Params::Read and the roughness table;
// see WindAdjustment.H.

#include "Physics/WindAdjustment.H"

#include <AMReX.H>
#include <AMReX_ParmParse.H>

#include <cmath>
#include <fstream>
#include <sstream>

namespace WindAdjustment {

void Params::Read ()
{
    amrex::ParmParse pp("fire.wind");
    pp.query("scale", scale);
    // Guard G5: a negative multiplier would reverse the midflame wind.
    if (scale < amrex::Real(0)) { amrex::Abort("fire.wind.scale must be >= 0"); }
}

void TableParams::Read ()
{
    amrex::ParmParse pp("fire.wind");
    pp.query("z0_table", z0_table);
}

namespace {

//! One row of the built-in table: fuel model codes first..last, roughness length z0 [m].
struct RoughnessRow { int first, last; amrex::Real z0; };

//! Summer SFZ0 of the WRF v4 MODIFIED_IGBP_MODIS_NOAH land-cover table (LANDUSE.TBL;
//! Skamarock et al. 2019) assigned to the fuel-model groups of Scott and Burgan 2005 (RMRS-GTR-153) and the
//! Anderson 1982 models by the matching land cover.
constexpr RoughnessRow kDefaultRoughness[] = {
    {101, 109, 0.12},     // GR grass                    10 Grasslands 12 cm
    {121, 124, 0.15},     // GS grass-shrub               9 Savannas 15 cm
    {141, 149, 0.05},     // SH shrub                     6 Closed Shrublands 5 cm
    {161, 165, 0.50},     // TU timber-understory       1-5 Forests 50 cm
    {181, 189, 0.50},     // TL timber litter           1-5 Forests 50 cm
    {201, 204, 0.05},     // SB slash-blowdown            8 Woody Savannas 5 cm
    {1, 3, 0.12},         // Anderson grass              10 Grasslands
    {4, 7, 0.05},         // Anderson shrub               6 Closed Shrublands
    {8, 10, 0.50},        // Anderson timber                Forests
    {11, 13, 0.05},       // Anderson slash               8 Woody Savannas
    {91, 91, 0.80},       // NB urban                    13 Urban and Built-Up 80 cm
    {92, 92, 0.001},      // NB snow/ice                 15 Snow and Ice 0.1 cm
    {93, 93, 0.15},       // NB agriculture              12 Croplands 15 cm
    {98, 98, 0.0001},     // NB water                    17 Water 0.01 cm
    {99, 99, 0.01},       // NB barren                   16 Barren 1 cm
};

std::string Trim (const std::string& s)
{
    const auto b = s.find_first_not_of(" \t\r");
    if (b == std::string::npos) { return ""; }
    const auto e = s.find_last_not_of(" \t\r");
    return s.substr(b, e - b + 1);
}

} // namespace

RoughnessTable DefaultRoughnessTable (int table_size)
{
    RoughnessTable t;
    t.z0.assign(table_size, kNoRoughness);
    t.source = "built-in";
    for (const auto& r : kDefaultRoughness) {
        for (int code = r.first; code <= r.last && code < table_size; ++code) { t.z0[code] = r.z0; }
    }
    return t;
}

RoughnessTable LoadRoughnessTable (const std::string& path, int table_size)
{
    std::ifstream in(path);
    if (!in) { amrex::Abort("LSFIRE: cannot open fire.wind.z0_table '" + path + "'"); }
    RoughnessTable t;
    t.z0.assign(table_size, kNoRoughness);
    t.source = path;
    std::string line;
    int lineno = 0;
    bool first_data = true;
    auto fail = [&] (const std::string& why) {
        amrex::Abort("LSFIRE: fire.wind.z0_table '" + path + "' line " + std::to_string(lineno) + ": " + why);
    };
    while (std::getline(in, line)) {
        ++lineno;
        const std::string s = Trim(line);
        if (s.empty() || s[0] == '#') { continue; }
        const auto comma = s.find(',');
        if (comma == std::string::npos) { fail("expected two columns fuel_model,z0_m"); }
        const std::string a = Trim(s.substr(0, comma)), b = Trim(s.substr(comma + 1));
        if (first_data && a == "fuel_model") {           // optional header line
            if (b != "z0_m") { fail("header must be fuel_model,z0_m"); }
            first_data = false;
            continue;
        }
        first_data = false;
        std::size_t na = 0, nb = 0;
        long code = 0;
        double z0 = 0.0;
        try {
            code = std::stol(a, &na);
            z0 = std::stod(b, &nb);
        } catch (...) {
            fail("cannot parse '" + s + "'");
        }
        if (na != a.size() || nb != b.size()) { fail("cannot parse '" + s + "'"); }
        if (code < 0 || code >= table_size) {
            fail("fuel model code " + std::to_string(code) + " outside 0-" + std::to_string(table_size - 1));
        }
        // Guard G6: z0 > 0 and finite (it is a divisor inside the logarithms); one row per code.
        if (!std::isfinite(z0) || !NumericHelpers::IsPositive(static_cast<amrex::Real>(z0))) {
            fail("z0 of fuel model " + std::to_string(code) + " must be > 0, got " + b);
        }
        if (NumericHelpers::IsPositive(t.z0[code])) { fail("fuel model code " + std::to_string(code) + " appears twice"); }
        t.z0[code] = static_cast<amrex::Real>(z0);
    }
    return t;
}

RoughnessTable MakeRoughnessTable (const TableParams& p, int table_size)
{
    return p.z0_table.empty() ? DefaultRoughnessTable(table_size) : LoadRoughnessTable(p.z0_table, table_size);
}

} // namespace WindAdjustment
