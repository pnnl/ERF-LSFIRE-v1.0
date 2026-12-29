// Surface fuel models. See SurfaceFuel.H.

#include "Physics/SurfaceFuel.H"
#include "Physics/NumericHelpers.H"

#include <AMReX.H>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

namespace SurfaceFuel {

using amrex::Real;
using NumericHelpers::CapAt;
using NumericHelpers::IsPositive;
using NumericHelpers::RatioOrZero;

namespace {

// Number of columns of the fuel model file.
constexpr int kNumColumns = 15;
// Valid fuel model numbers.
constexpr int kMinId = 0;
constexpr int kMaxId = 303;

// SAV subclass for the net-load weighting factor g_ij (Andrews 2018 Table 6a;
// Albini 1976 p. 15): sigma >= 1200, 1200 > sigma >= 192, 192 > sigma >= 96,
// 96 > sigma >= 48, 48 > sigma >= 16, 16 > sigma. Returns 0-5; subclass 5
// (sigma < 16) gets g_ij = 0.
constexpr int kNoNetLoadSubclass = 5;
int SavSubclass (Real sigma)
{
    if (sigma >= Real(1200)) { return 0; }
    if (sigma >= Real(192))  { return 1; }
    if (sigma >= Real(96))   { return 2; }
    if (sigma >= Real(48))   { return 3; }
    if (sigma >= Real(16))   { return 4; }
    return kNoNetLoadSubclass;
}

std::string Trim (const std::string& s)
{
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) { return std::string(); }
    const auto e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

bool ParseReal (const std::string& field, Real& value)
{
    const std::string t = Trim(field);
    if (t.empty()) { return false; }
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(t.c_str(), &end);
    if (end != t.c_str() + t.size() || errno == ERANGE || !std::isfinite(v)) { return false; }
    value = static_cast<Real>(v);
    return true;
}

bool ParseInt (const std::string& field, int& value)
{
    const std::string t = Trim(field);
    if (t.empty()) { return false; }
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(t.c_str(), &end, 10);
    if (end != t.c_str() + t.size() || errno == ERANGE) { return false; }
    value = static_cast<int>(v);
    return true;
}

} // namespace

bool ParseBool (const std::string& field, bool& value)
{
    std::string t = Trim(field);
    std::transform(t.begin(), t.end(), t.begin(), [](unsigned char c) { return std::tolower(c); });
    if (t == ".true."  || t == "true"  || t == "1") { value = true;  return true; }
    if (t == ".false." || t == "false" || t == "0") { value = false; return true; }
    return false;
}

bool ParseRecordLine (const std::string& line, FuelModelRecord& rec, std::string& error)
{
    std::vector<std::string> f;
    {
        std::stringstream ss(line);
        std::string item;
        while (std::getline(ss, item, ',')) { f.push_back(item); }
        if (!line.empty() && line.back() == ',') { f.emplace_back(); }
    }
    if (static_cast<int>(f.size()) != kNumColumns) {
        error = "expected " + std::to_string(kNumColumns) + " comma-separated fields, found "
              + std::to_string(f.size());
        return false;
    }

    FuelModelRecord r;
    if (!ParseInt(f[0], r.id)) { error = "field 1 (id) is not an integer: '" + Trim(f[0]) + "'"; return false; }
    if (r.id < kMinId || r.id > kMaxId) {
        error = "field 1 (id) out of range " + std::to_string(kMinId) + "-" + std::to_string(kMaxId)
              + ": " + std::to_string(r.id);
        return false;
    }
    r.name = Trim(f[1]);
    if (!ParseBool(f[2], r.dynamic)) {
        error = "field 3 (dynamic) is not a boolean (.TRUE./.FALSE./true/false/1/0): '" + Trim(f[2]) + "'";
        return false;
    }
    const char* const names[kNumColumns] = {
        "id", "name", "dynamic", "w_1h", "w_10h", "w_100h", "w_lh", "w_lw",
        "sigma_1h", "sigma_lh", "sigma_lw", "depth", "mx_dead", "heat_content", "burnout_time"};
    Real* dst[kNumColumns] = {nullptr, nullptr, nullptr, &r.w_1h, &r.w_10h, &r.w_100h, &r.w_lh, &r.w_lw,
                              &r.sigma_1h, &r.sigma_lh, &r.sigma_lw, &r.depth, &r.mx_dead,
                              &r.heat_content, &r.burnout_time};
    for (int c = 3; c < kNumColumns; ++c) {
        if (!ParseReal(f[c], *dst[c])) {
            error = "field " + std::to_string(c + 1) + " (" + names[c] + ") is not a number: '" + Trim(f[c]) + "'";
            return false;
        }
    }

    // Guards on physically meaningless values.
    const Real loads[5] = {r.w_1h, r.w_10h, r.w_100h, r.w_lh, r.w_lw};
    for (int c = 0; c < 5; ++c) {
        if (loads[c] < Real(0)) {
            error = std::string("field ") + std::to_string(c + 4) + " (" + names[c + 3] + ") is negative";
            return false;
        }
    }
    if (r.burnout_time < Real(0)) { error = "field 15 (burnout_time) is negative"; return false; }
    const Real total = r.w_1h + r.w_10h + r.w_100h + r.w_lh + r.w_lw;
    if (IsPositive(total)) {
        // A burnable model needs these to be positive (divisions in the fuel bed and spread terms).
        if (!IsPositive(r.depth))        { error = "field 12 (depth) must be > 0 for a model with load";        return false; }
        if (!IsPositive(r.mx_dead))      { error = "field 13 (mx_dead) must be > 0 for a model with load";      return false; }
        if (!IsPositive(r.heat_content)) { error = "field 14 (heat_content) must be > 0 for a model with load"; return false; }
        // SAV of a class with load must be positive (A_ij, exp(-138/sigma)). SAV of an empty class is ignored.
        if (IsPositive(r.w_1h) && !IsPositive(r.sigma_1h)) { error = "field 9 (sigma_1h) must be > 0 when w_1h > 0"; return false; }
        if (IsPositive(r.w_lh) && !IsPositive(r.sigma_lh)) { error = "field 10 (sigma_lh) must be > 0 when w_lh > 0"; return false; }
        if (IsPositive(r.w_lw) && !IsPositive(r.sigma_lw)) { error = "field 11 (sigma_lw) must be > 0 when w_lw > 0"; return false; }
    }
    rec = r;
    return true;
}

FuelBed BuildFuelBedWithTransfer (const FuelModelRecord& rec, Real T_in)
{
    using namespace Constants;
    FuelBed bed;
    bed.depth = rec.depth;
    bed.burnout_time = rec.burnout_time;

    // 1. Dynamic transfer (Andrews 2018 4.6.2; Scott & Burgan 2005 p. 4-6). Static models: T = 0.
    const Real T = rec.dynamic ? NumericHelpers::Clip01(T_in) : Real(0);

    // 2. Classes after the transfer; the dead herbaceous class takes sigma_lh.
    bed.w0[kP1h]        = rec.w_1h;
    bed.w0[kP10h]       = rec.w_10h;
    bed.w0[kP100h]      = rec.w_100h;
    bed.w0[kPDeadHerb]  = T * rec.w_lh;
    bed.w0[kPLiveHerb]  = (Real(1) - T) * rec.w_lh;
    bed.w0[kPLiveWoody] = rec.w_lw;
    const Real sig_in[kNumParticle] = {rec.sigma_1h, sigma_10h, sigma_100h, rec.sigma_lh, rec.sigma_lh, rec.sigma_lw};

    bool present[kNumParticle];
    Real w0_total = 0;
    for (int j = 0; j < kNumParticle; ++j) {
        present[j] = IsPositive(bed.w0[j]);           // zero-load classes take no part
        bed.sigma_ij[j] = present[j] ? sig_in[j] : Real(0);
        w0_total += bed.w0[j];
    }

    // Exported 5-class loads: dead herbaceous added to 1-h.
    bed.w_load[k1h]        = bed.w0[kP1h] + bed.w0[kPDeadHerb];
    bed.w_load[k10h]       = bed.w0[kP10h];
    bed.w_load[k100h]      = bed.w0[kP100h];
    bed.w_load[kLiveHerb]  = bed.w0[kPLiveHerb];
    bed.w_load[kLiveWoody] = bed.w0[kPLiveWoody];

    // 8. Non-burnable: total load 0.
    bed.burnable = IsPositive(w0_total);
    if (!bed.burnable) { return bed; }

    // 4. Weighting factors (Andrews 2018 Table 6a, eq. 53-57).
    Real A_ij[kNumParticle];
    Real A_i[kNumCategory] = {0, 0};
    for (int j = 0; j < kNumParticle; ++j) {
        A_ij[j] = present[j] ? bed.sigma_ij[j] * bed.w0[j] / rho_p : Real(0);   // eq. 53
        A_i[CategoryOf(j)] += A_ij[j];                                          // eq. 54
    }
    const Real A_T = A_i[kDead] + A_i[kLive];                                   // eq. 55
    for (int i = 0; i < kNumCategory; ++i) {
        bed.has_category[i] = IsPositive(A_i[i]);
        bed.f_i[i] = RatioOrZero(A_i[i], A_T);                                  // eq. 57
    }
    for (int j = 0; j < kNumParticle; ++j) {
        bed.f_ij[j] = RatioOrZero(A_ij[j], A_i[CategoryOf(j)]);                 // eq. 56
    }
    // g_ij: sum of f_ik over classes k of the same category and SAV subclass; 0 for sigma < 16.
    for (int j = 0; j < kNumParticle; ++j) {
        if (!present[j]) { continue; }
        const int sub = SavSubclass(bed.sigma_ij[j]);
        if (sub == kNoNetLoadSubclass) { continue; }
        Real g = 0;
        for (int k = 0; k < kNumParticle; ++k) {
            if (present[k] && CategoryOf(k) == CategoryOf(j) && SavSubclass(bed.sigma_ij[k]) == sub) {
                g += bed.f_ij[k];
            }
        }
        bed.g_ij[j] = g;
    }

    // 5. Characteristic values (Andrews 2018 Table 6b).
    Real sigma_i[kNumCategory] = {0, 0};
    Real S_e_i[kNumCategory] = {0, 0};
    for (int j = 0; j < kNumParticle; ++j) {
        const int i = CategoryOf(j);
        bed.w_n_i[i] += bed.g_ij[j] * bed.w0[j] * (Real(1) - S_T);   // net load w_n,i
        sigma_i[i]   += bed.f_ij[j] * bed.sigma_ij[j];                // eq. 72
        bed.h_i[i]   += bed.f_ij[j] * rec.heat_content;               // eq. 61
        S_e_i[i]     += bed.f_ij[j] * S_e;                            // eq. 63
        bed.eps_ij[j] = present[j] ? std::exp(Real(-138) / bed.sigma_ij[j]) : Real(0);  // eq. 77
    }
    bed.sigma = bed.f_i[kDead] * sigma_i[kDead] + bed.f_i[kLive] * sigma_i[kLive];   // eq. 71
    for (int i = 0; i < kNumCategory; ++i) {
        // eq. 62, max = 1; an absent category has S_e,i = 0 and no net load: eta_s,i left 0.
        bed.eta_s_i[i] = bed.has_category[i]
                       ? CapAt(Real(0.174) * std::pow(S_e_i[i], Real(-0.19)), Real(1)) : Real(0);
    }
    bed.bulk_density     = w0_total / bed.depth;                       // eq. 74 (depth > 0 checked at parse)
    bed.beta             = bed.bulk_density / rho_p;                   // eq. 73
    bed.beta_op          = Real(3.348) * std::pow(bed.sigma, Real(-0.8189));   // eq. 69
    bed.relative_packing = bed.beta / bed.beta_op;

    // 6. Dead-to-live load ratio W' (Andrews 2018 Table 6a; Albini 1976 p. 16).
    if (bed.has_category[kLive]) {
        Real num = 0, den = 0;
        for (int j = 0; j < kNumParticle; ++j) {
            if (!present[j]) { continue; }
            if (CategoryOf(j) == kDead) { num += bed.w0[j] * std::exp(Real(-138) / bed.sigma_ij[j]); }
            else                        { den += bed.w0[j] * std::exp(Real(-500) / bed.sigma_ij[j]); }
        }
        bed.W_prime = RatioOrZero(num, den);
    }

    // 7. Residence time t_r = 384 / sigma [min] (Anderson 1969; Andrews 2018 4.2).
    bed.residence_time = Real(384) / bed.sigma;

    bed.mx_dead = rec.mx_dead / Real(100);   // percent -> fraction

    // Further moisture-independent terms of the surface spread (Andrews 2018 Table 6b-6c).
    const Real sigma15 = std::pow(bed.sigma, Real(1.5));
    const Real gamma_max = sigma15 / (Real(495) + Real(0.0594) * sigma15);                 // eq. 68
    const Real A = Real(133) * std::pow(bed.sigma, Real(-0.7913));                         // Albini 1976 p. 15
    bed.gamma_prime = gamma_max * std::pow(bed.relative_packing, A)
                    * std::exp(A * (Real(1) - bed.relative_packing));                      // eq. 67
    bed.xi = std::exp((Real(0.792) + Real(0.681) * std::sqrt(bed.sigma)) * (bed.beta + Real(0.1)))
           / (Real(192) + Real(0.2595) * bed.sigma);                                       // eq. 76
    bed.wind_C = Real(7.47) * std::exp(Real(-0.133) * std::pow(bed.sigma, Real(0.55)));   // eq. 82
    bed.wind_B = Real(0.02526) * std::pow(bed.sigma, Real(0.54));                          // eq. 83
    bed.wind_E = Real(0.715) * std::exp(Real(-3.59e-4) * bed.sigma);                       // eq. 84
    bed.slope_coef = Real(5.275) * std::pow(bed.beta, Real(-0.3));                         // eq. 80
    return bed;
}

FuelBed BuildFuelBed (const FuelModelRecord& rec, Real m_lh)
{
    return BuildFuelBedWithTransfer(rec, DynamicTransferFraction(m_lh));
}

void Catalog::LoadCsv (const std::string& path)
{
    std::ifstream in(path);
    if (!in) { amrex::Abort("SurfaceFuel::Catalog::LoadCsv: cannot open " + path); }
    std::map<int, FuelModelRecord> records;
    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        const std::string t = Trim(line);
        if (t.empty() || t[0] == '#') { continue; }
        FuelModelRecord rec;
        std::string err;
        if (!ParseRecordLine(t, rec, err)) {
            amrex::Abort("SurfaceFuel::Catalog::LoadCsv: " + path + ":" + std::to_string(lineno)
                         + ": malformed line: " + err);
        }
        if (records.count(rec.id) != 0) {
            amrex::Abort("SurfaceFuel::Catalog::LoadCsv: " + path + ":" + std::to_string(lineno)
                         + ": duplicate fuel model id " + std::to_string(rec.id));
        }
        records[rec.id] = rec;
    }
    m_records = std::move(records);
}

bool Catalog::Has (int id) const { return m_records.count(id) != 0; }

const FuelModelRecord& Catalog::Record (int id) const
{
    auto it = m_records.find(id);
    if (it == m_records.end()) {
        amrex::Abort("SurfaceFuel::Catalog::Record: unknown fuel model id " + std::to_string(id));
    }
    return it->second;
}

FuelBed Catalog::Bed (int id, Real m_lh) const
{
    return BuildFuelBed(Record(id), m_lh);
}

} // namespace SurfaceFuel
