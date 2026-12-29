// LSFIRE::FireEngine: owns one Core::CoreEngine.

#include "LSFIRE_API.H"
#include <sstream>
#include "Core/CoreEngine.H"

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_iMultiFab.H>
#include <cmath>

namespace LSFIRE {

namespace {

//! Default decomposition when the caller gives no BoxArray.
constexpr int kDefaultMaxGridSize = 64;

} // namespace

FireEngine::FireEngine()
    : m_engine(nullptr)
    , m_initialized(false)
{
}

FireEngine::~FireEngine()
{
    delete m_engine;
    m_engine = nullptr;
}

#define LSFIRE_REQUIRE_INIT(name) \
    if (!m_initialized) { amrex::Abort("FireEngine::" name "() called before Initialize()"); }

void FireEngine::Initialize(const amrex::Geometry& geom, const Config& config,
                            const amrex::BoxArray* ba_in,
                            const amrex::DistributionMapping* dm_in)
{
    using namespace amrex;
    if (m_initialized) { Abort("FireEngine::Initialize() called twice!"); }
    if ((ba_in == nullptr) != (dm_in == nullptr)) {
        Abort("FireEngine::Initialize(): give both BoxArray and DistributionMapping, or neither");
    }
    m_config = config;
    m_geom = geom;

    BoxArray ba;
    DistributionMapping dm;
    if (ba_in != nullptr) {
        ba = *ba_in;
        dm = *dm_in;
    } else {
        ba = BoxArray(geom.Domain());
        ba.maxSize(IntVect(AMREX_D_DECL(kDefaultMaxGridSize, kDefaultMaxGridSize, geom.Domain().length(2))));
        dm = DistributionMapping(ba);
    }
    m_engine = new Core::CoreEngine(geom, ba, dm, config);
    m_initialized = true;

    if (ParallelDescriptor::IOProcessor()) {
        Print() << "LSFIRE FireEngine (CoreEngine) initialized:\n"
                << "  Domain: " << geom.Domain() << "\n"
                << "  Cell size: " << geom.CellSize()[0] << " m\n"
                << "  Fuel: " << config.fuel_model_source
                << (config.fuel_model_source == "uniform" ? " " + std::to_string(config.uniform_fuel_id) : std::string())
                << "\n"
                << "  Wind mode: " << (config.use_constant_wind ? "constant" : "atmospheric") << "\n";
        if (config.use_constant_wind) {
            Print() << "  Wind: (" << config.wind_u << ", " << config.wind_v << ") m/s at " << config.wind_height << " m\n";
        }
    }
}

void FireEngine::SetIgnition(amrex::Real x, amrex::Real y, amrex::Real radius, amrex::Real time)
{
    LSFIRE_REQUIRE_INIT("SetIgnition");
    m_engine->SetIgnition(x, y, radius, time);
    if (amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Print() << "Ignition at (" << x << ", " << y << ") m, radius = " << radius << " m"
                       << (radius > 0.0 ? " (cells whose centre is within the radius)" : " (the cell containing the point)")
                       << ", time = " << time << " s\n";
    }
}

void FireEngine::SetAreaIgnition(const amrex::iMultiFab* ignition_mask)
{
    LSFIRE_REQUIRE_INIT("SetAreaIgnition");
    if (ignition_mask == nullptr) { amrex::Abort("FireEngine::SetAreaIgnition(): null mask"); }
    m_engine->SetAreaIgnition(*ignition_mask);
}

void FireEngine::UpdateAtmosphericData(const amrex::MultiFab* wind_u,
                                       const amrex::MultiFab* wind_v,
                                       const amrex::MultiFab* terrain,
                                       const amrex::iMultiFab* fuel_map,
                                       const amrex::MultiFab* wind_height)
{
    LSFIRE_REQUIRE_INIT("UpdateAtmosphericData");
    m_engine->UpdateAtmosphericData(wind_u, wind_v, terrain, fuel_map, wind_height);
}

void FireEngine::AdvanceInterval(amrex::Real fire_dt)
{
    LSFIRE_REQUIRE_INIT("AdvanceInterval");
    m_engine->AdvanceInterval(fire_dt);
}

void FireEngine::GetPhiField(amrex::MultiFab& phi) const
{
    LSFIRE_REQUIRE_INIT("GetPhiField");
    phi.ParallelCopy(m_engine->Phi(), 0, 0, 1, 0, 0, m_geom.periodicity());
}

void FireEngine::GetHeatFlux(amrex::MultiFab& heat_flux) const
{
    LSFIRE_REQUIRE_INIT("GetHeatFlux");
    m_engine->GetHeatFlux(heat_flux);      // mean over the last flux interval [W/m^2]
}

void FireEngine::GetMoistureFlux(amrex::MultiFab& moisture_flux) const
{
    LSFIRE_REQUIRE_INIT("GetMoistureFlux");
    m_engine->GetMoistureFlux(moisture_flux);   // [kg/m^2/s]
}

void FireEngine::SetMoistureForcing(const amrex::MultiFab& T, const amrex::MultiFab& rh, const amrex::MultiFab* rain)
{
    LSFIRE_REQUIRE_INIT("SetMoistureForcing");
    m_engine->SetMoistureForcing(T, rh, rain);
}

bool FireEngine::FuelMoistureModelEnabled() const
{
    return m_initialized && m_engine->MoistureModelEnabled();
}

amrex::Real FireEngine::GetFireArea() const
{
    LSFIRE_REQUIRE_INIT("GetFireArea");
    return m_engine->BurnedArea();
}

int FireEngine::GetNarrowBandSize() const
{
    LSFIRE_REQUIRE_INIT("GetNarrowBandSize");
    return static_cast<int>(m_engine->BandSize());
}

std::vector<std::pair<int,int>> FireEngine::GetNarrowBandCells() const
{
    LSFIRE_REQUIRE_INIT("GetNarrowBandCells");
    return m_engine->BandCells();
}

std::vector<std::string> FireEngine::GetPlotVarNames()
{
    std::vector<std::string> names = {"fire_phi", "fire_heat_flux", "fire_moisture_flux", "fire_vel_u", "fire_vel_v",
                                      "fire_tagged", "fire_fuel_frac", "fire_flin", "fire_ws20", "fire_ignition_time"};
    return names;
}

void FireEngine::FillPlotVar(const std::string& name, amrex::MultiFab& mf) const
{
    LSFIRE_REQUIRE_INIT("FillPlotVar");
    using amrex::Real;
    const amrex::Periodicity per = m_geom.periodicity();
    const Core::CoreEngine& e = *m_engine;
    // Copy component comp of src (engine layout) into mf, masked: cells where keep(i,j,k) is false get `other`.
    auto copy_masked = [&] (const amrex::MultiFab& src, int comp, int mode, Real other) {
        // mode 0: all cells; 1: unburned band cells (the front)
        amrex::MultiFab tmp(src.boxArray(), src.DistributionMap(), 1, 0);
        for (amrex::MFIter mfi(tmp); mfi.isValid(); ++mfi) {
            auto const& s = src.const_array(mfi);
            auto const& d = tmp.array(mfi);
            auto const& bd = e.Band().const_array(mfi);
            auto const& ph = e.Phi().const_array(mfi);
            amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                bool keep = true;
                if (mode == 1) { keep = LevelSet::InBand(bd(i, j, k)) && LevelSet::IsUnburned(ph(i, j, k)); }
                d(i, j, k) = keep ? s(i, j, k, comp) : other;
            });
        }
        mf.setVal(other);
        mf.ParallelCopy(tmp, 0, 0, 1, 0, 0, per);
    };

    if (name == "fire_phi") {
        GetPhiField(mf);
    } else if (name == "fire_heat_flux") {
        GetHeatFlux(mf);
    } else if (name == "fire_moisture_flux") {
        GetMoistureFlux(mf);
    } else if (name == "fire_vel_u") {
        copy_masked(e.Velocity(), 0, 0, 0.0);
    } else if (name == "fire_vel_v") {
        copy_masked(e.Velocity(), 1, 0, 0.0);
    } else if (name == "fire_tagged") {
        // Narrow band mask (1 in the band)
        amrex::MultiFab tmp(e.Band().boxArray(), e.Band().DistributionMap(), 1, 0);
        for (amrex::MFIter mfi(tmp); mfi.isValid(); ++mfi) {
            auto const& bd = e.Band().const_array(mfi);
            auto const& d = tmp.array(mfi);
            amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                d(i, j, k) = LevelSet::InBand(bd(i, j, k)) ? Real(1) : Real(0);
            });
        }
        mf.setVal(0.0);
        mf.ParallelCopy(tmp, 0, 0, 1, 0, 0, per);
    } else if (name == "fire_fuel_frac") {
        // Fraction of the surface fuel left (1 unburned, HeatRelease F(a) while burning, 0 when released)
        copy_masked(e.BurnState(), Core::kFracLeft, 0, 1.0);
    } else if (name == "fire_ignition_time") {
        // Ignition time [s] of burned cells, -1 elsewhere
        copy_masked(e.BurnState(), Core::kTign, 0, -1.0);
    } else if (name == "fire_flin") {
        // Fireline intensity I_psi [kW/m] at the front (unburned band cells), 0 elsewhere
        copy_masked(e.Front(), Core::kFlinPsi, 1, 0.0);
    } else if (name == "fire_ws20") {
        // 20-ft wind speed [mi/h] used at the front (unburned band cells), 0 elsewhere
        copy_masked(e.Front(), Core::kWs20Mph, 1, 0.0);
    } else if (name == "fire_fmc_1h" || name == "fire_fmc_10h" || name == "fire_fmc_100h") {
        // Dead fuel moisture [-] (fire.moisture.model = timelag; zero otherwise)
        mf.setVal(0.0);
        if (e.MoistureModelEnabled()) {
            const int c = (name == "fire_fmc_1h") ? FuelMoisture::k1h
                        : (name == "fire_fmc_10h") ? FuelMoisture::k10h : FuelMoisture::k100h;
            mf.ParallelCopy(e.DeadMoisture(), c, 0, 1, 0, 0, per);
        }
    } else if (name == "fire_barrier") {
        // Barrier face states: code(lower x-face) + 4 code(lower y-face), each 0 none, 1 inactive,
        // 2 blocking, 3 breached; zero with barriers off. Not in the default list (GetPlotVarNames).
        e.FillBarrierPlot(mf);
    } else {
        amrex::Abort("FireEngine::FillPlotVar(): unknown variable name: " + name);
    }
}

void FireEngine::Regrid(const amrex::BoxArray& new_ba, const amrex::DistributionMapping& new_dm)
{
    LSFIRE_REQUIRE_INIT("Regrid");
    m_engine->Regrid(new_ba, new_dm);
}

void FireEngine::SetFireLevel(int lev)
{
    LSFIRE_REQUIRE_INIT("SetFireLevel");
    m_engine->SetFireLevel(lev);
}

bool FireEngine::BarriersEnabled() const { return m_initialized && m_engine->BarriersEnabled(); }

std::string FireEngine::BarrierSummary() const
{
    return m_initialized ? m_engine->BarrierSummary() : std::string();
}

void FireEngine::WriteBarrierReport(const std::string& path) const
{
    if (m_initialized) { m_engine->WriteBarrierReport(path); }
}

bool FireEngine::ArrivalReplayEnabled() const { return m_initialized && m_engine->ArrivalReplayEnabled(); }
bool FireEngine::InArrivalReplay(amrex::Real t) const { return m_initialized && m_engine->InArrivalReplay(t); }
std::string FireEngine::ArrivalReplaySummary() const
{
    return m_initialized ? m_engine->ArrivalReplaySummary() : std::string();
}

#undef LSFIRE_REQUIRE_INIT

} // namespace LSFIRE
