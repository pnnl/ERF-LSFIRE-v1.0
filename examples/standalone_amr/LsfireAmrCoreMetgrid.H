/**
 * @file LsfireAmrCoreMetgrid.H
 * @brief LSFIRE AMR driver with metgrid wind, LANDFIRE fuel, and area ignition.
 *
 * Data resolution split:
 *   Wind & terrain  — stored at L0 (met_em) resolution, upsampled to fire level
 *   Fuel & ignition — stored at fire-level resolution (read directly from fine NetCDF)
 *
 * Usage:
 *   LsfireAmrCoreMetgrid amr_fire;
 *   amr_fire.InitData();
 *   amr_fire.Evolve();
 */

#ifndef LSFIRE_AMR_CORE_METGRID_H
#define LSFIRE_AMR_CORE_METGRID_H

#include "Core/LsfireAmrCore.H"
#include "NetCDFUtils.H"

#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>

#include <string>
#include <vector>

#ifdef ERF_USE_NETCDF

class LsfireAmrCoreMetgrid : public LsfireAmrCore
{
public:
    LsfireAmrCoreMetgrid();

    void InitData() override;

protected:
    void AdvanceLevel(int lev, amrex::Real time, amrex::Real dt) override;

    /** Output injected atmospheric wind (x_velocity, y_velocity) at fire level. Called once at
     *  every plotfile output; with the met_em moisture forcing on it also logs the min/mean/max
     *  of the 1-h dead fuel moisture on fire level 0 (collective, as is the plotfile output). */
    void GetExtraPlotVarNames(amrex::Vector<std::string>& names) const override;
    void FillExtraPlotVar(const std::string& name, amrex::MultiFab& mf) const override;

private:
    // -------------------------------------------------------------------------
    // Parameters read from input file
    // -------------------------------------------------------------------------
    std::string m_file_pattern;
    std::string m_start_time;
    bool m_use_linear_interp = false;
    bool m_linear_interp_requested = false;   // metgrid.interp_method = linear (m_use_linear_interp may be
                                              // turned off when the next file is missing)
    bool m_use_wind_height = false;
    amrex::Real m_wind_height = 10.0;         // metgrid.wind_height [m]: height of the met_em level-0 wind
    amrex::Real m_interp_alpha = 0.0;

    std::string m_nc_fuel_file;
    std::string m_nc_ignition_file;
    int  m_ignition_time_index = 0;
    bool m_area_ignition = false;
    bool m_arrival_ignition = false;   // fire.ignition_type = arrival

    // -------------------------------------------------------------------------
    // L0 (met_em) resolution — for wind and terrain
    // -------------------------------------------------------------------------
    int m_data_nx = 0, m_data_ny = 0;

    // Level-0 fields of the current and of the next met_em file (next: linear interpolation only): wind,
    // optional per-cell wind height, and the moisture forcing (see below). When the driver moves to the next
    // file, next becomes current by a swap and only the new next file is read.
    NetCDFUtils::MetgridLevel0 m_met_curr, m_met_next;
    int m_next_loaded_index = -1;                  // met_em index held in m_met_next (-1: none)
    std::vector<amrex::Real> m_terrain_data;

    // Near-surface moisture forcing (metgrid.moisture_forcing): TT [K] and RH [fraction, clipped
    // to [0, 1]] at met_em level 0, current and next sample (interp only), at met_em resolution
    bool m_moisture_forcing = false;       // resolved in InitData (needs the engines)

    // -------------------------------------------------------------------------
    // Fire-level resolution — for fuel and ignition
    // -------------------------------------------------------------------------
    int m_fire_nx = 0, m_fire_ny = 0;

    std::vector<int> m_fuel_data;       // FBFM40 at fire level
    std::vector<int> m_ignition_raw;    // ignition mask at fire level (raw array)
    bool             m_area_ignition_applied = false;

    // -------------------------------------------------------------------------
    // Fire-level MultiFabs (rebuilt when BoxArray changes after regrid)
    // -------------------------------------------------------------------------
    std::vector<amrex::MultiFab> m_wind_u_level, m_wind_v_level, m_wind_h_level, m_terrain_level;
    std::vector<amrex::MultiFab> m_T_level, m_rh_level;   // moisture forcing (m_moisture_forcing only)
    std::vector<amrex::iMultiFab> m_fuel_map_level;
    std::vector<amrex::BoxArray> m_level_ba_cached;
    std::vector<amrex::DistributionMapping> m_level_dm_cached;

    // -------------------------------------------------------------------------
    // Metgrid time tracking
    // -------------------------------------------------------------------------
    int         m_metgrid_index     = 0;
    amrex::Real m_next_metgrid_time = 0.0;
    amrex::Real m_metgrid_dt  = 3600.0;

    // -------------------------------------------------------------------------
    // Private helpers
    // -------------------------------------------------------------------------
    void LoadMetgridParams();

    /** Load fuel (at fire level) and terrain (at L0 level).
     *  @param ba_fire  BoxArray for the fire level
     *  @param dm_fire  DistributionMapping for the fire level
     */
    void LoadStaticData(const amrex::BoxArray& ba_fire,
                        const amrex::DistributionMapping& dm_fire);

    void LoadMetgridWind(amrex::Real time);

    /** Read one met_em file (one open, one broadcast) into dst. A missing or unreadable TT/RH or WIND_HEIGHT
     *  aborts on every rank; for the current file (next = false) so does a missing wind. Returns false only for
     *  the next file when it cannot be opened or its wind cannot be read (the caller turns interpolation off). */
    bool ReadMetgridSample(const std::string& met_file, bool next, NetCDFUtils::MetgridLevel0& dst) const;

    /** Hand the level's moisture forcing (m_T_level, m_rh_level; no rain) to its engine. */
    void PassMoistureForcing(int lev);

    /** Build or rebuild fire-level MultiFabs from raw arrays.
     *  Wind/terrain (and TT/RH with the moisture forcing): nearest-neighbor upsample from the
     *  met_em grid (ic = i/rr).
     *  Fuel:         direct copy (already at fire-level resolution).
     */
    void FillLevelMultiFabs(int lev);
    void ApplyIgnition(amrex::Real time);
};

#else // !ERF_USE_NETCDF

class LsfireAmrCoreMetgrid : public LsfireAmrCore {
public:
    LsfireAmrCoreMetgrid() {
        amrex::Abort("LsfireAmrCoreMetgrid requires ERF_USE_NETCDF");
    }
};

#endif // ERF_USE_NETCDF

#endif // LSFIRE_AMR_CORE_METGRID_H
