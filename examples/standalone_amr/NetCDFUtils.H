/**
 * @file NetCDFUtils.H
 * @brief NetCDF readers of the standalone driver: met_em files (WRF metgrid output: wind, its height,
 * temperature, relative humidity, terrain), LANDFIRE fuel maps and ignition masks.
 */

#ifndef NETCDF_UTILS_H
#define NETCDF_UTILS_H

#include <AMReX.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_Print.H>
#include <string>
#include <vector>
#include <ctime>

#ifdef ERF_USE_NETCDF
#include <netcdf.h>

namespace NetCDFUtils {

/** Level-0 fields of one met_em file (each nx * ny, row-major [ny][nx]; empty when not requested). */
struct MetgridLevel0 {
    std::vector<amrex::Real> u, v;    // UU, VV [m/s] unstaggered to cell centres
    std::vector<amrex::Real> h;       // WIND_HEIGHT [m] (with_height)
    std::vector<amrex::Real> T, rh;   // TT [K], RH as a fraction clipped to [0, 1] (with_moisture)
};

/** Status of read_metgrid_level0 (the same on every rank). */
enum MetgridReadStatus { kMetgridOk = 0, kMetgridOpenFailed = 1, kMetgridMissing = 2, kMetgridUnreadable = 3 };
struct MetgridReadResult {
    int status = kMetgridOk;
    std::string variable;             // the variable that is missing or cannot be read
    bool ok() const { return status == kMetgridOk; }
};

/**
 * @brief Read level 0 (time 0) of UU, VV and, when requested, WIND_HEIGHT, TT and RH from one met_em file.
 *
 * The I/O processor opens the file once, reads the variables in that order (stopping at the first one that is
 * missing or unreadable), unstaggers UU/VV to the cell centres, converts RH [%] to a fraction clipped to
 * [0, 1], closes the file and broadcasts the status and all fields in one packed message. Collective: every
 * rank returns the same status and, on success, the same arrays. The caller decides what a failure means.
 */
MetgridReadResult read_metgrid_level0(const std::string& filename, int nx, int ny,
                                      bool with_height, bool with_moisture, MetgridLevel0& out);

/**
 * @brief Read terrain height (HGT) from met_em file
 *
 * Reads HGT (terrain height above sea level) from WRF met_em file.
 *
 * @param filename Path to met_em.d01.*.nc file
 * @param nx Domain size in x
 * @param ny Domain size in y
 * @param data Output array [ny][nx] (row-major, pre-allocated)
 * @return true if successful
 */
bool read_metgrid_terrain(const std::string& filename,
                          int nx, int ny,
                          amrex::Real* data);

/**
 * @brief Read LANDFIRE fuel data from NetCDF file
 *
 * Reads FBFM40 (Fire Behavior Fuel Model 40) from LANDFIRE NetCDF file.
 *
 * @param filename Path to LANDFIRE NetCDF file
 * @param nx Domain size in x
 * @param ny Domain size in y
 * @param fuel_data Output array [ny][nx] (row-major, pre-allocated)
 * @return true if successful
 */
bool read_landfire_fuel(const std::string& filename,
                        int nx, int ny,
                        int* fuel_data);

/**
 * @brief Read ignition mask from NetCDF file
 *
 * Reads binary ignition mask (0=unignited, 1=ignited) from NetCDF.
 *
 * @param filename Path to ignition NetCDF file
 * @param time_index Time index to read (0-based)
 * @param nx Domain size in x
 * @param ny Domain size in y
 * @param ignition_data Output array [ny][nx] (row-major, pre-allocated)
 * @return true if successful
 */
bool read_ignition_mask(const std::string& filename,
                        int time_index,
                        int nx, int ny,
                        int* ignition_data);

/**
 * @brief Fill AMReX iMultiFab from raw integer array
 *
 * @param imf Output iMultiFab
 * @param data Input raw array [ny][nx] (row-major)
 * @param nx Domain size in x
 * @param ny Domain size in y
 */
void fill_imultifab_from_array(amrex::iMultiFab& imf,
                                const int* data,
                                int nx, int ny);

/** The met_em file name at seconds_offset after time_str ("YYYY-MM-DD HH:MM:SS"); pattern holds strftime
 *  specifiers, e.g. "met_em.d01.%Y-%m-%d_%H:%M:%S.nc". */
std::string format_filename_seconds(const std::string& pattern,
                                    const std::string& time_str,
                                    int seconds_offset);

/**
 * @brief Query the unstaggered wind grid dimensions from a met_em file.
 *
 * Reads the UU variable dimensions: UU(Time, num_metgrid_levels, south_north,
 * west_east_stag). Returns nx = west_east_stag - 1, ny = south_north.
 *
 * @param filename  Path to a met_em.d01.*.nc file
 * @param nx_out    Unstaggered x dimension (west_east)
 * @param ny_out    Unstaggered y dimension (south_north)
 * @return true if successful
 */
bool get_metgrid_dims(const std::string& filename, int& nx_out, int& ny_out);

} // namespace NetCDFUtils

#endif // ERF_USE_NETCDF

#endif // NETCDF_UTILS_H
