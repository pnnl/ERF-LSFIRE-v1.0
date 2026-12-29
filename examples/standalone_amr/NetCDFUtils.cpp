/**
 * @file NetCDFUtils.cpp
 * @brief Implementation of NetCDF reading utilities
 */

#include "NetCDFUtils.H"
#include <cstring>
#include <cstdio>
#include <ctime>
#include <algorithm>
#include <vector>
#include <AMReX_BLProfiler.H>

#ifdef ERF_USE_NETCDF

namespace NetCDFUtils {

using namespace amrex;

namespace {

// Level 0 (time 0) of a met_em variable from an open file into data [ny][nx] (UU unstaggered in x, VV in y).
// Returns 0 on success, 1 if the variable is missing, 2 if it cannot be read (dimensions, read error), with
// a printed warning. Called on the I/O processor only.
int read_level0_open(int ncid, const std::string& filename, const std::string& var_name, int nx, int ny, Real* data)
{
    int varid;
    int retval;

    // Get variable ID
    if ((retval = nc_inq_varid(ncid, var_name.c_str(), &varid))) {
        Print() << "WARNING: Cannot find variable '" << var_name << "' in " << filename << "\n";
        return 1;
    }

    // Get variable dimensions
    int ndims;
    nc_inq_varndims(ncid, varid, &ndims);

    if (ndims != 4) {  // Expected: (time, z, y, x)
        Print() << "WARNING: Variable " << var_name << " has " << ndims
                << " dimensions, expected 4\n";
        return 2;
    }

    // Get dimension IDs and sizes
    int dimids[4];
    nc_inq_vardimid(ncid, varid, dimids);

    size_t dims[4];
    for (int i = 0; i < 4; i++) {
        nc_inq_dimlen(ncid, dimids[i], &dims[i]);
    }

    // dims[0] = time (usually 1 for single time slice)
    // dims[1] = num_metgrid_levels (e.g., 40)
    // dims[2] = south_north (ny)
    // dims[3] = west_east (nx or nx+1 for staggered)

    // Read data at lowest level (k=0) and first time (t=0)
    // For staggered variables (UU, VV), we need to unstagger
    bool is_staggered_x = (dims[3] == nx + 1);
    bool is_staggered_y = (dims[2] == ny + 1);

    size_t start[4] = {0, 0, 0, 0};  // time=0, z=0, y=0, x=0
    size_t count[4] = {1, 1, dims[2], dims[3]};

    // Allocate temporary buffer for raw data
    size_t ndata = dims[2] * dims[3];
    std::vector<double> raw_data(ndata);

    if ((retval = nc_get_vara_double(ncid, varid, start, count, raw_data.data()))) {
        Print() << "WARNING: Cannot read data from " << var_name << "\n";
        return 2;
    }

    // Unstagger if needed and copy to output
    if (is_staggered_x && var_name == "UU") {
        // U is staggered in x: average U(i) and U(i+1) to get cell center value
        for (int j = 0; j < ny; j++) {
            for (int i = 0; i < nx; i++) {
                int idx_left = j * (nx + 1) + i;
                int idx_right = j * (nx + 1) + (i + 1);
                data[j * nx + i] = 0.5 * (raw_data[idx_left] + raw_data[idx_right]);
            }
        }
    } else if (is_staggered_y && var_name == "VV") {
        // V is staggered in y: average V(j) and V(j+1) to get cell center value
        for (int j = 0; j < ny; j++) {
            for (int i = 0; i < nx; i++) {
                int idx_south = j * nx + i;
                int idx_north = (j + 1) * nx + i;
                data[j * nx + i] = 0.5 * (raw_data[idx_south] + raw_data[idx_north]);
            }
        }
    } else {
        // Not staggered or already at cell centers
        for (int j = 0; j < ny; j++) {
            for (int i = 0; i < nx; i++) {
                data[j * nx + i] = raw_data[j * dims[3] + i];
            }
        }
    }
    return 0;
}

} // namespace

MetgridReadResult read_metgrid_level0(const std::string& filename, int nx, int ny,
                                      bool with_height, bool with_moisture, MetgridLevel0& out)
{
    BL_PROFILE("LSF::Drv::ReadMetgridFile");
    // Variables in the order of the read and of the packed buffer
    std::vector<std::string> names = {"UU", "VV"};
    std::vector<std::vector<Real>*> dst = {&out.u, &out.v};
    if (with_height) { names.push_back("WIND_HEIGHT"); dst.push_back(&out.h); }
    if (with_moisture) {
        names.push_back("TT"); dst.push_back(&out.T);
        names.push_back("RH"); dst.push_back(&out.rh);
    }
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t nvar = names.size();
    // Packed buffer: [status, index of the failed variable, field 0, field 1, ...]
    std::vector<Real> buf(2 + nvar * n, Real(0));

    if (ParallelDescriptor::IOProcessor()) {
        int status = kMetgridOk;
        int failed = -1;
        int ncid;
        int retval;
        if ((retval = nc_open(filename.c_str(), NC_NOWRITE, &ncid))) {
            Print() << "WARNING: Cannot open met_em file: " << filename << "\n";
            Print() << "  Error: " << nc_strerror(retval) << "\n";
            status = kMetgridOpenFailed;
        } else {
            for (std::size_t v = 0; v < nvar; ++v) {
                const int rc = read_level0_open(ncid, filename, names[v], nx, ny, buf.data() + 2 + v * n);
                if (rc != 0) {
                    status = (rc == 1) ? kMetgridMissing : kMetgridUnreadable;
                    failed = static_cast<int>(v);
                    break;
                }
            }
            nc_close(ncid);
        }
        if (status == kMetgridOk && with_moisture) {
            // RH [%] -> fraction, clipped to [0, 1]
            Real* rh = buf.data() + 2 + (nvar - 1) * n;
            for (std::size_t c = 0; c < n; ++c) {
                Real& r = rh[c];
                r = r / Real(100.0);
                r = r < Real(0.0) ? Real(0.0) : (r > Real(1.0) ? Real(1.0) : r);
            }
        }
        if (status == kMetgridOk) {
            std::string list;
            for (std::size_t v = 0; v < nvar; ++v) { list += (v ? ", " : "") + names[v]; }
            Print() << "  Read " << list << " (level 0) from " << filename << " (one open; UU/VV unstaggered to cell centers)\n";
        }
        buf[0] = static_cast<Real>(status);
        buf[1] = static_cast<Real>(failed);
    }

    // One message: the status and every field
    ParallelDescriptor::Bcast(buf.data(), buf.size(), ParallelDescriptor::IOProcessorNumber());

    MetgridReadResult res;
    res.status = static_cast<int>(buf[0]);
    const int failed = static_cast<int>(buf[1]);
    if (failed >= 0 && failed < static_cast<int>(nvar)) { res.variable = names[failed]; }
    for (std::size_t v = 0; v < nvar; ++v) {
        dst[v]->resize(n);
        if (res.status == kMetgridOk) {
            std::copy(buf.begin() + 2 + v * n, buf.begin() + 2 + (v + 1) * n, dst[v]->begin());
        }
    }
    return res;
}

bool get_metgrid_dims(const std::string& filename, int& nx_out, int& ny_out)
{
    // Return values; initialise so Bcast works even on failure.
    int vals[3] = {0, 0, 0};  // {success, nx, ny}

    if (ParallelDescriptor::IOProcessor()) {
        int ncid, varid;
        if (nc_open(filename.c_str(), NC_NOWRITE, &ncid) == NC_NOERR) {
            if (nc_inq_varid(ncid, "UU", &varid) == NC_NOERR) {
                int ndims = 0;
                nc_inq_varndims(ncid, varid, &ndims);
                if (ndims == 4) {
                    int dimids[4];
                    nc_inq_vardimid(ncid, varid, dimids);
                    size_t dims[4] = {1, 1, 1, 1};
                    for (int d = 0; d < 4; d++)
                        nc_inq_dimlen(ncid, dimids[d], &dims[d]);
                    // UU: (Time, num_metgrid_levels, south_north, west_east_stag)
                    // west_east_stag = west_east + 1  (C-grid x-staggering)
                    char xdim_name[NC_MAX_NAME+1] = {};
                    nc_inq_dimname(ncid, dimids[3], xdim_name);
                    vals[1] = (int)dims[3] - (std::string(xdim_name).find("stag") != std::string::npos ? 1 : 0);
                    vals[2] = (int)dims[2];       // ny (not staggered for UU)
                    vals[0] = 1;                  // success
                }
            }
            nc_close(ncid);
        }
        if (!vals[0]) {
            Print() << "WARNING: get_metgrid_dims: cannot read UU dims from "
                    << filename << "\n";
        }
    }

    ParallelDescriptor::Bcast(vals, 3, ParallelDescriptor::IOProcessorNumber());
    nx_out = vals[1];
    ny_out = vals[2];
    return (vals[0] != 0);
}

bool read_metgrid_terrain(const std::string& filename,
                          int nx, int ny,
                          Real* data)
{
    int ncid, varid;
    int retval;

    // Open NetCDF file (only on I/O processor)
    if (ParallelDescriptor::IOProcessor()) {
        if ((retval = nc_open(filename.c_str(), NC_NOWRITE, &ncid))) {
            Print() << "WARNING: Cannot open met_em file: " << filename << "\n";
            return false;
        }

        // Get variable ID for terrain height (HGT or HGT_M)
        const char* possible_names[] = {"HGT_M", "HGT", "ter"};
        bool found = false;

        for (int n = 0; n < 3; n++) {
            if (nc_inq_varid(ncid, possible_names[n], &varid) == NC_NOERR) {
                Print() << "  Found terrain variable: " << possible_names[n] << "\n";
                found = true;
                break;
            }
        }

        if (!found) {
            Print() << "WARNING: Cannot find terrain variable (tried HGT_M, HGT, ter)\n";
            nc_close(ncid);
            return false;
        }

        // Get variable dimensions
        int ndims;
        nc_inq_varndims(ncid, varid, &ndims);

        int dimids[4];
        nc_inq_vardimid(ncid, varid, dimids);

        size_t dims[4] = {1, 1, 1, 1};
        for (int i = 0; i < ndims; i++) {
            nc_inq_dimlen(ncid, dimids[i], &dims[i]);
        }

        // HGT is typically 3D: (time, south_north, west_east)
        size_t start[4] = {0, 0, 0, 0};
        size_t count[4];

        if (ndims == 3) {
            count[0] = 1;           // time (first slice)
            count[1] = dims[1];     // south_north
            count[2] = dims[2];     // west_east
        } else if (ndims == 2) {
            count[0] = dims[0];     // south_north
            count[1] = dims[1];     // west_east
        } else {
            Print() << "WARNING: Terrain variable has unexpected dimensions: " << ndims << "\n";
            nc_close(ncid);
            return false;
        }

        // Read data
        std::vector<double> raw_data(nx * ny);
        if ((retval = nc_get_vara_double(ncid, varid, start, count, raw_data.data()))) {
            Print() << "WARNING: Cannot read terrain data\n";
            nc_close(ncid);
            return false;
        }

        nc_close(ncid);

        // Copy to output
        for (int j = 0; j < ny; j++) {
            for (int i = 0; i < nx; i++) {
                data[j * nx + i] = raw_data[j * nx + i];
            }
        }

        Print() << "  Read terrain height from " << filename << "\n";
    }

    // Broadcast data to all processors
    int ndata = nx * ny;
    ParallelDescriptor::Bcast(data, ndata, ParallelDescriptor::IOProcessorNumber());

    return true;
}

bool read_landfire_fuel(const std::string& filename,
                        int nx, int ny,
                        int* fuel_data)
{
    int ncid, varid;
    int retval;

    if (ParallelDescriptor::IOProcessor()) {
        if ((retval = nc_open(filename.c_str(), NC_NOWRITE, &ncid))) {
            Print() << "WARNING: Cannot open LANDFIRE file: " << filename << "\n";
            return false;
        }

        // Try different possible variable names
        const char* possible_names[] = {"FBFM", "FBFM40", "fuel_model", "FUEL"};
        bool found = false;

        for (int n = 0; n < 4; n++) {
            if (nc_inq_varid(ncid, possible_names[n], &varid) == NC_NOERR) {
                Print() << "  Found fuel variable: " << possible_names[n] << "\n";
                found = true;
                break;
            }
        }

        if (!found) {
            Print() << "WARNING: Cannot find fuel variable (tried FBFM, FBFM40, fuel_model, FUEL)\n";
            nc_close(ncid);
            return false;
        }

        // Get dimensions
        int ndims;
        nc_inq_varndims(ncid, varid, &ndims);

        int dimids[4];
        nc_inq_vardimid(ncid, varid, dimids);

        size_t dims[4] = {1, 1, 1, 1};
        for (int i = 0; i < ndims; i++) {
            nc_inq_dimlen(ncid, dimids[i], &dims[i]);
        }

        // Check that file dimensions match the expected nx, ny
        size_t file_ny = (ndims == 2) ? dims[0] : dims[1];
        size_t file_nx = (ndims == 2) ? dims[1] : dims[2];
        if (file_nx != (size_t)nx || file_ny != (size_t)ny) {
            Print() << "WARNING: LANDFIRE fuel file dimension mismatch:\n"
                    << "  file:     " << file_nx << " x " << file_ny << "\n"
                    << "  expected: " << nx      << " x " << ny      << "\n"
                    << "  (fire.nc_fuel_file must match the fire-level grid resolution)\n";
            nc_close(ncid);
            return false;
        }

        // Handle 2D (y, x) or 3D (time, y, x) data
        size_t start[4] = {0, 0, 0, 0};
        size_t count[4];

        if (ndims == 2) {
            count[0] = (size_t)ny;  // y
            count[1] = (size_t)nx;  // x
        } else if (ndims == 3) {
            count[0] = 1;           // time (first slice)
            count[1] = (size_t)ny;  // y
            count[2] = (size_t)nx;  // x
        } else {
            Print() << "WARNING: Unexpected number of dimensions: " << ndims << "\n";
            nc_close(ncid);
            return false;
        }

        // Read data
        if ((retval = nc_get_vara_int(ncid, varid, start, count, fuel_data))) {
            Print() << "WARNING: Cannot read LANDFIRE fuel data\n";
            nc_close(ncid);
            return false;
        }

        nc_close(ncid);
        Print() << "  Read LANDFIRE fuel data from " << filename << "\n";
    }

    // Broadcast data to all processors
    int ndata = nx * ny;
    ParallelDescriptor::Bcast(fuel_data, ndata, ParallelDescriptor::IOProcessorNumber());

    return true;
}

bool read_ignition_mask(const std::string& filename,
                        int time_index,
                        int nx, int ny,
                        int* ignition_data)
{
    int ncid, varid;
    int retval;

    if (ParallelDescriptor::IOProcessor()) {
        if ((retval = nc_open(filename.c_str(), NC_NOWRITE, &ncid))) {
            Print() << "WARNING: Cannot open ignition file: " << filename << "\n";
            return false;
        }

        // Try different possible variable names
        const char* possible_names[] = {"fire_mask", "ignition", "FIRE_MASK", "IGNITION"};
        bool found = false;

        for (int n = 0; n < 4; n++) {
            if (nc_inq_varid(ncid, possible_names[n], &varid) == NC_NOERR) {
                Print() << "  Found ignition variable: " << possible_names[n] << "\n";
                found = true;
                break;
            }
        }

        if (!found) {
            Print() << "WARNING: Cannot find ignition variable (tried fire_mask, ignition)\n";
            nc_close(ncid);
            return false;
        }

        // Get variable dimensions
        int ndims;
        nc_inq_varndims(ncid, varid, &ndims);

        int dimids[4];
        nc_inq_vardimid(ncid, varid, dimids);

        size_t dims[4] = {1, 1, 1, 1};
        for (int i = 0; i < ndims; i++) {
            nc_inq_dimlen(ncid, dimids[i], &dims[i]);
        }

        // Check that file spatial dimensions match the expected nx, ny
        {
            size_t file_ny = (ndims == 2) ? dims[0] : dims[1];
            size_t file_nx = (ndims == 2) ? dims[1] : dims[2];
            if (file_nx != (size_t)nx || file_ny != (size_t)ny) {
                Print() << "WARNING: Ignition file dimension mismatch:\n"
                        << "  file:     " << file_nx << " x " << file_ny << "\n"
                        << "  expected: " << nx      << " x " << ny      << "\n"
                        << "  (fire.nc_ignition_file must match the fire-level grid resolution)\n";
                nc_close(ncid);
                return false;
            }
        }

        // Handle both 2D (y, x) and 3D (time, y, x) ignition masks
        size_t start[4] = {0, 0, 0, 0};
        size_t count[4];

        if (ndims == 3) {
            // 3D: (time, south_north, west_east)
            if (time_index >= (int)dims[0]) {
                Print() << "WARNING: Time index " << time_index << " exceeds available times (" << dims[0] << ")\n";
                nc_close(ncid);
                return false;
            }
            start[0] = time_index;
            count[0] = 1;
            count[1] = (size_t)ny;  // south_north
            count[2] = (size_t)nx;  // west_east
            Print() << "  Reading 3D ignition mask at time index " << time_index << " of " << dims[0] << "\n";
        } else if (ndims == 2) {
            // 2D: (south_north, west_east) - static ignition mask
            count[0] = (size_t)ny;  // south_north
            count[1] = (size_t)nx;  // west_east
            Print() << "  Reading 2D static ignition mask (ignoring time index)\n";
        } else {
            Print() << "WARNING: Ignition variable has unexpected dimensions: " << ndims << "\n";
            nc_close(ncid);
            return false;
        }

        // Read data
        if ((retval = nc_get_vara_int(ncid, varid, start, count, ignition_data))) {
            Print() << "WARNING: Cannot read ignition mask (nc_get_vara_int failed)\n";
            nc_close(ncid);
            return false;
        }

        nc_close(ncid);
        Print() << "  Read ignition mask from " << filename << "\n";
    }

    // Broadcast data to all processors
    int ndata = nx * ny;
    ParallelDescriptor::Bcast(ignition_data, ndata, ParallelDescriptor::IOProcessorNumber());

    return true;
}

void fill_imultifab_from_array(iMultiFab& imf,
                                const int* data,
                                int nx, int ny)
{
    for (MFIter mfi(imf); mfi.isValid(); ++mfi) {
        const Box& box = mfi.validbox();
        auto imf_arr = imf.array(mfi);

        for (int j = box.smallEnd(1); j <= box.bigEnd(1); ++j) {
            for (int i = box.smallEnd(0); i <= box.bigEnd(0); ++i) {
                // data is row-major [j][i]
                imf_arr(i, j, 0) = data[j * nx + i];
            }
        }
    }
}

std::string format_filename_seconds(const std::string& pattern,
                                    const std::string& time_str,
                                    int seconds_offset)
{
    struct tm timeinfo = {};
    int year, month, day, hour, min, sec;
    if (sscanf(time_str.c_str(), "%d-%d-%d %d:%d:%d",
               &year, &month, &day, &hour, &min, &sec) != 6) return "";
    timeinfo.tm_year = year - 1900;
    timeinfo.tm_mon = month - 1;
    timeinfo.tm_mday = day;
    timeinfo.tm_hour = hour;
    timeinfo.tm_min = min;
    timeinfo.tm_sec = sec + seconds_offset;
    // met_em times are UTC: normalize without the local time zone (mktime/localtime
    // would shift file names by an hour across daylight-saving changes)
    std::time_t raw_time = timegm(&timeinfo);
    struct tm normalized_tm;
    gmtime_r(&raw_time, &normalized_tm);
    struct tm* normalized = &normalized_tm;
    char buffer[512];
    std::strftime(buffer, sizeof(buffer), pattern.c_str(), normalized);
    return std::string(buffer);
}

} // namespace NetCDFUtils

#endif // ERF_USE_NETCDF
