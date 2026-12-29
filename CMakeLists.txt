cmake_minimum_required(VERSION 3.18)

# GPU backend selection — set before project() so enable_language works correctly
option(LSFIRE_USE_GPU "Enable GPU acceleration (requires GPU-enabled AMReX build)" OFF)
set(LSFIRE_GPU_BACKEND "CUDA" CACHE STRING "GPU backend to use: CUDA or HIP")

if(LSFIRE_USE_GPU AND LSFIRE_GPU_BACKEND STREQUAL "CUDA")
    project(LSFIRE
        VERSION 1.0.0
        DESCRIPTION "LSFIRE level-set wildland fire spread model (C++, AMReX)"
        LANGUAGES C CXX CUDA
    )
else()
    project(LSFIRE
        VERSION 1.0.0
        DESCRIPTION "LSFIRE level-set wildland fire spread model (C++, AMReX)"
        LANGUAGES C CXX  # Include C for MPI compatibility with AMReX
    )
endif()

# ============================================================================
# C++ Standard
# ============================================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ============================================================================
# Build Options
# ============================================================================
option(LSFIRE_ENABLE_MPI "Enable MPI support" ON)
option(LSFIRE_BUILD_EXAMPLES "Build examples" ON)
# LSFIRE_USE_GPU and LSFIRE_GPU_BACKEND declared before project() above

# ============================================================================
# Find Dependencies
# ============================================================================

# AMReX (required)
find_package(AMReX REQUIRED
    HINTS ${AMREX_DIR} $ENV{AMREX_DIR}
)

if(NOT AMReX_FOUND)
    message(FATAL_ERROR
        "AMReX not found. Please set AMREX_DIR to AMReX installation directory.\n"
        "Example: cmake -DAMREX_DIR=/path/to/amrex/install .."
    )
endif()

message(STATUS "Found AMReX: ${AMReX_DIR}")

# MPI (optional, usually comes with AMReX)
if(LSFIRE_ENABLE_MPI)
    find_package(MPI QUIET)
    if(MPI_FOUND)
        message(STATUS "MPI enabled")
    else()
        message(STATUS "MPI not found, building without MPI support")
        set(LSFIRE_ENABLE_MPI OFF)
    endif()
endif()

# ============================================================================
# Source Files
# ============================================================================

set(LSFIRE_CORE_SOURCES
    # Core
    src/Core/CoreEngine.H
    src/Core/CoreEngine.cpp
    src/Core/BarrierSet.H
    src/Core/BarrierSet.cpp
    src/Core/ArrivalReplay.H
    src/Core/ArrivalReplay.cpp

    # Physics (fuel, spread, wind, ellipse, barriers, heat release, fuel moisture)
    src/Physics/NumericHelpers.H
    src/Physics/SurfaceFuel.H
    src/Physics/SurfaceFuel.cpp
    src/Physics/SurfaceSpread.H
    src/Physics/SurfaceSpread.cpp
    src/Physics/WindAdjustment.H
    src/Physics/WindAdjustment.cpp
    src/Physics/EllipticalSpread.H
    src/Physics/EllipticalSpread.cpp
    src/Physics/FuelMoisture.H
    src/Physics/FuelMoisture.cpp
    src/Physics/HeatRelease.H
    src/Physics/HeatRelease.cpp
    src/Physics/Barriers.H
    src/Physics/Barriers.cpp

    # Numerics (narrow-band level set)
    src/Numerics/LevelSetBand.H
    src/Numerics/LevelSetBand.cpp
    src/Numerics/LevelSetAdvect.H
    src/Numerics/LevelSetAdvect.cpp

    # API for ERF coupling
    src/API/LSFIRE_API.cpp

    # AMR driver
    src/Core/LsfireAmrCore.H
    src/Core/LsfireAmrCore.cpp
    src/Core/FireHierarchy.H
    src/Core/FireHierarchy.cpp
)

set(LSFIRE_PUBLIC_HEADERS
    include/LSFIRE_API.H
)

set(LSFIRE_PRIVATE_HEADERS
    src/Core/CoreEngine.H
    src/Physics/NumericHelpers.H
    src/Physics/SurfaceFuel.H
    src/Physics/SurfaceSpread.H
    src/Physics/WindAdjustment.H
    src/Physics/EllipticalSpread.H
    src/Physics/FuelMoisture.H
    src/Physics/HeatRelease.H
    src/Physics/Barriers.H
    src/Core/BarrierSet.H
    src/Numerics/LevelSetBand.H
    src/Numerics/LevelSetAdvect.H
)

# ============================================================================
# Library Target
# ============================================================================

# Build core library (for both standalone and ERF coupling)
add_library(lsfire_core STATIC ${LSFIRE_CORE_SOURCES})

target_include_directories(lsfire_core
    PUBLIC
        # Public API headers (for ERF)
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        # Private implementation headers
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(lsfire_core
    PUBLIC
        AMReX::amrex
)

if(LSFIRE_ENABLE_MPI AND MPI_FOUND)
    target_link_libraries(lsfire_core PUBLIC MPI::MPI_CXX)
    target_compile_definitions(lsfire_core PUBLIC LSFIRE_USE_MPI)
endif()

# NetCDF (optional): the barrier file reader. Without it, fire.barrier.enable aborts.
option(LSFIRE_ENABLE_NETCDF "Read NetCDF barrier and arrival-time files (fire.barrier.file, fire.arrival.file)" ON)
if(LSFIRE_ENABLE_NETCDF)
    find_program(LSFIRE_NC_CONFIG nc-config)
    if(LSFIRE_NC_CONFIG)
        execute_process(COMMAND ${LSFIRE_NC_CONFIG} --includedir
            OUTPUT_VARIABLE LSFIRE_NETCDF_INCLUDE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
        execute_process(COMMAND ${LSFIRE_NC_CONFIG} --libs
            OUTPUT_VARIABLE LSFIRE_NETCDF_LIBS OUTPUT_STRIP_TRAILING_WHITESPACE)
        separate_arguments(LSFIRE_NETCDF_LIBS_LIST UNIX_COMMAND "${LSFIRE_NETCDF_LIBS}")
        target_include_directories(lsfire_core PRIVATE ${LSFIRE_NETCDF_INCLUDE_DIR})
        target_link_libraries(lsfire_core PUBLIC ${LSFIRE_NETCDF_LIBS_LIST})
        target_compile_definitions(lsfire_core PRIVATE LSFIRE_USE_NETCDF)
        message(STATUS "NetCDF (barrier files): ${LSFIRE_NETCDF_INCLUDE_DIR}")
    else()
        message(STATUS "NetCDF not found (nc-config): fire.barrier.file cannot be read")
    endif()
endif()

# GPU support
if(LSFIRE_USE_GPU)
    target_compile_definitions(lsfire_core PUBLIC LSFIRE_USE_GPU)
    if(LSFIRE_GPU_BACKEND STREQUAL "CUDA")
        # When linking GPU AMReX, it propagates AMREX_USE_GPU to all source
        # files, injecting CUDA intrinsics into AMReX headers that g++ cannot
        # compile. Every .cpp file must therefore go through nvcc.
        set_source_files_properties(
            src/Core/CoreEngine.cpp
            src/Core/LsfireAmrCore.cpp
            src/Core/FireHierarchy.cpp
            src/Physics/SurfaceFuel.cpp
            src/Physics/SurfaceSpread.cpp
            src/Physics/WindAdjustment.cpp
            src/Physics/EllipticalSpread.cpp
            src/Physics/FuelMoisture.cpp
            src/Physics/HeatRelease.cpp
            src/Physics/Barriers.cpp
            src/Core/BarrierSet.cpp
            src/Numerics/LevelSetBand.cpp
            src/Numerics/LevelSetAdvect.cpp
            src/API/LSFIRE_API.cpp
            PROPERTIES LANGUAGE CUDA
        )
        # Allow std::math functions (sqrt, sin, etc.) inside __device__ lambdas
        target_compile_options(lsfire_core PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --expt-extended-lambda>
        )
        set_target_properties(lsfire_core PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON
        )
        message(STATUS "GPU backend: CUDA")
    elseif(LSFIRE_GPU_BACKEND STREQUAL "HIP")
        target_compile_definitions(lsfire_core PUBLIC AMREX_USE_HIP)
        message(STATUS "GPU backend: HIP")
    endif()
endif()

# Compiler warnings
target_compile_options(lsfire_core PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>
)

# Alias
add_library(lsfire ALIAS lsfire_core)

# ============================================================================
# Executable (if examples are built)
# ============================================================================

if(LSFIRE_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# ============================================================================
# Installation
# ============================================================================

install(TARGETS lsfire_core
    EXPORT lsfire-targets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

# Install public API headers
install(DIRECTORY include/
    DESTINATION include
    FILES_MATCHING PATTERN "*.H"
)

install(EXPORT lsfire-targets
    FILE lsfire-config.cmake
    NAMESPACE lsfire::
    DESTINATION lib/cmake/lsfire
)

# ============================================================================
# Summary
# ============================================================================

message(STATUS "")
message(STATUS "LSFIRE Configuration Summary:")
message(STATUS "  Version: ${PROJECT_VERSION}")
message(STATUS "  C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "  Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "  MPI enabled: ${LSFIRE_ENABLE_MPI}")
message(STATUS "  GPU enabled: ${LSFIRE_USE_GPU} (backend: ${LSFIRE_GPU_BACKEND})")
message(STATUS "  Build examples: ${LSFIRE_BUILD_EXAMPLES}")
message(STATUS "  AMReX: ${AMReX_DIR}")
message(STATUS "")
