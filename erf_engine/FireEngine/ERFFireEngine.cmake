# The LSFIRE fire engine directory, for CMake. ERF includes this file when
# ERF_FIRE_ENGINE_DIRS lists this directory and calls erf_fire_engine_add with
# its object library (ERF_FIRE_ENGINE_DIR is this directory during the call).
#
# The LSFIRE core (include/ and src/ two levels up, at the top of the LSFIRE
# repository) is compiled into ERF's library with ERF's own AMReX; there is no
# separate LSFIRE library.
set(LSFIRE_CORE_SOURCES
  src/Core/CoreEngine.cpp
  src/Core/BarrierSet.cpp
  src/Core/ArrivalReplay.cpp
  src/Core/LsfireAmrCore.cpp
  src/Core/FireHierarchy.cpp
  src/Physics/SurfaceFuel.cpp
  src/Physics/SurfaceSpread.cpp
  src/Physics/WindAdjustment.cpp
  src/Physics/EllipticalSpread.cpp
  src/Physics/FuelMoisture.cpp
  src/Physics/HeatRelease.cpp
  src/Physics/Barriers.cpp
  src/Numerics/LevelSetBand.cpp
  src/Numerics/LevelSetAdvect.cpp
  src/API/LSFIRE_API.cpp)

function(erf_fire_engine_add target)
  get_filename_component(_lsfire_root "${ERF_FIRE_ENGINE_DIR}/../.." ABSOLUTE)
  set(_sources
    ${ERF_FIRE_ENGINE_DIR}/ERF_FireLSFIRE.cpp
    ${ERF_FIRE_ENGINE_DIR}/ERF_FireReadFuel.cpp
    ${ERF_FIRE_ENGINE_DIR}/ERF_FireReadIgnition.cpp)
  foreach(_src IN LISTS LSFIRE_CORE_SOURCES)
    list(APPEND _sources ${_lsfire_root}/${_src})
  endforeach()
  target_sources(${target} PRIVATE ${_sources})
  if(ERF_ENABLE_CUDA)
    # Not built or tested on GPU
    set_source_files_properties(${_sources} PROPERTIES LANGUAGE CUDA)
  endif()
  target_include_directories(${target} PUBLIC
    $<BUILD_INTERFACE:${ERF_FIRE_ENGINE_DIR}>
    $<BUILD_INTERFACE:${_lsfire_root}/include>
    $<BUILD_INTERFACE:${_lsfire_root}/src>)   # Core/FireHierarchy.H
  message(STATUS "LSFIRE fire engine: core compiled from ${_lsfire_root}")
endfunction()
