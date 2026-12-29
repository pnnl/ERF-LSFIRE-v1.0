# Standalone LSFIRE with AMR (Adaptive Mesh Refinement)
# Runs fire at fine resolution with dynamic grid refinement near fire front

if(LSFIRE_USE_GPU)
    set_source_files_properties(lsfire_amr.cpp PROPERTIES LANGUAGE CUDA)
endif()
add_executable(lsfire_amr lsfire_amr.cpp)

if(NOT LSFIRE_USE_GPU)
    target_sources(lsfire_amr PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/LsfireAmrCoreMetgrid.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/NetCDFUtils.cpp)
    target_include_directories(lsfire_amr PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(lsfire_amr PRIVATE LSFIRE_HAS_METGRID ERF_USE_NETCDF)
    find_program(NC_CONFIG nc-config)
    if(NC_CONFIG)
        execute_process(COMMAND ${NC_CONFIG} --includedir
            OUTPUT_VARIABLE NETCDF_INCLUDE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
        execute_process(COMMAND ${NC_CONFIG} --libs
            OUTPUT_VARIABLE NETCDF_LIBS OUTPUT_STRIP_TRAILING_WHITESPACE)
        separate_arguments(NETCDF_LIBS_LIST UNIX_COMMAND "${NETCDF_LIBS}")
        target_include_directories(lsfire_amr PRIVATE ${NETCDF_INCLUDE_DIR})
        target_link_libraries(lsfire_amr PRIVATE ${NETCDF_LIBS_LIST})
    else()
        target_link_libraries(lsfire_amr PRIVATE netcdf)
    endif()
endif()

target_link_libraries(lsfire_amr
    PRIVATE
        lsfire
        AMReX::amrex
)

# Need access to LsfireAmrCore.H
target_include_directories(lsfire_amr PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../src
)
