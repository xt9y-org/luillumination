cmake_minimum_required(VERSION 3.26)

get_filename_component(root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(source "${root}/third-party/OpenUSD")
set(build "${root}/build/openusd-build")
set(downloads "${root}/build/openusd-src")
set(deps "${root}/build/openusd-deps")
set(sdk "${root}/build/openusd-sdk")

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(options
    --no-python
    --no-imaging
    --no-tools
    --no-tests
    --no-examples
    --no-tutorials
    --no-usdValidation
    --no-usdview
    --no-materialx
    --no-openimageio
    --no-opencolorio
    --no-openvdb
    --no-ptex
    --no-vulkan
    --no-embree
    --no-alembic
    --no-draco
    --no-prman
    --onetbb
    --build-args
    "USD,-DPXR_BUILD_EXEC=OFF")

# Avoid exhausting Windows commit memory when MSBuild launches large USD
# translation units concurrently. Allow explicit overrides on every host.
if(DEFINED ENV{LUILLUMINATION_USD_JOBS} AND NOT "$ENV{LUILLUMINATION_USD_JOBS}" STREQUAL "")
    set(usd_jobs "$ENV{LUILLUMINATION_USD_JOBS}")
elseif(CMAKE_HOST_WIN32)
    set(usd_jobs 1)
endif()
if(DEFINED usd_jobs)
    if(NOT usd_jobs MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR "LUILLUMINATION_USD_JOBS must be a positive integer")
    endif()
    list(APPEND options --jobs "${usd_jobs}")
endif()

if(CMAKE_HOST_APPLE)
    # OpenUSD's build script defaults to signing on Apple Silicon and queries
    # xcodebuild for a signing identity. An ad-hoc identity works with CLT.
    list(APPEND options --codesign-id=- --no-imageio)
endif()

# OpenUSD's msvcdefaults.cmake unconditionally adds /MP. A CMake -j
# limit only controls MSBuild project concurrency, not the CL processes
# inside each project. _CL_ is appended to the compiler command line,
# so /MP1 overrides the upstream /MP without changing cached build flags.
set(usd_environment)
if(CMAKE_HOST_WIN32)
    list(APPEND usd_environment
        "_CL_=$ENV{_CL_} /MP1"
        "CL_MPCount=1"
        "MSBUILDDISABLENODEREUSE=1")
    message(STATUS "OpenUSD: ${usd_jobs} build job(s), one compiler per project")
endif()

execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env ${usd_environment}
        "${Python3_EXECUTABLE}" -u "${source}/build_scripts/build_usd.py"
        -v -v
        ${options}
        --build "${build}"
        --src "${downloads}"
        --inst "${deps}"
        "${sdk}"
    WORKING_DIRECTORY "${root}/build"
    COMMAND_ERROR_IS_FATAL ANY)

if(NOT EXISTS "${sdk}/include/pxr/pxr.h")
    message(FATAL_ERROR "OpenUSD headers were not installed in ${sdk}")
endif()

file(GLOB usd_runtime_libraries
    "${sdk}/lib/*.dylib"
    "${sdk}/lib/*.so"
    "${sdk}/lib/*.so.*"
    "${sdk}/lib/*.dll"
    "${deps}/lib/*.dylib"
    "${deps}/lib/*.so"
    "${deps}/lib/*.so.*"
    "${deps}/lib/*.dll")
file(GLOB usd_runtime_binaries
    "${sdk}/bin/*.dll"
    "${deps}/bin/*.dll")

foreach(profile debug release)
    set(destination "${root}/build/${profile}")
    file(MAKE_DIRECTORY "${destination}")
    if(usd_runtime_libraries)
        file(COPY ${usd_runtime_libraries} DESTINATION "${destination}")
    endif()
    if(usd_runtime_binaries)
        file(COPY ${usd_runtime_binaries} DESTINATION "${destination}")
    endif()
    if(IS_DIRECTORY "${sdk}/lib/usd")
        file(COPY "${sdk}/lib/usd" DESTINATION "${destination}")
    endif()
endforeach()

file(WRITE "${sdk}/ready.cpp"
    "// Generated after the headless OpenUSD runtime is installed.\n"
    "static_assert(true, \"OpenUSD runtime ready\");\n")
