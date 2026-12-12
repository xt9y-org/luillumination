cmake_minimum_required(VERSION 3.26)

get_filename_component(root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(source "${root}/third-party/LuisaCompute")
set(binary "${root}/build/luisa")
set(sdk "${root}/build/luisa-sdk")
file(REMOVE "${sdk}/ready" "${sdk}/ready.cpp")

# LuisaCompute's pinned SPIRV-Headers fork is no longer accessible.
# The same pinned commit exists in KhronosGroup/SPIRV-Headers. Apply the
# URL rewrite only to this Git invocation (including recursive children).
execute_process(
    COMMAND git
        -c "url.https://github.com/KhronosGroup/SPIRV-Headers.git.insteadOf=https://github.com/LuisaGroup/SPIRV-Headers.git"
        submodule update --init --recursive
    WORKING_DIRECTORY "${root}"
    COMMAND_ERROR_IS_FATAL ANY)

# Git can skip a submodule whose HEAD is correct even when its worktree
# was only partially populated by an interrupted checkout. Restore missing
# tracked files in every initialized dependency, including nested modules.
# Restore from the index, not HEAD: do not reset existing or staged edits,
# discard untracked files, or reapply an entire checkout over local patches.
set(repair_missing [=[
    if git diff --quiet --diff-filter=D --ignore-submodules=all --; then
        exit 0
    else
        result=$?
        if test "$result" -ne 1; then exit "$result"; fi
    fi
    echo "Repairing missing tracked files: $displaypath"
    git ls-files --deleted -z | git restore --worktree --pathspec-from-file=- --pathspec-file-nul || exit $?
    git diff --quiet --diff-filter=D --ignore-submodules=all --
]=])
execute_process(
    COMMAND git submodule foreach --recursive "${repair_missing}"
    WORKING_DIRECTORY "${root}"
    COMMAND_ERROR_IS_FATAL ANY)

# A missing source may be absent from the index entirely (or excluded by
# sparse checkout), in which case the deletion scan above cannot see it.
# Re-checkout only affected vendor modules, at their pinned gitlink revision.
function(require_dependency dependency required)
    set(directory "${source}/${dependency}")
    if(EXISTS "${directory}/${required}")
        return()
    endif()

    message(STATUS "Re-checking incomplete LuisaCompute dependency: ${dependency}")

    # Do not destroy modified or untracked vendor files during recovery.
    execute_process(
        COMMAND git -C "${directory}" diff --quiet --diff-filter=ACMRTUXB --ignore-submodules=all --
        RESULT_VARIABLE worktree_result)
    execute_process(
        COMMAND git -C "${directory}" diff --cached --quiet --ignore-submodules=all HEAD --
        RESULT_VARIABLE index_result)
    execute_process(
        COMMAND git -C "${directory}" ls-files --others --exclude-standard
        OUTPUT_VARIABLE untracked
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)

    if(NOT worktree_result EQUAL 0 OR NOT index_result EQUAL 0 OR NOT untracked STREQUAL "")
        message(FATAL_ERROR
            "Cannot automatically repair ${directory}: local changes or staged changes detected. "
            "Preserve your changes before checking out the pinned dependency again.")
    endif()

    # Disable sparse checkout even when only a stale skip-worktree bit is
    # present, then clear the assume-unchanged flag for the missing source.
    execute_process(
        COMMAND git -C "${directory}" sparse-checkout disable
        COMMAND_ERROR_IS_FATAL ANY)
    execute_process(
        COMMAND git -C "${directory}" update-index --no-assume-unchanged -- "${required}"
        COMMAND_ERROR_IS_FATAL ANY)
    execute_process(
        COMMAND git -C "${directory}" update-index --no-skip-worktree -- "${required}"
        COMMAND_ERROR_IS_FATAL ANY)

    execute_process(
        COMMAND git
            -c "url.https://github.com/KhronosGroup/SPIRV-Headers.git.insteadOf=https://github.com/LuisaGroup/SPIRV-Headers.git"
            submodule update --init --checkout --force -- "${dependency}"
        WORKING_DIRECTORY "${source}"
        COMMAND_ERROR_IS_FATAL ANY)

    # Explicitly restore from the pinned tree if checkout still skipped it.
    if(NOT EXISTS "${directory}/${required}")
        execute_process(
            COMMAND git -C "${directory}" restore --source=HEAD --worktree
                --ignore-skip-worktree-bits -- "${required}"
            COMMAND_ERROR_IS_FATAL ANY)
    endif()

    if(NOT EXISTS "${directory}/${required}")
        message(FATAL_ERROR
            "Pinned dependency checkout did not produce ${directory}/${required}")
    endif()
endfunction()

require_dependency(src/ext/glfw CMakeLists.txt)
require_dependency(src/ext/reproc CMakeLists.txt)
require_dependency(src/ext/yyjson src/yyjson.c)
require_dependency(src/ext/yyjson src/yyjson.h)
require_dependency(src/ext/xxHash xxhash.h)
require_dependency(src/ext/imgui imgui.cpp)
require_dependency(src/ext/spirv-headers include/spirv/unified1/spirv.h)
require_dependency(src/ext/glslang CMakeLists.txt)
require_dependency(src/ext/SPIRV-Tools CMakeLists.txt)

if(NOT EXISTS "${source}/CMakeLists.txt")
    message(FATAL_ERROR "LuisaCompute checkout is incomplete: ${source}")
endif()

# Keep the local ImGui texture heap within modest Vulkan descriptor limits.
set(gui_capacity_patch
    "${root}/third-party/luisa-imgui-bindless-capacity.patch")
execute_process(
    COMMAND git apply --check --reverse "${gui_capacity_patch}"
    WORKING_DIRECTORY "${source}"
    RESULT_VARIABLE gui_capacity_patch_already_applied
    OUTPUT_QUIET ERROR_QUIET)
if(NOT gui_capacity_patch_already_applied EQUAL 0)
    execute_process(
        COMMAND git apply "${gui_capacity_patch}"
        WORKING_DIRECTORY "${source}"
        COMMAND_ERROR_IS_FATAL ANY)
endif()

set(nanite_vk_patch
    "${root}/third-party/luisa-nanite-vulkan.patch")
execute_process(
    COMMAND git apply --check --reverse "${nanite_vk_patch}"
    WORKING_DIRECTORY "${source}"
    RESULT_VARIABLE nanite_vk_patch_already_applied
    OUTPUT_QUIET ERROR_QUIET)
if(NOT nanite_vk_patch_already_applied EQUAL 0)
    execute_process(
        COMMAND git apply "${nanite_vk_patch}"
        WORKING_DIRECTORY "${source}"
        COMMAND_ERROR_IS_FATAL ANY)
endif()

set(options
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_INSTALL_PREFIX=${sdk}
    -DCMAKE_INSTALL_LIBDIR=lib
    -DCMAKE_INSTALL_BINDIR=bin
    -DLUISA_COMPUTE_ENABLE_VULKAN=ON
    -DLUISA_COMPUTE_ENABLE_DSL=ON
    -DLUISA_COMPUTE_ENABLE_GUI=ON
    -DLUISA_COMPUTE_ENABLE_VK_XIR_SPIRV=ON
    -DLUISA_COMPUTE_ENABLE_VK_AST_LLVM_SPIRV=OFF
    -DLUISA_COMPUTE_VULKAN_ENABLE_DXC_COMPATIBILITY=OFF
    -DLUISA_COMPUTE_CHECK_BACKEND_DEPENDENCIES=OFF
    -DLUISA_COMPUTE_USE_SYSTEM_LIBS=OFF
    -DLUISA_COMPUTE_USE_SYSTEM_STL=ON
    -DLUISA_COMPUTE_USE_SYSTEM_GLFW=OFF
    -DLUISA_COMPUTE_BUILD_TESTS=OFF
    -DLUISA_COMPUTE_BUILD_IOS_LINK_TESTS=OFF)

foreach(feature DX METAL METAL4 CUDA HIP FALLBACK SIMD REMOTE CLANG_CXX
                DXIL_BUILDER VK_CUDA_INTEROP DX_CUDA_INTEROP
                CUDA_EXT_LCUB WAYLAND)
    list(APPEND options -DLUISA_COMPUTE_ENABLE_${feature}=OFF)
endforeach()

if(CMAKE_HOST_APPLE)
    # LuisaCompute gates VK_MVK_macos_surface on this Vulkan platform define,
    # but its CMake configuration does not add the define on macOS.
    list(APPEND options
        -DCMAKE_CXX_FLAGS=-DVK_USE_PLATFORM_MACOS_MVK=1)
endif()

if(CMAKE_HOST_WIN32)
    # cbuild uses a GNU-style compiler driver; use clang with the MSVC ABI.
    list(APPEND options
        -DCMAKE_C_COMPILER=clang
        -DCMAKE_CXX_COMPILER=clang++
        -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL)
endif()

execute_process(
    COMMAND "${CMAKE_COMMAND}" -S "${source}" -B "${binary}" -G Ninja ${options}
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(
    COMMAND "${CMAKE_COMMAND}" --build "${binary}" --config Release
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(
    COMMAND "${CMAKE_COMMAND}" --install "${binary}" --config Release
    COMMAND_ERROR_IS_FATAL ANY)

# Context discovers backend modules relative to the application executable.
foreach(profile debug release)
    set(destination "${root}/build/${profile}")
    file(MAKE_DIRECTORY "${destination}")
    if(IS_DIRECTORY "${sdk}/bin")
        file(COPY "${sdk}/bin/" DESTINATION "${destination}")
    endif()
    if(NOT CMAKE_HOST_WIN32)
        file(COPY "${sdk}/lib/" DESTINATION "${destination}"
             FILES_MATCHING PATTERN "*.so" PATTERN "*.so.*" PATTERN "*.dylib")
    endif()
endforeach()

# CMake MODULE libraries on macOS normally use .so, not .dylib.
# Validate the fresh install instead of assuming the module suffix.
if(CMAKE_HOST_WIN32)
    set(backend_names luisa-backend-vk.dll)
elseif(CMAKE_HOST_APPLE)
    set(backend_names libluisa-backend-vk.so libluisa-backend-vk.dylib)
else()
    set(backend_names libluisa-backend-vk.so)
endif()

set(backend "")
foreach(name IN LISTS backend_names)
    foreach(directory "${sdk}/bin" "${sdk}/lib")
        if(EXISTS "${directory}/${name}")
            set(backend "${directory}/${name}")
            break()
        endif()
    endforeach()
    if(backend)
        break()
    endif()
endforeach()

if(NOT backend)
    message(FATAL_ERROR
        "Vulkan backend was not installed in ${sdk}/bin or ${sdk}/lib (expected one of: ${backend_names})")
endif()

message(STATUS "Vulkan backend installed: ${backend}")

file(WRITE "${sdk}/ready.cpp"
    "// Generated after the Vulkan SDK is installed.\n"
    "static_assert(true, \"LuisaCompute Vulkan SDK ready\");\n")
