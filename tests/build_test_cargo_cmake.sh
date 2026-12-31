#!/bin/bash
# Copyright 2026 Google LLC
#
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file or at
# https://developers.google.com/open-source/licenses/bsd
#
# Builds and tests libwebp-rs with Cargo and CMake.
# Extra arguments are forwarded to the CMake configure step.

set -euo pipefail

readonly SCRIPT_DIR="$(pushd "$(dirname "${BASH_SOURCE[0]}")" > /dev/null && pwd)"
readonly REPO_DIR="$(pushd "${SCRIPT_DIR}/.." > /dev/null && pwd)"
readonly JOBS="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)"

pushd "${REPO_DIR}" > /dev/null
trap 'popd > /dev/null' EXIT

cargo build --release --package libwebp-rs --lib
cargo build --release --package libsharpyuv-rs --lib
cargo build --release --bins
cargo test --workspace

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWEBP_BUILD_TESTS=ON "$@"
cmake --build build --target cargo-build_webp_rs -j"${JOBS}"
cmake --build build --target cargo-build_sharpyuv_rs -j"${JOBS}"
cmake --build build --target cargo-build_anim_diff cargo-build_cwebp cargo-build_dwebp cargo-build_gif2webp cargo-build_webpmux -j"${JOBS}"
cmake --build build -j"${JOBS}"
ctest --test-dir build --output-on-failure

# Re-configure to confirm fetching libwebp did not overwrite cached WEBP_BUILD_*.
cmake -S . -B build "$@"
grep -q '^WEBP_BUILD_CWEBP:BOOL=ON$' build/CMakeCache.txt
grep -q '^WEBP_BUILD_TESTS:BOOL=ON$' build/CMakeCache.txt

# Verify consuming libwebp-rs via both add_subdirectory() and FetchContent with
# scoped WEBP_BUILD_* set to OFF does not import CLI binary targets, collide
# with existing cwebp or webpmux targets, overwrite the parent's cached
# WEBP_BUILD_CWEBP, build libwebp_capi.a, fetch libwebp, or register
# libwebp-rs tests. add_subdirectory() runs configure-only (catching a missing
# include(FetchContent) without duplicating the Cargo build), while
# FetchContent_MakeAvailable() also exercises scoped variable forwarding
# through FetchContent and builds/runs subproject_test under _deps/.
sub_dir="$(mktemp -d)"
trap 'rm -rf "${sub_dir}"; popd > /dev/null' EXIT
cat > "${sub_dir}/CMakeLists.txt" << EOF
cmake_minimum_required(VERSION 3.22)
project(libwebp_rs_subproject_test LANGUAGES C)
option(USE_FETCHCONTENT "Consume libwebp-rs via FetchContent." OFF)
if(USE_FETCHCONTENT)
  include(FetchContent)
  FetchContent_Declare(libwebp_rs SOURCE_DIR "${REPO_DIR}")
endif()
set(WEBP_BUILD_CWEBP ON CACHE BOOL "")
add_executable(cwebp IMPORTED)
add_library(webpmux_dummy INTERFACE)
add_library(webpmux ALIAS webpmux_dummy)
function(add_libwebp_rs)
  set(WEBP_BUILD_ANIM_UTILS OFF)
  set(WEBP_BUILD_CWEBP OFF)
  set(WEBP_BUILD_DWEBP OFF)
  set(WEBP_BUILD_GIF2WEBP OFF)
  set(WEBP_BUILD_WEBPMUX OFF)
  if(USE_FETCHCONTENT)
    FetchContent_MakeAvailable(libwebp_rs)
  else()
    add_subdirectory("${REPO_DIR}" libwebp_rs)
  endif()
endfunction()
add_libwebp_rs()
if(NOT WEBP_BUILD_CWEBP)
  message(FATAL_ERROR "Parent WEBP_BUILD_CWEBP cache value was overwritten")
endif()
foreach(bin_name IN ITEMS anim_diff dwebp gif2webp cargo-build_cwebp cargo-build_webpmux)
  if(TARGET \${bin_name})
    message(FATAL_ERROR "Unexpected binary target imported: \${bin_name}")
  endif()
endforeach()
if(TARGET webp OR TARGET WebP::webp)
  message(FATAL_ERROR "Unexpected libwebp target created in subproject mode")
endif()
add_executable(subproject_test "${REPO_DIR}/tests/libwebp_rs_prefix_no_libwebp_test.c")
target_link_libraries(subproject_test PRIVATE webp_capi_prefix)
enable_testing()
add_test(NAME subproject_test COMMAND subproject_test)
EOF
cmake -S "${sub_dir}" -B "${sub_dir}/build_subdir" -DCMAKE_BUILD_TYPE=Release \
  -DUSE_FETCHCONTENT=OFF "$@"
test ! -e "${sub_dir}/build_subdir/_deps/libwebp-build"
test "$(ctest --test-dir "${sub_dir}/build_subdir" -N | grep -c '^  Test #')" -eq 1

cmake -S "${sub_dir}" -B "${sub_dir}/build_fc" -DCMAKE_BUILD_TYPE=Release \
  -DUSE_FETCHCONTENT=ON "$@"
cmake --build "${sub_dir}/build_fc" -j"${JOBS}"
test ! -e "${sub_dir}/build_fc/_deps/libwebp_rs-build/libwebp_capi.a"
test ! -e "${sub_dir}/build_fc/_deps/libwebp-build"
test "$(ctest --test-dir "${sub_dir}/build_fc" -N | grep -c '^  Test #')" -eq 1
ctest --test-dir "${sub_dir}/build_fc" --output-on-failure
