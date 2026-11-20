# Copyright 2026 Google LLC
#
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file or at
# https://developers.google.com/open-source/licenses/bsd

cmake_minimum_required(VERSION 3.22)
project(libwebp-rs LANGUAGES C)

if(NOT TARGET Corrosion::Corrosion)
  include(FetchContent)
  FetchContent_Declare(
    Corrosion
    EXCLUDE_FROM_ALL
    GIT_REPOSITORY https://github.com/corrosion-rs/corrosion.git
    GIT_TAG v0.6.1
    GIT_SHALLOW ON)
  FetchContent_MakeAvailable(Corrosion)
endif()

corrosion_import_crate(MANIFEST_PATH "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml")

set(PREFIX_LIB "${CMAKE_CURRENT_BINARY_DIR}/libwebp_capi_prefix.a")

add_custom_command(
  OUTPUT "${PREFIX_LIB}"
  COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:webp_rs-static> "${PREFIX_LIB}"
  DEPENDS webp_rs-static
  COMMENT "Copying webp_rs-static to libwebp_capi_prefix.a"
  VERBATIM
)

add_custom_target(webp_capi_prefix_target DEPENDS "${PREFIX_LIB}")

configure_file(src/webp/decode.h webp_rs/decode.h)
configure_file(src/webp/decode_prefix.h webp_rs/decode_prefix.h)
configure_file(src/webp/demux.h webp_rs/demux.h)
configure_file(src/webp/demux_prefix.h webp_rs/demux_prefix.h)
configure_file(src/webp/encode.h webp_rs/encode.h)
configure_file(src/webp/encode_prefix.h webp_rs/encode_prefix.h)
configure_file(src/webp/format_constants.h webp_rs/format_constants.h)
configure_file(src/webp/mux.h webp_rs/mux.h)
configure_file(src/webp/mux_prefix.h webp_rs/mux_prefix.h)
configure_file(src/webp/mux_types.h webp_rs/mux_types.h)
configure_file(src/webp/mux_types_prefix.h webp_rs/mux_types_prefix.h)
configure_file(src/webp/types.h webp_rs/types.h)
configure_file(src/webp/types_prefix.h webp_rs/types_prefix.h)

add_library(webp_capi_prefix STATIC IMPORTED GLOBAL)
add_dependencies(webp_capi_prefix webp_capi_prefix_target)
set_target_properties(
  webp_capi_prefix
  PROPERTIES
    IMPORTED_LOCATION "${PREFIX_LIB}"
)

set(NO_PREFIX_CARGO_DIR "${CMAKE_CURRENT_BINARY_DIR}/cargo_no_prefix")
set(NO_PREFIX_LIB "${CMAKE_CURRENT_BINARY_DIR}/libwebp_capi.a")
set(
  NO_PREFIX_FEATURES
  "fancy_upsampling,webp_use_thread,webp_near_lossless,use_static_tables,use_gamma_compression,use_inverse_alpha_table"
)

add_custom_command(
  OUTPUT "${NO_PREFIX_LIB}"
  COMMAND
    cargo build --release --package libwebp-rs --lib --no-default-features
    --features "${NO_PREFIX_FEATURES}"
    --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
    --target-dir "${NO_PREFIX_CARGO_DIR}"
  COMMAND
    ${CMAKE_COMMAND} -E copy
    "${NO_PREFIX_CARGO_DIR}/release/${CMAKE_STATIC_LIBRARY_PREFIX}webp_rs${CMAKE_STATIC_LIBRARY_SUFFIX}"
    "${NO_PREFIX_LIB}"
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  COMMENT "Building libwebp_capi.a without capi_prefix"
  VERBATIM
)

add_custom_target(webp_capi_target DEPENDS "${NO_PREFIX_LIB}")

add_library(webp_capi STATIC IMPORTED GLOBAL)
add_dependencies(webp_capi webp_capi_target)
set_target_properties(
  webp_capi
  PROPERTIES
    IMPORTED_LOCATION "${NO_PREFIX_LIB}"
)

find_package(Threads REQUIRED)
foreach(lib IN ITEMS webp_capi webp_capi_prefix)
  target_include_directories(${lib} INTERFACE "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(${lib} INTERFACE Threads::Threads)
  if(UNIX AND NOT APPLE)
    target_link_libraries(${lib} INTERFACE m dl)
  endif()
endforeach()

enable_testing()

if(NOT TARGET webp AND NOT TARGET WebP::webp)
  find_package(WebP 1.6.0 QUIET)
endif()
if(TARGET WebP::webp)
  set(LIBWEBP_TARGET WebP::webp)
elseif(TARGET webp)
  set(LIBWEBP_TARGET webp)
else()
  include(FetchContent)
  FetchContent_Declare(
    libwebp
    EXCLUDE_FROM_ALL
    GIT_REPOSITORY https://chromium.googlesource.com/webm/libwebp
    GIT_TAG main
    GIT_SHALLOW ON)
  set(WEBP_BUILD_ANIM_UTILS OFF CACHE INTERNAL "")
  set(WEBP_BUILD_CWEBP OFF CACHE INTERNAL "")
  set(WEBP_BUILD_DWEBP OFF CACHE INTERNAL "")
  set(WEBP_BUILD_EXTRAS OFF CACHE INTERNAL "")
  set(WEBP_BUILD_FUZZTEST OFF CACHE INTERNAL "")
  set(WEBP_BUILD_GIF2WEBP OFF CACHE INTERNAL "")
  set(WEBP_BUILD_IMG2WEBP OFF CACHE INTERNAL "")
  set(WEBP_BUILD_VWEBP OFF CACHE INTERNAL "")
  set(WEBP_BUILD_WEBPINFO OFF CACHE INTERNAL "")
  set(WEBP_BUILD_WEBPMUX OFF CACHE INTERNAL "")
  FetchContent_MakeAvailable(libwebp)
  set(LIBWEBP_TARGET webp)
endif()

add_executable(libwebp_rs_no_prefix_test tests/libwebp_rs_no_prefix_test.c)
target_link_libraries(libwebp_rs_no_prefix_test PRIVATE webp_capi)
add_test(NAME libwebp_rs_no_prefix_test COMMAND libwebp_rs_no_prefix_test)

add_executable(libwebp_rs_prefix_no_libwebp_test tests/libwebp_rs_prefix_no_libwebp_test.c)
target_link_libraries(libwebp_rs_prefix_no_libwebp_test PRIVATE webp_capi_prefix)
add_test(NAME libwebp_rs_prefix_no_libwebp_test COMMAND libwebp_rs_prefix_no_libwebp_test)

add_executable(libwebp_rs_prefix_with_libwebp_test tests/libwebp_rs_prefix_with_libwebp_test.c)
target_link_libraries(libwebp_rs_prefix_with_libwebp_test PRIVATE ${LIBWEBP_TARGET} webp_capi_prefix)
add_test(NAME libwebp_rs_prefix_with_libwebp_test COMMAND libwebp_rs_prefix_with_libwebp_test)

foreach(bin_name IN ITEMS anim_diff cwebp dwebp gif2webp webpmux)
  add_test(NAME "${bin_name}_version" COMMAND $<TARGET_FILE:${bin_name}> -version)
endforeach()

add_test(
  NAME cargo_test
  COMMAND
    cargo test --workspace
    --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
    --target-dir "${CMAKE_CURRENT_BINARY_DIR}/cargo_test"
)
