# Copyright 2026 Google LLC
#
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file or at
# https://developers.google.com/open-source/licenses/bsd

cmake_minimum_required(VERSION 3.22)
project(libwebp-rs LANGUAGES C)

option(WEBP_BUILD_ANIM_UTILS "Build animation utilities." ON)
option(WEBP_BUILD_CWEBP "Build the cwebp command line tool." ON)
option(WEBP_BUILD_DWEBP "Build the dwebp command line tool." ON)
option(WEBP_BUILD_GIF2WEBP "Build the gif2webp conversion tool." ON)
option(WEBP_BUILD_WEBPMUX "Build the webpmux command line tool." ON)
option(WEBP_BUILD_TESTS "Build the unit tests." OFF)

if(NOT COMMAND corrosion_import_crate)
  include(FetchContent)
  FetchContent_Declare(
    Corrosion
    EXCLUDE_FROM_ALL
    GIT_REPOSITORY https://github.com/corrosion-rs/corrosion.git
    GIT_TAG v0.6.1
    GIT_SHALLOW ON)
  FetchContent_MakeAvailable(Corrosion)
endif()

# Import only staticlib targets via Corrosion; binary targets are added
# individually below so each WEBP_BUILD_* option gates only its own binary.
corrosion_import_crate(
  MANIFEST_PATH "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
  CRATE_TYPES staticlib)

set(
  NO_PREFIX_FEATURES
  "fancy_upsampling,webp_use_thread,webp_near_lossless,use_static_tables,use_gamma_compression,use_inverse_alpha_table"
)

function(_webp_rs_add_bin bin_name features)
  set(bin_cargo_dir "${CMAKE_CURRENT_BINARY_DIR}/cargo_bins")
  set(bin_out "${CMAKE_CURRENT_BINARY_DIR}/${bin_name}${CMAKE_EXECUTABLE_SUFFIX}")
  set(is_debug "$<OR:$<CONFIG:Debug>,$<STREQUAL:$<CONFIG>,>>")
  set(cargo_profile "$<IF:${is_debug},dev,release>")
  set(profile_dir "$<IF:${is_debug},debug,release>")
  add_custom_target(
    "cargo-build_${bin_name}" ALL
    COMMAND
      cargo build
      --profile "${cargo_profile}"
      --package libwebp-rs
      --bin "${bin_name}"
      --no-default-features
      --features "${features}"
      --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
      --target-dir "${bin_cargo_dir}"
    COMMAND
      ${CMAKE_COMMAND} -E copy_if_different
      "${bin_cargo_dir}/${profile_dir}/${bin_name}${CMAKE_EXECUTABLE_SUFFIX}"
      "${bin_out}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    BYPRODUCTS "${bin_out}"
    COMMENT "Building ${bin_name}"
    VERBATIM
  )
  add_executable("${bin_name}" IMPORTED GLOBAL)
  add_dependencies("${bin_name}" "cargo-build_${bin_name}")
  set_target_properties("${bin_name}" PROPERTIES IMPORTED_LOCATION "${bin_out}")
endfunction()

set(_webp_rs_bin_options
  WEBP_BUILD_ANIM_UTILS
  WEBP_BUILD_CWEBP
  WEBP_BUILD_DWEBP
  WEBP_BUILD_GIF2WEBP
  WEBP_BUILD_WEBPMUX)
set(_webp_rs_bin_names
  anim_diff
  cwebp
  dwebp
  gif2webp
  webpmux)
# Every binary compiles src/bin/impl/mod.rs (including gif_ffi.rs), so enable
# webp_have_gif only for GIF-using binaries to avoid requiring system libgif.
set(_webp_rs_gif_bins anim_diff gif2webp)
set(_webp_rs_enabled_bins "")
foreach(opt bin_name IN ZIP_LISTS _webp_rs_bin_options _webp_rs_bin_names)
  if(${opt})
    set(_webp_rs_bin_features "capi_prefix,${NO_PREFIX_FEATURES}")
    if(bin_name IN_LIST _webp_rs_gif_bins)
      string(APPEND _webp_rs_bin_features ",webp_have_gif")
    endif()
    _webp_rs_add_bin("${bin_name}" "${_webp_rs_bin_features}")
    list(APPEND _webp_rs_enabled_bins "${bin_name}")
  endif()
endforeach()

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

if(WEBP_BUILD_TESTS)
  enable_testing()

  function(_webp_rs_fetch_libwebp)
    include(FetchContent)
    FetchContent_Declare(
      libwebp
      EXCLUDE_FROM_ALL
      GIT_REPOSITORY https://chromium.googlesource.com/webm/libwebp
      GIT_TAG main
      GIT_SHALLOW ON)
    # Scope WEBP_BUILD_* as normal variables (honored by option() under CMP0077)
    # so fetching libwebp does not overwrite libwebp-rs's cache entries.
    set(WEBP_BUILD_ANIM_UTILS OFF)
    set(WEBP_BUILD_CWEBP OFF)
    set(WEBP_BUILD_DWEBP OFF)
    set(WEBP_BUILD_EXTRAS OFF)
    set(WEBP_BUILD_FUZZTEST OFF)
    set(WEBP_BUILD_GIF2WEBP OFF)
    set(WEBP_BUILD_IMG2WEBP OFF)
    set(WEBP_BUILD_TESTS OFF)
    set(WEBP_BUILD_VWEBP OFF)
    set(WEBP_BUILD_WEBPINFO OFF)
    set(WEBP_BUILD_WEBPMUX OFF)
    FetchContent_MakeAvailable(libwebp)
  endfunction()

  if(NOT TARGET webp AND NOT TARGET WebP::webp)
    find_package(WebP 1.6.0 QUIET)
  endif()
  if(TARGET WebP::webp)
    set(LIBWEBP_TARGET WebP::webp)
  elseif(TARGET webp)
    set(LIBWEBP_TARGET webp)
  else()
    _webp_rs_fetch_libwebp()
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

  foreach(bin_name IN LISTS _webp_rs_enabled_bins)
    add_test(NAME "${bin_name}_version" COMMAND $<TARGET_FILE:${bin_name}> -version)
  endforeach()

  add_test(
    NAME cargo_test
    COMMAND
      cargo test --workspace
      --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
      --target-dir "${CMAKE_CURRENT_BINARY_DIR}/cargo_test"
  )
endif()
