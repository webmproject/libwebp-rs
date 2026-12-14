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

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build build --target cargo-build_webp_rs -j"${JOBS}"
cmake --build build --target cargo-build_sharpyuv_rs -j"${JOBS}"
cmake --build build --target cargo-build_anim_diff cargo-build_cwebp cargo-build_dwebp cargo-build_gif2webp cargo-build_webpmux -j"${JOBS}"
cmake --build build -j"${JOBS}"
ctest --test-dir build --output-on-failure
