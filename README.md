# libwebp-rs

This repository is an experimental early release of a Rust rewrite of
[libwebp](https://github.com/webmproject/libwebp). External contributions are
not yet accepted.

## Building and Testing

### Cargo

Build the `webp` library only:

```sh
cargo build --release --package libwebp-rs --lib
```

Build the `sharpyuv` library only:

```sh
cargo build --release --package libsharpyuv-rs --lib
```

Build the binaries (`anim_diff`, `cwebp`, `dwebp`, `gif2webp`, `webpmux`):

```sh
cargo build --release --bins
```

Build and run the tests:

```sh
cargo test --workspace
```

### CMake

Configure the build directory:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```

Build the `webp` library only:

```sh
cmake --build build --target cargo-build_webp_rs
```

Build the `sharpyuv` library only:

```sh
cmake --build build --target cargo-build_sharpyuv_rs
```

Build the binaries (`anim_diff`, `cwebp`, `dwebp`, `gif2webp`, `webpmux`):

```sh
cmake --build build --target cargo-build_anim_diff cargo-build_cwebp cargo-build_dwebp cargo-build_gif2webp cargo-build_webpmux
```

Build and run the tests:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWEBP_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

CMake exposes the same `WEBP_BUILD_ANIM_UTILS`, `WEBP_BUILD_CWEBP`,
`WEBP_BUILD_DWEBP`, `WEBP_BUILD_GIF2WEBP`, `WEBP_BUILD_WEBPMUX` (default `ON`),
and `WEBP_BUILD_TESTS` (default `OFF`) options as libwebp. When embedding
libwebp-rs alongside libwebp via `FetchContent` or `add_subdirectory()`, set
those options to `OFF` (as scoped normal variables under CMP0077 if libwebp
needs different values) and link `webp_capi_prefix` to avoid target and symbol
conflicts.

## License

Use of this source code is governed by a BSD-style license that can be found in
the [LICENSE](LICENSE) file or at
https://developers.google.com/open-source/licenses/bsd.
