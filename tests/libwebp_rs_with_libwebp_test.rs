// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#![cfg(feature = "test_with_libwebp")]

use std::ffi::c_int;

// Cannot use the following from libwebp-rs because the symbol conflicts
// with libwebp:
//
//   use webp_rs::webp::decode::WebPGetDecoderVersion;
//
// So webp_rs::webp::decode::WebPGetDecoderVersion() can be used but
// the qualifier has to stay.

// Original libwebp library.
unsafe extern "C" {
    pub fn WebPGetDecoderVersion() -> c_int;
}

#[test]
fn version_test() {
    // The libwebp version is 1.6.0.
    assert_eq!(unsafe { WebPGetDecoderVersion() }, 0x010600);
    // The libwebp-rs version should be the same.
    assert_eq!(webp_rs::webp::decode::WebPGetDecoderVersion(), 0x010600);
}
