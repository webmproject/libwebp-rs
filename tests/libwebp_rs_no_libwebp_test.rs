// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

use webp_rs::webp::decode::WebPGetDecoderVersion;

#[test]
fn version_test() {
    // The libwebp-rs version should be 1.6.0.
    assert_eq!(WebPGetDecoderVersion(), 0x010600);
}
