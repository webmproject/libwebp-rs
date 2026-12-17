// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! PNG decode.

#![deny(unsafe_code)]

#[cfg(feature = "have_png")]
#[doc(hidden)]
pub use crate::example_format_decode::pngdec_impl::process_raw_profile;

/// Only used by tests; `HexStringToBytes()` is not part of the pngdec.h API.
#[cfg(feature = "have_png")]
pub use crate::example_format_decode::pngdec_impl::HexStringToBytes;

pub use crate::example_format_decode::pngdec_impl::{ReadPNG, ReadPngDimensions};

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    #[allow(unsafe_code)]
    fn test_read_png_null() {
        // SAFETY: `ReadPNG` returns 0 before dereferencing any pointer when
        // `pic` is null.
        let ret =
            unsafe { ReadPNG(std::ptr::null(), 0, std::ptr::null_mut(), 0, std::ptr::null_mut()) };
        expect_eq!(ret, 0);
    }
}
