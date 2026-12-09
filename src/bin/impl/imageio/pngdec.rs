// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! PNG decode.

use libc::{c_int, size_t};

use crate::example_format_decode::metadata::Metadata;
#[cfg(feature = "have_png")]
#[doc(hidden)]
pub use crate::example_format_decode::pngdec_impl::process_raw_profile;
use webp_rs::webp::encode::WebPPicture;

pub use super::pngdec_impl::*;

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_read_png_null() {
        let ret =
            unsafe { ReadPNG(std::ptr::null(), 0, std::ptr::null_mut(), 0, std::ptr::null_mut()) };
        expect_eq!(ret, 0);
    }
}
