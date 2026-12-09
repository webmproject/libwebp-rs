// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! All-in-one library to save PNG/JPEG/WebP/TIFF/WIC images.

use libc::{c_char, c_int, FILE};
use webp_rs::webp::decode::WebPDecBuffer;

/// Output types
#[repr(C)]
#[allow(non_camel_case_types)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum WebPOutputFileFormat {
    PNG = 0,
    PAM,
    PPM,
    PGM,
    BMP,
    TIFF,
    RAW_YUV,
    /// this is for experimenting only
    ALPHA_PLANE_ONLY,
    /// forced colorspace output (for testing, mostly)
    RGB,
    RGBA,
    BGR,
    BGRA,
    ARGB,
    RGBA_4444,
    RGB_565,
    rgbA,
    bgrA,
    Argb,
    rgbA_4444,
    YUV,
    YUVA,
}

pub use crate::example_format_decode::image_enc_impl::{
    WebPWrite16bAsPGM, WebPWriteAlphaPlane, WebPWritePAM, WebPWritePGM, WebPWritePPM, WebPWriteYUV,
};

pub use super::image_enc_impl::*;

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_webp_output_file_format_values() {
        expect_eq!(WebPOutputFileFormat::PNG as c_int, 0);
        expect_eq!(WebPOutputFileFormat::PAM as c_int, 1);
        expect_eq!(WebPOutputFileFormat::PPM as c_int, 2);
        expect_eq!(WebPOutputFileFormat::PGM as c_int, 3);
        expect_eq!(WebPOutputFileFormat::BMP as c_int, 4);
        expect_eq!(WebPOutputFileFormat::TIFF as c_int, 5);
        expect_eq!(WebPOutputFileFormat::RAW_YUV as c_int, 6);
        expect_eq!(WebPOutputFileFormat::ALPHA_PLANE_ONLY as c_int, 7);
        expect_eq!(WebPOutputFileFormat::RGB as c_int, 8);
        expect_eq!(WebPOutputFileFormat::RGBA as c_int, 9);
        expect_eq!(WebPOutputFileFormat::BGR as c_int, 10);
        expect_eq!(WebPOutputFileFormat::BGRA as c_int, 11);
        expect_eq!(WebPOutputFileFormat::ARGB as c_int, 12);
        expect_eq!(WebPOutputFileFormat::RGBA_4444 as c_int, 13);
        expect_eq!(WebPOutputFileFormat::RGB_565 as c_int, 14);
        expect_eq!(WebPOutputFileFormat::rgbA as c_int, 15);
        expect_eq!(WebPOutputFileFormat::bgrA as c_int, 16);
        expect_eq!(WebPOutputFileFormat::Argb as c_int, 17);
        expect_eq!(WebPOutputFileFormat::rgbA_4444 as c_int, 18);
        expect_eq!(WebPOutputFileFormat::YUV as c_int, 19);
        expect_eq!(WebPOutputFileFormat::YUVA as c_int, 20);
    }

    #[gtest]
    fn test_webp_output_file_format_traits() {
        let fmt = WebPOutputFileFormat::PNG;
        let fmt_clone = fmt.clone();
        let fmt_copy = fmt;
        expect_eq!(fmt, fmt_clone);
        expect_eq!(fmt, fmt_copy);
        expect_ne!(fmt, WebPOutputFileFormat::PAM);

        let debug_str = format!("{:?}", fmt);
        expect_eq!(debug_str, "PNG");
    }
}
