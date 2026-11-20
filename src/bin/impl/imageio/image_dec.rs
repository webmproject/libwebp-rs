// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Generic image-type guessing.

use crate::example_format_decode::jpegdec::ReadJPEG;
use crate::example_format_decode::metadata::Metadata;
use crate::example_format_decode::pngdec::ReadPNG;
use crate::example_format_decode::pnmdec::ReadPNM;
use crate::example_format_decode::tiffdec::ReadTIFF;
use crate::example_format_decode::webpdec::ReadWebP;
use webp_rs::webp::encode::WebPPicture;

use libc::{c_char, c_int, size_t};
use std::ffi::CString;
use std::sync::OnceLock;

// Ported from image_dec.h
/// Input file formats.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum WebPInputFileFormat {
    Png = 0,
    Jpeg,
    Tiff,
    Webp,
    Pnm,
    Unsupported,
}

// Ported from image_dec.h
/// Signature for common image-reading functions (ReadPNG, ReadJPEG, ...)
pub type WebPImageReader = Option<
    unsafe extern "C" fn(
        data: *const u8,
        data_size: size_t,
        pic: *mut WebPPicture,
        keep_alpha: c_int,
        metadata: *mut Metadata,
    ) -> c_int,
>;

#[unsafe(no_mangle)]
pub extern "C" fn WebPGetEnabledInputFileFormats() -> *const c_char {
    // OnceLock ensures this string is built exactly once and safely kept in memory.
    static FORMATS: OnceLock<CString> = OnceLock::new();

    FORMATS
        .get_or_init(|| {
            let mut s = String::from("WebP");

            if cfg!(feature = "have_jpeg") {
                s.push_str(", JPEG");
            }
            if cfg!(feature = "have_png") {
                s.push_str(", PNG");
            }

            s.push_str(", PNM (PGM, PPM, PAM)");

            if cfg!(feature = "have_tiff") {
                s.push_str(", TIFF");
            }
            if cfg!(feature = "have_wincodec") {
                s.push_str(", Windows Imaging Component (WIC)");
            }

            CString::new(s).expect("String contained null bytes")
        })
        .as_ptr()
}

#[inline(always)]
fn get_be32(buf: &[u8]) -> u32 {
    ((buf[0] as u32) << 24) | ((buf[1] as u32) << 16) | ((buf[2] as u32) << 8) | (buf[3] as u32)
}

/// Try to infer the image format. 'data_size' should be larger than 12.
/// Returns WebPInputFileFormat::Unsupported if format can't be guess safely.
#[unsafe(no_mangle)]
pub extern "C" fn WebPGuessImageType(data: *const u8, data_size: size_t) -> WebPInputFileFormat {
    let mut format = WebPInputFileFormat::Unsupported;
    if !data.is_null() && data_size >= 12 {
        let data_slice = unsafe { std::slice::from_raw_parts(data, data_size) };
        let magic1 = get_be32(&data_slice[0..4]);
        let magic2 = get_be32(&data_slice[8..12]);
        if magic1 == 0x89504E47 {
            format = WebPInputFileFormat::Png;
        } else if (magic1 >= 0xFFD8FF00) && (magic1 <= 0xFFD8FFFF) {
            format = WebPInputFileFormat::Jpeg;
        } else if magic1 == 0x49492A00 || magic1 == 0x4D4D002A {
            format = WebPInputFileFormat::Tiff;
        } else if magic1 == 0x52494646 && magic2 == 0x57454250 {
            format = WebPInputFileFormat::Webp;
        } else if ((magic1 >> 24) & 0xff) == b'P' as u32 {
            let type_char = (magic1 >> 16) & 0xff;
            // we only support 'P5 -> P7' for now.
            if (type_char >= b'5' as u32) && (type_char <= b'7' as u32) {
                format = WebPInputFileFormat::Pnm;
            }
        }
    }
    format
}

unsafe extern "C" fn fail_reader(
    _data: *const u8,
    _data_size: size_t,
    _pic: *mut WebPPicture,
    _keep_alpha: c_int,
    _metadata: *mut Metadata,
) -> c_int {
    0
}

/// Return the reader associated to a given file format.
///
/// NOTE: We take c_int instead of WebPInputFileFormat because C code (including
/// tests) might pass invalid enum values. In Rust, passing a value that is not
/// one of the enum variants is undefined behavior, even for #[repr(C)] enums.
#[unsafe(no_mangle)]
pub extern "C" fn WebPGetImageReader(format: c_int) -> WebPImageReader {
    match format {
        f if f == WebPInputFileFormat::Png as c_int => Some(ReadPNG),
        f if f == WebPInputFileFormat::Jpeg as c_int => Some(ReadJPEG),
        f if f == WebPInputFileFormat::Tiff as c_int => Some(ReadTIFF),
        f if f == WebPInputFileFormat::Webp as c_int => Some(ReadWebP),
        f if f == WebPInputFileFormat::Pnm as c_int => Some(ReadPNM),
        _ => Some(fail_reader),
    }
}

/// This function is similar to WebPGuessImageType(), but returns a
/// suitable reader function. The returned reader is never NULL, but
/// unknown formats will return an always-failing valid reader.
#[unsafe(no_mangle)]
pub extern "C" fn WebPGuessImageReader(data: *const u8, data_size: size_t) -> WebPImageReader {
    WebPGetImageReader(WebPGuessImageType(data, data_size) as c_int)
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_webp_guess_image_type() {
        let png_magic = [0x89, b'P', b'N', b'G', 0, 0, 0, 0, 0, 0, 0, 0];
        expect_eq!(
            WebPGuessImageType(png_magic.as_ptr(), png_magic.len()),
            WebPInputFileFormat::Png
        );

        let jpeg_magic = [0xFF, 0xD8, 0xFF, 0xAA, 0, 0, 0, 0, 0, 0, 0, 0];
        expect_eq!(
            WebPGuessImageType(jpeg_magic.as_ptr(), jpeg_magic.len()),
            WebPInputFileFormat::Jpeg
        );

        let tiff_magic_ii = [0x49, 0x49, 0x2A, 0x00, 0, 0, 0, 0, 0, 0, 0, 0];
        expect_eq!(
            WebPGuessImageType(tiff_magic_ii.as_ptr(), tiff_magic_ii.len()),
            WebPInputFileFormat::Tiff
        );

        let tiff_magic_mm = [0x4D, 0x4D, 0x00, 0x2A, 0, 0, 0, 0, 0, 0, 0, 0];
        expect_eq!(
            WebPGuessImageType(tiff_magic_mm.as_ptr(), tiff_magic_mm.len()),
            WebPInputFileFormat::Tiff
        );

        let webp_magic = [b'R', b'I', b'F', b'F', 0, 0, 0, 0, b'W', b'E', b'B', b'P'];
        expect_eq!(
            WebPGuessImageType(webp_magic.as_ptr(), webp_magic.len()),
            WebPInputFileFormat::Webp
        );

        // Only versions 5->7 are supported for PNM
        let pnm_magic = [b'P', b'4', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        expect_eq!(
            WebPGuessImageType(pnm_magic.as_ptr(), pnm_magic.len()),
            WebPInputFileFormat::Unsupported
        );

        let pnm_magic = [b'P', b'5', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        expect_eq!(
            WebPGuessImageType(pnm_magic.as_ptr(), pnm_magic.len()),
            WebPInputFileFormat::Pnm
        );

        let pnm_magic = [b'P', b'6', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        expect_eq!(
            WebPGuessImageType(pnm_magic.as_ptr(), pnm_magic.len()),
            WebPInputFileFormat::Pnm
        );

        let pnm_magic = [b'P', b'7', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        expect_eq!(
            WebPGuessImageType(pnm_magic.as_ptr(), pnm_magic.len()),
            WebPInputFileFormat::Pnm
        );

        let pnm_magic = [b'P', b'8', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        expect_eq!(
            WebPGuessImageType(pnm_magic.as_ptr(), pnm_magic.len()),
            WebPInputFileFormat::Unsupported
        );

        let unknown = [0; 12];
        expect_eq!(
            WebPGuessImageType(unknown.as_ptr(), unknown.len()),
            WebPInputFileFormat::Unsupported
        );

        expect_eq!(WebPGuessImageType(std::ptr::null(), 0), WebPInputFileFormat::Unsupported);
    }

    #[gtest]
    fn test_webp_get_image_reader() {
        expect_eq!(
            WebPGetImageReader(WebPInputFileFormat::Png as c_int).map(|f| f as *const ()),
            Some(ReadPNG as *const ())
        );
        expect_eq!(
            WebPGetImageReader(WebPInputFileFormat::Jpeg as c_int).map(|f| f as *const ()),
            Some(ReadJPEG as *const ())
        );
        expect_eq!(
            WebPGetImageReader(WebPInputFileFormat::Tiff as c_int).map(|f| f as *const ()),
            Some(ReadTIFF as *const ())
        );
        expect_eq!(
            WebPGetImageReader(WebPInputFileFormat::Webp as c_int).map(|f| f as *const ()),
            Some(ReadWebP as *const ())
        );
        expect_eq!(
            WebPGetImageReader(WebPInputFileFormat::Pnm as c_int).map(|f| f as *const ()),
            Some(ReadPNM as *const ())
        );
        expect_eq!(
            WebPGetImageReader(WebPInputFileFormat::Unsupported as c_int).map(|f| f as *const ()),
            Some(fail_reader as *const ())
        );
        expect_eq!(
            WebPGetImageReader(-123).map(|f| f as *const ()),
            Some(fail_reader as *const ())
        );
    }
}
