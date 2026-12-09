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

fn enabled_input_file_formats_with_nul() -> &'static str {
    // OnceLock ensures this string is built exactly once and safely kept in memory.
    static FORMATS: OnceLock<String> = OnceLock::new();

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

            s.push('\0');
            s
        })
        .as_str()
}

/// Returns a comma-separated list of enabled input image formats.
#[must_use]
pub fn enabled_input_file_formats() -> &'static str {
    let with_nul = enabled_input_file_formats_with_nul();
    with_nul.strip_suffix('\0').unwrap_or(with_nul)
}

/// Returns a comma-separated NUL-terminated string of enabled input formats.
// SAFETY: Declared in imageio/image_dec.h; `prefix!` ensures the exported
// symbol name is globally unique under `capi_prefix` and matches the C ABI.
#[unsafe(export_name = prefix!(WebPGetEnabledInputFileFormats))]
pub extern "C" fn WebPGetEnabledInputFileFormats() -> *const c_char {
    enabled_input_file_formats_with_nul().as_ptr().cast::<c_char>()
}

/// Infers the image format from the leading bytes of `data`.
///
/// Returns [`WebPInputFileFormat::Unsupported`] when `data` is shorter than
/// 12 bytes or does not match a known image signature.
#[must_use]
pub fn guess_image_type(data: &[u8]) -> WebPInputFileFormat {
    let Some(header) = data.get(..12) else {
        return WebPInputFileFormat::Unsupported;
    };
    match header {
        [0x89, b'P', b'N', b'G', ..] => WebPInputFileFormat::Png,
        [0xFF, 0xD8, 0xFF, _, ..] => WebPInputFileFormat::Jpeg,
        [b'I', b'I', 0x2A, 0x00, ..] | [b'M', b'M', 0x00, 0x2A, ..] => WebPInputFileFormat::Tiff,
        [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'E', b'B', b'P'] => WebPInputFileFormat::Webp,
        [b'P', b'5'..=b'7', ..] => WebPInputFileFormat::Pnm,
        _ => WebPInputFileFormat::Unsupported,
    }
}

/// Tries to infer the image format. `data_size` must be at least 12.
///
/// Returns [`WebPInputFileFormat::Unsupported`] if `data` is null,
/// `data_size < 12`, or the format cannot be guessed safely.
///
/// # Safety
///
/// When `data` is non-null and `data_size >= 12`, the caller must ensure that
/// `data` points to at least 12 consecutive initialized `u8` bytes within a
/// single live allocation, valid for reads for the duration of this call, and
/// not mutated concurrently by any access path.
// SAFETY: Declared in imageio/image_dec.h; `prefix!` ensures the exported
// symbol name is globally unique under `capi_prefix` and matches the C ABI.
#[unsafe(export_name = prefix!(WebPGuessImageType))]
pub unsafe extern "C" fn WebPGuessImageType(
    data: *const u8,
    data_size: size_t,
) -> WebPInputFileFormat {
    if data.is_null() || data_size < 12 {
        return WebPInputFileFormat::Unsupported;
    }
    // SAFETY: `data` is non-null (checked above), `u8` has 1-byte alignment,
    // `12 <= isize::MAX as usize`, and by this function's `# Safety` contract
    // (`data_size >= 12`) `data` points to 12 consecutive initialized `u8`
    // bytes within a single live allocation that are not mutated during this
    // call.
    let header = unsafe { std::slice::from_raw_parts(data, 12) };
    guess_image_type(header)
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

/// Returns the reader associated with a given file format.
///
/// NOTE: Takes `c_int` instead of `WebPInputFileFormat` because C code
/// (including tests) might pass invalid enum values. In Rust, passing a value
/// that is not one of the enum variants is undefined behavior, even for
/// `#[repr(C)]` enums.
// SAFETY: Declared in imageio/image_dec.h; `prefix!` ensures the exported
// symbol name is globally unique under `capi_prefix` and matches the C ABI.
#[unsafe(export_name = prefix!(WebPGetImageReader))]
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

/// Infers the image format from `data` and returns a suitable reader function.
///
/// The returned reader is never `None`; unknown or short inputs return an
/// always-failing valid reader.
#[must_use]
pub fn guess_image_reader(data: &[u8]) -> WebPImageReader {
    WebPGetImageReader(guess_image_type(data) as c_int)
}

/// Similar to [`WebPGuessImageType`], returning a suitable reader function.
///
/// The returned reader is never `None`, and unknown formats return an
/// always-failing valid reader.
///
/// # Safety
///
/// Same preconditions as [`WebPGuessImageType`]: when `data` is non-null and
/// `data_size >= 12`, the caller must ensure that `data` points to at least 12
/// consecutive initialized `u8` bytes within a single live allocation, valid
/// for reads for the duration of this call, and not mutated concurrently by
/// any access path.
// SAFETY: Declared in imageio/image_dec.h; `prefix!` ensures the exported
// symbol name is globally unique under `capi_prefix` and matches the C ABI.
#[unsafe(export_name = prefix!(WebPGuessImageReader))]
pub unsafe extern "C" fn WebPGuessImageReader(
    data: *const u8,
    data_size: size_t,
) -> WebPImageReader {
    // SAFETY: This function's `# Safety` contract guarantees the identical
    // preconditions on `(data, data_size)` required by `WebPGuessImageType`.
    let format = unsafe { WebPGuessImageType(data, data_size) };
    WebPGetImageReader(format as c_int)
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::ffi::CStr;

    #[gtest]
    fn test_guess_image_type() {
        let png_magic = [0x89, b'P', b'N', b'G', 0, 0, 0, 0, 0, 0, 0, 0];
        expect_eq!(guess_image_type(&png_magic), WebPInputFileFormat::Png);

        for tail in [0x00, 0xAA, 0xE0, 0xFF] {
            let jpeg_magic = [0xFF, 0xD8, 0xFF, tail, 0, 0, 0, 0, 0, 0, 0, 0];
            expect_eq!(guess_image_type(&jpeg_magic), WebPInputFileFormat::Jpeg);
        }

        let tiff_magic_ii = [0x49, 0x49, 0x2A, 0x00, 0, 0, 0, 0, 0, 0, 0, 0];
        expect_eq!(guess_image_type(&tiff_magic_ii), WebPInputFileFormat::Tiff);

        let tiff_magic_mm = [0x4D, 0x4D, 0x00, 0x2A, 0, 0, 0, 0, 0, 0, 0, 0];
        expect_eq!(guess_image_type(&tiff_magic_mm), WebPInputFileFormat::Tiff);

        let webp_magic = [b'R', b'I', b'F', b'F', 1, 2, 3, 4, b'W', b'E', b'B', b'P'];
        expect_eq!(guess_image_type(&webp_magic), WebPInputFileFormat::Webp);

        // Only versions 5->7 are supported for PNM.
        for version in [b'1', b'4', b'8'] {
            let pnm_magic = [b'P', version, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            expect_eq!(guess_image_type(&pnm_magic), WebPInputFileFormat::Unsupported);
        }
        for version in [b'5', b'6', b'7'] {
            let pnm_magic = [b'P', version, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            expect_eq!(guess_image_type(&pnm_magic), WebPInputFileFormat::Pnm);
        }

        let unknown = [0; 12];
        expect_eq!(guess_image_type(&unknown), WebPInputFileFormat::Unsupported);

        // Inputs shorter than 12 bytes must return Unsupported even with a matching prefix.
        expect_eq!(guess_image_type(&[]), WebPInputFileFormat::Unsupported);
        expect_eq!(guess_image_type(&png_magic[..11]), WebPInputFileFormat::Unsupported);
        expect_eq!(guess_image_type(&webp_magic[..11]), WebPInputFileFormat::Unsupported);
    }

    #[gtest]
    fn test_guess_image_reader() {
        let png_magic = [0x89, b'P', b'N', b'G', 0, 0, 0, 0, 0, 0, 0, 0];
        expect_eq!(
            guess_image_reader(&png_magic).map(|f| f as *const ()),
            Some(ReadPNG as *const ())
        );
        expect_eq!(
            guess_image_reader(&png_magic[..11]).map(|f| f as *const ()),
            Some(fail_reader as *const ())
        );
    }

    #[gtest]
    fn test_enabled_input_file_formats() {
        let formats = enabled_input_file_formats();
        expect_true!(formats.starts_with("WebP"));
        expect_true!(formats.contains("PNM (PGM, PPM, PAM)"));
        expect_eq!(formats.contains(", JPEG"), cfg!(feature = "have_jpeg"));
        expect_eq!(formats.contains(", PNG"), cfg!(feature = "have_png"));
        expect_eq!(formats.contains(", TIFF"), cfg!(feature = "have_tiff"));
        expect_eq!(
            formats.contains(", Windows Imaging Component (WIC)"),
            cfg!(feature = "have_wincodec")
        );
    }

    #[gtest]
    fn test_webp_get_enabled_input_file_formats_cstr() {
        let ptr = WebPGetEnabledInputFileFormats();
        expect_false!(ptr.is_null());
        // SAFETY: `WebPGetEnabledInputFileFormats` returns a static NUL-terminated string.
        let cstr = unsafe { CStr::from_ptr(ptr) };
        expect_eq!(cstr.to_str().ok(), Some(enabled_input_file_formats()));
    }

    #[gtest]
    fn test_webp_guess_image_ffi_boundaries() {
        // SAFETY: Null pointers and lengths < 12 return Unsupported without reading `data`.
        unsafe {
            expect_eq!(WebPGuessImageType(std::ptr::null(), 0), WebPInputFileFormat::Unsupported);
            expect_eq!(WebPGuessImageType(std::ptr::null(), 12), WebPInputFileFormat::Unsupported);
            expect_eq!(
                WebPGuessImageReader(std::ptr::null(), 12).map(|f| f as *const ()),
                Some(fail_reader as *const ())
            );
        }

        let short = [0x89, b'P', b'N', b'G', 0, 0, 0, 0, 0, 0, 0];
        // SAFETY: `short` is 11 bytes (`< 12`), so `WebPGuessImageType` does not read it.
        expect_eq!(
            unsafe { WebPGuessImageType(short.as_ptr(), short.len()) },
            WebPInputFileFormat::Unsupported
        );

        let png_header = [0x89, b'P', b'N', b'G', 0, 0, 0, 0, 0, 0, 0, 0];
        // SAFETY: `png_header` holds 12 initialized bytes; `usize::MAX` verifies only the
        // 12-byte header is sliced (slicing `usize::MAX` would be immediate UB).
        expect_eq!(
            unsafe { WebPGuessImageType(png_header.as_ptr(), usize::MAX) },
            WebPInputFileFormat::Png
        );

        let webp_header = [b'R', b'I', b'F', b'F', 0, 0, 0, 0, b'W', b'E', b'B', b'P'];
        // SAFETY: `webp_header` holds 12 initialized bytes valid for reads.
        expect_eq!(
            unsafe { WebPGuessImageReader(webp_header.as_ptr(), webp_header.len()) }
                .map(|f| f as *const ()),
            Some(ReadWebP as *const ())
        );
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
