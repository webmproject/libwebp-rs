// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
// Utilities for animated images

#[cfg(feature = "capi_prefix")]
macro_rules! prefix {
    ($name:expr) => {
        concat!("R_", stringify!($name))
    };
}

#[cfg(not(feature = "capi_prefix"))]
macro_rules! prefix {
    ($name:expr) => {
        stringify!($name)
    };
}

use libc::{c_int, c_void};

#[path = "anim_util_impl.rs"]
mod anim_util_impl;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum AnimatedFileFormat {
    #[default]
    ANIM_GIF = 0,
    ANIM_WEBP = 1,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DecodedFrame {
    pub rgba: *mut u8,       // Decoded and reconstructed full frame.
    pub duration: c_int,     // Frame duration in milliseconds.
    pub is_key_frame: c_int, // True if this frame is a key-frame.
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AnimatedImage {
    pub format: AnimatedFileFormat,
    pub canvas_width: u32,
    pub canvas_height: u32,
    pub bgcolor: u32,
    pub loop_count: u32,
    pub frames: *mut DecodedFrame,
    pub num_frames: u32,
    pub raw_mem: *mut c_void,
}

// Deallocate everything in 'image' (but not the object itself).
pub use anim_util_impl::ClearAnimatedImage;

// Read animated image file into 'AnimatedImage' struct.
// If 'dump_frames' is true, dump frames to 'dump_folder'.
// Previous content of 'image' is obliterated.
// Upon successful return, content of 'image' must be deleted by
// calling 'ClearAnimatedImage'.
pub use anim_util_impl::ReadAnimatedImage;

// Same as 'ReadAnimatedImage', but from a memory buffer.
// filename is only used for log messages.
pub use anim_util_impl::ReadAnimatedImageFromMemory;

// Given two RGBA buffers, calculate max pixel difference and PSNR.
// If 'premultiply' is true, R/G/B values will be pre-multiplied by the
// transparency before comparison.
pub use anim_util_impl::GetDiffAndPSNR;

// Return library versions used by anim_util.
pub use anim_util_impl::GetAnimatedImageVersions;

// Check whether val1 * val2 fits in a size_t. Returns 1 on success.
pub use anim_util_impl::CheckMultiplicationOverflow;

// Check whether val1 + val2 fits in a size_t. Returns 1 on success.
pub use anim_util_impl::CheckAdditionOverflow;

// -----------------------------------------------------------------------------
// ==== RUST PORT ====
// -----------------------------------------------------------------------------

impl Default for DecodedFrame {
    fn default() -> Self {
        Self {
            rgba: std::ptr::null_mut(),
            duration: 0,
            is_key_frame: 0,
        }
    }
}

impl Default for AnimatedImage {
    fn default() -> Self {
        Self {
            format: AnimatedFileFormat::ANIM_GIF,
            canvas_width: 0,
            canvas_height: 0,
            bgcolor: 0,
            loop_count: 0,
            frames: std::ptr::null_mut(),
            num_frames: 0,
            raw_mem: std::ptr::null_mut(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use libc::c_char;
    #[cfg(not(target_os = "windows"))]
    use std::ffi::CString;
    use std::path::Path;
    use std::ptr::{null, null_mut};

    #[gtest]
    fn test_get_animated_image_versions() {
        let mut dec_ver: c_int = 0;
        let mut demux_ver: c_int = 0;
        // SAFETY: `dec_ver` and `demux_ver` are valid writable `c_int` pointers.
        unsafe {
            GetAnimatedImageVersions(&mut dec_ver, &mut demux_ver);
        }
        expect_gt!(dec_ver, 0);
        expect_gt!(demux_ver, 0);
    }

    #[gtest]
    fn test_get_diff_and_psnr_identical() {
        let rgba1 = [10u8, 20, 30, 255, 40, 50, 60, 128];
        let rgba2 = [10u8, 20, 30, 255, 40, 50, 60, 128];
        let mut max_diff: c_int = -1;
        let mut psnr: f64 = 0.0;
        // SAFETY: `rgba1` and `rgba2` hold `2 * 1 * 4 = 8` bytes; `max_diff` and `psnr` are valid.
        unsafe {
            GetDiffAndPSNR(
                rgba1.as_ptr(),
                rgba2.as_ptr(),
                2,
                1,
                1,
                &mut max_diff,
                &mut psnr,
            );
        }
        expect_eq!(max_diff, 0);
        expect_eq!(psnr, 99.0);
    }

    #[gtest]
    fn test_get_diff_and_psnr_premultiply_vs_raw() {
        // Fully transparent pixels with differing RGB values match when premultiplied,
        // and differ when compared raw.
        let rgba1 = [200u8, 100, 50, 0];
        let rgba2 = [10u8, 20, 30, 0];
        let mut max_diff_premul: c_int = -1;
        let mut psnr_premul: f64 = 0.0;
        // SAFETY: `rgba1` and `rgba2` hold `1 * 1 * 4 = 4` bytes; output pointers are valid.
        unsafe {
            GetDiffAndPSNR(
                rgba1.as_ptr(),
                rgba2.as_ptr(),
                1,
                1,
                1,
                &mut max_diff_premul,
                &mut psnr_premul,
            );
        }
        expect_eq!(max_diff_premul, 0);
        expect_eq!(psnr_premul, 99.0);

        let mut max_diff_raw: c_int = -1;
        let mut psnr_raw: f64 = 0.0;
        // SAFETY: `rgba1` and `rgba2` hold `1 * 1 * 4 = 4` bytes; output pointers are valid.
        unsafe {
            GetDiffAndPSNR(
                rgba1.as_ptr(),
                rgba2.as_ptr(),
                1,
                1,
                0,
                &mut max_diff_raw,
                &mut psnr_raw,
            );
        }
        expect_eq!(max_diff_raw, 190);
        expect_gt!(psnr_raw, 0.0);
        expect_lt!(psnr_raw, 99.0);

        // Opaque differing frames produce the expected max channel diff and finite PSNR.
        let opaque1 = [100u8, 50, 25, 255, 10, 20, 30, 255];
        let opaque2 = [110u8, 30, 25, 255, 10, 20, 30, 255];
        let mut max_diff_opaque: c_int = -1;
        let mut psnr_opaque: f64 = 0.0;
        // SAFETY: `opaque1` and `opaque2` hold `2 * 1 * 4 = 8` bytes; output pointers are valid.
        unsafe {
            GetDiffAndPSNR(
                opaque1.as_ptr(),
                opaque2.as_ptr(),
                2,
                1,
                1,
                &mut max_diff_opaque,
                &mut psnr_opaque,
            );
        }
        expect_eq!(max_diff_opaque, 20);
        let expected_mse: f64 = (10.0 * 10.0 + 20.0 * 20.0) / 8.0;
        let expected_psnr: f64 = 10.0 * (255.0_f64 * 255.0_f64 / expected_mse).log10();
        expect_near!(psnr_opaque, expected_psnr, 1e-5);
    }

    #[gtest]
    fn test_clear_animated_image_null_and_unknown_format() {
        // SAFETY: `ClearAnimatedImage` explicitly accepts a null pointer as a no-op.
        unsafe {
            ClearAnimatedImage(null_mut());
        }

        let bogus = b"NOT_AN_IMAGE_HEADER";
        let (_fname_holder, fname_ptr) = to_platform_path(Path::new("bogus.bin"));
        // SAFETY: `AnimatedImage` is a `#[repr(C)]` POD struct for which all-zeroes is valid.
        let mut image: AnimatedImage = unsafe { std::mem::zeroed() };
        // SAFETY: `fname_ptr` is a valid platform string; `bogus` is valid for `bogus.len()` bytes;
        // `image` is a valid writable `AnimatedImage`.
        let ok = unsafe {
            ReadAnimatedImageFromMemory(
                fname_ptr,
                bogus.as_ptr(),
                bogus.len(),
                &mut image,
                0,
                null(),
            )
        };
        expect_eq!(ok, 0);
        expect_eq!(image.num_frames, 0);
        expect_eq!(image.frames, null_mut());
        expect_eq!(image.raw_mem, null_mut());
    }

    // -------------------------------------------------------------------------
    // Test Utilities

    #[cfg(not(target_os = "windows"))]
    fn to_platform_path(path: &Path) -> (CString, *const c_char) {
        let c_str = CString::new(path.to_str().unwrap()).unwrap();
        let ptr = c_str.as_ptr();
        (c_str, ptr)
    }

    #[cfg(target_os = "windows")]
    fn to_platform_path(path: &Path) -> (Vec<u16>, *const c_char) {
        let normalized = path.to_str().unwrap().replace('\\', "/");
        let wide: Vec<u16> = normalized.encode_utf16().chain(Some(0)).collect();
        let ptr = wide.as_ptr() as *const c_char;
        (wide, ptr)
    }
}
