// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Data-types common to the mux and demux libraries.

use crate::utils::{WebPFree, WebPMalloc};
use libc::{c_void, size_t};
use std::ptr;

/// VP8X Feature Flags.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum WebPFeatureFlags {
    AnimationFlag = 0x00000002,
    XmpFlag = 0x00000004,
    ExifFlag = 0x00000008,
    AlphaFlag = 0x00000010,
    IccpFlag = 0x00000020,

    AllValidFlags = 0x0000003e,
    NoFlag = 0,
}

/// Dispose method (animation only). Indicates how the area used by the current
/// frame is to be treated before rendering the next frame on the canvas.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub enum WebPMuxAnimDispose {
    /// Do not dispose.
    #[default]
    WebpMuxDisposeNone,
    /// Dispose to background color.
    WebpMuxDisposeBackground,
}

/// Blend operation (animation only). Indicates how transparent pixels of the
/// current frame are blended with those of the previous canvas.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub enum WebPMuxAnimBlend {
    /// Blend.
    #[default]
    WebpMuxBlend,
    /// Do not blend.
    WebpMuxNoBlend,
}

/// Data type used to describe 'raw' data, e.g., chunk data
/// (ICC profile, metadata) and WebP compressed image data.
/// 'bytes' memory must be allocated using WebPMalloc() and such.
#[repr(C)]
#[derive(Debug, PartialEq, Copy, Clone, Default)]
pub struct WebPData {
    pub bytes: *const u8,
    pub size: size_t,
}

// TODO(b/425837989): Consider refactoring these methods to use a Default trait for better code
// organization.

/// Initializes the contents of the 'webp_data' object with default values.
///
/// # Safety
///
/// The caller must ensure `webp_data` is aligned for the type `WebPData`, if it is not null.
#[inline]
pub unsafe fn webp_data_init(webp_data: *mut WebPData) {
    if !webp_data.is_null() {
        unsafe {
            // SAFETY: The caller guarantees that `webp_data` is a valid mutable pointer.
            ptr::write(webp_data, WebPData::default());
        }
    }
}

/// Clears the contents of the 'webp_data' object.
///
/// # Safety
///
/// The caller must ensure `webp_data.bytes` should point to a buffer of length at least
/// `webp_data.size`, allocated by `WebPMalloc`.
#[inline]
pub unsafe fn webp_data_clear(webp_data: *mut WebPData) {
    if !webp_data.is_null() {
        // SAFETY: Caller guarantees webp_data is a valid pointer.
        unsafe {
            WebPFree((*webp_data).bytes as *mut c_void);
            webp_data_init(webp_data);
        }
    }
}

/// Allocates necessary storage for 'dst' and copies the contents of 'src'.
/// Returns true on success.
///
/// # Safety
///
/// The caller must ensure `src` and `dst` are valid pointers to valid `WebPData` objects.
/// The caller must ensure `dst.bytes` is null or points to a buffer of at least `dst.size` bytes
/// allocated by `WebPMalloc`.
#[must_use]
#[inline]
pub unsafe fn webp_data_copy(src: *const WebPData, dst: *mut WebPData) -> bool {
    if src.is_null() || dst.is_null() {
        return false;
    }

    // SAFETY: `src` and `dst` are valid pointers guaranteed by caller.
    unsafe {
        webp_data_init(dst);

        if !(*src).bytes.is_null() && (*src).size != 0 {
            // SAFETY: `(*src).size` is a valid size_t value.
            (*dst).bytes = WebPMalloc((*src).size) as *mut u8;
            if (*dst).bytes.is_null() {
                return false;
            }
            // SAFETY:
            // - `(*src).bytes` is a valid pointer to a buffer of `(*src).size` bytes.
            // - `(*dst).bytes` is a pointer to a buffer of `(*src).size` bytes allocated with
            //   `WebPMalloc`.
            ptr::copy_nonoverlapping((*src).bytes, (*dst).bytes as *mut u8, (*src).size);
            (*dst).size = (*src).size;
        }
    }
    true
}

// Compile-time static assertions for C ABI layout compatibility.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<WebPData>() == 16);
    assert!(std::mem::align_of::<WebPData>() == 8);
    assert!(core::mem::offset_of!(WebPData, bytes) == 0);
    assert!(core::mem::offset_of!(WebPData, size) == 8);
};
#[cfg(target_pointer_width = "32")]
const _: () = {
    assert!(std::mem::size_of::<WebPData>() == 8);
    assert!(std::mem::align_of::<WebPData>() == 4);
    assert!(core::mem::offset_of!(WebPData, bytes) == 0);
    assert!(core::mem::offset_of!(WebPData, size) == 4);
};

#[cfg(test)]
mod tests {
    use crate::utils::WebPMalloc;
    use crate::webp::mux_types::WebPData;
    use googletest::prelude::*;
    use std::ptr;

    #[gtest]
    fn test_webp_data_init() -> Result<()> {
        let p = WebPMalloc(4) as *mut u8;
        verify_false!(p.is_null())?;

        unsafe {
            // SAFETY: `p` is a valid pointer to a buffer of 4 bytes.
            ptr::write_bytes(p, 0xAB, 4);
        }
        let mut webp_data = WebPData { bytes: p, size: 4 };

        unsafe {
            // SAFETY: `&mut webp_data` is a valid pointer.
            crate::webp::mux_types::webp_data_init(&mut webp_data);
        }

        verify_that!(webp_data, eq(WebPData { bytes: ptr::null_mut(), size: 0 }))?;

        Ok(())
    }

    #[gtest]
    fn test_webp_data_clear() -> Result<()> {
        let p = WebPMalloc(4) as *mut u8;
        verify_that!(p.is_null(), eq(false))?;

        unsafe {
            // SAFETY: `p` is a valid pointer to a buffer of 4 bytes.
            ptr::write_bytes(p, 0xAB, 4);
        }
        let mut webp_data = WebPData { bytes: p, size: 4 };

        unsafe {
            // SAFETY: webp_data is an aligned, non-null ptr to a valid WebPData object.
            crate::webp::mux_types::webp_data_clear(&mut webp_data)
        };

        verify_that!(webp_data, eq(WebPData { bytes: ptr::null_mut(), size: 0 }))?;

        Ok(())
    }

    #[gtest]
    fn test_webp_data_clear_with_null_ptr() -> Result<()> {
        let mut webp_data = WebPData { bytes: ptr::null(), size: 0 };

        unsafe {
            // SAFETY: webp_data is an aligned, non-null ptr to a valid WebPData object.
            crate::webp::mux_types::webp_data_clear(&mut webp_data)
        };

        verify_that!(webp_data, eq(WebPData { bytes: ptr::null_mut(), size: 0 }))?;

        Ok(())
    }

    #[gtest]
    fn test_webp_data_copy_to_dst() -> Result<()> {
        let p_src = WebPMalloc(4) as *mut u8;
        verify_that!(p_src.is_null(), eq(false))?;

        unsafe {
            // SAFETY: `p_src` is a valid pointer to a buffer of 4 bytes.
            ptr::write_bytes(p_src, 0xAB, 4);
        }
        let mut src = WebPData { bytes: p_src, size: 4 };

        let p_dst = WebPMalloc(3) as *mut u8;
        verify_that!(p_dst.is_null(), eq(false))?;

        unsafe {
            // SAFETY: `p_dst` is a valid pointer to a buffer of 3 bytes.
            ptr::write_bytes(p_dst, 0xAB, 3);
        }
        let mut dst = WebPData { bytes: p_dst, size: 3 };

        verify_true!(unsafe {
            // SAFETY: `src` and `dst` are valid `WebPData` structs with valid pointers and sizes.
            crate::webp::mux_types::webp_data_copy(&mut src, &mut dst)
        })?;

        let src_slice: &[u8] = unsafe {
            // SAFETY: `src.bytes` is a valid pointer to a `u8` array buffer, and `src.size`
            // specifies the size of the allocated buffer.

            std::slice::from_raw_parts(src.bytes, src.size)
        };
        let dst_slice: &[u8] = unsafe {
            // SAFETY: `dst.bytes` is a valid pointer to a `u8` array buffer and `dst.size` is the
            // size of the allocated buffer.
            std::slice::from_raw_parts(dst.bytes, dst.size)
        };

        verify_that!(dst_slice, eq(src_slice))?;
        verify_that!(dst_slice, eq(&[0xABu8; 4]))?;

        Ok(())
    }

    #[gtest]
    fn test_webp_data_copy_to_dst_with_null_ptr() -> Result<()> {
        let mut src = WebPData { bytes: ptr::null(), size: 0 };
        let mut dst = WebPData { bytes: ptr::null(), size: 0 };

        verify_true!(unsafe {
            // SAFETY: `src` and `dst` are valid `WebPData` structs with valid pointers and sizes.
            crate::webp::mux_types::webp_data_copy(&mut src, &mut dst)
        })?;

        verify_that!(dst, eq(WebPData { bytes: ptr::null_mut(), size: 0 }))?;

        Ok(())
    }
}
