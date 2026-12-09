// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Sharp RGB to YUV conversion.

use crate::SharpYuvOptionsInitInternal;
use libc::c_int;

/// SharpYUV API version following the convention from semver.org
pub const SHARPYUV_VERSION_MAJOR: c_int = 0;
pub const SHARPYUV_VERSION_MINOR: c_int = 4;
pub const SHARPYUV_VERSION_PATCH: c_int = 2;
/// Version as a u32. The major number is the high 8 bits.
/// The minor number is the middle 8 bits. The patch number is the low 16 bits.
pub const fn sharpyuv_make_version(major: c_int, minor: c_int, patch: c_int) -> c_int {
    (major << 24) | (minor << 16) | patch
}

pub const SHARPYUV_VERSION: c_int =
    sharpyuv_make_version(SHARPYUV_VERSION_MAJOR, SHARPYUV_VERSION_MINOR, SHARPYUV_VERSION_PATCH);

/// RGB to YUV conversion matrix, in 16 bit fixed point.
/// y_ = rgb_to_y[0] * r + rgb_to_y[1] * g + rgb_to_y[2] * b + rgb_to_y[3]
/// u_ = rgb_to_u[0] * r + rgb_to_u[1] * g + rgb_to_u[2] * b + rgb_to_u[3]
/// v_ = rgb_to_v[0] * r + rgb_to_v[1] * g + rgb_to_v[2] * b + rgb_to_v[3]
/// Then the values are divided by 1<<16 and rounded.
/// y = (y_ + (1 << 15)) >> 16
/// u = (u_ + (1 << 15)) >> 16
/// v = (v_ + (1 << 15)) >> 16
///
/// Typically, the offset values rgb_to_y[3], rgb_to_u[3] and rgb_to_v[3] depend
/// on the input's bit depth, e.g., rgb_to_u[3] = 1 << (rgb_bit_depth - 1 + 16).
/// See also sharpyuv_csp.h to get a predefined matrix or generate a matrix.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharpYuvConversionMatrix {
    pub rgb_to_y: [c_int; 4],
    pub rgb_to_u: [c_int; 4],
    pub rgb_to_v: [c_int; 4],
}

/// Enums for transfer functions, as defined in H.273,
/// https://www.itu.int/rec/T-REC-H.273-202107-I/en
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharpYuvTransferFunctionType {
    // 0 is reserved
    SharpYuvTransferFunctionBt709 = 1,
    // 2 is unspecified
    // 3 is reserved
    SharpYuvTransferFunctionBt470M = 4,
    SharpYuvTransferFunctionBt470Bg = 5,
    SharpYuvTransferFunctionBt601 = 6,
    SharpYuvTransferFunctionSmpte240 = 7,
    SharpYuvTransferFunctionLinear = 8,
    SharpYuvTransferFunctionLog100 = 9,
    SharpYuvTransferFunctionLog100Sqrt10 = 10,
    SharpYuvTransferFunctionIec61966 = 11,
    SharpYuvTransferFunctionBt1361 = 12,
    SharpYuvTransferFunctionSrgb = 13,
    SharpYuvTransferFunctionBt2020_10Bit = 14,
    SharpYuvTransferFunctionBt2020_12Bit = 15,
    SharpYuvTransferFunctionSmpte2084 = 16, // PQ
    SharpYuvTransferFunctionSmpte428 = 17,
    SharpYuvTransferFunctionHlg = 18,
    SharpYuvTransferFunctionNum,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SharpYuvOptions {
    /// This matrix cannot be NULL and can be initialized by
    /// SharpYuvComputeConversionMatrix.
    pub yuv_matrix: *const SharpYuvConversionMatrix,
    pub transfer_type: SharpYuvTransferFunctionType,
}

/// Should always be called, to initialize a fresh SharpYuvOptions
/// structure before modification. SharpYuvOptionsInit() must have succeeded
/// before using the 'options' object.
#[inline(always)]
pub unsafe fn sharp_yuv_options_init(
    yuv_matrix: *const SharpYuvConversionMatrix,
    options: *mut SharpYuvOptions,
) -> c_int {
    // SAFETY: Caller guarantees `options` is a valid pointer.
    unsafe { SharpYuvOptionsInitInternal(yuv_matrix, options, SHARPYUV_VERSION) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        SharpYuvConvert, SharpYuvConvertWithOptions, SharpYuvGetVersion,
        SharpYuvOptionsInitInternal,
    };
    use std::ptr;
    use googletest::prelude::*;
    use libc::c_void;

    #[gtest]
    fn test_version_constants() -> Result<()> {
        verify_eq!(SHARPYUV_VERSION_MAJOR, 0)?;
        verify_eq!(SHARPYUV_VERSION_MINOR, 4)?;
        verify_eq!(SHARPYUV_VERSION_PATCH, 2)?;
        // 0 << 24 | 4 << 16 | 2 = 0 | 0x00040000 | 2 = 0x00040002
        verify_eq!(SHARPYUV_VERSION, 0x00040002)?;
        Ok(())
    }

    #[gtest]
    fn test_options_init() -> Result<()> {
        let mut options = SharpYuvOptions {
            yuv_matrix: ptr::null(),
            // Initialize with something else.
            transfer_type: SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb,
        };

        let matrix = get_test_matrix();

        unsafe {
            let res = sharp_yuv_options_init(&matrix, &mut options);
            verify_eq!(res, 1)?;
            verify_eq!(
                options.transfer_type,
                SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt709
            )?;
            verify_eq!(options.yuv_matrix, &matrix as *const _)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_get_version() -> Result<()> {
        verify_eq!(SharpYuvGetVersion(), SHARPYUV_VERSION)?;
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_options_init_internal() -> Result<()> {
        let mut options = SharpYuvOptions {
            yuv_matrix: ptr::null(),
            transfer_type: SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb,
        };

        let matrix = get_test_matrix();

        let mut res = unsafe {
            // SAFETY: `&matrix` and `&mut options` are valid pointers.
            SharpYuvOptionsInitInternal(&matrix, &mut options, SHARPYUV_VERSION)
        };
        verify_eq!(res, 1)?;
        verify_eq!(
            options.transfer_type,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt709
        )?;
        verify_eq!(options.yuv_matrix, &matrix as *const _)?;

        // Test failure with wrong version
        res = unsafe {
            // SAFETY: `&matrix` and `&mut options` are valid pointers.
            SharpYuvOptionsInitInternal(&matrix, &mut options, 0)
        };
        verify_eq!(res, 0)?;

        // Test failure with null pointers
        res = unsafe { SharpYuvOptionsInitInternal(ptr::null(), &mut options, SHARPYUV_VERSION) };
        verify_eq!(res, 0)?;

        res = unsafe { SharpYuvOptionsInitInternal(&matrix, ptr::null_mut(), SHARPYUV_VERSION) };
        verify_eq!(res, 0)?;
        Ok(())
    }

    // A helper to initialize a simple test matrix
    fn get_test_matrix() -> SharpYuvConversionMatrix {
        SharpYuvConversionMatrix {
            rgb_to_y: [1, 2, 3, 4],
            rgb_to_u: [5, 6, 7, 8],
            rgb_to_v: [9, 10, 11, 12],
        }
    }

    #[gtest]
    fn test_sharp_yuv_convert_with_options() -> Result<()> {
        let _lock = crate::SHARPYUV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let matrix = get_test_matrix();
        let options = SharpYuvOptions {
            yuv_matrix: &matrix,
            transfer_type: SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb,
        };

        let width = 4;
        let height = 4;
        let r = vec![0u16; (width * height) as usize];
        let g = vec![0u16; (width * height) as usize];
        let b = vec![0u16; (width * height) as usize];
        let mut y = vec![0u16; (width * height) as usize];
        let mut u = vec![0u16; (width * height) as usize];
        let mut v = vec![0u16; (width * height) as usize];

        unsafe {
            // Test success with valid arguments
            let res = SharpYuvConvertWithOptions(
                r.as_ptr() as *const c_void,
                g.as_ptr() as *const c_void,
                b.as_ptr() as *const c_void,
                2,
                width * 2,
                16,
                y.as_mut_ptr() as *mut c_void,
                width * 2,
                u.as_mut_ptr() as *mut c_void,
                width,
                v.as_mut_ptr() as *mut c_void,
                width,
                10,
                width,
                height,
                &options,
            );
            verify_eq!(res, 1)?;

            let res_invalid_depth = SharpYuvConvertWithOptions(
                r.as_ptr() as *const c_void,
                g.as_ptr() as *const c_void,
                b.as_ptr() as *const c_void,
                2,
                width * 2,
                7, // Invalid depth
                y.as_mut_ptr() as *mut c_void,
                width * 2,
                u.as_mut_ptr() as *mut c_void,
                width,
                v.as_mut_ptr() as *mut c_void,
                width,
                10,
                width,
                height,
                &options,
            );
            verify_eq!(res_invalid_depth, 0)?;

            // Null options in SharpYuvConvertWithOptions.
            verify_eq!(
                SharpYuvConvertWithOptions(
                    r.as_ptr() as *const c_void,
                    g.as_ptr() as *const c_void,
                    b.as_ptr() as *const c_void,
                    2,
                    width * 2,
                    16,
                    y.as_mut_ptr() as *mut c_void,
                    width * 2,
                    u.as_mut_ptr() as *mut c_void,
                    width,
                    v.as_mut_ptr() as *mut c_void,
                    width,
                    10,
                    width,
                    height,
                    ptr::null(),
                ),
                0
            )?;

            // Null yuv_matrix in SharpYuvOptions.
            let null_matrix_options = SharpYuvOptions {
                yuv_matrix: ptr::null(),
                transfer_type: SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb,
            };
            verify_eq!(
                SharpYuvConvertWithOptions(
                    r.as_ptr() as *const c_void,
                    g.as_ptr() as *const c_void,
                    b.as_ptr() as *const c_void,
                    2,
                    width * 2,
                    16,
                    y.as_mut_ptr() as *mut c_void,
                    width * 2,
                    u.as_mut_ptr() as *mut c_void,
                    width,
                    v.as_mut_ptr() as *mut c_void,
                    width,
                    10,
                    width,
                    height,
                    &null_matrix_options,
                ),
                0
            )?;

            // Out-of-bounds transfer_type in SharpYuvOptions.
            let invalid_transfer_options = SharpYuvOptions {
                yuv_matrix: &matrix,
                transfer_type: SharpYuvTransferFunctionType::SharpYuvTransferFunctionNum,
            };
            verify_eq!(
                SharpYuvConvertWithOptions(
                    r.as_ptr() as *const c_void,
                    g.as_ptr() as *const c_void,
                    b.as_ptr() as *const c_void,
                    2,
                    width * 2,
                    16,
                    y.as_mut_ptr() as *mut c_void,
                    width * 2,
                    u.as_mut_ptr() as *mut c_void,
                    width,
                    v.as_mut_ptr() as *mut c_void,
                    width,
                    10,
                    width,
                    height,
                    &invalid_transfer_options,
                ),
                0
            )?;

            // Negative transfer_type arriving over FFI via C-layout stand-in.
            #[repr(C)]
            struct RawOpts {
                yuv_matrix: *const SharpYuvConversionMatrix,
                transfer_type: c_int,
            }
            let raw = RawOpts { yuv_matrix: &matrix, transfer_type: -1 };
            verify_eq!(
                SharpYuvConvertWithOptions(
                    r.as_ptr() as *const c_void,
                    g.as_ptr() as *const c_void,
                    b.as_ptr() as *const c_void,
                    2,
                    width * 2,
                    16,
                    y.as_mut_ptr() as *mut c_void,
                    width * 2,
                    u.as_mut_ptr() as *mut c_void,
                    width,
                    v.as_mut_ptr() as *mut c_void,
                    width,
                    10,
                    width,
                    height,
                    &raw const raw as *const SharpYuvOptions,
                ),
                0
            )?;
        }
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_convert() -> Result<()> {
        let _lock = crate::SHARPYUV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let matrix = get_test_matrix();
        let width = 16;
        let height = 16;
        let r = vec![0u16; (width * height) as usize];
        let g = vec![0u16; (width * height) as usize];
        let b = vec![0u16; (width * height) as usize];
        let mut y = vec![0u16; (width * height) as usize];
        let mut u = vec![0u16; (width * height) as usize];
        let mut v = vec![0u16; (width * height) as usize];

        unsafe {
            // Test success with valid arguments
            let res = SharpYuvConvert(
                r.as_ptr() as *const c_void,
                g.as_ptr() as *const c_void,
                b.as_ptr() as *const c_void,
                2,
                width * 2,
                16,
                y.as_mut_ptr() as *mut c_void,
                width * 2,
                u.as_mut_ptr() as *mut c_void,
                width,
                v.as_mut_ptr() as *mut c_void,
                width,
                10,
                width,
                height,
                &matrix,
            );
            verify_eq!(res, 1)?;

            // Test failure with invalid width
            let res_invalid_width = SharpYuvConvert(
                r.as_ptr() as *const c_void,
                g.as_ptr() as *const c_void,
                b.as_ptr() as *const c_void,
                2,
                width * 2,
                16,
                y.as_mut_ptr() as *mut c_void,
                width * 2,
                u.as_mut_ptr() as *mut c_void,
                width,
                v.as_mut_ptr() as *mut c_void,
                width,
                10,
                0, // Invalid width
                height,
                &matrix,
            );
            verify_eq!(res_invalid_width, 0)?;
        }
        Ok(())
    }
}
