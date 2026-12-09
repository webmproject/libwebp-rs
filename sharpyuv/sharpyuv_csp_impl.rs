// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Colorspace utilities.

use crate::{SharpYuvColorSpace, SharpYuvConversionMatrix, SharpYuvMatrixType, SharpYuvRange};
use std::ptr;

mod safe_csp {
    #![deny(unsafe_code)]

    use crate::{
        SharpYuvColorSpace, SharpYuvConversionMatrix, SharpYuvMatrixType, SharpYuvRange,
    };
    use libc::{c_float, c_int};

    fn to_fixed16(f: c_float) -> c_int {
        (f * (1 << 16) as c_float + 0.5).floor() as c_int
    }

    /// Computes the RGB-to-YUV conversion matrix for the given `yuv_color_space`.
    ///
    /// # Panics
    ///
    /// `yuv_color_space.bit_depth` must be `8`, `10`, or `12`. Values `< 8`
    /// trigger a `debug_assert!` panic in debug builds, and out-of-range values
    /// can overflow shifts.
    #[must_use]
    pub fn sharp_yuv_compute_conversion_matrix(
        yuv_color_space: &SharpYuvColorSpace,
    ) -> SharpYuvConversionMatrix {
        let kr = yuv_color_space.kr;
        let kb = yuv_color_space.kb;
        let kg = 1.0 - kr - kb;
        let cb = 0.5 / (1.0 - kb);
        let cr = 0.5 / (1.0 - kr);

        debug_assert!(yuv_color_space.bit_depth >= 8);
        let shift = yuv_color_space.bit_depth - 8;

        let denom = ((1 << yuv_color_space.bit_depth) - 1) as c_float;
        let mut scale_y = 1.0;
        let mut add_y = 0.0;
        let mut scale_u = cb;
        let mut scale_v = cr;
        let add_uv = (128 << shift) as c_float;

        if yuv_color_space.range == SharpYuvRange::SharpYuvRangeLimited {
            scale_y *= (219 << shift) as c_float / denom;
            scale_u *= (224 << shift) as c_float / denom;
            scale_v *= (224 << shift) as c_float / denom;
            add_y = (16 << shift) as c_float;
        }

        SharpYuvConversionMatrix {
            rgb_to_y: [
                to_fixed16(kr * scale_y),
                to_fixed16(kg * scale_y),
                to_fixed16(kb * scale_y),
                to_fixed16(add_y),
            ],
            rgb_to_u: [
                to_fixed16(-kr * scale_u),
                to_fixed16(-kg * scale_u),
                to_fixed16((1.0 - kb) * scale_u),
                to_fixed16(add_uv),
            ],
            rgb_to_v: [
                to_fixed16((1.0 - kr) * scale_v),
                to_fixed16(-kg * scale_v),
                to_fixed16(-kb * scale_v),
                to_fixed16(add_uv),
            ],
        }
    }

    /// Matrices are in YUV_FIX fixed point precision.
    /// WebP's matrix, similar but not identical to kRec601LimitedMatrix
    /// Derived using the following formulas:
    /// Y = 0.2569 * R + 0.5044 * G + 0.0979 * B + 16
    /// U = -0.1483 * R - 0.2911 * G + 0.4394 * B + 128
    /// V = 0.4394 * R - 0.3679 * G - 0.0715 * B + 128
    pub(super) static WEBP_MATRIX: SharpYuvConversionMatrix = SharpYuvConversionMatrix {
        rgb_to_y: [16839, 33059, 6420, 16 << 16],
        rgb_to_u: [-9719, -19081, 28800, 128 << 16],
        rgb_to_v: [28800, -24116, -4684, 128 << 16],
    };
    /// Kr=0.2990f Kb=0.1140f bit_depth=8 range=kSharpYuvRangeLimited
    pub(super) static REC601_LIMITED_MATRIX: SharpYuvConversionMatrix = SharpYuvConversionMatrix {
        rgb_to_y: [16829, 33039, 6416, 16 << 16],
        rgb_to_u: [-9714, -19071, 28784, 128 << 16],
        rgb_to_v: [28784, -24103, -4681, 128 << 16],
    };
    /// Kr=0.2990f Kb=0.1140f bit_depth=8 range=kSharpYuvRangeFull
    pub(super) static REC601_FULL_MATRIX: SharpYuvConversionMatrix = SharpYuvConversionMatrix {
        rgb_to_y: [19595, 38470, 7471, 0],
        rgb_to_u: [-11058, -21710, 32768, 128 << 16],
        rgb_to_v: [32768, -27439, -5329, 128 << 16],
    };
    // Kr=0.2126f Kb=0.0722f bit_depth=8 range=kSharpYuvRangeLimited
    pub(super) static REC709_LIMITED_MATRIX: SharpYuvConversionMatrix = SharpYuvConversionMatrix {
        rgb_to_y: [11966, 40254, 4064, 16 << 16],
        rgb_to_u: [-6596, -22189, 28784, 128 << 16],
        rgb_to_v: [28784, -26145, -2639, 128 << 16],
    };
    // Kr=0.2126f Kb=0.0722f bit_depth=8 range=kSharpYuvRangeFull
    pub(super) static REC709_FULL_MATRIX: SharpYuvConversionMatrix = SharpYuvConversionMatrix {
        rgb_to_y: [13933, 46871, 4732, 0],
        rgb_to_u: [-7509, -25259, 32768, 128 << 16],
        rgb_to_v: [32768, -29763, -3005, 128 << 16],
    };

    /// Returns a reference to a precomputed matrix for one of the predefined
    /// colorspaces, or `None` for `SharpYuvMatrixNum`.
    #[must_use]
    pub const fn sharp_yuv_get_conversion_matrix(
        matrix_type: SharpYuvMatrixType,
    ) -> Option<&'static SharpYuvConversionMatrix> {
        match matrix_type {
            SharpYuvMatrixType::SharpYuvMatrixWebp => Some(&WEBP_MATRIX),
            SharpYuvMatrixType::SharpYuvMatrixRec601Limited => Some(&REC601_LIMITED_MATRIX),
            SharpYuvMatrixType::SharpYuvMatrixRec601Full => Some(&REC601_FULL_MATRIX),
            SharpYuvMatrixType::SharpYuvMatrixRec709Limited => Some(&REC709_LIMITED_MATRIX),
            SharpYuvMatrixType::SharpYuvMatrixRec709Full => Some(&REC709_FULL_MATRIX),
            SharpYuvMatrixType::SharpYuvMatrixNum => None,
        }
    }
}

pub use safe_csp::{sharp_yuv_compute_conversion_matrix, sharp_yuv_get_conversion_matrix};

/// Fills in `matrix` for the given `yuv_color_space`.
///
/// # Safety
///
/// - `yuv_color_space` must be non-null, properly aligned, valid for reads of
///   `size_of::<SharpYuvColorSpace>()` bytes, point to a validly initialized
///   `SharpYuvColorSpace` (including a valid `SharpYuvRange` discriminant), and
///   not mutated concurrently for the duration of this call.
/// - `matrix` must be non-null, properly aligned, valid for writes of
///   `size_of::<SharpYuvConversionMatrix>()` bytes, and not accessed through
///   any other pointer or reference for the duration of this call (`*matrix`
///   does not need to be initialized beforehand).
// SAFETY: `prefix!(SharpYuvComputeConversionMatrix)` expands to the unique
// C ABI symbol `SharpYuvComputeConversionMatrix` (or
// `R_SharpYuvComputeConversionMatrix` under `capi_prefix`) matching
// `sharpyuv/sharpyuv_csp.h`.
#[unsafe(export_name = prefix!(SharpYuvComputeConversionMatrix))]
pub unsafe extern "C" fn SharpYuvComputeConversionMatrix(
    yuv_color_space: *const SharpYuvColorSpace,
    matrix: *mut SharpYuvConversionMatrix,
) {
    debug_assert!(!yuv_color_space.is_null() && yuv_color_space.is_aligned());
    debug_assert!(!matrix.is_null() && matrix.is_aligned());
    // SAFETY:
    // Contract for `&*yuv_color_space`: pointer must be non-null, properly
    // aligned, valid for reads of `size_of::<SharpYuvColorSpace>()` bytes,
    // point to an initialized `SharpYuvColorSpace`, and not be mutated by any
    // alias during the shared borrow.
    // Evidence:
    // - All preconditions are guaranteed by this function's `# Safety`
    //   contract, and no code mutates `*yuv_color_space`.
    let color_space = unsafe { &*yuv_color_space };
    let computed = sharp_yuv_compute_conversion_matrix(color_space);
    // SAFETY:
    // Contract for `ptr::write`: `matrix` must be non-null, properly aligned
    // for `SharpYuvConversionMatrix`, and valid for writes of
    // `size_of::<SharpYuvConversionMatrix>()` bytes.
    // Evidence:
    // - All preconditions are guaranteed by this function's `# Safety`
    //   contract, and `color_space` is no longer live (even if aliased).
    // Postcondition: `*matrix` is initialized to `computed` without reading or
    // dropping potentially uninitialized prior contents.
    unsafe {
        matrix.write(computed);
    }
}

/// Returns a pointer to a matrix for one of the predefined colorspaces.
// SAFETY: `prefix!(SharpYuvGetConversionMatrix)` expands to the unique
// C ABI symbol `SharpYuvGetConversionMatrix` (or
// `R_SharpYuvGetConversionMatrix` under `capi_prefix`) matching
// `sharpyuv/sharpyuv_csp.h`.
#[unsafe(export_name = prefix!(SharpYuvGetConversionMatrix))]
pub extern "C" fn SharpYuvGetConversionMatrix(
    matrix_type: SharpYuvMatrixType,
) -> *const SharpYuvConversionMatrix {
    sharp_yuv_get_conversion_matrix(matrix_type).map_or(ptr::null(), ptr::from_ref)
}

#[cfg(test)]
mod tests {
    use super::safe_csp::{
        REC601_FULL_MATRIX, REC601_LIMITED_MATRIX, REC709_FULL_MATRIX, REC709_LIMITED_MATRIX,
        WEBP_MATRIX,
    };
    use super::*;
    use crate::PREDEFINED_MATRIX_TYPES;
    use std::mem::MaybeUninit;
    use googletest::prelude::*;

    #[gtest]
    fn sharp_yuv_get_conversion_matrix_returns_expected_variants() -> Result<()> {
        verify_eq!(
            sharp_yuv_get_conversion_matrix(SharpYuvMatrixType::SharpYuvMatrixWebp),
            Some(&WEBP_MATRIX)
        )?;
        verify_eq!(
            sharp_yuv_get_conversion_matrix(SharpYuvMatrixType::SharpYuvMatrixRec601Limited),
            Some(&REC601_LIMITED_MATRIX)
        )?;
        verify_eq!(
            sharp_yuv_get_conversion_matrix(SharpYuvMatrixType::SharpYuvMatrixRec601Full),
            Some(&REC601_FULL_MATRIX)
        )?;
        verify_eq!(
            sharp_yuv_get_conversion_matrix(SharpYuvMatrixType::SharpYuvMatrixRec709Limited),
            Some(&REC709_LIMITED_MATRIX)
        )?;
        verify_eq!(
            sharp_yuv_get_conversion_matrix(SharpYuvMatrixType::SharpYuvMatrixRec709Full),
            Some(&REC709_FULL_MATRIX)
        )?;
        verify_eq!(sharp_yuv_get_conversion_matrix(SharpYuvMatrixType::SharpYuvMatrixNum), None)?;
        Ok(())
    }

    #[gtest]
    fn ffi_compute_conversion_matrix_writes_uninit() -> Result<()> {
        let cs10 = SharpYuvColorSpace {
            kr: 0.2126,
            kb: 0.0722,
            bit_depth: 10,
            range: SharpYuvRange::SharpYuvRangeLimited,
        };
        let expected10 = sharp_yuv_compute_conversion_matrix(&cs10);
        let mut out10 = MaybeUninit::<SharpYuvConversionMatrix>::uninit();
        // SAFETY: `&cs10` is a valid shared reference and `out10.as_mut_ptr()`
        // is non-null, properly aligned, valid for writes of one
        // `SharpYuvConversionMatrix`, and unaliased.
        unsafe {
            SharpYuvComputeConversionMatrix(&cs10, out10.as_mut_ptr());
        }
        // SAFETY: `SharpYuvComputeConversionMatrix` initialized `*out10` above.
        let computed10 = unsafe { out10.assume_init() };
        verify_eq!(computed10, expected10)?;

        let cs8 = SharpYuvColorSpace {
            kr: 0.2990,
            kb: 0.1140,
            bit_depth: 8,
            range: SharpYuvRange::SharpYuvRangeLimited,
        };
        let mut out8 = MaybeUninit::<SharpYuvConversionMatrix>::uninit();
        // SAFETY: `&cs8` is a valid shared reference and `out8.as_mut_ptr()`
        // is non-null, properly aligned, valid for writes of one
        // `SharpYuvConversionMatrix`, and unaliased.
        unsafe {
            SharpYuvComputeConversionMatrix(&cs8, out8.as_mut_ptr());
        }
        // SAFETY: `SharpYuvComputeConversionMatrix` initialized `*out8` above.
        let computed8 = unsafe { out8.assume_init() };
        verify_eq!(computed8, REC601_LIMITED_MATRIX)?;
        Ok(())
    }

    #[gtest]
    fn ffi_get_conversion_matrix_matches_safe_helper() -> Result<()> {
        for matrix_type in PREDEFINED_MATRIX_TYPES {
            let ptr = SharpYuvGetConversionMatrix(matrix_type);
            verify_false!(ptr.is_null())?;
            // SAFETY: `ptr` was checked non-null and `SharpYuvGetConversionMatrix`
            // returns a `'static` pointer to an initialized static matrix.
            let got = unsafe { &*ptr };
            verify_eq!(Some(got), sharp_yuv_get_conversion_matrix(matrix_type))?;
        }
        verify_eq!(
            SharpYuvGetConversionMatrix(SharpYuvMatrixType::SharpYuvMatrixNum),
            ptr::null()
        )?;
        Ok(())
    }
}
