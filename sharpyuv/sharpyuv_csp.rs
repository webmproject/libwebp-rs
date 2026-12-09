// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Colorspace utilities.

#![deny(unsafe_code)]

use libc::{c_float, c_int};

/// Range of YUV values.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharpYuvRange {
    /// YUV values between [0;255] (for 8 bit)
    SharpYuvRangeFull = 0,
    /// Y in [16;235], YUV in [16;240] (for 8 bit)
    SharpYuvRangeLimited = 1,
}

/// Constants that define a YUV color space.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SharpYuvColorSpace {
    /// Kr and Kb are defined such that:
    /// Y = Kr * r + Kg * g + Kb * b where Kg = 1 - Kr - Kb.
    pub kr: c_float,
    /// Blue channel luma weight (`Kb`).
    pub kb: c_float,
    /// 8, 10 or 12
    pub bit_depth: c_int,
    /// YUV value range (full or limited).
    pub range: SharpYuvRange,
}

/// Enums for precomputed conversion matrices.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharpYuvMatrixType {
    /// WebP's matrix, similar but not identical to kSharpYuvMatrixRec601Limited
    SharpYuvMatrixWebp = 0,
    /// Kr=0.2990f Kb=0.1140f bit_depth=8 range=kSharpYuvRangeLimited
    SharpYuvMatrixRec601Limited = 1,
    /// Kr=0.2990f Kb=0.1140f bit_depth=8 range=kSharpYuvRangeFull
    SharpYuvMatrixRec601Full = 2,
    /// Kr=0.2126f Kb=0.0722f bit_depth=8 range=kSharpYuvRangeLimited
    SharpYuvMatrixRec709Limited = 3,
    /// Kr=0.2126f Kb=0.0722f bit_depth=8 range=kSharpYuvRangeFull
    SharpYuvMatrixRec709Full = 4,
    /// Sentinel count of predefined conversion matrix types.
    SharpYuvMatrixNum = 5,
}

/// All predefined conversion matrix types, excluding `SharpYuvMatrixNum`.
pub const PREDEFINED_MATRIX_TYPES: [SharpYuvMatrixType;
    SharpYuvMatrixType::SharpYuvMatrixNum as usize] = [
    SharpYuvMatrixType::SharpYuvMatrixWebp,
    SharpYuvMatrixType::SharpYuvMatrixRec601Limited,
    SharpYuvMatrixType::SharpYuvMatrixRec601Full,
    SharpYuvMatrixType::SharpYuvMatrixRec709Limited,
    SharpYuvMatrixType::SharpYuvMatrixRec709Full,
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        sharp_yuv_compute_conversion_matrix, sharp_yuv_get_conversion_matrix,
        SharpYuvConversionMatrix,
    };
    use googletest::prelude::*;

    fn verify_conversion_matrix(
        kr: c_float,
        kb: c_float,
        range: SharpYuvRange,
        matrix_type: SharpYuvMatrixType,
    ) -> Result<()> {
        let yuv_coeff = SharpYuvColorSpace { kr, kb, bit_depth: 8, range };
        let computed_matrix = sharp_yuv_compute_conversion_matrix(&yuv_coeff);
        let reference_matrix = sharp_yuv_get_conversion_matrix(matrix_type).or_fail()?;
        verify_eq!(&computed_matrix, reference_matrix)?;
        Ok(())
    }

    #[gtest]
    fn test_create_sharp_yuv_conversion_matrix_rec601_limited() -> Result<()> {
        verify_conversion_matrix(
            0.2990,
            0.1140,
            SharpYuvRange::SharpYuvRangeLimited,
            SharpYuvMatrixType::SharpYuvMatrixRec601Limited,
        )
    }

    #[gtest]
    fn test_create_sharp_yuv_conversion_matrix_rec601_full() -> Result<()> {
        verify_conversion_matrix(
            0.2990,
            0.1140,
            SharpYuvRange::SharpYuvRangeFull,
            SharpYuvMatrixType::SharpYuvMatrixRec601Full,
        )
    }

    #[gtest]
    fn test_create_sharp_yuv_conversion_matrix_rec709_limited() -> Result<()> {
        verify_conversion_matrix(
            0.2126,
            0.0722,
            SharpYuvRange::SharpYuvRangeLimited,
            SharpYuvMatrixType::SharpYuvMatrixRec709Limited,
        )
    }

    #[gtest]
    fn test_create_sharp_yuv_conversion_matrix_rec709_full() -> Result<()> {
        verify_conversion_matrix(
            0.2126,
            0.0722,
            SharpYuvRange::SharpYuvRangeFull,
            SharpYuvMatrixType::SharpYuvMatrixRec709Full,
        )
    }

    fn rgb_to_yuv_component(rgb: &[u8; 3], coeffs: &[c_int; 4]) -> u8 {
        let luma = coeffs[0] * c_int::from(rgb[0])
            + coeffs[1] * c_int::from(rgb[1])
            + coeffs[2] * c_int::from(rgb[2])
            + coeffs[3];
        let val = (luma as f32 / (1 << 16) as f32).round() as i64;
        val.clamp(0, 255) as u8
    }

    fn rgb_to_yuv(rgb: &[u8; 3], matrix: &SharpYuvConversionMatrix) -> [u8; 3] {
        [
            rgb_to_yuv_component(rgb, &matrix.rgb_to_y),
            rgb_to_yuv_component(rgb, &matrix.rgb_to_u),
            rgb_to_yuv_component(rgb, &matrix.rgb_to_v),
        ]
    }

    fn check_gray(matrix: &SharpYuvConversionMatrix) -> Result<()> {
        for gray_level in 0..=u8::MAX {
            let yuv = rgb_to_yuv(&[gray_level; 3], matrix);
            verify_eq!(yuv[1], 128)?;
            verify_eq!(yuv[2], 128)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_gray_stays_gray() -> Result<()> {
        for matrix_type in PREDEFINED_MATRIX_TYPES {
            let matrix = sharp_yuv_get_conversion_matrix(matrix_type).or_fail()?;
            check_gray(matrix)?;
        }

        let yuv_coeff = SharpYuvColorSpace {
            kr: 0.2990,
            kb: 0.1140,
            bit_depth: 8,
            range: SharpYuvRange::SharpYuvRangeLimited,
        };
        let computed_matrix = sharp_yuv_compute_conversion_matrix(&yuv_coeff);
        check_gray(&computed_matrix)?;
        Ok(())
    }
}
