// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Colorspace utilities.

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
    pub kb: c_float,
    /// 8, 10 or 12
    pub bit_depth: c_int,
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
    SharpYuvMatrixNum = 5,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        SharpYuvComputeConversionMatrix, SharpYuvConversionMatrix, SharpYuvGetConversionMatrix,
    };
    use std::{cmp, mem};
    use googletest::prelude::*;

    #[gtest]
    fn test_create_sharp_yuv_conversion_matrix_rec601_limited() -> Result<()> {
        let yuv_coeff = SharpYuvColorSpace {
            kr: 0.2990,
            kb: 0.1140,
            bit_depth: 8,
            range: SharpYuvRange::SharpYuvRangeLimited,
        };
        let mut computed_matrix: SharpYuvConversionMatrix = unsafe { mem::zeroed() };
        SharpYuvComputeConversionMatrix(&yuv_coeff, &mut computed_matrix);

        let reference_matrix = unsafe {
            &*SharpYuvGetConversionMatrix(SharpYuvMatrixType::SharpYuvMatrixRec601Limited)
        };
        verify_eq!(&computed_matrix, reference_matrix)?;
        Ok(())
    }

    #[gtest]
    fn test_create_sharp_yuv_conversion_matrix_rec601_full() -> Result<()> {
        let yuv_coeff = SharpYuvColorSpace {
            kr: 0.2990,
            kb: 0.1140,
            bit_depth: 8,
            range: SharpYuvRange::SharpYuvRangeFull,
        };
        let mut computed_matrix: SharpYuvConversionMatrix = unsafe { mem::zeroed() };
        SharpYuvComputeConversionMatrix(&yuv_coeff, &mut computed_matrix);

        let reference_matrix =
            unsafe { &*SharpYuvGetConversionMatrix(SharpYuvMatrixType::SharpYuvMatrixRec601Full) };
        verify_eq!(&computed_matrix, reference_matrix)?;
        Ok(())
    }

    #[gtest]
    fn test_create_sharp_yuv_conversion_matrix_rec709_limited() -> Result<()> {
        let yuv_coeff = SharpYuvColorSpace {
            kr: 0.2126,
            kb: 0.0722,
            bit_depth: 8,
            range: SharpYuvRange::SharpYuvRangeLimited,
        };
        let mut computed_matrix: SharpYuvConversionMatrix = unsafe { mem::zeroed() };
        SharpYuvComputeConversionMatrix(&yuv_coeff, &mut computed_matrix);

        let reference_matrix = unsafe {
            &*SharpYuvGetConversionMatrix(SharpYuvMatrixType::SharpYuvMatrixRec709Limited)
        };
        verify_eq!(&computed_matrix, reference_matrix)?;
        Ok(())
    }

    #[gtest]
    fn test_create_sharp_yuv_conversion_matrix_rec709_full() -> Result<()> {
        let yuv_coeff = SharpYuvColorSpace {
            kr: 0.2126,
            kb: 0.0722,
            bit_depth: 8,
            range: SharpYuvRange::SharpYuvRangeFull,
        };
        let mut computed_matrix: SharpYuvConversionMatrix = unsafe { mem::zeroed() };
        SharpYuvComputeConversionMatrix(&yuv_coeff, &mut computed_matrix);

        let reference_matrix =
            unsafe { &*SharpYuvGetConversionMatrix(SharpYuvMatrixType::SharpYuvMatrixRec709Full) };
        verify_eq!(&computed_matrix, reference_matrix)?;
        Ok(())
    }

    fn rgb_to_yuv_component(rgb: &[u8; 3], coeffs: &[c_int; 4]) -> u8 {
        let luma = coeffs[0] * rgb[0] as c_int
            + coeffs[1] * rgb[1] as c_int
            + coeffs[2] * rgb[2] as c_int
            + coeffs[3];
        let val = (luma as f32 / (1 << 16) as f32).round() as i64;
        cmp::max(0, cmp::min(255, val)) as u8
    }

    fn rgb_to_yuv(rgb: &[u8; 3], matrix: &SharpYuvConversionMatrix) -> [u8; 3] {
        let mut yuv = [0u8; 3];
        yuv[0] = rgb_to_yuv_component(rgb, &matrix.rgb_to_y);
        yuv[1] = rgb_to_yuv_component(rgb, &matrix.rgb_to_u);
        yuv[2] = rgb_to_yuv_component(rgb, &matrix.rgb_to_v);
        yuv
    }

    fn check_gray(matrix: &SharpYuvConversionMatrix) -> Result<()> {
        for gray_level in 0..256 {
            let rgb = [gray_level as u8, gray_level as u8, gray_level as u8];
            let yuv = rgb_to_yuv(&rgb, matrix);
            verify_eq!(yuv[1], 128)?;
            verify_eq!(yuv[2], 128)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_gray_stays_gray() -> Result<()> {
        for i in 0..(SharpYuvMatrixType::SharpYuvMatrixNum as c_int) {
            let matrix_type: SharpYuvMatrixType = unsafe { mem::transmute(i as i32) };
            let matrix = unsafe { &*SharpYuvGetConversionMatrix(matrix_type) };
            check_gray(matrix)?;

            let yuv_coeff = SharpYuvColorSpace {
                kr: 0.2990,
                kb: 0.1140,
                bit_depth: 8,
                range: SharpYuvRange::SharpYuvRangeLimited,
            };
            let mut computed_matrix: SharpYuvConversionMatrix = unsafe { mem::zeroed() };
            SharpYuvComputeConversionMatrix(&yuv_coeff, &mut computed_matrix);
            check_gray(&computed_matrix)?;
        }
        Ok(())
    }
}
