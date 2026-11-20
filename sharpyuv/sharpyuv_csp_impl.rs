// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Colorspace utilities.

use crate::{SharpYuvColorSpace, SharpYuvConversionMatrix, SharpYuvMatrixType, SharpYuvRange};
use libc::{c_float, c_int};
use std::ptr;

fn to_fixed16(f: c_float) -> c_int {
    (f * (1 << 16) as c_float + 0.5).floor() as c_int
}

/// Fills in 'matrix' for the given YUVColorSpace.
#[unsafe(export_name = prefix!(SharpYuvComputeConversionMatrix))]
pub extern "C" fn SharpYuvComputeConversionMatrix(
    yuv_color_space: *const SharpYuvColorSpace,
    matrix: *mut SharpYuvConversionMatrix,
) {
    let kr = unsafe { (*yuv_color_space).kr };
    let kb = unsafe { (*yuv_color_space).kb };
    let kg = 1.0 - kr - kb;
    let cb = 0.5 / (1.0 - kb);
    let cr = 0.5 / (1.0 - kr);

    let shift = unsafe { (*yuv_color_space).bit_depth - 8 };

    let denom = unsafe { ((1 << (*yuv_color_space).bit_depth) - 1) as c_float };
    let mut scale_y = 1.0;
    let mut add_y = 0.0;
    let mut scale_u = cb;
    let mut scale_v = cr;
    let add_uv = (128 << shift) as c_float;
    debug_assert!(unsafe { (*yuv_color_space).bit_depth } >= 8);

    if unsafe { (*yuv_color_space).range == SharpYuvRange::SharpYuvRangeLimited } {
        scale_y *= (219 << shift) as c_float / denom;
        scale_u *= (224 << shift) as c_float / denom;
        scale_v *= (224 << shift) as c_float / denom;
        add_y = (16 << shift) as c_float;
    }

    unsafe {
        (*matrix).rgb_to_y[0] = to_fixed16(kr * scale_y);
        (*matrix).rgb_to_y[1] = to_fixed16(kg * scale_y);
        (*matrix).rgb_to_y[2] = to_fixed16(kb * scale_y);
        (*matrix).rgb_to_y[3] = to_fixed16(add_y);

        (*matrix).rgb_to_u[0] = to_fixed16(-kr * scale_u);
        (*matrix).rgb_to_u[1] = to_fixed16(-kg * scale_u);
        (*matrix).rgb_to_u[2] = to_fixed16((1. - kb) * scale_u);
        (*matrix).rgb_to_u[3] = to_fixed16(add_uv);

        (*matrix).rgb_to_v[0] = to_fixed16((1. - kr) * scale_v);
        (*matrix).rgb_to_v[1] = to_fixed16(-kg * scale_v);
        (*matrix).rgb_to_v[2] = to_fixed16(-kb * scale_v);
        (*matrix).rgb_to_v[3] = to_fixed16(add_uv);
    }
}

/// Matrices are in YUV_FIX fixed point precision.
/// WebP's matrix, similar but not identical to kRec601LimitedMatrix
/// Derived using the following formulas:
/// Y = 0.2569 * R + 0.5044 * G + 0.0979 * B + 16
/// U = -0.1483 * R - 0.2911 * G + 0.4394 * B + 128
/// V = 0.4394 * R - 0.3679 * G - 0.0715 * B + 128
const WEBP_MATRIX: SharpYuvConversionMatrix = SharpYuvConversionMatrix {
    rgb_to_y: [16839, 33059, 6420, 16 << 16],
    rgb_to_u: [-9719, -19081, 28800, 128 << 16],
    rgb_to_v: [28800, -24116, -4684, 128 << 16],
};
/// Kr=0.2990f Kb=0.1140f bit_depth=8 range=kSharpYuvRangeLimited
const REC601_LIMITED_MATRIX: SharpYuvConversionMatrix = SharpYuvConversionMatrix {
    rgb_to_y: [16829, 33039, 6416, 16 << 16],
    rgb_to_u: [-9714, -19071, 28784, 128 << 16],
    rgb_to_v: [28784, -24103, -4681, 128 << 16],
};
/// Kr=0.2990f Kb=0.1140f bit_depth=8 range=kSharpYuvRangeFull
const REC601_FULL_MATRIX: SharpYuvConversionMatrix = SharpYuvConversionMatrix {
    rgb_to_y: [19595, 38470, 7471, 0],
    rgb_to_u: [-11058, -21710, 32768, 128 << 16],
    rgb_to_v: [32768, -27439, -5329, 128 << 16],
};
// Kr=0.2126f Kb=0.0722f bit_depth=8 range=kSharpYuvRangeLimited
const REC709_LIMITED_MATRIX: SharpYuvConversionMatrix = SharpYuvConversionMatrix {
    rgb_to_y: [11966, 40254, 4064, 16 << 16],
    rgb_to_u: [-6596, -22189, 28784, 128 << 16],
    rgb_to_v: [28784, -26145, -2639, 128 << 16],
};
// Kr=0.2126f Kb=0.0722f bit_depth=8 range=kSharpYuvRangeFull
const REC709_FULL_MATRIX: SharpYuvConversionMatrix = SharpYuvConversionMatrix {
    rgb_to_y: [13933, 46871, 4732, 0],
    rgb_to_u: [-7509, -25259, 32768, 128 << 16],
    rgb_to_v: [32768, -29763, -3005, 128 << 16],
};

/// Returns a pointer to a matrix for one of the predefined colorspaces.
#[unsafe(export_name = prefix!(SharpYuvGetConversionMatrix))]
pub extern "C" fn SharpYuvGetConversionMatrix(
    matrix_type: SharpYuvMatrixType,
) -> *const SharpYuvConversionMatrix {
    match matrix_type {
        SharpYuvMatrixType::SharpYuvMatrixWebp => &WEBP_MATRIX,
        SharpYuvMatrixType::SharpYuvMatrixRec601Limited => &REC601_LIMITED_MATRIX,
        SharpYuvMatrixType::SharpYuvMatrixRec601Full => &REC601_FULL_MATRIX,
        SharpYuvMatrixType::SharpYuvMatrixRec709Limited => &REC709_LIMITED_MATRIX,
        SharpYuvMatrixType::SharpYuvMatrixRec709Full => &REC709_FULL_MATRIX,
        SharpYuvMatrixType::SharpYuvMatrixNum => ptr::null(),
    }
}
