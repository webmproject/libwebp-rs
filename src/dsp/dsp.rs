// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//!   Speed-critical functions.
#![allow(unused)]

use crate::dec::{NUM_BMODES, NUM_B_DC_MODES};
use crate::enc::{VP8Matrix, VP8Residual};
use crate::utils::WebPRescaler;
use crate::webp::decode::WebpCspMode;
use libc::{c_double, c_int};

pub const BPS: u32 = 32; // this is the common stride for enc/dec

//------------------------------------------------------------------------------
// Encoding

// Transforms
/// VP8Idct: Does one of two inverse transforms. If do_two is set, the transforms
///          will be done for (ref, in, dst) and (ref + 4, in + 16, dst + 4).
/// C declaration: (const uint8_t* WEBP_RESTRICT ref, const int16_t* WEBP_RESTRICT in, uint8_t*
/// WEBP_RESTRICT dst, int do_two)
pub type VP8Idct = Option<unsafe fn(ref_: *const u8, in_: *const i16, dst: *mut u8, do_two: c_int)>;
/// C declaration: (const uint8_t* WEBP_RESTRICT src, const uint8_t* WEBP_RESTRICT ref, int16_t*
/// WEBP_RESTRICT out)
pub type VP8Fdct = Option<unsafe fn(src: *const u8, ref_: *const u8, out: *mut i16)>;
/// C declaration: (const int16_t* WEBP_RESTRICT in, int16_t* WEBP_RESTRICT out)
pub type VP8WHT = Option<unsafe fn(in_: *const i16, out: *mut i16)>;

// Predictions
/// *dst is the destination block. *top and *left can be NULL.
/// C declaration: (uint8_t* WEBP_RESTRICT dst, const uint8_t* WEBP_RESTRICT left, const uint8_t*
/// WEBP_RESTRICT top)
pub type VP8IntraPreds = Option<unsafe fn(dst: *mut u8, left: *const u8, top: *const u8)>;
/// C declaration: (uint8_t* WEBP_RESTRICT dst, const uint8_t* WEBP_RESTRICT top)
pub type VP8Intra4Preds = Option<unsafe fn(dst: *mut u8, top: *const u8)>;

/// C declaration: (const uint8_t* WEBP_RESTRICT pix, const uint8_t* WEBP_RESTRICT ref)
pub type VP8Metric = Option<unsafe fn(pix: *const u8, ref_: *const u8) -> c_int>;

/// C declaration: (const uint8_t* WEBP_RESTRICT pix, const uint8_t* WEBP_RESTRICT ref, const
/// uint16_t* WEBP_RESTRICT const weights)
pub type VP8WMetric =
    Option<unsafe fn(pix: *const u8, ref_: *const u8, weights: *const u16) -> c_int>;

/// C declaration: (const uint8_t* WEBP_RESTRICT ref, uint32_t dc[4])
pub type VP8MeanMetric = Option<unsafe fn(ref_: *const u8, dc: *mut u32)>;

/// C declaration: (const uint8_t* WEBP_RESTRICT src, uint8_t* WEBP_RESTRICT dst)
pub type VP8BlockCopy = Option<unsafe fn(src: *const u8, dst: *mut u8)>;
// Quantization
/// C declaration: (int16_t in[16], int16_t out[16], const struct VP8Matrix* WEBP_RESTRICT const
/// mtx)
pub type VP8QuantizeBlock =
    Option<unsafe fn(in_: *mut i16, out: *mut i16, mtx: *const VP8Matrix) -> c_int>;
/// Same as VP8QuantizeBlock, but quantizes two consecutive blocks.
/// C declaration: (int16_t in[32], int16_t out[32], const struct VP8Matrix* WEBP_RESTRICT const
/// mtx)
pub type VP8Quantize2Blocks =
    Option<unsafe fn(in_: *mut i16, out: *mut i16, mtx: *const VP8Matrix) -> c_int>;

/// Specific to 2nd transform.
/// C declaration: (int16_t in[16], int16_t out[16], const struct VP8Matrix* WEBP_RESTRICT const
/// mtx)
pub type VP8QuantizeBlockWHT =
    Option<unsafe fn(in_: *mut i16, out: *mut i16, mtx: *const VP8Matrix) -> c_int>;

// Collect histogram for susceptibility calculation.
pub const MAX_COEFF_THRESH: c_int = 31; // size of histogram used by CollectHistogram.
#[repr(C)]
pub struct VP8Histogram {
    /// We only need to store max_value and last_non_zero, not the distribution.
    pub max_value: c_int,
    pub last_non_zero: c_int,
}
/// C declaration: (const uint8_t* WEBP_RESTRICT ref, const uint8_t* WEBP_RESTRICT pred, int
/// start_block, int end_block, VP8Histogram* WEBP_RESTRICT const histo)
pub type VP8CHisto = Option<
    unsafe fn(
        ref_: *const u8,
        pred: *const u8,
        start_block: c_int,
        end_block: c_int,
        histo: *mut VP8Histogram,
    ),
>;

//------------------------------------------------------------------------------
// cost functions (encoding)

/// C declaration: (const int16_t* WEBP_RESTRICT const coeffs, struct VP8Residual* WEBP_RESTRICT
/// const res)
pub type VP8SetResidualCoeffsFunc = Option<unsafe fn(coeffs: *const i16, res: *mut VP8Residual)>;

/// Cost calculation function.
pub type VP8GetResidualCostFunc = Option<unsafe fn(ctx0: c_int, res: *const VP8Residual) -> c_int>;

//------------------------------------------------------------------------------
// SSIM / PSNR utils

/// Struct for accumulating statistical moments.
#[repr(C)]
pub struct VP8DistoStats {
    /// Sum(w_i): sum of weights.
    pub w: u32,
    /// Sum(w_i * x_i), sum(w_i * y_i).
    pub xm: u32,
    pub ym: u32,
    /// Sum(w_i * x_i * x_i), etc.
    pub xxm: u32,
    pub xym: u32,
    pub yym: u32,
}

pub const VP8_SSIM_KERNEL: c_int = 3; // total size of the kernel: 2 * VP8_SSIM_KERNEL + 1
pub type VP8SSIMGetClippedFunc = Option<
    unsafe fn(
        src1: *const u8,
        stride1: c_int,
        src2: *const u8,
        stride2: c_int,
        // xo, yo: center position
        xo: c_int,
        yo: c_int,
        // W, H: plane dimension
        w: c_int,
        h: c_int,
    ) -> c_double,
>;

/// This version is called with the guarantee that you can load 8 bytes and
/// 8 rows at offset src1 and src2.
#[cfg(not(feature = "webp_reduce_size"))]
pub type VP8SSIMGetFunc =
    Option<unsafe fn(src1: *const u8, stride1: c_int, src2: *const u8, stride2: c_int) -> c_double>;

#[cfg(not(feature = "webp_disable_stats"))]
pub type VP8AccumulateSSEFunc =
    Option<unsafe fn(src1: *const u8, src2: *const u8, len: c_int) -> u32>;

//------------------------------------------------------------------------------
// Decoding

/// C declaration: (const int16_t* WEBP_RESTRICT coeffs, uint8_t* WEBP_RESTRICT dst)
pub type VP8DecIdct = Option<unsafe fn(coeffs: *const i16, dst: *mut u8)>;
/// When doing two transforms, coeffs is actually i16[2][16].
/// C declaration: (const int16_t* WEBP_RESTRICT coeffs, uint8_t* WEBP_RESTRICT dst, int do_two)
pub type VP8DecIdct2 = Option<unsafe fn(coeffs: *const i16, dst: *mut u8, do_two: c_int)>;

pub const WEBP_TRANSFORM_AC3_C1: c_int = 20091;
pub const WEBP_TRANSFORM_AC3_C2: c_int = 35468;

#[inline(always)]
pub fn webp_transform_ac3_mul1(a: c_int) -> c_int {
    ((a * WEBP_TRANSFORM_AC3_C1) >> 16) + a
}

#[inline(always)]
pub fn webp_transform_ac3_mul2(a: c_int) -> c_int {
    (a * WEBP_TRANSFORM_AC3_C2) >> 16
}

/// *dst is the destination block, with stride BPS. Boundary samples are
/// assumed accessible when needed.
pub type VP8PredFunc = Option<unsafe fn(dst: *mut u8)>;

/// Simple filter (only for luma).
pub type VP8SimpleFilterFunc = Option<unsafe fn(p: *mut u8, stride: c_int, thresh: c_int)>;

/// Regular filter (on both macroblock edges and inner edges).
pub type VP8LumaFilterFunc =
    Option<unsafe fn(luma: *mut u8, stride: c_int, thresh: c_int, ithresh: c_int, hev_t: c_int)>;
/// C declaration: (uint8_t* WEBP_RESTRICT u, uint8_t* WEBP_RESTRICT v, int stride, int thresh, int
/// ithresh, int hev_t)
pub type VP8ChromaFilterFunc = Option<
    unsafe fn(u: *mut u8, v: *mut u8, stride: c_int, thresh: c_int, ithresh: c_int, hev_t: c_int),
>;

// Dithering. Combines dithering values (centered around 128) with dst[],
// according to: dst[] = clip(dst[] + (((dither[]-128) + 8) >> 4)
pub const VP8_DITHER_DESCALE: c_int = 4;
pub const VP8_DITHER_DESCALE_ROUNDER: c_int = 1 << (VP8_DITHER_DESCALE - 1);
pub const VP8_DITHER_AMP_BITS: c_int = 7;
pub const VP8_DITHER_AMP_CENTER: c_int = 1 << VP8_DITHER_AMP_BITS;

//------------------------------------------------------------------------------
// WebP I/O

/// Convert a pair of y/u/v lines together to the output rgb/a colorspace.
/// bottom_y can be NULL if only one line of output is needed (at top/bottom).
/// C declaration: (const uint8_t* WEBP_RESTRICT top_y, const uint8_t* WEBP_RESTRICT bottom_y, const
/// uint8_t* WEBP_RESTRICT top_u, const uint8_t* WEBP_RESTRICT top_v, const uint8_t* WEBP_RESTRICT
/// cur_u, const uint8_t* WEBP_RESTRICT cur_v, uint8_t* WEBP_RESTRICT top_dst, uint8_t*
/// WEBP_RESTRICT bottom_dst, int len)
pub type WebPUpsampleLinePairFunc = Option<
    unsafe extern "C" fn(
        top_y: *const u8,
        bottom_y: *const u8,
        top_u: *const u8,
        top_v: *const u8,
        cur_u: *const u8,
        cur_v: *const u8,
        top_dst: *mut u8,
        bottom_dst: *mut u8,
        len: c_int,
    ),
>;

/// Per-row point-sampling methods.
/// C declaration: (const uint8_t* WEBP_RESTRICT y, const uint8_t* WEBP_RESTRICT u, const uint8_t*
/// WEBP_RESTRICT v, uint8_t* WEBP_RESTRICT dst, int len)
pub type WebPSamplerRowFunc = Option<
    unsafe extern "C" fn(y: *const u8, u: *const u8, v: *const u8, dst: *mut u8, len: c_int),
>;

/// YUV444->RGB converters.
/// C declaration: (const uint8_t* WEBP_RESTRICT y, const uint8_t* WEBP_RESTRICT u, const uint8_t*
/// WEBP_RESTRICT v, uint8_t* WEBP_RESTRICT dst, int len)
pub type WebPYUV444Converter = Option<
    unsafe extern "C" fn(y: *const u8, u: *const u8, v: *const u8, dst: *mut u8, len: c_int),
>;

//------------------------------------------------------------------------------
// ARGB -> YUV converters

//------------------------------------------------------------------------------
// Rescaler

/// Import a row of data and save its contribution in the rescaler.
/// 'channel' denotes the channel number to be imported. 'Expand' corresponds to
/// the wrk->x_expand case. Otherwise, 'Shrink' is to be used.
pub type WebPRescalerImportRowFunc = Option<
    unsafe fn(
        wrk: *mut WebPRescaler, // WEBP_RESTRICT
        src: *const u8,         // WEBP_RESTRICT
    ),
>;

/// Export one row (starting at x_out position) from rescaler.
/// 'Expand' corresponds to the wrk->y_expand case.
/// Otherwise 'Shrink' is to be used.
pub type WebPRescalerExportRowFunc = Option<unsafe fn(wrk: *mut WebPRescaler)>;

//------------------------------------------------------------------------------
// Filter functions

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum WebPFilterType {
    None = 0,
    Horizontal = 1,
    Vertical = 2,
    Gradient = 3,
    Last = 4, // end marker
    Best = 5, // meta-types
    Fast = 6,
}

/// C declaration: (const uint8_t* WEBP_RESTRICT in, int width, int height, int stride, uint8_t*
/// WEBP_RESTRICT out)
pub type WebPFilterFunc =
    Option<unsafe fn(in_: *const u8, width: c_int, height: c_int, stride: c_int, out: *mut u8)>;
/// In-place un-filtering.
/// Warning! 'prev_line' pointer can be equal to 'cur_line' or 'preds'.
pub type WebPUnfilterFunc =
    Option<unsafe fn(prev_line: *const u8, preds: *const u8, cur_line: *mut u8, width: c_int)>;
