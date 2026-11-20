// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Image transforms and color space conversion methods for lossless decoder.

use crate::dec::VP8LTransform;
use crate::webp::decode::WebpCspMode;
use libc::c_int;

//------------------------------------------------------------------------------
// Decoding

pub type VP8LPredictorFunc = Option<unsafe fn(left: *const u32, top: *const u32) -> u32>;
/// These Add/Sub function expects upper[-1] and out[-1] to be readable.
pub type VP8LPredictorAddSubFunc = Option<
    unsafe fn(
        in_: *const u32,
        upper: *const u32,
        num_pixels: c_int,
        out: *mut u32, /* WEBP_RESTRICT */
    ),
>;
pub type VP8LProcessDecBlueAndRedFunc =
    Option<unsafe fn(src: *const u32, num_pixels: c_int, dst: *mut u32)>;
/// Note: the members are u8, so that any negative values are
/// automatically converted to "mod 256" values.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct VP8LMultipliers {
    pub green_to_red: u8,
    pub green_to_blue: u8,
    pub red_to_blue: u8,
}
pub type VP8LTransformColorInverseFunc =
    Option<unsafe fn(m: *const VP8LMultipliers, src: *const u32, num_pixels: c_int, dst: *mut u32)>;
/// Color space conversion.
pub type VP8LConvertFunc = Option<
    unsafe fn(
        src: *const u32, /* WEBP_RESTRICT */
        num_pixels: c_int,
        dst: *mut u8, /* WEBP_RESTRICT */
    ),
>;
pub type VP8LMapARGBFunc = Option<
    unsafe fn(
        src: *const u32,
        color_map: *const u32,
        dst: *mut u32,
        y_start: c_int,
        y_end: c_int,
        width: c_int,
    ),
>;
pub type VP8LMapAlphaFunc = Option<
    unsafe fn(
        src: *const u8,
        color_map: *const u32,
        dst: *mut u8,
        y_start: c_int,
        y_end: c_int,
        width: c_int,
    ),
>;

//------------------------------------------------------------------------------
// Encoding

pub type VP8LProcessEncBlueAndRedFunc = Option<unsafe fn(dst: *mut u32, num_pixels: c_int)>;

pub type VP8LTransformColorFunc = Option<
    unsafe fn(
        m: *const VP8LMultipliers, /* WEBP_RESTRICT */
        dst: *mut u32,             /* WEBP_RESTRICT */
        num_pixels: c_int,
    ),
>;
pub type VP8LCollectColorBlueTransformsFunc = Option<
    unsafe fn(
        argb: *const u32, /* WEBP_RESTRICT */
        stride: c_int,
        tile_width: c_int,
        tile_height: c_int,
        green_to_blue: c_int,
        red_to_blue: c_int,
        histo: *mut u32,
    ),
>;
pub type VP8LCollectColorRedTransformsFunc = Option<
    unsafe fn(
        argb: *const u32, /* WEBP_RESTRICT */
        stride: c_int,
        tile_width: c_int,
        tile_height: c_int,
        green_to_red: c_int,
        histo: *mut u32,
    ),
>;

// -----------------------------------------------------------------------------
// Huffman-cost related functions.

pub type VP8LCostFunc = Option<unsafe fn(population: *const u32, length: c_int) -> u32>;
pub type VP8LCombinedShannonEntropyFunc = Option<unsafe fn(x: &[u32; 256], y: &[u32; 256]) -> u64>;
pub type VP8LShannonEntropyFunc = Option<unsafe fn(x: *const u32, length: c_int) -> u64>;
/// small struct to hold counters
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VP8LStreaks {
    /// index: 0=zero streak, 1=non-zero streak
    pub counts: [c_int; 2],
    /// [zero/non-zero][streak<3 / streak>=3]
    pub streaks: [[c_int; 2]; 2],
}
/// small struct to hold bit entropy results
#[repr(C)]
pub struct VP8LBitEntropy {
    /// entropy
    pub entropy: u64,
    /// sum of the population
    pub sum: u32,
    /// number of non-zero elements in the population
    pub nonzeros: c_int,
    /// maximum value in the population
    pub max_val: u32,
    /// index of the last non-zero in the population
    pub nonzero_code: u32,
}
/// Get the combined symbol bit entropy and Huffman cost stats for the
/// distributions 'X' and 'Y'. Those results can then be refined according to
/// codec specific heuristics.
pub type VP8LGetCombinedEntropyUnrefinedFunc = Option<
    unsafe fn(
        x: *const u32,
        y: *const u32,
        length: c_int,
        bit_entropy: *mut VP8LBitEntropy, /* WEBP_RESTRICT */
        stats: *mut VP8LStreaks,          /* WEBP_RESTRICT */
    ),
>;
/// Get the entropy for the distribution 'X'.
pub type VP8LGetEntropyUnrefinedFunc = Option<
    unsafe fn(
        x: *const u32,
        length: c_int,
        bit_entropy: *mut VP8LBitEntropy, /* WEBP_RESTRICT */
        stats: *mut VP8LStreaks,          /* WEBP_RESTRICT */
    ),
>;
pub type VP8LAddVectorFunc = Option<
    unsafe fn(
        a: *const u32, /* WEBP_RESTRICT */
        b: *const u32, /* WEBP_RESTRICT */
        out: *mut u32, /* WEBP_RESTRICT */
        size: c_int,
    ),
>;
pub type VP8LAddVectorEqFunc = Option<
    unsafe fn(
        a: *const u32, /* WEBP_RESTRICT */
        out: *mut u32, /* WEBP_RESTRICT */
        size: c_int,
    ),
>;

// -----------------------------------------------------------------------------
// PrefixEncode()

pub type VP8LVectorMismatchFunc =
    Option<unsafe fn(array1: *const u32, array2: *const u32, length: c_int) -> c_int>;
pub type VP8LBundleColorMapFunc = Option<
    unsafe fn(
        row: *const u8, /* WEBP_RESTRICT */
        width: c_int,
        xbits: c_int,
        dst: *mut u32, /* WEBP_RESTRICT */
    ),
>;
