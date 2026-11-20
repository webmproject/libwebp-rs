// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Image transforms and color space conversion methods for lossless decoder.

use crate::dsp::{
    kLog2Table, kSLog2Table, VP8LFastLog2Slow, VP8LFastSLog2Slow, PREFIX_ENCODE_CODE,
    PREFIX_ENCODE_EXTRA_BITS_VALUE,
};
use crate::utils::BitsLog2Floor;
use libc::c_int;
use std::ops::{Add, Div, Sub};

//------------------------------------------------------------------------------
// Decoding

/// color mapping related functions.
#[inline(always)]
pub fn vp8_get_argb_index(idx: u32) -> u32 {
    (idx >> 8) & 0xff
}

#[inline(always)]
pub fn vp8_get_alpha_index(idx: u8) -> u8 {
    idx
}

#[inline(always)]
pub fn vp8_get_argb_value(val: u32) -> u32 {
    val
}

#[inline(always)]
pub fn vp8_get_alpha_value(val: u32) -> u8 {
    ((val >> 8) & 0xff) as u8
}

//------------------------------------------------------------------------------
// Misc methods.

/// Computes sampled size of 'size' when sampling using 'sampling bits'.
#[inline(always)]
pub fn vp8l_sub_sample_size(size: u32, sampling_bits: u32) -> u32 {
    (size + (1 << sampling_bits) - 1) >> sampling_bits
}

/// Converts near lossless quality into max number of bits shaved off.
#[inline(always)]
pub fn vp8l_near_lossless_bits(near_lossless_quality: c_int) -> c_int {
    //    100 -> 0
    // 80..99 -> 1
    // 60..79 -> 2
    // 40..59 -> 3
    // 20..39 -> 4
    //  0..19 -> 5
    5 - near_lossless_quality / 20
}

// -----------------------------------------------------------------------------
// Faster logarithm for integers. Small values use a look-up table.

/// The threshold till approximate version of log_2 can be used.
/// Practically, we can get rid of the call to log() as the two values match to
/// very high degree (the ratio of these two is 0.99999x).
/// Keeping a high threshold for now.
pub const APPROX_LOG_WITH_CORRECTION_MAX: usize = 65536;
pub const APPROX_LOG_MAX: usize = 4096;
/// VP8LFastLog2 and VP8LFastSLog2 are used on elements from image histograms.
/// The histogram values cannot exceed the maximum number of pixels, which
/// is (1 << 14) * (1 << 14). Therefore S * log(S) < (1 << 33).
/// No more than 32 bits of precision should be chosen.
/// To match the original float implementation, 23 bits of precision are used.
pub const LOG_2_PRECISION_BITS: usize = 23;
const LOG_2_RECIPROCAL: f64 = 1.44269504088896338700465094007086;
/// LOG_2_RECIPROCAL * (1 << LOG_2_PRECISION_BITS)
pub const LOG_2_RECIPROCAL_FIXED_DOUBLE: f64 = 12102203.161561485379934310913085937500;
pub const LOG_2_RECIPROCAL_FIXED: u64 = 12102203;
pub const LOG_LOOKUP_IDX_MAX: usize = 256;
pub type VP8LFastLog2SlowFunc = Option<unsafe fn(v: u32) -> u32>;
pub type VP8LFastSLog2SlowFunc = Option<unsafe fn(v: u32) -> u64>;

#[inline(always)]
pub fn vp8l_fast_log2(v: u32) -> u32 {
    if (v < LOG_LOOKUP_IDX_MAX as u32) {
        kLog2Table[v as usize]
    } else {
        unsafe { VP8LFastLog2Slow.expect("VP8LFastLog2Slow is not set")(v) }
    }
}
/// Fast calculation of v * log2(v) for integer input.
#[inline(always)]
pub fn vp8l_fast_s_log2(v: u32) -> u64 {
    if (v < LOG_LOOKUP_IDX_MAX as u32) {
        kSLog2Table[v as usize]
    } else {
        unsafe { VP8LFastSLog2Slow.expect("VP8LFastSLog2Slow is not set")(v) }
    }
}

#[inline(always)]
pub fn right_shift_round(v: u64, shift: u32) -> u64 {
    (v + (1 << (shift as u64) >> 1)) >> (shift as u64)
}

#[inline(always)]
pub fn div_round<
    T: Add<Output = T> + Sub<Output = T> + PartialOrd + Div<Output = T> + Copy + From<u8>,
>(
    a: T,
    b: T,
) -> T {
    if (a < T::from(0)) == (b < T::from(0)) {
        (a + b / T::from(2)) / b
    } else {
        (a - b / T::from(2)) / b
    }
}

const WEBP_INT64_MAX: i64 = ((1u64 << 63) - 1) as i64;
const WEBP_UINT64_MAX: u64 = !0;

// -----------------------------------------------------------------------------
// PrefixEncode()

/// Splitting of distance and length codes into prefixes and
/// extra bits. The prefixes are encoded with an entropy code
/// while the extra bits are stored just as normal bits.
#[inline(always)]
pub fn vp8l_prefix_encode_bits_no_lut(
    mut distance: c_int,
    code: *mut c_int,
    extra_bits: *mut c_int,
) {
    distance -= 1;
    let highest_bit = BitsLog2Floor(distance as u32);
    let second_highest_bit = (distance >> (highest_bit - 1)) & 1;
    unsafe {
        *extra_bits = highest_bit - 1;
        *code = 2 * highest_bit + second_highest_bit;
    }
}

#[inline(always)]
pub fn vp8l_prefix_encode_no_lut(
    mut distance: c_int,
    code: *mut c_int,
    extra_bits: *mut c_int,
    extra_bits_value: *mut c_int,
) {
    distance -= 1;
    let highest_bit = BitsLog2Floor(distance as u32);
    let second_highest_bit = (distance >> (highest_bit - 1)) & 1;
    unsafe {
        *extra_bits = highest_bit - 1;
        *extra_bits_value = distance & ((1 << *extra_bits) - 1);
        *code = 2 * highest_bit + second_highest_bit;
    }
}

pub const PREFIX_LOOKUP_IDX_MAX: usize = 512;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VP8LPrefixCode {
    pub code: i8,
    pub extra_bits: i8,
}

#[inline(always)]
pub fn vp8l_prefix_encode_bits(distance: c_int, code: *mut c_int, extra_bits: *mut c_int) {
    if (distance < PREFIX_LOOKUP_IDX_MAX as c_int) {
        unsafe {
            let prefix_code = PREFIX_ENCODE_CODE[distance as usize];
            *code = prefix_code.code as c_int;
            *extra_bits = prefix_code.extra_bits as c_int;
        }
    } else {
        vp8l_prefix_encode_bits_no_lut(distance, code, extra_bits);
    }
}

#[inline(always)]
pub fn vp8l_prefix_encode(
    distance: c_int,
    code: *mut c_int,
    extra_bits: *mut c_int,
    extra_bits_value: *mut c_int,
) {
    if (distance < PREFIX_LOOKUP_IDX_MAX as c_int) {
        unsafe {
            let prefix_code = PREFIX_ENCODE_CODE[distance as usize];
            *code = prefix_code.code as c_int;
            *extra_bits = prefix_code.extra_bits as c_int;
            *extra_bits_value = PREFIX_ENCODE_EXTRA_BITS_VALUE[distance as usize] as c_int;
        }
    } else {
        vp8l_prefix_encode_no_lut(distance, code, extra_bits, extra_bits_value);
    }
}

/// Sum of each component, mod 256.
#[inline(always)]
pub fn vp8l_add_pixels(a: u32, b: u32) -> u32 {
    let alpha_and_green = (a & 0xff00ff00).wrapping_add(b & 0xff00ff00);
    let red_and_blue = (a & 0x00ff00ff).wrapping_add(b & 0x00ff00ff);
    (alpha_and_green & 0xff00ff00) | (red_and_blue & 0x00ff00ff)
}

/// Difference of each component, mod 256.
#[inline(always)]
pub fn vp8l_sub_pixels(a: u32, b: u32) -> u32 {
    let alpha_and_green = 0x00ff00ffu32.wrapping_add(a & 0xff00ff00).wrapping_sub(b & 0xff00ff00);
    let red_and_blue = 0xff00ff00u32.wrapping_add(a & 0x00ff00ff).wrapping_sub(b & 0x00ff00ff);
    (alpha_and_green & 0xff00ff00) | (red_and_blue & 0x00ff00ff)
}

//------------------------------------------------------------------------------
// Transform-related functions used in both encoding and decoding.

/// Macros used to create a batch predictor that iteratively uses a
/// one-pixel predictor.
/// The predictor is added to the output pixel (which
/// is therefore considered as a residual) to get the final prediction.
#[macro_export]
macro_rules! generate_predictor_add {
    ($predictor:ident, $predictor_add:ident) => {
        unsafe fn $predictor_add(
            in_: *const u32,
            upper: *const u32,
            num_pixels: c_int,
            out: *mut u32,
        ) {
            debug_assert!(!upper.is_null());
            unsafe {
                for x in 0..num_pixels {
                    let pred = $predictor(out.offset(x as isize - 1), upper.add(x as usize)) as u32;
                    *out.add(x as usize) = crate::dsp::vp8l_add_pixels(*in_.add(x as usize), pred);
                }
            }
        }
    };
}
