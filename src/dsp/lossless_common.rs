// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Image transforms and color space conversion methods for lossless decoder.

#![deny(unsafe_code)]

use crate::dsp::lossless_enc::{fast_log2_slow_rust, fast_slog2_slow_rust};
use crate::dsp::{kSLog2Table, LOG2_TABLE, PREFIX_ENCODE_CODE, PREFIX_ENCODE_EXTRA_BITS_VALUE};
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

/// Fast calculation of `log2(v) * (1 << LOG_2_PRECISION_BITS)` for integer input.
#[inline(always)]
pub fn vp8l_fast_log2(v: u32) -> u32 {
    if let Ok(idx) = usize::try_from(v)
        && let Some(&val) = LOG2_TABLE.get(idx)
    {
        return val;
    }
    fast_log2_slow_rust(v)
}

/// Fast calculation of `v * log2(v) * (1 << LOG_2_PRECISION_BITS)` for integer input.
#[inline(always)]
pub fn vp8l_fast_s_log2(v: u32) -> u64 {
    if let Ok(idx) = usize::try_from(v)
        && let Some(&val) = kSLog2Table.get(idx)
    {
        return val;
    }
    fast_slog2_slow_rust(v)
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

/// Prefix code and extra-bit count returned by [`vp8l_prefix_encode_bits`] and
/// [`vp8l_prefix_encode_bits_no_lut`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixEncodingBits {
    /// Prefix entropy code.
    pub code: c_int,
    /// Number of extra bits following the prefix code.
    pub extra_bits: c_int,
}

/// Full prefix encoding result returned by [`vp8l_prefix_encode`] and
/// [`vp8l_prefix_encode_no_lut`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixEncoding {
    /// Prefix entropy code.
    pub code: c_int,
    /// Number of extra bits following the prefix code.
    pub extra_bits: c_int,
    /// Value encoded in the `extra_bits` bits.
    pub extra_bits_value: c_int,
}

/// Splitting of distance and length codes into prefixes and
/// extra bits. The prefixes are encoded with an entropy code
/// while the extra bits are stored just as normal bits.
#[inline(always)]
pub fn vp8l_prefix_encode_bits_no_lut(distance: c_int) -> PrefixEncodingBits {
    let enc = vp8l_prefix_encode_no_lut(distance);
    PrefixEncodingBits { code: enc.code, extra_bits: enc.extra_bits }
}

/// Splits `distance` into prefix code, extra-bit count, and extra-bit value without using lookup
/// tables.
#[inline(always)]
pub fn vp8l_prefix_encode_no_lut(distance: c_int) -> PrefixEncoding {
    if distance <= 1 {
        return PrefixEncoding { code: 0, extra_bits: 0, extra_bits_value: 0 };
    }
    if distance == 2 {
        return PrefixEncoding { code: 1, extra_bits: 0, extra_bits_value: 0 };
    }
    let dist = (distance - 1) as u32;
    let highest_bit = BitsLog2Floor(dist);
    let extra_bits = highest_bit - 1;
    let second_highest_bit = ((dist >> extra_bits) & 1) as c_int;
    let extra_bits_value = (dist & ((1u32 << extra_bits) - 1)) as c_int;
    let code = 2 * highest_bit + second_highest_bit;
    PrefixEncoding { code, extra_bits, extra_bits_value }
}

/// Number of entries in the prefix-encoding lookup tables.
pub const PREFIX_LOOKUP_IDX_MAX: usize = 512;

/// Prefix code and extra-bit count entry for small distances.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VP8LPrefixCode {
    pub code: i8,
    pub extra_bits: i8,
}

/// Splits `distance` into prefix code and extra-bit count, using the lookup table for small
/// distances.
#[inline(always)]
pub fn vp8l_prefix_encode_bits(distance: c_int) -> PrefixEncodingBits {
    if let Ok(idx) = usize::try_from(distance)
        && let Some(prefix_code) = PREFIX_ENCODE_CODE.get(idx)
    {
        return PrefixEncodingBits {
            code: prefix_code.code as c_int,
            extra_bits: prefix_code.extra_bits as c_int,
        };
    }
    vp8l_prefix_encode_bits_no_lut(distance)
}

/// Splits `distance` into prefix code, extra-bit count, and extra-bit value, using lookup tables for
/// small distances.
#[inline(always)]
pub fn vp8l_prefix_encode(distance: c_int) -> PrefixEncoding {
    if let Ok(idx) = usize::try_from(distance)
        && let (Some(prefix_code), Some(&extra_bits_value)) =
            (PREFIX_ENCODE_CODE.get(idx), PREFIX_ENCODE_EXTRA_BITS_VALUE.get(idx))
    {
        return PrefixEncoding {
            code: prefix_code.code as c_int,
            extra_bits: prefix_code.extra_bits as c_int,
            extra_bits_value: extra_bits_value as c_int,
        };
    }
    vp8l_prefix_encode_no_lut(distance)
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

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn prefix_encode_matches_no_lut_and_reconstructs_distance() {
        for d in 0..1024 {
            let full = vp8l_prefix_encode(d);
            let no_lut = vp8l_prefix_encode_no_lut(d);
            let bits = vp8l_prefix_encode_bits(d);
            let bits_no_lut = vp8l_prefix_encode_bits_no_lut(d);

            expect_eq!(full, no_lut, "mismatch at distance {d}");
            expect_eq!(bits, bits_no_lut, "bits mismatch at distance {d}");
            expect_eq!(
                bits,
                PrefixEncodingBits { code: full.code, extra_bits: full.extra_bits },
                "bits/full mismatch at distance {d}"
            );

            if d >= 3 {
                expect_eq!(full.extra_bits, (full.code / 2) - 1, "extra_bits at distance {d}");
                let second_bit = full.code % 2;
                let reconstructed =
                    ((2 + second_bit) << full.extra_bits) + full.extra_bits_value + 1;
                expect_eq!(reconstructed, d, "reconstruction at distance {d}");
            }
        }
    }

    #[gtest]
    fn prefix_encode_handles_edge_and_negative_distances() {
        let zero = PrefixEncoding { code: 0, extra_bits: 0, extra_bits_value: 0 };
        let zero_bits = PrefixEncodingBits { code: 0, extra_bits: 0 };
        for d in [c_int::MIN, -100, -1, 0, 1] {
            expect_eq!(vp8l_prefix_encode(d), zero);
            expect_eq!(vp8l_prefix_encode_no_lut(d), zero);
            expect_eq!(vp8l_prefix_encode_bits(d), zero_bits);
            expect_eq!(vp8l_prefix_encode_bits_no_lut(d), zero_bits);
        }

        let two = PrefixEncoding { code: 1, extra_bits: 0, extra_bits_value: 0 };
        let two_bits = PrefixEncodingBits { code: 1, extra_bits: 0 };
        expect_eq!(vp8l_prefix_encode(2), two);
        expect_eq!(vp8l_prefix_encode_no_lut(2), two);
        expect_eq!(vp8l_prefix_encode_bits(2), two_bits);
        expect_eq!(vp8l_prefix_encode_bits_no_lut(2), two_bits);

        for d in [3, 4, 511, 512, 1 << 20, c_int::MAX - 1, c_int::MAX] {
            let enc = vp8l_prefix_encode(d);
            let bits = PrefixEncodingBits { code: enc.code, extra_bits: enc.extra_bits };
            expect_eq!(vp8l_prefix_encode_no_lut(d), enc);
            expect_eq!(vp8l_prefix_encode_bits(d), bits);
            expect_eq!(vp8l_prefix_encode_bits_no_lut(d), bits);
            let second_bit = enc.code % 2;
            let reconstructed =
                ((2u32 + second_bit as u32) << enc.extra_bits) + enc.extra_bits_value as u32 + 1;
            expect_eq!(reconstructed, d as u32);
        }
    }

    #[gtest]
    fn fast_log2_and_slog2_work_without_init() {
        for v in [0u32, 1, 2, 127, 255] {
            expect_eq!(vp8l_fast_log2(v), LOG2_TABLE[v as usize]);
            expect_eq!(vp8l_fast_s_log2(v), kSLog2Table[v as usize]);
        }

        for v in [256u32, 512, 4096, 65536, 1_000_000] {
            let scale = (1u64 << LOG_2_PRECISION_BITS) as f64;
            let expected_log2 = f64::from(v).log2();
            let got_log2 = f64::from(vp8l_fast_log2(v)) / scale;
            expect_near!(got_log2, expected_log2, 2e-2, "fast_log2({v})");

            let expected_slog2 = f64::from(v) * expected_log2;
            let got_slog2 = vp8l_fast_s_log2(v) as f64 / scale;
            expect_near!(got_slog2, expected_slog2, expected_slog2 * 1e-3, "fast_s_log2({v})");
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[gtest]
    fn fast_log2_and_slog2_are_thread_safe() {
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for v in [0u32, 1, 255, 256, 4096, 65536] {
                        let _ = vp8l_fast_log2(v);
                        let _ = vp8l_fast_s_log2(v);
                    }
                });
            }
        });
    }
}
