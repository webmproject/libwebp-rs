// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Pseudo-random utilities

// `VP8_RANDOM_DITHER_FIX`, `VP8_RANDOM_TABLE_SIZE`, `VP8Random`, `vp8_random_bits2` and
// `vp8_random_bits` are ported from src/dsp/random_utils.h.

use libc::{c_float, c_int, c_void, memcpy};

/// fixed-point precision for dithering
pub const VP8_RANDOM_DITHER_FIX: c_int = 8;
const VP8_RANDOM_TABLE_SIZE: c_int = 55;

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct VP8Random {
    index1: c_int,
    index2: c_int,
    tab: [u32; VP8_RANDOM_TABLE_SIZE as usize],
    amp: c_int,
}

/// 31b-range values
const RANDOM_TABLE: [u32; VP8_RANDOM_TABLE_SIZE as usize] = [
    0x0de15230, 0x03b31886, 0x775faccb, 0x1c88626a, 0x68385c55, 0x14b3b828, 0x4a85fef8, 0x49ddb84b,
    0x64fcf397, 0x5c550289, 0x4a290000, 0x0d7ec1da, 0x5940b7ab, 0x5492577d, 0x4e19ca72, 0x38d38c69,
    0x0c01ee65, 0x32a1755f, 0x5437f652, 0x5abb2c32, 0x0faa57b1, 0x73f533e7, 0x685feeda, 0x7563cce2,
    0x6e990e83, 0x4730a7ed, 0x4fc0d9c6, 0x496b153c, 0x4f1403fa, 0x541afb0c, 0x73990b32, 0x26d7cb1c,
    0x6fcc3706, 0x2cbb77d8, 0x75762f2a, 0x6425ccdd, 0x24b35461, 0x0a7d8715, 0x220414a8, 0x141ebf67,
    0x56b41583, 0x73e502e3, 0x44cab16f, 0x28264d42, 0x73baaefb, 0x0a50ebed, 0x1d6ab6fb, 0x0d3ad40b,
    0x35db3b68, 0x2b081e83, 0x77ce6b95, 0x5181e5f0, 0x78853bbc, 0x009f9494, 0x27e5ed3c,
];

/// Initializes random generator with an amplitude 'dithering' in range [0..1].
pub unsafe fn vp8_init_random(rg: *mut VP8Random, dithering: c_float) {
    unsafe {
        memcpy(
            (*rg).tab.as_mut_ptr().cast::<c_void>(),
            RANDOM_TABLE.as_ptr().cast::<c_void>(),
            std::mem::size_of_val(&RANDOM_TABLE),
        );
        (*rg).index1 = 0;
        (*rg).index2 = 31;
        (*rg).amp = if dithering < 0.0 {
            0
        } else if dithering > 1.0 {
            1 << VP8_RANDOM_DITHER_FIX
        } else {
            ((1 << VP8_RANDOM_DITHER_FIX) as c_float * dithering) as c_int
        };
    }
}

/// Returns a centered pseudo-random number with 'num_bits' amplitude.
/// (uses D.Knuth's Difference-based random generator).
/// 'amp' is in VP8_RANDOM_DITHER_FIX fixed-point precision.
#[inline(always)]
pub fn vp8_random_bits2(rg: *mut VP8Random, num_bits: c_int, amp: c_int) -> c_int {
    debug_assert!(num_bits + VP8_RANDOM_DITHER_FIX <= 31);
    let index1: usize = unsafe { (*rg).index1.try_into().expect("index1 does not fit in usize") };
    let index2: usize = unsafe { (*rg).index2.try_into().expect("index2 does not fit in usize") };
    let mut diff = unsafe { (*rg).tab[index1].wrapping_sub((*rg).tab[index2]) };
    if (diff as c_int) < 0 {
        diff = diff.wrapping_add(1u32 << 31);
    }
    unsafe {
        (*rg).tab[index1] = diff;
        (*rg).index1 += 1;
        if (*rg).index1 == VP8_RANDOM_TABLE_SIZE {
            (*rg).index1 = 0;
        }
        (*rg).index2 += 1;
        if (*rg).index2 == VP8_RANDOM_TABLE_SIZE {
            (*rg).index2 = 0;
        }
    }
    // sign-extend, 0-center
    // We are using `as` instead of `try_into` since `diff << 1` does overflow the range of `c_int`.
    let mut diff = (diff << 1) as c_int >> (32 - num_bits);
    diff = (diff * amp) >> VP8_RANDOM_DITHER_FIX; // restrict range
    diff += 1 << (num_bits - 1); // shift back to 0.5-center
    return diff;
}

#[inline(always)]
pub fn vp8_random_bits(rg: *mut VP8Random, num_bits: c_int) -> c_int {
    vp8_random_bits2(rg, num_bits, unsafe { (*rg).amp })
}
