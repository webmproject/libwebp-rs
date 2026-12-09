// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Near-lossless image preprocessing adjusts pixel values to help
//! compressibility with a guarantee of maximum deviation between original and
//! resulting pixel values.

use crate::dsp::vp8l_near_lossless_bits;
use crate::utils::try_vec_filled;
use crate::webp::encode::WebPPicture;
use libc::{c_int, c_void, memcpy};
use std::mem::size_of;
use std::slice;

const MIN_DIM_FOR_NEAR_LOSSLESS: c_int = 64;
const MAX_LIMIT_BITS: c_int = 5;

/// Quantizes the value up or down to a multiple of 1<<bits (or to 255),
/// choosing the closer one, resolving ties using bankers' rounding.
#[cfg(feature = "webp_near_lossless")]
fn find_closest_discretized(a: u32, bits: c_int) -> u32 {
    let mask = (1 << bits) - 1;
    let biased = a + (mask >> 1) + ((a >> bits) & 1);
    debug_assert!(bits > 0);
    if biased > 0xFF {
        0xFF
    } else {
        biased & !mask
    }
}

/// Applies find_closest_discretized to all channels of pixel.
#[cfg(feature = "webp_near_lossless")]
fn closest_discretized_argb(a: u32, bits: c_int) -> u32 {
    find_closest_discretized(a >> 24, bits) << 24
        | find_closest_discretized((a >> 16) & 0xFF, bits) << 16
        | find_closest_discretized((a >> 8) & 0xFF, bits) << 8
        | find_closest_discretized(a & 0xFF, bits)
}

/// Checks if distance between corresponding channel values of pixels a and b
/// is within the given limit.
#[cfg(feature = "webp_near_lossless")]
fn is_near(a: u32, b: u32, limit: c_int) -> c_int {
    for k in 0..4 {
        let delta = (((a >> (k * 8)) & 0xFF) as c_int) - (((b >> (k * 8)) & 0xFF) as c_int);
        if delta >= limit || delta <= -limit {
            return 0;
        }
    }
    1
}

/// Check that all pixels in 4-connected neighborhood are smooth.
#[cfg(feature = "webp_near_lossless")]
fn is_smooth(
    prev_row: *const u32,
    curr_row: *const u32,
    next_row: *const u32,
    ix: c_int,
    limit: c_int,
) -> c_int {
    (unsafe {
        is_near(*curr_row.offset(ix as isize), *curr_row.offset(ix as isize - 1), limit) != 0
            && is_near(*curr_row.offset(ix as isize), *curr_row.offset(ix as isize + 1), limit) != 0
            && is_near(*curr_row.offset(ix as isize), *prev_row.offset(ix as isize), limit) != 0
            && is_near(*curr_row.offset(ix as isize), *next_row.offset(ix as isize), limit) != 0
    }) as c_int
}

/// Adjusts pixel values of image with given maximum error.
#[cfg(feature = "webp_near_lossless")]
fn near_lossless(
    xsize: c_int,
    ysize: c_int,
    mut argb_src: *const u32,
    stride: c_int,
    limit_bits: c_int,
    copy_buffer: *mut u32,
    mut argb_dst: *mut u32,
) {
    let limit: c_int = 1 << limit_bits;
    let mut prev_row = copy_buffer;
    let mut curr_row = unsafe { prev_row.offset(xsize as isize) };
    let mut next_row = unsafe { curr_row.offset(xsize as isize) };
    unsafe {
        memcpy(
            curr_row as *mut c_void,
            argb_src as *const c_void,
            (xsize as usize) * size_of::<u32>(),
        );
    }
    unsafe {
        memcpy(
            next_row as *mut c_void,
            argb_src.offset(stride as isize) as *const c_void,
            (xsize as usize) * size_of::<u32>(),
        );
    }

    for y in 0..ysize {
        if y == 0 || y == (ysize - 1) {
            unsafe {
                memcpy(
                    argb_dst as *mut c_void,
                    argb_src as *const c_void,
                    (xsize as usize) * size_of::<u32>(),
                );
            }
        } else {
            unsafe {
                memcpy(
                    next_row as *mut c_void,
                    argb_src.offset(stride as isize) as *const c_void,
                    (xsize as usize) * size_of::<u32>(),
                );
            }
            unsafe {
                *argb_dst = *argb_src;
            }
            unsafe {
                *argb_dst.offset(xsize as isize - 1) = *argb_src.offset(xsize as isize - 1);
            }
            for x in 1..(xsize - 1) {
                if is_smooth(prev_row, curr_row, next_row, x, limit) != 0 {
                    unsafe {
                        *argb_dst.offset(x as isize) = *curr_row.offset(x as isize);
                    }
                } else {
                    unsafe {
                        *argb_dst.offset(x as isize) =
                            closest_discretized_argb(*curr_row.offset(x as isize), limit_bits);
                    }
                }
            }
        }

        // Three-way swap.
        let temp = prev_row;
        prev_row = curr_row;
        curr_row = next_row;
        next_row = temp;

        argb_src = unsafe { argb_src.offset(stride as isize) };
        argb_dst = unsafe { argb_dst.offset(xsize as isize) };
    }
}

/// Near lossless preprocessing in RGB color-space.
#[cfg(feature = "webp_near_lossless")]
#[must_use]
pub fn vp8_apply_near_lossless(
    picture: *const WebPPicture,
    quality: c_int,
    argb_dst: *mut u32,
) -> c_int {
    let xsize = unsafe { (*picture).width };
    let ysize = unsafe { (*picture).height };
    let stride = unsafe { (*picture).argb_stride };
    let limit_bits = vp8l_near_lossless_bits(quality);
    debug_assert!(!argb_dst.is_null());
    debug_assert!(limit_bits > 0);
    debug_assert!(limit_bits <= MAX_LIMIT_BITS);

    // For small icon images, don't attempt to apply near-lossless compression.
    if (xsize < MIN_DIM_FOR_NEAR_LOSSLESS && ysize < MIN_DIM_FOR_NEAR_LOSSLESS) || ysize < 3 {
        for i in 0..ysize {
            unsafe {
                memcpy(
                    argb_dst.offset(i as isize * xsize as isize) as *mut c_void,
                    (*picture).argb.offset(i as isize * stride as isize) as *const c_void,
                    (xsize as usize) * size_of::<u32>(),
                );
            }
        }
        return 1;
    }

    if xsize <= 0 {
        return 0;
    }
    let Some(buffer_size) = (xsize as usize).checked_mul(3) else {
        return 0;
    };
    let Some(mut copy_buffer) = try_vec_filled(buffer_size, 0) else {
        return 0;
    };

    near_lossless(
        xsize,
        ysize,
        unsafe { (*picture).argb },
        stride,
        limit_bits,
        copy_buffer.as_mut_ptr(),
        argb_dst,
    );
    let mut i = limit_bits - 1;
    while i != 0 {
        near_lossless(xsize, ysize, argb_dst, xsize, i, copy_buffer.as_mut_ptr(), argb_dst);
        i -= 1;
    }
    1
}

/// Originally defined to suppress empty-translation-unit compiler warnings in
/// C.
#[cfg(not(feature = "webp_near_lossless"))]
pub fn vp8l_near_lossless_stub() {}

#[cfg(feature = "webp_near_lossless")]
#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_find_closest_discretized() {
        expect_eq!(find_closest_discretized(0b0, 1), 0b0);
        expect_eq!(find_closest_discretized(0b01, 1), 0b0);
        expect_eq!(find_closest_discretized(0b10, 1), 0b10);
        expect_eq!(find_closest_discretized(0b11, 1), 0b100);
        expect_eq!(find_closest_discretized(0b100, 1), 0b100);
        expect_eq!(find_closest_discretized(0xFF, 1), 0xFF);
        expect_eq!(find_closest_discretized(0xFFF, 1), 0xFF);

        expect_eq!(find_closest_discretized(0b0, 2), 0b0);
        expect_eq!(find_closest_discretized(0b01, 2), 0b0);
        expect_eq!(find_closest_discretized(0b10, 2), 0b00);
        expect_eq!(find_closest_discretized(0b11, 2), 0b100);
        expect_eq!(find_closest_discretized(0b100, 2), 0b100);
        expect_eq!(find_closest_discretized(0xFF, 2), 0xFF);
        expect_eq!(find_closest_discretized(0xFFF, 2), 0xFF);

        expect_eq!(find_closest_discretized(0b100, 3), 0b0);
        expect_eq!(find_closest_discretized(0b111, 3), 0b1000);
        expect_eq!(find_closest_discretized(0b1000, 3), 0b1000);
        expect_eq!(find_closest_discretized(0b1001, 3), 0b1000);
        expect_eq!(find_closest_discretized(0xFF, 3), 0xFF);
        expect_eq!(find_closest_discretized(0xFFF, 3), 0xFF);
    }

    #[gtest]
    fn test_closest_discretized_argb() {
        expect_eq!(closest_discretized_argb(0x00_00_00_00, 1), 0x00_00_00_00);
        expect_eq!(closest_discretized_argb(0x01_01_01_01, 1), 0x00_00_00_00);
        expect_eq!(closest_discretized_argb(0x02_02_02_02, 1), 0x02_02_02_02);
        expect_eq!(closest_discretized_argb(0x01_02_03_04, 1), 0x00_02_04_04);
        expect_eq!(closest_discretized_argb(0xFF_FF_FF_FF, 1), 0xFF_FF_FF_FF);

        expect_eq!(closest_discretized_argb(0x00_00_00_00, 2), 0x00_00_00_00);
        expect_eq!(closest_discretized_argb(0x01_01_01_01, 2), 0x00_00_00_00);
        expect_eq!(closest_discretized_argb(0x03_03_03_03, 2), 0x04_04_04_04);
        expect_eq!(closest_discretized_argb(0x04_04_04_04, 2), 0x04_04_04_04);
        expect_eq!(closest_discretized_argb(0x05_07_08_09, 2), 0x04_08_08_08);
        expect_eq!(closest_discretized_argb(0xFF_FF_FF_FF, 2), 0xFF_FF_FF_FF);

        expect_eq!(closest_discretized_argb(0x03_04_05_06, 3), 0x00_00_08_08);
        expect_eq!(closest_discretized_argb(0xFF_FF_FF_FF, 3), 0xFF_FF_FF_FF);
    }

    #[gtest]
    fn test_is_near() {
        expect_eq!(is_near(0x00_00_00_00, 0x00_00_00_00, 0), 0);

        expect_eq!(is_near(0x00_00_00_00, 0x00_00_00_00, 1), 1);
        expect_eq!(is_near(0x01_01_01_01, 0x01_01_01_01, 1), 1);
        expect_eq!(is_near(0x00_00_00_FF, 0x00_00_00_FF, 1), 1);
        expect_eq!(is_near(0x01_00_00_00, 0x00_00_00_00, 1), 0);
        expect_eq!(is_near(0x00_01_00_00, 0x00_00_00_00, 1), 0);
        expect_eq!(is_near(0x00_00_01_00, 0x00_00_00_00, 1), 0);
        expect_eq!(is_near(0x00_00_00_01, 0x00_00_00_00, 1), 0);
        expect_eq!(is_near(0x00_00_00_00, 0x01_00_00_00, 1), 0);
        expect_eq!(is_near(0x00_00_00_00, 0x00_01_00_00, 1), 0);
        expect_eq!(is_near(0x00_00_00_00, 0x00_00_01_00, 1), 0);
        expect_eq!(is_near(0x00_00_00_00, 0x00_00_00_01, 1), 0);

        expect_eq!(is_near(0x00_00_00_00, 0x00_00_00_00, 2), 1);
        expect_eq!(is_near(0x01_01_01_01, 0x01_01_01_01, 2), 1);
        expect_eq!(is_near(0x00_00_00_FF, 0x00_00_00_FF, 2), 1);
        expect_eq!(is_near(0x01_00_00_00, 0x00_00_00_00, 2), 1);
        expect_eq!(is_near(0x00_01_00_00, 0x00_00_00_00, 2), 1);
        expect_eq!(is_near(0x00_00_01_00, 0x00_00_00_00, 2), 1);
        expect_eq!(is_near(0x00_00_00_01, 0x00_00_00_00, 2), 1);
        expect_eq!(is_near(0x00_00_00_00, 0x01_00_00_00, 2), 1);
        expect_eq!(is_near(0x00_00_00_00, 0x00_01_00_00, 2), 1);
        expect_eq!(is_near(0x00_00_00_00, 0x00_00_01_00, 2), 1);
        expect_eq!(is_near(0x00_00_00_00, 0x00_00_00_01, 2), 1);
        expect_eq!(is_near(0x00_00_00_00, 0x00_00_00_02, 2), 0);
        expect_eq!(is_near(0x00_00_00_02, 0x00_00_00_00, 2), 0);

        expect_eq!(is_near(0x00_00_00_04, 0x00_00_00_00, 5), 1);
        expect_eq!(is_near(0x00_00_00_05, 0x00_00_00_00, 5), 0);
    }

    #[gtest]
    fn test_is_smooth() {
        assert_eq!(is_smooth([0, 0, 0].as_ptr(), [0, 0, 0].as_ptr(), [0, 0, 0].as_ptr(), 1, 0), 0);
        assert_eq!(is_smooth([0, 0, 0].as_ptr(), [0, 0, 0].as_ptr(), [0, 0, 0].as_ptr(), 1, 1), 1);

        assert_eq!(
            is_smooth([0, 0, 0].as_ptr(), [0, 0x01_00_00_00, 0].as_ptr(), [0, 0, 0].as_ptr(), 1, 1),
            0
        );
        assert_eq!(
            is_smooth([0, 0, 0].as_ptr(), [0, 0x00_01_00_00, 0].as_ptr(), [0, 0, 0].as_ptr(), 1, 1),
            0
        );
        assert_eq!(
            is_smooth([0, 0, 0].as_ptr(), [0, 0x00_00_01_00, 0].as_ptr(), [0, 0, 0].as_ptr(), 1, 1),
            0
        );
        assert_eq!(
            is_smooth([0, 0, 0].as_ptr(), [0, 0x00_00_00_01, 0].as_ptr(), [0, 0, 0].as_ptr(), 1, 1),
            0
        );

        assert_eq!(
            is_smooth([0, 0, 0].as_ptr(), [0, 0x01_01_01_01, 0].as_ptr(), [0, 0, 0].as_ptr(), 1, 2),
            1
        );

        assert_eq!(
            is_smooth(
                [0, 0x89_78_67_56, 0].as_ptr(),
                [0x87_76_65_54, 0x88_77_66_55, 0x87_76_65_54].as_ptr(),
                [0, 0x89_78_67_56, 0].as_ptr(),
                1,
                2
            ),
            1
        );
    }
}
