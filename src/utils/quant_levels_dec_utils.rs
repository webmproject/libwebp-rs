// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Implement gradient smoothing: we replace a current alpha value by its
//! surrounding average if it's close enough (that is: the change will be less
//! than the minimum distance between two quantized level).
//! We use sliding window for computing the 2d moving average.

use crate::utils::{webp_is_aligned, WebPSafeFree, WebPSafeMalloc};
use libc::{c_int, c_void};

/// Fix-point precision for averaging.
const FIX: i32 = 16;
/// Extra precision for look-up table.
const LFIX: i32 = 2;
/// Look-up table size.
const LUT_SIZE: i32 = (1 << (8 + LFIX)) - 1;

/// Extra precision for ordered dithering.
#[cfg(feature = "dithering")]
const DFIX: i32 = 4;
/// Dithering size (must be a power of two).
#[cfg(feature = "dithering")]
const DSIZE: usize = 4;
#[cfg(feature = "dithering")]
// cf. https://en.wikipedia.org/wiki/Ordered_dithering
static kOrderedDither: [[u8; DSIZE]; DSIZE] = [
    [0, 8, 2, 10], // coefficients are in DFIX fixed-point precision
    [12, 4, 14, 6],
    [3, 11, 1, 9],
    [15, 7, 13, 5],
];

/// Extra precision for ordered dithering.
#[cfg(not(feature = "dithering"))]
const DFIX: i32 = 0;

struct SmoothParams {
    width: i32,       // dimension
    height: i32,      // dimension
    stride: i32,      // stride in bytes
    row: i32,         // current input row being processed
    src: *mut u8,     // input pointer
    dst: *mut u8,     // output pointer
    radius: i32,      // filter radius (=delay)
    scale: i32,       // normalization factor, in FIX bits precision
    mem: *mut c_void, // all memory
    // various scratch buffers
    start: *mut u16,
    cur: *mut u16,
    end: *mut u16,
    top: *mut u16,
    average: *mut u16,
    // input levels distribution
    num_levels: i32,      // number of quantized levels
    min: i32,             // min level value
    max: i32,             // max level value
    min_level_dist: i32,  // smallest distance between two consecutive levels
    correction: *mut i16, // size = 1 + 2*LUT_SIZE  -> ~4k memory
}

//------------------------------------------------------------------------------

fn clip_8b(v: i32) -> u8 {
    const CLIP_8B_MASK: i32 = ((!0_u32) << (8 + DFIX)) as i32;
    if (v & CLIP_8B_MASK) == 0 {
        (v >> DFIX) as u8
    } else if v < 0 {
        0
    } else {
        255
    }
}

// vertical accumulation
fn v_filter(p: &mut SmoothParams) {
    let src = p.src;
    let w = p.width;
    let cur = p.cur;
    let top = p.top;
    let out = p.end;
    let mut sum: u16 = 0; // all arithmetic is modulo 16bit

    for x in 0..w {
        unsafe {
            sum = sum.wrapping_add((*src.add(x as usize)) as u16);
            let new_value = (*top.add(x as usize)).wrapping_add(sum);
            *out.add(x as usize) = new_value.wrapping_sub(*cur.add(x as usize)); // vertical sum of
                                                                                 // 'r' pixels.
            *cur.add(x as usize) = new_value;
        }
    }
    // move input pointers one row down
    p.top = p.cur;
    p.cur = unsafe { p.cur.add(w as usize) };
    if p.cur == p.end {
        p.cur = p.start; // roll-over
    }
    // We replicate edges, as it's somewhat easier as a boundary condition.
    // That's why we don't update the 'src' pointer on top/bottom area:
    if p.row >= 0 && p.row < p.height - 1 {
        p.src = unsafe { p.src.add(p.stride as usize) };
    }
}

// horizontal accumulation. We use mirror replication of missing pixels, as it's
// a little easier to implement (surprisingly).
fn h_filter(p: &mut SmoothParams) {
    let r#in = p.end;
    let out = p.average;
    let scale = p.scale as u32;
    let w = p.width;
    let r = p.radius;

    for x in 0..=r {
        // left mirroring
        unsafe {
            let delta = (*r#in.add((x + r - 1) as usize)).wrapping_add(*r#in.add((r - x) as usize));
            *out.add(x as usize) = ((delta as u32 * scale) >> FIX) as u16;
        }
    }
    for x in (r + 1)..(w - r) {
        // bulk middle run
        unsafe {
            let delta = (*r#in.add((x + r) as usize)).wrapping_sub(*r#in.add((x - r - 1) as usize));
            *out.add(x as usize) = ((delta as u32 * scale) >> FIX) as u16;
        }
    }
    for x in (r + 1).max(w - r)..w {
        // right mirroring
        unsafe {
            let delta = (2 * (*r#in.add((w - 1) as usize)) as i32
                - *r#in.add((2 * w - 2 - r - x) as usize) as i32
                - *r#in.add((x - r - 1) as usize) as i32) as u16;
            *out.add(x as usize) = ((delta as u32 * scale) >> FIX) as u16;
        }
    }
}

// emit one filtered output row
fn apply_filter(p: &mut SmoothParams) {
    let average = p.average;
    let w = p.width;
    let correction = p.correction;
    #[cfg(feature = "dithering")]
    let dither = kOrderedDither[p.row as usize % DSIZE];
    let dst = p.dst;
    for x in 0..w {
        unsafe {
            let v = *dst.add(x as usize);
            if v < p.max as u8 && v > p.min as u8 {
                let c = ((v as i32) << DFIX)
                    + *correction
                        .offset(((*average.add(x as usize) as i32) - ((v as i32) << LFIX)) as isize)
                        as i32;
                #[cfg(feature = "dithering")]
                {
                    *dst.add(x as usize) = clip_8b(c + dither[x % DSIZE]);
                }
                #[cfg(not(feature = "dithering"))]
                {
                    *dst.add(x as usize) = clip_8b(c);
                }
            }
        }
    }
    if p.row < p.height - 1 {
        p.dst = unsafe { p.dst.add(p.stride as usize) }; // advance output pointer
    }
}

//------------------------------------------------------------------------------
// Initialize correction table

fn init_correction_lut(lut: *mut i16, min_dist: i32) {
    // The correction curve is:
    //   f(x) = x for x <= threshold2
    //   f(x) = 0 for x >= threshold1
    // and a linear interpolation for range x=[threshold2, threshold1]
    // (along with f(-x) = -f(x) symmetry).
    // Note that: threshold2 = 3/4 * threshold1
    let threshold1 = min_dist << LFIX;
    let threshold2 = (3 * threshold1) >> 2;
    let max_threshold = threshold2 << DFIX;
    let delta = threshold1 - threshold2;
    for i in 1..=LUT_SIZE {
        let mut c: i32 = if i <= threshold2 {
            i << DFIX
        } else if i < threshold1 {
            max_threshold * (threshold1 - i) / delta
        } else {
            0
        };
        c >>= LFIX;
        unsafe {
            *lut.offset(i as isize) = c as i16;
            *lut.offset(-i as isize) = -c as i16;
        }
    }
    unsafe {
        *lut.offset(0) = 0;
    }
}

fn count_levels(p: &mut SmoothParams) {
    let mut used_levels: [u8; 256] = [0; 256];
    let mut data = p.src;
    p.min = 255;
    p.max = 0;
    for j in 0..p.height {
        for i in 0..p.width {
            let v = unsafe { *data.add(i as usize) as i32 };
            if v < p.min {
                p.min = v;
            }
            if v > p.max {
                p.max = v;
            }
            used_levels[v as usize] = 1;
        }
        if j < p.height - 1 {
            data = unsafe { data.add(p.stride as usize) };
        }
    }
    // Compute the minimum distance between two non-zero levels.
    p.min_level_dist = p.max - p.min;
    let mut last_level = -1;
    for i in 0..256 {
        if used_levels[i as usize] != 0 {
            p.num_levels += 1;
            if last_level >= 0 {
                let level_dist = i - last_level;
                if level_dist < p.min_level_dist {
                    p.min_level_dist = level_dist;
                }
            }
            last_level = i;
        }
    }
}

// Initialize all params.
#[must_use]
fn init_params(
    data: *mut u8,
    width: i32,
    height: i32,
    stride: i32,
    radius: i32,
    p: &mut SmoothParams,
) -> i32 {
    let r = 2 * radius + 1; // total size of the kernel

    let size_scratch_m = (r + 1) as usize * width as usize * std::mem::size_of::<u16>();
    let size_m = width as usize * std::mem::size_of::<u16>();
    let size_lut = (1 + 2 * LUT_SIZE) as usize * std::mem::size_of::<i16>();
    let total_size = size_scratch_m + size_m + size_lut;

    p.width = width;
    p.height = height;
    p.stride = stride;
    p.src = data;
    p.dst = data;
    p.radius = radius;
    p.scale = (1 << (FIX + LFIX)) / (r * r); // normalization constant
    p.row = -radius;

    // analyze the input distribution so we can best-fit the threshold
    count_levels(p);
    if p.num_levels <= 2 {
        return 1;
    }

    let mut mem = WebPSafeMalloc(1, total_size) as *mut u8;
    if mem.is_null() {
        return 0;
    }
    p.mem = mem as *mut ::core::ffi::c_void;

    debug_assert!(webp_is_aligned::<u16>(mem));
    p.start = mem as *mut u16;
    p.cur = p.start;
    p.end = unsafe { p.start.add((r * width) as usize) };
    p.top = unsafe { p.end.sub(width as usize) };
    unsafe {
        std::ptr::write_bytes(p.top, 0, width as usize);
    }
    mem = unsafe { mem.add(size_scratch_m) };

    debug_assert!(webp_is_aligned::<u16>(mem));
    p.average = mem as *mut u16;
    mem = unsafe { mem.add(size_m) };

    // correction table
    debug_assert!(webp_is_aligned::<i16>(mem));
    p.correction = unsafe { (mem as *mut i16).add(LUT_SIZE as usize) };
    init_correction_lut(p.correction, p.min_level_dist);

    1
}

fn cleanup_params(p: &mut SmoothParams) {
    WebPSafeFree(p.mem);
}

#[must_use]
pub fn webp_dequantize_levels(
    data: *mut u8,
    width: c_int,
    height: c_int,
    stride: c_int,
    strength: c_int,
) -> c_int {
    #![allow(non_snake_case)]
    if strength < 0 || strength > 100 {
        return 0;
    }
    if data.is_null() || width <= 0 || height <= 0 || stride < width {
        return 0; // bad params
    }

    let mut radius = 4 * strength / 100;

    // limit the filter size to not exceed the image dimensions
    if 2 * radius + 1 > width {
        radius = (width - 1) >> 1;
    }
    if 2 * radius + 1 > height {
        radius = (height - 1) >> 1;
    }

    if radius > 0 {
        let mut p = SmoothParams {
            width: 0,
            height: 0,
            stride: 0,
            row: 0,
            src: std::ptr::null_mut(),
            dst: std::ptr::null_mut(),
            radius: 0,
            scale: 0,
            mem: std::ptr::null_mut(),
            start: std::ptr::null_mut(),
            cur: std::ptr::null_mut(),
            end: std::ptr::null_mut(),
            top: std::ptr::null_mut(),
            average: std::ptr::null_mut(),
            num_levels: 0,
            min: 0,
            max: 0,
            min_level_dist: 0,
            correction: std::ptr::null_mut(),
        };
        if init_params(data, width, height, stride, radius, &mut p) == 0 {
            return 0;
        }
        if p.num_levels > 2 {
            while p.row < p.height {
                v_filter(&mut p); // accumulate average of input

                // Need to wait few rows in order to prime the filter,
                // before emitting some output.
                if p.row >= p.radius {
                    h_filter(&mut p);
                    apply_filter(&mut p);
                }
                p.row += 1;
            }
        }
        cleanup_params(&mut p);
    }
    1
}

// This test file is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::webp_dequantize_levels;
    use googletest::prelude::*;
    use std::ptr;

    #[gtest]
    fn test_webp_dequantize_levels_null_data() -> Result<()> {
        let result = webp_dequantize_levels(ptr::null_mut(), 10, 10, 10, 50);
        verify_that!(result, eq(0))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_invalid_width() -> Result<()> {
        let mut data: [u8; 100] = [0; 100];
        let original_data = data.clone();
        let result = webp_dequantize_levels(data.as_mut_ptr(), 0, 10, 10, 50);
        verify_that!(result, eq(0))?;
        verify_that!(data, eq(original_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_invalid_height() -> Result<()> {
        let mut data: [u8; 100] = [0; 100];
        let original_data = data.clone();
        let result = webp_dequantize_levels(data.as_mut_ptr(), 10, 0, 10, 50);
        verify_that!(result, eq(0))?;
        verify_that!(data, eq(original_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_invalid_strength() -> Result<()> {
        let mut data: [u8; 100] = [0; 100];
        let original_data = data.clone();

        let result = webp_dequantize_levels(data.as_mut_ptr(), 10, 10, 10, -1);
        verify_that!(result, eq(0))?;
        verify_that!(data, eq(original_data))?;

        let result = webp_dequantize_levels(data.as_mut_ptr(), 10, 10, 10, 101);
        verify_that!(result, eq(0))?;
        verify_that!(data, eq(original_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_basic() -> Result<()> {
        let mut data: [u8; 100] = [100; 100];
        let result = webp_dequantize_levels(data.as_mut_ptr(), 10, 10, 10, 50);
        verify_that!(result, eq(1))?;

        let expected_data: [u8; 100] = [100; 100];
        verify_that!(data, eq(expected_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_zero_strength() -> Result<()> {
        let mut data: [u8; 100] = [100; 100];
        let original_data = data.clone();
        let result = webp_dequantize_levels(data.as_mut_ptr(), 10, 10, 10, 0);
        verify_that!(result, eq(1))?;
        verify_that!(data, eq(original_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_max_strength() -> Result<()> {
        let mut data: [u8; 100] = [100; 100];
        let result = webp_dequantize_levels(data.as_mut_ptr(), 10, 10, 10, 100);
        verify_that!(result, eq(1))?;

        let expected_data: [u8; 100] = [100; 100];
        verify_that!(data, eq(expected_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_different_values() -> Result<()> {
        let mut data: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let result = webp_dequantize_levels(data.as_mut_ptr(), 4, 4, 4, 60);
        verify_that!(result, eq(1))?;

        let expected_data: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        verify_that!(data, eq(expected_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_stride_neq_width() -> Result<()> {
        let mut data: [u8; 20] = [50; 20];
        let result = webp_dequantize_levels(data.as_mut_ptr(), 4, 4, 5, 50);
        verify_that!(result, eq(1))?;

        let expected_data: [u8; 20] = [50; 20];
        verify_that!(data, eq(expected_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_large_data() -> Result<()> {
        let width = 1024;
        let height = 1024;
        let stride = width;
        let size = width * height;
        let mut data: Vec<u8> = vec![128; size];
        let result = webp_dequantize_levels(
            data.as_mut_ptr(),
            width as i32,
            height as i32,
            stride as i32,
            50,
        );
        verify_that!(result, eq(1))?;

        let expected_data: Vec<u8> = vec![128; size];
        verify_that!(data, eq(&expected_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_max_values() -> Result<()> {
        let mut data: [u8; 16] = [255; 16];
        let result = webp_dequantize_levels(data.as_mut_ptr(), 4, 4, 4, 100);
        verify_that!(result, eq(1))?;

        let expected_data: [u8; 16] = [255; 16];
        verify_that!(data, eq(expected_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_min_values() -> Result<()> {
        let mut data: [u8; 16] = [0; 16];
        let result = webp_dequantize_levels(data.as_mut_ptr(), 4, 4, 4, 100);
        verify_that!(result, eq(1))?;

        let expected_data: [u8; 16] = [0; 16];
        verify_that!(data, eq(expected_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_mixed_high_low() -> Result<()> {
        let mut data: [u8; 16] = [0, 255, 0, 255, 255, 0, 255, 0, 0, 255, 0, 255, 255, 0, 255, 0];
        let result = webp_dequantize_levels(data.as_mut_ptr(), 4, 4, 4, 50);
        verify_that!(result, eq(1))?;

        let expected_data: [u8; 16] =
            [0, 255, 0, 255, 255, 0, 255, 0, 0, 255, 0, 255, 255, 0, 255, 0];
        verify_that!(data, eq(expected_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_single_row() -> Result<()> {
        let mut data: [u8; 100] = [100; 100];
        let result = webp_dequantize_levels(data.as_mut_ptr(), 100, 1, 100, 50);
        verify_that!(result, eq(1))?;

        let expected_data: [u8; 100] = [100; 100];
        verify_that!(data, eq(expected_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_single_column() -> Result<()> {
        let mut data: [u8; 100] = [100; 100];
        let result = webp_dequantize_levels(data.as_mut_ptr(), 1, 100, 1, 50);
        verify_that!(result, eq(1))?;

        let expected_data: [u8; 100] = [100; 100];
        verify_that!(data, eq(expected_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_content_check() -> Result<()> {
        let mut data: [u8; 16] =
            [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160];
        let result = webp_dequantize_levels(data.as_mut_ptr(), 4, 4, 4, 50);
        verify_that!(result, eq(1))?;

        let expected_data: [u8; 16] =
            [10, 26, 30, 40, 53, 54, 70, 77, 93, 94, 110, 117, 130, 140, 150, 160];
        verify_that!(data, eq(expected_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_content_check_zero_strength() -> Result<()> {
        let mut data: [u8; 16] =
            [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160];
        let original_data = data.clone();
        let result = webp_dequantize_levels(data.as_mut_ptr(), 4, 4, 4, 0);
        verify_that!(result, eq(1))?;
        verify_that!(data, eq(original_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_content_check_max_strength() -> Result<()> {
        let mut data: [u8; 16] =
            [5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125, 135, 145, 155];
        let result = webp_dequantize_levels(data.as_mut_ptr(), 4, 4, 4, 100);
        verify_that!(result, eq(1))?;

        let expected_data: [u8; 16] =
            [5, 21, 25, 35, 48, 49, 65, 72, 88, 89, 105, 112, 125, 135, 145, 155];
        verify_that!(data, eq(expected_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_content_with_random_data() -> Result<()> {
        let mut data: [u8; 64] = [
            183, 203, 69, 116, 74, 219, 131, 169, 217, 107, 130, 99, 28, 117, 56, 93, 48, 31, 142,
            178, 222, 86, 174, 110, 62, 155, 129, 7, 71, 153, 230, 34, 140, 246, 201, 83, 161, 160,
            242, 112, 143, 209, 235, 26, 49, 165, 239, 196, 12, 53, 96, 255, 171, 191, 65, 18, 2,
            44, 227, 244, 80, 199, 11, 59,
        ];
        let result = webp_dequantize_levels(data.as_mut_ptr(), 16, 4, 16, 100);
        verify_that!(result, eq(1))?;

        let expected_data: [u8; 64] = [
            183, 203, 69, 116, 74, 219, 131, 169, 217, 107, 130, 99, 28, 117, 56, 93, 48, 31, 142,
            178, 222, 86, 174, 110, 62, 155, 129, 7, 71, 153, 230, 34, 140, 246, 201, 83, 161, 160,
            242, 112, 143, 209, 235, 26, 49, 165, 239, 196, 12, 53, 96, 255, 171, 191, 65, 18, 2,
            44, 227, 244, 80, 199, 11, 59,
        ];
        verify_that!(data, eq(expected_data))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_dequantize_levels_quantized_data() -> Result<()> {
        let mut data: [u8; 64] = [
            50, 50, 50, 50, 60, 60, 60, 60, 70, 70, 70, 70, 80, 80, 80, 80, 50, 50, 50, 50, 60, 60,
            60, 60, 70, 70, 70, 70, 80, 80, 80, 80, 50, 50, 50, 50, 60, 60, 60, 60, 70, 70, 70, 70,
            80, 80, 80, 80, 50, 50, 50, 50, 60, 60, 60, 60, 70, 70, 70, 70, 80, 80, 80, 80,
        ];
        let result = webp_dequantize_levels(data.as_mut_ptr(), 16, 4, 16, 50);
        verify_that!(result, eq(1))?;

        let expected_data: [u8; 64] = [
            50, 50, 50, 50, 57, 60, 60, 63, 67, 70, 70, 73, 80, 80, 80, 80, 50, 50, 50, 50, 57, 60,
            60, 63, 67, 70, 70, 73, 80, 80, 80, 80, 50, 50, 50, 50, 57, 60, 60, 63, 67, 70, 70, 73,
            80, 80, 80, 80, 50, 50, 50, 50, 60, 60, 60, 60, 70, 70, 70, 70, 80, 80, 80, 80,
        ];
        verify_that!(data, eq(expected_data))?;
        Ok(())
    }
}
