// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Alpha plane quantization utility
//!
//! Quantize levels for specified number of quantization-levels ([2, 256]).
//! Min and max values are preserved (usual 0 and 255 for alpha plane).

use libc::{c_double, c_int};
use std::slice;

const NUM_SYMBOLS: usize = 256;

/// Maximum number of convergence steps.
const MAX_ITER: usize = 6;

/// MSE stopping criterion.
const ERROR_THRESHOLD: c_double = 1e-4;

// -----------------------------------------------------------------------------
// Quantize levels.

/// Replace the input 'data' of size 'width'x'height' with 'num-levels' quantized values.
///
/// If not NULL, 'sse' will contain the sum of squared error. Valid range for 'num_levels' is
/// [2, 256]. Returns false in case of error (data is NULL, or parameters are invalid).
///
/// # Safety
///
/// - If `data` is non-null and `width > 0` and `height > 0`, `data` must be valid for reads and
///   writes of at least `width * height` initialized bytes within a single allocated object, and
///   must not be accessed concurrently during the call.
/// - If `sse` is non-null, it must be properly aligned and valid for writes of a `u64` without
///   concurrent access.
#[must_use]
pub unsafe fn quantize_levels(
    data: *mut u8,
    width: c_int,
    height: c_int,
    num_levels: c_int,
    sse: *mut u64,
) -> c_int {
    if data.is_null() {
        return 0;
    }

    if width <= 0 || height <= 0 {
        return 0;
    }

    if num_levels < 2 || num_levels > 256 {
        return 0;
    }

    let Some(data_size) =
        (height as usize).checked_mul(width as usize).filter(|&sz| sz <= isize::MAX as usize)
    else {
        return 0;
    };
    let num_levels: usize = num_levels.try_into().expect("num_levels does not fit in usize");
    // SAFETY: `data` is non-null (checked above), `data_size <= isize::MAX as usize` (checked
    // above), and the caller guarantees `data` is valid for reads and writes of `data_size`
    // initialized bytes within a single allocated object with exclusive access during the call.
    let data = unsafe { slice::from_raw_parts_mut(data, data_size) };

    let mut freq = [0 as c_int; NUM_SYMBOLS];
    let mut min_s: usize = 255;
    let mut max_s: usize = 0;
    let mut num_levels_in: usize = 0;
    for &d in data.iter() {
        let data_n: usize = d.into();
        num_levels_in += if freq[data_n] == 0 { 1 } else { 0 };
        if min_s > data_n {
            min_s = data_n;
        }
        if max_s < data_n {
            max_s = data_n;
        }
        freq[data_n] += 1;
    }

    let mut err: c_double = 0.0;
    // If num_levels_in <= num_levels, nothing to do!
    if num_levels_in > num_levels {
        let mut q_level = [0 as c_int; NUM_SYMBOLS];
        let mut inv_q_level = [0.0 as c_double; NUM_SYMBOLS];
        let mut last_err: c_double = 1.0e38;
        let err_threshold = ERROR_THRESHOLD * data_size as c_double;

        // Start with uniformly spread centroids.
        for i in 0..num_levels {
            inv_q_level[i] = (min_s as c_double)
                + ((max_s - min_s) * i) as c_double / (num_levels - 1) as c_double;
        }

        // Fixed values. Won't be changed.
        q_level[min_s] = 0;
        q_level[max_s] = (num_levels - 1).try_into().expect("num_levels - 1 does not fit in c_int");
        debug_assert!(inv_q_level[0] == min_s as c_double);
        debug_assert!(inv_q_level[num_levels - 1] == max_s as c_double);

        // k-Means iterations.
        for _iter in 0..MAX_ITER {
            let mut q_sum: [c_double; NUM_SYMBOLS] = [0.0; NUM_SYMBOLS];
            let mut q_count: [c_double; NUM_SYMBOLS] = [0.0; NUM_SYMBOLS];
            let mut slot: usize = 0;

            // Assign classes to representatives.
            for s in min_s..=max_s {
                // Keep track of the nearest neighbour 'slot'
                while slot < num_levels - 1
                    && (2.0 * s as c_double) > inv_q_level[slot] + inv_q_level[slot + 1]
                {
                    slot += 1;
                }
                if freq[s] > 0 {
                    q_sum[slot] += s as c_double * freq[s] as c_double;
                    q_count[slot] += freq[s] as c_double;
                }
                q_level[s] = slot.try_into().expect("slot does not fit in c_int");
            }

            // Assign new representatives to classes.
            if num_levels > 2 {
                for slot in 1..num_levels - 1 {
                    let count = q_count[slot];
                    if count > 0. {
                        inv_q_level[slot] = q_sum[slot] / count;
                    }
                }
            }

            // Compute convergence error.
            err = 0.;
            for s in min_s..=max_s {
                let q_level_s: usize =
                    q_level[s].try_into().expect("q_level[s] does not fit in usize");
                let error = s as c_double - inv_q_level[q_level_s];
                err += freq[s] as c_double * error * error;
            }

            // Check for convergence: we stop as soon as the error is no
            // longer improving.
            if last_err - err < err_threshold {
                break;
            }
            last_err = err;
        }

        // Remap the alpha plane to quantized values.
        {
            // double->int rounding operation can be costly, so we do it
            // once for all before remapping. We also perform the data[] -> slot
            // mapping, while at it (avoid one indirection in the final loop).
            let mut map = [0u8; NUM_SYMBOLS];
            for s in min_s..=max_s {
                let slot: usize = q_level[s].try_into().expect("q_level[s] does not fit in usize");
                map[s] = (inv_q_level[slot] + 0.5) as u8;
            }

            // Final pass.
            for d in data.iter_mut() {
                let data_n: usize = (*d).into();
                *d = map[data_n];
            }
        }
    }

    // Store sum of squared error if needed.
    if !sse.is_null() {
        // SAFETY: `sse` is checked to be non-null above, and the caller guarantees it is properly
        // aligned and valid for writes of a `u64` without concurrent access.
        unsafe {
            *sse = err as u64;
        }
    }

    return 1;
}

#[cfg(test)]
mod tests {
    use super::quantize_levels;
    use googletest::prelude::*;
    use std::ptr;

    #[gtest]
    fn test_quantize_levels_null_data() -> Result<()> {
        let result = unsafe { quantize_levels(ptr::null_mut(), 4, 4, 2, ptr::null_mut()) };
        verify_that!(result, eq(0))?;
        Ok(())
    }

    #[gtest]
    fn test_quantize_levels_invalid_dimensions() -> Result<()> {
        let mut data: [u8; 16] = [100; 16];
        let original = data;

        // Zero or negative width
        verify_that!(
            unsafe { quantize_levels(data.as_mut_ptr(), 0, 4, 2, ptr::null_mut()) },
            eq(0)
        )?;
        verify_that!(
            unsafe { quantize_levels(data.as_mut_ptr(), -1, 4, 2, ptr::null_mut()) },
            eq(0)
        )?;
        // Zero or negative height
        verify_that!(
            unsafe { quantize_levels(data.as_mut_ptr(), 4, 0, 2, ptr::null_mut()) },
            eq(0)
        )?;
        verify_that!(
            unsafe { quantize_levels(data.as_mut_ptr(), 4, -1, 2, ptr::null_mut()) },
            eq(0)
        )?;
        // Both negative (product would be positive if multiplied before checking!)
        verify_that!(
            unsafe { quantize_levels(data.as_mut_ptr(), -4, -4, 2, ptr::null_mut()) },
            eq(0)
        )?;
        verify_that!(data, eq(original))?;
        Ok(())
    }

    #[gtest]
    fn test_quantize_levels_invalid_num_levels() -> Result<()> {
        let mut data: [u8; 16] = [100; 16];
        let original = data;

        verify_that!(
            unsafe { quantize_levels(data.as_mut_ptr(), 4, 4, -1, ptr::null_mut()) },
            eq(0)
        )?;
        verify_that!(
            unsafe { quantize_levels(data.as_mut_ptr(), 4, 4, 0, ptr::null_mut()) },
            eq(0)
        )?;
        verify_that!(
            unsafe { quantize_levels(data.as_mut_ptr(), 4, 4, 1, ptr::null_mut()) },
            eq(0)
        )?;
        verify_that!(
            unsafe { quantize_levels(data.as_mut_ptr(), 4, 4, 257, ptr::null_mut()) },
            eq(0)
        )?;
        verify_that!(data, eq(original))?;
        Ok(())
    }

    #[gtest]
    fn test_quantize_levels_basic() -> Result<()> {
        // 4 distinct input levels: 0, 80, 170, 255 -> quantize down to 2 levels.
        // Min (0) and max (255) are preserved.
        let mut data: [u8; 4] = [0, 80, 170, 255];
        let mut sse: u64 = 0;
        let result = unsafe { quantize_levels(data.as_mut_ptr(), 2, 2, 2, &mut sse) };
        verify_that!(result, eq(1))?;
        verify_that!(data, eq([0, 0, 255, 255]))?;
        verify_that!(sse, gt(0))?;
        Ok(())
    }
}
