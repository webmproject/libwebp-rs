// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE2 variant of alpha filters

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use std::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_add_epi8, _mm_and_si128, _mm_loadl_epi64, _mm_loadu_si128,
    _mm_or_si128, _mm_packus_epi16, _mm_set_epi32, _mm_setzero_si128, _mm_slli_si128,
    _mm_srli_epi64, _mm_srli_si128, _mm_storel_epi64, _mm_storeu_si128, _mm_sub_epi16,
    _mm_sub_epi8, _mm_unpacklo_epi8,
};

#[cfg(all(target_arch = "x86", target_feature = "sse2"))]
use std::arch::x86::{
    __m128i, _mm_add_epi16, _mm_add_epi8, _mm_and_si128, _mm_loadl_epi64, _mm_loadu_si128,
    _mm_or_si128, _mm_packus_epi16, _mm_set_epi32, _mm_setzero_si128, _mm_slli_si128,
    _mm_srli_epi64, _mm_srli_si128, _mm_storel_epi64, _mm_storeu_si128, _mm_sub_epi16,
    _mm_sub_epi8, _mm_unpacklo_epi8,
};

use crate::dsp::{WebPFilterType, WebPFilters, WebPUnfilters};

// Use Rust inline(always) function instead of macro_rules! to ensure type safety.
#[inline(always)]
unsafe fn dcheck(input: *const u8, output: *mut u8, width: i32, height: i32, stride: i32) {
    debug_assert!(!input.is_null());
    debug_assert!(!output.is_null());
    debug_assert!(input != output);
    debug_assert!(width > 0);
    debug_assert!(height > 0);
    debug_assert!(stride >= width);
}

#[cfg(target_feature = "sse2")]
unsafe fn predict_line_top_sse2(
    src: *const u8,  /* WEBP_RESTRICT */
    pred: *const u8, /* WEBP_RESTRICT */
    dst: *mut u8,    /* WEBP_RESTRICT */
    length: i32,
) {
    unsafe {
        let max_pos: i32 = length & !31;
        debug_assert!(length >= 0);
        let src_u8 = src as *const u8;
        let mut i: usize = 0;
        // Comment: use while loop instead of for loop.
        while i < max_pos as usize {
            let a0 = _mm_loadu_si128(src_u8.add(i + 0) as *const __m128i);
            let a1 = _mm_loadu_si128(src_u8.add(i + 16) as *const __m128i);
            let b0 = _mm_loadu_si128(pred.add(i + 0) as *const __m128i);
            let b1 = _mm_loadu_si128(pred.add(i + 16) as *const __m128i);
            let c0 = _mm_sub_epi8(a0, b0);
            let c1 = _mm_sub_epi8(a1, b1);
            _mm_storeu_si128(dst.add(i + 0) as *mut __m128i, c0);
            _mm_storeu_si128(dst.add(i + 16) as *mut __m128i, c1);
            i += 32;
        }
        while i < length as usize {
            let s = src.add(i).read();
            let p = pred.add(i).read();
            dst.add(i).write(s.wrapping_sub(p));
            i += 1;
        }
    }
}

/// Special case for left-based prediction (when preds==dst-1 or preds==src-1).
#[cfg(target_feature = "sse2")]
unsafe fn predict_line_left_sse2(
    src: *const u8, /* WEBP_RESTRICT */
    dst: *mut u8,   /* WEBP_RESTRICT */
    length: i32,
) {
    unsafe {
        let max_pos: i32 = length & !31;
        debug_assert!(length >= 0);
        let mut i: usize = 0;
        while i < max_pos as usize {
            let a0 = _mm_loadu_si128(src.add(i + 0) as *const __m128i);
            let b0 = _mm_loadu_si128(src.offset(i as isize - 1) as *const __m128i);
            let a1 = _mm_loadu_si128(src.add(i + 16) as *const __m128i);
            let b1 = _mm_loadu_si128(src.offset(i as isize + 15) as *const __m128i);
            let c0 = _mm_sub_epi8(a0, b0);
            let c1 = _mm_sub_epi8(a1, b1);
            _mm_storeu_si128(dst.add(i + 0) as *mut __m128i, c0);
            _mm_storeu_si128(dst.add(i + 16) as *mut __m128i, c1);
            i += 32;
        }

        while i < length as usize {
            let src_i = src.add(i).read();
            let src_i_minus_1 = src.offset(i as isize - 1).read();
            dst.add(i).write(src_i.wrapping_sub(src_i_minus_1));
            i += 1;
        }
    }
}

//------------------------------------------------------------------------------
// Horizontal filter.
#[cfg(target_feature = "sse2")]
unsafe fn do_horizontal_filter_sse2(
    input: *const u8, /* WEBP_RESTRICT */
    width: i32,
    height: i32,
    stride: i32,
    output: *mut u8, /* WEBP_RESTRICT */
) {
    unsafe {
        // Comment: shadow the variables to make them mutable.
        let mut input = input;
        let mut output = output;

        dcheck(input, output, width, height, stride);

        // Leftmost pixel is the same as input for topmost scanline.
        output.write(input.read());
        predict_line_left_sse2(input.add(1), output.add(1), width - 1);

        // Comment: use offset since stride may be negative.
        input = input.offset(stride as isize);
        output = output.offset(stride as isize);

        // Filter line by line.
        for _ in 1..height {
            // Leftmost pixel is predicted from above.
            output.write(input.read().wrapping_sub(input.offset(-(stride as isize)).read()));
            predict_line_left_sse2(input.add(1), output.add(1), width - 1);

            input = input.offset(stride as isize);
            output = output.offset(stride as isize);
        }
    }
}

//------------------------------------------------------------------------------
// Vertical filter.
#[cfg(target_feature = "sse2")]
unsafe fn do_vertical_filter_sse2(
    input: *const u8, /* WEBP_RESTRICT */
    width: i32,
    height: i32,
    stride: i32,
    output: *mut u8, /* WEBP_RESTRICT */
) {
    unsafe {
        let mut input = input;
        let mut output = output;

        dcheck(input, output, width, height, stride);

        // Very first top-left pixel is copied.
        output.write(input.read());

        // Rest of top scan-line is left-predicted.
        predict_line_left_sse2(input.add(1), output.add(1), width - 1);

        input = input.offset(stride as isize);
        output = output.offset(stride as isize);

        // Filter line by line.
        for _ in 1..height {
            predict_line_top_sse2(input, input.offset(-(stride as isize)), output, width);
            input = input.offset(stride as isize);
            output = output.offset(stride as isize);
        }
    }
}

//------------------------------------------------------------------------------
// Gradient filter.
#[inline(always)]
#[cfg(target_feature = "sse2")]
fn gradient_predictor_sse2(a: u8, b: u8, c: u8) -> i32 {
    (a as i32 + b as i32 - c as i32).clamp(0, 255) // Clip to 8bit
}

#[cfg(target_feature = "sse2")]
unsafe fn gradient_predict_direct_sse2(
    row: *const u8,
    top: *const u8,
    output: *mut u8,
    length: i32,
) {
    unsafe {
        let max_pos: i32 = length & !7;
        let zero = _mm_setzero_si128();

        let mut i = 0;
        while i < max_pos as usize {
            let a0: __m128i = _mm_loadl_epi64(row.offset(i as isize - 1) as *const __m128i);
            let b0: __m128i = _mm_loadl_epi64(top.add(i) as *const __m128i);
            let c0: __m128i = _mm_loadl_epi64(top.offset(i as isize - 1) as *const __m128i);
            let d: __m128i = _mm_loadl_epi64(row.add(i) as *const __m128i);
            let a1: __m128i = _mm_unpacklo_epi8(a0, zero);
            let b1: __m128i = _mm_unpacklo_epi8(b0, zero);
            let c1: __m128i = _mm_unpacklo_epi8(c0, zero);
            let e: __m128i = _mm_add_epi16(a1, b1);
            let f: __m128i = _mm_sub_epi16(e, c1);
            let g: __m128i = _mm_packus_epi16(f, zero);
            let h: __m128i = _mm_sub_epi8(d, g);
            _mm_storel_epi64(output.add(i) as *mut __m128i, h);
            i += 8;
        }

        while i < length as usize {
            let delta: i32 = gradient_predictor_sse2(
                row.offset(i as isize - 1).read(),
                top.add(i).read(),
                top.offset(i as isize - 1).read(),
            );
            output.add(i).write((row.add(i).read() as i32 - delta) as u8);
            i += 1;
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn do_gradient_filter_sse2(
    input: *const u8, /* WEBP_RESTRICT */
    width: i32,
    height: i32,
    stride: i32,
    output: *mut u8, /* WEBP_RESTRICT */
) {
    unsafe {
        let mut input = input;
        let mut output = output;

        dcheck(input, output, width, height, stride);

        output.write(input.read());
        predict_line_left_sse2(input.add(1), output.add(1), width - 1);
        input = input.offset(stride as isize);
        output = output.offset(stride as isize);

        // Filter line by line.
        for _ in 1..height {
            output.write(input.read().wrapping_sub(input.offset(-(stride as isize)).read()));
            gradient_predict_direct_sse2(
                input.add(1),
                input.offset(1 - stride as isize),
                output.add(1),
                width - 1,
            );
            input = input.offset(stride as isize);
            output = output.offset(stride as isize);
        }
    }
}

//------------------------------------------------------------------------------

#[cfg(target_feature = "sse2")]
unsafe fn horizontal_filter_sse2(
    data: *const u8, /* WEBP_RESTRICT */
    width: i32,
    height: i32,
    stride: i32,
    filtered_data: *mut u8, /* WEBP_RESTRICT */
) {
    unsafe {
        do_horizontal_filter_sse2(data, width, height, stride, filtered_data);
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn vertical_filter_sse2(
    data: *const u8, /* WEBP_RESTRICT */
    width: i32,
    height: i32,
    stride: i32,
    filtered_data: *mut u8, /* WEBP_RESTRICT */
) {
    unsafe {
        do_vertical_filter_sse2(data, width, height, stride, filtered_data);
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn gradient_filter_sse2(
    data: *const u8, /* WEBP_RESTRICT */
    width: i32,
    height: i32,
    stride: i32,
    filtered_data: *mut u8, /* WEBP_RESTRICT */
) {
    unsafe {
        do_gradient_filter_sse2(data, width, height, stride, filtered_data);
    }
}

//------------------------------------------------------------------------------
// Inverse transforms

#[cfg(target_feature = "sse2")]
unsafe fn horizontal_unfilter_sse2(prev: *const u8, input: *const u8, output: *mut u8, width: i32) {
    unsafe {
        output.write(
            (input.read() as i32 + (if prev.is_null() { 0 } else { prev.read() as i32 })) as u8,
        );
        if width <= 1 {
            return;
        }
        let mut last = _mm_set_epi32(0, 0, 0, output.read() as i32);
        let mut i: i32 = 1;
        while i + 8 <= width {
            let a0: __m128i = _mm_loadl_epi64(input.add(i as usize) as *const __m128i);
            let a1: __m128i = _mm_add_epi8(a0, last);
            let a2: __m128i = _mm_slli_si128(a1, 1);
            let a3: __m128i = _mm_add_epi8(a1, a2);
            let a4: __m128i = _mm_slli_si128(a3, 2);
            let a5: __m128i = _mm_add_epi8(a3, a4);
            let a6: __m128i = _mm_slli_si128(a5, 4);
            let a7: __m128i = _mm_add_epi8(a5, a6);
            _mm_storel_epi64(output.add(i as usize) as *mut __m128i, a7);
            last = _mm_srli_epi64(a7, 56);
            i += 8;
        }
        while i < width {
            output.add(i as usize).write(
                (input.add(i as usize).read() as i32 + output.add(i as usize - 1).read() as i32)
                    as u8,
            );
            i += 1;
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn vertical_unfilter_sse2(prev: *const u8, input: *const u8, output: *mut u8, width: i32) {
    unsafe {
        if prev.is_null() {
            horizontal_unfilter_sse2(std::ptr::null(), input, output, width);
        } else {
            let mut i: i32 = 0;
            let max_pos: i32 = width & !31;
            debug_assert!(width >= 0);
            while i < max_pos {
                let a0 = _mm_loadu_si128(input.add(i as usize + 0) as *const __m128i);
                let a1 = _mm_loadu_si128(input.add(i as usize + 16) as *const __m128i);
                let b0 = _mm_loadu_si128(prev.add(i as usize + 0) as *const __m128i);
                let b1 = _mm_loadu_si128(prev.add(i as usize + 16) as *const __m128i);
                let c0 = _mm_add_epi8(a0, b0);
                let c1 = _mm_add_epi8(a1, b1);
                _mm_storeu_si128(output.add(i as usize + 0) as *mut __m128i, c0);
                _mm_storeu_si128(output.add(i as usize + 16) as *mut __m128i, c1);
                i += 32;
            }
            while i < width {
                output.add(i as usize).write(
                    (input.add(i as usize).read() as u32 + prev.add(i as usize).read() as u32)
                        as u8,
                );
                i += 1;
            }
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn gradient_predict_inverse_sse2(
    input: *const u8,
    top: *const u8,
    row: *mut u8,
    length: i32,
) {
    unsafe {
        if length > 0 {
            let mut i: i32 = 0;
            let max_pos: i32 = length & !7;
            let zero = _mm_setzero_si128();
            let mut a = _mm_set_epi32(0, 0, 0, row.offset(-1isize).read() as i32); // Left sample
            while i < max_pos {
                let tmp0 = _mm_loadl_epi64(top.add(i as usize) as *const __m128i);
                let tmp1 = _mm_loadl_epi64(top.offset(i as isize - 1) as *const __m128i);
                let b = _mm_unpacklo_epi8(tmp0, zero);
                let c = _mm_unpacklo_epi8(tmp1, zero);
                let d = _mm_loadl_epi64(input.add(i as usize) as *const __m128i); // Base input
                let e = _mm_sub_epi16(b, c); // Unclipped gradient basis B - C
                let mut output_vec = zero; // Accumulator for output
                let mut mask_hi = _mm_set_epi32(0, 0, 0, 0xff);
                let mut k = 8;
                loop {
                    let tmp3 = _mm_add_epi16(a, e); // delta = A + (B - C)
                    let tmp4 = _mm_packus_epi16(tmp3, zero); // Saturate delta
                    let tmp5 = _mm_add_epi8(tmp4, d); // add to inp[]
                    a = _mm_and_si128(tmp5, mask_hi); // 1-complement clip
                    output_vec = _mm_or_si128(output_vec, a); // Accumulate output
                    k -= 1;
                    if k == 0 {
                        break;
                    }
                    a = _mm_slli_si128(a, 1); // Rotate left sample
                    mask_hi = _mm_slli_si128(mask_hi, 1); // Rotate mask
                    a = _mm_unpacklo_epi8(a, zero); // Convert 8b -> 16b
                }
                a = _mm_srli_si128(a, 7); // Prepare left sample for next iteration
                _mm_storel_epi64(row.add(i as usize) as *mut __m128i, output_vec);
                i += 8;
            }
            while i < length {
                let delta = gradient_predictor_sse2(
                    row.offset(i as isize - 1).read(),
                    top.add(i as usize).read(),
                    top.offset(i as isize - 1).read(),
                );
                row.add(i as usize).write((input.add(i as usize).read() as i32 + delta) as u8);
                i += 1;
            }
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn gradient_unfilter_sse2(prev: *const u8, input: *const u8, output: *mut u8, width: i32) {
    unsafe {
        if prev.is_null() {
            horizontal_unfilter_sse2(std::ptr::null(), input, output, width);
        } else {
            output.write((input.read() as u32 + prev.read() as u32) as u8); // Predict from above
            gradient_predict_inverse_sse2(input.add(1), prev.add(1), output.add(1), width - 1);
        }
    }
}

//------------------------------------------------------------------------------
// Entry point

/// Initializes the global `WebPUnfilters` and `WebPFilters` dispatch tables with SSE2
/// implementations when compiled with SSE2 support.
///
/// # Safety
///
/// For the duration of this call, no other thread may concurrently read or write
/// `WebPUnfilters` or `WebPFilters`, and no references to them may be live. Callers should
/// invoke this through `crate::dsp::VP8FiltersInit`, which serializes initialization via its
/// `LAST_CPU_INFO_USED` mutex.
pub unsafe fn VP8FiltersInitSSE2() {
    // SAFETY: The `# Safety` precondition guarantees no other thread concurrently reads or
    // writes `WebPUnfilters` or `WebPFilters` and no references to them are live, so mutating
    // these `static mut` arrays is free of data races and aliasing violations. The indices
    // `WebPFilterType::{Horizontal, Vertical, Gradient} as usize` (`1`, `2`, `3`) are in bounds
    // of `[_; WebPFilterType::Last as usize]` (length `4`).
    unsafe {
        #[cfg(target_feature = "sse2")]
        {
            WebPUnfilters[WebPFilterType::Horizontal as usize] = Some(horizontal_unfilter_sse2);
            WebPUnfilters[WebPFilterType::Vertical as usize] = Some(vertical_unfilter_sse2);
            WebPUnfilters[WebPFilterType::Gradient as usize] = Some(gradient_unfilter_sse2);

            WebPFilters[WebPFilterType::Horizontal as usize] = Some(horizontal_filter_sse2);
            WebPFilters[WebPFilterType::Vertical as usize] = Some(vertical_filter_sse2);
            WebPFilters[WebPFilterType::Gradient as usize] = Some(gradient_filter_sse2);
        }
    }
}

#[cfg(all(test, target_feature = "sse2"))]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::sync::Once;

    #[gtest]
    fn test_vp8_filters_init_sse2() -> Result<()> {
        // Some tests temporarily replace `VP8GetCPUInfo` while holding `CPU_TEST_LOCK`, which would
        // make `VP8FiltersInit` select the non-SIMD functions.
        let _lock = crate::CPU_TEST_LOCK.lock().expect("CPU_TEST_LOCK poisoned");
        static FILTERS_INIT: Once = Once::new();
        FILTERS_INIT.call_once(|| {
            // SAFETY:
            // Operation: `crate::dsp::VP8FiltersInit()`.
            // Required contract (`VP8FiltersInit` `# Safety`):
            // - Whenever `VP8FiltersInit` may write `WebPFilters`/`WebPUnfilters`, no other thread
            //   concurrently accesses or holds Rust references to them; equivalently, if
            //   `VP8GetCPUInfo` is never mutated, `VP8FiltersInitSSE2`/`VP8FiltersInitNEON` are
            //   never called directly, and every reader completes `VP8FiltersInit()` before its
            //   first read, concurrent `VP8FiltersInit()` calls and subsequent shared reads are
            //   sound.
            // - `VP8GetCPUInfo` is `None` or a valid non-reentrant `extern "C"` callback reporting
            //   only supported host CPU features.
            // Evidence:
            // - `Once::call_once` ensures this test invokes `VP8FiltersInit` at most once.
            // - `CPU_TEST_LOCK` keeps `VP8GetCPUInfo` unchanged (`default_cpu_info`), and no test calls
            //   `VP8FiltersInitSSE2` / `VP8FiltersInitNEON` directly.
            // - The other `webp_rs_test` modules that read `WebPUnfilters`/`WebPFilters`
            //   (`dec::alpha_dec`, `dec::vp8l_dec`, and `enc::alpha_enc`) only do so after
            //   completing `VP8FiltersInit()` (`alph_init` / `encode_alpha`), satisfying
            //   the documented `VP8FiltersInit` `# Safety` initialization-before-read contract.
            unsafe {
                crate::dsp::VP8FiltersInit();
            }
        });
        // SAFETY:
        // Operation: `(&raw const WebPUnfilters).read()`.
        // Required contract: `(&raw const WebPUnfilters)` must be non-null, aligned for
        // `[WebPUnfilterFunc; 4]`, point to an initialized value valid for reads, and undergo no
        // concurrent writes.
        // Evidence:
        // - `WebPUnfilters` is a `'static` `[WebPUnfilterFunc; 4]` (`Copy`) global populated by
        //   `FILTERS_INIT.call_once(|| VP8FiltersInit())` above.
        // - `CPU_TEST_LOCK` keeps `VP8GetCPUInfo` unchanged, no test calls `VP8FiltersInitSSE2` /
        //   `VP8FiltersInitNEON` directly, and every `webp_rs_test` reader (`dec::alpha_dec` /
        //   `dec::vp8l_dec`) completes `VP8FiltersInit()` before reading, so per
        //   `VP8FiltersInit`'s `# Safety` contract no concurrent writes occur after initialization,
        //   and `&raw const` avoids creating `&` or `&mut` references to `static mut`.
        let webp_unfilters = unsafe { (&raw const WebPUnfilters).read() };
        // SAFETY:
        // Operation: `(&raw const WebPFilters).read()`.
        // Required contract: `(&raw const WebPFilters)` must be non-null, aligned for
        // `[WebPFilterFunc; 4]`, point to an initialized value valid for reads, and undergo no
        // concurrent writes.
        // Evidence:
        // - `WebPFilters` is a `'static` `[WebPFilterFunc; 4]` (`Copy`) global populated by
        //   `FILTERS_INIT.call_once(|| VP8FiltersInit())` above.
        // - `CPU_TEST_LOCK` keeps `VP8GetCPUInfo` unchanged, no test calls `VP8FiltersInitSSE2` /
        //   `VP8FiltersInitNEON` directly, and every `webp_rs_test` reader (`enc::alpha_enc`)
        //   completes `VP8FiltersInit()` before reading, so per `VP8FiltersInit`'s `# Safety`
        //   contract no concurrent writes occur after initialization, and `&raw const` avoids
        //   creating `&` or `&mut` references to `static mut`.
        let webp_filters = unsafe { (&raw const WebPFilters).read() };
        verify_eq!(
            webp_unfilters[WebPFilterType::Horizontal as usize].map(|f| f as *const ()),
            Some(horizontal_unfilter_sse2 as *const ())
        )?;
        verify_eq!(
            webp_unfilters[WebPFilterType::Vertical as usize].map(|f| f as *const ()),
            Some(vertical_unfilter_sse2 as *const ())
        )?;
        verify_eq!(
            webp_unfilters[WebPFilterType::Gradient as usize].map(|f| f as *const ()),
            Some(gradient_unfilter_sse2 as *const ())
        )?;
        verify_eq!(
            webp_filters[WebPFilterType::Horizontal as usize].map(|f| f as *const ()),
            Some(horizontal_filter_sse2 as *const ())
        )?;
        verify_eq!(
            webp_filters[WebPFilterType::Vertical as usize].map(|f| f as *const ()),
            Some(vertical_filter_sse2 as *const ())
        )?;
        verify_eq!(
            webp_filters[WebPFilterType::Gradient as usize].map(|f| f as *const ()),
            Some(gradient_filter_sse2 as *const ())
        )?;
        Ok(())
    }

    const TEST_WIDTH: i32 = 9;
    const TEST_HEIGHT: i32 = 2;
    const TEST_STRIDE: i32 = 9;
    const TEST_INPUT: [u8; 18] =
        [10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28];

    /// Invokes `filter` on `TEST_INPUT` (`9x2`, `stride = 9`) and asserts it produces `expected`.
    ///
    /// # Safety
    ///
    /// `filter` must be safe to call on disjoint, initialized 18-byte `input` and `output` buffers
    /// with `width = 9`, `height = 2`, and `stride = 9`.
    unsafe fn verify_filter_sse2(
        filter: unsafe fn(*const u8, i32, i32, i32, *mut u8),
        expected: [u8; 18],
    ) -> Result<()> {
        let mut output: [u8; 18] = [0; 18];
        // SAFETY:
        // Operation: `filter(TEST_INPUT.as_ptr(), TEST_WIDTH, TEST_HEIGHT, TEST_STRIDE, output.as_mut_ptr())`.
        // Required contract: Caller's `# Safety` requires `filter` to be safe for disjoint,
        // initialized 18-byte `input` and `output` buffers with `width = 9`, `height = 2`,
        // `stride = 9`.
        // Evidence:
        // - `TEST_INPUT` (`const [u8; 18]`) and `output` (`[u8; 18]`) are distinct, initialized
        //   18-byte arrays matching `TEST_HEIGHT * TEST_STRIDE = 2 * 9 = 18` with
        //   `TEST_STRIDE == TEST_WIDTH == 9`.
        // - No other code accesses `output` during this call.
        unsafe {
            filter(TEST_INPUT.as_ptr(), TEST_WIDTH, TEST_HEIGHT, TEST_STRIDE, output.as_mut_ptr());
        }
        verify_eq!(output, expected)?;
        Ok(())
    }

    #[gtest]
    fn test_horizontal_filter_sse2() -> Result<()> {
        let expected: [u8; 18] = [10, 1, 1, 1, 1, 1, 1, 1, 1, 10, 1, 1, 1, 1, 1, 1, 1, 1];
        // SAFETY: `mod tests` is gated by `#[cfg(target_feature = "sse2")]`, and
        // `horizontal_filter_sse2` reads and writes only `[0..18]` of disjoint 18-byte buffers for
        // `width = 9`, `height = 2`, `stride = 9` (advancing pointers at most one-past-the-end).
        unsafe { verify_filter_sse2(horizontal_filter_sse2, expected) }
    }

    #[gtest]
    fn test_vertical_filter_sse2() -> Result<()> {
        let expected: [u8; 18] = [10, 1, 1, 1, 1, 1, 1, 1, 1, 10, 10, 10, 10, 10, 10, 10, 10, 10];
        // SAFETY: `mod tests` is gated by `#[cfg(target_feature = "sse2")]`, and
        // `vertical_filter_sse2` reads and writes only `[0..18]` of disjoint 18-byte buffers for
        // `width = 9`, `height = 2`, `stride = 9` (advancing pointers at most one-past-the-end).
        unsafe { verify_filter_sse2(vertical_filter_sse2, expected) }
    }

    #[gtest]
    fn test_gradient_filter_sse2() -> Result<()> {
        let expected: [u8; 18] = [10, 1, 1, 1, 1, 1, 1, 1, 1, 10, 0, 0, 0, 0, 0, 0, 0, 0];
        // SAFETY: `mod tests` is gated by `#[cfg(target_feature = "sse2")]`, and
        // `gradient_filter_sse2` reads and writes only `[0..18]` of disjoint 18-byte buffers for
        // `width = 9`, `height = 2`, `stride = 9` (advancing pointers at most one-past-the-end).
        unsafe { verify_filter_sse2(gradient_filter_sse2, expected) }
    }
}
