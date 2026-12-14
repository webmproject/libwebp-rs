// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Spatial prediction using various filters

#![deny(unsafe_code)]

use crate::dsp::{
    get_vp8_cpu_info, CPUFeature, VP8CPUInfo, VP8FiltersInitNEON, VP8FiltersInitSSE2,
    WebPFilterFunc, WebPFilterType, WebPUnfilterFunc, WEBP_NEON_OMIT_C_CODE, WEBP_USE_NEON,
};
use libc::{c_int, c_void, memcpy};
use std::mem::MaybeUninit;
use std::ptr;
use std::sync::Mutex;

//------------------------------------------------------------------------------
// Helpful functions (Rusty version of macros)

#[inline(always)]
fn dcheck(input: *const u8, out: *const u8, width: c_int, height: c_int, stride: c_int) {
    debug_assert!(!input.is_null());
    debug_assert!(!out.is_null());
    debug_assert!(input != out);
    debug_assert!(width > 0);
    debug_assert!(height > 0);
    debug_assert!(stride >= width);
}

#[inline(always)]
fn filter_byte_len(width: usize, height: usize, stride: usize) -> Option<usize> {
    if width == 0 || height == 0 || stride < width {
        return None;
    }
    let len = (height - 1).checked_mul(stride)?.checked_add(width)?;
    if len > isize::MAX as usize {
        return None;
    }
    Some(len)
}

#[inline(always)]
fn predict_line_rust(src: &[u8], pred: &[u8], dst: &mut [MaybeUninit<u8>]) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert_eq!(pred.len(), dst.len());
    for ((d, &s), &p) in dst.iter_mut().zip(src).zip(pred) {
        d.write(s.wrapping_sub(p));
    }
}

#[inline(always)]
fn filter_top_row_rust(cur_in: &[u8], cur_out: &mut [MaybeUninit<u8>]) {
    let width = cur_in.len();
    debug_assert!(width > 0);
    debug_assert_eq!(cur_out.len(), width);
    cur_out[0].write(cur_in[0]);
    predict_line_rust(&cur_in[1..width], &cur_in[..width - 1], &mut cur_out[1..width]);
}

//------------------------------------------------------------------------------
// Horizontal filter.

#[inline(always)]
fn horizontal_filter_row_rust(prev_in: &[u8], cur_in: &[u8], cur_out: &mut [MaybeUninit<u8>]) {
    let width = cur_in.len();
    debug_assert!(width > 0);
    debug_assert_eq!(prev_in.len(), width);
    debug_assert_eq!(cur_out.len(), width);
    // Leftmost pixel is predicted from above.
    cur_out[0].write(cur_in[0].wrapping_sub(prev_in[0]));
    predict_line_rust(&cur_in[1..width], &cur_in[..width - 1], &mut cur_out[1..width]);
}

//------------------------------------------------------------------------------
// Vertical filter.

#[inline(always)]
fn vertical_filter_row_rust(prev_in: &[u8], cur_in: &[u8], cur_out: &mut [MaybeUninit<u8>]) {
    predict_line_rust(cur_in, prev_in, cur_out);
}

//------------------------------------------------------------------------------
// Gradient filter.

#[inline(always)]
fn gradient_predictor_rust(a: u8, b: u8, c: u8) -> u8 {
    let g = a as c_int + b as c_int - c as c_int;
    // clip to 8bit
    g.clamp(0, 255) as u8
}

#[inline(always)]
fn gradient_filter_row_rust(prev_in: &[u8], cur_in: &[u8], cur_out: &mut [MaybeUninit<u8>]) {
    let width = cur_in.len();
    debug_assert!(width > 0);
    debug_assert_eq!(prev_in.len(), width);
    debug_assert_eq!(cur_out.len(), width);
    // leftmost pixel: predict from above.
    cur_out[0].write(cur_in[0].wrapping_sub(prev_in[0]));
    for ((d, cur_win), prev_win) in cur_out[1..width]
        .iter_mut()
        .zip(cur_in[..width].windows(2))
        .zip(prev_in[..width].windows(2))
    {
        let pred = gradient_predictor_rust(cur_win[0], prev_win[1], prev_win[0]);
        d.write(cur_win[1].wrapping_sub(pred));
    }
}

//------------------------------------------------------------------------------

/// Converts raw C-ABI filter buffers into bounded per-row disjoint slices and invokes
/// `filter_row` for rows `1..height` (after filtering row `0` via `filter_top_row_rust`).
///
/// # Safety
///
/// The caller must ensure that for the duration of this call:
/// - `width > 0`, `height > 0`, and `stride >= width`, with
///   `(height - 1) * stride + width <= isize::MAX`.
/// - `data` is non-null and within a single live allocation of at least
///   `(height - 1) * stride + width` bytes, where each row `r` in `0..height` has `width`
///   initialized `u8` bytes at `data.add(r * stride)` valid for reads with no concurrent mutation
///   during this call (inter-row padding bytes need not be initialized).
/// - `filtered_data` is non-null and valid for both reads and writes of
///   `(height - 1) * stride + width` bytes (bytes need not be initialized on entry) within a single
///   live allocation, with exclusive access (no other reads or writes) during this call.
/// - The `(height - 1) * stride + width` byte ranges at `data` and `filtered_data` do not overlap.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn with_filter_slices(
    data: *const u8,
    width: c_int,
    height: c_int,
    stride: c_int,
    filtered_data: *mut u8,
    filter_row: impl Fn(&[u8], &[u8], &mut [MaybeUninit<u8>]),
) {
    dcheck(data, filtered_data, width, height, stride);
    let (Ok(w), Ok(h), Ok(s)) =
        (usize::try_from(width), usize::try_from(height), usize::try_from(stride))
    else {
        return;
    };
    let Some(len) = filter_byte_len(w, h, s) else {
        return;
    };
    if data.is_null() || filtered_data.is_null() || ptr::eq(data, filtered_data) {
        return;
    }
    // SAFETY: `filtered_data.is_null()` is false (checked above),
    // `align_of::<MaybeUninit<u8>>() == 1`, `len * size_of::<MaybeUninit<u8>>() == len <= isize::MAX`
    // (checked by `filter_byte_len`), `MaybeUninit<u8>` requires no prior initialization, and
    // `# Safety` guarantees `filtered_data` is valid for both reads and writes of `len` bytes
    // within a single live allocation, disjoint from `data`, with exclusive access during this call.
    let out =
        unsafe { std::slice::from_raw_parts_mut(filtered_data.cast::<MaybeUninit<u8>>(), len) };
    // SAFETY: `data.is_null()` is false, `w <= len <= isize::MAX`, `align_of::<u8>() == 1`, and
    // `# Safety` guarantees row `0` (`0..w`) is initialized and valid for reads within `data`'s
    // live allocation with no concurrent mutation.
    let top_in = unsafe { std::slice::from_raw_parts(data, w) };
    filter_top_row_rust(top_in, &mut out[..w]);
    for r in 1..h {
        let prev_off = (r - 1) * s;
        let cur_off = r * s;
        // SAFETY: `prev_off + w <= cur_off + w <= len <= isize::MAX`, `align_of::<u8>() == 1`, and
        // `# Safety` guarantees rows `r - 1` and `r` (`[off..off + w]`) are initialized and valid
        // for reads within `data`'s single live allocation with no concurrent mutation.
        let prev_in = unsafe { std::slice::from_raw_parts(data.add(prev_off), w) };
        // SAFETY: Same preconditions as `prev_in` above for row `r`.
        let cur_in = unsafe { std::slice::from_raw_parts(data.add(cur_off), w) };
        filter_row(prev_in, cur_in, &mut out[cur_off..cur_off + w]);
    }
}

/// Applies horizontal spatial prediction to `data` into `filtered_data`.
///
/// # Safety
///
/// Same preconditions as [`with_filter_slices`].
#[allow(unsafe_code)]
unsafe fn horizontal_filter_rust(
    data: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    filtered_data: *mut u8, // WEBP_RESTRICT
) {
    // SAFETY: Caller upholds `with_filter_slices` preconditions.
    unsafe {
        with_filter_slices(data, width, height, stride, filtered_data, horizontal_filter_row_rust);
    }
}

/// Applies vertical spatial prediction to `data` into `filtered_data`.
///
/// # Safety
///
/// Same preconditions as [`with_filter_slices`].
#[allow(unsafe_code)]
unsafe fn vertical_filter_rust(
    data: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    filtered_data: *mut u8, // WEBP_RESTRICT
) {
    // SAFETY: Caller upholds `with_filter_slices` preconditions.
    unsafe {
        with_filter_slices(data, width, height, stride, filtered_data, vertical_filter_row_rust);
    }
}

/// Applies gradient spatial prediction to `data` into `filtered_data`.
///
/// # Safety
///
/// Same preconditions as [`with_filter_slices`].
#[allow(unsafe_code)]
unsafe fn gradient_filter_rust(
    data: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    filtered_data: *mut u8, // WEBP_RESTRICT
) {
    // SAFETY: Caller upholds `with_filter_slices` preconditions.
    unsafe {
        with_filter_slices(data, width, height, stride, filtered_data, gradient_filter_row_rust);
    }
}

//------------------------------------------------------------------------------

/// Reconstructs an unfiltered row when filter type is `None`.
///
/// # Safety
///
/// If `width > 0` and both `input` and `out` are non-null, the caller must ensure that for the
/// duration of this call:
/// - `input` is valid for reads of `width` bytes within a single live allocation.
/// - `out` is valid for writes of `width` bytes within a single live allocation.
/// - Either `out == input` or the `width`-byte ranges at `input` and `out` do not overlap.
/// - No concurrent writes to `input` or concurrent accesses to `out` occur.
#[allow(unsafe_code)]
unsafe fn none_unfilter_rust(_prev: *const u8, input: *const u8, out: *mut u8, width: c_int) {
    let Ok(width_usize) = usize::try_from(width) else {
        return;
    };
    if width_usize == 0 || input.is_null() || out.is_null() {
        return;
    }
    if !ptr::eq(out, input) {
        // SAFETY: `width_usize > 0` (checked above), `input` and `out` are non-null (checked
        // above), `!ptr::eq(out, input)` implies non-overlapping `width_usize`-byte ranges per
        // `# Safety`, and `# Safety` guarantees `input` is valid for `width_usize` reads and
        // `out` is valid for `width_usize` writes within single live allocations with no concurrent
        // external accesses.
        unsafe {
            memcpy(out as *mut c_void, input as *const c_void, width_usize);
        }
    }
}

/// Reconstructs a horizontally filtered row into `out`.
///
/// # Safety
///
/// If `width > 0` and both `input` and `out` are non-null, the caller must ensure that for the
/// duration of this call:
/// - `input` is valid for reads of `width` initialized `u8` bytes within a single live allocation.
/// - `out` is valid for writes of `width` bytes within a single live allocation.
/// - `prev` is either null or valid for reads of 1 initialized `u8` byte within a live allocation.
/// - `out` may alias `input` or `prev` only identically (`out == input` or `out == prev`);
///   otherwise the `width`-byte ranges at `input` and `out` (and 1-byte range at `prev`) must
///   not overlap.
/// - No concurrent writes to `input` or `prev`, and no concurrent external accesses to `out`,
///   occur.
#[allow(unsafe_code)]
unsafe fn horizontal_unfilter_rust(prev: *const u8, input: *const u8, out: *mut u8, width: c_int) {
    let Ok(width_usize) = usize::try_from(width) else {
        return;
    };
    if width_usize == 0 || input.is_null() || out.is_null() {
        return;
    }
    let mut pred = if prev.is_null() {
        0
    } else {
        // SAFETY: `prev` is non-null (checked above), `align_of::<u8>() == 1`, and `# Safety`
        // (with `width > 0` and non-null `input`/`out`) guarantees `prev` points to 1 initialized
        // `u8` byte within a live allocation valid for reads with no concurrent writes.
        unsafe { *prev }
    };
    for i in 0..width_usize {
        // SAFETY: `input` is non-null (checked above), `i < width_usize <= c_int::MAX <= isize::MAX`,
        // `align_of::<u8>() == 1`, and `# Safety` guarantees `input` points to `width_usize`
        // initialized `u8` bytes within a single live allocation valid for reads with no
        // concurrent external writes (`*input.add(i)` is read before `*out.add(i)` is written).
        let in_val = unsafe { *input.add(i) };
        let next = in_val.wrapping_add(pred);
        // SAFETY: `out` is non-null (checked above), `i < width_usize <= c_int::MAX <= isize::MAX`,
        // `align_of::<u8>() == 1`, and `# Safety` guarantees `out` points to `width_usize` bytes
        // within a single live allocation valid for writes with no concurrent external accesses.
        unsafe {
            *out.add(i) = next;
        }
        pred = next;
    }
}

/// Reconstructs a vertically filtered row into `out`.
///
/// # Safety
///
/// If `width > 0` and both `input` and `out` are non-null, the caller must ensure that for the
/// duration of this call:
/// - `input` is valid for reads of `width` initialized `u8` bytes within a single live allocation.
/// - `prev` is either null or valid for reads of `width` initialized `u8` bytes within a single
///   live allocation.
/// - `out` is valid for writes of `width` bytes within a single live allocation.
/// - `out` may alias `input` or `prev` only identically (`out == input` or `out == prev`);
///   otherwise the `width`-byte ranges must not overlap.
/// - No concurrent writes to `input` or `prev`, and no concurrent external accesses to `out`,
///   occur.
#[allow(unsafe_code)]
unsafe fn vertical_unfilter_rust(prev: *const u8, input: *const u8, out: *mut u8, width: c_int) {
    let Ok(width_usize) = usize::try_from(width) else {
        return;
    };
    if width_usize == 0 || input.is_null() || out.is_null() {
        return;
    }
    if prev.is_null() {
        // SAFETY: `prev` is null, `width > 0`, `input` and `out` are non-null, and `# Safety`
        // satisfies `horizontal_unfilter_rust`'s preconditions for `input` and `out`.
        unsafe {
            horizontal_unfilter_rust(ptr::null(), input, out, width);
        }
    } else {
        for i in 0..width_usize {
            // SAFETY: `prev` is non-null (checked above),
            // `i < width_usize <= c_int::MAX <= isize::MAX`, `align_of::<u8>() == 1`, and
            // `# Safety` guarantees `prev` points to `width_usize` initialized `u8` bytes within a
            // single live allocation valid for reads with no concurrent external writes.
            let prev_val = unsafe { *prev.add(i) };
            // SAFETY: `input` is non-null (checked above),
            // `i < width_usize <= c_int::MAX <= isize::MAX`, `align_of::<u8>() == 1`, and
            // `# Safety` guarantees `input` points to `width_usize` initialized `u8` bytes within a
            // single live allocation valid for reads with no concurrent external writes.
            let in_val = unsafe { *input.add(i) };
            // SAFETY: `out` is non-null (checked above),
            // `i < width_usize <= c_int::MAX <= isize::MAX`, `align_of::<u8>() == 1`, and
            // `# Safety` guarantees `out` points to `width_usize` bytes within a single live
            // allocation valid for writes with no concurrent external accesses (`prev` and `input`
            // are both read before writing `out`).
            unsafe {
                *out.add(i) = prev_val.wrapping_add(in_val);
            }
        }
    }
}

/// Reconstructs a gradient-filtered row into `out`.
///
/// # Safety
///
/// If `width > 0` and both `input` and `out` are non-null, the caller must ensure that for the
/// duration of this call:
/// - `input` is valid for reads of `width` initialized `u8` bytes within a single live allocation.
/// - `prev` is either null or valid for reads of `width` initialized `u8` bytes within a single
///   live allocation.
/// - `out` is valid for writes of `width` bytes within a single live allocation.
/// - `out` may alias `input` or `prev` only identically (`out == input` or `out == prev`);
///   otherwise the `width`-byte ranges must not overlap.
/// - No concurrent writes to `input` or `prev`, and no concurrent external accesses to `out`,
///   occur.
#[allow(unsafe_code)]
unsafe fn gradient_unfilter_rust(prev: *const u8, input: *const u8, out: *mut u8, width: c_int) {
    let Ok(width_usize) = usize::try_from(width) else {
        return;
    };
    if width_usize == 0 || input.is_null() || out.is_null() {
        return;
    }
    if prev.is_null() {
        // SAFETY: `prev` is null, `width > 0`, `input` and `out` are non-null, and `# Safety`
        // satisfies `horizontal_unfilter_rust`'s preconditions for `input` and `out`.
        unsafe {
            horizontal_unfilter_rust(ptr::null(), input, out, width);
        }
    } else {
        // SAFETY: `width_usize > 0` and `prev` is non-null (checked above), `align_of::<u8>() == 1`,
        // and `# Safety` guarantees `prev` points to `width_usize` initialized `u8` bytes within a
        // single live allocation valid for reads with no concurrent external writes.
        let mut top_left = unsafe { *prev };
        let mut left = top_left;
        for i in 0..width_usize {
            // need to read this first, in case prev==out
            // SAFETY: `prev` is non-null (checked above),
            // `i < width_usize <= c_int::MAX <= isize::MAX`, `align_of::<u8>() == 1`, and
            // `# Safety` guarantees `prev` points to `width_usize` initialized `u8` bytes within a
            // single live allocation valid for reads with no concurrent external writes.
            let top = unsafe { *prev.add(i) };
            // SAFETY: `input` is non-null (checked above),
            // `i < width_usize <= c_int::MAX <= isize::MAX`, `align_of::<u8>() == 1`, and
            // `# Safety` guarantees `input` points to `width_usize` initialized `u8` bytes within a
            // single live allocation valid for reads with no concurrent external writes.
            let in_val = unsafe { *input.add(i) };
            left = in_val.wrapping_add(gradient_predictor_rust(left, top, top_left));
            top_left = top;
            // SAFETY: `out` is non-null (checked above),
            // `i < width_usize <= c_int::MAX <= isize::MAX`, `align_of::<u8>() == 1`, and
            // `# Safety` guarantees `out` points to `width_usize` bytes within a single live
            // allocation valid for writes with no concurrent external accesses (`prev` and `input`
            // are both read before writing `out`).
            unsafe {
                *out.add(i) = left;
            }
        }
    }
}

//------------------------------------------------------------------------------
// Init function

/// Filter the given data using the given predictor.
/// 'in' corresponds to a 2-dimensional pixel array of size (stride * height)
/// in raster order.
/// 'stride' is number of bytes per scan line (with possible padding).
/// 'out' should be pre-allocated.
#[allow(unsafe_code)]
pub static mut WebPFilters: [WebPFilterFunc; WebPFilterType::Last as usize] =
    [None; WebPFilterType::Last as usize];

/// In-place reconstruct the original data from the given filtered data.
/// The reconstruction will be done for 'num_rows' rows starting from 'row'
/// (assuming rows up to 'row - 1' are already reconstructed).
#[allow(unsafe_code)]
pub static mut WebPUnfilters: [WebPUnfilterFunc; WebPFilterType::Last as usize] =
    [None; WebPFilterType::Last as usize];

/// Writes `func` into `WebPUnfilters[filter_type as usize]` without forming references to
/// `static mut`.
///
/// # Safety
///
/// The caller must ensure that for the duration of this call:
/// - No other thread concurrently reads or writes `WebPUnfilters`.
/// - No Rust references (`&` or `&mut`) to `WebPUnfilters` are live.
/// - `filter_type as usize` is `< WebPFilterType::Last as usize`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn write_unfilter_slot(filter_type: WebPFilterType, func: WebPUnfilterFunc) {
    let idx = filter_type as usize;
    debug_assert!(idx < WebPFilterType::Last as usize);
    // SAFETY: `&raw mut WebPUnfilters` points to the 4-element `'static` global array, `idx < 4`
    // stays within that single live allocation and aligned (`WebPUnfilterFunc` alignment), and
    // `# Safety` guarantees exclusive access with no live references.
    unsafe {
        (&raw mut WebPUnfilters).cast::<WebPUnfilterFunc>().add(idx).write(func);
    }
}

/// Writes `func` into `WebPFilters[filter_type as usize]` without forming references to
/// `static mut`.
///
/// # Safety
///
/// The caller must ensure that for the duration of this call:
/// - No other thread concurrently reads or writes `WebPFilters`.
/// - No Rust references (`&` or `&mut`) to `WebPFilters` are live.
/// - `filter_type as usize` is `< WebPFilterType::Last as usize`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn write_filter_slot(filter_type: WebPFilterType, func: WebPFilterFunc) {
    let idx = filter_type as usize;
    debug_assert!(idx < WebPFilterType::Last as usize);
    // SAFETY: `&raw mut WebPFilters` points to the 4-element `'static` global array, `idx < 4`
    // stays within that single live allocation and aligned (`WebPFilterFunc` alignment), and
    // `# Safety` guarantees exclusive access with no live references.
    unsafe {
        (&raw mut WebPFilters).cast::<WebPFilterFunc>().add(idx).write(func);
    }
}

/// Initializes the global `WebPFilters` and `WebPUnfilters` dispatch tables for the active CPU
/// features.
///
/// Calls serialize on an internal mutex. Once initialization has completed for a given
/// `get_vp8_cpu_info()` callback, subsequent calls observing the same callback return immediately
/// without reading, writing, or creating Rust references to `WebPFilters` or `WebPUnfilters`.
///
/// # Safety
///
/// The caller must ensure that:
/// - Whenever this call may write `WebPFilters` or `WebPUnfilters` (on the first call for a given
///   `get_vp8_cpu_info()` value, or when `get_vp8_cpu_info()` changes), no other thread
///   concurrently reads or writes `WebPFilters` or `WebPUnfilters` (including via C callers or
///   dispatch-table invocations) and no Rust references (`&` or `&mut`) to `WebPFilters` or
///   `WebPUnfilters` are live until this call returns. Consequently, if `VP8GetCPUInfo` is never
///   mutated, `VP8FiltersInitSSE2`/`VP8FiltersInitNEON` are never called directly, and every
///   thread reading `WebPFilters`/`WebPUnfilters` completes a `VP8FiltersInit()` call before its
///   first read, concurrent `VP8FiltersInit()` calls and subsequent shared reads are sound.
/// - `VP8GetCPUInfo` (as loaded via `get_vp8_cpu_info()`) is `None` or a valid
///   `extern "C" fn(CPUFeature) -> c_int` callback that returns non-zero only for features
///   supported by the host CPU at runtime and does not reentrantly access `WebPFilters`,
///   `WebPUnfilters`, or call `VP8FiltersInit`.
#[allow(unsafe_code)]
pub unsafe fn VP8FiltersInit() {
    static LAST_CPU_INFO_USED: Mutex<Option<VP8CPUInfo>> = Mutex::new(None);

    let mut last_cpu_info_used =
        LAST_CPU_INFO_USED.lock().expect("LAST_CPU_INFO_USED mutex poisoned");
    let vp8_get_cpu_info = get_vp8_cpu_info();
    #[allow(unpredictable_function_pointer_comparisons)]
    let should_init = *last_cpu_info_used != Some(vp8_get_cpu_info);
    if !should_init {
        return;
    }
    *last_cpu_info_used = None;

    let unfilters: &[(WebPFilterType, WebPUnfilterFunc)] = if WEBP_NEON_OMIT_C_CODE {
        &[
            (WebPFilterType::None, Some(none_unfilter_rust)),
            (WebPFilterType::Gradient, Some(gradient_unfilter_rust)),
        ]
    } else {
        &[
            (WebPFilterType::None, Some(none_unfilter_rust)),
            (WebPFilterType::Horizontal, Some(horizontal_unfilter_rust)),
            (WebPFilterType::Vertical, Some(vertical_unfilter_rust)),
            (WebPFilterType::Gradient, Some(gradient_unfilter_rust)),
        ]
    };
    for &(filter_type, func) in unfilters {
        // SAFETY: `LAST_CPU_INFO_USED` mutex serializes `VP8FiltersInit`, and when `should_init`
        // is true `VP8FiltersInit` `# Safety` guarantees no concurrent external accesses or live
        // references to `WebPUnfilters`; `filter_type as usize < 4` (`WebPFilterType::Last as usize`).
        unsafe {
            write_unfilter_slot(filter_type, func);
        }
    }

    let filters: &[(WebPFilterType, WebPFilterFunc)] = if WEBP_NEON_OMIT_C_CODE {
        &[(WebPFilterType::None, None)]
    } else {
        &[
            (WebPFilterType::None, None),
            (WebPFilterType::Horizontal, Some(horizontal_filter_rust)),
            (WebPFilterType::Vertical, Some(vertical_filter_rust)),
            (WebPFilterType::Gradient, Some(gradient_filter_rust)),
        ]
    };
    for &(filter_type, func) in filters {
        // SAFETY: `LAST_CPU_INFO_USED` mutex serializes `VP8FiltersInit`, and when `should_init`
        // is true `VP8FiltersInit` `# Safety` guarantees no concurrent external accesses or live
        // references to `WebPFilters`; `filter_type as usize < 4` (`WebPFilterType::Last as usize`).
        unsafe {
            write_filter_slot(filter_type, func);
        }
    }

    if let Some(cpu_info_func) = vp8_get_cpu_info {
        #[cfg(target_feature = "sse2")]
        {
            if cpu_info_func(CPUFeature::Sse2) != 0 {
                // SAFETY: `LAST_CPU_INFO_USED` mutex serializes `VP8FiltersInit`, no references to
                // `WebPUnfilters`/`WebPFilters` exist, and when `should_init` is true
                // `VP8FiltersInit` `# Safety` guarantees no external accesses during
                // `VP8FiltersInitSSE2`.
                unsafe {
                    VP8FiltersInitSSE2();
                }
            }
        }
    }

    if WEBP_USE_NEON
        && (WEBP_NEON_OMIT_C_CODE
            || vp8_get_cpu_info.is_some_and(|get_cpu_info| get_cpu_info(CPUFeature::Neon) != 0))
    {
        // SAFETY: `LAST_CPU_INFO_USED` mutex serializes `VP8FiltersInit`, no references to
        // `WebPUnfilters`/`WebPFilters` exist, and when `should_init` is true `VP8FiltersInit`
        // `# Safety` guarantees no external accesses during `VP8FiltersInitNEON`.
        unsafe {
            VP8FiltersInitNEON();
        }
    }

    #[cfg(debug_assertions)]
    {
        // SAFETY: `&raw const WebPUnfilters` points to the `'static`, properly aligned,
        // initialized `Copy` `[WebPUnfilterFunc; 4]` array; `LAST_CPU_INFO_USED` mutex serializes
        // `VP8FiltersInit`, and when `should_init` is true `VP8FiltersInit` `# Safety` guarantees
        // no concurrent external accesses or live references during this read.
        let webp_unfilters = unsafe { (&raw const WebPUnfilters).read() };
        // SAFETY: `&raw const WebPFilters` points to the `'static`, properly aligned,
        // initialized `Copy` `[WebPFilterFunc; 4]` array; `LAST_CPU_INFO_USED` mutex serializes
        // `VP8FiltersInit`, and when `should_init` is true `VP8FiltersInit` `# Safety` guarantees
        // no concurrent external accesses or live references during this read.
        let webp_filters = unsafe { (&raw const WebPFilters).read() };
        debug_assert!(webp_unfilters[WebPFilterType::None as usize].is_some());
        debug_assert!(webp_unfilters[WebPFilterType::Horizontal as usize].is_some());
        debug_assert!(webp_unfilters[WebPFilterType::Vertical as usize].is_some());
        debug_assert!(webp_unfilters[WebPFilterType::Gradient as usize].is_some());
        debug_assert!(webp_filters[WebPFilterType::Horizontal as usize].is_some());
        debug_assert!(webp_filters[WebPFilterType::Vertical as usize].is_some());
        debug_assert!(webp_filters[WebPFilterType::Gradient as usize].is_some());
    }

    *last_cpu_info_used = Some(vp8_get_cpu_info);
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn filter_byte_len_rejects_invalid_and_overflow() {
        expect_eq!(filter_byte_len(0, 1, 1), None);
        expect_eq!(filter_byte_len(1, 0, 1), None);
        expect_eq!(filter_byte_len(4, 2, 3), None);
        expect_eq!(filter_byte_len(1, usize::MAX, 2), None);
        expect_eq!(filter_byte_len(1, 1, 8), Some(1));
        expect_eq!(filter_byte_len(4, 3, 6), Some(16));
    }

    // TODO(b/425837989): Replace with `MaybeUninit::array_assume_init` once stabilized.
    /// Extracts an initialized `[u8; N]` from `buf`.
    ///
    /// # Safety
    ///
    /// Every element of `buf` must be initialized before calling this function.
    #[allow(unsafe_code)]
    unsafe fn assume_init_array<const N: usize>(buf: [MaybeUninit<u8>; N]) -> [u8; N] {
        // SAFETY: Caller guarantees every element of `buf` is initialized.
        buf.map(|b| unsafe { b.assume_init() })
    }

    #[allow(unsafe_code)]
    #[gtest]
    fn predict_line_rust_handles_empty_and_wrapping() {
        let mut empty_dst: [MaybeUninit<u8>; 0] = [];
        predict_line_rust(&[], &[], &mut empty_dst);

        let src = [10u8, 0, 255, 42];
        let pred = [3u8, 1, 255, 100];
        let mut dst = [MaybeUninit::uninit(); 4];
        predict_line_rust(&src, &pred, &mut dst);
        // SAFETY: `predict_line_rust` wrote all 4 elements of `dst`.
        expect_eq!(unsafe { assume_init_array(dst) }, [7, 255, 0, 198]);
    }

    #[allow(unsafe_code)]
    #[gtest]
    fn filters_handle_1x1_and_minimal_last_row_without_stride_overshoot() {
        type FilterFn = unsafe fn(*const u8, c_int, c_int, c_int, *mut u8);
        const PAD: u8 = 0xAA;

        let input_1x1 = [77u8];
        let input_4x3 = [10, 11, 13, 16, PAD, PAD, 20, 22, 25, 29, PAD, PAD, 35, 38, 42, 47];

        for (filter_fn, expected_4x3) in [
            (
                horizontal_filter_rust as FilterFn,
                [10, 1, 2, 3, PAD, PAD, 10, 2, 3, 4, PAD, PAD, 15, 3, 4, 5],
            ),
            (
                vertical_filter_rust as FilterFn,
                [10, 1, 2, 3, PAD, PAD, 10, 11, 12, 13, PAD, PAD, 15, 16, 17, 18],
            ),
            (
                gradient_filter_rust as FilterFn,
                [10, 1, 2, 3, PAD, PAD, 10, 1, 1, 1, PAD, PAD, 15, 1, 1, 1],
            ),
        ] {
            let mut out_1x1 = [MaybeUninit::<u8>::uninit(); 1];
            // SAFETY: `input_1x1` and `out_1x1` are disjoint 1-byte buffers matching
            // `(1 - 1) * 16 + 1 = 1` byte.
            unsafe {
                filter_fn(input_1x1.as_ptr(), 1, 1, 16, out_1x1.as_mut_ptr().cast::<u8>());
            }
            // SAFETY: `filter_fn` wrote `out_1x1[0]`.
            expect_eq!(unsafe { assume_init_array(out_1x1) }, [77]);

            // 4x3 with stride = 6 and minimal buffer len = (3 - 1) * 6 + 4 = 16.
            let mut out_4x3 = [MaybeUninit::new(PAD); 16];
            // SAFETY: `input_4x3` and `out_4x3` are disjoint 16-byte buffers matching
            // `(3 - 1) * 6 + 4 = 16` bytes.
            unsafe {
                filter_fn(input_4x3.as_ptr(), 4, 3, 6, out_4x3.as_mut_ptr().cast::<u8>());
            }
            // SAFETY: Every element of `out_4x3` was initialized with `PAD` or written by the
            // filter.
            expect_eq!(unsafe { assume_init_array(out_4x3) }, expected_4x3);
        }
    }

    #[allow(unsafe_code)]
    #[gtest]
    fn filter_wrappers_allow_uninitialized_inter_row_padding() {
        let mut padded_in = [MaybeUninit::<u8>::uninit(); 10];
        for (i, &b) in [10u8, 11, 13, 16].iter().enumerate() {
            padded_in[i].write(b);
        }
        for (i, &b) in [20u8, 22, 25, 29].iter().enumerate() {
            padded_in[6 + i].write(b);
        }
        let mut out = [MaybeUninit::<u8>::uninit(); 10];
        // SAFETY: Rows 0..2 (`[0..4]` and `[6..10]`) of `padded_in` are initialized, `out` has
        // length 10 = (2 - 1) * 6 + 4, and `padded_in` and `out` are disjoint.
        unsafe {
            gradient_filter_rust(
                padded_in.as_ptr().cast::<u8>(),
                4,
                2,
                6,
                out.as_mut_ptr().cast::<u8>(),
            );
        }
        // SAFETY: `gradient_filter_rust` wrote `[0..4]` and `[6..10]` of `out`.
        let row0 = unsafe {
            [out[0].assume_init(), out[1].assume_init(), out[2].assume_init(), out[3].assume_init()]
        };
        // SAFETY: `gradient_filter_rust` wrote `[6..10]` of `out`.
        let row1 = unsafe {
            [out[6].assume_init(), out[7].assume_init(), out[8].assume_init(), out[9].assume_init()]
        };
        expect_eq!(row0, [10, 1, 2, 3]);
        expect_eq!(row1, [10, 1, 1, 1]);
    }

    #[allow(unsafe_code)]
    #[gtest]
    fn filter_and_unfilter_ffi_wrappers_handle_guards_and_aliasing() {
        let input = [10u8, 11, 13, 16, 20, 22, 25, 29];
        let mut filtered = [0u8; 8];
        // SAFETY: `input` and `filtered` are disjoint 8-byte arrays (`2 * 4`).
        unsafe {
            horizontal_filter_rust(input.as_ptr(), 4, 2, 4, filtered.as_mut_ptr());
        }
        expect_eq!(filtered, [10, 1, 2, 3, 10, 2, 3, 4]);
        // SAFETY: `input` and `filtered` are disjoint 8-byte arrays (`2 * 4`).
        unsafe {
            vertical_filter_rust(input.as_ptr(), 4, 2, 4, filtered.as_mut_ptr());
        }
        expect_eq!(filtered, [10, 1, 2, 3, 10, 11, 12, 13]);
        // SAFETY: `input` and `filtered` are disjoint 8-byte arrays (`2 * 4`).
        unsafe {
            gradient_filter_rust(input.as_ptr(), 4, 2, 4, filtered.as_mut_ptr());
        }
        expect_eq!(filtered, [10, 1, 2, 3, 10, 1, 1, 1]);

        let mut buf = [10u8, 1, 2, 3];
        let prev = [5u8, 6, 7, 8];
        let buf_ptr = buf.as_mut_ptr();
        // SAFETY: `width <= 0` causes early return before any pointer dereference.
        unsafe {
            none_unfilter_rust(ptr::null(), buf_ptr.cast_const(), buf_ptr, 0);
        }
        // SAFETY: `width < 0` causes early return before any pointer dereference.
        unsafe {
            none_unfilter_rust(ptr::null(), buf_ptr.cast_const(), buf_ptr, -1);
        }
        // SAFETY: `width <= 0` causes early return before dereferencing `prev` or `buf_ptr`.
        unsafe {
            horizontal_unfilter_rust(prev.as_ptr(), buf_ptr.cast_const(), buf_ptr, 0);
        }
        // SAFETY: Null `input` causes early return before dereferencing `prev` or `buf_ptr`.
        unsafe {
            horizontal_unfilter_rust(prev.as_ptr(), ptr::null(), buf_ptr, 4);
        }
        // SAFETY: Null `out` causes early return before dereferencing `prev` or `buf_ptr`.
        unsafe {
            vertical_unfilter_rust(prev.as_ptr(), buf_ptr.cast_const(), ptr::null_mut(), 4);
        }
        // SAFETY: `width < 0` causes early return before dereferencing `prev` or `buf_ptr`.
        unsafe {
            gradient_unfilter_rust(prev.as_ptr(), buf_ptr.cast_const(), buf_ptr, -2);
        }
        expect_eq!(buf, [10, 1, 2, 3]);

        let buf_ptr = buf.as_mut_ptr();
        // SAFETY: `buf_ptr` points to 4 initialized `u8` bytes valid for reads and writes within
        // one live allocation (`input == out`), with no concurrent external accesses.
        unsafe {
            horizontal_unfilter_rust(ptr::null(), buf_ptr.cast_const(), buf_ptr, 4);
        }
        expect_eq!(buf, [10, 11, 13, 16]);

        let mut row = [10u8, 11, 13, 16];
        let grad = [10u8, 1, 1, 1];
        let row_ptr = row.as_mut_ptr();
        // SAFETY: `row_ptr` (`prev == out`) and `grad` (`input`) point to 4 initialized `u8` bytes
        // valid for reads (and `row_ptr` for writes) within single live allocations, with no
        // concurrent external accesses.
        unsafe {
            gradient_unfilter_rust(row_ptr.cast_const(), grad.as_ptr(), row_ptr, 4);
        }
        expect_eq!(row, [20, 22, 25, 29]);
    }
}
