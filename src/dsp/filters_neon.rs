// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! NEON variant of alpha filters

#![allow(edition_2024_expr_fragment_specifier)]

use crate::dsp::{WebPFilterType, WebPFilters, WebPUnfilters};
//use crate::webp::mux::{WebPChunkId, WebPMuxError};
#[cfg(target_feature = "neon")]
use core::arch::aarch64::{
    int16x8_t, uint8x16_t, uint8x8_t, vaddl_u8, vaddq_u8, vdupq_n_u8, vextq_u8, vld1_u8, vld1q_u8,
    vmovl_u8, vqmovun_s16, vreinterpretq_s16_u16, vsetq_lane_u8, vst1_u8, vst1q_u8, vsub_u8,
    vsubq_s16, vsubq_u8,
};

use libc::c_int;
use std::ptr;

//------------------------------------------------------------------------------
// Helpful functions

#[cfg(target_feature = "neon")]
#[inline(always)]
fn dcheck(input: *const u8, out: *const u8, width: c_int, height: c_int, stride: c_int) {
    debug_assert!(!input.is_null());
    debug_assert!(!out.is_null());
    debug_assert!(input != out);
    debug_assert!(width > 0);
    debug_assert!(height > 0);
    debug_assert!(stride >= width);
}

/// Load eight u8 and widen to s16.
#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn u8_to_s16(a: uint8x8_t) -> int16x8_t {
    unsafe { vreinterpretq_s16_u16(vmovl_u8(a)) }
}

/// Load eight u8 and widen to s16.
#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn load_u8_to_s16(a: *const u8) -> int16x8_t {
    unsafe { u8_to_s16(vld1_u8(a)) }
}

/// Shift right by N bytes, inserting zeros.
#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn shift_right_n_q<const N: c_int>(a: uint8x16_t, zero: uint8x16_t) -> uint8x16_t {
    unsafe { vextq_u8(a, zero, N) }
}

/// Shift left by N bytes, inserting zeros.
/* We can't write the following, because computing (16 - N) % 16 requires generic_const_exprs which
 * is an experimental feature at the time of writing.

#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn shift_left_n_q<const N: c_int>(a: uint8x16_t, zero: uint8x16_t) -> uint8x16_t {
    unsafe {
      vextq_u8(zero, a, (16 - N) % 16)
    }
}
*/

/// Shift left by N bytes, inserting zeros.
#[cfg(target_feature = "neon")]
macro_rules! shift_left_n_q {
    ($a:expr, $zero:expr, $n:literal) => {{
        // Compile-time check for N's range.
        const _: () = assert!($n >= 0 && $n <= 16);
        unsafe { vextq_u8($zero, $a, 16 - $n) }
    }};
}

/* Not ported to Rust as it's only used if USE_GRADIENT_UNFILTER == 1 which is
 * never the case.

// rotate left by N bytes
#define ROTATE_LEFT_N(A, N)   vext_u8((A), (A), (N))
// rotate right by N bytes
#define ROTATE_RIGHT_N(A, N)   vext_u8((A), (A), (8 - (N)) % 8)
*/

/// Subtracts `pred[0..length]` from `src[0..length]` byte-wise into `dst[0..length]`.
///
/// # Safety
///
/// Target CPU must support the `neon` feature. If `length > 0`, the caller must ensure that for
/// the duration of this call:
/// - `src` and `pred` are non-null and valid for reads of `length` initialized `u8` bytes within
///   single live allocations with no concurrent mutation.
/// - `dst` is non-null, valid for writes of `length` bytes within a single live allocation,
///   disjoint from `src` and `pred`, and exclusively accessed by this call.
#[cfg(target_feature = "neon")]
unsafe fn predict_line_neon(
    src: *const u8,
    pred: *const u8,
    dst: *mut u8, // WEBP_RESTRICT
    length: c_int,
) {
    let Ok(len) = usize::try_from(length) else {
        return;
    };
    if len == 0 {
        return;
    }
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: `i + 16 <= len <= c_int::MAX as usize <= isize::MAX as usize`, and `# Safety`
        // guarantees `src[0..len]` lies within a single live allocation.
        let src_ptr = unsafe { src.add(i) };
        // SAFETY: Target CPU supports `neon`, and `# Safety` guarantees `src_ptr[0..16]` is valid
        // for unaligned `u8` reads of initialized bytes with no concurrent mutation.
        let a = unsafe { vld1q_u8(src_ptr) };
        // SAFETY: `i + 16 <= len <= c_int::MAX as usize <= isize::MAX as usize`, and `# Safety`
        // guarantees `pred[0..len]` lies within a single live allocation.
        let pred_ptr = unsafe { pred.add(i) };
        // SAFETY: Target CPU supports `neon`, and `# Safety` guarantees `pred_ptr[0..16]` is valid
        // for unaligned `u8` reads of initialized bytes with no concurrent mutation.
        let b = unsafe { vld1q_u8(pred_ptr) };
        // SAFETY: Target CPU supports `neon` per `# Safety`.
        let c = unsafe { vsubq_u8(a, b) };
        // SAFETY: `i + 16 <= len <= c_int::MAX as usize <= isize::MAX as usize`, and `# Safety`
        // guarantees `dst[0..len]` lies within a single live allocation.
        let dst_ptr = unsafe { dst.add(i) };
        // SAFETY: Target CPU supports `neon`, and `# Safety` guarantees `dst_ptr[0..16]` is valid
        // for unaligned `u8` writes, disjoint from `src` and `pred`, and exclusively accessed.
        unsafe { vst1q_u8(dst_ptr, c) };
        i += 16;
    }
    while i < len {
        // SAFETY: `i < len <= c_int::MAX as usize <= isize::MAX as usize`, and `# Safety`
        // guarantees `src[0..len]` lies within a single live allocation.
        let src_ptr = unsafe { src.add(i) };
        // SAFETY: `# Safety` guarantees `src_ptr` points to an initialized readable `u8` with no
        // concurrent mutation.
        let s = unsafe { *src_ptr };
        // SAFETY: `i < len <= c_int::MAX as usize <= isize::MAX as usize`, and `# Safety`
        // guarantees `pred[0..len]` lies within a single live allocation.
        let pred_ptr = unsafe { pred.add(i) };
        // SAFETY: `# Safety` guarantees `pred_ptr` points to an initialized readable `u8` with no
        // concurrent mutation.
        let p = unsafe { *pred_ptr };
        // SAFETY: `i < len <= c_int::MAX as usize <= isize::MAX as usize`, and `# Safety`
        // guarantees `dst[0..len]` lies within a single live allocation.
        let dst_ptr = unsafe { dst.add(i) };
        // SAFETY: `# Safety` guarantees `dst_ptr` is valid for writes, disjoint from `src` and
        // `pred`, and exclusively accessed.
        unsafe { *dst_ptr = s.wrapping_sub(p) };
        i += 1;
    }
}

/// Special case for left-based prediction (when preds==dst-1 or preds==src-1).
///
/// # Safety
///
/// Target CPU must support the `neon` feature. If `length > 0`, the caller must ensure that for
/// the duration of this call:
/// - `src` is non-null and `src.offset(-1)` through `src.offset(length as isize - 1)` (`length + 1`
///   bytes) lie within a single live allocation of initialized `u8` bytes valid for reads with no
///   concurrent mutation.
/// - `dst` is non-null, valid for writes of `length` bytes within a single live allocation,
///   disjoint from `src.offset(-1)..src.offset(length as isize)`, and exclusively accessed by this
///   call.
#[cfg(target_feature = "neon")]
unsafe fn predict_line_left_neon(
    src: *const u8, // WEBP_RESTRICT
    dst: *mut u8,   // WEBP_RESTRICT
    length: c_int,
) {
    if length <= 0 {
        return;
    }
    // SAFETY: `length > 0` and `# Safety` guarantees `src.offset(-1)..src.offset(length as isize)`
    // lies within a single live allocation.
    let pred = unsafe { src.offset(-1) };
    // SAFETY: Target CPU supports `neon`, `src[0..length]` and `pred[0..length]`
    // (`src[-1..length - 1]`) are initialized and readable with no concurrent mutation, and
    // `dst[0..length]` is writable, disjoint from `src` and `pred`, and exclusively accessed.
    unsafe {
        predict_line_neon(src, pred, dst, length);
    }
}

/// Validates filter dimensions and returns `Some((width, height, stride))` as `usize` when
/// `width > 0`, `height > 0`, `stride >= width`, and `(height - 1) * stride + width <= isize::MAX`.
///
/// # Safety-usable invariant
///
/// When this function returns `Some((w, h, s))`:
/// - `1 <= w <= c_int::MAX as usize`, `1 <= h <= c_int::MAX as usize`, and
///   `w <= s <= c_int::MAX as usize`.
/// - `(h - 1) * s + w <= isize::MAX as usize` (computed without overflow), so every row offset
///   `r * s` (`0 <= r < h`) and pixel range `r * s..r * s + w` fits within `isize::MAX` bytes.
#[cfg(target_feature = "neon")]
#[inline(always)]
fn validated_filter_dims(
    width: c_int,
    height: c_int,
    stride: c_int,
) -> Option<(usize, usize, usize)> {
    let (Ok(w), Ok(h), Ok(s)) =
        (usize::try_from(width), usize::try_from(height), usize::try_from(stride))
    else {
        return None;
    };
    if w == 0 || h == 0 || s < w {
        return None;
    }
    let len = (h - 1).checked_mul(s)?.checked_add(w)?;
    if len > isize::MAX as usize {
        return None;
    }
    Some((w, h, s))
}

#[cfg(target_feature = "neon")]
const FILTER_HORIZONTAL: u8 = 0;
#[cfg(target_feature = "neon")]
const FILTER_VERTICAL: u8 = 1;
#[cfg(target_feature = "neon")]
const FILTER_GRADIENT: u8 = 2;

/// Applies NEON spatial prediction across `height` rows of `width` bytes at `stride`,
/// advancing pointers only before rows `1..height` so pointers never overshoot the final row.
///
/// # Safety
///
/// Target CPU must support `neon`. For the call's duration:
/// - `width > 0`, `height > 0`, `stride >= width`, and `(height - 1) * stride + width <= isize::MAX`.
/// - `input` lies in a single live allocation of `>= (height - 1) * stride + width` bytes with
///   `width` initialized readable `u8` bytes at each row `r * stride` and no concurrent mutation.
/// - `out` lies in a single live allocation of `>= (height - 1) * stride + width` bytes, writable
///   for `width` bytes at each row `r * stride`, disjoint from `input` and exclusively accessed.
#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn do_filter_neon<const MODE: u8>(
    mut input: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    mut out: *mut u8, // WEBP_RESTRICT
) {
    const {
        assert!(
            MODE == FILTER_HORIZONTAL || MODE == FILTER_VERTICAL || MODE == FILTER_GRADIENT,
            "invalid NEON filter mode"
        );
    }
    dcheck(input, out, width, height, stride);
    if input.is_null() || out.is_null() || ptr::eq(input, out) {
        return;
    }
    let Some((w, h, s)) = validated_filter_dims(width, height, stride) else {
        return;
    };

    // Leftmost pixel is copied directly on row 0; remaining pixels are left-predicted.
    // SAFETY: `w >= 1`, `h >= 1`, and `# Safety` guarantees `input[0]` is initialized/readable.
    let top_left = unsafe { *input };
    // SAFETY: `w >= 1`, `h >= 1`, and `# Safety` guarantees `out[0]` is writable and exclusive.
    unsafe {
        *out = top_left;
    }
    if w > 1 {
        // SAFETY: `w > 1` keeps `input.add(1)` in row 0 (`0..w`, `1 <= isize::MAX`).
        let in_rest = unsafe { input.add(1) };
        // SAFETY: `w > 1` keeps `out.add(1)` in row 0 (`0..w`, `1 <= isize::MAX`).
        let out_rest = unsafe { out.add(1) };
        // SAFETY: `in_rest.offset(-1)` is `input`, `input[0..w]` is initialized/readable,
        // `out[1..w]` is writable and disjoint from `input`, and `1 <= width - 1`.
        unsafe {
            predict_line_left_neon(in_rest, out_rest, width - 1);
        }
    }

    // Advance before each subsequent row so pointers never overshoot the final scanline.
    for _ in 1..h {
        let prev = input;
        // SAFETY: `r < h` and `validated_filter_dims` ensures `r * s < (h - 1) * s + w <= isize::MAX`.
        input = unsafe { input.add(s) };
        // SAFETY: Same bounds proof as `input.add(s)` above for `out`'s single live allocation.
        out = unsafe { out.add(s) };

        if MODE == FILTER_VERTICAL {
            // SAFETY: `prev[0..w]` and `input[0..w]` are initialized/readable, `out[0..w]` is
            // writable and disjoint from `input`'s buffer, and `1 <= width`.
            unsafe {
                predict_line_neon(input, prev, out, width);
            }
            continue;
        }

        // SAFETY: `w >= 1` and `# Safety` guarantees `input[0]` is initialized and readable.
        let cur0 = unsafe { *input };
        // SAFETY: `w >= 1` and `# Safety` guarantees `prev[0]` is initialized and readable.
        let prev0 = unsafe { *prev };
        // SAFETY: `w >= 1` and `# Safety` guarantees `out[0]` is writable and exclusive.
        unsafe {
            *out = cur0.wrapping_sub(prev0);
        }
        if w > 1 {
            // SAFETY: `w > 1` keeps `input.add(1)` in row `r` (`0..w`).
            let in_rest = unsafe { input.add(1) };
            // SAFETY: `w > 1` keeps `out.add(1)` in row `r` (`0..w`).
            let out_rest = unsafe { out.add(1) };
            if MODE == FILTER_HORIZONTAL {
                // SAFETY: `in_rest.offset(-1)` is `input`, `input[0..w]` is initialized/readable,
                // `out[1..w]` is writable and disjoint, and `1 <= width - 1`.
                unsafe {
                    predict_line_left_neon(in_rest, out_rest, width - 1);
                }
            } else {
                // SAFETY: `w > 1` keeps `prev.add(1)` in row `r - 1` (`0..w`).
                let prev_rest = unsafe { prev.add(1) };
                // SAFETY: `in_rest.offset(-1)` is `input`, `prev_rest.offset(-1)` is `prev`,
                // `input[0..w]`/`prev[0..w]` are initialized/readable, `out[1..w]` is writable and
                // disjoint from `input`'s buffer, and `1 <= width - 1`.
                unsafe {
                    gradient_predict_direct_neon(in_rest, prev_rest, out_rest, width - 1);
                }
            }
        }
    }
}

//------------------------------------------------------------------------------
// Horizontal filter.

/// Applies NEON horizontal spatial prediction to `data` into `filtered_data`.
///
/// # Safety
///
/// Same preconditions as [`do_filter_neon`].
#[cfg(target_feature = "neon")]
unsafe fn horizontal_filter_neon(
    data: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    filtered_data: *mut u8, // WEBP_RESTRICT
) {
    // SAFETY: Caller upholds [`do_filter_neon`] preconditions.
    unsafe {
        do_filter_neon::<FILTER_HORIZONTAL>(data, width, height, stride, filtered_data);
    }
}

//------------------------------------------------------------------------------
// Vertical filter.

/// Applies NEON vertical spatial prediction to `data` into `filtered_data`.
///
/// # Safety
///
/// Same preconditions as [`do_filter_neon`].
#[cfg(target_feature = "neon")]
unsafe fn vertical_filter_neon(
    data: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    filtered_data: *mut u8, // WEBP_RESTRICT
) {
    // SAFETY: Caller upholds [`do_filter_neon`] preconditions.
    unsafe {
        do_filter_neon::<FILTER_VERTICAL>(data, width, height, stride, filtered_data);
    }
}

//------------------------------------------------------------------------------
// Gradient filter.

#[cfg(target_feature = "neon")]
#[inline(always)]
fn gradient_predictor_rust(a: u8, b: u8, c: u8) -> u8 {
    let g = a as c_int + b as c_int - c as c_int;
    // clip to 8bit
    (g.clamp(0, 255)) as u8
}

/// Applies gradient prediction over `row[0..length]` using `row[-1..length - 1]` and
/// `top[-1..length]`, storing the residuals into `out[0..length]`.
///
/// # Safety
///
/// Target CPU must support the `neon` feature. If `length > 0`, the caller must ensure that for
/// the duration of this call:
/// - `row` and `top` are non-null, and `row.offset(-1)..row.offset(length as isize)` as well as
///   `top.offset(-1)..top.offset(length as isize)` (`length + 1` bytes each) lie within single
///   live allocations of initialized `u8` bytes valid for reads with no concurrent mutation.
/// - `out` is non-null, valid for writes of `length` bytes within a single live allocation,
///   disjoint from those read ranges, and exclusively accessed by this call.
#[cfg(target_feature = "neon")]
unsafe fn gradient_predict_direct_neon(
    row: *const u8,
    top: *const u8,
    out: *mut u8, // WEBP_RESTRICT
    length: c_int,
) {
    let Ok(len) = usize::try_from(length) else {
        return;
    };
    if len == 0 {
        return;
    }
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len <= c_int::MAX as usize <= isize::MAX as usize`, so
        // `i as isize - 1` is in `-1..isize::MAX` and within `row[-1..len]`'s single allocation.
        let row_left_ptr = unsafe { row.offset(i as isize - 1) };
        // SAFETY: Target CPU supports `neon`, and `# Safety` guarantees `row_left_ptr[0..8]`
        // (`row[i - 1..i + 7]`) is initialized and readable with no concurrent mutation.
        let a = unsafe { vld1_u8(row_left_ptr) };
        // SAFETY: `i + 8 <= len <= c_int::MAX as usize <= isize::MAX as usize`, and `# Safety`
        // guarantees `top[0..len]` lies within a single live allocation.
        let top_ptr = unsafe { top.add(i) };
        // SAFETY: Target CPU supports `neon`, and `# Safety` guarantees `top_ptr[0..8]`
        // (`top[i..i + 8]`) is initialized and readable with no concurrent mutation.
        let b = unsafe { vld1_u8(top_ptr) };
        // SAFETY: Target CPU supports `neon` per `# Safety`.
        let c = unsafe { vreinterpretq_s16_u16(vaddl_u8(a, b)) };
        // SAFETY: `i + 8 <= len <= c_int::MAX as usize <= isize::MAX as usize`, so
        // `i as isize - 1` is in `-1..isize::MAX` and within `top[-1..len]`'s single allocation.
        let top_left_ptr = unsafe { top.offset(i as isize - 1) };
        // SAFETY: Target CPU supports `neon`, and `# Safety` guarantees `top_left_ptr[0..8]`
        // (`top[i - 1..i + 7]`) is initialized and readable with no concurrent mutation.
        let d = unsafe { load_u8_to_s16(top_left_ptr) };
        // SAFETY: Target CPU supports `neon` per `# Safety`.
        let e = unsafe { vqmovun_s16(vsubq_s16(c, d)) };
        // SAFETY: `i + 8 <= len <= c_int::MAX as usize <= isize::MAX as usize`, and `# Safety`
        // guarantees `row[0..len]` lies within a single live allocation.
        let row_ptr = unsafe { row.add(i) };
        // SAFETY: Target CPU supports `neon`, and `# Safety` guarantees `row_ptr[0..8]`
        // (`row[i..i + 8]`) is initialized and readable with no concurrent mutation.
        let f = unsafe { vld1_u8(row_ptr) };
        // SAFETY: `i + 8 <= len <= c_int::MAX as usize <= isize::MAX as usize`, and `# Safety`
        // guarantees `out[0..len]` lies within a single live allocation.
        let out_ptr = unsafe { out.add(i) };
        // SAFETY: Target CPU supports `neon` per `# Safety`.
        let diff = unsafe { vsub_u8(f, e) };
        // SAFETY: Target CPU supports `neon`, and `# Safety` guarantees `out_ptr[0..8]` is
        // valid for unaligned `u8` writes, disjoint from `row`/`top`, and exclusively accessed.
        unsafe { vst1_u8(out_ptr, diff) };
        i += 8;
    }
    while i < len {
        // SAFETY: `i < len <= c_int::MAX as usize <= isize::MAX as usize` and within `row`.
        let row_ptr = unsafe { row.add(i) };
        // SAFETY: `# Safety` guarantees `row[i]` is initialized and readable.
        let r = unsafe { *row_ptr };
        // SAFETY: `i < len <= c_int::MAX as usize <= isize::MAX as usize`, so `i as isize - 1`
        // is within `row[-1..len]`'s single allocation.
        let row_left_ptr = unsafe { row.offset(i as isize - 1) };
        // SAFETY: `# Safety` guarantees `row[i - 1]` is initialized and readable.
        let left = unsafe { *row_left_ptr };
        // SAFETY: `i < len <= c_int::MAX as usize <= isize::MAX as usize` and within `top`.
        let top_ptr = unsafe { top.add(i) };
        // SAFETY: `# Safety` guarantees `top[i]` is initialized and readable.
        let t = unsafe { *top_ptr };
        // SAFETY: `i < len <= c_int::MAX as usize <= isize::MAX as usize`, so `i as isize - 1`
        // is within `top[-1..len]`'s single allocation.
        let top_left_ptr = unsafe { top.offset(i as isize - 1) };
        // SAFETY: `# Safety` guarantees `top[i - 1]` is initialized and readable.
        let tl = unsafe { *top_left_ptr };
        // SAFETY: `i < len <= c_int::MAX as usize <= isize::MAX as usize` and within `out`.
        let out_ptr = unsafe { out.add(i) };
        let pred = gradient_predictor_rust(left, t, tl);
        // SAFETY: `# Safety` guarantees `out[i]` is writable, disjoint, and exclusively accessed.
        unsafe { *out_ptr = r.wrapping_sub(pred) };
        i += 1;
    }
}

/// Applies NEON gradient spatial prediction to `data` into `filtered_data`.
///
/// # Safety
///
/// Same preconditions as [`do_filter_neon`].
#[cfg(target_feature = "neon")]
unsafe fn gradient_filter_neon(
    data: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    filtered_data: *mut u8, // WEBP_RESTRICT
) {
    // SAFETY: Caller upholds [`do_filter_neon`] preconditions.
    unsafe {
        do_filter_neon::<FILTER_GRADIENT>(data, width, height, stride, filtered_data);
    }
}

//------------------------------------------------------------------------------
// Inverse transforms

#[cfg(target_feature = "neon")]
unsafe fn horizontal_unfilter_neon(prev: *const u8, input: *const u8, out: *mut u8, width: c_int) {
    let zero = unsafe { vdupq_n_u8(0) };
    unsafe {
        *out = (*input).wrapping_add(if prev.is_null() { 0 } else { *prev });
    }
    if width <= 1 {
        return;
    }
    let mut last = unsafe { vsetq_lane_u8(*out, zero, 0) };
    let mut i = 1;
    while i + 16 <= width {
        unsafe {
            let a0 = vld1q_u8(input.offset(i as isize));
            let a1 = vaddq_u8(a0, last);
            let a2 = shift_left_n_q!(a1, zero, 1);
            let a2 = vextq_u8(zero, a1, 15);
            let a3 = vaddq_u8(a1, a2);
            let a4 = shift_left_n_q!(a3, zero, 2);
            let a4 = vextq_u8(zero, a3, 14);
            let a5 = vaddq_u8(a3, a4);
            let a6 = shift_left_n_q!(a5, zero, 4);
            let a6 = vextq_u8(zero, a5, 12);
            let a7 = vaddq_u8(a5, a6);
            let a8 = shift_left_n_q!(a7, zero, 8);
            let a8 = vextq_u8(zero, a7, 8);
            let a9 = vaddq_u8(a7, a8);
            vst1q_u8(out.offset(i as isize), a9);
            last = shift_right_n_q::<15>(a9, zero);
        }
        i += 16;
    }
    while i < width {
        unsafe {
            *out.offset(i as isize) =
                (*input.offset(i as isize)).wrapping_add(*out.offset(i as isize - 1));
        }
        i += 1;
    }
}

#[cfg(target_feature = "neon")]
unsafe fn vertical_unfilter_neon(prev: *const u8, input: *const u8, out: *mut u8, width: c_int) {
    if prev.is_null() {
        unsafe { horizontal_unfilter_neon(ptr::null(), input, out, width) };
    } else {
        let mut i = 0;
        debug_assert!(width >= 0);
        while i + 16 <= width {
            unsafe {
                let a = vld1q_u8(input.offset(i as isize));
                let b = vld1q_u8(prev.offset(i as isize));
                let c = vaddq_u8(a, b);
                vst1q_u8(out.offset(i as isize), c);
            }
            i += 16;
        }
        while i < width {
            unsafe {
                *out.offset(i as isize) =
                    (*input.offset(i as isize)).wrapping_add(*prev.offset(i as isize));
            }
            i += 1;
        }
    }
}

/* Not ported to Rust as it's only used if USE_GRADIENT_UNFILTER == 1 which is
 * never the case.

// GradientUnfilter_NEON is correct but slower than the C-version,
// at least on ARM64. For armv7, it's a wash.
// So best is to disable it for now, but keep the idea around...
#if !defined(USE_GRADIENT_UNFILTER)
#define USE_GRADIENT_UNFILTER 0   // ALTERNATE_CODE
#endif

#if (USE_GRADIENT_UNFILTER == 1)
#define GRAD_PROCESS_LANE(L)  do {                                             \
  const uint8x8_t tmp1 = ROTATE_RIGHT_N(pred, 1);  /* rotate predictor in */   \
  const int16x8_t tmp2 = vaddq_s16(BC, U8_TO_S16(tmp1));                       \
  const uint8x8_t delta = vqmovun_s16(tmp2);                                   \
  pred = vadd_u8(D, delta);                                                    \
  out = vext_u8(out, ROTATE_LEFT_N(pred, (L)), 1);                             \
} while (0)

static void GradientPredictInverse_NEON(const uint8_t* const in,
                                        const uint8_t* const top,
                                        uint8_t* const row, int length) {
  if (length > 0) {
    int i;
    uint8x8_t pred = vdup_n_u8(row[-1]);   // left sample
    uint8x8_t out = vdup_n_u8(0);
    for (i = 0; i + 8 <= length; i += 8) {
      const int16x8_t B = LOAD_U8_TO_S16(&top[i + 0]);
      const int16x8_t C = LOAD_U8_TO_S16(&top[i - 1]);
      const int16x8_t BC = vsubq_s16(B, C);  // unclipped gradient basis B - C
      const uint8x8_t D = vld1_u8(&in[i]);   // base input
      GRAD_PROCESS_LANE(0);
      GRAD_PROCESS_LANE(1);
      GRAD_PROCESS_LANE(2);
      GRAD_PROCESS_LANE(3);
      GRAD_PROCESS_LANE(4);
      GRAD_PROCESS_LANE(5);
      GRAD_PROCESS_LANE(6);
      GRAD_PROCESS_LANE(7);
      vst1_u8(&row[i], out);
    }
    for (; i < length; ++i) {
      row[i] = in[i] + GradientPredictor_C(row[i - 1], top[i], top[i - 1]);
    }
  }
}
#undef GRAD_PROCESS_LANE

static void GradientUnfilter_NEON(const uint8_t* prev, const uint8_t* in,
                                  uint8_t* out, int width) {
  if (prev == NULL) {
    HorizontalUnfilter_NEON(NULL, in, out, width);
  } else {
    out[0] = in[0] + prev[0];  // predict from above
    GradientPredictInverse_NEON(in + 1, prev + 1, out + 1, width - 1);
  }
}

#endif   // USE_GRADIENT_UNFILTER
*/

//------------------------------------------------------------------------------
// Entry point

// Original C function was WEBP_TSAN_IGNORE_FUNCTION
#[cfg(target_feature = "neon")]
pub unsafe fn VP8FiltersInitNEON() {
    unsafe {
        WebPUnfilters[WebPFilterType::Horizontal as usize] = Some(horizontal_unfilter_neon);
        WebPUnfilters[WebPFilterType::Vertical as usize] = Some(vertical_unfilter_neon);
        /*
        #if (USE_GRADIENT_UNFILTER == 1)
           WebPUnfilters[WEBP_FILTER_GRADIENT] = GradientUnfilter_NEON;
        #endif
        */

        WebPFilters[WebPFilterType::Horizontal as usize] = Some(horizontal_filter_neon);
        WebPFilters[WebPFilterType::Vertical as usize] = Some(vertical_filter_neon);
        WebPFilters[WebPFilterType::Gradient as usize] = Some(gradient_filter_neon);
    }
}

#[cfg(not(target_feature = "neon"))]
pub unsafe fn VP8FiltersInitNEON() {}

#[cfg(all(test, target_feature = "neon"))]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::mem::MaybeUninit;

    type NeonFilterFn = unsafe fn(*const u8, c_int, c_int, c_int, *mut u8);

    // TODO(b/425837989): Replace with `MaybeUninit::array_assume_init` once stabilized.
    /// Extracts an initialized `[u8; N]` from `buf`.
    ///
    /// # Safety
    ///
    /// Every element of `buf` must be initialized before calling this function.
    unsafe fn assume_init_array<const N: usize>(buf: [MaybeUninit<u8>; N]) -> [u8; N] {
        // SAFETY: Caller guarantees every element of `buf` is initialized.
        buf.map(|b| unsafe { b.assume_init() })
    }

    #[gtest]
    fn validated_filter_dims_rejects_invalid_and_overflow() {
        expect_eq!(validated_filter_dims(0, 1, 1), None);
        expect_eq!(validated_filter_dims(-1, 1, 1), None);
        expect_eq!(validated_filter_dims(1, 0, 1), None);
        expect_eq!(validated_filter_dims(1, -1, 1), None);
        expect_eq!(validated_filter_dims(4, 2, 3), None);
        expect_eq!(validated_filter_dims(c_int::MAX, 1, c_int::MAX - 1), None);
        expect_eq!(
            validated_filter_dims(c_int::MAX, 1, c_int::MAX),
            Some((c_int::MAX as usize, 1, c_int::MAX as usize))
        );
        #[cfg(target_pointer_width = "32")]
        expect_eq!(validated_filter_dims(1, 65536, 65536), None);
        #[cfg(target_pointer_width = "64")]
        expect_eq!(validated_filter_dims(1, 65536, 65536), Some((1, 65536, 65536)));
        expect_eq!(validated_filter_dims(1, 1, 16), Some((1, 1, 16)));
        expect_eq!(validated_filter_dims(4, 3, 6), Some((4, 3, 6)));
    }

    #[gtest]
    fn neon_line_helpers_noop_safely_for_non_positive_length() {
        let mut byte = [42u8];
        for len in [0, -1] {
            // SAFETY: `len <= 0`, so `predict_line_neon`, `predict_line_left_neon`, and
            // `gradient_predict_direct_neon` return early without dereferencing pointers.
            unsafe {
                predict_line_neon(ptr::null(), ptr::null(), ptr::null_mut(), len);
                predict_line_left_neon(byte.as_ptr(), byte.as_mut_ptr(), len);
                predict_line_left_neon(ptr::null(), ptr::null_mut(), len);
                gradient_predict_direct_neon(ptr::null(), ptr::null(), ptr::null_mut(), len);
            }
        }
        expect_eq!(byte, [42u8]);
    }

    #[gtest]
    fn neon_filters_handle_1x1_1x3_and_minimal_last_row_without_stride_overshoot() {
        const PAD: u8 = 0xAA;
        let input_1x1 = [77u8];
        let input_1x3 = [10u8, PAD, PAD, PAD, 20, PAD, PAD, PAD, 35];
        let input_4x3 = [10, 11, 13, 16, PAD, PAD, 20, 22, 25, 29, PAD, PAD, 35, 38, 42, 47];

        for (filter_fn, expected_1x3, expected_4x3) in [
            (
                horizontal_filter_neon as NeonFilterFn,
                [10, PAD, PAD, PAD, 10, PAD, PAD, PAD, 15],
                [10, 1, 2, 3, PAD, PAD, 10, 2, 3, 4, PAD, PAD, 15, 3, 4, 5],
            ),
            (
                vertical_filter_neon as NeonFilterFn,
                [10, PAD, PAD, PAD, 10, PAD, PAD, PAD, 15],
                [10, 1, 2, 3, PAD, PAD, 10, 11, 12, 13, PAD, PAD, 15, 16, 17, 18],
            ),
            (
                gradient_filter_neon as NeonFilterFn,
                [10, PAD, PAD, PAD, 10, PAD, PAD, PAD, 15],
                [10, 1, 2, 3, PAD, PAD, 10, 1, 1, 1, PAD, PAD, 15, 1, 1, 1],
            ),
        ] {
            let mut out_1x1 = [MaybeUninit::<u8>::uninit(); 1];
            // SAFETY: `input_1x1` and `out_1x1` are disjoint 1-byte buffers (`(1-1)*16+1 = 1`).
            unsafe { filter_fn(input_1x1.as_ptr(), 1, 1, 16, out_1x1.as_mut_ptr().cast()) };
            // SAFETY: `filter_fn` wrote `out_1x1[0]`.
            expect_eq!(unsafe { assume_init_array(out_1x1) }, [77]);

            let mut out_1x3 = [MaybeUninit::new(PAD); 9];
            // SAFETY: `input_1x3` and `out_1x3` are disjoint 9-byte buffers (`(3-1)*4+1 = 9`).
            unsafe { filter_fn(input_1x3.as_ptr(), 1, 3, 4, out_1x3.as_mut_ptr().cast()) };
            // SAFETY: Every element of `out_1x3` is initialized with `PAD` or written by `filter_fn`.
            expect_eq!(unsafe { assume_init_array(out_1x3) }, expected_1x3);

            let mut out_4x3 = [MaybeUninit::new(PAD); 16];
            // SAFETY: `input_4x3` and `out_4x3` are disjoint 16-byte buffers (`(3-1)*6+4 = 16`).
            unsafe { filter_fn(input_4x3.as_ptr(), 4, 3, 6, out_4x3.as_mut_ptr().cast()) };
            // SAFETY: Every element of `out_4x3` is initialized with `PAD` or written by `filter_fn`.
            expect_eq!(unsafe { assume_init_array(out_4x3) }, expected_4x3);
        }
    }

    #[gtest]
    fn neon_filters_exercise_simd_lanes_and_minimal_last_row() {
        const WIDTH: usize = 35;
        const HEIGHT: usize = 3;
        const STRIDE: usize = 40;
        const BUF_LEN: usize = (HEIGHT - 1) * STRIDE + WIDTH;
        const PAD: u8 = 0xAA;

        let mut input = [PAD; BUF_LEN];
        for (r, row) in input.chunks_mut(STRIDE).enumerate() {
            for (c, px) in row[..WIDTH].iter_mut().enumerate() {
                *px = ((r * 37 + c * 5 + (c * c) % 13) & 0xff) as u8;
            }
        }

        let cases: [(NeonFilterFn, fn(u8, u8, u8) -> u8); 3] = [
            (horizontal_filter_neon, |left, _, _| left),
            (vertical_filter_neon, |_, top, _| top),
            (gradient_filter_neon, gradient_predictor_rust),
        ];
        for (filter_fn, pred_fn) in cases {
            let mut expected = [PAD; BUF_LEN];
            expected[0] = input[0];
            for (dst, (&px, &left)) in
                expected[1..WIDTH].iter_mut().zip(input[1..WIDTH].iter().zip(&input[..WIDTH - 1]))
            {
                *dst = px.wrapping_sub(left);
            }
            for (r, out_row) in expected.chunks_mut(STRIDE).enumerate().skip(1) {
                let (prev, cur) = (&input[(r - 1) * STRIDE..], &input[r * STRIDE..]);
                out_row[0] = cur[0].wrapping_sub(prev[0]);
                for (dst, ((&px, &left), (&top, &tl))) in out_row[1..WIDTH].iter_mut().zip(
                    cur[1..WIDTH]
                        .iter()
                        .zip(&cur[..WIDTH - 1])
                        .zip(prev[1..WIDTH].iter().zip(&prev[..WIDTH - 1])),
                ) {
                    *dst = px.wrapping_sub(pred_fn(left, top, tl));
                }
            }

            let mut out = [MaybeUninit::new(PAD); BUF_LEN];
            // SAFETY: `input` and `out` are disjoint `BUF_LEN`-byte arrays (`(H - 1) * S + W`).
            unsafe {
                filter_fn(
                    input.as_ptr(),
                    WIDTH as c_int,
                    HEIGHT as c_int,
                    STRIDE as c_int,
                    out.as_mut_ptr().cast(),
                );
            }
            // SAFETY: Every element of `out` is initialized with `PAD` or written by `filter_fn`.
            expect_eq!(unsafe { assume_init_array(out) }, expected);
        }
    }

    #[gtest]
    fn neon_filter_wrappers_allow_uninitialized_inter_row_padding() {
        let mut padded_in = [MaybeUninit::<u8>::uninit(); 10];
        for (slot, &b) in padded_in[..4].iter_mut().zip(&[10u8, 11, 13, 16]) {
            slot.write(b);
        }
        for (slot, &b) in padded_in[6..10].iter_mut().zip(&[20u8, 22, 25, 29]) {
            slot.write(b);
        }

        for (filter_fn, expected_row1) in [
            (horizontal_filter_neon as NeonFilterFn, [10u8, 2, 3, 4]),
            (vertical_filter_neon as NeonFilterFn, [10u8, 11, 12, 13]),
            (gradient_filter_neon as NeonFilterFn, [10u8, 1, 1, 1]),
        ] {
            let mut out = [MaybeUninit::<u8>::uninit(); 10];
            // SAFETY: Rows `0..2` (`[0..4]` and `[6..10]`) of `padded_in` are initialized, `out`
            // has length `10 = (2 - 1) * 6 + 4`, and `padded_in` and `out` are disjoint.
            unsafe {
                filter_fn(padded_in.as_ptr().cast::<u8>(), 4, 2, 6, out.as_mut_ptr().cast::<u8>());
            }
            // SAFETY: `filter_fn` wrote `[0..4]` and `[6..10]` of `out`.
            let row0 = unsafe { assume_init_array([out[0], out[1], out[2], out[3]]) };
            // SAFETY: `filter_fn` wrote `[6..10]` of `out`.
            let row1 = unsafe { assume_init_array([out[6], out[7], out[8], out[9]]) };
            expect_eq!(row0, [10, 1, 2, 3]);
            expect_eq!(row1, expected_row1);
        }
    }
}
