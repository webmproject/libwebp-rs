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

#[cfg(target_feature = "neon")]
unsafe fn predict_line_neon(
    src: *const u8,
    pred: *const u8,
    dst: *mut u8, // WEBP_RESTRICT
    length: c_int,
) {
    unsafe {
        let mut i = 0;
        debug_assert!(length >= 0);
        while i + 16 <= length {
            let a = vld1q_u8(src.offset(i as isize));
            let b = vld1q_u8(pred.offset(i as isize));
            let c = vsubq_u8(a, b);
            vst1q_u8(dst.offset(i as isize), c);
            i += 16;
        }
        while i < length {
            *dst.offset(i as isize) =
                (*src.offset(i as isize)).wrapping_sub(*pred.offset(i as isize));
            i += 1;
        }
    }
}

/// Special case for left-based prediction (when preds==dst-1 or preds==src-1).
#[cfg(target_feature = "neon")]
unsafe fn predict_line_left_neon(
    src: *const u8, // WEBP_RESTRICT
    dst: *mut u8,   // WEBP_RESTRICT
    length: c_int,
) {
    unsafe {
        predict_line_neon(src, src.offset(-1), dst, length);
    }
}

//------------------------------------------------------------------------------
// Horizontal filter.

#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn do_horizontal_filter_neon(
    mut input: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    mut out: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        dcheck(input, out, width, height, stride);

        // Leftmost pixel is the same as input for topmost scanline.
        *out = *input;
        predict_line_left_neon(input.add(1), out.add(1), width - 1);
        input = input.add(stride as usize);
        out = out.add(stride as usize);

        // Filter line-by-line.
        for _ in 1..height {
            // Leftmost pixel is predicted from above.
            *out = (*input).wrapping_sub(*input.offset(-(stride as isize)));
            predict_line_left_neon(input.add(1), out.add(1), width - 1);
            input = input.add(stride as usize);
            out = out.add(stride as usize);
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn horizontal_filter_neon(
    data: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    filtered_data: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        do_horizontal_filter_neon(data, width, height, stride, filtered_data);
    }
}

//------------------------------------------------------------------------------
// Vertical filter.

#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn do_vertical_filter_neon(
    mut input: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    mut out: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        dcheck(input, out, width, height, stride);

        // Very first top-left pixel is copied.
        *out = *input;
        // Rest of top scan-line is left-predicted.
        predict_line_left_neon(input.add(1), out.add(1), width - 1);
        input = input.add(stride as usize);
        out = out.add(stride as usize);

        // Filter line-by-line.
        for _ in 1..height {
            predict_line_neon(input, input.offset(-(stride as isize)), out, width);
            input = input.add(stride as usize);
            out = out.add(stride as usize);
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn vertical_filter_neon(
    data: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    filtered_data: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        do_vertical_filter_neon(data, width, height, stride, filtered_data);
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

#[cfg(target_feature = "neon")]
unsafe fn gradient_predict_direct_neon(
    row: *const u8,
    top: *const u8,
    out: *mut u8, // WEBP_RESTRICT
    length: c_int,
) {
    unsafe {
        let mut i = 0;
        while i + 8 <= length {
            let a = vld1_u8(row.offset(i as isize - 1));
            let b = vld1_u8(top.offset(i as isize));
            let c = vreinterpretq_s16_u16(vaddl_u8(a, b));
            let d = load_u8_to_s16(top.offset(i as isize - 1));
            let e = vqmovun_s16(vsubq_s16(c, d));
            let f = vld1_u8(row.offset(i as isize));
            vst1_u8(out.offset(i as isize), vsub_u8(f, e));
            i += 8;
        }
        while i < length {
            *out.offset(i as isize) =
                (*row.offset(i as isize)).wrapping_sub(gradient_predictor_rust(
                    *row.offset(i as isize - 1),
                    *top.offset(i as isize),
                    *top.offset(i as isize - 1),
                ));
            i += 1;
        }
    }
}

#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn do_gradient_filter_neon(
    mut input: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    mut out: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        dcheck(input, out, width, height, stride);

        // left prediction for top scan-line
        *out = *input;
        predict_line_left_neon(input.add(1), out.add(1), width - 1);
        input = input.add(stride as usize);
        out = out.add(stride as usize);

        // Filter line-by-line.
        for _ in 1..height {
            *out = (*input).wrapping_sub(*input.offset(-(stride as isize)));
            gradient_predict_direct_neon(
                input.add(1),
                input.add(1).offset(-(stride as isize)),
                out.add(1),
                width - 1,
            );
            input = input.add(stride as usize);
            out = out.add(stride as usize);
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn gradient_filter_neon(
    data: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    filtered_data: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        do_gradient_filter_neon(data, width, height, stride, filtered_data);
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
