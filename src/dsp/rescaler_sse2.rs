// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE2 Rescaling functions

use crate::dsp::{
    WebPRescalerExportRowExpand, WebPRescalerExportRowShrink, WebPRescalerImportRowExpand,
    WebPRescalerImportRowExpand_C, WebPRescalerImportRowShrink, WebPRescalerImportRowShrink_C,
};
use crate::utils::{
    webp_int32_to_mem, webp_mem_to_i32, webp_rescaler_frac, webp_rescaler_input_done,
    webp_rescaler_output_done, RescalerT, WebPRescaler, WEBP_RESCALER_ONE, WEBP_RESCALER_RFIX,
};
use libc::c_int;
#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
use std::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_add_epi64, _mm_and_si128, _mm_cvtsi128_si32, _mm_cvtsi32_si128,
    _mm_insert_epi16, _mm_loadl_epi64, _mm_loadu_si128, _mm_madd_epi16, _mm_mul_epu32,
    _mm_mulhi_epu16, _mm_mullo_epi16, _mm_or_si128, _mm_packs_epi32, _mm_packus_epi16,
    _mm_set1_epi16, _mm_set1_epi32, _mm_set_epi32, _mm_setzero_si128, _mm_shuffle_epi32,
    _mm_slli_epi64, _mm_srli_epi64, _mm_srli_si128, _mm_storel_epi64, _mm_storeu_si128,
    _mm_sub_epi32, _mm_sub_epi64, _mm_unpacklo_epi16, _mm_unpacklo_epi32, _mm_unpacklo_epi8,
};
use std::mem::{size_of, size_of_val};

//------------------------------------------------------------------------------
// Implementations of critical functions ImportRow / ExportRow

#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
const ROUNDER: u64 = WEBP_RESCALER_ONE >> 1;

#[inline(always)]
#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
fn mult_fix(x: u32, y: u32) -> u64 {
    ((x as u64 * y as u64 + ROUNDER) >> WEBP_RESCALER_RFIX) as u64
}

#[inline(always)]
#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
fn mult_fix_floor(x: u32, y: u32) -> u64 {
    (x as u64 * y as u64) >> WEBP_RESCALER_RFIX
}

/// input: 8 bytes ABCDEFGH -> output: A0E0B0F0C0G0D0H0
#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
unsafe fn load_two_pixels_sse2(src: *const u8, out: &mut __m128i) {
    unsafe {
        let zero = _mm_setzero_si128();
        let a = _mm_loadl_epi64(src.cast()); // ABCDEFGH
        let b = _mm_unpacklo_epi8(a, zero); // A0B0C0D0E0F0G0H0
        let c = _mm_srli_si128(b, 8); // E0F0G0H0
        *out = _mm_unpacklo_epi16(b, c);
    }
}

/// input: 8 bytes ABCDEFGH -> output: A0B0C0D0E0F0G0H0
#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
unsafe fn load_eight_pixels_sse2(src: *const u8, out: &mut __m128i) {
    unsafe {
        let zero = _mm_setzero_si128();
        let a = _mm_loadl_epi64(src.cast()); // ABCDEFGH
        *out = _mm_unpacklo_epi8(a, zero);
    }
}

#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
unsafe fn rescaler_import_row_expand_sse2(
    wrk: *mut WebPRescaler, // WEBP_RESTRICT
    mut src: *const u8,     // WEBP_RESTRICT
) {
    unsafe {
        let mut frow = (*wrk).frow;
        let frow_end = frow.add((*wrk).dst_width as usize * (*wrk).num_channels as usize);
        let x_add = (*wrk).x_add;
        let mut accum = x_add;
        let mut cur_pixels = _mm_setzero_si128();

        // SSE2 implementation only works with 16b signed arithmetic at max.
        if (*wrk).src_width < 8 || accum >= (1 << 15) {
            WebPRescalerImportRowExpand_C(wrk, src);
            return;
        }

        debug_assert!(!webp_rescaler_input_done(wrk));
        debug_assert!((*wrk).x_expand != 0);
        if (*wrk).num_channels == 4 {
            load_two_pixels_sse2(src, &mut cur_pixels);
            src = src.add(4);
            loop {
                let mult = _mm_set1_epi32(((x_add - accum) << 16) | accum);
                let out = _mm_madd_epi16(cur_pixels, mult);
                _mm_storeu_si128(frow.cast(), out);
                frow = frow.add(4);
                if (frow >= frow_end) {
                    break;
                }
                accum -= (*wrk).x_sub;
                if accum < 0 {
                    load_two_pixels_sse2(src, &mut cur_pixels);
                    src = src.add(4);
                    accum += x_add;
                }
            }
        } else {
            let src_limit = src.add((*wrk).src_width as usize - 8);
            load_eight_pixels_sse2(src, &mut cur_pixels);
            src = src.add(7);
            let mut left = 7;
            loop {
                let mult = _mm_cvtsi32_si128(((x_add - accum) << 16) | accum);
                let out = _mm_madd_epi16(cur_pixels, mult);
                debug_assert!(size_of_val(&*frow) == size_of::<u32>());
                webp_int32_to_mem(frow.cast(), _mm_cvtsi128_si32(out));
                frow = frow.add(1);
                if frow >= frow_end {
                    break;
                }
                accum -= (*wrk).x_sub;
                if accum < 0 {
                    left -= 1;
                    if left != 0 {
                        cur_pixels = _mm_srli_si128(cur_pixels, 2);
                    } else if src <= src_limit {
                        load_eight_pixels_sse2(src, &mut cur_pixels);
                        src = src.add(7);
                        left = 7;
                    } else {
                        // tail
                        cur_pixels = _mm_srli_si128(cur_pixels, 2);
                        cur_pixels = _mm_insert_epi16(cur_pixels, *src.add(1) as c_int, 1);
                        src = src.add(1);
                        left = 1;
                    }
                    accum += x_add;
                }
            }
        }
        debug_assert!(accum == 0);
    }
}

#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
unsafe fn rescaler_import_row_shrink_sse2(
    wrk: *mut WebPRescaler, // WEBP_RESTRICT
    mut src: *const u8,     // WEBP_RESTRICT
) {
    unsafe {
        let x_sub = (*wrk).x_sub;
        let mut accum = 0;
        let zero = _mm_setzero_si128();
        let mult0 = _mm_set1_epi16(x_sub as i16);
        let mult1 = _mm_set1_epi32((*wrk).fx_scale as c_int);
        let rounder = _mm_set_epi32(0, ROUNDER as c_int, 0, ROUNDER as c_int);
        let mut sum = zero;
        let mut frow = (*wrk).frow;
        let frow_end = (*wrk).frow.add(4 * (*wrk).dst_width as usize);

        if (*wrk).num_channels != 4 || (*wrk).x_add > (x_sub << 7) {
            WebPRescalerImportRowShrink_C(wrk, src);
            return;
        }
        debug_assert!(!webp_rescaler_input_done(wrk));
        debug_assert!((*wrk).x_expand == 0);

        while frow < frow_end {
            let mut base = zero;
            accum += (*wrk).x_add;
            while accum > 0 {
                let a = _mm_cvtsi32_si128(webp_mem_to_i32(src));
                src = src.add(4);
                base = _mm_unpacklo_epi8(a, zero);
                // To avoid overflow, we need: base * x_add / x_sub < 32768
                // => x_add < x_sub << 7. That's a 1/128 reduction ratio limit.
                sum = _mm_add_epi16(sum, base);
                accum -= x_sub;
            }
            {
                // Emit next horizontal pixel.
                let mult = _mm_set1_epi16(-accum as i16);
                let frac0 = _mm_mullo_epi16(base, mult); // 16b x 16b -> 32b
                let frac1 = _mm_mulhi_epu16(base, mult);
                let frac = _mm_unpacklo_epi16(frac0, frac1); // frac is 32b
                let a0 = _mm_mullo_epi16(sum, mult0);
                let a1 = _mm_mulhi_epu16(sum, mult0);
                let b0 = _mm_unpacklo_epi16(a0, a1); // sum * x_sub
                let frow_out = _mm_sub_epi32(b0, frac); // sum * x_sub - frac
                let d0 = _mm_srli_epi64(frac, 32);
                let d1 = _mm_mul_epu32(frac, mult1); // 32b x 16b -> 64b
                let d2 = _mm_mul_epu32(d0, mult1);
                let e1 = _mm_add_epi64(d1, rounder);
                let e2 = _mm_add_epi64(d2, rounder);
                let f1 = _mm_shuffle_epi32(e1, 1 | (3 << 2));
                let f2 = _mm_shuffle_epi32(e2, 1 | (3 << 2));
                let g = _mm_unpacklo_epi32(f1, f2);
                sum = _mm_packs_epi32(g, zero);
                _mm_storeu_si128(frow.cast(), frow_out);
            }
            frow = frow.add(4);
        }
        debug_assert!(accum == 0);
    }
}

//------------------------------------------------------------------------------
// Row export

/// load *src as epi64, multiply by mult and store result in [out0 ... out3]
#[inline(always)]
#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
unsafe fn load_dispatch_and_mult_sse2(
    src: *const RescalerT, // WEBP_RESTRICT
    mult: Option<&__m128i>,
    out0: &mut __m128i,
    out1: &mut __m128i,
    out2: &mut __m128i,
    out3: &mut __m128i,
) {
    unsafe {
        let a0 = _mm_loadu_si128(src.add(0).cast());
        let a1 = _mm_loadu_si128(src.add(4).cast());
        let a2 = _mm_srli_epi64(a0, 32);
        let a3 = _mm_srli_epi64(a1, 32);
        if let Some(mult) = mult {
            *out0 = _mm_mul_epu32(a0, *mult);
            *out1 = _mm_mul_epu32(a1, *mult);
            *out2 = _mm_mul_epu32(a2, *mult);
            *out3 = _mm_mul_epu32(a3, *mult);
        } else {
            *out0 = a0;
            *out1 = a1;
            *out2 = a2;
            *out3 = a3;
        }
    }
}

#[inline(always)]
#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
unsafe fn process_row_sse2(
    a0: &__m128i,
    a1: &__m128i,
    a2: &__m128i,
    a3: &__m128i,
    mult: &__m128i,
    dst: *mut u8,
) {
    unsafe {
        let rounder = _mm_set_epi32(0, ROUNDER as c_int, 0, ROUNDER as c_int);
        let mask = _mm_set_epi32(!0, 0, !0, 0);
        let b0 = _mm_mul_epu32(*a0, *mult);
        let b1 = _mm_mul_epu32(*a1, *mult);
        let b2 = _mm_mul_epu32(*a2, *mult);
        let b3 = _mm_mul_epu32(*a3, *mult);
        let c0 = _mm_add_epi64(b0, rounder);
        let c1 = _mm_add_epi64(b1, rounder);
        let c2 = _mm_add_epi64(b2, rounder);
        let c3 = _mm_add_epi64(b3, rounder);
        let d0 = _mm_srli_epi64(c0, WEBP_RESCALER_RFIX as c_int);
        let d1 = _mm_srli_epi64(c1, WEBP_RESCALER_RFIX as c_int);
        let (d2, d3) = if WEBP_RESCALER_RFIX < 32 {
            (
                _mm_and_si128(_mm_slli_epi64(c2, 32 - WEBP_RESCALER_RFIX as c_int), mask),
                _mm_and_si128(_mm_slli_epi64(c3, 32 - WEBP_RESCALER_RFIX as c_int), mask),
            )
        } else {
            (_mm_and_si128(c2, mask), _mm_and_si128(c3, mask))
        };
        let e0 = _mm_or_si128(d0, d2);
        let e1 = _mm_or_si128(d1, d3);
        let f = _mm_packs_epi32(e0, e1);
        let g = _mm_packus_epi16(f, f);
        _mm_storel_epi64(dst.cast(), g);
    }
}

#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
unsafe fn rescaler_export_row_expand_sse2(wrk: *mut WebPRescaler) {
    unsafe {
        let dst = (*wrk).dst;
        let irow = (*wrk).irow;
        let x_out_max = (*wrk).dst_width * (*wrk).num_channels;
        let frow = (*wrk).frow;
        let mult = _mm_set_epi32(0, (*wrk).fy_scale as c_int, 0, (*wrk).fy_scale as c_int);

        debug_assert!(!webp_rescaler_output_done(wrk));
        debug_assert!((*wrk).y_accum <= 0 && (*wrk).y_sub + (*wrk).y_accum >= 0);
        debug_assert!((*wrk).y_expand != 0);
        if (*wrk).y_accum == 0 {
            let mut x_out = 0;
            while x_out + 8 <= x_out_max {
                let (mut a0, mut a1, mut a2, mut a3) = (
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                );
                load_dispatch_and_mult_sse2(
                    frow.add(x_out as usize),
                    None,
                    &mut a0,
                    &mut a1,
                    &mut a2,
                    &mut a3,
                );
                process_row_sse2(&a0, &a1, &a2, &a3, &mult, dst.add(x_out as usize));
                x_out += 8;
            }
            while x_out < x_out_max {
                let j = *frow.add(x_out as usize);
                let v = mult_fix(j, (*wrk).fy_scale) as c_int;
                *dst.add(x_out as usize) = if (v > 255) { 255 } else { v as u8 };
                x_out += 1;
            }
        } else {
            let b = webp_rescaler_frac(-(*wrk).y_accum as u32, (*wrk).y_sub as u32);
            let a = (WEBP_RESCALER_ONE - b as u64) as u32;
            let m_a = _mm_set_epi32(0, a as c_int, 0, a as c_int);
            let m_b = _mm_set_epi32(0, b as c_int, 0, b as c_int);
            let rounder = _mm_set_epi32(0, ROUNDER as c_int, 0, ROUNDER as c_int);
            let mut x_out = 0;
            while x_out + 8 <= x_out_max {
                let (mut a0, mut a1, mut a2, mut a3, mut b0, mut b1, mut b2, mut b3) = (
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                );
                load_dispatch_and_mult_sse2(
                    frow.add(x_out as usize),
                    Some(&m_a),
                    &mut a0,
                    &mut a1,
                    &mut a2,
                    &mut a3,
                );
                load_dispatch_and_mult_sse2(
                    irow.add(x_out as usize),
                    Some(&m_b),
                    &mut b0,
                    &mut b1,
                    &mut b2,
                    &mut b3,
                );
                {
                    let c0 = _mm_add_epi64(a0, b0);
                    let c1 = _mm_add_epi64(a1, b1);
                    let c2 = _mm_add_epi64(a2, b2);
                    let c3 = _mm_add_epi64(a3, b3);
                    let d0 = _mm_add_epi64(c0, rounder);
                    let d1 = _mm_add_epi64(c1, rounder);
                    let d2 = _mm_add_epi64(c2, rounder);
                    let d3 = _mm_add_epi64(c3, rounder);
                    let e0 = _mm_srli_epi64(d0, WEBP_RESCALER_RFIX as c_int);
                    let e1 = _mm_srli_epi64(d1, WEBP_RESCALER_RFIX as c_int);
                    let e2 = _mm_srli_epi64(d2, WEBP_RESCALER_RFIX as c_int);
                    let e3 = _mm_srli_epi64(d3, WEBP_RESCALER_RFIX as c_int);
                    process_row_sse2(&e0, &e1, &e2, &e3, &mult, dst.add(x_out as usize));
                }
                x_out += 8;
            }
            while x_out < x_out_max {
                let i = a as u64 * *frow.add(x_out as usize) as u64
                    + b as u64 * *irow.add(x_out as usize) as u64;
                let j = ((i + ROUNDER) >> WEBP_RESCALER_RFIX) as u32;
                let v = mult_fix(j, (*wrk).fy_scale) as c_int;
                *dst.add(x_out as usize) = if (v > 255) { 255 } else { v as u8 };
                x_out += 1;
            }
        }
    }
}

#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
unsafe fn rescaler_export_row_shrink_sse2(wrk: *mut WebPRescaler) {
    unsafe {
        let dst = (*wrk).dst;
        let irow = (*wrk).irow;
        let x_out_max = (*wrk).dst_width * (*wrk).num_channels;
        let frow = (*wrk).frow;
        let yscale = (*wrk).fy_scale.wrapping_mul((-(*wrk).y_accum) as u32);
        debug_assert!(!webp_rescaler_output_done(wrk));
        debug_assert!((*wrk).y_accum <= 0);
        debug_assert!((*wrk).y_expand == 0);
        if yscale != 0 {
            let scale_xy = (*wrk).fxy_scale;
            let mult_xy = _mm_set_epi32(0, scale_xy as c_int, 0, scale_xy as c_int);
            let mult_y = _mm_set_epi32(0, yscale as c_int, 0, yscale as c_int);
            let mut x_out = 0;
            while x_out + 8 <= x_out_max {
                let (mut a0, mut a1, mut a2, mut a3, mut b0, mut b1, mut b2, mut b3) = (
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                );
                load_dispatch_and_mult_sse2(
                    irow.add(x_out as usize),
                    None,
                    &mut a0,
                    &mut a1,
                    &mut a2,
                    &mut a3,
                );
                load_dispatch_and_mult_sse2(
                    frow.add(x_out as usize),
                    Some(&mult_y),
                    &mut b0,
                    &mut b1,
                    &mut b2,
                    &mut b3,
                );
                {
                    let d0 = _mm_srli_epi64(b0, WEBP_RESCALER_RFIX as c_int); // = frac
                    let d1 = _mm_srli_epi64(b1, WEBP_RESCALER_RFIX as c_int);
                    let d2 = _mm_srli_epi64(b2, WEBP_RESCALER_RFIX as c_int);
                    let d3 = _mm_srli_epi64(b3, WEBP_RESCALER_RFIX as c_int);
                    let e0 = _mm_sub_epi64(a0, d0); // irow[x] - frac
                    let e1 = _mm_sub_epi64(a1, d1);
                    let e2 = _mm_sub_epi64(a2, d2);
                    let e3 = _mm_sub_epi64(a3, d3);
                    let f2 = _mm_slli_epi64(d2, 32);
                    let f3 = _mm_slli_epi64(d3, 32);
                    let g0 = _mm_or_si128(d0, f2);
                    let g1 = _mm_or_si128(d1, f3);
                    _mm_storeu_si128(irow.add(x_out as usize + 0).cast(), g0);
                    _mm_storeu_si128(irow.add(x_out as usize + 4).cast(), g1);
                    process_row_sse2(&e0, &e1, &e2, &e3, &mult_xy, dst.add(x_out as usize));
                }
                x_out += 8;
            }
            while x_out < x_out_max {
                let frac = mult_fix_floor(*frow.add(x_out as usize), yscale) as c_int;
                let v = mult_fix(
                    (*irow.add(x_out as usize)).wrapping_sub(frac as u32),
                    (*wrk).fxy_scale,
                ) as c_int;
                *dst.add(x_out as usize) = if (v > 255) { 255 } else { v as u8 };
                *irow.add(x_out as usize) = frac as u32; // new fractional start
                x_out += 1;
            }
        } else {
            let scale = (*wrk).fxy_scale;
            let mult = _mm_set_epi32(0, scale as c_int, 0, scale as c_int);
            let zero = _mm_setzero_si128();
            let mut x_out = 0;
            while x_out + 8 <= x_out_max {
                let (mut a0, mut a1, mut a2, mut a3) = (
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                    _mm_setzero_si128(),
                );
                load_dispatch_and_mult_sse2(
                    irow.add(x_out as usize),
                    None,
                    &mut a0,
                    &mut a1,
                    &mut a2,
                    &mut a3,
                );
                _mm_storeu_si128(irow.add(x_out as usize + 0).cast(), zero);
                _mm_storeu_si128(irow.add(x_out as usize + 4).cast(), zero);
                process_row_sse2(&a0, &a1, &a2, &a3, &mult, dst.add(x_out as usize));
                x_out += 8;
            }
            while x_out < x_out_max {
                let v = mult_fix(*irow.add(x_out as usize), scale as u32) as c_int;
                *dst.add(x_out as usize) = if (v > 255) { 255 } else { v as u8 };
                *irow.add(x_out as usize) = 0;
                x_out += 1;
            }
        }
    }
}

//------------------------------------------------------------------------------

#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
pub unsafe fn WebPRescalerDspInitSSE2() {
    unsafe {
        WebPRescalerImportRowExpand = Some(rescaler_import_row_expand_sse2);
        WebPRescalerImportRowShrink = Some(rescaler_import_row_shrink_sse2);
        WebPRescalerExportRowExpand = Some(rescaler_export_row_expand_sse2);
        WebPRescalerExportRowShrink = Some(rescaler_export_row_shrink_sse2);
    }
}

#[cfg(not(all(target_feature = "sse2", not(feature = "webp_reduce_size"))))]
pub fn WebPRescalerDspInitSSE2() {}

#[cfg(test)]
#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
mod tests {
    use super::*;
    use crate::utils::{RescalerT, WebPRescaler, WEBP_RESCALER_ONE};
    use googletest::prelude::*;

    struct TestRescaler {
        rescaler: WebPRescaler,
        // Keep buffers alive
        dst_buf: Vec<u8>,
        work_buf: Vec<RescalerT>,
    }

    impl TestRescaler {
        fn new(
            src_width: c_int,
            src_height: c_int,
            dst_width: c_int,
            dst_height: c_int,
            num_channels: c_int,
            x_expand: c_int,
            y_expand: c_int,
        ) -> Self {
            let dst_stride = dst_width * num_channels;
            let mut dst_buf = vec![0u8; (dst_height * dst_stride) as usize];
            let work_size = (2 * dst_width * num_channels) as usize;
            let mut work_buf = vec![0 as RescalerT; work_size];

            let rescaler = WebPRescaler {
                x_expand,
                y_expand,
                use_64bit: 0,
                num_channels,
                fx_scale: 0,
                fy_scale: 0,
                fxy_scale: 0,
                y_accum: 0,
                y_add: 0,
                y_sub: 0,
                x_add: 0,
                x_sub: 0,
                src_width,
                src_height,
                dst_width,
                dst_height,
                src_y: 0,
                dst_y: 0,
                dst: dst_buf.as_mut_ptr(),
                dst_stride,
                irow: work_buf.as_mut_ptr(),
                frow: unsafe { work_buf.as_mut_ptr().add((dst_width * num_channels) as usize) },
                irow64: std::ptr::null_mut(),
            };

            Self { rescaler, dst_buf, work_buf }
        }
    }

    #[gtest]
    fn test_vp8_rescaler_dsp_init_sse2() -> Result<()> {
        unsafe {
            WebPRescalerDspInitSSE2();
            verify_true!(WebPRescalerImportRowExpand == Some(rescaler_import_row_expand_sse2))?;
            verify_true!(WebPRescalerImportRowShrink == Some(rescaler_import_row_shrink_sse2))?;
            verify_true!(WebPRescalerExportRowExpand == Some(rescaler_export_row_expand_sse2))?;
            verify_true!(WebPRescalerExportRowShrink == Some(rescaler_export_row_shrink_sse2))?;
        }
        Ok(())
    }

    #[gtest]
    fn test_rescaler_import_row_expand_sse2() -> Result<()> {
        let src_width = 4;
        let dst_width = 8;
        let num_channels = 4;
        let mut tr = TestRescaler::new(src_width, 1, dst_width, 1, num_channels, 1, 0);
        let rescaler = &mut tr.rescaler;

        // x_expand=1: bilinear interpolation.
        // x_add = dst_width - 1 = 7
        // x_sub = src_width - 1 = 3
        rescaler.x_add = dst_width - 1;
        rescaler.x_sub = src_width - 1;

        let src_data: Vec<u8> = (0..(src_width * num_channels)).map(|i| (i + 1) as u8).collect();

        unsafe {
            rescaler_import_row_expand_sse2(rescaler, src_data.as_ptr());
        }

        let frow = unsafe {
            std::slice::from_raw_parts(rescaler.frow, (dst_width * num_channels) as usize)
        };

        // Captured values from previous run
        let expected_frow = [
            7, 14, 21, 28, 19, 26, 33, 40, 31, 38, 45, 52, 43, 50, 57, 64, 55, 62, 69, 76, 67, 74,
            81, 88, 79, 86, 93, 100, 91, 98, 105, 112,
        ];
        verify_eq!(frow, &expected_frow[..])?;

        Ok(())
    }

    #[gtest]
    fn test_rescaler_import_row_shrink_sse2() -> Result<()> {
        let src_width = 8;
        let dst_width = 4;
        let num_channels = 4;
        let mut tr = TestRescaler::new(src_width, 1, dst_width, 1, num_channels, 0, 0);
        let rescaler = &mut tr.rescaler;

        // shrink
        rescaler.x_add = src_width; // 8
        rescaler.x_sub = dst_width; // 4
                                    // x_add (8) > x_sub << 7 (4*128=512) is False.
        rescaler.fx_scale = webp_rescaler_frac(1, rescaler.x_sub as u32); // 1/4 in fixed point

        let src_data: Vec<u8> = (0..(src_width * num_channels))
            .map(|i| 10) // Constant value 10
            .collect();

        unsafe {
            rescaler_import_row_shrink_sse2(rescaler, src_data.as_ptr());
        }

        // frow should contain processed values.
        let frow = unsafe {
            std::slice::from_raw_parts(rescaler.frow, (dst_width * num_channels) as usize)
        };

        // Captured values from previous run
        let expected_frow = [80; 16];
        verify_eq!(frow, &expected_frow[..])?;

        Ok(())
    }

    #[gtest]
    fn test_rescaler_export_row_expand_sse2() -> Result<()> {
        let src_width = 4;
        let dst_width = 8;
        let num_channels = 4;
        let mut tr = TestRescaler::new(src_width, 1, dst_width, 1, num_channels, 1, 1);
        let rescaler = &mut tr.rescaler;

        rescaler.fy_scale = webp_rescaler_frac(1, 2); // Example scale
        rescaler.y_expand = 1;
        rescaler.y_accum = 0; // Trigger the "if (y_accum == 0)" branch

        // Populate frow with some data
        let frow_len = (dst_width * num_channels) as usize;
        let frow_slice = unsafe { std::slice::from_raw_parts_mut(rescaler.frow, frow_len) };
        for i in 0..frow_len {
            frow_slice[i] = 100 * (1 << 8); // Scaled up value
        }

        unsafe {
            rescaler_export_row_expand_sse2(rescaler);
        }

        let dst = unsafe { std::slice::from_raw_parts(rescaler.dst, frow_len) };
        // Saturated to 255
        let expected_dst_saturated = [255; 32];
        verify_eq!(dst, &expected_dst_saturated[..])?;

        // Let's use a smaller value for frow to avoid saturation.
        for i in 0..frow_len {
            frow_slice[i] = 100; // Small value
        }
        // fy_scale = 1/2 * 2^32 = 2^31.
        // v = (100 * 2^31) >> 32 = 50.

        unsafe {
            rescaler_export_row_expand_sse2(rescaler);
        }

        let dst = unsafe { std::slice::from_raw_parts(rescaler.dst, frow_len) };
        // Captured values from previous run (50)
        let expected_dst_small = [50; 32];
        verify_eq!(dst, &expected_dst_small[..])?;

        Ok(())
    }

    #[gtest]
    fn test_rescaler_export_row_shrink_sse2() -> Result<()> {
        let src_width = 8;
        let dst_width = 4;
        let num_channels = 4;
        let mut tr = TestRescaler::new(src_width, 1, dst_width, 1, num_channels, 0, 0);
        let rescaler = &mut tr.rescaler;

        rescaler.y_expand = 0;
        // y_accum must be negative and |y_accum| < y_sub (denominator of fy_scale)
        // to avoid overflow in yscale calculation.
        // If fy_scale ~ 1/4, then y_sub is 4. y_accum should be > -4.
        rescaler.y_accum = -3;
        rescaler.fy_scale = webp_rescaler_frac(1, 4); // 1/4
        rescaler.fxy_scale = webp_rescaler_frac(1, 8); // 1/8

        // yscale = fy_scale * (-y_accum) = (1/4) * 3 = 0.75.
        // This takes the "if yscale != 0" branch.

        // Populate buffers
        let len = (dst_width * num_channels) as usize;
        let frow_slice = unsafe { std::slice::from_raw_parts_mut(rescaler.frow, len) };
        let irow_slice = unsafe { std::slice::from_raw_parts_mut(rescaler.irow, len) };

        for i in 0..len {
            frow_slice[i] = 1000;
            irow_slice[i] = 200;
        }

        unsafe {
            rescaler_export_row_shrink_sse2(rescaler);
        }

        // Check if dst is populated.
        let dst = unsafe { std::slice::from_raw_parts(rescaler.dst, len) };
        // Captured values (all 255 due to wrapping/saturation in this specific scenario)
        let expected_dst = [255; 16];
        verify_eq!(dst, &expected_dst[..])?;

        Ok(())
    }

    #[gtest]
    fn test_rescaler_export_row_shrink_sse2_scalar_tail_wrapping() -> Result<()> {
        let src_width = 10;
        let dst_width = 5;
        let num_channels = 4;
        let mut tr = TestRescaler::new(src_width, 1, dst_width, 1, num_channels, 0, 0);
        let rescaler = &mut tr.rescaler;

        rescaler.y_expand = 0;
        rescaler.y_accum = -3;
        rescaler.fy_scale = webp_rescaler_frac(1, 4);
        rescaler.fxy_scale = webp_rescaler_frac(1, 8);

        let len = (dst_width * num_channels) as usize;
        let frow_slice = unsafe { std::slice::from_raw_parts_mut(rescaler.frow, len) };
        let irow_slice = unsafe { std::slice::from_raw_parts_mut(rescaler.irow, len) };
        frow_slice.fill(1000);
        irow_slice.fill(200);

        unsafe {
            rescaler_export_row_shrink_sse2(rescaler);
        }

        let dst = unsafe { std::slice::from_raw_parts(rescaler.dst, len) };
        verify_eq!(dst, &[255; 20][..])?;
        let irow = unsafe { std::slice::from_raw_parts(rescaler.irow, len) };
        verify_eq!(irow, &[750; 20][..])?;

        Ok(())
    }

    #[gtest]
    fn test_mult_fix() -> Result<()> {
        // WEBP_RESCALER_RFIX is 32.
        // mult_fix(x, y) = ((x * y + (1 << 31)) >> 32)
        let x = 1 << 20;
        let y = 1 << 20;
        let res = mult_fix(x, y);
        // (1<<40 + 1<<31) >> 32 = 1<<8 = 256
        verify_eq!(res, 256)?;
        Ok(())
    }

    #[gtest]
    fn test_mult_fix_floor() -> Result<()> {
        // mult_fix_floor(x, y) = (x * y) >> 32
        let x = 1 << 20;
        let y = 1 << 20;
        let res = mult_fix_floor(x, y);
        // 1<<40 >> 32 = 256
        verify_eq!(res, 256)?;
        Ok(())
    }

    #[gtest]
    fn test_load_pixels() -> Result<()> {
        let src = b"ABCDEFGH";
        let mut out_two = unsafe { _mm_setzero_si128() };
        unsafe { load_two_pixels_sse2(src.as_ptr(), &mut out_two) };
        // Captured output: [65, 0, 69, 0, 66, 0, 70, 0, 67, 0, 71, 0, 68, 0, 72, 0]
        let mut out_two_arr = [0u8; 16];
        unsafe { _mm_storeu_si128(out_two_arr.as_mut_ptr() as *mut __m128i, out_two) };
        let expected_two = [65, 0, 69, 0, 66, 0, 70, 0, 67, 0, 71, 0, 68, 0, 72, 0];
        verify_eq!(out_two_arr, expected_two)?;

        let mut out_eight = unsafe { _mm_setzero_si128() };
        unsafe { load_eight_pixels_sse2(src.as_ptr(), &mut out_eight) };
        // Captured output: [65, 0, 66, 0, 67, 0, 68, 0, 69, 0, 70, 0, 71, 0, 72, 0]
        let mut out_eight_arr = [0u8; 16];
        unsafe { _mm_storeu_si128(out_eight_arr.as_mut_ptr() as *mut __m128i, out_eight) };
        let expected_eight = [65, 0, 66, 0, 67, 0, 68, 0, 69, 0, 70, 0, 71, 0, 72, 0];
        verify_eq!(out_eight_arr, expected_eight)?;

        Ok(())
    }
}
