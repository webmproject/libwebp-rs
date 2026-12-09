// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! AVX2 variant of methods for lossless decoder

#![allow(edition_2024_expr_fragment_specifier)]
#![allow(edition_2024_expr_fragment_specifier)]

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::dsp::{
    VP8LAddGreenToBlueAndRed, VP8LAddGreenToBlueAndRed_SSE, VP8LConvertBGRAToBGR,
    VP8LConvertBGRAToBGR_SSE, VP8LConvertBGRAToRGB, VP8LConvertBGRAToRGBA,
    VP8LConvertBGRAToRGBA_SSE, VP8LConvertBGRAToRGB_SSE, VP8LMultipliers, VP8LPredictorsAdd,
    VP8LPredictorsAdd_C, VP8LPredictorsAdd_SSE, VP8LTransformColorInverse,
    VP8LTransformColorInverse_SSE,
};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::webp::format_constants::ARGB_BLACK;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use libc::{c_int, size_t};
use std::ptr;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use std::arch::x86_64::{
    __m256i, _mm256_add_epi16, _mm256_add_epi8, _mm256_and_si256, _mm256_andnot_si256,
    _mm256_avg_epu8, _mm256_blend_epi32, _mm256_blendv_epi8, _mm256_cmpgt_epi32,
    _mm256_cvtsi256_si32, _mm256_extract_epi32, _mm256_load_si256, _mm256_loadu_si256,
    _mm256_mulhi_epi16, _mm256_or_si256, _mm256_packs_epi32, _mm256_packus_epi16,
    _mm256_permute2x128_si256, _mm256_permutevar8x32_epi32, _mm256_sad_epu8, _mm256_set1_epi32,
    _mm256_set1_epi8, _mm256_set_epi32, _mm256_set_epi8, _mm256_setr_epi32, _mm256_setr_epi8,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_slli_si256, _mm256_srli_si256,
    _mm256_storeu_si256, _mm256_sub_epi16, _mm256_sub_epi8, _mm256_unpackhi_epi32,
    _mm256_unpackhi_epi8, _mm256_unpacklo_epi32, _mm256_unpacklo_epi8, _mm256_xor_si256,
};

//------------------------------------------------------------------------------
// Predictor Transform

#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn average2_m256i(a0: &__m256i, a1: &__m256i) -> __m256i {
    // (a + b) >> 1 = ((a + b + 1) >> 1) - ((a ^ b) & 1)
    let ones = _mm256_set1_epi8(1);
    let avg1 = _mm256_avg_epu8(*a0, *a1);
    let one = _mm256_and_si256(_mm256_xor_si256(*a0, *a1), ones);
    _mm256_sub_epi8(avg1, one)
}

// Batch versions of those functions.

/// Predictor0: ARGB_BLACK.
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn predictor_add0_avx2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        let black = _mm256_set1_epi32(ARGB_BLACK as c_int);
        while i + 8 <= num_pixels {
            let src = _mm256_loadu_si256(in_.add(i as usize) as *const __m256i);
            let res = _mm256_add_epi8(src, black);
            _mm256_storeu_si256(out.add(i as usize) as *mut __m256i, res);
            i += 8;
        }
        if (i != num_pixels) {
            VP8LPredictorsAdd_SSE[0].expect("VP8LPredictorsAdd_SSE[0] must be set")(
                in_.add(i as usize),
                ptr::null(),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

/// Predictor1: left.
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn predictor_add1_avx2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        let mut prev = _mm256_set1_epi32(*out.offset(-1) as c_int);
        while i + 8 <= num_pixels {
            // h | g | f | e | d | c | b | a
            let src = _mm256_loadu_si256(in_.add(i as usize) as *const __m256i);
            // g | f | e | 0 | c | b | a | 0
            let shift0 = _mm256_slli_si256(src, 4);
            // g + h | f + g | e + f | e | c + d | b + c | a + b | a
            let sum0 = _mm256_add_epi8(src, shift0);
            // e + f | e | 0 | 0 | a + b | a | 0 | 0
            let shift1 = _mm256_slli_si256(sum0, 8);
            // e + f + g + h | e + f + g | e + f | e | a + b + c + d | a + b + c | a + b
            // | a
            let sum1 = _mm256_add_epi8(sum0, shift1);
            // Add a + b + c + d to the upper lane.
            let sum_abcd = _mm256_extract_epi32(sum1, 3);
            let sum2 = _mm256_add_epi8(
                sum1,
                _mm256_set_epi32(sum_abcd, sum_abcd, sum_abcd, sum_abcd, 0, 0, 0, 0),
            );
            let res = _mm256_add_epi8(sum2, prev);
            _mm256_storeu_si256(out.add(i as usize) as *mut __m256i, res);
            // replicate last res output in prev.
            prev = _mm256_permutevar8x32_epi32(res, _mm256_set_epi32(7, 7, 7, 7, 7, 7, 7, 7));
            i += 8;
        }
        if (i != num_pixels) {
            VP8LPredictorsAdd_SSE[1].expect("VP8LPredictorsAdd_SSE[1] must be set")(
                in_.add(i as usize),
                upper.add(i as usize),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

/// Macro that adds 32-bit integers from IN using mod 256 arithmetic
/// per 8 bit channel.
macro_rules! generate_predictor_1 {
    ($name:ident, $idx:expr, $offset:expr) => {
        #[target_feature(enable = "avx2")]
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe fn $name(
            in_: *const u32,
            upper: *const u32,
            num_pixels: c_int,
            out: *mut u32, // WEBP_RESTRICT
        ) {
            unsafe {
                let mut i = 0;
                while i + 8 <= num_pixels {
                    let src = _mm256_loadu_si256(in_.add(i as usize) as *const __m256i);
                    let other =
                        _mm256_loadu_si256(upper.offset(i as isize + $offset) as *const __m256i);

                    let res = _mm256_add_epi8(src, other);
                    _mm256_storeu_si256(out.add(i as usize) as *mut __m256i, res);
                    i += 8;
                }
                if (i != num_pixels) {
                    VP8LPredictorsAdd_SSE[$idx].expect("VP8LPredictorsAdd_SSE[$idx] must be set")(
                        in_.add(i as usize),
                        upper.add(i as usize),
                        num_pixels - i,
                        out.add(i as usize),
                    );
                }
            }
        }
    };
}

/// Predictor2: Top.
generate_predictor_1!(predictor_add2_avx2, 2, 0);
/// Predictor3: Top-right.
generate_predictor_1!(predictor_add3_avx2, 3, 1);
/// Predictor4: Top-left.
generate_predictor_1!(predictor_add4_avx2, 4, -1);

/// Due to averages with integers, values cannot be accumulated in parallel for
/// predictors 5 to 7.

macro_rules! generate_predictor_2 {
    ($name:ident, $idx:expr, $offset:expr) => {
        #[target_feature(enable = "avx2")]
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe fn $name(
            in_: *const u32,
            upper: *const u32,
            num_pixels: c_int,
            out: *mut u32, // WEBP_RESTRICT
        ) {
            unsafe {
                let mut i = 0;
                while i + 8 <= num_pixels {
                    let t_other =
                        _mm256_loadu_si256(upper.offset(i as isize + $offset) as *const __m256i);
                    let t = _mm256_loadu_si256(upper.add(i as usize) as *const __m256i);
                    let src = _mm256_loadu_si256(in_.add(i as usize) as *const __m256i);
                    let avg = average2_m256i(&t_other, &t);
                    let res = _mm256_add_epi8(src, avg);
                    _mm256_storeu_si256(out.add(i as usize) as *mut __m256i, res);
                    i += 8;
                }
                if (i != num_pixels) {
                    VP8LPredictorsAdd_SSE[$idx].expect("VP8LPredictorsAdd_SSE[$idx] must be set")(
                        in_.add(i as usize),
                        upper.add(i as usize),
                        num_pixels - i,
                        out.add(i as usize),
                    );
                }
            }
        }
    };
}

/// Predictor8: average TL T.
generate_predictor_2!(predictor_add8_avx2, 8, -1);
/// Predictor9: average T TR.
generate_predictor_2!(predictor_add9_avx2, 9, 1);

#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn do_pred10(
    i: c_int,
    j: c_int,
    l: &mut __m256i,
    tl: __m256i,
    avg_ttr: __m256i,
    src: __m256i,
    out: *mut u32,
) {
    unsafe {
        let avg_ltl = average2_m256i(&l, &tl);
        let avg = average2_m256i(&avg_ttr, &avg_ltl);
        *l = _mm256_add_epi8(avg, src);
        *out.add(i as usize + j as usize) = _mm256_cvtsi256_si32(*l) as u32;
    }
}

#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn do_pred10_shift(avg_ttr: &mut __m256i, tl: &mut __m256i, src: &mut __m256i) {
    /* Rotate the pre-computed values for the next iteration. */
    *avg_ttr = _mm256_srli_si256(*avg_ttr, 4);
    *tl = _mm256_srli_si256(*tl, 4);
    *src = _mm256_srli_si256(*src, 4);
}

/// Predictor10: average of (average of (L,TL), average of (T, TR)).
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn predictor_add10_avx2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        let mut j = 0;
        let mut l = _mm256_setr_epi32(*out.offset(-1) as c_int, 0, 0, 0, 0, 0, 0, 0);
        while i + 8 <= num_pixels {
            let mut src = _mm256_loadu_si256(in_.add(i as usize) as *const __m256i);
            let mut tl = _mm256_loadu_si256(upper.offset(i as isize - 1) as *const __m256i);
            let t = _mm256_loadu_si256(upper.add(i as usize) as *const __m256i);
            let tr = _mm256_loadu_si256(upper.add(i as usize + 1) as *const __m256i);
            let mut avg_ttr = average2_m256i(&t, &tr);
            {
                let avg_ttr_bak = avg_ttr;
                let tl_bak = tl;
                let src_bak = src;
                for j in 0..4 {
                    do_pred10(i, j, &mut l, tl, avg_ttr, src, out);
                    do_pred10_shift(&mut avg_ttr, &mut tl, &mut src);
                }
                avg_ttr = _mm256_permute2x128_si256(avg_ttr_bak, avg_ttr_bak, 1);
                tl = _mm256_permute2x128_si256(tl_bak, tl_bak, 1);
                src = _mm256_permute2x128_si256(src_bak, src_bak, 1);
                for j in 4..8 {
                    do_pred10(i, j, &mut l, tl, avg_ttr, src, out);
                    do_pred10_shift(&mut avg_ttr, &mut tl, &mut src);
                }
            }
            i += 8;
        }
        if (i != num_pixels) {
            VP8LPredictorsAdd_SSE[10].expect("VP8LPredictorsAdd_SSE[10] must be set")(
                in_.add(i as usize),
                upper.add(i as usize),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn do_pred11(
    i: c_int,
    j: c_int,
    l: &mut __m256i,
    t: __m256i,
    tl: __m256i,
    pa: __m256i,
    src: __m256i,
    out: *mut u32,
) {
    unsafe {
        let l_lo = _mm256_unpacklo_epi32(*l, t);
        let tl_lo = _mm256_unpacklo_epi32(tl, t);
        let pb = _mm256_sad_epu8(l_lo, tl_lo); /* pb = sum |L-TL| */
        let mask = _mm256_cmpgt_epi32(pb, pa);
        let a = _mm256_and_si256(mask, *l);
        let b = _mm256_andnot_si256(mask, t);
        let pred = _mm256_or_si256(a, b); /* pred = (pa > b)? L : T */
        *l = _mm256_add_epi8(src, pred);
        *out.offset(i as isize + j as isize) = _mm256_cvtsi256_si32(*l) as u32;
    }
}

#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn do_pred11_shift(t: &mut __m256i, tl: &mut __m256i, src: &mut __m256i, pa: &mut __m256i) {
    /* Shift the pre-computed value for the next iteration. */
    *t = _mm256_srli_si256(*t, 4);
    *tl = _mm256_srli_si256(*tl, 4);
    *src = _mm256_srli_si256(*src, 4);
    *pa = _mm256_srli_si256(*pa, 4);
}

/// Predictor11: select.
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn predictor_add11_avx2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        let mut l = _mm256_setr_epi32(*out.offset(-1) as c_int, 0, 0, 0, 0, 0, 0, 0);
        while i + 8 <= num_pixels {
            let mut t = _mm256_loadu_si256(upper.add(i as usize) as *const __m256i);
            let mut tl = _mm256_loadu_si256(upper.offset(i as isize - 1) as *const __m256i);
            let mut src = _mm256_loadu_si256(in_.add(i as usize) as *const __m256i);

            let mut pa = {
                // We can unpack with any value on the upper 32 bits, provided it's the
                // same on both operands (so that their sum of abs diff is zero). Here we
                // use T.
                let t_lo = _mm256_unpacklo_epi32(t, t);
                let tl_lo = _mm256_unpacklo_epi32(tl, t);
                let t_hi = _mm256_unpackhi_epi32(t, t);
                let tl_hi = _mm256_unpackhi_epi32(tl, t);
                let s_lo = _mm256_sad_epu8(t_lo, tl_lo);
                let s_hi = _mm256_sad_epu8(t_hi, tl_hi);
                _mm256_packs_epi32(s_lo, s_hi) // pa = sum |T-TL|
            };
            let t_bak = t;
            let tl_bak = tl;
            let src_bak = src;
            let pa_bak = pa;

            for j in 0..4 {
                do_pred11(i, j, &mut l, t, tl, pa, src, out);
                do_pred11_shift(&mut t, &mut tl, &mut src, &mut pa);
            }
            t = _mm256_permute2x128_si256(t_bak, t_bak, 1);
            tl = _mm256_permute2x128_si256(tl_bak, tl_bak, 1);
            src = _mm256_permute2x128_si256(src_bak, src_bak, 1);
            pa = _mm256_permute2x128_si256(pa_bak, pa_bak, 1);
            for j in 4..8 {
                do_pred11(i, j, &mut l, t, tl, pa, src, out);
                do_pred11_shift(&mut t, &mut tl, &mut src, &mut pa);
            }
            i += 8;
        }
        if (i != num_pixels) {
            VP8LPredictorsAdd_SSE[11].expect("VP8LPredictorsAdd_SSE[11] must be set")(
                in_.add(i as usize),
                upper.add(i as usize),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn do_pred12(
    i: c_int,
    j: c_int,
    l: &mut __m256i,
    src: __m256i,
    diff: __m256i,
    out: *mut u32,
) {
    unsafe {
        let all = _mm256_add_epi16(*l, diff) as __m256i;
        let alls = _mm256_packus_epi16(all, all) as __m256i;
        let res = _mm256_add_epi8(src, alls) as __m256i;
        *out.add(i as usize + j as usize) = _mm256_cvtsi256_si32(res) as u32;
        *l = _mm256_unpacklo_epi8(res, _mm256_setzero_si256());
    }
}

#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn do_pred12_shift(lane: c_int, diff: &mut __m256i, src: &mut __m256i) {
    /* Shift the pre-computed value for the next iteration. */
    if lane == 0 {
        *diff = _mm256_srli_si256(*diff, 8);
    }
    *src = _mm256_srli_si256(*src, 4) as __m256i;
}

/// Predictor12: ClampedAddSubtractFull.
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn predictor_add12_avx2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        let zero = _mm256_setzero_si256();
        let l8 = _mm256_setr_epi32(*out.offset(-1) as c_int, 0, 0, 0, 0, 0, 0, 0);
        let mut l = _mm256_unpacklo_epi8(l8, zero);
        while i + 8 <= num_pixels {
            // Load 8 pixels at a time.
            let mut src = _mm256_loadu_si256(in_.add(i as usize) as *const __m256i);
            let t = _mm256_loadu_si256(upper.add(i as usize) as *const __m256i);
            let t_lo = _mm256_unpacklo_epi8(t, zero);
            let t_hi = _mm256_unpackhi_epi8(t, zero);
            let tl = _mm256_loadu_si256(upper.offset(i as isize - 1) as *const __m256i);
            let tl_lo = _mm256_unpacklo_epi8(tl, zero);
            let tl_hi = _mm256_unpackhi_epi8(tl, zero);
            let mut diff_lo = _mm256_sub_epi16(t_lo, tl_lo);
            let mut diff_hi = _mm256_sub_epi16(t_hi, tl_hi);

            let diff_lo_bak = diff_lo;
            let diff_hi_bak = diff_hi;
            let src_bak = src;

            do_pred12(i, 0, &mut l, src, diff_lo, out);
            do_pred12_shift(0, &mut diff_lo, &mut src);
            do_pred12(i, 1, &mut l, src, diff_lo, out);
            do_pred12_shift(1, &mut diff_lo, &mut src);
            do_pred12(i, 2, &mut l, src, diff_hi, out);
            do_pred12_shift(0, &mut diff_hi, &mut src);
            do_pred12(i, 3, &mut l, src, diff_hi, out);

            // Process the upper lane.
            diff_lo = _mm256_permute2x128_si256(diff_lo_bak, diff_lo_bak, 1);
            diff_hi = _mm256_permute2x128_si256(diff_hi_bak, diff_hi_bak, 1);
            src = _mm256_permute2x128_si256(src_bak, src_bak, 1);

            do_pred12(i, 4, &mut l, src, diff_lo, out);
            do_pred12_shift(0, &mut diff_lo, &mut src);
            do_pred12(i, 5, &mut l, src, diff_lo, out);
            do_pred12_shift(1, &mut diff_lo, &mut src);
            do_pred12(i, 6, &mut l, src, diff_hi, out);
            do_pred12_shift(0, &mut diff_hi, &mut src);
            do_pred12(i, 7, &mut l, src, diff_hi, out);

            i += 8;
        }
        if (i != num_pixels) {
            VP8LPredictorsAdd_SSE[12].expect("VP8LPredictorsAdd_SSE[12] must be set")(
                in_.add(i as usize),
                upper.add(i as usize),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

// Due to averages with integers, values cannot be accumulated in parallel for
// predictors 13.

//------------------------------------------------------------------------------
// Subtract-Green Transform

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn add_green_to_blue_and_red_avx2(src: *const u32, num_pixels: c_int, dst: *mut u32) {
    unsafe {
        let mut i = 0;
        let cst_shuffle = _mm256_set_epi8(
            -1, 29, -1, 29, -1, 25, -1, 25, -1, 21, -1, 21, -1, 17, -1, 17, -1, 13, -1, 13, -1, 9,
            -1, 9, -1, 5, -1, 5, -1, 1, -1, 1,
        );
        while i + 8 <= num_pixels {
            let in_ = _mm256_loadu_si256((src.add(i as usize) as *const __m256i)); // argb
            let in_0g0g = _mm256_shuffle_epi8(in_, cst_shuffle); // 0g0g
            let out = _mm256_add_epi8(in_, in_0g0g);
            _mm256_storeu_si256(dst.add(i as usize) as *mut __m256i, out);
            i += 8;
        }
        // fallthrough and finish off with SSE.
        if (i != num_pixels) {
            VP8LAddGreenToBlueAndRed_SSE.expect("VP8LAddGreenToBlueAndRed_SSE must be set")(
                src.add(i as usize),
                num_pixels - i,
                dst.add(i as usize),
            );
        }
    }
}

//------------------------------------------------------------------------------
// Color Transform

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn transform_colors_inverse_avx2(
    m: *const VP8LMultipliers,
    src: *const u32,
    num_pixels: c_int,
    dst: *mut u32,
) {
    // sign-extended multiplying constants, pre-shifted by 5.
    macro_rules! cst {
        ($x:ident) => {
            ((((*m).$x as u32) << 8) as i16) >> 5 // sign-extend
        };
    }
    unsafe {
        let mults_rb = _mm256_set1_epi32(
            (((cst!(green_to_red) as u32) << 16 | ((cst!(green_to_blue) as u32) & 0xffff))
                as c_int),
        ) as __m256i;
        let mults_b2 = _mm256_set1_epi32(cst!(red_to_blue) as i32) as __m256i;
        let mask_ag = _mm256_set1_epi32(0xff00ff00u32 as c_int);
        let perm1 = _mm256_setr_epi8(
            -1, 1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1, 17, -1, 17, -1, 21, -1,
            21, -1, 25, -1, 25, -1, 29, -1, 29,
        );
        let perm2 = _mm256_setr_epi8(
            -1, 2, -1, -1, -1, 6, -1, -1, -1, 10, -1, -1, -1, 14, -1, -1, -1, 18, -1, -1, -1, 22,
            -1, -1, -1, 26, -1, -1, -1, 30, -1, -1,
        );
        let mut i = 0;
        while i + 8 <= num_pixels {
            let a = _mm256_loadu_si256(src.add(i as usize) as *const __m256i);
            let b = _mm256_shuffle_epi8(a, perm1); // argb -> g0g0
            let c = _mm256_mulhi_epi16(b, mults_rb);
            let d = _mm256_add_epi8(a, c);
            let e = _mm256_shuffle_epi8(d, perm2);
            let f = _mm256_mulhi_epi16(e, mults_b2);
            let g = _mm256_add_epi8(d, f);
            let out = _mm256_blendv_epi8(g, a, mask_ag);
            _mm256_storeu_si256(dst.add(i as usize) as *mut __m256i, out);
            i += 8;
        }
        // Fall-back to SSE-version for left-overs.
        if (i != num_pixels) {
            VP8LTransformColorInverse_SSE.expect("VP8LTransformColorInverse_SSE must be set")(
                m,
                src.add(i as usize),
                num_pixels - i,
                dst.add(i as usize),
            );
        }
    }
}

//------------------------------------------------------------------------------
// Color-space conversion functions

// After shuffling each 128-bit lane from 16 BGRA bytes (4 pixels) to 12 RGB
// bytes (three 32-bit ints), each 256-bit register holds six valid 32-bit ints
// at indices (0, 1, 2, 4, 5, 6). Pack and rotate them by 2 ints per register so
// they can be blended with the same 0xc0/0xf0/0xfc masks as in SSE4.1.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! argb_to_rgb_avx2 {
    ($src:ident, $dst:ident, $num_pixels:ident, $shuf:ident) => {
        let perm0 = _mm256_setr_epi32(0, 1, 2, 4, 5, 6, -1, -1);
        let perm1 = _mm256_setr_epi32(2, 4, 5, 6, -1, -1, 0, 1);
        let perm2 = _mm256_setr_epi32(5, 6, -1, -1, 0, 1, 2, 4);
        let perm3 = _mm256_setr_epi32(-1, -1, 0, 1, 2, 4, 5, 6);
        while $num_pixels >= 32 {
            let in0 = _mm256_loadu_si256($src.add(0) as *const __m256i);
            let in1 = _mm256_loadu_si256($src.add(8) as *const __m256i);
            let in2 = _mm256_loadu_si256($src.add(16) as *const __m256i);
            let in3 = _mm256_loadu_si256($src.add(24) as *const __m256i);
            let a0 = _mm256_shuffle_epi8(in0, $shuf);
            let a1 = _mm256_shuffle_epi8(in1, $shuf);
            let a2 = _mm256_shuffle_epi8(in2, $shuf);
            let a3 = _mm256_shuffle_epi8(in3, $shuf);
            let b0 = _mm256_permutevar8x32_epi32(a0, perm0);
            let b1 = _mm256_permutevar8x32_epi32(a1, perm1);
            let b2 = _mm256_permutevar8x32_epi32(a2, perm2);
            let b3 = _mm256_permutevar8x32_epi32(a3, perm3);
            let c0 = _mm256_blend_epi32(b0, b1, 0xc0);
            let c1 = _mm256_blend_epi32(b1, b2, 0xf0);
            let c2 = _mm256_blend_epi32(b2, b3, 0xfc);
            _mm256_storeu_si256($dst.add(0) as *mut __m256i, c0);
            _mm256_storeu_si256($dst.add(32) as *mut __m256i, c1);
            _mm256_storeu_si256($dst.add(64) as *mut __m256i, c2);
            $src = $src.add(32);
            $dst = $dst.add(96);
            $num_pixels -= 32;
        }
    };
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn convert_bgra_to_rgb_avx2(
    mut src: *const u32, /* WEBP_RESTRICT */
    mut num_pixels: c_int,
    mut dst: *mut u8, /* WEBP_RESTRICT */
) {
    unsafe {
        let shuf = _mm256_setr_epi8(
            2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1, 2, 1, 0, 6, 5, 4, 10, 9, 8, 14,
            13, 12, -1, -1, -1, -1,
        );

        argb_to_rgb_avx2!(src, dst, num_pixels, shuf);

        // left-overs
        if num_pixels > 0 {
            VP8LConvertBGRAToRGB_SSE.expect("VP8LConvertBGRAToRGB_SSE must be set")(
                src, num_pixels, dst,
            );
        }
    }
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn convert_bgra_to_bgr_avx2(
    mut src: *const u32, /* WEBP_RESTRICT */
    mut num_pixels: c_int,
    mut dst: *mut u8, /* WEBP_RESTRICT */
) {
    unsafe {
        let shuf = _mm256_setr_epi8(
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1, 0, 1, 2, 4, 5, 6, 8, 9, 10, 12,
            13, 14, -1, -1, -1, -1,
        );

        argb_to_rgb_avx2!(src, dst, num_pixels, shuf);

        // left-overs
        if num_pixels > 0 {
            VP8LConvertBGRAToBGR_SSE.expect("VP8LConvertBGRAToBGR_SSE must be set")(
                src, num_pixels, dst,
            );
        }
    }
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn convert_bgra_to_rgba_avx2(
    mut src: *const u32, // WEBP_RESTRICT
    mut num_pixels: c_int,
    mut dst: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        while num_pixels >= 8 {
            let a = _mm256_loadu_si256(src as *const __m256i);
            let b = _mm256_shuffle_epi8(
                a,
                _mm256_set_epi8(
                    15, 12, 13, 14, 11, 8, 9, 10, 7, 4, 5, 6, 3, 0, 1, 2, 15, 12, 13, 14, 11, 8, 9,
                    10, 7, 4, 5, 6, 3, 0, 1, 2,
                ),
            );
            _mm256_storeu_si256(dst as *mut __m256i, b);
            src = src.add(8);
            dst = dst.add(32);
            num_pixels -= 8;
        }
        // left-overs
        if num_pixels > 0 {
            VP8LConvertBGRAToRGBA_SSE.expect("VP8LConvertBGRAToRGBA_SSE must be set")(
                src, num_pixels, dst,
            );
        }
    }
}

//------------------------------------------------------------------------------
// Entry point

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub unsafe fn VP8LDspInitAVX2() {
    unsafe {
        VP8LPredictorsAdd[0] = Some(predictor_add0_avx2);
        VP8LPredictorsAdd[1] = Some(predictor_add1_avx2);
        VP8LPredictorsAdd[2] = Some(predictor_add2_avx2);
        VP8LPredictorsAdd[3] = Some(predictor_add3_avx2);
        VP8LPredictorsAdd[4] = Some(predictor_add4_avx2);
        VP8LPredictorsAdd[8] = Some(predictor_add8_avx2);
        VP8LPredictorsAdd[9] = Some(predictor_add9_avx2);
        VP8LPredictorsAdd[10] = Some(predictor_add10_avx2);
        VP8LPredictorsAdd[11] = Some(predictor_add11_avx2);
        VP8LPredictorsAdd[12] = Some(predictor_add12_avx2);

        VP8LAddGreenToBlueAndRed = Some(add_green_to_blue_and_red_avx2);
        VP8LTransformColorInverse = Some(transform_colors_inverse_avx2);
        VP8LConvertBGRAToRGB = Some(convert_bgra_to_rgb_avx2);
        VP8LConvertBGRAToRGBA = Some(convert_bgra_to_rgba_avx2);
        VP8LConvertBGRAToBGR = Some(convert_bgra_to_bgr_avx2);
    }
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
pub unsafe fn VP8LDspInitAVX2() {}
