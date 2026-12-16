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
    vp8l_add_green_to_blue_and_red_rust, vp8l_convert_bgra_to_rgba_rust,
    vp8l_transform_color_inverse_rust, VP8LAddGreenToBlueAndRed, VP8LConvertBGRAToBGR,
    VP8LConvertBGRAToBGR_SSE, VP8LConvertBGRAToRGB, VP8LConvertBGRAToRGBA,
    VP8LConvertBGRAToRGB_SSE, VP8LMultipliers, VP8LPredictorsAdd, VP8LPredictorsAdd_SSE,
    VP8LTransformColorInverse,
};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::webp::format_constants::ARGB_BLACK;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use libc::c_int;
use std::ptr;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use std::arch::x86_64::{
    __m128i, __m256i, _mm256_add_epi8, _mm256_and_si256, _mm256_avg_epu8, _mm256_blend_epi32,
    _mm256_blendv_epi8, _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256,
    _mm256_mulhi_epi16, _mm256_packs_epi32, _mm256_permute2x128_si256,
    _mm256_permutevar8x32_epi32, _mm256_sad_epu8, _mm256_set1_epi32, _mm256_set1_epi8,
    _mm256_set_epi8, _mm256_setr_epi32, _mm256_setr_epi8, _mm256_shuffle_epi32,
    _mm256_shuffle_epi8, _mm256_slli_si256, _mm256_storeu_si256, _mm256_sub_epi8,
    _mm256_subs_epu8, _mm256_unpackhi_epi32, _mm256_unpacklo_epi32, _mm256_xor_si256,
    _mm_add_epi16, _mm_add_epi8, _mm_adds_epu8, _mm_and_si128, _mm_avg_epu8, _mm_blendv_epi8,
    _mm_cmpgt_epi16,
    _mm_cmpgt_epi32, _mm_cvtsi128_si32, _mm_cvtsi32_si128, _mm_loadu_si128, _mm_mulhi_epi16,
    _mm_packs_epi32, _mm_packus_epi16, _mm_sad_epu8, _mm_setzero_si128, _mm_shuffle_epi8,
    _mm_srai_epi16, _mm_srli_epi16, _mm_srli_si128, _mm_storeu_si128, _mm_sub_epi16, _mm_sub_epi8,
    _mm_subs_epu8, _mm_unpackhi_epi32, _mm_unpackhi_epi8, _mm_unpacklo_epi32, _mm_unpacklo_epi8,
    _mm_xor_si128,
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
        let prev_perm = _mm256_set1_epi32(7);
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
            // Add a + b + c + d to the upper lane without YMM->GPR->YMM round-trip.
            let sum_abcd = _mm256_shuffle_epi32(_mm256_permute2x128_si256(sum1, sum1, 0x08), 0xff);
            let sum2 = _mm256_add_epi8(sum1, sum_abcd);
            let res = _mm256_add_epi8(sum2, prev);
            _mm256_storeu_si256(out.add(i as usize) as *mut __m256i, res);
            // replicate last res output in prev.
            prev = _mm256_permutevar8x32_epi32(res, prev_perm);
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

/// Predictor5: average2(average2(L, TR), T).
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn predictor_add5_avx2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        // floor((a + b) / 2) == ~pavgb(~a, ~b) and ~(src + ~not_avg) == not_avg - src (mod 256).
        // Serial recurrence: 3 cycles per pixel (pavgb -> pavgb -> psubb).
        let all_ff_256 = _mm256_set1_epi8(-1);
        let all_ff_128 = _mm256_castsi256_si128(all_ff_256);
        let mut not_l = _mm_xor_si128(_mm_cvtsi32_si128(*out.offset(-1) as i32), all_ff_128);
        let mut i = 0;

        macro_rules! pred5_step4 {
            ($src:expr, $not_t:expr, $not_tr:expr, $base:expr) => {
                let mut src_v = $src;
                let mut not_t_v = $not_t;
                let mut not_tr_v = $not_tr;

                let not_avg = _mm_avg_epu8(_mm_avg_epu8(not_l, not_tr_v), not_t_v);
                not_l = _mm_sub_epi8(not_avg, src_v);
                *out.add($base) = _mm_cvtsi128_si32(_mm_xor_si128(not_l, all_ff_128)) as u32;

                src_v = _mm_srli_si128(src_v, 4);
                not_t_v = _mm_srli_si128(not_t_v, 4);
                not_tr_v = _mm_srli_si128(not_tr_v, 4);

                let not_avg = _mm_avg_epu8(_mm_avg_epu8(not_l, not_tr_v), not_t_v);
                not_l = _mm_sub_epi8(not_avg, src_v);
                *out.add($base + 1) = _mm_cvtsi128_si32(_mm_xor_si128(not_l, all_ff_128)) as u32;

                src_v = _mm_srli_si128(src_v, 4);
                not_t_v = _mm_srli_si128(not_t_v, 4);
                not_tr_v = _mm_srli_si128(not_tr_v, 4);

                let not_avg = _mm_avg_epu8(_mm_avg_epu8(not_l, not_tr_v), not_t_v);
                not_l = _mm_sub_epi8(not_avg, src_v);
                *out.add($base + 2) = _mm_cvtsi128_si32(_mm_xor_si128(not_l, all_ff_128)) as u32;

                src_v = _mm_srli_si128(src_v, 4);
                not_t_v = _mm_srli_si128(not_t_v, 4);
                not_tr_v = _mm_srli_si128(not_tr_v, 4);

                let not_avg = _mm_avg_epu8(_mm_avg_epu8(not_l, not_tr_v), not_t_v);
                not_l = _mm_sub_epi8(not_avg, src_v);
                *out.add($base + 3) = _mm_cvtsi128_si32(_mm_xor_si128(not_l, all_ff_128)) as u32;
            };
        }

        while i + 8 <= num_pixels {
            let src = _mm256_loadu_si256(in_.add(i as usize) as *const __m256i);
            let t = _mm256_loadu_si256(upper.add(i as usize) as *const __m256i);
            let tr = _mm256_loadu_si256(upper.add(i as usize + 1) as *const __m256i);
            let not_t = _mm256_xor_si256(t, all_ff_256);
            let not_tr = _mm256_xor_si256(tr, all_ff_256);
            pred5_step4!(
                _mm256_castsi256_si128(src),
                _mm256_castsi256_si128(not_t),
                _mm256_castsi256_si128(not_tr),
                i as usize
            );
            pred5_step4!(
                _mm256_extracti128_si256(src, 1),
                _mm256_extracti128_si256(not_t, 1),
                _mm256_extracti128_si256(not_tr, 1),
                i as usize + 4
            );
            i += 8;
        }
        if i + 4 <= num_pixels {
            let src = _mm_loadu_si128(in_.add(i as usize) as *const __m128i);
            let not_t =
                _mm_xor_si128(_mm_loadu_si128(upper.add(i as usize) as *const __m128i), all_ff_128);
            let not_tr = _mm_xor_si128(
                _mm_loadu_si128(upper.add(i as usize + 1) as *const __m128i),
                all_ff_128,
            );
            pred5_step4!(src, not_t, not_tr, i as usize);
            i += 4;
        }
        while i < num_pixels {
            let src = _mm_cvtsi32_si128(*in_.add(i as usize) as i32);
            let not_t =
                _mm_xor_si128(_mm_cvtsi32_si128(*upper.add(i as usize) as i32), all_ff_128);
            let not_tr =
                _mm_xor_si128(_mm_cvtsi32_si128(*upper.add(i as usize + 1) as i32), all_ff_128);
            let not_avg = _mm_avg_epu8(_mm_avg_epu8(not_l, not_tr), not_t);
            not_l = _mm_sub_epi8(not_avg, src);
            *out.add(i as usize) = _mm_cvtsi128_si32(_mm_xor_si128(not_l, all_ff_128)) as u32;
            i += 1;
        }
    }
}

/// Macro for predictors 6 (average2(L, TL)) and 7 (average2(L, T)) using the
/// 2-cycle serial recurrence not_l_next = pavgb(not_l, ~ref) - src (mod 256).
macro_rules! generate_predictor_avg_left {
    ($name:ident, $offset:expr) => {
        #[target_feature(enable = "avx2")]
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe fn $name(
            in_: *const u32,
            upper: *const u32,
            num_pixels: c_int,
            out: *mut u32, // WEBP_RESTRICT
        ) {
            unsafe {
                let all_ff_256 = _mm256_set1_epi8(-1);
                let all_ff_128 = _mm256_castsi256_si128(all_ff_256);
                let mut not_l =
                    _mm_xor_si128(_mm_cvtsi32_si128(*out.offset(-1) as i32), all_ff_128);
                let mut i = 0;

                macro_rules! step4 {
                    ($src:expr, $not_ref:expr, $base:expr) => {
                        let mut src_v = $src;
                        let mut ref_v = $not_ref;

                        not_l = _mm_sub_epi8(_mm_avg_epu8(not_l, ref_v), src_v);
                        *out.add($base) =
                            _mm_cvtsi128_si32(_mm_xor_si128(not_l, all_ff_128)) as u32;

                        src_v = _mm_srli_si128(src_v, 4);
                        ref_v = _mm_srli_si128(ref_v, 4);
                        not_l = _mm_sub_epi8(_mm_avg_epu8(not_l, ref_v), src_v);
                        *out.add($base + 1) =
                            _mm_cvtsi128_si32(_mm_xor_si128(not_l, all_ff_128)) as u32;

                        src_v = _mm_srli_si128(src_v, 4);
                        ref_v = _mm_srli_si128(ref_v, 4);
                        not_l = _mm_sub_epi8(_mm_avg_epu8(not_l, ref_v), src_v);
                        *out.add($base + 2) =
                            _mm_cvtsi128_si32(_mm_xor_si128(not_l, all_ff_128)) as u32;

                        src_v = _mm_srli_si128(src_v, 4);
                        ref_v = _mm_srli_si128(ref_v, 4);
                        not_l = _mm_sub_epi8(_mm_avg_epu8(not_l, ref_v), src_v);
                        *out.add($base + 3) =
                            _mm_cvtsi128_si32(_mm_xor_si128(not_l, all_ff_128)) as u32;
                    };
                }

                while i + 8 <= num_pixels {
                    let src = _mm256_loadu_si256(in_.add(i as usize) as *const __m256i);
                    let r = _mm256_loadu_si256(upper.offset(i as isize + $offset) as *const __m256i);
                    let not_r = _mm256_xor_si256(r, all_ff_256);
                    step4!(
                        _mm256_castsi256_si128(src),
                        _mm256_castsi256_si128(not_r),
                        i as usize
                    );
                    step4!(
                        _mm256_extracti128_si256(src, 1),
                        _mm256_extracti128_si256(not_r, 1),
                        i as usize + 4
                    );
                    i += 8;
                }
                if i + 4 <= num_pixels {
                    let src = _mm_loadu_si128(in_.add(i as usize) as *const __m128i);
                    let not_r = _mm_xor_si128(
                        _mm_loadu_si128(upper.offset(i as isize + $offset) as *const __m128i),
                        all_ff_128,
                    );
                    step4!(src, not_r, i as usize);
                    i += 4;
                }
                while i < num_pixels {
                    let src = _mm_cvtsi32_si128(*in_.add(i as usize) as i32);
                    let not_r = _mm_xor_si128(
                        _mm_cvtsi32_si128(*upper.offset(i as isize + $offset) as i32),
                        all_ff_128,
                    );
                    not_l = _mm_sub_epi8(_mm_avg_epu8(not_l, not_r), src);
                    *out.add(i as usize) =
                        _mm_cvtsi128_si32(_mm_xor_si128(not_l, all_ff_128)) as u32;
                    i += 1;
                }
            }
        }
    };
}

/// Predictor6: average2(L, TL).
generate_predictor_avg_left!(predictor_add6_avx2, -1);
/// Predictor7: average2(L, T).
generate_predictor_avg_left!(predictor_add7_avx2, 0);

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
        // Use floor((a + b) / 2) == ~pavgb(~a, ~b) and keep not_l = ~L in the
        // serial recurrence:
        //   not_avg_ltl = pavgb(not_l, ~TL)
        //   not_avg     = pavgb(not_avg_ttr, not_avg_ltl)
        //   not_l_next  = not_avg - src   (since ~(src + ~not_avg) == not_avg - src mod 256)
        //   L_next      = ~not_l_next
        // Cuts the serial dependency chain from 7 cycles to 3 cycles per pixel.
        let all_ff_256 = _mm256_set1_epi8(-1);
        let all_ff_128 = _mm256_castsi256_si128(all_ff_256);
        let mut not_l = _mm_xor_si128(_mm_cvtsi32_si128(*out.offset(-1) as i32), all_ff_128);
        let mut i = 0;

        macro_rules! pred10_step4 {
            ($src:expr, $not_tl:expr, $not_avg_ttr:expr, $base:expr) => {
                let mut src_v = $src;
                let mut not_tl_v = $not_tl;
                let mut not_avg_ttr_v = $not_avg_ttr;

                let not_avg_ltl = _mm_avg_epu8(not_l, not_tl_v);
                let not_avg = _mm_avg_epu8(not_avg_ttr_v, not_avg_ltl);
                not_l = _mm_sub_epi8(not_avg, src_v);
                *out.add($base) = _mm_cvtsi128_si32(_mm_xor_si128(not_l, all_ff_128)) as u32;

                src_v = _mm_srli_si128(src_v, 4);
                not_tl_v = _mm_srli_si128(not_tl_v, 4);
                not_avg_ttr_v = _mm_srli_si128(not_avg_ttr_v, 4);

                let not_avg_ltl = _mm_avg_epu8(not_l, not_tl_v);
                let not_avg = _mm_avg_epu8(not_avg_ttr_v, not_avg_ltl);
                not_l = _mm_sub_epi8(not_avg, src_v);
                *out.add($base + 1) = _mm_cvtsi128_si32(_mm_xor_si128(not_l, all_ff_128)) as u32;

                src_v = _mm_srli_si128(src_v, 4);
                not_tl_v = _mm_srli_si128(not_tl_v, 4);
                not_avg_ttr_v = _mm_srli_si128(not_avg_ttr_v, 4);

                let not_avg_ltl = _mm_avg_epu8(not_l, not_tl_v);
                let not_avg = _mm_avg_epu8(not_avg_ttr_v, not_avg_ltl);
                not_l = _mm_sub_epi8(not_avg, src_v);
                *out.add($base + 2) = _mm_cvtsi128_si32(_mm_xor_si128(not_l, all_ff_128)) as u32;

                src_v = _mm_srli_si128(src_v, 4);
                not_tl_v = _mm_srli_si128(not_tl_v, 4);
                not_avg_ttr_v = _mm_srli_si128(not_avg_ttr_v, 4);

                let not_avg_ltl = _mm_avg_epu8(not_l, not_tl_v);
                let not_avg = _mm_avg_epu8(not_avg_ttr_v, not_avg_ltl);
                not_l = _mm_sub_epi8(not_avg, src_v);
                *out.add($base + 3) = _mm_cvtsi128_si32(_mm_xor_si128(not_l, all_ff_128)) as u32;
            };
        }

        while i + 8 <= num_pixels {
            let src = _mm256_loadu_si256(in_.add(i as usize) as *const __m256i);
            let tl = _mm256_loadu_si256(upper.offset(i as isize - 1) as *const __m256i);
            let t = _mm256_loadu_si256(upper.add(i as usize) as *const __m256i);
            let tr = _mm256_loadu_si256(upper.add(i as usize + 1) as *const __m256i);
            let not_tl = _mm256_xor_si256(tl, all_ff_256);
            let not_t = _mm256_xor_si256(t, all_ff_256);
            let not_tr = _mm256_xor_si256(tr, all_ff_256);
            let not_avg_ttr = _mm256_avg_epu8(not_t, not_tr);

            pred10_step4!(
                _mm256_castsi256_si128(src),
                _mm256_castsi256_si128(not_tl),
                _mm256_castsi256_si128(not_avg_ttr),
                i as usize
            );
            pred10_step4!(
                _mm256_extracti128_si256(src, 1),
                _mm256_extracti128_si256(not_tl, 1),
                _mm256_extracti128_si256(not_avg_ttr, 1),
                i as usize + 4
            );
            i += 8;
        }
        if i + 4 <= num_pixels {
            let src = _mm_loadu_si128(in_.add(i as usize) as *const __m128i);
            let tl = _mm_loadu_si128(upper.offset(i as isize - 1) as *const __m128i);
            let t = _mm_loadu_si128(upper.add(i as usize) as *const __m128i);
            let tr = _mm_loadu_si128(upper.add(i as usize + 1) as *const __m128i);
            let not_tl = _mm_xor_si128(tl, all_ff_128);
            let not_t = _mm_xor_si128(t, all_ff_128);
            let not_tr = _mm_xor_si128(tr, all_ff_128);
            let not_avg_ttr = _mm_avg_epu8(not_t, not_tr);
            pred10_step4!(src, not_tl, not_avg_ttr, i as usize);
            i += 4;
        }
        while i < num_pixels {
            let src = _mm_cvtsi32_si128(*in_.add(i as usize) as i32);
            let not_tl = _mm_xor_si128(
                _mm_cvtsi32_si128(*upper.offset(i as isize - 1) as i32),
                all_ff_128,
            );
            let not_t =
                _mm_xor_si128(_mm_cvtsi32_si128(*upper.add(i as usize) as i32), all_ff_128);
            let not_tr = _mm_xor_si128(
                _mm_cvtsi32_si128(*upper.add(i as usize + 1) as i32),
                all_ff_128,
            );
            let not_avg_ttr = _mm_avg_epu8(not_t, not_tr);
            let not_avg_ltl = _mm_avg_epu8(not_l, not_tl);
            let not_avg = _mm_avg_epu8(not_avg_ttr, not_avg_ltl);
            not_l = _mm_sub_epi8(not_avg, src);
            *out.add(i as usize) = _mm_cvtsi128_si32(_mm_xor_si128(not_l, all_ff_128)) as u32;
            i += 1;
        }
    }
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
        let mut l = _mm_cvtsi32_si128(*out.offset(-1) as i32);
        let mask_lo32 = _mm_cvtsi32_si128(-1);
        let mut i = 0;

        macro_rules! pred11_step4 {
            ($t:expr, $tl:expr, $src:expr, $pa:expr, $base:expr) => {
                let mut t_v = $t;
                let mut tl_v = $tl;
                let mut src_v = $src;
                let mut pa_v = $pa;

                for j in 0..4 {
                    // Keep `l` zero-extended in upper 96 bits so `pb = psadbw(l, tl0)` has
                    // no serial unpack dependency on `l`.
                    let t0 = _mm_and_si128(t_v, mask_lo32);
                    let tl0 = _mm_and_si128(tl_v, mask_lo32);
                    let src0 = _mm_and_si128(src_v, mask_lo32);
                    let pb = _mm_sad_epu8(l, tl0); // pb = sum |L - TL|
                    let mask = _mm_cmpgt_epi32(pb, pa_v);
                    let pred = _mm_blendv_epi8(t0, l, mask); // pred = (pb > pa) ? L : T
                    l = _mm_add_epi8(src0, pred);
                    *out.add($base + j) = _mm_cvtsi128_si32(l) as u32;
                    if j != 3 {
                        t_v = _mm_srli_si128(t_v, 4);
                        tl_v = _mm_srli_si128(tl_v, 4);
                        src_v = _mm_srli_si128(src_v, 4);
                        pa_v = _mm_srli_si128(pa_v, 4);
                    }
                }
            };
        }

        while i + 8 <= num_pixels {
            let t = _mm256_loadu_si256(upper.add(i as usize) as *const __m256i);
            let tl = _mm256_loadu_si256(upper.offset(i as isize - 1) as *const __m256i);
            let src = _mm256_loadu_si256(in_.add(i as usize) as *const __m256i);

            let pa = {
                // We can unpack with any value on the upper 32 bits, provided it's the
                // same on both operands (so that their sum of abs diff is zero). Here we
                // use T.
                let t_lo = _mm256_unpacklo_epi32(t, t);
                let tl_lo = _mm256_unpacklo_epi32(tl, t);
                let t_hi = _mm256_unpackhi_epi32(t, t);
                let tl_hi = _mm256_unpackhi_epi32(tl, t);
                let s_lo = _mm256_sad_epu8(t_lo, tl_lo);
                let s_hi = _mm256_sad_epu8(t_hi, tl_hi);
                _mm256_packs_epi32(s_lo, s_hi) // pa = sum |T - TL|
            };

            pred11_step4!(
                _mm256_castsi256_si128(t),
                _mm256_castsi256_si128(tl),
                _mm256_castsi256_si128(src),
                _mm256_castsi256_si128(pa),
                i as usize
            );
            pred11_step4!(
                _mm256_extracti128_si256(t, 1),
                _mm256_extracti128_si256(tl, 1),
                _mm256_extracti128_si256(src, 1),
                _mm256_extracti128_si256(pa, 1),
                i as usize + 4
            );
            i += 8;
        }
        if i + 4 <= num_pixels {
            let t = _mm_loadu_si128(upper.add(i as usize) as *const __m128i);
            let tl = _mm_loadu_si128(upper.offset(i as isize - 1) as *const __m128i);
            let src = _mm_loadu_si128(in_.add(i as usize) as *const __m128i);
            let t_lo = _mm_unpacklo_epi32(t, t);
            let tl_lo = _mm_unpacklo_epi32(tl, t);
            let t_hi = _mm_unpackhi_epi32(t, t);
            let tl_hi = _mm_unpackhi_epi32(tl, t);
            let pa = _mm_packs_epi32(_mm_sad_epu8(t_lo, tl_lo), _mm_sad_epu8(t_hi, tl_hi));
            pred11_step4!(t, tl, src, pa, i as usize);
            i += 4;
        }
        while i < num_pixels {
            let t = _mm_cvtsi32_si128(*upper.add(i as usize) as i32);
            let tl = _mm_cvtsi32_si128(*upper.offset(i as isize - 1) as i32);
            let src = _mm_cvtsi32_si128(*in_.add(i as usize) as i32);
            let t_lo = _mm_unpacklo_epi32(t, t);
            let tl_lo = _mm_unpacklo_epi32(tl, t);
            let l_lo = _mm_unpacklo_epi32(l, t);
            let pa = _mm_sad_epu8(t_lo, tl_lo);
            let pb = _mm_sad_epu8(l_lo, tl_lo);
            let mask = _mm_cmpgt_epi32(pb, pa);
            let pred = _mm_blendv_epi8(t, l, mask);
            l = _mm_add_epi8(src, pred);
            *out.add(i as usize) = _mm_cvtsi128_si32(l) as u32;
            i += 1;
        }
    }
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
        // clamp_0_255(L + T - TL) == subs_epu8(adds_epu8(L, subs_epu8(T, TL)), subs_epu8(TL, T)).
        // Cuts the serial dependency chain from 4 cycles (16-bit unpack/pack) to 3 cycles.
        let mut l = _mm_cvtsi32_si128(*out.offset(-1) as i32);
        let mut i = 0;

        macro_rules! pred12_step4 {
            ($src:expr, $pos:expr, $neg:expr, $base:expr) => {
                let mut src_v = $src;
                let mut pos_v = $pos;
                let mut neg_v = $neg;

                let pred = _mm_subs_epu8(_mm_adds_epu8(l, pos_v), neg_v);
                l = _mm_add_epi8(src_v, pred);
                *out.add($base) = _mm_cvtsi128_si32(l) as u32;

                src_v = _mm_srli_si128(src_v, 4);
                pos_v = _mm_srli_si128(pos_v, 4);
                neg_v = _mm_srli_si128(neg_v, 4);

                let pred = _mm_subs_epu8(_mm_adds_epu8(l, pos_v), neg_v);
                l = _mm_add_epi8(src_v, pred);
                *out.add($base + 1) = _mm_cvtsi128_si32(l) as u32;

                src_v = _mm_srli_si128(src_v, 4);
                pos_v = _mm_srli_si128(pos_v, 4);
                neg_v = _mm_srli_si128(neg_v, 4);

                let pred = _mm_subs_epu8(_mm_adds_epu8(l, pos_v), neg_v);
                l = _mm_add_epi8(src_v, pred);
                *out.add($base + 2) = _mm_cvtsi128_si32(l) as u32;

                src_v = _mm_srli_si128(src_v, 4);
                pos_v = _mm_srli_si128(pos_v, 4);
                neg_v = _mm_srli_si128(neg_v, 4);

                let pred = _mm_subs_epu8(_mm_adds_epu8(l, pos_v), neg_v);
                l = _mm_add_epi8(src_v, pred);
                *out.add($base + 3) = _mm_cvtsi128_si32(l) as u32;
            };
        }

        while i + 8 <= num_pixels {
            let src = _mm256_loadu_si256(in_.add(i as usize) as *const __m256i);
            let t = _mm256_loadu_si256(upper.add(i as usize) as *const __m256i);
            let tl = _mm256_loadu_si256(upper.offset(i as isize - 1) as *const __m256i);
            let pos = _mm256_subs_epu8(t, tl);
            let neg = _mm256_subs_epu8(tl, t);

            pred12_step4!(
                _mm256_castsi256_si128(src),
                _mm256_castsi256_si128(pos),
                _mm256_castsi256_si128(neg),
                i as usize
            );
            pred12_step4!(
                _mm256_extracti128_si256(src, 1),
                _mm256_extracti128_si256(pos, 1),
                _mm256_extracti128_si256(neg, 1),
                i as usize + 4
            );
            i += 8;
        }
        if i + 4 <= num_pixels {
            let src = _mm_loadu_si128(in_.add(i as usize) as *const __m128i);
            let t = _mm_loadu_si128(upper.add(i as usize) as *const __m128i);
            let tl = _mm_loadu_si128(upper.offset(i as isize - 1) as *const __m128i);
            let pos = _mm_subs_epu8(t, tl);
            let neg = _mm_subs_epu8(tl, t);
            pred12_step4!(src, pos, neg, i as usize);
            i += 4;
        }
        while i < num_pixels {
            let src = _mm_cvtsi32_si128(*in_.add(i as usize) as i32);
            let t = _mm_cvtsi32_si128(*upper.add(i as usize) as i32);
            let tl = _mm_cvtsi32_si128(*upper.offset(i as isize - 1) as i32);
            let pos = _mm_subs_epu8(t, tl);
            let neg = _mm_subs_epu8(tl, t);
            let pred = _mm_subs_epu8(_mm_adds_epu8(l, pos), neg);
            l = _mm_add_epi8(src, pred);
            *out.add(i as usize) = _mm_cvtsi128_si32(l) as u32;
            i += 1;
        }
    }
}

/// Predictor13: ClampedAddSubtractHalf.
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn predictor_add13_avx2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let mut l = _mm_unpacklo_epi8(_mm_cvtsi32_si128(*out.offset(-1) as i32), zero);
        let mut i = 0;

        macro_rules! pred13_step {
            ($t16:expr, $tl16:expr, $src:expr, $idx:expr) => {
                let avg = _mm_srli_epi16(_mm_add_epi16(l, $t16), 1);
                let diff = _mm_sub_epi16(avg, $tl16);
                let bgt_a = _mm_cmpgt_epi16($tl16, avg);
                let half = _mm_srai_epi16(_mm_sub_epi16(diff, bgt_a), 1);
                let pred = _mm_packus_epi16(_mm_add_epi16(avg, half), zero);
                let res = _mm_add_epi8($src, pred);
                *out.add($idx) = _mm_cvtsi128_si32(res) as u32;
                l = _mm_unpacklo_epi8(res, zero);
            };
        }

        while i + 4 <= num_pixels {
            let mut src = _mm_loadu_si128(in_.add(i as usize) as *const __m128i);
            let t = _mm_loadu_si128(upper.add(i as usize) as *const __m128i);
            let tl = _mm_loadu_si128(upper.offset(i as isize - 1) as *const __m128i);
            let t_lo = _mm_unpacklo_epi8(t, zero);
            let t_hi = _mm_unpackhi_epi8(t, zero);
            let tl_lo = _mm_unpacklo_epi8(tl, zero);
            let tl_hi = _mm_unpackhi_epi8(tl, zero);

            pred13_step!(t_lo, tl_lo, src, i as usize);
            src = _mm_srli_si128(src, 4);
            pred13_step!(_mm_srli_si128(t_lo, 8), _mm_srli_si128(tl_lo, 8), src, i as usize + 1);
            src = _mm_srli_si128(src, 4);
            pred13_step!(t_hi, tl_hi, src, i as usize + 2);
            src = _mm_srli_si128(src, 4);
            pred13_step!(_mm_srli_si128(t_hi, 8), _mm_srli_si128(tl_hi, 8), src, i as usize + 3);
            i += 4;
        }
        while i < num_pixels {
            let src = _mm_cvtsi32_si128(*in_.add(i as usize) as i32);
            let t16 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(*upper.add(i as usize) as i32), zero);
            let tl16 = _mm_unpacklo_epi8(
                _mm_cvtsi32_si128(*upper.offset(i as isize - 1) as i32),
                zero,
            );
            pred13_step!(t16, tl16, src, i as usize);
            i += 1;
        }
    }
}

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
        while i + 32 <= num_pixels {
            let in0 = _mm256_loadu_si256(src.add(i as usize) as *const __m256i);
            let in1 = _mm256_loadu_si256(src.add(i as usize + 8) as *const __m256i);
            let in2 = _mm256_loadu_si256(src.add(i as usize + 16) as *const __m256i);
            let in3 = _mm256_loadu_si256(src.add(i as usize + 24) as *const __m256i);
            let out0 = _mm256_add_epi8(in0, _mm256_shuffle_epi8(in0, cst_shuffle));
            let out1 = _mm256_add_epi8(in1, _mm256_shuffle_epi8(in1, cst_shuffle));
            let out2 = _mm256_add_epi8(in2, _mm256_shuffle_epi8(in2, cst_shuffle));
            let out3 = _mm256_add_epi8(in3, _mm256_shuffle_epi8(in3, cst_shuffle));
            _mm256_storeu_si256(dst.add(i as usize) as *mut __m256i, out0);
            _mm256_storeu_si256(dst.add(i as usize + 8) as *mut __m256i, out1);
            _mm256_storeu_si256(dst.add(i as usize + 16) as *mut __m256i, out2);
            _mm256_storeu_si256(dst.add(i as usize + 24) as *mut __m256i, out3);
            i += 32;
        }
        while i + 8 <= num_pixels {
            let in_ = _mm256_loadu_si256(src.add(i as usize) as *const __m256i); // argb
            let in_0g0g = _mm256_shuffle_epi8(in_, cst_shuffle); // 0g0g
            let out = _mm256_add_epi8(in_, in_0g0g);
            _mm256_storeu_si256(dst.add(i as usize) as *mut __m256i, out);
            i += 8;
        }
        if i + 4 <= num_pixels {
            let in_ = _mm_loadu_si128(src.add(i as usize) as *const __m128i);
            let out =
                _mm_add_epi8(in_, _mm_shuffle_epi8(in_, _mm256_castsi256_si128(cst_shuffle)));
            _mm_storeu_si128(dst.add(i as usize) as *mut __m128i, out);
            i += 4;
        }
        if i != num_pixels {
            vp8l_add_green_to_blue_and_red_rust(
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
        );
        let mults_b2 = _mm256_set1_epi32((cst!(red_to_blue) as u32 & 0xffff) as c_int);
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
        while i + 16 <= num_pixels {
            let a0 = _mm256_loadu_si256(src.add(i as usize) as *const __m256i);
            let a1 = _mm256_loadu_si256(src.add(i as usize + 8) as *const __m256i);
            let b0 = _mm256_shuffle_epi8(a0, perm1);
            let b1 = _mm256_shuffle_epi8(a1, perm1);
            let c0 = _mm256_mulhi_epi16(b0, mults_rb);
            let c1 = _mm256_mulhi_epi16(b1, mults_rb);
            let d0 = _mm256_add_epi8(a0, c0);
            let d1 = _mm256_add_epi8(a1, c1);
            let e0 = _mm256_shuffle_epi8(d0, perm2);
            let e1 = _mm256_shuffle_epi8(d1, perm2);
            let f0 = _mm256_mulhi_epi16(e0, mults_b2);
            let f1 = _mm256_mulhi_epi16(e1, mults_b2);
            let g0 = _mm256_add_epi8(d0, f0);
            let g1 = _mm256_add_epi8(d1, f1);
            let out0 = _mm256_blendv_epi8(g0, a0, mask_ag);
            let out1 = _mm256_blendv_epi8(g1, a1, mask_ag);
            _mm256_storeu_si256(dst.add(i as usize) as *mut __m256i, out0);
            _mm256_storeu_si256(dst.add(i as usize + 8) as *mut __m256i, out1);
            i += 16;
        }
        if i + 8 <= num_pixels {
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
        if i + 4 <= num_pixels {
            let a = _mm_loadu_si128(src.add(i as usize) as *const __m128i);
            let b = _mm_shuffle_epi8(a, _mm256_castsi256_si128(perm1));
            let c = _mm_mulhi_epi16(b, _mm256_castsi256_si128(mults_rb));
            let d = _mm_add_epi8(a, c);
            let e = _mm_shuffle_epi8(d, _mm256_castsi256_si128(perm2));
            let f = _mm_mulhi_epi16(e, _mm256_castsi256_si128(mults_b2));
            let g = _mm_add_epi8(d, f);
            let out = _mm_blendv_epi8(g, a, _mm256_castsi256_si128(mask_ag));
            _mm_storeu_si128(dst.add(i as usize) as *mut __m128i, out);
            i += 4;
        }
        // Fall-back to Rust-version for left-overs.
        if i != num_pixels {
            vp8l_transform_color_inverse_rust(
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
pub(crate) unsafe fn convert_bgra_to_rgb_avx2(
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
pub(crate) unsafe fn convert_bgra_to_bgr_avx2(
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
pub(crate) unsafe fn convert_bgra_to_rgba_avx2(
    mut src: *const u32, // WEBP_RESTRICT
    mut num_pixels: c_int,
    mut dst: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        let shuf = _mm256_set_epi8(
            15, 12, 13, 14, 11, 8, 9, 10, 7, 4, 5, 6, 3, 0, 1, 2, 15, 12, 13, 14, 11, 8, 9, 10, 7,
            4, 5, 6, 3, 0, 1, 2,
        );
        while num_pixels >= 32 {
            let a0 = _mm256_loadu_si256(src.add(0) as *const __m256i);
            let a1 = _mm256_loadu_si256(src.add(8) as *const __m256i);
            let a2 = _mm256_loadu_si256(src.add(16) as *const __m256i);
            let a3 = _mm256_loadu_si256(src.add(24) as *const __m256i);
            let b0 = _mm256_shuffle_epi8(a0, shuf);
            let b1 = _mm256_shuffle_epi8(a1, shuf);
            let b2 = _mm256_shuffle_epi8(a2, shuf);
            let b3 = _mm256_shuffle_epi8(a3, shuf);
            _mm256_storeu_si256(dst.add(0) as *mut __m256i, b0);
            _mm256_storeu_si256(dst.add(32) as *mut __m256i, b1);
            _mm256_storeu_si256(dst.add(64) as *mut __m256i, b2);
            _mm256_storeu_si256(dst.add(96) as *mut __m256i, b3);
            src = src.add(32);
            dst = dst.add(128);
            num_pixels -= 32;
        }
        while num_pixels >= 8 {
            let a = _mm256_loadu_si256(src as *const __m256i);
            let b = _mm256_shuffle_epi8(a, shuf);
            _mm256_storeu_si256(dst as *mut __m256i, b);
            src = src.add(8);
            dst = dst.add(32);
            num_pixels -= 8;
        }
        if num_pixels >= 4 {
            let a = _mm_loadu_si128(src as *const __m128i);
            let b = _mm_shuffle_epi8(a, _mm256_castsi256_si128(shuf));
            _mm_storeu_si128(dst as *mut __m128i, b);
            src = src.add(4);
            dst = dst.add(16);
            num_pixels -= 4;
        }
        // left-overs
        if num_pixels > 0 {
            vp8l_convert_bgra_to_rgba_rust(src, num_pixels, dst);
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
        VP8LPredictorsAdd[5] = Some(predictor_add5_avx2);
        VP8LPredictorsAdd[6] = Some(predictor_add6_avx2);
        VP8LPredictorsAdd[7] = Some(predictor_add7_avx2);
        VP8LPredictorsAdd[8] = Some(predictor_add8_avx2);
        VP8LPredictorsAdd[9] = Some(predictor_add9_avx2);
        VP8LPredictorsAdd[10] = Some(predictor_add10_avx2);
        VP8LPredictorsAdd[11] = Some(predictor_add11_avx2);
        VP8LPredictorsAdd[12] = Some(predictor_add12_avx2);
        VP8LPredictorsAdd[13] = Some(predictor_add13_avx2);

        VP8LAddGreenToBlueAndRed = Some(add_green_to_blue_and_red_avx2);
        VP8LTransformColorInverse = Some(transform_colors_inverse_avx2);
        VP8LConvertBGRAToRGB = Some(convert_bgra_to_rgb_avx2);
        VP8LConvertBGRAToRGBA = Some(convert_bgra_to_rgba_avx2);
        VP8LConvertBGRAToBGR = Some(convert_bgra_to_bgr_avx2);
    }
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
pub unsafe fn VP8LDspInitAVX2() {}
