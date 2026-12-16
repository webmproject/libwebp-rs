// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE2 variant of methods for lossless decoder

#![allow(edition_2024_expr_fragment_specifier)]

#[cfg(target_feature = "sse2")]
use crate::dsp::{
    convert_bgra_to_bgr_avx2, convert_bgra_to_rgb_avx2, convert_bgra_to_rgba_avx2,
    get_vp8_cpu_info, vp8_planar_to24b_sse2, vp8l_32b_to_planar_sse2, CPUFeature, WEBP_USE_AVX2,
    _MM_SHUFFLE,
};
use crate::dsp::{
    vp8l_add_green_to_blue_and_red_rust, vp8l_convert_bgra_to_bgr_rust,
    vp8l_convert_bgra_to_rgb565_rust, vp8l_convert_bgra_to_rgb_rust,
    vp8l_convert_bgra_to_rgba4444_rust, vp8l_convert_bgra_to_rgba_rust,
    vp8l_transform_color_inverse_rust, VP8LAddGreenToBlueAndRed, VP8LAddGreenToBlueAndRed_SSE,
    VP8LConvertBGRAToBGR, VP8LConvertBGRAToBGR_SSE, VP8LConvertBGRAToRGB, VP8LConvertBGRAToRGB565,
    VP8LConvertBGRAToRGBA, VP8LConvertBGRAToRGBA4444, VP8LConvertBGRAToRGBA_SSE,
    VP8LConvertBGRAToRGB_SSE, VP8LMultipliers, VP8LPredictors, VP8LPredictorsAdd,
    VP8LPredictorsAdd_C, VP8LPredictorsAdd_SSE, VP8LTransformColorInverse,
    VP8LTransformColorInverse_SSE,
};
use crate::generate_predictor_add;
use crate::webp::format_constants::ARGB_BLACK;
use libc::c_int;
use std::ptr;

#[cfg(target_feature = "sse2")]
use std::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_add_epi8, _mm_adds_epu8, _mm_and_si128, _mm_andnot_si128,
    _mm_avg_epu8, _mm_cmpgt_epi16, _mm_cmpgt_epi32, _mm_cvtsi128_si32, _mm_cvtsi32_si128,
    _mm_loadu_si128, _mm_mulhi_epi16, _mm_or_si128, _mm_packs_epi32, _mm_packus_epi16,
    _mm_sad_epu8, _mm_set1_epi32, _mm_set1_epi8, _mm_set_epi32, _mm_setzero_si128,
    _mm_shuffle_epi32, _mm_shufflehi_epi16, _mm_shufflelo_epi16, _mm_slli_epi16, _mm_slli_si128,
    _mm_srai_epi16, _mm_srli_epi16, _mm_srli_epi32, _mm_srli_epi64, _mm_srli_si128,
    _mm_storel_epi64, _mm_storeu_si128, _mm_sub_epi16, _mm_sub_epi8, _mm_subs_epu8,
    _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpackhi_epi8, _mm_unpacklo_epi32,
    _mm_unpacklo_epi64, _mm_unpacklo_epi8, _mm_xor_si128,
};

//------------------------------------------------------------------------------
// Predictor Transform

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn clamped_add_subtract_full_sse2(c0: u32, c1: u32, c2: u32) -> u32 {
    unsafe {
        let zero = _mm_setzero_si128();
        let c0 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(c0 as i32), zero);
        let c1 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(c1 as i32), zero);
        let c2 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(c2 as i32), zero);
        let v1 = _mm_add_epi16(c0, c1);
        let v2 = _mm_sub_epi16(v1, c2);
        let b = _mm_packus_epi16(v2, v2);
        _mm_cvtsi128_si32(b) as u32
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn clamped_add_subtract_half_sse2(c0: u32, c1: u32, c2: u32) -> u32 {
    unsafe {
        let zero = _mm_setzero_si128();
        let c0 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(c0 as i32), zero);
        let c1 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(c1 as i32), zero);
        let b0 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(c2 as i32), zero);
        let avg = _mm_add_epi16(c1, c0);
        let a0 = _mm_srli_epi16(avg, 1);
        let a1 = _mm_sub_epi16(a0, b0);
        let bgt_a = _mm_cmpgt_epi16(b0, a0);
        let a2 = _mm_sub_epi16(a1, bgt_a);
        let a3 = _mm_srai_epi16(a2, 1);
        let a4 = _mm_add_epi16(a0, a3);
        let a5 = _mm_packus_epi16(a4, a4);
        _mm_cvtsi128_si32(a5) as u32
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn select_sse2(a: u32, b: u32, c: u32) -> u32 {
    unsafe {
        let zero = _mm_setzero_si128();
        let a0 = _mm_cvtsi32_si128(a as i32);
        let b0 = _mm_cvtsi32_si128(b as i32);
        let c0 = _mm_cvtsi32_si128(c as i32);
        let ac0 = _mm_subs_epu8(a0, c0);
        let ca0 = _mm_subs_epu8(c0, a0);
        let bc0 = _mm_subs_epu8(b0, c0);
        let cb0 = _mm_subs_epu8(c0, b0);
        let ac = _mm_or_si128(ac0, ca0);
        let bc = _mm_or_si128(bc0, cb0);
        let pa = _mm_unpacklo_epi8(ac, zero); // |a - c|
        let pb = _mm_unpacklo_epi8(bc, zero); // |b - c|
        let diff = _mm_sub_epi16(pb, pa);
        let mut out = [0i16; 8];
        _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, diff);
        let pa_minus_pb = out[0] as i32 + out[1] as i32 + out[2] as i32 + out[3] as i32;
        if pa_minus_pb <= 0 {
            a
        } else {
            b
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn average2_m128i(a0: &__m128i, a1: &__m128i) -> __m128i {
    unsafe {
        // (a + b) >> 1 = ((a + b + 1) >> 1) - ((a ^ b) & 1)
        let ones = _mm_set1_epi8(1);
        let avg1 = _mm_avg_epu8(*a0, *a1);
        let one = _mm_and_si128(_mm_xor_si128(*a0, *a1), ones);
        _mm_sub_epi8(avg1, one)
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn average2_uint32_16_sse2(a0: u32, a1: u32) -> __m128i {
    unsafe {
        let zero = _mm_setzero_si128();
        let a0 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(a0 as i32), zero);
        let a1 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(a1 as i32), zero);
        let sum = _mm_add_epi16(a1, a0);
        _mm_srli_epi16(sum, 1)
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn average2_sse2(a0: u32, a1: u32) -> u32 {
    unsafe {
        // (a + b) >> 1 = ~pavgb(~a, ~b)
        let a0 = _mm_cvtsi32_si128((!a0) as i32);
        let a1 = _mm_cvtsi32_si128((!a1) as i32);
        !(_mm_cvtsi128_si32(_mm_avg_epu8(a0, a1)) as u32)
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn average3_sse2(a0: u32, a1: u32, a2: u32) -> u32 {
    unsafe {
        let zero = _mm_setzero_si128();
        let avg1 = average2_uint32_16_sse2(a0, a2);
        let a1 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(a1 as i32), zero);
        let sum = _mm_add_epi16(avg1, a1);
        let avg2 = _mm_srli_epi16(sum, 1);
        let a2 = _mm_packus_epi16(avg2, avg2);
        _mm_cvtsi128_si32(a2) as u32
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn average4_sse2(a0: u32, a1: u32, a2: u32, a3: u32) -> u32 {
    unsafe {
        let avg1 = average2_uint32_16_sse2(a0, a1);
        let avg2 = average2_uint32_16_sse2(a2, a3);
        let sum = _mm_add_epi16(avg2, avg1);
        let avg3 = _mm_srli_epi16(sum, 1);
        let a0 = _mm_packus_epi16(avg3, avg3);
        _mm_cvtsi128_si32(a0) as u32
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn predictor5_sse2(left: *const u32, top: *const u32) -> u32 {
    unsafe { average3_sse2(*left, *top.add(0), *top.add(1)) }
}
#[cfg(target_feature = "sse2")]
unsafe fn predictor6_sse2(left: *const u32, top: *const u32) -> u32 {
    unsafe { average2_sse2(*left, *top.offset(-1)) }
}
#[cfg(target_feature = "sse2")]
unsafe fn predictor7_sse2(left: *const u32, top: *const u32) -> u32 {
    unsafe { average2_sse2(*left, *top.add(0)) }
}
#[cfg(target_feature = "sse2")]
unsafe fn predictor8_sse2(_left: *const u32, top: *const u32) -> u32 {
    unsafe { average2_sse2(*top.offset(-1), *top.add(0)) }
}
#[cfg(target_feature = "sse2")]
unsafe fn predictor9_sse2(_left: *const u32, top: *const u32) -> u32 {
    unsafe { average2_sse2(*top.add(0), *top.add(1)) }
}
#[cfg(target_feature = "sse2")]
unsafe fn predictor10_sse2(left: *const u32, top: *const u32) -> u32 {
    unsafe { average4_sse2(*left, *top.offset(-1), *top.add(0), *top.add(1)) }
}
#[cfg(target_feature = "sse2")]
unsafe fn predictor11_sse2(left: *const u32, top: *const u32) -> u32 {
    unsafe { select_sse2(*top.add(0), *left, *top.offset(-1)) }
}
#[cfg(target_feature = "sse2")]
unsafe fn predictor12_sse2(left: *const u32, top: *const u32) -> u32 {
    unsafe { clamped_add_subtract_full_sse2(*left, *top.add(0), *top.offset(-1)) }
}
#[cfg(target_feature = "sse2")]
unsafe fn predictor13_sse2(left: *const u32, top: *const u32) -> u32 {
    unsafe { clamped_add_subtract_half_sse2(*left, *top.add(0), *top.offset(-1)) }
}

// Batch versions of those functions.

/// Predictor0: ARGB_BLACK.
#[cfg(target_feature = "sse2")]
unsafe fn predcitor_add0_sse2(
    in_: *const u32,
    _upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let black = _mm_set1_epi32(ARGB_BLACK as i32);
        let safe_pixels = (num_pixels.max(0) & !3) as usize;
        for i in (0..safe_pixels).step_by(4) {
            let src = _mm_loadu_si128(in_.add(i) as *const __m128i);
            let res = _mm_add_epi8(src, black);
            _mm_storeu_si128(out.add(i) as *mut __m128i, res);
        }
        if safe_pixels != num_pixels as usize {
            VP8LPredictorsAdd_C[0].expect("VP8LPredictorsAdd_C[0] must be set")(
                in_.add(safe_pixels),
                ptr::null(),
                num_pixels - safe_pixels as c_int,
                out.add(safe_pixels),
            );
        }
    }
}

/// Predictor1: left.
#[cfg(target_feature = "sse2")]
unsafe fn predictor_add1_sse2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut prev = _mm_set1_epi32(*out.offset(-1) as i32);
        let safe_pixels = (num_pixels.max(0) & !3) as usize;
        for i in (0..safe_pixels).step_by(4) {
            // a | b | c | d
            let src = _mm_loadu_si128(in_.add(i) as *const __m128i);
            // 0 | a | b | c
            let shift0 = _mm_slli_si128(src, 4);
            // a | a + b | b + c | c + d
            let sum0 = _mm_add_epi8(src, shift0);
            // 0 | 0 | a | a + b
            let shift1 = _mm_slli_si128(sum0, 8);
            // a | a + b | a + b + c | a + b + c + d
            let sum1 = _mm_add_epi8(sum0, shift1);
            let res = _mm_add_epi8(sum1, prev);
            _mm_storeu_si128(out.add(i) as *mut __m128i, res);
            // replicate prev output on the four lanes
            prev = _mm_shuffle_epi32(res, (3 << 0) | (3 << 2) | (3 << 4) | (3 << 6));
        }
        if safe_pixels != num_pixels as usize {
            VP8LPredictorsAdd_C[1].expect("VP8LPredictorsAdd_C[1] must be set")(
                in_.add(safe_pixels),
                upper.add(safe_pixels),
                num_pixels - safe_pixels as c_int,
                out.add(safe_pixels),
            );
        }
    }
}

/// Macro that adds 32-bit integers from IN using mod 256 arithmetic
/// per 8 bit channel.
macro_rules! generate_predictor_1 {
    ($name:ident, $idx:expr, $offset:expr) => {
        #[cfg(target_feature = "sse2")]
        unsafe fn $name(
            in_: *const u32,
            upper: *const u32,
            num_pixels: c_int,
            out: *mut u32, // WEBP_RESTRICT
        ) {
            unsafe {
                let safe_pixels = (num_pixels.max(0) & !3) as usize;
                for i in (0..safe_pixels).step_by(4) {
                    let src = _mm_loadu_si128(in_.add(i) as *const __m128i);
                    let other =
                        _mm_loadu_si128(upper.offset(i as isize + $offset) as *const __m128i);
                    let res = _mm_add_epi8(src, other);
                    _mm_storeu_si128(out.add(i) as *mut __m128i, res);
                }
                if safe_pixels != num_pixels as usize {
                    VP8LPredictorsAdd_C[$idx].expect("VP8LPredictorsAdd_C[$idx] must be set")(
                        in_.add(safe_pixels),
                        upper.add(safe_pixels),
                        num_pixels - safe_pixels as c_int,
                        out.add(safe_pixels),
                    );
                }
            }
        }
    };
}

/// Predictor2: Top.
generate_predictor_1!(predictor_add2_sse2, 2, 0);
/// Predictor3: Top-right.
generate_predictor_1!(predictor_add3_sse2, 3, 1);
/// Predictor4: Top-left.
generate_predictor_1!(predictor_add4_sse2, 4, -1);

/// Due to averages with integers, values cannot be accumulated in parallel for
/// predictors 5 to 7.
#[cfg(target_feature = "sse2")]
generate_predictor_add!(predictor5_sse2, predictor_add5_sse2);
#[cfg(target_feature = "sse2")]
generate_predictor_add!(predictor6_sse2, predictor_add6_sse2);
#[cfg(target_feature = "sse2")]
generate_predictor_add!(predictor7_sse2, predictor_add7_sse2);

macro_rules! generate_predictor_2 {
    ($name:ident, $idx:expr, $offset:expr) => {
        #[cfg(target_feature = "sse2")]
        unsafe fn $name(
            in_: *const u32,
            upper: *const u32,
            num_pixels: c_int,
            out: *mut u32, // WEBP_RESTRICT
        ) {
            unsafe {
                let safe_pixels = (num_pixels.max(0) & !3) as usize;
                for i in (0..safe_pixels).step_by(4) {
                    let tother =
                        _mm_loadu_si128(upper.offset(i as isize + $offset) as *const __m128i);
                    let t = _mm_loadu_si128(upper.add(i) as *const __m128i);
                    let src = _mm_loadu_si128(in_.add(i) as *const __m128i);
                    let avg = average2_m128i(&t, &tother);
                    let res = _mm_add_epi8(avg, src);
                    _mm_storeu_si128(out.add(i) as *mut __m128i, res);
                }
                if safe_pixels != num_pixels as usize {
                    VP8LPredictorsAdd_C[$idx].expect("VP8LPredictorsAdd_C[$idx] must be set")(
                        in_.add(safe_pixels),
                        upper.add(safe_pixels),
                        num_pixels - safe_pixels as c_int,
                        out.add(safe_pixels),
                    );
                }
            }
        }
    };
}

/// Predictor8: average TL T.
generate_predictor_2!(predictor_add8_sse2, 8, -1);
/// Predictor9: average T TR.
generate_predictor_2!(predictor_add9_sse2, 9, 1);

/// Predictor10: average of (average of (L,TL), average of (T, TR)).
#[cfg(target_feature = "sse2")]
unsafe fn predictor_add10_sse2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        // Use floor((a + b) / 2) = ~pavgb(~a, ~b) and keep not_l = ~L as the
        // loop-carried state:
        //   not_avg = pavgb(~avg_ttr, pavgb(~L, ~TL)) = ~avg
        //   ~L_next = ~(avg + src) = not_avg - src (mod 256 per byte)
        let all_ones = _mm_set1_epi8(-1);
        let mut not_l = _mm_cvtsi32_si128((!*out.offset(-1)) as i32);
        let safe_pixels = (num_pixels.max(0) & !3) as usize;
        for i in (0..safe_pixels).step_by(4) {
            let mut src = _mm_loadu_si128(in_.add(i) as *const __m128i);
            let mut not_tl = _mm_xor_si128(
                _mm_loadu_si128(upper.offset(i as isize - 1) as *const __m128i),
                all_ones,
            );
            let not_t = _mm_xor_si128(_mm_loadu_si128(upper.add(i) as *const __m128i), all_ones);
            let not_tr = _mm_xor_si128(
                _mm_loadu_si128(upper.offset(i as isize + 1) as *const __m128i),
                all_ones,
            );
            let mut not_avg_ttr = _mm_avg_epu8(not_t, not_tr);

            for out_idx in 0..4 {
                let not_avg_ltl = _mm_avg_epu8(not_l, not_tl);
                let not_avg = _mm_avg_epu8(not_avg_ttr, not_avg_ltl);
                not_l = _mm_sub_epi8(not_avg, src);
                *out.offset(i as isize + out_idx) = !(_mm_cvtsi128_si32(not_l) as u32);

                if out_idx != 3 {
                    /* Rotate the pre-computed values for the next iteration. */
                    not_avg_ttr = _mm_srli_si128(not_avg_ttr, 4);
                    not_tl = _mm_srli_si128(not_tl, 4);
                    src = _mm_srli_si128(src, 4);
                }
            }
        }
        if safe_pixels != num_pixels as usize {
            VP8LPredictorsAdd_C[10].expect("VP8LPredictorsAdd_C[10] must be set")(
                in_.add(safe_pixels),
                upper.add(safe_pixels),
                num_pixels - safe_pixels as c_int,
                out.add(safe_pixels),
            );
        }
    }
}

/// Predictor11: select.
#[cfg(target_feature = "sse2")]
unsafe fn predictor_add11_sse2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mask_lo32 = _mm_cvtsi32_si128(-1);
        let mut l = _mm_cvtsi32_si128(*out.offset(-1) as i32);
        let safe_pixels = (num_pixels.max(0) & !3) as usize;
        for i in (0..safe_pixels).step_by(4) {
            let t = _mm_loadu_si128(upper.add(i) as *const __m128i);
            let mut tl = _mm_loadu_si128(upper.offset(i as isize - 1) as *const __m128i);
            let mut src = _mm_loadu_si128(in_.add(i) as *const __m128i);
            let mut t_plus_src = _mm_add_epi8(t, src);

            let mut pa = {
                // We can unpack with any value on the upper 32 bits, provided it's the
                // same on both operands (so that their sum of abs diff is zero). Here we
                // use T.
                let t_lo = _mm_unpacklo_epi32(t, t);
                let tl_lo = _mm_unpacklo_epi32(tl, t);
                let t_hi = _mm_unpackhi_epi32(t, t);
                let tl_hi = _mm_unpackhi_epi32(tl, t);
                let s_lo = _mm_sad_epu8(t_lo, tl_lo);
                let s_hi = _mm_sad_epu8(t_hi, tl_hi);
                _mm_packs_epi32(s_lo, s_hi)
            };

            for out_idx in 0..4 {
                let tl_cur = _mm_and_si128(tl, mask_lo32);
                let src_cur = _mm_and_si128(src, mask_lo32);
                let t_plus_src_cur = _mm_and_si128(t_plus_src, mask_lo32);
                let pb = _mm_sad_epu8(l, tl_cur); /* pb = sum |L-TL| */
                let l_plus_src = _mm_add_epi8(l, src_cur);
                let diff_lt = _mm_xor_si128(l_plus_src, t_plus_src_cur);
                let mask = _mm_cmpgt_epi32(pb, pa);
                /* l = (pb > pa) ? (L + src) : (T + src), upper bytes remain 0 */
                l = _mm_xor_si128(t_plus_src_cur, _mm_and_si128(mask, diff_lt));
                *out.offset(i as isize + out_idx) = _mm_cvtsi128_si32(l) as u32;

                if out_idx != 3 {
                    /* Shift the pre-computed value for the next iteration. */
                    t_plus_src = _mm_srli_si128(t_plus_src, 4);
                    tl = _mm_srli_si128(tl, 4);
                    src = _mm_srli_si128(src, 4);
                    pa = _mm_srli_si128(pa, 4);
                }
            }
        }
        if safe_pixels != num_pixels as usize {
            VP8LPredictorsAdd_C[11].expect("VP8LPredictorsAdd_C[11] must be set")(
                in_.add(safe_pixels),
                upper.add(safe_pixels),
                num_pixels - safe_pixels as c_int,
                out.add(safe_pixels),
            );
        }
    }
}

/// Predictor12: ClampedAddSubtractFull.
#[cfg(target_feature = "sse2")]
unsafe fn predictor_add12_sse2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut l = _mm_cvtsi32_si128(*out.offset(-1) as i32);
        let safe_pixels = (num_pixels.max(0) & !3) as usize;
        for i in (0..safe_pixels).step_by(4) {
            // Load 4 pixels at a time.
            // clamp(L + T - TL, 0, 255) = subs_epu8(adds_epu8(L, subs_epu8(T, TL)), subs_epu8(TL, T))
            let mut src = _mm_loadu_si128(in_.add(i) as *const __m128i);
            let t = _mm_loadu_si128(upper.add(i) as *const __m128i);
            let tl = _mm_loadu_si128(upper.offset(i as isize - 1) as *const __m128i);
            let mut pos = _mm_subs_epu8(t, tl);
            let mut neg = _mm_subs_epu8(tl, t);

            for out_idx in 0..4 {
                let pred = _mm_subs_epu8(_mm_adds_epu8(l, pos), neg);
                l = _mm_add_epi8(src, pred);
                *out.offset(i as isize + out_idx) = _mm_cvtsi128_si32(l) as u32;

                if out_idx != 3 {
                    pos = _mm_srli_si128(pos, 4);
                    neg = _mm_srli_si128(neg, 4);
                    src = _mm_srli_si128(src, 4);
                }
            }
        }
        if safe_pixels != num_pixels as usize {
            VP8LPredictorsAdd_C[12].expect("VP8LPredictorsAdd_C[12] must be set")(
                in_.add(safe_pixels),
                upper.add(safe_pixels),
                num_pixels - safe_pixels as c_int,
                out.add(safe_pixels),
            );
        }
    }
}

/// Predictor13: ClampedAddSubtractHalf.
#[cfg(target_feature = "sse2")]
unsafe fn predictor_add13_sse2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let l8 = _mm_cvtsi32_si128(*out.offset(-1) as i32);
        let mut l = _mm_unpacklo_epi8(l8, zero);
        let safe_pixels = (num_pixels.max(0) & !3) as usize;
        for i in (0..safe_pixels).step_by(4) {
            let mut src = _mm_loadu_si128(in_.add(i) as *const __m128i);
            let t = _mm_loadu_si128(upper.add(i) as *const __m128i);
            let mut t_lo = _mm_unpacklo_epi8(t, zero);
            let mut t_hi = _mm_unpackhi_epi8(t, zero);
            let tl = _mm_loadu_si128(upper.offset(i as isize - 1) as *const __m128i);
            let mut tl_lo = _mm_unpacklo_epi8(tl, zero);
            let mut tl_hi = _mm_unpackhi_epi8(tl, zero);

            macro_rules! do_pred13 {
                ($t:expr, $tl:expr, $out_idx:expr) => {
                    let avg = _mm_add_epi16($t, l);
                    let a0 = _mm_srli_epi16(avg, 1);
                    let a1 = _mm_sub_epi16(a0, $tl);
                    let bgt_a = _mm_cmpgt_epi16($tl, a0);
                    let a2 = _mm_sub_epi16(a1, bgt_a);
                    let a3 = _mm_srai_epi16(a2, 1);
                    let a4 = _mm_add_epi16(a0, a3);
                    let pred = _mm_packus_epi16(a4, a4);
                    let res = _mm_add_epi8(src, pred);
                    *out.offset(i as isize + $out_idx) = _mm_cvtsi128_si32(res) as u32;
                    l = _mm_unpacklo_epi8(res, zero);
                };
            }

            do_pred13!(t_lo, tl_lo, 0);
            t_lo = _mm_srli_si128(t_lo, 8);
            tl_lo = _mm_srli_si128(tl_lo, 8);
            src = _mm_srli_si128(src, 4);
            do_pred13!(t_lo, tl_lo, 1);
            src = _mm_srli_si128(src, 4);
            do_pred13!(t_hi, tl_hi, 2);
            t_hi = _mm_srli_si128(t_hi, 8);
            tl_hi = _mm_srli_si128(tl_hi, 8);
            src = _mm_srli_si128(src, 4);
            do_pred13!(t_hi, tl_hi, 3);
        }
        if safe_pixels != num_pixels as usize {
            VP8LPredictorsAdd_C[13].expect("VP8LPredictorsAdd_C[13] must be set")(
                in_.add(safe_pixels),
                upper.add(safe_pixels),
                num_pixels - safe_pixels as c_int,
                out.add(safe_pixels),
            );
        }
    }
}

//------------------------------------------------------------------------------
// Subtract-Green Transform

#[cfg(target_feature = "sse2")]
unsafe fn add_green_to_blue_and_red_sse2(src: *const u32, num_pixels: c_int, dst: *mut u32) {
    unsafe {
        let safe_pixels = (num_pixels.max(0) & !3) as usize;
        let mut i = 0usize;
        while i + 8 <= safe_pixels {
            let in0 = _mm_loadu_si128(src.add(i) as *const __m128i); // argb
            let in1 = _mm_loadu_si128(src.add(i + 4) as *const __m128i);
            let a0 = _mm_srli_epi16(in0, 8); // 0 a 0 g
            let a1 = _mm_srli_epi16(in1, 8);
            let b0 = _mm_shufflelo_epi16(a0, _MM_SHUFFLE(2, 2, 0, 0));
            let b1 = _mm_shufflelo_epi16(a1, _MM_SHUFFLE(2, 2, 0, 0));
            let c0 = _mm_shufflehi_epi16(b0, _MM_SHUFFLE(2, 2, 0, 0)); // 0g0g
            let c1 = _mm_shufflehi_epi16(b1, _MM_SHUFFLE(2, 2, 0, 0));
            let out0 = _mm_add_epi8(in0, c0);
            let out1 = _mm_add_epi8(in1, c1);
            _mm_storeu_si128(dst.add(i) as *mut __m128i, out0);
            _mm_storeu_si128(dst.add(i + 4) as *mut __m128i, out1);
            i += 8;
        }
        if i < safe_pixels {
            let in_ = _mm_loadu_si128(src.add(i) as *const __m128i); // argb
            let a = _mm_srli_epi16(in_, 8); // 0 a 0 g
            let b = _mm_shufflelo_epi16(a, _MM_SHUFFLE(2, 2, 0, 0));
            let c = _mm_shufflehi_epi16(b, _MM_SHUFFLE(2, 2, 0, 0)); // 0g0g
            let out = _mm_add_epi8(in_, c);
            _mm_storeu_si128(dst.add(i) as *mut __m128i, out);
        }
        // fallthrough and finish off with plain-C
        if safe_pixels != num_pixels as usize {
            vp8l_add_green_to_blue_and_red_rust(
                src.add(safe_pixels),
                num_pixels - safe_pixels as c_int,
                dst.add(safe_pixels),
            );
        }
    }
}

//------------------------------------------------------------------------------
// Color Transform

#[cfg(target_feature = "sse2")]
unsafe fn transform_color_inverse_sse2(
    m: *const VP8LMultipliers,
    src: *const u32,
    num_pixels: c_int,
    dst: *mut u32,
) {
    unsafe {
        if (*m).green_to_red == 0
            && (*m).green_to_blue == 0
            && (*m).red_to_blue == 0
            && src == dst as *const u32
        {
            return;
        }
        // sign-extended multiplying constants, pre-shifted by 5.
        macro_rules! cst {
            ($x:ident) => {
                // sign-extend
                ((((*m).$x as i32) << 8) as i16) >> 5
            };
        }
        macro_rules! mk_cst_16 {
            ($hi:expr, $lo:expr) => {
                _mm_set1_epi32(((($hi as u32) << 16) | (($lo as u32) & 0xffff)) as i32)
            };
        }

        let mults_rb = mk_cst_16!(cst!(green_to_red), cst!(green_to_blue));
        let mults_b2 = mk_cst_16!(cst!(red_to_blue), 0);

        let mask_ag = _mm_set1_epi32(0xff00ff00u32 as i32); // alpha-green masks
        let safe_pixels = (num_pixels.max(0) & !3) as usize;
        let mut i = 0usize;
        while i + 8 <= safe_pixels {
            let in0 = _mm_loadu_si128(src.add(i) as *const __m128i); // argb
            let in1 = _mm_loadu_si128(src.add(i + 4) as *const __m128i);
            let a0 = _mm_and_si128(in0, mask_ag); // a   0   g   0
            let a1 = _mm_and_si128(in1, mask_ag);
            let b0 = _mm_shufflelo_epi16(a0, _MM_SHUFFLE(2, 2, 0, 0));
            let b1 = _mm_shufflelo_epi16(a1, _MM_SHUFFLE(2, 2, 0, 0));
            let c0 = _mm_shufflehi_epi16(b0, _MM_SHUFFLE(2, 2, 0, 0)); // g0g0
            let c1 = _mm_shufflehi_epi16(b1, _MM_SHUFFLE(2, 2, 0, 0));
            let d0 = _mm_mulhi_epi16(c0, mults_rb); // x dr  x db1
            let d1 = _mm_mulhi_epi16(c1, mults_rb);
            let e0 = _mm_add_epi8(in0, d0); // x r'  x   b'
            let e1 = _mm_add_epi8(in1, d1);
            let f0 = _mm_slli_epi16(e0, 8); // r' 0   b' 0
            let f1 = _mm_slli_epi16(e1, 8);
            let g0 = _mm_mulhi_epi16(f0, mults_b2); // x db2  0  0
            let g1 = _mm_mulhi_epi16(f1, mults_b2);
            let h0 = _mm_srli_epi32(g0, 16); // 0  0  x db2
            let h1 = _mm_srli_epi32(g1, 16);
            let i0 = _mm_add_epi8(h0, e0); // x r'  x b''
            let i1 = _mm_add_epi8(h1, e1);
            let j0 = _mm_andnot_si128(mask_ag, i0); // 0 r'  0 b''
            let j1 = _mm_andnot_si128(mask_ag, i1);
            let out0 = _mm_or_si128(j0, a0);
            let out1 = _mm_or_si128(j1, a1);
            _mm_storeu_si128(dst.add(i) as *mut __m128i, out0);
            _mm_storeu_si128(dst.add(i + 4) as *mut __m128i, out1);
            i += 8;
        }
        if i < safe_pixels {
            let in_ = _mm_loadu_si128(src.add(i) as *const __m128i); // argb
            let a = _mm_and_si128(in_, mask_ag); // a   0   g   0
            let b = _mm_shufflelo_epi16(a, _MM_SHUFFLE(2, 2, 0, 0));
            let c = _mm_shufflehi_epi16(b, _MM_SHUFFLE(2, 2, 0, 0)); // g0g0
            let d = _mm_mulhi_epi16(c, mults_rb); // x dr  x db1
            let e = _mm_add_epi8(in_, d); // x r'  x   b'
            let f = _mm_slli_epi16(e, 8); // r' 0   b' 0
            let g = _mm_mulhi_epi16(f, mults_b2); // x db2  0  0
            let h = _mm_srli_epi32(g, 16); // 0  0  x db2
            let i_ = _mm_add_epi8(h, e); // x r'  x b''
            let j = _mm_andnot_si128(mask_ag, i_); // 0 r'  0 b''
            let out = _mm_or_si128(j, a);
            _mm_storeu_si128(dst.add(i) as *mut __m128i, out);
        }
        // Fall-back to C-version for left-overs.
        if safe_pixels != num_pixels as usize {
            vp8l_transform_color_inverse_rust(
                m,
                src.add(safe_pixels),
                num_pixels - safe_pixels as c_int,
                dst.add(safe_pixels),
            );
        }
    }
}

//------------------------------------------------------------------------------
// Color-space conversion functions

#[cfg(target_feature = "sse2")]
unsafe fn convert_bgra_to_rgb_sse2(
    mut src: *const u32, // WEBP_RESTRICT
    mut num_pixels: c_int,
    mut dst: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        while num_pixels >= 32 {
            // Load the BGRA buffers.
            let in0 = _mm_loadu_si128(src.add(0) as *const __m128i);
            let in1 = _mm_loadu_si128(src.add(4) as *const __m128i);
            let in2 = _mm_loadu_si128(src.add(8) as *const __m128i);
            let in3 = _mm_loadu_si128(src.add(12) as *const __m128i);
            let in4 = _mm_loadu_si128(src.add(16) as *const __m128i);
            let in5 = _mm_loadu_si128(src.add(20) as *const __m128i);
            let in6 = _mm_loadu_si128(src.add(24) as *const __m128i);
            let in7 = _mm_loadu_si128(src.add(28) as *const __m128i);
            let [_, in1, in2, in3] = vp8l_32b_to_planar_sse2([in0, in1, in2, in3]);
            let [_, in5, in6, in7] = vp8l_32b_to_planar_sse2([in4, in5, in6, in7]);
            // At this points, in1/in5 contains red only, in2/in6 green only ...
            // Pack the colors in 24b RGB.
            let [out0, out1, out2, out3, out4, out5] =
                vp8_planar_to24b_sse2([in1, in5, in2, in6, in3, in7]);
            _mm_storeu_si128(dst.add(0) as *mut __m128i, out0);
            _mm_storeu_si128(dst.add(16) as *mut __m128i, out1);
            _mm_storeu_si128(dst.add(32) as *mut __m128i, out2);
            _mm_storeu_si128(dst.add(48) as *mut __m128i, out3);
            _mm_storeu_si128(dst.add(64) as *mut __m128i, out4);
            _mm_storeu_si128(dst.add(80) as *mut __m128i, out5);
            src = src.add(32);
            dst = dst.add(96);
            num_pixels -= 32;
        }
        // left-overs
        if num_pixels > 0 {
            vp8l_convert_bgra_to_rgb_rust(src, num_pixels, dst);
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn convert_bgra_to_rgba_sse2(
    mut src: *const u32, // WEBP_RESTRICT
    mut num_pixels: c_int,
    mut dst: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        let red_blue_mask = _mm_set1_epi32(0x00ff00ff);
        while num_pixels >= 8 {
            let a1 = _mm_loadu_si128(src.add(0) as *const __m128i);
            let a2 = _mm_loadu_si128(src.add(4) as *const __m128i);
            let b1 = _mm_and_si128(a1, red_blue_mask); // R 0 B 0
            let b2 = _mm_and_si128(a2, red_blue_mask); // R 0 B 0
            let c1 = _mm_andnot_si128(red_blue_mask, a1); // 0 G 0 A
            let c2 = _mm_andnot_si128(red_blue_mask, a2); // 0 G 0 A
            let d1 = _mm_shufflelo_epi16(b1, _MM_SHUFFLE(2, 3, 0, 1));
            let d2 = _mm_shufflelo_epi16(b2, _MM_SHUFFLE(2, 3, 0, 1));
            let e1 = _mm_shufflehi_epi16(d1, _MM_SHUFFLE(2, 3, 0, 1));
            let e2 = _mm_shufflehi_epi16(d2, _MM_SHUFFLE(2, 3, 0, 1));
            let f1 = _mm_or_si128(e1, c1);
            let f2 = _mm_or_si128(e2, c2);
            _mm_storeu_si128(dst.add(0) as *mut __m128i, f1);
            _mm_storeu_si128(dst.add(16) as *mut __m128i, f2);
            src = src.add(8);
            dst = dst.add(32);
            num_pixels -= 8;
        }
        // left-overs
        if num_pixels > 0 {
            vp8l_convert_bgra_to_rgba_rust(src, num_pixels, dst);
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn convert_bgra_to_rgba4444_sse2(
    mut src: *const u32, // WEBP_RESTRICT
    mut num_pixels: c_int,
    mut dst: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        let mask_0x0f = _mm_set1_epi8(0x0f);
        let mask_0xf0 = _mm_set1_epi8(0xf0u8 as i8);
        while num_pixels >= 8 {
            let bgra0 = _mm_loadu_si128(src.add(0) as *const __m128i); // bgra0|bgra1|bgra2|bgra3
            let bgra4 = _mm_loadu_si128(src.add(4) as *const __m128i); // bgra4|bgra5|bgra6|bgra7
            let v0l = _mm_unpacklo_epi8(bgra0, bgra4); // b0b4g0g4r0r4a0a4...
            let v0h = _mm_unpackhi_epi8(bgra0, bgra4); // b2b6g2g6r2r6a2a6...
            let v1l = _mm_unpacklo_epi8(v0l, v0h); // b0b2b4b6g0g2g4g6...
            let v1h = _mm_unpackhi_epi8(v0l, v0h); // b1b3b5b7g1g3g5g7...
            let v2l = _mm_unpacklo_epi8(v1l, v1h); // b0...b7 | g0...g7
            let v2h = _mm_unpackhi_epi8(v1l, v1h); // r0...r7 | a0...a7
            let ga0 = _mm_unpackhi_epi64(v2l, v2h); // g0...g7 | a0...a7
            let rb0 = _mm_unpacklo_epi64(v2h, v2l); // r0...r7 | b0...b7
            let ga1 = _mm_srli_epi16(ga0, 4); // g0-|g1-|...|a6-|a7-
            let rb1 = _mm_and_si128(rb0, mask_0xf0); // -r0|-r1|...|-b6|-a7
            let ga2 = _mm_and_si128(ga1, mask_0x0f); // g0-|g1-|...|a6-|a7-
            let rgba0 = _mm_or_si128(ga2, rb1); // rg0..rg7 | ba0..ba7
            let rgba1 = _mm_srli_si128(rgba0, 8); // ba0..ba7 | 0

            let rgba = if cfg!(feature = "swap_16bit_csp") {
                _mm_unpacklo_epi8(rgba1, rgba0) // barg0...barg7
            } else {
                _mm_unpacklo_epi8(rgba0, rgba1) // rgba0...rgba7
            };

            _mm_storeu_si128(dst as *mut __m128i, rgba);
            src = src.add(8);
            dst = dst.add(16);
            num_pixels -= 8;
        }
        // left-overs
        if num_pixels > 0 {
            vp8l_convert_bgra_to_rgba4444_rust(src, num_pixels, dst);
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn convert_bgra_to_rgb565_sse2(
    mut src: *const u32, // WEBP_RESTRICT
    mut num_pixels: c_int,
    mut dst: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        let mask_0xe0 = _mm_set1_epi8(0xe0u8 as i8);
        let mask_0xf8 = _mm_set1_epi8(0xf8u8 as i8);
        let mask_0x07 = _mm_set1_epi8(0x07);
        while num_pixels >= 8 {
            let bgra0 = _mm_loadu_si128(src.add(0) as *const __m128i); // bgra0|bgra1|bgra2|bgra3
            let bgra4 = _mm_loadu_si128(src.add(4) as *const __m128i); // bgra4|bgra5|bgra6|bgra7
            let v0l = _mm_unpacklo_epi8(bgra0, bgra4); // b0b4g0g4r0r4a0a4...
            let v0h = _mm_unpackhi_epi8(bgra0, bgra4); // b2b6g2g6r2r6a2a6...
            let v1l = _mm_unpacklo_epi8(v0l, v0h); // b0b2b4b6g0g2g4g6...
            let v1h = _mm_unpackhi_epi8(v0l, v0h); // b1b3b5b7g1g3g5g7...
            let v2l = _mm_unpacklo_epi8(v1l, v1h); // b0...b7 | g0...g7
            let v2h = _mm_unpackhi_epi8(v1l, v1h); // r0...r7 | a0...a7
            let ga0 = _mm_unpackhi_epi64(v2l, v2h); // g0...g7 | a0...a7
            let rb0 = _mm_unpacklo_epi64(v2h, v2l); // r0...r7 | b0...b7
            let rb1 = _mm_and_si128(rb0, mask_0xf8); // -r0..-r7|-b0..-b7
            let g_lo1 = _mm_srli_epi16(ga0, 5);
            let g_lo2 = _mm_and_si128(g_lo1, mask_0x07); // g0-...g7-|xx (3b)
            let g_hi1 = _mm_slli_epi16(ga0, 3);
            let g_hi2 = _mm_and_si128(g_hi1, mask_0xe0); // -g0...-g7|xx (3b)
            let b0 = _mm_srli_si128(rb1, 8); // -b0...-b7|0
            let rg1 = _mm_or_si128(rb1, g_lo2); // gr0...gr7|xx
            let b1 = _mm_srli_epi16(b0, 3);
            let gb1 = _mm_or_si128(b1, g_hi2); // bg0...bg7|xx

            let rgba = if cfg!(feature = "swap_16bit_csp") {
                _mm_unpacklo_epi8(gb1, rg1) // rggb0...rggb7
            } else {
                _mm_unpacklo_epi8(rg1, gb1) // bgrb0...bgrb7
            };

            _mm_storeu_si128(dst as *mut __m128i, rgba);
            src = src.add(8);
            dst = dst.add(16);
            num_pixels -= 8;
        }
        // left-overs
        if num_pixels > 0 {
            vp8l_convert_bgra_to_rgb565_rust(src, num_pixels, dst);
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn convert_bgra_to_bgr_sse2(
    mut src: *const u32, // WEBP_RESTRICT
    mut num_pixels: c_int,
    mut dst: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        let mask_l = _mm_set_epi32(0, 0x00ffffff, 0, 0x00ffffff);
        let mask_h = _mm_set_epi32(0x00ffffff, 0, 0x00ffffff, 0);
        let num_chunks =
            if num_pixels * 3 >= 26 { ((num_pixels * 3 - 26) / 24 + 1) as usize } else { 0 };
        // the last storel_epi64 below writes 8 bytes starting at offset 18
        for _ in 0..num_chunks {
            let bgra0 = _mm_loadu_si128(src.add(0) as *const __m128i); // bgra0|bgra1|bgra2|bgra3
            let bgra4 = _mm_loadu_si128(src.add(4) as *const __m128i); // bgra4|bgra5|bgra6|bgra7
            let a0l = _mm_and_si128(bgra0, mask_l); // bgr0|0|bgr0|0
            let a4l = _mm_and_si128(bgra4, mask_l); // bgr0|0|bgr0|0
            let a0h = _mm_and_si128(bgra0, mask_h); // 0|bgr0|0|bgr0
            let a4h = _mm_and_si128(bgra4, mask_h); // 0|bgr0|0|bgr0
            let b0h = _mm_srli_epi64(a0h, 8); // 000b|gr00|000b|gr00
            let b4h = _mm_srli_epi64(a4h, 8); // 000b|gr00|000b|gr00
            let c0 = _mm_or_si128(a0l, b0h); // rgbrgb00|rgbrgb00
            let c4 = _mm_or_si128(a4l, b4h); // rgbrgb00|rgbrgb00
            let c2 = _mm_srli_si128(c0, 8);
            let c6 = _mm_srli_si128(c4, 8);
            _mm_storel_epi64(dst.add(0) as *mut __m128i, c0);
            _mm_storel_epi64(dst.add(6) as *mut __m128i, c2);
            _mm_storel_epi64(dst.add(12) as *mut __m128i, c4);
            _mm_storel_epi64(dst.add(18) as *mut __m128i, c6);
            src = src.add(8);
            dst = dst.add(24);
            num_pixels -= 8;
        }
        // left-overs
        if num_pixels > 0 {
            vp8l_convert_bgra_to_bgr_rust(src, num_pixels, dst);
        }
    }
}

//------------------------------------------------------------------------------
// Entry point

#[cfg(target_feature = "sse2")]
pub unsafe fn VP8LDspInitSSE2() {
    {
        let vp8l_predictors: &mut [crate::dsp::VP8LPredictorFunc] =
            unsafe { &mut *&raw mut VP8LPredictors };
        vp8l_predictors[5] = Some(predictor5_sse2);
        vp8l_predictors[6] = Some(predictor6_sse2);
        vp8l_predictors[7] = Some(predictor7_sse2);
        vp8l_predictors[8] = Some(predictor8_sse2);
        vp8l_predictors[9] = Some(predictor9_sse2);
        vp8l_predictors[10] = Some(predictor10_sse2);
        vp8l_predictors[11] = Some(predictor11_sse2);
        vp8l_predictors[12] = Some(predictor12_sse2);
        vp8l_predictors[13] = Some(predictor13_sse2);
    }

    // SSE exports for AVX and above.
    let vp8l_predictors_add_sse: &mut [crate::dsp::VP8LPredictorAddSubFunc] =
        unsafe { &mut *&raw mut VP8LPredictorsAdd_SSE };
    vp8l_predictors_add_sse[0] = Some(predcitor_add0_sse2);
    vp8l_predictors_add_sse[1] = Some(predictor_add1_sse2);
    vp8l_predictors_add_sse[2] = Some(predictor_add2_sse2);
    vp8l_predictors_add_sse[3] = Some(predictor_add3_sse2);
    vp8l_predictors_add_sse[4] = Some(predictor_add4_sse2);
    vp8l_predictors_add_sse[5] = Some(predictor_add5_sse2);
    vp8l_predictors_add_sse[6] = Some(predictor_add6_sse2);
    vp8l_predictors_add_sse[7] = Some(predictor_add7_sse2);
    vp8l_predictors_add_sse[8] = Some(predictor_add8_sse2);
    vp8l_predictors_add_sse[9] = Some(predictor_add9_sse2);
    vp8l_predictors_add_sse[10] = Some(predictor_add10_sse2);
    vp8l_predictors_add_sse[11] = Some(predictor_add11_sse2);
    vp8l_predictors_add_sse[12] = Some(predictor_add12_sse2);
    vp8l_predictors_add_sse[13] = Some(predictor_add13_sse2);
    // padding security sentinels
    vp8l_predictors_add_sse[14] = Some(predcitor_add0_sse2);
    vp8l_predictors_add_sse[15] = Some(predcitor_add0_sse2);

    unsafe {
        VP8LPredictorsAdd = (*&raw const VP8LPredictorsAdd_SSE).clone();

        // SSE exports for AVX and above.
        VP8LAddGreenToBlueAndRed_SSE = Some(add_green_to_blue_and_red_sse2);
        VP8LTransformColorInverse_SSE = Some(transform_color_inverse_sse2);
        VP8LAddGreenToBlueAndRed = VP8LAddGreenToBlueAndRed_SSE;
        VP8LTransformColorInverse = VP8LTransformColorInverse_SSE;

        VP8LConvertBGRAToRGB = Some(convert_bgra_to_rgb_sse2);
        VP8LConvertBGRAToRGBA = Some(convert_bgra_to_rgba_sse2);
        VP8LConvertBGRAToRGBA4444 = Some(convert_bgra_to_rgba4444_sse2);
        VP8LConvertBGRAToRGB565 = Some(convert_bgra_to_rgb565_sse2);
        VP8LConvertBGRAToBGR = Some(convert_bgra_to_bgr_sse2);

        VP8LConvertBGRAToRGB_SSE = Some(convert_bgra_to_rgb_sse2);
        VP8LConvertBGRAToRGBA_SSE = Some(convert_bgra_to_rgba_sse2);
        VP8LConvertBGRAToBGR_SSE = Some(convert_bgra_to_bgr_sse2);

        if WEBP_USE_AVX2
            && get_vp8_cpu_info().map_or(false, |cpu_info| cpu_info(CPUFeature::Avx2) != 0)
        {
            VP8LConvertBGRAToRGB = Some(convert_bgra_to_rgb_avx2);
            VP8LConvertBGRAToRGBA = Some(convert_bgra_to_rgba_avx2);
            VP8LConvertBGRAToBGR = Some(convert_bgra_to_bgr_avx2);
        }
    }
}

#[cfg(not(target_feature = "sse2"))]
pub unsafe fn VP8LDspInitSSE2() {}
