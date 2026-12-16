// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE2 version of some decoding functions (idct, loop filtering).

use crate::dec::VP8Decoder;
#[cfg(target_feature = "sse2")]
use crate::dsp::vp8_transpose_2_4x4_16b;
use crate::dsp::{webp_transform_ac3_mul1, webp_transform_ac3_mul2, Vp8DecDsp, BPS};
use crate::utils::{WebPInt32ToMem, WebPMemToInt32};
use libc::{c_int, c_void};
use std::ptr;

#[cfg(target_feature = "sse2")]
use std::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_add_epi8, _mm_adds_epi16, _mm_adds_epi8, _mm_adds_epu8,
    _mm_and_si128, _mm_andnot_si128, _mm_avg_epu8, _mm_cmpeq_epi8, _mm_cvtsi128_si32,
    _mm_cvtsi32_si128, _mm_insert_epi16, _mm_loadl_epi64, _mm_loadu_si128, _mm_max_epu8,
    _mm_mulhi_epi16, _mm_or_si128, _mm_packs_epi16, _mm_packus_epi16, _mm_sad_epu8, _mm_set1_epi16,
    _mm_set1_epi8, _mm_set_epi16, _mm_set_epi32, _mm_setzero_si128, _mm_shuffle_epi32,
    _mm_slli_si128, _mm_srai_epi16, _mm_srli_epi16, _mm_srli_si128, _mm_storel_epi64,
    _mm_storeu_si128, _mm_sub_epi16, _mm_sub_epi8, _mm_subs_epi16, _mm_subs_epi8, _mm_subs_epu8,
    _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpackhi_epi8,
    _mm_unpacklo_epi16, _mm_unpacklo_epi32, _mm_unpacklo_epi64, _mm_unpacklo_epi8, _mm_xor_si128,
};

// The 3-coeff sparse transform in SSE2 is not really faster than the plain-C
// one it seems => disable it by default. Uncomment the following to enable:
const USE_TRANSFORM_AC3: bool = false; // ALTERNATE_CODE

//------------------------------------------------------------------------------
// Transforms (Paragraph 14.4)

#[cfg(target_feature = "sse2")]
#[inline(always)]
pub(crate) unsafe fn transform_dc_inline_sse2(in_: *const i16, dst: *mut u8) {
    unsafe {
        let dc = _mm_set1_epi16((*in_ as c_int + 4) as i16 >> 3);
        let zero = _mm_setzero_si128();
        let d0 = _mm_cvtsi32_si128(WebPMemToInt32(dst.add(0 * BPS as usize)));
        let d1 = _mm_cvtsi32_si128(WebPMemToInt32(dst.add(1 * BPS as usize)));
        let d2 = _mm_cvtsi32_si128(WebPMemToInt32(dst.add(2 * BPS as usize)));
        let d3 = _mm_cvtsi32_si128(WebPMemToInt32(dst.add(3 * BPS as usize)));
        let d01 = _mm_unpacklo_epi8(_mm_unpacklo_epi32(d0, d1), zero);
        let d23 = _mm_unpacklo_epi8(_mm_unpacklo_epi32(d2, d3), zero);
        let p = _mm_packus_epi16(_mm_add_epi16(d01, dc), _mm_add_epi16(d23, dc));
        WebPInt32ToMem(dst.add(0 * BPS as usize), _mm_cvtsi128_si32(p));
        WebPInt32ToMem(dst.add(1 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(p, 4)));
        WebPInt32ToMem(dst.add(2 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(p, 8)));
        WebPInt32ToMem(dst.add(3 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(p, 12)));
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn transform_dc_sse2(in_: *const i16, dst: *mut u8) {
    unsafe { transform_dc_inline_sse2(in_, dst) };
}

#[cfg(target_feature = "sse2")]
#[inline(always)]
pub(crate) unsafe fn transform_one_inline_sse2(in_: *const i16, dst: *mut u8) {
    unsafe { transform_sse2_impl::<false>(in_, dst) };
}

#[cfg(target_feature = "sse2")]
#[inline(always)]
pub(crate) unsafe fn transform_two_inline_sse2(in_: *const i16, dst: *mut u8) {
    unsafe { transform_sse2_impl::<true>(in_, dst) };
}

#[cfg(target_feature = "sse2")]
#[inline(always)]
unsafe fn transform_sse2_impl<const DO_TWO: bool>(
    in_: *const i16, /* WEBP_RESTRICT */
    dst: *mut u8,    /* WEBP_RESTRICT */
) {
    let do_two = i32::from(DO_TWO);
    unsafe {
        // This implementation makes use of 16-bit fixed point versions of two
        // multiply constants:
        //    K1 = sqrt(2) * cos (pi/8) ~= 85627 / 2^16
        //    K2 = sqrt(2) * sin (pi/8) ~= 35468 / 2^16
        //
        // To be able to use signed 16-bit integers, we use the following trick to
        // have constants within range:
        // - Associated constants are obtained by subtracting the 16-bit fixed point version of one:
        //   k = K - (1 << 16)  =>  K = k + (1 << 16) K1 = 85627  =>  k1 =  20091 K2 = 35468  =>  k2
        //   = -30068
        // - The multiplication of a variable by a constant become the sum of the variable and the
        //   multiplication of that variable by the associated constant: (x * K) >> 16 = (x * (k +
        //   (1 << 16))) >> 16 = ((x * k ) >> 16) + x
        let k1 = _mm_set1_epi16(20091);
        let k2 = _mm_set1_epi16(-30068);

        // Load and concatenate the transform coefficients (we'll do two transforms
        // in parallel). In the case of only one transform, the second half of the
        // vectors will just contain random value we'll never use nor store.
        let (in0, in1, in2, in3) = {
            let in0 = _mm_loadl_epi64(in_.add(0) as *const __m128i);
            let in1 = _mm_loadl_epi64(in_.add(4) as *const __m128i);
            let in2 = _mm_loadl_epi64(in_.add(8) as *const __m128i);
            let in3 = _mm_loadl_epi64(in_.add(12) as *const __m128i);
            // a00 a10 a20 a30   x x x x
            // a01 a11 a21 a31   x x x x
            // a02 a12 a22 a32   x x x x
            // a03 a13 a23 a33   x x x x
            if do_two != 0 {
                let in_b0 = _mm_loadl_epi64(in_.add(16) as *const __m128i);
                let in_b1 = _mm_loadl_epi64(in_.add(20) as *const __m128i);
                let in_b2 = _mm_loadl_epi64(in_.add(24) as *const __m128i);
                let in_b3 = _mm_loadl_epi64(in_.add(28) as *const __m128i);
                // a00 a10 a20 a30   b00 b10 b20 b30
                // a01 a11 a21 a31   b01 b11 b21 b31
                // a02 a12 a22 a32   b02 b12 b22 b32
                // a03 a13 a23 a33   b03 b13 b23 b33
                (
                    _mm_unpacklo_epi64(in0, in_b0),
                    _mm_unpacklo_epi64(in1, in_b1),
                    _mm_unpacklo_epi64(in2, in_b2),
                    _mm_unpacklo_epi64(in3, in_b3),
                )
            } else {
                (in0, in1, in2, in3)
            }
        };

        // Vertical pass and subsequent transpose.
        let [t0, t1, t2, t3] = {
            // First pass, c and d calculations are longer because of the "trick"
            // multiplications.
            let a = _mm_add_epi16(in0, in2);
            let b = _mm_sub_epi16(in0, in2);
            // c = MUL(in1, K2) - MUL(in3, K1) = MUL(in1, k2) - MUL(in3, k1) + in1 - in3
            let c1 = _mm_mulhi_epi16(in1, k2);
            let c2 = _mm_mulhi_epi16(in3, k1);
            let c3 = _mm_sub_epi16(in1, in3);
            let c4 = _mm_sub_epi16(c1, c2);
            let c = _mm_add_epi16(c3, c4);
            // d = MUL(in1, K1) + MUL(in3, K2) = MUL(in1, k1) + MUL(in3, k2) + in1 + in3
            let d1 = _mm_mulhi_epi16(in1, k1);
            let d2 = _mm_mulhi_epi16(in3, k2);
            let d3 = _mm_add_epi16(in1, in3);
            let d4 = _mm_add_epi16(d1, d2);
            let d = _mm_add_epi16(d3, d4);

            // Second pass.
            let tmp0 = _mm_add_epi16(a, d);
            let tmp1 = _mm_add_epi16(b, c);
            let tmp2 = _mm_sub_epi16(b, c);
            let tmp3 = _mm_sub_epi16(a, d);

            // Transpose the two 4x4.
            vp8_transpose_2_4x4_16b([tmp0, tmp1, tmp2, tmp3])
        };

        // Horizontal pass and subsequent transpose.
        let [t0, t1, t2, t3] = {
            // First pass, c and d calculations are longer because of the "trick"
            // multiplications.
            let four = _mm_set1_epi16(4);
            let dc = _mm_add_epi16(t0, four);
            let a = _mm_add_epi16(dc, t2);
            let b = _mm_sub_epi16(dc, t2);
            // c = MUL(T1, K2) - MUL(T3, K1) = MUL(T1, k2) - MUL(T3, k1) + T1 - T3
            let c1 = _mm_mulhi_epi16(t1, k2);
            let c2 = _mm_mulhi_epi16(t3, k1);
            let c3 = _mm_sub_epi16(t1, t3);
            let c4 = _mm_sub_epi16(c1, c2);
            let c = _mm_add_epi16(c3, c4);
            // d = MUL(T1, K1) + MUL(T3, K2) = MUL(T1, k1) + MUL(T3, k2) + T1 + T3
            let d1 = _mm_mulhi_epi16(t1, k1);
            let d2 = _mm_mulhi_epi16(t3, k2);
            let d3 = _mm_add_epi16(t1, t3);
            let d4 = _mm_add_epi16(d1, d2);
            let d = _mm_add_epi16(d3, d4);

            // Second pass.
            let tmp0 = _mm_add_epi16(a, d);
            let tmp1 = _mm_add_epi16(b, c);
            let tmp2 = _mm_sub_epi16(b, c);
            let tmp3 = _mm_sub_epi16(a, d);
            let shifted0 = _mm_srai_epi16(tmp0, 3);
            let shifted1 = _mm_srai_epi16(tmp1, 3);
            let shifted2 = _mm_srai_epi16(tmp2, 3);
            let shifted3 = _mm_srai_epi16(tmp3, 3);

            // Transpose the two 4x4.
            vp8_transpose_2_4x4_16b([shifted0, shifted1, shifted2, shifted3])
        };

        // Add inverse transform to 'dst' and store.
        {
            let zero = _mm_setzero_si128();
            // Load the reference(s).
            let (dst0, dst1, dst2, dst3) = if do_two != 0 {
                // Load eight bytes/pixels per line.
                (
                    _mm_loadl_epi64(dst.add(0 * BPS as usize) as *const __m128i),
                    _mm_loadl_epi64(dst.add(1 * BPS as usize) as *const __m128i),
                    _mm_loadl_epi64(dst.add(2 * BPS as usize) as *const __m128i),
                    _mm_loadl_epi64(dst.add(3 * BPS as usize) as *const __m128i),
                )
            } else {
                // Load four bytes/pixels per line.
                (
                    _mm_cvtsi32_si128(WebPMemToInt32(dst.add(0 * BPS as usize))),
                    _mm_cvtsi32_si128(WebPMemToInt32(dst.add(1 * BPS as usize))),
                    _mm_cvtsi32_si128(WebPMemToInt32(dst.add(2 * BPS as usize))),
                    _mm_cvtsi32_si128(WebPMemToInt32(dst.add(3 * BPS as usize))),
                )
            };
            // Convert to 16b.
            let mut dst0 = _mm_unpacklo_epi8(dst0, zero);
            let mut dst1 = _mm_unpacklo_epi8(dst1, zero);
            let mut dst2 = _mm_unpacklo_epi8(dst2, zero);
            let mut dst3 = _mm_unpacklo_epi8(dst3, zero);
            // Add the inverse transform(s).
            dst0 = _mm_add_epi16(dst0, t0);
            dst1 = _mm_add_epi16(dst1, t1);
            dst2 = _mm_add_epi16(dst2, t2);
            dst3 = _mm_add_epi16(dst3, t3);
            // Unsigned saturate to 8b.
            dst0 = _mm_packus_epi16(dst0, dst0);
            dst1 = _mm_packus_epi16(dst1, dst1);
            dst2 = _mm_packus_epi16(dst2, dst2);
            dst3 = _mm_packus_epi16(dst3, dst3);
            // Store the results.
            if do_two != 0 {
                // Store eight bytes/pixels per line.
                _mm_storel_epi64(dst.add(0 * BPS as usize) as *mut __m128i, dst0);
                _mm_storel_epi64(dst.add(1 * BPS as usize) as *mut __m128i, dst1);
                _mm_storel_epi64(dst.add(2 * BPS as usize) as *mut __m128i, dst2);
                _mm_storel_epi64(dst.add(3 * BPS as usize) as *mut __m128i, dst3);
            } else {
                // Store four bytes/pixels per line.
                WebPInt32ToMem(dst.add(0 * BPS as usize), _mm_cvtsi128_si32(dst0));
                WebPInt32ToMem(dst.add(1 * BPS as usize), _mm_cvtsi128_si32(dst1));
                WebPInt32ToMem(dst.add(2 * BPS as usize), _mm_cvtsi128_si32(dst2));
                WebPInt32ToMem(dst.add(3 * BPS as usize), _mm_cvtsi128_si32(dst3));
            }
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn transform_sse2(
    in_: *const i16, /* WEBP_RESTRICT */
    dst: *mut u8,    /* WEBP_RESTRICT */
    do_two: c_int,
) {
    unsafe {
        if do_two != 0 {
            transform_sse2_impl::<true>(in_, dst);
        } else {
            transform_sse2_impl::<false>(in_, dst);
        }
    }
}

#[cfg(target_feature = "sse2")]
#[inline(always)]
pub(crate) unsafe fn transform_ac3_inline_sse2(
    in_: *const i16, /* WEBP_RESTRICT */
    dst: *mut u8,    /* WEBP_RESTRICT */
) {
    unsafe { transform_ac3_sse2(in_, dst) };
}

#[cfg(target_feature = "sse2")]
#[inline(always)]
unsafe fn transform_ac3_sse2(
    in_: *const i16, /* WEBP_RESTRICT */
    dst: *mut u8,    /* WEBP_RESTRICT */
) {
    unsafe {
        let a = _mm_set1_epi16(*in_.add(0) + 4);
        let c4 = _mm_set1_epi16(webp_transform_ac3_mul2(*in_.add(4) as c_int) as i16);
        let d4 = _mm_set1_epi16(webp_transform_ac3_mul1(*in_.add(4) as c_int) as i16);
        let c1 = webp_transform_ac3_mul2(*in_.add(1) as c_int) as i16;
        let d1 = webp_transform_ac3_mul1(*in_.add(1) as c_int) as i16;
        let cd = _mm_set_epi16(0, 0, 0, 0, -d1, -c1, c1, d1);
        let b = _mm_adds_epi16(a, cd);
        let m0 = _mm_adds_epi16(b, d4);
        let m1 = _mm_adds_epi16(b, c4);
        let m2 = _mm_subs_epi16(b, c4);
        let m3 = _mm_subs_epi16(b, d4);
        let zero = _mm_setzero_si128();
        // Load the source pixels.
        let mut dst0 = _mm_cvtsi32_si128(WebPMemToInt32(dst.add(0 * BPS as usize)));
        let mut dst1 = _mm_cvtsi32_si128(WebPMemToInt32(dst.add(1 * BPS as usize)));
        let mut dst2 = _mm_cvtsi32_si128(WebPMemToInt32(dst.add(2 * BPS as usize)));
        let mut dst3 = _mm_cvtsi32_si128(WebPMemToInt32(dst.add(3 * BPS as usize)));
        // Convert to 16b.
        dst0 = _mm_unpacklo_epi8(dst0, zero);
        dst1 = _mm_unpacklo_epi8(dst1, zero);
        dst2 = _mm_unpacklo_epi8(dst2, zero);
        dst3 = _mm_unpacklo_epi8(dst3, zero);
        // Add the inverse transform.
        dst0 = _mm_adds_epi16(dst0, _mm_srai_epi16(m0, 3));
        dst1 = _mm_adds_epi16(dst1, _mm_srai_epi16(m1, 3));
        dst2 = _mm_adds_epi16(dst2, _mm_srai_epi16(m2, 3));
        dst3 = _mm_adds_epi16(dst3, _mm_srai_epi16(m3, 3));
        // Unsigned saturate to 8b.
        dst0 = _mm_packus_epi16(dst0, dst0);
        dst1 = _mm_packus_epi16(dst1, dst1);
        dst2 = _mm_packus_epi16(dst2, dst2);
        dst3 = _mm_packus_epi16(dst3, dst3);
        // Store the results.
        WebPInt32ToMem(dst.add(0 * BPS as usize), _mm_cvtsi128_si32(dst0));
        WebPInt32ToMem(dst.add(1 * BPS as usize), _mm_cvtsi128_si32(dst1));
        WebPInt32ToMem(dst.add(2 * BPS as usize), _mm_cvtsi128_si32(dst2));
        WebPInt32ToMem(dst.add(3 * BPS as usize), _mm_cvtsi128_si32(dst3));
    }
}

//------------------------------------------------------------------------------
// Loop Filter (Paragraph 15)

/// Compute abs(p - q) = subs(p - q) OR subs(q - p)
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn mm_abs(p: __m128i, q: __m128i) -> __m128i {
    unsafe { _mm_or_si128(_mm_subs_epu8(q, p), _mm_subs_epu8(p, q)) }
}

/// Shift each byte of "x" by 3 bits while preserving by the sign bit.
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn signed_shift_8b_sse2(x: &mut __m128i) {
    unsafe {
        let zero = _mm_setzero_si128();
        let lo_0 = _mm_unpacklo_epi8(zero, *x);
        let hi_0 = _mm_unpackhi_epi8(zero, *x);
        let lo_1 = _mm_srai_epi16(lo_0, 3 + 8);
        let hi_1 = _mm_srai_epi16(hi_0, 3 + 8);
        *x = _mm_packs_epi16(lo_1, hi_1);
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn flip_sign_bit2(a: &mut __m128i, b: &mut __m128i, sign_bit: &__m128i) {
    unsafe {
        *a = _mm_xor_si128(*a, *sign_bit);
        *b = _mm_xor_si128(*b, *sign_bit);
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn flip_sign_bit4(
    a: &mut __m128i,
    b: &mut __m128i,
    c: &mut __m128i,
    d: &mut __m128i,
    sign_bit: &__m128i,
) {
    unsafe {
        flip_sign_bit2(a, b, sign_bit);
        flip_sign_bit2(c, d, sign_bit);
    }
}

/// input/output is uint8_t
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn get_not_hev_sse2(
    p1: &__m128i,
    p0: &__m128i,
    q0: &__m128i,
    q1: &__m128i,
    hev_thresh: c_int,
    not_hev: &mut __m128i,
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let t_1 = mm_abs(*p1, *p0);
        let t_2 = mm_abs(*q1, *q0);

        let h = _mm_set1_epi8(hev_thresh as i8);
        let t_max = _mm_max_epu8(t_1, t_2);

        let t_max_h = _mm_subs_epu8(t_max, h);
        *not_hev = _mm_cmpeq_epi8(t_max_h, zero); // not_hev <= t1 && not_hev <= t2
    }
}

/// input pixels are int8_t
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn get_base_delta_sse2(
    p1: &__m128i,
    p0: &__m128i,
    q0: &__m128i,
    q1: &__m128i,
    delta: &mut __m128i,
) {
    unsafe {
        // beware of addition order, for saturation!
        let p1_q1 = _mm_subs_epi8(*p1, *q1); // p1 - q1
        let q0_p0 = _mm_subs_epi8(*q0, *p0); // q0 - p0
        let s1 = _mm_adds_epi8(p1_q1, q0_p0); // p1 - q1 + 1 * (q0 - p0)
        let s2 = _mm_adds_epi8(q0_p0, s1); // p1 - q1 + 2 * (q0 - p0)
        let s3 = _mm_adds_epi8(q0_p0, s2); // p1 - q1 + 3 * (q0 - p0)
        *delta = s3;
    }
}

/// input and output are int8_t
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn do_simple_filter_sse2(p0: &mut __m128i, q0: &mut __m128i, fl: &__m128i) {
    unsafe {
        let k3 = _mm_set1_epi8(3);
        let k4 = _mm_set1_epi8(4);
        let mut v3 = _mm_adds_epi8(*fl, k3);
        let mut v4 = _mm_adds_epi8(*fl, k4);

        signed_shift_8b_sse2(&mut v4); // v4 >> 3
        signed_shift_8b_sse2(&mut v3); // v3 >> 3
        *q0 = _mm_subs_epi8(*q0, v4); // q0 -= v4
        *p0 = _mm_adds_epi8(*p0, v3); // p0 += v3
    }
}

/// Updates values of 2 pixels at MB edge during complex filtering.
/// Update operations:
/// q = q - delta and p = p + delta; where delta = [(a_hi >> 7), (a_lo >> 7)]
/// Pixels 'pi' and 'qi' are int8_t on input, uint8_t on output (sign flip).
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn update2_pixels_sse2(
    pi: &mut __m128i,
    qi: &mut __m128i,
    a0_lo: &__m128i,
    a0_hi: &__m128i,
) {
    unsafe {
        let a1_lo = _mm_srai_epi16(*a0_lo, 7);
        let a1_hi = _mm_srai_epi16(*a0_hi, 7);
        let delta = _mm_packs_epi16(a1_lo, a1_hi);
        let sign_bit = _mm_set1_epi8(0x80u8 as i8);
        *pi = _mm_adds_epi8(*pi, delta);
        *qi = _mm_subs_epi8(*qi, delta);
        flip_sign_bit2(pi, qi, &sign_bit);
    }
}

/// input pixels are uint8_t
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn needs_filter_sse2(
    p1: &__m128i,
    p0: &__m128i,
    q0: &__m128i,
    q1: &__m128i,
    thresh: c_int,
    mask: &mut __m128i,
) {
    unsafe {
        let m_thresh = _mm_set1_epi8(thresh as i8);
        let t1 = mm_abs(*p1, *q1); // abs(p1 - q1)
        let fe = _mm_set1_epi8(0xFEu8 as i8);
        let t2 = _mm_and_si128(t1, fe); // set lsb of each byte to zero
        let t3 = _mm_srli_epi16(t2, 1); // abs(p1 - q1) / 2

        let t4 = mm_abs(*p0, *q0); // abs(p0 - q0)
        let t5 = _mm_adds_epu8(t4, t4); // abs(p0 - q0) * 2
        let t6 = _mm_adds_epu8(t5, t3); // abs(p0-q0)*2 + abs(p1-q1)/2

        let t7 = _mm_subs_epu8(t6, m_thresh); // mask <= m_thresh
        *mask = _mm_cmpeq_epi8(t7, _mm_setzero_si128());
    }
}

//------------------------------------------------------------------------------
// Edge filtering functions

/// Applies filter on 2 pixels (p0 and q0)
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn do_filter2_sse2(
    p1: &__m128i,
    p0: &mut __m128i,
    q0: &mut __m128i,
    q1: &__m128i,
    thresh: c_int,
) {
    unsafe {
        let mut a = _mm_setzero_si128();
        let mut mask = _mm_setzero_si128();
        let sign_bit = _mm_set1_epi8(0x80u8 as i8);
        // convert p1/q1 to int8_t (for GetBaseDelta_SSE2)
        let p1s = _mm_xor_si128(*p1, sign_bit);
        let q1s = _mm_xor_si128(*q1, sign_bit);

        needs_filter_sse2(p1, p0, q0, q1, thresh, &mut mask);

        flip_sign_bit2(p0, q0, &sign_bit);
        get_base_delta_sse2(&p1s, p0, q0, &q1s, &mut a);
        a = _mm_and_si128(a, mask); // mask filter values we don't care about
        do_simple_filter_sse2(p0, q0, &a);
        flip_sign_bit2(p0, q0, &sign_bit);
    }
}

/// Applies filter on 4 pixels (p1, p0, q0 and q1)
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn do_filter4_sse2(
    p1: &mut __m128i,
    p0: &mut __m128i,
    q0: &mut __m128i,
    q1: &mut __m128i,
    mask: &__m128i,
    hev_thresh: c_int,
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let sign_bit = _mm_set1_epi8(0x80u8 as i8);
        let k64 = _mm_set1_epi8(64);
        let k3 = _mm_set1_epi8(3);
        let k4 = _mm_set1_epi8(4);
        let mut not_hev = _mm_setzero_si128();
        let mut t1 = _mm_setzero_si128();
        let mut t2 = _mm_setzero_si128();
        let mut t3 = _mm_setzero_si128();

        // compute hev mask
        get_not_hev_sse2(p1, p0, q0, q1, hev_thresh, &mut not_hev);

        // convert to signed values
        flip_sign_bit4(p1, p0, q0, q1, &sign_bit);

        t1 = _mm_subs_epi8(*p1, *q1); // p1 - q1
        t1 = _mm_andnot_si128(not_hev, t1); // hev(p1 - q1)
        t2 = _mm_subs_epi8(*q0, *p0); // q0 - p0
        t1 = _mm_adds_epi8(t1, t2); // hev(p1 - q1) + 1 * (q0 - p0)
        t1 = _mm_adds_epi8(t1, t2); // hev(p1 - q1) + 2 * (q0 - p0)
        t1 = _mm_adds_epi8(t1, t2); // hev(p1 - q1) + 3 * (q0 - p0)
        t1 = _mm_and_si128(t1, *mask); // mask filter values we don't care about

        t2 = _mm_adds_epi8(t1, k3); // 3 * (q0 - p0) + hev(p1 - q1) + 3
        t3 = _mm_adds_epi8(t1, k4); // 3 * (q0 - p0) + hev(p1 - q1) + 4
        signed_shift_8b_sse2(&mut t2); // (3 * (q0 - p0) + hev(p1 - q1) + 3) >> 3
        signed_shift_8b_sse2(&mut t3); // (3 * (q0 - p0) + hev(p1 - q1) + 4) >> 3
        *p0 = _mm_adds_epi8(*p0, t2); // p0 += t2
        *q0 = _mm_subs_epi8(*q0, t3); // q0 -= t3
        flip_sign_bit2(p0, q0, &sign_bit);

        // this is equivalent to signed (a + 1) >> 1 calculation
        t2 = _mm_add_epi8(t3, sign_bit);
        t3 = _mm_avg_epu8(t2, zero);
        t3 = _mm_sub_epi8(t3, k64);

        t3 = _mm_and_si128(not_hev, t3); // if !hev
        *q1 = _mm_subs_epi8(*q1, t3); // q1 -= t3
        *p1 = _mm_adds_epi8(*p1, t3); // p1 += t3
        flip_sign_bit2(p1, q1, &sign_bit);
    }
}

/// Applies filter on 6 pixels (p2, p1, p0, q0, q1 and q2)
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn do_filter6_sse2(
    p2: &mut __m128i,
    p1: &mut __m128i,
    p0: &mut __m128i,
    q0: &mut __m128i,
    q1: &mut __m128i,
    q2: &mut __m128i,
    mask: &__m128i,
    hev_thresh: c_int,
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let sign_bit = _mm_set1_epi8(0x80u8 as i8);
        let mut a = _mm_setzero_si128();
        let mut not_hev = _mm_setzero_si128();

        // compute hev mask
        get_not_hev_sse2(p1, p0, q0, q1, hev_thresh, &mut not_hev);

        flip_sign_bit4(p1, p0, q0, q1, &sign_bit);
        flip_sign_bit2(p2, q2, &sign_bit);
        get_base_delta_sse2(p1, p0, q0, q1, &mut a);

        {
            // do simple filter on pixels with hev
            let m = _mm_andnot_si128(not_hev, *mask);
            let f = _mm_and_si128(a, m);
            do_simple_filter_sse2(p0, q0, &f);
        }

        {
            // do strong filter on pixels with not hev
            let k9 = _mm_set1_epi16(0x0900);
            let k63 = _mm_set1_epi16(63);

            let m = _mm_and_si128(not_hev, *mask);
            let f = _mm_and_si128(a, m);

            let f_lo = _mm_unpacklo_epi8(zero, f);
            let f_hi = _mm_unpackhi_epi8(zero, f);

            let f9_lo = _mm_mulhi_epi16(f_lo, k9); // Filter (lo) * 9
            let f9_hi = _mm_mulhi_epi16(f_hi, k9); // Filter (hi) * 9

            let a2_lo = _mm_add_epi16(f9_lo, k63); // Filter * 9 + 63
            let a2_hi = _mm_add_epi16(f9_hi, k63); // Filter * 9 + 63

            let a1_lo = _mm_add_epi16(a2_lo, f9_lo); // Filter * 18 + 63
            let a1_hi = _mm_add_epi16(a2_hi, f9_hi); // Filter * 18 + 63

            let a0_lo = _mm_add_epi16(a1_lo, f9_lo); // Filter * 27 + 63
            let a0_hi = _mm_add_epi16(a1_hi, f9_hi); // Filter * 27 + 63

            update2_pixels_sse2(p2, q2, &a2_lo, &a2_hi);
            update2_pixels_sse2(p1, q1, &a1_lo, &a1_hi);
            update2_pixels_sse2(p0, q0, &a0_lo, &a0_hi);
        }
    }
}

/// Reads 8 rows across a vertical edge.
///
/// # Safety
///
/// The caller must ensure that for `row in 0..8`, `b.offset(row * stride as isize)` points to at
/// least 4 initialized bytes valid for reads within a single live allocation.
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn load8x4_sse2(b: *const u8, stride: c_int, p: &mut __m128i, q: &mut __m128i) {
    let stride = stride as isize;
    // SAFETY: By the `# Safety` contract, for `row in 0..8`, `b.offset(row * stride)` lies within
    // a single live allocation (so `row * stride` fits in `isize` and signed `isize` preserves
    // negative strides without wrapping) and points to 4 initialized bytes for `WebPMemToInt32`.
    unsafe {
        // A0 = 63 62 61 60 23 22 21 20 43 42 41 40 03 02 01 00
        // A1 = 73 72 71 70 33 32 31 30 53 52 51 50 13 12 11 10
        let a0 = _mm_set_epi32(
            WebPMemToInt32(b.offset(6 * stride)),
            WebPMemToInt32(b.offset(2 * stride)),
            WebPMemToInt32(b.offset(4 * stride)),
            WebPMemToInt32(b.offset(0 * stride)),
        );
        let a1 = _mm_set_epi32(
            WebPMemToInt32(b.offset(7 * stride)),
            WebPMemToInt32(b.offset(3 * stride)),
            WebPMemToInt32(b.offset(5 * stride)),
            WebPMemToInt32(b.offset(1 * stride)),
        );

        // B0 = 53 43 52 42 51 41 50 40 13 03 12 02 11 01 10 00
        // B1 = 73 63 72 62 71 61 70 60 33 23 32 22 31 21 30 20
        let b0 = _mm_unpacklo_epi8(a0, a1);
        let b1 = _mm_unpackhi_epi8(a0, a1);

        // C0 = 33 23 13 03 32 22 12 02 31 21 11 01 30 20 10 00
        // C1 = 73 63 53 43 72 62 52 42 71 61 51 41 70 60 50 40
        let c0 = _mm_unpacklo_epi16(b0, b1);
        let c1 = _mm_unpackhi_epi16(b0, b1);

        // *p = 71 61 51 41 31 21 11 01 70 60 50 40 30 20 10 00
        // *q = 73 63 53 43 33 23 13 03 72 62 52 42 32 22 12 02
        *p = _mm_unpacklo_epi32(c0, c1);
        *q = _mm_unpackhi_epi32(c0, c1);
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn load16x4_sse2(
    r0: *const u8,
    r8: *const u8,
    stride: c_int,
    p1: &mut __m128i,
    p0: &mut __m128i,
    q0: &mut __m128i,
    q1: &mut __m128i,
) {
    unsafe {
        // Assume the pixels around the edge (|) are numbered as follows
        //                00 01 | 02 03
        //                10 11 | 12 13
        //                 ...  |  ...
        //                e0 e1 | e2 e3
        //                f0 f1 | f2 f3
        //
        // r0 is pointing to the 0th row (00)
        // r8 is pointing to the 8th row (80)

        // Load
        // p1 = 71 61 51 41 31 21 11 01 70 60 50 40 30 20 10 00
        // q0 = 73 63 53 43 33 23 13 03 72 62 52 42 32 22 12 02
        // p0 = f1 e1 d1 c1 b1 a1 91 81 f0 e0 d0 c0 b0 a0 90 80
        // q1 = f3 e3 d3 c3 b3 a3 93 83 f2 e2 d2 c2 b2 a2 92 82
        load8x4_sse2(r0, stride, p1, q0);
        load8x4_sse2(r8, stride, p0, q1);

        {
            // p1 = f0 e0 d0 c0 b0 a0 90 80 70 60 50 40 30 20 10 00
            // p0 = f1 e1 d1 c1 b1 a1 91 81 71 61 51 41 31 21 11 01
            // q0 = f2 e2 d2 c2 b2 a2 92 82 72 62 52 42 32 22 12 02
            // q1 = f3 e3 d3 c3 b3 a3 93 83 73 63 53 43 33 23 13 03
            let t1 = *p1;
            let t2 = *q0;
            *p1 = _mm_unpacklo_epi64(t1, *p0);
            *p0 = _mm_unpackhi_epi64(t1, *p0);
            *q0 = _mm_unpacklo_epi64(t2, *q1);
            *q1 = _mm_unpackhi_epi64(t2, *q1);
        }
    }
}

/// Stores 4 packed 32-bit rows from `x` into `dst` separated by `stride` bytes.
///
/// # Safety
///
/// The caller must ensure that for `row in 0..4`, `dst.offset(row * stride as isize)` points to
/// at least 4 writable bytes within a single live allocation.
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn store4x4_sse2(x: &mut __m128i, dst: *mut u8, stride: c_int) {
    let stride = stride as isize;
    // SAFETY: By the `# Safety` contract, for `i in 0..4`, `dst.offset(i * stride)` lies within a
    // single live allocation (handling negative strides without wrapping and avoiding advancing past
    // the final row) and points to 4 writable bytes for `WebPInt32ToMem`.
    unsafe {
        for i in 0..4 {
            WebPInt32ToMem(dst.offset(i * stride), _mm_cvtsi128_si32(*x));
            *x = _mm_srli_si128(*x, 4);
        }
    }
}

/// Transposes back and stores 16x4 pixels across `r0` (rows 0..8) and `r8` (rows 8..16).
///
/// # Safety
///
/// The caller must ensure that for `row in 0..8`, `r0.offset(row * stride as isize)` and
/// `r8.offset(row * stride as isize)` each point to at least 4 writable bytes within a single live
/// allocation.
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn store16x4_sse2(
    p1: &__m128i,
    p0: &__m128i,
    q0: &__m128i,
    q1: &__m128i,
    r0: *mut u8,
    r8: *mut u8,
    stride: c_int,
) {
    // SAFETY: By the `# Safety` contract, rows `0..8` at `r0` and `r8` each lie within a single
    // live allocation and point to 4 writable bytes (`4 * stride as isize` preserves negative
    // strides without wrapping), satisfying `store4x4_sse2`.
    unsafe {
        // p0 = 71 70 61 60 51 50 41 40 31 30 21 20 11 10 01 00
        // p1 = f1 f0 e1 e0 d1 d0 c1 c0 b1 b0 a1 a0 91 90 81 80
        let mut p0_s = _mm_unpacklo_epi8(*p1, *p0);
        let mut p1_s = _mm_unpackhi_epi8(*p1, *p0);

        // q0 = 73 72 63 62 53 52 43 42 33 32 23 22 13 12 03 02
        // q1 = f3 f2 e3 e2 d3 d2 c3 c2 b3 b2 a3 a2 93 92 83 82
        let mut q0_s = _mm_unpacklo_epi8(*q0, *q1);
        let mut q1_s = _mm_unpackhi_epi8(*q0, *q1);

        // p0 = 33 32 31 30 23 22 21 20 13 12 11 10 03 02 01 00
        // q0 = 73 72 71 70 63 62 61 60 53 52 51 50 43 42 41 40
        let mut t1 = p0_s;
        p0_s = _mm_unpacklo_epi16(t1, q0_s);
        q0_s = _mm_unpackhi_epi16(t1, q0_s);

        // p1 = b3 b2 b1 b0 a3 a2 a1 a0 93 92 91 90 83 82 81 80
        // q1 = f3 f2 f1 f0 e3 e2 e1 e0 d3 d2 d1 d0 c3 c2 c1 c0
        t1 = p1_s;
        p1_s = _mm_unpacklo_epi16(t1, q1_s);
        q1_s = _mm_unpackhi_epi16(t1, q1_s);

        let stride4 = 4 * stride as isize;
        store4x4_sse2(&mut p0_s, r0, stride);
        store4x4_sse2(&mut q0_s, r0.offset(stride4), stride);

        store4x4_sse2(&mut p1_s, r8, stride);
        store4x4_sse2(&mut q1_s, r8.offset(stride4), stride);
    }
}

//------------------------------------------------------------------------------
// Simple In-loop filtering (Paragraph 15.2)

#[cfg(target_feature = "sse2")]
unsafe fn simple_vfilter16_sse2(p: *mut u8, stride: c_int, thresh: c_int) {
    unsafe {
        // Load
        let mut p1 = _mm_loadu_si128(p.offset(-2 * stride as isize) as *const __m128i);
        let mut p0 = _mm_loadu_si128(p.offset(-stride as isize) as *const __m128i);
        let mut q0 = _mm_loadu_si128(p as *const __m128i);
        let mut q1 = _mm_loadu_si128(p.offset(stride as isize) as *const __m128i);

        do_filter2_sse2(&mut p1, &mut p0, &mut q0, &mut q1, thresh);

        // Store
        _mm_storeu_si128(p.offset(-stride as isize) as *mut __m128i, p0);
        _mm_storeu_si128(p as *mut __m128i, q0);
    }
}

/// Applies the simple horizontal loop filter across 16 rows at edge `p`.
///
/// # Safety
///
/// The caller must ensure that for `row in 0..16`, `p.offset(row * stride as isize - 2)` points to
/// at least 4 initialized, writable bytes within a single live allocation.
#[cfg(target_feature = "sse2")]
unsafe fn simple_hfilter16_sse2(p: *mut u8, stride: c_int, thresh: c_int) {
    // SAFETY: By the `# Safety` contract, for `row in 0..16`, `p.offset(row * stride as isize - 2)`
    // lies within a single live allocation and points to 4 initialized, writable bytes (`8 * stride
    // as isize` preserves negative strides without wrapping), satisfying `load16x4_sse2` (via
    // `load8x4_sse2`) and `store16x4_sse2`.
    unsafe {
        let mut p1: __m128i = _mm_setzero_si128();
        let mut p0: __m128i = _mm_setzero_si128();
        let mut q0: __m128i = _mm_setzero_si128();
        let mut q1: __m128i = _mm_setzero_si128();

        let r0 = p.offset(-2); // beginning of p1
        let r8 = r0.offset(8 * stride as isize);

        load16x4_sse2(r0, r8, stride, &mut p1, &mut p0, &mut q0, &mut q1);
        do_filter2_sse2(&mut p1, &mut p0, &mut q0, &mut q1, thresh);
        store16x4_sse2(&p1, &p0, &q0, &q1, r0, r8, stride);
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn simple_vfilter16i_sse2(mut p: *mut u8, stride: c_int, thresh: c_int) {
    unsafe {
        for _ in (1..=3).rev() {
            p = p.offset(4 * stride as isize);
            simple_vfilter16_sse2(p, stride, thresh);
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn simple_hfilter16i_sse2(mut p: *mut u8, stride: c_int, thresh: c_int) {
    unsafe {
        for _ in (1..=3).rev() {
            p = p.add(4);
            simple_hfilter16_sse2(p, stride, thresh);
        }
    }
}

//------------------------------------------------------------------------------
// Complex In-loop filtering (Paragraph 15.3)

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn max_diff1(p3: &__m128i, p2: &__m128i, p1: &__m128i, p0: &__m128i, m: &mut __m128i) {
    unsafe {
        *m = mm_abs(*p1, *p0);
        *m = _mm_max_epu8(*m, mm_abs(*p3, *p2));
        *m = _mm_max_epu8(*m, mm_abs(*p2, *p1));
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn max_diff2(p3: &__m128i, p2: &__m128i, p1: &__m128i, p0: &__m128i, m: &mut __m128i) {
    unsafe {
        *m = _mm_max_epu8(*m, mm_abs(*p1, *p0));
        *m = _mm_max_epu8(*m, mm_abs(*p3, *p2));
        *m = _mm_max_epu8(*m, mm_abs(*p2, *p1));
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn load_h_edges4(
    p: *const u8,
    stride: c_int,
    e1: &mut __m128i,
    e2: &mut __m128i,
    e3: &mut __m128i,
    e4: &mut __m128i,
) {
    unsafe {
        *e1 = _mm_loadu_si128(p.offset(0 * stride as isize) as *const __m128i);
        *e2 = _mm_loadu_si128(p.offset(1 * stride as isize) as *const __m128i);
        *e3 = _mm_loadu_si128(p.offset(2 * stride as isize) as *const __m128i);
        *e4 = _mm_loadu_si128(p.offset(3 * stride as isize) as *const __m128i);
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn loaduv_h_edge(p: &mut __m128i, u: *const u8, v: *const u8, stride: c_int) {
    unsafe {
        let u = _mm_loadl_epi64(u.offset(stride as isize) as *const __m128i);
        let v = _mm_loadl_epi64(v.offset(stride as isize) as *const __m128i);
        *p = _mm_unpacklo_epi64(u, v);
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn loaduv_h_edges4(
    u: *const u8,
    v: *const u8,
    stride: c_int,
    e1: &mut __m128i,
    e2: &mut __m128i,
    e3: &mut __m128i,
    e4: &mut __m128i,
) {
    unsafe {
        loaduv_h_edge(e1, u, v, 0 * stride);
        loaduv_h_edge(e2, u, v, 1 * stride);
        loaduv_h_edge(e3, u, v, 2 * stride);
        loaduv_h_edge(e4, u, v, 3 * stride);
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn storeuv(p: &mut __m128i, u: *mut u8, v: *mut u8, stride: c_int) {
    unsafe {
        _mm_storel_epi64(u.offset(stride as isize) as *mut __m128i, *p);
        *p = _mm_srli_si128(*p, 8);
        _mm_storel_epi64(v.offset(stride as isize) as *mut __m128i, *p);
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn complex_mask_sse2(
    p1: &__m128i,
    p0: &__m128i,
    q0: &__m128i,
    q1: &__m128i,
    thresh: c_int,
    ithresh: c_int,
    mask: &mut __m128i,
) {
    unsafe {
        let it = _mm_set1_epi8(ithresh as i8);
        let diff = _mm_subs_epu8(*mask, it);
        let thresh_mask = _mm_cmpeq_epi8(diff, _mm_setzero_si128());
        let mut filter_mask = _mm_setzero_si128();
        needs_filter_sse2(p1, p0, q0, q1, thresh, &mut filter_mask);
        *mask = _mm_and_si128(thresh_mask, filter_mask);
    }
}

/// on macroblock edges
#[cfg(target_feature = "sse2")]
unsafe fn vfilter16_sse2(
    p: *mut u8,
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        let mut t1 = _mm_setzero_si128();
        let mut mask = _mm_setzero_si128();
        let mut p2 = _mm_setzero_si128();
        let mut p1 = _mm_setzero_si128();
        let mut p0 = _mm_setzero_si128();
        let mut q0 = _mm_setzero_si128();
        let mut q1 = _mm_setzero_si128();
        let mut q2 = _mm_setzero_si128();

        // Load p3, p2, p1, p0
        load_h_edges4(p.offset(-4 * stride as isize), stride, &mut t1, &mut p2, &mut p1, &mut p0);
        max_diff1(&t1, &p2, &p1, &p0, &mut mask);

        // Load q0, q1, q2, q3
        load_h_edges4(p, stride, &mut q0, &mut q1, &mut q2, &mut t1);
        max_diff2(&t1, &q2, &q1, &q0, &mut mask);

        complex_mask_sse2(&p1, &p0, &q0, &q1, thresh, ithresh, &mut mask);
        do_filter6_sse2(&mut p2, &mut p1, &mut p0, &mut q0, &mut q1, &mut q2, &mask, hev_thresh);

        // Store
        _mm_storeu_si128(p.offset(-3 * stride as isize) as *mut __m128i, p2);
        _mm_storeu_si128(p.offset(-2 * stride as isize) as *mut __m128i, p1);
        _mm_storeu_si128(p.offset(-1 * stride as isize) as *mut __m128i, p0);
        _mm_storeu_si128(p.offset(0 * stride as isize) as *mut __m128i, q0);
        _mm_storeu_si128(p.offset(1 * stride as isize) as *mut __m128i, q1);
        _mm_storeu_si128(p.offset(2 * stride as isize) as *mut __m128i, q2);
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn hfilter16_sse2(
    p: *mut u8,
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        let mut mask = _mm_setzero_si128();
        let mut p3 = _mm_setzero_si128();
        let mut p2 = _mm_setzero_si128();
        let mut p1 = _mm_setzero_si128();
        let mut p0 = _mm_setzero_si128();
        let mut q0 = _mm_setzero_si128();
        let mut q1 = _mm_setzero_si128();
        let mut q2 = _mm_setzero_si128();
        let mut q3 = _mm_setzero_si128();

        let b = p.sub(4);
        load16x4_sse2(b, b.offset(8 * stride as isize), stride, &mut p3, &mut p2, &mut p1, &mut p0);
        max_diff1(&p3, &p2, &p1, &p0, &mut mask);

        load16x4_sse2(p, p.offset(8 * stride as isize), stride, &mut q0, &mut q1, &mut q2, &mut q3);
        max_diff2(&q3, &q2, &q1, &q0, &mut mask);

        complex_mask_sse2(&p1, &p0, &q0, &q1, thresh, ithresh, &mut mask);
        do_filter6_sse2(&mut p2, &mut p1, &mut p0, &mut q0, &mut q1, &mut q2, &mask, hev_thresh);

        store16x4_sse2(&p3, &p2, &p1, &p0, b, b.offset(8 * stride as isize), stride);
        store16x4_sse2(&q0, &q1, &q2, &q3, p, p.offset(8 * stride as isize), stride);
    }
}

/// on three inner edges
#[cfg(target_feature = "sse2")]
unsafe fn vfilter16i_sse2(
    mut p: *mut u8,
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        // loop invariants
        let mut p3 = _mm_setzero_si128();
        let mut p2 = _mm_setzero_si128();
        let mut p1 = _mm_setzero_si128();
        let mut p0 = _mm_setzero_si128();

        load_h_edges4(p, stride, &mut p3, &mut p2, &mut p1, &mut p0); // prologue

        for _ in (1..=3).rev() {
            let mut mask = _mm_setzero_si128();
            let mut tmp1 = _mm_setzero_si128();
            let mut tmp2 = _mm_setzero_si128();
            let b = p.offset(2 * stride as isize); // beginning of p1
            p = p.offset(4 * stride as isize);

            max_diff1(&p3, &p2, &p1, &p0, &mut mask); // compute partial mask
            load_h_edges4(p, stride, &mut p3, &mut p2, &mut tmp1, &mut tmp2);
            max_diff2(&p3, &p2, &tmp1, &tmp2, &mut mask);

            // p3 and p2 are not just temporary variables here: they will be
            // re-used for next span. And q2/q3 will become p1/p0 accordingly.
            complex_mask_sse2(&p1, &p0, &p3, &p2, thresh, ithresh, &mut mask);
            do_filter4_sse2(&mut p1, &mut p0, &mut p3, &mut p2, &mask, hev_thresh);

            // Store
            _mm_storeu_si128(b.offset(0 * stride as isize) as *mut __m128i, p1);
            _mm_storeu_si128(b.offset(1 * stride as isize) as *mut __m128i, p0);
            _mm_storeu_si128(b.offset(2 * stride as isize) as *mut __m128i, p3);
            _mm_storeu_si128(b.offset(3 * stride as isize) as *mut __m128i, p2);

            // rotate samples
            p1 = tmp1;
            p0 = tmp2;
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn hfilter16i_sse2(
    mut p: *mut u8,
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        let mut p3 = _mm_setzero_si128();
        let mut p2 = _mm_setzero_si128();
        let mut p1 = _mm_setzero_si128();
        let mut p0 = _mm_setzero_si128();

        load16x4_sse2(p, p.offset(8 * stride as isize), stride, &mut p3, &mut p2, &mut p1, &mut p0); // prologue

        for _ in (1..=3).rev() {
            let mut mask = _mm_setzero_si128();
            let mut tmp1 = _mm_setzero_si128();
            let mut tmp2 = _mm_setzero_si128();
            let b = p.add(2); // beginning of p1

            p = p.add(4); // beginning of q0 (and next span)

            max_diff1(&p3, &p2, &p1, &p0, &mut mask); // compute partial mask
            load16x4_sse2(
                p,
                p.offset(8 * stride as isize),
                stride,
                &mut p3,
                &mut p2,
                &mut tmp1,
                &mut tmp2,
            );
            max_diff2(&p3, &p2, &tmp1, &tmp2, &mut mask);

            complex_mask_sse2(&p1, &p0, &p3, &p2, thresh, ithresh, &mut mask);
            do_filter4_sse2(&mut p1, &mut p0, &mut p3, &mut p2, &mask, hev_thresh);

            store16x4_sse2(&p1, &p0, &p3, &p2, b, b.offset(8 * stride as isize), stride);

            // rotate samples
            p1 = tmp1;
            p0 = tmp2;
        }
    }
}

/// 8-pixels wide variant, for chroma filtering
#[cfg(target_feature = "sse2")]
unsafe fn vfilter8_sse2(
    u: *mut u8, /* WEBP_RESTRICT */
    v: *mut u8, /* WEBP_RESTRICT */
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        let mut mask = _mm_setzero_si128();
        let mut t1 = _mm_setzero_si128();
        let mut p2 = _mm_setzero_si128();
        let mut p1 = _mm_setzero_si128();
        let mut p0 = _mm_setzero_si128();
        let mut q0 = _mm_setzero_si128();
        let mut q1 = _mm_setzero_si128();
        let mut q2 = _mm_setzero_si128();

        // Load p3, p2, p1, p0
        loaduv_h_edges4(
            u.offset(-4 * stride as isize),
            v.offset(-4 * stride as isize),
            stride,
            &mut t1,
            &mut p2,
            &mut p1,
            &mut p0,
        );
        max_diff1(&t1, &p2, &p1, &p0, &mut mask);

        // Load q0, q1, q2, q3
        loaduv_h_edges4(u, v, stride, &mut q0, &mut q1, &mut q2, &mut t1);
        max_diff2(&t1, &q2, &q1, &q0, &mut mask);

        complex_mask_sse2(&p1, &p0, &q0, &q1, thresh, ithresh, &mut mask);
        do_filter6_sse2(&mut p2, &mut p1, &mut p0, &mut q0, &mut q1, &mut q2, &mask, hev_thresh);

        storeuv(&mut p2, u, v, -3 * stride);
        storeuv(&mut p1, u, v, -2 * stride);
        storeuv(&mut p0, u, v, -1 * stride);
        storeuv(&mut q0, u, v, 0 * stride);
        storeuv(&mut q1, u, v, 1 * stride);
        storeuv(&mut q2, u, v, 2 * stride);
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn hfilter8_sse2(
    u: *mut u8, /* WEBP_RESTRICT */
    v: *mut u8, /* WEBP_RESTRICT */
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        let mut mask = _mm_setzero_si128();
        let mut p3 = _mm_setzero_si128();
        let mut p2 = _mm_setzero_si128();
        let mut p1 = _mm_setzero_si128();
        let mut p0 = _mm_setzero_si128();
        let mut q0 = _mm_setzero_si128();
        let mut q1 = _mm_setzero_si128();
        let mut q2 = _mm_setzero_si128();
        let mut q3 = _mm_setzero_si128();

        let tu = u.sub(4);
        let tv = v.sub(4);
        load16x4_sse2(tu, tv, stride, &mut p3, &mut p2, &mut p1, &mut p0);
        max_diff1(&p3, &p2, &p1, &p0, &mut mask);

        load16x4_sse2(u, v, stride, &mut q0, &mut q1, &mut q2, &mut q3);
        max_diff2(&q3, &q2, &q1, &q0, &mut mask);

        complex_mask_sse2(&p1, &p0, &q0, &q1, thresh, ithresh, &mut mask);
        do_filter6_sse2(&mut p2, &mut p1, &mut p0, &mut q0, &mut q1, &mut q2, &mask, hev_thresh);

        store16x4_sse2(&p3, &p2, &p1, &p0, tu, tv, stride);
        store16x4_sse2(&q0, &q1, &q2, &q3, u, v, stride);
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn vfilter8i_sse2(
    mut u: *mut u8, /* WEBP_RESTRICT */
    mut v: *mut u8, /* WEBP_RESTRICT */
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        let mut mask = _mm_setzero_si128();
        let mut t1 = _mm_setzero_si128();
        let mut t2 = _mm_setzero_si128();
        let mut p1 = _mm_setzero_si128();
        let mut p0 = _mm_setzero_si128();
        let mut q0 = _mm_setzero_si128();
        let mut q1 = _mm_setzero_si128();

        // Load p3, p2, p1, p0
        loaduv_h_edges4(u, v, stride, &mut t2, &mut t1, &mut p1, &mut p0);
        max_diff1(&t2, &t1, &p1, &p0, &mut mask);

        u = u.offset(4 * stride as isize);
        v = v.offset(4 * stride as isize);

        // Load q0, q1, q2, q3
        loaduv_h_edges4(u, v, stride, &mut q0, &mut q1, &mut t1, &mut t2);
        max_diff2(&t2, &t1, &q1, &q0, &mut mask);

        complex_mask_sse2(&p1, &p0, &q0, &q1, thresh, ithresh, &mut mask);
        do_filter4_sse2(&mut p1, &mut p0, &mut q0, &mut q1, &mask, hev_thresh);

        storeuv(&mut p1, u, v, -2 * stride);
        storeuv(&mut p0, u, v, -1 * stride);
        storeuv(&mut q0, u, v, 0 * stride);
        storeuv(&mut q1, u, v, 1 * stride);
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn hfilter8i_sse2(
    mut u: *mut u8, /* WEBP_RESTRICT */
    mut v: *mut u8, /* WEBP_RESTRICT */
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        let mut mask = _mm_setzero_si128();
        let mut t1 = _mm_setzero_si128();
        let mut t2 = _mm_setzero_si128();
        let mut p1 = _mm_setzero_si128();
        let mut p0 = _mm_setzero_si128();
        let mut q0 = _mm_setzero_si128();
        let mut q1 = _mm_setzero_si128();
        load16x4_sse2(u, v, stride, &mut t2, &mut t1, &mut p1, &mut p0); // p3, p2, p1, p0
        max_diff1(&t2, &t1, &p1, &p0, &mut mask);

        u = u.add(4); // beginning of q0
        v = v.add(4);
        load16x4_sse2(u, v, stride, &mut q0, &mut q1, &mut t1, &mut t2); // q0, q1, q2, q3
        max_diff2(&t2, &t1, &q1, &q0, &mut mask);

        complex_mask_sse2(&p1, &p0, &q0, &q1, thresh, ithresh, &mut mask);
        do_filter4_sse2(&mut p1, &mut p0, &mut q0, &mut q1, &mask, hev_thresh);

        u = u.offset(-2); // beginning of p1
        v = v.offset(-2);
        store16x4_sse2(&p1, &p0, &q0, &q1, u, v, stride);
    }
}

//------------------------------------------------------------------------------
// 4x4 predictions

#[inline(always)]
unsafe fn dst_func(dst: *mut u8, x: usize, y: usize) -> *mut u8 {
    unsafe { dst.add(x + y * BPS as usize) }
}
#[inline(always)]
fn avg3(a: c_int, b: c_int, c: c_int) -> c_int {
    (a + 2 * b + c + 2) >> 2
}

// We use the following 8b-arithmetic tricks:
//     (a + 2 * b + c + 2) >> 2 = (AC + b + 1) >> 1
//   where: AC = (a + c) >> 1 = [(a + c + 1) >> 1] - [(a^c) & 1]
// and:
//     (a + 2 * b + c + 2) >> 2 = (AB + BC + 1) >> 1 - (ab|bc)&lsb
//   where: AC = (a + b + 1) >> 1,   BC = (b + c + 1) >> 1
//   and ab = a ^ b, bc = b ^ c, lsb = (AC^BC)&1

/// vertical
#[cfg(target_feature = "sse2")]
unsafe fn ve4_sse2(dst: *mut u8) {
    unsafe {
        let one = _mm_set1_epi8(1);
        let abcdefgh = _mm_loadl_epi64((dst.offset(-(BPS as isize) - 1)) as *const __m128i);
        let bcdefgh0 = _mm_srli_si128(abcdefgh, 1);
        let cdefgh00 = _mm_srli_si128(abcdefgh, 2);
        let a = _mm_avg_epu8(abcdefgh, cdefgh00);
        let lsb = _mm_and_si128(_mm_xor_si128(abcdefgh, cdefgh00), one);
        let b = _mm_subs_epu8(a, lsb);
        let avg = _mm_avg_epu8(b, bcdefgh0);
        let vals = _mm_cvtsi128_si32(avg);
        for i in 0..4 {
            WebPInt32ToMem(dst.add(i * BPS as usize), vals);
        }
    }
}

/// Down-Left
#[cfg(target_feature = "sse2")]
unsafe fn ld4_sse2(dst: *mut u8) {
    unsafe {
        let one = _mm_set1_epi8(1);
        let abcdefgh = _mm_loadl_epi64((dst.offset(-(BPS as isize))) as *const __m128i);
        let bcdefgh0 = _mm_srli_si128(abcdefgh, 1);
        let cdefgh00 = _mm_srli_si128(abcdefgh, 2);
        let cdefghh0 = _mm_insert_epi16(cdefgh00, *dst.offset(-(BPS as isize) + 7) as i32, 3);
        let avg1 = _mm_avg_epu8(abcdefgh, cdefghh0);
        let lsb = _mm_and_si128(_mm_xor_si128(abcdefgh, cdefghh0), one);
        let avg2 = _mm_subs_epu8(avg1, lsb);
        let abcdefg = _mm_avg_epu8(avg2, bcdefgh0);
        WebPInt32ToMem(dst.add(0 * BPS as usize), _mm_cvtsi128_si32(abcdefg));
        WebPInt32ToMem(dst.add(1 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(abcdefg, 1)));
        WebPInt32ToMem(dst.add(2 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(abcdefg, 2)));
        WebPInt32ToMem(dst.add(3 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(abcdefg, 3)));
    }
}

/// Vertical-Right
#[cfg(target_feature = "sse2")]
unsafe fn vr4_sse2(dst: *mut u8) {
    unsafe {
        let one = _mm_set1_epi8(1);
        let i = *dst.offset(-1 + 0 * BPS as isize) as c_int;
        let j = *dst.offset(-1 + 1 * BPS as isize) as c_int;
        let k = *dst.offset(-1 + 2 * BPS as isize) as c_int;
        let x = *dst.offset(-1 - BPS as isize) as c_int;
        let xabcd = _mm_loadl_epi64((dst.offset(-(BPS as isize) - 1)) as *const __m128i);
        let abcd0 = _mm_srli_si128(xabcd, 1);
        let abcd = _mm_avg_epu8(xabcd, abcd0);
        let _xabcd = _mm_slli_si128(xabcd, 1);
        let ixabcd = _mm_insert_epi16(_xabcd, (i | (x << 8)) as i32, 0);
        let avg1 = _mm_avg_epu8(ixabcd, abcd0);
        let lsb = _mm_and_si128(_mm_xor_si128(ixabcd, abcd0), one);
        let avg2 = _mm_subs_epu8(avg1, lsb);
        let efgh = _mm_avg_epu8(avg2, xabcd);
        WebPInt32ToMem(dst.add(0 * BPS as usize), _mm_cvtsi128_si32(abcd));
        WebPInt32ToMem(dst.add(1 * BPS as usize), _mm_cvtsi128_si32(efgh));
        WebPInt32ToMem(dst.add(2 * BPS as usize), _mm_cvtsi128_si32(_mm_slli_si128(abcd, 1)));
        WebPInt32ToMem(dst.add(3 * BPS as usize), _mm_cvtsi128_si32(_mm_slli_si128(efgh, 1)));

        // these two are hard to implement in SSE2, so we keep the C-version:
        *dst_func(dst, 0, 2) = avg3(j, i, x) as u8;
        *dst_func(dst, 0, 3) = avg3(k, j, i) as u8;
    }
}

/// Computes 4x4 vertical-left intra prediction.
#[cfg(target_feature = "sse2")]
unsafe fn vl4_sse2(dst: *mut u8) {
    unsafe {
        let one = _mm_set1_epi8(1);
        let abcdefgh = _mm_loadl_epi64((dst.offset(-(BPS as isize))) as *const __m128i);
        let bcdefgh_ = _mm_srli_si128(abcdefgh, 1);
        let cdefgh__ = _mm_srli_si128(abcdefgh, 2);
        let avg1 = _mm_avg_epu8(abcdefgh, bcdefgh_);
        let avg2 = _mm_avg_epu8(cdefgh__, bcdefgh_);
        let avg3 = _mm_avg_epu8(avg1, avg2);
        let lsb1 = _mm_and_si128(_mm_xor_si128(avg1, avg2), one);
        let ab = _mm_xor_si128(abcdefgh, bcdefgh_);
        let bc = _mm_xor_si128(cdefgh__, bcdefgh_);
        let abbc = _mm_or_si128(ab, bc);
        let lsb2 = _mm_and_si128(abbc, lsb1);
        let avg4 = _mm_subs_epu8(avg3, lsb2);
        let extra_out = _mm_cvtsi128_si32(_mm_srli_si128(avg4, 4)) as u32;
        WebPInt32ToMem(dst.add(0 * BPS as usize), _mm_cvtsi128_si32(avg1));
        WebPInt32ToMem(dst.add(1 * BPS as usize), _mm_cvtsi128_si32(avg4));
        WebPInt32ToMem(dst.add(2 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(avg1, 1)));
        WebPInt32ToMem(dst.add(3 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(avg4, 1)));

        // these two are hard to get and irregular
        *dst_func(dst, 3, 2) = ((extra_out >> 0) & 0xff) as u8;
        *dst_func(dst, 3, 3) = ((extra_out >> 8) & 0xff) as u8;
    }
}

/// Down-right
#[cfg(target_feature = "sse2")]
unsafe fn rd4_sse2(dst: *mut u8) {
    unsafe {
        let one = _mm_set1_epi8(1);
        let xabcd = _mm_loadl_epi64((dst.offset(-(BPS as isize) - 1)) as *const __m128i);
        let ____xabcd = _mm_slli_si128(xabcd, 4);
        let i = *dst.offset(-1 + 0 * BPS as isize) as u32;
        let j = *dst.offset(-1 + 1 * BPS as isize) as u32;
        let k = *dst.offset(-1 + 2 * BPS as isize) as u32;
        let l = *dst.offset(-1 + 3 * BPS as isize) as u32;
        let lkji_____ = _mm_cvtsi32_si128((l | (k << 8) | (j << 16) | (i << 24)) as i32);
        let lkjixabcd = _mm_or_si128(lkji_____, ____xabcd);
        let kjixabcd_ = _mm_srli_si128(lkjixabcd, 1);
        let jixabcd__ = _mm_srli_si128(lkjixabcd, 2);
        let avg1 = _mm_avg_epu8(jixabcd__, lkjixabcd);
        let lsb = _mm_and_si128(_mm_xor_si128(jixabcd__, lkjixabcd), one);
        let avg2 = _mm_subs_epu8(avg1, lsb);
        let abcdefg = _mm_avg_epu8(avg2, kjixabcd_);
        WebPInt32ToMem(dst.add(3 * BPS as usize), _mm_cvtsi128_si32(abcdefg));
        WebPInt32ToMem(dst.add(2 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(abcdefg, 1)));
        WebPInt32ToMem(dst.add(1 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(abcdefg, 2)));
        WebPInt32ToMem(dst.add(0 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(abcdefg, 3)));
    }
}

//------------------------------------------------------------------------------
// Luma 16x16

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn true_motion_sse2(mut dst: *mut u8, size: c_int) {
    unsafe {
        let top = dst.sub(BPS as usize);
        let zero = _mm_setzero_si128();
        match size {
            4 => {
                let top_values = _mm_cvtsi32_si128(WebPMemToInt32(top));
                let top_base = _mm_unpacklo_epi8(top_values, zero);
                for _ in 0..4 {
                    let val = *dst.sub(1) as i16 - *top.sub(1) as i16;
                    let base = _mm_set1_epi16(val);
                    let out = _mm_packus_epi16(_mm_add_epi16(base, top_base), zero);
                    WebPInt32ToMem(dst, _mm_cvtsi128_si32(out));
                    dst = dst.add(BPS as usize);
                }
            }
            8 => {
                let top_values = _mm_loadl_epi64(top as *const __m128i);
                let top_base = _mm_unpacklo_epi8(top_values, zero);
                for _ in 0..8 {
                    let val = *dst.sub(1) as i16 - *top.sub(1) as i16;
                    let base = _mm_set1_epi16(val);
                    let out = _mm_packus_epi16(_mm_add_epi16(base, top_base), zero);
                    _mm_storel_epi64(dst as *mut __m128i, out);
                    dst = dst.add(BPS as usize);
                }
            }
            _ => {
                let top_values = _mm_loadu_si128(top as *const __m128i);
                let top_base_0 = _mm_unpacklo_epi8(top_values, zero);
                let top_base_1 = _mm_unpackhi_epi8(top_values, zero);
                for _ in 0..16 {
                    let val = *dst.sub(1) as i16 - *top.sub(1) as i16;
                    let base = _mm_set1_epi16(val);
                    let out_0 = _mm_add_epi16(base, top_base_0);
                    let out_1 = _mm_add_epi16(base, top_base_1);
                    let out = _mm_packus_epi16(out_0, out_1);
                    _mm_storeu_si128(dst as *mut __m128i, out);
                    dst = dst.add(BPS as usize);
                }
            }
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn tm4_sse2(dst: *mut u8) {
    unsafe {
        true_motion_sse2(dst, 4);
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn tm8_uv_sse2(dst: *mut u8) {
    unsafe {
        true_motion_sse2(dst, 8);
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn tm16_sse2(dst: *mut u8) {
    unsafe {
        true_motion_sse2(dst, 16);
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn ve16_sse2(dst: *mut u8) {
    unsafe {
        let top = _mm_loadu_si128(dst.sub(BPS as usize) as *const __m128i);
        for j in 0..16 {
            _mm_storeu_si128(dst.add(j * BPS as usize) as *mut __m128i, top);
        }
    }
}

/// horizontal
#[cfg(target_feature = "sse2")]
unsafe fn he16_sse2(mut dst: *mut u8) {
    unsafe {
        for _ in (1..=16).rev() {
            let values = _mm_set1_epi8(*dst.sub(1) as i8);
            _mm_storeu_si128(dst as *mut __m128i, values);
            dst = dst.add(BPS as usize);
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn put16_sse2(v: u8, dst: *mut u8) {
    unsafe {
        let values = _mm_set1_epi8(v as i8);
        for j in 0..16 {
            _mm_storeu_si128(dst.add(j * BPS as usize) as *mut __m128i, values);
        }
    }
}

/// DC
#[cfg(target_feature = "sse2")]
unsafe fn dc16_sse2(dst: *mut u8) {
    unsafe {
        let zero = _mm_setzero_si128();
        let top = _mm_loadu_si128(dst.sub(BPS as usize) as *const __m128i);
        let sad8x2 = _mm_sad_epu8(top, zero);
        // sum the two sads: sad8x2[0:1] + sad8x2[8:9]
        let sum = _mm_add_epi16(sad8x2, _mm_shuffle_epi32(sad8x2, 2));
        let mut left = 0;
        for j in 0..16 {
            left += *dst.offset(-1 + j * BPS as isize) as c_int;
        }
        {
            let dc = _mm_cvtsi128_si32(sum) + left + 16;
            put16_sse2((dc >> 5) as u8, dst);
        }
    }
}

/// DC with top samples unavailable
#[cfg(target_feature = "sse2")]
unsafe fn dc16_no_top_sse2(dst: *mut u8) {
    unsafe {
        let mut dc = 8;
        for j in 0..16 {
            dc += *dst.offset(-1 + j * BPS as isize) as c_int;
        }
        put16_sse2((dc >> 4) as u8, dst);
    }
}

/// DC with left samples unavailable
#[cfg(target_feature = "sse2")]
unsafe fn dc16_no_left_sse2(dst: *mut u8) {
    unsafe {
        let zero = _mm_setzero_si128();
        let top = _mm_loadu_si128(dst.sub(BPS as usize) as *const __m128i);
        let sad8x2 = _mm_sad_epu8(top, zero);
        // sum the two sads: sad8x2[0:1] + sad8x2[8:9]
        let sum = _mm_add_epi16(sad8x2, _mm_shuffle_epi32(sad8x2, 2));
        let dc = _mm_cvtsi128_si32(sum) + 8;
        put16_sse2((dc >> 4) as u8, dst);
    }
}

/// DC with no top & left samples
#[cfg(target_feature = "sse2")]
unsafe fn dc16_no_top_left_sse2(dst: *mut u8) {
    unsafe {
        put16_sse2(0x80, dst);
    }
}

//------------------------------------------------------------------------------
// Chroma

/// vertical
#[cfg(target_feature = "sse2")]
unsafe fn ve8_uv_sse2(dst: *mut u8) {
    unsafe {
        let top = _mm_loadl_epi64(dst.sub(BPS as usize) as *const __m128i);
        for j in 0..8 {
            _mm_storel_epi64(dst.add(j * BPS as usize) as *mut __m128i, top);
        }
    }
}

/// helper for chroma-DC predictions
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn put8x8_uv_sse2(v: u8, dst: *mut u8) {
    unsafe {
        let values = _mm_set1_epi8(v as i8);
        for j in 0..8 {
            _mm_storel_epi64(dst.add(j * BPS as usize) as *mut __m128i, values);
        }
    }
}

/// DC
#[cfg(target_feature = "sse2")]
unsafe fn dc8_uv_sse2(dst: *mut u8) {
    unsafe {
        let zero = _mm_setzero_si128();
        let top = _mm_loadl_epi64(dst.sub(BPS as usize) as *const __m128i);
        let sum = _mm_sad_epu8(top, zero);
        let mut left = 0;
        for j in 0..8 {
            left += *dst.offset(-1 + j * BPS as isize) as c_int;
        }
        {
            let dc = _mm_cvtsi128_si32(sum) + left + 8;
            put8x8_uv_sse2((dc >> 4) as u8, dst);
        }
    }
}

/// DC with no left samples
#[cfg(target_feature = "sse2")]
unsafe fn dc8_uv_no_left_sse2(dst: *mut u8) {
    unsafe {
        let zero = _mm_setzero_si128();
        let top = _mm_loadl_epi64(dst.sub(BPS as usize) as *const __m128i);
        let sum = _mm_sad_epu8(top, zero);
        let dc = _mm_cvtsi128_si32(sum) + 4;
        put8x8_uv_sse2((dc >> 3) as u8, dst);
    }
}

/// DC with no top samples
#[cfg(target_feature = "sse2")]
unsafe fn dc8_uv_no_top_sse2(dst: *mut u8) {
    unsafe {
        let mut dc0 = 4;
        for i in 0..8 {
            dc0 += *dst.offset(-1 + i * BPS as isize) as c_int;
        }
        put8x8_uv_sse2((dc0 >> 3) as u8, dst);
    }
}

/// DC with nothing
#[cfg(target_feature = "sse2")]
unsafe fn dc8_uv_no_top_left_sse2(dst: *mut u8) {
    unsafe {
        put8x8_uv_sse2(0x80, dst);
    }
}

//------------------------------------------------------------------------------
// Entry point

/// Installs SSE2 VP8 decoder DSP kernels into `dsp`.
#[cfg(target_feature = "sse2")]
pub(crate) fn VP8DspInitSSE2(dsp: &mut Vp8DecDsp) {
    dsp.transform = Some(transform_sse2);
    dsp.transform_dc = Some(transform_dc_sse2);
    if USE_TRANSFORM_AC3 {
        dsp.transform_ac3 = Some(transform_ac3_sse2);
    }

    dsp.vfilter16 = Some(vfilter16_sse2);
    dsp.hfilter16 = Some(hfilter16_sse2);
    dsp.vfilter8 = Some(vfilter8_sse2);
    dsp.hfilter8 = Some(hfilter8_sse2);
    dsp.vfilter16i = Some(vfilter16i_sse2);
    dsp.hfilter16i = Some(hfilter16i_sse2);
    dsp.vfilter8i = Some(vfilter8i_sse2);
    dsp.hfilter8i = Some(hfilter8i_sse2);

    dsp.simple_vfilter16 = Some(simple_vfilter16_sse2);
    dsp.simple_hfilter16 = Some(simple_hfilter16_sse2);
    dsp.simple_vfilter16i = Some(simple_vfilter16i_sse2);
    dsp.simple_hfilter16i = Some(simple_hfilter16i_sse2);

    dsp.pred_luma4[1] = Some(tm4_sse2);
    dsp.pred_luma4[2] = Some(ve4_sse2);
    dsp.pred_luma4[4] = Some(rd4_sse2);
    dsp.pred_luma4[5] = Some(vr4_sse2);
    dsp.pred_luma4[6] = Some(ld4_sse2);
    dsp.pred_luma4[7] = Some(vl4_sse2);

    dsp.pred_luma16 = [
        Some(dc16_sse2),
        Some(tm16_sse2),
        Some(ve16_sse2),
        Some(he16_sse2),
        Some(dc16_no_top_sse2),
        Some(dc16_no_left_sse2),
        Some(dc16_no_top_left_sse2),
    ];

    dsp.pred_chroma8[0] = Some(dc8_uv_sse2);
    dsp.pred_chroma8[1] = Some(tm8_uv_sse2);
    dsp.pred_chroma8[2] = Some(ve8_uv_sse2);
    dsp.pred_chroma8[4] = Some(dc8_uv_no_top_sse2);
    dsp.pred_chroma8[5] = Some(dc8_uv_no_left_sse2);
    dsp.pred_chroma8[6] = Some(dc8_uv_no_top_left_sse2);
}

/// No-op SSE2 DSP initializer when SSE2 is not enabled at compile time.
#[cfg(not(target_feature = "sse2"))]
pub(crate) fn VP8DspInitSSE2(_dsp: &mut Vp8DecDsp) {}

// This test module is added as a part of the Rust port.
#[cfg(test)]
#[cfg(target_feature = "sse2")]
mod tests {
    use super::*;
    use crate::dsp::BPS;
    use googletest::prelude::*;

    #[gtest]
    fn test_vp8_dsp_init_sse2() -> Result<()> {
        let mut dsp = Vp8DecDsp::new_empty();
        VP8DspInitSSE2(&mut dsp);
        verify_true!(dsp.transform == Some(transform_sse2))?;
        verify_true!(dsp.vfilter16 == Some(vfilter16_sse2))?;
        verify_true!(dsp.simple_vfilter16 == Some(simple_vfilter16_sse2))?;
        verify_true!(dsp.pred_luma4[1] == Some(tm4_sse2))?;
        verify_true!(dsp.pred_luma16[0] == Some(dc16_sse2))?;
        verify_true!(dsp.pred_chroma8[0] == Some(dc8_uv_sse2))?;
        Ok(())
    }

    #[gtest]
    fn test_tm4_sse2() -> Result<()> {
        // TrueMotion 4x4: dst[x,y] = clip(top[x] + left[y] - top_left)
        let stride = BPS as usize;
        let mut buffer = vec![0u8; stride * 10];
        let dst_offset = stride + 1; // offset by 1 to have left column

        // Initialize top row (at dst - stride)
        let top_vals = [10, 20, 30, 40];
        for (i, &v) in top_vals.iter().enumerate() {
            buffer[dst_offset - stride + i] = v;
        }

        // Initialize left column (at dst - 1)
        let left_vals = [50, 60, 70, 80];
        for (i, &v) in left_vals.iter().enumerate() {
            buffer[dst_offset + i * stride - 1] = v;
        }

        // Initialize top-left (at dst - stride - 1)
        let top_left = 5;
        buffer[dst_offset - stride - 1] = top_left;

        // Derive `dst_ptr` after all `buffer` writes so Stacked Borrows provenance stays valid,
        // keeping full `buffer` provenance for negative `dst - stride - 1` reads.
        let dst_ptr = buffer.as_mut_ptr().wrapping_add(dst_offset);
        // SAFETY: `buffer` has `stride * 10` initialized bytes (`dst_offset = stride + 1`), so
        // `dst - stride - 1` (`0`) through the 4x4 block (`dst_offset + 3 * stride + 3`) lie
        // within `buffer`.
        unsafe { tm4_sse2(dst_ptr) };

        // Verify
        for (y, &left_val) in left_vals.iter().enumerate() {
            for (x, &top_val) in top_vals.iter().enumerate() {
                let expected =
                    (top_val as i16 + left_val as i16 - top_left as i16).max(0).min(255) as u8;
                let actual = buffer[dst_offset + y * stride + x];
                verify_eq!(actual, expected)?;
            }
        }

        Ok(())
    }

    #[gtest]
    fn test_ve16_sse2() -> Result<()> {
        // Vertical Prediction 16x16: dst[x,y] = top[x]
        let stride = BPS as usize;
        let mut buffer = vec![0u8; stride * 20];
        let dst_offset = stride;

        let top_vals: Vec<u8> = (0..16).map(|i| (i * 10) as u8).collect();
        for (i, &v) in top_vals.iter().enumerate() {
            buffer[dst_offset - stride + i] = v;
        }

        // Derive `dst_ptr` after `buffer` initialization with full `buffer` provenance so
        // `dst - stride` reads remain in bounds of the pointer's provenance.
        let dst_ptr = buffer.as_mut_ptr().wrapping_add(dst_offset);
        // SAFETY: `buffer` has `stride * 20` initialized bytes (`dst_offset = stride`), so
        // `dst - stride` (`0..16`) and the 16x16 destination block lie within `buffer`.
        unsafe { ve16_sse2(dst_ptr) };

        for y in 0..16 {
            for (x, &expected) in top_vals.iter().enumerate() {
                let actual = buffer[dst_offset + y * stride + x];
                verify_eq!(actual, expected)?;
            }
        }
        Ok(())
    }

    #[gtest]
    fn test_he16_sse2() -> Result<()> {
        // Horizontal Prediction 16x16: dst[x,y] = left[y]
        let stride = BPS as usize;
        let mut buffer = vec![0u8; stride * 20];
        let dst_offset = 1; // offset by 1 for left col

        let left_vals: Vec<u8> = (0..16).map(|i| (i * 5) as u8).collect();
        for (i, &v) in left_vals.iter().enumerate() {
            buffer[dst_offset + i * stride - 1] = v;
        }

        // Derive `dst_ptr` after `buffer` initialization with full `buffer` provenance so
        // `dst - 1` reads remain in bounds of the pointer's provenance.
        let dst_ptr = buffer.as_mut_ptr().wrapping_add(dst_offset);
        // SAFETY: `buffer` has `stride * 20` initialized bytes (`dst_offset = 1`), so all 16
        // rows including `dst - 1` and the final post-loop pointer advance lie within `buffer`.
        unsafe { he16_sse2(dst_ptr) };

        for (y, &expected) in left_vals.iter().enumerate() {
            for x in 0..16 {
                let actual = buffer[dst_offset + y * stride + x];
                verify_eq!(actual, expected)?;
            }
        }
        Ok(())
    }

    #[gtest]
    fn test_transform_sse2() -> Result<()> {
        // IDCT test with DC value
        let mut in_data = vec![0i16; 32];
        // Setting DC coefficient to 8.
        // Based on VP8 IDCT logic:
        // The output should essentially add (DC + 4) >> 3 to all pixels if other coeffs are 0.
        // Wait, checking the math trace again:
        // Pass 1 (vertical): DC=8 -> output 8 for all 4 slots.
        // Pass 2 (horizontal): Input 8. DC_out = 8+4=12. Output 12 for all.
        // Final shift: 12 >> 3 = 1.
        // So expected change is +1 to all pixels.
        in_data[0] = 8;

        let stride = BPS as usize;
        // 4 lines of output, stride BPS
        let mut dst = vec![10u8; stride * 4];

        // SAFETY: `in_data` has 32 initialized `i16` values (16 required for `do_two == 0`) and
        // `dst` has `stride * 4` initialized `u8` bytes covering the 4x4 output block.
        unsafe { transform_sse2(in_data.as_ptr(), dst.as_mut_ptr(), 0) };

        // Verify first 4x4 block
        for y in 0..4 {
            for x in 0..4 {
                let actual = dst[y * stride + x];
                let expected = 11; // 10 + 1
                verify_eq!(actual, expected)?;
            }
        }

        Ok(())
    }

    #[gtest]
    fn test_simple_hfilter16_sse2_positive_and_negative_stride() -> Result<()> {
        let stride = BPS as usize;
        let edge_x = 4;
        let thresh = 40;
        let mut buf_pos = vec![0u8; stride * 16];
        let mut buf_neg = vec![0u8; stride * 16];

        // Even rows pass `needs_filter_sse2` (`2*|100-116| + |100-116|/2 = 40 <= 40`); odd rows
        // exceed `thresh` (`|0-100| = 100`) and remain unchanged.
        for row in 0..16 {
            let pixels = if row % 2 == 0 { [100u8, 100, 116, 116] } else { [0u8, 0, 100, 100] };
            let pos_base = row * stride + (edge_x - 2);
            let neg_base = (15 - row) * stride + (edge_x - 2);
            buf_pos[pos_base..pos_base + 4].copy_from_slice(&pixels);
            buf_neg[neg_base..neg_base + 4].copy_from_slice(&pixels);
        }

        let pos_ptr = buf_pos.as_mut_ptr().wrapping_add(edge_x);
        // SAFETY: `buf_pos` has `stride * 16` initialized bytes and `pos_ptr` points to row 0,
        // `edge_x = 4`, so `row * stride + (edge_x - 2)..(edge_x + 2)` lies within `buf_pos` for
        // `row in 0..16`.
        unsafe { simple_hfilter16_sse2(pos_ptr, stride as c_int, thresh) };

        let neg_ptr = buf_neg.as_mut_ptr().wrapping_add(15 * stride + edge_x);
        // SAFETY: `buf_neg` has `stride * 16` initialized bytes and `neg_ptr` points to row 15,
        // `edge_x = 4`, so `-(row * stride)` steps backward through rows `15..=0` within
        // `buf_neg`.
        unsafe { simple_hfilter16_sse2(neg_ptr, -(stride as c_int), thresh) };

        for row in 0..16 {
            let expected = if row % 2 == 0 { [100u8, 104, 112, 116] } else { [0u8, 0, 100, 100] };
            let pos_base = row * stride + (edge_x - 2);
            let neg_base = (15 - row) * stride + (edge_x - 2);
            verify_eq!(&buf_pos[pos_base..pos_base + 4], &expected)?;
            verify_eq!(&buf_neg[neg_base..neg_base + 4], &expected)?;
        }
        Ok(())
    }
}
