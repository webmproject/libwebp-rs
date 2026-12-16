// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE2 version of speed-critical encoding functions.

#[cfg(target_feature = "sse2")]
use crate::dsp::{
    get_vp8_cpu_info, vp8_horizontal_add8b, vp8_set_histogram_data, vp8_transpose_2_4x4_16b,
    CPUFeature, VP8CollectHistogram, VP8DspScan, VP8EncPredChroma8, VP8EncPredLuma16,
    VP8EncPredLuma4, VP8EncQuantize2Blocks, VP8EncQuantizeBlock, VP8EncQuantizeBlockWHT,
    VP8FTransform, VP8FTransform2, VP8FTransformWHT, VP8Histogram, VP8ITransform, VP8Mean16x4,
    VP8SSE16x16, VP8SSE16x8, VP8SSE4x4, VP8SSE8x8, VP8TDisto16x16, VP8TDisto4x4, BPS,
    MAX_COEFF_THRESH, _MM_SHUFFLE,
};
#[cfg(target_feature = "sse2")]
use crate::enc::{
    VP8Matrix, C8DC8, C8HE8, C8TM8, C8VE8, I16DC16, I16HE16, I16TM16, I16VE16, I4DC4, I4HD4, I4HE4,
    I4HU4, I4LD4, I4RD4, I4TM4, I4VE4, I4VL4, I4VR4, MAX_LEVEL, QFIX,
};
#[cfg(target_feature = "sse2")]
use crate::utils::{webp_int32_to_mem, webp_mem_to_i32};
use libc::{c_int, c_void, memset};
#[cfg(target_feature = "sse2")]
use std::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_add_epi32, _mm_add_epi8, _mm_adds_epi16, _mm_adds_epi8,
    _mm_adds_epu8, _mm_and_si128, _mm_andnot_si128, _mm_avg_epu8, _mm_cmpeq_epi16, _mm_cmpeq_epi8,
    _mm_cmpgt_epi16, _mm_cvtsi128_si32, _mm_cvtsi32_si128, _mm_insert_epi16, _mm_loadl_epi64,
    _mm_loadu_si128, _mm_madd_epi16, _mm_max_epi16, _mm_max_epu8, _mm_min_epi16, _mm_movemask_epi8,
    _mm_mulhi_epi16, _mm_mulhi_epu16, _mm_mullo_epi16, _mm_or_si128, _mm_packs_epi16,
    _mm_packs_epi32, _mm_packus_epi16, _mm_sad_epu8, _mm_set1_epi16, _mm_set1_epi32, _mm_set1_epi8,
    _mm_set_epi16, _mm_set_epi32, _mm_setzero_si128, _mm_shuffle_epi32, _mm_shufflehi_epi16,
    _mm_shufflelo_epi16, _mm_slli_si128, _mm_srai_epi16, _mm_srai_epi32, _mm_srli_epi16,
    _mm_srli_si128, _mm_store_si128, _mm_storel_epi64, _mm_storeu_si128, _mm_sub_epi16,
    _mm_sub_epi32, _mm_sub_epi8, _mm_subs_epi16, _mm_subs_epi8, _mm_subs_epu8, _mm_unpackhi_epi16,
    _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpackhi_epi8, _mm_unpacklo_epi16,
    _mm_unpacklo_epi32, _mm_unpacklo_epi64, _mm_unpacklo_epi8, _mm_xor_si128,
};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use std::arch::x86_64::{
    __m256i, _mm256_abs_epi16, _mm256_add_epi16, _mm256_add_epi32, _mm256_castsi128_si256,
    _mm256_castsi256_si128, _mm256_cmpeq_epi16, _mm256_cmpeq_epi8, _mm256_cvtepu8_epi16,
    _mm256_extracti128_si256, _mm256_inserti128_si256, _mm256_loadu_si256, _mm256_madd_epi16,
    _mm256_min_epi16, _mm256_movemask_epi8, _mm256_mulhi_epu16, _mm256_mullo_epi16,
    _mm256_or_si256, _mm256_packs_epi32, _mm256_packus_epi16, _mm256_permute2x128_si256,
    _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set_epi16, _mm256_setr_epi8,
    _mm256_setzero_si256, _mm256_shuffle_epi32, _mm256_shuffle_epi8, _mm256_shufflehi_epi16,
    _mm256_sign_epi16, _mm256_srai_epi16, _mm256_srai_epi32, _mm256_storeu_si256,
    _mm256_sub_epi16, _mm256_sub_epi32, _mm256_testz_si256, _mm256_unpackhi_epi16,
    _mm256_unpackhi_epi32, _mm256_unpackhi_epi64, _mm256_unpacklo_epi16, _mm256_unpacklo_epi32,
    _mm256_unpacklo_epi64, _mm_abs_epi16, _mm_cvtepu8_epi16, _mm_cvtsi128_si64,
    _mm_extract_epi32, _mm_extract_epi64, _mm_testz_si128,
};
#[cfg(target_feature = "sse2")]
use std::ptr;

//------------------------------------------------------------------------------
// Transforms (Paragraph 14.4)

/// Does one inverse transform.
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn itransform_one_sse2(
    ref_: *const u8, // WEBP_RESTRICT
    in_: *const i16, // WEBP_RESTRICT
    dst: *mut u8,    // WEBP_RESTRICT
) {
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
        let k1k2 = _mm_set_epi16(-30068, -30068, -30068, -30068, 20091, 20091, 20091, 20091);
        let k2k1 = _mm_set_epi16(20091, 20091, 20091, 20091, -30068, -30068, -30068, -30068);
        let zero = _mm_setzero_si128();
        let zero_four = _mm_set_epi16(0, 0, 0, 0, 4, 4, 4, 4);

        // Load and concatenate the transform coefficients.
        let in01 = _mm_loadu_si128(in_.add(0) as *const __m128i);
        let in23 = _mm_loadu_si128(in_.add(8) as *const __m128i);
        // a00 a10 a20 a30   a01 a11 a21 a31
        // a02 a12 a22 a32   a03 a13 a23 a33

        // Vertical pass and subsequent transpose.
        let (t01, t23) = {
            let in1 = _mm_unpackhi_epi64(in01, in01);
            let in3 = _mm_unpackhi_epi64(in23, in23);

            // First pass, c and d calculations are longer because of the "trick"
            // multiplications.
            // c = MUL(in1, K2) - MUL(in3, K1) = MUL(in1, k2) - MUL(in3, k1) + in1 - in3
            // d = MUL(in1, K1) + MUL(in3, K2) = MUL(in1, k1) + MUL(in3, k2) + in1 + in3
            let a_d3 = _mm_add_epi16(in01, in23);
            let b_c3 = _mm_sub_epi16(in01, in23);
            let c1d1 = _mm_mulhi_epi16(in1, k2k1);
            let c2d2 = _mm_mulhi_epi16(in3, k1k2);
            let c3 = _mm_unpackhi_epi64(b_c3, b_c3);
            let c4 = _mm_sub_epi16(c1d1, c2d2);
            let c = _mm_add_epi16(c3, c4);
            let d4u = _mm_add_epi16(c1d1, c2d2);
            let du = _mm_add_epi16(a_d3, d4u);
            let d = _mm_unpackhi_epi64(du, du);

            // Second pass.
            let comb_ab = _mm_unpacklo_epi64(a_d3, b_c3);
            let comb_dc = _mm_unpacklo_epi64(d, c);

            let tmp01 = _mm_add_epi16(comb_ab, comb_dc);
            let tmp32 = _mm_sub_epi16(comb_ab, comb_dc);
            let tmp23 = _mm_shuffle_epi32(tmp32, _MM_SHUFFLE(1, 0, 3, 2));

            let transpose_0 = _mm_unpacklo_epi16(tmp01, tmp23);
            let transpose_1 = _mm_unpackhi_epi16(tmp01, tmp23);
            // a00 a20 a01 a21   a02 a22 a03 a23
            // a10 a30 a11 a31   a12 a32 a13 a33

            let t01 = _mm_unpacklo_epi16(transpose_0, transpose_1);
            let t23 = _mm_unpackhi_epi16(transpose_0, transpose_1);
            // a00 a10 a20 a30   a01 a11 a21 a31
            // a02 a12 a22 a32   a03 a13 a23 a33
            (t01, t23)
        };

        // Horizontal pass and subsequent transpose.
        let (t01, t23) = {
            let t1 = _mm_unpackhi_epi64(t01, t01);
            let t3 = _mm_unpackhi_epi64(t23, t23);

            // First pass, c and d calculations are longer because of the "trick"
            // multiplications.
            let dc = _mm_add_epi16(t01, zero_four);

            // c = MUL(T1, K2) - MUL(T3, K1) = MUL(T1, k2) - MUL(T3, k1) + T1 - T3
            // d = MUL(T1, K1) + MUL(T3, K2) = MUL(T1, k1) + MUL(T3, k2) + T1 + T3
            let a_d3 = _mm_add_epi16(dc, t23);
            let b_c3 = _mm_sub_epi16(dc, t23);
            let c1d1 = _mm_mulhi_epi16(t1, k2k1);
            let c2d2 = _mm_mulhi_epi16(t3, k1k2);
            let c3 = _mm_unpackhi_epi64(b_c3, b_c3);
            let c4 = _mm_sub_epi16(c1d1, c2d2);
            let c = _mm_add_epi16(c3, c4);
            let d4u = _mm_add_epi16(c1d1, c2d2);
            let du = _mm_add_epi16(a_d3, d4u);
            let d = _mm_unpackhi_epi64(du, du);

            // Second pass.
            let comb_ab = _mm_unpacklo_epi64(a_d3, b_c3);
            let comb_dc = _mm_unpacklo_epi64(d, c);

            let tmp01 = _mm_add_epi16(comb_ab, comb_dc);
            let tmp32 = _mm_sub_epi16(comb_ab, comb_dc);
            let tmp23 = _mm_shuffle_epi32(tmp32, _MM_SHUFFLE(1, 0, 3, 2));

            let shifted01 = _mm_srai_epi16(tmp01, 3);
            let shifted23 = _mm_srai_epi16(tmp23, 3);
            // a00 a01 a02 a03   a10 a11 a12 a13
            // a20 a21 a22 a23   a30 a31 a32 a33

            let transpose_0 = _mm_unpacklo_epi16(shifted01, shifted23);
            let transpose_1 = _mm_unpackhi_epi16(shifted01, shifted23);
            // a00 a20 a01 a21   a02 a22 a03 a23
            // a10 a30 a11 a31   a12 a32 a13 a33

            let t01 = _mm_unpacklo_epi16(transpose_0, transpose_1);
            let t23 = _mm_unpackhi_epi16(transpose_0, transpose_1);
            // a00 a10 a20 a30   a01 a11 a21 a31
            // a02 a12 a22 a32   a03 a13 a23 a33
            (t01, t23)
        };

        // Add inverse transform to 'ref' and store.
        {
            // Load the reference(s).
            let mut buf = [0i32; 4];

            // Load four bytes/pixels per line.
            let ref0 = _mm_cvtsi32_si128(webp_mem_to_i32(ref_.add(0 * BPS as usize)));
            let ref1 = _mm_cvtsi32_si128(webp_mem_to_i32(ref_.add(1 * BPS as usize)));
            let ref2 = _mm_cvtsi32_si128(webp_mem_to_i32(ref_.add(2 * BPS as usize)));
            let ref3 = _mm_cvtsi32_si128(webp_mem_to_i32(ref_.add(3 * BPS as usize)));
            let ref01 = _mm_unpacklo_epi32(ref0, ref1);
            let ref23 = _mm_unpacklo_epi32(ref2, ref3);

            // Convert to 16b.
            let mut ref01_16 = _mm_unpacklo_epi8(ref01, zero);
            let mut ref23_16 = _mm_unpacklo_epi8(ref23, zero);
            // Add the inverse transform(s).
            ref01_16 = _mm_add_epi16(ref01_16, t01);
            ref23_16 = _mm_add_epi16(ref23_16, t23);
            // Unsigned saturate to 8b.
            let ref0123 = _mm_packus_epi16(ref01_16, ref23_16);

            _mm_storeu_si128(buf.as_mut_ptr() as *mut __m128i, ref0123);

            // Store four bytes/pixels per line.
            webp_int32_to_mem(dst.add(0 * BPS as usize), buf[0]);
            webp_int32_to_mem(dst.add(1 * BPS as usize), buf[1]);
            webp_int32_to_mem(dst.add(2 * BPS as usize), buf[2]);
            webp_int32_to_mem(dst.add(3 * BPS as usize), buf[3]);
        }
    }
}

/// Does two inverse transforms.
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn itransform_two_sse2(
    ref_: *const u8, // WEBP_RESTRICT
    in_: *const i16, // WEBP_RESTRICT
    dst: *mut u8,    // WEBP_RESTRICT
) {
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

        // Load and concatenate the transform coefficients (we'll do two inverse
        // transforms in parallel).
        let (in0, in1, in2, in3) = {
            let tmp0 = _mm_loadu_si128(in_.add(0) as *const __m128i);
            let tmp1 = _mm_loadu_si128(in_.add(8) as *const __m128i);
            let tmp2 = _mm_loadu_si128(in_.add(16) as *const __m128i);
            let tmp3 = _mm_loadu_si128(in_.add(24) as *const __m128i);
            // a00 a10 a20 a30   b00 b10 b20 b30
            // a01 a11 a21 a31   b01 b11 b21 b31
            // a02 a12 a22 a32   b02 b12 b22 b32
            // a03 a13 a23 a33   b03 b13 b23 b33
            (
                _mm_unpacklo_epi64(tmp0, tmp2),
                _mm_unpackhi_epi64(tmp0, tmp2),
                _mm_unpacklo_epi64(tmp1, tmp3),
                _mm_unpackhi_epi64(tmp1, tmp3),
            )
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

        // Add inverse transform to 'ref' and store.
        {
            let zero = _mm_setzero_si128();
            // Load the reference(s).
            // Load eight bytes/pixels per line.
            let mut ref0 = _mm_loadl_epi64(ref_.add(0 * BPS as usize) as *const __m128i);
            let mut ref1 = _mm_loadl_epi64(ref_.add(1 * BPS as usize) as *const __m128i);
            let mut ref2 = _mm_loadl_epi64(ref_.add(2 * BPS as usize) as *const __m128i);
            let mut ref3 = _mm_loadl_epi64(ref_.add(3 * BPS as usize) as *const __m128i);
            // Convert to 16b.
            ref0 = _mm_unpacklo_epi8(ref0, zero);
            ref1 = _mm_unpacklo_epi8(ref1, zero);
            ref2 = _mm_unpacklo_epi8(ref2, zero);
            ref3 = _mm_unpacklo_epi8(ref3, zero);
            // Add the inverse transform(s).
            ref0 = _mm_add_epi16(ref0, t0);
            ref1 = _mm_add_epi16(ref1, t1);
            ref2 = _mm_add_epi16(ref2, t2);
            ref3 = _mm_add_epi16(ref3, t3);
            // Unsigned saturate to 8b.
            ref0 = _mm_packus_epi16(ref0, ref0);
            ref1 = _mm_packus_epi16(ref1, ref1);
            ref2 = _mm_packus_epi16(ref2, ref2);
            ref3 = _mm_packus_epi16(ref3, ref3);
            // Store eight bytes/pixels per line.
            _mm_storel_epi64(dst.add(0 * BPS as usize) as *mut __m128i, ref0);
            _mm_storel_epi64(dst.add(1 * BPS as usize) as *mut __m128i, ref1);
            _mm_storel_epi64(dst.add(2 * BPS as usize) as *mut __m128i, ref2);
            _mm_storel_epi64(dst.add(3 * BPS as usize) as *mut __m128i, ref3);
        }
    }
}

/// Does one or two inverse transforms.
#[cfg(target_feature = "sse2")]
unsafe fn itransform_sse2(
    ref_: *const u8, // WEBP_RESTRICT
    in_: *const i16, // WEBP_RESTRICT
    dst: *mut u8,    // WEBP_RESTRICT
    do_two: c_int,
) {
    unsafe {
        if do_two != 0 {
            itransform_two_sse2(ref_, in_, dst);
        } else {
            itransform_one_sse2(ref_, in_, dst);
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn ftransform_pass1_sse2(
    in01: &__m128i,
    in23: &__m128i,
    out01: &mut __m128i,
    out32: &mut __m128i,
) {
    unsafe {
        let k937 = _mm_set1_epi32(937);
        let k1812 = _mm_set1_epi32(1812);

        let k88p = _mm_set_epi16(8, 8, 8, 8, 8, 8, 8, 8);
        let k88m = _mm_set_epi16(-8, 8, -8, 8, -8, 8, -8, 8);
        let k5352_2217p = _mm_set_epi16(2217, 5352, 2217, 5352, 2217, 5352, 2217, 5352);
        let k5352_2217m = _mm_set_epi16(-5352, 2217, -5352, 2217, -5352, 2217, -5352, 2217);

        // *in01 = 00 01 10 11 02 03 12 13
        // *in23 = 20 21 30 31 22 23 32 33
        let shuf01_p = _mm_shufflehi_epi16(*in01, _MM_SHUFFLE(2, 3, 0, 1));
        let shuf23_p = _mm_shufflehi_epi16(*in23, _MM_SHUFFLE(2, 3, 0, 1));
        // 00 01 10 11 03 02 13 12
        // 20 21 30 31 23 22 33 32
        let s01 = _mm_unpacklo_epi64(shuf01_p, shuf23_p);
        let s32 = _mm_unpackhi_epi64(shuf01_p, shuf23_p);
        // 00 01 10 11 20 21 30 31
        // 03 02 13 12 23 22 33 32
        let a01 = _mm_add_epi16(s01, s32);
        let a32 = _mm_sub_epi16(s01, s32);
        // [d0 + d3 | d1 + d2 | ...] = [a0 a1 | a0' a1' | ... ]
        // [d0 - d3 | d1 - d2 | ...] = [a3 a2 | a3' a2' | ... ]

        let tmp0 = _mm_madd_epi16(a01, k88p); // [ (a0 + a1) << 3, ... ]
        let tmp2 = _mm_madd_epi16(a01, k88m); // [ (a0 - a1) << 3, ... ]
        let tmp1_1 = _mm_madd_epi16(a32, k5352_2217p);
        let tmp3_1 = _mm_madd_epi16(a32, k5352_2217m);
        let tmp1_2 = _mm_add_epi32(tmp1_1, k1812);
        let tmp3_2 = _mm_add_epi32(tmp3_1, k937);
        let tmp1 = _mm_srai_epi32(tmp1_2, 9);
        let tmp3 = _mm_srai_epi32(tmp3_2, 9);
        let s03 = _mm_packs_epi32(tmp0, tmp2);
        let s12 = _mm_packs_epi32(tmp1, tmp3);
        let s_lo = _mm_unpacklo_epi16(s03, s12); // 0 1 0 1 0 1...
        let s_hi = _mm_unpackhi_epi16(s03, s12); // 2 3 2 3 2 3
        let v23 = _mm_unpackhi_epi32(s_lo, s_hi);
        *out01 = _mm_unpacklo_epi32(s_lo, s_hi);
        *out32 = _mm_shuffle_epi32(v23, _MM_SHUFFLE(1, 0, 3, 2)); // 3 2 3 2 3 2..
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn ftransform_pass2_regs_sse2(v01: &__m128i, v32: &__m128i) -> (__m128i, __m128i) {
    unsafe {
        let zero = _mm_setzero_si128();
        let seven = _mm_set1_epi16(7);
        let k5352_2217 = _mm_set_epi16(5352, 2217, 5352, 2217, 5352, 2217, 5352, 2217);
        let k2217_5352 = _mm_set_epi16(2217, -5352, 2217, -5352, 2217, -5352, 2217, -5352);
        let k12000_plus_one = _mm_set1_epi32(12000 + (1 << 16));
        let k51000 = _mm_set1_epi32(51000);

        let a32 = _mm_sub_epi16(*v01, *v32);
        let a22 = _mm_unpackhi_epi64(a32, a32);

        let b23 = _mm_unpacklo_epi16(a22, a32);
        let c1 = _mm_madd_epi16(b23, k5352_2217);
        let c3 = _mm_madd_epi16(b23, k2217_5352);
        let d1 = _mm_add_epi32(c1, k12000_plus_one);
        let d3 = _mm_add_epi32(c3, k51000);
        let e1 = _mm_srai_epi32(d1, 16);
        let e3 = _mm_srai_epi32(d3, 16);
        let f1 = _mm_packs_epi32(e1, e1);
        let f3 = _mm_packs_epi32(e3, e3);
        let g1 = _mm_add_epi16(f1, _mm_cmpeq_epi16(a32, zero));

        let a01 = _mm_add_epi16(*v01, *v32);
        let a01_plus_7 = _mm_add_epi16(a01, seven);
        let a11 = _mm_unpackhi_epi64(a01, a01);
        let c0 = _mm_add_epi16(a01_plus_7, a11);
        let c2 = _mm_sub_epi16(a01_plus_7, a11);
        let d0 = _mm_srai_epi16(c0, 4);
        let d2 = _mm_srai_epi16(c2, 4);

        (_mm_unpacklo_epi64(d0, g1), _mm_unpacklo_epi64(d2, f3))
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn ftransform_pass2_sse2(v01: &__m128i, v32: &__m128i, out: *mut i16) {
    unsafe {
        let (d0_g1, d2_f3) = ftransform_pass2_regs_sse2(v01, v32);
        _mm_storeu_si128(out.add(0) as *mut __m128i, d0_g1);
        _mm_storeu_si128(out.add(8) as *mut __m128i, d2_f3);
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn ftransform_sse2(
    src: *const u8,  // WEBP_RESTRICT
    ref_: *const u8, // WEBP_RESTRICT
    out: *mut i16,   // WEBP_RESTRICT
) {
    unsafe {
        let zero = _mm_setzero_si128();
        // Load src.
        let src0 = _mm_loadl_epi64(src.add(0 * BPS as usize) as *const __m128i);
        let src1 = _mm_loadl_epi64(src.add(1 * BPS as usize) as *const __m128i);
        let src2 = _mm_loadl_epi64(src.add(2 * BPS as usize) as *const __m128i);
        let src3 = _mm_loadl_epi64(src.add(3 * BPS as usize) as *const __m128i);
        // 00 01 02 03 *
        // 10 11 12 13 *
        // 20 21 22 23 *
        // 30 31 32 33 *
        // Shuffle.
        let src_0 = _mm_unpacklo_epi16(src0, src1);
        let src_1 = _mm_unpacklo_epi16(src2, src3);
        // 00 01 10 11 02 03 12 13 * * ...
        // 20 21 30 31 22 22 32 33 * * ...

        // Load ref.
        let ref0 = _mm_loadl_epi64(ref_.add(0 * BPS as usize) as *const __m128i);
        let ref1 = _mm_loadl_epi64(ref_.add(1 * BPS as usize) as *const __m128i);
        let ref2 = _mm_loadl_epi64(ref_.add(2 * BPS as usize) as *const __m128i);
        let ref3 = _mm_loadl_epi64(ref_.add(3 * BPS as usize) as *const __m128i);
        let ref_0 = _mm_unpacklo_epi16(ref0, ref1);
        let ref_1 = _mm_unpacklo_epi16(ref2, ref3);

        // Convert both to 16 bit.
        let src_0_16b = _mm_unpacklo_epi8(src_0, zero);
        let src_1_16b = _mm_unpacklo_epi8(src_1, zero);
        let ref_0_16b = _mm_unpacklo_epi8(ref_0, zero);
        let ref_1_16b = _mm_unpacklo_epi8(ref_1, zero);

        // Compute the difference.
        let row01 = _mm_sub_epi16(src_0_16b, ref_0_16b);
        let row23 = _mm_sub_epi16(src_1_16b, ref_1_16b);
        let mut v01: __m128i = _mm_setzero_si128();
        let mut v32: __m128i = _mm_setzero_si128();

        // First pass
        ftransform_pass1_sse2(&row01, &row23, &mut v01, &mut v32);

        // Second pass
        ftransform_pass2_sse2(&v01, &v32, out);
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn ftransform2_sse2(
    src: *const u8,  // WEBP_RESTRICT
    ref_: *const u8, // WEBP_RESTRICT
    out: *mut i16,   // WEBP_RESTRICT
) {
    unsafe {
        let zero = _mm_setzero_si128();

        // Load src and convert to 16b.
        let src0 = _mm_loadl_epi64(src.add(0 * BPS as usize) as *const __m128i);
        let src1 = _mm_loadl_epi64(src.add(1 * BPS as usize) as *const __m128i);
        let src2 = _mm_loadl_epi64(src.add(2 * BPS as usize) as *const __m128i);
        let src3 = _mm_loadl_epi64(src.add(3 * BPS as usize) as *const __m128i);
        let src_0 = _mm_unpacklo_epi8(src0, zero);
        let src_1 = _mm_unpacklo_epi8(src1, zero);
        let src_2 = _mm_unpacklo_epi8(src2, zero);
        let src_3 = _mm_unpacklo_epi8(src3, zero);
        // Load ref and convert to 16b.
        let ref0 = _mm_loadl_epi64(ref_.add(0 * BPS as usize) as *const __m128i);
        let ref1 = _mm_loadl_epi64(ref_.add(1 * BPS as usize) as *const __m128i);
        let ref2 = _mm_loadl_epi64(ref_.add(2 * BPS as usize) as *const __m128i);
        let ref3 = _mm_loadl_epi64(ref_.add(3 * BPS as usize) as *const __m128i);
        let ref_0 = _mm_unpacklo_epi8(ref0, zero);
        let ref_1 = _mm_unpacklo_epi8(ref1, zero);
        let ref_2 = _mm_unpacklo_epi8(ref2, zero);
        let ref_3 = _mm_unpacklo_epi8(ref3, zero);
        // Compute difference. -> 00 01 02 03  00' 01' 02' 03'
        let diff0 = _mm_sub_epi16(src_0, ref_0);
        let diff1 = _mm_sub_epi16(src_1, ref_1);
        let diff2 = _mm_sub_epi16(src_2, ref_2);
        let diff3 = _mm_sub_epi16(src_3, ref_3);

        // Unpack and shuffle
        // 00 01 02 03   0 0 0 0
        // 10 11 12 13   0 0 0 0
        // 20 21 22 23   0 0 0 0
        // 30 31 32 33   0 0 0 0
        let shuf01l = _mm_unpacklo_epi32(diff0, diff1);
        let shuf23l = _mm_unpacklo_epi32(diff2, diff3);
        let shuf01h = _mm_unpackhi_epi32(diff0, diff1);
        let shuf23h = _mm_unpackhi_epi32(diff2, diff3);
        let mut v01l: __m128i = _mm_setzero_si128();
        let mut v32l: __m128i = _mm_setzero_si128();
        let mut v01h: __m128i = _mm_setzero_si128();
        let mut v32h: __m128i = _mm_setzero_si128();

        // First pass
        ftransform_pass1_sse2(&shuf01l, &shuf23l, &mut v01l, &mut v32l);
        ftransform_pass1_sse2(&shuf01h, &shuf23h, &mut v01h, &mut v32h);

        // Second pass
        ftransform_pass2_sse2(&v01l, &v32l, out.add(0));
        ftransform_pass2_sse2(&v01h, &v32h, out.add(16));
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn ftransform_wht_row_sse2(in_: *const i16, out: &mut __m128i) {
    unsafe {
        let k_mult = _mm_set_epi16(-1, 1, -1, 1, 1, 1, 1, 1);
        let src0 = _mm_loadl_epi64(in_.add(0 * 16) as *const __m128i);
        let src1 = _mm_loadl_epi64(in_.add(1 * 16) as *const __m128i);
        let src2 = _mm_loadl_epi64(in_.add(2 * 16) as *const __m128i);
        let src3 = _mm_loadl_epi64(in_.add(3 * 16) as *const __m128i);
        let a01 = _mm_unpacklo_epi16(src0, src1); // A0 A1 | ...
        let a23 = _mm_unpacklo_epi16(src2, src3); // A2 A3 | ...
        let b0 = _mm_adds_epi16(a01, a23); // a0 | a1 | ...
        let b1 = _mm_subs_epi16(a01, a23); // a3 | a2 | ...
        let c0 = _mm_unpacklo_epi32(b0, b1); // a0 | a1 | a3 | a2 | ...
        let c1 = _mm_unpacklo_epi32(b1, b0); // a3 | a2 | a0 | a1 | ...
        let d = _mm_unpacklo_epi64(c0, c1); // a0 a1 a3 a2 a3 a2 a0 a1
        *out = _mm_madd_epi16(d, k_mult);
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn ftransform_wht_sse2(
    in_: *const i16, // WEBP_RESTRICT
    out: *mut i16,   // WEBP_RESTRICT
) {
    unsafe {
        // Input is 12b signed.
        let mut row0: __m128i = _mm_setzero_si128();
        let mut row1: __m128i = _mm_setzero_si128();
        let mut row2: __m128i = _mm_setzero_si128();
        let mut row3: __m128i = _mm_setzero_si128();
        // Rows are 14b signed.
        ftransform_wht_row_sse2(in_.add(0 * 64), &mut row0);
        ftransform_wht_row_sse2(in_.add(1 * 64), &mut row1);
        ftransform_wht_row_sse2(in_.add(2 * 64), &mut row2);
        ftransform_wht_row_sse2(in_.add(3 * 64), &mut row3);

        {
            // The a* are 15b signed.
            let a0 = _mm_add_epi32(row0, row2);
            let a1 = _mm_add_epi32(row1, row3);
            let a2 = _mm_sub_epi32(row1, row3);
            let a3 = _mm_sub_epi32(row0, row2);
            let a0a3 = _mm_packs_epi32(a0, a3);
            let a1a2 = _mm_packs_epi32(a1, a2);

            // The b* are 16b signed.
            let b0b1 = _mm_add_epi16(a0a3, a1a2);
            let b3b2 = _mm_sub_epi16(a0a3, a1a2);
            let tmp_b2b3 = _mm_unpackhi_epi64(b3b2, b3b2);
            let b2b3 = _mm_unpacklo_epi64(tmp_b2b3, b3b2);

            _mm_storeu_si128(out.add(0) as *mut __m128i, _mm_srai_epi16(b0b1, 1));
            _mm_storeu_si128(out.add(8) as *mut __m128i, _mm_srai_epi16(b2b3, 1));
        }
    }
}

//------------------------------------------------------------------------------
// Compute susceptibility based on DCT-coeff histograms:
// the higher, the "easier" the macroblock is to compress.

#[cfg(target_feature = "sse2")]
unsafe fn collect_histogram_sse2(
    ref_: *const u8, // WEBP_RESTRICT
    pred: *const u8, // WEBP_RESTRICT
    start_block: c_int,
    end_block: c_int,
    histo: &mut VP8Histogram, // WEBP_RESTRICT
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let max_coeff_thresh = _mm_set1_epi16(MAX_COEFF_THRESH as i16);
        let mut distribution = [0i32; MAX_COEFF_THRESH as usize + 1];

        for j in start_block..end_block {
            let mut out = [0i16; 16];

            ftransform_sse2(
                ref_.add(VP8DspScan[j as usize] as usize),
                pred.add(VP8DspScan[j as usize] as usize),
                out.as_mut_ptr(),
            );

            // Convert coefficients to bin (within out[]).
            {
                // Load.
                let out0 = _mm_loadu_si128(out.as_ptr().add(0) as *const __m128i);
                let out1 = _mm_loadu_si128(out.as_ptr().add(8) as *const __m128i);
                let d0 = _mm_sub_epi16(zero, out0);
                let d1 = _mm_sub_epi16(zero, out1);
                let abs0 = _mm_max_epi16(out0, d0); // abs(v), 16b
                let abs1 = _mm_max_epi16(out1, d1);
                // v = abs(out) >> 3
                let v0 = _mm_srai_epi16(abs0, 3);
                let v1 = _mm_srai_epi16(abs1, 3);
                // bin = min(v, MAX_COEFF_THRESH)
                let bin0 = _mm_min_epi16(v0, max_coeff_thresh);
                let bin1 = _mm_min_epi16(v1, max_coeff_thresh);
                // Store.
                _mm_storeu_si128(out.as_mut_ptr().add(0) as *mut __m128i, bin0);
                _mm_storeu_si128(out.as_mut_ptr().add(8) as *mut __m128i, bin1);
            }

            // Convert coefficients to bin.
            for k in 0..16 {
                distribution[out[k] as usize] += 1;
            }
        }
        vp8_set_histogram_data(&distribution, histo);
    }
}

//------------------------------------------------------------------------------
// Intra predictions

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn fill_sse2(mut dst: *mut u8, value: i32, size: i32) {
    unsafe {
        if size == 4 {
            for j in 0..4 {
                memset(dst.add(j * BPS as usize).cast(), value, 4);
            }
        } else if size == 8 {
            let values = _mm_set1_epi8(value as u8 as i8);
            for _ in 0..8 {
                _mm_storel_epi64(dst as *mut __m128i, values);
                dst = dst.add(BPS as usize);
            }
        } else {
            let values = _mm_set1_epi8(value as u8 as i8);
            for _ in 0..16 {
                _mm_store_si128(dst as *mut __m128i, values);
                dst = dst.add(BPS as usize);
            }
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn vertical_pred_sse2(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
    size: c_int,
) {
    unsafe {
        if !top.is_null() {
            if size == 8 {
                let top_values = _mm_loadl_epi64(top as *const __m128i);
                for j in 0..8 {
                    _mm_storel_epi64(dst.add(j * BPS as usize) as *mut __m128i, top_values);
                }
            } else {
                let top_values = _mm_loadu_si128(top as *const __m128i);
                for j in 0..16 {
                    _mm_storeu_si128(dst.add(j * BPS as usize) as *mut __m128i, top_values);
                }
            }
        } else {
            fill_sse2(dst, 127, size);
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn horizontal_pred_sse2(
    mut dst: *mut u8, // WEBP_RESTRICT
    left: *const u8,  // WEBP_RESTRICT
    size: c_int,
) {
    unsafe {
        if !left.is_null() {
            if size == 8 {
                for j in 0..8 {
                    let values = _mm_set1_epi8(*left.add(j as usize) as i8);
                    _mm_storel_epi64(dst as *mut __m128i, values);
                    dst = dst.add(BPS as usize);
                }
            } else {
                for j in 0..16 {
                    let values = _mm_set1_epi8(*left.add(j as usize) as i8);
                    _mm_storeu_si128(dst as *mut __m128i, values);
                    dst = dst.add(BPS as usize);
                }
            }
        } else {
            fill_sse2(dst, 129, size);
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn tm_sse2(
    mut dst: *mut u8, // WEBP_RESTRICT
    left: *const u8,  // WEBP_RESTRICT
    top: *const u8,   // WEBP_RESTRICT
    size: c_int,
) {
    unsafe {
        let zero = _mm_setzero_si128();
        if size == 8 {
            let top_values = _mm_loadl_epi64(top as *const __m128i);
            let top_base = _mm_unpacklo_epi8(top_values, zero);
            for y in 0..8 {
                let val = *left.add(y) as i32 - *left.offset(-1) as i32;
                let base = _mm_set1_epi16(val as i16);
                let out = _mm_packus_epi16(_mm_add_epi16(base, top_base), zero);
                _mm_storel_epi64(dst as *mut __m128i, out);
                dst = dst.add(BPS as usize);
            }
        } else {
            let top_values = _mm_loadu_si128(top as *const __m128i);
            let top_base_0 = _mm_unpacklo_epi8(top_values, zero);
            let top_base_1 = _mm_unpackhi_epi8(top_values, zero);
            for y in 0..16 {
                let val = *left.add(y) as i32 - *left.offset(-1) as i32;
                let base = _mm_set1_epi16(val as i16);
                let out_0 = _mm_add_epi16(base, top_base_0);
                let out_1 = _mm_add_epi16(base, top_base_1);
                let out = _mm_packus_epi16(out_0, out_1);
                _mm_storeu_si128(dst as *mut __m128i, out);
                dst = dst.add(BPS as usize);
            }
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn true_motion_sse2(
    dst: *mut u8,    // WEBP_RESTRICT
    left: *const u8, // WEBP_RESTRICT
    top: *const u8,  // WEBP_RESTRICT
    size: c_int,
) {
    unsafe {
        if !left.is_null() {
            if !top.is_null() {
                tm_sse2(dst, left, top, size);
            } else {
                horizontal_pred_sse2(dst, left, size);
            }
        } else {
            // true motion without left samples (hence: with default 129 value)
            // is equivalent to VE prediction where you just copy the top samples.
            // Note that if top samples are not available, the default value is
            // then 129, and not 127 as in the VerticalPred case.
            if !top.is_null() {
                vertical_pred_sse2(dst, top, size);
            } else {
                fill_sse2(dst, 129, size);
            }
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn dc8uv_mode_sse2(
    dst: *mut u8,    // WEBP_RESTRICT
    left: *const u8, // WEBP_RESTRICT
    top: *const u8,  // WEBP_RESTRICT
) {
    unsafe {
        let v = if !top.is_null() {
            if !left.is_null() {
                let top_values = _mm_loadl_epi64(top as *const __m128i);
                let left_values = _mm_loadl_epi64(left as *const __m128i);
                let combined = _mm_unpacklo_epi64(top_values, left_values);
                ((vp8_horizontal_add8b(combined) + 8) >> 4) as i32
            } else {
                let zero = _mm_setzero_si128();
                let top_values = _mm_loadl_epi64(top as *const __m128i);
                let sum = _mm_sad_epu8(top_values, zero);
                ((_mm_cvtsi128_si32(sum) + 4) >> 3) as i32
            }
        } else if !left.is_null() {
            let zero = _mm_setzero_si128();
            let left_values = _mm_loadl_epi64(left as *const __m128i);
            let sum = _mm_sad_epu8(left_values, zero);
            ((_mm_cvtsi128_si32(sum) + 4) >> 3) as i32
        } else {
            0x80
        };
        fill_sse2(dst, v, 8);
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn dc16_mode_sse2(
    dst: *mut u8,    // WEBP_RESTRICT
    left: *const u8, // WEBP_RESTRICT
    top: *const u8,  // WEBP_RESTRICT
) {
    unsafe {
        let v = if !top.is_null() {
            if !left.is_null() {
                let top_row = _mm_loadu_si128(top as *const __m128i);
                let left_row = _mm_loadu_si128(left as *const __m128i);
                ((vp8_horizontal_add8b(top_row) + vp8_horizontal_add8b(left_row) + 16) >> 5) as i32
            } else {
                let top_row = _mm_loadu_si128(top as *const __m128i);
                ((vp8_horizontal_add8b(top_row) + 8) >> 4) as i32
            }
        } else if !left.is_null() {
            let left_row = _mm_loadu_si128(left as *const __m128i);
            ((vp8_horizontal_add8b(left_row) + 8) >> 4) as i32
        } else {
            0x80
        };
        fill_sse2(dst, v, 16);
    }
}

//------------------------------------------------------------------------------
// 4x4 predictions

/// # Safety
///
/// The caller must ensure that for the duration of this call:
/// - Evaluating `x + y * BPS as usize` does not overflow `usize`, and the
///   resulting offset does not exceed `isize::MAX as usize`.
/// - `dst` points into a live allocation with at least `x + y * BPS as usize`
///   bytes remaining (without `usize` address wraparound), so the resulting
///   pointer stays within or one byte past the end of that allocation.
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn dst_func(dst: *mut u8, x: usize, y: usize) -> *mut u8 {
    // SAFETY: By `# Safety`, evaluating `x + y * BPS as usize` does not
    // overflow `usize` or exceed `isize::MAX as usize`, and offsetting `dst`
    // by that byte count does not wrap `usize` and stays within (or one byte
    // past the end of) `dst`'s live allocation, satisfying `core::ptr::add`.
    unsafe { dst.add(x + y * BPS as usize) }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
fn avg3(a: c_int, b: c_int, c: c_int) -> c_int {
    (a + 2 * b + c + 2) >> 2
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
fn avg2(a: c_int, b: c_int) -> c_int {
    (a + b + 1) >> 1
}

// We use the following 8b-arithmetic tricks:
//     (a + 2 * b + c + 2) >> 2 = (AC + b + 1) >> 1
//   where: AC = (a + c) >> 1 = [(a + c + 1) >> 1] - [(a^c) & 1]
// and:
//     (a + 2 * b + c + 2) >> 2 = (AB + BC + 1) >> 1 - (ab|bc)&lsb
//   where: AC = (a + b + 1) >> 1,   BC = (b + c + 1) >> 1
//   and ab = a ^ b, bc = b ^ c, lsb = (AC^BC)&1

/// vertical
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn ve4_sse2(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let one = _mm_set1_epi8(1);
        let abcdefgh = _mm_loadl_epi64(top.offset(-1) as *const __m128i);
        let bcdefgh0 = _mm_srli_si128(abcdefgh, 1);
        let cdefgh00 = _mm_srli_si128(abcdefgh, 2);
        let a = _mm_avg_epu8(abcdefgh, cdefgh00);
        let lsb = _mm_and_si128(_mm_xor_si128(abcdefgh, cdefgh00), one);
        let b = _mm_subs_epu8(a, lsb);
        let avg = _mm_avg_epu8(b, bcdefgh0);
        let vals = _mm_cvtsi128_si32(avg);
        for i in 0..4 {
            webp_int32_to_mem(dst.add(i * BPS as usize), vals);
        }
    }
}

/// horizontal
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn he4_sse2(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let x = *top.offset(-1) as c_int;
        let i = *top.offset(-2) as c_int;
        let j = *top.offset(-3) as c_int;
        let k = *top.offset(-4) as c_int;
        let l = *top.offset(-5) as c_int;
        webp_int32_to_mem(
            dst.add(0 * BPS as usize),
            0x01010101u32.wrapping_mul(avg3(x, i, j) as u32) as i32,
        );
        webp_int32_to_mem(
            dst.add(1 * BPS as usize),
            0x01010101u32.wrapping_mul(avg3(i, j, k) as u32) as i32,
        );
        webp_int32_to_mem(
            dst.add(2 * BPS as usize),
            0x01010101u32.wrapping_mul(avg3(j, k, l) as u32) as i32,
        );
        webp_int32_to_mem(
            dst.add(3 * BPS as usize),
            0x01010101u32.wrapping_mul(avg3(k, l, l) as u32) as i32,
        );
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn dc4_sse2(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let mut dc: u32 = 4;
        for i in 0..4 {
            dc += (*top.add(i as usize) as u32) + (*top.offset(-5 + i as isize) as u32);
        }
        fill_sse2(dst, (dc >> 3) as i32, 4);
    }
}

/// Down-Left
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn ld4_sse2(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let one = _mm_set1_epi8(1);
        let abcdefgh = _mm_loadl_epi64(top as *const __m128i);
        let bcdefgh0 = _mm_srli_si128(abcdefgh, 1);
        let cdefgh00 = _mm_srli_si128(abcdefgh, 2);
        let cdefghh0 = _mm_insert_epi16(cdefgh00, *top.add(7) as c_int, 3);
        let avg1 = _mm_avg_epu8(abcdefgh, cdefghh0);
        let lsb = _mm_and_si128(_mm_xor_si128(abcdefgh, cdefghh0), one);
        let avg2 = _mm_subs_epu8(avg1, lsb);
        let abcdefg = _mm_avg_epu8(avg2, bcdefgh0);
        webp_int32_to_mem(dst.add(0 * BPS as usize), _mm_cvtsi128_si32(abcdefg));
        webp_int32_to_mem(dst.add(1 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(abcdefg, 1)));
        webp_int32_to_mem(dst.add(2 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(abcdefg, 2)));
        webp_int32_to_mem(dst.add(3 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(abcdefg, 3)));
    }
}

/// Vertical-Right
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn vr4_sse2(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let one = _mm_set1_epi8(1);
        let i = *top.offset(-2) as c_int;
        let j = *top.offset(-3) as c_int;
        let k = *top.offset(-4) as c_int;
        let x = *top.offset(-1) as c_int;
        let xabcd = _mm_loadl_epi64(top.offset(-1) as *const __m128i);
        let abcd0 = _mm_srli_si128(xabcd, 1);
        let abcd = _mm_avg_epu8(xabcd, abcd0);
        let _xabcd = _mm_slli_si128(xabcd, 1);
        let ixabcd = _mm_insert_epi16(_xabcd, (i | (x << 8)) as i32, 0);
        let avg1 = _mm_avg_epu8(ixabcd, abcd0);
        let lsb = _mm_and_si128(_mm_xor_si128(ixabcd, abcd0), one);
        let avg2 = _mm_subs_epu8(avg1, lsb);
        let efgh = _mm_avg_epu8(avg2, xabcd);
        webp_int32_to_mem(dst.add(0 * BPS as usize), _mm_cvtsi128_si32(abcd));
        webp_int32_to_mem(dst.add(1 * BPS as usize), _mm_cvtsi128_si32(efgh));
        webp_int32_to_mem(dst.add(2 * BPS as usize), _mm_cvtsi128_si32(_mm_slli_si128(abcd, 1)));
        webp_int32_to_mem(dst.add(3 * BPS as usize), _mm_cvtsi128_si32(_mm_slli_si128(efgh, 1)));

        // these two are hard to implement in SSE2, so we keep the C-version:
        *dst_func(dst, 0, 2) = avg3(j, i, x) as u8;
        *dst_func(dst, 0, 3) = avg3(k, j, i) as u8;
    }
}

/// Vertical-Left
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn vl4_sse2(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let one = _mm_set1_epi8(1);
        let abcdefgh = _mm_loadl_epi64(top as *const __m128i);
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
        webp_int32_to_mem(dst.add(0 * BPS as usize), _mm_cvtsi128_si32(avg1));
        webp_int32_to_mem(dst.add(1 * BPS as usize), _mm_cvtsi128_si32(avg4));
        webp_int32_to_mem(dst.add(2 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(avg1, 1)));
        webp_int32_to_mem(dst.add(3 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(avg4, 1)));

        // these two are hard to get and irregular
        *dst_func(dst, 3, 2) = ((extra_out >> 0) & 0xff) as u8;
        *dst_func(dst, 3, 3) = ((extra_out >> 8) & 0xff) as u8;
    }
}

/// Down-right
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn rd4_sse2(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let one = _mm_set1_epi8(1);
        let lkjixabc = _mm_loadl_epi64(top.offset(-5) as *const __m128i);
        let lkjixabcd = _mm_insert_epi16(lkjixabc, *top.add(3) as c_int, 4);
        let kjixabcd_ = _mm_srli_si128(lkjixabcd, 1);
        let jixabcd__ = _mm_srli_si128(lkjixabcd, 2);
        let avg1 = _mm_avg_epu8(jixabcd__, lkjixabcd);
        let lsb = _mm_and_si128(_mm_xor_si128(jixabcd__, lkjixabcd), one);
        let avg2 = _mm_subs_epu8(avg1, lsb);
        let abcdefg = _mm_avg_epu8(avg2, kjixabcd_);
        webp_int32_to_mem(dst.add(3 * BPS as usize), _mm_cvtsi128_si32(abcdefg));
        webp_int32_to_mem(dst.add(2 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(abcdefg, 1)));
        webp_int32_to_mem(dst.add(1 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(abcdefg, 2)));
        webp_int32_to_mem(dst.add(0 * BPS as usize), _mm_cvtsi128_si32(_mm_srli_si128(abcdefg, 3)));
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn hu4_sse2(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let i = *top.offset(-2) as c_int;
        let j = *top.offset(-3) as c_int;
        let k = *top.offset(-4) as c_int;
        let l = *top.offset(-5) as c_int;
        *dst_func(dst, 0, 0) = avg2(i, j) as u8;
        *dst_func(dst, 2, 0) = avg2(j, k) as u8;
        *dst_func(dst, 0, 1) = avg2(j, k) as u8;
        *dst_func(dst, 2, 1) = avg2(k, l) as u8;
        *dst_func(dst, 0, 2) = avg2(k, l) as u8;
        *dst_func(dst, 1, 0) = avg3(i, j, k) as u8;
        *dst_func(dst, 3, 0) = avg3(j, k, l) as u8;
        *dst_func(dst, 1, 1) = avg3(j, k, l) as u8;
        *dst_func(dst, 3, 1) = avg3(k, l, l) as u8;
        *dst_func(dst, 1, 2) = avg3(k, l, l) as u8;
        *dst_func(dst, 3, 2) = l as u8;
        *dst_func(dst, 2, 2) = l as u8;
        *dst_func(dst, 0, 3) = l as u8;
        *dst_func(dst, 1, 3) = l as u8;
        *dst_func(dst, 2, 3) = l as u8;
        *dst_func(dst, 3, 3) = l as u8;
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn hd4_sse2(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let x = *top.offset(-1) as c_int;
        let i = *top.offset(-2) as c_int;
        let j = *top.offset(-3) as c_int;
        let k = *top.offset(-4) as c_int;
        let l = *top.offset(-5) as c_int;
        let a = *top.add(0) as c_int;
        let b = *top.add(1) as c_int;
        let c = *top.add(2) as c_int;

        *dst_func(dst, 0, 0) = avg2(i, x) as u8;
        *dst_func(dst, 2, 1) = avg2(i, x) as u8;
        *dst_func(dst, 0, 1) = avg2(j, i) as u8;
        *dst_func(dst, 2, 2) = avg2(j, i) as u8;
        *dst_func(dst, 0, 2) = avg2(k, j) as u8;
        *dst_func(dst, 2, 3) = avg2(k, j) as u8;
        *dst_func(dst, 0, 3) = avg2(l, k) as u8;

        *dst_func(dst, 3, 0) = avg3(a, b, c) as u8;
        *dst_func(dst, 2, 0) = avg3(x, a, b) as u8;
        *dst_func(dst, 1, 0) = avg3(i, x, a) as u8;
        *dst_func(dst, 3, 1) = avg3(i, x, a) as u8;
        *dst_func(dst, 1, 1) = avg3(j, i, x) as u8;
        *dst_func(dst, 3, 2) = avg3(j, i, x) as u8;
        *dst_func(dst, 1, 2) = avg3(k, j, i) as u8;
        *dst_func(dst, 3, 3) = avg3(k, j, i) as u8;
        *dst_func(dst, 1, 3) = avg3(l, k, j) as u8;
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn tm4_sse2(
    mut dst: *mut u8, // WEBP_RESTRICT
    top: *const u8,   // WEBP_RESTRICT
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let top_values = _mm_cvtsi32_si128(webp_mem_to_i32(top));
        let top_base = _mm_unpacklo_epi8(top_values, zero);
        for y in 0..4 {
            let val = *top.offset(-2 - y) as c_int - *top.offset(-1) as c_int;
            let base = _mm_set1_epi16(val as i16);
            let out = _mm_packus_epi16(_mm_add_epi16(base, top_base), zero);
            webp_int32_to_mem(dst, _mm_cvtsi128_si32(out));
            dst = dst.add(BPS as usize);
        }
    }
}

//------------------------------------------------------------------------------
// luma 4x4 prediction

/// Left samples are top[-5 .. -2], top_left is top[-1], top are
/// located at top[0..3], and top right is top[4..7]
#[cfg(target_feature = "sse2")]
unsafe fn intra4_preds_sse2(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        dc4_sse2(dst.add(I4DC4), top);
        tm4_sse2(dst.add(I4TM4), top);
        ve4_sse2(dst.add(I4VE4), top);
        he4_sse2(dst.add(I4HE4), top);
        rd4_sse2(dst.add(I4RD4), top);
        vr4_sse2(dst.add(I4VR4), top);
        ld4_sse2(dst.add(I4LD4), top);
        vl4_sse2(dst.add(I4VL4), top);
        hd4_sse2(dst.add(I4HD4), top);
        hu4_sse2(dst.add(I4HU4), top);
    }
}

//------------------------------------------------------------------------------
// Chroma 8x8 prediction (paragraph 12.2)

#[cfg(target_feature = "sse2")]
unsafe fn intra_chroma_preds_sse2(
    dst: *mut u8,    // WEBP_RESTRICT
    left: *const u8, // WEBP_RESTRICT
    top: *const u8,  // WEBP_RESTRICT
) {
    unsafe {
        // U block
        dc8uv_mode_sse2(dst.add(C8DC8), left, top);
        vertical_pred_sse2(dst.add(C8VE8), top, 8);
        horizontal_pred_sse2(dst.add(C8HE8), left, 8);
        true_motion_sse2(dst.add(C8TM8), left, top, 8);
        // V block
        let mut dst = dst.add(8);
        let top = if !top.is_null() { top.add(8) } else { top };
        let left = if !left.is_null() { left.add(16) } else { left };
        dc8uv_mode_sse2(dst.add(C8DC8), left, top);
        vertical_pred_sse2(dst.add(C8VE8), top, 8);
        horizontal_pred_sse2(dst.add(C8HE8), left, 8);
        true_motion_sse2(dst.add(C8TM8), left, top, 8);
    }
}

//------------------------------------------------------------------------------
// luma 16x16 prediction (paragraph 12.3)

#[cfg(target_feature = "sse2")]
unsafe fn intra16_preds_sse2(
    dst: *mut u8,    // WEBP_RESTRICT
    left: *const u8, // WEBP_RESTRICT
    top: *const u8,  // WEBP_RESTRICT
) {
    unsafe {
        dc16_mode_sse2(dst.add(I16DC16), left, top);
        vertical_pred_sse2(dst.add(I16VE16), top, 16);
        horizontal_pred_sse2(dst.add(I16HE16), left, 16);
        true_motion_sse2(dst.add(I16TM16), left, top, 16);
    }
}

//------------------------------------------------------------------------------
// Metric

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn subtract_and_accumulate_sse2(a: __m128i, b: __m128i) -> __m128i {
    unsafe {
        // take abs(a-b) in 8b
        let a_b = _mm_subs_epu8(a, b);
        let b_a = _mm_subs_epu8(b, a);
        let abs_a_b = _mm_or_si128(a_b, b_a);
        // zero-extend to 16b
        let zero = _mm_setzero_si128();
        let c0 = _mm_unpacklo_epi8(abs_a_b, zero);
        let c1 = _mm_unpackhi_epi8(abs_a_b, zero);
        // multiply with self
        let sum1 = _mm_madd_epi16(c0, c0);
        let sum2 = _mm_madd_epi16(c1, c1);
        _mm_add_epi32(sum1, sum2)
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn sse_16xn_sse2(
    mut a: *const u8, // WEBP_RESTRICT
    mut b: *const u8, // WEBP_RESTRICT
    num_pairs: c_int,
) -> c_int {
    unsafe {
        let mut sum = _mm_setzero_si128();
        let mut tmp = [0i32; 4];

        for _ in 0..num_pairs {
            let a0 = _mm_loadu_si128(a.add(BPS as usize * 0) as *const __m128i);
            let b0 = _mm_loadu_si128(b.add(BPS as usize * 0) as *const __m128i);
            let a1 = _mm_loadu_si128(a.add(BPS as usize * 1) as *const __m128i);
            let b1 = _mm_loadu_si128(b.add(BPS as usize * 1) as *const __m128i);
            let mut sum1 = subtract_and_accumulate_sse2(a0, b0);
            let mut sum2 = subtract_and_accumulate_sse2(a1, b1);
            sum = _mm_add_epi32(sum, _mm_add_epi32(sum1, sum2));
            a = a.add(2 * BPS as usize);
            b = b.add(2 * BPS as usize);
        }
        _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, sum);
        tmp[3] + tmp[2] + tmp[1] + tmp[0]
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn sse16x16_sse2(
    a: *const u8, // WEBP_RESTRICT
    b: *const u8, // WEBP_RESTRICT
) -> c_int {
    unsafe { sse_16xn_sse2(a, b, 8) }
}

#[cfg(target_feature = "sse2")]
unsafe fn sse16x8_sse2(
    a: *const u8, // WEBP_RESTRICT
    b: *const u8, // WEBP_RESTRICT
) -> c_int {
    unsafe { sse_16xn_sse2(a, b, 4) }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn load_8x16b_sse2(ptr: *const u8, zero: __m128i) -> __m128i {
    unsafe { _mm_unpacklo_epi8(_mm_loadl_epi64(ptr as *const __m128i), zero) }
}

#[cfg(target_feature = "sse2")]
unsafe fn sse8x8_sse2(
    mut a: *const u8, // WEBP_RESTRICT
    mut b: *const u8, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let zero = _mm_setzero_si128();
        let mut sum = zero;
        let mut tmp = [0i32; 4];
        for _ in 0..4 {
            let a0 = load_8x16b_sse2(a.add(BPS as usize * 0), zero);
            let a1 = load_8x16b_sse2(a.add(BPS as usize * 1), zero);
            let b0 = load_8x16b_sse2(b.add(BPS as usize * 0), zero);
            let b1 = load_8x16b_sse2(b.add(BPS as usize * 1), zero);
            // subtract
            let c0 = _mm_subs_epi16(a0, b0);
            let c1 = _mm_subs_epi16(a1, b1);
            // multiply/accumulate with self
            let d0 = _mm_madd_epi16(c0, c0);
            let d1 = _mm_madd_epi16(c1, c1);
            // collect
            let sum01 = _mm_add_epi32(d0, d1);
            sum = _mm_add_epi32(sum, sum01);
            a = a.add(2 * BPS as usize);
            b = b.add(2 * BPS as usize);
        }
        _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, sum);
        tmp[3] + tmp[2] + tmp[1] + tmp[0]
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn sse4x4_sse2(
    a: *const u8, // WEBP_RESTRICT
    b: *const u8, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let zero = _mm_setzero_si128();

        // Load values. Note that we read 8 pixels instead of 4,
        // but the a/b buffers are over-allocated to that effect.
        let a0 = _mm_loadl_epi64(a.add(BPS as usize * 0) as *const __m128i);
        let a1 = _mm_loadl_epi64(a.add(BPS as usize * 1) as *const __m128i);
        let a2 = _mm_loadl_epi64(a.add(BPS as usize * 2) as *const __m128i);
        let a3 = _mm_loadl_epi64(a.add(BPS as usize * 3) as *const __m128i);
        let b0 = _mm_loadl_epi64(b.add(BPS as usize * 0) as *const __m128i);
        let b1 = _mm_loadl_epi64(b.add(BPS as usize * 1) as *const __m128i);
        let b2 = _mm_loadl_epi64(b.add(BPS as usize * 2) as *const __m128i);
        let b3 = _mm_loadl_epi64(b.add(BPS as usize * 3) as *const __m128i);
        // Combine pair of lines.
        let a01 = _mm_unpacklo_epi32(a0, a1);
        let a23 = _mm_unpacklo_epi32(a2, a3);
        let b01 = _mm_unpacklo_epi32(b0, b1);
        let b23 = _mm_unpacklo_epi32(b2, b3);
        // Convert to 16b.
        let a01s = _mm_unpacklo_epi8(a01, zero);
        let a23s = _mm_unpacklo_epi8(a23, zero);
        let b01s = _mm_unpacklo_epi8(b01, zero);
        let b23s = _mm_unpacklo_epi8(b23, zero);
        // subtract, square and accumulate
        let d0 = _mm_subs_epi16(a01s, b01s);
        let d1 = _mm_subs_epi16(a23s, b23s);
        let e0 = _mm_madd_epi16(d0, d0);
        let e1 = _mm_madd_epi16(d1, d1);
        let sum = _mm_add_epi32(e0, e1);

        let mut tmp = [0i32; 4];
        _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, sum);
        tmp[3] + tmp[2] + tmp[1] + tmp[0]
    }
}

//------------------------------------------------------------------------------

#[cfg(target_feature = "sse2")]
unsafe fn mean16x4_sse2(
    ref_: *const u8, // WEBP_RESTRICT
    dc: *mut u32,
) {
    unsafe {
        let mask = _mm_set1_epi16(0x00ff);
        let a0 = _mm_loadu_si128(ref_.add(BPS as usize * 0) as *const __m128i);
        let a1 = _mm_loadu_si128(ref_.add(BPS as usize * 1) as *const __m128i);
        let a2 = _mm_loadu_si128(ref_.add(BPS as usize * 2) as *const __m128i);
        let a3 = _mm_loadu_si128(ref_.add(BPS as usize * 3) as *const __m128i);
        let b0 = _mm_srli_epi16(a0, 8); // hi byte
        let b1 = _mm_srli_epi16(a1, 8);
        let b2 = _mm_srli_epi16(a2, 8);
        let b3 = _mm_srli_epi16(a3, 8);
        let c0 = _mm_and_si128(a0, mask); // lo byte
        let c1 = _mm_and_si128(a1, mask);
        let c2 = _mm_and_si128(a2, mask);
        let c3 = _mm_and_si128(a3, mask);
        let d0 = _mm_add_epi32(b0, c0);
        let d1 = _mm_add_epi32(b1, c1);
        let d2 = _mm_add_epi32(b2, c2);
        let d3 = _mm_add_epi32(b3, c3);
        let e0 = _mm_add_epi32(d0, d1);
        let e1 = _mm_add_epi32(d2, d3);
        let f0 = _mm_add_epi32(e0, e1);
        let mut tmp = [0u16; 8];
        _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, f0);
        *dc.add(0) = (tmp[0] + tmp[1]) as u32;
        *dc.add(1) = (tmp[2] + tmp[3]) as u32;
        *dc.add(2) = (tmp[4] + tmp[5]) as u32;
        *dc.add(3) = (tmp[6] + tmp[7]) as u32;
    }
}

//------------------------------------------------------------------------------
// Texture distortion
//
// We try to match the spectral content (weighted) between source and
// reconstructed samples.

/// Hadamard transform
/// Returns the weighted sum of the absolute value of transformed coefficients.
/// w[] contains a row-major 4 by 4 symmetric matrix.
#[cfg(target_feature = "sse2")]
unsafe fn t_transform_sse2(
    in_a: *const u8, // WEBP_RESTRICT
    in_b: *const u8, // WEBP_RESTRICT
    w: *const u16,   // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let mut sum = [0i32; 4];
        let zero = _mm_setzero_si128();

        // Load and combine inputs.
        let (tmp_0, tmp_1, tmp_2, tmp_3) = {
            let in_a_0 = _mm_loadl_epi64(in_a.add(BPS as usize * 0) as *const __m128i);
            let in_a_1 = _mm_loadl_epi64(in_a.add(BPS as usize * 1) as *const __m128i);
            let in_a_2 = _mm_loadl_epi64(in_a.add(BPS as usize * 2) as *const __m128i);
            let in_a_3 = _mm_loadl_epi64(in_a.add(BPS as usize * 3) as *const __m128i);
            let in_b_0 = _mm_loadl_epi64(in_b.add(BPS as usize * 0) as *const __m128i);
            let in_b_1 = _mm_loadl_epi64(in_b.add(BPS as usize * 1) as *const __m128i);
            let in_b_2 = _mm_loadl_epi64(in_b.add(BPS as usize * 2) as *const __m128i);
            let in_b_3 = _mm_loadl_epi64(in_b.add(BPS as usize * 3) as *const __m128i);

            // Combine inA and inB (we'll do two transforms in parallel).
            let in_ab_0 = _mm_unpacklo_epi32(in_a_0, in_b_0);
            let in_ab_1 = _mm_unpacklo_epi32(in_a_1, in_b_1);
            let in_ab_2 = _mm_unpacklo_epi32(in_a_2, in_b_2);
            let in_ab_3 = _mm_unpacklo_epi32(in_a_3, in_b_3);
            // a00 a01 a02 a03   b00 b01 b02 b03
            // a10 a11 a12 a13   b10 b11 b12 b13
            // a20 a21 a22 a23   b20 b21 b22 b23
            // a30 a31 a32 a33   b30 b31 b32 b33
            (
                _mm_unpacklo_epi8(in_ab_0, zero),
                _mm_unpacklo_epi8(in_ab_1, zero),
                _mm_unpacklo_epi8(in_ab_2, zero),
                _mm_unpacklo_epi8(in_ab_3, zero),
            )
        };

        // Vertical pass first to avoid a transpose (vertical and horizontal passes
        // are commutative because w/kWeightY is symmetric) and subsequent transpose.
        let [tmp_0, tmp_1, tmp_2, tmp_3] = {
            // Calculate a and b (two 4x4 at once).
            let a0 = _mm_add_epi16(tmp_0, tmp_2);
            let a1 = _mm_add_epi16(tmp_1, tmp_3);
            let a2 = _mm_sub_epi16(tmp_1, tmp_3);
            let a3 = _mm_sub_epi16(tmp_0, tmp_2);
            let b0 = _mm_add_epi16(a0, a1);
            let b1 = _mm_add_epi16(a3, a2);
            let b2 = _mm_sub_epi16(a3, a2);
            let b3 = _mm_sub_epi16(a0, a1);
            // a00 a01 a02 a03   b00 b01 b02 b03
            // a10 a11 a12 a13   b10 b11 b12 b13
            // a20 a21 a22 a23   b20 b21 b22 b23
            // a30 a31 a32 a33   b30 b31 b32 b33

            // Transpose the two 4x4.
            vp8_transpose_2_4x4_16b([b0, b1, b2, b3])
        };

        // Horizontal pass and difference of weighted sums.
        {
            // Load all inputs.
            let w_0 = _mm_loadu_si128(w.add(0) as *const __m128i);
            let w_8 = _mm_loadu_si128(w.add(8) as *const __m128i);

            // Calculate a and b (two 4x4 at once).
            let a0 = _mm_add_epi16(tmp_0, tmp_2);
            let a1 = _mm_add_epi16(tmp_1, tmp_3);
            let a2 = _mm_sub_epi16(tmp_1, tmp_3);
            let a3 = _mm_sub_epi16(tmp_0, tmp_2);
            let b0 = _mm_add_epi16(a0, a1);
            let b1 = _mm_add_epi16(a3, a2);
            let b2 = _mm_sub_epi16(a3, a2);
            let b3 = _mm_sub_epi16(a0, a1);

            // Separate the transforms of inA and inB.
            let mut a_b0 = _mm_unpacklo_epi64(b0, b1);
            let mut a_b2 = _mm_unpacklo_epi64(b2, b3);
            let mut b_b0 = _mm_unpackhi_epi64(b0, b1);
            let mut b_b2 = _mm_unpackhi_epi64(b2, b3);

            {
                let d0 = _mm_sub_epi16(zero, a_b0);
                let d1 = _mm_sub_epi16(zero, a_b2);
                let d2 = _mm_sub_epi16(zero, b_b0);
                let d3 = _mm_sub_epi16(zero, b_b2);
                // abs(v), 16b
                a_b0 = _mm_max_epi16(a_b0, d0);
                a_b2 = _mm_max_epi16(a_b2, d1);
                b_b0 = _mm_max_epi16(b_b0, d2);
                b_b2 = _mm_max_epi16(b_b2, d3);
            }

            // weighted sums
            a_b0 = _mm_madd_epi16(a_b0, w_0);
            a_b2 = _mm_madd_epi16(a_b2, w_8);
            b_b0 = _mm_madd_epi16(b_b0, w_0);
            b_b2 = _mm_madd_epi16(b_b2, w_8);
            a_b0 = _mm_add_epi32(a_b0, a_b2);
            b_b0 = _mm_add_epi32(b_b0, b_b2);

            // difference of weighted sums
            a_b0 = _mm_sub_epi32(a_b0, b_b0);
            _mm_storeu_si128(sum.as_mut_ptr() as *mut __m128i, a_b0);
        }
        sum[0] + sum[1] + sum[2] + sum[3]
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn disto4x4_sse2(
    a: *const u8,  // WEBP_RESTRICT
    b: *const u8,  // WEBP_RESTRICT
    w: *const u16, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let diff_sum = t_transform_sse2(a, b, w);
        diff_sum.abs() >> 5
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn disto16x16_sse2(
    a: *const u8,  // WEBP_RESTRICT
    b: *const u8,  // WEBP_RESTRICT
    w: *const u16, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let mut d = 0;
        for y in (0..16 * BPS).step_by(4 * BPS as usize) {
            for x in (0..16).step_by(4) {
                d += disto4x4_sse2(a.add(x + y as usize), b.add(x + y as usize), w);
            }
        }
        d
    }
}

//------------------------------------------------------------------------------
// Quantization
//

//------------------------------------------------------------------------------
// Quantization
//

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn do_quantize_block_sse2(
    in_: *mut i16,
    out: *mut i16,
    sharpen: *const u16,   // WEBP_RESTRICT
    mtx: *const VP8Matrix, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let max_coeff_2047 = _mm_set1_epi16(MAX_LEVEL as i16);
        let zero = _mm_setzero_si128();

        // Load all inputs.
        let mut in0 = _mm_loadu_si128(in_.add(0) as *const __m128i);
        let mut in8 = _mm_loadu_si128(in_.add(8) as *const __m128i);
        let iq0 = _mm_loadu_si128((*mtx).iq.as_ptr().add(0) as *const __m128i);
        let iq8 = _mm_loadu_si128((*mtx).iq.as_ptr().add(8) as *const __m128i);
        let q0 = _mm_loadu_si128((*mtx).q.as_ptr().add(0) as *const __m128i);
        let q8 = _mm_loadu_si128((*mtx).q.as_ptr().add(8) as *const __m128i);

        // extract sign(in)  (0x0000 if positive, 0xffff if negative)
        let sign0 = _mm_cmpgt_epi16(zero, in0);
        let sign8 = _mm_cmpgt_epi16(zero, in8);

        // coeff = abs(in) = (in ^ sign) - sign
        let mut coeff0 = _mm_sub_epi16(_mm_xor_si128(in0, sign0), sign0);
        let mut coeff8 = _mm_sub_epi16(_mm_xor_si128(in8, sign8), sign8);

        // coeff = abs(in) + sharpen
        if !sharpen.is_null() {
            let sharpen0 = _mm_loadu_si128(sharpen.add(0) as *const __m128i);
            let sharpen8 = _mm_loadu_si128(sharpen.add(8) as *const __m128i);
            coeff0 = _mm_add_epi16(coeff0, sharpen0);
            coeff8 = _mm_add_epi16(coeff8, sharpen8);
        }

        // out = (coeff * iQ + B) >> QFIX
        let (out0, out8) = {
            // doing calculations with 32b precision (QFIX=17)
            // out = (coeff * iQ)
            let coeff_iq0h = _mm_mulhi_epu16(coeff0, iq0);
            let coeff_iq0l = _mm_mullo_epi16(coeff0, iq0);
            let coeff_iq8h = _mm_mulhi_epu16(coeff8, iq8);
            let coeff_iq8l = _mm_mullo_epi16(coeff8, iq8);
            let mut out_00 = _mm_unpacklo_epi16(coeff_iq0l, coeff_iq0h);
            let mut out_04 = _mm_unpackhi_epi16(coeff_iq0l, coeff_iq0h);
            let mut out_08 = _mm_unpacklo_epi16(coeff_iq8l, coeff_iq8h);
            let mut out_12 = _mm_unpackhi_epi16(coeff_iq8l, coeff_iq8h);
            // out = (coeff * iQ + B)
            let bias_00 = _mm_loadu_si128((*mtx).bias.as_ptr().add(0) as *const __m128i);
            let bias_04 = _mm_loadu_si128((*mtx).bias.as_ptr().add(4) as *const __m128i);
            let bias_08 = _mm_loadu_si128((*mtx).bias.as_ptr().add(8) as *const __m128i);
            let bias_12 = _mm_loadu_si128((*mtx).bias.as_ptr().add(12) as *const __m128i);
            out_00 = _mm_add_epi32(out_00, bias_00);
            out_04 = _mm_add_epi32(out_04, bias_04);
            out_08 = _mm_add_epi32(out_08, bias_08);
            out_12 = _mm_add_epi32(out_12, bias_12);
            // out = QUANTDIV(coeff, iQ, B, QFIX)
            out_00 = _mm_srai_epi32(out_00, QFIX as i32);
            out_04 = _mm_srai_epi32(out_04, QFIX as i32);
            out_08 = _mm_srai_epi32(out_08, QFIX as i32);
            out_12 = _mm_srai_epi32(out_12, QFIX as i32);

            // pack result as 16b
            let out0 = _mm_packs_epi32(out_00, out_04);
            let out8 = _mm_packs_epi32(out_08, out_12);

            // if (coeff > 2047) coeff = 2047
            let out0 = _mm_min_epi16(out0, max_coeff_2047);
            let out8 = _mm_min_epi16(out8, max_coeff_2047);
            (out0, out8)
        };

        // get sign back (if (sign[j]) out_n = -out_n)
        let out0 = _mm_xor_si128(out0, sign0);
        let out8 = _mm_xor_si128(out8, sign8);
        let out0 = _mm_sub_epi16(out0, sign0);
        let out8 = _mm_sub_epi16(out8, sign8);

        // in = out * Q
        in0 = _mm_mullo_epi16(out0, q0);
        in8 = _mm_mullo_epi16(out8, q8);

        _mm_storeu_si128(in_.add(0) as *mut __m128i, in0);
        _mm_storeu_si128(in_.add(8) as *mut __m128i, in8);

        // zigzag the output before storing it.
        //
        // The zigzag pattern can almost be reproduced with a small sequence of
        // shuffles. After it, we only need to swap the 7th (ending up in third
        // position instead of twelfth) and 8th values.
        let packed_out = {
            let mut out_z0 = _mm_shufflehi_epi16(out0, _MM_SHUFFLE(2, 1, 3, 0));
            out_z0 = _mm_shuffle_epi32(out_z0, _MM_SHUFFLE(3, 1, 2, 0));
            out_z0 = _mm_shufflehi_epi16(out_z0, _MM_SHUFFLE(3, 1, 0, 2));
            let mut out_z8 = _mm_shufflelo_epi16(out8, _MM_SHUFFLE(3, 0, 2, 1));
            out_z8 = _mm_shuffle_epi32(out_z8, _MM_SHUFFLE(3, 1, 2, 0));
            out_z8 = _mm_shufflelo_epi16(out_z8, _MM_SHUFFLE(1, 3, 2, 0));
            _mm_storeu_si128(out.add(0) as *mut __m128i, out_z0);
            _mm_storeu_si128(out.add(8) as *mut __m128i, out_z8);
            _mm_packs_epi16(out_z0, out_z8)
        };
        {
            let out_z_12 = *out.add(12);
            let out_z_3 = *out.add(3);
            *out.add(3) = out_z_12;
            *out.add(12) = out_z_3;
        }

        // detect if all 'out' values are zeroes or not
        (_mm_movemask_epi8(_mm_cmpeq_epi8(packed_out, zero)) != 0xffff) as c_int
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn quantize_block_sse2(
    in_: *mut i16,
    out: *mut i16,
    mtx: *const VP8Matrix, // WEBP_RESTRICT
) -> c_int {
    unsafe { do_quantize_block_sse2(in_, out, (*mtx).sharpen.as_ptr(), mtx) }
}

#[cfg(target_feature = "sse2")]
unsafe fn quantize_block_wht_sse2(
    in_: *mut i16,
    out: *mut i16,
    mtx: *const VP8Matrix, // WEBP_RESTRICT
) -> c_int {
    unsafe { do_quantize_block_sse2(in_, out, ptr::null(), mtx) }
}

#[cfg(target_feature = "sse2")]
unsafe fn quantize_2blocks_sse2(
    in_: *mut i16,
    out: *mut i16,
    mtx: *const VP8Matrix, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let sharpen = (*mtx).sharpen.as_ptr();
        let mut nz = do_quantize_block_sse2(in_.add(0 * 16), out.add(0 * 16), sharpen, mtx) << 0;
        nz |= do_quantize_block_sse2(in_.add(1 * 16), out.add(1 * 16), sharpen, mtx) << 1;
        nz
    }
}

//------------------------------------------------------------------------------
// Runtime-dispatched AVX2 kernels (x86_64)

#[inline(always)]
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) unsafe fn ftransform_dual_regs_avx2(src: *const u8, ref_: *const u8) -> (__m256i, __m256i) {
    unsafe {
        let src0 = _mm_loadl_epi64(src.add(0 * BPS as usize) as *const __m128i);
        let src1 = _mm_loadl_epi64(src.add(1 * BPS as usize) as *const __m128i);
        let src2 = _mm_loadl_epi64(src.add(2 * BPS as usize) as *const __m128i);
        let src3 = _mm_loadl_epi64(src.add(3 * BPS as usize) as *const __m128i);
        let ref0 = _mm_loadl_epi64(ref_.add(0 * BPS as usize) as *const __m128i);
        let ref1 = _mm_loadl_epi64(ref_.add(1 * BPS as usize) as *const __m128i);
        let ref2 = _mm_loadl_epi64(ref_.add(2 * BPS as usize) as *const __m128i);
        let ref3 = _mm_loadl_epi64(ref_.add(3 * BPS as usize) as *const __m128i);

        let diff0 = _mm_sub_epi16(_mm_cvtepu8_epi16(src0), _mm_cvtepu8_epi16(ref0));
        let diff1 = _mm_sub_epi16(_mm_cvtepu8_epi16(src1), _mm_cvtepu8_epi16(ref1));
        let diff2 = _mm_sub_epi16(_mm_cvtepu8_epi16(src2), _mm_cvtepu8_epi16(ref2));
        let diff3 = _mm_sub_epi16(_mm_cvtepu8_epi16(src3), _mm_cvtepu8_epi16(ref3));

        let shuf01l = _mm_unpacklo_epi32(diff0, diff1);
        let shuf23l = _mm_unpacklo_epi32(diff2, diff3);
        let shuf01h = _mm_unpackhi_epi32(diff0, diff1);
        let shuf23h = _mm_unpackhi_epi32(diff2, diff3);

        let in01 = _mm256_inserti128_si256(_mm256_castsi128_si256(shuf01l), shuf01h, 1);
        let in23 = _mm256_inserti128_si256(_mm256_castsi128_si256(shuf23l), shuf23h, 1);

        // Pass 1 (both 4x4 blocks in parallel in 256-bit lanes).
        let k937 = _mm256_set1_epi32(937);
        let k1812 = _mm256_set1_epi32(1812);
        let k88p = _mm256_set1_epi16(8);
        let k88m = _mm256_set_epi16(-8, 8, -8, 8, -8, 8, -8, 8, -8, 8, -8, 8, -8, 8, -8, 8);
        let k5352_2217p = _mm256_set_epi16(
            2217, 5352, 2217, 5352, 2217, 5352, 2217, 5352, 2217, 5352, 2217, 5352, 2217, 5352,
            2217, 5352,
        );
        let k5352_2217m = _mm256_set_epi16(
            -5352, 2217, -5352, 2217, -5352, 2217, -5352, 2217, -5352, 2217, -5352, 2217, -5352,
            2217, -5352, 2217,
        );

        let shuf01_p = _mm256_shufflehi_epi16(in01, _MM_SHUFFLE(2, 3, 0, 1));
        let shuf23_p = _mm256_shufflehi_epi16(in23, _MM_SHUFFLE(2, 3, 0, 1));
        let s01 = _mm256_unpacklo_epi64(shuf01_p, shuf23_p);
        let s32 = _mm256_unpackhi_epi64(shuf01_p, shuf23_p);
        let a01 = _mm256_add_epi16(s01, s32);
        let a32 = _mm256_sub_epi16(s01, s32);

        let tmp0 = _mm256_madd_epi16(a01, k88p);
        let tmp2 = _mm256_madd_epi16(a01, k88m);
        let tmp1 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(a32, k5352_2217p), k1812), 9);
        let tmp3 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(a32, k5352_2217m), k937), 9);
        let s03 = _mm256_packs_epi32(tmp0, tmp2);
        let s12 = _mm256_packs_epi32(tmp1, tmp3);
        let s_lo = _mm256_unpacklo_epi16(s03, s12);
        let s_hi = _mm256_unpackhi_epi16(s03, s12);
        let v01 = _mm256_unpacklo_epi32(s_lo, s_hi);
        let v32 = _mm256_shuffle_epi32(_mm256_unpackhi_epi32(s_lo, s_hi), _MM_SHUFFLE(1, 0, 3, 2));

        // Pass 2 (both 4x4 blocks in parallel in 256-bit lanes).
        let zero = _mm256_setzero_si256();
        let seven = _mm256_set1_epi16(7);
        let k5352_2217 = _mm256_set_epi16(
            5352, 2217, 5352, 2217, 5352, 2217, 5352, 2217, 5352, 2217, 5352, 2217, 5352, 2217,
            5352, 2217,
        );
        let k2217_5352 = _mm256_set_epi16(
            2217, -5352, 2217, -5352, 2217, -5352, 2217, -5352, 2217, -5352, 2217, -5352, 2217,
            -5352, 2217, -5352,
        );
        let k12000_plus_one = _mm256_set1_epi32(12000 + (1 << 16));
        let k51000 = _mm256_set1_epi32(51000);

        let a32_2 = _mm256_sub_epi16(v01, v32);
        let a22 = _mm256_unpackhi_epi64(a32_2, a32_2);
        let b23 = _mm256_unpacklo_epi16(a22, a32_2);
        let e1 = _mm256_srai_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(b23, k5352_2217), k12000_plus_one),
            16,
        );
        let e3 = _mm256_srai_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(b23, k2217_5352), k51000),
            16,
        );
        let f1 = _mm256_packs_epi32(e1, e1);
        let f3 = _mm256_packs_epi32(e3, e3);
        let g1 = _mm256_add_epi16(f1, _mm256_cmpeq_epi16(a32_2, zero));

        let a01_2 = _mm256_add_epi16(v01, v32);
        let a01_plus_7 = _mm256_add_epi16(a01_2, seven);
        let a11 = _mm256_unpackhi_epi64(a01_2, a01_2);
        let d0 = _mm256_srai_epi16(_mm256_add_epi16(a01_plus_7, a11), 4);
        let d2 = _mm256_srai_epi16(_mm256_sub_epi16(a01_plus_7, a11), 4);

        let d0_g1 = _mm256_unpacklo_epi64(d0, g1);
        let d2_f3 = _mm256_unpacklo_epi64(d2, f3);
        (d0_g1, d2_f3)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
unsafe fn ftransform2_avx2(src: *const u8, ref_: *const u8, out: *mut i16) {
    unsafe {
        let (d0_g1, d2_f3) = ftransform_dual_regs_avx2(src, ref_);
        let blk0 = _mm256_permute2x128_si256(d0_g1, d2_f3, 0x20);
        let blk1 = _mm256_permute2x128_si256(d0_g1, d2_f3, 0x31);
        _mm256_storeu_si256(out.add(0) as *mut __m256i, blk0);
        _mm256_storeu_si256(out.add(16) as *mut __m256i, blk1);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
unsafe fn ftransform_avx2(src: *const u8, ref_: *const u8, out: *mut i16) {
    unsafe {
        let src0 = _mm_loadl_epi64(src.add(0 * BPS as usize) as *const __m128i);
        let src1 = _mm_loadl_epi64(src.add(1 * BPS as usize) as *const __m128i);
        let src2 = _mm_loadl_epi64(src.add(2 * BPS as usize) as *const __m128i);
        let src3 = _mm_loadl_epi64(src.add(3 * BPS as usize) as *const __m128i);
        let src_0 = _mm_unpacklo_epi16(src0, src1);
        let src_1 = _mm_unpacklo_epi16(src2, src3);

        let ref0 = _mm_loadl_epi64(ref_.add(0 * BPS as usize) as *const __m128i);
        let ref1 = _mm_loadl_epi64(ref_.add(1 * BPS as usize) as *const __m128i);
        let ref2 = _mm_loadl_epi64(ref_.add(2 * BPS as usize) as *const __m128i);
        let ref3 = _mm_loadl_epi64(ref_.add(3 * BPS as usize) as *const __m128i);
        let ref_0 = _mm_unpacklo_epi16(ref0, ref1);
        let ref_1 = _mm_unpacklo_epi16(ref2, ref3);

        let row01 = _mm_sub_epi16(_mm_cvtepu8_epi16(src_0), _mm_cvtepu8_epi16(ref_0));
        let row23 = _mm_sub_epi16(_mm_cvtepu8_epi16(src_1), _mm_cvtepu8_epi16(ref_1));
        let mut v01 = _mm_setzero_si128();
        let mut v32 = _mm_setzero_si128();

        ftransform_pass1_sse2(&row01, &row23, &mut v01, &mut v32);
        ftransform_pass2_sse2(&v01, &v32, out);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,popcnt,bmi1,bmi2,lzcnt")]
unsafe fn collect_histogram_avx2_bmi2(
    ref_: *const u8,
    pred: *const u8,
    start_block: c_int,
    end_block: c_int,
    histo: &mut VP8Histogram,
) {
    unsafe {
        let zero = _mm256_setzero_si256();
        let max_coeff_thresh = _mm256_set1_epi16(MAX_COEFF_THRESH as i16);
        let mut distribution = [0i32; MAX_COEFF_THRESH as usize + 1];
        let mut zero_count: u32 = 0;

        #[inline(always)]
        unsafe fn accum_nz_lane(w: u64, mut m: u32, dist: &mut [i32; MAX_COEFF_THRESH as usize + 1]) {
            while m != 0 {
                let k = m.trailing_zeros();
                let bin = ((w >> (k << 3)) & 31) as usize;
                unsafe { *dist.get_unchecked_mut(bin) += 1 };
                m &= m - 1;
            }
        }

        let mut j = start_block;
        while j + 1 < end_block {
            let off0 = VP8DspScan[j as usize] as usize;
            let off1 = VP8DspScan[(j + 1) as usize] as usize;
            if off1 == off0 + 4 {
                let (d0_g1, d2_f3) = ftransform_dual_regs_avx2(ref_.add(off0), pred.add(off0));
                let bin0 =
                    _mm256_min_epi16(_mm256_srai_epi16(_mm256_abs_epi16(d0_g1), 3), max_coeff_thresh);
                let bin1 =
                    _mm256_min_epi16(_mm256_srai_epi16(_mm256_abs_epi16(d2_f3), 3), max_coeff_thresh);
                let packed = _mm256_packus_epi16(bin0, bin1);
                let nz = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(packed, zero)) as u32);
                zero_count += 32 - nz.count_ones();
                if nz != 0 {
                    let lo = _mm256_castsi256_si128(packed);
                    let hi = _mm256_extracti128_si256(packed, 1);
                    let m0 = nz & 0xff;
                    if m0 != 0 {
                        accum_nz_lane(_mm_cvtsi128_si64(lo) as u64, m0, &mut distribution);
                    }
                    let m1 = (nz >> 8) & 0xff;
                    if m1 != 0 {
                        accum_nz_lane(_mm_extract_epi64(lo, 1) as u64, m1, &mut distribution);
                    }
                    let m2 = (nz >> 16) & 0xff;
                    if m2 != 0 {
                        accum_nz_lane(_mm_cvtsi128_si64(hi) as u64, m2, &mut distribution);
                    }
                    let m3 = nz >> 24;
                    if m3 != 0 {
                        accum_nz_lane(_mm_extract_epi64(hi, 1) as u64, m3, &mut distribution);
                    }
                }
                j += 2;
            } else {
                break;
            }
        }

        let max_coeff_128 = _mm_set1_epi16(MAX_COEFF_THRESH as i16);
        let zero_128 = _mm_setzero_si128();
        while j < end_block {
            let mut out = [0i16; 16];
            let off = VP8DspScan[j as usize] as usize;
            ftransform_avx2(ref_.add(off), pred.add(off), out.as_mut_ptr());
            let out0 = _mm_loadu_si128(out.as_ptr().add(0) as *const __m128i);
            let out1 = _mm_loadu_si128(out.as_ptr().add(8) as *const __m128i);
            let bin0 = _mm_min_epi16(_mm_srai_epi16(_mm_abs_epi16(out0), 3), max_coeff_128);
            let bin1 = _mm_min_epi16(_mm_srai_epi16(_mm_abs_epi16(out1), 3), max_coeff_128);
            let packed = _mm_packus_epi16(bin0, bin1);
            let nz = (!_mm_movemask_epi8(_mm_cmpeq_epi8(packed, zero_128)) as u32) & 0xffff;
            zero_count += 16 - nz.count_ones();
            if nz != 0 {
                let m0 = nz & 0xff;
                if m0 != 0 {
                    accum_nz_lane(_mm_cvtsi128_si64(packed) as u64, m0, &mut distribution);
                }
                let m1 = nz >> 8;
                if m1 != 0 {
                    accum_nz_lane(_mm_extract_epi64(packed, 1) as u64, m1, &mut distribution);
                }
            }
            j += 1;
        }
        distribution[0] = zero_count as i32;
        vp8_set_histogram_data(&distribution, histo);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
pub(crate) unsafe fn load_4x4_u8_avx2(p: *const u8) -> __m128i {
    unsafe {
        let r0 = _mm_cvtsi32_si128(webp_mem_to_i32(p.add(0 * BPS as usize)));
        let r1 = _mm_cvtsi32_si128(webp_mem_to_i32(p.add(1 * BPS as usize)));
        let r2 = _mm_cvtsi32_si128(webp_mem_to_i32(p.add(2 * BPS as usize)));
        let r3 = _mm_cvtsi32_si128(webp_mem_to_i32(p.add(3 * BPS as usize)));
        _mm_unpacklo_epi64(_mm_unpacklo_epi32(r0, r1), _mm_unpacklo_epi32(r2, r3))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
pub(crate) unsafe fn store_4x4_u8_avx2(dst: *mut u8, v: __m128i) {
    unsafe {
        webp_int32_to_mem(dst.add(0 * BPS as usize), _mm_cvtsi128_si32(v));
        webp_int32_to_mem(dst.add(1 * BPS as usize), _mm_extract_epi32(v, 1));
        webp_int32_to_mem(dst.add(2 * BPS as usize), _mm_extract_epi32(v, 2));
        webp_int32_to_mem(dst.add(3 * BPS as usize), _mm_extract_epi32(v, 3));
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
pub(crate) unsafe fn prep_ftransform_src_avx2(src_u8: __m128i) -> (__m128i, __m128i) {
    unsafe {
        let s01 = _mm_unpacklo_epi16(src_u8, _mm_srli_si128(src_u8, 4));
        let s23 = _mm_unpacklo_epi16(_mm_srli_si128(src_u8, 8), _mm_srli_si128(src_u8, 12));
        (_mm_cvtepu8_epi16(s01), _mm_cvtepu8_epi16(s23))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
pub(crate) unsafe fn ftransform_regs_avx2(
    src_ft_01: __m128i,
    src_ft_23: __m128i,
    ref_u8: __m128i,
) -> __m256i {
    unsafe {
        let r01 = _mm_unpacklo_epi16(ref_u8, _mm_srli_si128(ref_u8, 4));
        let r23 = _mm_unpacklo_epi16(_mm_srli_si128(ref_u8, 8), _mm_srli_si128(ref_u8, 12));
        let row01 = _mm_sub_epi16(src_ft_01, _mm_cvtepu8_epi16(r01));
        let row23 = _mm_sub_epi16(src_ft_23, _mm_cvtepu8_epi16(r23));
        let mut v01 = _mm_setzero_si128();
        let mut v32 = _mm_setzero_si128();
        ftransform_pass1_sse2(&row01, &row23, &mut v01, &mut v32);
        let (d0_g1, d2_f3) = ftransform_pass2_regs_sse2(&v01, &v32);
        _mm256_inserti128_si256(_mm256_castsi128_si256(d0_g1), d2_f3, 1)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
pub(crate) unsafe fn do_quantize_block_regs_avx2(
    in_v: __m256i,
    sharpen: *const u16,
    mtx: *const VP8Matrix,
) -> (__m256i, __m256i, bool) {
    unsafe {
        let max_coeff_2047 = _mm256_set1_epi16(MAX_LEVEL as i16);
        let iq_v = _mm256_loadu_si256((*mtx).iq.as_ptr() as *const __m256i);
        let q_v = _mm256_loadu_si256((*mtx).q.as_ptr() as *const __m256i);

        let mut coeff = _mm256_abs_epi16(in_v);
        if !sharpen.is_null() {
            let sharpen_v = _mm256_loadu_si256(sharpen as *const __m256i);
            coeff = _mm256_add_epi16(coeff, sharpen_v);
        }

        let coeff_iq_h = _mm256_mulhi_epu16(coeff, iq_v);
        let coeff_iq_l = _mm256_mullo_epi16(coeff, iq_v);
        let out_lo = _mm256_unpacklo_epi16(coeff_iq_l, coeff_iq_h);
        let out_hi = _mm256_unpackhi_epi16(coeff_iq_l, coeff_iq_h);

        let bias0 = _mm256_loadu_si256((*mtx).bias.as_ptr().add(0) as *const __m256i);
        let bias8 = _mm256_loadu_si256((*mtx).bias.as_ptr().add(8) as *const __m256i);
        let bias_lo = _mm256_permute2x128_si256(bias0, bias8, 0x20);
        let bias_hi = _mm256_permute2x128_si256(bias0, bias8, 0x31);

        let out_lo = _mm256_srai_epi32(_mm256_add_epi32(out_lo, bias_lo), QFIX as i32);
        let out_hi = _mm256_srai_epi32(_mm256_add_epi32(out_hi, bias_hi), QFIX as i32);

        let out_v = _mm256_min_epi16(_mm256_packs_epi32(out_lo, out_hi), max_coeff_2047);
        let out_v = _mm256_sign_epi16(out_v, in_v);

        let is_nz = _mm256_testz_si256(out_v, out_v) == 0;
        if !is_nz {
            let z = _mm256_setzero_si256();
            return (z, z, false);
        }

        let dequant_v = _mm256_mullo_epi16(out_v, q_v);
        let swapped = _mm256_permute2x128_si256(out_v, out_v, 0x01);
        let k_same = _mm256_setr_epi8(
            0, 1, 2, 3, 8, 9, -1, -1, 10, 11, 4, 5, 6, 7, 12, 13, 2, 3, 8, 9, 10, 11, 4, 5, -1, -1,
            6, 7, 12, 13, 14, 15,
        );
        let k_cross = _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            -1, -1, 14, 15, -1, -1, -1, -1, -1, -1,
        );
        let out_z = _mm256_or_si256(
            _mm256_shuffle_epi8(out_v, k_same),
            _mm256_shuffle_epi8(swapped, k_cross),
        );
        (dequant_v, out_z, true)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
pub(crate) unsafe fn itransform_one_regs_avx2(ref_u8: __m128i, in_v: __m256i) -> __m128i {
    unsafe {
        let in01 = _mm256_castsi256_si128(in_v);
        let in23 = _mm256_extracti128_si256(in_v, 1);
        let ac = _mm_or_si128(_mm_srli_si128(in01, 2), in23);
        let (t01, t23) = if _mm_testz_si128(ac, ac) != 0 {
            let dc = _mm_set1_epi16((_mm_cvtsi128_si32(in01) as i16).wrapping_add(4) >> 3);
            (dc, dc)
        } else {
            let k1k2 = _mm_set_epi16(-30068, -30068, -30068, -30068, 20091, 20091, 20091, 20091);
            let k2k1 = _mm_set_epi16(20091, 20091, 20091, 20091, -30068, -30068, -30068, -30068);
            let zero_four = _mm_set_epi16(0, 0, 0, 0, 4, 4, 4, 4);

            let (t01, t23) = {
                let in1 = _mm_unpackhi_epi64(in01, in01);
                let in3 = _mm_unpackhi_epi64(in23, in23);
                let a_d3 = _mm_add_epi16(in01, in23);
                let b_c3 = _mm_sub_epi16(in01, in23);
                let c1d1 = _mm_mulhi_epi16(in1, k2k1);
                let c2d2 = _mm_mulhi_epi16(in3, k1k2);
                let c = _mm_add_epi16(_mm_unpackhi_epi64(b_c3, b_c3), _mm_sub_epi16(c1d1, c2d2));
                let du = _mm_add_epi16(a_d3, _mm_add_epi16(c1d1, c2d2));
                let d = _mm_unpackhi_epi64(du, du);
                let comb_ab = _mm_unpacklo_epi64(a_d3, b_c3);
                let comb_dc = _mm_unpacklo_epi64(d, c);
                let tmp01 = _mm_add_epi16(comb_ab, comb_dc);
                let tmp23 =
                    _mm_shuffle_epi32(_mm_sub_epi16(comb_ab, comb_dc), _MM_SHUFFLE(1, 0, 3, 2));
                let tr0 = _mm_unpacklo_epi16(tmp01, tmp23);
                let tr1 = _mm_unpackhi_epi16(tmp01, tmp23);
                (_mm_unpacklo_epi16(tr0, tr1), _mm_unpackhi_epi16(tr0, tr1))
            };

            let t1 = _mm_unpackhi_epi64(t01, t01);
            let t3 = _mm_unpackhi_epi64(t23, t23);
            let dc = _mm_add_epi16(t01, zero_four);
            let a_d3 = _mm_add_epi16(dc, t23);
            let b_c3 = _mm_sub_epi16(dc, t23);
            let c1d1 = _mm_mulhi_epi16(t1, k2k1);
            let c2d2 = _mm_mulhi_epi16(t3, k1k2);
            let c = _mm_add_epi16(_mm_unpackhi_epi64(b_c3, b_c3), _mm_sub_epi16(c1d1, c2d2));
            let du = _mm_add_epi16(a_d3, _mm_add_epi16(c1d1, c2d2));
            let d = _mm_unpackhi_epi64(du, du);
            let comb_ab = _mm_unpacklo_epi64(a_d3, b_c3);
            let comb_dc = _mm_unpacklo_epi64(d, c);
            let shifted01 = _mm_srai_epi16(_mm_add_epi16(comb_ab, comb_dc), 3);
            let shifted23 = _mm_srai_epi16(
                _mm_shuffle_epi32(_mm_sub_epi16(comb_ab, comb_dc), _MM_SHUFFLE(1, 0, 3, 2)),
                3,
            );
            let tr0 = _mm_unpacklo_epi16(shifted01, shifted23);
            let tr1 = _mm_unpackhi_epi16(shifted01, shifted23);
            (_mm_unpacklo_epi16(tr0, tr1), _mm_unpackhi_epi16(tr0, tr1))
        };

        let ref01_16 = _mm_add_epi16(_mm_cvtepu8_epi16(ref_u8), t01);
        let ref23_16 = _mm_add_epi16(_mm_cvtepu8_epi16(_mm_srli_si128(ref_u8, 8)), t23);
        _mm_packus_epi16(ref01_16, ref23_16)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
pub(crate) unsafe fn sse4x4_regs_avx2(src_16: __m256i, b_u8: __m128i) -> c_int {
    unsafe {
        let d = _mm256_sub_epi16(src_16, _mm256_cvtepu8_epi16(b_u8));
        let sq = _mm256_madd_epi16(d, d);
        let sum128 = _mm_add_epi32(_mm256_castsi256_si128(sq), _mm256_extracti128_si256(sq, 1));
        let sum64 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
        let sum32 = _mm_add_epi32(sum64, _mm_srli_si128(sum64, 4));
        _mm_cvtsi128_si32(sum32)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
pub(crate) unsafe fn ftransform_wht_dense_regs_avx2(dc_in: *const i16) -> __m256i {
    unsafe {
        // Compute 4x4 forward WHT on contiguous 16 x i16 DC inputs (exact match to ftransform_wht_sse2).
        let k_mult = _mm_set_epi16(-1, 1, -1, 1, 1, 1, 1, 1);
        let r01 = _mm_loadu_si128(dc_in.add(0) as *const __m128i);
        let r23 = _mm_loadu_si128(dc_in.add(8) as *const __m128i);
        let rows = [r01, _mm_srli_si128(r01, 8), r23, _mm_srli_si128(r23, 8)];
        let mut wrow = [_mm_setzero_si128(); 4];
        for i in 0..4 {
            let r = rows[i];
            let s01 = r; // [d0, d1, d2, d3, ...]
            let s23 = _mm_srli_si128(r, 4); // [d2, d3, ...]
            let b0 = _mm_adds_epi16(s01, s23); // [a0, a1, ...]
            let b1 = _mm_subs_epi16(s01, s23); // [a3, a2, ...]
            let c0 = _mm_unpacklo_epi32(b0, b1); // [a0, a1, a3, a2, ...]
            let c1 = _mm_unpacklo_epi32(b1, b0); // [a3, a2, a0, a1, ...]
            let d = _mm_unpacklo_epi64(c0, c1);
            wrow[i] = _mm_madd_epi16(d, k_mult);
        }
        let a0 = _mm_add_epi32(wrow[0], wrow[2]);
        let a1 = _mm_add_epi32(wrow[1], wrow[3]);
        let a2 = _mm_sub_epi32(wrow[1], wrow[3]);
        let a3 = _mm_sub_epi32(wrow[0], wrow[2]);
        let a0a3 = _mm_packs_epi32(a0, a3);
        let a1a2 = _mm_packs_epi32(a1, a2);
        let b0b1 = _mm_srai_epi16(_mm_add_epi16(a0a3, a1a2), 1);
        let b3b2 = _mm_sub_epi16(a0a3, a1a2);
        let b2b3 = _mm_srai_epi16(_mm_unpacklo_epi64(_mm_unpackhi_epi64(b3b2, b3b2), b3b2), 1);
        _mm256_inserti128_si256(_mm256_castsi128_si256(b0b1), b2b3, 1)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
pub(crate) unsafe fn transform_wht_dense_regs_avx2(in_v: __m256i) -> [i16; 16] {
    unsafe {
        // Exact 32-bit match to transform_wht_rust, returning dense [i16; 16].
        let lo = _mm256_castsi256_si128(in_v);
        let hi = _mm256_extracti128_si256(in_v, 1);
        let r0 = std::arch::x86_64::_mm_cvtepi16_epi32(lo);
        let r1 = std::arch::x86_64::_mm_cvtepi16_epi32(_mm_srli_si128(lo, 8));
        let r2 = std::arch::x86_64::_mm_cvtepi16_epi32(hi);
        let r3 = std::arch::x86_64::_mm_cvtepi16_epi32(_mm_srli_si128(hi, 8));

        let a0 = _mm_add_epi32(r0, r3);
        let a1 = _mm_add_epi32(r1, r2);
        let a2 = _mm_sub_epi32(r1, r2);
        let a3 = _mm_sub_epi32(r0, r3);
        let t0 = _mm_add_epi32(a0, a1);
        let t1 = _mm_add_epi32(a3, a2);
        let t2 = _mm_sub_epi32(a0, a1);
        let t3 = _mm_sub_epi32(a3, a2);

        // 4x4 i32 transpose (t0..t3 -> c0..c3).
        let u0 = _mm_unpacklo_epi32(t0, t1);
        let u1 = _mm_unpackhi_epi32(t0, t1);
        let u2 = _mm_unpacklo_epi32(t2, t3);
        let u3 = _mm_unpackhi_epi32(t2, t3);
        let c0 = _mm_unpacklo_epi64(u0, u2);
        let c1 = _mm_unpackhi_epi64(u0, u2);
        let c2 = _mm_unpacklo_epi64(u1, u3);
        let c3 = _mm_unpackhi_epi64(u1, u3);

        let dc = _mm_add_epi32(c0, _mm_set1_epi32(3));
        let b0 = _mm_add_epi32(dc, c3);
        let b1 = _mm_add_epi32(c1, c2);
        let b2 = _mm_sub_epi32(c1, c2);
        let b3 = _mm_sub_epi32(dc, c3);
        let o0 = _mm_srai_epi32(_mm_add_epi32(b0, b1), 3);
        let o1 = _mm_srai_epi32(_mm_add_epi32(b3, b2), 3);
        let o2 = _mm_srai_epi32(_mm_sub_epi32(b0, b1), 3);
        let o3 = _mm_srai_epi32(_mm_sub_epi32(b3, b2), 3);

        // Transpose back so out[i*4 + 0..4] holds row i.
        let v0 = _mm_unpacklo_epi32(o0, o1);
        let v1 = _mm_unpackhi_epi32(o0, o1);
        let v2 = _mm_unpacklo_epi32(o2, o3);
        let v3 = _mm_unpackhi_epi32(o2, o3);
        let row0 = _mm_unpacklo_epi64(v0, v2);
        let row1 = _mm_unpackhi_epi64(v0, v2);
        let row2 = _mm_unpacklo_epi64(v1, v3);
        let row3 = _mm_unpackhi_epi64(v1, v3);

        let mut out = [0i16; 16];
        _mm_storeu_si128(out.as_mut_ptr().add(0) as *mut __m128i, _mm_packs_epi32(row0, row1));
        _mm_storeu_si128(out.as_mut_ptr().add(8) as *mut __m128i, _mm_packs_epi32(row2, row3));
        out
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
pub(crate) unsafe fn itransform_two_and_sse_avx2(
    src: *const u8,
    ref_: *const u8,
    in0_v: __m256i,
    in1_v: __m256i,
    override_dc: bool,
    dc0_val: i16,
    dc1_val: i16,
    dst: *mut u8,
) -> c_int {
    unsafe {
        let mut tmp0 = _mm256_castsi256_si128(in0_v);
        let tmp1 = _mm256_extracti128_si256(in0_v, 1);
        let mut tmp2 = _mm256_castsi256_si128(in1_v);
        let tmp3 = _mm256_extracti128_si256(in1_v, 1);
        if override_dc {
            tmp0 = _mm_insert_epi16(tmp0, dc0_val as i32, 0);
            tmp2 = _mm_insert_epi16(tmp2, dc1_val as i32, 0);
        }

        let ac = _mm_or_si128(
            _mm_or_si128(_mm_srli_si128(tmp0, 2), tmp1),
            _mm_or_si128(_mm_srli_si128(tmp2, 2), tmp3),
        );
        let [t0, t1, t2, t3] = if _mm_testz_si128(ac, ac) != 0 {
            let d0 = (_mm_cvtsi128_si32(tmp0) as i16).wrapping_add(4) >> 3;
            let d1 = (_mm_cvtsi128_si32(tmp2) as i16).wrapping_add(4) >> 3;
            let t = _mm_unpacklo_epi64(_mm_set1_epi16(d0), _mm_set1_epi16(d1));
            [t, t, t, t]
        } else {
            let k1 = _mm_set1_epi16(20091);
            let k2 = _mm_set1_epi16(-30068);
            let in0 = _mm_unpacklo_epi64(tmp0, tmp2);
            let in1 = _mm_unpackhi_epi64(tmp0, tmp2);
            let in2 = _mm_unpacklo_epi64(tmp1, tmp3);
            let in3 = _mm_unpackhi_epi64(tmp1, tmp3);

            let [t0, t1, t2, t3] = {
                let a = _mm_add_epi16(in0, in2);
                let b = _mm_sub_epi16(in0, in2);
                let c = _mm_add_epi16(
                    _mm_sub_epi16(in1, in3),
                    _mm_sub_epi16(_mm_mulhi_epi16(in1, k2), _mm_mulhi_epi16(in3, k1)),
                );
                let d = _mm_add_epi16(
                    _mm_add_epi16(in1, in3),
                    _mm_add_epi16(_mm_mulhi_epi16(in1, k1), _mm_mulhi_epi16(in3, k2)),
                );
                vp8_transpose_2_4x4_16b([
                    _mm_add_epi16(a, d),
                    _mm_add_epi16(b, c),
                    _mm_sub_epi16(b, c),
                    _mm_sub_epi16(a, d),
                ])
            };

            let dc = _mm_add_epi16(t0, _mm_set1_epi16(4));
            let a = _mm_add_epi16(dc, t2);
            let b = _mm_sub_epi16(dc, t2);
            let c = _mm_add_epi16(
                _mm_sub_epi16(t1, t3),
                _mm_sub_epi16(_mm_mulhi_epi16(t1, k2), _mm_mulhi_epi16(t3, k1)),
            );
            let d = _mm_add_epi16(
                _mm_add_epi16(t1, t3),
                _mm_add_epi16(_mm_mulhi_epi16(t1, k1), _mm_mulhi_epi16(t3, k2)),
            );
            vp8_transpose_2_4x4_16b([
                _mm_srai_epi16(_mm_add_epi16(a, d), 3),
                _mm_srai_epi16(_mm_add_epi16(b, c), 3),
                _mm_srai_epi16(_mm_sub_epi16(b, c), 3),
                _mm_srai_epi16(_mm_sub_epi16(a, d), 3),
            ])
        };

        let r0 = _mm_packus_epi16(
            _mm_add_epi16(
                _mm_cvtepu8_epi16(_mm_loadl_epi64(ref_.add(0 * BPS as usize) as *const __m128i)),
                t0,
            ),
            _mm_setzero_si128(),
        );
        let r1 = _mm_packus_epi16(
            _mm_add_epi16(
                _mm_cvtepu8_epi16(_mm_loadl_epi64(ref_.add(1 * BPS as usize) as *const __m128i)),
                t1,
            ),
            _mm_setzero_si128(),
        );
        let r2 = _mm_packus_epi16(
            _mm_add_epi16(
                _mm_cvtepu8_epi16(_mm_loadl_epi64(ref_.add(2 * BPS as usize) as *const __m128i)),
                t2,
            ),
            _mm_setzero_si128(),
        );
        let r3 = _mm_packus_epi16(
            _mm_add_epi16(
                _mm_cvtepu8_epi16(_mm_loadl_epi64(ref_.add(3 * BPS as usize) as *const __m128i)),
                t3,
            ),
            _mm_setzero_si128(),
        );

        _mm_storel_epi64(dst.add(0 * BPS as usize) as *mut __m128i, r0);
        _mm_storel_epi64(dst.add(1 * BPS as usize) as *mut __m128i, r1);
        _mm_storel_epi64(dst.add(2 * BPS as usize) as *mut __m128i, r2);
        _mm_storel_epi64(dst.add(3 * BPS as usize) as *mut __m128i, r3);

        let d0 = _mm_sub_epi16(
            _mm_cvtepu8_epi16(_mm_loadl_epi64(src.add(0 * BPS as usize) as *const __m128i)),
            _mm_cvtepu8_epi16(r0),
        );
        let d1 = _mm_sub_epi16(
            _mm_cvtepu8_epi16(_mm_loadl_epi64(src.add(1 * BPS as usize) as *const __m128i)),
            _mm_cvtepu8_epi16(r1),
        );
        let d2 = _mm_sub_epi16(
            _mm_cvtepu8_epi16(_mm_loadl_epi64(src.add(2 * BPS as usize) as *const __m128i)),
            _mm_cvtepu8_epi16(r2),
        );
        let d3 = _mm_sub_epi16(
            _mm_cvtepu8_epi16(_mm_loadl_epi64(src.add(3 * BPS as usize) as *const __m128i)),
            _mm_cvtepu8_epi16(r3),
        );
        let s01 = _mm_add_epi32(_mm_madd_epi16(d0, d0), _mm_madd_epi16(d1, d1));
        let s23 = _mm_add_epi32(_mm_madd_epi16(d2, d2), _mm_madd_epi16(d3, d3));
        let sum = _mm_add_epi32(s01, s23);
        let sum64 = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
        let sum32 = _mm_add_epi32(sum64, _mm_srli_si128(sum64, 4));
        _mm_cvtsi128_si32(sum32)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
pub(crate) unsafe fn wht_score_4x4_regs_avx2(x_u8: __m128i, w_all: __m256i) -> i32 {
    unsafe {
        let tmp_0 = _mm_cvtepu8_epi16(x_u8);
        let tmp_1 = _mm_cvtepu8_epi16(_mm_srli_si128(x_u8, 4));
        let tmp_2 = _mm_cvtepu8_epi16(_mm_srli_si128(x_u8, 8));
        let tmp_3 = _mm_cvtepu8_epi16(_mm_srli_si128(x_u8, 12));

        let a0 = _mm_add_epi16(tmp_0, tmp_2);
        let a1 = _mm_add_epi16(tmp_1, tmp_3);
        let a2 = _mm_sub_epi16(tmp_1, tmp_3);
        let a3 = _mm_sub_epi16(tmp_0, tmp_2);
        let [tmp_0, tmp_1, tmp_2, tmp_3] = vp8_transpose_2_4x4_16b([
            _mm_add_epi16(a0, a1),
            _mm_add_epi16(a3, a2),
            _mm_sub_epi16(a3, a2),
            _mm_sub_epi16(a0, a1),
        ]);

        let a0 = _mm_add_epi16(tmp_0, tmp_2);
        let a1 = _mm_add_epi16(tmp_1, tmp_3);
        let a2 = _mm_sub_epi16(tmp_1, tmp_3);
        let a3 = _mm_sub_epi16(tmp_0, tmp_2);
        let b0 = _mm_add_epi16(a0, a1);
        let b1 = _mm_add_epi16(a3, a2);
        let b2 = _mm_sub_epi16(a3, a2);
        let b3 = _mm_sub_epi16(a0, a1);

        let x_all = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_unpacklo_epi64(b0, b1)),
            _mm_unpacklo_epi64(b2, b3),
            1,
        );
        let prod = _mm256_madd_epi16(_mm256_abs_epi16(x_all), w_all);
        let sum128 = _mm_add_epi32(_mm256_castsi256_si128(prod), _mm256_extracti128_si256(prod, 1));
        let sum64 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
        let sum32 = _mm_add_epi32(sum64, _mm_srli_si128(sum64, 4));
        _mm_cvtsi128_si32(sum32)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
unsafe fn collect_histogram_avx2(
    ref_: *const u8,
    pred: *const u8,
    start_block: c_int,
    end_block: c_int,
    histo: &mut VP8Histogram,
) {
    unsafe {
        let max_coeff_thresh = _mm256_set1_epi16(MAX_COEFF_THRESH as i16);
        let mut distribution = [0i32; MAX_COEFF_THRESH as usize + 1];

        let mut j = start_block;
        while j + 1 < end_block {
            let off0 = VP8DspScan[j as usize] as usize;
            let off1 = VP8DspScan[(j + 1) as usize] as usize;
            if off1 == off0 + 4 {
                let (d0_g1, d2_f3) = ftransform_dual_regs_avx2(ref_.add(off0), pred.add(off0));
                let bin0 =
                    _mm256_min_epi16(_mm256_srai_epi16(_mm256_abs_epi16(d0_g1), 3), max_coeff_thresh);
                let bin1 =
                    _mm256_min_epi16(_mm256_srai_epi16(_mm256_abs_epi16(d2_f3), 3), max_coeff_thresh);
                let packed = _mm256_packus_epi16(bin0, bin1);
                let lo = _mm256_castsi256_si128(packed);
                let hi = _mm256_extracti128_si256(packed, 1);
                let words = [
                    _mm_cvtsi128_si64(lo) as u64,
                    _mm_cvtsi128_si64(_mm_srli_si128(lo, 8)) as u64,
                    _mm_cvtsi128_si64(hi) as u64,
                    _mm_cvtsi128_si64(_mm_srli_si128(hi, 8)) as u64,
                ];
                for mut w in words {
                    for _ in 0..8 {
                        distribution[(w & 31) as usize] += 1;
                        w >>= 8;
                    }
                }
                j += 2;
            } else {
                break;
            }
        }

        let max_coeff_128 = _mm_set1_epi16(MAX_COEFF_THRESH as i16);
        while j < end_block {
            let mut out = [0i16; 16];
            let off = VP8DspScan[j as usize] as usize;
            ftransform_avx2(ref_.add(off), pred.add(off), out.as_mut_ptr());
            let out0 = _mm_loadu_si128(out.as_ptr().add(0) as *const __m128i);
            let out1 = _mm_loadu_si128(out.as_ptr().add(8) as *const __m128i);
            let bin0 = _mm_min_epi16(_mm_srai_epi16(_mm_abs_epi16(out0), 3), max_coeff_128);
            let bin1 = _mm_min_epi16(_mm_srai_epi16(_mm_abs_epi16(out1), 3), max_coeff_128);
            let packed = _mm_packus_epi16(bin0, bin1);
            for mut w in [
                _mm_cvtsi128_si64(packed) as u64,
                _mm_cvtsi128_si64(_mm_srli_si128(packed, 8)) as u64,
            ] {
                for _ in 0..8 {
                    distribution[(w & 31) as usize] += 1;
                    w >>= 8;
                }
            }
            j += 1;
        }
        vp8_set_histogram_data(&distribution, histo);
    }
}

#[inline(always)]
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
unsafe fn do_quantize_block_avx2(
    in_: *mut i16,
    out: *mut i16,
    sharpen: *const u16,
    mtx: *const VP8Matrix,
) -> c_int {
    unsafe {
        let max_coeff_2047 = _mm256_set1_epi16(MAX_LEVEL as i16);
        let in_v = _mm256_loadu_si256(in_ as *const __m256i);
        let iq_v = _mm256_loadu_si256((*mtx).iq.as_ptr() as *const __m256i);
        let q_v = _mm256_loadu_si256((*mtx).q.as_ptr() as *const __m256i);

        let mut coeff = _mm256_abs_epi16(in_v);
        if !sharpen.is_null() {
            let sharpen_v = _mm256_loadu_si256(sharpen as *const __m256i);
            coeff = _mm256_add_epi16(coeff, sharpen_v);
        }

        let coeff_iq_h = _mm256_mulhi_epu16(coeff, iq_v);
        let coeff_iq_l = _mm256_mullo_epi16(coeff, iq_v);
        let out_lo = _mm256_unpacklo_epi16(coeff_iq_l, coeff_iq_h);
        let out_hi = _mm256_unpackhi_epi16(coeff_iq_l, coeff_iq_h);

        let bias0 = _mm256_loadu_si256((*mtx).bias.as_ptr().add(0) as *const __m256i);
        let bias8 = _mm256_loadu_si256((*mtx).bias.as_ptr().add(8) as *const __m256i);
        let bias_lo = _mm256_permute2x128_si256(bias0, bias8, 0x20);
        let bias_hi = _mm256_permute2x128_si256(bias0, bias8, 0x31);

        let out_lo = _mm256_srai_epi32(_mm256_add_epi32(out_lo, bias_lo), QFIX as i32);
        let out_hi = _mm256_srai_epi32(_mm256_add_epi32(out_hi, bias_hi), QFIX as i32);

        let out_v = _mm256_min_epi16(_mm256_packs_epi32(out_lo, out_hi), max_coeff_2047);
        let out_v = _mm256_sign_epi16(out_v, in_v);

        _mm256_storeu_si256(in_ as *mut __m256i, _mm256_mullo_epi16(out_v, q_v));

        let swapped = _mm256_permute2x128_si256(out_v, out_v, 0x01);
        let k_same = _mm256_setr_epi8(
            0, 1, 2, 3, 8, 9, -1, -1, 10, 11, 4, 5, 6, 7, 12, 13, 2, 3, 8, 9, 10, 11, 4, 5, -1, -1,
            6, 7, 12, 13, 14, 15,
        );
        let k_cross = _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            -1, -1, 14, 15, -1, -1, -1, -1, -1, -1,
        );
        let out_z = _mm256_or_si256(
            _mm256_shuffle_epi8(out_v, k_same),
            _mm256_shuffle_epi8(swapped, k_cross),
        );
        _mm256_storeu_si256(out as *mut __m256i, out_z);

        (_mm256_testz_si256(out_v, out_v) == 0) as c_int
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
unsafe fn quantize_block_avx2(in_: *mut i16, out: *mut i16, mtx: *const VP8Matrix) -> c_int {
    unsafe { do_quantize_block_avx2(in_, out, (*mtx).sharpen.as_ptr(), mtx) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
unsafe fn quantize_2blocks_avx2(in_: *mut i16, out: *mut i16, mtx: *const VP8Matrix) -> c_int {
    unsafe {
        let sharpen = (*mtx).sharpen.as_ptr();
        let nz = do_quantize_block_avx2(in_.add(0), out.add(0), sharpen, mtx);
        nz | (do_quantize_block_avx2(in_.add(16), out.add(16), sharpen, mtx) << 1)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
unsafe fn itransform_avx2(ref_: *const u8, in_: *const i16, dst: *mut u8, do_two: c_int) {
    unsafe {
        if do_two != 0 {
            let k1 = _mm_set1_epi16(20091);
            let k2 = _mm_set1_epi16(-30068);
            let tmp0 = _mm_loadu_si128(in_.add(0) as *const __m128i);
            let tmp1 = _mm_loadu_si128(in_.add(8) as *const __m128i);
            let tmp2 = _mm_loadu_si128(in_.add(16) as *const __m128i);
            let tmp3 = _mm_loadu_si128(in_.add(24) as *const __m128i);
            let in0 = _mm_unpacklo_epi64(tmp0, tmp2);
            let in1 = _mm_unpackhi_epi64(tmp0, tmp2);
            let in2 = _mm_unpacklo_epi64(tmp1, tmp3);
            let in3 = _mm_unpackhi_epi64(tmp1, tmp3);

            let [t0, t1, t2, t3] = {
                let a = _mm_add_epi16(in0, in2);
                let b = _mm_sub_epi16(in0, in2);
                let c = _mm_add_epi16(
                    _mm_sub_epi16(in1, in3),
                    _mm_sub_epi16(_mm_mulhi_epi16(in1, k2), _mm_mulhi_epi16(in3, k1)),
                );
                let d = _mm_add_epi16(
                    _mm_add_epi16(in1, in3),
                    _mm_add_epi16(_mm_mulhi_epi16(in1, k1), _mm_mulhi_epi16(in3, k2)),
                );
                vp8_transpose_2_4x4_16b([
                    _mm_add_epi16(a, d),
                    _mm_add_epi16(b, c),
                    _mm_sub_epi16(b, c),
                    _mm_sub_epi16(a, d),
                ])
            };

            let [t0, t1, t2, t3] = {
                let dc = _mm_add_epi16(t0, _mm_set1_epi16(4));
                let a = _mm_add_epi16(dc, t2);
                let b = _mm_sub_epi16(dc, t2);
                let c = _mm_add_epi16(
                    _mm_sub_epi16(t1, t3),
                    _mm_sub_epi16(_mm_mulhi_epi16(t1, k2), _mm_mulhi_epi16(t3, k1)),
                );
                let d = _mm_add_epi16(
                    _mm_add_epi16(t1, t3),
                    _mm_add_epi16(_mm_mulhi_epi16(t1, k1), _mm_mulhi_epi16(t3, k2)),
                );
                vp8_transpose_2_4x4_16b([
                    _mm_srai_epi16(_mm_add_epi16(a, d), 3),
                    _mm_srai_epi16(_mm_add_epi16(b, c), 3),
                    _mm_srai_epi16(_mm_sub_epi16(b, c), 3),
                    _mm_srai_epi16(_mm_sub_epi16(a, d), 3),
                ])
            };

            let ref0 = _mm_add_epi16(
                _mm_cvtepu8_epi16(_mm_loadl_epi64(ref_.add(0 * BPS as usize) as *const __m128i)),
                t0,
            );
            let ref1 = _mm_add_epi16(
                _mm_cvtepu8_epi16(_mm_loadl_epi64(ref_.add(1 * BPS as usize) as *const __m128i)),
                t1,
            );
            let ref2 = _mm_add_epi16(
                _mm_cvtepu8_epi16(_mm_loadl_epi64(ref_.add(2 * BPS as usize) as *const __m128i)),
                t2,
            );
            let ref3 = _mm_add_epi16(
                _mm_cvtepu8_epi16(_mm_loadl_epi64(ref_.add(3 * BPS as usize) as *const __m128i)),
                t3,
            );
            _mm_storel_epi64(dst.add(0 * BPS as usize) as *mut __m128i, _mm_packus_epi16(ref0, ref0));
            _mm_storel_epi64(dst.add(1 * BPS as usize) as *mut __m128i, _mm_packus_epi16(ref1, ref1));
            _mm_storel_epi64(dst.add(2 * BPS as usize) as *mut __m128i, _mm_packus_epi16(ref2, ref2));
            _mm_storel_epi64(dst.add(3 * BPS as usize) as *mut __m128i, _mm_packus_epi16(ref3, ref3));
        } else {
            let in01 = _mm_loadu_si128(in_.add(0) as *const __m128i);
            let in23 = _mm_loadu_si128(in_.add(8) as *const __m128i);
            let ac = _mm_or_si128(_mm_srli_si128(in01, 2), in23);
            let (t01, t23) = if _mm_testz_si128(ac, ac) != 0 {
                let dc = _mm_set1_epi16((*in_).wrapping_add(4) >> 3);
                (dc, dc)
            } else {
                let k1k2 = _mm_set_epi16(-30068, -30068, -30068, -30068, 20091, 20091, 20091, 20091);
                let k2k1 = _mm_set_epi16(20091, 20091, 20091, 20091, -30068, -30068, -30068, -30068);
                let zero_four = _mm_set_epi16(0, 0, 0, 0, 4, 4, 4, 4);

                let (t01, t23) = {
                    let in1 = _mm_unpackhi_epi64(in01, in01);
                    let in3 = _mm_unpackhi_epi64(in23, in23);
                    let a_d3 = _mm_add_epi16(in01, in23);
                    let b_c3 = _mm_sub_epi16(in01, in23);
                    let c1d1 = _mm_mulhi_epi16(in1, k2k1);
                    let c2d2 = _mm_mulhi_epi16(in3, k1k2);
                    let c = _mm_add_epi16(_mm_unpackhi_epi64(b_c3, b_c3), _mm_sub_epi16(c1d1, c2d2));
                    let du = _mm_add_epi16(a_d3, _mm_add_epi16(c1d1, c2d2));
                    let d = _mm_unpackhi_epi64(du, du);
                    let comb_ab = _mm_unpacklo_epi64(a_d3, b_c3);
                    let comb_dc = _mm_unpacklo_epi64(d, c);
                    let tmp01 = _mm_add_epi16(comb_ab, comb_dc);
                    let tmp23 =
                        _mm_shuffle_epi32(_mm_sub_epi16(comb_ab, comb_dc), _MM_SHUFFLE(1, 0, 3, 2));
                    let tr0 = _mm_unpacklo_epi16(tmp01, tmp23);
                    let tr1 = _mm_unpackhi_epi16(tmp01, tmp23);
                    (_mm_unpacklo_epi16(tr0, tr1), _mm_unpackhi_epi16(tr0, tr1))
                };

                let t1 = _mm_unpackhi_epi64(t01, t01);
                let t3 = _mm_unpackhi_epi64(t23, t23);
                let dc = _mm_add_epi16(t01, zero_four);
                let a_d3 = _mm_add_epi16(dc, t23);
                let b_c3 = _mm_sub_epi16(dc, t23);
                let c1d1 = _mm_mulhi_epi16(t1, k2k1);
                let c2d2 = _mm_mulhi_epi16(t3, k1k2);
                let c = _mm_add_epi16(_mm_unpackhi_epi64(b_c3, b_c3), _mm_sub_epi16(c1d1, c2d2));
                let du = _mm_add_epi16(a_d3, _mm_add_epi16(c1d1, c2d2));
                let d = _mm_unpackhi_epi64(du, du);
                let comb_ab = _mm_unpacklo_epi64(a_d3, b_c3);
                let comb_dc = _mm_unpacklo_epi64(d, c);
                let shifted01 = _mm_srai_epi16(_mm_add_epi16(comb_ab, comb_dc), 3);
                let shifted23 = _mm_srai_epi16(
                    _mm_shuffle_epi32(_mm_sub_epi16(comb_ab, comb_dc), _MM_SHUFFLE(1, 0, 3, 2)),
                    3,
                );
                let tr0 = _mm_unpacklo_epi16(shifted01, shifted23);
                let tr1 = _mm_unpackhi_epi16(shifted01, shifted23);
                (_mm_unpacklo_epi16(tr0, tr1), _mm_unpackhi_epi16(tr0, tr1))
            };

            let ref0 = _mm_cvtsi32_si128(webp_mem_to_i32(ref_.add(0 * BPS as usize)));
            let ref1 = _mm_cvtsi32_si128(webp_mem_to_i32(ref_.add(1 * BPS as usize)));
            let ref2 = _mm_cvtsi32_si128(webp_mem_to_i32(ref_.add(2 * BPS as usize)));
            let ref3 = _mm_cvtsi32_si128(webp_mem_to_i32(ref_.add(3 * BPS as usize)));
            let ref01_16 = _mm_add_epi16(_mm_cvtepu8_epi16(_mm_unpacklo_epi32(ref0, ref1)), t01);
            let ref23_16 = _mm_add_epi16(_mm_cvtepu8_epi16(_mm_unpacklo_epi32(ref2, ref3)), t23);
            let ref0123 = _mm_packus_epi16(ref01_16, ref23_16);
            webp_int32_to_mem(dst.add(0 * BPS as usize), _mm_cvtsi128_si32(ref0123));
            webp_int32_to_mem(dst.add(1 * BPS as usize), _mm_extract_epi32(ref0123, 1));
            webp_int32_to_mem(dst.add(2 * BPS as usize), _mm_extract_epi32(ref0123, 2));
            webp_int32_to_mem(dst.add(3 * BPS as usize), _mm_extract_epi32(ref0123, 3));
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
unsafe fn sse4x4_avx2(a: *const u8, b: *const u8) -> c_int {
    unsafe {
        let a0 = _mm_loadl_epi64(a.add(0 * BPS as usize) as *const __m128i);
        let a1 = _mm_loadl_epi64(a.add(1 * BPS as usize) as *const __m128i);
        let a2 = _mm_loadl_epi64(a.add(2 * BPS as usize) as *const __m128i);
        let a3 = _mm_loadl_epi64(a.add(3 * BPS as usize) as *const __m128i);
        let b0 = _mm_loadl_epi64(b.add(0 * BPS as usize) as *const __m128i);
        let b1 = _mm_loadl_epi64(b.add(1 * BPS as usize) as *const __m128i);
        let b2 = _mm_loadl_epi64(b.add(2 * BPS as usize) as *const __m128i);
        let b3 = _mm_loadl_epi64(b.add(3 * BPS as usize) as *const __m128i);
        let a_u8 = _mm_unpacklo_epi64(_mm_unpacklo_epi32(a0, a1), _mm_unpacklo_epi32(a2, a3));
        let b_u8 = _mm_unpacklo_epi64(_mm_unpacklo_epi32(b0, b1), _mm_unpacklo_epi32(b2, b3));
        let d = _mm256_sub_epi16(_mm256_cvtepu8_epi16(a_u8), _mm256_cvtepu8_epi16(b_u8));
        let sq = _mm256_madd_epi16(d, d);
        let sum128 = _mm_add_epi32(_mm256_castsi256_si128(sq), _mm256_extracti128_si256(sq, 1));
        let sum64 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
        let sum32 = _mm_add_epi32(sum64, _mm_srli_si128(sum64, 4));
        _mm_cvtsi128_si32(sum32)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
unsafe fn disto4x4_avx2(in_a: *const u8, in_b: *const u8, w: *const u16) -> c_int {
    unsafe {
        let in_ab_0 = _mm_unpacklo_epi32(
            _mm_loadl_epi64(in_a.add(0 * BPS as usize) as *const __m128i),
            _mm_loadl_epi64(in_b.add(0 * BPS as usize) as *const __m128i),
        );
        let in_ab_1 = _mm_unpacklo_epi32(
            _mm_loadl_epi64(in_a.add(1 * BPS as usize) as *const __m128i),
            _mm_loadl_epi64(in_b.add(1 * BPS as usize) as *const __m128i),
        );
        let in_ab_2 = _mm_unpacklo_epi32(
            _mm_loadl_epi64(in_a.add(2 * BPS as usize) as *const __m128i),
            _mm_loadl_epi64(in_b.add(2 * BPS as usize) as *const __m128i),
        );
        let in_ab_3 = _mm_unpacklo_epi32(
            _mm_loadl_epi64(in_a.add(3 * BPS as usize) as *const __m128i),
            _mm_loadl_epi64(in_b.add(3 * BPS as usize) as *const __m128i),
        );
        let tmp_0 = _mm_cvtepu8_epi16(in_ab_0);
        let tmp_1 = _mm_cvtepu8_epi16(in_ab_1);
        let tmp_2 = _mm_cvtepu8_epi16(in_ab_2);
        let tmp_3 = _mm_cvtepu8_epi16(in_ab_3);

        let a0 = _mm_add_epi16(tmp_0, tmp_2);
        let a1 = _mm_add_epi16(tmp_1, tmp_3);
        let a2 = _mm_sub_epi16(tmp_1, tmp_3);
        let a3 = _mm_sub_epi16(tmp_0, tmp_2);
        let [tmp_0, tmp_1, tmp_2, tmp_3] = vp8_transpose_2_4x4_16b([
            _mm_add_epi16(a0, a1),
            _mm_add_epi16(a3, a2),
            _mm_sub_epi16(a3, a2),
            _mm_sub_epi16(a0, a1),
        ]);

        let a0 = _mm_add_epi16(tmp_0, tmp_2);
        let a1 = _mm_add_epi16(tmp_1, tmp_3);
        let a2 = _mm_sub_epi16(tmp_1, tmp_3);
        let a3 = _mm_sub_epi16(tmp_0, tmp_2);
        let b0 = _mm_add_epi16(a0, a1);
        let b1 = _mm_add_epi16(a3, a2);
        let b2 = _mm_sub_epi16(a3, a2);
        let b3 = _mm_sub_epi16(a0, a1);

        let a_all = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_unpacklo_epi64(b0, b1)),
            _mm_unpacklo_epi64(b2, b3),
            1,
        );
        let b_all = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_unpackhi_epi64(b0, b1)),
            _mm_unpackhi_epi64(b2, b3),
            1,
        );
        let w_all = _mm256_loadu_si256(w as *const __m256i);
        let diff = _mm256_sub_epi32(
            _mm256_madd_epi16(_mm256_abs_epi16(a_all), w_all),
            _mm256_madd_epi16(_mm256_abs_epi16(b_all), w_all),
        );
        let sum128 = _mm_add_epi32(_mm256_castsi256_si128(diff), _mm256_extracti128_si256(diff, 1));
        let sum64 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
        let sum32 = _mm_add_epi32(sum64, _mm_srli_si128(sum64, 4));
        _mm_cvtsi128_si32(sum32).abs() >> 5
    }
}

//------------------------------------------------------------------------------
// Entry point

#[cfg(target_feature = "sse2")]
pub unsafe fn VP8EncDspInitSSE2() {
    unsafe {
        VP8CollectHistogram = Some(collect_histogram_sse2);
        VP8EncPredLuma16 = Some(intra16_preds_sse2);
        VP8EncPredChroma8 = Some(intra_chroma_preds_sse2);
        VP8EncPredLuma4 = Some(intra4_preds_sse2);
        VP8EncQuantizeBlock = Some(quantize_block_sse2);
        VP8EncQuantize2Blocks = Some(quantize_2blocks_sse2);
        VP8EncQuantizeBlockWHT = Some(quantize_block_wht_sse2);
        VP8ITransform = Some(itransform_sse2);
        VP8FTransform = Some(ftransform_sse2);
        VP8FTransform2 = Some(ftransform2_sse2);
        VP8FTransformWHT = Some(ftransform_wht_sse2);
        VP8SSE16x16 = Some(sse16x16_sse2);
        VP8SSE16x8 = Some(sse16x8_sse2);
        VP8SSE8x8 = Some(sse8x8_sse2);
        VP8SSE4x4 = Some(sse4x4_sse2);
        VP8TDisto4x4 = Some(disto4x4_sse2);
        VP8TDisto16x16 = Some(disto16x16_sse2);
        VP8Mean16x4 = Some(mean16x4_sse2);
    }
}

#[cfg(not(target_feature = "sse2"))]
pub unsafe fn VP8EncDspInitSSE2() {}

#[cfg(target_arch = "x86_64")]
pub unsafe fn VP8EncDspInitAVX2() {
    unsafe {
        if std::arch::is_x86_feature_detected!("avx2") {
            if std::arch::is_x86_feature_detected!("popcnt")
                && std::arch::is_x86_feature_detected!("bmi1")
                && std::arch::is_x86_feature_detected!("bmi2")
                && std::arch::is_x86_feature_detected!("lzcnt")
            {
                VP8CollectHistogram = Some(collect_histogram_avx2_bmi2);
            } else {
                VP8CollectHistogram = Some(collect_histogram_avx2);
            }
            VP8EncQuantizeBlock = Some(quantize_block_avx2);
            VP8EncQuantize2Blocks = Some(quantize_2blocks_avx2);
            VP8ITransform = Some(itransform_avx2);
            VP8FTransform = Some(ftransform_avx2);
            VP8FTransform2 = Some(ftransform2_avx2);
            VP8SSE4x4 = Some(sse4x4_avx2);
            VP8TDisto4x4 = Some(disto4x4_avx2);
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn VP8EncDspInitAVX2() {}
