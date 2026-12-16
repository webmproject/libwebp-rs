// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE4 version of some encoding functions.

#[cfg(target_arch = "x86_64")]
use crate::dsp::vp8_transpose_2_4x4_16b;
use crate::dsp::{
    vp8_set_histogram_data, VP8CollectHistogram, VP8DspScan, VP8EncQuantize2Blocks,
    VP8EncQuantizeBlock, VP8EncQuantizeBlockWHT, VP8FTransform, VP8Histogram, VP8TDisto16x16,
    VP8TDisto4x4, BPS, MAX_COEFF_THRESH,
};
use crate::enc::{VP8Matrix, MAX_LEVEL, QFIX};
use libc::c_int;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, _mm_abs_epi16, _mm_add_epi16, _mm_add_epi32, _mm_cmpeq_epi8, _mm_cvtepu8_epi16,
    _mm_loadl_epi64, _mm_loadu_si128, _mm_madd_epi16, _mm_min_epi16, _mm_movemask_epi8,
    _mm_mulhi_epu16, _mm_mullo_epi16, _mm_or_si128, _mm_packs_epi16, _mm_packs_epi32,
    _mm_set1_epi16, _mm_set_epi8, _mm_setzero_si128, _mm_shuffle_epi8, _mm_sign_epi16,
    _mm_srai_epi16, _mm_srai_epi32, _mm_storeu_si128, _mm_sub_epi16, _mm_sub_epi32,
    _mm_unpackhi_epi16, _mm_unpackhi_epi64, _mm_unpacklo_epi16, _mm_unpacklo_epi32,
    _mm_unpacklo_epi64,
};
use std::ptr;

//------------------------------------------------------------------------------
// Compute susceptibility based on DCT-coeff histograms.

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn collect_histogram_sse41(
    ref_: *const u8, // WEBP_RESTRICT
    pred: *const u8, // WEBP_RESTRICT
    start_block: c_int,
    end_block: c_int,
    histo: &mut VP8Histogram, // WEBP_RESTRICT
) {
    unsafe {
        let max_coeff_thresh = _mm_set1_epi16(MAX_COEFF_THRESH as i16);
        let mut distribution = [0; (MAX_COEFF_THRESH + 1) as usize];

        for j in start_block..end_block {
            let mut out = [0i16; 16];

            VP8FTransform.expect("VP8FTransform must be set")(
                ref_.add(VP8DspScan[j as usize] as usize),
                pred.add(VP8DspScan[j as usize] as usize),
                out.as_mut_ptr(),
            );

            // Convert coefficients to bin (within out[]).
            {
                // Load.
                let out0 = _mm_loadu_si128(out.as_ptr().add(0) as *const __m128i);
                let out1 = _mm_loadu_si128(out.as_ptr().add(8) as *const __m128i);
                // v = abs(out) >> 3
                let abs0 = _mm_abs_epi16(out0);
                let abs1 = _mm_abs_epi16(out1);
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
// Texture distortion
//
// We try to match the spectral content (weighted) between source and
// reconstructed samples.

/// Hadamard transform
/// Returns the weighted sum of the absolute value of transformed coefficients.
/// w[] contains a row-major 4 by 4 symmetric matrix.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn t_transform_sse41(in_a: *const u8, in_b: *const u8, w: *const u16) -> i32 {
    unsafe {
        let mut sum = [0i32; 4];

        // Load and combine inputs.
        let (tmp_0, tmp_1, tmp_2, tmp_3) = {
            let in_a_0 = _mm_loadu_si128(in_a.add(BPS as usize * 0) as *const __m128i);
            let in_a_1 = _mm_loadu_si128(in_a.add(BPS as usize * 1) as *const __m128i);
            let in_a_2 = _mm_loadu_si128(in_a.add(BPS as usize * 2) as *const __m128i);
            // In SSE4.1, with gcc 4.8 at least (maybe other versions),
            // _mm_loadu_si128 is faster than _mm_loadl_epi64. But for the last lump
            // of inA and inB, _mm_loadl_epi64 is still used not to have an out of
            // bound read.
            let in_a_3 = _mm_loadl_epi64(in_a.add(BPS as usize * 3) as *const __m128i);
            let in_b_0 = _mm_loadu_si128(in_b.add(BPS as usize * 0) as *const __m128i);
            let in_b_1 = _mm_loadu_si128(in_b.add(BPS as usize * 1) as *const __m128i);
            let in_b_2 = _mm_loadu_si128(in_b.add(BPS as usize * 2) as *const __m128i);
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
                _mm_cvtepu8_epi16(in_ab_0),
                _mm_cvtepu8_epi16(in_ab_1),
                _mm_cvtepu8_epi16(in_ab_2),
                _mm_cvtepu8_epi16(in_ab_3),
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

            a_b0 = _mm_abs_epi16(a_b0);
            a_b2 = _mm_abs_epi16(a_b2);
            b_b0 = _mm_abs_epi16(b_b0);
            b_b2 = _mm_abs_epi16(b_b2);

            // weighted sums
            a_b0 = _mm_madd_epi16(a_b0, w_0);
            a_b2 = _mm_madd_epi16(a_b2, w_8);
            b_b0 = _mm_madd_epi16(b_b0, w_0);
            b_b2 = _mm_madd_epi16(b_b2, w_8);
            a_b0 = _mm_add_epi32(a_b0, a_b2);
            b_b0 = _mm_add_epi32(b_b0, b_b2);

            // difference of weighted sums
            a_b2 = _mm_sub_epi32(a_b0, b_b0);
            _mm_storeu_si128(sum.as_mut_ptr() as *mut __m128i, a_b2);
        }
        sum[0] + sum[1] + sum[2] + sum[3]
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn disto4x4_sse41(
    a: *const u8,  // WEBP_RESTRICT
    b: *const u8,  // WEBP_RESTRICT
    w: *const u16, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let diff_sum = t_transform_sse41(a, b, w);
        (diff_sum.abs() >> 5) as c_int
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn disto16x16_sse41(
    a: *const u8,  // WEBP_RESTRICT
    b: *const u8,  // WEBP_RESTRICT
    w: *const u16, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let mut d = 0;
        for y in (0..16 * BPS).step_by(4 * BPS as usize) {
            for x in (0..16).step_by(4) {
                d += disto4x4_sse41(a.add(x + y as usize), b.add(x + y as usize), w);
            }
        }
        d
    }
}
//------------------------------------------------------------------------------
// Quantization
//

/// Generates a pshufb constant for shuffling 16b words.
#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn pshufb_cst(a: i8, b: i8, c: i8, d: i8, e: i8, f: i8, g: i8, h: i8) -> __m128i {
    unsafe {
        _mm_set_epi8(
            2 * h + 1,
            2 * h + 0,
            2 * g + 1,
            2 * g + 0,
            2 * f + 1,
            2 * f + 0,
            2 * e + 1,
            2 * e + 0,
            2 * d + 1,
            2 * d + 0,
            2 * c + 1,
            2 * c + 0,
            2 * b + 1,
            2 * b + 0,
            2 * a + 1,
            2 * a + 0,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn do_quantize_block_sse41(
    in_: *mut i16, // int16_t in[16]
    out: *mut i16, // int16_t out[16]
    sharpen: *const u16,
    mtx: *const VP8Matrix,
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

        // coeff = abs(in)
        let mut coeff0 = _mm_abs_epi16(in0);
        let mut coeff8 = _mm_abs_epi16(in8);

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

        // put sign back
        let out0 = _mm_sign_epi16(out0, in0);
        let out8 = _mm_sign_epi16(out8, in8);

        // in = out * Q
        in0 = _mm_mullo_epi16(out0, q0);
        in8 = _mm_mullo_epi16(out8, q8);

        _mm_storeu_si128(in_.add(0) as *mut __m128i, in0);
        _mm_storeu_si128(in_.add(8) as *mut __m128i, in8);

        // zigzag the output before storing it. The re-ordering is:
        //    0 1 2 3 4 5 6 7 | 8  9 10 11 12 13 14 15
        // -> 0 1 4[8]5 2 3 6 | 9 12 13 10 [7]11 14 15
        // There's only two misplaced entries ([8] and [7]) that are crossing the
        // reg's boundaries.
        // We use pshufb instead of pshuflo/pshufhi.
        let packed_out = {
            let k_cst_lo = pshufb_cst(0, 1, 4, -1, 5, 2, 3, 6);
            let k_cst_7 = pshufb_cst(-1, -1, -1, -1, 7, -1, -1, -1);
            let tmp_lo = _mm_shuffle_epi8(out0, k_cst_lo);
            let tmp_7 = _mm_shuffle_epi8(out0, k_cst_7); // extract #7
            let k_cst_hi = pshufb_cst(1, 4, 5, 2, -1, 3, 6, 7);
            let k_cst_8 = pshufb_cst(-1, -1, -1, 0, -1, -1, -1, -1);
            let tmp_hi = _mm_shuffle_epi8(out8, k_cst_hi);
            let tmp_8 = _mm_shuffle_epi8(out8, k_cst_8); // extract #8
            let out_z0 = _mm_or_si128(tmp_lo, tmp_8);
            let out_z8 = _mm_or_si128(tmp_hi, tmp_7);
            _mm_storeu_si128(out.add(0) as *mut __m128i, out_z0);
            _mm_storeu_si128(out.add(8) as *mut __m128i, out_z8);
            _mm_packs_epi16(out_z0, out_z8)
        };

        // detect if all 'out' values are zeroes or not
        (_mm_movemask_epi8(_mm_cmpeq_epi8(packed_out, zero)) != 0xffff) as c_int
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn quantize_block_sse41(
    in_: *mut i16,         // int16_t in[16]
    out: *mut i16,         // int16_t out[16]
    mtx: *const VP8Matrix, // WEBP_RESTRICT
) -> c_int {
    unsafe { do_quantize_block_sse41(in_, out, (*mtx).sharpen.as_ptr(), mtx) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn quantize_block_wht_sse41(
    in_: *mut i16,         // int16_t in[16]
    out: *mut i16,         // int16_t out[16]
    mtx: *const VP8Matrix, // WEBP_RESTRICT
) -> c_int {
    unsafe { do_quantize_block_sse41(in_, out, ptr::null(), mtx) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn quantize_2_blocks_sse41(
    in_: *mut i16,         // int16_t in[32]
    out: *mut i16,         // int16_t out[32]
    mtx: *const VP8Matrix, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let sharpen = (*mtx).sharpen.as_ptr();
        let mut nz = do_quantize_block_sse41(in_.add(0 * 16), out.add(0 * 16), sharpen, mtx) << 0;
        nz |= do_quantize_block_sse41(in_.add(1 * 16), out.add(1 * 16), sharpen, mtx) << 1;
        nz
    }
}

//------------------------------------------------------------------------------
// Entry point

pub unsafe fn VP8EncDspInitSSE41() {
    unsafe {
        #[cfg(target_arch = "x86_64")]
        {
            VP8CollectHistogram = Some(collect_histogram_sse41);
            VP8EncQuantizeBlock = Some(quantize_block_sse41);
            VP8EncQuantize2Blocks = Some(quantize_2_blocks_sse41);
            VP8EncQuantizeBlockWHT = Some(quantize_block_wht_sse41);
            VP8TDisto4x4 = Some(disto4x4_sse41);
            VP8TDisto16x16 = Some(disto16x16_sse41);
        }
    }
}
