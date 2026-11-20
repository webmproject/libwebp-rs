// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE2 code common to several files.

use libc::{c_char, c_int};
#[cfg(target_feature = "sse2")]
use std::arch::x86_64::{
    __m128i, _mm_add_epi32, _mm_and_si128, _mm_cvtsi128_si32, _mm_packus_epi16, _mm_sad_epu8,
    _mm_set1_epi16, _mm_setzero_si128, _mm_shuffle_epi32, _mm_srli_epi16, _mm_unpackhi_epi16,
    _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpackhi_epi8, _mm_unpacklo_epi16,
    _mm_unpacklo_epi32, _mm_unpacklo_epi64, _mm_unpacklo_epi8,
};

//------------------------------------------------------------------------------
// Quite useful macro for debugging. Left here for convenience.

#[allow(dead_code)]
#[inline(always)]
#[cfg(target_feature = "sse2")]
pub fn print_reg(r: __m128i, name: *const c_char, size: c_int) {
    #[repr(C)]
    union Tmp {
        r: __m128i,
        u8: [u8; 16],
        u16: [u16; 8],
        u32: [u32; 4],
        u64: [u64; 2],
    }
    let tmp = Tmp { r };
    eprint!("{:?}\t: ", name);
    match size {
        8 => {
            for n in 0..16 {
                eprint!("{:02x} ", unsafe { tmp.u8[n] });
            }
        }
        16 => {
            for n in 0..8 {
                eprint!("{:04x} ", unsafe { tmp.u16[n] });
            }
        }
        32 => {
            for n in 0..4 {
                eprint!("{:08x} ", unsafe { tmp.u32[n] });
            }
        }
        _ => {
            for n in 0..2 {
                eprint!("{:016x} ", unsafe { tmp.u64[n] });
            }
        }
    }
    eprintln!();
}

//------------------------------------------------------------------------------
// Math functions.

/// Return the sum of all the 8b in the register.
#[inline(always)]
#[cfg(target_feature = "sse2")]
pub unsafe fn vp8_horizontal_add8b(a: *const __m128i) -> c_int {
    unsafe {
        let zero = _mm_setzero_si128();
        let sad8x2 = _mm_sad_epu8(*a, zero);
        // sum the two sads: sad8x2[0:1] + sad8x2[8:9]
        let sum = _mm_add_epi32(sad8x2, _mm_shuffle_epi32(sad8x2, 2));
        _mm_cvtsi128_si32(sum)
    }
}

/// Transpose two 4x4 16b matrices horizontally stored in registers.
#[inline(always)]
#[cfg(target_feature = "sse2")]
pub unsafe fn vp8_transpose_2_4x4_16b(
    in0: *const __m128i,
    in1: *const __m128i,
    in2: *const __m128i,
    in3: *const __m128i,
    out0: *mut __m128i,
    out1: *mut __m128i,
    out2: *mut __m128i,
    out3: *mut __m128i,
) {
    unsafe {
        // Transpose the two 4x4.
        // a00 a01 a02 a03   b00 b01 b02 b03
        // a10 a11 a12 a13   b10 b11 b12 b13
        // a20 a21 a22 a23   b20 b21 b22 b23
        // a30 a31 a32 a33   b30 b31 b32 b33
        let transpose0_0 = _mm_unpacklo_epi16(*in0, *in1);
        let transpose0_1 = _mm_unpacklo_epi16(*in2, *in3);
        let transpose0_2 = _mm_unpackhi_epi16(*in0, *in1);
        let transpose0_3 = _mm_unpackhi_epi16(*in2, *in3);
        // a00 a10 a01 a11   a02 a12 a03 a13
        // a20 a30 a21 a31   a22 a32 a23 a33
        // b00 b10 b01 b11   b02 b12 b03 b13
        // b20 b30 b21 b31   b22 b32 b23 b33
        let transpose1_0 = _mm_unpacklo_epi32(transpose0_0, transpose0_1);
        let transpose1_1 = _mm_unpacklo_epi32(transpose0_2, transpose0_3);
        let transpose1_2 = _mm_unpackhi_epi32(transpose0_0, transpose0_1);
        let transpose1_3 = _mm_unpackhi_epi32(transpose0_2, transpose0_3);
        // a00 a10 a20 a30 a01 a11 a21 a31
        // b00 b10 b20 b30 b01 b11 b21 b31
        // a02 a12 a22 a32 a03 a13 a23 a33
        // b02 b12 a22 b32 b03 b13 b23 b33
        *out0 = _mm_unpacklo_epi64(transpose1_0, transpose1_1);
        *out1 = _mm_unpackhi_epi64(transpose1_0, transpose1_1);
        *out2 = _mm_unpacklo_epi64(transpose1_2, transpose1_3);
        *out3 = _mm_unpackhi_epi64(transpose1_2, transpose1_3);
        // a00 a10 a20 a30   b00 b10 b20 b30
        // a01 a11 a21 a31   b01 b11 b21 b31
        // a02 a12 a22 a32   b02 b12 b22 b32
        // a03 a13 a23 a33   b03 b13 b23 b33
    }
}

//------------------------------------------------------------------------------
// Channel mixing.

/// Function used several times in VP8PlanarTo24b.
/// It samples the in buffer as follows: one every two unsigned char is stored
/// at the beginning of the buffer, while the other half is stored at the end.
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn vp8_planar_to_24b_helper(in_: &[__m128i; 6], out: &mut [__m128i; 6]) {
    unsafe {
        let v_mask = _mm_set1_epi16(0x00ff);
        /* Take one every two upper 8b values. */
        out[0] = _mm_packus_epi16(_mm_and_si128(in_[0], v_mask), _mm_and_si128(in_[1], v_mask));
        out[1] = _mm_packus_epi16(_mm_and_si128(in_[2], v_mask), _mm_and_si128(in_[3], v_mask));
        out[2] = _mm_packus_epi16(_mm_and_si128(in_[4], v_mask), _mm_and_si128(in_[5], v_mask));
        /* Take one every two lower 8b values. */
        out[3] = _mm_packus_epi16(_mm_srli_epi16(in_[0], 8), _mm_srli_epi16(in_[1], 8));
        out[4] = _mm_packus_epi16(_mm_srli_epi16(in_[2], 8), _mm_srli_epi16(in_[3], 8));
        out[5] = _mm_packus_epi16(_mm_srli_epi16(in_[4], 8), _mm_srli_epi16(in_[5], 8));
    }
}

/// Pack the planar buffers
/// rrrr... rrrr... gggg... gggg... bbbb... bbbb....
/// triplet by triplet in the output buffer rgb as rgbrgbrgbrgb ...
#[inline(always)]
#[cfg(target_feature = "sse2")]
pub unsafe fn vp8_planar_to24b_sse2(
    in0: *mut __m128i,
    in1: *mut __m128i,
    in2: *mut __m128i,
    in3: *mut __m128i,
    in4: *mut __m128i,
    in5: *mut __m128i,
) {
    unsafe {
        // The input is 6 registers of sixteen 8b but for the sake of explanation,
        // let's take 6 registers of four 8b values.
        // To pack, we will keep taking one every two 8b integer and move it
        // around as follows:
        // Input:
        //   r0r1r2r3 | r4r5r6r7 | g0g1g2g3 | g4g5g6g7 | b0b1b2b3 | b4b5b6b7
        // Split the 6 registers in two sets of 3 registers: the first set as the even
        // 8b bytes, the second the odd ones:
        //   r0r2r4r6 | g0g2g4g6 | b0b2b4b6 | r1r3r5r7 | g1g3g5g7 | b1b3b5b7
        // Repeat the same permutations twice more:
        //   r0r4g0g4 | b0b4r1r5 | g1g5b1b5 | r2r6g2g6 | b2b6r3r7 | g3g7b3b7
        //   r0g0b0r1 | g1b1r2g2 | b2r3g3b3 | r4g4b4r5 | g5b5r6g6 | b6r7g7b7
        let mut in_ = [*in0, *in1, *in2, *in3, *in4, *in5];
        let mut tmp: [__m128i; 6] = [_mm_setzero_si128(); 6];
        vp8_planar_to_24b_helper(&in_, &mut tmp);
        vp8_planar_to_24b_helper(&tmp, &mut in_);
        vp8_planar_to_24b_helper(&in_, &mut tmp);
        // We need to do it two more times than the example as we have sixteen bytes.
        {
            let mut out: [__m128i; 6] = [_mm_setzero_si128(); 6];
            vp8_planar_to_24b_helper(&tmp, &mut out);
            vp8_planar_to_24b_helper(&out, &mut in_);
        }

        *in0 = in_[0];
        *in1 = in_[1];
        *in2 = in_[2];
        *in3 = in_[3];
        *in4 = in_[4];
        *in5 = in_[5];
    }
}

/// Convert four packed four-channel buffers like argbargbargbargb... into the
/// split channels aaaaa ... rrrr ... gggg .... bbbbb ......
#[inline(always)]
#[cfg(target_feature = "sse2")]
pub unsafe fn vp8l_32b_to_planar_sse2(
    in0: *mut __m128i,
    in1: *mut __m128i,
    in2: *mut __m128i,
    in3: *mut __m128i,
) {
    unsafe {
        // Column-wise transpose.
        let a0 = _mm_unpacklo_epi8(*in0, *in1);
        let a1 = _mm_unpackhi_epi8(*in0, *in1);
        let a2 = _mm_unpacklo_epi8(*in2, *in3);
        let a3 = _mm_unpackhi_epi8(*in2, *in3);
        let b0 = _mm_unpacklo_epi8(a0, a1);
        let b1 = _mm_unpackhi_epi8(a0, a1);
        let b2 = _mm_unpacklo_epi8(a2, a3);
        let b3 = _mm_unpackhi_epi8(a2, a3);
        // C0 = g7 g6 ... g1 g0 | b7 b6 ... b1 b0
        // C1 = a7 a6 ... a1 a0 | r7 r6 ... r1 r0
        let c0 = _mm_unpacklo_epi8(b0, b1);
        let c1 = _mm_unpackhi_epi8(b0, b1);
        let c2 = _mm_unpacklo_epi8(b2, b3);
        let c3 = _mm_unpackhi_epi8(b2, b3);
        // Gather the channels.
        *in0 = _mm_unpackhi_epi64(c1, c3);
        *in1 = _mm_unpacklo_epi64(c1, c3);
        *in2 = _mm_unpackhi_epi64(c0, c2);
        *in3 = _mm_unpacklo_epi64(c0, c2);
    }
}
