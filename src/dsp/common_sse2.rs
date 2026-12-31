// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE2 code common to several files.

#![deny(unsafe_code)]

#[cfg(target_feature = "sse2")]
use std::arch::x86_64::{
    __m128i, _mm_add_epi32, _mm_and_si128, _mm_cvtsi128_si32, _mm_packus_epi16, _mm_sad_epu8,
    _mm_set1_epi16, _mm_setzero_si128, _mm_shuffle_epi32, _mm_srli_epi16, _mm_unpackhi_epi16,
    _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpackhi_epi8, _mm_unpacklo_epi16,
    _mm_unpacklo_epi32, _mm_unpacklo_epi64, _mm_unpacklo_epi8,
};

//------------------------------------------------------------------------------
// Math functions.

/// Packs four 2-bit shuffle indices into an `i32` immediate for SSE2 intrinsics.
// Defined locally because `core::arch::x86::_MM_SHUFFLE` and
// `core::arch::x86_64::_MM_SHUFFLE` are unstable and require
// `#![feature(stdarch_x86_mm_shuffle)]`.
#[must_use]
#[allow(non_snake_case)]
pub const fn _MM_SHUFFLE(z: u32, y: u32, x: u32, w: u32) -> i32 {
    ((z << 6) | (y << 4) | (x << 2) | w) as i32
}

/// Return the sum of all the 8b in the register.
#[must_use]
#[inline]
#[cfg(target_feature = "sse2")]
#[target_feature(enable = "sse2")]
pub fn vp8_horizontal_add8b(a: __m128i) -> i32 {
    let zero = _mm_setzero_si128();
    let sad8x2 = _mm_sad_epu8(a, zero);
    // sum the two sads: sad8x2[0:1] + sad8x2[8:9]
    let sum = _mm_add_epi32(sad8x2, _mm_shuffle_epi32(sad8x2, 2));
    _mm_cvtsi128_si32(sum)
}

/// Transpose two 4x4 16b matrices horizontally stored in registers.
#[must_use]
#[inline]
#[cfg(target_feature = "sse2")]
#[target_feature(enable = "sse2")]
pub fn vp8_transpose_2_4x4_16b(in_: [__m128i; 4]) -> [__m128i; 4] {
    let [in0, in1, in2, in3] = in_;
    // Transpose the two 4x4.
    // a00 a01 a02 a03   b00 b01 b02 b03
    // a10 a11 a12 a13   b10 b11 b12 b13
    // a20 a21 a22 a23   b20 b21 b22 b23
    // a30 a31 a32 a33   b30 b31 b32 b33
    let transpose0_0 = _mm_unpacklo_epi16(in0, in1);
    let transpose0_1 = _mm_unpacklo_epi16(in2, in3);
    let transpose0_2 = _mm_unpackhi_epi16(in0, in1);
    let transpose0_3 = _mm_unpackhi_epi16(in2, in3);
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
    [
        _mm_unpacklo_epi64(transpose1_0, transpose1_1),
        _mm_unpackhi_epi64(transpose1_0, transpose1_1),
        _mm_unpacklo_epi64(transpose1_2, transpose1_3),
        _mm_unpackhi_epi64(transpose1_2, transpose1_3),
    ]
    // a00 a10 a20 a30   b00 b10 b20 b30
    // a01 a11 a21 a31   b01 b11 b21 b31
    // a02 a12 a22 a32   b02 b12 b22 b32
    // a03 a13 a23 a33   b03 b13 b23 b33
}

//------------------------------------------------------------------------------
// Channel mixing.

/// Function used several times in VP8PlanarTo24b.
/// It samples the in buffer as follows: one every two unsigned char is stored
/// at the beginning of the buffer, while the other half is stored at the end.
#[must_use]
#[inline]
#[cfg(target_feature = "sse2")]
#[target_feature(enable = "sse2")]
fn vp8_planar_to_24b_helper(in_: [__m128i; 6]) -> [__m128i; 6] {
    let v_mask = _mm_set1_epi16(0x00ff);
    // Take one every two upper 8b values.
    // Take one every two lower 8b values.
    [
        _mm_packus_epi16(_mm_and_si128(in_[0], v_mask), _mm_and_si128(in_[1], v_mask)),
        _mm_packus_epi16(_mm_and_si128(in_[2], v_mask), _mm_and_si128(in_[3], v_mask)),
        _mm_packus_epi16(_mm_and_si128(in_[4], v_mask), _mm_and_si128(in_[5], v_mask)),
        _mm_packus_epi16(_mm_srli_epi16(in_[0], 8), _mm_srli_epi16(in_[1], 8)),
        _mm_packus_epi16(_mm_srli_epi16(in_[2], 8), _mm_srli_epi16(in_[3], 8)),
        _mm_packus_epi16(_mm_srli_epi16(in_[4], 8), _mm_srli_epi16(in_[5], 8)),
    ]
}

/// Pack the planar buffers
/// rrrr... rrrr... gggg... gggg... bbbb... bbbb....
/// triplet by triplet in the output buffer rgb as rgbrgbrgbrgb ...
#[must_use]
#[inline]
#[cfg(target_feature = "sse2")]
#[target_feature(enable = "sse2")]
pub fn vp8_planar_to24b_sse2(in_: [__m128i; 6]) -> [__m128i; 6] {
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
    // We need to do it five times as we have sixteen bytes.
    let tmp = vp8_planar_to_24b_helper(in_);
    let tmp = vp8_planar_to_24b_helper(tmp);
    let tmp = vp8_planar_to_24b_helper(tmp);
    let tmp = vp8_planar_to_24b_helper(tmp);
    vp8_planar_to_24b_helper(tmp)
}

/// Convert four packed four-channel buffers like argbargbargbargb... into the
/// split channels aaaaa ... rrrr ... gggg .... bbbbb ......
#[must_use]
#[inline]
#[cfg(target_feature = "sse2")]
#[target_feature(enable = "sse2")]
pub fn vp8l_32b_to_planar_sse2(in_: [__m128i; 4]) -> [__m128i; 4] {
    let [in0, in1, in2, in3] = in_;
    // Column-wise transpose.
    let a0 = _mm_unpacklo_epi8(in0, in1);
    let a1 = _mm_unpackhi_epi8(in0, in1);
    let a2 = _mm_unpacklo_epi8(in2, in3);
    let a3 = _mm_unpackhi_epi8(in2, in3);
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
    [
        _mm_unpackhi_epi64(c1, c3),
        _mm_unpacklo_epi64(c1, c3),
        _mm_unpackhi_epi64(c0, c2),
        _mm_unpacklo_epi64(c0, c2),
    ]
}

#[cfg(test)]
#[cfg(target_feature = "sse2")]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::arch::x86_64::{__m128i, _mm_set_epi16, _mm_set_epi32};

    #[target_feature(enable = "sse2")]
    fn m128i_from_u8(bytes: [u8; 16]) -> __m128i {
        _mm_set_epi32(
            i32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
            i32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        )
    }

    #[target_feature(enable = "sse2")]
    fn m128i_to_u8(v: __m128i) -> [u8; 16] {
        let w0 = _mm_cvtsi128_si32(v).to_le_bytes();
        let w1 = _mm_cvtsi128_si32(_mm_shuffle_epi32(v, 1)).to_le_bytes();
        let w2 = _mm_cvtsi128_si32(_mm_shuffle_epi32(v, 2)).to_le_bytes();
        let w3 = _mm_cvtsi128_si32(_mm_shuffle_epi32(v, 3)).to_le_bytes();
        [
            w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3], w2[0], w2[1], w2[2], w2[3],
            w3[0], w3[1], w3[2], w3[3],
        ]
    }

    #[target_feature(enable = "sse2")]
    fn m128i_from_i16(vals: [i16; 8]) -> __m128i {
        _mm_set_epi16(vals[7], vals[6], vals[5], vals[4], vals[3], vals[2], vals[1], vals[0])
    }

    #[target_feature(enable = "sse2")]
    fn m128i_to_i16(v: __m128i) -> [i16; 8] {
        let bytes = m128i_to_u8(v);
        std::array::from_fn(|i| i16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
    }

    #[gtest]
    #[allow(unsafe_code)]
    fn test_vp8_horizontal_add8b() {
        #[target_feature(enable = "sse2")]
        fn run() {
            expect_eq!(vp8_horizontal_add8b(m128i_from_u8([0; 16])), 0);
            expect_eq!(vp8_horizontal_add8b(m128i_from_u8([255; 16])), 16 * 255);
            expect_eq!(vp8_horizontal_add8b(m128i_from_u8(std::array::from_fn(|i| i as u8))), 120);
            let split = std::array::from_fn(|i| if i < 8 { 100 } else { 200 });
            expect_eq!(vp8_horizontal_add8b(m128i_from_u8(split)), 2400);
        }
        // SAFETY: `mod tests` is gated by `#[cfg(target_feature = "sse2")]`, so SSE2
        // instructions are enabled on the target CPU.
        unsafe { run() }
    }

    #[gtest]
    #[allow(unsafe_code)]
    fn test_vp8_transpose_2_4x4_16b() -> Result<()> {
        #[target_feature(enable = "sse2")]
        fn run() -> Result<()> {
            let a = [[1, 2, 3, 4], [5, 6, 7, 8], [-1, -2, -3, -4], [100, -200, 300, -400]];
            let b = [[10, 20, 30, 40], [-10, -20, -30, -40], [11, 22, 33, 44], [55, 66, 77, 88]];
            let rows = std::array::from_fn(|r| {
                m128i_from_i16([
                    a[r][0], a[r][1], a[r][2], a[r][3], b[r][0], b[r][1], b[r][2], b[r][3],
                ])
            });
            let transposed = vp8_transpose_2_4x4_16b(rows);
            for (c, reg) in transposed.into_iter().enumerate() {
                let expected =
                    [a[0][c], a[1][c], a[2][c], a[3][c], b[0][c], b[1][c], b[2][c], b[3][c]];
                verify_eq!(m128i_to_i16(reg), expected)?;
            }
            Ok(())
        }
        // SAFETY: `mod tests` is gated by `#[cfg(target_feature = "sse2")]`, so SSE2
        // instructions are enabled on the target CPU.
        unsafe { run() }
    }

    #[gtest]
    #[allow(unsafe_code)]
    fn test_vp8_planar_to24b_sse2() -> Result<()> {
        #[target_feature(enable = "sse2")]
        fn run() -> Result<()> {
            const OFFSET: usize = 80;
            let input = [
                m128i_from_u8(std::array::from_fn(|i| (i + OFFSET) as u8)),
                m128i_from_u8(std::array::from_fn(|i| (i + OFFSET + 16) as u8)),
                m128i_from_u8(std::array::from_fn(|i| (i + OFFSET + 32) as u8)),
                m128i_from_u8(std::array::from_fn(|i| (i + OFFSET + 48) as u8)),
                m128i_from_u8(std::array::from_fn(|i| (i + OFFSET + 64) as u8)),
                m128i_from_u8(std::array::from_fn(|i| (i + OFFSET + 80) as u8)),
            ];
            let out = vp8_planar_to24b_sse2(input);
            let mut actual = [0u8; 96];
            for (reg, chunk) in out.into_iter().zip(actual.chunks_exact_mut(16)) {
                chunk.copy_from_slice(&m128i_to_u8(reg));
            }
            let mut expected = [0u8; 96];
            for (i, rgb) in expected.chunks_exact_mut(3).enumerate() {
                rgb[0] = (i + OFFSET) as u8;
                rgb[1] = (i + OFFSET + 32) as u8;
                rgb[2] = (i + OFFSET + 64) as u8;
            }
            verify_eq!(actual, expected)
        }
        // SAFETY: `mod tests` is gated by `#[cfg(target_feature = "sse2")]`, so SSE2
        // instructions are enabled on the target CPU.
        unsafe { run() }
    }

    #[gtest]
    #[allow(unsafe_code)]
    fn test_vp8l_32b_to_planar_sse2() -> Result<()> {
        #[target_feature(enable = "sse2")]
        fn run() -> Result<()> {
            let data: [u8; 64] = std::array::from_fn(|i| i as u8);
            let input = [
                m128i_from_u8(std::array::from_fn(|i| data[i])),
                m128i_from_u8(std::array::from_fn(|i| data[i + 16])),
                m128i_from_u8(std::array::from_fn(|i| data[i + 32])),
                m128i_from_u8(std::array::from_fn(|i| data[i + 48])),
            ];
            let [out0, out1, out2, out3] = vp8l_32b_to_planar_sse2(input);
            let expected_0: [u8; 16] = std::array::from_fn(|i| data[i * 4 + 3]);
            let expected_1: [u8; 16] = std::array::from_fn(|i| data[i * 4 + 2]);
            let expected_2: [u8; 16] = std::array::from_fn(|i| data[i * 4 + 1]);
            let expected_3: [u8; 16] = std::array::from_fn(|i| data[i * 4]);
            verify_eq!(m128i_to_u8(out0), expected_0)?;
            verify_eq!(m128i_to_u8(out1), expected_1)?;
            verify_eq!(m128i_to_u8(out2), expected_2)?;
            verify_eq!(m128i_to_u8(out3), expected_3)
        }
        // SAFETY: `mod tests` is gated by `#[cfg(target_feature = "sse2")]`, so SSE2
        // instructions are enabled on the target CPU.
        unsafe { run() }
    }
}
