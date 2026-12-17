// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE4 code common to several files.

#![deny(unsafe_code)]

#[cfg(target_feature = "sse4.1")]
use std::arch::x86_64::{
    __m128i, _mm_or_si128, _mm_set_epi8, _mm_shuffle_epi8, _mm_unpackhi_epi32, _mm_unpackhi_epi64,
    _mm_unpacklo_epi32, _mm_unpacklo_epi64,
};

//------------------------------------------------------------------------------

/// Channel mixing.
/// Shuffles the input buffer as A0 0 0 A1 0 0 A2 ...
#[must_use]
#[inline]
#[cfg(target_feature = "sse4.1")]
#[target_feature(enable = "sse4.1")]
fn webp_sse41_shuff(
    in0: __m128i,
    in1: __m128i,
    shuff0: __m128i,
    shuff1: __m128i,
    shuff2: __m128i,
) -> [__m128i; 6] {
    [
        _mm_shuffle_epi8(in0, shuff0),
        _mm_shuffle_epi8(in0, shuff1),
        _mm_shuffle_epi8(in0, shuff2),
        _mm_shuffle_epi8(in1, shuff0),
        _mm_shuffle_epi8(in1, shuff1),
        _mm_shuffle_epi8(in1, shuff2),
    ]
}

/// Pack the planar buffers
/// rrrr... rrrr... gggg... gggg... bbbb... bbbb....
/// triplet by triplet in the output buffer rgb as rgbrgbrgbrgb ...
#[inline]
#[cfg(target_feature = "sse4.1")]
#[target_feature(enable = "sse4.1")]
pub fn vp8_planar_to24b_sse41(
    in0: &mut __m128i,
    in1: &mut __m128i,
    in2: &mut __m128i,
    in3: &mut __m128i,
    in4: &mut __m128i,
    in5: &mut __m128i,
) {
    // Process R.
    let [r0, r1, r2, r3, r4, r5] = {
        let shuff0 = _mm_set_epi8(5, -1, -1, 4, -1, -1, 3, -1, -1, 2, -1, -1, 1, -1, -1, 0);
        let shuff1 = _mm_set_epi8(-1, 10, -1, -1, 9, -1, -1, 8, -1, -1, 7, -1, -1, 6, -1, -1);
        let shuff2 = _mm_set_epi8(-1, -1, 15, -1, -1, 14, -1, -1, 13, -1, -1, 12, -1, -1, 11, -1);
        webp_sse41_shuff(*in0, *in1, shuff0, shuff1, shuff2)
    };

    // Process G.
    let [g0, g1, g2, g3, g4, g5] = {
        // Same as before, just shifted to the left by one and including the right
        // padding.
        let shuff0 = _mm_set_epi8(-1, -1, 4, -1, -1, 3, -1, -1, 2, -1, -1, 1, -1, -1, 0, -1);
        let shuff1 = _mm_set_epi8(10, -1, -1, 9, -1, -1, 8, -1, -1, 7, -1, -1, 6, -1, -1, 5);
        let shuff2 = _mm_set_epi8(-1, 15, -1, -1, 14, -1, -1, 13, -1, -1, 12, -1, -1, 11, -1, -1);
        webp_sse41_shuff(*in2, *in3, shuff0, shuff1, shuff2)
    };

    // Process B.
    let [b0, b1, b2, b3, b4, b5] = {
        let shuff0 = _mm_set_epi8(-1, 4, -1, -1, 3, -1, -1, 2, -1, -1, 1, -1, -1, 0, -1, -1);
        let shuff1 = _mm_set_epi8(-1, -1, 9, -1, -1, 8, -1, -1, 7, -1, -1, 6, -1, -1, 5, -1);
        let shuff2 = _mm_set_epi8(15, -1, -1, 14, -1, -1, 13, -1, -1, 12, -1, -1, 11, -1, -1, 10);
        webp_sse41_shuff(*in4, *in5, shuff0, shuff1, shuff2)
    };

    // OR the different channels.
    let rg0 = _mm_or_si128(r0, g0);
    let rg1 = _mm_or_si128(r1, g1);
    let rg2 = _mm_or_si128(r2, g2);
    let rg3 = _mm_or_si128(r3, g3);
    let rg4 = _mm_or_si128(r4, g4);
    let rg5 = _mm_or_si128(r5, g5);
    *in0 = _mm_or_si128(rg0, b0);
    *in1 = _mm_or_si128(rg1, b1);
    *in2 = _mm_or_si128(rg2, b2);
    *in3 = _mm_or_si128(rg3, b3);
    *in4 = _mm_or_si128(rg4, b4);
    *in5 = _mm_or_si128(rg5, b5);
}

/// Convert four packed four-channel buffers like argbargbargbargb... into the
/// split channels aaaaa ... rrrr ... gggg .... bbbbb ......
#[inline]
#[cfg(target_feature = "sse4.1")]
#[target_feature(enable = "sse4.1")]
pub fn vp8l_32b_to_planar_sse41(
    in0: &mut __m128i,
    in1: &mut __m128i,
    in2: &mut __m128i,
    in3: &mut __m128i,
) {
    // aaaarrrrggggbbbb
    let shuff0 = _mm_set_epi8(15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0);
    let a0 = _mm_shuffle_epi8(*in0, shuff0);
    let a1 = _mm_shuffle_epi8(*in1, shuff0);
    let a2 = _mm_shuffle_epi8(*in2, shuff0);
    let a3 = _mm_shuffle_epi8(*in3, shuff0);
    // A0A1R0R1
    // G0G1B0B1
    // A2A3R2R3
    // G0G1B0B1
    let b0 = _mm_unpacklo_epi32(a0, a1);
    let b1 = _mm_unpackhi_epi32(a0, a1);
    let b2 = _mm_unpacklo_epi32(a2, a3);
    let b3 = _mm_unpackhi_epi32(a2, a3);
    *in3 = _mm_unpacklo_epi64(b0, b2);
    *in2 = _mm_unpackhi_epi64(b0, b2);
    *in1 = _mm_unpacklo_epi64(b1, b3);
    *in0 = _mm_unpackhi_epi64(b1, b3);
}

// This test module is added as a part of the Rust port.
#[cfg(test)]
#[cfg(target_feature = "sse4.1")]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::arch::x86_64::{__m128i, _mm_extract_epi32, _mm_set_epi32};

    #[target_feature(enable = "sse4.1")]
    fn to_array(v: __m128i) -> [u8; 16] {
        let w0 = _mm_extract_epi32::<0>(v).to_le_bytes();
        let w1 = _mm_extract_epi32::<1>(v).to_le_bytes();
        let w2 = _mm_extract_epi32::<2>(v).to_le_bytes();
        let w3 = _mm_extract_epi32::<3>(v).to_le_bytes();
        [
            w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3], w2[0], w2[1], w2[2], w2[3],
            w3[0], w3[1], w3[2], w3[3],
        ]
    }

    #[target_feature(enable = "sse4.1")]
    fn from_array(arr: [u8; 16]) -> __m128i {
        _mm_set_epi32(
            i32::from_le_bytes([arr[12], arr[13], arr[14], arr[15]]),
            i32::from_le_bytes([arr[8], arr[9], arr[10], arr[11]]),
            i32::from_le_bytes([arr[4], arr[5], arr[6], arr[7]]),
            i32::from_le_bytes([arr[0], arr[1], arr[2], arr[3]]),
        )
    }

    #[gtest]
    #[allow(unsafe_code)]
    fn test_vp8_planar_to24b_sse41() -> Result<()> {
        #[target_feature(enable = "sse4.1")]
        fn run() -> Result<()> {
            // R: 0..31
            let r0_data: [u8; 16] = std::array::from_fn(|i| i as u8);
            let r1_data: [u8; 16] = std::array::from_fn(|i| (i + 16) as u8);

            // G: 32..63
            let g0_data: [u8; 16] = std::array::from_fn(|i| (i + 32) as u8);
            let g1_data: [u8; 16] = std::array::from_fn(|i| (i + 48) as u8);

            // B: 64..95
            let b0_data: [u8; 16] = std::array::from_fn(|i| (i + 64) as u8);
            let b1_data: [u8; 16] = std::array::from_fn(|i| (i + 80) as u8);

            let mut in0 = from_array(r0_data);
            let mut in1 = from_array(r1_data);
            let mut in2 = from_array(g0_data);
            let mut in3 = from_array(g1_data);
            let mut in4 = from_array(b0_data);
            let mut in5 = from_array(b1_data);

            vp8_planar_to24b_sse41(&mut in0, &mut in1, &mut in2, &mut in3, &mut in4, &mut in5);

            let mut expected = [0u8; 96];
            for (i, rgb) in expected.chunks_exact_mut(3).enumerate() {
                rgb[0] = i as u8; // R
                rgb[1] = (i + 32) as u8; // G
                rgb[2] = (i + 64) as u8; // B
            }

            let mut result = [0u8; 96];
            for (reg, chunk) in
                [in0, in1, in2, in3, in4, in5].into_iter().zip(result.chunks_exact_mut(16))
            {
                chunk.copy_from_slice(&to_array(reg));
            }

            verify_eq!(result, expected)
        }
        // SAFETY: `mod tests` is gated by `#[cfg(target_feature = "sse4.1")]`, so SSE4.1
        // instructions are enabled on the target CPU.
        unsafe { run() }
    }

    #[gtest]
    #[allow(unsafe_code)]
    fn test_vp8l_32b_to_planar_sse41() -> Result<()> {
        #[target_feature(enable = "sse4.1")]
        fn run() -> Result<()> {
            let data: [u8; 64] = std::array::from_fn(|i| i as u8);

            let mut in0 = from_array(std::array::from_fn(|i| data[i]));
            let mut in1 = from_array(std::array::from_fn(|i| data[i + 16]));
            let mut in2 = from_array(std::array::from_fn(|i| data[i + 32]));
            let mut in3 = from_array(std::array::from_fn(|i| data[i + 48]));

            vp8l_32b_to_planar_sse41(&mut in0, &mut in1, &mut in2, &mut in3);

            let out_in3 = to_array(in3);
            let out_in2 = to_array(in2);
            let out_in1 = to_array(in1);
            let out_in0 = to_array(in0);

            // Based on analysis:
            // in3 gets bytes at offset 0 (0, 4, 8...)
            // in2 gets bytes at offset 1 (1, 5, 9...)
            // in1 gets bytes at offset 2 (2, 6, 10...)
            // in0 gets bytes at offset 3 (3, 7, 11...)
            let expected_in3: [u8; 16] = std::array::from_fn(|i| data[i * 4]);
            let expected_in2: [u8; 16] = std::array::from_fn(|i| data[i * 4 + 1]);
            let expected_in1: [u8; 16] = std::array::from_fn(|i| data[i * 4 + 2]);
            let expected_in0: [u8; 16] = std::array::from_fn(|i| data[i * 4 + 3]);

            verify_eq!(out_in3, expected_in3)?;
            verify_eq!(out_in2, expected_in2)?;
            verify_eq!(out_in1, expected_in1)?;
            verify_eq!(out_in0, expected_in0)
        }
        // SAFETY: `mod tests` is gated by `#[cfg(target_feature = "sse4.1")]`, so SSE4.1
        // instructions are enabled on the target CPU.
        unsafe { run() }
    }
}
