// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE4 code common to several files.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, _mm_or_si128, _mm_set_epi8, _mm_setzero_si128, _mm_shuffle_epi8, _mm_unpackhi_epi32,
    _mm_unpackhi_epi64, _mm_unpacklo_epi32, _mm_unpacklo_epi64,
};

//------------------------------------------------------------------------------

/// Channel mixing.
/// Shuffles the input buffer as A0 0 0 A1 0 0 A2 ...
#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn webp_sse41_shuff(
    out0: &mut __m128i,
    out1: &mut __m128i,
    out2: &mut __m128i,
    out3: &mut __m128i,
    out4: &mut __m128i,
    out5: &mut __m128i,
    in0: &__m128i,
    in1: &__m128i,
    shuff0: __m128i,
    shuff1: __m128i,
    shuff2: __m128i,
) {
    unsafe {
        *out0 = _mm_shuffle_epi8(*in0, shuff0);
        *out1 = _mm_shuffle_epi8(*in0, shuff1);
        *out2 = _mm_shuffle_epi8(*in0, shuff2);
        *out3 = _mm_shuffle_epi8(*in1, shuff0);
        *out4 = _mm_shuffle_epi8(*in1, shuff1);
        *out5 = _mm_shuffle_epi8(*in1, shuff2);
    }
}

/// Pack the planar buffers
/// rrrr... rrrr... gggg... gggg... bbbb... bbbb....
/// triplet by triplet in the output buffer rgb as rgbrgbrgbrgb ...
#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
pub unsafe fn vp8_planar_to24b_sse41(
    in0: &mut __m128i,
    in1: &mut __m128i,
    in2: &mut __m128i,
    in3: &mut __m128i,
    in4: &mut __m128i,
    in5: &mut __m128i,
) {
    unsafe {
        let mut r0 = _mm_setzero_si128();
        let mut r1 = _mm_setzero_si128();
        let mut r2 = _mm_setzero_si128();
        let mut r3 = _mm_setzero_si128();
        let mut r4 = _mm_setzero_si128();
        let mut r5 = _mm_setzero_si128();

        let mut g0 = _mm_setzero_si128();
        let mut g1 = _mm_setzero_si128();
        let mut g2 = _mm_setzero_si128();
        let mut g3 = _mm_setzero_si128();
        let mut g4 = _mm_setzero_si128();
        let mut g5 = _mm_setzero_si128();

        let mut b0 = _mm_setzero_si128();
        let mut b1 = _mm_setzero_si128();
        let mut b2 = _mm_setzero_si128();
        let mut b3 = _mm_setzero_si128();
        let mut b4 = _mm_setzero_si128();
        let mut b5 = _mm_setzero_si128();

        // Process R.
        {
            let shuff0 = _mm_set_epi8(5, -1, -1, 4, -1, -1, 3, -1, -1, 2, -1, -1, 1, -1, -1, 0);
            let shuff1 = _mm_set_epi8(-1, 10, -1, -1, 9, -1, -1, 8, -1, -1, 7, -1, -1, 6, -1, -1);
            let shuff2 =
                _mm_set_epi8(-1, -1, 15, -1, -1, 14, -1, -1, 13, -1, -1, 12, -1, -1, 11, -1);
            webp_sse41_shuff(
                &mut r0, &mut r1, &mut r2, &mut r3, &mut r4, &mut r5, in0, in1, shuff0, shuff1,
                shuff2,
            );
        }

        // Process G.
        {
            // Same as before, just shifted to the left by one and including the right
            // padding.
            let shuff0 = _mm_set_epi8(-1, -1, 4, -1, -1, 3, -1, -1, 2, -1, -1, 1, -1, -1, 0, -1);
            let shuff1 = _mm_set_epi8(10, -1, -1, 9, -1, -1, 8, -1, -1, 7, -1, -1, 6, -1, -1, 5);
            let shuff2 =
                _mm_set_epi8(-1, 15, -1, -1, 14, -1, -1, 13, -1, -1, 12, -1, -1, 11, -1, -1);
            webp_sse41_shuff(
                &mut g0, &mut g1, &mut g2, &mut g3, &mut g4, &mut g5, in2, in3, shuff0, shuff1,
                shuff2,
            );
        }

        // Process B.
        {
            let shuff0 = _mm_set_epi8(-1, 4, -1, -1, 3, -1, -1, 2, -1, -1, 1, -1, -1, 0, -1, -1);
            let shuff1 = _mm_set_epi8(-1, -1, 9, -1, -1, 8, -1, -1, 7, -1, -1, 6, -1, -1, 5, -1);
            let shuff2 =
                _mm_set_epi8(15, -1, -1, 14, -1, -1, 13, -1, -1, 12, -1, -1, 11, -1, -1, 10);
            webp_sse41_shuff(
                &mut b0, &mut b1, &mut b2, &mut b3, &mut b4, &mut b5, in4, in5, shuff0, shuff1,
                shuff2,
            );
        }

        // OR the different channels.
        {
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
    }
}

/// Convert four packed four-channel buffers like argbargbargbargb... into the
/// split channels aaaaa ... rrrr ... gggg .... bbbbb ......
#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
pub unsafe fn vp8l_32b_to_planar_sse41(
    in0: &mut __m128i,
    in1: &mut __m128i,
    in2: &mut __m128i,
    in3: &mut __m128i,
) {
    unsafe {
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
}

// This test module is added as a part of the Rust port.
#[cfg(test)]
#[cfg(target_arch = "x86_64")]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::arch::x86_64::__m128i;

    unsafe fn to_array(v: __m128i) -> [u8; 16] {
        unsafe { std::mem::transmute(v) }
    }

    unsafe fn from_array(arr: [u8; 16]) -> __m128i {
        unsafe { std::mem::transmute(arr) }
    }

    #[gtest]
    fn test_vp8_planar_to24b_sse41() -> Result<()> {
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return Ok(());
        }
        unsafe {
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

            let out0 = to_array(in0);
            let out1 = to_array(in1);
            let out2 = to_array(in2);
            let out3 = to_array(in3);
            let out4 = to_array(in4);
            let out5 = to_array(in5);

            let mut expected = [0u8; 96];
            for i in 0..32 {
                expected[i * 3 + 0] = i as u8; // R
                expected[i * 3 + 1] = (i + 32) as u8; // G
                expected[i * 3 + 2] = (i + 64) as u8; // B
            }

            let mut result = [0u8; 96];
            result[0..16].copy_from_slice(&out0);
            result[16..32].copy_from_slice(&out1);
            result[32..48].copy_from_slice(&out2);
            result[48..64].copy_from_slice(&out3);
            result[64..80].copy_from_slice(&out4);
            result[80..96].copy_from_slice(&out5);

            verify_eq!(result, expected)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8l_32b_to_planar_sse41() -> Result<()> {
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return Ok(());
        }
        unsafe {
            // Let's create input where each byte is unique.
            let mut data = [0u8; 64];
            for i in 0..64 {
                data[i] = i as u8;
            }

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

            let mut expected_in3 = [0u8; 16];
            let mut expected_in2 = [0u8; 16];
            let mut expected_in1 = [0u8; 16];
            let mut expected_in0 = [0u8; 16];

            for i in 0..16 {
                expected_in3[i] = data[i * 4 + 0];
                expected_in2[i] = data[i * 4 + 1];
                expected_in1[i] = data[i * 4 + 2];
                expected_in0[i] = data[i * 4 + 3];
            }

            verify_eq!(out_in3, expected_in3)?;
            verify_eq!(out_in2, expected_in2)?;
            verify_eq!(out_in1, expected_in1)?;
            verify_eq!(out_in0, expected_in0)?;
        }

        Ok(())
    }
}
