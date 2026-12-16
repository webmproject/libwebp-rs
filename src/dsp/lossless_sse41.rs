// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE41 variant of methods for lossless decoder

use crate::dsp::{
    vp8l_convert_bgra_to_bgr_rust, vp8l_convert_bgra_to_rgb_rust,
    vp8l_transform_color_inverse_rust, VP8LConvertBGRAToBGR, VP8LConvertBGRAToBGR_SSE,
    VP8LConvertBGRAToRGB, VP8LConvertBGRAToRGB_SSE, VP8LMultipliers, VP8LTransformColorInverse,
    VP8LTransformColorInverse_SSE,
};
use libc::c_int;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, _mm_add_epi8, _mm_blend_epi16, _mm_blendv_epi8, _mm_loadu_si128, _mm_mulhi_epi16,
    _mm_set1_epi32, _mm_setr_epi8, _mm_shuffle_epi32, _mm_shuffle_epi8, _mm_storeu_si128,
};

//------------------------------------------------------------------------------
// Color-space conversion functions

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn transform_color_inverse_sse41(
    m: *const VP8LMultipliers,
    src: *const u32,
    num_pixels: c_int,
    dst: *mut u32,
) {
    unsafe {
        /// sign-extended multiplying constants, pre-shifted by 5.
        /// sign-extend
        #[inline]
        fn cst(x: u8) -> i16 {
            ((x as i16) << 8) >> 5
        }
        let mults_rb = _mm_set1_epi32(
            ((cst((*m).green_to_red) as u32) << 16 | ((cst((*m).green_to_blue) as u32) & 0xffff))
                as c_int,
        );
        let mults_b2 = _mm_set1_epi32(cst((*m).red_to_blue) as c_int);
        let mask_ag = _mm_set1_epi32(0xff00ff00u32 as c_int);
        let perm1 = _mm_setr_epi8(-1, 1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13);
        let perm2 = _mm_setr_epi8(-1, 2, -1, -1, -1, 6, -1, -1, -1, 10, -1, -1, -1, 14, -1, -1);
        let mut i = 0;
        while i + 4 <= num_pixels {
            let a = _mm_loadu_si128(src.add(i as usize).cast());
            let b = _mm_shuffle_epi8(a, perm1); // argb -> g0g0
            let c = _mm_mulhi_epi16(b, mults_rb);
            let d = _mm_add_epi8(a, c);
            let e = _mm_shuffle_epi8(d, perm2);
            let f = _mm_mulhi_epi16(e, mults_b2);
            let g = _mm_add_epi8(d, f);
            let out = _mm_blendv_epi8(g, a, mask_ag);
            _mm_storeu_si128(dst.add(i as usize).cast(), out);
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

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn argb_to_rgb_sse41(
    src: &mut *const u32,
    dst: &mut *mut u8,
    num_pixels: &mut c_int,
    perm0: __m128i,
    perm1: __m128i,
    perm2: __m128i,
    perm3: __m128i,
) {
    unsafe {
        while *num_pixels >= 16 {
            let in0 = _mm_loadu_si128((*src).add(0) as *const __m128i);
            let in1 = _mm_loadu_si128((*src).add(4) as *const __m128i);
            let in2 = _mm_loadu_si128((*src).add(8) as *const __m128i);
            let in3 = _mm_loadu_si128((*src).add(12) as *const __m128i);
            let a0 = _mm_shuffle_epi8(in0, perm0);
            let a1 = _mm_shuffle_epi8(in1, perm1);
            let a2 = _mm_shuffle_epi8(in2, perm2);
            let a3 = _mm_shuffle_epi8(in3, perm3);
            let b0 = _mm_blend_epi16(a0, a1, 0xc0);
            let b1 = _mm_blend_epi16(a1, a2, 0xf0);
            let b2 = _mm_blend_epi16(a2, a3, 0xfc);
            _mm_storeu_si128((*dst).add(0) as *mut __m128i, b0);
            _mm_storeu_si128((*dst).add(16) as *mut __m128i, b1);
            _mm_storeu_si128((*dst).add(32) as *mut __m128i, b2);
            *src = (*src).add(16);
            *dst = (*dst).add(48);
            *num_pixels -= 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn convert_bgra_to_rgb_sse41(
    mut src: *const u32, // WEBP_RESTRICT
    mut num_pixels: c_int,
    mut dst: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        let perm0 = _mm_setr_epi8(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1);
        let perm1 = _mm_shuffle_epi32(perm0, 0x39);
        let perm2 = _mm_shuffle_epi32(perm0, 0x4e);
        let perm3 = _mm_shuffle_epi32(perm0, 0x93);

        argb_to_rgb_sse41(&mut src, &mut dst, &mut num_pixels, perm0, perm1, perm2, perm3);

        // left-overs
        if num_pixels > 0 {
            vp8l_convert_bgra_to_rgb_rust(src, num_pixels, dst);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn convert_bgra_to_bgr_sse41(
    mut src: *const u32, // WEBP_RESTRICT
    mut num_pixels: c_int,
    mut dst: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        let perm0 = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
        let perm1 = _mm_shuffle_epi32(perm0, 0x39);
        let perm2 = _mm_shuffle_epi32(perm0, 0x4e);
        let perm3 = _mm_shuffle_epi32(perm0, 0x93);

        argb_to_rgb_sse41(&mut src, &mut dst, &mut num_pixels, perm0, perm1, perm2, perm3);

        // left-overs
        if num_pixels > 0 {
            vp8l_convert_bgra_to_bgr_rust(src, num_pixels, dst);
        }
    }
}

//------------------------------------------------------------------------------
// Entry point

#[cfg(target_arch = "x86_64")]
pub unsafe fn VP8LDspInitSSE41() {
    unsafe {
        VP8LTransformColorInverse = Some(transform_color_inverse_sse41);
        VP8LConvertBGRAToRGB = Some(convert_bgra_to_rgb_sse41);
        VP8LConvertBGRAToBGR = Some(convert_bgra_to_bgr_sse41);

        // SSE exports for AVX and above.
        VP8LTransformColorInverse_SSE = Some(transform_color_inverse_sse41);
        VP8LConvertBGRAToRGB_SSE = Some(convert_bgra_to_rgb_sse41);
        VP8LConvertBGRAToBGR_SSE = Some(convert_bgra_to_bgr_sse41);
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn VP8LDspInitSSE41() {}

// This test module is added as a part of the Rust port.
#[cfg(test)]
#[cfg(target_arch = "x86_64")]
mod tests {
    use super::*;
    use googletest::prelude::*;

    fn generate_random_data(seed: u64, len: usize) -> Vec<u8> {
        let mut rng = seed;
        let mut data = Vec::with_capacity(len);
        for _ in 0..len {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            data.push((rng >> 33) as u8);
        }
        data
    }

    #[gtest]
    fn test_transform_color_inverse_sse41() -> Result<()> {
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return Ok(());
        }
        let width = 64;
        let num_pixels = width;
        let mut src_data = vec![0u32; num_pixels as usize];
        let random_bytes = generate_random_data(1, num_pixels as usize * 4);
        for i in 0..num_pixels as usize {
            src_data[i] = u32::from_le_bytes([
                random_bytes[4 * i],
                random_bytes[4 * i + 1],
                random_bytes[4 * i + 2],
                random_bytes[4 * i + 3],
            ]);
        }

        let m = VP8LMultipliers { green_to_red: 10, green_to_blue: 20, red_to_blue: 30 };

        let mut dst_c = vec![0u32; num_pixels as usize];
        let mut dst_sse41 = vec![0u32; num_pixels as usize];

        unsafe {
            vp8l_transform_color_inverse_rust(
                &m,
                src_data.as_ptr(),
                num_pixels,
                dst_c.as_mut_ptr(),
            );
            transform_color_inverse_sse41(
                &m,
                src_data.as_ptr(),
                num_pixels,
                dst_sse41.as_mut_ptr(),
            );
        }

        verify_eq!(dst_sse41, dst_c)?;
        Ok(())
    }

    #[gtest]
    fn test_convert_bgra_to_rgb_sse41() -> Result<()> {
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return Ok(());
        }
        let width = 64;
        let num_pixels = width;
        let mut src_data = vec![0u32; num_pixels as usize];
        let random_bytes = generate_random_data(2, num_pixels as usize * 4);
        for i in 0..num_pixels as usize {
            src_data[i] = u32::from_le_bytes([
                random_bytes[4 * i],
                random_bytes[4 * i + 1],
                random_bytes[4 * i + 2],
                random_bytes[4 * i + 3],
            ]);
        }

        let mut dst_c = vec![0u8; (num_pixels * 3) as usize];
        let mut dst_sse41 = vec![0u8; (num_pixels * 3) as usize];

        unsafe {
            vp8l_convert_bgra_to_rgb_rust(src_data.as_ptr(), num_pixels, dst_c.as_mut_ptr());
            convert_bgra_to_rgb_sse41(src_data.as_ptr(), num_pixels, dst_sse41.as_mut_ptr());
        }

        verify_eq!(dst_sse41, dst_c)?;
        Ok(())
    }

    #[gtest]
    fn test_convert_bgra_to_bgr_sse41() -> Result<()> {
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return Ok(());
        }
        let width = 64;
        let num_pixels = width;
        let mut src_data = vec![0u32; num_pixels as usize];
        let random_bytes = generate_random_data(3, num_pixels as usize * 4);
        for i in 0..num_pixels as usize {
            src_data[i] = u32::from_le_bytes([
                random_bytes[4 * i],
                random_bytes[4 * i + 1],
                random_bytes[4 * i + 2],
                random_bytes[4 * i + 3],
            ]);
        }

        let mut dst_c = vec![0u8; (num_pixels * 3) as usize];
        let mut dst_sse41 = vec![0u8; (num_pixels * 3) as usize];

        unsafe {
            vp8l_convert_bgra_to_bgr_rust(src_data.as_ptr(), num_pixels, dst_c.as_mut_ptr());
            convert_bgra_to_bgr_sse41(src_data.as_ptr(), num_pixels, dst_sse41.as_mut_ptr());
        }

        verify_eq!(dst_sse41, dst_c)?;
        Ok(())
    }

    #[gtest]
    fn test_vp8l_dsp_init_sse41() -> Result<()> {
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return Ok(());
        }
        unsafe {
            VP8LTransformColorInverse = None;
            VP8LConvertBGRAToRGB = None;
            VP8LConvertBGRAToBGR = None;

            VP8LDspInitSSE41();

            verify_that!(
                VP8LTransformColorInverse,
                eq(Some(transform_color_inverse_sse41 as unsafe fn(_, _, _, _)))
            )?;
            verify_that!(
                VP8LConvertBGRAToRGB,
                eq(Some(convert_bgra_to_rgb_sse41 as unsafe fn(_, _, _)))
            )?;
            verify_that!(
                VP8LConvertBGRAToBGR,
                eq(Some(convert_bgra_to_bgr_sse41 as unsafe fn(_, _, _)))
            )?;
        }
        Ok(())
    }
}
