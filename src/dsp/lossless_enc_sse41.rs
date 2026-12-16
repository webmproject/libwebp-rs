// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE4.1 variant of methods for lossless encoder

use crate::dsp::{
    VP8LCollectColorBlueTransforms, VP8LCollectColorBlueTransforms_C,
    VP8LCollectColorBlueTransforms_SSE, VP8LCollectColorRedTransforms,
    VP8LCollectColorRedTransforms_C, VP8LCollectColorRedTransforms_SSE, VP8LExtraCost,
    VP8LSubtractGreenFromBlueAndRed, VP8LSubtractGreenFromBlueAndRed_C,
    VP8LSubtractGreenFromBlueAndRed_SSE,
};
use libc::c_int;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_add_epi32, _mm_and_si128, _mm_blendv_epi8, _mm_cvtsi128_si32,
    _mm_extract_epi8, _mm_hadd_epi32, _mm_loadu_si128, _mm_madd_epi16, _mm_mulhi_epi16,
    _mm_mullo_epi32, _mm_set1_epi32, _mm_set_epi32, _mm_set_epi8, _mm_setr_epi8, _mm_shuffle_epi8,
    _mm_srai_epi32, _mm_srli_epi32, _mm_srli_si128, _mm_storeu_si128, _mm_sub_epi16, _mm_sub_epi8,
};

//------------------------------------------------------------------------------
// Cost operations.

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn horizontal_sum_sse41(mut cost: __m128i) -> u32 {
    // SAFETY: Compiled only under `#[cfg(target_arch = "x86_64")]`, which implies SSE2 support.
    let hi = unsafe { _mm_srli_si128(cost, 8) };
    // SAFETY: Compiled only under `#[cfg(target_arch = "x86_64")]`, which implies SSE2 support.
    cost = unsafe { _mm_add_epi32(cost, hi) };
    // SAFETY: Compiled only under `#[cfg(target_arch = "x86_64")]`, which implies SSE2 support.
    let hi4 = unsafe { _mm_srli_si128(cost, 4) };
    // SAFETY: Compiled only under `#[cfg(target_arch = "x86_64")]`, which implies SSE2 support.
    cost = unsafe { _mm_add_epi32(cost, hi4) };
    // SAFETY: Compiled only under `#[cfg(target_arch = "x86_64")]`, which implies SSE2 support.
    unsafe { _mm_cvtsi128_si32(cost) as u32 }
}

#[cfg(target_arch = "x86_64")]
fn extra_cost_sse41(a: &[u32]) -> u32 {
    // SAFETY: Installed only by VP8LEncDspInitSSE41 after runtime CPUFeature::Sse4_1 check.
    unsafe { extra_cost_sse41_impl(a) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn extra_cost_sse41_impl(a: &[u32]) -> u32 {
    debug_assert!(a.len().is_multiple_of(8));
    let Some(&[a4, a5, a6, a7]) = a.get(4..8) else {
        return 0;
    };
    // SAFETY: Compiled only under `#[cfg(target_arch = "x86_64")]`, which implies SSE2 support.
    let mut cost = unsafe {
        _mm_set_epi32(a7.wrapping_mul(2) as i32, a6.wrapping_mul(2) as i32, a5 as i32, a4 as i32)
    };

    for (idx, chunk) in a[8..].chunks_exact(8).enumerate() {
        let j = (idx as c_int) * 4 + 3;
        // SAFETY: `chunks_exact(8)` yields 8 `u32` elements (32 valid, readable bytes), so reading
        // 16 bytes from the start of `chunk` is within bounds for `_mm_loadu_si128`.
        let a0 = unsafe { _mm_loadu_si128(chunk.as_ptr().cast::<__m128i>()) };
        // SAFETY: `chunk` has 8 `u32` elements, so `chunk[4..]` has 4 `u32` elements (16 valid,
        // readable bytes) within the same slice allocation for `_mm_loadu_si128`.
        let a1 = unsafe { _mm_loadu_si128(chunk[4..].as_ptr().cast::<__m128i>()) };
        // SAFETY: Compiled only under `#[cfg(target_arch = "x86_64")]`, which implies SSE2 support.
        let w = unsafe { _mm_set_epi32(j + 3, j + 2, j + 1, j) };
        // SAFETY: Compiled only under `#[cfg(target_arch = "x86_64")]`, which implies SSSE3 support.
        let a2 = unsafe { _mm_hadd_epi32(a0, a1) };
        // SAFETY: Compiled only under `#[cfg(target_arch = "x86_64")]`, which enables SSE4.1.
        let mul = unsafe { _mm_mullo_epi32(a2, w) };
        // SAFETY: Compiled only under `#[cfg(target_arch = "x86_64")]`, which implies SSE2 support.
        cost = unsafe { _mm_add_epi32(mul, cost) };
    }
    unsafe { horizontal_sum_sse41(cost) }
}

//------------------------------------------------------------------------------
// Subtract-Green Transform

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn subtract_green_from_blue_and_red_sse41(argb_data: *mut u32, num_pixels: c_int) {
    unsafe {
        let mut i = 0;
        let cst_shuffle = _mm_set_epi8(-1, 13, -1, 13, -1, 9, -1, 9, -1, 5, -1, 5, -1, 1, -1, 1);
        while i + 4 <= num_pixels {
            let in_ = _mm_loadu_si128(argb_data.add(i as usize) as *const __m128i);
            let in_0g0g = _mm_shuffle_epi8(in_, cst_shuffle);
            let out = _mm_sub_epi8(in_, in_0g0g);
            _mm_storeu_si128(argb_data.add(i as usize) as *mut __m128i, out);
            i += 4;
        }
        // fallthrough and finish off with plain-C
        if i != num_pixels {
            VP8LSubtractGreenFromBlueAndRed_C(argb_data.add(i as usize), num_pixels - i);
        }
    }
}

//------------------------------------------------------------------------------
// Color Transform

/// For sign-extended multiplying constants, pre-shifted by 5:
#[inline]
#[cfg(target_arch = "x86_64")]
fn cst_5b(x: u8) -> i16 {
    (((x as u16) << 8) as i16) >> 5
}

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn mk_cst_16(hi: i16, lo: i16) -> __m128i {
    unsafe { _mm_set1_epi32((((hi as u32) << 16) | ((lo as u32) & 0xffff)) as i32) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn collect_color_blue_transforms_sse41(
    argb: *const u32, // WEBP_RESTRICT
    stride: c_int,
    tile_width: c_int,
    tile_height: c_int,
    green_to_blue: c_int,
    red_to_blue: c_int,
    histo: *mut u32,
) {
    unsafe {
        let mult =
            mk_cst_16((cst_5b(red_to_blue as u8) as i32 + 256) as i16, cst_5b(green_to_blue as u8));
        let perm = _mm_setr_epi8(-1, 1, -1, 2, -1, 5, -1, 6, -1, 9, -1, 10, -1, 13, -1, 14);
        if tile_width >= 4 {
            for y in 0..tile_height {
                let src = argb.offset(y as isize * stride as isize);
                let a1 = _mm_loadu_si128(src as *const __m128i);
                let b1 = _mm_shuffle_epi8(a1, perm);
                let c1 = _mm_mulhi_epi16(b1, mult);
                let d1 = _mm_sub_epi16(a1, c1);
                let mut e = _mm_add_epi16(_mm_srli_epi32(d1, 16), d1);
                for x in (4..=(tile_width - 4)).step_by(4) {
                    let a2 = _mm_loadu_si128(src.add(x as usize) as *const __m128i);
                    *histo.add(_mm_extract_epi8(e, 0) as usize) += 1;
                    let b2 = _mm_shuffle_epi8(a2, perm);
                    *histo.add(_mm_extract_epi8(e, 4) as usize) += 1;
                    let c2 = _mm_mulhi_epi16(b2, mult);
                    *histo.add(_mm_extract_epi8(e, 8) as usize) += 1;
                    let d2 = _mm_sub_epi16(a2, c2);
                    *histo.add(_mm_extract_epi8(e, 12) as usize) += 1;
                    e = _mm_add_epi16(_mm_srli_epi32(d2, 16), d2);
                }
                *histo.add(_mm_extract_epi8(e, 0) as usize) += 1;
                *histo.add(_mm_extract_epi8(e, 4) as usize) += 1;
                *histo.add(_mm_extract_epi8(e, 8) as usize) += 1;
                *histo.add(_mm_extract_epi8(e, 12) as usize) += 1;
            }
        }
        {
            let left_over = tile_width & 3;
            if left_over > 0 {
                VP8LCollectColorBlueTransforms_C(
                    argb.add((tile_width - left_over) as usize),
                    stride,
                    left_over,
                    tile_height,
                    green_to_blue,
                    red_to_blue,
                    histo,
                );
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn collect_color_red_transforms_sse41(
    argb: *const u32, // WEBP_RESTRICT
    stride: c_int,
    tile_width: c_int,
    tile_height: c_int,
    green_to_red: c_int,
    histo: *mut u32,
) {
    unsafe {
        let mult = mk_cst_16(0, cst_5b(green_to_red as u8));
        let mask_g = _mm_set1_epi32(0x0000ff00);
        if tile_width >= 4 {
            for y in 0..tile_height {
                let src = argb.offset(y as isize * stride as isize);
                let a1 = _mm_loadu_si128(src as *const __m128i);
                let b1 = _mm_and_si128(a1, mask_g);
                let c1 = _mm_madd_epi16(b1, mult);
                let mut d = _mm_sub_epi16(a1, c1);
                for x in (4..=(tile_width - 4)).step_by(4) {
                    let a2 = _mm_loadu_si128(src.add(x as usize) as *const __m128i);
                    *histo.add(_mm_extract_epi8(d, 2) as usize) += 1;
                    let b2 = _mm_and_si128(a2, mask_g);
                    *histo.add(_mm_extract_epi8(d, 6) as usize) += 1;
                    let c2 = _mm_madd_epi16(b2, mult);
                    *histo.add(_mm_extract_epi8(d, 10) as usize) += 1;
                    *histo.add(_mm_extract_epi8(d, 14) as usize) += 1;
                    d = _mm_sub_epi16(a2, c2);
                }
                *histo.add(_mm_extract_epi8(d, 2) as usize) += 1;
                *histo.add(_mm_extract_epi8(d, 6) as usize) += 1;
                *histo.add(_mm_extract_epi8(d, 10) as usize) += 1;
                *histo.add(_mm_extract_epi8(d, 14) as usize) += 1;
            }
        }
        {
            let left_over = tile_width & 3;
            if left_over > 0 {
                VP8LCollectColorRedTransforms_C(
                    argb.add((tile_width - left_over) as usize),
                    stride,
                    left_over,
                    tile_height,
                    green_to_red,
                    histo,
                );
            }
        }
    }
}

//------------------------------------------------------------------------------
// Entry point

#[cfg(target_arch = "x86_64")]
pub unsafe fn VP8LEncDspInitSSE41() {
    unsafe {
        VP8LExtraCost = Some(extra_cost_sse41);

        // SSE exports for AVX and above.
        VP8LSubtractGreenFromBlueAndRed_SSE = Some(subtract_green_from_blue_and_red_sse41);
        VP8LCollectColorBlueTransforms_SSE = Some(collect_color_blue_transforms_sse41);
        VP8LCollectColorRedTransforms_SSE = Some(collect_color_red_transforms_sse41);

        VP8LSubtractGreenFromBlueAndRed = VP8LSubtractGreenFromBlueAndRed_SSE;
        VP8LCollectColorBlueTransforms = VP8LCollectColorBlueTransforms_SSE;
        VP8LCollectColorRedTransforms = VP8LCollectColorRedTransforms_SSE;
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn VP8LEncDspInitSSE41() {}

#[cfg(test)]
#[cfg(target_arch = "x86_64")]
mod tests {
    use super::*;
    use crate::dsp::extra_cost_rust;
    use googletest::prelude::*;

    #[gtest]
    fn test_extra_cost_sse41_matches_rust() -> Result<()> {
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return Ok(());
        }
        verify_eq!(extra_cost_sse41(&[]), 0)?;
        let pop24: Vec<u32> = (1..=24).collect();
        verify_eq!(extra_cost_sse41(&pop24), extra_cost_rust(&pop24))?;
        let pop40: Vec<u32> = (10..50).collect();
        verify_eq!(extra_cost_sse41(&pop40), extra_cost_rust(&pop40))?;
        Ok(())
    }
}
