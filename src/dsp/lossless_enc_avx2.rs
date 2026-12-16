// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! AVX2 variant of methods for lossless encoder

#![allow(edition_2024_expr_fragment_specifier)]

#[cfg(target_arch = "x86_64")]
use crate::dsp::{
    kSLog2Table, VP8LBitEntropy, VP8LGetCombinedEntropyUnrefined, VP8LGetEntropyUnrefined,
    VP8LStreaks, LOG2_TABLE, LOG_2_PRECISION_BITS, LOG_2_RECIPROCAL_FIXED,
};
use crate::dsp::{
    vp8l_fast_s_log2, VP8LAddVector, VP8LAddVectorEq, VP8LBundleColorMap, VP8LBundleColorMap_SSE,
    VP8LCollectColorBlueTransforms, VP8LCollectColorBlueTransforms_SSE,
    VP8LCollectColorRedTransforms, VP8LCollectColorRedTransforms_SSE, VP8LCombinedShannonEntropy,
    VP8LMultipliers, VP8LPredictorsSub, VP8LPredictorsSub_SSE, VP8LProcessEncBlueAndRedFunc,
    VP8LSubtractGreenFromBlueAndRed, VP8LSubtractGreenFromBlueAndRed_SSE, VP8LTransformColor,
    VP8LTransformColor_SSE, VP8LVectorMismatch,
};
#[cfg(target_arch = "x86_64")]
use crate::enc::VP8L_NON_TRIVIAL_SYM;
use crate::utils::BitsCtz;
use crate::webp::format_constants::ARGB_BLACK;
use libc::c_int;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::ptr;

//------------------------------------------------------------------------------
// Subtract-Green Transform

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn subtract_green_from_blue_and_red_avx2(argb_data: *mut u32, num_pixels: c_int) {
    unsafe {
        let mut i = 0;
        let cst_shuffle = _mm256_set_epi8(
            -1, 29, -1, 29, -1, 25, -1, 25, -1, 21, -1, 21, -1, 17, -1, 17, -1, 13, -1, 13, -1, 9,
            -1, 9, -1, 5, -1, 5, -1, 1, -1, 1,
        );
        while i + 8 <= num_pixels {
            let in_ = _mm256_loadu_si256(argb_data.add(i as usize) as *const __m256i); // argb
            let in_0g0g = _mm256_shuffle_epi8(in_, cst_shuffle);
            let out = _mm256_sub_epi8(in_, in_0g0g);
            _mm256_storeu_si256(argb_data.add(i as usize) as *mut __m256i, out);
            i += 8;
        }
        // fallthrough and finish off with plain-SSE
        if i != num_pixels {
            VP8LSubtractGreenFromBlueAndRed_SSE
                .expect("VP8LSubtractGreenFromBlueAndRed_SSE must be set")(
                argb_data.add(i as usize),
                num_pixels - i,
            );
        }
    }
}

//------------------------------------------------------------------------------
// Color Transform

/// For sign-extended multiplying constants, pre-shifted by 5:
#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn cst_5b(x: u8) -> i16 {
    (((x as u16) << 8) as i16) >> 5
}

#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn mk_cst_16(hi: i16, lo: i16) -> __m256i {
    _mm256_set1_epi32((((hi as u32) << 16) | ((lo as u32) & 0xffff)) as i32)
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn transform_color_avx2(
    m: *const VP8LMultipliers, // WEBP_RESTRICT
    argb_data: *mut u32,
    num_pixels: c_int,
) {
    unsafe {
        let mults_rb = mk_cst_16(cst_5b((*m).green_to_red), cst_5b((*m).green_to_blue));
        let mults_b2 = mk_cst_16(cst_5b((*m).red_to_blue), 0);
        let mask_rb = _mm256_set1_epi32(0x00ff00ff); // red-blue masks
        let cst_shuffle = _mm256_set_epi8(
            29, -1, 29, -1, 25, -1, 25, -1, 21, -1, 21, -1, 17, -1, 17, -1, 13, -1, 13, -1, 9, -1,
            9, -1, 5, -1, 5, -1, 1, -1, 1, -1,
        );
        let mut i = 0;
        while i + 8 <= num_pixels {
            let in_ = _mm256_loadu_si256(argb_data.add(i as usize) as *const __m256i); // argb
            let a = _mm256_shuffle_epi8(in_, cst_shuffle); // g0g0
            let b = _mm256_mulhi_epi16(a, mults_rb); // x dr  x db1
            let c = _mm256_slli_epi16(in_, 8); // r 0   b   0
            let d = _mm256_mulhi_epi16(c, mults_b2); // x db2 0   0
            let e = _mm256_srli_epi32(d, 16); // 0 0   x db2
            let f = _mm256_add_epi8(e, b); // x dr  x  db
            let g = _mm256_and_si256(f, mask_rb); // 0 dr  0  db
            let out = _mm256_sub_epi8(in_, g);
            _mm256_storeu_si256(argb_data.add(i as usize) as *mut __m256i, out);
            i += 8;
        }
        // fallthrough and finish off with plain-Rust
        if i != num_pixels {
            VP8LTransformColor_SSE.expect("VP8LTransformColor_SSE must be set")(
                m,
                argb_data.add(i as usize),
                num_pixels - i,
            );
        }
    }
}

//------------------------------------------------------------------------------
const _SPAN: usize = 16;
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn merge_histo_256_avx2(dst: *mut u32, src: *const u32) {
    unsafe {
        let mut i = 0usize;
        while i < 256 {
            let a0 = _mm256_loadu_si256(dst.add(i) as *const __m256i);
            let b0 = _mm256_loadu_si256(src.add(i) as *const __m256i);
            let a1 = _mm256_loadu_si256(dst.add(i + 8) as *const __m256i);
            let b1 = _mm256_loadu_si256(src.add(i + 8) as *const __m256i);
            let a2 = _mm256_loadu_si256(dst.add(i + 16) as *const __m256i);
            let b2 = _mm256_loadu_si256(src.add(i + 16) as *const __m256i);
            let a3 = _mm256_loadu_si256(dst.add(i + 24) as *const __m256i);
            let b3 = _mm256_loadu_si256(src.add(i + 24) as *const __m256i);
            _mm256_storeu_si256(dst.add(i) as *mut __m256i, _mm256_add_epi32(a0, b0));
            _mm256_storeu_si256(dst.add(i + 8) as *mut __m256i, _mm256_add_epi32(a1, b1));
            _mm256_storeu_si256(dst.add(i + 16) as *mut __m256i, _mm256_add_epi32(a2, b2));
            _mm256_storeu_si256(dst.add(i + 24) as *mut __m256i, _mm256_add_epi32(a3, b3));
            i += 32;
        }
    }
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn collect_color_blue_transforms_avx2(
    argb: *const u32, // WEBP_RESTRICT
    stride: c_int,
    tile_width: c_int,
    tile_height: c_int,
    green_to_blue: c_int,
    red_to_blue: c_int,
    histo: *mut u32,
) {
    unsafe {
        let mult = mk_cst_16(cst_5b(red_to_blue as u8) as i16 + 256, cst_5b(green_to_blue as u8));
        let perm = _mm256_setr_epi8(
            -1, 1, -1, 2, -1, 5, -1, 6, -1, 9, -1, 10, -1, 13, -1, 14, -1, 17, -1, 18, -1, 21, -1,
            22, -1, 25, -1, 26, -1, 29, -1, 30,
        );
        #[cfg(target_arch = "x86_64")]
        if tile_width >= 8 {
            let pack_lo = _mm256_setr_epi8(
                0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4, 8, 12, -1, -1,
                -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            );
            let pack_hi = _mm256_setr_epi8(
                -1, -1, -1, -1, 0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4,
                8, 12, -1, -1, -1, -1, -1, -1, -1, -1,
            );
            let use_2bank = (tile_width as usize * tile_height as usize) >= 256;
            let mut h1 = [0u32; 256];
            let h1_ptr = if use_2bank { h1.as_mut_ptr() } else { histo };
            for y in 0..tile_height {
                let src = argb.offset(y as isize * stride as isize);
                let mut x = 0;
                while x + 16 <= tile_width {
                    let a0 = _mm256_loadu_si256(src.add(x as usize) as *const __m256i);
                    let a1 = _mm256_loadu_si256(src.add(x as usize + 8) as *const __m256i);
                    let b0 = _mm256_shuffle_epi8(a0, perm);
                    let b1 = _mm256_shuffle_epi8(a1, perm);
                    let c0 = _mm256_mulhi_epi16(b0, mult);
                    let c1 = _mm256_mulhi_epi16(b1, mult);
                    let d0 = _mm256_sub_epi16(a0, c0);
                    let d1 = _mm256_sub_epi16(a1, c1);
                    let e0 = _mm256_add_epi16(_mm256_srli_epi32(d0, 16), d0);
                    let e1 = _mm256_add_epi16(_mm256_srli_epi32(d1, 16), d1);
                    let p01 = _mm256_or_si256(
                        _mm256_shuffle_epi8(e0, pack_lo),
                        _mm256_shuffle_epi8(e1, pack_hi),
                    );
                    let w0 = _mm_cvtsi128_si64(_mm256_castsi256_si128(p01)) as u64;
                    let w1 = _mm_cvtsi128_si64(_mm256_extracti128_si256(p01, 1)) as u64;
                    *histo.add((w0 & 0xff) as usize) += 1;
                    *h1_ptr.add(((w0 >> 8) & 0xff) as usize) += 1;
                    *histo.add(((w0 >> 16) & 0xff) as usize) += 1;
                    *h1_ptr.add(((w0 >> 24) & 0xff) as usize) += 1;
                    *histo.add(((w0 >> 32) & 0xff) as usize) += 1;
                    *h1_ptr.add(((w0 >> 40) & 0xff) as usize) += 1;
                    *histo.add(((w0 >> 48) & 0xff) as usize) += 1;
                    *h1_ptr.add((w0 >> 56) as usize) += 1;
                    *histo.add((w1 & 0xff) as usize) += 1;
                    *h1_ptr.add(((w1 >> 8) & 0xff) as usize) += 1;
                    *histo.add(((w1 >> 16) & 0xff) as usize) += 1;
                    *h1_ptr.add(((w1 >> 24) & 0xff) as usize) += 1;
                    *histo.add(((w1 >> 32) & 0xff) as usize) += 1;
                    *h1_ptr.add(((w1 >> 40) & 0xff) as usize) += 1;
                    *histo.add(((w1 >> 48) & 0xff) as usize) += 1;
                    *h1_ptr.add((w1 >> 56) as usize) += 1;
                    x += 16;
                }
                if x + 8 <= tile_width {
                    let a0 = _mm256_loadu_si256(src.add(x as usize) as *const __m256i);
                    let b0 = _mm256_shuffle_epi8(a0, perm);
                    let c0 = _mm256_mulhi_epi16(b0, mult);
                    let d0 = _mm256_sub_epi16(a0, c0);
                    let e0 = _mm256_add_epi16(_mm256_srli_epi32(d0, 16), d0);
                    let p0 = _mm256_shuffle_epi8(e0, pack_lo);
                    let w0 = _mm_cvtsi128_si32(_mm256_castsi256_si128(p0)) as u32;
                    let w1 = _mm_cvtsi128_si32(_mm256_extracti128_si256(p0, 1)) as u32;
                    *histo.add((w0 & 0xff) as usize) += 1;
                    *h1_ptr.add(((w0 >> 8) & 0xff) as usize) += 1;
                    *histo.add(((w0 >> 16) & 0xff) as usize) += 1;
                    *h1_ptr.add((w0 >> 24) as usize) += 1;
                    *histo.add((w1 & 0xff) as usize) += 1;
                    *h1_ptr.add(((w1 >> 8) & 0xff) as usize) += 1;
                    *histo.add(((w1 >> 16) & 0xff) as usize) += 1;
                    *h1_ptr.add((w1 >> 24) as usize) += 1;
                }
            }
            if use_2bank {
                merge_histo_256_avx2(histo, h1.as_ptr());
            }
        }
        #[cfg(target_arch = "x86")]
        if tile_width >= 8 {
            for y in 0..tile_height {
                let mut values = [0u8; 32];
                let src = argb.offset(y as isize * stride as isize);
                let a1 = _mm256_loadu_si256(src as *const __m256i);
                let b1 = _mm256_shuffle_epi8(a1, perm);
                let c1 = _mm256_mulhi_epi16(b1, mult);
                let d1 = _mm256_sub_epi16(a1, c1);
                let mut e = _mm256_add_epi16(_mm256_srli_epi32(d1, 16), d1);
                let mut x = 8;
                while x + 8 <= tile_width {
                    let a2 = _mm256_loadu_si256(src.add(x as usize) as *const __m256i);
                    _mm256_storeu_si256(values.as_mut_ptr() as *mut __m256i, e);
                    for i in (0..32).step_by(4) {
                        *histo.add(values[i] as usize) += 1;
                    }
                    let b2 = _mm256_shuffle_epi8(a2, perm);
                    let c2 = _mm256_mulhi_epi16(b2, mult);
                    let d2 = _mm256_sub_epi16(a2, c2);
                    e = _mm256_add_epi16(_mm256_srli_epi32(d2, 16), d2);
                    x += 8;
                }
                _mm256_storeu_si256(values.as_mut_ptr() as *mut __m256i, e);
                for i in (0..32).step_by(4) {
                    *histo.add(values[i] as usize) += 1;
                }
            }
        }
        let left_over = tile_width & 7;
        if left_over > 0 {
            VP8LCollectColorBlueTransforms_SSE
                .expect("VP8LCollectColorBlueTransforms_SSE must be set")(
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

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn collect_color_red_transforms_avx2(
    argb: *const u32, // WEBP_RESTRICT
    stride: c_int,
    tile_width: c_int,
    tile_height: c_int,
    green_to_red: c_int,
    histo: *mut u32,
) {
    unsafe {
        let mult = mk_cst_16(0, cst_5b(green_to_red as u8));
        let mask_g = _mm256_set1_epi32(0x0000ff00);
        #[cfg(target_arch = "x86_64")]
        if tile_width >= 8 {
            let pack_lo = _mm256_setr_epi8(
                2, 6, 10, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 6, 10, 14, -1, -1,
                -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            );
            let pack_hi = _mm256_setr_epi8(
                -1, -1, -1, -1, 2, 6, 10, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 6,
                10, 14, -1, -1, -1, -1, -1, -1, -1, -1,
            );
            let use_2bank = (tile_width as usize * tile_height as usize) >= 256;
            let mut h1 = [0u32; 256];
            let h1_ptr = if use_2bank { h1.as_mut_ptr() } else { histo };
            for y in 0..tile_height {
                let src = argb.offset(y as isize * stride as isize);
                let mut x = 0;
                while x + 16 <= tile_width {
                    let a0 = _mm256_loadu_si256(src.add(x as usize) as *const __m256i);
                    let a1 = _mm256_loadu_si256(src.add(x as usize + 8) as *const __m256i);
                    let b0 = _mm256_and_si256(a0, mask_g);
                    let b1 = _mm256_and_si256(a1, mask_g);
                    let c0 = _mm256_madd_epi16(b0, mult);
                    let c1 = _mm256_madd_epi16(b1, mult);
                    let d0 = _mm256_sub_epi16(a0, c0);
                    let d1 = _mm256_sub_epi16(a1, c1);
                    let p01 = _mm256_or_si256(
                        _mm256_shuffle_epi8(d0, pack_lo),
                        _mm256_shuffle_epi8(d1, pack_hi),
                    );
                    let w0 = _mm_cvtsi128_si64(_mm256_castsi256_si128(p01)) as u64;
                    let w1 = _mm_cvtsi128_si64(_mm256_extracti128_si256(p01, 1)) as u64;
                    *histo.add((w0 & 0xff) as usize) += 1;
                    *h1_ptr.add(((w0 >> 8) & 0xff) as usize) += 1;
                    *histo.add(((w0 >> 16) & 0xff) as usize) += 1;
                    *h1_ptr.add(((w0 >> 24) & 0xff) as usize) += 1;
                    *histo.add(((w0 >> 32) & 0xff) as usize) += 1;
                    *h1_ptr.add(((w0 >> 40) & 0xff) as usize) += 1;
                    *histo.add(((w0 >> 48) & 0xff) as usize) += 1;
                    *h1_ptr.add((w0 >> 56) as usize) += 1;
                    *histo.add((w1 & 0xff) as usize) += 1;
                    *h1_ptr.add(((w1 >> 8) & 0xff) as usize) += 1;
                    *histo.add(((w1 >> 16) & 0xff) as usize) += 1;
                    *h1_ptr.add(((w1 >> 24) & 0xff) as usize) += 1;
                    *histo.add(((w1 >> 32) & 0xff) as usize) += 1;
                    *h1_ptr.add(((w1 >> 40) & 0xff) as usize) += 1;
                    *histo.add(((w1 >> 48) & 0xff) as usize) += 1;
                    *h1_ptr.add((w1 >> 56) as usize) += 1;
                    x += 16;
                }
                if x + 8 <= tile_width {
                    let a0 = _mm256_loadu_si256(src.add(x as usize) as *const __m256i);
                    let b0 = _mm256_and_si256(a0, mask_g);
                    let c0 = _mm256_madd_epi16(b0, mult);
                    let d0 = _mm256_sub_epi16(a0, c0);
                    let p0 = _mm256_shuffle_epi8(d0, pack_lo);
                    let w0 = _mm_cvtsi128_si32(_mm256_castsi256_si128(p0)) as u32;
                    let w1 = _mm_cvtsi128_si32(_mm256_extracti128_si256(p0, 1)) as u32;
                    *histo.add((w0 & 0xff) as usize) += 1;
                    *h1_ptr.add(((w0 >> 8) & 0xff) as usize) += 1;
                    *histo.add(((w0 >> 16) & 0xff) as usize) += 1;
                    *h1_ptr.add((w0 >> 24) as usize) += 1;
                    *histo.add((w1 & 0xff) as usize) += 1;
                    *h1_ptr.add(((w1 >> 8) & 0xff) as usize) += 1;
                    *histo.add(((w1 >> 16) & 0xff) as usize) += 1;
                    *h1_ptr.add((w1 >> 24) as usize) += 1;
                }
            }
            if use_2bank {
                merge_histo_256_avx2(histo, h1.as_ptr());
            }
        }
        #[cfg(target_arch = "x86")]
        if tile_width >= 8 {
            for y in 0..tile_height {
                let mut values = [0u8; 32];
                let src = argb.offset(y as isize * stride as isize);
                let a1 = _mm256_loadu_si256(src as *const __m256i);
                let b1 = _mm256_and_si256(a1, mask_g);
                let c1 = _mm256_madd_epi16(b1, mult);
                let mut d = _mm256_sub_epi16(a1, c1);
                let mut x = 8;
                while x + 8 <= tile_width {
                    let a2 = _mm256_loadu_si256(src.add(x as usize) as *const __m256i);
                    _mm256_storeu_si256(values.as_mut_ptr() as *mut __m256i, d);
                    for i in (2..32).step_by(4) {
                        *histo.add(values[i] as usize) += 1;
                    }
                    let b2 = _mm256_and_si256(a2, mask_g);
                    let c2 = _mm256_madd_epi16(b2, mult);
                    d = _mm256_sub_epi16(a2, c2);
                    x += 8;
                }
                _mm256_storeu_si256(values.as_mut_ptr() as *mut __m256i, d);
                for i in (2..32).step_by(4) {
                    *histo.add(values[i] as usize) += 1;
                }
            }
        }
        let left_over = tile_width & 7;
        if left_over > 0 {
            VP8LCollectColorRedTransforms_SSE
                .expect("VP8LCollectColorRedTransforms_SSE must be set")(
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

//------------------------------------------------------------------------------

/// Note we are adding uint32_t's as *signed* int32's (using _mm256_add_epi32).
/// But that's ok since the histogram values are less than 1<<28 (max picture
/// size).
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn add_vector_avx2(
    a: *const u32, // WEBP_RESTRICT
    b: *const u32, // WEBP_RESTRICT
    out: *mut u32, // WEBP_RESTRICT
    size: c_int,
) {
    unsafe {
        let mut i = 0;
        let aligned_size = size & !31;
        // Size is, at minimum, NUM_DISTANCE_CODES (40) and may be as large as
        // NUM_LITERAL_CODES (256) + NUM_LENGTH_CODES (24) + (0 or a non-zero power of
        // 2). See the usage in VP8LHistogramAdd().
        debug_assert!(size >= 32);
        debug_assert!(size % 2 == 0);

        loop {
            let a0 = _mm256_loadu_si256(a.add(i as usize + 0) as *const __m256i);
            let a1 = _mm256_loadu_si256(a.add(i as usize + 8) as *const __m256i);
            let a2 = _mm256_loadu_si256(a.add(i as usize + 16) as *const __m256i);
            let a3 = _mm256_loadu_si256(a.add(i as usize + 24) as *const __m256i);
            let b0 = _mm256_loadu_si256(b.add(i as usize + 0) as *const __m256i);
            let b1 = _mm256_loadu_si256(b.add(i as usize + 8) as *const __m256i);
            let b2 = _mm256_loadu_si256(b.add(i as usize + 16) as *const __m256i);
            let b3 = _mm256_loadu_si256(b.add(i as usize + 24) as *const __m256i);
            _mm256_storeu_si256(out.add(i as usize + 0) as *mut __m256i, _mm256_add_epi32(a0, b0));
            _mm256_storeu_si256(out.add(i as usize + 8) as *mut __m256i, _mm256_add_epi32(a1, b1));
            _mm256_storeu_si256(out.add(i as usize + 16) as *mut __m256i, _mm256_add_epi32(a2, b2));
            _mm256_storeu_si256(out.add(i as usize + 24) as *mut __m256i, _mm256_add_epi32(a3, b3));
            i += 32;
            if i == aligned_size {
                break;
            }
        }

        if (size & 16) != 0 {
            let a0 = _mm256_loadu_si256(a.add(i as usize + 0) as *const __m256i);
            let a1 = _mm256_loadu_si256(a.add(i as usize + 8) as *const __m256i);
            let b0 = _mm256_loadu_si256(b.add(i as usize + 0) as *const __m256i);
            let b1 = _mm256_loadu_si256(b.add(i as usize + 8) as *const __m256i);
            _mm256_storeu_si256(out.add(i as usize + 0) as *mut __m256i, _mm256_add_epi32(a0, b0));
            _mm256_storeu_si256(out.add(i as usize + 8) as *mut __m256i, _mm256_add_epi32(a1, b1));
            i += 16;
        }

        let mut size = size & 15;
        if size == 8 {
            let a0 = _mm256_loadu_si256(a.add(i as usize) as *const __m256i);
            let b0 = _mm256_loadu_si256(b.add(i as usize) as *const __m256i);
            _mm256_storeu_si256(out.add(i as usize) as *mut __m256i, _mm256_add_epi32(a0, b0));
        } else {
            while size > 0 {
                *out.add(i as usize) = (*a.add(i as usize)).wrapping_add(*b.add(i as usize));
                i += 1;
                size -= 1;
            }
        }
    }
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn add_vector_eq_avx2(
    a: *const u32, // WEBP_RESTRICT
    out: *mut u32, // WEBP_RESTRICT
    size: c_int,
) {
    unsafe {
        let mut i = 0;
        let aligned_size = size & !31;
        // Size is, at minimum, NUM_DISTANCE_CODES (40) and may be as large as
        // NUM_LITERAL_CODES (256) + NUM_LENGTH_CODES (24) + (0 or a non-zero power of
        // 2). See the usage in VP8LHistogramAdd().
        debug_assert!(size >= 32);
        debug_assert!(size % 2 == 0);

        loop {
            let a0 = _mm256_loadu_si256(a.add(i as usize + 0) as *const __m256i);
            let a1 = _mm256_loadu_si256(a.add(i as usize + 8) as *const __m256i);
            let a2 = _mm256_loadu_si256(a.add(i as usize + 16) as *const __m256i);
            let a3 = _mm256_loadu_si256(a.add(i as usize + 24) as *const __m256i);
            let b0 = _mm256_loadu_si256(out.add(i as usize + 0) as *const __m256i);
            let b1 = _mm256_loadu_si256(out.add(i as usize + 8) as *const __m256i);
            let b2 = _mm256_loadu_si256(out.add(i as usize + 16) as *const __m256i);
            let b3 = _mm256_loadu_si256(out.add(i as usize + 24) as *const __m256i);
            _mm256_storeu_si256(out.add(i as usize + 0) as *mut __m256i, _mm256_add_epi32(a0, b0));
            _mm256_storeu_si256(out.add(i as usize + 8) as *mut __m256i, _mm256_add_epi32(a1, b1));
            _mm256_storeu_si256(out.add(i as usize + 16) as *mut __m256i, _mm256_add_epi32(a2, b2));
            _mm256_storeu_si256(out.add(i as usize + 24) as *mut __m256i, _mm256_add_epi32(a3, b3));
            i += 32;
            if i == aligned_size {
                break;
            }
        }

        if (size & 16) != 0 {
            let a0 = _mm256_loadu_si256(a.add(i as usize + 0) as *const __m256i);
            let a1 = _mm256_loadu_si256(a.add(i as usize + 8) as *const __m256i);
            let b0 = _mm256_loadu_si256(out.add(i as usize + 0) as *const __m256i);
            let b1 = _mm256_loadu_si256(out.add(i as usize + 8) as *const __m256i);
            _mm256_storeu_si256(out.add(i as usize + 0) as *mut __m256i, _mm256_add_epi32(a0, b0));
            _mm256_storeu_si256(out.add(i as usize + 8) as *mut __m256i, _mm256_add_epi32(a1, b1));
            i += 16;
        }

        let mut size = size & 15;
        if size == 8 {
            let a0 = _mm256_loadu_si256(a.add(i as usize) as *const __m256i);
            let b0 = _mm256_loadu_si256(out.add(i as usize) as *const __m256i);
            _mm256_storeu_si256(out.add(i as usize) as *mut __m256i, _mm256_add_epi32(a0, b0));
        } else {
            while size > 0 {
                *out.add(i as usize) = (*out.add(i as usize)).wrapping_add(*a.add(i as usize));
                i += 1;
                size -= 1;
            }
        }
    }
}

//------------------------------------------------------------------------------
// Entropy

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(feature = "webp_have_slow_clz_ctz")
))]
#[inline(always)]
unsafe fn combined_shannon_entropy_avx2_impl(x: &[u32; 256], y: &[u32; 256]) -> u64 {
    unsafe {
        let mut acc_x: u64 = 0;
        let mut acc_xy: u64 = 0;
        let mut vsum_x = _mm256_setzero_si256();
        let mut vsum_y = _mm256_setzero_si256();
        let zero = _mm256_setzero_si256();
        let perm = _mm256_set_epi32(7, 3, 6, 2, 5, 1, 4, 0);
        let xp = x.as_ptr();
        let yp = y.as_ptr();

        for i in (0..256).step_by(32) {
            let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
            let y0 = _mm256_loadu_si256(yp.add(i) as *const __m256i);
            let x1 = _mm256_loadu_si256(xp.add(i + 8) as *const __m256i);
            let y1 = _mm256_loadu_si256(yp.add(i + 8) as *const __m256i);
            let x2 = _mm256_loadu_si256(xp.add(i + 16) as *const __m256i);
            let y2 = _mm256_loadu_si256(yp.add(i + 16) as *const __m256i);
            let x3 = _mm256_loadu_si256(xp.add(i + 24) as *const __m256i);
            let y3 = _mm256_loadu_si256(yp.add(i + 24) as *const __m256i);

            vsum_x = _mm256_add_epi32(
                vsum_x,
                _mm256_add_epi32(_mm256_add_epi32(x0, x1), _mm256_add_epi32(x2, x3)),
            );
            vsum_y = _mm256_add_epi32(
                vsum_y,
                _mm256_add_epi32(_mm256_add_epi32(y0, y1), _mm256_add_epi32(y2, y3)),
            );

            let xy0 = _mm256_or_si256(x0, y0);
            let xy1 = _mm256_or_si256(x1, y1);
            let xy2 = _mm256_or_si256(x2, y2);
            let xy3 = _mm256_or_si256(x3, y3);

            let p4 =
                _mm256_packs_epi16(_mm256_packs_epi32(xy0, xy1), _mm256_packs_epi32(xy2, xy3));
            let p5 = _mm256_permutevar8x32_epi32(p4, perm);
            let mut my = _mm256_movemask_epi8(_mm256_cmpgt_epi8(p5, zero)) as u32;

            while my != 0 {
                let j = my.trailing_zeros() as usize;
                let idx = i + j;
                let x_val = *xp.add(idx);
                let y_val = *yp.add(idx);
                let xy = x_val.wrapping_add(y_val);
                acc_x = acc_x.wrapping_add(vp8l_fast_s_log2(x_val));
                acc_xy = acc_xy.wrapping_add(vp8l_fast_s_log2(xy));
                my &= my - 1;
            }
        }

        let sum_x_128 = _mm_add_epi32(
            _mm256_castsi256_si128(vsum_x),
            _mm256_extracti128_si256(vsum_x, 1),
        );
        let sum_x_64 = _mm_add_epi32(sum_x_128, _mm_srli_si128(sum_x_128, 8));
        let sum_x_32 = _mm_add_epi32(sum_x_64, _mm_srli_si128(sum_x_64, 4));
        let sum_x = _mm_cvtsi128_si32(sum_x_32) as u32;

        let sum_y_128 = _mm_add_epi32(
            _mm256_castsi256_si128(vsum_y),
            _mm256_extracti128_si256(vsum_y, 1),
        );
        let sum_y_64 = _mm_add_epi32(sum_y_128, _mm_srli_si128(sum_y_128, 8));
        let sum_y_32 = _mm_add_epi32(sum_y_64, _mm_srli_si128(sum_y_64, 4));
        let sum_xy = sum_x.wrapping_add(_mm_cvtsi128_si32(sum_y_32) as u32);

        let retval = acc_x.wrapping_add(acc_xy);
        vp8l_fast_s_log2(sum_x).wrapping_add(vp8l_fast_s_log2(sum_xy)).wrapping_sub(retval)
    }
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(feature = "webp_have_slow_clz_ctz")
))]
#[target_feature(enable = "avx2")]
unsafe fn combined_shannon_entropy_avx2(x: &[u32; 256], y: &[u32; 256]) -> u64 {
    unsafe { combined_shannon_entropy_avx2_impl(x, y) }
}

#[cfg(all(target_arch = "x86_64", not(feature = "webp_have_slow_clz_ctz")))]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn combined_shannon_entropy_avx2_bmi2(x: &[u32; 256], y: &[u32; 256]) -> u64 {
    unsafe { combined_shannon_entropy_avx2_impl(x, y) }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn push_streak_avx2(
    is_nonzero: bool,
    streak: c_int,
    counts0: &mut c_int,
    counts1: &mut c_int,
    streaks0_short: &mut c_int,
    streaks0_long: &mut c_int,
    streaks1_short: &mut c_int,
    streaks1_long: &mut c_int,
) {
    let is_long = streak > 3;
    let add_long = if is_long { streak } else { 0 };
    let add_short = if is_long { 0 } else { streak };
    if is_nonzero {
        *counts1 += is_long as c_int;
        *streaks1_long += add_long;
        *streaks1_short += add_short;
    } else {
        *counts0 += is_long as c_int;
        *streaks0_long += add_long;
        *streaks0_short += add_short;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn slog2_vec8_ge256_avx2(vz: __m256i, ge256_mask_vec: __m256i) -> __m256i {
    unsafe {
        let zero = _mm256_setzero_si256();
        let v_masked = _mm256_and_si256(vz, ge256_mask_vec);
        let f = _mm256_cvtepi32_ps(v_masked);
        let exp = _mm256_srli_epi32(_mm256_castps_si256(f), 23);
        let log_cnt = _mm256_max_epi32(_mm256_sub_epi32(exp, _mm256_set1_epi32(134)), zero);
        let idx = _mm256_srlv_epi32(v_masked, log_cnt);
        let tbl = _mm256_i32gather_epi32::<4>(LOG2_TABLE.as_ptr() as *const i32, idx);
        let log2_full = _mm256_add_epi32(tbl, _mm256_slli_epi32(log_cnt, LOG_2_PRECISION_BITS as i32));
        let ones = _mm256_set1_epi32(1);
        let rem_mask = _mm256_sub_epi32(_mm256_sllv_epi32(ones, log_cnt), ones);
        let rem = _mm256_and_si256(v_masked, rem_mask);
        let rec = _mm256_set1_epi32(LOG_2_RECIPROCAL_FIXED as i32);

        let p_even = _mm256_add_epi64(
            _mm256_mul_epu32(v_masked, log2_full),
            _mm256_mul_epu32(rem, rec),
        );
        let v_odd = _mm256_srli_epi64(v_masked, 32);
        let l_odd = _mm256_srli_epi64(log2_full, 32);
        let r_odd = _mm256_srli_epi64(rem, 32);
        let p_odd = _mm256_add_epi64(
            _mm256_mul_epu32(v_odd, l_odd),
            _mm256_mul_epu32(r_odd, rec),
        );
        _mm256_add_epi64(p_even, p_odd)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn slog2_chunk8_avx2<const COMBINED: bool>(
    vz: __m256i,
    nz8: u32,
    xp: *const u32,
    yp: *const u32,
    base: usize,
    v255: __m256i,
    mask_ge_65536: __m256i,
    slog2_ptr: *const u64,
    v_ent: &mut __m256i,
    e0: &mut u64,
    e1: &mut u64,
) {
    unsafe {
        if nz8 == 0 {
            return;
        }
        let ge256_vec = _mm256_cmpgt_epi32(vz, v255);
        let ge256_m = _mm256_movemask_ps(_mm256_castsi256_ps(ge256_vec)) as u32;
        if ge256_m == 0 {
            if nz8.count_ones() <= 4 {
                let mut m = nz8;
                while m != 0 {
                    let idx = base + m.trailing_zeros() as usize;
                    let v = if COMBINED {
                        (*xp.add(idx)).wrapping_add(*yp.add(idx))
                    } else {
                        *xp.add(idx)
                    };
                    *e0 = (*e0).wrapping_add(*slog2_ptr.add(v as usize));
                    m &= m - 1;
                }
            } else {
                let lo = _mm256_castsi256_si128(vz);
                let hi = _mm256_extracti128_si256(vz, 1);
                let p01 = _mm_cvtsi128_si64(lo) as u64;
                let p23 = _mm_extract_epi64(lo, 1) as u64;
                let p45 = _mm_cvtsi128_si64(hi) as u64;
                let p67 = _mm_extract_epi64(hi, 1) as u64;
                *e0 = (*e0)
                    .wrapping_add(*slog2_ptr.add((p01 & 0xff) as usize))
                    .wrapping_add(*slog2_ptr.add(((p01 >> 32) & 0xff) as usize))
                    .wrapping_add(*slog2_ptr.add((p23 & 0xff) as usize))
                    .wrapping_add(*slog2_ptr.add(((p23 >> 32) & 0xff) as usize));
                *e1 = (*e1)
                    .wrapping_add(*slog2_ptr.add((p45 & 0xff) as usize))
                    .wrapping_add(*slog2_ptr.add(((p45 >> 32) & 0xff) as usize))
                    .wrapping_add(*slog2_ptr.add((p67 & 0xff) as usize))
                    .wrapping_add(*slog2_ptr.add(((p67 >> 32) & 0xff) as usize));
            }
            return;
        }
        if ge256_m.count_ones() >= 3 && _mm256_testz_si256(vz, mask_ge_65536) != 0 {
            *v_ent = _mm256_add_epi64(*v_ent, slog2_vec8_ge256_avx2(vz, ge256_vec));
            let mut small_m = nz8 & !ge256_m;
            while small_m != 0 {
                let idx = base + small_m.trailing_zeros() as usize;
                let v = if COMBINED {
                    (*xp.add(idx)).wrapping_add(*yp.add(idx))
                } else {
                    *xp.add(idx)
                };
                *e0 = (*e0).wrapping_add(*slog2_ptr.add(v as usize));
                small_m &= small_m - 1;
            }
        } else {
            let mut small_m = nz8 & !ge256_m;
            while small_m != 0 {
                let idx = base + small_m.trailing_zeros() as usize;
                let v = if COMBINED {
                    (*xp.add(idx)).wrapping_add(*yp.add(idx))
                } else {
                    *xp.add(idx)
                };
                *e0 = (*e0).wrapping_add(*slog2_ptr.add(v as usize));
                small_m &= small_m - 1;
            }
            let mut big_m = ge256_m;
            while big_m != 0 {
                let idx = base + big_m.trailing_zeros() as usize;
                let v = if COMBINED {
                    (*xp.add(idx)).wrapping_add(*yp.add(idx))
                } else {
                    *xp.add(idx)
                };
                *e1 = (*e1).wrapping_add(vp8l_fast_s_log2(v));
                big_m &= big_m - 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn get_entropy_unrefined_avx2_core<const COMBINED: bool>(
    x: &[u32],
    y: &[u32],
    bit_entropy: &mut VP8LBitEntropy,
    stats: &mut VP8LStreaks,
) {
    let len = if COMBINED { x.len().min(y.len()) } else { x.len() };
    if COMBINED {
        debug_assert_eq!(x.len(), y.len());
    }
    if len == 0 {
        *stats = VP8LStreaks::default();
        *bit_entropy =
            VP8LBitEntropy { nonzero_code: VP8L_NON_TRIVIAL_SYM as u32, ..Default::default() };
        return;
    }

    let xp = x.as_ptr();
    let yp = y.as_ptr();
    let slog2_ptr = kSLog2Table.as_ptr();
    let mut counts0: c_int = 0;
    let mut counts1: c_int = 0;
    let mut streaks0_short: c_int = 0;
    let mut streaks0_long: c_int = 0;
    let mut streaks1_short: c_int = 0;
    let mut streaks1_long: c_int = 0;

    let mut sum: u32 = 0;
    let mut max_val: u32 = 0;
    let mut nonzeros: c_int = 0;
    let mut e0: u64 = 0;
    let mut e1: u64 = 0;
    let mut e2: u64 = 0;
    let mut e3: u64 = 0;

    let first = if COMBINED { x[0].wrapping_add(y[0]) } else { x[0] };
    let mut i_prev: usize = 0;
    let mut prev_is_nonzero = first != 0;
    let mut nonzero_code: u32 = if prev_is_nonzero { 0 } else { VP8L_NON_TRIVIAL_SYM as u32 };
    let mut i: usize = 0;

    if len >= 8 {
        unsafe {
            let zero = _mm256_setzero_si256();
            let mask_ge_256 = _mm256_set1_epi32(!0xffi32);
            let mask_ge_65536 = _mm256_set1_epi32(!0xffffi32);
            let v255 = _mm256_set1_epi32(255);
            let mut vsum = zero;
            let mut vmax = zero;
            let mut v_ent = zero;
            let mut prev_vec = _mm256_set1_epi32(first as i32);

            while i + 32 <= len {
                let vz0 = {
                    let vx = _mm256_loadu_si256(xp.add(i) as *const __m256i);
                    if COMBINED {
                        _mm256_add_epi32(vx, _mm256_loadu_si256(yp.add(i) as *const __m256i))
                    } else {
                        vx
                    }
                };
                let vz1 = {
                    let vx = _mm256_loadu_si256(xp.add(i + 8) as *const __m256i);
                    if COMBINED {
                        _mm256_add_epi32(vx, _mm256_loadu_si256(yp.add(i + 8) as *const __m256i))
                    } else {
                        vx
                    }
                };
                let vz2 = {
                    let vx = _mm256_loadu_si256(xp.add(i + 16) as *const __m256i);
                    if COMBINED {
                        _mm256_add_epi32(vx, _mm256_loadu_si256(yp.add(i + 16) as *const __m256i))
                    } else {
                        vx
                    }
                };
                let vz3 = {
                    let vx = _mm256_loadu_si256(xp.add(i + 24) as *const __m256i);
                    if COMBINED {
                        _mm256_add_epi32(vx, _mm256_loadu_si256(yp.add(i + 24) as *const __m256i))
                    } else {
                        vx
                    }
                };

                let any01 = _mm256_or_si256(vz0, vz1);
                let any23 = _mm256_or_si256(vz2, vz3);
                let any = _mm256_or_si256(any01, any23);
                if _mm256_testz_si256(any, any) != 0 {
                    if prev_is_nonzero {
                        push_streak_avx2(
                            true,
                            (i - i_prev) as c_int,
                            &mut counts0,
                            &mut counts1,
                            &mut streaks0_short,
                            &mut streaks0_long,
                            &mut streaks1_short,
                            &mut streaks1_long,
                        );
                        i_prev = i;
                        prev_is_nonzero = false;
                        prev_vec = zero;
                    }
                    i += 32;
                    continue;
                }

                vsum = _mm256_add_epi32(
                    vsum,
                    _mm256_add_epi32(_mm256_add_epi32(vz0, vz1), _mm256_add_epi32(vz2, vz3)),
                );
                vmax = _mm256_max_epu32(
                    vmax,
                    _mm256_max_epu32(_mm256_max_epu32(vz0, vz1), _mm256_max_epu32(vz2, vz3)),
                );

                let nz0 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vz0, zero))) as u32) & 0xff;
                let nz1 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vz1, zero))) as u32) & 0xff;
                let nz2 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vz2, zero))) as u32) & 0xff;
                let nz3 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vz3, zero))) as u32) & 0xff;
                let nz32 = nz0 | (nz1 << 8) | (nz2 << 16) | (nz3 << 24);
                nonzeros += nz32.count_ones() as c_int;

                let s0 = _mm256_alignr_epi8(vz0, _mm256_permute2x128_si256(prev_vec, vz0, 0x21), 12);
                let s1 = _mm256_alignr_epi8(vz1, _mm256_permute2x128_si256(vz0, vz1, 0x21), 12);
                let s2 = _mm256_alignr_epi8(vz2, _mm256_permute2x128_si256(vz1, vz2, 0x21), 12);
                let s3 = _mm256_alignr_epi8(vz3, _mm256_permute2x128_si256(vz2, vz3, 0x21), 12);

                let d0 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vz0, s0))) as u32) & 0xff;
                let d1 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vz1, s1))) as u32) & 0xff;
                let d2 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vz2, s2))) as u32) & 0xff;
                let d3 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vz3, s3))) as u32) & 0xff;
                let diff32 = d0 | (d1 << 8) | (d2 << 16) | (d3 << 24);

                if diff32 != 0 {
                    let nz_starts = diff32 & nz32;
                    if nz_starts != 0 {
                        nonzero_code = (i + (31 - nz_starts.leading_zeros()) as usize) as u32;
                    }
                    let k_first = diff32.trailing_zeros() as usize;
                    push_streak_avx2(
                        prev_is_nonzero,
                        (i + k_first - i_prev) as c_int,
                        &mut counts0,
                        &mut counts1,
                        &mut streaks0_short,
                        &mut streaks0_long,
                        &mut streaks1_short,
                        &mut streaks1_long,
                    );
                    let k_last = 31 - diff32.leading_zeros() as usize;
                    let d_int = diff32 ^ (1u32 << k_last);
                    if d_int != 0 {
                        let sh1 = diff32 >> 1;
                        let sh2 = diff32 >> 2;
                        let sh3 = diff32 >> 3;
                        let n1 = !sh1;
                        let m1 = d_int & sh1;
                        let m2 = d_int & n1 & sh2;
                        let m3 = d_int & n1 & !sh2 & sh3;
                        let mut m_long = d_int & n1 & !sh2 & !sh3;

                        streaks1_short += ((m1 & nz32).count_ones()
                            + 2 * (m2 & nz32).count_ones()
                            + 3 * (m3 & nz32).count_ones()) as c_int;
                        let z32 = !nz32;
                        streaks0_short += ((m1 & z32).count_ones()
                            + 2 * (m2 & z32).count_ones()
                            + 3 * (m3 & z32).count_ones()) as c_int;

                        while m_long != 0 {
                            let k = m_long.trailing_zeros();
                            let streak = ((diff32 >> (k + 1)).trailing_zeros() + 1) as c_int;
                            if ((nz32 >> k) & 1) != 0 {
                                counts1 += 1;
                                streaks1_long += streak;
                            } else {
                                counts0 += 1;
                                streaks0_long += streak;
                            }
                            m_long &= m_long - 1;
                        }
                    }
                    i_prev = i + k_last;
                    prev_is_nonzero = ((nz32 >> k_last) & 1) != 0;
                }

                if _mm256_testz_si256(any, mask_ge_256) != 0 {
                    if nz32.count_ones() <= 14 {
                        let mut m = nz32;
                        while m != 0 {
                            let idx = i + m.trailing_zeros() as usize;
                            let v = if COMBINED {
                                (*xp.add(idx)).wrapping_add(*yp.add(idx))
                            } else {
                                *xp.add(idx)
                            };
                            e0 = e0.wrapping_add(*slog2_ptr.add(v as usize));
                            m &= m - 1;
                        }
                    } else {
                        for vz in [vz0, vz1, vz2, vz3] {
                            let lo = _mm256_castsi256_si128(vz);
                            let hi = _mm256_extracti128_si256(vz, 1);
                            let p01 = _mm_cvtsi128_si64(lo) as u64;
                            let p23 = _mm_extract_epi64(lo, 1) as u64;
                            let p45 = _mm_cvtsi128_si64(hi) as u64;
                            let p67 = _mm_extract_epi64(hi, 1) as u64;
                            e0 = e0
                                .wrapping_add(*slog2_ptr.add((p01 & 0xff) as usize))
                                .wrapping_add(*slog2_ptr.add(((p01 >> 32) & 0xff) as usize));
                            e1 = e1
                                .wrapping_add(*slog2_ptr.add((p23 & 0xff) as usize))
                                .wrapping_add(*slog2_ptr.add(((p23 >> 32) & 0xff) as usize));
                            e2 = e2
                                .wrapping_add(*slog2_ptr.add((p45 & 0xff) as usize))
                                .wrapping_add(*slog2_ptr.add(((p45 >> 32) & 0xff) as usize));
                            e3 = e3
                                .wrapping_add(*slog2_ptr.add((p67 & 0xff) as usize))
                                .wrapping_add(*slog2_ptr.add(((p67 >> 32) & 0xff) as usize));
                        }
                    }
                } else {
                    slog2_chunk8_avx2::<COMBINED>(vz0, nz0, xp, yp, i, v255, mask_ge_65536, slog2_ptr, &mut v_ent, &mut e0, &mut e1);
                    slog2_chunk8_avx2::<COMBINED>(vz1, nz1, xp, yp, i + 8, v255, mask_ge_65536, slog2_ptr, &mut v_ent, &mut e2, &mut e3);
                    slog2_chunk8_avx2::<COMBINED>(vz2, nz2, xp, yp, i + 16, v255, mask_ge_65536, slog2_ptr, &mut v_ent, &mut e0, &mut e1);
                    slog2_chunk8_avx2::<COMBINED>(vz3, nz3, xp, yp, i + 24, v255, mask_ge_65536, slog2_ptr, &mut v_ent, &mut e2, &mut e3);
                }

                prev_vec = vz3;
                i += 32;
            }

            while i + 8 <= len {
                let vx = _mm256_loadu_si256(xp.add(i) as *const __m256i);
                let vz = if COMBINED {
                    let vy = _mm256_loadu_si256(yp.add(i) as *const __m256i);
                    _mm256_add_epi32(vx, vy)
                } else {
                    vx
                };

                if _mm256_testz_si256(vz, vz) != 0 {
                    if prev_is_nonzero {
                        push_streak_avx2(
                            true,
                            (i - i_prev) as c_int,
                            &mut counts0,
                            &mut counts1,
                            &mut streaks0_short,
                            &mut streaks0_long,
                            &mut streaks1_short,
                            &mut streaks1_long,
                        );
                        i_prev = i;
                        prev_is_nonzero = false;
                        prev_vec = zero;
                    }
                    i += 8;
                    continue;
                }

                vsum = _mm256_add_epi32(vsum, vz);
                vmax = _mm256_max_epu32(vmax, vz);

                let is_zero = _mm256_cmpeq_epi32(vz, zero);
                let zero_mask = _mm256_movemask_ps(_mm256_castsi256_ps(is_zero)) as u32;
                let nz_mask = (!zero_mask) & 0xff;
                nonzeros += nz_mask.count_ones() as c_int;

                let cross = _mm256_permute2x128_si256(prev_vec, vz, 0x21);
                let shifted = _mm256_alignr_epi8(vz, cross, 12);
                let eq = _mm256_cmpeq_epi32(vz, shifted);
                let eq_mask = _mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u32;
                let diff_mask = (!eq_mask) & 0xff;

                if diff_mask != 0 {
                    let nz_starts = diff_mask & nz_mask;
                    if nz_starts != 0 {
                        nonzero_code = (i + (31 - nz_starts.leading_zeros()) as usize) as u32;
                    }
                    let k_first = diff_mask.trailing_zeros() as usize;
                    push_streak_avx2(
                        prev_is_nonzero,
                        (i + k_first - i_prev) as c_int,
                        &mut counts0,
                        &mut counts1,
                        &mut streaks0_short,
                        &mut streaks0_long,
                        &mut streaks1_short,
                        &mut streaks1_long,
                    );
                    let k_last = 31 - diff_mask.leading_zeros() as usize;
                    let d_int = diff_mask ^ (1u32 << k_last);
                    if d_int != 0 {
                        let sh1 = diff_mask >> 1;
                        let sh2 = diff_mask >> 2;
                        let sh3 = diff_mask >> 3;
                        let n1 = !sh1;
                        let m1 = d_int & sh1;
                        let m2 = d_int & n1 & sh2;
                        let m3 = d_int & n1 & !sh2 & sh3;
                        let mut m_long = d_int & n1 & !sh2 & !sh3;

                        streaks1_short += ((m1 & nz_mask).count_ones()
                            + 2 * (m2 & nz_mask).count_ones()
                            + 3 * (m3 & nz_mask).count_ones()) as c_int;
                        let z8 = !nz_mask;
                        streaks0_short += ((m1 & z8).count_ones()
                            + 2 * (m2 & z8).count_ones()
                            + 3 * (m3 & z8).count_ones()) as c_int;

                        while m_long != 0 {
                            let k = m_long.trailing_zeros();
                            let streak = ((diff_mask >> (k + 1)).trailing_zeros() + 1) as c_int;
                            if ((nz_mask >> k) & 1) != 0 {
                                counts1 += 1;
                                streaks1_long += streak;
                            } else {
                                counts0 += 1;
                                streaks0_long += streak;
                            }
                            m_long &= m_long - 1;
                        }
                    }
                    i_prev = i + k_last;
                    prev_is_nonzero = ((nz_mask >> k_last) & 1) != 0;
                }

                slog2_chunk8_avx2::<COMBINED>(vz, nz_mask, xp, yp, i, v255, mask_ge_65536, slog2_ptr, &mut v_ent, &mut e0, &mut e1);

                prev_vec = vz;
                i += 8;
            }

            let ent_128 = _mm_add_epi64(
                _mm256_castsi256_si128(v_ent),
                _mm256_extracti128_si256(v_ent, 1),
            );
            e0 = e0
                .wrapping_add(_mm_cvtsi128_si64(ent_128) as u64)
                .wrapping_add(_mm_extract_epi64(ent_128, 1) as u64);

            let sum_128 = _mm_add_epi32(
                _mm256_castsi256_si128(vsum),
                _mm256_extracti128_si256(vsum, 1),
            );
            let sum_64 = _mm_add_epi32(sum_128, _mm_srli_si128(sum_128, 8));
            let sum_32 = _mm_add_epi32(sum_64, _mm_srli_si128(sum_64, 4));
            sum = _mm_cvtsi128_si32(sum_32) as u32;

            let max_128 = _mm_max_epu32(
                _mm256_castsi256_si128(vmax),
                _mm256_extracti128_si256(vmax, 1),
            );
            let max_64 = _mm_max_epu32(max_128, _mm_srli_si128(max_128, 8));
            let max_32 = _mm_max_epu32(max_64, _mm_srli_si128(max_64, 4));
            max_val = _mm_cvtsi128_si32(max_32) as u32;
        }
    }

    let mut entropy = e0.wrapping_add(e1).wrapping_add(e2).wrapping_add(e3);

    if i < len {
        let mut prev_val = if i == 0 {
            if first != 0 {
                sum = first;
                max_val = first;
                nonzeros = 1;
                entropy = vp8l_fast_s_log2(first);
            }
            i = 1;
            first
        } else if COMBINED {
            x[i - 1].wrapping_add(y[i - 1])
        } else {
            x[i - 1]
        };
        while i < len {
            let z = if COMBINED { x[i].wrapping_add(y[i]) } else { x[i] };
            if z != prev_val {
                push_streak_avx2(
                    prev_is_nonzero,
                    (i - i_prev) as c_int,
                    &mut counts0,
                    &mut counts1,
                    &mut streaks0_short,
                    &mut streaks0_long,
                    &mut streaks1_short,
                    &mut streaks1_long,
                );
                i_prev = i;
                prev_val = z;
                prev_is_nonzero = z != 0;
                if prev_is_nonzero {
                    nonzero_code = i as u32;
                }
            }
            if z != 0 {
                sum = sum.wrapping_add(z);
                max_val = max_val.max(z);
                nonzeros += 1;
                entropy = entropy.wrapping_add(vp8l_fast_s_log2(z));
            }
            i += 1;
        }
    }

    push_streak_avx2(
        prev_is_nonzero,
        (len - i_prev) as c_int,
        &mut counts0,
        &mut counts1,
        &mut streaks0_short,
        &mut streaks0_long,
        &mut streaks1_short,
        &mut streaks1_long,
    );

    *stats = VP8LStreaks {
        counts: [counts0, counts1],
        streaks: [[streaks0_short, streaks0_long], [streaks1_short, streaks1_long]],
    };
    *bit_entropy = VP8LBitEntropy {
        entropy: vp8l_fast_s_log2(sum).wrapping_sub(entropy),
        sum,
        nonzeros,
        max_val,
        nonzero_code,
    };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt,bmi1,bmi2,lzcnt")]
#[inline(never)]
unsafe fn get_entropy_unrefined_avx2_bmi2_entry<const COMBINED: bool>(
    x: &[u32],
    y: &[u32],
    bit_entropy: &mut VP8LBitEntropy,
    stats: &mut VP8LStreaks,
) {
    // SAFETY: Caller verified AVX2+POPCNT+BMI1+BMI2+LZCNT support via runtime CPU detection.
    unsafe {
        get_entropy_unrefined_avx2_core::<COMBINED>(x, y, bit_entropy, stats);
    }
}

#[cfg(target_arch = "x86_64")]
fn get_entropy_unrefined_avx2_bmi2(
    x: &[u32],
    bit_entropy: &mut VP8LBitEntropy,
    stats: &mut VP8LStreaks,
) {
    // SAFETY: Only installed by VP8LEncDspInitAVX2 after AVX2+POPCNT+BMI1+BMI2+LZCNT detection.
    unsafe {
        get_entropy_unrefined_avx2_bmi2_entry::<false>(x, &[], bit_entropy, stats);
    }
}

#[cfg(target_arch = "x86_64")]
fn get_combined_entropy_unrefined_avx2_bmi2(
    x: &[u32],
    y: &[u32],
    bit_entropy: &mut VP8LBitEntropy,
    stats: &mut VP8LStreaks,
) {
    // SAFETY: Only installed by VP8LEncDspInitAVX2 after AVX2+POPCNT+BMI1+BMI2+LZCNT detection.
    unsafe {
        get_entropy_unrefined_avx2_bmi2_entry::<true>(x, y, bit_entropy, stats);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn get_entropy_unrefined_avx2_entry<const COMBINED: bool>(
    x: &[u32],
    y: &[u32],
    bit_entropy: &mut VP8LBitEntropy,
    stats: &mut VP8LStreaks,
) {
    // SAFETY: Caller verified AVX2 support via runtime CPU detection.
    unsafe {
        get_entropy_unrefined_avx2_core::<COMBINED>(x, y, bit_entropy, stats);
    }
}

#[cfg(target_arch = "x86_64")]
fn get_entropy_unrefined_avx2(
    x: &[u32],
    bit_entropy: &mut VP8LBitEntropy,
    stats: &mut VP8LStreaks,
) {
    // SAFETY: Only installed by VP8LEncDspInitAVX2 after CPUFeature::Avx2 detection.
    unsafe {
        get_entropy_unrefined_avx2_entry::<false>(x, &[], bit_entropy, stats);
    }
}

#[cfg(target_arch = "x86_64")]
fn get_combined_entropy_unrefined_avx2(
    x: &[u32],
    y: &[u32],
    bit_entropy: &mut VP8LBitEntropy,
    stats: &mut VP8LStreaks,
) {
    // SAFETY: Only installed by VP8LEncDspInitAVX2 after CPUFeature::Avx2 detection.
    unsafe {
        get_entropy_unrefined_avx2_entry::<true>(x, y, bit_entropy, stats);
    }
}

//------------------------------------------------------------------------------

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn vector_mismatch_avx2(array1: *const u32, array2: *const u32, length: c_int) -> c_int {
    unsafe {
        let mut match_len = 0;

        if length >= 24 {
            let mut a0 = _mm256_loadu_si256(array1 as *const __m256i);
            let mut a1 = _mm256_loadu_si256(array2 as *const __m256i);
            match_len = 0;
            loop {
                // Loop unrolling and early load both provide a speedup of 10% for the
                // current function. Also, max_limit can be MAX_LENGTH=4096 at most.
                let cmp_a = _mm256_cmpeq_epi32(a0, a1);
                let b0 = _mm256_loadu_si256(array1.add(match_len as usize + 8) as *const __m256i);
                let b1 = _mm256_loadu_si256(array2.add(match_len as usize + 8) as *const __m256i);
                if _mm256_movemask_epi8(cmp_a) as u32 != 0xffffffff {
                    break;
                }
                match_len += 8;

                let cmp_b = _mm256_cmpeq_epi32(b0, b1);
                a0 = _mm256_loadu_si256(array1.add(match_len as usize + 8) as *const __m256i);
                a1 = _mm256_loadu_si256(array2.add(match_len as usize + 8) as *const __m256i);
                if _mm256_movemask_epi8(cmp_b) as u32 != 0xffffffff {
                    break;
                }
                match_len += 8;
                if match_len + 24 >= length {
                    break;
                }
            }
        } else {
            match_len = 0;
            // Unroll the potential first two loops.
            if length >= 8
                && _mm256_movemask_epi8(_mm256_cmpeq_epi32(
                    _mm256_loadu_si256(array1.add(0) as *const __m256i),
                    _mm256_loadu_si256(array2.add(0) as *const __m256i),
                )) as u32
                    == 0xffffffff
            {
                match_len = 8;
                if length >= 16
                    && _mm256_movemask_epi8(_mm256_cmpeq_epi32(
                        _mm256_loadu_si256(array1.add(8) as *const __m256i),
                        _mm256_loadu_si256(array2.add(8) as *const __m256i),
                    )) as u32
                        == 0xffffffff
                {
                    match_len = 16;
                }
            }
        }

        while match_len < length
            && *array1.add(match_len as usize) == *array2.add(match_len as usize)
        {
            match_len += 1;
        }
        match_len
    }
}

/// Bundles multiple (1, 2, 4 or 8) pixels into a single pixel.
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn bundle_color_map_avx2(
    row: *const u8, // WEBP_RESTRICT
    width: c_int,
    xbits: c_int,
    mut dst: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut x = 0;
        debug_assert!(xbits >= 0);
        debug_assert!(xbits <= 3);
        match xbits {
            0 => {
                let ff = _mm256_set1_epi16(0xff00u16 as i16);
                let zero = _mm256_setzero_si256();
                // Store 0xff000000 | (row[x] << 8).
                while x + 32 <= width {
                    let in_ = _mm256_loadu_si256(row.add(x as usize) as *const __m256i);
                    let in_lo = _mm256_unpacklo_epi8(zero, in_);
                    let dst0 = _mm256_unpacklo_epi16(in_lo, ff);
                    let dst1 = _mm256_unpackhi_epi16(in_lo, ff);
                    let in_hi = _mm256_unpackhi_epi8(zero, in_);
                    let dst2 = _mm256_unpacklo_epi16(in_hi, ff);
                    let dst3 = _mm256_unpackhi_epi16(in_hi, ff);
                    _mm256_storeu2_m128i(
                        dst.add(16) as *mut __m128i,
                        dst.add(0) as *mut __m128i,
                        dst0,
                    );
                    _mm256_storeu2_m128i(
                        dst.add(20) as *mut __m128i,
                        dst.add(4) as *mut __m128i,
                        dst1,
                    );
                    _mm256_storeu2_m128i(
                        dst.add(24) as *mut __m128i,
                        dst.add(8) as *mut __m128i,
                        dst2,
                    );
                    _mm256_storeu2_m128i(
                        dst.add(28) as *mut __m128i,
                        dst.add(12) as *mut __m128i,
                        dst3,
                    );
                    x += 32;
                    dst = dst.add(32);
                }
            }
            1 => {
                let ff = _mm256_set1_epi16(0xff00u16 as i16);
                let mul = _mm256_set1_epi16(0x110);
                while x + 32 <= width {
                    // 0a0b | (where a/b are 4 bits).
                    let in_ = _mm256_loadu_si256(row.add(x as usize) as *const __m256i);
                    let tmp = _mm256_mullo_epi16(in_, mul);
                    let pack = _mm256_and_si256(tmp, ff);
                    let dst0 = _mm256_unpacklo_epi16(pack, ff);
                    let dst1 = _mm256_unpackhi_epi16(pack, ff);
                    _mm256_storeu2_m128i(
                        dst.add(8) as *mut __m128i,
                        dst.add(0) as *mut __m128i,
                        dst0,
                    );
                    _mm256_storeu2_m128i(
                        dst.add(12) as *mut __m128i,
                        dst.add(4) as *mut __m128i,
                        dst1,
                    );
                    x += 32;
                    dst = dst.add(16);
                }
            }
            2 => {
                let mask_or = _mm256_set1_epi32(0xff000000u32 as i32);
                let mul_cst = _mm256_set1_epi16(0x0104);
                let mask_mul = _mm256_set1_epi16(0x0f00);
                while x + 32 <= width {
                    // 000a000b000c000d | (where a/b/c/d are 2 bits).
                    let in_ = _mm256_loadu_si256(row.add(x as usize) as *const __m256i);
                    let mul = _mm256_mullo_epi16(in_, mul_cst); // 00ab00b000cd00d0
                    let tmp = _mm256_and_si256(mul, mask_mul); //  00ab000000cd0000
                    let shift = _mm256_srli_epi32(tmp, 12); // 00000000ab000000
                    let pack = _mm256_or_si256(shift, tmp); // 00000000abcd0000
                                                            // Convert to 0xff00**00.
                    let res = _mm256_or_si256(pack, mask_or);
                    _mm256_storeu_si256(dst as *mut __m256i, res);
                    x += 32;
                    dst = dst.add(8);
                }
            }
            _ => {
                debug_assert!(xbits == 3);
                while x + 32 <= width {
                    // 0000000a00000000b... | (where a/b are 1 bit).
                    let in_ = _mm256_loadu_si256(row.add(x as usize) as *const __m256i);
                    let shift = _mm256_slli_epi64(in_, 7);
                    let move_mask = _mm256_movemask_epi8(shift) as u32;
                    *dst.add(0) = 0xff000000 | ((move_mask & 0xff) << 8);
                    *dst.add(1) = 0xff000000 | (move_mask & 0xff00);
                    *dst.add(2) = 0xff000000 | ((move_mask & 0xff0000) >> 8);
                    *dst.add(3) = 0xff000000 | ((move_mask & 0xff000000) >> 16);
                    x += 32;
                    dst = dst.add(4);
                }
            }
        }
        if x != width {
            VP8LBundleColorMap_SSE.expect("VP8LBundleColorMap_SSE must be set0")(
                row.add(x as usize),
                width - x,
                xbits,
                dst,
            );
        }
    }
}

//------------------------------------------------------------------------------
// Batch version of Predictor Transform subtraction

#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn average2_m256i(a0: &__m256i, a1: &__m256i) -> __m256i {
    // (a + b) >> 1 = ((a + b + 1) >> 1) - ((a ^ b) & 1)
    let ones = _mm256_set1_epi8(1);
    let avg1 = _mm256_avg_epu8(*a0, *a1);
    let one = _mm256_and_si256(_mm256_xor_si256(*a0, *a1), ones);
    _mm256_sub_epi8(avg1, one)
}

/// Predictor0: ARGB_BLACK.
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn predictor_sub0_avx2(
    in_: *const u32,
    _upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        let black = _mm256_set1_epi32(ARGB_BLACK as c_int);
        while i + 8 <= num_pixels {
            let src = _mm256_loadu_si256(in_.add(i as usize) as *const __m256i);
            let res = _mm256_sub_epi8(src, black);
            _mm256_storeu_si256(out.add(i as usize) as *mut __m256i, res);
            i += 8;
        }
        if i != num_pixels {
            VP8LPredictorsSub_SSE[0].expect("VP8LPredictorsSub_SSE[0] must be set")(
                in_.add(i as usize),
                ptr::null(),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

macro_rules! generate_predictor_1 {
    ($predictor_sub_i:ident, $idx:expr, $in_var:ident, $upper_var:ident, $array:ident, $offset:expr) => {
        #[target_feature(enable = "avx2")]
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe fn $predictor_sub_i(
            $in_var: *const u32,
            $upper_var: *const u32,
            num_pixels: c_int,
            out: *mut u32, // WEBP_RESTRICT
        ) {
            unsafe {
                let mut i = 0;
                while i + 8 <= num_pixels {
                    let src = _mm256_loadu_si256($in_var.add(i as usize) as *const __m256i);
                    let pred = _mm256_loadu_si256(
                        $array.add(i as usize).offset($offset) as *const __m256i
                    );
                    let res = _mm256_sub_epi8(src, pred);
                    _mm256_storeu_si256(out.add(i as usize) as *mut __m256i, res);
                    i += 8;
                }
                if i != num_pixels {
                    VP8LPredictorsSub_SSE[$idx].expect("VP8LPredictorsSub_SSE[$idx] must be set")(
                        $in_var.add(i as usize),
                        // Equivalent to C `WEBP_OFFSET_PTR(upper, i)`.
                        if $upper_var.is_null() { ptr::null() } else { $upper_var.add(i as usize) },
                        num_pixels - i,
                        out.add(i as usize),
                    );
                }
            }
        }
    };
}

/// Predictor1: L
generate_predictor_1!(predictor_sub1_avx2, 1, in_, upper, in_, -1);
/// Predictor2: T
generate_predictor_1!(predictor_sub2_avx2, 2, in_, upper, upper, 0);
/// Predictor3: TR
generate_predictor_1!(predictor_sub3_avx2, 3, in_, upper, upper, 1);
/// Predictor4: TL
generate_predictor_1!(predictor_sub4_avx2, 4, in_, upper, upper, -1);

/// Predictor5: avg2(avg2(L, TR), T)
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn predictor_sub5_avx2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        while i + 8 <= num_pixels {
            let l = _mm256_loadu_si256(in_.add(i as usize).offset(-1) as *const __m256i);
            let t = _mm256_loadu_si256(upper.add(i as usize) as *const __m256i);
            let tr = _mm256_loadu_si256(upper.add(i as usize + 1) as *const __m256i);
            let src = _mm256_loadu_si256(in_.add(i as usize) as *const __m256i);
            let avg = average2_m256i(&l, &tr);
            let pred = average2_m256i(&avg, &t);
            let res = _mm256_sub_epi8(src, pred);
            _mm256_storeu_si256(out.add(i as usize) as *mut __m256i, res);
            i += 8;
        }
        if i != num_pixels {
            VP8LPredictorsSub_SSE[5].expect("VP8LPredictorsSub_SSE[5] must be set")(
                in_.add(i as usize),
                upper.add(i as usize),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

macro_rules! generate_predictor_2 {
    ($predictor_sub_i:ident, $idx:expr, $in_var:ident, $upper_var:ident, $a:ident, $a_offset:expr, $b:ident, $b_offset:expr) => {
        #[target_feature(enable = "avx2")]
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe fn $predictor_sub_i(
            $in_var: *const u32,
            $upper_var: *const u32,
            num_pixels: c_int,
            out: *mut u32, // WEBP_RESTRICT
        ) {
            unsafe {
                let mut i = 0;
                while i + 8 <= num_pixels {
                    let ta =
                        _mm256_loadu_si256($a.add(i as usize).offset($a_offset) as *const __m256i);
                    let tb =
                        _mm256_loadu_si256($b.add(i as usize).offset($b_offset) as *const __m256i);
                    let src = _mm256_loadu_si256($in_var.add(i as usize) as *const __m256i);
                    let pred = average2_m256i(&ta, &tb);
                    let res = _mm256_sub_epi8(src, pred);
                    _mm256_storeu_si256(out.add(i as usize) as *mut __m256i, res);
                    i += 8;
                }
                if i != num_pixels {
                    VP8LPredictorsSub_SSE[$idx].expect("VP8LPredictorsSub_SSE[$idx] must be set")(
                        $in_var.add(i as usize),
                        $upper_var.add(i as usize),
                        num_pixels - i,
                        out.add(i as usize),
                    );
                }
            }
        }
    };
}

/// Predictor6: avg(L, TL)
generate_predictor_2!(predictor_sub6_avx2, 6, in_, upper, in_, -1, upper, -1);
/// Predictor7: avg(L, T)
generate_predictor_2!(predictor_sub7_avx2, 7, in_, upper, in_, -1, upper, 0);
/// Predictor8: avg(TL, T)
generate_predictor_2!(predictor_sub8_avx2, 8, in_, upper, upper, -1, upper, 0);
/// Predictor9: average(T, TR)
generate_predictor_2!(predictor_sub9_avx2, 9, in_, upper, upper, 0, upper, 1);

/// Predictor10: avg(avg(L,TL), avg(T, TR)).
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn predictor_sub10_avx2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        while i + 8 <= num_pixels {
            let l = _mm256_loadu_si256(in_.offset(i as isize - 1) as *const __m256i);
            let src = _mm256_loadu_si256(in_.offset(i as isize) as *const __m256i);
            let tl = _mm256_loadu_si256(upper.offset(i as isize - 1) as *const __m256i);
            let t = _mm256_loadu_si256(upper.offset(i as isize) as *const __m256i);
            let tr = _mm256_loadu_si256(upper.offset(i as isize + 1) as *const __m256i);
            let avg_t_tr = average2_m256i(&t, &tr);
            let avg_l_tl = average2_m256i(&l, &tl);
            let avg = average2_m256i(&avg_t_tr, &avg_l_tl);
            let res = _mm256_sub_epi8(src, avg);
            _mm256_storeu_si256(out.add(i as usize) as *mut __m256i, res);
            i += 8;
        }
        if i != num_pixels {
            VP8LPredictorsSub_SSE[10].expect("VP8LPredictorsSub_SSE[10] must be set")(
                in_.add(i as usize),
                upper.add(i as usize),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

/// Predictor11: select.
#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn get_sum_abs_diff32_avx2(a: &__m256i, b: &__m256i) -> __m256i {
    // We can unpack with any value on the upper 32 bits, provided it's the same
    // on both operands (to that their sum of abs diff is zero). Here we use *A.
    let a_lo = _mm256_unpacklo_epi32(*a, *a);
    let b_lo = _mm256_unpacklo_epi32(*b, *a);
    let a_hi = _mm256_unpackhi_epi32(*a, *a);
    let b_hi = _mm256_unpackhi_epi32(*b, *a);
    let s_lo = _mm256_sad_epu8(a_lo, b_lo);
    let s_hi = _mm256_sad_epu8(a_hi, b_hi);
    _mm256_packs_epi32(s_lo, s_hi)
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn predictor_sub11_avx2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        while i + 8 <= num_pixels {
            let l = _mm256_loadu_si256(in_.offset(i as isize - 1) as *const __m256i);
            let t = _mm256_loadu_si256(upper.offset(i as isize) as *const __m256i);
            let tl = _mm256_loadu_si256(upper.offset(i as isize - 1) as *const __m256i);
            let src = _mm256_loadu_si256(in_.offset(i as isize) as *const __m256i);
            let pa = get_sum_abs_diff32_avx2(&t, &tl); // pa = sum |T-TL|
            let pb = get_sum_abs_diff32_avx2(&l, &tl); // pb = sum |L-TL|
            {
                let mask = _mm256_cmpgt_epi32(pb, pa);
                let a = _mm256_and_si256(mask, l);
                let b = _mm256_andnot_si256(mask, t);
                let pred = _mm256_or_si256(a, b); // pred = (L > T)? L : T
                let res = _mm256_sub_epi8(src, pred);
                _mm256_storeu_si256(out.add(i as usize) as *mut __m256i, res);
            }
            i += 8;
        }
        if i != num_pixels {
            VP8LPredictorsSub_SSE[11].expect("VP8LPredictorsSub_SSE[11] must be set")(
                in_.add(i as usize),
                upper.add(i as usize),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

/// Predictor12: ClampedSubSubtractFull.
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn predictor_sub12_avx2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        let zero = _mm256_setzero_si256();
        while i + 8 <= num_pixels {
            let src = _mm256_loadu_si256(in_.offset(i as isize) as *const __m256i);
            let l = _mm256_loadu_si256(in_.offset(i as isize - 1) as *const __m256i);
            let l_lo = _mm256_unpacklo_epi8(l, zero);
            let l_hi = _mm256_unpackhi_epi8(l, zero);
            let t = _mm256_loadu_si256(upper.offset(i as isize) as *const __m256i);
            let t_lo = _mm256_unpacklo_epi8(t, zero);
            let t_hi = _mm256_unpackhi_epi8(t, zero);
            let tl = _mm256_loadu_si256(upper.offset(i as isize - 1) as *const __m256i);
            let tl_lo = _mm256_unpacklo_epi8(tl, zero);
            let tl_hi = _mm256_unpackhi_epi8(tl, zero);
            let diff_lo = _mm256_sub_epi16(t_lo, tl_lo);
            let diff_hi = _mm256_sub_epi16(t_hi, tl_hi);
            let pred_lo = _mm256_add_epi16(l_lo, diff_lo);
            let pred_hi = _mm256_add_epi16(l_hi, diff_hi);
            let pred = _mm256_packus_epi16(pred_lo, pred_hi);
            let res = _mm256_sub_epi8(src, pred);
            _mm256_storeu_si256(out.add(i as usize) as *mut __m256i, res);
            i += 8;
        }
        if i != num_pixels {
            VP8LPredictorsSub_SSE[12].expect("VP8LPredictorsSub_SSE[12] must be set")(
                in_.add(i as usize),
                upper.add(i as usize),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

/// Predictors13: ClampedAddSubtractHalf
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn predictor_sub13_avx2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        let zero = _mm256_setzero_si256();
        while i + 8 <= num_pixels {
            let l = _mm256_loadu_si256(in_.offset(i as isize - 1) as *const __m256i);
            let src = _mm256_loadu_si256(in_.offset(i as isize) as *const __m256i);
            let t = _mm256_loadu_si256(upper.offset(i as isize) as *const __m256i);
            let tl = _mm256_loadu_si256(upper.offset(i as isize - 1) as *const __m256i);
            // lo.
            let l_lo = _mm256_unpacklo_epi8(l, zero);
            let t_lo = _mm256_unpacklo_epi8(t, zero);
            let tl_lo = _mm256_unpacklo_epi8(tl, zero);
            let sum_lo = _mm256_add_epi16(t_lo, l_lo);
            let avg_lo = _mm256_srli_epi16(sum_lo, 1);
            let a1_lo = _mm256_sub_epi16(avg_lo, tl_lo);
            let bit_fix_lo = _mm256_cmpgt_epi16(tl_lo, avg_lo);
            let a2_lo = _mm256_sub_epi16(a1_lo, bit_fix_lo);
            let a3_lo = _mm256_srai_epi16(a2_lo, 1);
            let a4_lo = _mm256_add_epi16(avg_lo, a3_lo);
            // hi.
            let l_hi = _mm256_unpackhi_epi8(l, zero);
            let t_hi = _mm256_unpackhi_epi8(t, zero);
            let tl_hi = _mm256_unpackhi_epi8(tl, zero);
            let sum_hi = _mm256_add_epi16(t_hi, l_hi);
            let avg_hi = _mm256_srli_epi16(sum_hi, 1);
            let a1_hi = _mm256_sub_epi16(avg_hi, tl_hi);
            let bit_fix_hi = _mm256_cmpgt_epi16(tl_hi, avg_hi);
            let a2_hi = _mm256_sub_epi16(a1_hi, bit_fix_hi);
            let a3_hi = _mm256_srai_epi16(a2_hi, 1);
            let a4_hi = _mm256_add_epi16(avg_hi, a3_hi);

            let pred = _mm256_packus_epi16(a4_lo, a4_hi);
            let res = _mm256_sub_epi8(src, pred);
            _mm256_storeu_si256(out.add(i as usize) as *mut __m256i, res);
            i += 8;
        }
        if i != num_pixels {
            VP8LPredictorsSub_SSE[13].expect("VP8LPredictorsSub_SSE[13] must be set")(
                in_.add(i as usize),
                upper.add(i as usize),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

//------------------------------------------------------------------------------
// Entry point

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub unsafe fn VP8LEncDspInitAVX2() {
    unsafe {
        VP8LSubtractGreenFromBlueAndRed = Some(subtract_green_from_blue_and_red_avx2);
        VP8LTransformColor = Some(transform_color_avx2);
        VP8LCollectColorBlueTransforms = Some(collect_color_blue_transforms_avx2);
        VP8LCollectColorRedTransforms = Some(collect_color_red_transforms_avx2);
        VP8LAddVector = Some(add_vector_avx2);
        VP8LAddVectorEq = Some(add_vector_eq_avx2);
        #[cfg(not(feature = "webp_have_slow_clz_ctz"))]
        {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("bmi1")
                && std::arch::is_x86_feature_detected!("bmi2")
                && std::arch::is_x86_feature_detected!("lzcnt")
            {
                VP8LCombinedShannonEntropy = Some(combined_shannon_entropy_avx2_bmi2);
            } else {
                VP8LCombinedShannonEntropy = Some(combined_shannon_entropy_avx2);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                VP8LCombinedShannonEntropy = Some(combined_shannon_entropy_avx2);
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("popcnt")
                && std::arch::is_x86_feature_detected!("bmi1")
                && std::arch::is_x86_feature_detected!("bmi2")
                && std::arch::is_x86_feature_detected!("lzcnt")
            {
                VP8LGetEntropyUnrefined = Some(get_entropy_unrefined_avx2_bmi2);
                VP8LGetCombinedEntropyUnrefined = Some(get_combined_entropy_unrefined_avx2_bmi2);
            } else {
                VP8LGetEntropyUnrefined = Some(get_entropy_unrefined_avx2);
                VP8LGetCombinedEntropyUnrefined = Some(get_combined_entropy_unrefined_avx2);
            }
        }
        VP8LVectorMismatch = Some(vector_mismatch_avx2);
        VP8LBundleColorMap = Some(bundle_color_map_avx2);

        VP8LPredictorsSub[0] = Some(predictor_sub0_avx2);
        VP8LPredictorsSub[1] = Some(predictor_sub1_avx2);
        VP8LPredictorsSub[2] = Some(predictor_sub2_avx2);
        VP8LPredictorsSub[3] = Some(predictor_sub3_avx2);
        VP8LPredictorsSub[4] = Some(predictor_sub4_avx2);
        VP8LPredictorsSub[5] = Some(predictor_sub5_avx2);
        VP8LPredictorsSub[6] = Some(predictor_sub6_avx2);
        VP8LPredictorsSub[7] = Some(predictor_sub7_avx2);
        VP8LPredictorsSub[8] = Some(predictor_sub8_avx2);
        VP8LPredictorsSub[9] = Some(predictor_sub9_avx2);
        VP8LPredictorsSub[10] = Some(predictor_sub10_avx2);
        VP8LPredictorsSub[11] = Some(predictor_sub11_avx2);
        VP8LPredictorsSub[12] = Some(predictor_sub12_avx2);
        VP8LPredictorsSub[13] = Some(predictor_sub13_avx2);
        VP8LPredictorsSub[14] = Some(predictor_sub0_avx2); // <- padding security sentinels
        VP8LPredictorsSub[15] = Some(predictor_sub0_avx2);
    }
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
pub unsafe fn VP8LEncDspInitAVX2() {}
