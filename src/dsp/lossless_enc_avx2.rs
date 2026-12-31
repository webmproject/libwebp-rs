// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! AVX2 variant of methods for lossless encoder

#![allow(edition_2024_expr_fragment_specifier)]

use crate::dsp::{
    vp8l_fast_s_log2, VP8LAddVector, VP8LAddVectorEq, VP8LBundleColorMap, VP8LBundleColorMap_SSE,
    VP8LCollectColorBlueTransforms, VP8LCollectColorBlueTransforms_SSE,
    VP8LCollectColorRedTransforms, VP8LCollectColorRedTransforms_SSE, VP8LCombinedShannonEntropy,
    VP8LMultipliers, VP8LPredictorsSub, VP8LPredictorsSub_SSE, VP8LProcessEncBlueAndRedFunc,
    VP8LSubtractGreenFromBlueAndRed, VP8LSubtractGreenFromBlueAndRed_SSE, VP8LTransformColor,
    VP8LTransformColor_SSE, VP8LVectorMismatch,
};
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
fn mk_cst_16(hi: i16, lo: i16) -> __m256i {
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
#[target_feature(enable = "avx2")]
fn combined_shannon_entropy_avx2(x: &[u32; 256], y: &[u32; 256]) -> u64 {
    let mut retval: u64 = 0;
    let mut sum_x: u32 = 0;
    let mut sum_xy: u32 = 0;
    let zero = _mm256_setzero_si256();

    for i in (0..256).step_by(32) {
        // SAFETY: `x` and `y` are `&[u32; 256]` and `i` is one of 0, 32, ..., 224.
        // - `.add(i + k)` for `k` in {0, 8, 16, 24}: `i + k <= 248`, so the result
        //   stays within the 256-element array the pointer was derived from.
        // - `_mm256_loadu_si256`: reads 32 bytes, i.e. the initialized `u32` elements
        //   `i + k..i + k + 8` with `i + k + 8 <= 256`; no alignment is required.
        let (x0, y0, x1, y1, x2, y2, x3, y3) = unsafe {
            (
                _mm256_loadu_si256(x.as_ptr().add(i).cast()),
                _mm256_loadu_si256(y.as_ptr().add(i).cast()),
                _mm256_loadu_si256(x.as_ptr().add(i + 8).cast()),
                _mm256_loadu_si256(y.as_ptr().add(i + 8).cast()),
                _mm256_loadu_si256(x.as_ptr().add(i + 16).cast()),
                _mm256_loadu_si256(y.as_ptr().add(i + 16).cast()),
                _mm256_loadu_si256(x.as_ptr().add(i + 24).cast()),
                _mm256_loadu_si256(y.as_ptr().add(i + 24).cast()),
            )
        };

        let x4 = _mm256_packs_epi16(_mm256_packs_epi32(x0, x1), _mm256_packs_epi32(x2, x3));
        let y4 = _mm256_packs_epi16(_mm256_packs_epi32(y0, y1), _mm256_packs_epi32(y2, y3));
        // Packed pixels are actually in order: ... 17 16 12 11 10 9 8 3 2 1 0
        let x5 = _mm256_permutevar8x32_epi32(x4, _mm256_set_epi32(7, 3, 6, 2, 5, 1, 4, 0));
        let y5 = _mm256_permutevar8x32_epi32(y4, _mm256_set_epi32(7, 3, 6, 2, 5, 1, 4, 0));

        let mx = _mm256_movemask_epi8(_mm256_cmpgt_epi8(x5, zero)) as u32;
        let mut my = (_mm256_movemask_epi8(_mm256_cmpgt_epi8(y5, zero)) as u32) | mx;

        while my != 0 {
            let j = BitsCtz(my);
            if ((mx >> j) & 1) != 0 {
                let x_val = x[i + j as usize];
                sum_xy = sum_xy.wrapping_add(x_val);
                retval = retval.wrapping_add(vp8l_fast_s_log2(x_val));
            }
            let xy = x[i + j as usize].wrapping_add(y[i + j as usize]);
            sum_x = sum_x.wrapping_add(xy);
            retval = retval.wrapping_add(vp8l_fast_s_log2(xy));
            my &= my - 1;
        }
    }
    vp8l_fast_s_log2(sum_x).wrapping_add(vp8l_fast_s_log2(sum_xy)).wrapping_sub(retval)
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
fn average2_m256i(a0: __m256i, a1: __m256i) -> __m256i {
    // (a + b) >> 1 = ((a + b + 1) >> 1) - ((a ^ b) & 1)
    let ones = _mm256_set1_epi8(1);
    let avg1 = _mm256_avg_epu8(a0, a1);
    let one = _mm256_and_si256(_mm256_xor_si256(a0, a1), ones);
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
            let avg = average2_m256i(l, tr);
            let pred = average2_m256i(avg, t);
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
                    let pred = average2_m256i(ta, tb);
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
            let avg_t_tr = average2_m256i(t, tr);
            let avg_l_tl = average2_m256i(l, tl);
            let avg = average2_m256i(avg_t_tr, avg_l_tl);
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
fn get_sum_abs_diff32_avx2(a: __m256i, b: __m256i) -> __m256i {
    // We can unpack with any value on the upper 32 bits, provided it's the same
    // on both operands (so that their sum of abs diff is zero). Here we use a.
    let a_lo = _mm256_unpacklo_epi32(a, a);
    let b_lo = _mm256_unpacklo_epi32(b, a);
    let a_hi = _mm256_unpackhi_epi32(a, a);
    let b_hi = _mm256_unpackhi_epi32(b, a);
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
            let pa = get_sum_abs_diff32_avx2(t, tl); // pa = sum |T-TL|
            let pb = get_sum_abs_diff32_avx2(l, tl); // pb = sum |L-TL|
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
        VP8LCombinedShannonEntropy = Some(combined_shannon_entropy_avx2);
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
