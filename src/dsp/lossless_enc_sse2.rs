// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE2 variant of methods for lossless encoder

#![allow(edition_2024_expr_fragment_specifier)]

#[cfg(target_feature = "sse2")]
use crate::dsp::{
    vp8l_fast_s_log2, VP8LAddVector, VP8LAddVectorEq, VP8LAddVectorEqFunc, VP8LAddVectorFunc,
    VP8LBundleColorMap, VP8LBundleColorMapFunc, VP8LBundleColorMap_C, VP8LBundleColorMap_SSE,
    VP8LCollectColorBlueTransforms, VP8LCollectColorBlueTransformsFunc,
    VP8LCollectColorBlueTransforms_C, VP8LCollectColorBlueTransforms_SSE,
    VP8LCollectColorRedTransforms, VP8LCollectColorRedTransformsFunc,
    VP8LCollectColorRedTransforms_C, VP8LCollectColorRedTransforms_SSE, VP8LCombinedShannonEntropy,
    VP8LCombinedShannonEntropyFunc, VP8LMultipliers, VP8LPredictorAddSubFunc, VP8LPredictorsSub,
    VP8LPredictorsSub_C, VP8LPredictorsSub_SSE, VP8LProcessEncBlueAndRedFunc,
    VP8LSubtractGreenFromBlueAndRed, VP8LSubtractGreenFromBlueAndRed_C,
    VP8LSubtractGreenFromBlueAndRed_SSE, VP8LTransformColor, VP8LTransformColorFunc,
    VP8LTransformColor_C, VP8LTransformColor_SSE, VP8LVectorMismatch, VP8LVectorMismatchFunc,
    _MM_SHUFFLE,
};
#[cfg(target_feature = "sse2")]
use crate::utils::BitsCtz;
#[cfg(target_feature = "sse2")]
use crate::webp::format_constants::ARGB_BLACK;
#[cfg(target_feature = "sse2")]
use libc::{c_int, memcpy};
#[cfg(target_feature = "sse2")]
use std::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_add_epi32, _mm_add_epi8, _mm_and_si128, _mm_andnot_si128,
    _mm_avg_epu8, _mm_cmpeq_epi32, _mm_cmpgt_epi16, _mm_cmpgt_epi32, _mm_cmpgt_epi8,
    _mm_loadl_epi64, _mm_loadu_si128, _mm_movemask_epi8, _mm_mulhi_epi16, _mm_mullo_epi16,
    _mm_or_si128, _mm_packs_epi16, _mm_packs_epi32, _mm_packus_epi16, _mm_sad_epu8, _mm_set1_epi16,
    _mm_set1_epi32, _mm_set1_epi8, _mm_set_epi64x, _mm_setzero_si128, _mm_shufflehi_epi16,
    _mm_shufflelo_epi16, _mm_slli_epi16, _mm_slli_epi64, _mm_srai_epi16, _mm_srli_epi16,
    _mm_srli_epi32, _mm_storel_epi64, _mm_storeu_si128, _mm_sub_epi16, _mm_sub_epi8,
    _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpackhi_epi8, _mm_unpacklo_epi16,
    _mm_unpacklo_epi32, _mm_unpacklo_epi8, _mm_xor_si128,
};
#[cfg(target_feature = "sse2")]
use std::ptr;

/// For sign-extended multiplying constants, pre-shifted by 5:
#[inline(always)]
#[cfg(target_feature = "sse2")]
fn cst_5b(x: u16) -> i16 {
    ((x << 8) as i16) >> 5
}

//------------------------------------------------------------------------------
/// Subtract-Green Transform
#[cfg(target_feature = "sse2")]
unsafe fn subtract_green_from_blue_and_red_sse2(argb_data: *mut u32, num_pixels: c_int) {
    unsafe {
        let mut i = 0;
        while i + 4 <= num_pixels {
            let in_ = _mm_loadu_si128(argb_data.add(i as usize).cast()); // argb
            let a = _mm_srli_epi16(in_, 8); // 0 a 0 g
            let b = _mm_shufflelo_epi16(a, _MM_SHUFFLE(2, 2, 0, 0));
            let c = _mm_shufflehi_epi16(b, _MM_SHUFFLE(2, 2, 0, 0)); // 0g0g
            let out = _mm_sub_epi8(in_, c);
            _mm_storeu_si128(argb_data.add(i as usize).cast(), out);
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

#[inline]
#[cfg(target_feature = "sse2")]
#[target_feature(enable = "sse2")]
fn mk_cst_16(hi: i16, lo: i16) -> __m128i {
    _mm_set1_epi32((((hi as u32) << 16) | ((lo as u32) & 0xffff)) as c_int)
}

#[cfg(target_feature = "sse2")]
unsafe fn transform_color_sse2(
    m: *const VP8LMultipliers, // WEBP_RESTRICT
    argb_data: *mut u32,       // WEBP_RESTRICT
    num_pixels: c_int,
) {
    unsafe {
        let mults_rb =
            mk_cst_16(cst_5b((*m).green_to_red as u16), cst_5b((*m).green_to_blue as u16));
        let mults_b2 = mk_cst_16(cst_5b((*m).red_to_blue as u16), 0);
        let mask_ag = _mm_set1_epi32(0xff00ff00u32 as c_int); // alpha-green masks
        let mask_rb = _mm_set1_epi32(0x00ff00ff); // red-blue masks
        let mut i = 0;
        while i + 4 <= num_pixels {
            let in_ = _mm_loadu_si128(argb_data.add(i as usize).cast()); // argb
            let a = _mm_and_si128(in_, mask_ag); // a   0   g   0
            let b = _mm_shufflelo_epi16(a, _MM_SHUFFLE(2, 2, 0, 0));
            let c = _mm_shufflehi_epi16(b, _MM_SHUFFLE(2, 2, 0, 0)); // g0g0
            let d = _mm_mulhi_epi16(c, mults_rb); // x dr  x db1
            let e = _mm_slli_epi16(in_, 8); // r 0   b   0
            let f = _mm_mulhi_epi16(e, mults_b2); // x db2 0   0
            let g = _mm_srli_epi32(f, 16); // 0 0   x db2
            let h = _mm_add_epi8(g, d); // x dr  x  db
            let i_ = _mm_and_si128(h, mask_rb); // 0 dr  0  db
            let out = _mm_sub_epi8(in_, i_);
            _mm_storeu_si128(argb_data.add(i as usize).cast(), out);
            i += 4;
        }
        // fallthrough and finish off with plain-C
        if i != num_pixels {
            VP8LTransformColor_C(m, argb_data.add(i as usize), num_pixels - i);
        }
    }
}

//------------------------------------------------------------------------------
#[cfg(target_feature = "sse2")]
const SPAN: usize = 8;
#[cfg(target_feature = "sse2")]
unsafe fn collect_color_blue_transforms_sse2(
    argb: *const u32, // WEBP_RESTRICT
    stride: c_int,
    tile_width: c_int,
    tile_height: c_int,
    green_to_blue: c_int,
    red_to_blue: c_int,
    histo: *mut u32,
) {
    unsafe {
        let mults_r = mk_cst_16(cst_5b(red_to_blue as u16), 0);
        let mults_g = mk_cst_16(0, cst_5b(green_to_blue as u16));
        let mask_g = _mm_set1_epi32(0x00ff00); // green mask
        let mask_b = _mm_set1_epi32(0x0000ff); // blue mask
        for y in 0..tile_height {
            let src = argb.offset(y as isize * stride as isize);
            for x in (0..=(tile_width - SPAN as c_int)).step_by(SPAN) {
                let mut values = [0u16; SPAN];
                let in0 = _mm_loadu_si128(src.add(x as usize + 0).cast());
                let in1 = _mm_loadu_si128(src.add(x as usize + SPAN / 2).cast());
                let a0 = _mm_slli_epi16(in0, 8); // r 0  | b 0
                let a1 = _mm_slli_epi16(in1, 8);
                let b0 = _mm_and_si128(in0, mask_g); // 0 0  | g 0
                let b1 = _mm_and_si128(in1, mask_g);
                let c0 = _mm_mulhi_epi16(a0, mults_r); // x db | 0 0
                let c1 = _mm_mulhi_epi16(a1, mults_r);
                let d0 = _mm_mulhi_epi16(b0, mults_g); // 0 0  | x db
                let d1 = _mm_mulhi_epi16(b1, mults_g);
                let e0 = _mm_sub_epi8(in0, d0); // x x  | x b'
                let e1 = _mm_sub_epi8(in1, d1);
                let f0 = _mm_srli_epi32(c0, 16); // 0 0  | x db
                let f1 = _mm_srli_epi32(c1, 16);
                let g0 = _mm_sub_epi8(e0, f0); // 0 0  | x b'
                let g1 = _mm_sub_epi8(e1, f1);
                let h0 = _mm_and_si128(g0, mask_b); // 0 0  | 0 b
                let h1 = _mm_and_si128(g1, mask_b);
                let i_val = _mm_packs_epi32(h0, h1); // 0 b' | 0 b'
                _mm_storeu_si128(values.as_mut_ptr().cast(), i_val);
                for i in 0..SPAN {
                    *histo.add(values[i] as usize) += 1;
                }
            }
        }
        {
            let left_over = tile_width & (SPAN as c_int - 1);
            if left_over > 0 {
                VP8LCollectColorBlueTransforms_C(
                    argb.offset(tile_width as isize - left_over as isize),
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

#[cfg(target_feature = "sse2")]
unsafe fn collect_color_red_transforms_sse2(
    argb: *const u32, // WEBP_RESTRICT
    stride: c_int,
    tile_width: c_int,
    tile_height: c_int,
    green_to_red: c_int,
    histo: *mut u32,
) {
    unsafe {
        let mults_g = mk_cst_16(0, cst_5b(green_to_red as u16));
        let mask_g = _mm_set1_epi32(0x00ff00); // green mask
        let mask = _mm_set1_epi32(0xff);

        for y in 0..tile_height {
            let src = argb.offset(y as isize * stride as isize);
            for x in (0..=(tile_width - SPAN as c_int)).step_by(SPAN) {
                let mut values = [0u16; SPAN];
                let in0 = _mm_loadu_si128(src.add(x as usize + 0).cast());
                let in1 = _mm_loadu_si128(src.add(x as usize + SPAN / 2).cast());
                let a0 = _mm_and_si128(in0, mask_g); // 0 0  | g 0
                let a1 = _mm_and_si128(in1, mask_g);
                let b0 = _mm_srli_epi32(in0, 16); // 0 0  | x r
                let b1 = _mm_srli_epi32(in1, 16);
                let c0 = _mm_mulhi_epi16(a0, mults_g); // 0 0  | x dr
                let c1 = _mm_mulhi_epi16(a1, mults_g);
                let e0 = _mm_sub_epi8(b0, c0); // x x  | x r'
                let e1 = _mm_sub_epi8(b1, c1);
                let f0 = _mm_and_si128(e0, mask); // 0 0  | 0 r'
                let f1 = _mm_and_si128(e1, mask);
                let i_val = _mm_packs_epi32(f0, f1);
                _mm_storeu_si128(values.as_mut_ptr().cast(), i_val);
                for i in 0..SPAN {
                    *histo.add(values[i] as usize) += 1;
                }
            }
        }
        {
            let left_over = tile_width & (SPAN as c_int - 1);
            if left_over > 0 {
                VP8LCollectColorRedTransforms_C(
                    argb.offset(tile_width as isize - left_over as isize),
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

/// Note we are adding uint32_t's as *signed* int32's (using _mm_add_epi32). But
/// that's ok since the histogram values are less than 1<<28 (max picture size).
#[cfg(target_feature = "sse2")]
unsafe fn add_vector_sse2(
    a: *const u32, // WEBP_RESTRICT
    b: *const u32, // WEBP_RESTRICT
    out: *mut u32, // WEBP_RESTRICT
    mut size: c_int,
) {
    unsafe {
        let mut i = 0;
        let aligned_size = size & !15;
        // Size is, at minimum, NUM_DISTANCE_CODES (40) and may be as large as
        // NUM_LITERAL_CODES (256) + NUM_LENGTH_CODES (24) + (0 or a non-zero power of
        // 2). See the usage in VP8LHistogramAdd().
        debug_assert!(size >= 16);
        debug_assert!(size % 2 == 0);

        loop {
            let a0 = _mm_loadu_si128(a.add(i as usize + 0).cast());
            let a1 = _mm_loadu_si128(a.add(i as usize + 4).cast());
            let a2 = _mm_loadu_si128(a.add(i as usize + 8).cast());
            let a3 = _mm_loadu_si128(a.add(i as usize + 12).cast());
            let b0 = _mm_loadu_si128(b.add(i as usize + 0).cast());
            let b1 = _mm_loadu_si128(b.add(i as usize + 4).cast());
            let b2 = _mm_loadu_si128(b.add(i as usize + 8).cast());
            let b3 = _mm_loadu_si128(b.add(i as usize + 12).cast());
            _mm_storeu_si128(out.add(i as usize + 0).cast(), _mm_add_epi32(a0, b0));
            _mm_storeu_si128(out.add(i as usize + 4).cast(), _mm_add_epi32(a1, b1));
            _mm_storeu_si128(out.add(i as usize + 8).cast(), _mm_add_epi32(a2, b2));
            _mm_storeu_si128(out.add(i as usize + 12).cast(), _mm_add_epi32(a3, b3));
            i += 16;
            if i == aligned_size {
                break;
            }
        }

        if (size & 8) != 0 {
            let a0 = _mm_loadu_si128(a.add(i as usize + 0).cast());
            let a1 = _mm_loadu_si128(a.add(i as usize + 4).cast());
            let b0 = _mm_loadu_si128(b.add(i as usize + 0).cast());
            let b1 = _mm_loadu_si128(b.add(i as usize + 4).cast());
            _mm_storeu_si128(out.add(i as usize + 0).cast(), _mm_add_epi32(a0, b0));
            _mm_storeu_si128(out.add(i as usize + 4).cast(), _mm_add_epi32(a1, b1));
            i += 8;
        }

        size &= 7;
        if size == 4 {
            let a0 = _mm_loadu_si128(a.add(i as usize).cast());
            let b0 = _mm_loadu_si128(b.add(i as usize).cast());
            _mm_storeu_si128(out.add(i as usize).cast(), _mm_add_epi32(a0, b0));
        } else if size == 2 {
            let a0 = _mm_loadl_epi64(a.add(i as usize).cast());
            let b0 = _mm_loadl_epi64(b.add(i as usize).cast());
            _mm_storel_epi64(out.add(i as usize).cast(), _mm_add_epi32(a0, b0));
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn add_vector_eq_sse2(
    a: *const u32, // WEBP_RESTRICT
    out: *mut u32, // WEBP_RESTRICT
    mut size: c_int,
) {
    unsafe {
        let mut i = 0;
        let aligned_size = size & !15;
        // Size is, at minimum, NUM_DISTANCE_CODES (40) and may be as large as
        // NUM_LITERAL_CODES (256) + NUM_LENGTH_CODES (24) + (0 or a non-zero power of
        // 2). See the usage in VP8LHistogramAdd().
        debug_assert!(size >= 16);
        debug_assert!(size % 2 == 0);

        loop {
            let a0 = _mm_loadu_si128(a.add(i as usize + 0).cast());
            let a1 = _mm_loadu_si128(a.add(i as usize + 4).cast());
            let a2 = _mm_loadu_si128(a.add(i as usize + 8).cast());
            let a3 = _mm_loadu_si128(a.add(i as usize + 12).cast());
            let b0 = _mm_loadu_si128(out.add(i as usize + 0).cast());
            let b1 = _mm_loadu_si128(out.add(i as usize + 4).cast());
            let b2 = _mm_loadu_si128(out.add(i as usize + 8).cast());
            let b3 = _mm_loadu_si128(out.add(i as usize + 12).cast());
            _mm_storeu_si128(out.add(i as usize + 0).cast(), _mm_add_epi32(a0, b0));
            _mm_storeu_si128(out.add(i as usize + 4).cast(), _mm_add_epi32(a1, b1));
            _mm_storeu_si128(out.add(i as usize + 8).cast(), _mm_add_epi32(a2, b2));
            _mm_storeu_si128(out.add(i as usize + 12).cast(), _mm_add_epi32(a3, b3));
            i += 16;
            if i == aligned_size {
                break;
            }
        }

        if (size & 8) != 0 {
            let a0 = _mm_loadu_si128(a.add(i as usize + 0).cast());
            let a1 = _mm_loadu_si128(a.add(i as usize + 4).cast());
            let b0 = _mm_loadu_si128(out.add(i as usize + 0).cast());
            let b1 = _mm_loadu_si128(out.add(i as usize + 4).cast());
            _mm_storeu_si128(out.add(i as usize + 0).cast(), _mm_add_epi32(a0, b0));
            _mm_storeu_si128(out.add(i as usize + 4).cast(), _mm_add_epi32(a1, b1));
            i += 8;
        }

        size &= 7;
        if size == 4 {
            let a0 = _mm_loadu_si128(a.add(i as usize).cast());
            let b0 = _mm_loadu_si128(out.add(i as usize).cast());
            _mm_storeu_si128(out.add(i as usize).cast(), _mm_add_epi32(a0, b0));
        } else if size == 2 {
            let a0 = _mm_loadl_epi64(a.add(i as usize).cast());
            let b0 = _mm_loadl_epi64(out.add(i as usize).cast());
            _mm_storel_epi64(out.add(i as usize).cast(), _mm_add_epi32(a0, b0));
        }
    }
}

//------------------------------------------------------------------------------
// Entropy

#[cfg(all(target_feature = "sse2", not(feature = "webp_have_slow_clz_ctz")))]
#[target_feature(enable = "sse2")]
fn combined_shannon_entropy_sse2(x: &[u32; 256], y: &[u32; 256]) -> u64 {
    let mut retval: u64 = 0;
    let mut sum_x: u32 = 0;
    let mut sum_xy: u32 = 0;
    let zero = _mm_setzero_si128();

    for i in (0..256).step_by(16) {
        // SAFETY: `x` and `y` are `&[u32; 256]` and `i` is one of 0, 16, ..., 240.
        // - `.add(i + k)` for `k` in {0, 4, 8, 12}: `i + k <= 252`, so the result
        //   stays within the 256-element array the pointer was derived from.
        // - `_mm_loadu_si128`: reads 16 bytes, i.e. the initialized `u32` elements
        //   `i + k..i + k + 4` with `i + k + 4 <= 256`; no alignment is required.
        let (x0, y0, x1, y1, x2, y2, x3, y3) = unsafe {
            (
                _mm_loadu_si128(x.as_ptr().add(i).cast()),
                _mm_loadu_si128(y.as_ptr().add(i).cast()),
                _mm_loadu_si128(x.as_ptr().add(i + 4).cast()),
                _mm_loadu_si128(y.as_ptr().add(i + 4).cast()),
                _mm_loadu_si128(x.as_ptr().add(i + 8).cast()),
                _mm_loadu_si128(y.as_ptr().add(i + 8).cast()),
                _mm_loadu_si128(x.as_ptr().add(i + 12).cast()),
                _mm_loadu_si128(y.as_ptr().add(i + 12).cast()),
            )
        };
        let x4 = _mm_packs_epi16(_mm_packs_epi32(x0, x1), _mm_packs_epi32(x2, x3));
        let y4 = _mm_packs_epi16(_mm_packs_epi32(y0, y1), _mm_packs_epi32(y2, y3));
        let mx = _mm_movemask_epi8(_mm_cmpgt_epi8(x4, zero));
        let mut my = _mm_movemask_epi8(_mm_cmpgt_epi8(y4, zero)) | mx;
        while my != 0 {
            let j = BitsCtz(my as u32);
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

#[cfg(target_feature = "sse2")]
unsafe fn vector_mismatch_sse2(array1: *const u32, array2: *const u32, length: c_int) -> c_int {
    unsafe {
        let mut match_len = 0;

        if length >= 12 {
            let mut a0 = _mm_loadu_si128(array1.add(0).cast());
            let mut a1 = _mm_loadu_si128(array2.add(0).cast());
            match_len = 0;
            loop {
                // Loop unrolling and early load both provide a speedup of 10% for the
                // current function. Also, max_limit can be MAX_LENGTH=4096 at most.
                let cmp_a = _mm_cmpeq_epi32(a0, a1);
                let b0 = _mm_loadu_si128(array1.add(match_len as usize + 4).cast());
                let b1 = _mm_loadu_si128(array2.add(match_len as usize + 4).cast());
                if _mm_movemask_epi8(cmp_a) != 0xffff {
                    break;
                }
                match_len += 4;

                {
                    let cmp_b = _mm_cmpeq_epi32(b0, b1);
                    a0 = _mm_loadu_si128(array1.add(match_len as usize + 4).cast());
                    a1 = _mm_loadu_si128(array2.add(match_len as usize + 4).cast());
                    if _mm_movemask_epi8(cmp_b) != 0xffff {
                        break;
                    }
                    match_len += 4;
                }
                if match_len + 12 > length {
                    break;
                }
            }
        } else {
            match_len = 0;
            // Unroll the potential first two loops.
            if length >= 4
                && _mm_movemask_epi8(_mm_cmpeq_epi32(
                    _mm_loadu_si128(array1.add(0).cast()),
                    _mm_loadu_si128(array2.add(0).cast()),
                )) == 0xffff
            {
                match_len = 4;
                if length >= 8
                    && _mm_movemask_epi8(_mm_cmpeq_epi32(
                        _mm_loadu_si128(array1.add(4).cast()),
                        _mm_loadu_si128(array2.add(4).cast()),
                    )) == 0xffff
                {
                    match_len = 8;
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
#[cfg(target_feature = "sse2")]
unsafe fn bundle_color_map_sse2(
    row: *const u8, // WEBP_RESTRICT
    width: c_int,
    xbits: c_int,
    mut dst: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut x = 0;
        debug_assert!(xbits >= 0 && xbits <= 3);
        match xbits {
            0 => {
                let ff = _mm_set1_epi16(0xff00_u16 as i16);
                let zero = _mm_setzero_si128();
                // Store 0xff000000 | (row[x] << 8).
                while x + 16 <= width as usize {
                    let in_ = _mm_loadu_si128(row.add(x as usize).cast());
                    let in_lo = _mm_unpacklo_epi8(zero, in_);
                    let dst0 = _mm_unpacklo_epi16(in_lo, ff);
                    let dst1 = _mm_unpackhi_epi16(in_lo, ff);
                    let in_hi = _mm_unpackhi_epi8(zero, in_);
                    let dst2 = _mm_unpacklo_epi16(in_hi, ff);
                    let dst3 = _mm_unpackhi_epi16(in_hi, ff);
                    _mm_storeu_si128(dst.add(0).cast(), dst0);
                    _mm_storeu_si128(dst.add(4).cast(), dst1);
                    _mm_storeu_si128(dst.add(8).cast(), dst2);
                    _mm_storeu_si128(dst.add(12).cast(), dst3);
                    x += 16;
                    dst = dst.add(16);
                }
            }
            1 => {
                let ff = _mm_set1_epi16(0xff00_u16 as i16);
                let mul = _mm_set1_epi16(0x110);
                while x + 16 <= width as usize {
                    // 0a0b | (where a/b are 4 bits).
                    let in_ = _mm_loadu_si128(row.add(x as usize).cast());
                    let tmp = _mm_mullo_epi16(in_, mul); // aba0
                    let pack = _mm_and_si128(tmp, ff); // ab00
                    let dst0 = _mm_unpacklo_epi16(pack, ff);
                    let dst1 = _mm_unpackhi_epi16(pack, ff);
                    _mm_storeu_si128(dst.add(0).cast(), dst0);
                    _mm_storeu_si128(dst.add(4).cast(), dst1);
                    x += 16;
                    dst = dst.add(8);
                }
            }
            2 => {
                let mask_or = _mm_set1_epi32(0xff000000_u32 as i32);
                let mul_cst = _mm_set1_epi16(0x0104);
                let mask_mul = _mm_set1_epi16(0x0f00);
                while x + 16 <= width as usize {
                    // 000a000b000c000d | (where a/b/c/d are 2 bits).
                    let in_ = _mm_loadu_si128(row.add(x as usize).cast());
                    let mul = _mm_mullo_epi16(in_, mul_cst); // 00ab00b000cd00d0
                    let tmp = _mm_and_si128(mul, mask_mul); // 00ab000000cd0000
                    let shift = _mm_srli_epi32(tmp, 12); // 00000000ab000000
                    let pack = _mm_or_si128(shift, tmp); // 00000000abcd0000
                                                         // Convert to 0xff00**00.
                    let res = _mm_or_si128(pack, mask_or);
                    _mm_storeu_si128(dst.cast(), res);
                    x += 16;
                    dst = dst.add(4);
                }
            }
            _ => {
                debug_assert!(xbits == 3);
                while x + 16 <= width as usize {
                    // 0000000a00000000b... | (where a/b are 1 bit).
                    let in_ = _mm_loadu_si128(row.add(x as usize).cast());
                    let shift = _mm_slli_epi64(in_, 7);
                    let move_ = _mm_movemask_epi8(shift) as u32;
                    *dst.add(0) = 0xff000000 | ((move_ & 0xff) << 8);
                    *dst.add(1) = 0xff000000 | (move_ & 0xff00);
                    x += 16;
                    dst = dst.add(2);
                }
            }
        }
        if x != width as usize {
            VP8LBundleColorMap_C(row.add(x), width - x as i32, xbits, dst);
        }
    }
}

//------------------------------------------------------------------------------
// Batch version of Predictor Transform subtraction

#[inline]
#[cfg(target_feature = "sse2")]
#[target_feature(enable = "sse2")]
fn average2_m128i(a0: __m128i, a1: __m128i) -> __m128i {
    // (a + b) >> 1 = ((a + b + 1) >> 1) - ((a ^ b) & 1)
    let ones = _mm_set1_epi8(1);
    let avg1 = _mm_avg_epu8(a0, a1);
    let one = _mm_and_si128(_mm_xor_si128(a0, a1), ones);
    _mm_sub_epi8(avg1, one)
}

/// Predictor0: ARGB_BLACK.
#[cfg(target_feature = "sse2")]
unsafe fn predictor_sub0_sse2(
    in_: *const u32,
    _upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        let black = _mm_set1_epi32(ARGB_BLACK as i32);
        while i + 4 <= num_pixels {
            let src = _mm_loadu_si128(in_.add(i as usize).cast());
            let res = _mm_sub_epi8(src, black);
            _mm_storeu_si128(out.add(i as usize).cast(), res);
            i += 4;
        }
        if i != num_pixels {
            VP8LPredictorsSub_C[0].expect("VP8LPredictorsSub_C[0] must be set")(
                in_.add(i as usize),
                ptr::null(),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}
//
macro_rules! generate_predictor_1 {
    ($name:ident, $idx:expr, $offset:expr) => {
        #[cfg(target_feature = "sse2")]
        unsafe fn $name(
            in_: *const u32,
            upper: *const u32,
            num_pixels: c_int,
            out: *mut u32, // WEBP_RESTRICT
        ) {
            unsafe {
                let mut i = 0;
                while i + 4 <= num_pixels {
                    let src = _mm_loadu_si128(in_.add(i as usize).cast());
                    let pred = _mm_loadu_si128(if $idx == 1 {
                        in_.offset(i as isize + $offset).cast()
                    } else {
                        upper.offset(i as isize + $offset).cast()
                    });
                    let res = _mm_sub_epi8(src, pred);
                    _mm_storeu_si128(out.add(i as usize).cast(), res);
                    i += 4;
                }
                if i != num_pixels {
                    VP8LPredictorsSub_C[$idx].expect("VP8LPredictorsSub_C[$idx] must be set")(
                        in_.add(i as usize),
                        if $idx == 1 { ptr::null() } else { upper.add(i as usize) },
                        num_pixels - i,
                        out.add(i as usize),
                    );
                }
            }
        }
    };
}

generate_predictor_1!(predictor_sub1_sse2, 1, -1); // Predictor1: L
generate_predictor_1!(predictor_sub2_sse2, 2, 0); // Predictor2: T
generate_predictor_1!(predictor_sub3_sse2, 3, 1); // Predictor3: TR
generate_predictor_1!(predictor_sub4_sse2, 4, -1); // Predictor4: TL

/// Predictor5: avg2(avg2(L, TR), T)
#[cfg(target_feature = "sse2")]
unsafe fn predictor_sub5_sse2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        while i + 4 <= num_pixels {
            let l = _mm_loadu_si128(in_.offset(i as isize - 1).cast());
            let t = _mm_loadu_si128(upper.add(i as usize).cast());
            let tr = _mm_loadu_si128(upper.add(i as usize + 1).cast());
            let src = _mm_loadu_si128(in_.add(i as usize).cast());
            let avg = average2_m128i(l, tr);
            let pred = average2_m128i(avg, t);
            let res = _mm_sub_epi8(src, pred);
            _mm_storeu_si128(out.add(i as usize).cast(), res);
            i += 4;
        }
        if i != num_pixels {
            VP8LPredictorsSub_C[5].expect("VP8LPredictorsSub_C[5] must be set")(
                in_.add(i as usize),
                upper.add(i as usize),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

macro_rules! generate_predictor_2 {
    ($name:ident, $idx:expr, $offset_a:expr, $offset_b:expr, $src_a:ident, $src_b:ident) => {
        #[cfg(target_feature = "sse2")]
        unsafe fn $name(
            in_: *const u32,
            upper: *const u32,
            num_pixels: c_int,
            out: *mut u32, // WEBP_RESTRICT
        ) {
            unsafe {
                let mut i = 0;
                while i + 4 <= num_pixels {
                    let ta = _mm_loadu_si128(if stringify!($src_a) == "in_" {
                        in_.offset(i as isize + $offset_a).cast()
                    } else {
                        upper.offset(i as isize + $offset_a).cast()
                    });
                    let tb = _mm_loadu_si128(if stringify!($src_b) == "in_" {
                        in_.offset(i as isize + $offset_b).cast()
                    } else {
                        upper.offset(i as isize + $offset_b).cast()
                    });
                    let src = _mm_loadu_si128(in_.add(i as usize).cast());
                    let pred = average2_m128i(ta, tb);
                    let res = _mm_sub_epi8(src, pred);
                    _mm_storeu_si128(out.add(i as usize).cast(), res);
                    i += 4;
                }
                if i != num_pixels {
                    VP8LPredictorsSub_C[$idx].expect("VP8LPredictorsSub_C[$idx] must be set")(
                        in_.add(i as usize),
                        upper.add(i as usize),
                        num_pixels - i,
                        out.add(i as usize),
                    );
                }
            }
        }
    };
}

generate_predictor_2!(predictor_sub6_sse2, 6, -1, -1, in_, upper); // Predictor6: avg(L, TL)
generate_predictor_2!(predictor_sub7_sse2, 7, -1, 0, in_, upper); // Predictor7: avg(L, T)
generate_predictor_2!(predictor_sub8_sse2, 8, -1, 0, upper, upper); // Predictor8: avg(TL, T)
generate_predictor_2!(predictor_sub9_sse2, 9, 0, 1, upper, upper); // Predictor9: average(T, TR)

/// Predictor10: avg(avg(L,TL), avg(T, TR)).
#[cfg(target_feature = "sse2")]
unsafe fn predictor_sub10_sse2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        while i + 4 <= num_pixels {
            let l = _mm_loadu_si128(in_.offset(i as isize - 1).cast());
            let src = _mm_loadu_si128(in_.add(i as usize).cast());
            let tl = _mm_loadu_si128(upper.offset(i as isize - 1).cast());
            let t = _mm_loadu_si128(upper.add(i as usize).cast());
            let tr = _mm_loadu_si128(upper.add(i as usize + 1).cast());
            let avg_ttr = average2_m128i(t, tr);
            let avg_ltl = average2_m128i(l, tl);
            let avg = average2_m128i(avg_ttr, avg_ltl);

            let res = _mm_sub_epi8(src, avg);
            _mm_storeu_si128(out.add(i as usize).cast(), res);
            i += 4;
        }
        if i != num_pixels {
            VP8LPredictorsSub_C[10].expect("VP8LPredictorsSub_C[10] must be set")(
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
#[cfg(target_feature = "sse2")]
#[target_feature(enable = "sse2")]
fn get_sum_abs_diff32_sse2(a: __m128i, b: __m128i) -> __m128i {
    // We can unpack with any value on the upper 32 bits, provided it's the same
    // on both operands (so that their sum of abs diff is zero). Here we use a.
    let a_lo = _mm_unpacklo_epi32(a, a);
    let b_lo = _mm_unpacklo_epi32(b, a);
    let a_hi = _mm_unpackhi_epi32(a, a);
    let b_hi = _mm_unpackhi_epi32(b, a);
    let s_lo = _mm_sad_epu8(a_lo, b_lo);
    let s_hi = _mm_sad_epu8(a_hi, b_hi);
    _mm_packs_epi32(s_lo, s_hi)
}

#[cfg(target_feature = "sse2")]
unsafe fn predictor_sub11_sse2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        while i + 4 <= num_pixels {
            let l = _mm_loadu_si128(in_.offset(i as isize - 1).cast());
            let t = _mm_loadu_si128(upper.add(i as usize).cast());
            let tl = _mm_loadu_si128(upper.offset(i as isize - 1).cast());
            let src = _mm_loadu_si128(in_.add(i as usize).cast());
            let pa = get_sum_abs_diff32_sse2(t, tl); // pa = sum |T-TL|
            let pb = get_sum_abs_diff32_sse2(l, tl); // pb = sum |L-TL|

            {
                let mask = _mm_cmpgt_epi32(pb, pa);
                let a = _mm_and_si128(mask, l);
                let b = _mm_andnot_si128(mask, t);
                let pred = _mm_or_si128(a, b); // pred = (L > T)? L : T
                let res = _mm_sub_epi8(src, pred);
                _mm_storeu_si128(out.add(i as usize).cast(), res);
            }
            i += 4;
        }
        if i != num_pixels {
            VP8LPredictorsSub_C[11].expect("VP8LPredictorsSub_C[11] must be set")(
                in_.add(i as usize),
                upper.add(i as usize),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

/// Predictor12: ClampedSubSubtractFull.
#[cfg(target_feature = "sse2")]
unsafe fn predictor_sub12_sse2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        let zero = _mm_setzero_si128();
        while i + 4 <= num_pixels {
            let src = _mm_loadu_si128(in_.add(i as usize).cast());
            let l = _mm_loadu_si128(in_.offset(i as isize - 1).cast());
            let l_lo = _mm_unpacklo_epi8(l, zero);
            let l_hi = _mm_unpackhi_epi8(l, zero);
            let t = _mm_loadu_si128(upper.add(i as usize).cast());
            let t_lo = _mm_unpacklo_epi8(t, zero);
            let t_hi = _mm_unpackhi_epi8(t, zero);
            let tl = _mm_loadu_si128(upper.offset(i as isize - 1).cast());
            let tl_lo = _mm_unpacklo_epi8(tl, zero);
            let tl_hi = _mm_unpackhi_epi8(tl, zero);
            let diff_lo = _mm_sub_epi16(t_lo, tl_lo);
            let diff_hi = _mm_sub_epi16(t_hi, tl_hi);
            let pred_lo = _mm_add_epi16(l_lo, diff_lo);
            let pred_hi = _mm_add_epi16(l_hi, diff_hi);
            let pred = _mm_packus_epi16(pred_lo, pred_hi);
            let res = _mm_sub_epi8(src, pred);
            _mm_storeu_si128(out.add(i as usize).cast(), res);
            i += 4;
        }
        if i != num_pixels {
            VP8LPredictorsSub_C[12].expect("VP8LPredictorsSub_C[12] must be set")(
                in_.add(i as usize),
                upper.add(i as usize),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

/// Predictors13: ClampedAddSubtractHalf
#[cfg(target_feature = "sse2")]
unsafe fn predictor_sub13_sse2(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        let zero = _mm_setzero_si128();
        while i + 4 <= num_pixels {
            let l = _mm_loadu_si128(in_.offset(i as isize - 1).cast());
            let src = _mm_loadu_si128(in_.add(i as usize).cast());
            let t = _mm_loadu_si128(upper.add(i as usize).cast());
            let tl = _mm_loadu_si128(upper.offset(i as isize - 1).cast());
            // lo.
            let a4_lo = {
                let l_lo = _mm_unpacklo_epi8(l, zero);
                let t_lo = _mm_unpacklo_epi8(t, zero);
                let tl_lo = _mm_unpacklo_epi8(tl, zero);
                let sum_lo = _mm_add_epi16(t_lo, l_lo);
                let avg_lo = _mm_srli_epi16(sum_lo, 1);
                let a1_lo = _mm_sub_epi16(avg_lo, tl_lo);
                let bit_fix_lo = _mm_cmpgt_epi16(tl_lo, avg_lo);
                let a2_lo = _mm_sub_epi16(a1_lo, bit_fix_lo);
                let a3_lo = _mm_srai_epi16(a2_lo, 1);
                _mm_add_epi16(avg_lo, a3_lo)
            };
            // hi.
            let a4_hi = {
                let l_hi = _mm_unpackhi_epi8(l, zero);
                let t_hi = _mm_unpackhi_epi8(t, zero);
                let tl_hi = _mm_unpackhi_epi8(tl, zero);
                let sum_hi = _mm_add_epi16(t_hi, l_hi);
                let avg_hi = _mm_srli_epi16(sum_hi, 1);
                let a1_hi = _mm_sub_epi16(avg_hi, tl_hi);
                let bit_fix_hi = _mm_cmpgt_epi16(tl_hi, avg_hi);
                let a2_hi = _mm_sub_epi16(a1_hi, bit_fix_hi);
                let a3_hi = _mm_srai_epi16(a2_hi, 1);
                _mm_add_epi16(avg_hi, a3_hi)
            };
            {
                let pred = _mm_packus_epi16(a4_lo, a4_hi);
                let res = _mm_sub_epi8(src, pred);
                _mm_storeu_si128(out.add(i as usize).cast(), res);
            }
            i += 4;
        }
        if i != num_pixels {
            VP8LPredictorsSub_C[13].expect("VP8LPredictorsSub_C[13] must be set")(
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

#[cfg(target_feature = "sse2")]
pub unsafe fn VP8LEncDspInitSSE2() {
    unsafe {
        // SSE exports for AVX and above.
        VP8LSubtractGreenFromBlueAndRed_SSE = Some(subtract_green_from_blue_and_red_sse2);
        VP8LTransformColor_SSE = Some(transform_color_sse2);
        VP8LCollectColorBlueTransforms_SSE = Some(collect_color_blue_transforms_sse2);
        VP8LCollectColorRedTransforms_SSE = Some(collect_color_red_transforms_sse2);
        VP8LBundleColorMap_SSE = Some(bundle_color_map_sse2);

        VP8LSubtractGreenFromBlueAndRed = VP8LSubtractGreenFromBlueAndRed_SSE;
        VP8LTransformColor = VP8LTransformColor_SSE;
        VP8LCollectColorBlueTransforms = VP8LCollectColorBlueTransforms_SSE;
        VP8LCollectColorRedTransforms = VP8LCollectColorRedTransforms_SSE;
        VP8LAddVector = Some(add_vector_sse2);
        VP8LAddVectorEq = Some(add_vector_eq_sse2);
        #[cfg(not(feature = "webp_have_slow_clz_ctz"))]
        {
            VP8LCombinedShannonEntropy = Some(combined_shannon_entropy_sse2);
        }
        VP8LVectorMismatch = Some(vector_mismatch_sse2);
        VP8LBundleColorMap = VP8LBundleColorMap_SSE;

        // SSE exports for AVX and above.
        let vp8l_predictors_sub_sse: &mut [crate::dsp::VP8LPredictorAddSubFunc] =
            &mut *&raw mut VP8LPredictorsSub_SSE;
        vp8l_predictors_sub_sse[0] = Some(predictor_sub0_sse2);
        vp8l_predictors_sub_sse[1] = Some(predictor_sub1_sse2);
        vp8l_predictors_sub_sse[2] = Some(predictor_sub2_sse2);
        vp8l_predictors_sub_sse[3] = Some(predictor_sub3_sse2);
        vp8l_predictors_sub_sse[4] = Some(predictor_sub4_sse2);
        vp8l_predictors_sub_sse[5] = Some(predictor_sub5_sse2);
        vp8l_predictors_sub_sse[6] = Some(predictor_sub6_sse2);
        vp8l_predictors_sub_sse[7] = Some(predictor_sub7_sse2);
        vp8l_predictors_sub_sse[8] = Some(predictor_sub8_sse2);
        vp8l_predictors_sub_sse[9] = Some(predictor_sub9_sse2);
        vp8l_predictors_sub_sse[10] = Some(predictor_sub10_sse2);
        vp8l_predictors_sub_sse[11] = Some(predictor_sub11_sse2);
        vp8l_predictors_sub_sse[12] = Some(predictor_sub12_sse2);
        vp8l_predictors_sub_sse[13] = Some(predictor_sub13_sse2);
        // padding security sentinels
        vp8l_predictors_sub_sse[14] = Some(predictor_sub0_sse2);
        vp8l_predictors_sub_sse[15] = Some(predictor_sub0_sse2);

        VP8LPredictorsSub = (*&raw const VP8LPredictorsSub_SSE).clone();
    }
}

#[cfg(not(target_feature = "sse2"))]
pub unsafe fn VP8LEncDspInitSSE2() {}
