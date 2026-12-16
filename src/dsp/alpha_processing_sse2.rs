// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Utilities for processing transparent channel.

use crate::dsp::{
    cpu_has_feature, CPUFeature, WebPAlphaReplace, WebPApplyAlphaMultiply, WebPDispatchAlpha,
    WebPDispatchAlphaToGreen, WebPExtractAlpha, WebPExtractGreen, WebPHasAlpha32b, WebPHasAlpha8b,
    WebPMultARGBRow, WebPMultARGBRow_C, WebPMultRow, WebPMultRow_C, WEBP_USE_AVX2, _MM_SHUFFLE,
};
use libc::{c_char, c_int};

#[cfg(target_feature = "sse2")]
use std::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi32, _mm_cmpeq_epi8,
    _mm_loadl_epi64, _mm_loadu_si128, _mm_movemask_epi8, _mm_mulhi_epu16, _mm_mullo_epi16,
    _mm_or_si128, _mm_packs_epi32, _mm_packus_epi16, _mm_set1_epi16, _mm_set1_epi32,
    _mm_set1_epi8, _mm_set_epi16, _mm_set_epi32, _mm_setzero_si128, _mm_shufflehi_epi16,
    _mm_shufflelo_epi16, _mm_srai_epi32, _mm_srli_epi16, _mm_srli_epi32, _mm_srli_si128,
    _mm_storel_epi64, _mm_storeu_si128, _mm_unpackhi_epi16, _mm_unpackhi_epi8, _mm_unpacklo_epi16,
    _mm_unpacklo_epi64, _mm_unpacklo_epi8,
};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use std::arch::x86_64::{
    __m256i, _mm256_and_si256, _mm256_andnot_si256, _mm256_castsi256_si128, _mm256_cmpeq_epi8,
    _mm256_cvtepu8_epi32, _mm256_extracti128_si256, _mm256_inserti128_si256, _mm256_loadu_si256,
    _mm256_movemask_epi8, _mm256_or_si256, _mm256_set1_epi32, _mm256_set1_epi8,
    _mm256_storeu_si256,
};

//------------------------------------------------------------------------------

#[cfg(target_feature = "sse2")]
unsafe fn dispatch_alpha_sse2(
    mut alpha: *const u8, /* WEBP_RESTRICT */
    alpha_stride: c_int,
    width: c_int,
    height: c_int,
    mut dst: *mut u8, /* WEBP_RESTRICT */
    dst_stride: c_int,
) -> c_int {
    unsafe {
        // alpha_and stores an 'and' operation of all the alpha[] values. The final
        // value is not 0xff if any of the alpha[] is not equal to 0xff.
        let mut alpha_and: u32 = 0xff;
        let zero = _mm_setzero_si128();
        let alpha_mask = _mm_set1_epi32(0xff as c_int); // to preserve A
        let all_0xff = _mm_set1_epi8(0xffu8 as c_char);
        let mut all_alphas16 = all_0xff;
        let mut all_alphas8 = all_0xff;

        // We must be able to access 3 extra bytes after the last written byte
        // 'dst[4 * width - 4]', because we don't know if alpha is the first or the
        // last byte of the quadruplet.
        for _ in 0..height {
            let mut ptr = dst;
            let mut i = 0;
            while i + 16 <= width - 1 {
                // load 16 alpha bytes
                let a0 = _mm_loadu_si128(alpha.add(i as usize) as *const __m128i);
                let a1_lo = _mm_unpacklo_epi8(a0, zero);
                let a1_hi = _mm_unpackhi_epi8(a0, zero);
                let a2_lo_lo = _mm_unpacklo_epi16(a1_lo, zero);
                let a2_lo_hi = _mm_unpackhi_epi16(a1_lo, zero);
                let a2_hi_lo = _mm_unpacklo_epi16(a1_hi, zero);
                let a2_hi_hi = _mm_unpackhi_epi16(a1_hi, zero);
                let d0 = _mm_loadu_si128(ptr.add(0) as *const __m128i);
                let d1 = _mm_loadu_si128(ptr.add(16) as *const __m128i);
                let d2 = _mm_loadu_si128(ptr.add(32) as *const __m128i);
                let d3 = _mm_loadu_si128(ptr.add(48) as *const __m128i);
                _mm_storeu_si128(
                    ptr.add(0) as *mut __m128i,
                    _mm_or_si128(_mm_andnot_si128(alpha_mask, d0), a2_lo_lo),
                );
                _mm_storeu_si128(
                    ptr.add(16) as *mut __m128i,
                    _mm_or_si128(_mm_andnot_si128(alpha_mask, d1), a2_lo_hi),
                );
                _mm_storeu_si128(
                    ptr.add(32) as *mut __m128i,
                    _mm_or_si128(_mm_andnot_si128(alpha_mask, d2), a2_hi_lo),
                );
                _mm_storeu_si128(
                    ptr.add(48) as *mut __m128i,
                    _mm_or_si128(_mm_andnot_si128(alpha_mask, d3), a2_hi_hi),
                );
                // accumulate 16 alpha 'and' in parallel
                all_alphas16 = _mm_and_si128(all_alphas16, a0);
                ptr = ptr.add(64);
                i += 16;
            }
            if i + 8 <= width - 1 {
                // load 8 alpha bytes
                let a0 = _mm_loadl_epi64(alpha.add(i as usize) as *const __m128i);
                let a1 = _mm_unpacklo_epi8(a0, zero);
                let a2_lo = _mm_unpacklo_epi16(a1, zero);
                let a2_hi = _mm_unpackhi_epi16(a1, zero);
                let d0 = _mm_loadu_si128(ptr as *const __m128i);
                let d1 = _mm_loadu_si128(ptr.add(16) as *const __m128i);
                _mm_storeu_si128(
                    ptr as *mut __m128i,
                    _mm_or_si128(_mm_andnot_si128(alpha_mask, d0), a2_lo),
                );
                _mm_storeu_si128(
                    ptr.add(16) as *mut __m128i,
                    _mm_or_si128(_mm_andnot_si128(alpha_mask, d1), a2_hi),
                );
                // accumulate 8 alpha 'and' in parallel
                all_alphas8 = _mm_and_si128(all_alphas8, a0);
                i += 8;
            }
            while i < width {
                let alpha_value = *alpha.add(i as usize) as u32;
                *dst.add((4 * i) as usize) = alpha_value as u8;
                alpha_and &= alpha_value;
                i += 1;
            }
            alpha = alpha.offset(alpha_stride as isize);
            dst = dst.offset(dst_stride as isize);
        }
        // Combine the eight alpha 'and' into a 8-bit mask.
        alpha_and &= (_mm_movemask_epi8(_mm_cmpeq_epi8(all_alphas8, all_0xff)) & 0xff) as u32;
        (alpha_and != 0xff || _mm_movemask_epi8(_mm_cmpeq_epi8(all_alphas16, all_0xff)) != 0xffff)
            as c_int
    }
}

#[target_feature(enable = "avx2")]
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
unsafe fn dispatch_alpha_avx2(
    mut alpha: *const u8, /* WEBP_RESTRICT */
    alpha_stride: c_int,
    width: c_int,
    height: c_int,
    mut dst: *mut u8, /* WEBP_RESTRICT */
    dst_stride: c_int,
) -> c_int {
    unsafe {
        let mut alpha_and: u32 = 0xff;
        let alpha_mask = _mm256_set1_epi32(0xff);
        let all_0xff = _mm256_set1_epi8(0xffu8 as c_char);
        let mut all_alphas = all_0xff;

        for _ in 0..height {
            let mut ptr = dst;
            let mut i = 0;
            while i + 32 <= width - 1 {
                let a0 = _mm256_loadu_si256(alpha.add(i as usize) as *const __m256i);
                all_alphas = _mm256_and_si256(all_alphas, a0);
                let a_lo = _mm256_castsi256_si128(a0);
                let a_hi = _mm256_extracti128_si256(a0, 1);
                let v0 = _mm256_cvtepu8_epi32(a_lo);
                let v1 = _mm256_cvtepu8_epi32(_mm_srli_si128(a_lo, 8));
                let v2 = _mm256_cvtepu8_epi32(a_hi);
                let v3 = _mm256_cvtepu8_epi32(_mm_srli_si128(a_hi, 8));
                let d0 = _mm256_loadu_si256(ptr.add(0) as *const __m256i);
                let d1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
                let d2 = _mm256_loadu_si256(ptr.add(64) as *const __m256i);
                let d3 = _mm256_loadu_si256(ptr.add(96) as *const __m256i);
                _mm256_storeu_si256(
                    ptr.add(0) as *mut __m256i,
                    _mm256_or_si256(_mm256_andnot_si256(alpha_mask, d0), v0),
                );
                _mm256_storeu_si256(
                    ptr.add(32) as *mut __m256i,
                    _mm256_or_si256(_mm256_andnot_si256(alpha_mask, d1), v1),
                );
                _mm256_storeu_si256(
                    ptr.add(64) as *mut __m256i,
                    _mm256_or_si256(_mm256_andnot_si256(alpha_mask, d2), v2),
                );
                _mm256_storeu_si256(
                    ptr.add(96) as *mut __m256i,
                    _mm256_or_si256(_mm256_andnot_si256(alpha_mask, d3), v3),
                );
                ptr = ptr.add(128);
                i += 32;
            }
            if i + 16 <= width - 1 {
                let a_lo = _mm_loadu_si128(alpha.add(i as usize) as *const __m128i);
                let v0 = _mm256_cvtepu8_epi32(a_lo);
                let v1 = _mm256_cvtepu8_epi32(_mm_srli_si128(a_lo, 8));
                let d0 = _mm256_loadu_si256(ptr.add(0) as *const __m256i);
                let d1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
                _mm256_storeu_si256(
                    ptr.add(0) as *mut __m256i,
                    _mm256_or_si256(_mm256_andnot_si256(alpha_mask, d0), v0),
                );
                _mm256_storeu_si256(
                    ptr.add(32) as *mut __m256i,
                    _mm256_or_si256(_mm256_andnot_si256(alpha_mask, d1), v1),
                );
                all_alphas =
                    _mm256_and_si256(all_alphas, _mm256_inserti128_si256(all_0xff, a_lo, 0));
                ptr = ptr.add(64);
                i += 16;
            }
            if i + 8 <= width - 1 {
                let a_lo = _mm_loadl_epi64(alpha.add(i as usize) as *const __m128i);
                let v0 = _mm256_cvtepu8_epi32(a_lo);
                let d0 = _mm256_loadu_si256(ptr as *const __m256i);
                _mm256_storeu_si256(
                    ptr as *mut __m256i,
                    _mm256_or_si256(_mm256_andnot_si256(alpha_mask, d0), v0),
                );
                let a16 = _mm_unpacklo_epi64(a_lo, _mm256_castsi256_si128(all_0xff));
                all_alphas =
                    _mm256_and_si256(all_alphas, _mm256_inserti128_si256(all_0xff, a16, 0));
                i += 8;
            }
            while i < width {
                let alpha_value = *alpha.add(i as usize) as u32;
                *dst.add((4 * i) as usize) = alpha_value as u8;
                alpha_and &= alpha_value;
                i += 1;
            }
            alpha = alpha.offset(alpha_stride as isize);
            dst = dst.offset(dst_stride as isize);
        }
        let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(all_alphas, all_0xff)) as u32;
        (alpha_and != 0xff || mask != 0xffff_ffff) as c_int
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn dispatch_alpha_to_green_sse2(
    mut alpha: *const u8, /* WEBP_RESTRICT */
    alpha_stride: c_int,
    width: c_int,
    height: c_int,
    mut dst: *mut u32, /* WEBP_RESTRICT */
    dst_stride: c_int,
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let limit = width & !15;
        for _ in 0..height {
            let mut i = 0;
            while i < limit {
                // process 16 alpha bytes
                let a0 = _mm_loadu_si128(alpha.add(i as usize) as *const __m128i);
                let a1 = _mm_unpacklo_epi8(zero, a0); // note the 'zero' first!
                let b1 = _mm_unpackhi_epi8(zero, a0);
                let a2_lo = _mm_unpacklo_epi16(a1, zero);
                let b2_lo = _mm_unpacklo_epi16(b1, zero);
                let a2_hi = _mm_unpackhi_epi16(a1, zero);
                let b2_hi = _mm_unpackhi_epi16(b1, zero);
                _mm_storeu_si128(dst.add((i + 0) as usize) as *mut __m128i, a2_lo);
                _mm_storeu_si128(dst.add((i + 4) as usize) as *mut __m128i, a2_hi);
                _mm_storeu_si128(dst.add((i + 8) as usize) as *mut __m128i, b2_lo);
                _mm_storeu_si128(dst.add((i + 12) as usize) as *mut __m128i, b2_hi);
                i += 16;
            }
            while i < width {
                *dst.add(i as usize) = (*alpha.add(i as usize) as u32) << 8;
                i += 1;
            }
            alpha = alpha.offset(alpha_stride as isize);
            dst = dst.offset(dst_stride as isize);
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn extract_alpha_sse2(
    mut argb: *const u8, /* WEBP_RESTRICT */
    argb_stride: c_int,
    width: c_int,
    height: c_int,
    mut alpha: *mut u8, /* WEBP_RESTRICT */
    alpha_stride: c_int,
) -> c_int {
    unsafe {
        // alpha_and stores an 'and' operation of all the alpha[] values. The final
        // value is not 0xff if any of the alpha[] is not equal to 0xff.
        let mut alpha_and: u32 = 0xff;
        let a_mask = _mm_set1_epi32(0xff); // to preserve alpha
        let all_0xff = _mm_set_epi32(0, 0, !0, !0);
        let mut all_alphas = all_0xff;

        // We must be able to access 3 extra bytes after the last written byte
        // 'src[4 * width - 4]', because we don't know if alpha is the first or the
        // last byte of the quadruplet.
        let limit = (width - 1) & !7;

        for _ in 0..height {
            let mut src = argb as *const __m128i;
            let mut i = 0;
            while i < limit {
                // load 32 argb bytes
                let a0 = _mm_loadu_si128(src.offset(0));
                let a1 = _mm_loadu_si128(src.offset(1));
                let b0 = _mm_and_si128(a0, a_mask);
                let b1 = _mm_and_si128(a1, a_mask);
                let c0 = _mm_packs_epi32(b0, b1);
                let d0 = _mm_packus_epi16(c0, c0);
                // store
                _mm_storel_epi64(alpha.add(i as usize) as *mut __m128i, d0);
                // accumulate eight alpha 'and' in parallel
                all_alphas = _mm_and_si128(all_alphas, d0);
                src = src.offset(2);
                i += 8;
            }
            while i < width {
                let alpha_value = *argb.add((4 * i) as usize) as u32;
                *alpha.add(i as usize) = alpha_value as u8;
                alpha_and &= alpha_value;
                i += 1;
            }
            argb = argb.offset(argb_stride as isize);
            alpha = alpha.offset(alpha_stride as isize);
        }
        // Combine the eight alpha 'and' into a 8-bit mask.
        alpha_and &= _mm_movemask_epi8(_mm_cmpeq_epi8(all_alphas, all_0xff)) as u32;
        (alpha_and == 0xff) as c_int
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn extract_green_sse2(
    mut argb: *const u32, /* WEBP_RESTRICT */
    mut alpha: *mut u8,   /* WEBP_RESTRICT */
    size: c_int,
) {
    unsafe {
        let mut i: c_int = 0;
        let mask = _mm_set1_epi32(0xff);
        let mut src = argb as *const __m128i;

        while i + 16 <= size {
            let a0 = _mm_loadu_si128(src.offset(0));
            let a1 = _mm_loadu_si128(src.offset(1));
            let a2 = _mm_loadu_si128(src.offset(2));
            let a3 = _mm_loadu_si128(src.offset(3));
            let b0 = _mm_srli_epi32(a0, 8);
            let b1 = _mm_srli_epi32(a1, 8);
            let b2 = _mm_srli_epi32(a2, 8);
            let b3 = _mm_srli_epi32(a3, 8);
            let c0 = _mm_and_si128(b0, mask);
            let c1 = _mm_and_si128(b1, mask);
            let c2 = _mm_and_si128(b2, mask);
            let c3 = _mm_and_si128(b3, mask);
            let d0 = _mm_packs_epi32(c0, c1);
            let d1 = _mm_packs_epi32(c2, c3);
            let e = _mm_packus_epi16(d0, d1);
            // store
            _mm_storeu_si128(alpha.add(i as usize) as *mut __m128i, e);
            i += 16;
            src = src.offset(4);
        }
        if i + 8 <= size {
            let a0 = _mm_loadu_si128(src.offset(0));
            let a1 = _mm_loadu_si128(src.offset(1));
            let b0 = _mm_srli_epi32(a0, 8);
            let b1 = _mm_srli_epi32(a1, 8);
            let c0 = _mm_and_si128(b0, mask);
            let c1 = _mm_and_si128(b1, mask);
            let d = _mm_packs_epi32(c0, c1);
            let e = _mm_packus_epi16(d, d);
            _mm_storel_epi64(alpha.add(i as usize) as *mut __m128i, e);
            i += 8;
        }
        while i < size {
            *alpha.add(i as usize) = (*argb.add(i as usize) >> 8) as u8;
            i += 1;
        }
    }
}

//------------------------------------------------------------------------------
// Non-dither premultiplied modes

#[inline(always)]
fn multiplier(a: u32) -> u32 {
    a * 0x8081
}

#[inline(always)]
fn premultiply(x: u8, m: u32) -> u8 {
    ((x as u32 * m) >> 23) as u8
}

/// We use: v / 255 = (v * 0x8081) >> 23, where v = alpha * {r,g,b} is a 16bit
/// value.
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn apply_alpha<const SHUFFLE: c_int>(
    rgba: *mut u8,
    zero: &__m128i,
    mask: &__m128i,
    mult: &__m128i,
) {
    unsafe {
        let argb0 = _mm_loadu_si128(rgba.cast());
        let argb1_lo = _mm_unpacklo_epi8(argb0, *zero);
        let argb1_hi = _mm_unpackhi_epi8(argb0, *zero);
        let alpha0_lo = _mm_or_si128(argb1_lo, *mask);
        let alpha0_hi = _mm_or_si128(argb1_hi, *mask);
        let alpha1_lo = _mm_shufflelo_epi16(alpha0_lo, SHUFFLE);
        let alpha1_hi = _mm_shufflelo_epi16(alpha0_hi, SHUFFLE);
        let alpha2_lo = _mm_shufflehi_epi16(alpha1_lo, SHUFFLE);
        let alpha2_hi = _mm_shufflehi_epi16(alpha1_hi, SHUFFLE);
        // alpha2 = [ff a0 a0 a0][ff a1 a1 a1]
        let a0_lo = _mm_mullo_epi16(alpha2_lo, argb1_lo);
        let a0_hi = _mm_mullo_epi16(alpha2_hi, argb1_hi);
        let a1_lo = _mm_mulhi_epu16(a0_lo, *mult);
        let a1_hi = _mm_mulhi_epu16(a0_hi, *mult);
        let a2_lo = _mm_srli_epi16(a1_lo, 7);
        let a2_hi = _mm_srli_epi16(a1_hi, 7);
        let a3 = _mm_packus_epi16(a2_lo, a2_hi);
        _mm_storeu_si128(rgba.cast(), a3);
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn apply_alpha_multiply_sse2(
    mut rgba: *mut u8,
    alpha_first: c_int,
    w: c_int,
    mut h: c_int,
    stride: c_int,
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let mult = _mm_set1_epi16(0x8081u16 as i16);
        let mask = _mm_set_epi16(0, 0xff, 0xff, 0, 0, 0xff, 0xff, 0);
        const SPAN: c_int = 4;
        while h > 0 {
            h -= 1;
            let mut i = 0;
            if alpha_first == 0 {
                while i + SPAN <= w {
                    apply_alpha::<{ _MM_SHUFFLE(2, 3, 3, 3) }>(
                        rgba.add(4 * i as usize),
                        &zero,
                        &mask,
                        &mult,
                    );
                    i += SPAN;
                }
            } else {
                while i + SPAN <= w {
                    apply_alpha::<{ _MM_SHUFFLE(0, 0, 0, 1) }>(
                        rgba.add(4 * i as usize),
                        &zero,
                        &mask,
                        &mult,
                    );
                    i += SPAN;
                }
            }
            // Finish with left-overs.
            while i < w {
                let rgb = rgba.add(if alpha_first != 0 { 1 } else { 0 });
                let alpha = rgba.add(if alpha_first != 0 { 0 } else { 3 });
                let a = *alpha.add((4 * i) as usize) as u32;
                if a != 0xff {
                    let mult = multiplier(a);
                    *rgb.add(4 * i as usize + 0) = premultiply(*rgb.add(4 * i as usize + 0), mult);
                    *rgb.add(4 * i as usize + 1) = premultiply(*rgb.add(4 * i as usize + 1), mult);
                    *rgb.add(4 * i as usize + 2) = premultiply(*rgb.add(4 * i as usize + 2), mult);
                }
                i += 1;
            }
            rgba = rgba.offset(stride as isize);
        }
    }
}

//------------------------------------------------------------------------------
// Alpha detection

#[cfg(target_feature = "sse2")]
unsafe fn has_alpha_8b_sse2(src: *const u8, length: c_int) -> bool {
    unsafe {
        let all_0xff = _mm_set1_epi8(0xffu8 as c_char);
        let mut i = 0;
        while i + 16 <= length {
            let v = _mm_loadu_si128(src.add(i as usize) as *const __m128i);
            let bits = _mm_cmpeq_epi8(v, all_0xff);
            let mask = _mm_movemask_epi8(bits);
            if mask != 0xffff {
                return true;
            }
            i += 16;
        }
        while i < length {
            if *src.add(i as usize) != 0xff {
                return true;
            }
            i += 1;
        }
        false
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn has_alpha_32b_sse2(src: *const u8, mut length: c_int) -> bool {
    unsafe {
        let alpha_mask = _mm_set1_epi32(0xff);
        let all_0xff = _mm_set1_epi8(0xffu8 as c_char);
        // We don't know if we can access the last 3 bytes after the last alpha
        // value 'src[4 * length - 4]' (because we don't know if alpha is the first
        // or the last byte of the quadruplet). Hence the '-3' protection below.
        length = length * 4 - 3; // size in bytes
        let mut i = 0;
        while i + 64 <= length {
            let a0 = _mm_loadu_si128(src.add((i + 0) as usize) as *const __m128i);
            let a1 = _mm_loadu_si128(src.add((i + 16) as usize) as *const __m128i);
            let a2 = _mm_loadu_si128(src.add((i + 32) as usize) as *const __m128i);
            let a3 = _mm_loadu_si128(src.add((i + 48) as usize) as *const __m128i);
            let b0 = _mm_and_si128(a0, alpha_mask);
            let b1 = _mm_and_si128(a1, alpha_mask);
            let b2 = _mm_and_si128(a2, alpha_mask);
            let b3 = _mm_and_si128(a3, alpha_mask);
            let c0 = _mm_packs_epi32(b0, b1);
            let c1 = _mm_packs_epi32(b2, b3);
            let d = _mm_packus_epi16(c0, c1);
            let bits = _mm_cmpeq_epi8(d, all_0xff);
            let mask = _mm_movemask_epi8(bits);
            if mask != 0xffff {
                return true;
            }
            i += 64;
        }
        while i + 32 <= length {
            let a0 = _mm_loadu_si128(src.add((i + 0) as usize) as *const __m128i);
            let a1 = _mm_loadu_si128(src.add((i + 16) as usize) as *const __m128i);
            let b0 = _mm_and_si128(a0, alpha_mask);
            let b1 = _mm_and_si128(a1, alpha_mask);
            let c = _mm_packs_epi32(b0, b1);
            let d = _mm_packus_epi16(c, c);
            let bits = _mm_cmpeq_epi8(d, all_0xff);
            let mask = _mm_movemask_epi8(bits);
            if mask != 0xffff {
                return true;
            }
            i += 32;
        }
        while i <= length {
            if *src.add(i as usize) != 0xff {
                return true;
            }
            i += 4;
        }
        false
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn alpha_replace_sse2(src: *mut u32, length: c_int, color: u32) {
    unsafe {
        let m_color = _mm_set1_epi32(color as c_int);
        let zero = _mm_setzero_si128();
        let mut i = 0;
        while i + 8 <= length {
            let a0 = _mm_loadu_si128(src.add((i + 0) as usize) as *const __m128i);
            let a1 = _mm_loadu_si128(src.add((i + 4) as usize) as *const __m128i);
            let b0 = _mm_srai_epi32(a0, 24);
            let b1 = _mm_srai_epi32(a1, 24);
            let c0 = _mm_cmpeq_epi32(b0, zero);
            let c1 = _mm_cmpeq_epi32(b1, zero);
            let d0 = _mm_and_si128(c0, m_color);
            let d1 = _mm_and_si128(c1, m_color);
            let e0 = _mm_andnot_si128(c0, a0);
            let e1 = _mm_andnot_si128(c1, a1);
            _mm_storeu_si128(src.add((i + 0) as usize) as *mut __m128i, _mm_or_si128(d0, e0));
            _mm_storeu_si128(src.add((i + 4) as usize) as *mut __m128i, _mm_or_si128(d1, e1));
            i += 8;
        }
        while i < length {
            if (*src.add(i as usize) >> 24) == 0 {
                *src.add(i as usize) = color;
            }
            i += 1;
        }
    }
}

// -----------------------------------------------------------------------------
// Apply alpha value to rows

#[cfg(target_feature = "sse2")]
unsafe fn mult_argb_row_sse2(mut ptr: *mut u32, mut width: c_int, inverse: c_int) {
    unsafe {
        let mut x: c_int = 0;
        if inverse == 0 {
            const SPAN: c_int = 2;
            let zero = _mm_setzero_si128();
            let k128 = _mm_set1_epi16(128);
            let mult = _mm_set1_epi16(0x0101);
            let mask = _mm_set_epi16(0, 0xff, 0, 0, 0, 0xff, 0, 0);
            while x + SPAN <= width {
                // To compute 'result = (int)(a * x / 255. + .5)', we use:
                //   tmp = a * v + 128, result = (tmp * 0x0101u) >> 16
                let a0 = _mm_loadl_epi64(ptr.add(x as usize) as *const __m128i);
                let a1 = _mm_unpacklo_epi8(a0, zero);
                let a2 = _mm_or_si128(a1, mask);
                let a3 = _mm_shufflelo_epi16(a2, _MM_SHUFFLE(2, 3, 3, 3));
                let a4 = _mm_shufflehi_epi16(a3, _MM_SHUFFLE(2, 3, 3, 3));
                // here, a4 = [ff a0 a0 a0][ff a1 a1 a1]
                let a5 = _mm_mullo_epi16(a4, a1);
                let a6 = _mm_add_epi16(a5, k128);
                let a7 = _mm_mulhi_epu16(a6, mult);
                let a10 = _mm_packus_epi16(a7, zero);
                _mm_storel_epi64(ptr.add(x as usize) as *mut __m128i, a10);
                x += SPAN;
            }
        }
        width -= x;
        if width > 0 {
            WebPMultARGBRow_C(ptr.add(x as usize), width, inverse);
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn mult_row_sse2(
    mut ptr: *mut u8,     /* WEBP_RESTRICT */
    mut alpha: *const u8, /* WEBP_RESTRICT */
    mut width: c_int,
    inverse: c_int,
) {
    unsafe {
        let mut x: c_int = 0;
        if inverse == 0 {
            let zero = _mm_setzero_si128();
            let k128 = _mm_set1_epi16(128);
            let mult = _mm_set1_epi16(0x0101);
            while x + 8 <= width {
                let v0 = _mm_loadl_epi64(ptr.add(x as usize) as *const __m128i);
                let a0 = _mm_loadl_epi64(alpha.add(x as usize) as *const __m128i);
                let v1 = _mm_unpacklo_epi8(v0, zero);
                let a1 = _mm_unpacklo_epi8(a0, zero);
                let v2 = _mm_mullo_epi16(v1, a1);
                let v3 = _mm_add_epi16(v2, k128);
                let v4 = _mm_mulhi_epu16(v3, mult);
                let v5 = _mm_packus_epi16(v4, zero);
                _mm_storel_epi64(ptr.add(x as usize) as *mut __m128i, v5);
                x += 8;
            }
        }
        width -= x;
        if width > 0 {
            WebPMultRow_C(ptr.add(x as usize), alpha.add(x as usize), width, inverse);
        }
    }
}

//------------------------------------------------------------------------------
// Entry point

#[cfg(target_feature = "sse2")]
pub unsafe fn WebPInitAlphaProcessingSSE2() {
    unsafe {
        WebPMultARGBRow = Some(mult_argb_row_sse2);
        WebPMultRow = Some(mult_row_sse2);
        WebPApplyAlphaMultiply = Some(apply_alpha_multiply_sse2);
        #[cfg(target_arch = "x86_64")]
        if WEBP_USE_AVX2 && cpu_has_feature(CPUFeature::Avx2) {
            WebPDispatchAlpha = Some(dispatch_alpha_avx2);
        } else {
            WebPDispatchAlpha = Some(dispatch_alpha_sse2);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            WebPDispatchAlpha = Some(dispatch_alpha_sse2);
        }
        WebPDispatchAlphaToGreen = Some(dispatch_alpha_to_green_sse2);
        WebPExtractAlpha = Some(extract_alpha_sse2);
        WebPExtractGreen = Some(extract_green_sse2);

        WebPHasAlpha8b = Some(has_alpha_8b_sse2);
        WebPHasAlpha32b = Some(has_alpha_32b_sse2);
        WebPAlphaReplace = Some(alpha_replace_sse2);
    }
}

#[cfg(not(target_feature = "sse2"))]
pub fn WebPInitAlphaProcessingSSE2() {}

#[cfg(test)]
#[cfg(target_feature = "sse2")]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_extract_alpha_sse2() -> Result<()> {
        let width = 32;
        let height = 2;
        let argb_stride = width * 4;
        let alpha_stride = width;
        let mut argb = vec![0u8; (height * argb_stride) as usize];
        let mut alpha = vec![0u8; (height * alpha_stride) as usize];

        // Fill with some data.
        // ExtractAlpha extracts from byte 0.
        for i in 0..width * height {
            let offset = (i * 4) as usize;
            argb[offset] = 0x80; // Alpha
            argb[offset + 1] = 0x11;
            argb[offset + 2] = 0x22;
            argb[offset + 3] = 0x33;
        }

        let ret = unsafe {
            extract_alpha_sse2(
                argb.as_ptr(),
                argb_stride,
                width,
                height,
                alpha.as_mut_ptr(),
                alpha_stride,
            )
        };

        verify_eq!(ret, 0)?; // Not opaque (0x80 != 0xFF)
        for i in 0..width * height {
            verify_eq!(alpha[i as usize], 0x80)?;
        }

        // Test Opaque
        for i in 0..width * height {
            argb[(i * 4) as usize] = 0xFF;
        }
        let ret = unsafe {
            extract_alpha_sse2(
                argb.as_ptr(),
                argb_stride,
                width,
                height,
                alpha.as_mut_ptr(),
                alpha_stride,
            )
        };
        verify_eq!(ret, 1)?; // Opaque
        for i in 0..width * height {
            verify_eq!(alpha[i as usize], 0xFF)?;
        }

        Ok(())
    }

    #[gtest]
    fn test_dispatch_alpha_sse2() -> Result<()> {
        let width = 32;
        let height = 1;
        let alpha_stride = width;
        let dst_stride = width * 4;
        let mut alpha = vec![0u8; (height * alpha_stride) as usize];
        let mut dst = vec![0u8; (height * dst_stride) as usize];

        for i in 0..width {
            alpha[i as usize] = i as u8;
        }
        // Preset dst to verify we only touch alpha (byte 0)
        for i in 0..width * 4 {
            dst[i as usize] = 0xAA;
        }

        unsafe {
            dispatch_alpha_sse2(
                alpha.as_ptr(),
                alpha_stride,
                width,
                height,
                dst.as_mut_ptr(),
                dst_stride,
            );
        }

        for i in 0..width {
            let idx = (i * 4) as usize;
            verify_eq!(dst[idx], i as u8)?;
            verify_eq!(dst[idx + 1], 0xAA)?;
            verify_eq!(dst[idx + 2], 0xAA)?;
            verify_eq!(dst[idx + 3], 0xAA)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_has_alpha_8b_sse2() -> Result<()> {
        let len = 100;
        let mut alpha = vec![0xFFu8; len];
        unsafe {
            verify_eq!(has_alpha_8b_sse2(alpha.as_ptr(), len as i32), false)?;
        }
        alpha[50] = 0xFE;
        unsafe {
            verify_eq!(has_alpha_8b_sse2(alpha.as_ptr(), len as i32), true)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_has_alpha_32b_sse2() -> Result<()> {
        let width = 32;
        let mut data = vec![0u8; width * 4];
        // Fill with opaque alpha at byte 0
        for i in 0..width {
            data[i * 4] = 0xFF;
            data[i * 4 + 1] = 0x11;
            data[i * 4 + 2] = 0x22;
            data[i * 4 + 3] = 0x33;
        }

        unsafe {
            verify_eq!(has_alpha_32b_sse2(data.as_ptr(), width as i32), false)?;
        }
        data[4 * 10] = 0xFE;
        unsafe {
            verify_eq!(has_alpha_32b_sse2(data.as_ptr(), width as i32), true)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_alpha_replace_sse2() -> Result<()> {
        let width = 32;
        let mut data = vec![0u32; width];
        // Code checks for alpha at byte 3 being 0.
        // 0x00RRGGBB has 0 alpha at MSB.
        // 0xFFRRGGBB has 0xFF alpha at MSB.

        for i in 0..width {
            data[i] = 0xFF000000 | (i as u32);
        }
        data[5] = 0x00112233; // Alpha 0

        let color = 0xFF998877;

        unsafe {
            alpha_replace_sse2(data.as_mut_ptr(), width as i32, color);
        }

        verify_eq!(data[0], 0xFF000000)?;
        verify_eq!(data[5], color)?;
        verify_eq!(data[6], 0xFF000000 | 6)?;

        Ok(())
    }

    #[gtest]
    fn test_dispatch_alpha_to_green_sse2() -> Result<()> {
        let width = 32;
        let height = 1;
        let alpha_stride = width;
        let dst_stride = width * 4; // Stride in bytes

        let mut alpha = vec![0u8; (height * alpha_stride) as usize];
        let mut dst = vec![0u32; (height * width) as usize]; // width u32s

        for i in 0..width {
            alpha[i as usize] = i as u8;
        }
        // Fill dst
        for i in 0..width {
            dst[i as usize] = 0xFF0000FF;
        }

        unsafe {
            dispatch_alpha_to_green_sse2(
                alpha.as_ptr(),
                alpha_stride,
                width,
                height,
                dst.as_mut_ptr(),
                dst_stride as i32,
            );
        }

        for i in 0..width {
            let expected = (i as u32) << 8;
            verify_eq!(dst[i as usize], expected)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_extract_green_sse2() -> Result<()> {
        let width = 32;
        let mut argb = vec![0u32; width];
        let mut alpha = vec![0u8; width];

        for i in 0..width {
            argb[i] = 0xFF000000 | ((i as u32) << 8) | 0xAA;
        }

        unsafe {
            extract_green_sse2(argb.as_ptr(), alpha.as_mut_ptr(), width as i32);
        }

        for i in 0..width {
            verify_eq!(alpha[i], i as u8)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_mult_argb_row_sse2() -> Result<()> {
        let width = 32;
        let mut data = vec![0u32; width];
        for i in 0..width {
            if i % 3 == 0 {
                data[i] = 0xFFFFFFFF;
            } else if i % 3 == 1 {
                data[i] = 0x00FFFFFF; // Alpha 0
            } else {
                data[i] = 0x80202020; // Alpha 128, RGB 32
            }
        }

        unsafe {
            mult_argb_row_sse2(data.as_mut_ptr(), width as i32, 0);
        }

        verify_eq!(data[0], 0xFFFFFFFF)?;
        verify_eq!(data[1], 0x00000000)?;
        verify_eq!(data[2], 0x80101010)?;

        Ok(())
    }

    #[gtest]
    fn test_mult_row_sse2() -> Result<()> {
        let width = 32;
        let mut ptr = vec![0u8; width];
        let mut alpha = vec![0u8; width];
        for i in 0..width {
            ptr[i] = 100;
            alpha[i] = if i % 2 == 0 { 128 } else { 0 }; // 0 or ~0.5
        }

        unsafe {
            mult_row_sse2(ptr.as_mut_ptr(), alpha.as_ptr(), width as i32, 0);
        }

        for i in 0..width {
            if i % 2 == 0 {
                // 100 * 128 / 255 approx 50.
                verify_eq!(ptr[i], 50)?;
            } else {
                verify_eq!(ptr[i], 0)?;
            }
        }
        Ok(())
    }

    #[gtest]
    fn test_apply_alpha_multiply_sse2() -> Result<()> {
        let width = 32;
        let height = 1;
        let stride = width * 4;

        // Case alpha_first = 0 (RGBA)
        let mut rgba = vec![0u8; stride];
        for i in 0..width {
            let idx = i * 4;
            rgba[idx] = 100;
            rgba[idx + 1] = 100;
            rgba[idx + 2] = 100;
            rgba[idx + 3] = 128; // Alpha
        }

        unsafe {
            apply_alpha_multiply_sse2(
                rgba.as_mut_ptr(),
                0,
                width as i32,
                height as i32,
                stride as i32,
            );
        }

        for i in 0..width {
            let idx = i * 4;
            // 100 * 128 / 255 = 50
            verify_eq!(rgba[idx], 50)?;
            verify_eq!(rgba[idx + 1], 50)?;
            verify_eq!(rgba[idx + 2], 50)?;
            verify_eq!(rgba[idx + 3], 128)?; // Alpha unchanged
        }
        Ok(())
    }

    #[gtest]
    fn test_init_alpha_processing_sse2() -> Result<()> {
        unsafe {
            WebPExtractAlpha = None;
            WebPInitAlphaProcessingSSE2();
            verify_true!((*&raw const WebPExtractAlpha).is_some())?;
            verify_true!((*&raw const WebPDispatchAlpha).is_some())?;
        }
        Ok(())
    }
}
