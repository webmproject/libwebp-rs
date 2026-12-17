// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! AVX2 speed-critical functions for Sharp YUV.

#![allow(edition_2024_expr_fragment_specifier)]

use crate::SharpYuvDsp;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::{
    gamma_tables, sharp_yuv_clip16, sharp_yuv_convert_component, sharp_yuv_rgb_to_gray,
    SharpYuvGammaToLinear, SharpYuvLinearToGamma, SharpYuvTransferFunctionType,
    SHARPYUV_GAMMA_TO_LINEAR_BITS, SHARPYUV_GAMMA_TO_LINEAR_TAB_BITS, SHARPYUV_YUV_FIX,
};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use libc::{c_int, c_void};
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Clamps 16x (resp. 8x) int16 lanes to [0, max].
#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn clip16_avx2(v: __m256i, max: __m256i) -> __m256i {
    _mm256_max_epi16(_mm256_min_epi16(v, max), _mm256_setzero_si256())
}

#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn clip16_128_avx2(v: __m128i, max: __m128i) -> __m128i {
    _mm_max_epi16(_mm_min_epi16(v, max), _mm_setzero_si128())
}

/// Widens 8x int16 lanes into low/high 4x32 halves (sign-extending).
#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn widen_lo_hi16_to32_avx2(v: __m128i, lo: &mut __m128i, hi: &mut __m128i) {
    *lo = _mm_cvtepi16_epi32(v);
    *hi = _mm_cvtepi16_epi32(_mm_srli_si128(v, 8));
}

// e0 = (9*a0+3*a1+3*b0+b1+8)>>4, e1 symmetric.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! sharp_filter933_avx2 {
    ($add:ident, $srai:ident, $a0:expr, $a1:expr, $b0:expr, $b1:expr, $cst8:expr, $e0_out:ident, $e1_out:ident) => {
        let a0b1 = $add($a0, $b1);
        let a1b0 = $add($a1, $b0);
        let a0a1b0b1 = $add(a0b1, a1b0);
        let a0a1b0b1_8 = $add(a0a1b0b1, $cst8);
        let a0b1_2 = $add(a0b1, a0b1);
        let a1b0_2 = $add(a1b0, a1b0);
        let c0_ = $srai($add(a0b1_2, a0a1b0b1_8), 3);
        let c1_ = $srai($add(a1b0_2, a0a1b0b1_8), 3);
        let d0_ = $add(c1_, $a0);
        let d1_ = $add(c0_, $a1);
        $e0_out = $srai(d0_, 1);
        $e1_out = $srai(d1_, 1);
    };
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn sharp_yuv_update_y_avx2(
    ref_: *const u16,
    src: *const u16,
    dst: *mut u16,
    len: c_int,
    bit_depth: c_int,
) -> u64 {
    unsafe {
        let max_y = (1 << bit_depth) - 1;
        let mut i = 0;
        let max = _mm256_set1_epi16(max_y as i16);
        let one = _mm256_set1_epi16(1);
        let mut sum = _mm256_setzero_si256();
        let mut diff;

        while i + 16 <= len {
            let a = _mm256_loadu_si256(ref_.add(i as usize).cast());
            let b = _mm256_loadu_si256(src.add(i as usize).cast());
            let c = _mm256_loadu_si256(dst.add(i as usize).cast());
            let d = _mm256_sub_epi16(a, b); // diff_y
            let f = _mm256_add_epi16(c, d); // new_y
            let abs_d = _mm256_abs_epi16(d); // abs(diff_y)
            let i_ = _mm256_madd_epi16(abs_d, one); // 32-bit pairs
            _mm256_storeu_si256(dst.add(i as usize).cast(), clip16_avx2(f, max));
            sum = _mm256_add_epi32(sum, i_);
            i += 16;
        }
        {
            let mut tmp = [0u32; 8];
            _mm256_storeu_si256(tmp.as_mut_ptr().cast(), sum);
            diff = tmp[0] as u64
                + tmp[1] as u64
                + tmp[2] as u64
                + tmp[3] as u64
                + tmp[4] as u64
                + tmp[5] as u64
                + tmp[6] as u64
                + tmp[7] as u64;
        }
        while i < len {
            let diff_y = *ref_.add(i as usize) as c_int - *src.add(i as usize) as c_int;
            let new_y = *dst.add(i as usize) as c_int + diff_y;
            *dst.add(i as usize) = sharp_yuv_clip16(new_y, max_y);
            diff += diff_y.abs() as u64;
            i += 1;
        }
        diff
    }
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn sharp_yuv_update_rgb_avx2(ref_: *const i16, src: *const i16, dst: *mut i16, len: c_int) {
    unsafe {
        let mut i = 0;
        while i + 16 <= len {
            let a = _mm256_loadu_si256(ref_.add(i as usize).cast());
            let b = _mm256_loadu_si256(src.add(i as usize).cast());
            let c = _mm256_loadu_si256(dst.add(i as usize).cast());
            let d = _mm256_sub_epi16(a, b); // diff_uv
            let e = _mm256_add_epi16(c, d); // new_uv
            _mm256_storeu_si256(dst.add(i as usize).cast(), e);
            i += 16;
        }
        while i < len {
            let diff_uv = *ref_.add(i as usize) as c_int - *src.add(i as usize) as c_int;
            *dst.add(i as usize) = (*dst.add(i as usize)).wrapping_add(diff_uv as i16);
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn sharp_yuv_filter_row16_avx2(
    a: *const i16,
    b: *const i16,
    len: c_int,
    best_y: *const u16,
    out: *mut u16,
    bit_depth: c_int,
) {
    unsafe {
        let max_y = (1 << bit_depth) - 1;
        let mut i = 0;
        let cst8 = _mm256_set1_epi16(8);
        let max = _mm256_set1_epi16(max_y as i16);
        while i + 16 <= len {
            let a0 = _mm256_loadu_si256(a.add(i as usize + 0).cast());
            let a1 = _mm256_loadu_si256(a.add(i as usize + 1).cast());
            let b0 = _mm256_loadu_si256(b.add(i as usize + 0).cast());
            let b1 = _mm256_loadu_si256(b.add(i as usize + 1).cast());
            let e0;
            let e1;
            sharp_filter933_avx2!(
                _mm256_add_epi16,
                _mm256_srai_epi16,
                a0,
                a1,
                b0,
                b1,
                cst8,
                e0,
                e1
            );
            let lo = _mm256_unpacklo_epi16(e0, e1);
            let hi = _mm256_unpackhi_epi16(e0, e1);
            // unpacklo/hi interleave within 128-bit lanes; permute to restore the
            // sequential (i, i+8) ordering matching best_y/out layout.
            let f0 = _mm256_permute2x128_si256(lo, hi, 0x20);
            let f1 = _mm256_permute2x128_si256(lo, hi, 0x31);
            let g0 = _mm256_loadu_si256(best_y.add(2 * i as usize + 0).cast());
            let g1 = _mm256_loadu_si256(best_y.add(2 * i as usize + 16).cast());
            _mm256_storeu_si256(
                out.add(2 * i as usize + 0).cast(),
                clip16_avx2(_mm256_add_epi16(g0, f0), max),
            );
            _mm256_storeu_si256(
                out.add(2 * i as usize + 16).cast(),
                clip16_avx2(_mm256_add_epi16(g1, f1), max),
            );
            i += 16;
        }
        while i < len {
            let v0 = (*a.add(i as usize + 0) as c_int * 9
                + *a.add(i as usize + 1) as c_int * 3
                + *b.add(i as usize + 0) as c_int * 3
                + *b.add(i as usize + 1) as c_int
                + 8)
                >> 4;
            let v1 = (*a.add(i as usize + 1) as c_int * 9
                + *a.add(i as usize + 0) as c_int * 3
                + *b.add(i as usize + 1) as c_int * 3
                + *b.add(i as usize + 0) as c_int
                + 8)
                >> 4;
            *out.add(2 * i as usize + 0) =
                sharp_yuv_clip16(*best_y.add(2 * i as usize + 0) as c_int + v0, max_y);
            *out.add(2 * i as usize + 1) =
                sharp_yuv_clip16(*best_y.add(2 * i as usize + 1) as c_int + v1, max_y);
            i += 1;
        }
    }
}

// SharpYuvFilterRow16_AVX2's intermediate sums (e.g. a0a1b0b1_8) can exceed
// int16 range once bit_depth > 10 (chroma deltas get large enough that
// 2*(A+B) overflows signed 16 bits and wraps). This variant does the same
// computation in 32-bit lanes to stay safe, matching
// SharpYuvFilterRow32_SSE2/NEON.
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn sharp_yuv_filter_row32_avx2(
    a: *const i16,
    b: *const i16,
    len: c_int,
    best_y: *const u16,
    out: *mut u16,
    bit_depth: c_int,
) {
    unsafe {
        let max_y = (1 << bit_depth) - 1;
        let mut i = 0;
        let cst8 = _mm256_set1_epi32(8);
        let max = _mm_set1_epi16(max_y as i16);
        while i + 8 <= len {
            let a0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(a.add(i as usize + 0).cast()));
            let a1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(a.add(i as usize + 1).cast()));
            let b0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(b.add(i as usize + 0).cast()));
            let b1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(b.add(i as usize + 1).cast()));
            let e0;
            let e1;
            sharp_filter933_avx2!(
                _mm256_add_epi32,
                _mm256_srai_epi32,
                a0,
                a1,
                b0,
                b1,
                cst8,
                e0,
                e1
            );
            // Split into 128-bit halves and interleave/pack each independently (pure
            // SSE-style ops): avoids AVX2's cross-128-lane pack/unpack pitfalls.
            let e0_lo = _mm256_castsi256_si128(e0);
            let e0_hi = _mm256_extracti128_si256(e0, 1);
            let e1_lo = _mm256_castsi256_si128(e1);
            let e1_hi = _mm256_extracti128_si256(e1, 1);
            let out_lo =
                _mm_packs_epi32(_mm_unpacklo_epi32(e0_lo, e1_lo), _mm_unpackhi_epi32(e0_lo, e1_lo));
            let out_hi =
                _mm_packs_epi32(_mm_unpacklo_epi32(e0_hi, e1_hi), _mm_unpackhi_epi32(e0_hi, e1_hi));
            let g_lo = _mm_loadu_si128(best_y.add(2 * i as usize + 0).cast());
            let g_hi = _mm_loadu_si128(best_y.add(2 * i as usize + 8).cast());
            _mm_storeu_si128(
                out.add(2 * i as usize + 0).cast(),
                clip16_128_avx2(_mm_add_epi16(g_lo, out_lo), max),
            );
            _mm_storeu_si128(
                out.add(2 * i as usize + 8).cast(),
                clip16_128_avx2(_mm_add_epi16(g_hi, out_hi), max),
            );
            i += 8;
        }
        while i < len {
            let a0b1 = *a.add(i as usize + 0) as c_int + *b.add(i as usize + 1) as c_int;
            let a1b0 = *a.add(i as usize + 1) as c_int + *b.add(i as usize + 0) as c_int;
            let a0a1b0b1 = a0b1 + a1b0 + 8;
            let v0 = (8 * *a.add(i as usize + 0) as c_int + 2 * a1b0 + a0a1b0b1) >> 4;
            let v1 = (8 * *a.add(i as usize + 1) as c_int + 2 * a0b1 + a0a1b0b1) >> 4;
            *out.add(2 * i as usize + 0) =
                sharp_yuv_clip16(*best_y.add(2 * i as usize + 0) as c_int + v0, max_y);
            *out.add(2 * i as usize + 1) =
                sharp_yuv_clip16(*best_y.add(2 * i as usize + 1) as c_int + v1, max_y);
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn sharp_yuv_filter_row_avx2(
    a: *const i16,
    b: *const i16,
    len: c_int,
    best_y: *const u16,
    out: *mut u16,
    bit_depth: c_int,
) {
    unsafe {
        if bit_depth <= 10 {
            sharp_yuv_filter_row16_avx2(a, b, len, best_y, out, bit_depth);
        } else {
            sharp_yuv_filter_row32_avx2(a, b, len, best_y, out, bit_depth);
        }
    }
}

//------------------------------------------------------------------------------
// Final W/RGB -> YUV reconstruction. Must stay numerically equivalent to
// RGBToYUVComponent() in sharpyuv.c, including its int64_t precision.

/// Arithmetic right shift by a runtime amount n (1 <= n <= 63): AVX2 has no
/// psraq, so build it from the logical shift plus a sign-extended top.
#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn sra64_avx2(a: __m256i, n: c_int) -> __m256i {
    let cnt = _mm_cvtsi32_si128(n);
    let cnt2 = _mm_cvtsi32_si128(64 - n);
    let sign = _mm256_cmpgt_epi64(_mm256_setzero_si256(), a);
    let shifted = _mm256_srl_epi64(a, cnt);
    let topbits = _mm256_sll_epi64(sign, cnt2);
    _mm256_or_si256(shifted, topbits)
}

/// Truncating (non-saturating) narrow of 8x int32 lanes to 8x int16: matches
/// a plain C (int16_t)/(uint16_t) cast, unlike _mm256_packs/packus_epi32.
#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn truncate_narrow32_to16_avx2(v: __m256i) -> __m128i {
    let masked = _mm256_and_si256(v, _mm256_set1_epi32(0xffff));
    let packed = _mm256_packus_epi32(masked, masked);
    let lo = _mm256_castsi256_si128(packed);
    let hi = _mm256_extracti128_si256(packed, 1);
    _mm_unpacklo_epi64(lo, hi)
}

/// Narrow 4x64-bit lanes (2 groups of 2, from the mul_epi32 lane layout) to
/// 4x32-bit, keeping only the low 32 bits of each 64-bit lane.
#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn narrow64_to32_avx2(v: __m256i) -> __m128i {
    let shuffled = _mm256_shuffle_epi32(v, 0b10_00_10_00); // _MM_SHUFFLE(2, 0, 2, 0)
    let lo = _mm256_castsi256_si128(shuffled);
    let hi = _mm256_extracti128_si256(shuffled, 1);
    _mm_unpacklo_epi64(lo, hi)
}

/// round((R*coeffs[0] + G*coeffs[1] + B*coeffs[2] + bias) >> shift) for 4
/// lanes, in exact 64-bit precision (matches the int64_t path in
/// RGBToYUVComponent / RGBToGray).
#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn convert4_avx2(
    r: __m128i,
    g: __m128i,
    b: __m128i,
    coeffs: *const c_int,
    bias: __m256i,
    shift: c_int,
) -> __m128i {
    unsafe {
        let r64 = _mm256_cvtepi32_epi64(r);
        let g64 = _mm256_cvtepi32_epi64(g);
        let b64 = _mm256_cvtepi32_epi64(b);
        let mut acc = _mm256_add_epi64(
            bias,
            _mm256_mul_epi32(r64, _mm256_set1_epi64x(*coeffs.add(0) as i64)),
        );
        acc =
            _mm256_add_epi64(acc, _mm256_mul_epi32(g64, _mm256_set1_epi64x(*coeffs.add(1) as i64)));
        acc =
            _mm256_add_epi64(acc, _mm256_mul_epi32(b64, _mm256_set1_epi64x(*coeffs.add(2) as i64)));
        acc = sra64_avx2(acc, shift);
        narrow64_to32_avx2(acc)
    }
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn sharp_yuv_convert_row_y_avx2(
    best_y: *const u16,
    best_uv: *const i16,
    width: c_int,
    uv_w: c_int,
    coeffs: *const c_int,
    sfix: c_int,
    yuv_bit_depth: c_int,
    y_out: *mut c_void,
) {
    unsafe {
        let shift = SHARPYUV_YUV_FIX + sfix;
        let rounder = 1i64 << (shift - 1);
        let bias = _mm256_set1_epi64x(*coeffs.add(3) as i64 + rounder);
        let yuv_max = (1 << yuv_bit_depth) - 1;
        let mut i = 0;
        while i + 8 <= width {
            let off = i >> 1;
            let w = _mm_loadu_si128(best_y.add(i as usize).cast());
            let ro = _mm_loadl_epi64(best_uv.add((off + 0 * uv_w) as usize).cast());
            let go = _mm_loadl_epi64(best_uv.add((off + 1 * uv_w) as usize).cast());
            let bo = _mm_loadl_epi64(best_uv.add((off + 2 * uv_w) as usize).cast());
            // TODO(b/589876710): Upstream wraps in 16-bit lanes for 12/16-bit
            // high-contrast RGB inputs; keep 1:1 until fixed upstream.
            let rv = _mm_add_epi16(_mm_unpacklo_epi16(ro, ro), w);
            let gv = _mm_add_epi16(_mm_unpacklo_epi16(go, go), w);
            let bv = _mm_add_epi16(_mm_unpacklo_epi16(bo, bo), w);
            let mut r_lo = _mm_setzero_si128();
            let mut r_hi = _mm_setzero_si128();
            let mut g_lo = _mm_setzero_si128();
            let mut g_hi = _mm_setzero_si128();
            let mut b_lo = _mm_setzero_si128();
            let mut b_hi = _mm_setzero_si128();
            widen_lo_hi16_to32_avx2(rv, &mut r_lo, &mut r_hi);
            widen_lo_hi16_to32_avx2(gv, &mut g_lo, &mut g_hi);
            widen_lo_hi16_to32_avx2(bv, &mut b_lo, &mut b_hi);
            let y_lo = convert4_avx2(r_lo, g_lo, b_lo, coeffs, bias, shift);
            let y_hi = convert4_avx2(r_hi, g_hi, b_hi, coeffs, bias, shift);
            let y16 = _mm_packs_epi32(y_lo, y_hi); // saturating: matches clip()/clip_8b().
            if yuv_bit_depth <= 8 {
                _mm_storel_epi64(
                    (y_out as *mut u8).add(i as usize).cast(),
                    _mm_packus_epi16(y16, y16),
                );
            } else {
                let maxv = _mm_set1_epi16(yuv_max as i16);
                _mm_storeu_si128(
                    (y_out as *mut u16).add(i as usize).cast(),
                    clip16_128_avx2(y16, maxv),
                );
            }
            i += 8;
        }
        while i < width {
            let off = i >> 1;
            let w = *best_y.add(i as usize) as c_int;
            let r = *best_uv.add((off + 0 * uv_w) as usize) as c_int + w;
            let g = *best_uv.add((off + 1 * uv_w) as usize) as c_int + w;
            let b = *best_uv.add((off + 2 * uv_w) as usize) as c_int + w;
            let y = sharp_yuv_convert_component(r, g, b, coeffs, sfix);
            if yuv_bit_depth <= 8 {
                *(y_out as *mut u8).add(i as usize) = sharp_yuv_clip16(y, 255) as u8;
            } else {
                *(y_out as *mut u16).add(i as usize) = sharp_yuv_clip16(y, yuv_max);
            }
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn sharp_yuv_convert_row_uv_avx2(
    best_uv: *const i16,
    uv_w: c_int,
    coeffs_u: *const c_int,
    coeffs_v: *const c_int,
    sfix: c_int,
    yuv_bit_depth: c_int,
    u_out: *mut c_void,
    v_out: *mut c_void,
) {
    unsafe {
        let shift = SHARPYUV_YUV_FIX + sfix;
        let rounder = 1i64 << (shift - 1);
        let bias_u = _mm256_set1_epi64x(*coeffs_u.add(3) as i64 + rounder);
        let bias_v = _mm256_set1_epi64x(*coeffs_v.add(3) as i64 + rounder);
        let yuv_max = (1 << yuv_bit_depth) - 1;
        let mut i = 0;
        while i + 8 <= uv_w {
            let r16 = _mm_loadu_si128(best_uv.add((i + 0 * uv_w) as usize).cast());
            let g16 = _mm_loadu_si128(best_uv.add((i + 1 * uv_w) as usize).cast());
            let b16 = _mm_loadu_si128(best_uv.add((i + 2 * uv_w) as usize).cast());
            let mut r_lo = _mm_setzero_si128();
            let mut r_hi = _mm_setzero_si128();
            let mut g_lo = _mm_setzero_si128();
            let mut g_hi = _mm_setzero_si128();
            let mut b_lo = _mm_setzero_si128();
            let mut b_hi = _mm_setzero_si128();
            widen_lo_hi16_to32_avx2(r16, &mut r_lo, &mut r_hi);
            widen_lo_hi16_to32_avx2(g16, &mut g_lo, &mut g_hi);
            widen_lo_hi16_to32_avx2(b16, &mut b_lo, &mut b_hi);
            let u_lo = convert4_avx2(r_lo, g_lo, b_lo, coeffs_u, bias_u, shift);
            let u_hi = convert4_avx2(r_hi, g_hi, b_hi, coeffs_u, bias_u, shift);
            let v_lo = convert4_avx2(r_lo, g_lo, b_lo, coeffs_v, bias_v, shift);
            let v_hi = convert4_avx2(r_hi, g_hi, b_hi, coeffs_v, bias_v, shift);
            let u16 = _mm_packs_epi32(u_lo, u_hi);
            let v16 = _mm_packs_epi32(v_lo, v_hi);
            if yuv_bit_depth <= 8 {
                _mm_storel_epi64(
                    (u_out as *mut u8).add(i as usize).cast(),
                    _mm_packus_epi16(u16, u16),
                );
                _mm_storel_epi64(
                    (v_out as *mut u8).add(i as usize).cast(),
                    _mm_packus_epi16(v16, v16),
                );
            } else {
                let maxv = _mm_set1_epi16(yuv_max as i16);
                _mm_storeu_si128(
                    (u_out as *mut u16).add(i as usize).cast(),
                    clip16_128_avx2(u16, maxv),
                );
                _mm_storeu_si128(
                    (v_out as *mut u16).add(i as usize).cast(),
                    clip16_128_avx2(v16, maxv),
                );
            }
            i += 8;
        }
        while i < uv_w {
            let r = *best_uv.add((i + 0 * uv_w) as usize) as c_int;
            let g = *best_uv.add((i + 1 * uv_w) as usize) as c_int;
            let b = *best_uv.add((i + 2 * uv_w) as usize) as c_int;
            let u = sharp_yuv_convert_component(r, g, b, coeffs_u, sfix);
            let v = sharp_yuv_convert_component(r, g, b, coeffs_v, sfix);
            if yuv_bit_depth <= 8 {
                *(u_out as *mut u8).add(i as usize) = sharp_yuv_clip16(u, 255) as u8;
                *(v_out as *mut u8).add(i as usize) = sharp_yuv_clip16(v, 255) as u8;
            } else {
                *(u_out as *mut u16).add(i as usize) = sharp_yuv_clip16(u, yuv_max);
                *(v_out as *mut u16).add(i as usize) = sharp_yuv_clip16(v, yuv_max);
            }
            i += 1;
        }
    }
}

//------------------------------------------------------------------------------
// BT.709 and sRGB gamma<->linear fast paths for UpdateW/UpdateChroma.
// Leverage vpgatherdd gather instruction!

/// Widens 8 samples to 16.16 fixed-point linear values using the
/// gamma->linear table (shift_right = bit_depth - table_bits, >= 0).
#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn gamma_to_linear8_avx2(v16: __m128i, shift_right: c_int, g2l_tab: *const u32) -> __m256i {
    unsafe {
        let v32 = _mm256_cvtepu16_epi32(v16);
        let cnt = _mm_cvtsi32_si128(shift_right);
        let pos = _mm256_srl_epi32(v32, cnt);
        let x = _mm256_sub_epi32(v32, _mm256_sll_epi32(pos, cnt));
        let tab_ptr = g2l_tab.cast::<i32>();
        let v0 = _mm256_i32gather_epi32::<4>(tab_ptr, pos);
        let v1 = _mm256_i32gather_epi32::<4>(tab_ptr, _mm256_add_epi32(pos, _mm256_set1_epi32(1)));
        // d * x <= 65536 * 2^shift_right: fits in int32
        let prod = _mm256_mullo_epi32(_mm256_sub_epi32(v1, v0), x);
        let half = if shift_right > 0 { 1 << (shift_right - 1) } else { 0 };
        let sum = _mm256_add_epi32(prod, _mm256_set1_epi32(half));
        let shifted = _mm256_srl_epi32(sum, cnt);
        _mm256_add_epi32(v0, shifted)
    }
}

/// Reverse direction: 8 16.16 fixed-point values -> 8 gamma samples.
#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn linear_to_gamma8_avx2(v: __m256i, out_shift: c_int, l2g_tab: *const u32) -> __m256i {
    unsafe {
        let pos = _mm256_srli_epi32(v, 7); // table bits are fixed.
        let x = _mm256_sub_epi32(v, _mm256_slli_epi32(pos, 7));
        let tab_ptr = l2g_tab.cast::<i32>();
        let v0_raw = _mm256_i32gather_epi32::<4>(tab_ptr, pos);
        let v1_raw =
            _mm256_i32gather_epi32::<4>(tab_ptr, _mm256_add_epi32(pos, _mm256_set1_epi32(1)));
        let cnt = _mm_cvtsi32_si128(out_shift);
        let v0 = _mm256_srl_epi32(v0_raw, cnt);
        let v1 = _mm256_srl_epi32(v1_raw, cnt);
        // d * x <= 65536 * 128: fits in int32
        let prod = _mm256_mullo_epi32(_mm256_sub_epi32(v1, v0), x);
        let sum = _mm256_add_epi32(prod, _mm256_set1_epi32(64));
        let shifted = _mm256_srai_epi32(sum, 7);
        _mm256_add_epi32(v0, shifted)
    }
}

/// (13933*R + 46871*G + 4732*B + 32768) >> 16, fits tightly in 32bits!
#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn sharp_yuv_rgb_to_gray8_avx2(r: __m256i, g: __m256i, b: __m256i) -> __m256i {
    unsafe {
        const GRAY_COEFFS: [c_int; 4] = [13933, 46871, 4732, 0];
        let bias = _mm256_set1_epi64x(1i64 << (SHARPYUV_YUV_FIX - 1));
        let y_lo = convert4_avx2(
            _mm256_castsi256_si128(r),
            _mm256_castsi256_si128(g),
            _mm256_castsi256_si128(b),
            GRAY_COEFFS.as_ptr(),
            bias,
            SHARPYUV_YUV_FIX,
        );
        let y_hi = convert4_avx2(
            _mm256_extracti128_si256(r, 1),
            _mm256_extracti128_si256(g, 1),
            _mm256_extracti128_si256(b, 1),
            GRAY_COEFFS.as_ptr(),
            bias,
            SHARPYUV_YUV_FIX,
        );
        _mm256_insertf128_si256(_mm256_castsi128_si256(y_lo), y_hi, 1)
    }
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn update_w_avx2(
    src: *const u16,
    dst: *mut u16,
    w: c_int,
    bit_depth: c_int,
    transfer_type: SharpYuvTransferFunctionType,
    g2l_tab: *const u32,
    l2g_tab: *const u32,
) {
    unsafe {
        let shift_right = bit_depth - SHARPYUV_GAMMA_TO_LINEAR_TAB_BITS;
        let out_shift = SHARPYUV_GAMMA_TO_LINEAR_BITS - bit_depth;
        let mut i = 0;
        debug_assert!(shift_right >= 0);
        while i + 8 <= w {
            let r = gamma_to_linear8_avx2(
                _mm_loadu_si128(src.add((0 * w + i) as usize).cast()),
                shift_right,
                g2l_tab,
            );
            let g = gamma_to_linear8_avx2(
                _mm_loadu_si128(src.add((1 * w + i) as usize).cast()),
                shift_right,
                g2l_tab,
            );
            let b = gamma_to_linear8_avx2(
                _mm_loadu_si128(src.add((2 * w + i) as usize).cast()),
                shift_right,
                g2l_tab,
            );
            let y = sharp_yuv_rgb_to_gray8_avx2(r, g, b);
            _mm_storeu_si128(
                dst.add(i as usize).cast(),
                truncate_narrow32_to16_avx2(linear_to_gamma8_avx2(y, out_shift, l2g_tab)),
            );
            i += 8;
        }
        while i < w {
            let r = SharpYuvGammaToLinear(*src.add((0 * w + i) as usize), bit_depth, transfer_type);
            let g = SharpYuvGammaToLinear(*src.add((1 * w + i) as usize), bit_depth, transfer_type);
            let b = SharpYuvGammaToLinear(*src.add((2 * w + i) as usize), bit_depth, transfer_type);
            let y = sharp_yuv_rgb_to_gray(r as i64, g as i64, b as i64);
            *dst.add(i as usize) = SharpYuvLinearToGamma(y as u32, bit_depth, transfer_type);
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn sharp_yuv_update_w_709_avx2(src: *const u16, dst: *mut u16, w: c_int, bit_depth: c_int) {
    let tables = gamma_tables();
    // SAFETY:
    // - `#[target_feature(enable = "avx2")]` guarantees AVX2 is enabled here.
    // - `tables` comes from `gamma_tables()` (`OnceLock<&'static GammaTables>`),
    //   so `gamma_to_linear_s` and `linear_to_gamma_s` are non-null, 4-byte
    //   aligned, immutable for `'static`, and valid for reads of 1026 and 514
    //   `u32` elements respectively.
    // - The enclosing `unsafe fn` caller guarantees valid `src`/`dst` buffers
    //   for `w` pixels and a supported `bit_depth`.
    unsafe {
        update_w_avx2(
            src,
            dst,
            w,
            bit_depth,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt709,
            tables.gamma_to_linear_s.as_ptr(),
            tables.linear_to_gamma_s.as_ptr(),
        );
    }
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn sharp_yuv_update_w_srgb_avx2(src: *const u16, dst: *mut u16, w: c_int, bit_depth: c_int) {
    let tables = gamma_tables();
    // SAFETY:
    // - `#[target_feature(enable = "avx2")]` guarantees AVX2 is enabled here.
    // - `tables` comes from `gamma_tables()` (`OnceLock<&'static GammaTables>`),
    //   so `gamma_to_linear_srgb` and `linear_to_gamma_srgb` are non-null,
    //   4-byte aligned, immutable for `'static`, and valid for reads of 1026
    //   and 514 `u32` elements respectively.
    // - The enclosing `unsafe fn` caller guarantees valid `src`/`dst` buffers
    //   for `w` pixels and a supported `bit_depth`.
    unsafe {
        update_w_avx2(
            src,
            dst,
            w,
            bit_depth,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb,
            tables.gamma_to_linear_srgb.as_ptr(),
            tables.linear_to_gamma_srgb.as_ptr(),
        );
    }
}

/// Deinterleaves 8 (a,b) pairs into a=[a0..a7], b=[b0..b7].
#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn deinterleave8_avx2(p: *const u16, a: &mut __m128i, b: &mut __m128i) {
    unsafe {
        const M: [u8; 16] = [0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15];
        let mask = _mm256_broadcastsi128_si256(_mm_loadu_si128(M.as_ptr().cast()));
        let v = _mm256_loadu_si256(p.cast());
        let shuffled = _mm256_shuffle_epi8(v, mask);
        let lane0 = _mm256_castsi256_si128(shuffled);
        let lane1 = _mm256_extracti128_si256(shuffled, 1);
        *a = _mm_unpacklo_epi64(lane0, lane1);
        *b = _mm_unpackhi_epi64(lane0, lane1);
    }
}

/// Box-downsamples 8 consecutive 2x2 uv-groups, matching ScaleDown().
#[inline]
#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn scale_down8_avx2(
    p1: *const u16,
    p2: *const u16,
    shift_right: c_int,
    out_shift: c_int,
    g2l_tab: *const u32,
    l2g_tab: *const u32,
) -> __m128i {
    unsafe {
        let mut a = _mm_setzero_si128();
        let mut b = _mm_setzero_si128();
        let mut c = _mm_setzero_si128();
        let mut d = _mm_setzero_si128();
        deinterleave8_avx2(p1, &mut a, &mut b);
        deinterleave8_avx2(p2, &mut c, &mut d);
        let a_lin = gamma_to_linear8_avx2(a, shift_right, g2l_tab);
        let b_lin = gamma_to_linear8_avx2(b, shift_right, g2l_tab);
        let c_lin = gamma_to_linear8_avx2(c, shift_right, g2l_tab);
        let d_lin = gamma_to_linear8_avx2(d, shift_right, g2l_tab);
        let sum = _mm256_add_epi32(_mm256_add_epi32(a_lin, b_lin), _mm256_add_epi32(c_lin, d_lin));
        let avg = _mm256_srli_epi32(_mm256_add_epi32(sum, _mm256_set1_epi32(2)), 2);
        truncate_narrow32_to16_avx2(linear_to_gamma8_avx2(avg, out_shift, l2g_tab))
    }
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn update_chroma_avx2(
    src1: *const u16,
    src2: *const u16,
    dst: *mut i16,
    uv_w: c_int,
    bit_depth: c_int,
    transfer_type: SharpYuvTransferFunctionType,
    g2l_tab: *const u32,
    l2g_tab: *const u32,
) {
    unsafe {
        let shift_right = bit_depth - SHARPYUV_GAMMA_TO_LINEAR_TAB_BITS;
        let out_shift = SHARPYUV_GAMMA_TO_LINEAR_BITS - bit_depth;
        let mut i = 0;
        debug_assert!(shift_right >= 0);
        while i + 8 <= uv_w {
            let off = 2 * i;
            let r16 = scale_down8_avx2(
                src1.add((off + 0 * uv_w) as usize),
                src2.add((off + 0 * uv_w) as usize),
                shift_right,
                out_shift,
                g2l_tab,
                l2g_tab,
            );
            let g16 = scale_down8_avx2(
                src1.add((off + 2 * uv_w) as usize),
                src2.add((off + 2 * uv_w) as usize),
                shift_right,
                out_shift,
                g2l_tab,
                l2g_tab,
            );
            let b16 = scale_down8_avx2(
                src1.add((off + 4 * uv_w) as usize),
                src2.add((off + 4 * uv_w) as usize),
                shift_right,
                out_shift,
                g2l_tab,
                l2g_tab,
            );
            let r32 = _mm256_cvtepu16_epi32(r16);
            let g32 = _mm256_cvtepu16_epi32(g16);
            let b32 = _mm256_cvtepu16_epi32(b16);
            let w32 = sharp_yuv_rgb_to_gray8_avx2(r32, g32, b32);
            _mm_storeu_si128(
                dst.add((i + 0 * uv_w) as usize).cast(),
                truncate_narrow32_to16_avx2(_mm256_sub_epi32(r32, w32)),
            );
            _mm_storeu_si128(
                dst.add((i + 1 * uv_w) as usize).cast(),
                truncate_narrow32_to16_avx2(_mm256_sub_epi32(g32, w32)),
            );
            _mm_storeu_si128(
                dst.add((i + 2 * uv_w) as usize).cast(),
                truncate_narrow32_to16_avx2(_mm256_sub_epi32(b32, w32)),
            );
            i += 8;
        }
        while i < uv_w {
            let off = 2 * i;
            let mut rgb = [0u32; 3];
            for c in 0..3 {
                let s1 = src1.add((off + 2 * c * uv_w) as usize);
                let s2 = src2.add((off + 2 * c * uv_w) as usize);
                let a = SharpYuvGammaToLinear(*s1.add(0), bit_depth, transfer_type);
                let b = SharpYuvGammaToLinear(*s1.add(1), bit_depth, transfer_type);
                let c_val = SharpYuvGammaToLinear(*s2.add(0), bit_depth, transfer_type);
                let d = SharpYuvGammaToLinear(*s2.add(1), bit_depth, transfer_type);
                rgb[c as usize] =
                    SharpYuvLinearToGamma((a + b + c_val + d + 2) >> 2, bit_depth, transfer_type)
                        as u32;
            }
            let w = sharp_yuv_rgb_to_gray(rgb[0] as i64, rgb[1] as i64, rgb[2] as i64);
            *dst.add((i + 0 * uv_w) as usize) = (rgb[0] as c_int - w) as i16;
            *dst.add((i + 1 * uv_w) as usize) = (rgb[1] as c_int - w) as i16;
            *dst.add((i + 2 * uv_w) as usize) = (rgb[2] as c_int - w) as i16;
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn sharp_yuv_update_chroma_709_avx2(
    src1: *const u16,
    src2: *const u16,
    dst: *mut i16,
    uv_w: c_int,
    bit_depth: c_int,
) {
    let tables = gamma_tables();
    // SAFETY:
    // - `#[target_feature(enable = "avx2")]` guarantees AVX2 is enabled here.
    // - `tables` comes from `gamma_tables()` (`OnceLock<&'static GammaTables>`),
    //   so `gamma_to_linear_s` and `linear_to_gamma_s` are non-null, 4-byte
    //   aligned, immutable for `'static`, and valid for reads of 1026 and 514
    //   `u32` elements respectively.
    // - The enclosing `unsafe fn` caller guarantees valid `src1`/`src2`/`dst`
    //   buffers for `uv_w` chroma samples and a supported `bit_depth`.
    unsafe {
        update_chroma_avx2(
            src1,
            src2,
            dst,
            uv_w,
            bit_depth,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt709,
            tables.gamma_to_linear_s.as_ptr(),
            tables.linear_to_gamma_s.as_ptr(),
        );
    }
}

#[target_feature(enable = "avx2")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn sharp_yuv_update_chroma_srgb_avx2(
    src1: *const u16,
    src2: *const u16,
    dst: *mut i16,
    uv_w: c_int,
    bit_depth: c_int,
) {
    let tables = gamma_tables();
    // SAFETY:
    // - `#[target_feature(enable = "avx2")]` guarantees AVX2 is enabled here.
    // - `tables` comes from `gamma_tables()` (`OnceLock<&'static GammaTables>`),
    //   so `gamma_to_linear_srgb` and `linear_to_gamma_srgb` are non-null,
    //   4-byte aligned, immutable for `'static`, and valid for reads of 1026
    //   and 514 `u32` elements respectively.
    // - The enclosing `unsafe fn` caller guarantees valid `src1`/`src2`/`dst`
    //   buffers for `uv_w` chroma samples and a supported `bit_depth`.
    unsafe {
        update_chroma_avx2(
            src1,
            src2,
            dst,
            uv_w,
            bit_depth,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb,
            tables.gamma_to_linear_srgb.as_ptr(),
            tables.linear_to_gamma_srgb.as_ptr(),
        );
    }
}

//------------------------------------------------------------------------------

/// Installs AVX2 Sharp YUV DSP kernels into `dsp`.
///
/// # Safety
///
/// Callers must ensure the CPU supports AVX2 before invoking any function pointer installed into
/// `dsp`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) unsafe fn InitSharpYuvAVX2(dsp: &mut SharpYuvDsp) {
    dsp.update_y = Some(sharp_yuv_update_y_avx2);
    dsp.update_rgb = Some(sharp_yuv_update_rgb_avx2);
    dsp.filter_row = Some(sharp_yuv_filter_row_avx2);
    dsp.convert_row_y = Some(sharp_yuv_convert_row_y_avx2);
    dsp.convert_row_uv = Some(sharp_yuv_convert_row_uv_avx2);
    dsp.update_w_709 = Some(sharp_yuv_update_w_709_avx2);
    dsp.update_chroma_709 = Some(sharp_yuv_update_chroma_709_avx2);
    dsp.update_w_srgb = Some(sharp_yuv_update_w_srgb_avx2);
    dsp.update_chroma_srgb = Some(sharp_yuv_update_chroma_srgb_avx2);
}

/// No-op AVX2 DSP initializer on non-x86 architectures.
///
/// # Safety
///
/// Matches the x86 signature; safe to call on any target.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
pub(crate) unsafe fn InitSharpYuvAVX2(_dsp: &mut SharpYuvDsp) {}

#[cfg(test)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::{
        sharp_yuv_compute_conversion_matrix, sharp_yuv_convert_row_uv_rust,
        sharp_yuv_convert_row_y_rust, sharp_yuv_cpu_info, sharp_yuv_filter_row_rust,
        sharp_yuv_get_conversion_matrix, sharp_yuv_update_chroma_709_rust,
        sharp_yuv_update_rgb_rust, sharp_yuv_update_w_709_rust, sharp_yuv_update_y_rust,
        CPUFeature, SharpYuvColorSpace, SharpYuvConvert, SharpYuvInit, SharpYuvInitGammaTables,
        SharpYuvMatrixType, SharpYuvRange, VP8CPUInfo,
    };
    use googletest::prelude::*;
    use std::ptr;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn range_u16(&mut self, lo: u16, hi: u16) -> u16 {
            let span = (hi - lo) as u64 + 1;
            lo + (self.next() % span) as u16
        }

        fn range_i16(&mut self, lo: i16, hi: i16) -> i16 {
            let span = (hi as i32 - lo as i32) as u64 + 1;
            (lo as i32 + (self.next() % span) as i32) as i16
        }
    }

    const TEST_LENGTHS: &[c_int] = &[1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 39];

    #[gtest]
    fn test_sharp_yuv_update_y_avx2_matches_rust() -> Result<()> {
        if !std::is_x86_feature_detected!("avx2") {
            return Ok(());
        }
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for &bit_depth in &[10, 12, 14] {
            let max_y = ((1 << bit_depth) - 1) as u16;
            for &len in TEST_LENGTHS {
                let n = len as usize;
                let mut ref_buf = vec![0u16; n];
                let mut src_buf = vec![0u16; n];
                let mut dst_init = vec![0u16; n];
                for i in 0..n {
                    ref_buf[i] = match i % 7 {
                        0 => max_y,
                        1 => 0,
                        _ => rng.range_u16(0, max_y),
                    };
                    src_buf[i] = match i % 5 {
                        0 => 0,
                        1 => max_y,
                        _ => rng.range_u16(0, max_y),
                    };
                    dst_init[i] = rng.range_u16(0, max_y);
                }
                let mut dst_rust = dst_init.clone();
                let mut dst_avx2 = dst_init;
                // SAFETY: `ref_buf`, `src_buf`, and `dst_rust` are distinct initialized `Vec<u16>`
                // allocations of length `n == len as usize` (properly aligned, non-null, disjoint).
                let diff_rust = unsafe {
                    sharp_yuv_update_y_rust(
                        ref_buf.as_ptr(),
                        src_buf.as_ptr(),
                        dst_rust.as_mut_ptr(),
                        len,
                        bit_depth,
                    )
                };
                let diff_avx2 = unsafe {
                    sharp_yuv_update_y_avx2(
                        ref_buf.as_ptr(),
                        src_buf.as_ptr(),
                        dst_avx2.as_mut_ptr(),
                        len,
                        bit_depth,
                    )
                };
                verify_eq!(diff_avx2, diff_rust)?;
                verify_eq!(dst_avx2, dst_rust)?;
            }
        }
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_update_rgb_avx2_matches_rust() -> Result<()> {
        if !std::is_x86_feature_detected!("avx2") {
            return Ok(());
        }
        let mut rng = Rng(0x243f_6a88_85a3_08d3);
        for &len in TEST_LENGTHS {
            let n = len as usize;
            let mut ref_buf = vec![0i16; n];
            let mut src_buf = vec![0i16; n];
            let mut dst_init = vec![0i16; n];
            for i in 0..n {
                ref_buf[i] = rng.range_i16(-16384, 16384);
                src_buf[i] = rng.range_i16(-16384, 16384);
                dst_init[i] = match i % 6 {
                    0 => 30000,
                    1 => -30000,
                    _ => rng.range_i16(-16384, 16384),
                };
            }
            let mut dst_rust = dst_init.clone();
            let mut dst_avx2 = dst_init;
            // SAFETY: `ref_buf`, `src_buf`, and `dst_rust` are distinct initialized `Vec<i16>`
            // allocations of length `n == len as usize` (properly aligned, non-null, disjoint).
            unsafe {
                sharp_yuv_update_rgb_rust(
                    ref_buf.as_ptr(),
                    src_buf.as_ptr(),
                    dst_rust.as_mut_ptr(),
                    len,
                );
            }
            unsafe {
                sharp_yuv_update_rgb_avx2(
                    ref_buf.as_ptr(),
                    src_buf.as_ptr(),
                    dst_avx2.as_mut_ptr(),
                    len,
                );
            }
            verify_eq!(dst_avx2, dst_rust)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_filter_row_avx2_matches_rust() -> Result<()> {
        if !std::is_x86_feature_detected!("avx2") {
            return Ok(());
        }
        let mut rng = Rng(0x1319_8a2e_0370_7344);
        for &bit_depth in &[10, 12, 14] {
            let max_y = ((1 << bit_depth) - 1) as u16;
            let max_uv = max_y as i16;
            for &len in TEST_LENGTHS {
                let n = len as usize;
                let mut a = vec![0i16; n + 1];
                let mut b = vec![0i16; n + 1];
                let mut best_y = vec![0u16; 2 * n];
                for i in 0..=n {
                    a[i] = rng.range_i16(-max_uv, max_uv);
                    b[i] = rng.range_i16(-max_uv, max_uv);
                }
                for i in 0..(2 * n) {
                    best_y[i] = match i % 5 {
                        0 => 0,
                        1 => max_y,
                        _ => rng.range_u16(0, max_y),
                    };
                }
                let mut out_rust = vec![0u16; 2 * n];
                let mut out_avx2 = vec![0u16; 2 * n];
                // SAFETY: `a` and `b` are distinct initialized `Vec<i16>` allocations of length
                // `n + 1`, and `best_y` and `out_rust` are distinct initialized `Vec<u16>`
                // allocations of length `2 * n` (`n == len as usize`, aligned, non-null, disjoint).
                unsafe {
                    sharp_yuv_filter_row_rust(
                        a.as_ptr(),
                        b.as_ptr(),
                        len,
                        best_y.as_ptr(),
                        out_rust.as_mut_ptr(),
                        bit_depth,
                    );
                }
                unsafe {
                    sharp_yuv_filter_row_avx2(
                        a.as_ptr(),
                        b.as_ptr(),
                        len,
                        best_y.as_ptr(),
                        out_avx2.as_mut_ptr(),
                        bit_depth,
                    );
                }
                verify_eq!(out_avx2, out_rust)?;
            }
        }
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_convert_row_y_avx2_matches_rust() -> Result<()> {
        if !std::is_x86_feature_detected!("avx2") {
            return Ok(());
        }
        let mut rng = Rng(0xa409_3822_299f_31d0);
        let cs10 = SharpYuvColorSpace {
            kr: 0.2126,
            kb: 0.0722,
            bit_depth: 10,
            range: SharpYuvRange::SharpYuvRangeFull,
        };
        let mat10 = sharp_yuv_compute_conversion_matrix(&cs10);
        let mat_601 =
            sharp_yuv_get_conversion_matrix(SharpYuvMatrixType::SharpYuvMatrixRec601Limited)
                .or_fail()?;
        let mat_709 =
            sharp_yuv_get_conversion_matrix(SharpYuvMatrixType::SharpYuvMatrixRec709Full)
                .or_fail()?;
        let configs = [(mat_601, 2, 8), (mat_709, 2, 8), (&mat10, 0, 10)];

        for &(matrix, sfix, yuv_bit_depth) in &configs {
            for &width in TEST_LENGTHS {
                let w = width as usize;
                let uv_w = (width + 1) >> 1;
                let uvn = uv_w as usize;
                let mut best_y = vec![0u16; w];
                let mut best_uv = vec![0i16; 3 * uvn];
                for i in 0..w {
                    best_y[i] = match i % 7 {
                        0 => 0,
                        1 => 16383,
                        _ => rng.range_u16(0, 16383),
                    };
                }
                // TODO(b/589876710): Keep best_y + best_uv within i16::MAX (16383 + 16384 = 32767)
                // until upstream SharpYuvConvertRowY_AVX2 widens to 32 bits before adding.
                for i in 0..(3 * uvn) {
                    best_uv[i] = match i % 7 {
                        0 => -16384,
                        1 => 16384,
                        _ => rng.range_i16(-16384, 16384),
                    };
                }
                if yuv_bit_depth <= 8 {
                    let mut out_rust = vec![0u8; w];
                    let mut out_avx2 = vec![0u8; w];
                    unsafe {
                        sharp_yuv_convert_row_y_rust(
                            best_y.as_ptr(),
                            best_uv.as_ptr(),
                            width,
                            uv_w,
                            matrix.rgb_to_y.as_ptr(),
                            sfix,
                            yuv_bit_depth,
                            out_rust.as_mut_ptr().cast(),
                        );
                        sharp_yuv_convert_row_y_avx2(
                            best_y.as_ptr(),
                            best_uv.as_ptr(),
                            width,
                            uv_w,
                            matrix.rgb_to_y.as_ptr(),
                            sfix,
                            yuv_bit_depth,
                            out_avx2.as_mut_ptr().cast(),
                        );
                    }
                    verify_eq!(out_avx2, out_rust)?;
                } else {
                    let mut out_rust = vec![0u16; w];
                    let mut out_avx2 = vec![0u16; w];
                    unsafe {
                        sharp_yuv_convert_row_y_rust(
                            best_y.as_ptr(),
                            best_uv.as_ptr(),
                            width,
                            uv_w,
                            matrix.rgb_to_y.as_ptr(),
                            sfix,
                            yuv_bit_depth,
                            out_rust.as_mut_ptr().cast(),
                        );
                        sharp_yuv_convert_row_y_avx2(
                            best_y.as_ptr(),
                            best_uv.as_ptr(),
                            width,
                            uv_w,
                            matrix.rgb_to_y.as_ptr(),
                            sfix,
                            yuv_bit_depth,
                            out_avx2.as_mut_ptr().cast(),
                        );
                    }
                    verify_eq!(out_avx2, out_rust)?;
                }
            }
        }
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_convert_row_uv_avx2_matches_rust() -> Result<()> {
        if !std::is_x86_feature_detected!("avx2") {
            return Ok(());
        }
        let mut rng = Rng(0x082e_fa98_ec4e_6c89);
        let cs10 = SharpYuvColorSpace {
            kr: 0.2126,
            kb: 0.0722,
            bit_depth: 10,
            range: SharpYuvRange::SharpYuvRangeFull,
        };
        let mat10 = sharp_yuv_compute_conversion_matrix(&cs10);
        let mat_601 =
            sharp_yuv_get_conversion_matrix(SharpYuvMatrixType::SharpYuvMatrixRec601Limited)
                .or_fail()?;
        let mat_709 =
            sharp_yuv_get_conversion_matrix(SharpYuvMatrixType::SharpYuvMatrixRec709Full)
                .or_fail()?;
        let configs = [(mat_601, 2, 8), (mat_709, 2, 8), (&mat10, 0, 10)];

        for &(matrix, sfix, yuv_bit_depth) in &configs {
            for &uv_w in TEST_LENGTHS {
                let uvn = uv_w as usize;
                let mut best_uv = vec![0i16; 3 * uvn];
                for i in 0..(3 * uvn) {
                    best_uv[i] = match i % 7 {
                        0 => -16384,
                        1 => 16384,
                        _ => rng.range_i16(-16384, 16384),
                    };
                }
                if yuv_bit_depth <= 8 {
                    let mut u_rust = vec![0u8; uvn];
                    let mut v_rust = vec![0u8; uvn];
                    let mut u_avx2 = vec![0u8; uvn];
                    let mut v_avx2 = vec![0u8; uvn];
                    unsafe {
                        sharp_yuv_convert_row_uv_rust(
                            best_uv.as_ptr(),
                            uv_w,
                            matrix.rgb_to_u.as_ptr(),
                            matrix.rgb_to_v.as_ptr(),
                            sfix,
                            yuv_bit_depth,
                            u_rust.as_mut_ptr().cast(),
                            v_rust.as_mut_ptr().cast(),
                        );
                        sharp_yuv_convert_row_uv_avx2(
                            best_uv.as_ptr(),
                            uv_w,
                            matrix.rgb_to_u.as_ptr(),
                            matrix.rgb_to_v.as_ptr(),
                            sfix,
                            yuv_bit_depth,
                            u_avx2.as_mut_ptr().cast(),
                            v_avx2.as_mut_ptr().cast(),
                        );
                    }
                    verify_eq!(u_avx2, u_rust)?;
                    verify_eq!(v_avx2, v_rust)?;
                } else {
                    let mut u_rust = vec![0u16; uvn];
                    let mut v_rust = vec![0u16; uvn];
                    let mut u_avx2 = vec![0u16; uvn];
                    let mut v_avx2 = vec![0u16; uvn];
                    unsafe {
                        sharp_yuv_convert_row_uv_rust(
                            best_uv.as_ptr(),
                            uv_w,
                            matrix.rgb_to_u.as_ptr(),
                            matrix.rgb_to_v.as_ptr(),
                            sfix,
                            yuv_bit_depth,
                            u_rust.as_mut_ptr().cast(),
                            v_rust.as_mut_ptr().cast(),
                        );
                        sharp_yuv_convert_row_uv_avx2(
                            best_uv.as_ptr(),
                            uv_w,
                            matrix.rgb_to_u.as_ptr(),
                            matrix.rgb_to_v.as_ptr(),
                            sfix,
                            yuv_bit_depth,
                            u_avx2.as_mut_ptr().cast(),
                            v_avx2.as_mut_ptr().cast(),
                        );
                    }
                    verify_eq!(u_avx2, u_rust)?;
                    verify_eq!(v_avx2, v_rust)?;
                }
            }
        }
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_update_w_709_avx2_matches_rust() -> Result<()> {
        if !std::is_x86_feature_detected!("avx2") {
            return Ok(());
        }
        SharpYuvInitGammaTables();
        let mut rng = Rng(0x4528_21e6_38d0_1377);
        for &bit_depth in &[10, 12, 14] {
            let max_v = ((1 << bit_depth) - 1) as u16;
            for &w in TEST_LENGTHS {
                let wn = w as usize;
                let mut src = vec![0u16; 3 * wn];
                for i in 0..(3 * wn) {
                    src[i] = match i % 5 {
                        0 => 0,
                        1 => max_v,
                        _ => rng.range_u16(0, max_v),
                    };
                }
                let mut dst_rust = vec![0u16; wn];
                let mut dst_avx2 = vec![0u16; wn];
                unsafe {
                    sharp_yuv_update_w_709_rust(src.as_ptr(), dst_rust.as_mut_ptr(), w, bit_depth);
                    sharp_yuv_update_w_709_avx2(src.as_ptr(), dst_avx2.as_mut_ptr(), w, bit_depth);
                }
                verify_eq!(dst_avx2, dst_rust)?;
            }
        }
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_update_chroma_709_avx2_matches_rust() -> Result<()> {
        if !std::is_x86_feature_detected!("avx2") {
            return Ok(());
        }
        SharpYuvInitGammaTables();
        let mut rng = Rng(0xbe54_66cf_34e9_0c6c);
        for &bit_depth in &[10, 12, 14] {
            let max_v = ((1 << bit_depth) - 1) as u16;
            for &uv_w in TEST_LENGTHS {
                let uvn = uv_w as usize;
                let mut src1 = vec![0u16; 6 * uvn];
                let mut src2 = vec![0u16; 6 * uvn];
                for i in 0..(6 * uvn) {
                    src1[i] = rng.range_u16(0, max_v);
                    src2[i] = rng.range_u16(0, max_v);
                }
                let mut dst_rust = vec![0i16; 3 * uvn];
                let mut dst_avx2 = vec![0i16; 3 * uvn];
                unsafe {
                    sharp_yuv_update_chroma_709_rust(
                        src1.as_ptr(),
                        src2.as_ptr(),
                        dst_rust.as_mut_ptr(),
                        uv_w,
                        bit_depth,
                    );
                    sharp_yuv_update_chroma_709_avx2(
                        src1.as_ptr(),
                        src2.as_ptr(),
                        dst_avx2.as_mut_ptr(),
                        uv_w,
                        bit_depth,
                    );
                }
                verify_eq!(dst_avx2, dst_rust)?;
            }
        }
        Ok(())
    }

    static mut SAVED_CPU_INFO: VP8CPUInfo = None;

    extern "C" fn no_avx2_cpu_info(feature: CPUFeature) -> c_int {
        if feature == CPUFeature::Avx2 {
            return 0;
        }
        unsafe {
            match ptr::read(&raw const SAVED_CPU_INFO) {
                Some(f) => f(feature),
                None => 0,
            }
        }
    }

    struct RestoreCpuInfo(VP8CPUInfo);

    impl Drop for RestoreCpuInfo {
        fn drop(&mut self) {
            unsafe {
                SharpYuvInit(self.0);
            }
        }
    }

    #[gtest]
    fn test_sharp_yuv_convert_avx2_matches_no_avx2() -> Result<()> {
        if !std::is_x86_feature_detected!("avx2") {
            return Ok(());
        }
        let _lock = crate::SHARPYUV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = sharp_yuv_cpu_info();
        unsafe {
            ptr::write(&raw mut SAVED_CPU_INFO, prev);
        }
        let _restore = RestoreCpuInfo(prev);

        let width = 35usize;
        let height = 27usize;
        let uv_w = width.div_ceil(2);
        let uv_h = height.div_ceil(2);
        let mut rng = Rng(0xc0ac_29b7_c97c_50dd);
        let matrix =
            sharp_yuv_get_conversion_matrix(SharpYuvMatrixType::SharpYuvMatrixWebp).or_fail()?;

        // 8-bit RGB -> 8-bit YUV
        let r8: Vec<u8> = (0..width * height).map(|_| rng.range_u16(0, 255) as u8).collect();
        let g8: Vec<u8> = (0..width * height).map(|_| rng.range_u16(0, 255) as u8).collect();
        let b8: Vec<u8> = (0..width * height).map(|_| rng.range_u16(0, 255) as u8).collect();
        let mut y_avx2 = vec![0u8; width * height];
        let mut u_avx2 = vec![0u8; uv_w * uv_h];
        let mut v_avx2 = vec![0u8; uv_w * uv_h];
        let mut y_no_avx2 = vec![0u8; width * height];
        let mut u_no_avx2 = vec![0u8; uv_w * uv_h];
        let mut v_no_avx2 = vec![0u8; uv_w * uv_h];

        let ok1 = unsafe {
            SharpYuvConvert(
                r8.as_ptr().cast(),
                g8.as_ptr().cast(),
                b8.as_ptr().cast(),
                1,
                width as c_int,
                8,
                y_avx2.as_mut_ptr().cast(),
                width as c_int,
                u_avx2.as_mut_ptr().cast(),
                uv_w as c_int,
                v_avx2.as_mut_ptr().cast(),
                uv_w as c_int,
                8,
                width as c_int,
                height as c_int,
                matrix,
            )
        };
        verify_eq!(ok1, 1)?;

        unsafe {
            SharpYuvInit(Some(no_avx2_cpu_info));
        }
        let ok2 = unsafe {
            SharpYuvConvert(
                r8.as_ptr().cast(),
                g8.as_ptr().cast(),
                b8.as_ptr().cast(),
                1,
                width as c_int,
                8,
                y_no_avx2.as_mut_ptr().cast(),
                width as c_int,
                u_no_avx2.as_mut_ptr().cast(),
                uv_w as c_int,
                v_no_avx2.as_mut_ptr().cast(),
                uv_w as c_int,
                8,
                width as c_int,
                height as c_int,
                matrix,
            )
        };
        verify_eq!(ok2, 1)?;
        verify_eq!(y_avx2, y_no_avx2)?;
        verify_eq!(u_avx2, u_no_avx2)?;
        verify_eq!(v_avx2, v_no_avx2)?;

        // 10-bit RGB -> 10-bit YUV (TODO(b/589876710): extend to 12/16-bit high-contrast RGB
        // once upstream SharpYuvConvertRowY_AVX2 int16 overflow is fixed).
        let r10: Vec<u16> = (0..width * height).map(|_| rng.range_u16(0, 1023)).collect();
        let g10: Vec<u16> = (0..width * height).map(|_| rng.range_u16(0, 1023)).collect();
        let b10: Vec<u16> = (0..width * height).map(|_| rng.range_u16(0, 1023)).collect();
        let mut y10_avx2 = vec![0u16; width * height];
        let mut u10_avx2 = vec![0u16; uv_w * uv_h];
        let mut v10_avx2 = vec![0u16; uv_w * uv_h];
        let mut y10_no_avx2 = vec![0u16; width * height];
        let mut u10_no_avx2 = vec![0u16; uv_w * uv_h];
        let mut v10_no_avx2 = vec![0u16; uv_w * uv_h];

        unsafe {
            SharpYuvInit(prev);
        }
        let ok3 = unsafe {
            SharpYuvConvert(
                r10.as_ptr().cast(),
                g10.as_ptr().cast(),
                b10.as_ptr().cast(),
                2,
                (width * 2) as c_int,
                10,
                y10_avx2.as_mut_ptr().cast(),
                (width * 2) as c_int,
                u10_avx2.as_mut_ptr().cast(),
                (uv_w * 2) as c_int,
                v10_avx2.as_mut_ptr().cast(),
                (uv_w * 2) as c_int,
                10,
                width as c_int,
                height as c_int,
                matrix,
            )
        };
        verify_eq!(ok3, 1)?;

        unsafe {
            SharpYuvInit(Some(no_avx2_cpu_info));
        }
        let ok4 = unsafe {
            SharpYuvConvert(
                r10.as_ptr().cast(),
                g10.as_ptr().cast(),
                b10.as_ptr().cast(),
                2,
                (width * 2) as c_int,
                10,
                y10_no_avx2.as_mut_ptr().cast(),
                (width * 2) as c_int,
                u10_no_avx2.as_mut_ptr().cast(),
                (uv_w * 2) as c_int,
                v10_no_avx2.as_mut_ptr().cast(),
                (uv_w * 2) as c_int,
                10,
                width as c_int,
                height as c_int,
                matrix,
            )
        };
        verify_eq!(ok4, 1)?;
        verify_eq!(y10_avx2, y10_no_avx2)?;
        verify_eq!(u10_avx2, u10_no_avx2)?;
        verify_eq!(v10_avx2, v10_no_avx2)?;
        Ok(())
    }
}
