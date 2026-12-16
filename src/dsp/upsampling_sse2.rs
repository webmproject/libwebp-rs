// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE2 version of YUV to RGB upsampling functions.

#![allow(edition_2024_expr_fragment_specifier)]

#[cfg(target_feature = "sse2")]
use crate::dsp::{
    cpu_has_feature, vp8_planar_to24b_sse2, vp8_yuv_to_argb, vp8_yuv_to_bgr, vp8_yuv_to_bgra,
    vp8_yuv_to_rgb, vp8_yuv_to_rgb565, vp8_yuv_to_rgba, vp8_yuv_to_rgba4444, CPUFeature,
    VP8YuvToArgb32_SSE2, VP8YuvToBgr32_SSE2, VP8YuvToBgra32_SSE2, VP8YuvToRgb32_SSE2,
    VP8YuvToRgb56532_SSE2, VP8YuvToRgba32_SSE2, VP8YuvToRgba444432_SSE2, WebPUpsamplers,
    WebPYUV444Converters, WebPYuv444ToBgra_C, WebPYuv444ToRgba_C, WEBP_USE_AVX2,
};
#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_csp")))]
use crate::dsp::{
    WebPYuv444ToArgb_C, WebPYuv444ToBgr_C, WebPYuv444ToRgb565_C, WebPYuv444ToRgb_C,
    WebPYuv444ToRgba4444_C,
};
use crate::webp::decode::WebpCspMode;
use libc::c_int;
#[cfg(target_feature = "sse2")]
use std::arch::x86_64::{
    __m128i, _mm_and_si128, _mm_avg_epu8, _mm_loadu_si128, _mm_or_si128, _mm_set1_epi8,
    _mm_store_si128, _mm_storeu_si128, _mm_sub_epi8, _mm_unpackhi_epi8, _mm_unpacklo_epi8,
    _mm_xor_si128,
};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "fancy_upsampling"))]
use std::arch::x86_64::{
    __m256i, _mm256_add_epi16, _mm256_adds_epu16, _mm256_and_si256, _mm256_avg_epu8,
    _mm256_castsi256_si128, _mm256_cvtepu8_epi16, _mm256_extracti128_si256, _mm256_loadu_si256,
    _mm256_mulhi_epu16, _mm256_or_si256, _mm256_packus_epi16, _mm256_permute2x128_si256,
    _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_set1_epi8, _mm256_slli_epi16,
    _mm256_srai_epi16, _mm256_srli_epi16, _mm256_storeu_si256, _mm256_sub_epi16, _mm256_sub_epi8,
    _mm256_subs_epu16, _mm256_unpackhi_epi16, _mm256_unpackhi_epi8, _mm256_unpacklo_epi16,
    _mm256_unpacklo_epi8, _mm256_xor_si256,
};
use std::mem::MaybeUninit;
use std::ptr;

// We compute (9*a + 3*b + 3*c + d + 8) / 16 as follows
// u = (9*a + 3*b + 3*c + d + 8) / 16
//   = (a + (a + 3*b + 3*c + d) / 8 + 1) / 2
//   = (a + m + 1) / 2
// where m = (a + 3*b + 3*c + d) / 8
//         = ((a + b + c + d) / 2 + b + c) / 4
//
// Let's say  k = (a + b + c + d) / 4.
// We can compute k as
// k = (s + t + 1) / 2 - ((a^d) | (b^c) | (s^t)) & 1
// where s = (a + d + 1) / 2 and t = (b + c + 1) / 2
//
// Then m can be written as
// m = (k + t + 1) / 2 - (((b^c) & (s^t)) | (k^t)) & 1

/// Loads 17 pixels each from rows r1 and r2 and generates 32 pixels.
#[inline(always)]
#[cfg(all(target_feature = "sse2", feature = "fancy_upsampling"))]
unsafe fn upsample_32_pixels(r1: *const u8, r2: *const u8, out: *mut u8) {
    unsafe {
        let one = _mm_set1_epi8(1);
        let a = _mm_loadu_si128(r1.add(0) as *const __m128i);
        let b = _mm_loadu_si128(r1.add(1) as *const __m128i);
        let c = _mm_loadu_si128(r2.add(0) as *const __m128i);
        let d = _mm_loadu_si128(r2.add(1) as *const __m128i);

        let s = _mm_avg_epu8(a, d); /* s = (a + d + 1) / 2 */
        let t = _mm_avg_epu8(b, c); /* t = (b + c + 1) / 2 */
        let st = _mm_xor_si128(s, t); /* st = s^t */

        let ad = _mm_xor_si128(a, d); /* ad = a^d */
        let bc = _mm_xor_si128(b, c); /* bc = b^c */

        let t1 = _mm_or_si128(ad, bc); /* (a^d) | (b^c) */
        let t2 = _mm_or_si128(t1, st); /* (a^d) | (b^c) | (s^t) */
        let t3 = _mm_and_si128(t2, one); /* (a^d) | (b^c) | (s^t) & 1 */
        let t4 = _mm_avg_epu8(s, t);
        let k = _mm_sub_epi8(t4, t3); /* k = (a + b + c + d) / 4 */

        // diag1 = (a + 3b + 3c + d) / 8
        let d1_0 = _mm_avg_epu8(k, t);
        let d1_1 = _mm_and_si128(bc, st);
        let d1_2 = _mm_xor_si128(k, t);
        let d1_3 = _mm_and_si128(_mm_or_si128(d1_1, d1_2), one);
        let diag1 = _mm_sub_epi8(d1_0, d1_3);

        // diag2 = (3a + b + c + 3d) / 8
        let d2_0 = _mm_avg_epu8(k, s);
        let d2_1 = _mm_and_si128(ad, st);
        let d2_2 = _mm_xor_si128(k, s);
        let d2_3 = _mm_and_si128(_mm_or_si128(d2_1, d2_2), one);
        let diag2 = _mm_sub_epi8(d2_0, d2_3);

        /* pack the alternate pixels: store top */
        let t_a = _mm_avg_epu8(a, diag1);
        let t_b = _mm_avg_epu8(b, diag2);
        _mm_store_si128((out as *mut __m128i).add(0), _mm_unpacklo_epi8(t_a, t_b));
        _mm_store_si128((out as *mut __m128i).add(1), _mm_unpackhi_epi8(t_a, t_b));

        /* store bottom */
        let b_a = _mm_avg_epu8(c, diag2);
        let b_b = _mm_avg_epu8(d, diag1);
        let out_b = out.add(2 * 32) as *mut __m128i;
        _mm_store_si128(out_b.add(0), _mm_unpacklo_epi8(b_a, b_b));
        _mm_store_si128(out_b.add(1), _mm_unpackhi_epi8(b_a, b_b));
    }
}

#[inline(always)]
#[cfg(all(target_feature = "sse2", feature = "fancy_upsampling"))]
unsafe fn upsample_last_block(tb: *const u8, bb: *const u8, num_pixels: usize, out: *mut u8) {
    unsafe {
        let mut r1 = MaybeUninit::<[u8; 17]>::uninit();
        let mut r2 = MaybeUninit::<[u8; 17]>::uninit();
        let r1_ptr = r1.as_mut_ptr() as *mut u8;
        let r2_ptr = r2.as_mut_ptr() as *mut u8;
        ptr::copy_nonoverlapping(tb, r1_ptr, num_pixels);
        ptr::copy_nonoverlapping(bb, r2_ptr, num_pixels);
        /* replicate last byte */
        ptr::write_bytes(r1_ptr.add(num_pixels), *r1_ptr.add(num_pixels - 1), 17 - num_pixels);
        ptr::write_bytes(r2_ptr.add(num_pixels), *r2_ptr.add(num_pixels - 1), 17 - num_pixels);
        upsample_32_pixels(r1_ptr, r2_ptr, out);
    }
}

#[repr(align(16))]
#[cfg(all(target_feature = "sse2", feature = "fancy_upsampling"))]
struct AlignedUvBuf([u8; 4 * 32]);

#[cfg(all(target_feature = "sse2", feature = "fancy_upsampling"))]
macro_rules! sse2_upsample_func {
    ($func_name:ident, $func:expr, $func_32_sse2:expr, $xstep:expr, $func_type:ty) => {
        unsafe fn $func_name(
            top_y: *const u8,    /* WEBP_RESTRICT */
            bottom_y: *const u8, /* WEBP_RESTRICT */
            top_u: *const u8,    /* WEBP_RESTRICT */
            top_v: *const u8,    /* WEBP_RESTRICT */
            cur_u: *const u8,    /* WEBP_RESTRICT */
            cur_v: *const u8,    /* WEBP_RESTRICT */
            top_dst: *mut u8,    /* WEBP_RESTRICT */
            bottom_dst: *mut u8, /* WEBP_RESTRICT */
            len: c_int,
        ) {
            unsafe {
                /* 16byte-aligned array to cache reconstructed u and v */
                let mut uv_buf = MaybeUninit::<AlignedUvBuf>::uninit();
                let r_u = uv_buf.as_mut_ptr() as *mut u8;
                let r_v = r_u.add(32);

                debug_assert!(!top_y.is_null());
                {
                    /* Treat the first pixel in regular way */
                    let u_diag = ((*top_u.add(0) as c_int + *cur_u.add(0) as c_int) >> 1) + 1;
                    let v_diag = ((*top_v.add(0) as c_int + *cur_v.add(0) as c_int) >> 1) + 1;
                    let u0_t = (*top_u.add(0) as c_int + u_diag) >> 1;
                    let v0_t = (*top_v.add(0) as c_int + v_diag) >> 1;
                    $func(
                        *top_y.add(0) as $func_type,
                        u0_t as $func_type,
                        v0_t as $func_type,
                        top_dst,
                    );
                    if !bottom_y.is_null() {
                        let u0_b = (*cur_u.add(0) as c_int + u_diag) >> 1;
                        let v0_b = (*cur_v.add(0) as c_int + v_diag) >> 1;
                        $func(
                            *bottom_y.add(0) as $func_type,
                            u0_b as $func_type,
                            v0_b as $func_type,
                            bottom_dst,
                        );
                    }
                }
                /* For UPSAMPLE_32PIXELS, 17 u/v values must be read-able for each block */
                let mut pos = 1;
                let mut uv_pos = 0;
                while pos + 32 + 1 <= len as usize {
                    upsample_32_pixels(top_u.add(uv_pos), cur_u.add(uv_pos), r_u);
                    upsample_32_pixels(top_v.add(uv_pos), cur_v.add(uv_pos), r_v);
                    $func_32_sse2(top_y.add(pos), r_u, r_v, top_dst.add(pos * $xstep));
                    if !bottom_y.is_null() {
                        $func_32_sse2(
                            bottom_y.add(pos),
                            r_u.add(64),
                            r_v.add(64),
                            bottom_dst.add(pos * $xstep),
                        );
                    }
                    pos += 32;
                    uv_pos += 16;
                }
                if len > 1 {
                    let left_over = ((len as usize + 1) >> 1) - (pos >> 1);
                    let tail = len as usize - pos;
                    let mut tmp_top = [0u8; 32];
                    let mut tmp_top_dst = MaybeUninit::<[u8; 4 * 32]>::uninit();
                    let tmp_top_dst_ptr = tmp_top_dst.as_mut_ptr() as *mut u8;
                    debug_assert!(left_over > 0);
                    upsample_last_block(top_u.add(uv_pos), cur_u.add(uv_pos), left_over, r_u);
                    upsample_last_block(top_v.add(uv_pos), cur_v.add(uv_pos), left_over, r_v);
                    ptr::copy_nonoverlapping(top_y.add(pos), tmp_top.as_mut_ptr(), tail);
                    $func_32_sse2(tmp_top.as_ptr(), r_u, r_v, tmp_top_dst_ptr);
                    ptr::copy_nonoverlapping(
                        tmp_top_dst_ptr,
                        top_dst.add(pos * $xstep),
                        tail * $xstep,
                    );
                    if !bottom_y.is_null() {
                        let mut tmp_bottom = [0u8; 32];
                        let mut tmp_bottom_dst = MaybeUninit::<[u8; 4 * 32]>::uninit();
                        let tmp_bottom_dst_ptr = tmp_bottom_dst.as_mut_ptr() as *mut u8;
                        ptr::copy_nonoverlapping(bottom_y.add(pos), tmp_bottom.as_mut_ptr(), tail);
                        $func_32_sse2(
                            tmp_bottom.as_ptr(),
                            r_u.add(64),
                            r_v.add(64),
                            tmp_bottom_dst_ptr,
                        );
                        ptr::copy_nonoverlapping(
                            tmp_bottom_dst_ptr,
                            bottom_dst.add(pos * $xstep),
                            tail * $xstep,
                        );
                    }
                }
            }
        }
    };
}

/// SSE2 variants of the fancy upsampler.
#[cfg(all(target_feature = "sse2", feature = "fancy_upsampling"))]
sse2_upsample_func!(UpsampleRgbaLinePair_SSE2, vp8_yuv_to_rgba, VP8YuvToRgba32_SSE2, 4, u8);
#[cfg(all(target_feature = "sse2", feature = "fancy_upsampling"))]
sse2_upsample_func!(UpsampleBgraLinePair_SSE2, vp8_yuv_to_bgra, VP8YuvToBgra32_SSE2, 4, u8);

#[cfg(all(
    target_feature = "sse2",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
sse2_upsample_func!(UpsampleRgbLinePair_SSE2, vp8_yuv_to_rgb, VP8YuvToRgb32_SSE2, 3, c_int);
#[cfg(all(
    target_feature = "sse2",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
sse2_upsample_func!(UpsampleBgrLinePair_SSE2, vp8_yuv_to_bgr, VP8YuvToBgr32_SSE2, 3, c_int);
#[cfg(all(
    target_feature = "sse2",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
sse2_upsample_func!(UpsampleArgbLinePair_SSE2, vp8_yuv_to_argb, VP8YuvToArgb32_SSE2, 4, u8);
#[cfg(all(
    target_feature = "sse2",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
sse2_upsample_func!(
    UpsampleRgba4444LinePair_SSE2,
    vp8_yuv_to_rgba4444,
    VP8YuvToRgba444432_SSE2,
    2,
    c_int
);
#[cfg(all(
    target_feature = "sse2",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
sse2_upsample_func!(
    UpsampleRgb565LinePair_SSE2,
    vp8_yuv_to_rgb565,
    VP8YuvToRgb56532_SSE2,
    2,
    c_int
);

//------------------------------------------------------------------------------
// AVX2 256-bit fused fancy upsampling + YUV-to-RGB/RGBA kernels

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "fancy_upsampling"))]
macro_rules! upsample_64_avx2 {
    ($r1:expr, $r2:expr, $need_bot:expr) => {{
        let one = _mm256_set1_epi8(1);
        let a = _mm256_loadu_si256($r1 as *const __m256i);
        let b = _mm256_loadu_si256($r1.add(1) as *const __m256i);
        let c = _mm256_loadu_si256($r2 as *const __m256i);
        let d = _mm256_loadu_si256($r2.add(1) as *const __m256i);

        let s = _mm256_avg_epu8(a, d);
        let t = _mm256_avg_epu8(b, c);
        let st = _mm256_xor_si256(s, t);
        let ad = _mm256_xor_si256(a, d);
        let bc = _mm256_xor_si256(b, c);

        let t1 = _mm256_or_si256(ad, bc);
        let t2 = _mm256_or_si256(t1, st);
        let t3 = _mm256_and_si256(t2, one);
        let t4 = _mm256_avg_epu8(s, t);
        let k = _mm256_sub_epi8(t4, t3);

        let d1_0 = _mm256_avg_epu8(k, t);
        let d1_1 = _mm256_and_si256(bc, st);
        let d1_2 = _mm256_xor_si256(k, t);
        let d1_3 = _mm256_and_si256(_mm256_or_si256(d1_1, d1_2), one);
        let diag1 = _mm256_sub_epi8(d1_0, d1_3);

        let d2_0 = _mm256_avg_epu8(k, s);
        let d2_1 = _mm256_and_si256(ad, st);
        let d2_2 = _mm256_xor_si256(k, s);
        let d2_3 = _mm256_and_si256(_mm256_or_si256(d2_1, d2_2), one);
        let diag2 = _mm256_sub_epi8(d2_0, d2_3);

        let t_a = _mm256_avg_epu8(a, diag1);
        let t_b = _mm256_avg_epu8(b, diag2);
        let top_lo = _mm256_unpacklo_epi8(t_a, t_b);
        let top_hi = _mm256_unpackhi_epi8(t_a, t_b);

        if $need_bot {
            let b_a = _mm256_avg_epu8(c, diag2);
            let b_b = _mm256_avg_epu8(d, diag1);
            let bot_lo = _mm256_unpacklo_epi8(b_a, b_b);
            let bot_hi = _mm256_unpackhi_epi8(b_a, b_b);
            (top_lo, top_hi, bot_lo, bot_hi)
        } else {
            (top_lo, top_hi, top_lo, top_hi)
        }
    }};
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "fancy_upsampling"))]
macro_rules! yuv444_to_rgb16_avx2 {
    ($y128:expr, $u128:expr, $v128:expr) => {{
        let y0 = _mm256_slli_epi16(_mm256_cvtepu8_epi16($y128), 8);
        let u0 = _mm256_slli_epi16(_mm256_cvtepu8_epi16($u128), 8);
        let v0 = _mm256_slli_epi16(_mm256_cvtepu8_epi16($v128), 8);

        let k19077 = _mm256_set1_epi16(19077);
        let k26149 = _mm256_set1_epi16(26149);
        let k14234 = _mm256_set1_epi16(14234);
        let k33050 = _mm256_set1_epi16(33050u16 as i16);
        let k17685 = _mm256_set1_epi16(17685);
        let k6419 = _mm256_set1_epi16(6419);
        let k13320 = _mm256_set1_epi16(13320);
        let k8708 = _mm256_set1_epi16(8708);

        let y1 = _mm256_mulhi_epu16(y0, k19077);

        let r0 = _mm256_mulhi_epu16(v0, k26149);
        let r1 = _mm256_sub_epi16(y1, k14234);
        let r2 = _mm256_add_epi16(r1, r0);

        let g0 = _mm256_mulhi_epu16(u0, k6419);
        let g1 = _mm256_mulhi_epu16(v0, k13320);
        let g2 = _mm256_add_epi16(y1, k8708);
        let g3 = _mm256_add_epi16(g0, g1);
        let g4 = _mm256_sub_epi16(g2, g3);

        let b0 = _mm256_mulhi_epu16(u0, k33050);
        let b1 = _mm256_adds_epu16(b0, y1);
        let b2 = _mm256_subs_epu16(b1, k17685);

        let r = _mm256_srai_epi16(r2, 6);
        let g = _mm256_srai_epi16(g4, 6);
        let b = _mm256_srli_epi16(b2, 6);
        (r, g, b)
    }};
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "fancy_upsampling"))]
macro_rules! pack_and_store4_avx2 {
    ($c0:expr, $c1:expr, $c2:expr, $c3:expr, $dst:expr) => {{
        let rb = _mm256_packus_epi16($c0, $c2);
        let ga = _mm256_packus_epi16($c1, $c3);
        let rg = _mm256_unpacklo_epi8(rb, ga);
        let ba = _mm256_unpackhi_epi8(rb, ga);
        let p0 = _mm256_unpacklo_epi16(rg, ba);
        let p1 = _mm256_unpackhi_epi16(rg, ba);
        let out0 = _mm256_permute2x128_si256(p0, p1, 0x20);
        let out1 = _mm256_permute2x128_si256(p0, p1, 0x31);
        _mm256_storeu_si256($dst as *mut __m256i, out0);
        _mm256_storeu_si256($dst.add(32) as *mut __m256i, out1);
    }};
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "fancy_upsampling"))]
macro_rules! convert_store4_16_avx2 {
    ($y_ptr:expr, $u128:expr, $v128:expr, $dst:expr, $mode:expr) => {{
        let y128 = _mm_loadu_si128($y_ptr as *const __m128i);
        let (r, g, b) = yuv444_to_rgb16_avx2!(y128, $u128, $v128);
        // Any i16 >= 255 saturates to 255 in packus_epi16; 19077 CSEs with k19077.
        let alpha = _mm256_set1_epi16(19077);
        if $mode == 0 {
            pack_and_store4_avx2!(r, g, b, alpha, $dst);
        } else if $mode == 1 {
            pack_and_store4_avx2!(b, g, r, alpha, $dst);
        } else {
            pack_and_store4_avx2!(alpha, r, g, b, $dst);
        }
    }};
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "fancy_upsampling"))]
macro_rules! store4_64_avx2 {
    ($y_ptr:expr, $u_lo:expr, $u_hi:expr, $v_lo:expr, $v_hi:expr, $dst:expr, $mode:expr) => {{
        convert_store4_16_avx2!(
            $y_ptr,
            _mm256_castsi256_si128($u_lo),
            _mm256_castsi256_si128($v_lo),
            $dst,
            $mode
        );
        convert_store4_16_avx2!(
            $y_ptr.add(32),
            _mm256_extracti128_si256($u_lo, 1),
            _mm256_extracti128_si256($v_lo, 1),
            $dst.add(32 * 4),
            $mode
        );
        convert_store4_16_avx2!(
            $y_ptr.add(16),
            _mm256_castsi256_si128($u_hi),
            _mm256_castsi256_si128($v_hi),
            $dst.add(16 * 4),
            $mode
        );
        convert_store4_16_avx2!(
            $y_ptr.add(48),
            _mm256_extracti128_si256($u_hi, 1),
            _mm256_extracti128_si256($v_hi, 1),
            $dst.add(48 * 4),
            $mode
        );
    }};
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "sse2",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
macro_rules! convert_store3_32_avx2 {
    ($y_ptr:expr, $u0:expr, $u1:expr, $v0:expr, $v1:expr, $dst:expr, $is_bgr:expr) => {{
        let (r01, g01, b01) =
            yuv444_to_rgb16_avx2!(_mm_loadu_si128($y_ptr as *const __m128i), $u0, $v0);
        let (r23, g23, b23) =
            yuv444_to_rgb16_avx2!(_mm_loadu_si128($y_ptr.add(16) as *const __m128i), $u1, $v1);
        let (c0_lo, c0_hi, c2_lo, c2_hi) =
            if $is_bgr { (b01, b23, r01, r23) } else { (r01, r23, b01, b23) };
        let p0 = _mm256_permute4x64_epi64(_mm256_packus_epi16(c0_lo, c0_hi), 0xD8);
        let p1 = _mm256_permute4x64_epi64(_mm256_packus_epi16(g01, g23), 0xD8);
        let p2 = _mm256_permute4x64_epi64(_mm256_packus_epi16(c2_lo, c2_hi), 0xD8);
        let [out0, out1, out2, out3, out4, out5] = vp8_planar_to24b_sse2([
            _mm256_castsi256_si128(p0),
            _mm256_extracti128_si256(p0, 1),
            _mm256_castsi256_si128(p1),
            _mm256_extracti128_si256(p1, 1),
            _mm256_castsi256_si128(p2),
            _mm256_extracti128_si256(p2, 1),
        ]);
        _mm_storeu_si128($dst.add(0) as *mut __m128i, out0);
        _mm_storeu_si128($dst.add(16) as *mut __m128i, out1);
        _mm_storeu_si128($dst.add(32) as *mut __m128i, out2);
        _mm_storeu_si128($dst.add(48) as *mut __m128i, out3);
        _mm_storeu_si128($dst.add(64) as *mut __m128i, out4);
        _mm_storeu_si128($dst.add(80) as *mut __m128i, out5);
    }};
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "sse2",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
macro_rules! store3_64_avx2 {
    ($y_ptr:expr, $u_lo:expr, $u_hi:expr, $v_lo:expr, $v_hi:expr, $dst:expr, $is_bgr:expr) => {{
        convert_store3_32_avx2!(
            $y_ptr,
            _mm256_castsi256_si128($u_lo),
            _mm256_castsi256_si128($u_hi),
            _mm256_castsi256_si128($v_lo),
            _mm256_castsi256_si128($v_hi),
            $dst,
            $is_bgr
        );
        convert_store3_32_avx2!(
            $y_ptr.add(32),
            _mm256_extracti128_si256($u_lo, 1),
            _mm256_extracti128_si256($u_hi, 1),
            _mm256_extracti128_si256($v_lo, 1),
            _mm256_extracti128_si256($v_hi, 1),
            $dst.add(32 * 3),
            $is_bgr
        );
    }};
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "fancy_upsampling"))]
macro_rules! avx2_upsample_func {
    (
        $func_name:ident,
        $func:expr,
        $func_32_sse2:expr,
        $xstep:expr,
        $func_type:ty,
        $store64:ident,
        $mode:expr
    ) => {
        #[target_feature(enable = "avx2")]
        unsafe fn $func_name(
            top_y: *const u8,
            bottom_y: *const u8,
            top_u: *const u8,
            top_v: *const u8,
            cur_u: *const u8,
            cur_v: *const u8,
            top_dst: *mut u8,
            bottom_dst: *mut u8,
            len: c_int,
        ) {
            unsafe {
                debug_assert!(!top_y.is_null());
                {
                    let u_diag = ((*top_u.add(0) as c_int + *cur_u.add(0) as c_int) >> 1) + 1;
                    let v_diag = ((*top_v.add(0) as c_int + *cur_v.add(0) as c_int) >> 1) + 1;
                    let u0_t = (*top_u.add(0) as c_int + u_diag) >> 1;
                    let v0_t = (*top_v.add(0) as c_int + v_diag) >> 1;
                    $func(
                        *top_y.add(0) as $func_type,
                        u0_t as $func_type,
                        v0_t as $func_type,
                        top_dst,
                    );
                    if !bottom_y.is_null() {
                        let u0_b = (*cur_u.add(0) as c_int + u_diag) >> 1;
                        let v0_b = (*cur_v.add(0) as c_int + v_diag) >> 1;
                        $func(
                            *bottom_y.add(0) as $func_type,
                            u0_b as $func_type,
                            v0_b as $func_type,
                            bottom_dst,
                        );
                    }
                }
                let mut pos = 1usize;
                let mut uv_pos = 0usize;
                if !bottom_y.is_null() {
                    while pos + 64 + 1 <= len as usize {
                        let (tu_lo, tu_hi, bu_lo, bu_hi) =
                            upsample_64_avx2!(top_u.add(uv_pos), cur_u.add(uv_pos), true);
                        let (tv_lo, tv_hi, bv_lo, bv_hi) =
                            upsample_64_avx2!(top_v.add(uv_pos), cur_v.add(uv_pos), true);
                        $store64!(
                            top_y.add(pos),
                            tu_lo,
                            tu_hi,
                            tv_lo,
                            tv_hi,
                            top_dst.add(pos * $xstep),
                            $mode
                        );
                        $store64!(
                            bottom_y.add(pos),
                            bu_lo,
                            bu_hi,
                            bv_lo,
                            bv_hi,
                            bottom_dst.add(pos * $xstep),
                            $mode
                        );
                        pos += 64;
                        uv_pos += 32;
                    }
                } else {
                    while pos + 64 + 1 <= len as usize {
                        let (tu_lo, tu_hi, _, _) =
                            upsample_64_avx2!(top_u.add(uv_pos), cur_u.add(uv_pos), false);
                        let (tv_lo, tv_hi, _, _) =
                            upsample_64_avx2!(top_v.add(uv_pos), cur_v.add(uv_pos), false);
                        $store64!(
                            top_y.add(pos),
                            tu_lo,
                            tu_hi,
                            tv_lo,
                            tv_hi,
                            top_dst.add(pos * $xstep),
                            $mode
                        );
                        pos += 64;
                        uv_pos += 32;
                    }
                }

                let mut uv_buf = MaybeUninit::<AlignedUvBuf>::uninit();
                let r_u = uv_buf.as_mut_ptr() as *mut u8;
                let r_v = r_u.add(32);
                if pos + 32 + 1 <= len as usize {
                    upsample_32_pixels(top_u.add(uv_pos), cur_u.add(uv_pos), r_u);
                    upsample_32_pixels(top_v.add(uv_pos), cur_v.add(uv_pos), r_v);
                    $func_32_sse2(top_y.add(pos), r_u, r_v, top_dst.add(pos * $xstep));
                    if !bottom_y.is_null() {
                        $func_32_sse2(
                            bottom_y.add(pos),
                            r_u.add(64),
                            r_v.add(64),
                            bottom_dst.add(pos * $xstep),
                        );
                    }
                    pos += 32;
                    uv_pos += 16;
                }
                if len > 1 {
                    let left_over = ((len as usize + 1) >> 1) - (pos >> 1);
                    let tail = len as usize - pos;
                    let mut tmp_top = [0u8; 32];
                    let mut tmp_top_dst = MaybeUninit::<[u8; 4 * 32]>::uninit();
                    let tmp_top_dst_ptr = tmp_top_dst.as_mut_ptr() as *mut u8;
                    debug_assert!(left_over > 0);
                    upsample_last_block(top_u.add(uv_pos), cur_u.add(uv_pos), left_over, r_u);
                    upsample_last_block(top_v.add(uv_pos), cur_v.add(uv_pos), left_over, r_v);
                    ptr::copy_nonoverlapping(top_y.add(pos), tmp_top.as_mut_ptr(), tail);
                    $func_32_sse2(tmp_top.as_ptr(), r_u, r_v, tmp_top_dst_ptr);
                    ptr::copy_nonoverlapping(
                        tmp_top_dst_ptr,
                        top_dst.add(pos * $xstep),
                        tail * $xstep,
                    );
                    if !bottom_y.is_null() {
                        let mut tmp_bottom = [0u8; 32];
                        let mut tmp_bottom_dst = MaybeUninit::<[u8; 4 * 32]>::uninit();
                        let tmp_bottom_dst_ptr = tmp_bottom_dst.as_mut_ptr() as *mut u8;
                        ptr::copy_nonoverlapping(bottom_y.add(pos), tmp_bottom.as_mut_ptr(), tail);
                        $func_32_sse2(
                            tmp_bottom.as_ptr(),
                            r_u.add(64),
                            r_v.add(64),
                            tmp_bottom_dst_ptr,
                        );
                        ptr::copy_nonoverlapping(
                            tmp_bottom_dst_ptr,
                            bottom_dst.add(pos * $xstep),
                            tail * $xstep,
                        );
                    }
                }
            }
        }
    };
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "fancy_upsampling"))]
avx2_upsample_func!(
    UpsampleRgbaLinePair_AVX2,
    vp8_yuv_to_rgba,
    VP8YuvToRgba32_SSE2,
    4,
    u8,
    store4_64_avx2,
    0
);
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "fancy_upsampling"))]
avx2_upsample_func!(
    UpsampleBgraLinePair_AVX2,
    vp8_yuv_to_bgra,
    VP8YuvToBgra32_SSE2,
    4,
    u8,
    store4_64_avx2,
    1
);
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "sse2",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
avx2_upsample_func!(
    UpsampleArgbLinePair_AVX2,
    vp8_yuv_to_argb,
    VP8YuvToArgb32_SSE2,
    4,
    u8,
    store4_64_avx2,
    2
);
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "sse2",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
avx2_upsample_func!(
    UpsampleRgbLinePair_AVX2,
    vp8_yuv_to_rgb,
    VP8YuvToRgb32_SSE2,
    3,
    c_int,
    store3_64_avx2,
    false
);
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "sse2",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
avx2_upsample_func!(
    UpsampleBgrLinePair_AVX2,
    vp8_yuv_to_bgr,
    VP8YuvToBgr32_SSE2,
    3,
    c_int,
    store3_64_avx2,
    true
);

//------------------------------------------------------------------------------
// Entry point

#[cfg(all(target_feature = "sse2", feature = "fancy_upsampling"))]
pub unsafe fn WebPInitUpsamplersSSE2() {
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if WEBP_USE_AVX2 && cpu_has_feature(CPUFeature::Avx2) {
            WebPUpsamplers[WebpCspMode::MODE_RGBA as usize] = Some(UpsampleRgbaLinePair_AVX2);
            WebPUpsamplers[WebpCspMode::MODE_BGRA as usize] = Some(UpsampleBgraLinePair_AVX2);
            WebPUpsamplers[WebpCspMode::MODE_rgbA as usize] = Some(UpsampleRgbaLinePair_AVX2);
            WebPUpsamplers[WebpCspMode::MODE_bgrA as usize] = Some(UpsampleBgraLinePair_AVX2);
            #[cfg(not(feature = "webp_reduce_csp"))]
            {
                WebPUpsamplers[WebpCspMode::MODE_RGB as usize] = Some(UpsampleRgbLinePair_AVX2);
                WebPUpsamplers[WebpCspMode::MODE_BGR as usize] = Some(UpsampleBgrLinePair_AVX2);
                WebPUpsamplers[WebpCspMode::MODE_ARGB as usize] = Some(UpsampleArgbLinePair_AVX2);
                WebPUpsamplers[WebpCspMode::MODE_Argb as usize] = Some(UpsampleArgbLinePair_AVX2);
                WebPUpsamplers[WebpCspMode::MODE_RGB_565 as usize] =
                    Some(UpsampleRgb565LinePair_SSE2);
                WebPUpsamplers[WebpCspMode::MODE_RGBA_4444 as usize] =
                    Some(UpsampleRgba4444LinePair_SSE2);
                WebPUpsamplers[WebpCspMode::MODE_rgbA_4444 as usize] =
                    Some(UpsampleRgba4444LinePair_SSE2);
            }
            return;
        }
        WebPUpsamplers[WebpCspMode::MODE_RGBA as usize] = Some(UpsampleRgbaLinePair_SSE2);
        WebPUpsamplers[WebpCspMode::MODE_BGRA as usize] = Some(UpsampleBgraLinePair_SSE2);
        WebPUpsamplers[WebpCspMode::MODE_rgbA as usize] = Some(UpsampleRgbaLinePair_SSE2);
        WebPUpsamplers[WebpCspMode::MODE_bgrA as usize] = Some(UpsampleBgraLinePair_SSE2);
        #[cfg(not(feature = "webp_reduce_csp"))]
        {
            WebPUpsamplers[WebpCspMode::MODE_RGB as usize] = Some(UpsampleRgbLinePair_SSE2);
            WebPUpsamplers[WebpCspMode::MODE_BGR as usize] = Some(UpsampleBgrLinePair_SSE2);
            WebPUpsamplers[WebpCspMode::MODE_ARGB as usize] = Some(UpsampleArgbLinePair_SSE2);
            WebPUpsamplers[WebpCspMode::MODE_Argb as usize] = Some(UpsampleArgbLinePair_SSE2);
            WebPUpsamplers[WebpCspMode::MODE_RGB_565 as usize] = Some(UpsampleRgb565LinePair_SSE2);
            WebPUpsamplers[WebpCspMode::MODE_RGBA_4444 as usize] =
                Some(UpsampleRgba4444LinePair_SSE2);
            WebPUpsamplers[WebpCspMode::MODE_rgbA_4444 as usize] =
                Some(UpsampleRgba4444LinePair_SSE2);
        }
    }
}

//------------------------------------------------------------------------------

#[cfg(target_feature = "sse2")]
macro_rules! yuv444_func {
    ($func_name:ident, $func:expr, $func_c:expr, $xstep:expr) => {
        unsafe fn $func_name(
            y: *const u8, // WEBP_RESTRICT
            u: *const u8, // WEBP_RESTRICT
            v: *const u8, // WEBP_RESTRICT
            dst: *mut u8, // WEBP_RESTRICT
            len: c_int,
        ) {
            unsafe {
                let max_len = (len & !31) as usize;
                let mut i = 0;
                while i < max_len {
                    $func(y.add(i), u.add(i), v.add(i), dst.add(i * $xstep));
                    i += 32;
                }
                if i < len as usize {
                    /* C-fallback */
                    $func_c(y.add(i), u.add(i), v.add(i), dst.add(i * $xstep), len - i as c_int);
                }
            }
        }
    };
}

#[cfg(target_feature = "sse2")]
yuv444_func!(Yuv444ToRgba_SSE2, VP8YuvToRgba32_SSE2, WebPYuv444ToRgba_C, 4);
#[cfg(target_feature = "sse2")]
yuv444_func!(Yuv444ToBgra_SSE2, VP8YuvToBgra32_SSE2, WebPYuv444ToBgra_C, 4);
#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_csp")))]
yuv444_func!(Yuv444ToRgb_SSE2, VP8YuvToRgb32_SSE2, WebPYuv444ToRgb_C, 3);
#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_csp")))]
yuv444_func!(Yuv444ToBgr_SSE2, VP8YuvToBgr32_SSE2, WebPYuv444ToBgr_C, 3);
#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_csp")))]
yuv444_func!(Yuv444ToArgb_SSE2, VP8YuvToArgb32_SSE2, WebPYuv444ToArgb_C, 4);
#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_csp")))]
yuv444_func!(Yuv444ToRgba4444_SSE2, VP8YuvToRgba444432_SSE2, WebPYuv444ToRgba4444_C, 2);
#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_csp")))]
yuv444_func!(Yuv444ToRgb565_SSE2, VP8YuvToRgb56532_SSE2, WebPYuv444ToRgb565_C, 2);

#[cfg(target_feature = "sse2")]
pub unsafe fn WebPInitYUV444ConvertersSSE2() {
    unsafe {
        WebPYUV444Converters[WebpCspMode::MODE_RGBA as usize] = Some(Yuv444ToRgba_SSE2);
        WebPYUV444Converters[WebpCspMode::MODE_BGRA as usize] = Some(Yuv444ToBgra_SSE2);
        WebPYUV444Converters[WebpCspMode::MODE_rgbA as usize] = Some(Yuv444ToRgba_SSE2);
        WebPYUV444Converters[WebpCspMode::MODE_bgrA as usize] = Some(Yuv444ToBgra_SSE2);
        #[cfg(not(feature = "webp_reduce_csp"))]
        {
            WebPYUV444Converters[WebpCspMode::MODE_RGB as usize] = Some(Yuv444ToRgb_SSE2);
            WebPYUV444Converters[WebpCspMode::MODE_BGR as usize] = Some(Yuv444ToBgr_SSE2);
            WebPYUV444Converters[WebpCspMode::MODE_ARGB as usize] = Some(Yuv444ToArgb_SSE2);
            WebPYUV444Converters[WebpCspMode::MODE_RGBA_4444 as usize] =
                Some(Yuv444ToRgba4444_SSE2);
            WebPYUV444Converters[WebpCspMode::MODE_RGB_565 as usize] = Some(Yuv444ToRgb565_SSE2);
            WebPYUV444Converters[WebpCspMode::MODE_Argb as usize] = Some(Yuv444ToArgb_SSE2);
            WebPYUV444Converters[WebpCspMode::MODE_rgbA_4444 as usize] =
                Some(Yuv444ToRgba4444_SSE2);
        }
    }
}

#[cfg(not(target_feature = "sse2"))]
pub unsafe fn WebPInitYUV444ConvertersSSE2() {}

#[cfg(not(all(target_feature = "sse2", feature = "fancy_upsampling")))]
pub unsafe fn WebPInitUpsamplersSSE2() {}

// This test module is added as a part of the Rust port.
#[cfg(test)]
#[cfg(target_feature = "sse2")]
mod tests {
    use super::*;
    #[cfg(all(feature = "fancy_upsampling", not(feature = "webp_reduce_csp")))]
    use crate::dsp::{
        upsample_argb_line_pair_rust, upsample_bgr_line_pair_rust, upsample_rgb565_line_pair_rust,
        upsample_rgb_line_pair_rust, upsample_rgba4444_line_pair_rust,
    };
    #[cfg(feature = "fancy_upsampling")]
    use crate::dsp::{upsample_bgra_line_pair_rust, upsample_rgba_line_pair_rust};
    use googletest::prelude::*;

    #[cfg(feature = "fancy_upsampling")]
    #[gtest]
    fn test_upsample_line_pair_sse2() -> Result<()> {
        let len = 32 + 15; // > 32 to test loop and edge cases
        let width = len;

        // Input buffers
        let mut top_y = vec![0u8; width as usize];
        let mut bottom_y = vec![0u8; width as usize];
        let mut top_u = vec![0u8; width as usize];
        let mut top_v = vec![0u8; width as usize];
        let mut cur_u = vec![0u8; width as usize];
        let mut cur_v = vec![0u8; width as usize];

        // Fill with random-ish data
        for i in 0..width as usize {
            top_y[i] = (i * 13) as u8;
            bottom_y[i] = (i * 17) as u8;
            top_u[i] = (i * 7) as u8;
            top_v[i] = (i * 11) as u8;
            cur_u[i] = (i * 3) as u8;
            cur_v[i] = (i * 5) as u8;
        }

        // Output buffers
        // Max bytes per pixel is 4 (RGBA/ARGB)
        let mut top_dst_c = vec![0u8; (width * 4) as usize];
        let mut bottom_dst_c = vec![0u8; (width * 4) as usize];
        let mut top_dst_sse2 = vec![0u8; (width * 4) as usize];
        let mut bottom_dst_sse2 = vec![0u8; (width * 4) as usize];

        unsafe {
            // Test RGBA
            upsample_rgba_line_pair_rust(
                top_y.as_ptr(),
                bottom_y.as_ptr(),
                top_u.as_ptr(),
                top_v.as_ptr(),
                cur_u.as_ptr(),
                cur_v.as_ptr(),
                top_dst_c.as_mut_ptr(),
                bottom_dst_c.as_mut_ptr(),
                len,
            );

            UpsampleRgbaLinePair_SSE2(
                top_y.as_ptr(),
                bottom_y.as_ptr(),
                top_u.as_ptr(),
                top_v.as_ptr(),
                cur_u.as_ptr(),
                cur_v.as_ptr(),
                top_dst_sse2.as_mut_ptr(),
                bottom_dst_sse2.as_mut_ptr(),
                len,
            );

            verify_eq!(top_dst_c, top_dst_sse2)?;
            verify_eq!(bottom_dst_c, bottom_dst_sse2)?;

            // Test BGRA
            upsample_bgra_line_pair_rust(
                top_y.as_ptr(),
                bottom_y.as_ptr(),
                top_u.as_ptr(),
                top_v.as_ptr(),
                cur_u.as_ptr(),
                cur_v.as_ptr(),
                top_dst_c.as_mut_ptr(),
                bottom_dst_c.as_mut_ptr(),
                len,
            );

            UpsampleBgraLinePair_SSE2(
                top_y.as_ptr(),
                bottom_y.as_ptr(),
                top_u.as_ptr(),
                top_v.as_ptr(),
                cur_u.as_ptr(),
                cur_v.as_ptr(),
                top_dst_sse2.as_mut_ptr(),
                bottom_dst_sse2.as_mut_ptr(),
                len,
            );

            verify_eq!(top_dst_c, top_dst_sse2)?;
            verify_eq!(bottom_dst_c, bottom_dst_sse2)?;

            #[cfg(not(feature = "webp_reduce_csp"))]
            {
                // Test RGB (3 bytes)
                upsample_rgb_line_pair_rust(
                    top_y.as_ptr(),
                    bottom_y.as_ptr(),
                    top_u.as_ptr(),
                    top_v.as_ptr(),
                    cur_u.as_ptr(),
                    cur_v.as_ptr(),
                    top_dst_c.as_mut_ptr(),
                    bottom_dst_c.as_mut_ptr(),
                    len,
                );

                UpsampleRgbLinePair_SSE2(
                    top_y.as_ptr(),
                    bottom_y.as_ptr(),
                    top_u.as_ptr(),
                    top_v.as_ptr(),
                    cur_u.as_ptr(),
                    cur_v.as_ptr(),
                    top_dst_sse2.as_mut_ptr(),
                    bottom_dst_sse2.as_mut_ptr(),
                    len,
                );

                verify_eq!(top_dst_c[..len as usize * 3], top_dst_sse2[..len as usize * 3])?;
                verify_eq!(bottom_dst_c[..len as usize * 3], bottom_dst_sse2[..len as usize * 3])?;

                // Test BGR (3 bytes)
                upsample_bgr_line_pair_rust(
                    top_y.as_ptr(),
                    bottom_y.as_ptr(),
                    top_u.as_ptr(),
                    top_v.as_ptr(),
                    cur_u.as_ptr(),
                    cur_v.as_ptr(),
                    top_dst_c.as_mut_ptr(),
                    bottom_dst_c.as_mut_ptr(),
                    len,
                );

                UpsampleBgrLinePair_SSE2(
                    top_y.as_ptr(),
                    bottom_y.as_ptr(),
                    top_u.as_ptr(),
                    top_v.as_ptr(),
                    cur_u.as_ptr(),
                    cur_v.as_ptr(),
                    top_dst_sse2.as_mut_ptr(),
                    bottom_dst_sse2.as_mut_ptr(),
                    len,
                );

                verify_eq!(top_dst_c[..len as usize * 3], top_dst_sse2[..len as usize * 3])?;
                verify_eq!(bottom_dst_c[..len as usize * 3], bottom_dst_sse2[..len as usize * 3])?;

                // Test ARGB
                upsample_argb_line_pair_rust(
                    top_y.as_ptr(),
                    bottom_y.as_ptr(),
                    top_u.as_ptr(),
                    top_v.as_ptr(),
                    cur_u.as_ptr(),
                    cur_v.as_ptr(),
                    top_dst_c.as_mut_ptr(),
                    bottom_dst_c.as_mut_ptr(),
                    len,
                );

                UpsampleArgbLinePair_SSE2(
                    top_y.as_ptr(),
                    bottom_y.as_ptr(),
                    top_u.as_ptr(),
                    top_v.as_ptr(),
                    cur_u.as_ptr(),
                    cur_v.as_ptr(),
                    top_dst_sse2.as_mut_ptr(),
                    bottom_dst_sse2.as_mut_ptr(),
                    len,
                );
                verify_eq!(top_dst_c, top_dst_sse2)?;
                verify_eq!(bottom_dst_c, bottom_dst_sse2)?;

                // Test RGBA4444 (2 bytes)
                upsample_rgba4444_line_pair_rust(
                    top_y.as_ptr(),
                    bottom_y.as_ptr(),
                    top_u.as_ptr(),
                    top_v.as_ptr(),
                    cur_u.as_ptr(),
                    cur_v.as_ptr(),
                    top_dst_c.as_mut_ptr(),
                    bottom_dst_c.as_mut_ptr(),
                    len,
                );

                UpsampleRgba4444LinePair_SSE2(
                    top_y.as_ptr(),
                    bottom_y.as_ptr(),
                    top_u.as_ptr(),
                    top_v.as_ptr(),
                    cur_u.as_ptr(),
                    cur_v.as_ptr(),
                    top_dst_sse2.as_mut_ptr(),
                    bottom_dst_sse2.as_mut_ptr(),
                    len,
                );
                verify_eq!(top_dst_c[..len as usize * 2], top_dst_sse2[..len as usize * 2])?;
                verify_eq!(bottom_dst_c[..len as usize * 2], bottom_dst_sse2[..len as usize * 2])?;

                // Test RGB565 (2 bytes)
                upsample_rgb565_line_pair_rust(
                    top_y.as_ptr(),
                    bottom_y.as_ptr(),
                    top_u.as_ptr(),
                    top_v.as_ptr(),
                    cur_u.as_ptr(),
                    cur_v.as_ptr(),
                    top_dst_c.as_mut_ptr(),
                    bottom_dst_c.as_mut_ptr(),
                    len,
                );

                UpsampleRgb565LinePair_SSE2(
                    top_y.as_ptr(),
                    bottom_y.as_ptr(),
                    top_u.as_ptr(),
                    top_v.as_ptr(),
                    cur_u.as_ptr(),
                    cur_v.as_ptr(),
                    top_dst_sse2.as_mut_ptr(),
                    bottom_dst_sse2.as_mut_ptr(),
                    len,
                );
                verify_eq!(top_dst_c[..len as usize * 2], top_dst_sse2[..len as usize * 2])?;
                verify_eq!(bottom_dst_c[..len as usize * 2], bottom_dst_sse2[..len as usize * 2])?;
            }
        }

        Ok(())
    }

    #[gtest]
    fn test_yuv444_sse2() -> Result<()> {
        let len = 32 + 15;
        let width = len;

        let mut y = vec![0u8; width as usize];
        let mut u = vec![0u8; width as usize];
        let mut v = vec![0u8; width as usize];

        for i in 0..width as usize {
            y[i] = (i * 13) as u8;
            u[i] = (i * 7) as u8;
            v[i] = (i * 11) as u8;
        }

        let mut dst_c = vec![0u8; (width * 4) as usize];
        let mut dst_sse2 = vec![0u8; (width * 4) as usize];

        unsafe {
            // Test RGBA
            WebPYuv444ToRgba_C(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst_c.as_mut_ptr(), len);
            Yuv444ToRgba_SSE2(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst_sse2.as_mut_ptr(), len);
            verify_eq!(dst_c, dst_sse2)?;

            // Test BGRA
            WebPYuv444ToBgra_C(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst_c.as_mut_ptr(), len);
            Yuv444ToBgra_SSE2(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst_sse2.as_mut_ptr(), len);
            verify_eq!(dst_c, dst_sse2)?;

            #[cfg(not(feature = "webp_reduce_csp"))]
            {
                // Test RGB
                WebPYuv444ToRgb_C(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst_c.as_mut_ptr(), len);
                Yuv444ToRgb_SSE2(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst_sse2.as_mut_ptr(), len);
                verify_eq!(dst_c[..len as usize * 3], dst_sse2[..len as usize * 3])?;

                // Test BGR
                WebPYuv444ToBgr_C(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst_c.as_mut_ptr(), len);
                Yuv444ToBgr_SSE2(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst_sse2.as_mut_ptr(), len);
                verify_eq!(dst_c[..len as usize * 3], dst_sse2[..len as usize * 3])?;

                // Test ARGB
                WebPYuv444ToArgb_C(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst_c.as_mut_ptr(), len);
                Yuv444ToArgb_SSE2(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst_sse2.as_mut_ptr(), len);
                verify_eq!(dst_c, dst_sse2)?;

                // Test RGBA4444
                WebPYuv444ToRgba4444_C(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst_c.as_mut_ptr(), len);
                Yuv444ToRgba4444_SSE2(
                    y.as_ptr(),
                    u.as_ptr(),
                    v.as_ptr(),
                    dst_sse2.as_mut_ptr(),
                    len,
                );
                verify_eq!(dst_c[..len as usize * 2], dst_sse2[..len as usize * 2])?;

                // Test RGB565
                WebPYuv444ToRgb565_C(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst_c.as_mut_ptr(), len);
                Yuv444ToRgb565_SSE2(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst_sse2.as_mut_ptr(), len);
                verify_eq!(dst_c[..len as usize * 2], dst_sse2[..len as usize * 2])?;
            }
        }

        Ok(())
    }
}
