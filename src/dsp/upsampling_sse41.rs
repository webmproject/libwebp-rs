// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE41 version of YUV to RGB upsampling functions.

#![allow(edition_2024_expr_fragment_specifier)]

use crate::dsp::{
    vp8_yuv_to_bgr, vp8_yuv_to_rgb, WebPUpsampleLinePairFunc, WebPUpsamplers, WebPYUV444Converter,
    WebPYUV444Converters,
};
#[cfg(not(feature = "webp_reduce_csp"))]
use crate::dsp::{WebPYuv444ToBgr_C, WebPYuv444ToRgb_C};
use crate::webp::decode::WebpCspMode;
use libc::{c_int, c_void, memcpy, memset};
use std::ptr;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, _mm_and_si128, _mm_avg_epu8, _mm_loadu_si128, _mm_or_si128, _mm_set1_epi8,
    _mm_store_si128, _mm_sub_epi8, _mm_unpackhi_epi8, _mm_unpacklo_epi8, _mm_xor_si128,
};

#[cfg(all(target_arch = "x86_64", feature = "fancy_upsampling"))]
use crate::dsp::{VP8YuvToBgr32_SSE41, VP8YuvToRgb32_SSE41};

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

/// Computes out = (k + in + 1) / 2 - ((ij & (s^t)) | (k^in)) & 1
#[inline]
#[cfg(all(
    target_arch = "x86_64",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
#[target_feature(enable = "sse4.1")]
unsafe fn get_m(k: __m128i, st: __m128i, one: __m128i, ij: __m128i, in_: __m128i) -> __m128i {
    unsafe {
        let tmp0 = _mm_avg_epu8(k, in_); /* (k + in + 1) / 2 */
        let tmp1 = _mm_and_si128(ij, st); /* (ij) & (s^t) */
        let tmp2 = _mm_xor_si128(k, in_); /* (k^in) */
        let tmp3 = _mm_or_si128(tmp1, tmp2); /* ((ij) & (s^t)) | (k^in) */
        let tmp4 = _mm_and_si128(tmp3, one); /* & 1 -> lsb_correction */
        _mm_sub_epi8(tmp0, tmp4) /* (k + in + 1) / 2 - lsb_correction */
    }
}

/// pack and store two alternating pixel rows
#[inline]
#[cfg(all(
    target_arch = "x86_64",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
#[target_feature(enable = "sse4.1")]
unsafe fn pack_and_store(a: __m128i, b: __m128i, da: __m128i, db: __m128i, out: *mut u8) {
    unsafe {
        let t_a = _mm_avg_epu8(a, da); /* (9a + 3b + 3c +  d + 8) / 16 */
        let t_b = _mm_avg_epu8(b, db); /* (3a + 9b +  c + 3d + 8) / 16 */
        let t_1 = _mm_unpacklo_epi8(t_a, t_b);
        let t_2 = _mm_unpackhi_epi8(t_a, t_b);
        _mm_store_si128(out as *mut __m128i, t_1);
        _mm_store_si128((out as *mut __m128i).add(1), t_2);
    }
}

/// Loads 17 pixels each from rows r1 and r2 and generates 32 pixels.
#[inline]
#[cfg(all(
    target_arch = "x86_64",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
#[target_feature(enable = "sse4.1")]
unsafe fn upsample_32_pixels(r1: *const u8, r2: *const u8, out: *mut u8) {
    unsafe {
        let one = _mm_set1_epi8(1);
        let a = _mm_loadu_si128(r1 as *const __m128i);
        let b = _mm_loadu_si128(r1.add(1) as *const __m128i);
        let c = _mm_loadu_si128(r2 as *const __m128i);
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

        let diag1 = get_m(k, st, one, bc, t); /* diag1 = (a + 3b + 3c + d) / 8 */
        let diag2 = get_m(k, st, one, ad, s); /* diag2 = (3a + b + c + 3d) / 8 */

        /* pack the alternate pixels */
        pack_and_store(a, b, diag1, diag2, out); /* store top */
        pack_and_store(c, d, diag2, diag1, out.add(2 * 32)); /* store bottom */
    }
}

// Turn the macro into a function for reducing code-size when non-critical
#[cfg(all(
    target_arch = "x86_64",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
#[target_feature(enable = "sse4.1")]
unsafe fn upsample_32_pixels_sse41(
    r1: *const u8, /* WEBP_RESTRICT */
    r2: *const u8, /* WEBP_RESTRICT */
    out: *mut u8,  /* WEBP_RESTRICT */
) {
    unsafe {
        upsample_32_pixels(r1, r2, out);
    }
}

#[inline]
#[cfg(all(
    target_arch = "x86_64",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
#[target_feature(enable = "sse4.1")]
unsafe fn upsample_last_block(tb: *const u8, bb: *const u8, num_pixels: usize, out: *mut u8) {
    unsafe {
        let mut r1 = [0u8; 17];
        let mut r2 = [0u8; 17];
        memcpy(r1.as_mut_ptr().cast(), tb.cast(), num_pixels);
        memcpy(r2.as_mut_ptr().cast(), bb.cast(), num_pixels);
        /* replicate last byte */
        memset(
            r1.as_mut_ptr().add(num_pixels).cast(),
            r1[(num_pixels) - 1] as c_int,
            17 - num_pixels,
        );
        memset(
            r2.as_mut_ptr().add(num_pixels).cast(),
            r2[(num_pixels) - 1] as c_int,
            17 - num_pixels,
        );
        /* using the shared function instead of the macro saves ~3k code size in the original C
         * implementation */
        upsample_32_pixels_sse41(r1.as_ptr(), r2.as_ptr(), out);
    }
}

#[inline]
#[cfg(all(
    target_arch = "x86_64",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
#[target_feature(enable = "sse4.1")]
unsafe fn convert2rgb_32(
    func_32_sse41: unsafe fn(*const u8, *const u8, *const u8, *mut u8),
    xstep: usize,
    top_y: *const u8,
    bottom_y: *const u8,
    top_dst: *mut u8,
    bottom_dst: *mut u8,
    cur_x: usize,
    r_u: *const u8,
    r_v: *const u8,
) {
    unsafe {
        func_32_sse41(top_y.add(cur_x), r_u, r_v, top_dst.add(cur_x * xstep));
        if !bottom_y.is_null() {
            func_32_sse41(
                bottom_y.add(cur_x),
                r_u.add(64),
                r_v.add(64),
                bottom_dst.add(cur_x * xstep),
            );
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
macro_rules! sse4_upsample_func {
    ($func_name:ident, $func:expr, $func_32_sse41:expr, $xstep:expr) => {
        #[target_feature(enable = "sse4.1")]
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
                let mut uv_buf = [0u8; 14 * 32 + 15];
                let r_u = ((uv_buf.as_mut_ptr() as usize + 15) & !15) as *mut u8;
                let r_v = r_u.add(32);

                debug_assert!(!top_y.is_null());
                {
                    /* Treat the first pixel in regular way */
                    let u_diag = ((*top_u.add(0) as c_int + *cur_u.add(0) as c_int) >> 1) + 1;
                    let v_diag = ((*top_v.add(0) as c_int + *cur_v.add(0) as c_int) >> 1) + 1;
                    let u0_t = (*top_u.add(0) as c_int + u_diag) >> 1;
                    let v0_t = (*top_v.add(0) as c_int + v_diag) >> 1;
                    $func(*top_y.add(0) as c_int, u0_t as c_int, v0_t as c_int, top_dst);
                    if !bottom_y.is_null() {
                        let u0_b = (*cur_u.add(0) as c_int + u_diag) >> 1;
                        let v0_b = (*cur_v.add(0) as c_int + v_diag) >> 1;
                        $func(*bottom_y.add(0) as c_int, u0_b as c_int, v0_b as c_int, bottom_dst);
                    }
                }
                /* For UPSAMPLE_32PIXELS, 17 u/v values must be read-able for each block */
                let mut pos = 1;
                let mut uv_pos = 0;
                while pos + 32 + 1 <= len as usize {
                    upsample_32_pixels(top_u.add(uv_pos), cur_u.add(uv_pos), r_u);
                    upsample_32_pixels(top_v.add(uv_pos), cur_v.add(uv_pos), r_v);
                    convert2rgb_32(
                        $func_32_sse41,
                        $xstep,
                        top_y,
                        bottom_y,
                        top_dst,
                        bottom_dst,
                        pos,
                        r_u,
                        r_v,
                    );
                    pos += 32;
                    uv_pos += 16;
                }
                if len > 1 {
                    let left_over = ((len as usize + 1) >> 1) - (pos >> 1);
                    let tmp_top_dst = r_u.add(4 * 32);
                    let tmp_bottom_dst = tmp_top_dst.add(4 * 32);
                    let tmp_top = tmp_bottom_dst.add(4 * 32);
                    let tmp_bottom =
                        if bottom_y.is_null() { ptr::null_mut() } else { tmp_top.add(32) };
                    debug_assert!(left_over > 0);
                    upsample_last_block(top_u.add(uv_pos), cur_u.add(uv_pos), left_over, r_u);
                    upsample_last_block(top_v.add(uv_pos), cur_v.add(uv_pos), left_over, r_v);
                    memcpy(tmp_top.cast(), top_y.add(pos).cast(), len as usize - pos);
                    if !bottom_y.is_null() {
                        memcpy(tmp_bottom.cast(), bottom_y.add(pos).cast(), len as usize - pos);
                    }
                    convert2rgb_32(
                        $func_32_sse41,
                        $xstep,
                        tmp_top,
                        tmp_bottom,
                        tmp_top_dst,
                        tmp_bottom_dst,
                        0,
                        r_u,
                        r_v,
                    );
                    memcpy(
                        top_dst.add(pos * $xstep).cast(),
                        tmp_top_dst.cast(),
                        (len as usize - pos) * $xstep,
                    );
                    if !bottom_y.is_null() {
                        memcpy(
                            bottom_dst.add(pos * $xstep).cast(),
                            tmp_bottom_dst.cast(),
                            (len as usize - pos) * $xstep,
                        );
                    }
                }
            }
        }
    };
}

/// SSE4 variants of the fancy upsampler.
#[cfg(all(
    target_arch = "x86_64",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
sse4_upsample_func!(UpsampleRgbLinePair_SSE41, vp8_yuv_to_rgb, VP8YuvToRgb32_SSE41, 3);

#[cfg(all(
    target_arch = "x86_64",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
sse4_upsample_func!(UpsampleBgrLinePair_SSE41, vp8_yuv_to_bgr, VP8YuvToBgr32_SSE41, 3);

//------------------------------------------------------------------------------
// Entry point

#[cfg(all(
    target_arch = "x86_64",
    feature = "fancy_upsampling",
    not(feature = "webp_reduce_csp")
))]
pub unsafe fn WebPInitUpsamplersSSE41() {
    unsafe {
        WebPUpsamplers[WebpCspMode::MODE_RGB as usize] = Some(UpsampleRgbLinePair_SSE41);
        WebPUpsamplers[WebpCspMode::MODE_BGR as usize] = Some(UpsampleBgrLinePair_SSE41);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "fancy_upsampling", feature = "webp_reduce_csp"))]
pub unsafe fn WebPInitUpsamplersSSE41() {}

#[cfg(not(all(target_arch = "x86_64", feature = "fancy_upsampling")))]
pub unsafe fn WebPInitUpsamplersSSE41() {}
//------------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", not(feature = "webp_reduce_csp")))]
macro_rules! yuv444_func {
    ($func_name:ident, $func:expr, $func_c:expr, $xstep:expr) => {
        #[target_feature(enable = "sse4.1")]
        unsafe fn $func_name(
            y: *const u8,
            u: *const u8,
            v: *const u8,
            dst: *mut u8,
            len: c_int,
        ) {
            unsafe {
                let max_len = (len & !31) as usize;
                let mut i: usize = 0;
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

#[cfg(all(target_arch = "x86_64", not(feature = "webp_reduce_csp")))]
yuv444_func!(Yuv444ToRgb_SSE41, VP8YuvToRgb32_SSE41, WebPYuv444ToRgb_C, 3);

#[cfg(all(target_arch = "x86_64", not(feature = "webp_reduce_csp")))]
yuv444_func!(Yuv444ToBgr_SSE41, VP8YuvToBgr32_SSE41, WebPYuv444ToBgr_C, 3);

#[cfg(all(target_arch = "x86_64", not(feature = "webp_reduce_csp")))]
pub unsafe fn WebPInitYUV444ConvertersSSE41() {
    unsafe {
        WebPYUV444Converters[WebpCspMode::MODE_RGB as usize] = Some(Yuv444ToRgb_SSE41);
        WebPYUV444Converters[WebpCspMode::MODE_BGR as usize] = Some(Yuv444ToBgr_SSE41);
    }
}

#[cfg(not(all(target_arch = "x86_64", not(feature = "webp_reduce_csp"))))]
pub unsafe fn WebPInitYUV444ConvertersSSE41() {}

// This test module is added as a part of the Rust port.
#[cfg(test)]
#[cfg(target_arch = "x86_64")]
mod tests {
    use super::*;
    #[cfg(all(feature = "fancy_upsampling", not(feature = "webp_reduce_csp")))]
    use crate::dsp::{upsample_bgr_line_pair_rust, upsample_rgb_line_pair_rust};
    use googletest::prelude::*;

    #[cfg(all(feature = "fancy_upsampling", not(feature = "webp_reduce_csp")))]
    #[gtest]
    fn test_upsample_line_pair_sse41() -> Result<()> {
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return Ok(());
        }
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
        // RGB is 3 bytes per pixel
        let mut top_dst_c = vec![0u8; (width * 3) as usize];
        let mut bottom_dst_c = vec![0u8; (width * 3) as usize];
        let mut top_dst_sse41 = vec![0u8; (width * 3) as usize];
        let mut bottom_dst_sse41 = vec![0u8; (width * 3) as usize];

        unsafe {
            // Test RGB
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

            UpsampleRgbLinePair_SSE41(
                top_y.as_ptr(),
                bottom_y.as_ptr(),
                top_u.as_ptr(),
                top_v.as_ptr(),
                cur_u.as_ptr(),
                cur_v.as_ptr(),
                top_dst_sse41.as_mut_ptr(),
                bottom_dst_sse41.as_mut_ptr(),
                len,
            );

            verify_eq!(top_dst_c, top_dst_sse41)?;
            verify_eq!(bottom_dst_c, bottom_dst_sse41)?;

            // Test BGR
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

            UpsampleBgrLinePair_SSE41(
                top_y.as_ptr(),
                bottom_y.as_ptr(),
                top_u.as_ptr(),
                top_v.as_ptr(),
                cur_u.as_ptr(),
                cur_v.as_ptr(),
                top_dst_sse41.as_mut_ptr(),
                bottom_dst_sse41.as_mut_ptr(),
                len,
            );

            verify_eq!(top_dst_c, top_dst_sse41)?;
            verify_eq!(bottom_dst_c, bottom_dst_sse41)?;
        }

        Ok(())
    }

    #[cfg(not(feature = "webp_reduce_csp"))]
    #[gtest]
    fn test_yuv444_sse41() -> Result<()> {
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return Ok(());
        }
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

        let mut dst_c = vec![0u8; (width * 3) as usize];
        let mut dst_sse41 = vec![0u8; (width * 3) as usize];

        unsafe {
            // Test RGB
            WebPYuv444ToRgb_C(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst_c.as_mut_ptr(), len);

            Yuv444ToRgb_SSE41(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst_sse41.as_mut_ptr(), len);

            verify_eq!(dst_c, dst_sse41)?;

            // Test BGR
            WebPYuv444ToBgr_C(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst_c.as_mut_ptr(), len);

            Yuv444ToBgr_SSE41(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst_sse41.as_mut_ptr(), len);

            verify_eq!(dst_c, dst_sse41)?;
        }

        Ok(())
    }
}
