// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! NEON version of YUV to RGB upsampling functions.

#![allow(edition_2024_expr_fragment_specifier)]

use crate::dsp::yuv::{
    vp8_yuv_to_argb, vp8_yuv_to_bgr, vp8_yuv_to_bgra, vp8_yuv_to_rgb, vp8_yuv_to_rgb565,
    vp8_yuv_to_rgba, vp8_yuv_to_rgba4444, YUV_FIX2,
};
use crate::dsp::{WebPUpsampleLinePairFunc, WebPUpsamplers};
use crate::webp::decode::WebpCspMode;
#[cfg(target_feature = "neon")]
use crate::{init_vector3, init_vector4};
use libc::{c_int, c_void, memcpy, memset};
use std::{mem, ptr};

#[cfg(target_feature = "neon")]
use std::arch::aarch64::{
    int16x8_t, uint8x8_t, uint8x8x2_t, uint8x8x3_t, uint8x8x4_t, vaddl_u8, vaddq_u16, vcombine_u8,
    vdup_n_u8, vdupq_n_s16, vld1_s16, vld1_u8, vqaddq_s16, vqdmulhq_lane_s16, vqdmulhq_n_s16,
    vqshrun_n_s16, vqsubq_s16, vreinterpretq_s16_u16, vrhadd_u8, vshl_n_u8, vshll_n_u8,
    vshlq_n_u16, vshrn_n_u16, vsri_n_u8, vst1q_u8, vst2_u8, vst3_u8, vst4_u8, vzip_u8,
};

//-----------------------------------------------------------------------------
// U/V upsampling

/// Loads 9 pixels each from rows r1 and r2 and generates 16 pixels.
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn upsample_16pixels(r1: *const u8, r2: *const u8, out: *mut u8) {
    unsafe {
        let a = vld1_u8(r1);
        let b = vld1_u8(r1.add(1));
        let c = vld1_u8(r2);
        let d = vld1_u8(r2.add(1));
        /* a + b + c + d */

        let ad = vaddl_u8(a, d);
        let bc = vaddl_u8(b, c);
        let abcd = vaddq_u16(ad, bc);
        // 3a + b + c + 3d
        let al = vaddq_u16(abcd, vshlq_n_u16(ad, 1));
        // a + 3b + 3c + d
        let bl = vaddq_u16(abcd, vshlq_n_u16(bc, 1));

        let diag2 = vshrn_n_u16(al, 3);
        let diag1 = vshrn_n_u16(bl, 3);

        let a = vrhadd_u8(a, diag1);
        let b = vrhadd_u8(b, diag2);
        let c = vrhadd_u8(c, diag2);
        let d = vrhadd_u8(d, diag1);

        let a_b = uint8x8x2_t(a, b);
        let c_d = uint8x8x2_t(c, d);

        vst2_u8(out, a_b);
        vst2_u8(out.add(32), c_d);
    }
}

/// Turn the macro into a function for reducing code-size when non-critical
#[cfg(target_feature = "neon")]
unsafe fn upsample_16pixels_neon(
    r1: *const u8, // WEBP_RESTRICT
    r2: *const u8, // WEBP_RESTRICT
    out: *mut u8,  // WEBP_RESTRICT
) {
    unsafe {
        upsample_16pixels(r1, r2, out);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn upsample_last_block(tb: *const u8, bb: *const u8, num_pixels: usize, out: *mut u8) {
    unsafe {
        let mut r1 = [0u8; 9];
        let mut r2 = [0u8; 9];
        memcpy(r1.as_mut_ptr().cast(), tb.cast(), num_pixels);
        memcpy(r2.as_mut_ptr().cast(), bb.cast(), num_pixels);
        /* replicate last byte */
        memset(r1.as_mut_ptr().add(num_pixels).cast(), r1[num_pixels - 1] as c_int, 9 - num_pixels);
        memset(r2.as_mut_ptr().add(num_pixels).cast(), r2[num_pixels - 1] as c_int, 9 - num_pixels);
        upsample_16pixels_neon(r1.as_ptr(), r2.as_ptr(), out);
    }
}

//-----------------------------------------------------------------------------
// YUV->RGB conversion

/// note: we represent the 33050 large constant as 32768 + 282
#[cfg(target_feature = "neon")]
const COEFFS1: [i16; 4] = [19077, 26149, 6419, 13320];

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn v255() -> uint8x8_t {
    unsafe { vdup_n_u8(255) }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store_rgb(out: *mut u8, r: uint8x8_t, g: uint8x8_t, b: uint8x8_t) {
    unsafe {
        let mut r_g_b: uint8x8x3_t = mem::zeroed();
        init_vector3!(r_g_b, r, g, b);
        vst3_u8(out, r_g_b);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store_bgr(out: *mut u8, r: uint8x8_t, g: uint8x8_t, b: uint8x8_t) {
    unsafe {
        let mut b_g_r: uint8x8x3_t = mem::zeroed();
        init_vector3!(b_g_r, b, g, r);
        vst3_u8(out, b_g_r);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store_rgba(out: *mut u8, r: uint8x8_t, g: uint8x8_t, b: uint8x8_t) {
    unsafe {
        let mut r_g_b_v255: uint8x8x4_t = mem::zeroed();
        init_vector4!(r_g_b_v255, r, g, b, v255());
        vst4_u8(out, r_g_b_v255);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store_bgra(out: *mut u8, r: uint8x8_t, g: uint8x8_t, b: uint8x8_t) {
    unsafe {
        let mut b_g_r_v255: uint8x8x4_t = mem::zeroed();
        init_vector4!(b_g_r_v255, b, g, r, v255());
        vst4_u8(out, b_g_r_v255);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store_argb(out: *mut u8, r: uint8x8_t, g: uint8x8_t, b: uint8x8_t) {
    unsafe {
        let mut v255_r_g_b: uint8x8x4_t = mem::zeroed();
        init_vector4!(v255_r_g_b, v255(), r, g, b);
        vst4_u8(out, v255_r_g_b);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn zip_u8(lo: uint8x8_t, hi: uint8x8_t) -> uint8x8x2_t {
    unsafe {
        if cfg!(not(feature = "webp_swap_16bit_csp")) {
            vzip_u8(lo, hi)
        } else {
            vzip_u8(hi, lo)
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store_rgba4444(out: *mut u8, r: uint8x8_t, g: uint8x8_t, b: uint8x8_t) {
    unsafe {
        let rg = vsri_n_u8(r, g, 4); // shift g, insert r
        let ba = vsri_n_u8(b, v255(), 4); // shift a, insert b
        let rgba4444 = zip_u8(rg, ba);
        vst1q_u8(out, vcombine_u8(rgba4444.0, rgba4444.1));
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store_rgb565(out: *mut u8, r: uint8x8_t, g: uint8x8_t, b: uint8x8_t) {
    unsafe {
        let rg = vsri_n_u8(r, g, 5); // shift g and insert r
        let g1 = vshl_n_u8(g, 3); // pre-shift g: 3bits
        let gb = vsri_n_u8(g1, b, 3); // shift b and insert g
        let rgb565 = zip_u8(rg, gb);
        vst1q_u8(out, vcombine_u8(rgb565.0, rgb565.1));
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn convert8(
    store_func: unsafe fn(*mut u8, uint8x8_t, uint8x8_t, uint8x8_t),
    xstep: usize,
    n: usize,
    src_y: *const u8,
    src_uv: *const u8,
    out: *mut u8,
    cur_x: usize,
) {
    unsafe {
        let coeff1 = vld1_s16(COEFFS1.as_ptr());
        let r_rounder = vdupq_n_s16(-14234);
        let g_rounder = vdupq_n_s16(8708);
        let b_rounder = vdupq_n_s16(-17685);

        for i in (0..n).step_by(8) {
            let off = (cur_x + i) * xstep;
            let y = vld1_u8(src_y.add(cur_x + i));
            let u = vld1_u8(src_uv.add(i));
            let v = vld1_u8(src_uv.add(i + 16));
            let y0 = vreinterpretq_s16_u16(vshll_n_u8(y, 7));
            let u0 = vreinterpretq_s16_u16(vshll_n_u8(u, 7));
            let v0 = vreinterpretq_s16_u16(vshll_n_u8(v, 7));
            let y1 = vqdmulhq_lane_s16(y0, coeff1, 0);
            let r0 = vqdmulhq_lane_s16(v0, coeff1, 1);
            let g0 = vqdmulhq_lane_s16(u0, coeff1, 2);
            let g1 = vqdmulhq_lane_s16(v0, coeff1, 3);
            let b0 = vqdmulhq_n_s16(u0, 282);
            let r1 = vqaddq_s16(y1, r_rounder);
            let g2 = vqaddq_s16(y1, g_rounder);
            let b1 = vqaddq_s16(y1, b_rounder);
            let r2 = vqaddq_s16(r0, r1);
            let g3 = vqaddq_s16(g0, g1);
            let b2 = vqaddq_s16(b0, b1);
            let g4 = vqsubq_s16(g2, g3);
            let b3 = vqaddq_s16(b2, u0);
            let r = vqshrun_n_s16(r2, YUV_FIX2);
            let g = vqshrun_n_s16(g4, YUV_FIX2);
            let b = vqshrun_n_s16(b3, YUV_FIX2);
            store_func(out.add(off), r, g, b);
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn convert1<T>(
    func: fn(T, T, T, *mut u8),
    xstep: usize,
    n: usize,
    src_y: *const u8,
    src_uv: *const u8,
    rgb: *mut u8,
    cur_x: usize,
) where
    T: From<u8>,
{
    unsafe {
        for i in 0..n {
            let off = (cur_x + i) * xstep;
            let y = *src_y.add(cur_x + i);
            let u = *src_uv.add(i);
            let v = *src_uv.add(i + 16);
            func(T::from(y), T::from(u), T::from(v), rgb.add(off));
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn convert2rgb_8(
    store_func: unsafe fn(*mut u8, uint8x8_t, uint8x8_t, uint8x8_t),
    xstep: usize,
    top_y: *const u8,
    bottom_y: *const u8,
    uv: *const u8,
    top_dst: *mut u8,
    bottom_dst: *mut u8,
    cur_x: usize,
    len: usize,
) {
    unsafe {
        convert8(store_func, xstep, len, top_y, uv, top_dst, cur_x);
        if !bottom_y.is_null() {
            convert8(store_func, xstep, len, bottom_y, uv.add(32), bottom_dst, cur_x);
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn convert2rgb_1<T>(
    func: fn(T, T, T, *mut u8),
    xstep: usize,
    top_y: *const u8,
    bottom_y: *const u8,
    uv: *const u8,
    top_dst: *mut u8,
    bottom_dst: *mut u8,
    cur_x: usize,
    len: usize,
) where
    T: From<u8>,
{
    unsafe {
        convert1::<T>(func, xstep, len, top_y, uv, top_dst, cur_x);
        if !bottom_y.is_null() {
            convert1::<T>(func, xstep, len, bottom_y, uv.add(32), bottom_dst, cur_x);
        }
    }
}

#[cfg(target_feature = "neon")]
macro_rules! neon_upsample_func {
    ($func_name:ident, $xstep:expr, $store_func:ident, $scalar_func:ident, $scalar_func_type:ty) => {
        unsafe extern "C" fn $func_name(
            top_y: *const u8,     /* WEBP_RESTRICT */
            bottom_y: *const u8,  /* WEBP_RESTRICT */
            mut top_u: *const u8, /* WEBP_RESTRICT */
            mut top_v: *const u8, /* WEBP_RESTRICT */
            mut cur_u: *const u8, /* WEBP_RESTRICT */
            mut cur_v: *const u8, /* WEBP_RESTRICT */
            top_dst: *mut u8,     /* WEBP_RESTRICT */
            bottom_dst: *mut u8,  /* WEBP_RESTRICT */
            len: c_int,
        ) {
            unsafe {
                /* 16 byte aligned array to cache reconstructed u and v */
                let mut uv_buf = [0u8; 2 * 32 + 15];
                let r_uv = ((uv_buf.as_mut_ptr() as usize + 15) & !15) as *mut u8;
                let uv_len = (len as usize + 1) >> 1;
                /* 9 pixels must be read-able for each block */
                let num_blocks = (uv_len - 1) >> 3;
                let leftover = uv_len - num_blocks * 8;
                let last_pos = 1 + 16 * num_blocks;

                let u_diag = ((*top_u.add(0) as i32 + *cur_u.add(0) as i32) >> 1) + 1;
                let v_diag = ((*top_v.add(0) as i32 + *cur_v.add(0) as i32) >> 1) + 1;

                /* Treat the first pixel in regular way */
                debug_assert!(!top_y.is_null());
                {
                    let u0 = (*top_u.add(0) as i32 + u_diag) >> 1;
                    let v0 = (*top_v.add(0) as i32 + v_diag) >> 1;
                    $scalar_func(
                        *top_y.add(0) as $scalar_func_type,
                        u0 as $scalar_func_type,
                        v0 as $scalar_func_type,
                        top_dst,
                    );
                }
                if !bottom_y.is_null() {
                    let u0 = (*cur_u.add(0) as i32 + u_diag) >> 1;
                    let v0 = (*cur_v.add(0) as i32 + v_diag) >> 1;
                    $scalar_func(
                        *bottom_y.add(0) as $scalar_func_type,
                        u0 as $scalar_func_type,
                        v0 as $scalar_func_type,
                        bottom_dst,
                    );
                }

                for block in 0..num_blocks {
                    upsample_16pixels(top_u, cur_u, r_uv);
                    upsample_16pixels(top_v, cur_v, r_uv.add(16));
                    convert2rgb_8(
                        $store_func,
                        $xstep,
                        top_y,
                        bottom_y,
                        r_uv,
                        top_dst,
                        bottom_dst,
                        16 * block + 1,
                        16,
                    );
                    top_u = top_u.add(8);
                    cur_u = cur_u.add(8);
                    top_v = top_v.add(8);
                    cur_v = cur_v.add(8);
                }

                upsample_last_block(top_u, cur_u, leftover, r_uv);
                upsample_last_block(top_v, cur_v, leftover, r_uv.add(16));
                convert2rgb_1::<$scalar_func_type>(
                    $scalar_func,
                    $xstep,
                    top_y,
                    bottom_y,
                    r_uv,
                    top_dst,
                    bottom_dst,
                    last_pos,
                    len as usize - last_pos,
                );
            }
        }
    };
}

// NEON variants of the fancy upsampler.
#[cfg(target_feature = "neon")]
neon_upsample_func!(upsample_rgba_line_pair_neon, 4, store_rgba, vp8_yuv_to_rgba, u8);
#[cfg(target_feature = "neon")]
neon_upsample_func!(upsample_bgra_line_pair_neon, 4, store_bgra, vp8_yuv_to_bgra, u8);

#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_csp")))]
neon_upsample_func!(upsample_rgb_line_pair_neon, 3, store_rgb, vp8_yuv_to_rgb, c_int);
#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_csp")))]
neon_upsample_func!(upsample_bgr_line_pair_neon, 3, store_bgr, vp8_yuv_to_bgr, c_int);
#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_csp")))]
neon_upsample_func!(upsample_argb_line_pair_neon, 4, store_argb, vp8_yuv_to_argb, u8);
#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_csp")))]
neon_upsample_func!(
    upsample_rgba4444_line_pair_neon,
    2,
    store_rgba4444,
    vp8_yuv_to_rgba4444,
    c_int
);
#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_csp")))]
neon_upsample_func!(upsample_rgb565_line_pair_neon, 2, store_rgb565, vp8_yuv_to_rgb565, c_int);

//------------------------------------------------------------------------------
// Entry point

#[cfg(target_feature = "neon")]
pub unsafe extern "C" fn WebPInitUpsamplersNEON() {
    unsafe {
        WebPUpsamplers[WebpCspMode::MODE_RGBA as usize] = Some(upsample_rgba_line_pair_neon);
        WebPUpsamplers[WebpCspMode::MODE_BGRA as usize] = Some(upsample_bgra_line_pair_neon);
        WebPUpsamplers[WebpCspMode::MODE_rgbA as usize] = Some(upsample_rgba_line_pair_neon);
        WebPUpsamplers[WebpCspMode::MODE_bgrA as usize] = Some(upsample_bgra_line_pair_neon);

        #[cfg(not(feature = "webp_reduce_csp"))]
        {
            WebPUpsamplers[WebpCspMode::MODE_RGB as usize] = Some(upsample_rgb_line_pair_neon);
            WebPUpsamplers[WebpCspMode::MODE_BGR as usize] = Some(upsample_bgr_line_pair_neon);
            WebPUpsamplers[WebpCspMode::MODE_ARGB as usize] = Some(upsample_argb_line_pair_neon);
            WebPUpsamplers[WebpCspMode::MODE_Argb as usize] = Some(upsample_argb_line_pair_neon);
            WebPUpsamplers[WebpCspMode::MODE_RGB_565 as usize] =
                Some(upsample_rgb565_line_pair_neon);
            WebPUpsamplers[WebpCspMode::MODE_RGBA_4444 as usize] =
                Some(upsample_rgba4444_line_pair_neon);
            WebPUpsamplers[WebpCspMode::MODE_rgbA_4444 as usize] =
                Some(upsample_rgba4444_line_pair_neon);
        }
    }
}

#[cfg(not(all(target_feature = "neon", feature = "fancy_upsampling")))]
pub unsafe extern "C" fn WebPInitUpsamplersNEON() {}

// This test module is added as a part of the Rust port.
#[cfg(test)]
#[cfg(target_feature = "neon")]
mod tests {
    use super::*;
    #[cfg(not(feature = "webp_reduce_csp"))]
    use crate::dsp::{
        upsample_argb_line_pair_rust, upsample_bgr_line_pair_rust, upsample_rgb565_line_pair_rust,
        upsample_rgb_line_pair_rust, upsample_rgba4444_line_pair_rust,
    };
    use crate::dsp::{
        upsample_bgra_line_pair_rust, upsample_rgba_line_pair_rust, WebPUpsampleLinePairFunc,
        WebPUpsamplers,
    };
    use googletest::prelude::*;

    fn webp_upsample_line_pair_func_eq(
        a: WebPUpsampleLinePairFunc,
        b: WebPUpsampleLinePairFunc,
    ) -> bool {
        match (a, b) {
            (Some(f1), Some(f2)) => std::ptr::fn_addr_eq(f1, f2),
            (None, None) => true,
            _ => false,
        }
    }

    #[gtest]
    fn test_webp_init_upsamplers_neon() {
        unsafe {
            WebPInitUpsamplersNEON();
            expect_true!(webp_upsample_line_pair_func_eq(
                WebPUpsamplers[WebpCspMode::MODE_RGBA as usize],
                Some(upsample_rgba_line_pair_neon)
            ));
            expect_true!(webp_upsample_line_pair_func_eq(
                WebPUpsamplers[WebpCspMode::MODE_BGRA as usize],
                Some(upsample_bgra_line_pair_neon)
            ));
            expect_true!(webp_upsample_line_pair_func_eq(
                WebPUpsamplers[WebpCspMode::MODE_rgbA as usize],
                Some(upsample_rgba_line_pair_neon)
            ));
            expect_true!(webp_upsample_line_pair_func_eq(
                WebPUpsamplers[WebpCspMode::MODE_bgrA as usize],
                Some(upsample_bgra_line_pair_neon)
            ));

            #[cfg(not(feature = "webp_reduce_csp"))]
            {
                expect_true!(webp_upsample_line_pair_func_eq(
                    WebPUpsamplers[WebpCspMode::MODE_RGB as usize],
                    Some(upsample_rgb_line_pair_neon)
                ));
                expect_true!(webp_upsample_line_pair_func_eq(
                    WebPUpsamplers[WebpCspMode::MODE_BGR as usize],
                    Some(upsample_bgr_line_pair_neon)
                ));
                expect_true!(webp_upsample_line_pair_func_eq(
                    WebPUpsamplers[WebpCspMode::MODE_ARGB as usize],
                    Some(upsample_argb_line_pair_neon)
                ));
                expect_true!(webp_upsample_line_pair_func_eq(
                    WebPUpsamplers[WebpCspMode::MODE_Argb as usize],
                    Some(upsample_argb_line_pair_neon)
                ));
                expect_true!(webp_upsample_line_pair_func_eq(
                    WebPUpsamplers[WebpCspMode::MODE_RGB_565 as usize],
                    Some(upsample_rgb565_line_pair_neon)
                ));
                expect_true!(webp_upsample_line_pair_func_eq(
                    WebPUpsamplers[WebpCspMode::MODE_RGBA_4444 as usize],
                    Some(upsample_rgba4444_line_pair_neon)
                ));
                expect_true!(webp_upsample_line_pair_func_eq(
                    WebPUpsamplers[WebpCspMode::MODE_rgbA_4444 as usize],
                    Some(upsample_rgba4444_line_pair_neon)
                ));
            }
        }
    }

    #[gtest]
    fn test_upsample_line_pair_neon() -> Result<()> {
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

        // Output buffers - initialize with non-zero values to ensure we are writing to them
        // RGBA is 4 bytes per pixel
        let mut top_dst_c = vec![128u8; (width * 4) as usize];
        let mut bottom_dst_c = vec![128u8; (width * 4) as usize];
        let mut top_dst_neon = vec![128u8; (width * 4) as usize];
        let mut bottom_dst_neon = vec![128u8; (width * 4) as usize];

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

            upsample_rgba_line_pair_neon(
                top_y.as_ptr(),
                bottom_y.as_ptr(),
                top_u.as_ptr(),
                top_v.as_ptr(),
                cur_u.as_ptr(),
                cur_v.as_ptr(),
                top_dst_neon.as_mut_ptr(),
                bottom_dst_neon.as_mut_ptr(),
                len,
            );

            verify_eq!(top_dst_c, top_dst_neon)?;
            verify_eq!(bottom_dst_c, bottom_dst_neon)?;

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

            upsample_bgra_line_pair_neon(
                top_y.as_ptr(),
                bottom_y.as_ptr(),
                top_u.as_ptr(),
                top_v.as_ptr(),
                cur_u.as_ptr(),
                cur_v.as_ptr(),
                top_dst_neon.as_mut_ptr(),
                bottom_dst_neon.as_mut_ptr(),
                len,
            );

            verify_eq!(top_dst_c, top_dst_neon)?;
            verify_eq!(bottom_dst_c, bottom_dst_neon)?;

            #[cfg(not(feature = "webp_reduce_csp"))]
            {
                // Test ARGB
                let mut top_dst_c = vec![128u8; (width * 4) as usize];
                let mut bottom_dst_c = vec![128u8; (width * 4) as usize];
                let mut top_dst_neon = vec![128u8; (width * 4) as usize];
                let mut bottom_dst_neon = vec![128u8; (width * 4) as usize];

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

                upsample_argb_line_pair_neon(
                    top_y.as_ptr(),
                    bottom_y.as_ptr(),
                    top_u.as_ptr(),
                    top_v.as_ptr(),
                    cur_u.as_ptr(),
                    cur_v.as_ptr(),
                    top_dst_neon.as_mut_ptr(),
                    bottom_dst_neon.as_mut_ptr(),
                    len,
                );

                verify_eq!(top_dst_c, top_dst_neon)?;
                verify_eq!(bottom_dst_c, bottom_dst_neon)?;

                // Test RGB
                let mut top_dst_c = vec![128u8; (width * 3) as usize];
                let mut bottom_dst_c = vec![128u8; (width * 3) as usize];
                let mut top_dst_neon = vec![128u8; (width * 3) as usize];
                let mut bottom_dst_neon = vec![128u8; (width * 3) as usize];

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

                upsample_rgb_line_pair_neon(
                    top_y.as_ptr(),
                    bottom_y.as_ptr(),
                    top_u.as_ptr(),
                    top_v.as_ptr(),
                    cur_u.as_ptr(),
                    cur_v.as_ptr(),
                    top_dst_neon.as_mut_ptr(),
                    bottom_dst_neon.as_mut_ptr(),
                    len,
                );

                verify_eq!(top_dst_c, top_dst_neon)?;
                verify_eq!(bottom_dst_c, bottom_dst_neon)?;

                // Test BGR
                let mut top_dst_c = vec![128u8; (width * 3) as usize];
                let mut bottom_dst_c = vec![128u8; (width * 3) as usize];
                let mut top_dst_neon = vec![128u8; (width * 3) as usize];
                let mut bottom_dst_neon = vec![128u8; (width * 3) as usize];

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

                upsample_bgr_line_pair_neon(
                    top_y.as_ptr(),
                    bottom_y.as_ptr(),
                    top_u.as_ptr(),
                    top_v.as_ptr(),
                    cur_u.as_ptr(),
                    cur_v.as_ptr(),
                    top_dst_neon.as_mut_ptr(),
                    bottom_dst_neon.as_mut_ptr(),
                    len,
                );

                verify_eq!(top_dst_c, top_dst_neon)?;
                verify_eq!(bottom_dst_c, bottom_dst_neon)?;

                // Test RGBA4444
                let mut top_dst_c = vec![128u8; (width * 2) as usize];
                let mut bottom_dst_c = vec![128u8; (width * 2) as usize];
                let mut top_dst_neon = vec![128u8; (width * 2) as usize];
                let mut bottom_dst_neon = vec![128u8; (width * 2) as usize];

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

                upsample_rgba4444_line_pair_neon(
                    top_y.as_ptr(),
                    bottom_y.as_ptr(),
                    top_u.as_ptr(),
                    top_v.as_ptr(),
                    cur_u.as_ptr(),
                    cur_v.as_ptr(),
                    top_dst_neon.as_mut_ptr(),
                    bottom_dst_neon.as_mut_ptr(),
                    len,
                );

                verify_eq!(top_dst_c, top_dst_neon)?;
                verify_eq!(bottom_dst_c, bottom_dst_neon)?;

                // Test RGB565
                let mut top_dst_c = vec![128u8; (width * 2) as usize];
                let mut bottom_dst_c = vec![128u8; (width * 2) as usize];
                let mut top_dst_neon = vec![128u8; (width * 2) as usize];
                let mut bottom_dst_neon = vec![128u8; (width * 2) as usize];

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

                upsample_rgb565_line_pair_neon(
                    top_y.as_ptr(),
                    bottom_y.as_ptr(),
                    top_u.as_ptr(),
                    top_v.as_ptr(),
                    cur_u.as_ptr(),
                    cur_v.as_ptr(),
                    top_dst_neon.as_mut_ptr(),
                    bottom_dst_neon.as_mut_ptr(),
                    len,
                );

                verify_eq!(top_dst_c, top_dst_neon)?;
                verify_eq!(bottom_dst_c, bottom_dst_neon)?;
            }
        }

        Ok(())
    }
}
