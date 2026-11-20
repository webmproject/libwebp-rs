// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! YUV->RGB conversion functions

use crate::dsp::{
    vp8_rgb_to_u, vp8_rgb_to_v, vp8_rgb_to_y, WebPConvertARGBToUV, WebPConvertARGBToUV_C,
    WebPConvertARGBToY, WebPConvertBGRToY, WebPConvertRGBA32ToUV, WebPConvertRGBToY, YUV_HALF,
};
use libc::c_int;

#[cfg(target_feature = "neon")]
use std::arch::aarch64::*;

//-----------------------------------------------------------------------------

#[cfg(target_feature = "neon")]
unsafe fn convert_rgb_to_y_impl_neon(r: uint8x8_t, g: uint8x8_t, b: uint8x8_t) -> uint8x8_t {
    unsafe {
        let r = vmovl_u8(r);
        let g = vmovl_u8(g);
        let b = vmovl_u8(b);
        let r_lo = vget_low_u16(r);
        let r_hi = vget_high_u16(r);
        let g_lo = vget_low_u16(g);
        let g_hi = vget_high_u16(g);
        let b_lo = vget_low_u16(b);
        let b_hi = vget_high_u16(b);
        let tmp0_lo = vmull_n_u16(r_lo, 16839);
        let tmp0_hi = vmull_n_u16(r_hi, 16839);
        let tmp1_lo = vmlal_n_u16(tmp0_lo, g_lo, 33059);
        let tmp1_hi = vmlal_n_u16(tmp0_hi, g_hi, 33059);
        let tmp2_lo = vmlal_n_u16(tmp1_lo, b_lo, 6420);
        let tmp2_hi = vmlal_n_u16(tmp1_hi, b_hi, 6420);
        let y1 = vcombine_u16(vrshrn_n_u32(tmp2_lo, 16), vrshrn_n_u32(tmp2_hi, 16));
        let y2 = vaddq_u16(y1, vdupq_n_u16(16));
        vqmovn_u16(y2)
    }
}

#[cfg(target_feature = "neon")]
unsafe extern "C" fn convert_rgb_to_y_neon(
    mut rgb: *const u8, /* WEBP_RESTRICT */
    mut y: *mut u8,     /* WEBP_RESTRICT */
    width: c_int,
    step: c_int,
) {
    unsafe {
        let mut i = 0;
        if step == 3 {
            while i + 8 <= width {
                let rgb_vec = vld3_u8(rgb);
                let y_vec = convert_rgb_to_y_impl_neon(rgb_vec.0, rgb_vec.1, rgb_vec.2);
                vst1_u8(y.add(i as usize), y_vec);
                i += 8;
                rgb = rgb.add(3 * 8);
            }
        } else {
            while i + 8 <= width {
                let rgb_vec = vld4_u8(rgb);
                let y_vec = convert_rgb_to_y_impl_neon(rgb_vec.0, rgb_vec.1, rgb_vec.2);
                vst1_u8(y.add(i as usize), y_vec);
                i += 8;
                rgb = rgb.add(4 * 8);
            }
        }
        while i < width {
            // left-over
            *y.add(i as usize) = vp8_rgb_to_y(
                *rgb.offset(0) as c_int,
                *rgb.offset(1) as c_int,
                *rgb.offset(2) as c_int,
                YUV_HALF,
            ) as u8;
            i += 1;
            rgb = rgb.offset(step as isize);
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe extern "C" fn convert_bgr_to_y_neon(
    mut bgr: *const u8, /* WEBP_RESTRICT */
    mut y: *mut u8,     /* WEBP_RESTRICT */
    width: c_int,
    step: c_int,
) {
    unsafe {
        let mut i = 0;
        if step == 3 {
            while i + 8 <= width {
                let bgr_vec = vld3_u8(bgr);
                let y_vec = convert_rgb_to_y_impl_neon(bgr_vec.2, bgr_vec.1, bgr_vec.0);
                vst1_u8(y.add(i as usize), y_vec);
                i += 8;
                bgr = bgr.add(3 * 8);
            }
        } else {
            while i + 8 <= width {
                let bgr_vec = vld4_u8(bgr);
                let y_vec = convert_rgb_to_y_impl_neon(bgr_vec.2, bgr_vec.1, bgr_vec.0);
                vst1_u8(y.add(i as usize), y_vec);
                i += 8;
                bgr = bgr.add(4 * 8);
            }
        }
        while i < width {
            // left-over
            *y.add(i as usize) = vp8_rgb_to_y(
                *bgr.offset(2) as c_int,
                *bgr.offset(1) as c_int,
                *bgr.offset(0) as c_int,
                YUV_HALF,
            ) as u8;
            i += 1;
            bgr = bgr.offset(step as isize);
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe extern "C" fn convert_argb_to_y_neon(
    mut argb: *const u32, /* WEBP_RESTRICT */
    mut y: *mut u8,       /* WEBP_RESTRICT */
    width: c_int,
) {
    unsafe {
        let mut i = 0;
        while i + 8 <= width {
            let rgb_vec = vld4_u8(argb.add(i as usize) as *const u8);
            let y_vec = convert_rgb_to_y_impl_neon(rgb_vec.2, rgb_vec.1, rgb_vec.0);
            vst1_u8(y.add(i as usize), y_vec);
            i += 8;
        }
        while i < width {
            // left-over
            let p = *argb.add(i as usize);
            *y.add(i as usize) = vp8_rgb_to_y(
                ((p >> 16) & 0xff) as c_int,
                ((p >> 8) & 0xff) as c_int,
                ((p >> 0) & 0xff) as c_int,
                YUV_HALF,
            ) as u8;
            i += 1;
        }
    }
}

//-----------------------------------------------------------------------------

/// computes: DST_s16 = [(C0 * r + C1 * g + C2 * b) >> 16] + CST
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn multiply_16b_preamble(
    r: uint16x8_t,
    g: uint16x8_t,
    b: uint16x8_t,
) -> (int16x4_t, int16x4_t, int16x4_t, int16x4_t, int16x4_t, int16x4_t) {
    unsafe {
        let r_lo = vreinterpret_s16_u16(vget_low_u16(r));
        let r_hi = vreinterpret_s16_u16(vget_high_u16(r));
        let g_lo = vreinterpret_s16_u16(vget_low_u16(g));
        let g_hi = vreinterpret_s16_u16(vget_high_u16(g));
        let b_lo = vreinterpret_s16_u16(vget_low_u16(b));
        let b_hi = vreinterpret_s16_u16(vget_high_u16(b));
        (r_lo, r_hi, g_lo, g_hi, b_lo, b_hi)
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn multiply_16b(
    r_lo: int16x4_t,
    r_hi: int16x4_t,
    g_lo: int16x4_t,
    g_hi: int16x4_t,
    b_lo: int16x4_t,
    b_hi: int16x4_t,
    c0: i16,
    c1: i16,
    c2: i16,
    cst: i16,
) -> int16x8_t {
    unsafe {
        let tmp0_lo = vmull_n_s16(r_lo, c0);
        let tmp0_hi = vmull_n_s16(r_hi, c0);
        let tmp1_lo = vmlal_n_s16(tmp0_lo, g_lo, c1);
        let tmp1_hi = vmlal_n_s16(tmp0_hi, g_hi, c1);
        let tmp2_lo = vmlal_n_s16(tmp1_lo, b_lo, c2);
        let tmp2_hi = vmlal_n_s16(tmp1_hi, b_hi, c2);
        let tmp3 = vcombine_s16(vshrn_n_s32(tmp2_lo, 16), vshrn_n_s32(tmp2_hi, 16));
        vaddq_s16(tmp3, vdupq_n_s16(cst))
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn convert_rgb_to_uv(
    r: uint16x8_t,
    g: uint16x8_t,
    b: uint16x8_t,
    shift: i32,
) -> (int16x8_t, int16x8_t) {
    unsafe {
        let (r_lo, r_hi, g_lo, g_hi, b_lo, b_hi) = multiply_16b_preamble(r, g, b);

        let u_dst = multiply_16b(
            r_lo,
            r_hi,
            g_lo,
            g_hi,
            b_lo,
            b_hi,
            -9719,
            -19081,
            28800,
            (128 << shift) as i16,
        );
        let v_dst = multiply_16b(
            r_lo,
            r_hi,
            g_lo,
            g_hi,
            b_lo,
            b_hi,
            28800,
            -24116,
            -4684,
            (128 << shift) as i16,
        );
        (u_dst, v_dst)
    }
}

#[cfg(target_feature = "neon")]
unsafe extern "C" fn convert_rgba32_to_uv_neon(
    mut rgb: *const u16, /* WEBP_RESTRICT */
    mut u: *mut u8,      /* WEBP_RESTRICT */
    mut v: *mut u8,      /* WEBP_RESTRICT */
    width: c_int,
) {
    unsafe {
        let mut i = 0;
        while i + 8 <= width {
            let rgb_vec = vld4q_u16(rgb);
            let (u_tmp, v_tmp) = convert_rgb_to_uv(rgb_vec.0, rgb_vec.1, rgb_vec.2, 2);
            vst1_u8(u.add(i as usize), vqrshrun_n_s16(u_tmp, 2));
            vst1_u8(v.add(i as usize), vqrshrun_n_s16(v_tmp, 2));

            i += 8;
            rgb = rgb.add(4 * 8);
        }
        while i < width {
            let r = *rgb.offset(0) as c_int;
            let g = *rgb.offset(1) as c_int;
            let b = *rgb.offset(2) as c_int;
            *u.add(i as usize) = vp8_rgb_to_u(r, g, b, YUV_HALF << 2) as u8;
            *v.add(i as usize) = vp8_rgb_to_v(r, g, b, YUV_HALF << 2) as u8;

            i += 1;
            rgb = rgb.add(4);
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe extern "C" fn convert_argb_to_uv_neon(
    mut argb: *const u32, /* WEBP_RESTRICT */
    mut u: *mut u8,       /* WEBP_RESTRICT */
    mut v: *mut u8,       /* WEBP_RESTRICT */
    src_width: c_int,
    do_store: c_int,
) {
    unsafe {
        let mut i = 0;
        while i + 16 <= src_width {
            let rgb_vec = vld4q_u8(argb.add(i as usize) as *const u8);
            let r = vpaddlq_u8(rgb_vec.2); // pair-wise adds
            let g = vpaddlq_u8(rgb_vec.1);
            let b = vpaddlq_u8(rgb_vec.0);
            let (u_tmp, v_tmp) = convert_rgb_to_uv(r, g, b, 1);

            let u_out = vqrshrun_n_s16(u_tmp, 1);
            let v_out = vqrshrun_n_s16(v_tmp, 1);

            if do_store != 0 {
                vst1_u8(u, u_out);
                vst1_u8(v, v_out);
            } else {
                let prev_u = vld1_u8(u);
                let prev_v = vld1_u8(v);
                vst1_u8(u, vrhadd_u8(u_out, prev_u));
                vst1_u8(v, vrhadd_u8(v_out, prev_v));
            }

            i += 16;
            u = u.add(8);
            v = v.add(8);
        }
        if i < src_width {
            // left-over
            WebPConvertARGBToUV_C(argb.add(i as usize), u, v, src_width - i, do_store);
        }
    }
}

//------------------------------------------------------------------------------

#[cfg(target_feature = "neon")]
pub unsafe fn WebPInitConvertARGBToYUVNEON() {
    unsafe {
        WebPConvertRGBToY = Some(convert_rgb_to_y_neon);
        WebPConvertBGRToY = Some(convert_bgr_to_y_neon);
        WebPConvertARGBToY = Some(convert_argb_to_y_neon);
        WebPConvertARGBToUV = Some(convert_argb_to_uv_neon);
        WebPConvertRGBA32ToUV = Some(convert_rgba32_to_uv_neon);
    }
}

#[cfg(not(target_feature = "neon"))]
pub unsafe fn WebPInitConvertARGBToYUVNEON() {}

// This test module is added as a part of the Rust port.
#[cfg(test)]
#[cfg(target_feature = "neon")]
mod tests {
    use super::*;
    use crate::dsp::{
        convert_argb_to_y_rust, convert_bgr_to_y_rust, convert_rgb_to_y_rust,
        WebPConvertRGBA32ToUV_C,
    };
    use googletest::prelude::*;

    /// A simple random number generator for testing.
    struct SimpleRng {
        state: u32,
    }

    impl SimpleRng {
        fn new(seed: u32) -> Self {
            Self { state: seed }
        }

        fn generate(&mut self) -> u8 {
            self.state = self.state.wrapping_mul(1103515245).wrapping_add(12345);
            ((self.state >> 16) & 0xFF) as u8
        }

        fn gen_u16(&mut self) -> u16 {
            let b1 = self.generate() as u16;
            let b2 = self.generate() as u16;
            (b1 << 8) | b2
        }

        fn gen_u32(&mut self) -> u32 {
            let b1 = self.generate() as u32;
            let b2 = self.generate() as u32;
            let b3 = self.generate() as u32;
            let b4 = self.generate() as u32;
            (b1 << 24) | (b2 << 16) | (b3 << 8) | b4
        }

        fn gen_range(&mut self, start: i32, end: i32) -> i32 {
            let range = (end - start) as u32;
            self.state = self.state.wrapping_mul(1103515245).wrapping_add(12345);
            start + ((self.state >> 16) % range) as i32
        }
    }

    #[gtest]
    fn test_convert_rgb_to_y_neon() -> Result<()> {
        let mut rng = SimpleRng::new(12345);
        for step in [3, 4] {
            for _ in 0..10 {
                let width = rng.gen_range(1, 320);
                let rgb: Vec<u8> = (0..width * step).map(|_| rng.generate()).collect();
                let mut y_c = vec![0u8; width as usize];
                let mut y_neon = vec![0u8; width as usize];

                unsafe {
                    convert_rgb_to_y_rust(rgb.as_ptr(), y_c.as_mut_ptr(), width, step);
                    convert_rgb_to_y_neon(rgb.as_ptr(), y_neon.as_mut_ptr(), width, step);
                }

                verify_eq!(y_neon, y_c)?;
            }
        }
        Ok(())
    }

    #[gtest]
    fn test_convert_bgr_to_y_neon() -> Result<()> {
        let mut rng = SimpleRng::new(67890);
        for step in [3, 4] {
            for _ in 0..10 {
                let width = rng.gen_range(1, 320);
                let bgr: Vec<u8> = (0..width * step).map(|_| rng.generate()).collect();
                let mut y_c = vec![0u8; width as usize];
                let mut y_neon = vec![0u8; width as usize];

                unsafe {
                    convert_bgr_to_y_rust(bgr.as_ptr(), y_c.as_mut_ptr(), width, step);
                    convert_bgr_to_y_neon(bgr.as_ptr(), y_neon.as_mut_ptr(), width, step);
                }

                verify_eq!(y_neon, y_c)?;
            }
        }
        Ok(())
    }

    #[gtest]
    fn test_convert_argb_to_y_neon() -> Result<()> {
        let mut rng = SimpleRng::new(54321);
        for _ in 0..10 {
            let width = rng.gen_range(1, 320);
            let argb: Vec<u32> = (0..width).map(|_| rng.gen_u32()).collect();
            let mut y_c = vec![0u8; width as usize];
            let mut y_neon = vec![0u8; width as usize];

            unsafe {
                convert_argb_to_y_rust(argb.as_ptr(), y_c.as_mut_ptr(), width);
                convert_argb_to_y_neon(argb.as_ptr(), y_neon.as_mut_ptr(), width);
            }

            verify_eq!(y_neon, y_c)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_convert_rgba32_to_uv_neon() -> Result<()> {
        let mut rng = SimpleRng::new(98765);
        for _ in 0..10 {
            let width = rng.gen_range(1, 320);
            // The input to this function is expected to be the sum of 4 pixels (max 4*255 = 1020).
            // However, with gamma compression, it can be higher, but generally fits in 15 bits
            // (signed 16-bit positive). The NEON implementation treats u16 as i16, so we must
            // ensure values are < 32768.
            let rgb: Vec<u16> = (0..width * 4).map(|_| rng.gen_range(0, 32000) as u16).collect();
            let mut u_c = vec![0u8; width as usize];
            let mut v_c = vec![0u8; width as usize];
            let mut u_neon = vec![0u8; width as usize];
            let mut v_neon = vec![0u8; width as usize];

            unsafe {
                WebPConvertRGBA32ToUV_C(rgb.as_ptr(), u_c.as_mut_ptr(), v_c.as_mut_ptr(), width);
                convert_rgba32_to_uv_neon(
                    rgb.as_ptr(),
                    u_neon.as_mut_ptr(),
                    v_neon.as_mut_ptr(),
                    width,
                );
            }

            verify_eq!(u_neon, u_c)?;
            verify_eq!(v_neon, v_c)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_convert_argb_to_uv_neon() -> Result<()> {
        let mut rng = SimpleRng::new(13579);
        for _ in 0..10 {
            let width = rng.gen_range(16, 320) & !1;
            let argb: Vec<u32> = (0..width).map(|_| rng.gen_u32()).collect();
            let uv_width = (width + 1) / 2;
            let mut u_c = vec![0u8; uv_width as usize];
            let mut v_c = vec![0u8; uv_width as usize];
            let mut u_neon = vec![0u8; uv_width as usize];
            let mut v_neon = vec![0u8; uv_width as usize];

            unsafe {
                WebPConvertARGBToUV_C(argb.as_ptr(), u_c.as_mut_ptr(), v_c.as_mut_ptr(), width, 1);
                convert_argb_to_uv_neon(
                    argb.as_ptr(),
                    u_neon.as_mut_ptr(),
                    v_neon.as_mut_ptr(),
                    width,
                    1,
                );
            }
            verify_eq!(u_neon, u_c)?;
            verify_eq!(v_neon, v_c)?;

            // Test accumulation (do_store = 0)
            let mut u_c = vec![10u8; uv_width as usize];
            let mut v_c = vec![20u8; uv_width as usize];
            let mut u_neon = u_c.clone();
            let mut v_neon = v_c.clone();

            unsafe {
                WebPConvertARGBToUV_C(argb.as_ptr(), u_c.as_mut_ptr(), v_c.as_mut_ptr(), width, 0);
                convert_argb_to_uv_neon(
                    argb.as_ptr(),
                    u_neon.as_mut_ptr(),
                    v_neon.as_mut_ptr(),
                    width,
                    0,
                );
            }
            verify_eq!(u_neon, u_c)?;
            verify_eq!(v_neon, v_c)?;
        }
        Ok(())
    }
}
