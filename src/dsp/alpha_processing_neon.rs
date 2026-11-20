// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Utilities for processing transparent channel, NEON version.

use crate::dsp::{
    WebPApplyAlphaMultiply, WebPDispatchAlpha, WebPDispatchAlphaToGreen, WebPExtractAlpha,
    WebPExtractGreen,
};
use libc::{c_int, c_uint};

#[cfg(target_feature = "neon")]
use std::arch::aarch64::{
    uint16x8_t, uint8x8x4_t, vaddq_u16, vand_u8, vdup_n_u8, vdupq_n_u16, vld1_u8, vld4_u8,
    vld4q_u8, vmull_u8, vshrn_n_u16, vsraq_n_u16, vst1_u8, vst1q_u8, vst4_u8,
};

//------------------------------------------------------------------------------

#[inline(always)]
#[cfg(target_feature = "neon")]
fn multiplier(a: u32) -> u32 {
    a * 0x8081
}

#[inline(always)]
#[cfg(target_feature = "neon")]
fn premultiply(x: u8, m: u32) -> u8 {
    ((x as u32 * m) >> 23) as u8
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn multiply_by_alpha(
    v: &mut uint8x8x4_t,
    alpha_idx: usize,
    other_idx: usize,
    k_one: uint16x8_t,
) {
    unsafe {
        let alpha = match alpha_idx {
            0 => v.0,
            1 => v.1,
            2 => v.2,
            3 => v.3,
            _ => unreachable!(),
        };
        let r1 = vmull_u8(v.1, alpha);
        let g1 = vmull_u8(v.2, alpha);
        let b1 = vmull_u8(
            match other_idx {
                0 => v.0,
                1 => v.1,
                2 => v.2,
                3 => v.3,
                _ => unreachable!(),
            },
            alpha,
        );
        // we use: v / 255 = (v + 1 + (v >> 8)) >> 8
        let r2 = vsraq_n_u16(r1, r1, 8);
        let g2 = vsraq_n_u16(g1, g1, 8);
        let b2 = vsraq_n_u16(b1, b1, 8);
        let r3 = vaddq_u16(r2, k_one);
        let g3 = vaddq_u16(g2, k_one);
        let b3 = vaddq_u16(b2, k_one);
        v.1 = vshrn_n_u16(r3, 8);
        v.2 = vshrn_n_u16(g3, 8);
        let res_other = vshrn_n_u16(b3, 8);
        match other_idx {
            0 => v.0 = res_other,
            1 => v.1 = res_other,
            2 => v.2 = res_other,
            3 => v.3 = res_other,
            _ => unreachable!(),
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn apply_alpha_multiply_neon(
    mut rgba: *mut u8,
    alpha_first: c_int,
    w: c_int,
    mut h: c_int,
    stride: c_int,
) {
    unsafe {
        let k_one = vdupq_n_u16(1);
        while h > 0 {
            h -= 1;
            let mut rgbx = rgba as *mut u32;
            let mut i = 0;
            if alpha_first != 0 {
                while i + 8 <= w {
                    // load aaaa...|rrrr...|gggg...|bbbb...
                    let mut rgbx_vec = vld4_u8(rgbx as *const u8);
                    multiply_by_alpha(&mut rgbx_vec, 0, 3, k_one);
                    vst4_u8(rgbx as *mut u8, rgbx_vec);
                    rgbx = rgbx.add(8);
                    i += 8;
                }
            } else {
                while i + 8 <= w {
                    let mut rgbx_vec = vld4_u8(rgbx as *const u8);
                    multiply_by_alpha(&mut rgbx_vec, 3, 0, k_one);
                    vst4_u8(rgbx as *mut u8, rgbx_vec);
                    rgbx = rgbx.add(8);
                    i += 8;
                }
            }
            // Finish with left-overs.
            while i < w {
                let rgb = rgba.add(if alpha_first != 0 { 1 } else { 0 });
                let alpha = rgba.add(if alpha_first != 0 { 0 } else { 3 });
                let a = *alpha.add(4 * i as usize) as u32;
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

#[cfg(target_feature = "neon")]
unsafe fn dispatch_alpha_neon(
    mut alpha: *const u8, /* WEBP_RESTRICT */
    alpha_stride: c_int,
    width: c_int,
    height: c_int,
    mut dst: *mut u8, /* WEBP_RESTRICT */
    dst_stride: c_int,
) -> c_int {
    unsafe {
        let mut alpha_mask = 0xffu32;
        let mut mask8 = vdup_n_u8(0xff);
        let mut tmp = [0u32; 2];
        for _ in 0..height {
            // We don't know if alpha is first or last in dst[] (depending on rgbA/Argb
            // mode). So we must be sure dst[4*i + 8 - 1] is writable for the store.
            // Hence the test with 'width - 1' instead of just 'width'.
            let mut i = 0;
            while i + 8 <= width - 1 {
                let mut rgb_x = vld4_u8(dst.add(4 * i as usize) as *const u8);
                let alphas = vld1_u8(alpha.add(i as usize));
                rgb_x.0 = alphas;
                vst4_u8(dst.add(4 * i as usize) as *mut u8, rgb_x);
                mask8 = vand_u8(mask8, alphas);
                i += 8;
            }
            while i < width {
                let alpha_value = *alpha.add(i as usize) as u32;
                *dst.add(4 * i as usize) = alpha_value as u8;
                alpha_mask &= alpha_value;
                i += 1;
            }
            alpha = alpha.offset(alpha_stride as isize);
            dst = dst.offset(dst_stride as isize);
        }
        vst1_u8(tmp.as_mut_ptr() as *mut u8, mask8);
        alpha_mask = alpha_mask.wrapping_mul(0x01010101);
        alpha_mask &= tmp[0];
        alpha_mask &= tmp[1];
        (alpha_mask != 0xffffffffu32) as c_int
    }
}

#[cfg(target_feature = "neon")]
unsafe fn dispatch_alpha_to_green_neon(
    mut alpha: *const u8, /* WEBP_RESTRICT */
    alpha_stride: c_int,
    width: c_int,
    height: c_int,
    mut dst: *mut u32, /* WEBP_RESTRICT */
    dst_stride: c_int,
) {
    unsafe {
        let mut greens: uint8x8x4_t = std::mem::zeroed(); // leave A/R/B channels zero'd.
        greens.0 = vdup_n_u8(0);
        greens.2 = vdup_n_u8(0);
        greens.3 = vdup_n_u8(0);
        for _ in 0..height {
            let mut i = 0;
            while i + 8 <= width {
                greens.1 = vld1_u8(alpha.add(i as usize));
                vst4_u8(dst.add(i as usize) as *mut u8, greens);
                i += 8;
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

#[cfg(target_feature = "neon")]
unsafe fn extract_alpha_neon(
    mut argb: *const u8, /* WEBP_RESTRICT */
    argb_stride: c_int,
    width: c_int,
    height: c_int,
    mut alpha: *mut u8, /* WEBP_RESTRICT */
    alpha_stride: c_int,
) -> c_int {
    unsafe {
        let mut alpha_mask = 0xffu32;
        let mut mask8 = vdup_n_u8(0xff);
        let mut tmp = [0u32; 2];
        for _ in 0..height {
            // We don't know if alpha is first or last in dst[] (depending on rgbA/Argb
            // mode). So we must be sure dst[4*i + 8 - 1] is writable for the store.
            // Hence the test with 'width - 1' instead of just 'width'.
            let mut i = 0;
            while i + 8 <= width - 1 {
                let rgb_x = vld4_u8(argb.add(4 * i as usize));
                let alphas = rgb_x.0;
                vst1_u8(alpha.add(i as usize), alphas);
                mask8 = vand_u8(mask8, alphas);
                i += 8;
            }
            while i < width {
                *alpha.add(i as usize) = *argb.add(4 * i as usize);
                alpha_mask &= *alpha.add(i as usize) as u32;
                i += 1;
            }
            argb = argb.offset(argb_stride as isize);
            alpha = alpha.offset(alpha_stride as isize);
        }
        vst1_u8(tmp.as_mut_ptr() as *mut u8, mask8);
        alpha_mask = alpha_mask.wrapping_mul(0x01010101);
        alpha_mask &= tmp[0];
        alpha_mask &= tmp[1];
        (alpha_mask == 0xffffffffu32) as c_int
    }
}

#[cfg(target_feature = "neon")]
unsafe fn extract_green_neon(
    argb: *const u32,   /* WEBP_RESTRICT */
    mut alpha: *mut u8, /* WEBP_RESTRICT */
    size: c_int,
) {
    unsafe {
        let mut i = 0;
        while i + 16 <= size {
            let rgb_x = vld4q_u8(argb.add(i as usize) as *const u8);
            let greens = rgb_x.1;
            vst1q_u8(alpha.add(i as usize), greens);
            i += 16;
        }
        while i < size {
            *alpha.add(i as usize) = ((*argb.add(i as usize) >> 8) & 0xff) as u8;
            i += 1;
        }
    }
}

//------------------------------------------------------------------------------

#[cfg(target_feature = "neon")]
pub unsafe fn WebPInitAlphaProcessingNEON() {
    unsafe {
        WebPApplyAlphaMultiply = Some(apply_alpha_multiply_neon);
        WebPDispatchAlpha = Some(dispatch_alpha_neon);
        WebPDispatchAlphaToGreen = Some(dispatch_alpha_to_green_neon);
        WebPExtractAlpha = Some(extract_alpha_neon);
        WebPExtractGreen = Some(extract_green_neon);
    }
}

#[cfg(not(target_feature = "neon"))]
pub fn WebPInitAlphaProcessingNEON() {}

#[cfg(test)]
#[cfg(target_feature = "neon")]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_extract_alpha_neon() -> Result<()> {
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
            extract_alpha_neon(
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
            extract_alpha_neon(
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
    fn test_dispatch_alpha_neon() -> Result<()> {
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

        let ret = unsafe {
            dispatch_alpha_neon(
                alpha.as_ptr(),
                alpha_stride,
                width,
                height,
                dst.as_mut_ptr(),
                dst_stride,
            )
        };
        verify_eq!(ret, 1)?;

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
    fn test_dispatch_alpha_to_green_neon() -> Result<()> {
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
            dispatch_alpha_to_green_neon(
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
    fn test_extract_green_neon() -> Result<()> {
        let width = 32;
        let mut argb = vec![0u32; width as usize];
        let mut alpha = vec![0u8; width as usize];

        for i in 0..width {
            argb[i as usize] = 0xFF000000 | ((i as u32) << 8) | 0xAA;
        }

        unsafe {
            extract_green_neon(argb.as_ptr(), alpha.as_mut_ptr(), width);
        }

        for i in 0..width {
            verify_eq!(alpha[i as usize], i as u8)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_apply_alpha_multiply_neon() -> Result<()> {
        let width = 32;
        let height = 1;
        let stride = width * 4;

        // Case alpha_first = 0 (RGBA)
        let mut rgba = vec![0u8; stride as usize];
        for i in 0..width {
            let idx = (i * 4) as usize;
            rgba[idx] = 100;
            rgba[idx + 1] = 100;
            rgba[idx + 2] = 100;
            rgba[idx + 3] = 128; // Alpha
        }

        unsafe {
            apply_alpha_multiply_neon(rgba.as_mut_ptr(), 0, width, height, stride);
        }

        for i in 0..width {
            let idx = (i * 4) as usize;
            // 100 * 128 / 255 = 50
            verify_eq!(rgba[idx], 50)?;
            verify_eq!(rgba[idx + 1], 50)?;
            verify_eq!(rgba[idx + 2], 50)?;
            verify_eq!(rgba[idx + 3], 128)?; // Alpha unchanged
        }

        // Case alpha_first = 1 (ARGB)
        let mut argb = vec![0u8; stride as usize];
        for i in 0..width {
            let idx = (i * 4) as usize;
            argb[idx] = 128; // Alpha
            argb[idx + 1] = 100;
            argb[idx + 2] = 100;
            argb[idx + 3] = 100;
        }

        unsafe {
            apply_alpha_multiply_neon(argb.as_mut_ptr(), 1, width, height, stride);
        }

        for i in 0..width {
            let idx = (i * 4) as usize;
            verify_eq!(argb[idx], 128)?; // Alpha unchanged
                                         // 100 * 128 / 255 = 50
            verify_eq!(argb[idx + 1], 50)?;
            verify_eq!(argb[idx + 2], 50)?;
            verify_eq!(argb[idx + 3], 50)?;
        }
        Ok(())
    }
}
