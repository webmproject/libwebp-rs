// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! WebPPicture tools: alpha handling, etc.

use crate::dsp::{
    vp8_rgb_to_u, vp8_rgb_to_v, vp8_rgb_to_y, WebPAlphaReplace, WebPInitAlphaProcessing, YUV_HALF,
};
use crate::enc::picture_enc::webp_validate_allocated_picture;
use crate::webp::encode::{WebPEncCSP, WebPPicture};
use libc::{c_int, c_void, memset};

//------------------------------------------------------------------------------
// Helper: clean up fully transparent area to help compressibility.

const SIZE: c_int = 8;
const SIZE2: c_int = SIZE / 2;
fn is_transparent_argb_area(mut ptr: *const u32, stride: c_int, size: c_int) -> c_int {
    for y in 0..size {
        for x in 0..size {
            if unsafe { (*ptr.add(x as usize) & 0xff000000) != 0 } {
                return 0;
            }
        }
        ptr = unsafe { ptr.offset(stride as isize) };
    }
    1
}

fn flatten(mut ptr: *mut u8, v: c_int, stride: c_int, size: c_int) {
    for y in 0..size {
        unsafe {
            memset(ptr as *mut c_void, v, size as usize);
            ptr = ptr.offset(stride as isize);
        }
    }
}

fn flatten_argb(mut ptr: *mut u32, v: u32, stride: c_int, size: c_int) {
    for y in 0..size {
        for x in 0..size {
            unsafe {
                *ptr.add(x as usize) = v;
            }
        }
        ptr = unsafe { ptr.offset(stride as isize) };
    }
}

/// Smoothen the luma components of transparent pixels. Return true if the whole
/// block is transparent.
fn smoothen_block(
    a_ptr: *const u8,
    a_stride: c_int,
    y_ptr: *mut u8,
    y_stride: c_int,
    width: c_int,
    height: c_int,
) -> c_int {
    let mut sum = 0;
    let mut count = 0;
    let mut alpha_ptr = a_ptr;
    let mut luma_ptr = y_ptr;
    for y in 0..height {
        unsafe {
            for x in 0..width {
                if *alpha_ptr.add(x as usize) != 0 {
                    count += 1;
                    sum += *luma_ptr.add(x as usize) as u32;
                }
            }
            alpha_ptr = alpha_ptr.offset(a_stride as isize);
            luma_ptr = luma_ptr.offset(y_stride as isize);
        }
    }
    if count > 0 && count < width as u32 * height as u32 {
        let avg_u8 = (sum / count) as u8;
        alpha_ptr = a_ptr;
        luma_ptr = y_ptr;
        for y in 0..height {
            unsafe {
                for x in 0..width {
                    if *alpha_ptr.add(x as usize) == 0 {
                        *luma_ptr.add(x as usize) = avg_u8;
                    }
                }
                alpha_ptr = alpha_ptr.offset(a_stride as isize);
                luma_ptr = luma_ptr.offset(y_stride as isize);
            }
        }
    }
    (count == 0) as c_int
}

/// Replace samples that are fully transparent by 'color' to help compressibility
/// (no guarantee, though). Assumes pic->use_argb is true.
#[unsafe(export_name = prefix!(WebPReplaceTransparentPixels))]
pub unsafe extern "C" fn WebPReplaceTransparentPixels(pic: *mut WebPPicture, mut color: u32) {
    if !pic.is_null() && unsafe { (*pic).use_argb != 0 } {
        let mut y = unsafe { (*pic).height };
        let mut argb = unsafe { (*pic).argb };
        if unsafe { webp_validate_allocated_picture(pic) } == 0 {
            return;
        }
        color &= 0xffffff; // force alpha=0
        unsafe {
            WebPInitAlphaProcessing();
        }
        while y > 0 {
            y -= 1;
            unsafe {
                WebPAlphaReplace.expect("WebPAlphaReplace must be set")(argb, (*pic).width, color);
                argb = argb.offset((*pic).argb_stride as isize);
            }
        }
    }
}

/// Helper function: given a width x height plane of RGBA or YUV(A) samples
/// clean-up or smoothen the YUV or RGB samples under fully transparent area,
/// to help compressibility (no guarantee, though).
#[unsafe(export_name = prefix!(WebPCleanupTransparentArea))]
pub unsafe extern "C" fn WebPCleanupTransparentArea(pic: *mut WebPPicture) {
    if unsafe { webp_validate_allocated_picture(pic) } == 0 {
        return;
    }
    let pic = unsafe { &mut *pic };
    let w = pic.width / SIZE;
    let h = pic.height / SIZE;

    // note: we ignore the left-overs on right/bottom, except for smoothen_block().
    if pic.use_argb != 0 {
        let mut argb_value = 0u32;
        for y in 0..h {
            let mut need_reset = true;
            for x in 0..w {
                let off = (y as isize * pic.argb_stride as isize + x as isize) * SIZE as isize;
                if unsafe { is_transparent_argb_area(pic.argb.offset(off), pic.argb_stride, SIZE) }
                    != 0
                {
                    if need_reset {
                        argb_value = unsafe { *pic.argb.offset(off) };
                        need_reset = false;
                    }
                    unsafe {
                        flatten_argb(pic.argb.offset(off), argb_value, pic.argb_stride, SIZE);
                    }
                } else {
                    need_reset = true;
                }
            }
        }
    } else {
        let width = pic.width;
        let height = pic.height;
        let y_stride = pic.y_stride;
        let uv_stride = pic.uv_stride;
        let a_stride = pic.a_stride;
        let mut y_ptr = pic.y;
        let mut u_ptr = pic.u;
        let mut v_ptr = pic.v;
        let mut a_ptr = pic.a;
        let mut values = [0 as c_int; 3];
        if a_ptr.is_null() {
            return;
        }
        let mut y = 0;
        while y + SIZE <= height {
            let mut need_reset = true;
            let mut x = 0;
            while x + SIZE <= width {
                if unsafe {
                    smoothen_block(
                        a_ptr.offset(x as isize),
                        a_stride,
                        y_ptr.offset(x as isize),
                        y_stride,
                        SIZE,
                        SIZE,
                    )
                } != 0
                {
                    if need_reset {
                        unsafe {
                            values[0] = *y_ptr.add(x as usize) as c_int;
                            values[1] = *u_ptr.add(x as usize >> 1) as c_int;
                            values[2] = *v_ptr.add(x as usize >> 1) as c_int;
                        }
                        need_reset = false;
                    }
                    unsafe {
                        flatten(y_ptr.offset(x as isize), values[0], y_stride, SIZE);
                        flatten(u_ptr.offset((x >> 1) as isize), values[1], uv_stride, SIZE2);
                        flatten(v_ptr.offset((x >> 1) as isize), values[2], uv_stride, SIZE2);
                    }
                } else {
                    need_reset = true;
                }

                x += SIZE;
            }
            if x < width {
                unsafe {
                    smoothen_block(
                        a_ptr.add(x as usize),
                        a_stride,
                        y_ptr.add(x as usize),
                        y_stride,
                        width - x,
                        SIZE,
                    );
                }
            }
            unsafe {
                a_ptr = a_ptr.offset(SIZE as isize * a_stride as isize);
                y_ptr = y_ptr.offset(SIZE as isize * y_stride as isize);
                u_ptr = u_ptr.offset(SIZE2 as isize * uv_stride as isize);
                v_ptr = v_ptr.offset(SIZE2 as isize * uv_stride as isize);
            }

            y += SIZE;
        }
        if y < height {
            let sub_height = height - y;
            let mut x = 0;
            while x + SIZE <= width {
                unsafe {
                    smoothen_block(
                        a_ptr.add(x as usize),
                        a_stride,
                        y_ptr.add(x as usize),
                        y_stride,
                        SIZE,
                        sub_height,
                    );
                }
                x += SIZE;
            }
            if x < width {
                unsafe {
                    smoothen_block(
                        a_ptr.add(x as usize),
                        a_stride,
                        y_ptr.add(x as usize),
                        y_stride,
                        width - x,
                        sub_height,
                    );
                }
            }
        }
    }
}

//------------------------------------------------------------------------------
// Blend color and remove transparency info

#[inline(always)]
fn blend(v0: c_int, v1: c_int, alpha: c_int) -> c_int {
    ((v0 * (255 - alpha) + v1 * alpha) * 0x101 + 256) >> 16
}

#[inline(always)]
fn blend_10bit(v0: c_int, v1: c_int, alpha: c_int) -> c_int {
    ((v0 * (1020 - alpha) + v1 * alpha) * 0x101 + 1024) >> 18
}

#[inline(always)]
fn make_argb32(r: c_int, g: c_int, b: c_int) -> u32 {
    0xff000000u32 | (r << 16) as u32 | (g << 8) as u32 | b as u32
}

/// Remove the transparency information (if present) by blending the color with
/// the background color 'background_rgb' (specified as 24bit RGB triplet).
/// After this call, all alpha values are reset to 0xff.
#[unsafe(export_name = prefix!(WebPBlendAlpha))]
pub unsafe extern "C" fn WebPBlendAlpha(picture: *mut WebPPicture, background_rgb: u32) {
    let red = ((background_rgb >> 16) & 0xff) as c_int;
    let green = ((background_rgb >> 8) & 0xff) as c_int;
    let blue = ((background_rgb >> 0) & 0xff) as c_int;
    if unsafe { webp_validate_allocated_picture(picture) } == 0 {
        return;
    }
    let picture = unsafe { &mut *picture };
    if picture.use_argb == 0 {
        // omit last pixel during u/v loop
        let uv_width = picture.width >> 1;
        let y0 = vp8_rgb_to_y(red, green, blue, YUV_HALF);
        // vp8_rgb_to_u/v expects the u/v values summed over four pixels
        let u0 = vp8_rgb_to_u(4 * red, 4 * green, 4 * blue, 4 * YUV_HALF);
        let v0 = vp8_rgb_to_v(4 * red, 4 * green, 4 * blue, 4 * YUV_HALF);
        let has_alpha = picture.colorspace as u8 & WebPEncCSP::WebpYuv420aOrWebpCspAlphaBit as u8;
        let mut y_ptr = picture.y;
        let mut u_ptr = picture.u;
        let mut v_ptr = picture.v;
        let mut a_ptr = picture.a;
        if has_alpha == 0 {
            return; // nothing to do
        }
        for y in 0..picture.height {
            // Luma blending
            for x in 0..picture.width {
                let alpha = unsafe { *a_ptr.add(x as usize) } as c_int;
                if alpha < 0xff {
                    unsafe {
                        *y_ptr.add(x as usize) =
                            blend(y0, *y_ptr.add(x as usize) as c_int, alpha) as u8;
                    }
                }
            }
            // Chroma blending every even line
            if (y & 1) == 0 {
                let a_ptr2 = if y + 1 == picture.height {
                    a_ptr
                } else {
                    unsafe { a_ptr.offset(picture.a_stride as isize) }
                };
                for x in 0..uv_width {
                    // Average four alpha values into a single blending weight.
                    // TODO(skal): might lead to visible contouring. Can we do better?
                    unsafe {
                        let alpha = *a_ptr.add(2 * x as usize + 0) as u32
                            + *a_ptr.add(2 * x as usize + 1) as u32
                            + *a_ptr2.add(2 * x as usize + 0) as u32
                            + *a_ptr2.add(2 * x as usize + 1) as u32;
                        *u_ptr.add(x as usize) =
                            blend_10bit(u0, *u_ptr.add(x as usize) as c_int, alpha as c_int) as u8;
                        *v_ptr.add(x as usize) =
                            blend_10bit(v0, *v_ptr.add(x as usize) as c_int, alpha as c_int) as u8;
                    }
                }
                if (picture.width & 1) != 0 {
                    // rightmost pixel
                    let x = uv_width;
                    unsafe {
                        let alpha = 2
                            * (*a_ptr.add(2 * x as usize + 0) as u32
                                + *a_ptr2.add(2 * x as usize + 0) as u32);
                        *u_ptr.offset(x as isize) =
                            blend_10bit(u0, *u_ptr.add(x as usize) as c_int, alpha as c_int) as u8;
                        *v_ptr.offset(x as isize) =
                            blend_10bit(v0, *v_ptr.add(x as usize) as c_int, alpha as c_int) as u8;
                    }
                }
            } else {
                unsafe {
                    u_ptr = u_ptr.offset(picture.uv_stride as isize);
                    v_ptr = v_ptr.offset(picture.uv_stride as isize);
                }
            }
            unsafe {
                memset(a_ptr as *mut c_void, 0xff, picture.width as usize); // reset alpha value to
                                                                            // opaque
                a_ptr = a_ptr.offset(picture.a_stride as isize);
                y_ptr = y_ptr.offset(picture.y_stride as isize);
            }
        }
    } else {
        let mut argb = picture.argb;
        let background = make_argb32(red, green, blue);
        for y in 0..picture.height {
            for x in 0..picture.width {
                let alpha = ((unsafe { *argb.add(x as usize) } >> 24) & 0xff) as c_int;
                if alpha != 0xff {
                    if alpha > 0 {
                        let mut r = ((unsafe { *argb.add(x as usize) } >> 16) & 0xff) as c_int;
                        let mut g = ((unsafe { *argb.add(x as usize) } >> 8) & 0xff) as c_int;
                        let mut b = ((unsafe { *argb.add(x as usize) } >> 0) & 0xff) as c_int;
                        r = blend(red, r, alpha);
                        g = blend(green, g, alpha);
                        b = blend(blue, b, alpha);
                        unsafe { *argb.add(x as usize) = make_argb32(r, g, b) };
                    } else {
                        unsafe { *argb.add(x as usize) = background };
                    }
                }
            }
            argb = unsafe { argb.offset(picture.argb_stride as isize) };
        }
    }
}

//------------------------------------------------------------------------------

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::{
        is_transparent_argb_area, WebPBlendAlpha, WebPCleanupTransparentArea,
        WebPReplaceTransparentPixels,
    };
    use crate::enc::{WebPPictureAlloc, WebPPictureFree};
    use crate::webp::encode::{webp_picture_init, WebPEncCSP, WebPPicture};
    use googletest::prelude::*;
    use libc::{c_int, c_void};
    use std::mem::{self, size_of};
    use std::ptr;

    struct Picture {
        pic: WebPPicture,
    }

    impl Picture {
        fn new_argb(width: c_int, height: c_int) -> Result<Self> {
            let mut pic: WebPPicture = unsafe { mem::zeroed() };
            verify_eq!(webp_picture_init(&mut pic), 1)?;
            pic.width = width;
            pic.height = height;
            pic.use_argb = 1;
            verify_eq!(unsafe { WebPPictureAlloc(&mut pic) }, 1)?;
            Ok(Self { pic })
        }

        fn new_yuva(width: c_int, height: c_int) -> Result<Self> {
            let mut pic: WebPPicture = unsafe { mem::zeroed() };
            verify_eq!(webp_picture_init(&mut pic), 1)?;
            pic.width = width;
            pic.height = height;
            pic.use_argb = 0;
            pic.colorspace = WebPEncCSP::WebpYuv420aOrWebpCspAlphaBit;
            verify_eq!(unsafe { WebPPictureAlloc(&mut pic) }, 1)?;
            Ok(Self { pic })
        }

        fn fill_argb(&mut self, val: u32) {
            for y in 0..self.pic.height {
                for x in 0..self.pic.width {
                    unsafe {
                        *self.pic.argb.offset((y * self.pic.argb_stride + x) as isize) = val;
                    }
                }
            }
        }
    }

    impl Drop for Picture {
        fn drop(&mut self) {
            unsafe { WebPPictureFree(&mut self.pic) };
        }
    }

    #[gtest]
    fn test_webp_replace_transparent_pixels_null() -> Result<()> {
        unsafe { WebPReplaceTransparentPixels(ptr::null_mut(), 0) };
        // Should not crash.
        Ok(())
    }

    #[gtest]
    fn test_webp_replace_transparent_pixels_no_argb() -> Result<()> {
        let mut pic_yuva = Picture::new_yuva(10, 10)?;
        // This function only works on ARGB pictures.
        // It should do nothing and not crash.
        unsafe { WebPReplaceTransparentPixels(&mut pic_yuva.pic, 0xff112233) };
        Ok(())
    }

    #[gtest]
    fn test_webp_replace_transparent_pixels() -> Result<()> {
        let mut pic = Picture::new_argb(2, 2)?;
        unsafe {
            *pic.pic.argb.offset(0) = 0x00123456;
            *pic.pic.argb.offset(1) = 0xffaabbcc;
            *pic.pic.argb.offset(pic.pic.argb_stride as isize) = 0x00fedcba;
            *pic.pic.argb.offset(pic.pic.argb_stride as isize + 1) = 0x80112233;
        }

        let color: u32 = 0x00abcdef;
        unsafe { WebPReplaceTransparentPixels(&mut pic.pic, color) };

        unsafe {
            // Pixels with alpha=0 should be replaced by 'color'.
            verify_eq!(*pic.pic.argb.offset(0), color)?;
            // Pixels with alpha!=0 should be untouched.
            verify_eq!(*pic.pic.argb.offset(1), 0xffaabbcc)?;
            verify_eq!(*pic.pic.argb.offset(pic.pic.argb_stride as isize), color)?;
            verify_eq!(*pic.pic.argb.offset(pic.pic.argb_stride as isize + 1), 0x80112233)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_webp_cleanup_transparent_area_null() -> Result<()> {
        unsafe { WebPCleanupTransparentArea(ptr::null_mut()) };
        // Should not crash.
        Ok(())
    }

    #[gtest]
    fn test_webp_cleanup_transparent_area_argb() -> Result<()> {
        let mut pic = Picture::new_argb(16, 16)?;
        pic.fill_argb(0xffffffff); // fill with non-transparent

        // Make bottom-right 8x8 block transparent.
        for y in 8..16 {
            for x in 8..16 {
                unsafe {
                    *pic.pic.argb.offset((y * pic.pic.argb_stride + x) as isize) = 0x00000000;
                }
            }
        }
        // set pixel (8,8) to something to be used for flattening
        unsafe {
            *pic.pic.argb.offset((8 * pic.pic.argb_stride + 8) as isize) = 0x00aabbcc;
        }

        unsafe { WebPCleanupTransparentArea(&mut pic.pic) };

        // bottom-right 8x8 block is fully transparent and should be flattened
        // to color 0x00aabbcc.
        for y in 8..16 {
            for x in 8..16 {
                verify_eq!(
                    unsafe { *pic.pic.argb.offset((y * pic.pic.argb_stride + x) as isize) },
                    0x00aabbcc
                )?;
            }
        }
        Ok(())
    }

    #[gtest]
    fn test_webp_cleanup_transparent_area_yuva() -> Result<()> {
        let mut pic = Picture::new_yuva(16, 16)?;
        unsafe {
            for i in 0..16 * pic.pic.y_stride as usize {
                *pic.pic.y.add(i) = 100;
            }
            for i in 0..8 * pic.pic.uv_stride as usize {
                *pic.pic.u.add(i) = 100;
                *pic.pic.v.add(i) = 100;
            }
            for i in 0..16 * pic.pic.a_stride as usize {
                *pic.pic.a.add(i) = 255;
            }
        }

        // Make bottom-right 8x8 block transparent.
        for y in 8..16 {
            for x in 8..16 {
                unsafe {
                    *pic.pic.a.offset((y * pic.pic.a_stride + x) as isize) = 0;
                }
            }
        }
        // set pixel (8,8)'s yuv to something to be used for flattening
        unsafe {
            *pic.pic.y.offset((8 * pic.pic.y_stride + 8) as isize) = 110;
            *pic.pic.u.offset((4 * pic.pic.uv_stride + 4) as isize) = 120;
            *pic.pic.v.offset((4 * pic.pic.uv_stride + 4) as isize) = 130;
        }

        unsafe { WebPCleanupTransparentArea(&mut pic.pic) };

        // bottom-right 8x8 block is fully transparent and should be flattened.
        for y in 8..16 {
            for x in 8..16 {
                verify_eq!(unsafe { *pic.pic.y.offset((y * pic.pic.y_stride + x) as isize) }, 110)?;
            }
        }
        for y in 4..8 {
            for x in 4..8 {
                verify_eq!(
                    unsafe { *pic.pic.u.offset((y * pic.pic.uv_stride + x) as isize) },
                    120
                )?;
                verify_eq!(
                    unsafe { *pic.pic.v.offset((y * pic.pic.uv_stride + x) as isize) },
                    130
                )?;
            }
        }

        Ok(())
    }

    #[gtest]
    fn test_webp_blend_alpha_null() -> Result<()> {
        unsafe { WebPBlendAlpha(ptr::null_mut(), 0) };
        // Should not crash.
        Ok(())
    }

    #[gtest]
    fn test_webp_blend_alpha_argb() -> Result<()> {
        let mut pic = Picture::new_argb(1, 1)?;
        // Blend with white background 0xffffffff
        // 50% gray, 50% transparent
        unsafe {
            *pic.pic.argb.offset(0) = 0x80808080;
            WebPBlendAlpha(&mut pic.pic, 0xffffffff)
        };
        verify_eq!(unsafe { *pic.pic.argb.offset(0) }, 0xffbfbfbf)?;

        // 0% transparent pixel.
        unsafe {
            *pic.pic.argb.offset(0) = 0x00112233;
            WebPBlendAlpha(&mut pic.pic, 0xffffffff)
        };
        verify_eq!(unsafe { *pic.pic.argb.offset(0) }, 0xffffffff)?;
        Ok(())
    }

    #[gtest]
    fn test_is_transparent_argb_area() -> Result<()> {
        let mut pic = Picture::new_argb(10, 10)?;
        pic.fill_argb(0x00123456);
        verify_eq!(is_transparent_argb_area(pic.pic.argb, pic.pic.argb_stride, 10), 1)?;
        unsafe {
            *pic.pic.argb.offset((5 * pic.pic.argb_stride + 5) as isize) = 0x01000000;
        };
        verify_eq!(is_transparent_argb_area(pic.pic.argb, pic.pic.argb_stride, 10), 0)?;
        Ok(())
    }
}
