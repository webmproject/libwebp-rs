// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! inline YUV<->RGB conversion function
//!
//! The exact naming is Y'CbCr, following the ITU-R BT.601 standard.
//! More information at: https://en.wikipedia.org/wiki/YCbCr
//! Y = 0.2568 * R + 0.5041 * G + 0.0979 * B + 16
//! U = -0.1482 * R - 0.2910 * G + 0.4392 * B + 128
//! V = 0.4392 * R - 0.3678 * G - 0.0714 * B + 128
//! We use 16bit fixed point operations for RGB->YUV conversion (YUV_FIX).
//!
//! For the Y'CbCr to RGB conversion, the BT.601 specification reads:
//!   R = 1.164 * (Y-16) + 1.596 * (V-128)
//!   G = 1.164 * (Y-16) - 0.813 * (V-128) - 0.392 * (U-128)
//!   B = 1.164 * (Y-16)                   + 2.017 * (U-128)
//! where Y is in the [16,235] range, and U/V in the [16,240] range.
//!
//! The fixed-point implementation used here is:
//!  R = (19077 . y             + 26149 . v - 14234) >> 6
//!  G = (19077 . y -  6419 . u - 13320 . v +  8708) >> 6
//!  B = (19077 . y + 33050 . u             - 17685) >> 6
//! where the '.' operator is the mulhi_epu16 variant:
//!   a . b = ((a << 8) * b) >> 16
//! that preserves 8 bits of fractional precision before final descaling.

use libc::c_int;

//------------------------------------------------------------------------------
// YUV -> RGB conversion

/// fixed-point precision for RGB->YUV
pub const YUV_FIX: c_int = 16;
pub const YUV_HALF: c_int = 1 << (YUV_FIX - 1);

/// fixed-point precision for YUV->RGB
pub const YUV_FIX2: c_int = 6;
pub const YUV_MASK2: c_int = (256 << YUV_FIX2) - 1;

//------------------------------------------------------------------------------
// slower on x86 by ~7-8%, but bit-exact with the SSE2/NEON version

/// _mm_mulhi_epu16 emulation
#[inline(always)]
pub fn mult_hi(v: c_int, coeff: c_int) -> c_int {
    (v * coeff) >> 8
}

#[inline(always)]
pub fn vp8_clip8(v: c_int) -> c_int {
    if (v & !YUV_MASK2) == 0 {
        v >> YUV_FIX2
    } else if v < 0 {
        0
    } else {
        255
    }
}

#[inline(always)]
pub fn vp8_yuv_to_r(y: c_int, v: c_int) -> c_int {
    vp8_clip8(mult_hi(y, 19077) + mult_hi(v, 26149) - 14234)
}

#[inline(always)]
pub fn vp8_yuv_to_g(y: c_int, u: c_int, v: c_int) -> c_int {
    vp8_clip8(mult_hi(y, 19077) - mult_hi(u, 6419) - mult_hi(v, 13320) + 8708)
}

#[inline(always)]
pub fn vp8_yuv_to_b(y: c_int, u: c_int) -> c_int {
    vp8_clip8(mult_hi(y, 19077) + mult_hi(u, 33050) - 17685)
}

#[inline(always)]
pub fn vp8_yuv_to_rgb(y: c_int, u: c_int, v: c_int, rgb: *mut u8) {
    unsafe {
        *rgb.add(0) = vp8_yuv_to_r(y, v) as u8;
        *rgb.add(1) = vp8_yuv_to_g(y, u, v) as u8;
        *rgb.add(2) = vp8_yuv_to_b(y, u) as u8;
    }
}

#[inline(always)]
pub fn vp8_yuv_to_bgr(y: c_int, u: c_int, v: c_int, bgr: *mut u8) {
    unsafe {
        *bgr.add(0) = vp8_yuv_to_b(y, u) as u8;
        *bgr.add(1) = vp8_yuv_to_g(y, u, v) as u8;
        *bgr.add(2) = vp8_yuv_to_r(y, v) as u8;
    }
}

#[inline(always)]
pub fn vp8_yuv_to_rgb565(y: c_int, u: c_int, v: c_int, rgb: *mut u8) {
    let r = vp8_yuv_to_r(y, v); // 5 usable bits
    let g = vp8_yuv_to_g(y, u, v); // 6 usable bits
    let b = vp8_yuv_to_b(y, u); // 5 usable bits
    let rg = (r & 0xf8) as u8 | (g >> 5) as u8;
    let gb = ((g << 3) & 0xe0) as u8 | (b >> 3) as u8;
    unsafe {
        if cfg!(feature = "webp_swap_16bit_csp") {
            *rgb.add(0) = gb;
            *rgb.add(1) = rg;
        } else {
            *rgb.add(0) = rg;
            *rgb.add(1) = gb;
        }
    }
}

#[inline(always)]
pub fn vp8_yuv_to_rgba4444(y: c_int, u: c_int, v: c_int, argb: *mut u8) {
    let r = vp8_yuv_to_r(y, v); // 4 usable bits
    let g = vp8_yuv_to_g(y, u, v); // 4 usable bits
    let b = vp8_yuv_to_b(y, u); // 4 usable bits
    let rg = (r & 0xf0) as u8 | (g >> 4) as u8;
    let ba = (b & 0xf0) as u8 | 0x0f; // overwrite the lower 4 bits
    unsafe {
        if cfg!(feature = "webp_swap_16bit_csp") {
            *argb.add(0) = ba;
            *argb.add(1) = rg;
        } else {
            *argb.add(0) = rg;
            *argb.add(1) = ba;
        }
    }
}

//-----------------------------------------------------------------------------
// Alpha handling variants

#[inline(always)]
pub fn vp8_yuv_to_argb(y: u8, u: u8, v: u8, argb: *mut u8) {
    unsafe {
        *argb.add(0) = 0xff;
        vp8_yuv_to_rgb(y as c_int, u as c_int, v as c_int, argb.add(1));
    }
}

#[inline(always)]
pub fn vp8_yuv_to_bgra(y: u8, u: u8, v: u8, bgra: *mut u8) {
    vp8_yuv_to_bgr(y as c_int, u as c_int, v as c_int, bgra);
    unsafe {
        *bgra.add(3) = 0xff;
    }
}

#[inline(always)]
pub fn vp8_yuv_to_rgba(y: u8, u: u8, v: u8, rgba: *mut u8) {
    vp8_yuv_to_rgb(y as c_int, u as c_int, v as c_int, rgba);
    unsafe {
        *rgba.add(3) = 0xff;
    }
}

//------------------------------------------------------------------------------
// RGB -> YUV conversion

/// Stub functions that can be called with various rounding values:
#[inline(always)]
pub fn vp8_clip_uv(mut uv: c_int, rounding: c_int) -> c_int {
    uv = (uv + rounding + (128 << (YUV_FIX + 2))) >> (YUV_FIX + 2);
    if (uv & !0xff) == 0 {
        uv
    } else if uv < 0 {
        0
    } else {
        255
    }
}

#[inline(always)]
pub fn vp8_rgb_to_y(r: c_int, g: c_int, b: c_int, rounding: c_int) -> c_int {
    let luma = 16839 * r + 33059 * g + 6420 * b;
    (luma + rounding + (16 << YUV_FIX)) >> YUV_FIX // no need to clip
}

#[inline(always)]
pub fn vp8_rgb_to_u(r: c_int, g: c_int, b: c_int, rounding: c_int) -> c_int {
    let u = -9719 * r - 19081 * g + 28800 * b;
    vp8_clip_uv(u, rounding)
}

#[inline(always)]
pub fn vp8_rgb_to_v(r: c_int, g: c_int, b: c_int, rounding: c_int) -> c_int {
    let v = 28800 * r - 24116 * g - 4684 * b;
    vp8_clip_uv(v, rounding)
}
