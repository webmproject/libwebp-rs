// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Speed-critical decoding functions, default plain-c implementations.

use crate::dec::{NUM_BMODES, NUM_B_DC_MODES};
use crate::dsp::{
    webp_transform_ac3_mul1, webp_transform_ac3_mul2, CPUFeature, VP8ChromaFilterFunc, VP8DecIdct,
    VP8DecIdct2, VP8DspInitNEON, VP8DspInitSSE2, VP8DspInitSSE41, VP8GetCPUInfo, VP8InitClipTables,
    VP8LumaFilterFunc, VP8PredFunc, VP8SimpleFilterFunc, VP8kabs0, VP8kclip1, VP8ksclip1,
    VP8ksclip2, BPS, VP8WHT, VP8_DITHER_AMP_CENTER, VP8_DITHER_DESCALE, VP8_DITHER_DESCALE_ROUNDER,
    WEBP_NEON_OMIT_C_CODE, WEBP_USE_NEON, WEBP_USE_SSE2, WEBP_USE_SSE41,
};
use crate::utils::{webp_u32_to_mem, WebPInt32ToMem, WebPMemToInt32};
use crate::webp_dsp_init_func;
use libc::{c_int, c_void, memcpy, memset};
use std::ptr;

//------------------------------------------------------------------------------

#[inline(always)]
fn clip_8b(v: c_int) -> u8 {
    if (v & !0xff) == 0 {
        v as u8
    } else if v < 0 {
        0
    } else {
        255
    }
}

//------------------------------------------------------------------------------
// Transforms (Paragraph 14.4)

#[inline(always)]
unsafe fn store(dst: *mut u8, x: usize, y: usize, v: c_int) {
    unsafe {
        *dst.add(x + y * BPS as usize) =
            clip_8b(*dst.add(x + y * BPS as usize) as c_int + ((v) >> 3) as c_int);
    }
}

#[inline(always)]
unsafe fn store2(dst: *mut u8, y: usize, dc: c_int, d: c_int, c: c_int) {
    unsafe {
        store(dst, 0, y, dc + d);
        store(dst, 1, y, dc + c);
        store(dst, 2, y, dc - c);
        store(dst, 3, y, dc - d);
    }
}

unsafe fn transform_one_rust(
    mut in_: *const i16, // WEBP_RESTRICT
    mut dst: *mut u8,    // WEBP_RESTRICT
) {
    unsafe {
        let mut c = [0 as c_int; 4 * 4];
        for i in 0..4 {
            // vertical pass
            let a = *in_.add(0) as c_int + *in_.add(8) as c_int; // [-4096, 4094]
            let b = *in_.add(0) as c_int - *in_.add(8) as c_int; // [-4095, 4095]
            let c_val = webp_transform_ac3_mul2(*in_.add(4) as c_int)
                - webp_transform_ac3_mul1(*in_.add(12) as c_int); // [-3783, 3783]
            let d_val = webp_transform_ac3_mul1(*in_.add(4) as c_int)
                + webp_transform_ac3_mul2(*in_.add(12) as c_int); // [-3785, 3781]
            c[i * 4 + 0] = a + d_val; // [-7881, 7875]
            c[i * 4 + 1] = b + c_val; // [-7878, 7878]
            c[i * 4 + 2] = b - c_val; // [-7878, 7878]
            c[i * 4 + 3] = a - d_val; // [-7877, 7879]
            in_ = in_.add(1);
        }
        // Each pass is expanding the dynamic range by ~3.85 (upper bound).
        // The exact value is (2. + (20091 + 35468) / 65536).
        // After the second pass, maximum interval is [-3794, 3794], assuming
        // an input in [-2048, 2047] interval. We then need to add a dst value
        // in the [0, 255] range.
        // In the worst case scenario, the input to clip_8b() can be as large as
        // [-60713, 60968].
        for i in 0..4 {
            // horizontal pass
            let dc = c[i] + 4;
            let a = dc + c[i + 8];
            let b = dc - c[i + 8];
            let c_val = webp_transform_ac3_mul2(c[i + 4]) - webp_transform_ac3_mul1(c[i + 12]);
            let d_val = webp_transform_ac3_mul1(c[i + 4]) + webp_transform_ac3_mul2(c[i + 12]);
            store(dst, 0, 0, a + d_val);
            store(dst, 1, 0, b + c_val);
            store(dst, 2, 0, b - c_val);
            store(dst, 3, 0, a - d_val);
            dst = dst.add(BPS as usize);
        }
    }
}

/// Simplified transform when only in[0], in[1] and in[4] are non-zero
unsafe fn transform_ac3_rust(
    in_: *const i16, // WEBP_RESTRICT
    dst: *mut u8,    // WEBP_RESTRICT
) {
    unsafe {
        let a = *in_.add(0) as c_int + 4;
        let c4 = webp_transform_ac3_mul2(*in_.add(4) as c_int);
        let d4 = webp_transform_ac3_mul1(*in_.add(4) as c_int);
        let c1 = webp_transform_ac3_mul2(*in_.add(1) as c_int);
        let d1 = webp_transform_ac3_mul1(*in_.add(1) as c_int);
        store2(dst, 0, a + d4, d1, c1);
        store2(dst, 1, a + c4, d1, c1);
        store2(dst, 2, a - c4, d1, c1);
        store2(dst, 3, a - d4, d1, c1);
    }
}

unsafe fn transform_two_rust(
    in_: *const i16, // WEBP_RESTRICT
    dst: *mut u8,    // WEBP_RESTRICT
    do_two: c_int,
) {
    unsafe {
        transform_one_rust(in_, dst);
        if do_two != 0 {
            transform_one_rust(in_.add(16), dst.add(4));
        }
    }
}

unsafe fn transform_uv_rust(
    in_: *const i16, // WEBP_RESTRICT
    dst: *mut u8,    // WEBP_RESTRICT
) {
    unsafe {
        VP8Transform.expect("VP8Transform must be set")(in_.add(0 * 16), dst, 1);
        VP8Transform.expect("VP8Transform must be set")(
            in_.add(2 * 16),
            dst.add(4 * (BPS as usize)),
            1,
        );
    }
}

unsafe fn transform_dc_rust(
    in_: *const i16, // WEBP_RESTRICT
    dst: *mut u8,    // WEBP_RESTRICT
) {
    unsafe {
        let dc = *in_.add(0) as c_int + 4;
        for j in 0..4 {
            for i in 0..4 {
                store(dst, i, j, dc);
            }
        }
    }
}

unsafe fn transform_dcuv_rust(
    in_: *const i16, // WEBP_RESTRICT
    dst: *mut u8,    // WEBP_RESTRICT
) {
    unsafe {
        if *in_.add(0 * 16) != 0 {
            VP8TransformDC.expect("VP8TransformDC must be set")(in_.add(0 * 16), dst);
        }
        if *in_.add(1 * 16) != 0 {
            VP8TransformDC.expect("VP8TransformDC must be set")(in_.add(1 * 16), dst.add(4));
        }
        if *in_.add(2 * 16) != 0 {
            VP8TransformDC.expect("VP8TransformDC must be set")(
                in_.add(2 * 16),
                dst.add(4 * (BPS as usize)),
            );
        }
        if *in_.add(3 * 16) != 0 {
            VP8TransformDC.expect("VP8TransformDC must be set")(
                in_.add(3 * 16),
                dst.add(4 * (BPS as usize) + 4),
            );
        }
    }
}

//------------------------------------------------------------------------------
// Paragraph 14.3

unsafe fn transform_wht_rust(
    in_: *const i16,   // WEBP_RESTRICT
    mut out: *mut i16, // WEBP_RESTRICT
) {
    unsafe {
        let mut tmp = [0 as c_int; 16];
        for i in 0..4 {
            let a0 = *in_.add(0 + i) as c_int + *in_.add(12 + i) as c_int;
            let a1 = *in_.add(4 + i) as c_int + *in_.add(8 + i) as c_int;
            let a2 = *in_.add(4 + i) as c_int - *in_.add(8 + i) as c_int;
            let a3 = *in_.add(0 + i) as c_int - *in_.add(12 + i) as c_int;
            tmp[0 + i] = a0 + a1;
            tmp[8 + i] = a0 - a1;
            tmp[4 + i] = a3 + a2;
            tmp[12 + i] = a3 - a2;
        }
        for i in 0..4 {
            let dc = tmp[0 + i * 4] + 3; // w/ rounder
            let a0 = dc + tmp[3 + i * 4];
            let a1 = tmp[1 + i * 4] + tmp[2 + i * 4];
            let a2 = tmp[1 + i * 4] - tmp[2 + i * 4];
            let a3 = dc - tmp[3 + i * 4];
            *out.add(0) = ((a0 + a1) >> 3) as i16;
            *out.add(16) = ((a3 + a2) >> 3) as i16;
            *out.add(32) = ((a0 - a1) >> 3) as i16;
            *out.add(48) = ((a3 - a2) >> 3) as i16;
            out = out.add(64);
        }
    }
}
pub static mut VP8TransformWHT: VP8WHT = None;

//------------------------------------------------------------------------------
// Intra predictions

unsafe fn dst_func(dst: *mut u8, x: usize, y: usize) -> *mut u8 {
    unsafe { dst.add(x + y * BPS as usize) }
}

#[inline(always)]
unsafe fn true_motion(mut dst: *mut u8, size: c_int) {
    unsafe {
        let top = dst.offset(-(BPS as isize));
        let clip0 = VP8kclip1.offset(-(*top.offset(-1) as isize));
        for _ in 0..size {
            let clip = clip0.offset(*dst.offset(-1) as isize);
            for x in 0..size {
                *dst.add(x as usize) = *clip.offset(*top.add(x as usize) as isize);
            }
            dst = dst.add(BPS as usize);
        }
    }
}

unsafe fn tm4_rust(dst: *mut u8) {
    unsafe { true_motion(dst, 4) }
}
unsafe fn tm8uv_rust(dst: *mut u8) {
    unsafe { true_motion(dst, 8) }
}
unsafe fn tm16_rust(dst: *mut u8) {
    unsafe { true_motion(dst, 16) }
}

//------------------------------------------------------------------------------
// 16x16

/// vertical
unsafe fn ve16_rust(mut dst: *mut u8) {
    unsafe {
        for j in 0..16 {
            memcpy(dst.add(j * BPS as usize).cast(), dst.offset(-(BPS as isize)).cast(), 16);
        }
    }
}

/// horizontal
unsafe fn he16_rust(mut dst: *mut u8) {
    unsafe {
        for _ in 0..16 {
            memset(dst.cast(), *dst.offset(-1) as c_int, 16);
            dst = dst.add(BPS as usize);
        }
    }
}

#[inline(always)]
unsafe fn put16(v: c_int, mut dst: *mut u8) {
    unsafe {
        for j in 0..16 {
            memset(dst.add(j * BPS as usize).cast(), v, 16);
        }
    }
}

/// DC
unsafe fn dc16_rust(dst: *mut u8) {
    unsafe {
        let mut dc = 16;
        for j in 0..16 {
            dc += *dst.offset(-1 + j * (BPS as isize)) as c_int
                + *dst.offset(j - BPS as isize) as c_int;
        }
        put16(dc >> 5, dst);
    }
}

/// DC with top samples not available
unsafe fn dc16_no_top_rust(dst: *mut u8) {
    unsafe {
        let mut dc = 8;
        for j in 0..16 {
            dc += *dst.offset(-1 + j * (BPS as isize)) as c_int;
        }
        put16(dc >> 4, dst);
    }
}

/// DC with left samples not available
unsafe fn dc16_no_left_rust(dst: *mut u8) {
    unsafe {
        let mut dc = 8;
        for i in 0..16 {
            dc += *dst.offset(i - BPS as isize) as c_int;
        }
        put16(dc >> 4, dst);
    }
}

/// DC with no top and left samples
unsafe fn dc16_no_top_left_rust(dst: *mut u8) {
    unsafe {
        put16(0x80, dst);
    }
}
pub static mut VP8PredLuma16: [VP8PredFunc; NUM_B_DC_MODES as usize] =
    [None; NUM_B_DC_MODES as usize];

//------------------------------------------------------------------------------
// 4x4

#[inline(always)]
fn avg3(a: c_int, b: c_int, c: c_int) -> u8 {
    (((a + 2 * b + c + 2) >> 2) & 0xff) as u8
}

#[inline(always)]
fn avg2(a: c_int, b: c_int) -> u8 {
    (((a + b + 1) >> 1) & 0xff) as u8
}

/// vertical
unsafe fn ve4_rust(mut dst: *mut u8) {
    unsafe {
        let top = dst.offset(-(BPS as isize));
        let vals = [
            avg3(*top.offset(-1) as c_int, *top.add(0) as c_int, *top.add(1) as c_int),
            avg3(*top.add(0) as c_int, *top.add(1) as c_int, *top.add(2) as c_int),
            avg3(*top.add(1) as c_int, *top.add(2) as c_int, *top.add(3) as c_int),
            avg3(*top.add(2) as c_int, *top.add(3) as c_int, *top.add(4) as c_int),
        ];
        for i in 0..4 {
            memcpy(dst.add(i * BPS as usize).cast(), vals.as_ptr().cast(), size_of_val(&vals));
        }
    }
}

/// horizontal
unsafe fn he4_rust(dst: *mut u8) {
    unsafe {
        let a = *dst.offset(-1 - BPS as isize) as c_int;
        let b = *dst.offset(-1) as c_int;
        let c = *dst.offset(-1 + BPS as isize) as c_int;
        let d = *dst.offset(-1 + 2 * BPS as isize) as c_int;
        let e = *dst.offset(-1 + 3 * BPS as isize) as c_int;
        webp_u32_to_mem(dst.add(0 * (BPS as usize)), 0x01010101u32 * avg3(a, b, c) as u32);
        webp_u32_to_mem(dst.add(1 * (BPS as usize)), 0x01010101u32 * avg3(b, c, d) as u32);
        webp_u32_to_mem(dst.add(2 * (BPS as usize)), 0x01010101u32 * avg3(c, d, e) as u32);
        webp_u32_to_mem(dst.add(3 * (BPS as usize)), 0x01010101u32 * avg3(d, e, e) as u32);
    }
}

/// DC
unsafe fn dc4_rust(mut dst: *mut u8) {
    unsafe {
        let mut dc = 4;
        for i in 0..4 {
            dc += *dst.offset(i - BPS as isize) as c_int
                + *dst.offset(-1 + i * BPS as isize) as c_int;
        }
        dc >>= 3;
        for i in 0..4 {
            memset(dst.add(i * BPS as usize).cast(), dc, 4);
        }
    }
}

/// Down-right
unsafe fn rd4_rust(dst: *mut u8) {
    unsafe {
        let i = *dst.offset(-1 + 0 * BPS as isize) as c_int;
        let j = *dst.offset(-1 + 1 * BPS as isize) as c_int;
        let k = *dst.offset(-1 + 2 * BPS as isize) as c_int;
        let l = *dst.offset(-1 + 3 * BPS as isize) as c_int;
        let x = *dst.offset(-1 - BPS as isize) as c_int;
        let a = *dst.offset(0 - BPS as isize) as c_int;
        let b = *dst.offset(1 - BPS as isize) as c_int;
        let c = *dst.offset(2 - BPS as isize) as c_int;
        let d = *dst.offset(3 - BPS as isize) as c_int;
        *dst_func(dst, 0, 3) = avg3(j, k, l);
        *dst_func(dst, 1, 3) = avg3(i, j, k);
        *dst_func(dst, 0, 2) = avg3(i, j, k);
        *dst_func(dst, 2, 3) = avg3(x, i, j);
        *dst_func(dst, 1, 2) = avg3(x, i, j);
        *dst_func(dst, 0, 1) = avg3(x, i, j);
        *dst_func(dst, 3, 3) = avg3(a, x, i);
        *dst_func(dst, 2, 2) = avg3(a, x, i);
        *dst_func(dst, 1, 1) = avg3(a, x, i);
        *dst_func(dst, 0, 0) = avg3(a, x, i);
        *dst_func(dst, 3, 2) = avg3(b, a, x);
        *dst_func(dst, 2, 1) = avg3(b, a, x);
        *dst_func(dst, 1, 0) = avg3(b, a, x);
        *dst_func(dst, 3, 1) = avg3(c, b, a);
        *dst_func(dst, 2, 0) = avg3(c, b, a);
        *dst_func(dst, 3, 0) = avg3(d, c, b);
    }
}

/// Down-left
unsafe fn ld4_rust(dst: *mut u8) {
    unsafe {
        let a = *dst.offset(0 - BPS as isize) as c_int;
        let b = *dst.offset(1 - BPS as isize) as c_int;
        let c = *dst.offset(2 - BPS as isize) as c_int;
        let d = *dst.offset(3 - BPS as isize) as c_int;
        let e = *dst.offset(4 - BPS as isize) as c_int;
        let f = *dst.offset(5 - BPS as isize) as c_int;
        let g = *dst.offset(6 - BPS as isize) as c_int;
        let h = *dst.offset(7 - BPS as isize) as c_int;
        *dst_func(dst, 0, 0) = avg3(a, b, c);
        *dst_func(dst, 1, 0) = avg3(b, c, d);
        *dst_func(dst, 0, 1) = avg3(b, c, d);
        *dst_func(dst, 2, 0) = avg3(c, d, e);
        *dst_func(dst, 1, 1) = avg3(c, d, e);
        *dst_func(dst, 0, 2) = avg3(c, d, e);
        *dst_func(dst, 3, 0) = avg3(d, e, f);
        *dst_func(dst, 2, 1) = avg3(d, e, f);
        *dst_func(dst, 1, 2) = avg3(d, e, f);
        *dst_func(dst, 0, 3) = avg3(d, e, f);
        *dst_func(dst, 3, 1) = avg3(e, f, g);
        *dst_func(dst, 2, 2) = avg3(e, f, g);
        *dst_func(dst, 1, 3) = avg3(e, f, g);
        *dst_func(dst, 3, 2) = avg3(f, g, h);
        *dst_func(dst, 2, 3) = avg3(f, g, h);
        *dst_func(dst, 3, 3) = avg3(g, h, h);
    }
}

/// Vertical-Right
unsafe fn vr4_rust(dst: *mut u8) {
    unsafe {
        let i = *dst.offset(-1 + 0 * BPS as isize) as c_int;
        let j = *dst.offset(-1 + 1 * BPS as isize) as c_int;
        let k = *dst.offset(-1 + 2 * BPS as isize) as c_int;
        let x = *dst.offset(-1 - BPS as isize) as c_int;
        let a = *dst.offset(0 - BPS as isize) as c_int;
        let b = *dst.offset(1 - BPS as isize) as c_int;
        let c = *dst.offset(2 - BPS as isize) as c_int;
        let d = *dst.offset(3 - BPS as isize) as c_int;
        *dst_func(dst, 0, 0) = avg2(x, a);
        *dst_func(dst, 1, 2) = avg2(x, a);
        *dst_func(dst, 1, 0) = avg2(a, b);
        *dst_func(dst, 2, 2) = avg2(a, b);
        *dst_func(dst, 2, 0) = avg2(b, c);
        *dst_func(dst, 3, 2) = avg2(b, c);
        *dst_func(dst, 3, 0) = avg2(c, d);

        *dst_func(dst, 0, 3) = avg3(k, j, i);
        *dst_func(dst, 0, 2) = avg3(j, i, x);
        *dst_func(dst, 0, 1) = avg3(i, x, a);
        *dst_func(dst, 1, 3) = avg3(i, x, a);
        *dst_func(dst, 1, 1) = avg3(x, a, b);
        *dst_func(dst, 2, 3) = avg3(x, a, b);
        *dst_func(dst, 2, 1) = avg3(a, b, c);
        *dst_func(dst, 3, 3) = avg3(a, b, c);
        *dst_func(dst, 3, 1) = avg3(b, c, d);
    }
}

/// Vertical-Left
unsafe fn vl4_rust(dst: *mut u8) {
    unsafe {
        let a = *dst.offset(0 - BPS as isize) as c_int;
        let b = *dst.offset(1 - BPS as isize) as c_int;
        let c = *dst.offset(2 - BPS as isize) as c_int;
        let d = *dst.offset(3 - BPS as isize) as c_int;
        let e = *dst.offset(4 - BPS as isize) as c_int;
        let f = *dst.offset(5 - BPS as isize) as c_int;
        let g = *dst.offset(6 - BPS as isize) as c_int;
        let h = *dst.offset(7 - BPS as isize) as c_int;
        *dst_func(dst, 0, 0) = avg2(a, b);
        *dst_func(dst, 1, 0) = avg2(b, c);
        *dst_func(dst, 0, 2) = avg2(b, c);
        *dst_func(dst, 2, 0) = avg2(c, d);
        *dst_func(dst, 1, 2) = avg2(c, d);
        *dst_func(dst, 3, 0) = avg2(d, e);
        *dst_func(dst, 2, 2) = avg2(d, e);

        *dst_func(dst, 0, 1) = avg3(a, b, c);
        *dst_func(dst, 1, 1) = avg3(b, c, d);
        *dst_func(dst, 0, 3) = avg3(b, c, d);
        *dst_func(dst, 2, 1) = avg3(c, d, e);
        *dst_func(dst, 1, 3) = avg3(c, d, e);
        *dst_func(dst, 3, 1) = avg3(d, e, f);
        *dst_func(dst, 2, 3) = avg3(d, e, f);
        *dst_func(dst, 3, 2) = avg3(e, f, g);
        *dst_func(dst, 3, 3) = avg3(f, g, h);
    }
}

/// Horizontal-Up
unsafe fn hu4_rust(dst: *mut u8) {
    unsafe {
        let i = *dst.offset(-1 + 0 * BPS as isize) as c_int;
        let j = *dst.offset(-1 + 1 * BPS as isize) as c_int;
        let k = *dst.offset(-1 + 2 * BPS as isize) as c_int;
        let l = *dst.offset(-1 + 3 * BPS as isize) as c_int;
        *dst_func(dst, 0, 0) = avg2(i, j);
        *dst_func(dst, 2, 0) = avg2(j, k);
        *dst_func(dst, 0, 1) = avg2(j, k);
        *dst_func(dst, 2, 1) = avg2(k, l);
        *dst_func(dst, 0, 2) = avg2(k, l);
        *dst_func(dst, 1, 0) = avg3(i, j, k);
        *dst_func(dst, 3, 0) = avg3(j, k, l);
        *dst_func(dst, 1, 1) = avg3(j, k, l);
        *dst_func(dst, 3, 1) = avg3(k, l, l);
        *dst_func(dst, 1, 2) = avg3(k, l, l);
        *dst_func(dst, 3, 2) = l as u8;
        *dst_func(dst, 2, 2) = l as u8;
        *dst_func(dst, 0, 3) = l as u8;
        *dst_func(dst, 1, 3) = l as u8;
        *dst_func(dst, 2, 3) = l as u8;
        *dst_func(dst, 3, 3) = l as u8;
    }
}

/// Horizontal-Down
unsafe fn hd4_rust(dst: *mut u8) {
    unsafe {
        let i = *dst.offset(-1 + 0 * BPS as isize) as c_int;
        let j = *dst.offset(-1 + 1 * BPS as isize) as c_int;
        let k = *dst.offset(-1 + 2 * BPS as isize) as c_int;
        let l = *dst.offset(-1 + 3 * BPS as isize) as c_int;
        let x = *dst.offset(-1 - BPS as isize) as c_int;
        let a = *dst.offset(0 - BPS as isize) as c_int;
        let b = *dst.offset(1 - BPS as isize) as c_int;
        let c = *dst.offset(2 - BPS as isize) as c_int;
        *dst_func(dst, 0, 0) = avg2(i, x);
        *dst_func(dst, 2, 1) = avg2(i, x);
        *dst_func(dst, 0, 1) = avg2(j, i);
        *dst_func(dst, 2, 2) = avg2(j, i);
        *dst_func(dst, 0, 2) = avg2(k, j);
        *dst_func(dst, 2, 3) = avg2(k, j);
        *dst_func(dst, 0, 3) = avg2(l, k);

        *dst_func(dst, 3, 0) = avg3(a, b, c);
        *dst_func(dst, 2, 0) = avg3(x, a, b);
        *dst_func(dst, 1, 0) = avg3(i, x, a);
        *dst_func(dst, 3, 1) = avg3(i, x, a);
        *dst_func(dst, 1, 1) = avg3(j, i, x);
        *dst_func(dst, 3, 2) = avg3(j, i, x);
        *dst_func(dst, 1, 2) = avg3(k, j, i);
        *dst_func(dst, 3, 3) = avg3(k, j, i);
        *dst_func(dst, 1, 3) = avg3(l, k, j);
    }
}
pub static mut VP8PredLuma4: [VP8PredFunc; NUM_BMODES as usize] = [None; NUM_BMODES as usize];

//------------------------------------------------------------------------------
// Chroma

/// vertical
unsafe fn ve8uv_rust(mut dst: *mut u8) {
    unsafe {
        for j in 0..8 {
            memcpy(dst.add(j * BPS as usize).cast(), dst.offset(-(BPS as isize)).cast(), 8);
        }
    }
}

/// horizontal
unsafe fn he8uv_rust(mut dst: *mut u8) {
    unsafe {
        for _ in 0..8 {
            memset(dst as *mut c_void, *dst.offset(-1) as c_int, 8);
            dst = dst.add(BPS as usize);
        }
    }
}

#[inline(always)]
/// helper for chroma-DC predictions
unsafe fn put8x8uv(value: u8, mut dst: *mut u8) {
    unsafe {
        for j in 0..8 {
            memset(dst.add(j * BPS as usize).cast(), value as c_int, 8);
        }
    }
}

/// DC
unsafe fn dc8uv_rust(dst: *mut u8) {
    unsafe {
        let mut dc0 = 8;
        for i in 0..8 {
            dc0 += *dst.offset(i as isize - BPS as isize) as c_int
                + *dst.offset(-1 + i as isize * BPS as isize) as c_int;
        }
        put8x8uv((dc0 >> 4) as u8, dst);
    }
}

/// DC with no left samples
unsafe fn dc8uv_no_left_rust(dst: *mut u8) {
    unsafe {
        let mut dc0 = 4;
        for i in 0..8 {
            dc0 += *dst.offset(i as isize - BPS as isize) as c_int;
        }
        put8x8uv((dc0 >> 3) as u8, dst);
    }
}

/// DC with no top samples
unsafe fn dc8uv_no_top_rust(dst: *mut u8) {
    unsafe {
        let mut dc0 = 4;
        for i in 0..8 {
            dc0 += *dst.offset(-1 + i as isize * BPS as isize) as c_int;
        }
        put8x8uv((dc0 >> 3) as u8, dst);
    }
}

/// DC with nothing
unsafe fn dc8uv_no_top_left_rust(dst: *mut u8) {
    unsafe { put8x8uv(0x80, dst) }
}
pub static mut VP8PredChroma8: [VP8PredFunc; NUM_B_DC_MODES as usize] =
    [None; NUM_B_DC_MODES as usize];

//------------------------------------------------------------------------------
// Edge filtering functions

#[inline(always)]
/// 4 pixels in, 2 pixels out
unsafe fn do_filter2_rust(p: *mut u8, step: isize) {
    unsafe {
        let p1 = *p.offset(-2 * step) as c_int;
        let p0 = *p.offset(-step) as c_int;
        let q0 = *p.offset(0) as c_int;
        let q1 = *p.offset(step) as c_int;
        let idx_sclip1 = p1 - q1;
        let a = 3 * (q0 - p0) + *VP8ksclip1.offset(idx_sclip1 as isize) as c_int; // in [-893,892]
        let a1 = *VP8ksclip2.offset(((a + 4) >> 3) as isize) as c_int; // in [-16,15]
        let a2 = *VP8ksclip2.offset(((a + 3) >> 3) as isize) as c_int;
        *p.offset(-step) = *VP8kclip1.offset((p0 + a2) as isize);
        *p.offset(0) = *VP8kclip1.offset((q0 - a1) as isize);
    }
}

#[inline(always)]
/// 4 pixels in, 4 pixels out
unsafe fn do_filter4_rust(p: *mut u8, step: isize) {
    unsafe {
        let p1 = *p.offset(-2 * step) as c_int;
        let p0 = *p.offset(-step) as c_int;
        let q0 = *p.offset(0) as c_int;
        let q1 = *p.offset(step) as c_int;
        let a = 3 * (q0 - p0);
        let a1 = *VP8ksclip2.offset(((a + 4) >> 3) as isize) as c_int;
        let a2 = *VP8ksclip2.offset(((a + 3) >> 3) as isize) as c_int;
        let a3 = (a1 + 1) >> 1;
        *p.offset(-2 * step) = *VP8kclip1.offset((p1 + a3) as isize);
        *p.offset(-step) = *VP8kclip1.offset((p0 + a2) as isize);
        *p.offset(0) = *VP8kclip1.offset((q0 - a1) as isize);
        *p.offset(step) = *VP8kclip1.offset((q1 - a3) as isize);
    }
}

#[inline(always)]
/// 6 pixels in, 6 pixels out
unsafe fn do_filter6_rust(p: *mut u8, step: isize) {
    unsafe {
        let p2 = *p.offset(-3 * step) as c_int;
        let p1 = *p.offset(-2 * step) as c_int;
        let p0 = *p.offset(-step) as c_int;
        let q0 = *p.offset(0) as c_int;
        let q1 = *p.offset(step) as c_int;
        let q2 = *p.offset(2 * step) as c_int;
        let a = *VP8ksclip1
            .offset(3 * (q0 - p0) as isize + *VP8ksclip1.offset(p1 as isize - q1 as isize) as isize)
            as c_int;
        // a is in [-128,127], a1 in [-27,27], a2 in [-18,18] and a3 in [-9,9]
        let a1 = (27 * a + 63) >> 7; // eq. to ((3 * a + 7) * 9) >> 7
        let a2 = (18 * a + 63) >> 7; // eq. to ((2 * a + 7) * 9) >> 7
        let a3 = (9 * a + 63) >> 7; // eq. to ((1 * a + 7) * 9) >> 7
        *p.offset(-3 * step) = *VP8kclip1.offset((p2 + a3) as isize);
        *p.offset(-2 * step) = *VP8kclip1.offset((p1 + a2) as isize);
        *p.offset(-step) = *VP8kclip1.offset((p0 + a1) as isize);
        *p.offset(0) = *VP8kclip1.offset((q0 - a1) as isize);
        *p.offset(step) = *VP8kclip1.offset((q1 - a2) as isize);
        *p.offset(2 * step) = *VP8kclip1.offset((q2 - a3) as isize);
    }
}

#[inline(always)]
unsafe fn hev(p: *const u8, step: isize, thresh: c_int) -> bool {
    unsafe {
        let p1 = *p.offset(-2 * step) as isize;
        let p0 = *p.offset(-step) as isize;
        let q0 = *p.offset(0) as isize;
        let q1 = *p.offset(step) as isize;
        (*VP8kabs0.offset(p1 - p0) as c_int > thresh)
            || (*VP8kabs0.offset(q1 - q0) as c_int > thresh)
    }
}

#[inline(always)]
unsafe fn needs_filter_rust(p: *const u8, step: isize, t: c_int) -> bool {
    unsafe {
        let p1 = *p.offset(-2 * step) as isize;
        let p0 = *p.offset(-step) as isize;
        let q0 = *p.offset(0) as isize;
        let q1 = *p.offset(step) as isize;
        (4 * *VP8kabs0.offset(p0 - q0) as c_int + *VP8kabs0.offset(p1 - q1) as c_int) <= t
    }
}

#[inline(always)]
unsafe fn needs_filter2_rust(p: *const u8, step: isize, t: c_int, it: c_int) -> bool {
    unsafe {
        let p3 = *p.offset(-4 * step) as isize;
        let p2 = *p.offset(-3 * step) as isize;
        let p1 = *p.offset(-2 * step) as isize;
        let p0 = *p.offset(-step) as isize;
        let q0 = *p.offset(0) as isize;
        let q1 = *p.offset(step) as isize;
        let q2 = *p.offset(2 * step) as isize;
        let q3 = *p.offset(3 * step) as isize;
        if (4 * *VP8kabs0.offset(p0 - q0) as c_int + *VP8kabs0.offset(p1 - q1) as c_int) > t {
            return false;
        }
        *VP8kabs0.offset(p3 - p2) as c_int <= it
            && *VP8kabs0.offset(p2 - p1) as c_int <= it
            && *VP8kabs0.offset(p1 - p0) as c_int <= it
            && *VP8kabs0.offset(q3 - q2) as c_int <= it
            && *VP8kabs0.offset(q2 - q1) as c_int <= it
            && *VP8kabs0.offset(q1 - q0) as c_int <= it
    }
}

//------------------------------------------------------------------------------
// Simple In-loop filtering (Paragraph 15.2)

unsafe fn simple_vfilter16_rust(p: *mut u8, stride: c_int, thresh: c_int) {
    unsafe {
        let thresh2 = 2 * thresh + 1;
        for i in 0..16 {
            if needs_filter_rust(p.add(i), stride as isize, thresh2) {
                do_filter2_rust(p.add(i), stride as isize);
            }
        }
    }
}

unsafe fn simple_hfilter16_rust(p: *mut u8, stride: c_int, thresh: c_int) {
    unsafe {
        let thresh2 = 2 * thresh + 1;
        for i in 0..16 {
            if needs_filter_rust(p.offset(i as isize * stride as isize), 1, thresh2) {
                do_filter2_rust(p.offset(i as isize * stride as isize), 1);
            }
        }
    }
}

unsafe fn simple_vfilter16i_rust(mut p: *mut u8, stride: c_int, thresh: c_int) {
    unsafe {
        for _ in 0..3 {
            p = p.offset(4 * stride as isize);
            simple_vfilter16_rust(p, stride, thresh);
        }
    }
}

unsafe fn simple_hfilter16i_rust(mut p: *mut u8, stride: c_int, thresh: c_int) {
    unsafe {
        for _ in 0..3 {
            p = p.add(4);
            simple_hfilter16_rust(p, stride, thresh);
        }
    }
}

//------------------------------------------------------------------------------
// Complex In-loop filtering (Paragraph 15.3)

#[inline(always)]
unsafe fn filter_loop26_rust(
    mut p: *mut u8,
    hstride: isize,
    vstride: isize,
    mut size: usize,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        let thresh2 = 2 * thresh + 1;
        while size > 0 {
            size -= 1;
            if needs_filter2_rust(p, hstride, thresh2, ithresh) {
                if hev(p, hstride, hev_thresh) {
                    do_filter2_rust(p, hstride);
                } else {
                    do_filter6_rust(p, hstride);
                }
            }
            p = p.offset(vstride);
        }
    }
}

#[inline(always)]
unsafe fn filter_loop24_rust(
    mut p: *mut u8,
    hstride: isize,
    vstride: isize,
    mut size: usize,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        let thresh2 = 2 * thresh + 1;
        while size > 0 {
            size -= 1;
            if needs_filter2_rust(p, hstride, thresh2, ithresh) {
                if hev(p, hstride, hev_thresh) {
                    do_filter2_rust(p, hstride);
                } else {
                    do_filter4_rust(p, hstride);
                }
            }
            p = p.offset(vstride);
        }
    }
}
/// on macroblock edges
unsafe fn vfilter16_rust(
    p: *mut u8,
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe { filter_loop26_rust(p, stride as isize, 1, 16, thresh, ithresh, hev_thresh) }
}

unsafe fn hfilter16_rust(
    p: *mut u8,
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe { filter_loop26_rust(p, 1, stride as isize, 16, thresh, ithresh, hev_thresh) }
}

/// on three inner edges
unsafe fn vfilter16i_rust(
    mut p: *mut u8,
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        for _ in 0..3 {
            p = p.offset(4 * stride as isize);
            filter_loop24_rust(p, stride as isize, 1, 16, thresh, ithresh, hev_thresh);
        }
    }
}

unsafe fn hfilter16i_rust(
    mut p: *mut u8,
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        for _ in 0..3 {
            p = p.add(4);
            filter_loop24_rust(p, 1, stride as isize, 16, thresh, ithresh, hev_thresh);
        }
    }
}
/// 8-pixels wide variant, for chroma filtering
unsafe fn vfilter8_rust(
    u: *mut u8, // WEBP_RESTRICT
    v: *mut u8, // WEBP_RESTRICT
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        filter_loop26_rust(u, stride as isize, 1, 8, thresh, ithresh, hev_thresh);
        filter_loop26_rust(v, stride as isize, 1, 8, thresh, ithresh, hev_thresh);
    }
}

unsafe fn hfilter8_rust(
    u: *mut u8, // WEBP_RESTRICT
    v: *mut u8, // WEBP_RESTRICT
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        filter_loop26_rust(u, 1, stride as isize, 8, thresh, ithresh, hev_thresh);
        filter_loop26_rust(v, 1, stride as isize, 8, thresh, ithresh, hev_thresh);
    }
}

unsafe fn v_filter8i_rust(
    u: *mut u8, // WEBP_RESTRICT
    v: *mut u8, // WEBP_RESTRICT
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        filter_loop24_rust(
            u.offset(4 * stride as isize),
            stride as isize,
            1,
            8,
            thresh,
            ithresh,
            hev_thresh,
        );
        filter_loop24_rust(
            v.offset(4 * stride as isize),
            stride as isize,
            1,
            8,
            thresh,
            ithresh,
            hev_thresh,
        );
    }
}

unsafe fn h_filter8i_rust(
    u: *mut u8, // WEBP_RESTRICT
    v: *mut u8, // WEBP_RESTRICT
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        filter_loop24_rust(u.add(4), 1, stride as isize, 8, thresh, ithresh, hev_thresh);
        filter_loop24_rust(v.add(4), 1, stride as isize, 8, thresh, ithresh, hev_thresh);
    }
}

//------------------------------------------------------------------------------

unsafe fn dither_combine8x8_rust(
    mut dither: *const u8, // WEBP_RESTRICT
    mut dst: *mut u8,      // WEBP_RESTRICT
    dst_stride: c_int,
) {
    unsafe {
        for _ in 0..8 {
            for i in 0..8 {
                let delta0 = *dither.add(i) as c_int - VP8_DITHER_AMP_CENTER;
                let delta1 = (delta0 + VP8_DITHER_DESCALE_ROUNDER) >> VP8_DITHER_DESCALE;
                *dst.add(i) = clip_8b(*dst.add(i) as c_int + delta1);
            }
            dst = dst.offset(dst_stride as isize);
            dither = dither.add(8);
        }
    }
}

//------------------------------------------------------------------------------

pub static mut VP8Transform: VP8DecIdct2 = None;
pub static mut VP8TransformAC3: VP8DecIdct = None;
pub static mut VP8TransformUV: VP8DecIdct = None;
pub static mut VP8TransformDC: VP8DecIdct = None;
pub static mut VP8TransformDCUV: VP8DecIdct = None;

pub static mut VP8VFilter16: VP8LumaFilterFunc = None;
pub static mut VP8HFilter16: VP8LumaFilterFunc = None;
pub static mut VP8VFilter8: VP8ChromaFilterFunc = None;
pub static mut VP8HFilter8: VP8ChromaFilterFunc = None;
/// filtering 3 inner edges altogether
pub static mut VP8VFilter16i: VP8LumaFilterFunc = None;
pub static mut VP8HFilter16i: VP8LumaFilterFunc = None;
/// filtering u and v altogether
pub static mut VP8VFilter8i: VP8ChromaFilterFunc = None;
pub static mut VP8HFilter8i: VP8ChromaFilterFunc = None;
pub static mut VP8SimpleVFilter16: VP8SimpleFilterFunc = None;
pub static mut VP8SimpleHFilter16: VP8SimpleFilterFunc = None;
/// filter 3 inner edges
pub static mut VP8SimpleVFilter16i: VP8SimpleFilterFunc = None;
pub static mut VP8SimpleHFilter16i: VP8SimpleFilterFunc = None;

pub static mut VP8DitherCombine8x8: Option<
    unsafe fn(
        dither: *const u8, // WEBP_RESTRICT
        dst: *mut u8,      // WEBP_RESTRICT
        dst_stride: c_int,
    ),
> = None;

/// must be called before anything using the above
pub unsafe fn VP8DspInit() {
    vp8_dsp_init();
}

webp_dsp_init_func!(vp8_dsp_init, {
    unsafe {
        VP8InitClipTables();

        if !WEBP_NEON_OMIT_C_CODE {
            VP8TransformWHT = Some(transform_wht_rust);
            VP8Transform = Some(transform_two_rust);
            VP8TransformDC = Some(transform_dc_rust);
            VP8TransformAC3 = Some(transform_ac3_rust);
        }
        VP8TransformUV = Some(transform_uv_rust);
        VP8TransformDCUV = Some(transform_dcuv_rust);

        if !WEBP_NEON_OMIT_C_CODE {
            VP8VFilter16 = Some(vfilter16_rust);
            VP8VFilter16i = Some(vfilter16i_rust);
            VP8HFilter16 = Some(hfilter16_rust);
            VP8VFilter8 = Some(vfilter8_rust);
            VP8VFilter8i = Some(v_filter8i_rust);
            VP8SimpleVFilter16 = Some(simple_vfilter16_rust);
            VP8SimpleHFilter16 = Some(simple_hfilter16_rust);
            VP8SimpleVFilter16i = Some(simple_vfilter16i_rust);
            VP8SimpleHFilter16i = Some(simple_hfilter16i_rust);
        }

        if !WEBP_NEON_OMIT_C_CODE
        /* || WEBP_NEON_WORK_AROUND_GCC */
        {
            VP8HFilter16i = Some(hfilter16i_rust);
            VP8HFilter8 = Some(hfilter8_rust);
            VP8HFilter8i = Some(h_filter8i_rust);
        }

        if !WEBP_NEON_OMIT_C_CODE {
            VP8PredLuma4[0] = Some(dc4_rust);
            VP8PredLuma4[1] = Some(tm4_rust);
            VP8PredLuma4[2] = Some(ve4_rust);
            VP8PredLuma4[4] = Some(rd4_rust);
            VP8PredLuma4[6] = Some(ld4_rust);
        }

        VP8PredLuma4[3] = Some(he4_rust);
        VP8PredLuma4[5] = Some(vr4_rust);
        VP8PredLuma4[7] = Some(vl4_rust);
        VP8PredLuma4[8] = Some(hd4_rust);
        VP8PredLuma4[9] = Some(hu4_rust);

        if !WEBP_NEON_OMIT_C_CODE {
            VP8PredLuma16[0] = Some(dc16_rust);
            VP8PredLuma16[1] = Some(tm16_rust);
            VP8PredLuma16[2] = Some(ve16_rust);
            VP8PredLuma16[3] = Some(he16_rust);
            VP8PredLuma16[4] = Some(dc16_no_top_rust);
            VP8PredLuma16[5] = Some(dc16_no_left_rust);
            VP8PredLuma16[6] = Some(dc16_no_top_left_rust);

            VP8PredChroma8[0] = Some(dc8uv_rust);
            VP8PredChroma8[1] = Some(tm8uv_rust);
            VP8PredChroma8[2] = Some(ve8uv_rust);
            VP8PredChroma8[3] = Some(he8uv_rust);
            VP8PredChroma8[4] = Some(dc8uv_no_top_rust);
            VP8PredChroma8[5] = Some(dc8uv_no_left_rust);
            VP8PredChroma8[6] = Some(dc8uv_no_top_left_rust);
        }

        VP8DitherCombine8x8 = Some(dither_combine8x8_rust);

        // If defined, use CPUInfo() to overwrite some pointers with faster versions.
        if let Some(cpu_info_func) = VP8GetCPUInfo {
            if WEBP_USE_SSE2 {
                if cpu_info_func(CPUFeature::Sse2) != 0 {
                    VP8DspInitSSE2();
                    if WEBP_USE_SSE41 {
                        if cpu_info_func(CPUFeature::Sse4_1) != 0 {
                            VP8DspInitSSE41();
                        }
                    }
                }
            }
        }

        if WEBP_USE_NEON {
            if WEBP_NEON_OMIT_C_CODE
                || VP8GetCPUInfo.map_or(false, |get_cpu_info| get_cpu_info(CPUFeature::Neon) != 0)
            {
                VP8DspInitNEON();
            }
        }

        debug_assert!(ptr::read(&raw const VP8TransformWHT).is_some());
        debug_assert!(ptr::read(&raw const VP8Transform).is_some());
        debug_assert!(ptr::read(&raw const VP8TransformDC).is_some());
        debug_assert!(ptr::read(&raw const VP8TransformAC3).is_some());
        debug_assert!(ptr::read(&raw const VP8TransformUV).is_some());
        debug_assert!(ptr::read(&raw const VP8TransformDCUV).is_some());
        debug_assert!(ptr::read(&raw const VP8VFilter16).is_some());
        debug_assert!(ptr::read(&raw const VP8HFilter16).is_some());
        debug_assert!(ptr::read(&raw const VP8VFilter8).is_some());
        debug_assert!(ptr::read(&raw const VP8HFilter8).is_some());
        debug_assert!(ptr::read(&raw const VP8VFilter16i).is_some());
        debug_assert!(ptr::read(&raw const VP8HFilter16i).is_some());
        debug_assert!(ptr::read(&raw const VP8VFilter8i).is_some());
        debug_assert!(ptr::read(&raw const VP8HFilter8i).is_some());
        debug_assert!(ptr::read(&raw const VP8SimpleVFilter16).is_some());
        debug_assert!(ptr::read(&raw const VP8SimpleHFilter16).is_some());
        debug_assert!(ptr::read(&raw const VP8SimpleVFilter16i).is_some());
        debug_assert!(ptr::read(&raw const VP8SimpleHFilter16i).is_some());
        for i in 0..(NUM_BMODES as usize) {
            debug_assert!(VP8PredLuma4[i].is_some());
        }
        for i in 0..(NUM_B_DC_MODES as usize) {
            debug_assert!(VP8PredLuma16[i].is_some());
            debug_assert!(VP8PredChroma8[i].is_some());
        }
        debug_assert!(ptr::read(&raw const VP8DitherCombine8x8).is_some());
    }
});
