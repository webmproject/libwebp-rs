// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Speed-critical encoding functions.

#![allow(edition_2024_expr_fragment_specifier)]
#![allow(unused)]

use crate::dsp::{
    get_vp8_cpu_info, webp_transform_ac3_mul1, webp_transform_ac3_mul2, CPUFeature, VP8BlockCopy,
    VP8CHisto, VP8DspInit, VP8EncDspInitAVX2, VP8EncDspInitNEON, VP8EncDspInitSSE2,
    VP8EncDspInitSSE41, VP8Fdct, VP8Histogram, VP8Idct, VP8Intra4Preds, VP8IntraPreds,
    VP8MeanMetric, VP8Metric, VP8Quantize2Blocks, VP8QuantizeBlock, VP8QuantizeBlockWHT,
    VP8WMetric, BPS, MAX_COEFF_THRESH, VP8WHT, WEBP_AARCH64, WEBP_NEON_OMIT_C_CODE, WEBP_USE_AVX2,
    WEBP_USE_NEON, WEBP_USE_SSE41,
};
use crate::enc::{
    quantdiv, VP8Matrix, C8DC8, C8HE8, C8TM8, C8VE8, I16DC16, I16HE16, I16TM16, I16VE16, I4DC4,
    I4HD4, I4HE4, I4HU4, I4LD4, I4RD4, I4TM4, I4VE4, I4VL4, I4VR4, MAX_LEVEL, QFIX,
};
use crate::utils::webp_u32_to_mem;
use crate::webp_dsp_init_func;
use libc::{c_int, memcpy, memset, size_t};
use std::{ptr, sync::Once};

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

#[inline(always)]
fn clip_max(v: c_int, max: c_int) -> c_int {
    if v > max {
        max
    } else {
        v
    }
}

//------------------------------------------------------------------------------
// Compute susceptibility based on DCT-coeff histograms:
// the higher, the "easier" the macroblock is to compress.

pub static VP8DspScan: [c_int; 16 + 4 + 4] = [
    // Luma
    0 + 0 * BPS as c_int,
    4 + 0 * BPS as c_int,
    8 + 0 * BPS as c_int,
    12 + 0 * BPS as c_int,
    0 + 4 * BPS as c_int,
    4 + 4 * BPS as c_int,
    8 + 4 * BPS as c_int,
    12 + 4 * BPS as c_int,
    0 + 8 * BPS as c_int,
    4 + 8 * BPS as c_int,
    8 + 8 * BPS as c_int,
    12 + 8 * BPS as c_int,
    0 + 12 * BPS as c_int,
    4 + 12 * BPS as c_int,
    8 + 12 * BPS as c_int,
    12 + 12 * BPS as c_int,
    0 + 0 * BPS as c_int,
    4 + 0 * BPS as c_int,
    0 + 4 * BPS as c_int,
    4 + 4 * BPS as c_int, // U
    8 + 0 * BPS as c_int,
    12 + 0 * BPS as c_int,
    8 + 4 * BPS as c_int,
    12 + 4 * BPS as c_int, // V
];

/// general-purpose util function
#[inline(always)]
pub(crate) fn vp8_set_histogram_data(
    distribution: &[c_int; MAX_COEFF_THRESH as usize + 1],
    histo: &mut VP8Histogram,
) {
    let mut max_value = 0;
    let mut last_non_zero = 1;
    for (k, &value) in distribution.iter().enumerate() {
        if value > max_value {
            max_value = value;
        }
        if value > 0 {
            last_non_zero = k as c_int;
        }
    }
    histo.max_value = max_value;
    histo.last_non_zero = last_non_zero;
}

unsafe fn collect_histogram_rust(
    ref_: *const u8, // WEBP_RESTRICT
    pred: *const u8, // WEBP_RESTRICT
    start_block: c_int,
    end_block: c_int,
    histo: &mut VP8Histogram,
) {
    unsafe {
        let mut distribution: [c_int; (MAX_COEFF_THRESH + 1) as usize] =
            [0; (MAX_COEFF_THRESH + 1) as usize];
        for j in start_block..end_block {
            let mut out: [i16; 16] = [0; 16];
            VP8FTransform.expect("VP8FTransform must be set")(
                ref_.offset(VP8DspScan[j as usize] as isize),
                pred.offset(VP8DspScan[j as usize] as isize),
                out.as_mut_ptr(),
            );

            // Convert coefficients to bin.
            for k in 0..16 {
                let v = (out[k] as i32).abs() >> 3;
                let clipped_value = clip_max(v, MAX_COEFF_THRESH);
                distribution[clipped_value as usize] += 1;
            }
        }
        vp8_set_histogram_data(&distribution, histo);
    }
}

//------------------------------------------------------------------------------
// run-time tables (~4k)

/// clips [-255,510] to [0,255]
static mut CLIP1: [u8; 255 + 510 + 1] = [0; 255 + 510 + 1];
static TABLES_INIT: Once = Once::new();

fn init_tables() {
    TABLES_INIT.call_once(|| unsafe {
        for i in -255..=(255 + 255) {
            CLIP1[(255 + i) as usize] = clip_8b(i);
        }
    });
}

//------------------------------------------------------------------------------
// Transforms (Paragraph 14.4)

macro_rules! store {
    ($x:expr, $y:expr, $v:expr, $ref_:expr, $dst:expr) => {
        *$dst.add(($x) as usize + ($y) as usize * BPS as usize) = clip_8b(
            *$ref_.add(($x) as usize + ($y) as usize * BPS as usize) as c_int + (($v) >> 3),
        );
    };
}

#[inline(always)]
unsafe fn itransform_one(
    ref_: *const u8,     // WEBP_RESTRICT
    mut in_: *const i16, // WEBP_RESTRICT
    dst: *mut u8,        // WEBP_RESTRICT
) {
    unsafe {
        let mut c = [0 as c_int; 4 * 4];
        let mut tmp = c.as_mut_ptr();
        for _ in 0..4 {
            // vertical pass
            let a = *in_.add(0) as c_int + *in_.add(8) as c_int;
            let b = *in_.add(0) as c_int - *in_.add(8) as c_int;
            let c_val = webp_transform_ac3_mul2(*in_.add(4) as c_int)
                - webp_transform_ac3_mul1(*in_.add(12) as c_int);
            let d = webp_transform_ac3_mul1(*in_.add(4) as c_int)
                + webp_transform_ac3_mul2(*in_.add(12) as c_int);
            *tmp.add(0) = a + d;
            *tmp.add(1) = b + c_val;
            *tmp.add(2) = b - c_val;
            *tmp.add(3) = a - d;
            tmp = tmp.add(4);
            in_ = in_.add(1);
        }

        let mut tmp = c.as_ptr();
        for i in 0..4 {
            // horizontal pass
            let dc = *tmp.add(0) + 4;
            let a = dc + *tmp.add(8);
            let b = dc - *tmp.add(8);
            let c_val =
                webp_transform_ac3_mul2(*tmp.add(4)) - webp_transform_ac3_mul1(*tmp.add(12));
            let d = webp_transform_ac3_mul1(*tmp.add(4)) + webp_transform_ac3_mul2(*tmp.add(12));
            store!(0, i, a + d, ref_, dst);
            store!(1, i, b + c_val, ref_, dst);
            store!(2, i, b - c_val, ref_, dst);
            store!(3, i, a - d, ref_, dst);
            tmp = tmp.add(1);
        }
    }
}

unsafe fn itransform_rust(
    ref_: *const u8, // WEBP_RESTRICT
    in_: *const i16, // WEBP_RESTRICT
    dst: *mut u8,    // WEBP_RESTRICT
    do_two: c_int,
) {
    unsafe {
        itransform_one(ref_, in_, dst);
        if do_two != 0 {
            itransform_one(ref_.add(4), in_.add(16), dst.add(4));
        }
    }
}

unsafe fn ftransform_rust(
    mut src: *const u8,  // WEBP_RESTRICT
    mut ref_: *const u8, // WEBP_RESTRICT
    out: *mut i16,       // WEBP_RESTRICT
) {
    unsafe {
        let mut tmp = [0 as c_int; 16];
        for i in 0..4 {
            let d0 = *src.add(0) as c_int - *ref_.add(0) as c_int; // 9b [-255,255]
            let d1 = *src.add(1) as c_int - *ref_.add(1) as c_int;
            let d2 = *src.add(2) as c_int - *ref_.add(2) as c_int;
            let d3 = *src.add(3) as c_int - *ref_.add(3) as c_int;
            let a0 = d0 + d3; // 10b                      [-510,510]
            let a1 = d1 + d2;
            let a2 = d1 - d2;
            let a3 = d0 - d3;
            tmp[0 + i * 4] = (a0 + a1) * 8; // 14b                      [-8160,8160]
            tmp[1 + i * 4] = (a2 * 2217 + a3 * 5352 + 1812) >> 9; // [-7536,7542]
            tmp[2 + i * 4] = (a0 - a1) * 8;
            tmp[3 + i * 4] = (a3 * 2217 - a2 * 5352 + 937) >> 9;
            src = src.add(BPS as usize);
            ref_ = ref_.add(BPS as usize);
        }
        for i in 0..4 {
            let a0 = tmp[0 + i] + tmp[12 + i]; // 15b
            let a1 = tmp[4 + i] + tmp[8 + i];
            let a2 = tmp[4 + i] - tmp[8 + i];
            let a3 = tmp[0 + i] - tmp[12 + i];
            *out.add(0 + i) = ((a0 + a1 + 7) >> 4) as i16; // 12b
            *out.add(4 + i) =
                (((a2 * 2217 + a3 * 5352 + 12000) >> 16) + if a3 != 0 { 1 } else { 0 }) as i16;
            *out.add(8 + i) = ((a0 - a1 + 7) >> 4) as i16;
            *out.add(12 + i) = ((a3 * 2217 - a2 * 5352 + 51000) >> 16) as i16;
        }
    }
}

unsafe fn ftransform2_rust(
    src: *const u8,  // WEBP_RESTRICT
    ref_: *const u8, // WEBP_RESTRICT
    out: *mut i16,   // WEBP_RESTRICT
) {
    unsafe {
        VP8FTransform.expect("VP8FTransform must be set")(src, ref_, out);
        VP8FTransform.expect("VP8FTransform must be set")(src.add(4), ref_.add(4), out.add(16));
    }
}

unsafe fn ftransform_wht_rust(
    mut in_: *const i16, // WEBP_RESTRICT
    out: *mut i16,       // WEBP_RESTRICT
) {
    unsafe {
        // input is 12b signed
        let mut tmp = [0i32; 16];
        for i in 0..4 {
            let a0 = *in_.add(0 * 16) as i32 + *in_.add(2 * 16) as i32; // 13b
            let a1 = *in_.add(1 * 16) as i32 + *in_.add(3 * 16) as i32;
            let a2 = *in_.add(1 * 16) as i32 - *in_.add(3 * 16) as i32;
            let a3 = *in_.add(0 * 16) as i32 - *in_.add(2 * 16) as i32;
            tmp[0 + i * 4] = a0 + a1; // 14b
            tmp[1 + i * 4] = a3 + a2;
            tmp[2 + i * 4] = a3 - a2;
            tmp[3 + i * 4] = a0 - a1;
            in_ = in_.add(64);
        }
        for i in 0..4 {
            let a0 = tmp[0 + i] + tmp[8 + i]; // 15b
            let a1 = tmp[4 + i] + tmp[12 + i];
            let a2 = tmp[4 + i] - tmp[12 + i];
            let a3 = tmp[0 + i] - tmp[8 + i];
            let b0 = a0 + a1; // 16b
            let b1 = a3 + a2;
            let b2 = a3 - a2;
            let b3 = a0 - a1;
            *out.add(0 + i) = (b0 >> 1) as i16; // 15b
            *out.add(4 + i) = (b1 >> 1) as i16;
            *out.add(8 + i) = (b2 >> 1) as i16;
            *out.add(12 + i) = (b3 >> 1) as i16;
        }
    }
}

//------------------------------------------------------------------------------
// Intra predictions

#[inline(always)]
unsafe fn fill(mut dst: *mut u8, value: c_int, size: c_int) {
    unsafe {
        for j in 0..size {
            memset(dst.offset(j as isize * BPS as isize).cast(), value, size as size_t);
        }
    }
}

#[inline(always)]
unsafe fn vertical_pred(
    mut dst: *mut u8, // WEBP_RESTRICT
    top: *const u8,   // WEBP_RESTRICT
    size: c_int,
) {
    unsafe {
        if !top.is_null() {
            for j in 0..size {
                memcpy(dst.offset(j as isize * BPS as isize).cast(), top.cast(), size as size_t);
            }
        } else {
            fill(dst, 127, size);
        }
    }
}

#[inline(always)]
unsafe fn horizontal_pred(
    mut dst: *mut u8, // WEBP_RESTRICT
    left: *const u8,  // WEBP_RESTRICT
    size: c_int,
) {
    unsafe {
        if !left.is_null() {
            for j in 0..size {
                memset(
                    dst.offset(j as isize * BPS as isize).cast(),
                    *left.add(j as usize) as c_int,
                    size as size_t,
                );
            }
        } else {
            fill(dst, 129, size);
        }
    }
}

#[inline(always)]
unsafe fn true_motion(
    mut dst: *mut u8, // WEBP_RESTRICT
    left: *const u8,  // WEBP_RESTRICT
    top: *const u8,   // WEBP_RESTRICT
    size: c_int,
) {
    unsafe {
        if !left.is_null() {
            if !top.is_null() {
                let clip = (&raw const CLIP1[0]).offset(255 - (*left.offset(-1) as isize));
                for y in 0..size {
                    let clip_table = clip.offset(*left.offset(y as isize) as isize);
                    for x in 0..size {
                        *dst.offset(x as isize) =
                            *clip_table.offset(*top.offset(x as isize) as isize);
                    }
                    dst = dst.add(BPS as usize);
                }
            } else {
                horizontal_pred(dst, left, size);
            }
        } else {
            // true motion without left samples (hence: with default 129 value)
            // is equivalent to VE prediction where you just copy the top samples.
            // Note that if top samples are not available, the default value is
            // then 129, and not 127 as in the VerticalPred case.
            if !top.is_null() {
                vertical_pred(dst, top, size);
            } else {
                fill(dst, 129, size);
            }
        }
    }
}

#[inline(always)]
unsafe fn dc_mode(
    dst: *mut u8,    // WEBP_RESTRICT
    left: *const u8, // WEBP_RESTRICT
    top: *const u8,  // WEBP_RESTRICT
    size: c_int,
    round: c_int,
    shift: c_int,
) {
    unsafe {
        let mut dc = 0;
        if !top.is_null() {
            for j in 0..size {
                dc += *top.add(j as usize) as c_int;
            }
            if !left.is_null() {
                // top and left present
                for j in 0..size {
                    dc += *left.add(j as usize) as c_int;
                }
            } else {
                // top, but no left
                dc += dc;
            }
            dc = (dc + round) >> shift;
        } else if !left.is_null() {
            // left but no top
            for j in 0..size {
                dc += *left.add(j as usize) as c_int;
            }
            dc += dc;
            dc = (dc + round) >> shift;
        } else {
            // no top, no left, nothing.
            dc = 0x80;
        }
        fill(dst, dc, size);
    }
}

//------------------------------------------------------------------------------
// Chroma 8x8 prediction (paragraph 12.2)

unsafe fn intra_chroma_preds_rust(
    mut dst: *mut u8,    // WEBP_RESTRICT
    mut left: *const u8, // WEBP_RESTRICT
    mut top: *const u8,  // WEBP_RESTRICT
) {
    unsafe {
        // U block
        dc_mode(dst.add(C8DC8), left, top, 8, 8, 4);
        vertical_pred(dst.add(C8VE8), top, 8);
        horizontal_pred(dst.add(C8HE8), left, 8);
        true_motion(dst.add(C8TM8), left, top, 8);
        // V block
        dst = dst.add(8);
        if !top.is_null() {
            top = top.add(8);
        }
        if !left.is_null() {
            left = left.add(16);
        }
        dc_mode(dst.add(C8DC8), left, top, 8, 8, 4);
        vertical_pred(dst.add(C8VE8), top, 8);
        horizontal_pred(dst.add(C8HE8), left, 8);
        true_motion(dst.add(C8TM8), left, top, 8);
    }
}

//------------------------------------------------------------------------------
// luma 16x16 prediction (paragraph 12.3)

unsafe fn intra16_preds_rust(
    dst: *mut u8,    // WEBP_RESTRICT
    left: *const u8, // WEBP_RESTRICT
    top: *const u8,  // WEBP_RESTRICT
) {
    unsafe {
        dc_mode(dst.add(I16DC16), left, top, 16, 16, 5);
        vertical_pred(dst.add(I16VE16), top, 16);
        horizontal_pred(dst.add(I16HE16), left, 16);
        true_motion(dst.add(I16TM16), left, top, 16);
    }
}

//------------------------------------------------------------------------------
// luma 4x4 prediction

#[inline(always)]
unsafe fn dst_ptr(dst: *mut u8, x: usize, y: usize) -> *mut u8 {
    unsafe { dst.add(x + y * BPS as usize) }
}

#[inline(always)]
fn avg3(a: u8, b: u8, c: u8) -> u8 {
    (((a as u32) + 2 * (b as u32) + (c as u32) + 2) >> 2) as u8
}

#[inline(always)]
fn avg2(a: u8, b: u8) -> u8 {
    (((a as u32) + (b as u32) + 1) >> 1) as u8
}

/// Computes 4x4 vertical intra prediction from top boundary samples.
unsafe fn ve4(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let vals = [
            avg3(*top.offset(-1), *top.offset(0), *top.offset(1)),
            avg3(*top.offset(0), *top.offset(1), *top.offset(2)),
            avg3(*top.offset(1), *top.offset(2), *top.offset(3)),
            avg3(*top.offset(2), *top.offset(3), *top.offset(4)),
        ];
        for i in 0..4 {
            memcpy(dst.add(i * BPS as usize).cast(), vals.as_ptr().cast(), 4);
        }
    }
}

/// Computes 4x4 horizontal intra prediction from left boundary samples.
unsafe fn he4(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let x = *top.offset(-1);
        let i = *top.offset(-2);
        let j = *top.offset(-3);
        let k = *top.offset(-4);
        let l = *top.offset(-5);
        webp_u32_to_mem(dst.add(0 * BPS as usize), 0x01010101u32 * avg3(x, i, j) as u32);
        webp_u32_to_mem(dst.add(1 * BPS as usize), 0x01010101u32 * avg3(i, j, k) as u32);
        webp_u32_to_mem(dst.add(2 * BPS as usize), 0x01010101u32 * avg3(j, k, l) as u32);
        webp_u32_to_mem(dst.add(3 * BPS as usize), 0x01010101u32 * avg3(k, l, l) as u32);
    }
}

unsafe fn dc4(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let mut dc = 4u32;
        for i in 0..4 {
            dc += *top.add(i) as u32 + *top.offset(-5 + i as isize) as u32;
        }
        fill(dst, (dc >> 3) as c_int, 4);
    }
}

unsafe fn rd4(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let x = *top.offset(-1);
        let i = *top.offset(-2);
        let j = *top.offset(-3);
        let k = *top.offset(-4);
        let l = *top.offset(-5);
        let a = *top.offset(0);
        let b = *top.offset(1);
        let c = *top.offset(2);
        let d = *top.offset(3);

        *dst_ptr(dst, 0, 3) = avg3(j, k, l);
        let val_ijk = avg3(i, j, k);
        *dst_ptr(dst, 0, 2) = val_ijk;
        *dst_ptr(dst, 1, 3) = val_ijk;
        let val_xij = avg3(x, i, j);
        *dst_ptr(dst, 0, 1) = val_xij;
        *dst_ptr(dst, 1, 2) = val_xij;
        *dst_ptr(dst, 2, 3) = val_xij;
        let val_axi = avg3(a, x, i);
        *dst_ptr(dst, 0, 0) = val_axi;
        *dst_ptr(dst, 1, 1) = val_axi;
        *dst_ptr(dst, 2, 2) = val_axi;
        *dst_ptr(dst, 3, 3) = val_axi;
        let val_bax = avg3(b, a, x);
        *dst_ptr(dst, 1, 0) = val_bax;
        *dst_ptr(dst, 2, 1) = val_bax;
        *dst_ptr(dst, 3, 2) = val_bax;
        let val_cba = avg3(c, b, a);
        *dst_ptr(dst, 2, 0) = val_cba;
        *dst_ptr(dst, 3, 1) = val_cba;
        *dst_ptr(dst, 3, 0) = avg3(d, c, b);
    }
}

unsafe fn ld4(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let a = *top.offset(0);
        let b = *top.offset(1);
        let c = *top.offset(2);
        let d = *top.offset(3);
        let e = *top.offset(4);
        let f = *top.offset(5);
        let g = *top.offset(6);
        let h = *top.offset(7);

        *dst_ptr(dst, 0, 0) = avg3(a, b, c);
        let val_bcd = avg3(b, c, d);
        *dst_ptr(dst, 1, 0) = val_bcd;
        *dst_ptr(dst, 0, 1) = val_bcd;
        let val_cde = avg3(c, d, e);
        *dst_ptr(dst, 2, 0) = val_cde;
        *dst_ptr(dst, 1, 1) = val_cde;
        *dst_ptr(dst, 0, 2) = val_cde;
        let val_def = avg3(d, e, f);
        *dst_ptr(dst, 3, 0) = val_def;
        *dst_ptr(dst, 2, 1) = val_def;
        *dst_ptr(dst, 1, 2) = val_def;
        *dst_ptr(dst, 0, 3) = val_def;
        let val_efg = avg3(e, f, g);
        *dst_ptr(dst, 3, 1) = val_efg;
        *dst_ptr(dst, 2, 2) = val_efg;
        *dst_ptr(dst, 1, 3) = val_efg;
        let val_fgh = avg3(f, g, h);
        *dst_ptr(dst, 3, 2) = val_fgh;
        *dst_ptr(dst, 2, 3) = val_fgh;
        *dst_ptr(dst, 3, 3) = avg3(g, h, h);
    }
}

unsafe fn vr4(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let x = *top.offset(-1);
        let i = *top.offset(-2);
        let j = *top.offset(-3);
        let k = *top.offset(-4);
        let a = *top.offset(0);
        let b = *top.offset(1);
        let c = *top.offset(2);
        let d = *top.offset(3);

        let val_xa = avg2(x, a);
        *dst_ptr(dst, 0, 0) = val_xa;
        *dst_ptr(dst, 1, 2) = val_xa;
        let val_ab = avg2(a, b);
        *dst_ptr(dst, 1, 0) = val_ab;
        *dst_ptr(dst, 2, 2) = val_ab;
        let val_bc = avg2(b, c);
        *dst_ptr(dst, 2, 0) = val_bc;
        *dst_ptr(dst, 3, 2) = val_bc;
        *dst_ptr(dst, 3, 0) = avg2(c, d);

        *dst_ptr(dst, 0, 3) = avg3(k, j, i);
        *dst_ptr(dst, 0, 2) = avg3(j, i, x);
        let val_ixa = avg3(i, x, a);
        *dst_ptr(dst, 0, 1) = val_ixa;
        *dst_ptr(dst, 1, 3) = val_ixa;
        let val_xab = avg3(x, a, b);
        *dst_ptr(dst, 1, 1) = val_xab;
        *dst_ptr(dst, 2, 3) = val_xab;
        let val_abc = avg3(a, b, c);
        *dst_ptr(dst, 2, 1) = val_abc;
        *dst_ptr(dst, 3, 3) = val_abc;
        *dst_ptr(dst, 3, 1) = avg3(b, c, d);
    }
}

unsafe fn vl4(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let a = *top.offset(0);
        let b = *top.offset(1);
        let c = *top.offset(2);
        let d = *top.offset(3);
        let e = *top.offset(4);
        let f = *top.offset(5);
        let g = *top.offset(6);
        let h = *top.offset(7);

        *dst_ptr(dst, 0, 0) = avg2(a, b);
        let val_bc2 = avg2(b, c);
        *dst_ptr(dst, 1, 0) = val_bc2;
        *dst_ptr(dst, 0, 2) = val_bc2;
        let val_cd2 = avg2(c, d);
        *dst_ptr(dst, 2, 0) = val_cd2;
        *dst_ptr(dst, 1, 2) = val_cd2;
        let val_de2 = avg2(d, e);
        *dst_ptr(dst, 3, 0) = val_de2;
        *dst_ptr(dst, 2, 2) = val_de2;

        *dst_ptr(dst, 0, 1) = avg3(a, b, c);
        let val_bcd3 = avg3(b, c, d);
        *dst_ptr(dst, 1, 1) = val_bcd3;
        *dst_ptr(dst, 0, 3) = val_bcd3;
        let val_cde3 = avg3(c, d, e);
        *dst_ptr(dst, 2, 1) = val_cde3;
        *dst_ptr(dst, 1, 3) = val_cde3;
        let val_def3 = avg3(d, e, f);
        *dst_ptr(dst, 3, 1) = val_def3;
        *dst_ptr(dst, 2, 3) = val_def3;
        *dst_ptr(dst, 3, 2) = avg3(e, f, g);
        *dst_ptr(dst, 3, 3) = avg3(f, g, h);
    }
}

unsafe fn hu4(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let i = *top.offset(-2);
        let j = *top.offset(-3);
        let k = *top.offset(-4);
        let l = *top.offset(-5);

        *dst_ptr(dst, 0, 0) = avg2(i, j);
        let val_jk2 = avg2(j, k);
        *dst_ptr(dst, 2, 0) = val_jk2;
        *dst_ptr(dst, 0, 1) = val_jk2;
        let val_kl2 = avg2(k, l);
        *dst_ptr(dst, 2, 1) = val_kl2;
        *dst_ptr(dst, 0, 2) = val_kl2;
        *dst_ptr(dst, 1, 0) = avg3(i, j, k);
        let val_jkl3 = avg3(j, k, l);
        *dst_ptr(dst, 3, 0) = val_jkl3;
        *dst_ptr(dst, 1, 1) = val_jkl3;
        let val_kll3 = avg3(k, l, l);
        *dst_ptr(dst, 3, 1) = val_kll3;
        *dst_ptr(dst, 1, 2) = val_kll3;
        *dst_ptr(dst, 3, 2) = l;
        *dst_ptr(dst, 2, 2) = l;
        *dst_ptr(dst, 0, 3) = l;
        *dst_ptr(dst, 1, 3) = l;
        *dst_ptr(dst, 2, 3) = l;
        *dst_ptr(dst, 3, 3) = l;
    }
}

unsafe fn hd4(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        let x = *top.offset(-1);
        let i = *top.offset(-2);
        let j = *top.offset(-3);
        let k = *top.offset(-4);
        let l = *top.offset(-5);
        let a = *top.offset(0);
        let b = *top.offset(1);
        let c = *top.offset(2);

        let val_ix2 = avg2(i, x);
        *dst_ptr(dst, 0, 0) = val_ix2;
        *dst_ptr(dst, 2, 1) = val_ix2;
        let val_ji2 = avg2(j, i);
        *dst_ptr(dst, 0, 1) = val_ji2;
        *dst_ptr(dst, 2, 2) = val_ji2;
        let val_kj2 = avg2(k, j);
        *dst_ptr(dst, 0, 2) = val_kj2;
        *dst_ptr(dst, 2, 3) = val_kj2;
        *dst_ptr(dst, 0, 3) = avg2(l, k);

        *dst_ptr(dst, 3, 0) = avg3(a, b, c);
        *dst_ptr(dst, 2, 0) = avg3(x, a, b);
        let val_ixa3 = avg3(i, x, a);
        *dst_ptr(dst, 1, 0) = val_ixa3;
        *dst_ptr(dst, 3, 1) = val_ixa3;
        let val_jix3 = avg3(j, i, x);
        *dst_ptr(dst, 1, 1) = val_jix3;
        *dst_ptr(dst, 3, 2) = val_jix3;
        let val_kji3 = avg3(k, j, i);
        *dst_ptr(dst, 1, 2) = val_kji3;
        *dst_ptr(dst, 3, 3) = val_kji3;
        *dst_ptr(dst, 1, 3) = avg3(l, k, j);
    }
}

unsafe fn tm4(
    mut dst: *mut u8, // WEBP_RESTRICT
    top: *const u8,   // WEBP_RESTRICT
) {
    unsafe {
        let clip = (&raw const CLIP1[0]).offset(255 - (*top.offset(-1) as isize));
        for y in 0..4 {
            let clip_table = clip.offset(*top.offset(-2 - y as isize) as isize);
            for x in 0..4 {
                *dst.offset(x as isize) = *clip_table.offset(*top.offset(x as isize) as isize);
            }
            dst = dst.add(BPS as usize);
        }
    }
}

/// Left samples are top[-5 .. -2], top_left is top[-1], top are
/// located at top[0..3], and top right is top[4..7]
unsafe fn intra4_preds_rust(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        dc4(dst.add(I4DC4), top);
        tm4(dst.add(I4TM4), top);
        ve4(dst.add(I4VE4), top);
        he4(dst.add(I4HE4), top);
        rd4(dst.add(I4RD4), top);
        vr4(dst.add(I4VR4), top);
        ld4(dst.add(I4LD4), top);
        vl4(dst.add(I4VL4), top);
        hd4(dst.add(I4HD4), top);
        hu4(dst.add(I4HU4), top);
    }
}

//------------------------------------------------------------------------------
// Metric

unsafe fn get_sse(
    mut a: *const u8, // WEBP_RESTRICT
    mut b: *const u8, // WEBP_RESTRICT
    w: c_int,
    h: c_int,
) -> c_int {
    unsafe {
        let mut count = 0;
        for _ in 0..h {
            for x in 0..w as usize {
                let diff = *a.add(x) as c_int - *b.add(x) as c_int;
                count += diff * diff;
            }
            a = a.add(BPS as usize);
            b = b.add(BPS as usize);
        }
        count
    }
}

unsafe fn sse16x16_rust(
    a: *const u8, // WEBP_RESTRICT
    b: *const u8, // WEBP_RESTRICT
) -> c_int {
    unsafe { get_sse(a, b, 16, 16) }
}
unsafe fn sse16x8_rust(
    a: *const u8, // WEBP_RESTRICT
    b: *const u8, // WEBP_RESTRICT
) -> c_int {
    unsafe { get_sse(a, b, 16, 8) }
}
unsafe fn sse8x8_rust(
    a: *const u8, // WEBP_RESTRICT
    b: *const u8, // WEBP_RESTRICT
) -> c_int {
    unsafe { get_sse(a, b, 8, 8) }
}
unsafe fn sse4x4_rust(
    a: *const u8, // WEBP_RESTRICT
    b: *const u8, // WEBP_RESTRICT
) -> c_int {
    unsafe { get_sse(a, b, 4, 4) }
}

unsafe fn mean16x4_rust(
    mut ref_: *const u8, // WEBP_RESTRICT
    dc: *mut u32,
) {
    unsafe {
        for k in 0..4 {
            let mut avg = 0u32;
            for y in 0..4 {
                for x in 0..4 {
                    avg += *ref_.add(x + y * BPS as usize) as u32;
                }
            }
            *dc.add(k) = avg;
            ref_ = ref_.add(4); // go to next 4x4 block
        }
    }
}

//------------------------------------------------------------------------------
// Texture distortion
//
// We try to match the spectral content (weighted) between source and
// reconstructed samples.

/// Hadamard transform.
/// Returns the weighted sum of the absolute value of transformed coefficients.
/// w[] contains a row-major 4 by 4 symmetric matrix.
unsafe fn t_transform(
    mut in_: *const u8, // WEBP_RESTRICT
    mut w: *const u16,  // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let mut sum = 0;
        let mut tmp = [0; 16];
        // horizontal pass
        for i in 0..4 {
            let a0 = *in_.add(0) as c_int + *in_.add(2) as c_int;
            let a1 = *in_.add(1) as c_int + *in_.add(3) as c_int;
            let a2 = *in_.add(1) as c_int - *in_.add(3) as c_int;
            let a3 = *in_.add(0) as c_int - *in_.add(2) as c_int;
            tmp[0 + i * 4] = a0 + a1;
            tmp[1 + i * 4] = a3 + a2;
            tmp[2 + i * 4] = a3 - a2;
            tmp[3 + i * 4] = a0 - a1;
            in_ = in_.add(BPS as usize);
        }
        // vertical pass
        for i in 0..4 {
            let a0 = tmp[0 + i] + tmp[8 + i];
            let a1 = tmp[4 + i] + tmp[12 + i];
            let a2 = tmp[4 + i] - tmp[12 + i];
            let a3 = tmp[0 + i] - tmp[8 + i];
            let b0 = a0 + a1;
            let b1 = a3 + a2;
            let b2 = a3 - a2;
            let b3 = a0 - a1;
            sum += *w.add(0) as c_int * b0.abs();
            sum += *w.add(4) as c_int * b1.abs();
            sum += *w.add(8) as c_int * b2.abs();
            sum += *w.add(12) as c_int * b3.abs();
            w = w.add(1);
        }
        sum
    }
}

unsafe fn disto4x4_rust(
    a: *const u8,  // WEBP_RESTRICT
    b: *const u8,  // WEBP_RESTRICT
    w: *const u16, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let sum1 = t_transform(a, w);
        let sum2 = t_transform(b, w);
        (sum2 - sum1).abs() >> 5
    }
}

unsafe fn disto16x16_rust(
    a: *const u8,  // WEBP_RESTRICT
    b: *const u8,  // WEBP_RESTRICT
    w: *const u16, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let mut d = 0;
        for y in (0..16 * BPS as usize).step_by(4 * BPS as usize) {
            for x in (0..16).step_by(4) {
                d += disto4x4_rust(a.add(x + y), b.add(x + y), w);
            }
        }
        d
    }
}

//------------------------------------------------------------------------------
// Quantization
//

static ZIGZAG: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Performs simple block quantization.
unsafe fn quantize_block_rust(
    in_: *mut i16,
    out: *mut i16,
    mtx: *const VP8Matrix, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let mut last = -1;
        for n in 0..16 {
            let j = ZIGZAG[n] as usize;
            let sign = *in_.add(j) < 0;
            let coeff = (if sign { -(*in_.add(j)) as i32 } else { *in_.add(j) as i32 }) as u32
                + (*mtx).sharpen[j] as u32;
            if coeff > (*mtx).zthresh[j] {
                let q = (*mtx).q[j] as u32;
                let iq = (*mtx).iq[j] as u32;
                let b = (*mtx).bias[j];
                let level = quantdiv(coeff, iq, b).min(MAX_LEVEL as c_int);
                let level = if sign { -level } else { level };
                *in_.add(j) = (level * q as c_int) as i16;
                *out.add(n) = level as i16;
                if level != 0 {
                    last = n as c_int;
                }
            } else {
                *out.add(n) = 0;
                *in_.add(j) = 0;
            }
        }
        if last >= 0 {
            1
        } else {
            0
        }
    }
}

unsafe fn quantize2_blocks_rust(
    in_: *mut i16,
    out: *mut i16,
    mtx: *const VP8Matrix, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let mut nz = 0;
        nz = VP8EncQuantizeBlock.expect("VP8EncQuantizeBlock must be set")(
            in_.add(0 * 16),
            out.add(0 * 16),
            mtx,
        ) << 0;
        nz |= VP8EncQuantizeBlock.expect("VP8EncQuantizeBlock must be set")(
            in_.add(1 * 16),
            out.add(1 * 16),
            mtx,
        ) << 1;
        nz
    }
}

//------------------------------------------------------------------------------
// Block copy

unsafe fn copy(
    mut src: *const u8, // WEBP_RESTRICT
    mut dst: *mut u8,   // WEBP_RESTRICT
    w: usize,
    h: usize,
) {
    unsafe {
        for _ in 0..h {
            memcpy(dst.cast(), src.cast(), w);
            src = src.add(BPS as usize);
            dst = dst.add(BPS as usize);
        }
    }
}

unsafe fn copy4x4_rust(
    src: *const u8, // WEBP_RESTRICT
    dst: *mut u8,   // WEBP_RESTRICT
) {
    unsafe { copy(src, dst, 4, 4) }
}
unsafe fn copy16x8_rust(
    src: *const u8, // WEBP_RESTRICT
    dst: *mut u8,   // WEBP_RESTRICT
) {
    unsafe { copy(src, dst, 16, 8) }
}

//------------------------------------------------------------------------------
// Initialization

// Speed-critical function pointers. We have to initialize them to the default
// implementations within VP8EncDspInit().
pub static mut VP8CollectHistogram: VP8CHisto = None;
pub static mut VP8ITransform: VP8Idct = None;
pub static mut VP8FTransform: VP8Fdct = None;
/// performs two transforms at a time
pub static mut VP8FTransform2: VP8Fdct = None;
pub static mut VP8FTransformWHT: VP8WHT = None;
pub static mut VP8EncPredLuma4: VP8Intra4Preds = None;
pub static mut VP8EncPredLuma16: VP8IntraPreds = None;
pub static mut VP8EncPredChroma8: VP8IntraPreds = None;
pub static mut VP8SSE16x16: VP8Metric = None;
pub static mut VP8SSE8x8: VP8Metric = None;
pub static mut VP8SSE16x8: VP8Metric = None;
pub static mut VP8SSE4x4: VP8Metric = None;
/// The weights for VP8TDisto4x4 and VP8TDisto16x16 contain a row-major
/// 4 by 4 symmetric matrix.
pub static mut VP8TDisto4x4: VP8WMetric = None;
pub static mut VP8TDisto16x16: VP8WMetric = None;
/// Compute the average (DC) of four 4x4 blocks.
/// Each sub-4x4 block #i sum is stored in dc[i].
pub static mut VP8Mean16x4: VP8MeanMetric = None;
pub static mut VP8EncQuantizeBlock: VP8QuantizeBlock = None;
pub static mut VP8EncQuantize2Blocks: VP8Quantize2Blocks = None;
pub static mut VP8EncQuantizeBlockWHT: VP8QuantizeBlockWHT = None;
pub static mut VP8Copy4x4: VP8BlockCopy = None;
pub static mut VP8Copy16x8: VP8BlockCopy = None;

/// must be called before using any of the above
pub unsafe fn VP8EncDspInit() {
    vp8_enc_dsp_init();
}

webp_dsp_init_func!(vp8_enc_dsp_init, {
    unsafe {
        VP8DspInit(); // common inverse transforms
        init_tables();

        // default Rust implementations
        if !WEBP_NEON_OMIT_C_CODE {
            VP8ITransform = Some(itransform_rust);
            VP8FTransform = Some(ftransform_rust);
            VP8FTransformWHT = Some(ftransform_wht_rust);
            VP8TDisto4x4 = Some(disto4x4_rust);
            VP8TDisto16x16 = Some(disto16x16_rust);
            VP8CollectHistogram = Some(collect_histogram_rust);
            VP8SSE16x16 = Some(sse16x16_rust);
            VP8SSE16x8 = Some(sse16x8_rust);
            VP8SSE8x8 = Some(sse8x8_rust);
            VP8SSE4x4 = Some(sse4x4_rust);
            VP8EncQuantizeBlock = Some(quantize_block_rust);
            VP8EncQuantize2Blocks = Some(quantize2_blocks_rust);
            VP8EncQuantizeBlockWHT = Some(quantize_block_rust);
        }

        /*
        #if !WEBP_NEON_OMIT_C_CODE || WEBP_NEON_WORK_AROUND_GCC
          VP8EncQuantizeBlock = QuantizeBlock_C;
          VP8EncQuantize2Blocks = Quantize2Blocks_C;
          VP8EncQuantizeBlockWHT = QuantizeBlock_C;
        #endif
        */

        if !WEBP_NEON_OMIT_C_CODE || !WEBP_AARCH64 || BPS != 32 {
            VP8EncPredLuma4 = Some(intra4_preds_rust);
        }
        if !WEBP_NEON_OMIT_C_CODE || !WEBP_AARCH64 {
            VP8EncPredLuma16 = Some(intra16_preds_rust);
        }

        VP8FTransform2 = Some(ftransform2_rust);
        VP8EncPredChroma8 = Some(intra_chroma_preds_rust);
        VP8Mean16x4 = Some(mean16x4_rust);
        VP8Copy4x4 = Some(copy4x4_rust);
        VP8Copy16x8 = Some(copy16x8_rust);

        // If defined, use CPUInfo() to overwrite some pointers with faster versions.
        let vp8_cpu_info = get_vp8_cpu_info();
        if let Some(get_cpu_info) = vp8_cpu_info {
            #[cfg(target_feature = "sse2")]
            if get_cpu_info(CPUFeature::Sse2) != 0 {
                VP8EncDspInitSSE2();
                if WEBP_USE_SSE41 && get_cpu_info(CPUFeature::Sse4_1) != 0 {
                    VP8EncDspInitSSE41();
                }
                if WEBP_USE_AVX2 && get_cpu_info(CPUFeature::Avx2) != 0 {
                    VP8EncDspInitAVX2();
                }
            }
        }

        if WEBP_USE_NEON {
            if WEBP_NEON_OMIT_C_CODE
                || vp8_cpu_info.map_or(false, |get_cpu_info| get_cpu_info(CPUFeature::Neon) != 0)
            {
                VP8EncDspInitNEON();
            }
        }

        debug_assert!(ptr::read(&raw const VP8ITransform).is_some());
        debug_assert!(ptr::read(&raw const VP8FTransform).is_some());
        debug_assert!(ptr::read(&raw const VP8FTransformWHT).is_some());
        debug_assert!(ptr::read(&raw const VP8TDisto4x4).is_some());
        debug_assert!(ptr::read(&raw const VP8TDisto16x16).is_some());
        debug_assert!(ptr::read(&raw const VP8CollectHistogram).is_some());
        debug_assert!(ptr::read(&raw const VP8SSE16x16).is_some());
        debug_assert!(ptr::read(&raw const VP8SSE16x8).is_some());
        debug_assert!(ptr::read(&raw const VP8SSE8x8).is_some());
        debug_assert!(ptr::read(&raw const VP8SSE4x4).is_some());
        debug_assert!(ptr::read(&raw const VP8EncQuantizeBlock).is_some());
        debug_assert!(ptr::read(&raw const VP8EncQuantize2Blocks).is_some());
        debug_assert!(ptr::read(&raw const VP8FTransform2).is_some());
        debug_assert!(ptr::read(&raw const VP8EncPredLuma4).is_some());
        debug_assert!(ptr::read(&raw const VP8EncPredLuma16).is_some());
        debug_assert!(ptr::read(&raw const VP8EncPredChroma8).is_some());
        debug_assert!(ptr::read(&raw const VP8Mean16x4).is_some());
        debug_assert!(ptr::read(&raw const VP8EncQuantizeBlockWHT).is_some());
        debug_assert!(ptr::read(&raw const VP8Copy4x4).is_some());
        debug_assert!(ptr::read(&raw const VP8Copy16x8).is_some());
    }
});
