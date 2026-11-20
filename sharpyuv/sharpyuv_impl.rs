// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Sharp RGB to YUV conversion.

use crate::{
    SharpYuvConversionMatrix, SharpYuvFilterRow, SharpYuvGammaToLinear, SharpYuvGetCPUInfo,
    SharpYuvInitDsp, SharpYuvInitGammaTables, SharpYuvLinearToGamma, SharpYuvOptions,
    SharpYuvTransferFunctionType, SharpYuvUpdateRGB, SharpYuvUpdateY, VP8CPUInfo, SHARPYUV_VERSION,
    SHARPYUV_VERSION_MAJOR, SHARPYUV_VERSION_MINOR,
};
use libc::{c_int, c_void, free, malloc, memcpy, size_t};
use std::sync::Mutex;
use std::{mem, ptr};

//------------------------------------------------------------------------------

/// Returns the library's version number, packed in hexadecimal. See
/// SHARPYUV_VERSION.
#[unsafe(export_name = prefix!(SharpYuvGetVersion))]
pub extern "C" fn SharpYuvGetVersion() -> c_int {
    SHARPYUV_VERSION
}

//------------------------------------------------------------------------------
// Sharp RGB->YUV conversion

const NUM_ITERATIONS: c_int = 4;

/// fixed-point precision for RGB->YUV
const YUV_FIX: c_int = 16;
const YUV_HALF: c_int = 1 << (YUV_FIX - 1);

/// Max bit depth so that intermediate calculations fit in 16 bits.
const MAX_BIT_DEPTH: c_int = 14;

/// Returns the precision shift to use based on the input rgb_bit_depth.
fn get_precision_shift(rgb_bit_depth: c_int) -> c_int {
    // Try to add 2 bits of precision if it fits in MAX_BIT_DEPTH. Otherwise remove
    // bits if needed.
    if (rgb_bit_depth + 2) <= MAX_BIT_DEPTH {
        2
    } else {
        MAX_BIT_DEPTH - rgb_bit_depth
    }
}

/// signed type with extra precision for UV
type FixedT = i16;
/// unsigned type with extra precision for W
type FixedYT = u16;

//------------------------------------------------------------------------------

fn clip_8b(v: FixedT) -> u8 {
    if (v & !0xff) == 0 {
        v as u8
    } else if v < 0 {
        0
    } else {
        255
    }
}

fn clip(v: FixedT, max: c_int) -> u16 {
    if v < 0 {
        0
    } else if v as c_int > max {
        max as u16
    } else {
        v as u16
    }
}

fn clip_bit_depth(y: c_int, bit_depth: c_int) -> FixedYT {
    let max = (1 << bit_depth) - 1;
    if (y & !max) == 0 {
        y as FixedYT
    } else if y < 0 {
        0
    } else {
        max as FixedYT
    }
}

//------------------------------------------------------------------------------

fn rgb_to_gray(r: i64, g: i64, b: i64) -> c_int {
    let luma = 13933 * r + 46871 * g + 4732 * b + YUV_HALF as i64;
    (luma >> YUV_FIX) as c_int
}

fn scale_down(
    a: u16,
    b: u16,
    c: u16,
    d: u16,
    bit_depth: c_int,
    transfer_type: SharpYuvTransferFunctionType,
) -> u32 {
    let a = SharpYuvGammaToLinear(a, bit_depth, transfer_type);
    let b = SharpYuvGammaToLinear(b, bit_depth, transfer_type);
    let c = SharpYuvGammaToLinear(c, bit_depth, transfer_type);
    let d = SharpYuvGammaToLinear(d, bit_depth, transfer_type);
    SharpYuvLinearToGamma((a + b + c + d + 2) >> 2, bit_depth, transfer_type) as u32
}

#[inline(always)]
fn update_w(
    src: *const FixedYT,
    dst: *mut FixedYT,
    w: c_int,
    bit_depth: c_int,
    transfer_type: SharpYuvTransferFunctionType,
) {
    for i in 0..w {
        let r = SharpYuvGammaToLinear(
            unsafe { *src.offset(0 * w as isize + i as isize) },
            bit_depth,
            transfer_type,
        );
        let g = SharpYuvGammaToLinear(
            unsafe { *src.offset(1 * w as isize + i as isize) },
            bit_depth,
            transfer_type,
        );
        let b = SharpYuvGammaToLinear(
            unsafe { *src.offset(2 * w as isize + i as isize) },
            bit_depth,
            transfer_type,
        );
        let y = rgb_to_gray(r as i64, g as i64, b as i64);
        unsafe {
            *dst.offset(i as isize) =
                SharpYuvLinearToGamma(y as u32, bit_depth, transfer_type) as FixedYT;
        }
    }
}

unsafe fn update_chroma(
    mut src1: *const FixedYT,
    mut src2: *const FixedYT,
    mut dst: *mut FixedT,
    uv_w: c_int,
    bit_depth: c_int,
    transfer_type: SharpYuvTransferFunctionType,
) {
    unsafe {
        for _ in 0..uv_w {
            let r = scale_down(
                *src1.offset(0 * uv_w as isize + 0),
                *src1.offset(0 * uv_w as isize + 1),
                *src2.offset(0 * uv_w as isize + 0),
                *src2.offset(0 * uv_w as isize + 1),
                bit_depth,
                transfer_type,
            );
            let g = scale_down(
                *src1.offset(2 * uv_w as isize + 0),
                *src1.offset(2 * uv_w as isize + 1),
                *src2.offset(2 * uv_w as isize + 0),
                *src2.offset(2 * uv_w as isize + 1),
                bit_depth,
                transfer_type,
            );
            let b = scale_down(
                *src1.offset(4 * uv_w as isize + 0),
                *src1.offset(4 * uv_w as isize + 1),
                *src2.offset(4 * uv_w as isize + 0),
                *src2.offset(4 * uv_w as isize + 1),
                bit_depth,
                transfer_type,
            );
            let w = rgb_to_gray(r as i64, g as i64, b as i64);
            *dst.offset(0 * uv_w as isize) = (r as c_int - w) as FixedT;
            *dst.offset(1 * uv_w as isize) = (g as c_int - w) as FixedT;
            *dst.offset(2 * uv_w as isize) = (b as c_int - w) as FixedT;
            dst = dst.add(1);
            src1 = src1.add(2);
            src2 = src2.add(2);
        }
    }
}

unsafe fn store_gray(rgb: *const FixedYT, y: *mut FixedYT, w: c_int) {
    debug_assert!(w > 0);
    unsafe {
        for i in 0..w {
            *y.offset(i as isize) = rgb_to_gray(
                *rgb.offset(0 * w as isize + i as isize) as i64,
                *rgb.offset(1 * w as isize + i as isize) as i64,
                *rgb.offset(2 * w as isize + i as isize) as i64,
            ) as FixedYT;
        }
    }
}

//------------------------------------------------------------------------------

#[inline(always)]
fn filter2(a: c_int, b: c_int, w0: c_int, bit_depth: c_int) -> FixedYT {
    let v0 = (a * 3 + b + 2) >> 2;
    clip_bit_depth(v0 + w0, bit_depth)
}

//------------------------------------------------------------------------------

#[inline(always)]
fn shift(v: c_int, shift: c_int) -> c_int {
    if shift >= 0 {
        v << shift
    } else {
        v >> -shift
    }
}

unsafe fn import_one_row(
    r_ptr: *const u8,
    g_ptr: *const u8,
    b_ptr: *const u8,
    rgb_step: c_int,
    rgb_bit_depth: c_int,
    pic_width: c_int,
    dst: *mut FixedYT,
) {
    unsafe {
        // Convert the rgb_step from a number of bytes to a number of uint8_t or
        // uint16_t values depending the bit depth.
        let step = if rgb_bit_depth > 8 { rgb_step / 2 } else { rgb_step };
        let w = (pic_width + 1) & !1;
        for i in 0..pic_width {
            let off = i * step;
            let _shift = get_precision_shift(rgb_bit_depth);
            if rgb_bit_depth == 8 {
                *dst.offset(i as isize + 0 * w as isize) =
                    shift(*r_ptr.offset(off as isize) as c_int, _shift) as FixedYT;
                *dst.offset(i as isize + 1 * w as isize) =
                    shift(*g_ptr.offset(off as isize) as c_int, _shift) as FixedYT;
                *dst.offset(i as isize + 2 * w as isize) =
                    shift(*b_ptr.offset(off as isize) as c_int, _shift) as FixedYT;
            } else {
                *dst.offset(i as isize + 0 * w as isize) =
                    shift(*(r_ptr as *const u16).offset(off as isize) as c_int, _shift) as FixedYT;
                *dst.offset(i as isize + 1 * w as isize) =
                    shift(*(g_ptr as *const u16).offset(off as isize) as c_int, _shift) as FixedYT;
                *dst.offset(i as isize + 2 * w as isize) =
                    shift(*(b_ptr as *const u16).offset(off as isize) as c_int, _shift) as FixedYT;
            }
        }
        if (pic_width & 1) != 0 {
            // replicate rightmost pixel
            *dst.offset(pic_width as isize + 0 * w as isize) =
                *dst.offset(pic_width as isize + 0 * w as isize - 1);
            *dst.offset(pic_width as isize + 1 * w as isize) =
                *dst.offset(pic_width as isize + 1 * w as isize - 1);
            *dst.offset(pic_width as isize + 2 * w as isize) =
                *dst.offset(pic_width as isize + 2 * w as isize - 1);
        }
    }
}

unsafe fn interpolate_two_rows(
    best_y: *const FixedYT,
    mut prev_uv: *const FixedT,
    mut cur_uv: *const FixedT,
    mut next_uv: *const FixedT,
    w: c_int,
    mut out1: *mut FixedYT,
    mut out2: *mut FixedYT,
    bit_depth: c_int,
) {
    unsafe {
        let uv_w = w >> 1;
        let len = (w - 1) >> 1; // length to filter
        for _ in 0..3 {
            // process each R/G/B segments in turn
            // special boundary case for i==0
            *out1.add(0) = filter2(
                *cur_uv.add(0) as c_int,
                *prev_uv.add(0) as c_int,
                *best_y.add(0) as c_int,
                bit_depth,
            );
            *out2.add(0) = filter2(
                *cur_uv.add(0) as c_int,
                *next_uv.add(0) as c_int,
                *best_y.offset(w as isize) as c_int,
                bit_depth,
            );

            (*&raw const SharpYuvFilterRow).expect("SharpYuvFilterRow must be set")(
                cur_uv,
                prev_uv,
                len,
                best_y.offset(0 + 1),
                out1.offset(1),
                bit_depth,
            );
            (*&raw const SharpYuvFilterRow).expect("SharpYuvFilterRow must be set")(
                cur_uv,
                next_uv,
                len,
                best_y.offset(w as isize + 1),
                out2.offset(1),
                bit_depth,
            );

            // special boundary case for i == w - 1 when w is even
            if (w & 1) == 0 {
                *out1.offset(w as isize - 1) = filter2(
                    *cur_uv.offset(uv_w as isize - 1) as c_int,
                    *prev_uv.offset(uv_w as isize - 1) as c_int,
                    *best_y.offset(w as isize - 1 + 0) as c_int,
                    bit_depth,
                );
                *out2.offset(w as isize - 1) = filter2(
                    *cur_uv.offset(uv_w as isize - 1) as c_int,
                    *next_uv.offset(uv_w as isize - 1) as c_int,
                    *best_y.offset(w as isize - 1 + w as isize) as c_int,
                    bit_depth,
                );
            }
            out1 = out1.offset(w as isize);
            out2 = out2.offset(w as isize);
            prev_uv = prev_uv.offset(uv_w as isize);
            cur_uv = cur_uv.offset(uv_w as isize);
            next_uv = next_uv.offset(uv_w as isize);
        }
    }
}

#[inline(always)]
fn rgb_to_yuv_component(r: c_int, g: c_int, b: c_int, coeffs: &[c_int; 4], sfix: c_int) -> c_int {
    let srounder = 1 << (YUV_FIX + sfix - 1);
    let luma = coeffs[0]
        .wrapping_mul(r)
        .wrapping_add(coeffs[1].wrapping_mul(g))
        .wrapping_add(coeffs[2].wrapping_mul(b))
        .wrapping_add(coeffs[3])
        .wrapping_add(srounder);
    luma >> (YUV_FIX + sfix)
}

unsafe fn convert_wrgb_to_yuv(
    mut best_y: *const FixedYT,
    mut best_uv: *const FixedT,
    mut y_ptr: *mut u8,
    y_stride: c_int,
    mut u_ptr: *mut u8,
    u_stride: c_int,
    mut v_ptr: *mut u8,
    v_stride: c_int,
    rgb_bit_depth: c_int,
    yuv_bit_depth: c_int,
    width: c_int,
    height: c_int,
    yuv_matrix: *const SharpYuvConversionMatrix,
) -> c_int {
    unsafe {
        let best_uv_base = best_uv;
        let w = (width + 1) & !1;
        let h = (height + 1) & !1;
        let uv_w = w >> 1;
        let uv_h = h >> 1;
        let sfix = get_precision_shift(rgb_bit_depth);
        let yuv_max = (1 << yuv_bit_depth) - 1;

        best_uv = best_uv_base;
        for j in 0..height {
            for i in 0..width {
                let off = i >> 1;
                let w = *best_y.add(i as usize) as c_int;
                let r = *best_uv.add(off as usize + 0 * uv_w as usize) as c_int + w;
                let g = *best_uv.add(off as usize + 1 * uv_w as usize) as c_int + w;
                let b = *best_uv.add(off as usize + 2 * uv_w as usize) as c_int + w;
                let y = rgb_to_yuv_component(
                    r as c_int,
                    g as c_int,
                    b as c_int,
                    &(*yuv_matrix).rgb_to_y,
                    sfix,
                );
                if yuv_bit_depth <= 8 {
                    *y_ptr.add(i as usize) = clip_8b(y as FixedT);
                } else {
                    *(y_ptr as *mut u16).add(i as usize) = clip(y as FixedT, yuv_max);
                }
            }
            best_y = best_y.offset(w as isize);
            best_uv = best_uv.offset((j & 1) as isize * 3 * uv_w as isize);
            y_ptr = y_ptr.offset(y_stride as isize);
        }

        best_uv = best_uv_base;
        for _ in 0..uv_h {
            for i in 0..uv_w {
                // Note r, g and b values here are off by W, but a constant offset on all
                // 3 components doesn't change the value of u and v with a YCbCr matrix.
                let r = *best_uv.add((i + 0 * uv_w) as usize);
                let g = *best_uv.add((i + 1 * uv_w) as usize);
                let b = *best_uv.add((i + 2 * uv_w) as usize);
                let u = rgb_to_yuv_component(
                    r as c_int,
                    g as c_int,
                    b as c_int,
                    &(*yuv_matrix).rgb_to_u,
                    sfix,
                );
                let v = rgb_to_yuv_component(
                    r as c_int,
                    g as c_int,
                    b as c_int,
                    &(*yuv_matrix).rgb_to_v,
                    sfix,
                );
                if yuv_bit_depth <= 8 {
                    *u_ptr.add(i as usize) = clip_8b(u as FixedT);
                    *v_ptr.add(i as usize) = clip_8b(v as FixedT);
                } else {
                    *(u_ptr as *mut u16).add(i as usize) = clip(u as FixedT, yuv_max);
                    *(v_ptr as *mut u16).add(i as usize) = clip(v as FixedT, yuv_max);
                }
            }
            best_uv = best_uv.offset(3 * uv_w as isize);
            u_ptr = u_ptr.offset(u_stride as isize);
            v_ptr = v_ptr.offset(v_stride as isize);
        }
        1
    }
}

//------------------------------------------------------------------------------
// Main function

fn safe_malloc(nmemb: u64, size: size_t) -> *mut c_void {
    let total_size = nmemb * size as u64;
    if total_size != total_size as size_t as u64 {
        return ptr::null_mut();
    }
    unsafe { malloc(total_size as size_t) }
}

unsafe fn do_sharp_argb_to_yuv(
    mut r_ptr: *const u8,
    mut g_ptr: *const u8,
    mut b_ptr: *const u8,
    rgb_step: c_int,
    rgb_stride: c_int,
    rgb_bit_depth: c_int,
    y_ptr: *mut u8,
    y_stride: c_int,
    u_ptr: *mut u8,
    u_stride: c_int,
    v_ptr: *mut u8,
    v_stride: c_int,
    yuv_bit_depth: c_int,
    width: c_int,
    height: c_int,
    yuv_matrix: *const SharpYuvConversionMatrix,
    transfer_type: SharpYuvTransferFunctionType,
) -> c_int {
    unsafe {
        // we expand the right/bottom border if needed
        let w = (width + 1) & !1;
        let h = (height + 1) & !1;
        let uv_w = w >> 1;
        let uv_h = h >> 1;
        let y_bit_depth = rgb_bit_depth + get_precision_shift(rgb_bit_depth);
        let mut prev_diff_y_sum: u64 = !0;

        let tmp_buffer_size = w as u64 * 3 * 2;
        let best_y_base_size = w as u64 * h as u64;
        let target_y_base_size = w as u64 * h as u64;
        let best_rgb_y_size = w as u64 * 2;
        let best_uv_base_size = uv_w as u64 * 3 * uv_h as u64;
        let target_uv_base_size = uv_w as u64 * 3 * uv_h as u64;
        let best_rgb_uv_size = uv_w as u64 * 3;
        let tmp_buffer = safe_malloc(
            (tmp_buffer_size + best_y_base_size + target_y_base_size + best_rgb_y_size)
                + (best_uv_base_size + target_uv_base_size + best_rgb_uv_size),
            size_of::<FixedYT>(),
        ) as *mut FixedYT;
        let diff_y_threshold = (3.0 * w as f64 * h as f64) as u64;
        let ok;
        debug_assert!(w > 0);
        debug_assert!(h > 0);
        debug_assert!(size_of::<FixedYT>() == size_of::<FixedT>());

        if tmp_buffer.is_null() {
            ok = 0;
            return goto_end(tmp_buffer, ok);
        }
        let best_y_base = tmp_buffer.add(tmp_buffer_size as usize) as *mut FixedYT;
        let target_y_base = best_y_base.add(best_y_base_size as usize) as *mut FixedYT;
        let best_rgb_y = target_y_base.add(target_y_base_size as usize) as *mut FixedYT;
        let best_uv_base = best_rgb_y.add(best_rgb_y_size as usize) as *mut FixedT;
        let target_uv_base = best_uv_base.add(best_uv_base_size as usize) as *mut FixedT;
        let best_rgb_uv = target_uv_base.add(target_uv_base_size as usize) as *mut FixedT;
        let mut best_y = best_y_base as *mut FixedYT;
        let mut target_y = target_y_base as *mut FixedYT;
        let mut best_uv = best_uv_base as *mut FixedT;
        let mut target_uv = target_uv_base as *mut FixedT;

        // Import RGB samples to W/RGB representation.
        for j in (0..height).step_by(2) {
            let is_last_row = j == height - 1;
            let src1 = tmp_buffer.offset(0 * w as isize);
            let src2 = tmp_buffer.offset(3 * w as isize);

            // prepare two rows of input
            import_one_row(r_ptr, g_ptr, b_ptr, rgb_step, rgb_bit_depth, width, src1);
            if !is_last_row {
                import_one_row(
                    r_ptr.offset(rgb_stride as isize),
                    g_ptr.offset(rgb_stride as isize),
                    b_ptr.offset(rgb_stride as isize),
                    rgb_step,
                    rgb_bit_depth,
                    width,
                    src2,
                );
            } else {
                memcpy(src2.cast(), src1.cast(), 3 * w as size_t * size_of::<FixedYT>());
            }
            store_gray(src1, best_y.offset(0), w);
            store_gray(src2, best_y.offset(w as isize), w);

            update_w(src1, target_y, w, y_bit_depth, transfer_type);
            update_w(src2, target_y.offset(w as isize), w, y_bit_depth, transfer_type);
            update_chroma(src1, src2, target_uv, uv_w, y_bit_depth, transfer_type);
            memcpy(best_uv.cast(), target_uv.cast(), 3 * uv_w as size_t * size_of::<FixedT>());
            best_y = best_y.offset(2 * w as isize);
            best_uv = best_uv.offset(3 * uv_w as isize);
            target_y = target_y.offset(2 * w as isize);
            target_uv = target_uv.offset(3 * uv_w as isize);
            r_ptr = r_ptr.offset(2 * rgb_stride as isize);
            g_ptr = g_ptr.offset(2 * rgb_stride as isize);
            b_ptr = b_ptr.offset(2 * rgb_stride as isize);
        }

        // Iterate and resolve clipping conflicts.
        for iter in 0..NUM_ITERATIONS {
            let mut cur_uv = best_uv_base;
            let mut prev_uv = best_uv_base;
            let mut diff_y_sum = 0u64;

            best_y = best_y_base;
            best_uv = best_uv_base;
            target_y = target_y_base;
            target_uv = target_uv_base;
            for j in (0..h).step_by(2) {
                let src1 = tmp_buffer.offset(0 * w as isize);
                let src2 = tmp_buffer.offset(3 * w as isize);
                {
                    let next_uv = cur_uv.offset(if j < h - 2 { 3 * uv_w as isize } else { 0 });
                    interpolate_two_rows(
                        best_y,
                        prev_uv,
                        cur_uv,
                        next_uv,
                        w,
                        src1,
                        src2,
                        y_bit_depth,
                    );
                    prev_uv = cur_uv;
                    cur_uv = next_uv;
                }

                update_w(src1, best_rgb_y.offset(0 * w as isize), w, y_bit_depth, transfer_type);
                update_w(src2, best_rgb_y.offset(1 * w as isize), w, y_bit_depth, transfer_type);
                update_chroma(src1, src2, best_rgb_uv, uv_w, y_bit_depth, transfer_type);

                // update two rows of Y and one row of RGB
                diff_y_sum += (*&raw const SharpYuvUpdateY).expect("SharpYuvUpdateY must be set")(
                    target_y,
                    best_rgb_y,
                    best_y,
                    2 * w,
                    y_bit_depth,
                );
                (*&raw const SharpYuvUpdateRGB).expect("SharpYuvUpdateRGB must be set")(
                    target_uv,
                    best_rgb_uv,
                    best_uv,
                    3 * uv_w,
                );

                best_y = best_y.offset(2 * w as isize);
                best_uv = best_uv.offset(3 * uv_w as isize);
                target_y = target_y.offset(2 * w as isize);
                target_uv = target_uv.offset(3 * uv_w as isize);
            }
            // test exit condition
            if iter > 0 {
                if diff_y_sum < diff_y_threshold {
                    break;
                }
                if diff_y_sum > prev_diff_y_sum {
                    break;
                }
            }
            prev_diff_y_sum = diff_y_sum;
        }

        // final reconstruction
        ok = convert_wrgb_to_yuv(
            best_y_base,
            best_uv_base,
            y_ptr,
            y_stride,
            u_ptr,
            u_stride,
            v_ptr,
            v_stride,
            rgb_bit_depth,
            yuv_bit_depth,
            width,
            height,
            yuv_matrix,
        );

        unsafe fn goto_end(tmp_buffer: *mut u16, ok: c_int) -> c_int {
            unsafe {
                free(tmp_buffer.cast());
                ok
            }
        }
        goto_end(tmp_buffer, ok)
    }
}

// Outer None: not yet initialized; Some(x): last CPU info used for init (x may
// itself be None).
static SHARPYUV_LAST_CPUINFO_USED: Mutex<Option<VP8CPUInfo>> = Mutex::new(None);

/// Initializes sharpyuv DSP and gamma tables under [`SHARPYUV_LAST_CPUINFO_USED`].
///
/// When `cpu_info_func` is `Some(func)`, updates [`SharpYuvGetCPUInfo`] to
/// `func` before checking whether re-initialization is needed (matching external
/// calls to [`SharpYuvInit`]). When `cpu_info_func` is `None`, reads
/// [`SharpYuvGetCPUInfo`] under the lock without writing it (matching internal
/// calls from [`SharpYuvConvertWithOptions`]).
///
/// # Safety
///
/// - Any non-`None` callback passed via `Some(Some(f))` (or already stored in
///   [`SharpYuvGetCPUInfo`] when `cpu_info_func` is `None`) must be a valid `extern "C"` function
///   pointer safe to call with any `CPUFeature` without modifying [`SharpYuvGetCPUInfo`] or
///   re-entering [`SharpYuvInit`].
/// - Callers must not directly read or modify [`SharpYuvGetCPUInfo`] concurrently with this call
///   (matching C).
/// - Callers must not change the active CPU-info callback via `cpu_info_func` while a conversion
///   (`SharpYuvConvert` / `SharpYuvConvertWithOptions`) is in progress.
unsafe fn sharp_yuv_init_internal(cpu_info_func: Option<VP8CPUInfo>) {
    let mut last_cpuinfo_used =
        SHARPYUV_LAST_CPUINFO_USED.lock().unwrap_or_else(|e| e.into_inner());

    let cur_cpu_info = match cpu_info_func {
        Some(new_cpu_info) => {
            // SAFETY: Calls to `sharp_yuv_init_internal` are serialized by
            // `SHARPYUV_LAST_CPUINFO_USED`, and the caller guarantees no concurrent
            // direct reads or writes to `SharpYuvGetCPUInfo`.
            unsafe {
                ptr::write(&raw mut SharpYuvGetCPUInfo, new_cpu_info);
            }
            new_cpu_info
        }
        None => {
            // SAFETY: `SHARPYUV_LAST_CPUINFO_USED` serializes against `SharpYuvInit`
            // writes, and the caller guarantees no concurrent direct writes to
            // `SharpYuvGetCPUInfo`.
            unsafe { ptr::read(&raw const SharpYuvGetCPUInfo) }
        }
    };

    #[allow(unpredictable_function_pointer_comparisons)]
    let same_cpu_info = *last_cpuinfo_used == Some(cur_cpu_info);
    if same_cpu_info {
        return;
    }

    *last_cpuinfo_used = None;
    // SAFETY: `SHARPYUV_LAST_CPUINFO_USED` serializes DSP hook writes across init
    // calls; the caller guarantees `cur_cpu_info` (stored in `SharpYuvGetCPUInfo`) is
    // valid to invoke and no in-progress conversion is concurrently reading DSP hooks
    // across a callback change.
    unsafe {
        SharpYuvInitDsp();
    }
    SharpYuvInitGammaTables();

    *last_cpuinfo_used = Some(cur_cpu_info);
}

/// Hidden exported init function.
/// By default SharpYuvConvert calls it with SharpYuvGetCPUInfo. If needed,
/// users can declare it as extern and call it with an alternate VP8CPUInfo
/// function.
///
/// # Safety
///
/// If `cpu_info_func` is `Some(f)`, `f` must be a valid `extern "C"` function
/// pointer safe to call with any `CPUFeature` without modifying
/// [`SharpYuvGetCPUInfo`] or re-entering `SharpYuvInit`. Callers must not
/// directly read or modify [`SharpYuvGetCPUInfo`] concurrently with this call,
/// and must not change the active CPU-info callback via `SharpYuvInit` while a
/// conversion is in progress.
#[unsafe(export_name = prefix!(SharpYuvInit))]
pub unsafe extern "C" fn SharpYuvInit(cpu_info_func: VP8CPUInfo) {
    // SAFETY: `SharpYuvInit` forwards `cpu_info_func` under the caller `# Safety` contract.
    unsafe {
        sharp_yuv_init_internal(Some(cpu_info_func));
    }
}

/// Converts RGB to YUV420 using a downsampling algorithm that minimizes
/// artefacts caused by chroma subsampling.
/// This is slower than standard downsampling (averaging of 4 UV values).
/// Assumes that the image will be upsampled using a bilinear filter. If nearest
/// neighbor is used instead, the upsampled image might look worse than with
/// standard downsampling.
/// r_ptr, g_ptr, b_ptr: pointers to the source r, g and b channels. Should point
///     to uint8_t buffers if rgb_bit_depth is 8, or uint16_t buffers otherwise.
/// rgb_step: distance in bytes between two horizontally adjacent pixels on the
///     r, g and b channels. If rgb_bit_depth is > 8, it should be a
///     multiple of 2.
/// rgb_stride: distance in bytes between two vertically adjacent pixels on the
///     r, g, and b channels. If rgb_bit_depth is > 8, it should be a
///     multiple of 2.
/// rgb_bit_depth: number of bits for each r/g/b value. One of: 8, 10, 12, 16.
///     Note: 16 bit input is truncated to 14 bits before conversion to yuv.
/// yuv_bit_depth: number of bits for each y/u/v value. One of: 8, 10, 12.
/// y_ptr, u_ptr, v_ptr: pointers to the destination y, u and v channels.  Should
///     point to uint8_t buffers if yuv_bit_depth is 8, or uint16_t buffers
///     otherwise.
/// y_stride, u_stride, v_stride: distance in bytes between two vertically
///     adjacent pixels on the y, u and v channels. If yuv_bit_depth > 8, they
///     should be multiples of 2.
/// width, height: width and height of the image in pixels
/// yuv_matrix: RGB to YUV conversion matrix. The matrix values typically
///     depend on the input's rgb_bit_depth.
/// This function calls SharpYuvConvertWithOptions with a default transfer
/// function of kSharpYuvTransferFunctionSrgb.
///
/// # Safety
///
/// Channel pointers and `yuv_matrix` must be valid for reads/writes of their
/// respective buffer sizes. Callers must ensure any callback stored in
/// [`SharpYuvGetCPUInfo`] is valid to invoke, and must not change the active
/// CPU-info callback via [`SharpYuvInit`] or directly modify
/// [`SharpYuvGetCPUInfo`] while a conversion is in progress.
#[unsafe(export_name = prefix!(SharpYuvConvert))]
pub unsafe extern "C" fn SharpYuvConvert(
    r_ptr: *const c_void,
    g_ptr: *const c_void,
    b_ptr: *const c_void,
    rgb_step: c_int,
    rgb_stride: c_int,
    rgb_bit_depth: c_int,
    y_ptr: *mut c_void,
    y_stride: c_int,
    u_ptr: *mut c_void,
    u_stride: c_int,
    v_ptr: *mut c_void,
    v_stride: c_int,
    yuv_bit_depth: c_int,
    width: c_int,
    height: c_int,
    yuv_matrix: *const SharpYuvConversionMatrix,
) -> c_int {
    let options = SharpYuvOptions {
        yuv_matrix: yuv_matrix,
        transfer_type: SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb,
    };
    // SAFETY: Caller upholds the pointer and concurrency preconditions forwarded
    // to `SharpYuvConvertWithOptions`, and `&options` points to a local struct.
    unsafe {
        SharpYuvConvertWithOptions(
            r_ptr,
            g_ptr,
            b_ptr,
            rgb_step,
            rgb_stride,
            rgb_bit_depth,
            y_ptr,
            y_stride,
            u_ptr,
            u_stride,
            v_ptr,
            v_stride,
            yuv_bit_depth,
            width,
            height,
            &options,
        )
    }
}

/// Internal, version-checked, entry point
///
/// # Safety
///
/// If non-null, `options` must be a valid pointer to a `SharpYuvOptions` struct.
#[unsafe(export_name = prefix!(SharpYuvOptionsInitInternal))]
pub unsafe extern "C" fn SharpYuvOptionsInitInternal(
    yuv_matrix: *const SharpYuvConversionMatrix,
    options: *mut SharpYuvOptions,
    version: c_int,
) -> c_int {
    let major = version >> 24;
    let minor = (version >> 16) & 0xff;
    if options.is_null()
        || yuv_matrix.is_null()
        || (major == SHARPYUV_VERSION_MAJOR && major == 0 && minor != SHARPYUV_VERSION_MINOR)
        || (major != SHARPYUV_VERSION_MAJOR)
    {
        return 0;
    }
    unsafe {
        (*options).yuv_matrix = yuv_matrix;
        (*options).transfer_type = SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb;
    }
    1
}

/// # Safety
///
/// Channel pointers, `options`, and `(*options).yuv_matrix` must be valid for
/// reads/writes of their respective buffer sizes. Callers must ensure any
/// callback stored in [`SharpYuvGetCPUInfo`] is valid to invoke, and must not
/// change the active CPU-info callback via [`SharpYuvInit`] or directly modify
/// [`SharpYuvGetCPUInfo`] while a conversion is in progress.
#[unsafe(export_name = prefix!(SharpYuvConvertWithOptions))]
pub unsafe extern "C" fn SharpYuvConvertWithOptions(
    r_ptr: *const c_void,
    g_ptr: *const c_void,
    b_ptr: *const c_void,
    rgb_step: c_int,
    rgb_stride: c_int,
    rgb_bit_depth: c_int,
    y_ptr: *mut c_void,
    y_stride: c_int,
    u_ptr: *mut c_void,
    u_stride: c_int,
    v_ptr: *mut c_void,
    v_stride: c_int,
    yuv_bit_depth: c_int,
    width: c_int,
    height: c_int,
    options: *const SharpYuvOptions,
) -> c_int {
    let yuv_matrix = unsafe { (*options).yuv_matrix };
    let transfer_type = unsafe { (*options).transfer_type };
    let mut scaled_matrix: SharpYuvConversionMatrix = unsafe { mem::zeroed() };
    let rgb_max = (1 << rgb_bit_depth) - 1;
    let rgb_round = 1 << (rgb_bit_depth - 1);
    let yuv_max = (1 << yuv_bit_depth) - 1;
    let sfix = get_precision_shift(rgb_bit_depth);

    if width < 1
        || height < 1
        || width == c_int::MAX
        || height == c_int::MAX
        || r_ptr.is_null()
        || g_ptr.is_null()
        || b_ptr.is_null()
        || y_ptr.is_null()
        || u_ptr.is_null()
        || v_ptr.is_null()
    {
        return 0;
    }
    if rgb_bit_depth != 8 && rgb_bit_depth != 10 && rgb_bit_depth != 12 && rgb_bit_depth != 16 {
        return 0;
    }
    if yuv_bit_depth != 8 && yuv_bit_depth != 10 && yuv_bit_depth != 12 {
        return 0;
    }
    if rgb_bit_depth > 8 && (rgb_step % 2 != 0 || rgb_stride % 2 != 0) {
        // Step/stride should be even for uint16_t buffers.
        return 0;
    }
    if yuv_bit_depth > 8 && (y_stride % 2 != 0 || u_stride % 2 != 0 || v_stride % 2 != 0) {
        // Stride should be even for uint16_t buffers.
        return 0;
    }
    // Pass `None` so `sharp_yuv_init_internal` reads `SharpYuvGetCPUInfo` under
    // the lock without overwriting it.
    // SAFETY: Initialization is serialized by `SHARPYUV_LAST_CPUINFO_USED`, and
    // the caller guarantees `SharpYuvGetCPUInfo` holds a valid callback and is
    // not concurrently modified directly or changed via `SharpYuvInit`.
    unsafe {
        sharp_yuv_init_internal(None);
    }

    // Add scaling factor to go from rgb_bit_depth to yuv_bit_depth, to the
    // rgb->yuv conversion matrix.
    if rgb_bit_depth == yuv_bit_depth {
        unsafe {
            memcpy(
                &scaled_matrix as *const _ as *mut _,
                yuv_matrix.cast(),
                size_of::<SharpYuvConversionMatrix>(),
            );
        }
    } else {
        for i in 0..3 {
            unsafe {
                scaled_matrix.rgb_to_y[i] =
                    ((*yuv_matrix).rgb_to_y[i] * yuv_max + rgb_round) / rgb_max;
                scaled_matrix.rgb_to_u[i] =
                    ((*yuv_matrix).rgb_to_u[i] * yuv_max + rgb_round) / rgb_max;
                scaled_matrix.rgb_to_v[i] =
                    ((*yuv_matrix).rgb_to_v[i] * yuv_max + rgb_round) / rgb_max;
            }
        }
    }
    // Also incorporate precision change scaling.
    unsafe {
        scaled_matrix.rgb_to_y[3] = shift((*yuv_matrix).rgb_to_y[3], sfix);
        scaled_matrix.rgb_to_u[3] = shift((*yuv_matrix).rgb_to_u[3], sfix);
        scaled_matrix.rgb_to_v[3] = shift((*yuv_matrix).rgb_to_v[3], sfix);
    }

    unsafe {
        do_sharp_argb_to_yuv(
            r_ptr.cast(),
            g_ptr.cast(),
            b_ptr.cast(),
            rgb_step,
            rgb_stride,
            rgb_bit_depth,
            y_ptr.cast(),
            y_stride,
            u_ptr.cast(),
            u_stride,
            v_ptr.cast(),
            v_stride,
            yuv_bit_depth,
            width,
            height,
            &scaled_matrix,
            transfer_type,
        )
    }
}

//------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use crate::sharpyuv_cpu::CPUFeature;

    static CPU_INFO_CALLS: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn counting_cpu_info(_feature: CPUFeature) -> c_int {
        CPU_INFO_CALLS.fetch_add(1, Ordering::SeqCst);
        0
    }

    struct RestoreCpuInfo;

    impl Drop for RestoreCpuInfo {
        fn drop(&mut self) {
            // SAFETY: Restores the default CPU info callback at the end of a test.
            unsafe {
                SharpYuvInit(crate::sharpyuv_cpu::default_cpu_info());
            }
        }
    }

    #[gtest]
    fn test_sharp_yuv_init_caching_and_convert_override_preserved() -> Result<()> {
        let _lock = crate::SHARPYUV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = RestoreCpuInfo;

        unsafe {
            SharpYuvInit(None);
            verify_true!(ptr::read(&raw const SharpYuvGetCPUInfo).is_none())?;
            verify_eq!(
                *SHARPYUV_LAST_CPUINFO_USED.lock().unwrap_or_else(|e| e.into_inner()),
                Some(None)
            )?;

            // Calling `SharpYuvInit(None)` again hits the cached initialized state.
            SharpYuvInit(None);
            verify_true!(ptr::read(&raw const SharpYuvGetCPUInfo).is_none())?;

            CPU_INFO_CALLS.store(0, Ordering::SeqCst);
            SharpYuvInit(Some(counting_cpu_info));
            verify_true!(ptr::read(&raw const SharpYuvGetCPUInfo).is_some())?;
            let counting_fn: VP8CPUInfo = Some(counting_cpu_info);
            #[allow(unpredictable_function_pointer_comparisons)]
            verify_eq!(
                *SHARPYUV_LAST_CPUINFO_USED.lock().unwrap_or_else(|e| e.into_inner()),
                Some(counting_fn)
            )?;

            // On x86 targets with SSE2, verify callback execution and caching via call counts.
            if cfg!(target_feature = "sse2") {
                let calls_after_first = CPU_INFO_CALLS.load(Ordering::SeqCst);
                verify_gt!(calls_after_first, 0)?;

                // Repeated `SharpYuvInit` with the same callback returns early from cache.
                SharpYuvInit(Some(counting_cpu_info));
                verify_eq!(CPU_INFO_CALLS.load(Ordering::SeqCst), calls_after_first)?;
            }

            // Running `SharpYuvConvert` neither clobbers `SharpYuvGetCPUInfo` nor re-inits DSP.
            let rgb = [128u8; 4];
            let mut y = [0u8; 4];
            let mut u = [0u8; 1];
            let mut v = [0u8; 1];
            let matrix =
                crate::SharpYuvGetConversionMatrix(crate::SharpYuvMatrixType::SharpYuvMatrixWebp);
            let ok = SharpYuvConvert(
                rgb.as_ptr().cast(),
                rgb.as_ptr().cast(),
                rgb.as_ptr().cast(),
                1,
                2,
                8,
                y.as_mut_ptr().cast(),
                2,
                u.as_mut_ptr().cast(),
                1,
                v.as_mut_ptr().cast(),
                1,
                8,
                2,
                2,
                matrix,
            );
            verify_eq!(ok, 1)?;
            verify_true!(ptr::read(&raw const SharpYuvGetCPUInfo).is_some())?;
        }

        Ok(())
    }

    #[cfg(feature = "webp_use_thread")]
    #[gtest]
    fn test_sharp_yuv_init_concurrent_with_convert() -> Result<()> {
        let _lock = crate::SHARPYUV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = RestoreCpuInfo;

        unsafe {
            SharpYuvInit(None);
        }

        let failures = AtomicUsize::new(0);

        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let rgb = [64u8; 4];
                    let mut y = [0u8; 4];
                    let mut u = [0u8; 1];
                    let mut v = [0u8; 1];
                    let matrix = crate::SharpYuvGetConversionMatrix(
                        crate::SharpYuvMatrixType::SharpYuvMatrixWebp,
                    );
                    for _ in 0..50 {
                        let ok = unsafe {
                            SharpYuvConvert(
                                rgb.as_ptr().cast(),
                                rgb.as_ptr().cast(),
                                rgb.as_ptr().cast(),
                                1,
                                2,
                                8,
                                y.as_mut_ptr().cast(),
                                2,
                                u.as_mut_ptr().cast(),
                                1,
                                v.as_mut_ptr().cast(),
                                1,
                                8,
                                2,
                                2,
                                matrix,
                            )
                        };
                        if ok != 1 {
                            failures.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                });
            }
            for _ in 0..50 {
                unsafe {
                    SharpYuvInit(None);
                }
            }
        });

        verify_eq!(failures.load(Ordering::SeqCst), 0)?;
        verify_true!(unsafe { ptr::read(&raw const SharpYuvGetCPUInfo) }.is_none())?;
        Ok(())
    }
}
