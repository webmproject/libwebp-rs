// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Sharp RGB to YUV conversion.

use crate::{
    set_sharp_yuv_cpu_info, sharp_yuv_cpu_info, sharp_yuv_dsp, sharp_yuv_options_init,
    sharp_yuv_rgb_to_gray, SharpYuvConversionMatrix, SharpYuvDsp, SharpYuvGammaToLinear,
    SharpYuvInitDsp, SharpYuvInitGammaTables, SharpYuvLinearToGamma, SharpYuvOptions,
    SharpYuvTransferFunctionType, VP8CPUInfo, SHARPYUV_VERSION, SHARPYUV_VERSION_MAJOR,
    SHARPYUV_VERSION_MINOR,
};
use libc::{c_int, c_void, free, malloc, memcpy, ptrdiff_t, size_t};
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

/// # Safety
///
/// When `w > 0`:
/// - `src` must be 2-byte aligned and valid for reads of `3 * w` initialized `FixedYT` (`u16`)
///   elements within a single live allocation for the duration of the call, with no concurrent
///   writes.
/// - `dst` must be 2-byte aligned, disjoint from `src`, and valid for writes of `w` `FixedYT`
///   (`u16`) elements within a single live allocation for the duration of the call, with no
///   concurrent reads or writes.
/// - `dsp` must contain valid `update_w_709` and `update_w_srgb` kernels for the host CPU, and
///   gamma tables must be initialized via [`SharpYuvInitGammaTables`].
#[inline(always)]
unsafe fn update_w(
    src: *const FixedYT,
    dst: *mut FixedYT,
    w: c_int,
    bit_depth: c_int,
    transfer_type: SharpYuvTransferFunctionType,
    dsp: &SharpYuvDsp,
) {
    if transfer_type == SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt709
        || transfer_type == SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt601
        || transfer_type == SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt2020_10Bit
        || transfer_type == SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt2020_12Bit
    {
        // SAFETY: Caller upholds `src`/`dst` bounds, disjointness, and host-CPU validity of `dsp`.
        unsafe {
            dsp.update_w_709.expect("SharpYuvUpdateW709 must be set")(src, dst, w, bit_depth);
        }
        return;
    }
    if transfer_type == SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb {
        // SAFETY: Caller upholds `src`/`dst` bounds, disjointness, and host-CPU validity of `dsp`.
        unsafe {
            dsp.update_w_srgb.expect("SharpYuvUpdateWSrgb must be set")(src, dst, w, bit_depth);
        }
        return;
    }
    for i in 0..w {
        // SAFETY: Caller guarantees `src` is valid for reads of `3 * w` `FixedYT` elements.
        let r = SharpYuvGammaToLinear(
            unsafe { *src.offset(0 * w as isize + i as isize) },
            bit_depth,
            transfer_type,
        );
        // SAFETY: Caller guarantees `src` is valid for reads of `3 * w` `FixedYT` elements.
        let g = SharpYuvGammaToLinear(
            unsafe { *src.offset(1 * w as isize + i as isize) },
            bit_depth,
            transfer_type,
        );
        // SAFETY: Caller guarantees `src` is valid for reads of `3 * w` `FixedYT` elements.
        let b = SharpYuvGammaToLinear(
            unsafe { *src.offset(2 * w as isize + i as isize) },
            bit_depth,
            transfer_type,
        );
        let y = sharp_yuv_rgb_to_gray(r as i64, g as i64, b as i64);
        // SAFETY: Caller guarantees `dst` is valid for writes of `w` `FixedYT` elements.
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
    dsp: &SharpYuvDsp,
) {
    unsafe {
        if transfer_type == SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt709
            || transfer_type == SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt601
            || transfer_type == SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt2020_10Bit
            || transfer_type == SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt2020_12Bit
        {
            dsp.update_chroma_709.expect("SharpYuvUpdateChroma709 must be set")(
                src1, src2, dst, uv_w, bit_depth,
            );
            return;
        }
        if transfer_type == SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb {
            dsp.update_chroma_srgb.expect("SharpYuvUpdateChromaSrgb must be set")(
                src1, src2, dst, uv_w, bit_depth,
            );
            return;
        }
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
            let w = sharp_yuv_rgb_to_gray(r as i64, g as i64, b as i64);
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
            *y.offset(i as isize) = sharp_yuv_rgb_to_gray(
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
        let shift_val = get_precision_shift(rgb_bit_depth);
        let max_val = (1 << rgb_bit_depth) - 1;
        if rgb_bit_depth == 8 {
            for i in 0..pic_width {
                let off = i as ptrdiff_t * step as ptrdiff_t;
                *dst.offset(i as isize + 0 * w as isize) =
                    shift(*r_ptr.offset(off as isize) as c_int, shift_val) as FixedYT;
                *dst.offset(i as isize + 1 * w as isize) =
                    shift(*g_ptr.offset(off as isize) as c_int, shift_val) as FixedYT;
                *dst.offset(i as isize + 2 * w as isize) =
                    shift(*b_ptr.offset(off as isize) as c_int, shift_val) as FixedYT;
            }
        } else if rgb_bit_depth < 16 {
            for i in 0..pic_width {
                let off = i as ptrdiff_t * step as ptrdiff_t;
                let r = *(r_ptr as *const u16).offset(off as isize) as c_int;
                let g = *(g_ptr as *const u16).offset(off as isize) as c_int;
                let b = *(b_ptr as *const u16).offset(off as isize) as c_int;
                *dst.offset(i as isize + 0 * w as isize) =
                    shift(if r > max_val { max_val } else { r }, shift_val) as FixedYT;
                *dst.offset(i as isize + 1 * w as isize) =
                    shift(if g > max_val { max_val } else { g }, shift_val) as FixedYT;
                *dst.offset(i as isize + 2 * w as isize) =
                    shift(if b > max_val { max_val } else { b }, shift_val) as FixedYT;
            }
        } else {
            // rgb_bit_depth == 16
            for i in 0..pic_width {
                let off = i as ptrdiff_t * step as ptrdiff_t;
                let r = *(r_ptr as *const u16).offset(off as isize) as c_int;
                let g = *(g_ptr as *const u16).offset(off as isize) as c_int;
                let b = *(b_ptr as *const u16).offset(off as isize) as c_int;
                *dst.offset(i as isize + 0 * w as isize) = shift(r, shift_val) as FixedYT;
                *dst.offset(i as isize + 1 * w as isize) = shift(g, shift_val) as FixedYT;
                *dst.offset(i as isize + 2 * w as isize) = shift(b, shift_val) as FixedYT;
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
    dsp: &SharpYuvDsp,
) {
    unsafe {
        let uv_w = w >> 1;
        let len = (w - 1) >> 1; // length to filter
        let filter_row = dsp.filter_row.expect("SharpYuvFilterRow must be set");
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

            filter_row(cur_uv, prev_uv, len, best_y.offset(0 + 1), out1.offset(1), bit_depth);
            filter_row(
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
    dsp: &SharpYuvDsp,
) -> c_int {
    unsafe {
        let best_uv_base = best_uv;
        let w = (width + 1) & !1;
        let h = (height + 1) & !1;
        let uv_w = w >> 1;
        let uv_h = h >> 1;
        let sfix = get_precision_shift(rgb_bit_depth);
        let convert_row_y = dsp.convert_row_y.expect("SharpYuvConvertRowY must be set");
        let convert_row_uv = dsp.convert_row_uv.expect("SharpYuvConvertRowUV must be set");

        best_uv = best_uv_base;
        for j in 0..height {
            convert_row_y(
                best_y,
                best_uv,
                width,
                uv_w,
                (*yuv_matrix).rgb_to_y.as_ptr(),
                sfix,
                yuv_bit_depth,
                y_ptr.cast(),
            );
            best_y = best_y.offset(w as isize);
            best_uv = best_uv.offset((j & 1) as isize * 3 * uv_w as isize);
            y_ptr = y_ptr.offset(y_stride as isize);
        }

        best_uv = best_uv_base;
        for _ in 0..uv_h {
            // Note r, g and b values here are off by W, but a constant offset on all
            // 3 components doesn't change the value of u and v with a YCbCr matrix.
            convert_row_uv(
                best_uv,
                uv_w,
                (*yuv_matrix).rgb_to_u.as_ptr(),
                (*yuv_matrix).rgb_to_v.as_ptr(),
                sfix,
                yuv_bit_depth,
                u_ptr.cast(),
                v_ptr.cast(),
            );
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
        let dsp = sharp_yuv_dsp();
        let update_y_fn = dsp.update_y.expect("SharpYuvUpdateY must be set");
        let update_rgb_fn = dsp.update_rgb.expect("SharpYuvUpdateRGB must be set");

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

            update_w(src1, target_y, w, y_bit_depth, transfer_type, &dsp);
            update_w(src2, target_y.offset(w as isize), w, y_bit_depth, transfer_type, &dsp);
            update_chroma(src1, src2, target_uv, uv_w, y_bit_depth, transfer_type, &dsp);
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
                        &dsp,
                    );
                    prev_uv = cur_uv;
                    cur_uv = next_uv;
                }

                update_w(
                    src1,
                    best_rgb_y.offset(0 * w as isize),
                    w,
                    y_bit_depth,
                    transfer_type,
                    &dsp,
                );
                update_w(
                    src2,
                    best_rgb_y.offset(1 * w as isize),
                    w,
                    y_bit_depth,
                    transfer_type,
                    &dsp,
                );
                update_chroma(src1, src2, best_rgb_uv, uv_w, y_bit_depth, transfer_type, &dsp);

                // update two rows of Y and one row of RGB
                diff_y_sum += update_y_fn(target_y, best_rgb_y, best_y, 2 * w, y_bit_depth);
                update_rgb_fn(target_uv, best_rgb_uv, best_uv, 3 * uv_w);

                best_y = best_y.offset(2 * w as isize);
                best_uv = best_uv.offset(3 * uv_w as isize);
                target_y = target_y.offset(2 * w as isize);
                target_uv = target_uv.offset(3 * uv_w as isize);
            }
            // test exit condition
            if diff_y_sum < diff_y_threshold {
                break;
            }
            if iter > 0 && diff_y_sum > prev_diff_y_sum {
                break;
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
            &dsp,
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
/// When `cpu_info_func` is `Some(func)`, updates the active CPU-info callback
/// via [`set_sharp_yuv_cpu_info`] before checking whether re-initialization is
/// needed (matching external calls to [`SharpYuvInit`]). When `cpu_info_func` is
/// `None`, reads [`sharp_yuv_cpu_info`] under the lock without writing it
/// (matching internal calls from [`SharpYuvConvertWithOptions`]).
///
/// # Safety
///
/// - Any non-`None` callback passed via `Some(Some(f))` (or already stored via
///   [`SharpYuvInit`] when `cpu_info_func` is `None`) must be a valid `extern "C"` function
///   pointer safe to call with any `CPUFeature` without re-entering [`SharpYuvInit`], and must
///   only report CPU features supported by the host CPU.
unsafe fn sharp_yuv_init_internal(cpu_info_func: Option<VP8CPUInfo>) {
    let mut last_cpuinfo_used =
        SHARPYUV_LAST_CPUINFO_USED.lock().unwrap_or_else(|e| e.into_inner());

    let cur_cpu_info = match cpu_info_func {
        Some(new_cpu_info) => {
            set_sharp_yuv_cpu_info(new_cpu_info);
            new_cpu_info
        }
        None => sharp_yuv_cpu_info(),
    };

    #[allow(unpredictable_function_pointer_comparisons)]
    let same_cpu_info = *last_cpuinfo_used == Some(cur_cpu_info);
    if same_cpu_info {
        return;
    }

    *last_cpuinfo_used = None;
    // SAFETY: `SHARPYUV_LAST_CPUINFO_USED` serializes init calls and `SHARP_YUV_DSP` (`RwLock`)
    // synchronizes table publication against concurrent `SharpYuvConvert` readers; the caller
    // guarantees `cur_cpu_info` (returned by `sharp_yuv_cpu_info()`) is valid to invoke without
    // re-entering `SharpYuvInit` and only reports CPU features supported by the host CPU.
    unsafe {
        SharpYuvInitDsp();
    }
    SharpYuvInitGammaTables();

    *last_cpuinfo_used = Some(cur_cpu_info);
}

/// Hidden exported init function.
/// By default SharpYuvConvert initializes with the active CPU-info callback
/// (the default unless replaced via SharpYuvInit). If needed, users can
/// declare it as extern and call it with an alternate VP8CPUInfo function.
///
/// # Safety
///
/// If `cpu_info_func` is `Some(f)`, `f` must be a valid `extern "C"` function
/// pointer safe to call with any `CPUFeature` without re-entering
/// `SharpYuvInit`, and must only report CPU features supported by the host CPU.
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
/// r_ptr, g_ptr, b_ptr: pointers to the source r, g and b channels. Must point
///     to uint8_t buffers if rgb_bit_depth is 8, or uint16_t buffers otherwise.
/// rgb_step: distance in bytes between two horizontally adjacent pixels on the
///     r, g and b channels. If rgb_bit_depth is > 8, it must be a
///     multiple of 2. Must not be zero.
/// rgb_stride: distance in bytes between two vertically adjacent pixels on the
///     r, g, and b channels. If rgb_bit_depth is > 8, it must be a
///     multiple of 2. abs(rgb_stride) must be at least width * abs(rgb_step).
/// rgb_bit_depth: number of bits for each r/g/b value. One of: 8, 10, 12, 16.
///     The input rgb buffer values should be in the range
///     [0, (1 << rgb_bit_depth) - 1] and will be clamped to this range if not.
///     Note: 16 bit input is truncated to 14 bits before conversion to yuv.
/// yuv_bit_depth: number of bits for each y/u/v value. One of: 8, 10, 12.
/// y_ptr, u_ptr, v_ptr: pointers to the destination y, u and v channels.  Must
///     point to uint8_t buffers if yuv_bit_depth is 8, or uint16_t buffers
///     otherwise.
/// y_stride, u_stride, v_stride: distance in bytes between two vertically
///     adjacent pixels on the y, u and v channels. Must be at least large enough
///     to hold one row of pixels. If yuv_bit_depth is > 8, they must be
///     multiples of 2.
/// width, height: width and height of the image in pixels
/// yuv_matrix: RGB to YUV conversion matrix. The matrix values typically
///     depend on the input's rgb_bit_depth.
/// This function calls SharpYuvConvertWithOptions with a default transfer
/// function of kSharpYuvTransferFunctionBt709.
///
/// # Safety
///
/// Channel pointers and `yuv_matrix` must be valid for reads/writes of their
/// respective buffer sizes. Callers must ensure any callback stored via
/// [`SharpYuvInit`] is valid to invoke without re-entering [`SharpYuvInit`] and
/// only reports CPU features supported by the host CPU.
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
    let mut options = mem::MaybeUninit::<SharpYuvOptions>::uninit();
    if unsafe { sharp_yuv_options_init(yuv_matrix, options.as_mut_ptr()) } == 0 {
        return 0;
    }
    // SAFETY: Caller upholds the pointer and concurrency preconditions forwarded
    // to `SharpYuvConvertWithOptions`, and `options` was initialized by `sharp_yuv_options_init`.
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
            options.as_ptr(),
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
        (*options).transfer_type = SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt709;
    }
    1
}

/// # Safety
///
/// Channel pointers, `options`, and `(*options).yuv_matrix` must be valid for
/// reads/writes of their respective buffer sizes. Callers must ensure any
/// callback stored via [`SharpYuvInit`] is valid to invoke without re-entering
/// [`SharpYuvInit`] and only reports CPU features supported by the host CPU.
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
    let yuv_matrix: *const SharpYuvConversionMatrix;
    let transfer_type: SharpYuvTransferFunctionType;
    let mut scaled_matrix: SharpYuvConversionMatrix = unsafe { mem::zeroed() };
    let rgb_max: c_int;
    let rgb_round: c_int;
    let yuv_max: c_int;
    let sfix: c_int;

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
        || options.is_null()
        || unsafe { (*options).yuv_matrix }.is_null()
    {
        return 0;
    }
    let transfer_type_raw =
        unsafe { ptr::addr_of!((*options).transfer_type).cast::<c_int>().read() };
    if transfer_type_raw <= 0
        || transfer_type_raw == 2
        || transfer_type_raw == 3
        || transfer_type_raw >= SharpYuvTransferFunctionType::SharpYuvTransferFunctionNum as c_int
    {
        return 0;
    }
    if rgb_bit_depth != 8 && rgb_bit_depth != 10 && rgb_bit_depth != 12 && rgb_bit_depth != 16 {
        return 0;
    }
    if yuv_bit_depth != 8 && yuv_bit_depth != 10 && yuv_bit_depth != 12 {
        return 0;
    }
    yuv_matrix = unsafe { (*options).yuv_matrix };
    transfer_type =
        unsafe { mem::transmute::<c_int, SharpYuvTransferFunctionType>(transfer_type_raw) };
    rgb_max = (1 << rgb_bit_depth) - 1;
    rgb_round = 1 << (rgb_bit_depth - 1);
    yuv_max = (1 << yuv_bit_depth) - 1;
    sfix = get_precision_shift(rgb_bit_depth);
    if rgb_bit_depth > 8 && (rgb_step % 2 != 0 || rgb_stride % 2 != 0) {
        // Step/stride should be even for uint16_t buffers.
        return 0;
    }
    {
        let yuv_bytes: u64 = if yuv_bit_depth > 8 { 2 } else { 1 };
        let uv_width: u64 = ((width + 1) / 2) as u64;
        let abs_step = if rgb_step < 0 { -(rgb_step as i64) as u64 } else { rgb_step as u64 };
        let abs_stride =
            if rgb_stride < 0 { -(rgb_stride as i64) as u64 } else { rgb_stride as u64 };
        let total_rgb_size = height as u64 * abs_stride;
        let uv_height = ((height + 1) / 2) as u64;
        let total_y_size = (height as u64).wrapping_mul(y_stride as u64);
        let total_u_size = uv_height.wrapping_mul(u_stride as u64);
        let total_v_size = uv_height.wrapping_mul(v_stride as u64);

        if y_stride < 0
            || (y_stride as u64) < (width as u64) * yuv_bytes
            || u_stride < 0
            || (u_stride as u64) < uv_width * yuv_bytes
            || v_stride < 0
            || (v_stride as u64) < uv_width * yuv_bytes
        {
            return 0;
        }
        if abs_step == 0 || abs_stride < width as u64 * abs_step {
            return 0;
        }
        if total_rgb_size != total_rgb_size as size_t as u64
            || total_y_size != total_y_size as size_t as u64
            || total_u_size != total_u_size as size_t as u64
            || total_v_size != total_v_size as size_t as u64
        {
            return 0;
        }
    }
    if yuv_bit_depth > 8 && (y_stride % 2 != 0 || u_stride % 2 != 0 || v_stride % 2 != 0) {
        // Stride should be even for uint16_t buffers.
        return 0;
    }
    // Pass `None` so `sharp_yuv_init_internal` reads the active CPU-info callback
    // under the lock without overwriting it.
    // SAFETY: Initialization is serialized by `SHARPYUV_LAST_CPUINFO_USED`, and
    // the caller guarantees any active CPU-info callback is valid to invoke
    // without re-entering `SharpYuvInit` and only reports CPU features
    // supported by the host CPU.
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
            verify_true!(sharp_yuv_cpu_info().is_none())?;
            verify_eq!(
                *SHARPYUV_LAST_CPUINFO_USED.lock().unwrap_or_else(|e| e.into_inner()),
                Some(None)
            )?;

            // Calling `SharpYuvInit(None)` again hits the cached initialized state.
            SharpYuvInit(None);
            verify_true!(sharp_yuv_cpu_info().is_none())?;

            CPU_INFO_CALLS.store(0, Ordering::SeqCst);
            SharpYuvInit(Some(counting_cpu_info));
            verify_true!(sharp_yuv_cpu_info().is_some())?;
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

            // Running `SharpYuvConvert` neither clobbers the active callback nor re-inits DSP.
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
            verify_true!(sharp_yuv_cpu_info().is_some())?;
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
            extern "C" fn no_features_cpu_info(_feature: CPUFeature) -> c_int {
                0
            }
            for i in 0..50 {
                let cpu_info: VP8CPUInfo =
                    if i % 2 == 0 { Some(no_features_cpu_info) } else { None };
                unsafe {
                    SharpYuvInit(cpu_info);
                }
            }
        });

        verify_eq!(failures.load(Ordering::SeqCst), 0)?;
        verify_true!(sharp_yuv_cpu_info().is_none())?;
        Ok(())
    }
}
