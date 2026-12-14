// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! functions for sample output.

use crate::dec::vp8_dec::VP8Io;
use crate::dec::webp_dec::webp_io_init_from_options;
use crate::dec::webpi_dec::WebPDecParams;
#[cfg(feature = "fancy_upsampling")]
use crate::dsp::WebPUpsamplers;
use crate::dsp::{
    WebPApplyAlphaMultiply, WebPApplyAlphaMultiply4444, WebPDispatchAlpha, WebPInitAlphaProcessing,
    WebPInitSamplers, WebPInitUpsamplers, WebPInitYUV444Converters, WebPMultRows,
    WebPRescalerExportRow, WebPSamplerProcessPlane, WebPSamplers, WebPUpsampleLinePairFunc,
    WebPYUV444Converters,
};
use crate::utils::{
    check_size_overflow, webp_align, webp_rescale_needed_lines, webp_rescaler_export,
    webp_rescaler_has_pending_output, webp_rescaler_init, RescalerT, WebPCopyPlane, WebPRescaler,
    WebPRescalerImport, WebPRescalerWorkSize, WebPSafeFree, WebPSafeMalloc, WEBP_ALIGN_CST,
};
use crate::webp::decode::{
    webp_is_alpha_mode, webp_is_premultiplied_mode, webp_is_rgb_mode, VP8StatusCode, WebPDecBuffer,
    WebPRGBABuffer, WebPYUVABuffer, WebpCspMode,
};
use libc::{c_int, c_void, memcpy, memset, ptrdiff_t, size_t};
use std::{mem, ptr};

//------------------------------------------------------------------------------
// Main YUV<->RGB conversion functions

/// Copies unscaled Y, U, and V macroblock band planes into `p.output`.
///
/// # Safety
///
/// `io.y`, `io.u`, and `io.v` must be valid for reads of `io.mb_w` x `io.mb_h`
/// (and chroma `(io.mb_w + 1) / 2` x `(io.mb_h + 1) / 2`) using `io.y_stride`
/// and `io.uv_stride`. `p.output` must point to an initialized, aligned
/// `WebPDecBuffer` with the `yuva` union variant active whose `y`, `u`, and `v`
/// buffers are writable for the destination rows at `io.mb_y` and disjoint from
/// the input planes, with no concurrent aliasing accesses.
unsafe fn emit_yuv(io: &VP8Io, p: &mut WebPDecParams) -> c_int {
    let output: &mut WebPDecBuffer = unsafe { &mut *p.output };
    let buf: &WebPYUVABuffer = unsafe { &output.u.yuva };
    let y_dst =
        unsafe { buf.y.offset((io.mb_y as ptrdiff_t * buf.y_stride as ptrdiff_t) as isize) };
    let u_dst =
        unsafe { buf.u.offset(((io.mb_y >> 1) as ptrdiff_t * buf.u_stride as ptrdiff_t) as isize) };
    let v_dst =
        unsafe { buf.v.offset(((io.mb_y >> 1) as ptrdiff_t * buf.v_stride as ptrdiff_t) as isize) };
    let mb_w = io.mb_w;
    let mb_h = io.mb_h;
    let uv_w = (mb_w + 1) / 2;
    let uv_h = (mb_h + 1) / 2;
    WebPCopyPlane(io.y, io.y_stride, y_dst, buf.y_stride, mb_w, mb_h);
    WebPCopyPlane(io.u, io.uv_stride, u_dst, buf.u_stride, uv_w, uv_h);
    WebPCopyPlane(io.v, io.uv_stride, v_dst, buf.v_stride, uv_w, uv_h);

    io.mb_h
}

/// Point-sampling U/V sampler.
///
/// # Safety
///
/// `io.y`, `io.u`, and `io.v` must be valid for reads of the `io.mb_w` x
/// `io.mb_h` band at `io.y_stride` and `io.uv_stride`. `p.output` must point to
/// an initialized, aligned `WebPDecBuffer` with the `rgba` union variant active
/// whose `rgba` buffer is writable starting at row `io.mb_y` and disjoint from
/// the input planes. `WebPSamplers[output.colorspace as usize]` must be
/// initialized and free of concurrent mutation.
unsafe fn emit_sampled_rgb(io: &VP8Io, p: &mut WebPDecParams) -> c_int {
    let output: &WebPDecBuffer = unsafe { &*p.output };
    let buf: &WebPRGBABuffer = unsafe { &output.u.rgba };
    let dst = unsafe { buf.rgba.offset((io.mb_y as ptrdiff_t * buf.stride as ptrdiff_t) as isize) };
    unsafe {
        WebPSamplerProcessPlane(
            io.y,
            io.y_stride,
            io.u,
            io.v,
            io.uv_stride,
            dst,
            buf.stride,
            io.mb_w,
            io.mb_h,
            WebPSamplers[output.colorspace as usize],
        );
    }
    io.mb_h
}

//------------------------------------------------------------------------------
// Fancy upsampling

/// Fancy-upsampling YUV-to-RGB emitter for one macroblock band.
///
/// # Safety
///
/// `io.y`, `io.u`, and `io.v` must be valid for reads of the `io.mb_w` x
/// `io.mb_h` band (with consistent `io.crop_top` / `io.crop_bottom`). `p.output`
/// must point to an initialized, aligned `WebPDecBuffer` with the `rgba` union
/// variant active and writable rows covering the emitted band (including row
/// `io.mb_y - 1` when `io.mb_y > 0`). `p.tmp_y`, `p.tmp_u`, and `p.tmp_v` must
/// be writable (and initialized from the prior band when `io.mb_y > 0`) for
/// `io.mb_w`, `(io.mb_w + 1) / 2`, and `(io.mb_w + 1) / 2` bytes, disjoint from
/// input and output planes. `WebPUpsamplers[(*p.output).colorspace as usize]`
/// must be set and not concurrently mutated.
#[cfg(feature = "fancy_upsampling")]
unsafe fn emit_fancy_rgb(io: &VP8Io, p: &mut WebPDecParams) -> c_int {
    let mut num_lines_out = io.mb_h; // a priori guess
    let buf: &WebPRGBABuffer = unsafe { &(*p.output).u.rgba };
    let mut dst =
        unsafe { buf.rgba.offset((io.mb_y as ptrdiff_t * buf.stride as ptrdiff_t) as isize) };
    let upsample = unsafe { WebPUpsamplers[(*p.output).colorspace as usize] };
    let mut cur_y = io.y;
    let mut cur_u = io.u;
    let mut cur_v = io.v;
    let top_u = p.tmp_u;
    let top_v = p.tmp_v;
    let y = io.mb_y;
    let y_end = io.mb_y + io.mb_h;
    let mb_w = io.mb_w;
    let uv_w = (mb_w + 1) / 2;

    if y == 0 {
        // First line is special cased. We mirror the u/v samples at boundary.
        unsafe {
            upsample.expect("upsample not set")(
                cur_y,
                ptr::null(),
                cur_u,
                cur_v,
                cur_u,
                cur_v,
                dst,
                ptr::null_mut(),
                mb_w,
            )
        };
    } else {
        // We can finish the left-over line from previous call.
        unsafe {
            upsample.expect("upsample not set")(
                p.tmp_y,
                cur_y,
                top_u,
                top_v,
                cur_u,
                cur_v,
                dst.offset(-(buf.stride as isize)),
                dst,
                mb_w,
            )
        };
        num_lines_out += 1;
    }
    // Loop over each output pairs of row.
    for _ in (y..(y_end - 2)).step_by(2) {
        let top_u = cur_u;
        let top_v = cur_v;
        cur_u = unsafe { cur_u.offset(io.uv_stride as isize) };
        cur_v = unsafe { cur_v.offset(io.uv_stride as isize) };
        dst = unsafe { dst.offset(2 * buf.stride as isize) };
        cur_y = unsafe { cur_y.offset(2 * io.y_stride as isize) };
        unsafe {
            upsample.expect("upsample not set")(
                cur_y.offset(-(io.y_stride as isize)),
                cur_y,
                top_u,
                top_v,
                cur_u,
                cur_v,
                dst.offset(-(buf.stride as isize)),
                dst,
                mb_w,
            )
        };
    }
    // move to last row
    cur_y = unsafe { cur_y.offset(io.y_stride as isize) };
    if io.crop_top + y_end < io.crop_bottom {
        // Save the unfinished samples for next call (as we're not done yet).
        unsafe {
            memcpy(
                p.tmp_y as *mut c_void,
                cur_y as *const c_void,
                (mb_w as usize) * mem::size_of::<u8>(),
            );
            memcpy(
                p.tmp_u as *mut c_void,
                cur_u as *const c_void,
                (uv_w as usize) * mem::size_of::<u8>(),
            );
            memcpy(
                p.tmp_v as *mut c_void,
                cur_v as *const c_void,
                (uv_w as usize) * mem::size_of::<u8>(),
            );
        }
        // The fancy upsampler leaves a row unfinished behind
        // (except for the very last row)
        num_lines_out -= 1;
    } else {
        // Process the very last row of even-sized picture
        if (y_end & 1) == 0 {
            unsafe {
                upsample.expect("upsample not set")(
                    cur_y,
                    ptr::null(),
                    cur_u,
                    cur_v,
                    cur_u,
                    cur_v,
                    dst.offset(buf.stride as isize),
                    ptr::null_mut(),
                    mb_w,
                )
            };
        }
    }
    num_lines_out
}
//------------------------------------------------------------------------------

fn fill_alpha_plane(mut dst: *mut u8, w: c_int, h: c_int, stride: c_int) {
    for j in 0..h {
        unsafe {
            memset(dst as *mut c_void, 0xff, w as usize * mem::size_of::<u8>());
            dst = dst.offset(stride as isize);
        }
    }
}

/// Copies or opaque-fills the unscaled YUVA alpha plane for one band.
///
/// # Safety
///
/// `p.output` must point to an initialized, aligned `WebPDecBuffer` with the
/// `yuva` union variant active. If `io.a` is non-null, it must be valid for
/// reads of `io.mb_h` rows of `io.mb_w` bytes at stride `io.width`, and `buf.a`
/// must be writable for the matching destination rows starting at `io.mb_y`
/// without overlapping `io.a`. If `io.a` is null and `buf.a` is non-null,
/// `buf.a` must be writable for those rows. No concurrent aliasing accesses may
/// occur during the call.
unsafe fn emit_alpha_yuv(
    io: &VP8Io,
    p: &mut WebPDecParams,
    expected_num_lines_out: c_int,
) -> c_int {
    let mut alpha = io.a;
    let buf: &WebPYUVABuffer = unsafe { &(*p.output).u.yuva };
    let mb_w = io.mb_w;
    let mb_h = io.mb_h;
    let mut dst =
        buf.a.wrapping_offset((io.mb_y as ptrdiff_t * buf.a_stride as ptrdiff_t) as isize);
    debug_assert!(expected_num_lines_out == mb_h);
    if !alpha.is_null() {
        for _ in 0..mb_h {
            unsafe {
                memcpy(
                    dst as *mut c_void,
                    alpha as *const c_void,
                    mb_w as usize * mem::size_of::<u8>(),
                );
                alpha = alpha.offset(io.width as isize);
                dst = dst.offset(buf.a_stride as isize);
            }
        }
    } else if !buf.a.is_null() {
        // the user requested alpha, but there is none, set it to opaque.
        fill_alpha_plane(dst, mb_w, mb_h, buf.a_stride);
    }
    0
}

fn get_alpha_source_row(io: &VP8Io, alpha: &mut *const u8, num_rows: &mut c_int) -> c_int {
    let mut start_y = io.mb_y;
    *num_rows = io.mb_h;

    // Compensate for the 1-line delay of the fancy upscaler.
    // This is similar to EmitFancyRGB().
    if io.fancy_upsampling != 0 {
        if start_y == 0 {
            // We don't process the last row yet. It'll be done during the next call.
            *num_rows -= 1;
        } else {
            start_y -= 1;
            // Fortunately, *alpha data is persistent, so we can go back
            // one row and finish alpha blending, now that the fancy upscaler
            // completed the YUV->RGB interpolation.
            *alpha = (*alpha).wrapping_offset(-(io.width as isize));
        }
        if io.crop_top + io.mb_y + io.mb_h == io.crop_bottom {
            // If it's the very last call, we process all the remaining rows!
            *num_rows = io.crop_bottom - io.crop_top - start_y;
        }
    }
    start_y
}

/// Writes unscaled alpha samples into an 8-bit-per-channel RGB/RGBA buffer.
///
/// # Safety
///
/// When `io.a` is non-null, `io.a` must be valid for reads covering the source
/// rows selected by `get_alpha_source_row` (including one preceding row of
/// stride `io.width` when `io.fancy_upsampling != 0 && io.mb_y > 0`), `p.output`
/// must point to an initialized, aligned `WebPDecBuffer` with the `rgba` union
/// variant active whose destination rows are valid for writes (and initialized
/// reads when premultiplying) and disjoint from `io.a`, and `WebPDispatchAlpha`
/// (plus `WebPApplyAlphaMultiply` for premultiplied modes) must be set and free
/// of concurrent mutation.
unsafe fn emit_alpha_rgb(
    io: &VP8Io,
    p: &mut WebPDecParams,
    expected_num_lines_out: c_int,
) -> c_int {
    let mut alpha = io.a;
    if !alpha.is_null() {
        let mb_w = io.mb_w;
        let colorspace = unsafe { (*p.output).colorspace };
        let alpha_first =
            (colorspace == WebpCspMode::MODE_ARGB || colorspace == WebpCspMode::MODE_Argb) as c_int;
        let buf: &WebPRGBABuffer = unsafe { &(*p.output).u.rgba };
        let mut num_rows = 0;
        let start_y = get_alpha_source_row(io, &mut alpha, &mut num_rows);
        let base_rgba =
            unsafe { buf.rgba.offset((start_y as ptrdiff_t * buf.stride as ptrdiff_t) as isize) };
        let dst = unsafe { base_rgba.offset(if alpha_first != 0 { 0 } else { 3 }) };
        let has_alpha = unsafe {
            WebPDispatchAlpha.expect("WebPDispatchAlpha not set")(
                alpha, io.width, mb_w, num_rows, dst, buf.stride,
            )
        };
        debug_assert_eq!(expected_num_lines_out, num_rows);
        // has_alpha is true if there's non-trivial alpha to premultiply with.
        if has_alpha != 0 && webp_is_premultiplied_mode(colorspace) {
            unsafe {
                WebPApplyAlphaMultiply.expect("WebPApplyAlphaMultiply not set")(
                    base_rgba,
                    alpha_first,
                    mb_w,
                    num_rows,
                    buf.stride,
                );
            }
        }
    }
    0
}

/// Writes unscaled 4-bit alpha samples into an RGBA4444 destination buffer.
///
/// # Safety
///
/// When `io.a` is non-null, `io.a` must be valid for reads covering the source
/// rows selected by `get_alpha_source_row` (including one preceding row of
/// stride `io.width` when `io.fancy_upsampling != 0 && io.mb_y > 0`), `p.output`
/// must point to an initialized, aligned `WebPDecBuffer` with the `rgba` union
/// variant active whose destination rows are initialized and valid for reads and
/// writes without overlapping `io.a`, and `WebPApplyAlphaMultiply4444` (for
/// premultiplied modes) must be set and free of concurrent mutation.
unsafe fn emit_alpha_rgba4444(
    io: &VP8Io,
    p: &mut WebPDecParams,
    expected_num_lines_out: c_int,
) -> c_int {
    let mut alpha = io.a;
    if !alpha.is_null() {
        let mb_w = io.mb_w;
        let colorspace = unsafe { (*p.output).colorspace };
        let buf: &WebPRGBABuffer = unsafe { &(*p.output).u.rgba };
        let mut num_rows = 0;
        let start_y = get_alpha_source_row(io, &mut alpha, &mut num_rows);
        let base_rgba =
            unsafe { buf.rgba.offset((start_y as ptrdiff_t * buf.stride as ptrdiff_t) as isize) };

        let mut alpha_dst = if cfg!(feature = "webp_swap_16bit_csp") {
            base_rgba
        } else {
            unsafe { base_rgba.offset(1) }
        };
        let mut alpha_mask = 0x0fu32;

        for _ in 0..num_rows {
            for i in 0..mb_w {
                // Fill in the alpha value (converted to 4 bits).
                let alpha_value = (unsafe { *alpha.offset(i as isize) } >> 4) as u32;
                unsafe {
                    *alpha_dst.offset((2 * i) as isize) =
                        (*alpha_dst.offset((2 * i) as isize) & 0xf0) | alpha_value as u8
                };
                alpha_mask &= alpha_value;
            }
            alpha = unsafe { alpha.offset(io.width as isize) };
            alpha_dst = unsafe { alpha_dst.offset(buf.stride as isize) };
        }
        debug_assert!(expected_num_lines_out == num_rows);
        if alpha_mask != 0x0f && webp_is_premultiplied_mode(colorspace) {
            unsafe {
                WebPApplyAlphaMultiply4444.expect("WebPApplyAlphaMultiply4444 not set")(
                    base_rgba, mb_w, num_rows, buf.stride,
                )
            };
        }
    }
    0
}

//------------------------------------------------------------------------------
// YUV rescaling (no final RGB conversion needed)

#[cfg(not(feature = "webp_reduce_size"))]
fn rescale(
    mut src: *const u8,
    src_stride: c_int,
    mut new_lines: c_int,
    wrk: &mut WebPRescaler,
    dst: *mut u8,
    dst_stride: c_int,
) -> c_int {
    let mut num_lines_out = 0;

    // The output buffer may be replaced between incremental decode calls when
    // using external memory. Rebase the rescaler's destination from the current
    // buffer instead of retaining the pointer captured during setup.
    wrk.dst = unsafe { dst.offset((wrk.dst_y as ptrdiff_t * dst_stride as ptrdiff_t) as isize) };
    wrk.dst_stride = dst_stride;
    while new_lines > 0 {
        // import new contributions of source rows.
        let lines_in = unsafe { WebPRescalerImport(wrk, new_lines, src, src_stride) };
        src = unsafe { src.offset((lines_in as ptrdiff_t * src_stride as ptrdiff_t) as isize) };
        new_lines -= lines_in;
        num_lines_out += unsafe { webp_rescaler_export(wrk) }; // emit output row(s)
    }
    num_lines_out
}

/// Rescales and emits Y, U, and V macroblock band planes into `p.output`.
///
/// # Safety
///
/// `io.y`, `io.u`, and `io.v` (plus `io.a` when non-null in alpha modes) must
/// be valid for reads of the current band (`io.y` must also be exclusively
/// writable when `p.output` has an alpha colorspace and `io.a` is non-null).
/// `p.output` must point to an initialized, aligned `WebPDecBuffer` with the
/// `yuva` union variant active whose destination planes are writable for the
/// exported rows. `p.scaler_y`, `p.scaler_u`, and `p.scaler_v` must point to
/// distinct, initialized, aligned `WebPRescaler` instances disjoint from input
/// and output planes, with `WebPMultRows` initialized when premultiplying luma.
#[cfg(not(feature = "webp_reduce_size"))]
unsafe fn emit_rescaled_yuv(io: &VP8Io, p: &mut WebPDecParams) -> c_int {
    let buf: &WebPYUVABuffer = unsafe { &(*p.output).u.yuva };
    let mb_h = io.mb_h;
    let uv_mb_h = (mb_h + 1) >> 1;
    let scaler = unsafe { &mut *p.scaler_y };
    let mut num_lines_out = 0;
    if webp_is_alpha_mode(unsafe { (*p.output).colorspace }) && !io.a.is_null() {
        // Before rescaling, we premultiply the luma directly into the io->y
        // internal buffer. This is OK since these samples are not used for
        // intra-prediction (the top samples are saved in cache_y/u/v).
        // But we need to cast the const away, though.
        unsafe { WebPMultRows(io.y as *mut u8, io.y_stride, io.a, io.width, io.mb_w, mb_h, 0) };
    }
    num_lines_out = rescale(io.y, io.y_stride, mb_h, scaler, buf.y, buf.y_stride);
    rescale(io.u, io.uv_stride, uv_mb_h, unsafe { &mut *p.scaler_u }, buf.u, buf.u_stride);
    rescale(io.v, io.uv_stride, uv_mb_h, unsafe { &mut *p.scaler_v }, buf.v, buf.v_stride);
    num_lines_out
}

/// Rescales or opaque-fills the YUVA alpha plane and unmultiplies exported luma.
///
/// # Safety
///
/// `p.output` must point to an initialized, aligned `WebPDecBuffer` with the
/// `yuva` union variant active. If `io.a` is non-null, it must be valid for
/// reads of `io.mb_h` rows at stride `io.width`, `p.scaler_a` must point to an
/// initialized, aligned, exclusively accessible `WebPRescaler` disjoint from
/// `io.a` and output planes, `buf.a` and `buf.y` must be valid for the exported
/// rows starting at `p.last_y` (`buf.y` readable/writable for unmultiplication),
/// and `WebPMultRows` must be initialized. If `io.a` is null and `buf.a` is
/// non-null, `buf.a` must be writable for `expected_num_lines_out` rows at
/// `p.last_y`.
#[cfg(not(feature = "webp_reduce_size"))]
unsafe fn emit_rescaled_alpha_yuv(
    io: &VP8Io,
    p: &mut WebPDecParams,
    expected_num_lines_out: c_int,
) -> c_int {
    let buf: &WebPYUVABuffer = unsafe { &(*p.output).u.yuva };
    let dst_a =
        unsafe { buf.a.offset((p.last_y as ptrdiff_t * buf.a_stride as ptrdiff_t) as isize) };
    if !io.a.is_null() {
        let dst_y =
            unsafe { buf.y.offset((p.last_y as ptrdiff_t * buf.y_stride as ptrdiff_t) as isize) };
        let num_lines_out =
            rescale(io.a, io.width, io.mb_h, unsafe { &mut *p.scaler_a }, buf.a, buf.a_stride);
        debug_assert!(expected_num_lines_out == num_lines_out);
        if num_lines_out > 0 {
            // unmultiply the Y
            unsafe {
                WebPMultRows(
                    dst_y,
                    buf.y_stride,
                    dst_a,
                    buf.a_stride,
                    (*p.scaler_a).dst_width,
                    num_lines_out,
                    1,
                )
            };
        }
    } else if !buf.a.is_null() {
        // the user requested alpha, but there is none, set it to opaque.
        debug_assert!(p.last_y + expected_num_lines_out <= io.scaled_height);
        fill_alpha_plane(dst_a, io.scaled_width, expected_num_lines_out, buf.a_stride);
    }
    0
}

#[cfg(not(feature = "webp_reduce_size"))]
#[must_use]
fn init_yuv_rescaler(io: &VP8Io, p: &mut WebPDecParams) -> c_int {
    let has_alpha = webp_is_alpha_mode(unsafe { (*p.output).colorspace });
    let buf: &WebPYUVABuffer = unsafe { &(*p.output).u.yuva };
    let out_width = io.scaled_width;
    let out_height = io.scaled_height;
    let uv_out_width = (out_width + 1) >> 1;
    let uv_out_height = (out_height + 1) >> 1;
    let uv_in_width = (io.mb_w + 1) >> 1;
    let uv_in_height = (io.mb_h + 1) >> 1;
    // scratch memory for luma rescaler
    let y_work_size_bytes = WebPRescalerWorkSize(io.mb_w, io.mb_h, out_width, out_height, 1);
    let uv_work_size_bytes =
        WebPRescalerWorkSize(uv_in_width, uv_in_height, uv_out_width, uv_out_height, 1);
    let a_work_size_bytes = if has_alpha { y_work_size_bytes } else { 0 };
    let work_size_bytes = y_work_size_bytes
        .wrapping_add(2u64.wrapping_mul(uv_work_size_bytes))
        .wrapping_add(a_work_size_bytes);
    let num_rescalers = if has_alpha { 4 } else { 3 };
    let rescaler_size = num_rescalers * mem::size_of::<WebPRescaler>() + WEBP_ALIGN_CST;
    let total_size =
        work_size_bytes.wrapping_add(WEBP_ALIGN_CST as u64).wrapping_add(rescaler_size as u64);
    if !check_size_overflow(total_size) {
        return 0;
    }
    p.memory = WebPSafeMalloc(1, total_size as usize);
    if p.memory.is_null() {
        return 0; // memory error
    }
    let work = p.memory as *mut RescalerT;

    let scalers = unsafe {
        webp_align((work as *mut u8).offset(total_size as isize - rescaler_size as isize)
            as *mut WebPRescaler)
    };
    p.scaler_y = scalers;
    p.scaler_u = unsafe { scalers.add(1) };
    p.scaler_v = unsafe { scalers.add(2) };
    p.scaler_a = if has_alpha { unsafe { scalers.add(3) } } else { ptr::null_mut() };

    {
        let work_y = webp_align(work as *mut u8) as *mut RescalerT;
        let work_u =
            unsafe { (work_y as *mut u8).add(y_work_size_bytes as usize) as *mut RescalerT };
        let work_v =
            unsafe { (work_u as *mut u8).add(uv_work_size_bytes as usize) as *mut RescalerT };

        if unsafe {
            webp_rescaler_init(
                p.scaler_y,
                io.mb_w,
                io.mb_h,
                buf.y,
                out_width,
                out_height,
                buf.y_stride,
                1,
                work_y,
            )
        } == 0
            || unsafe {
                webp_rescaler_init(
                    p.scaler_u,
                    uv_in_width,
                    uv_in_height,
                    buf.u,
                    uv_out_width,
                    uv_out_height,
                    buf.u_stride,
                    1,
                    work_u,
                )
            } == 0
            || unsafe {
                webp_rescaler_init(
                    p.scaler_v,
                    uv_in_width,
                    uv_in_height,
                    buf.v,
                    uv_out_width,
                    uv_out_height,
                    buf.v_stride,
                    1,
                    work_v,
                )
            } == 0
        {
            return 0;
        }
        p.emit = Some(emit_rescaled_yuv);

        if has_alpha {
            let work_a =
                unsafe { (work_v as *mut u8).add(uv_work_size_bytes as usize) as *mut RescalerT };
            if unsafe {
                webp_rescaler_init(
                    p.scaler_a,
                    io.mb_w,
                    io.mb_h,
                    buf.a,
                    out_width,
                    out_height,
                    buf.a_stride,
                    1,
                    work_a,
                )
            } == 0
            {
                return 0;
            }
            p.emit_alpha = Some(emit_rescaled_alpha_yuv);
            unsafe { WebPInitAlphaProcessing() };
        }
    }
    1
}

//------------------------------------------------------------------------------
// RGBA rescaling

#[cfg(not(feature = "webp_reduce_size"))]
fn export_rgb(p: &mut WebPDecParams, y_pos: c_int) -> c_int {
    let convert = unsafe { WebPYUV444Converters[(*p.output).colorspace as usize] };
    let buf: &WebPRGBABuffer = unsafe { &(*p.output).u.rgba };
    let mut dst =
        unsafe { buf.rgba.offset((y_pos as ptrdiff_t * buf.stride as ptrdiff_t) as isize) };
    let mut num_lines_out = 0;
    // For RGB rescaling, because of the YUV420, current scan position
    // U/V can be +1/-1 line from the Y one.  Hence the double test.
    while webp_rescaler_has_pending_output(p.scaler_y)
        && webp_rescaler_has_pending_output(p.scaler_u)
    {
        debug_assert!(y_pos + num_lines_out < unsafe { (*p.output).height });
        debug_assert!(unsafe { (*p.scaler_u).y_accum } == unsafe { (*p.scaler_v).y_accum });
        unsafe {
            WebPRescalerExportRow(p.scaler_y);
            WebPRescalerExportRow(p.scaler_u);
            WebPRescalerExportRow(p.scaler_v);
            convert.expect("convert is not set")(
                (*p.scaler_y).dst,
                (*p.scaler_u).dst,
                (*p.scaler_v).dst,
                dst,
                (*p.scaler_y).dst_width,
            );
            dst = dst.offset(buf.stride as isize);
        }
        num_lines_out += 1;
    }
    num_lines_out
}

/// Rescales YUV planes into scratch rows and converts exported rows to RGB.
///
/// # Safety
///
/// `io.y`, `io.u`, and `io.v` must be valid for reads of the current band using
/// `io.y_stride` and `io.uv_stride`. `p.output` must point to an initialized,
/// aligned `WebPDecBuffer` with the `rgba` union variant active whose buffer is
/// writable starting at row `p.last_y`. `p.scaler_y`, `p.scaler_u`, and
/// `p.scaler_v` must point to distinct, initialized, aligned `WebPRescaler`
/// instances with disjoint scratch destinations, and
/// `WebPYUV444Converters[(*p.output).colorspace as usize]` must be set and free
/// of concurrent mutation.
#[cfg(not(feature = "webp_reduce_size"))]
unsafe fn emit_rescaled_rgb(io: &VP8Io, p: &mut WebPDecParams) -> c_int {
    let mb_h = io.mb_h;
    let uv_mb_h = (mb_h + 1) >> 1;
    let mut j = 0;
    let mut uv_j = 0;
    let mut num_lines_out = 0;
    while j < mb_h {
        let y_lines_in = unsafe {
            WebPRescalerImport(
                p.scaler_y,
                mb_h - j,
                io.y.offset((j * io.y_stride) as isize),
                io.y_stride,
            )
        };
        j += y_lines_in;
        if unsafe { webp_rescale_needed_lines(p.scaler_u, uv_mb_h - uv_j) } != 0 {
            let u_lines_in = unsafe {
                WebPRescalerImport(
                    p.scaler_u,
                    uv_mb_h - uv_j,
                    io.u.offset((uv_j * io.uv_stride) as isize),
                    io.uv_stride,
                )
            };
            let v_lines_in = unsafe {
                WebPRescalerImport(
                    p.scaler_v,
                    uv_mb_h - uv_j,
                    io.v.offset((uv_j * io.uv_stride) as isize),
                    io.uv_stride,
                )
            };
            debug_assert!(u_lines_in == v_lines_in);
            uv_j += u_lines_in;
        }
        num_lines_out += export_rgb(p, p.last_y + num_lines_out);
    }
    num_lines_out
}

/// Exports up to `max_lines_out` rescaled 8-bit alpha rows starting at `y_pos`.
///
/// # Safety
///
/// `p.output` must point to an initialized, aligned `WebPDecBuffer` with the
/// `rgba` union variant active whose buffer is writable (and initialized when
/// premultiplying) for up to `max_lines_out` rows of width
/// `(*p.scaler_a).dst_width` starting at `y_pos`. `p.scaler_a` must point to an
/// initialized, aligned, exclusively accessible `WebPRescaler` disjoint from
/// `p.output` and its destination buffer. `WebPDispatchAlpha` (and
/// `WebPApplyAlphaMultiply` for premultiplied modes) must be set and free of
/// concurrent mutation.
#[cfg(not(feature = "webp_reduce_size"))]
unsafe fn export_alpha(p: &mut WebPDecParams, y_pos: c_int, max_lines_out: c_int) -> c_int {
    let buf: &WebPRGBABuffer = unsafe { &(*p.output).u.rgba };
    let base_rgba =
        unsafe { buf.rgba.offset((y_pos as ptrdiff_t * buf.stride as ptrdiff_t) as isize) };
    let colorspace = unsafe { (*p.output).colorspace };
    let alpha_first =
        (colorspace == WebpCspMode::MODE_ARGB || colorspace == WebpCspMode::MODE_Argb) as c_int;
    let mut dst = unsafe { base_rgba.offset(if alpha_first != 0 { 0 } else { 3 }) };
    let mut num_lines_out = 0;
    let is_premult_alpha = webp_is_premultiplied_mode(colorspace);
    let mut non_opaque = 0;
    let width = unsafe { (*p.scaler_a).dst_width };
    while webp_rescaler_has_pending_output(p.scaler_a) && num_lines_out < max_lines_out {
        debug_assert!(y_pos + num_lines_out < unsafe { (*p.output).height });
        unsafe {
            WebPRescalerExportRow(p.scaler_a);
            non_opaque |= WebPDispatchAlpha.expect("WebPDispatchAlpha is not set")(
                (*p.scaler_a).dst,
                0,
                width,
                1,
                dst,
                0,
            );
            dst = dst.offset(buf.stride as isize);
        }
        num_lines_out += 1;
    }
    if is_premult_alpha && non_opaque != 0 {
        unsafe {
            WebPApplyAlphaMultiply.expect("WebPApplyAlphaMultiply is not set")(
                base_rgba,
                alpha_first,
                width,
                num_lines_out,
                buf.stride,
            )
        };
    }
    num_lines_out
}

/// Exports up to `max_lines_out` rescaled 4-bit alpha rows into RGBA4444.
///
/// # Safety
///
/// `p.output` must point to an initialized, aligned `WebPDecBuffer` with the
/// `rgba` union variant active whose buffer is initialized and valid for reads
/// and writes of up to `max_lines_out` rows of width `(*p.scaler_a).dst_width`
/// starting at `y_pos`. `p.scaler_a` must point to an initialized, aligned,
/// exclusively accessible `WebPRescaler` disjoint from `p.output` and its
/// destination buffer. `WebPApplyAlphaMultiply4444` (for premultiplied modes)
/// must be set and free of concurrent mutation.
#[cfg(not(feature = "webp_reduce_size"))]
unsafe fn export_alpha_rgba4444(
    p: &mut WebPDecParams,
    y_pos: c_int,
    max_lines_out: c_int,
) -> c_int {
    let buf: &WebPRGBABuffer = unsafe { &(*p.output).u.rgba };
    let base_rgba =
        unsafe { buf.rgba.offset((y_pos as ptrdiff_t * buf.stride as ptrdiff_t) as isize) };
    let mut alpha_dst = if cfg!(feature = "webp_swap_16bit_csp") {
        base_rgba
    } else {
        unsafe { base_rgba.offset(1) }
    };
    let mut num_lines_out = 0;
    let colorspace = unsafe { (*p.output).colorspace };
    let width = unsafe { (*p.scaler_a).dst_width };
    let is_premult_alpha = webp_is_premultiplied_mode(colorspace);
    let mut alpha_mask = 0x0fu32;

    while webp_rescaler_has_pending_output(p.scaler_a) && num_lines_out < max_lines_out {
        debug_assert!(y_pos + num_lines_out < unsafe { (*p.output).height });
        unsafe {
            WebPRescalerExportRow(p.scaler_a);
            for i in 0..width {
                // Fill in the alpha value (converted to 4 bits).
                let alpha_value = (*(*p.scaler_a).dst.add(i as usize) >> 4) as u32;
                *alpha_dst.add(2 * i as usize) =
                    (*alpha_dst.add(2 * i as usize) & 0xf0) | alpha_value as u8;
                alpha_mask &= alpha_value;
            }
            alpha_dst = alpha_dst.offset(buf.stride as isize);
        }
        num_lines_out += 1;
    }
    if is_premult_alpha && alpha_mask != 0x0f {
        unsafe {
            WebPApplyAlphaMultiply4444.expect("WebPApplyAlphaMultiply4444 is not set")(
                base_rgba,
                width,
                num_lines_out,
                buf.stride,
            )
        };
    }
    num_lines_out
}

/// Imports alpha rows into `p.scaler_a` and emits them via `p.emit_alpha_row`.
///
/// # Safety
///
/// When `io.a` is non-null:
/// - If `io.mb_h > 0`, `0 <= io.mb_w <= io.width`, `io.mb_h * io.width <= isize::MAX`,
///   and `io.a` must point within a single allocated object valid for reads of
///   `io.mb_h * io.width` initialized bytes (i.e. `io.mb_h` rows at stride
///   `io.width`) with no concurrent mutation for the duration of the call.
/// - `p.scaler_a` must point to an aligned, initialized, exclusively accessible
///   `WebPRescaler` configured via `webp_rescaler_init` for `io.mb_w`-wide
///   single-channel alpha input (with valid internal work buffers and `y_sub > 0`),
///   disjoint from `io.a` and `p.output`.
/// - Required rescaler and alpha-processing DSP dispatch pointers must be
///   initialized and not concurrently mutated during the call.
/// - `p.emit_alpha_row` must be `Some`, and the selected `OutputRowFunc` contract
///   must hold for rows in `p.last_y..p.last_y + expected_num_out_lines`.
#[cfg(not(feature = "webp_reduce_size"))]
unsafe fn emit_rescaled_alpha_rgb(
    io: &VP8Io,
    p: &mut WebPDecParams,
    expected_num_out_lines: c_int,
) -> c_int {
    if !io.a.is_null() {
        let mut lines_left = expected_num_out_lines;
        let y_end = p.last_y + lines_left;
        let mut j = 0;
        // SAFETY: `p.scaler_a` is readable and initialized per `# Safety`.
        debug_assert!(unsafe { (*p.scaler_a).src_y } == io.mb_y);
        while j < io.mb_h {
            // SAFETY:
            // - `io.a` is non-null and `0 <= j < io.mb_h` (`j` starts at 0 and
            //   `WebPRescalerImport` returns an imported line count in
            //   `0..=(io.mb_h - j)`). Per `# Safety`, `io.a` covers a single
            //   allocated object of `io.mb_h * io.width <= isize::MAX` readable
            //   initialized bytes with `0 <= io.mb_w <= io.width` and no concurrent
            //   mutation, so `(j as ptrdiff_t) * (io.width as isize)` fits in
            //   `0..=(io.mb_h * io.width - io.width)`, `io.a.offset(...)` stays in
            //   bounds with `io.mb_h - j` readable rows at stride `io.width` (and
            //   the final pointer increment reaches at most one-past-the-end).
            // - Per `# Safety`, `p.scaler_a` is non-null, aligned, initialized for
            //   `io.mb_w`-wide single-channel alpha input with valid work buffers
            //   and `y_sub > 0`, disjoint from `io.a` and `p.output`, and valid for
            //   exclusive mutable access (no Rust reference aliases `*p.scaler_a`).
            // - Required rescaler DSP dispatch pointers are initialized and not
            //   concurrently mutated per `# Safety`.
            j += unsafe {
                WebPRescalerImport(
                    p.scaler_a,
                    io.mb_h - j,
                    io.a.offset((j as ptrdiff_t) * (io.width as isize)),
                    io.width,
                )
            };
            let emit_alpha_row = p.emit_alpha_row.expect("p.emit_alpha_row is not set");
            // SAFETY: No `&mut WebPRescaler` borrow of `p.scaler_a` spans this call;
            // caller preconditions discharge `emit_alpha_row`'s contract for the
            // remaining slice starting at `y_end - lines_left` of at most `lines_left` rows.
            lines_left -= unsafe { emit_alpha_row(p, y_end - lines_left, lines_left) };
        }
        debug_assert!(lines_left == 0);
    }
    0
}

#[cfg(not(feature = "webp_reduce_size"))]
#[must_use]
fn init_rgb_rescaler(io: &VP8Io, p: &mut WebPDecParams) -> c_int {
    let has_alpha = webp_is_alpha_mode(unsafe { (*p.output).colorspace });
    let out_width = io.scaled_width;
    let out_height = io.scaled_height;
    let uv_in_width = (io.mb_w + 1) >> 1;
    let uv_in_height = (io.mb_h + 1) >> 1;
    // scratch memory for rescalers
    let y_work_size_bytes = WebPRescalerWorkSize(io.mb_w, io.mb_h, out_width, out_height, 1);
    let uv_work_size_bytes =
        WebPRescalerWorkSize(uv_in_width, uv_in_height, out_width, out_height, 1);
    let a_work_size_bytes = if has_alpha { y_work_size_bytes } else { 0 };
    let work_size_bytes = y_work_size_bytes
        .wrapping_add(2u64.wrapping_mul(uv_work_size_bytes))
        .wrapping_add(a_work_size_bytes);
    let num_rescalers = if has_alpha { 4 } else { 3 };

    let tmp_size1 = work_size_bytes.wrapping_add(WEBP_ALIGN_CST as u64);
    let tmp_size2 = num_rescalers as u64 * out_width as u64;
    let rescaler_size = (num_rescalers * mem::size_of::<WebPRescaler>() + WEBP_ALIGN_CST) as u64;
    let total_size = tmp_size1
        .wrapping_add(tmp_size2.wrapping_mul(mem::size_of::<u8>() as u64))
        .wrapping_add(rescaler_size);
    if !check_size_overflow(total_size) {
        return 0;
    }

    p.memory = WebPSafeMalloc(1, total_size as usize);
    if p.memory.is_null() {
        return 0; // memory error
    }
    let work = p.memory as *mut RescalerT;
    let tmp = unsafe { (work as *mut u8).add(tmp_size1 as usize) };

    let scalers = unsafe {
        webp_align((work as *mut u8).offset(total_size as isize - rescaler_size as isize))
            as *mut WebPRescaler
    };
    p.scaler_y = scalers;
    p.scaler_u = unsafe { scalers.add(1) };
    p.scaler_v = unsafe { scalers.add(2) };
    p.scaler_a = if has_alpha { unsafe { scalers.add(3) } } else { ptr::null_mut() };

    {
        let work_y = webp_align(work as *mut u8) as *mut RescalerT;
        let work_u =
            unsafe { (work_y as *mut u8).add(y_work_size_bytes as usize) as *mut RescalerT };
        let work_v =
            unsafe { (work_u as *mut u8).add(uv_work_size_bytes as usize) as *mut RescalerT };

        if unsafe {
            webp_rescaler_init(
                p.scaler_y,
                io.mb_w,
                io.mb_h,
                tmp.add(0 * out_width as usize),
                out_width,
                out_height,
                0,
                1,
                work_y,
            )
        } == 0
            || unsafe {
                webp_rescaler_init(
                    p.scaler_u,
                    uv_in_width,
                    uv_in_height,
                    tmp.add(1 * out_width as usize),
                    out_width,
                    out_height,
                    0,
                    1,
                    work_u,
                )
            } == 0
            || unsafe {
                webp_rescaler_init(
                    p.scaler_v,
                    uv_in_width,
                    uv_in_height,
                    tmp.add(2 * out_width as usize),
                    out_width,
                    out_height,
                    0,
                    1,
                    work_v,
                )
            } == 0
        {
            return 0;
        }
        p.emit = Some(emit_rescaled_rgb);
        WebPInitYUV444Converters();

        if has_alpha {
            let work_a =
                unsafe { (work_v as *mut u8).add(uv_work_size_bytes as usize) as *mut RescalerT };
            if unsafe {
                webp_rescaler_init(
                    p.scaler_a,
                    io.mb_w,
                    io.mb_h,
                    tmp.add(3 * out_width as usize),
                    out_width,
                    out_height,
                    0,
                    1,
                    work_a,
                )
            } == 0
            {
                return 0;
            }
            p.emit_alpha = Some(emit_rescaled_alpha_rgb);
            let colorspace = unsafe { (*p.output).colorspace };
            if colorspace == WebpCspMode::MODE_RGBA_4444
                || colorspace == WebpCspMode::MODE_rgbA_4444
            {
                p.emit_alpha_row = Some(export_alpha_rgba4444);
            } else {
                p.emit_alpha_row = Some(export_alpha);
            }
            unsafe { WebPInitAlphaProcessing() };
        }
    }
    1
}

//------------------------------------------------------------------------------
// Default custom functions

#[must_use]
unsafe extern "C" fn custom_setup(io: *mut VP8Io) -> c_int {
    let p = unsafe { &mut *((*io).opaque as *mut WebPDecParams) };
    let colorspace = unsafe { (*p.output).colorspace };
    let is_rgb = webp_is_rgb_mode(colorspace);
    let is_alpha = webp_is_alpha_mode(colorspace);

    p.memory = ptr::null_mut();
    p.status = VP8StatusCode::Vp8StatusOk;
    p.emit = None;
    p.emit_alpha = None;
    p.emit_alpha_row = None;
    // Note: webp_io_init_from_options() does not distinguish between MODE_YUV and
    // MODE_YUVA, only RGB vs YUV.
    if unsafe {
        webp_io_init_from_options(p.options, io, /* src_colorspace= */ WebpCspMode::MODE_YUV)
    } == 0
    {
        return 0;
    }
    if is_alpha && webp_is_premultiplied_mode(colorspace) {
        WebPInitUpsamplers();
    }
    if unsafe { (*io).use_scaling } != 0 {
        #[cfg(not(feature = "webp_reduce_size"))]
        {
            let ok = if is_rgb {
                init_rgb_rescaler(unsafe { &*io }, p)
            } else {
                init_yuv_rescaler(unsafe { &*io }, p)
            };
            if ok == 0 {
                WebPSafeFree(p.memory);
                p.memory = ptr::null_mut();
                p.status = VP8StatusCode::Vp8StatusOutOfMemory;
                return 0; // memory error
            }
        }
        #[cfg(feature = "webp_reduce_size")]
        {
            return 0; // rescaling support not compiled
        }
    } else {
        if is_rgb {
            unsafe { WebPInitSamplers() };
            p.emit = Some(emit_sampled_rgb); // default
            if unsafe { (*io).fancy_upsampling } != 0 {
                #[cfg(feature = "fancy_upsampling")]
                {
                    let uv_width = (unsafe { (*io).mb_w } + 1) >> 1;
                    p.memory = WebPSafeMalloc(1, (unsafe { (*io).mb_w } + 2 * uv_width) as usize);
                    if p.memory.is_null() {
                        p.status = VP8StatusCode::Vp8StatusOutOfMemory;
                        return 0; // memory error.
                    }
                    p.tmp_y = p.memory as *mut u8;
                    p.tmp_u = unsafe { p.tmp_y.add((*io).mb_w as usize) };
                    p.tmp_v = unsafe { p.tmp_u.add(uv_width as usize) };
                    p.emit = Some(emit_fancy_rgb);
                    WebPInitUpsamplers();
                }
            }
        } else {
            p.emit = Some(emit_yuv);
        }
        if is_alpha {
            // need transparency output
            p.emit_alpha = Some(
                if colorspace == WebpCspMode::MODE_RGBA_4444
                    || colorspace == WebpCspMode::MODE_rgbA_4444
                {
                    emit_alpha_rgba4444
                } else if is_rgb {
                    emit_alpha_rgb
                } else {
                    emit_alpha_yuv
                },
            );
            if is_rgb {
                unsafe { WebPInitAlphaProcessing() };
            }
        }
    }

    1
}

//------------------------------------------------------------------------------

/// Default `VP8Io::put` hook dispatching into `p.emit` and optional `p.emit_alpha`.
///
/// # Safety
///
/// `io` must be non-null, aligned, and valid for reads of an initialized `VP8Io`
/// without concurrent mutation of the struct for this call. `(*io).opaque` must
/// be a non-null, aligned pointer to an initialized `WebPDecParams` configured by
/// `custom_setup`, disjoint from `*io` and exclusively accessible for this call.
/// When `(*io).mb_w > 0 && (*io).mb_h > 0`, `p.emit` must be `Some` and the
/// `# Safety` preconditions of `OutputFunc` (and `OutputAlphaFunc` when
/// `p.emit_alpha` is `Some`) must hold for the band described by `*io`.
#[must_use]
unsafe extern "C" fn custom_put(io: *const VP8Io) -> c_int {
    // SAFETY: `io` is non-null, aligned, initialized, and readable for this call per `# Safety`.
    let io = unsafe { &*io };
    // SAFETY: `io.opaque` points to an initialized, aligned, exclusively accessible
    // `WebPDecParams` disjoint from `*io` per `# Safety`.
    let p = unsafe { &mut *(io.opaque as *mut WebPDecParams) };
    let mb_w = io.mb_w;
    let mb_h = io.mb_h;
    debug_assert!((io.mb_y & 1) == 0);

    if mb_w <= 0 || mb_h <= 0 {
        return 0;
    }
    let emit = p.emit.expect("p.emit is not set");
    // SAFETY: `mb_w > 0 && mb_h > 0`; `OutputFunc` preconditions hold per `# Safety`.
    let num_lines_out = unsafe { emit(io, p) };
    if let Some(emit_alpha) = p.emit_alpha {
        // SAFETY: `mb_w > 0 && mb_h > 0`; `OutputAlphaFunc` preconditions hold per `# Safety`.
        unsafe { emit_alpha(io, p, num_lines_out) };
    }
    p.last_y += num_lines_out;
    1
}

//------------------------------------------------------------------------------

unsafe extern "C" fn custom_teardown(io: *const VP8Io) {
    let p = unsafe { &mut *((*io).opaque as *mut WebPDecParams) };
    WebPSafeFree(p.memory as *mut c_void);
    p.memory = ptr::null_mut();
}

//------------------------------------------------------------------------------
// Main entry point

/// Initializes VP8Io with custom setup, io and teardown functions. The default
/// hooks will use the supplied 'params' as io->opaque handle.
pub unsafe fn webp_init_custom_io(params: *mut WebPDecParams, io: *mut VP8Io) {
    unsafe {
        (*io).put = Some(custom_put);
        (*io).setup = Some(custom_setup);
        (*io).teardown = Some(custom_teardown);
        (*io).opaque = params as *mut c_void;
    }
}

//------------------------------------------------------------------------------

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use crate::dec::io_dec::webp_init_custom_io;
    use crate::dec::vp8_dec::{vp8_init_io, VP8Io};
    use crate::dec::webp_dec::webp_reset_dec_params;
    use crate::dec::webpi_dec::WebPDecParams;
    use googletest::prelude::*;
    use libc::c_void;
    use std::mem;


    #[gtest]
    fn test_web_p_init_custom_io_initializes_io_hooks() {
        let mut io = VP8Io::default();
        // vp8_init_io returns 1 on success.
        expect_eq!(vp8_init_io(&mut io), 1);

        let mut params = mem::MaybeUninit::<WebPDecParams>::uninit();
        unsafe { webp_reset_dec_params(params.as_mut_ptr()) };
        let mut params = unsafe { params.assume_init() };

        unsafe { webp_init_custom_io(&mut params, &mut io) };

        expect_true!(io.put.is_some());
        expect_true!(io.setup.is_some());
        expect_true!(io.teardown.is_some());
        expect_eq!(io.opaque as *const c_void, &params as *const _ as *const c_void);
    }
}
