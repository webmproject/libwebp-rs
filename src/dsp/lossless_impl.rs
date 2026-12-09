// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Image transforms and color space conversion methods for lossless decoder.

use crate::dec::VP8LTransform;
use crate::dsp::{
    get_vp8_cpu_info, vp8_get_alpha_index, vp8_get_alpha_value, vp8_get_argb_index,
    vp8_get_argb_value, vp8l_add_pixels, vp8l_sub_sample_size, CPUFeature, VP8LConvertFunc,
    VP8LDspInitAVX2, VP8LDspInitNEON, VP8LDspInitSSE2, VP8LDspInitSSE41, VP8LMapARGBFunc,
    VP8LMapAlphaFunc, VP8LMultipliers, VP8LPredictorAddSubFunc, VP8LPredictorFunc,
    VP8LProcessDecBlueAndRedFunc, VP8LTransformColorInverseFunc, WebPApplyAlphaMultiply,
    WebPApplyAlphaMultiply4444, WEBP_NEON_OMIT_C_CODE, WEBP_SWAP_16BIT_CSP, WEBP_USE_NEON,
    WEBP_USE_SSE2, WEBP_USE_SSE41, WORDS_BIGENDIAN,
};
use crate::generate_predictor_add;
use crate::utils::WebPUint32ToMem;
use crate::webp::decode::WebpCspMode;
use crate::webp::format_constants::{VP8LImageTransformType, ARGB_BLACK};
use crate::webp_dsp_init_func;
use libc::{c_int, memcpy, memmove, size_t};
use std::{mem, ptr};

//------------------------------------------------------------------------------
// Image transforms.

#[inline(always)]
fn average2(a0: u32, a1: u32) -> u32 {
    (((a0 ^ a1) & 0xfefefefe) >> 1) + (a0 & a1)
}

#[inline(always)]
fn average3(a0: u32, a1: u32, a2: u32) -> u32 {
    average2(average2(a0, a2), a1)
}

#[inline(always)]
fn average4(a0: u32, a1: u32, a2: u32, a3: u32) -> u32 {
    average2(average2(a0, a1), average2(a2, a3))
}

#[inline(always)]
fn clip255(a: u32) -> u32 {
    if a < 256 {
        a
    } else {
        // return 0, when a is a negative integer.
        // return 255, when a is positive.
        (!a) >> 24
    }
}

#[inline(always)]
fn add_subtract_component_full(a: c_int, b: c_int, c: c_int) -> c_int {
    clip255((a + b - c) as u32) as c_int
}

#[inline(always)]
fn clamped_add_subtract_full(c0: u32, c1: u32, c2: u32) -> u32 {
    let a =
        add_subtract_component_full((c0 >> 24) as c_int, (c1 >> 24) as c_int, (c2 >> 24) as c_int);
    let r = add_subtract_component_full(
        ((c0 >> 16) & 0xff) as c_int,
        ((c1 >> 16) & 0xff) as c_int,
        ((c2 >> 16) & 0xff) as c_int,
    );
    let g = add_subtract_component_full(
        ((c0 >> 8) & 0xff) as c_int,
        ((c1 >> 8) & 0xff) as c_int,
        ((c2 >> 8) & 0xff) as c_int,
    );
    let b = add_subtract_component_full(
        (c0 & 0xff) as c_int,
        (c1 & 0xff) as c_int,
        (c2 & 0xff) as c_int,
    );
    ((a as u32) << 24) | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

#[inline(always)]
fn add_subtract_component_half(a: c_int, b: c_int) -> c_int {
    clip255((a + (a - b) / 2) as u32) as c_int
}

#[inline(always)]
fn clamped_add_subtract_half(c0: u32, c1: u32, c2: u32) -> u32 {
    let ave = average2(c0, c1);
    let a = add_subtract_component_half((ave >> 24) as c_int, (c2 >> 24) as c_int);
    let r =
        add_subtract_component_half(((ave >> 16) & 0xff) as c_int, ((c2 >> 16) & 0xff) as c_int);
    let g = add_subtract_component_half(((ave >> 8) & 0xff) as c_int, ((c2 >> 8) & 0xff) as c_int);
    let b = add_subtract_component_half((ave & 0xff) as c_int, (c2 & 0xff) as c_int);
    ((a as u32) << 24) | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

/*
// gcc <= 4.9 on ARM generates incorrect code in Select() when Sub3() is
// inlined.
#if defined(__arm__) && defined(__GNUC__) && LOCAL_GCC_VERSION <= 0x409
# define LOCAL_INLINE __attribute__ ((noinline))
#else
# define LOCAL_INLINE WEBP_INLINE
#endif
*/

#[inline(always)]
fn sub3(a: c_int, b: c_int, c: c_int) -> c_int {
    let pb = b - c;
    let pa = a - c;
    pb.abs() - pa.abs()
}

#[inline(always)]
fn select(a: u32, b: u32, c: u32) -> u32 {
    let pa_minus_pb = sub3((a >> 24) as c_int, (b >> 24) as c_int, (c >> 24) as c_int)
        + sub3(
            ((a >> 16) & 0xff) as c_int,
            ((b >> 16) & 0xff) as c_int,
            ((c >> 16) & 0xff) as c_int,
        )
        + sub3(((a >> 8) & 0xff) as c_int, ((b >> 8) & 0xff) as c_int, ((c >> 8) & 0xff) as c_int)
        + sub3((a & 0xff) as c_int, (b & 0xff) as c_int, (c & 0xff) as c_int);
    if pa_minus_pb <= 0 {
        a
    } else {
        b
    }
}

//------------------------------------------------------------------------------
// Predictors

unsafe fn vp8l_predictor0_rust(_left: *const u32, _top: *const u32) -> u32 {
    ARGB_BLACK
}

unsafe fn vp8l_predictor1_rust(left: *const u32, _top: *const u32) -> u32 {
    unsafe { *left }
}

pub unsafe fn vp8l_predictor2_rust(_left: *const u32, top: *const u32) -> u32 {
    unsafe { *top }
}

pub unsafe fn vp8l_predictor3_rust(_left: *const u32, top: *const u32) -> u32 {
    unsafe { *top.add(1) }
}

pub unsafe fn vp8l_predictor4_rust(_left: *const u32, top: *const u32) -> u32 {
    unsafe { *top.offset(-1) }
}

pub unsafe fn vp8l_predictor5_rust(left: *const u32, top: *const u32) -> u32 {
    unsafe { average3(*left, *top, *top.add(1)) }
}

pub unsafe fn vp8l_predictor6_rust(left: *const u32, top: *const u32) -> u32 {
    unsafe { average2(*left, *top.offset(-1)) }
}

pub unsafe fn vp8l_predictor7_rust(left: *const u32, top: *const u32) -> u32 {
    unsafe { average2(*left, *top) }
}

pub unsafe fn vp8l_predictor8_rust(_left: *const u32, top: *const u32) -> u32 {
    unsafe { average2(*top.offset(-1), *top) }
}

pub unsafe fn vp8l_predictor9_rust(_left: *const u32, top: *const u32) -> u32 {
    unsafe { average2(*top, *top.add(1)) }
}

pub unsafe fn vp8l_predictor10_rust(left: *const u32, top: *const u32) -> u32 {
    unsafe { average4(*left, *top.offset(-1), *top, *top.add(1)) }
}

pub unsafe fn vp8l_predictor11_rust(left: *const u32, top: *const u32) -> u32 {
    unsafe { select(*top, *left, *top.offset(-1)) }
}

pub unsafe fn vp8l_predictor12_rust(left: *const u32, top: *const u32) -> u32 {
    unsafe { clamped_add_subtract_full(*left, *top, *top.offset(-1)) }
}

pub unsafe fn vp8l_predictor13_rust(left: *const u32, top: *const u32) -> u32 {
    unsafe { clamped_add_subtract_half(*left, *top, *top.offset(-1)) }
}

unsafe fn predictor_add0_rust(
    in_: *const u32,
    _upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        for x in 0..num_pixels as usize {
            *out.add(x) = vp8l_add_pixels(*in_.add(x), ARGB_BLACK);
        }
    }
}

unsafe fn predictor_add1_rust(
    in_: *const u32,
    _upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut left = *out.offset(-1);
        for i in 0..num_pixels as usize {
            left = vp8l_add_pixels(*in_.add(i), left);
            *out.add(i) = left;
        }
    }
}

generate_predictor_add!(vp8l_predictor2_rust, predictor_add2_rust);
generate_predictor_add!(vp8l_predictor3_rust, predictor_add3_rust);
generate_predictor_add!(vp8l_predictor4_rust, predictor_add4_rust);
generate_predictor_add!(vp8l_predictor5_rust, predictor_add5_rust);
generate_predictor_add!(vp8l_predictor6_rust, predictor_add6_rust);
generate_predictor_add!(vp8l_predictor7_rust, predictor_add7_rust);
generate_predictor_add!(vp8l_predictor8_rust, predictor_add8_rust);
generate_predictor_add!(vp8l_predictor9_rust, predictor_add9_rust);
generate_predictor_add!(vp8l_predictor10_rust, predictor_add10_rust);
generate_predictor_add!(vp8l_predictor11_rust, predictor_add11_rust);
generate_predictor_add!(vp8l_predictor12_rust, predictor_add12_rust);
generate_predictor_add!(vp8l_predictor13_rust, predictor_add13_rust);

//------------------------------------------------------------------------------

/// Inverse prediction.
unsafe fn predictor_inverse_transform_rust(
    transform: *const VP8LTransform,
    mut y_start: c_int,
    y_end: c_int,
    mut in_: *const u32,
    mut out: *mut u32,
) {
    unsafe {
        let width = (*transform).xsize;
        if y_start == 0 {
            // First Row follows the L (mode=1) mode.
            predictor_add0_rust(in_, ptr::null(), 1, out);
            predictor_add1_rust(in_.add(1), ptr::null(), width - 1, out.add(1));
            in_ = in_.add(width as usize);
            out = out.add(width as usize);
            y_start += 1;
        }

        let tile_width = 1 << (*transform).bits;
        let mask = tile_width - 1;
        let tiles_per_row = vp8l_sub_sample_size(width as u32, (*transform).bits as u32) as c_int;
        let mut pred_mode_base =
            (*transform).data.offset(((y_start >> (*transform).bits) * tiles_per_row) as isize);

        for y in y_start..y_end {
            let mut pred_mode_src = pred_mode_base;
            let mut x = 1;
            // First pixel follows the T (mode=2) mode.
            predictor_add2_rust(in_, out.offset(-(width as isize)), 1, out);
            // .. the rest:
            while x < width {
                let pred_func = VP8LPredictorsAdd[((*pred_mode_src) >> 8) as usize & 0xf]
                    .expect("VP8LPredictorsAdd not uninitialized");
                pred_mode_src = pred_mode_src.add(1);
                let x_end = ((x & !mask) + tile_width).min(width);
                pred_func(
                    in_.add(x as usize),
                    out.offset(x as isize - width as isize),
                    x_end - x,
                    out.add(x as usize),
                );
                x = x_end;
            }
            in_ = in_.add(width as usize);
            out = out.add(width as usize);
            if ((y + 1) & mask) == 0 {
                // Use the same mask, since tiles are squares.
                pred_mode_base = pred_mode_base.add(tiles_per_row as usize);
            }
        }
    }
}

/// Add green to blue and red channels (i.e. perform the inverse transform of
/// 'subtract green').
pub(crate) unsafe fn vp8l_add_green_to_blue_and_red_rust(
    src: *const u32,
    num_pixels: c_int,
    dst: *mut u32,
) {
    unsafe {
        for i in 0..num_pixels as usize {
            let argb = *src.add(i);
            let green = (argb >> 8) & 0xff;
            let mut red_blue = argb & 0x00ff00ff;
            red_blue = red_blue.wrapping_add((green << 16) | green);
            red_blue &= 0x00ff00ff;
            *dst.add(i) = (argb & 0xff00ff00) | red_blue;
        }
    }
}

#[inline(always)]
fn color_transform_delta(color_pred: i8, color: i8) -> c_int {
    ((color_pred as c_int * color as c_int) >> 5)
}

#[inline(always)]
fn color_code_to_multipliers(color_code: u32, m: &mut VP8LMultipliers) {
    m.green_to_red = ((color_code >> 0) & 0xff) as u8;
    m.green_to_blue = ((color_code >> 8) & 0xff) as u8;
    m.red_to_blue = ((color_code >> 16) & 0xff) as u8;
}

/// Expose some Rust-only fallback functions
pub(crate) unsafe fn vp8l_transform_color_inverse_rust(
    m: *const VP8LMultipliers,
    src: *const u32,
    num_pixels: c_int,
    dst: *mut u32,
) {
    unsafe {
        for i in 0..num_pixels as usize {
            let argb = *src.add(i);
            let green = (argb >> 8) as i8;
            let red = argb >> 16;
            let mut new_red = (red & 0xff) as i32;
            let mut new_blue = (argb & 0xff) as i32;
            new_red = new_red.wrapping_add(color_transform_delta((*m).green_to_red as i8, green));
            new_red &= 0xff;
            new_blue =
                new_blue.wrapping_add(color_transform_delta((*m).green_to_blue as i8, green));
            new_blue =
                new_blue.wrapping_add(color_transform_delta((*m).red_to_blue as i8, new_red as i8));
            new_blue &= 0xff;
            *dst.add(i) = (argb & 0xff00ff00) | ((new_red as u32) << 16) | (new_blue as u32);
        }
    }
}

/// Color space inverse transform.
unsafe fn color_space_inverse_transform_rust(
    transform: *const VP8LTransform,
    y_start: c_int,
    y_end: c_int,
    mut src: *const u32,
    mut dst: *mut u32,
) {
    unsafe {
        let width = (*transform).xsize;
        let tile_width = 1 << (*transform).bits;
        let mask = tile_width - 1;
        let safe_width = width & !mask;
        let remaining_width = width - safe_width;
        let tiles_per_row = vp8l_sub_sample_size(width as u32, (*transform).bits as u32) as c_int;
        let mut pred_row =
            (*transform).data.offset(((y_start >> (*transform).bits) * tiles_per_row) as isize);

        for y in y_start..y_end {
            let mut pred = pred_row;
            let mut m = VP8LMultipliers { green_to_red: 0, green_to_blue: 0, red_to_blue: 0 };
            let src_safe_end = src.add(safe_width as usize);
            let src_end = src.add(width as usize);
            while src < src_safe_end {
                color_code_to_multipliers(*pred, &mut m);
                pred = pred.add(1);
                VP8LTransformColorInverse.expect("VP8LTransformColorInverse not set")(
                    &m, src, tile_width, dst,
                );
                src = src.add(tile_width as usize);
                dst = dst.add(tile_width as usize);
            }
            if src < src_end {
                // Left-overs using Rust-version
                color_code_to_multipliers(*pred, &mut m);
                pred = pred.add(1);
                VP8LTransformColorInverse.expect("VP8LTransformColorInverse not set")(
                    &m,
                    src,
                    remaining_width,
                    dst,
                );
                src = src.add(remaining_width as usize);
                dst = dst.add(remaining_width as usize);
            }
            if ((y + 1) & mask) == 0 {
                pred_row = pred_row.add(tiles_per_row as usize);
            }
        }
    }
}

/// Separate out pixels packed together using pixel-bundling.
/// We define two methods for ARGB data (uint32_t) and alpha-only data (uint8_t).
macro_rules! color_index_inverse {
  ($func_name:ident, $f_name:ident, $vis:vis, $type:ty, $fallback:ident, $get_index:path, $get_value:path) => {
    $vis unsafe fn $f_name(
            mut src: *const $type,
            color_map: *const u32,
            mut dst: *mut $type,
            y_start: c_int,
            y_end: c_int,
            width: c_int,
        ) {
            unsafe {
                for _y in y_start..y_end {
                    for _x in 0..width {
                        *dst = $get_value(*color_map.add($get_index(*src) as usize));
                        src = src.add(1);
                        dst = dst.add(1);
                    }
                }
            }
        }

        $vis unsafe fn $func_name(
            transform: *const VP8LTransform,
            y_start: c_int,
            y_end: c_int,
            mut src: *const $type,
            mut dst: *mut $type,
        ) {
            unsafe {
                let bits_per_pixel = 8 >> (*transform).bits;
                let width = (*transform).xsize;
                let color_map = (*transform).data;

                if bits_per_pixel < 8 {
                    let pixels_per_byte = 1 << (*transform).bits;
                    let bit_mask = (1 << bits_per_pixel) - 1;

                    for _y in y_start..y_end {
                        let mut x = 0;
                        while x + pixels_per_byte <= width {
                            let mut packed = $get_index(*src) as u32;
                            src = src.add(1);
                            match bits_per_pixel {
                                1 => {
                                    *dst = $get_value(*color_map.add((packed & 1) as usize));
                                    dst = dst.add(1);
                                    packed >>= 1;
                                    *dst = $get_value(*color_map.add((packed & 1) as usize));
                                    dst = dst.add(1);
                                    packed >>= 1;
                                    *dst = $get_value(*color_map.add((packed & 1) as usize));
                                    dst = dst.add(1);
                                    packed >>= 1;
                                    *dst = $get_value(*color_map.add((packed & 1) as usize));
                                    dst = dst.add(1);
                                    packed >>= 1;
                                    *dst = $get_value(*color_map.add((packed & 1) as usize));
                                    dst = dst.add(1);
                                    packed >>= 1;
                                    *dst = $get_value(*color_map.add((packed & 1) as usize));
                                    dst = dst.add(1);
                                    packed >>= 1;
                                    *dst = $get_value(*color_map.add((packed & 1) as usize));
                                    dst = dst.add(1);
                                    packed >>= 1;
                                    *dst = $get_value(*color_map.add((packed & 1) as usize));
                                    dst = dst.add(1);
                                }
                                2 => {
                                    *dst = $get_value(*color_map.add((packed & 3) as usize));
                                    dst = dst.add(1);
                                    packed >>= 2;
                                    *dst = $get_value(*color_map.add((packed & 3) as usize));
                                    dst = dst.add(1);
                                    packed >>= 2;
                                    *dst = $get_value(*color_map.add((packed & 3) as usize));
                                    dst = dst.add(1);
                                    packed >>= 2;
                                    *dst = $get_value(*color_map.add((packed & 3) as usize));
                                    dst = dst.add(1);
                                }
                                _ => {
                                    *dst = $get_value(*color_map.add((packed & 15) as usize));
                                    dst = dst.add(1);
                                    packed >>= 4;
                                    *dst = $get_value(*color_map.add((packed & 15) as usize));
                                    dst = dst.add(1);
                                }
                            }
                            x += pixels_per_byte;
                        }
                        if x < width {
                            let mut packed = $get_index(*src) as u32;
                            src = src.add(1);
                            while x < width {
                                *dst = $get_value(*color_map.add((packed & bit_mask) as usize));
                                dst = dst.add(1);
                                packed >>= bits_per_pixel;
                                x += 1;
                            }
                        }
                    }
                } else {
                    $fallback.expect("$fallback must be set")(src, color_map, dst, y_start, y_end, width);
                }
            }
        }
  };
}

color_index_inverse!(
    color_index_inverse_transform_rust,
    map_argb_rust,
    /* static -> empty */,
    u32,
    VP8LMapColor32b,
    vp8_get_argb_index,
    vp8_get_argb_value
);

/// Similar to the static method ColorIndexInverseTransform() that is part of
/// lossless.c, but used only for alpha decoding. It takes u8 (rather than
/// u32) arguments for 'src' and 'dst'.
color_index_inverse!(
    vp8l_color_index_inverse_transform_alpha,
    map_alpha_rust,
    pub(crate),
    u8,
    VP8LMapColor8b,
    vp8_get_alpha_index,
    vp8_get_alpha_value
);

/// Performs inverse transform of data given transform information, start and end
/// rows. Transform will be applied to rows [row_start, row_end[.
/// The *in and *out pointers refer to source and destination data respectively
/// corresponding to the intermediate row (row_start).
pub unsafe fn VP8LInverseTransform(
    transform: *const VP8LTransform,
    row_start: c_int,
    row_end: c_int,
    in_: *const u32,
    out: *mut u32,
) {
    unsafe {
        let width = (*transform).xsize;
        debug_assert!(row_start < row_end);
        debug_assert!(row_end <= (*transform).ysize);
        match (*transform).type_ {
            VP8LImageTransformType::SubtractGreenTransform => {
                VP8LAddGreenToBlueAndRed.expect("VP8LAddGreenToBlueAndRed not set")(
                    in_,
                    (row_end - row_start) * width,
                    out,
                );
            }
            VP8LImageTransformType::PredictorTransform => {
                predictor_inverse_transform_rust(transform, row_start, row_end, in_, out);
                if row_end != (*transform).ysize {
                    // The last predicted row in this iteration will be the top-pred row
                    // for the first row in next iteration.
                    memcpy(
                        out.offset(-width as isize).cast(),
                        out.offset((row_end - row_start - 1) as isize * width as isize).cast(),
                        width as size_t * mem::size_of::<u32>(),
                    );
                }
            }
            VP8LImageTransformType::CrossColorTransform => {
                color_space_inverse_transform_rust(transform, row_start, row_end, in_, out);
            }
            VP8LImageTransformType::ColorIndexingTransform => {
                if in_ == out && (*transform).bits > 0 {
                    // Move packed pixels to the end of unpacked region, so that unpacking
                    // can occur seamlessly.
                    // Also, note that this is the only transform that applies on
                    // the effective width of VP8LSubSampleSize(xsize, bits). All other
                    // transforms work on effective width of 'xsize'.
                    let out_stride = (row_end - row_start) * width;
                    let in_stride = (row_end - row_start)
                        * vp8l_sub_sample_size((*transform).xsize as u32, (*transform).bits as u32)
                            as c_int;
                    let src = out.offset((out_stride - in_stride) as isize);
                    memmove(src.cast(), out.cast(), in_stride as size_t * mem::size_of::<u32>());
                    color_index_inverse_transform_rust(transform, row_start, row_end, src, out);
                } else {
                    color_index_inverse_transform_rust(transform, row_start, row_end, in_, out);
                }
            }
        }
    }
}

//------------------------------------------------------------------------------
// Color space conversion.

fn is_big_endian() -> bool {
    WORDS_BIGENDIAN
}

pub(crate) unsafe fn vp8l_convert_bgra_to_rgb_rust(
    src: *const u32, // WEBP_RESTRICT
    num_pixels: c_int,
    dst: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        for i in 0..num_pixels as usize {
            let argb = *src.add(i);
            let d = dst.add(i * 3);
            *d = ((argb >> 16) & 0xff) as u8;
            *d.add(1) = ((argb >> 8) & 0xff) as u8;
            *d.add(2) = ((argb >> 0) & 0xff) as u8;
        }
    }
}

pub(crate) unsafe fn vp8l_convert_bgra_to_rgba_rust(
    src: *const u32, // WEBP_RESTRICT
    num_pixels: c_int,
    dst: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        for i in 0..num_pixels as usize {
            let argb = *src.add(i);
            let d = dst.add(i * 4);
            *d = ((argb >> 16) & 0xff) as u8;
            *d.add(1) = ((argb >> 8) & 0xff) as u8;
            *d.add(2) = ((argb >> 0) & 0xff) as u8;
            *d.add(3) = ((argb >> 24) & 0xff) as u8;
        }
    }
}

pub(crate) unsafe fn vp8l_convert_bgra_to_rgba4444_rust(
    src: *const u32, // WEBP_RESTRICT
    num_pixels: c_int,
    dst: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        for i in 0..num_pixels as usize {
            let argb = *src.add(i);
            let rg = (((argb >> 16) & 0xf0) | ((argb >> 12) & 0xf)) as u8;
            let ba = (((argb >> 0) & 0xf0) | ((argb >> 28) & 0xf)) as u8;
            let d = dst.add(i * 2);
            if WEBP_SWAP_16BIT_CSP {
                *d = ba;
                *d.add(1) = rg;
            } else {
                *d = rg;
                *d.add(1) = ba;
            }
        }
    }
}

pub(crate) unsafe fn vp8l_convert_bgra_to_rgb565_rust(
    src: *const u32, // WEBP_RESTRICT
    num_pixels: c_int,
    dst: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        for i in 0..num_pixels as usize {
            let argb = *src.add(i);
            let rg = (((argb >> 16) & 0xf8) | ((argb >> 13) & 0x7)) as u8;
            let gb = (((argb >> 5) & 0xe0) | ((argb >> 3) & 0x1f)) as u8;
            let d = dst.add(i * 2);
            if WEBP_SWAP_16BIT_CSP {
                *d = gb;
                *d.add(1) = rg;
            } else {
                *d = rg;
                *d.add(1) = gb;
            }
        }
    }
}

pub(crate) unsafe fn vp8l_convert_bgra_to_bgr_rust(
    src: *const u32, // WEBP_RESTRICT
    num_pixels: c_int,
    dst: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        for i in 0..num_pixels as usize {
            let argb = *src.add(i);
            let d = dst.add(i * 3);
            *d = ((argb >> 0) & 0xff) as u8;
            *d.add(1) = ((argb >> 8) & 0xff) as u8;
            *d.add(2) = ((argb >> 16) & 0xff) as u8;
        }
    }
}

unsafe fn copy_or_swap(
    src: *const u32, // WEBP_RESTRICT
    num_pixels: c_int,
    dst: *mut u8, // WEBP_RESTRICT
    swap_on_big_endian: c_int,
) {
    unsafe {
        if is_big_endian() == (swap_on_big_endian != 0) {
            for i in 0..num_pixels as usize {
                let argb = *src.add(i);
                WebPUint32ToMem(dst.add(i * mem::size_of::<u32>()), argb.swap_bytes());
            }
        } else {
            memcpy(dst.cast(), src.cast(), num_pixels as size_t * mem::size_of::<u32>());
        }
    }
}

/// Converts from BGRA to other color spaces.
pub unsafe fn VP8LConvertFromBGRA(
    in_data: *const u32,
    num_pixels: c_int,
    out_colorspace: WebpCspMode,
    rgba: *mut u8,
) {
    unsafe {
        match out_colorspace {
            WebpCspMode::MODE_RGB => {
                VP8LConvertBGRAToRGB.expect("VP8LConvertBGRAToRGB not set")(
                    in_data, num_pixels, rgba,
                );
            }
            WebpCspMode::MODE_RGBA => {
                VP8LConvertBGRAToRGBA.expect("VP8LConvertBGRAToRGBA not set")(
                    in_data, num_pixels, rgba,
                );
            }
            WebpCspMode::MODE_rgbA => {
                VP8LConvertBGRAToRGBA.expect("VP8LConvertBGRAToRGBA not set")(
                    in_data, num_pixels, rgba,
                );
                WebPApplyAlphaMultiply.expect("WebPApplyAlphaMultiply not set")(
                    rgba, 0, num_pixels, 1, 0,
                );
            }
            WebpCspMode::MODE_BGR => {
                VP8LConvertBGRAToBGR.expect("VP8LConvertBGRAToBGR not set")(
                    in_data, num_pixels, rgba,
                );
            }
            WebpCspMode::MODE_BGRA => {
                copy_or_swap(in_data, num_pixels, rgba, 1);
            }
            WebpCspMode::MODE_bgrA => {
                copy_or_swap(in_data, num_pixels, rgba, 1);
                WebPApplyAlphaMultiply.expect("WebPApplyAlphaMultiply not set")(
                    rgba, 0, num_pixels, 1, 0,
                );
            }
            WebpCspMode::MODE_ARGB => {
                copy_or_swap(in_data, num_pixels, rgba, 0);
            }
            WebpCspMode::MODE_Argb => {
                copy_or_swap(in_data, num_pixels, rgba, 0);
                WebPApplyAlphaMultiply.expect("WebPApplyAlphaMultiply not set")(
                    rgba, 1, num_pixels, 1, 0,
                );
            }
            WebpCspMode::MODE_RGBA_4444 => {
                VP8LConvertBGRAToRGBA4444.expect("VP8LConvertBGRAToRGBA4444 not set")(
                    in_data, num_pixels, rgba,
                );
            }
            WebpCspMode::MODE_rgbA_4444 => {
                VP8LConvertBGRAToRGBA4444.expect("VP8LConvertBGRAToRGBA4444 not set")(
                    in_data, num_pixels, rgba,
                );
                WebPApplyAlphaMultiply4444.expect("WebPApplyAlphaMultiply4444 not set")(
                    rgba, num_pixels, 1, 0,
                );
            }
            WebpCspMode::MODE_RGB_565 => {
                VP8LConvertBGRAToRGB565.expect("VP8LConvertBGRAToRGB565 not set")(
                    in_data, num_pixels, rgba,
                );
            }
            WebpCspMode::MODE_YUV | WebpCspMode::MODE_YUVA | WebpCspMode::MODE_LAST => {
                panic!("Unsupported output colorspace: {:?}", out_colorspace);
            }
        }
    }
}

//------------------------------------------------------------------------------

pub static mut VP8LAddGreenToBlueAndRed: VP8LProcessDecBlueAndRedFunc = None;
pub static mut VP8LAddGreenToBlueAndRed_SSE: VP8LProcessDecBlueAndRedFunc = None;

pub static mut VP8LPredictorsAdd: [VP8LPredictorAddSubFunc; 16] = [None; 16];
pub static mut VP8LPredictorsAdd_SSE: [VP8LPredictorAddSubFunc; 16] = [None; 16];

pub static mut VP8LPredictors: [VP8LPredictorFunc; 16] = [None; 16];

/// exposed plain-C implementations
pub static mut VP8LPredictorsAdd_C: [VP8LPredictorAddSubFunc; 16] = [None; 16];

pub static mut VP8LTransformColorInverse: VP8LTransformColorInverseFunc = None;
pub static mut VP8LTransformColorInverse_SSE: VP8LTransformColorInverseFunc = None;

pub static mut VP8LConvertBGRAToRGB: VP8LConvertFunc = None;
pub static mut VP8LConvertBGRAToRGB_SSE: VP8LConvertFunc = None;
pub static mut VP8LConvertBGRAToRGBA: VP8LConvertFunc = None;
pub static mut VP8LConvertBGRAToRGBA_SSE: VP8LConvertFunc = None;
pub static mut VP8LConvertBGRAToRGBA4444: VP8LConvertFunc = None;
pub static mut VP8LConvertBGRAToRGB565: VP8LConvertFunc = None;
pub static mut VP8LConvertBGRAToBGR: VP8LConvertFunc = None;
pub static mut VP8LConvertBGRAToBGR_SSE: VP8LConvertFunc = None;

pub static mut VP8LMapColor32b: VP8LMapARGBFunc = None;
pub static mut VP8LMapColor8b: VP8LMapAlphaFunc = None;

/// Must be called before calling any of the above methods.
pub unsafe fn VP8LDspInit() {
    vp8l_dsp_init();
}

webp_dsp_init_func!(vp8l_dsp_init, {
    {
        let vp8l_predictors: &mut [crate::dsp::VP8LPredictorFunc] =
            unsafe { &mut *&raw mut VP8LPredictors };
        vp8l_predictors[0] = Some(vp8l_predictor0_rust);
        vp8l_predictors[1] = Some(vp8l_predictor1_rust);
        vp8l_predictors[2] = Some(vp8l_predictor2_rust);
        vp8l_predictors[3] = Some(vp8l_predictor3_rust);
        vp8l_predictors[4] = Some(vp8l_predictor4_rust);
        vp8l_predictors[5] = Some(vp8l_predictor5_rust);
        vp8l_predictors[6] = Some(vp8l_predictor6_rust);
        vp8l_predictors[7] = Some(vp8l_predictor7_rust);
        vp8l_predictors[8] = Some(vp8l_predictor8_rust);
        vp8l_predictors[9] = Some(vp8l_predictor9_rust);
        vp8l_predictors[10] = Some(vp8l_predictor10_rust);
        vp8l_predictors[11] = Some(vp8l_predictor11_rust);
        vp8l_predictors[12] = Some(vp8l_predictor12_rust);
        vp8l_predictors[13] = Some(vp8l_predictor13_rust);
        vp8l_predictors[14] = Some(vp8l_predictor0_rust); /* <- padding security sentinels */
        vp8l_predictors[15] = Some(vp8l_predictor0_rust);
    }

    {
        let vp8l_predictors_add: &mut [crate::dsp::VP8LPredictorAddSubFunc] =
            unsafe { &mut *&raw mut VP8LPredictorsAdd };
        vp8l_predictors_add[0] = Some(predictor_add0_rust);
        vp8l_predictors_add[1] = Some(predictor_add1_rust);
        vp8l_predictors_add[2] = Some(predictor_add2_rust);
        vp8l_predictors_add[3] = Some(predictor_add3_rust);
        vp8l_predictors_add[4] = Some(predictor_add4_rust);
        vp8l_predictors_add[5] = Some(predictor_add5_rust);
        vp8l_predictors_add[6] = Some(predictor_add6_rust);
        vp8l_predictors_add[7] = Some(predictor_add7_rust);
        vp8l_predictors_add[8] = Some(predictor_add8_rust);
        vp8l_predictors_add[9] = Some(predictor_add9_rust);
        vp8l_predictors_add[10] = Some(predictor_add10_rust);
        vp8l_predictors_add[11] = Some(predictor_add11_rust);
        vp8l_predictors_add[12] = Some(predictor_add12_rust);
        vp8l_predictors_add[13] = Some(predictor_add13_rust);
        vp8l_predictors_add[14] = Some(predictor_add0_rust); /* <- padding security sentinels */
        vp8l_predictors_add[15] = Some(predictor_add0_rust);
    }

    {
        let vp8l_predictors_add_c: &mut [crate::dsp::VP8LPredictorAddSubFunc] =
            unsafe { &mut *&raw mut VP8LPredictorsAdd_C };
        vp8l_predictors_add_c[0] = Some(predictor_add0_rust);
        vp8l_predictors_add_c[1] = Some(predictor_add1_rust);
        vp8l_predictors_add_c[2] = Some(predictor_add2_rust);
        vp8l_predictors_add_c[3] = Some(predictor_add3_rust);
        vp8l_predictors_add_c[4] = Some(predictor_add4_rust);
        vp8l_predictors_add_c[5] = Some(predictor_add5_rust);
        vp8l_predictors_add_c[6] = Some(predictor_add6_rust);
        vp8l_predictors_add_c[7] = Some(predictor_add7_rust);
        vp8l_predictors_add_c[8] = Some(predictor_add8_rust);
        vp8l_predictors_add_c[9] = Some(predictor_add9_rust);
        vp8l_predictors_add_c[10] = Some(predictor_add10_rust);
        vp8l_predictors_add_c[11] = Some(predictor_add11_rust);
        vp8l_predictors_add_c[12] = Some(predictor_add12_rust);
        vp8l_predictors_add_c[13] = Some(predictor_add13_rust);
        vp8l_predictors_add_c[14] = Some(predictor_add0_rust); /* <- padding security sentinels */
        vp8l_predictors_add_c[15] = Some(predictor_add0_rust);
    }

    unsafe {
        if !WEBP_NEON_OMIT_C_CODE {
            VP8LAddGreenToBlueAndRed = Some(vp8l_add_green_to_blue_and_red_rust);
            VP8LTransformColorInverse = Some(vp8l_transform_color_inverse_rust);
            VP8LConvertBGRAToRGBA = Some(vp8l_convert_bgra_to_rgba_rust);
            VP8LConvertBGRAToRGB = Some(vp8l_convert_bgra_to_rgb_rust);
            VP8LConvertBGRAToBGR = Some(vp8l_convert_bgra_to_bgr_rust);
        }

        VP8LConvertBGRAToRGBA4444 = Some(vp8l_convert_bgra_to_rgba4444_rust);
        VP8LConvertBGRAToRGB565 = Some(vp8l_convert_bgra_to_rgb565_rust);

        VP8LMapColor32b = Some(map_argb_rust);
        VP8LMapColor8b = Some(map_alpha_rust);

        // If defined, use CPUInfo() to overwrite some pointers with faster versions.
        let vp8_cpu_info = get_vp8_cpu_info();
        if let Some(cpu_info) = vp8_cpu_info {
            if WEBP_USE_SSE2 {
                if cpu_info(CPUFeature::Sse2) != 0 {
                    VP8LDspInitSSE2();
                    if WEBP_USE_SSE41 {
                        if cpu_info(CPUFeature::Sse4_1) != 0 {
                            VP8LDspInitSSE41();
                            if cpu_info(CPUFeature::Avx2) != 0 {
                                VP8LDspInitAVX2();
                            }
                        }
                    }
                }
            }
        }

        if WEBP_USE_NEON {
            if WEBP_NEON_OMIT_C_CODE
                || vp8_cpu_info.map_or(false, |cpu_info| cpu_info(CPUFeature::Neon) != 0)
            {
                VP8LDspInitNEON();
            }
        }

        debug_assert!((&raw const VP8LAddGreenToBlueAndRed).read().is_some());
        debug_assert!((&raw const VP8LTransformColorInverse).read().is_some());
        debug_assert!((&raw const VP8LConvertBGRAToRGBA).read().is_some());
        debug_assert!((&raw const VP8LConvertBGRAToRGB).read().is_some());
        debug_assert!((&raw const VP8LConvertBGRAToBGR).read().is_some());
        debug_assert!((&raw const VP8LConvertBGRAToRGBA4444).read().is_some());
        debug_assert!((&raw const VP8LConvertBGRAToRGB565).read().is_some());
        debug_assert!((&raw const VP8LMapColor32b).read().is_some());
        debug_assert!((&raw const VP8LMapColor8b).read().is_some());
    }
});

//------------------------------------------------------------------------------
