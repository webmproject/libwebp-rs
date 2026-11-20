// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Spatial prediction using various filters

use crate::dsp::{
    CPUFeature, VP8FiltersInitNEON, VP8FiltersInitSSE2, VP8GetCPUInfo, WebPFilterFunc,
    WebPFilterType, WebPUnfilterFunc, WEBP_NEON_OMIT_C_CODE, WEBP_USE_NEON,
};
use crate::webp_dsp_init_func;
use libc::{c_int, c_void, memcpy};
use std::{mem, ptr};

//------------------------------------------------------------------------------
// Helpful functions (Rusty version of macros)

#[inline(always)]
fn dcheck(input: *const u8, out: *const u8, width: c_int, height: c_int, stride: c_int) {
    debug_assert!(!input.is_null());
    debug_assert!(!out.is_null());
    debug_assert!(input != out);
    debug_assert!(width > 0);
    debug_assert!(height > 0);
    debug_assert!(stride >= width);
}

#[inline(always)]
fn predict_line_rust(
    src: *const u8,  // WEBP_RESTRICT
    pred: *const u8, // WEBP_RESTRICT
    dst: *mut u8,    // WEBP_RESTRICT
    length: c_int,
) {
    unsafe {
        for i in 0..length {
            *dst.add(i as usize) = (*src.add(i as usize)).wrapping_sub(*pred.add(i as usize));
        }
    }
}

//------------------------------------------------------------------------------
// Horizontal filter.

#[inline(always)]
fn do_horizontal_filter_rust(
    mut input: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    mut out: *mut u8, // WEBP_RESTRICT
) {
    dcheck(input, out, width, height, stride);

    unsafe {
        let mut preds = input;

        // Leftmost pixel is the same as input for topmost scanline.
        *out = *input;
        predict_line_rust(input.add(1), preds, out.add(1), width - 1);
        preds = preds.offset(stride as isize);
        input = input.offset(stride as isize);
        out = out.offset(stride as isize);

        // Filter line-by-line.
        for _ in 1..height {
            // Leftmost pixel is predicted from above.
            predict_line_rust(input, preds.offset(-(stride as isize)), out, 1);
            predict_line_rust(input.add(1), preds, out.add(1), width - 1);
            preds = preds.offset(stride as isize);
            input = input.offset(stride as isize);
            out = out.offset(stride as isize);
        }
    }
}

//------------------------------------------------------------------------------
// Vertical filter.

#[inline(always)]
fn do_vertical_filter_rust(
    mut input: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    mut out: *mut u8, // WEBP_RESTRICT
) {
    dcheck(input, out, width, height, stride);

    unsafe {
        let mut preds = input;

        // Very first top-left pixel is copied.
        *out = *input;
        // Rest of top scan-line is left-predicted.
        predict_line_rust(input.add(1), preds, out.add(1), width - 1);
        input = input.offset(stride as isize);
        out = out.offset(stride as isize);

        // Filter line-by-line.
        for _ in 1..height {
            predict_line_rust(input, preds, out, width);
            preds = preds.offset(stride as isize);
            input = input.offset(stride as isize);
            out = out.offset(stride as isize);
        }
    }
}

//------------------------------------------------------------------------------
// Gradient filter.

#[inline(always)]
fn gradient_predictor_rust(a: u8, b: u8, c: u8) -> u8 {
    let g = a as c_int + b as c_int - c as c_int;
    // clip to 8bit
    g.clamp(0, 255) as u8
}

#[inline(always)]
fn do_gradient_filter_rust(
    mut input: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    mut out: *mut u8, // WEBP_RESTRICT
) {
    dcheck(input, out, width, height, stride);

    unsafe {
        let mut preds = input;

        // left prediction for top scan-line
        *out = *input;
        predict_line_rust(input.add(1), preds, out.add(1), width - 1);
        preds = preds.offset(stride as isize);
        input = input.offset(stride as isize);
        out = out.offset(stride as isize);

        // Filter line-by-line.
        for _ in 1..height {
            // leftmost pixel: predict from above.
            predict_line_rust(input, preds.offset(-(stride as isize)), out, 1);
            for w in 1..width as usize {
                let pred = gradient_predictor_rust(
                    *preds.offset(w as isize - 1),
                    *preds.offset(w as isize - stride as isize),
                    *preds.offset(w as isize - stride as isize - 1),
                );
                *out.add(w) = (*input.add(w)).wrapping_sub(pred);
            }
            preds = preds.offset(stride as isize);
            input = input.offset(stride as isize);
            out = out.offset(stride as isize);
        }
    }
}

//------------------------------------------------------------------------------

unsafe fn horizontal_filter_rust(
    data: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    filtered_data: *mut u8, // WEBP_RESTRICT
) {
    do_horizontal_filter_rust(data, width, height, stride, filtered_data);
}

unsafe fn vertical_filter_rust(
    data: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    filtered_data: *mut u8, // WEBP_RESTRICT
) {
    do_vertical_filter_rust(data, width, height, stride, filtered_data);
}

unsafe fn gradient_filter_rust(
    data: *const u8, // WEBP_RESTRICT
    width: c_int,
    height: c_int,
    stride: c_int,
    filtered_data: *mut u8, // WEBP_RESTRICT
) {
    do_gradient_filter_rust(data, width, height, stride, filtered_data);
}

//------------------------------------------------------------------------------

unsafe fn none_unfilter_rust(_prev: *const u8, input: *const u8, out: *mut u8, width: c_int) {
    unsafe {
        if out as *const u8 != input {
            memcpy(
                out as *mut c_void,
                input as *const c_void,
                width as usize * mem::size_of::<u8>(),
            );
        }
    }
}

unsafe fn horizontal_unfilter_rust(prev: *const u8, input: *const u8, out: *mut u8, width: c_int) {
    unsafe {
        let mut pred = if prev.is_null() { 0 } else { *prev };
        for i in 0..width {
            *out.add(i as usize) = (*input.add(i as usize)).wrapping_add(pred);
            pred = *out.add(i as usize);
        }
    }
}

unsafe fn vertical_unfilter_rust(prev: *const u8, input: *const u8, out: *mut u8, width: c_int) {
    unsafe {
        if prev.is_null() {
            horizontal_unfilter_rust(ptr::null(), input, out, width);
        } else {
            for i in 0..width {
                *out.add(i as usize) = (*prev.add(i as usize)).wrapping_add(*input.add(i as usize));
            }
        }
    }
}

unsafe fn gradient_unfilter_rust(prev: *const u8, input: *const u8, out: *mut u8, width: c_int) {
    unsafe {
        if prev.is_null() {
            horizontal_unfilter_rust(ptr::null(), input, out, width);
        } else {
            let mut top_left = *prev;
            let mut left = top_left;
            for i in 0..width {
                // need to read this first, in case prev==out
                let top = *prev.add(i as usize);
                left = (*input.add(i as usize))
                    .wrapping_add(gradient_predictor_rust(left, top, top_left));
                top_left = top;
                *out.add(i as usize) = left;
            }
        }
    }
}

//------------------------------------------------------------------------------
// Init function

/// Filter the given data using the given predictor.
/// 'in' corresponds to a 2-dimensional pixel array of size (stride * height)
/// in raster order.
/// 'stride' is number of bytes per scan line (with possible padding).
/// 'out' should be pre-allocated.
pub static mut WebPFilters: [WebPFilterFunc; WebPFilterType::Last as usize] =
    [None; WebPFilterType::Last as usize];

/// In-place reconstruct the original data from the given filtered data.
/// The reconstruction will be done for 'num_rows' rows starting from 'row'
/// (assuming rows up to 'row - 1' are already reconstructed).
pub static mut WebPUnfilters: [WebPUnfilterFunc; WebPFilterType::Last as usize] =
    [None; WebPFilterType::Last as usize];

pub unsafe fn VP8FiltersInit() {
    vp8_filters_init();
}

webp_dsp_init_func!(vp8_filters_init, {
    let webp_unfilters: &mut [WebPUnfilterFunc] = unsafe { &mut *&raw mut WebPUnfilters };
    webp_unfilters[WebPFilterType::None as usize] = Some(none_unfilter_rust);
    if !WEBP_NEON_OMIT_C_CODE {
        webp_unfilters[WebPFilterType::Horizontal as usize] = Some(horizontal_unfilter_rust);
        webp_unfilters[WebPFilterType::Vertical as usize] = Some(vertical_unfilter_rust);
    }
    webp_unfilters[WebPFilterType::Gradient as usize] = Some(gradient_unfilter_rust);

    let webp_filters: &mut [WebPFilterFunc] = unsafe { &mut *&raw mut WebPFilters };
    webp_filters[WebPFilterType::None as usize] = None;
    if !WEBP_NEON_OMIT_C_CODE {
        webp_filters[WebPFilterType::Horizontal as usize] = Some(horizontal_filter_rust);
        webp_filters[WebPFilterType::Vertical as usize] = Some(vertical_filter_rust);
        webp_filters[WebPFilterType::Gradient as usize] = Some(gradient_filter_rust);
    }

    if let Some(cpu_info_func) = unsafe { (&raw const VP8GetCPUInfo).read() } {
        #[cfg(target_feature = "sse2")]
        {
            if cpu_info_func(CPUFeature::Sse2) != 0 {
                unsafe {
                    VP8FiltersInitSSE2();
                }
            }
        }
    }

    if WEBP_USE_NEON {
        if WEBP_NEON_OMIT_C_CODE
            || unsafe { (&raw const VP8GetCPUInfo).read() }
                .map_or(false, |get_cpu_info| get_cpu_info(CPUFeature::Neon) != 0)
        {
            unsafe {
                VP8FiltersInitNEON();
            }
        }
    }

    debug_assert!(webp_unfilters[WebPFilterType::None as usize].is_some());
    debug_assert!(webp_unfilters[WebPFilterType::Horizontal as usize].is_some());
    debug_assert!(webp_unfilters[WebPFilterType::Vertical as usize].is_some());
    debug_assert!(webp_unfilters[WebPFilterType::Gradient as usize].is_some());
    debug_assert!(webp_filters[WebPFilterType::Horizontal as usize].is_some());
    debug_assert!(webp_filters[WebPFilterType::Vertical as usize].is_some());
    debug_assert!(webp_filters[WebPFilterType::Gradient as usize].is_some());
});
