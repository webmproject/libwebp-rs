// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Rescaling functions

use crate::dsp::{
    get_vp8_cpu_info, CPUFeature, WebPRescalerDspInitNEON, WebPRescalerDspInitSSE2,
    WebPRescalerExportRowFunc, WebPRescalerImportRowFunc, WEBP_NEON_OMIT_C_CODE, WEBP_USE_NEON,
    WEBP_USE_SSE2,
};
use crate::utils::{
    webp_rescaler_frac, webp_rescaler_input_done, webp_rescaler_output_done, RescalerAccumT,
    RescalerT, WebPRescaler, WEBP_RESCALER_ONE, WEBP_RESCALER_RFIX,
};
use crate::webp_dsp_init_func;
use libc::c_int;

//------------------------------------------------------------------------------
// Implementations of critical functions ImportRow / ExportRow

const ROUNDER: u64 = WEBP_RESCALER_ONE >> 1;

#[inline(always)]
fn mult_fix(x: u64, y: u32) -> u64 {
    (x.wrapping_mul(y as u64).wrapping_add(ROUNDER)) >> WEBP_RESCALER_RFIX
}

#[inline(always)]
fn mult_fix_floor(x: u32, y: u32) -> u64 {
    (x as u64 * y as u64) >> WEBP_RESCALER_RFIX
}

//------------------------------------------------------------------------------
// Row import

/// Plain-Rust implementation, as fall-back.
pub unsafe fn WebPRescalerImportRowExpand_C(
    wrk: *mut WebPRescaler, // WEBP_RESTRICT
    src: *const u8,         // WEBP_RESTRICT
) {
    unsafe {
        let x_stride = (*wrk).num_channels;
        let x_out_max = (*wrk).dst_width * (*wrk).num_channels;
        debug_assert!(!webp_rescaler_input_done(wrk));
        debug_assert!((*wrk).x_expand != 0);

        for channel in 0..x_stride {
            let mut x_in = channel;
            let mut x_out = channel;
            // simple bilinear interpolation
            let mut accum = (*wrk).x_add;
            let mut left = *src.add(x_in as usize) as RescalerT;
            let mut right = if (*wrk).src_width > 1 {
                *src.add((x_in + x_stride) as usize) as RescalerT
            } else {
                left
            };
            x_in += x_stride;
            loop {
                *(*wrk).frow.add(x_out as usize) = right
                    .wrapping_mul((*wrk).x_add as u32)
                    .wrapping_add((left.wrapping_sub(right)).wrapping_mul(accum as u32));
                x_out += x_stride;
                if x_out >= x_out_max {
                    break;
                }
                accum -= (*wrk).x_sub;
                if accum < 0 {
                    left = right;
                    x_in += x_stride;
                    debug_assert!(x_in < (*wrk).src_width * x_stride);
                    right = *src.add(x_in as usize) as RescalerT;
                    accum += (*wrk).x_add;
                }
            }
            debug_assert!((*wrk).x_sub == 0 /* <- special case for src_width=1 */ || accum == 0);
        }
    }
}

pub unsafe fn WebPRescalerImportRowShrink_C(
    wrk: *mut WebPRescaler, // WEBP_RESTRICT
    src: *const u8,         // WEBP_RESTRICT
) {
    unsafe {
        let x_stride = (*wrk).num_channels;
        let x_out_max = (*wrk).dst_width * (*wrk).num_channels;
        debug_assert!(!webp_rescaler_input_done(wrk));
        debug_assert!((*wrk).x_expand == 0);

        for channel in 0..x_stride {
            let mut x_in = channel;
            let mut x_out = channel;
            let mut sum = 0u32;
            let mut accum = 0;
            while x_out < x_out_max {
                let mut base = 0u32;
                accum += (*wrk).x_add;
                while accum > 0 {
                    accum -= (*wrk).x_sub;
                    debug_assert!(x_in < (*wrk).src_width * x_stride);
                    base = *src.add(x_in as usize) as u32;
                    sum += base;
                    x_in += x_stride;
                }
                {
                    // Emit next horizontal pixel.
                    let frac = base.wrapping_mul((-accum) as u32) as RescalerT;
                    *(*wrk).frow.add(x_out as usize) =
                        sum.wrapping_mul((*wrk).x_sub as u32).wrapping_sub(frac);
                    // fresh fractional start for next pixel
                    sum = mult_fix(frac as u64, (*wrk).fx_scale) as c_int as u32;
                }
                x_out += x_stride;
            }
            debug_assert!(accum == 0);
        }
    }
}

//------------------------------------------------------------------------------
// Row export

pub unsafe fn WebPRescalerExportRowExpand_C(wrk: *mut WebPRescaler) {
    unsafe {
        let dst = (*wrk).dst;
        let irow = (*wrk).irow;
        let x_out_max = (*wrk).dst_width * (*wrk).num_channels;
        let frow = (*wrk).frow;
        debug_assert!(!webp_rescaler_output_done(wrk));
        debug_assert!((*wrk).y_accum <= 0);
        debug_assert!((*wrk).y_expand != 0);
        debug_assert!((*wrk).y_sub != 0);
        if (*wrk).y_accum == 0 {
            for x_out in 0..x_out_max {
                let j = *frow.add(x_out as usize);
                let v = mult_fix(j as u64, (*wrk).fy_scale) as c_int;
                *dst.add(x_out as usize) = v.min(255) as u8;
            }
        } else {
            let b = webp_rescaler_frac(-(*wrk).y_accum as u32, (*wrk).y_sub as u32);
            let a = (WEBP_RESCALER_ONE - b as u64) as u32;
            for x_out in 0..x_out_max {
                let i = (a as u64)
                    .wrapping_mul(*frow.add(x_out as usize) as u64)
                    .wrapping_add((b as u64).wrapping_mul(*irow.add(x_out as usize) as u64));
                let j = ((i + ROUNDER) >> WEBP_RESCALER_RFIX) as u32;
                let v = mult_fix(j as u64, (*wrk).fy_scale) as c_int;
                *dst.add(x_out as usize) = v.min(255) as u8;
            }
        }
    }
}

macro_rules! export_row_shrink {
    ($irow_type:ty, $irow_field:ident, $wrk:expr) => {{
        let dst = (*$wrk).dst;
        let irow: *mut $irow_type = (*$wrk).$irow_field;
        let x_out_max = (*$wrk).dst_width * (*$wrk).num_channels;
        let frow = (*$wrk).frow;
        let yscale = (*$wrk).fy_scale.wrapping_mul((-(*$wrk).y_accum) as u32);
        debug_assert!(!webp_rescaler_output_done($wrk));
        debug_assert!((*$wrk).y_accum <= 0);
        debug_assert!((*$wrk).y_expand == 0);
        if yscale != 0 {
            for x_out in 0..x_out_max {
                let frac = mult_fix_floor(*frow.add(x_out as usize), yscale) as u32;
                let v = mult_fix(
                    (*irow.add(x_out as usize)).wrapping_sub(frac as $irow_type) as u64,
                    (*$wrk).fxy_scale,
                ) as c_int;
                *dst.add(x_out as usize) = if v > 255 { 255 } else { v as u8 };
                *irow.add(x_out as usize) = frac as $irow_type; // new fractional start
            }
        } else {
            for x_out in 0..x_out_max {
                let v = mult_fix(*irow.add(x_out as usize) as u64, (*$wrk).fxy_scale) as c_int;
                *dst.add(x_out as usize) = if v > 255 { 255 } else { v as u8 };
                *irow.add(x_out as usize) = 0;
            }
        }
    }};
}

pub unsafe fn WebPRescalerExportRowShrink_C(wrk: *mut WebPRescaler) {
    unsafe {
        export_row_shrink!(RescalerT, irow, wrk);
    }
}

unsafe fn rescaler_export_row_shrink64_c(wrk: *mut WebPRescaler) {
    unsafe {
        export_row_shrink!(RescalerAccumT, irow64, wrk);
    }
}

//------------------------------------------------------------------------------
// Main entry calls

/// Main entry calls:
pub unsafe fn WebPRescalerImportRow(
    wrk: *mut WebPRescaler, // WEBP_RESTRICT
    src: *const u8,         // WEBP_RESTRICT
) {
    unsafe {
        debug_assert!(!webp_rescaler_input_done(wrk));
        if (*wrk).x_expand == 0 {
            WebPRescalerImportRowShrink.expect("WebPRescalerImportRowShrink not set")(wrk, src);
        } else {
            WebPRescalerImportRowExpand.expect("WebPRescalerImportRowExpand not set")(wrk, src);
        }
    }
}

/// Export one row (starting at x_out position) from rescaler.
pub unsafe fn WebPRescalerExportRow(wrk: *mut WebPRescaler) {
    unsafe {
        if (*wrk).y_accum <= 0 {
            debug_assert!(!webp_rescaler_output_done(wrk));
            if (*wrk).y_expand != 0 {
                WebPRescalerExportRowExpand.expect("WebPRescalerExportRowExpand not set")(wrk);
            } else if (*wrk).fxy_scale != 0 {
                if (*wrk).use_64bit != 0 {
                    rescaler_export_row_shrink64_c(wrk);
                } else {
                    WebPRescalerExportRowShrink.expect("WebPRescalerExportRowShrink not set")(wrk);
                }
            } else {
                // special case
                if (*wrk).use_64bit != 0 {
                    for i in 0..((*wrk).num_channels * (*wrk).dst_width) {
                        *(*wrk).dst.add(i as usize) = *(*wrk).irow64.add(i as usize) as u8;
                        *(*wrk).irow64.add(i as usize) = 0;
                    }
                } else {
                    debug_assert!((*wrk).src_height == (*wrk).dst_height && (*wrk).x_add == 1);
                    debug_assert!((*wrk).src_width == 1 && (*wrk).dst_width <= 2);
                    for i in 0..((*wrk).num_channels * (*wrk).dst_width) {
                        *(*wrk).dst.add(i as usize) = *(*wrk).irow.add(i as usize) as u8;
                        *(*wrk).irow.add(i as usize) = 0;
                    }
                }
            }
            (*wrk).y_accum += (*wrk).y_add;
            (*wrk).dst = (*wrk).dst.offset((*wrk).dst_stride as isize);
            (*wrk).dst_y += 1;
        }
    }
}

//------------------------------------------------------------------------------

pub static mut WebPRescalerImportRowExpand: WebPRescalerImportRowFunc = None;
pub static mut WebPRescalerImportRowShrink: WebPRescalerImportRowFunc = None;
pub static mut WebPRescalerExportRowExpand: WebPRescalerExportRowFunc = None;
pub static mut WebPRescalerExportRowShrink: WebPRescalerExportRowFunc = None;

/// Must be called first before using the above.
pub unsafe fn WebPRescalerDspInit() {
    webp_rescaler_dsp_init();
}

webp_dsp_init_func!(webp_rescaler_dsp_init, {
    unsafe {
        if !cfg!(feature = "webp_reduce_size") {
            if !WEBP_NEON_OMIT_C_CODE {
                std::ptr::write(
                    &raw mut WebPRescalerExportRowExpand,
                    Some(WebPRescalerExportRowExpand_C),
                );
                std::ptr::write(
                    &raw mut WebPRescalerExportRowShrink,
                    Some(WebPRescalerExportRowShrink_C),
                );
            }

            std::ptr::write(
                &raw mut WebPRescalerImportRowExpand,
                Some(WebPRescalerImportRowExpand_C),
            );
            std::ptr::write(
                &raw mut WebPRescalerImportRowShrink,
                Some(WebPRescalerImportRowShrink_C),
            );

            let vp8_cpu_info = get_vp8_cpu_info();
            if let Some(get_cpu_info) = vp8_cpu_info {
                if WEBP_USE_SSE2 && get_cpu_info(CPUFeature::Sse2) != 0 {
                    WebPRescalerDspInitSSE2();
                }
            }

            if WEBP_USE_NEON
                && (WEBP_NEON_OMIT_C_CODE
                    || vp8_cpu_info
                        .map_or(false, |get_cpu_info| get_cpu_info(CPUFeature::Neon) != 0))
            {
                WebPRescalerDspInitNEON();
            }

            debug_assert!((&raw const WebPRescalerExportRowExpand).read().is_some());
            debug_assert!((&raw const WebPRescalerExportRowShrink).read().is_some());
            debug_assert!((&raw const WebPRescalerImportRowExpand).read().is_some());
            debug_assert!((&raw const WebPRescalerImportRowShrink).read().is_some());
        }
    }
});
