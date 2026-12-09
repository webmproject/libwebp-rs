// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! NEON version of rescaling functions

use crate::dsp::{WebPRescalerExportRowExpand, WebPRescalerExportRowShrink};
use crate::utils::{
    webp_rescaler_frac, webp_rescaler_output_done, RescalerT, WebPRescaler, WEBP_RESCALER_ONE,
    WEBP_RESCALER_RFIX,
};
use libc::c_int;
#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_size")))]
use std::arch::aarch64::{
    int32x4_t, uint32x4_t, vcombine_u16, vcombine_u32, vdupq_n_s32, vdupq_n_u32, vget_high_u32,
    vget_low_u32, vld1q_u32, vmlal_n_u32, vmovn_u32, vmull_n_u32, vqdmulhq_s32, vqmovn_u16,
    vqrdmulhq_s32, vqsubq_u32, vreinterpretq_s32_u32, vreinterpretq_u32_s32, vrshrn_n_u64, vst1_u8,
    vst1q_u32,
};

#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_size")))]
const ROUNDER: u64 = WEBP_RESCALER_ONE >> 1;

#[inline(always)]
#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_size")))]
fn mult_fix_rust(x: u32, y: u32) -> u64 {
    ((x as u64 * y as u64 + ROUNDER) >> WEBP_RESCALER_RFIX) as u64
}

#[inline(always)]
#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_size")))]
fn mult_fix_floor_rust(x: u32, y: u32) -> u64 {
    (x as u64 * y as u64) >> WEBP_RESCALER_RFIX
}

#[inline(always)]
#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_size")))]
unsafe fn load_32x4(src: *const RescalerT) -> uint32x4_t {
    unsafe { vld1q_u32(src) }
}

#[inline(always)]
#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_size")))]
unsafe fn load_32x8(src: *const RescalerT) -> (uint32x4_t, uint32x4_t) {
    unsafe { (load_32x4(src), load_32x4(src.add(4))) }
}

#[inline(always)]
#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_size")))]
unsafe fn store_32x8(src0: uint32x4_t, src1: uint32x4_t, dst: *mut RescalerT) {
    unsafe {
        vst1q_u32(dst, src0);
        vst1q_u32(dst.add(4), src1);
    }
}

#[inline(always)]
#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_size")))]
unsafe fn make_half_cst(c: u32) -> int32x4_t {
    unsafe { vdupq_n_s32((c >> 1) as i32) }
}

/// note: b is actually scale>>1. See make_half_cst
#[inline(always)]
#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_size")))]
unsafe fn mult_fix(a: uint32x4_t, b: int32x4_t) -> uint32x4_t {
    unsafe { vreinterpretq_u32_s32(vqrdmulhq_s32(vreinterpretq_s32_u32(a), b)) }
}

#[inline(always)]
#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_size")))]
unsafe fn mult_fix_floor(a: uint32x4_t, b: int32x4_t) -> uint32x4_t {
    unsafe { vreinterpretq_u32_s32(vqdmulhq_s32(vreinterpretq_s32_u32(a), b)) }
}

const _: () = assert!(WEBP_RESCALER_RFIX == 32, "mult_fix/WEBP_RESCALER_RFIX need some more work");

#[inline(always)]
#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_size")))]
unsafe fn interpolate_neon(
    frow: *const RescalerT, // WEBP_RESTRICT
    irow: *const RescalerT, // WEBP_RESTRICT
    a: u32,
    b: u32,
) -> uint32x4_t {
    unsafe {
        let a0 = load_32x4(frow);
        let b0 = load_32x4(irow);
        let c0 = vmull_n_u32(vget_low_u32(a0), a);
        let c1 = vmull_n_u32(vget_high_u32(a0), a);
        let d0 = vmlal_n_u32(c0, vget_low_u32(b0), b);
        let d1 = vmlal_n_u32(c1, vget_high_u32(b0), b);
        let e = vcombine_u32(
            vrshrn_n_u64(d0, WEBP_RESCALER_RFIX as c_int),
            vrshrn_n_u64(d1, WEBP_RESCALER_RFIX as c_int),
        );
        e
    }
}

#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_size")))]
unsafe fn rescaler_export_row_expand_neon(wrk: *mut WebPRescaler) {
    unsafe {
        let dst = (*wrk).dst;
        let irow = (*wrk).irow;
        let x_out_max = (*wrk).dst_width * (*wrk).num_channels;
        let max_span = x_out_max & !7;
        let frow = (*wrk).frow;
        let fy_scale = (*wrk).fy_scale;
        let fy_scale_half = make_half_cst(fy_scale);
        debug_assert!(!webp_rescaler_output_done(wrk));
        debug_assert!((*wrk).y_accum <= 0);
        debug_assert!((*wrk).y_expand != 0);
        debug_assert!((*wrk).y_sub != 0);
        if (*wrk).y_accum == 0 {
            let mut x_out = 0;
            while x_out < max_span {
                let a0 = load_32x4(frow.add(x_out as usize + 0));
                let a1 = load_32x4(frow.add(x_out as usize + 4));
                let b0 = mult_fix(a0, fy_scale_half);
                let b1 = mult_fix(a1, fy_scale_half);
                let c0 = vmovn_u32(b0);
                let c1 = vmovn_u32(b1);
                let d = vqmovn_u16(vcombine_u16(c0, c1));
                vst1_u8(dst.add(x_out as usize), d);
                x_out += 8;
            }
            while x_out < x_out_max {
                let j = *frow.add(x_out as usize);
                let v = mult_fix_rust(j, fy_scale) as c_int;
                *dst.add(x_out as usize) = if (v > 255) { 255 } else { v as u8 };
                x_out += 1;
            }
        } else {
            let b = webp_rescaler_frac(-(*wrk).y_accum as u32, (*wrk).y_sub as u32);
            let a = (WEBP_RESCALER_ONE - b as u64) as u32;
            let mut x_out = 0;
            while x_out < max_span {
                let c0 = interpolate_neon(
                    frow.add(x_out as usize + 0),
                    irow.add(x_out as usize + 0),
                    a,
                    b,
                );
                let c1 = interpolate_neon(
                    frow.add(x_out as usize + 4),
                    irow.add(x_out as usize + 4),
                    a,
                    b,
                );
                let d0 = mult_fix(c0, fy_scale_half);
                let d1 = mult_fix(c1, fy_scale_half);
                let e0 = vmovn_u32(d0);
                let e1 = vmovn_u32(d1);
                let f = vqmovn_u16(vcombine_u16(e0, e1));
                vst1_u8(dst.add(x_out as usize), f);
                x_out += 8;
            }
            while x_out < x_out_max {
                let i = a as u64 * *frow.add(x_out as usize) as u64
                    + b as u64 * *irow.add(x_out as usize) as u64;
                let j = ((i + ROUNDER) >> WEBP_RESCALER_RFIX) as u32;
                let v = mult_fix_rust(j, fy_scale) as c_int;
                *dst.add(x_out as usize) = if (v > 255) { 255 } else { v as u8 };
                x_out += 1;
            }
        }
    }
}

#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_size")))]
unsafe fn rescaler_export_row_shrink_neon(wrk: *mut WebPRescaler) {
    unsafe {
        let dst = (*wrk).dst;
        let irow = (*wrk).irow;
        let x_out_max = (*wrk).dst_width * (*wrk).num_channels;
        let max_span = x_out_max & !7;
        let frow = (*wrk).frow;
        let yscale = (*wrk).fy_scale.wrapping_mul((-(*wrk).y_accum) as u32);
        let fxy_scale = (*wrk).fxy_scale;
        let zero = vdupq_n_u32(0);
        let yscale_half = make_half_cst(yscale);
        let fxy_scale_half = make_half_cst(fxy_scale);
        debug_assert!(!webp_rescaler_output_done(wrk));
        debug_assert!((*wrk).y_accum <= 0);
        debug_assert!((*wrk).y_expand == 0);
        if yscale != 0 {
            let mut x_out = 0;
            while x_out < max_span {
                let (in0, in1) = load_32x8(frow.add(x_out as usize));
                let (in2, in3) = load_32x8(irow.add(x_out as usize));
                let a0 = mult_fix_floor(in0, yscale_half);
                let a1 = mult_fix_floor(in1, yscale_half);
                let b0 = vqsubq_u32(in2, a0);
                let b1 = vqsubq_u32(in3, a1);
                let c0 = mult_fix(b0, fxy_scale_half);
                let c1 = mult_fix(b1, fxy_scale_half);
                let d0 = vmovn_u32(c0);
                let d1 = vmovn_u32(c1);
                let e = vqmovn_u16(vcombine_u16(d0, d1));
                vst1_u8(dst.add(x_out as usize), e);
                store_32x8(a0, a1, irow.add(x_out as usize));
                x_out += 8;
            }
            while x_out < x_out_max {
                let frac = mult_fix_floor_rust(*frow.add(x_out as usize), yscale) as u32;
                let v = mult_fix_rust((*irow.add(x_out as usize)).wrapping_sub(frac), fxy_scale)
                    as c_int;
                *dst.add(x_out as usize) = if v > 255 { 255 } else { v as u8 };
                *irow.add(x_out as usize) = frac; // new fractional start
                x_out += 1;
            }
        } else {
            let mut x_out = 0;
            while x_out < max_span {
                let (in0, in1) = load_32x8(irow.add(x_out as usize));
                let a0 = mult_fix(in0, fxy_scale_half);
                let a1 = mult_fix(in1, fxy_scale_half);
                let b0 = vmovn_u32(a0);
                let b1 = vmovn_u32(a1);
                let c = vqmovn_u16(vcombine_u16(b0, b1));
                vst1_u8(dst.add(x_out as usize), c);
                store_32x8(zero, zero, irow.add(x_out as usize));
                x_out += 8;
            }
            while x_out < x_out_max {
                let v = mult_fix_rust(*irow.add(x_out as usize), fxy_scale) as c_int;
                *dst.add(x_out as usize) = if v > 255 { 255 } else { v as u8 };
                *irow.add(x_out as usize) = 0;
                x_out += 1;
            }
        }
    }
}

//------------------------------------------------------------------------------

#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_size")))]
pub unsafe fn WebPRescalerDspInitNEON() {
    unsafe {
        WebPRescalerExportRowExpand = Some(rescaler_export_row_expand_neon);
        WebPRescalerExportRowShrink = Some(rescaler_export_row_shrink_neon);
    }
}
#[cfg(not(all(target_feature = "neon", not(feature = "webp_reduce_size"))))]
pub fn WebPRescalerDspInitNEON() {}

// This test module is added as a part of the Rust port.
#[cfg(test)]
#[cfg(all(target_feature = "neon", not(feature = "webp_reduce_size")))]
mod tests {
    use super::*;
    use crate::utils::{RescalerT, WebPRescaler, WEBP_RESCALER_ONE};
    use googletest::prelude::*;

    struct TestRescaler {
        rescaler: WebPRescaler,
        // Keep buffers alive
        #[allow(dead_code)]
        dst_buf: Vec<u8>,
        #[allow(dead_code)]
        work_buf: Vec<RescalerT>,
    }

    impl TestRescaler {
        fn new(
            src_width: c_int,
            src_height: c_int,
            dst_width: c_int,
            dst_height: c_int,
            num_channels: c_int,
            x_expand: c_int,
            y_expand: c_int,
        ) -> Self {
            let dst_stride = dst_width * num_channels;
            let mut dst_buf = vec![0u8; (dst_height * dst_stride) as usize];
            let work_size = (2 * dst_width * num_channels) as usize;
            let mut work_buf = vec![0 as RescalerT; work_size];

            let rescaler = WebPRescaler {
                x_expand,
                y_expand,
                use_64bit: 0,
                num_channels,
                fx_scale: 0,
                fy_scale: 0,
                fxy_scale: 0,
                y_accum: 0,
                y_add: 0,
                y_sub: 0,
                x_add: 0,
                x_sub: 0,
                src_width,
                src_height,
                dst_width,
                dst_height,
                src_y: 0,
                dst_y: 0,
                dst: dst_buf.as_mut_ptr(),
                dst_stride,
                irow: work_buf.as_mut_ptr(),
                frow: unsafe { work_buf.as_mut_ptr().add((dst_width * num_channels) as usize) },
                irow64: std::ptr::null_mut(),
            };

            Self { rescaler, dst_buf, work_buf }
        }
    }

    fn webp_rescaler_export_row_func_eq(
        a: crate::dsp::WebPRescalerExportRowFunc,
        b: crate::dsp::WebPRescalerExportRowFunc,
    ) -> bool {
        match (a, b) {
            (Some(f1), Some(f2)) => std::ptr::fn_addr_eq(f1, f2),
            (None, None) => true,
            _ => false,
        }
    }

    #[gtest]
    fn test_vp8_rescaler_dsp_init_neon() -> Result<()> {
        unsafe {
            WebPRescalerDspInitNEON();
            verify_true!(webp_rescaler_export_row_func_eq(
                WebPRescalerExportRowExpand,
                Some(rescaler_export_row_expand_neon)
            ))?;
            verify_true!(webp_rescaler_export_row_func_eq(
                WebPRescalerExportRowShrink,
                Some(rescaler_export_row_shrink_neon)
            ))?;
        }
        Ok(())
    }

    #[gtest]
    fn test_rescaler_export_row_expand_neon() -> Result<()> {
        let src_width = 4;
        let dst_width = 8;
        let num_channels = 4;
        let mut tr = TestRescaler::new(src_width, 1, dst_width, 1, num_channels, 1, 1);
        let rescaler = &mut tr.rescaler;

        rescaler.fy_scale = webp_rescaler_frac(1, 2); // Example scale
        rescaler.y_expand = 1;
        rescaler.y_accum = 0; // Trigger the "if (y_accum == 0)" branch
        rescaler.y_sub = 1;

        // Populate frow with some data
        let frow_len = (dst_width * num_channels) as usize;
        let frow_slice = unsafe { std::slice::from_raw_parts_mut(rescaler.frow, frow_len) };
        for i in 0..frow_len {
            frow_slice[i] = 100 * (1 << 8); // Scaled up value
        }

        unsafe {
            rescaler_export_row_expand_neon(rescaler);
        }

        let dst = unsafe { std::slice::from_raw_parts(rescaler.dst, frow_len) };
        // Saturated to 255
        let expected_dst_saturated = [255; 32];
        verify_eq!(dst, &expected_dst_saturated[..])?;

        // Let's use a smaller value for frow to avoid saturation.
        for i in 0..frow_len {
            frow_slice[i] = 100; // Small value
        }
        // fy_scale = 1/2 * 2^32 = 2^31.
        // v = (100 * 2^31) >> 32 = 50.

        unsafe {
            rescaler_export_row_expand_neon(rescaler);
        }

        let dst = unsafe { std::slice::from_raw_parts(rescaler.dst, frow_len) };
        // Captured values from previous run (50)
        let expected_dst_small = [50; 32];
        verify_eq!(dst, &expected_dst_small[..])?;

        Ok(())
    }

    #[gtest]
    fn test_rescaler_export_row_shrink_neon() -> Result<()> {
        let src_width = 8;
        let dst_width = 4;
        let num_channels = 4;
        let mut tr = TestRescaler::new(src_width, 1, dst_width, 1, num_channels, 0, 0);
        let rescaler = &mut tr.rescaler;

        rescaler.y_expand = 0;
        // y_accum must be negative and |y_accum| < y_sub (denominator of fy_scale)
        // to avoid overflow in yscale calculation.
        // If fy_scale ~ 1/4, then y_sub is 4. y_accum should be > -4.
        rescaler.y_accum = -3;
        rescaler.fy_scale = webp_rescaler_frac(1, 4); // 1/4
        rescaler.fxy_scale = webp_rescaler_frac(1, 8); // 1/8

        // yscale = fy_scale * (-y_accum) = (1/4) * 3 = 0.75.
        // This takes the "if yscale != 0" branch.

        // Populate buffers
        let len = (dst_width * num_channels) as usize;
        let frow_slice = unsafe { std::slice::from_raw_parts_mut(rescaler.frow, len) };
        let irow_slice = unsafe { std::slice::from_raw_parts_mut(rescaler.irow, len) };

        for i in 0..len {
            frow_slice[i] = 1000;
            irow_slice[i] = 3000;
        }

        unsafe {
            rescaler_export_row_shrink_neon(rescaler);
        }

        // Check if dst is populated.
        let dst = unsafe { std::slice::from_raw_parts(rescaler.dst, len) };
        // Captured values (all 255 due to wrapping/saturation in this specific scenario)
        let expected_dst = [255; 16];
        verify_eq!(dst, &expected_dst[..])?;

        Ok(())
    }

    #[gtest]
    fn test_rescaler_export_row_shrink_neon_scalar_tail_wrapping() -> Result<()> {
        let src_width = 10;
        let dst_width = 5;
        let num_channels = 4;
        let mut tr = TestRescaler::new(src_width, 1, dst_width, 1, num_channels, 0, 0);
        let rescaler = &mut tr.rescaler;

        rescaler.y_expand = 0;
        rescaler.y_accum = -3;
        rescaler.fy_scale = webp_rescaler_frac(1, 4);
        rescaler.fxy_scale = webp_rescaler_frac(1, 8);

        let len = (dst_width * num_channels) as usize;
        let frow_slice = unsafe { std::slice::from_raw_parts_mut(rescaler.frow, len) };
        let irow_slice = unsafe { std::slice::from_raw_parts_mut(rescaler.irow, len) };
        frow_slice.fill(1000);
        irow_slice.fill(200);

        unsafe {
            rescaler_export_row_shrink_neon(rescaler);
        }

        let dst = unsafe { std::slice::from_raw_parts(rescaler.dst, len) };
        verify_eq!(&dst[..16], &[0; 16][..])?;
        verify_eq!(&dst[16..], &[255; 4][..])?;
        let irow = unsafe { std::slice::from_raw_parts(rescaler.irow, len) };
        verify_eq!(irow, &[750; 20][..])?;

        Ok(())
    }
}
