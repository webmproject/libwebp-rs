// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Speed-critical functions for Sharp YUV.

use crate::SharpYuvDsp;
#[cfg(target_feature = "neon")]
use crate::{
    gamma_tables, sharp_yuv_clip16, sharp_yuv_convert_component, sharp_yuv_rgb_to_gray,
    SharpYuvGammaToLinear, SharpYuvLinearToGamma, SharpYuvTransferFunctionType,
    SHARPYUV_GAMMA_TO_LINEAR_BITS, SHARPYUV_GAMMA_TO_LINEAR_TAB_BITS, SHARPYUV_YUV_FIX,
};
#[cfg(target_feature = "neon")]
use libc::{c_int, c_void};
#[cfg(target_feature = "neon")]
use std::arch::aarch64::{
    int16x4_t, int16x8_t, int32x4_t, int64x2_t, uint16x8_t, uint32x4_t, vabsq_s16, vaddl_s16,
    vaddq_s16, vaddq_s32, vaddq_u32, vaddw_s16, vcombine_s16, vcombine_s32, vcombine_u16,
    vcombine_u32, vdup_n_s32, vdup_n_u32, vdupq_n_s16, vdupq_n_s32, vdupq_n_s64, vdupq_n_u16,
    vdupq_n_u32, vdupq_n_u64, vget_high_s16, vget_high_s32, vget_high_u16, vget_high_u32,
    vget_low_s16, vget_low_s32, vget_low_u16, vget_low_u32, vgetq_lane_u64, vld1_s16, vld1q_s16,
    vld1q_u16, vld1q_u32, vld2q_u16, vmaxq_s16, vminq_s16, vminq_u16, vmlal_s32, vmlal_u32,
    vmovl_s16, vmovl_u16, vmovn_s32, vmovn_s64, vmovn_u64, vmulq_s32, vpadalq_u32, vpaddlq_u16,
    vqmovn_s32, vqmovun_s16, vqmovun_s32, vreinterpretq_s16_u16, vreinterpretq_s32_u32,
    vreinterpretq_u16_s16, vreinterpretq_u32_s32, vrhaddq_s16, vrhaddq_s32, vshlq_n_u32, vshlq_s32,
    vshlq_s64, vshrq_n_s16, vshrq_n_s32, vshrq_n_u32, vshrq_n_u64, vst1_u8, vst1q_s16, vst1q_s32,
    vst1q_u16, vst1q_u32, vsubq_s16, vsubq_s32, vsubq_u32, vzip1q_s16, vzip1q_s32, vzip2q_s16,
    vzip2q_s32, vzip_s16,
};

#[cfg(target_feature = "neon")]
unsafe fn sharp_yuv_update_y_neon(
    ref_: *const u16,
    src: *const u16,
    dst: *mut u16,
    len: c_int,
    bit_depth: c_int,
) -> u64 {
    unsafe {
        let max_y = (1 << bit_depth) - 1;
        let mut i = 0;
        let zero = vdupq_n_s16(0);
        let max = vdupq_n_s16(max_y as i16);
        let mut sum = vdupq_n_u64(0);
        let mut diff;

        while i + 8 <= len {
            let a = vreinterpretq_s16_u16(vld1q_u16(ref_.add(i as usize)));
            let b = vreinterpretq_s16_u16(vld1q_u16(src.add(i as usize)));
            let c = vreinterpretq_s16_u16(vld1q_u16(dst.add(i as usize)));
            let d = vsubq_s16(a, b); // diff_y
            let f = vaddq_s16(c, d); // new_y
            let h = vreinterpretq_u16_s16(vmaxq_s16(vminq_s16(f, max), zero));
            let i_ = vabsq_s16(d); // abs(diff_y)
            vst1q_u16(dst.add(i as usize), h);
            sum = vpadalq_u32(sum, vpaddlq_u16(vreinterpretq_u16_s16(i_)));
            i += 8;
        }
        diff = vgetq_lane_u64(sum, 0) + vgetq_lane_u64(sum, 1);
        while i < len {
            let diff_y = *ref_.add(i as usize) as c_int - *src.add(i as usize) as c_int;
            let new_y = *dst.add(i as usize) as c_int + diff_y;
            *dst.add(i as usize) = sharp_yuv_clip16(new_y, max_y as c_int);
            diff += diff_y.abs() as u64;
            i += 1;
        }
        diff
    }
}

#[cfg(target_feature = "neon")]
unsafe fn sharp_yuv_update_rgb_neon(ref_: *const i16, src: *const i16, dst: *mut i16, len: c_int) {
    unsafe {
        let mut i = 0;
        while i + 8 <= len {
            let a = vld1q_s16(ref_.add(i as usize));
            let b = vld1q_s16(src.add(i as usize));
            let c = vld1q_s16(dst.add(i as usize));
            let d = vsubq_s16(a, b); // diff_uv
            let e = vaddq_s16(c, d); // new_uv
            vst1q_s16(dst.add(i as usize), e);
            i += 8;
        }
        while i < len {
            let diff_uv = *ref_.add(i as usize) as c_int - *src.add(i as usize) as c_int;
            *dst.add(i as usize) = (*dst.add(i as usize)).wrapping_add(diff_uv as i16);
            i += 1;
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn sharp_yuv_filter_row16_neon(
    a: *const i16,
    b: *const i16,
    len: c_int,
    best_y: *const u16,
    out: *mut u16,
    bit_depth: c_int,
) {
    unsafe {
        let max_y = (1 << bit_depth) - 1;
        let mut i = 0;
        let max = vdupq_n_s16(max_y as i16);
        let zero = vdupq_n_s16(0);
        while i + 8 <= len {
            let a0 = vld1q_s16(a.add(i as usize + 0));
            let a1 = vld1q_s16(a.add(i as usize + 1));
            let b0 = vld1q_s16(b.add(i as usize + 0));
            let b1 = vld1q_s16(b.add(i as usize + 1));
            let a0b1 = vaddq_s16(a0, b1);
            let a1b0 = vaddq_s16(a1, b0);
            let a0a1b0b1 = vaddq_s16(a0b1, a1b0); // A0+A1+B0+B1
            let a0b1_2 = vaddq_s16(a0b1, a0b1); // 2*(A0+B1)
            let a1b0_2 = vaddq_s16(a1b0, a1b0); // 2*(A1+B0)
            let c0 = vshrq_n_s16(vaddq_s16(a0b1_2, a0a1b0b1), 3);
            let c1 = vshrq_n_s16(vaddq_s16(a1b0_2, a0a1b0b1), 3);
            let e0 = vrhaddq_s16(c1, a0);
            let e1 = vrhaddq_s16(c0, a1);
            let f_0 = vzip1q_s16(e0, e1);
            let f_1 = vzip2q_s16(e0, e1);
            let g0 = vreinterpretq_s16_u16(vld1q_u16(best_y.add(2 * i as usize + 0)));
            let g1 = vreinterpretq_s16_u16(vld1q_u16(best_y.add(2 * i as usize + 8)));
            let h0 = vaddq_s16(g0, f_0);
            let h1 = vaddq_s16(g1, f_1);
            let i0 = vmaxq_s16(vminq_s16(h0, max), zero);
            let i1 = vmaxq_s16(vminq_s16(h1, max), zero);
            vst1q_u16(out.add(2 * i as usize + 0), vreinterpretq_u16_s16(i0));
            vst1q_u16(out.add(2 * i as usize + 8), vreinterpretq_u16_s16(i1));
            i += 8;
        }
        while i < len {
            let a0b1 = *a.add(i as usize + 0) as c_int + *b.add(i as usize + 1) as c_int;
            let a1b0 = *a.add(i as usize + 1) as c_int + *b.add(i as usize + 0) as c_int;
            let a0a1b0b1 = a0b1 + a1b0 + 8;
            let v0 = (8 * *a.add(i as usize + 0) as c_int + 2 * a1b0 + a0a1b0b1) >> 4;
            let v1 = (8 * *a.add(i as usize + 1) as c_int + 2 * a0b1 + a0a1b0b1) >> 4;
            *out.add(2 * i as usize + 0) =
                sharp_yuv_clip16(*best_y.add(2 * i as usize + 0) as c_int + v0, max_y as c_int);
            *out.add(2 * i as usize + 1) =
                sharp_yuv_clip16(*best_y.add(2 * i as usize + 1) as c_int + v1, max_y as c_int);
            i += 1;
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn sharp_yuv_filter_row32_neon(
    a: *const i16,
    b: *const i16,
    len: c_int,
    best_y: *const u16,
    out: *mut u16,
    bit_depth: c_int,
) {
    unsafe {
        let max_y = (1 << bit_depth) - 1;
        let mut i = 0;
        let max = vdupq_n_u16(max_y as u16);
        while i + 4 <= len {
            let a0 = vld1_s16(a.add(i as usize + 0));
            let a1 = vld1_s16(a.add(i as usize + 1));
            let b0 = vld1_s16(b.add(i as usize + 0));
            let b1 = vld1_s16(b.add(i as usize + 1));
            let a0b1 = vaddl_s16(a0, b1);
            let a1b0 = vaddl_s16(a1, b0);
            let a0a1b0b1 = vaddq_s32(a0b1, a1b0); // A0+A1+B0+B1
            let a0b1_2 = vaddq_s32(a0b1, a0b1); // 2*(A0+B1)
            let a1b0_2 = vaddq_s32(a1b0, a1b0); // 2*(A1+B0)
            let c0 = vshrq_n_s32(vaddq_s32(a0b1_2, a0a1b0b1), 3);
            let c1 = vshrq_n_s32(vaddq_s32(a1b0_2, a0a1b0b1), 3);
            let e0 = vrhaddq_s32(c1, vmovl_s16(a0));
            let e1 = vrhaddq_s32(c0, vmovl_s16(a1));
            let f_0 = vzip1q_s32(e0, e1);
            let f_1 = vzip2q_s32(e0, e1);

            let g = vreinterpretq_s16_u16(vld1q_u16(best_y.add(2 * i as usize)));
            let h0 = vaddw_s16(f_0, vget_low_s16(g));
            let h1 = vaddw_s16(f_1, vget_high_s16(g));
            let i_16 = vcombine_u16(vqmovun_s32(h0), vqmovun_s32(h1));
            let i_clamped = vminq_u16(i_16, max);
            vst1q_u16(out.add(2 * i as usize + 0), i_clamped);
            i += 4;
        }
        while i < len {
            let a0b1 = *a.add(i as usize + 0) as c_int + *b.add(i as usize + 1) as c_int;
            let a1b0 = *a.add(i as usize + 1) as c_int + *b.add(i as usize + 0) as c_int;
            let a0a1b0b1 = a0b1 + a1b0 + 8;
            let v0 = (8 * *a.add(i as usize + 0) as c_int + 2 * a1b0 + a0a1b0b1) >> 4;
            let v1 = (8 * *a.add(i as usize + 1) as c_int + 2 * a0b1 + a0a1b0b1) >> 4;
            *out.add(2 * i as usize + 0) =
                sharp_yuv_clip16(*best_y.add(2 * i as usize + 0) as c_int + v0, max_y as c_int);
            *out.add(2 * i as usize + 1) =
                sharp_yuv_clip16(*best_y.add(2 * i as usize + 1) as c_int + v1, max_y as c_int);
            i += 1;
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn sharp_yuv_filter_row_neon(
    a: *const i16,
    b: *const i16,
    len: c_int,
    best_y: *const u16,
    out: *mut u16,
    bit_depth: c_int,
) {
    unsafe {
        if bit_depth <= 10 {
            sharp_yuv_filter_row16_neon(a, b, len, best_y, out, bit_depth);
        } else {
            sharp_yuv_filter_row32_neon(a, b, len, best_y, out, bit_depth);
        }
    }
}

//------------------------------------------------------------------------------
// Final W/RGB -> YUV reconstruction, fits (tightly) in int64_t precision.

/// {v0,v1,v2,v3} -> {v0,v0,v1,v1,v2,v2,v3,v3}
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn dup_each_neon(v: int16x4_t) -> int16x8_t {
    unsafe {
        let zipped = vzip_s16(v, v);
        vcombine_s16(zipped.0, zipped.1)
    }
}

/// Returns round((R*coeffs[0] + G*coeffs[1] + B*coeffs[2] + bias) >> shift)
/// for 4 lanes (exact 64-bit precision)
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn convert4_neon(
    r: int32x4_t,
    g: int32x4_t,
    b: int32x4_t,
    coeffs: *const c_int,
    bias: int64x2_t,
    neg_shift: int64x2_t,
) -> int32x4_t {
    unsafe {
        let c0 = vdup_n_s32(*coeffs.add(0));
        let c1 = vdup_n_s32(*coeffs.add(1));
        let c2 = vdup_n_s32(*coeffs.add(2));
        let mut lo = vmlal_s32(bias, vget_low_s32(r), c0);
        let mut hi = vmlal_s32(bias, vget_high_s32(r), c0);
        lo = vmlal_s32(lo, vget_low_s32(g), c1);
        hi = vmlal_s32(hi, vget_high_s32(g), c1);
        lo = vmlal_s32(lo, vget_low_s32(b), c2);
        hi = vmlal_s32(hi, vget_high_s32(b), c2);
        lo = vshlq_s64(lo, neg_shift);
        hi = vshlq_s64(hi, neg_shift);
        vcombine_s32(vmovn_s64(lo), vmovn_s64(hi))
    }
}

#[cfg(target_feature = "neon")]
unsafe fn sharp_yuv_convert_row_y_neon(
    best_y: *const u16,
    best_uv: *const i16,
    width: c_int,
    uv_w: c_int,
    coeffs: *const c_int,
    sfix: c_int,
    yuv_bit_depth: c_int,
    y_out: *mut c_void,
) {
    unsafe {
        let shift = SHARPYUV_YUV_FIX + sfix;
        let rounder = 1i64 << (shift - 1);
        let bias = vdupq_n_s64(*coeffs.add(3) as i64 + rounder);
        let neg_shift = vdupq_n_s64(-(shift as i64));
        let yuv_max = (1 << yuv_bit_depth) - 1;
        let mut i = 0;
        while i + 8 <= width {
            let off = i >> 1;
            let w = vreinterpretq_s16_u16(vld1q_u16(best_y.add(i as usize)));
            let ro = vld1_s16(best_uv.add((off + 0 * uv_w) as usize));
            let go = vld1_s16(best_uv.add((off + 1 * uv_w) as usize));
            let bo = vld1_s16(best_uv.add((off + 2 * uv_w) as usize));
            let r16 = vaddq_s16(dup_each_neon(ro), w);
            let g16 = vaddq_s16(dup_each_neon(go), w);
            let b16 = vaddq_s16(dup_each_neon(bo), w);

            let y_lo = convert4_neon(
                vmovl_s16(vget_low_s16(r16)),
                vmovl_s16(vget_low_s16(g16)),
                vmovl_s16(vget_low_s16(b16)),
                coeffs,
                bias,
                neg_shift,
            );
            let y_hi = convert4_neon(
                vmovl_s16(vget_high_s16(r16)),
                vmovl_s16(vget_high_s16(g16)),
                vmovl_s16(vget_high_s16(b16)),
                coeffs,
                bias,
                neg_shift,
            );
            let y16 = vcombine_s16(vqmovn_s32(y_lo), vqmovn_s32(y_hi));

            if yuv_bit_depth <= 8 {
                vst1_u8((y_out as *mut u8).add(i as usize), vqmovun_s16(y16));
            } else {
                let zero = vdupq_n_s16(0);
                let maxv = vdupq_n_s16(yuv_max as i16);
                let clamped = vmaxq_s16(vminq_s16(y16, maxv), zero);
                vst1q_u16((y_out as *mut u16).add(i as usize), vreinterpretq_u16_s16(clamped));
            }
            i += 8;
        }
        while i < width {
            let off = i >> 1;
            let w = *best_y.add(i as usize) as c_int;
            let r = *best_uv.add((off + 0 * uv_w) as usize) as c_int + w;
            let g = *best_uv.add((off + 1 * uv_w) as usize) as c_int + w;
            let b = *best_uv.add((off + 2 * uv_w) as usize) as c_int + w;
            let y = sharp_yuv_convert_component(r, g, b, coeffs, sfix);
            if yuv_bit_depth <= 8 {
                *(y_out as *mut u8).add(i as usize) = sharp_yuv_clip16(y, 255) as u8;
            } else {
                *(y_out as *mut u16).add(i as usize) = sharp_yuv_clip16(y, yuv_max);
            }
            i += 1;
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn sharp_yuv_convert_row_uv_neon(
    best_uv: *const i16,
    uv_w: c_int,
    coeffs_u: *const c_int,
    coeffs_v: *const c_int,
    sfix: c_int,
    yuv_bit_depth: c_int,
    u_out: *mut c_void,
    v_out: *mut c_void,
) {
    unsafe {
        let shift = SHARPYUV_YUV_FIX + sfix;
        let rounder = 1i64 << (shift - 1);
        let bias_u = vdupq_n_s64(*coeffs_u.add(3) as i64 + rounder);
        let bias_v = vdupq_n_s64(*coeffs_v.add(3) as i64 + rounder);
        let neg_shift = vdupq_n_s64(-(shift as i64));
        let yuv_max = (1 << yuv_bit_depth) - 1;
        let mut i = 0;
        while i + 8 <= uv_w {
            let r16 = vld1q_s16(best_uv.add((i + 0 * uv_w) as usize));
            let g16 = vld1q_s16(best_uv.add((i + 1 * uv_w) as usize));
            let b16 = vld1q_s16(best_uv.add((i + 2 * uv_w) as usize));
            let r_lo = vmovl_s16(vget_low_s16(r16));
            let r_hi = vmovl_s16(vget_high_s16(r16));
            let g_lo = vmovl_s16(vget_low_s16(g16));
            let g_hi = vmovl_s16(vget_high_s16(g16));
            let b_lo = vmovl_s16(vget_low_s16(b16));
            let b_hi = vmovl_s16(vget_high_s16(b16));

            let u_lo = convert4_neon(r_lo, g_lo, b_lo, coeffs_u, bias_u, neg_shift);
            let u_hi = convert4_neon(r_hi, g_hi, b_hi, coeffs_u, bias_u, neg_shift);
            let v_lo = convert4_neon(r_lo, g_lo, b_lo, coeffs_v, bias_v, neg_shift);
            let v_hi = convert4_neon(r_hi, g_hi, b_hi, coeffs_v, bias_v, neg_shift);
            let u16 = vcombine_s16(vqmovn_s32(u_lo), vqmovn_s32(u_hi));
            let v16 = vcombine_s16(vqmovn_s32(v_lo), vqmovn_s32(v_hi));

            if yuv_bit_depth <= 8 {
                vst1_u8((u_out as *mut u8).add(i as usize), vqmovun_s16(u16));
                vst1_u8((v_out as *mut u8).add(i as usize), vqmovun_s16(v16));
            } else {
                let zero = vdupq_n_s16(0);
                let maxv = vdupq_n_s16(yuv_max as i16);
                vst1q_u16(
                    (u_out as *mut u16).add(i as usize),
                    vreinterpretq_u16_s16(vmaxq_s16(vminq_s16(u16, maxv), zero)),
                );
                vst1q_u16(
                    (v_out as *mut u16).add(i as usize),
                    vreinterpretq_u16_s16(vmaxq_s16(vminq_s16(v16, maxv), zero)),
                );
            }
            i += 8;
        }
        while i < uv_w {
            let r = *best_uv.add((i + 0 * uv_w) as usize) as c_int;
            let g = *best_uv.add((i + 1 * uv_w) as usize) as c_int;
            let b = *best_uv.add((i + 2 * uv_w) as usize) as c_int;
            let u = sharp_yuv_convert_component(r, g, b, coeffs_u, sfix);
            let v = sharp_yuv_convert_component(r, g, b, coeffs_v, sfix);
            if yuv_bit_depth <= 8 {
                *(u_out as *mut u8).add(i as usize) = sharp_yuv_clip16(u, 255) as u8;
                *(v_out as *mut u8).add(i as usize) = sharp_yuv_clip16(v, 255) as u8;
            } else {
                *(u_out as *mut u16).add(i as usize) = sharp_yuv_clip16(u, yuv_max);
                *(v_out as *mut u16).add(i as usize) = sharp_yuv_clip16(v, yuv_max);
            }
            i += 1;
        }
    }
}

//------------------------------------------------------------------------------
// BT.709 and sRGB gamma<->linear fast paths for UpdateW/UpdateChroma (the
// dominant cost in the main convergence loop). NEON has no gather instruction,
// unfortunately.

/// Widens 8 gamma samples to 16.16 fixed-point linear values.
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn gamma_to_linear8_neon(
    v16: uint16x8_t,
    shift_right: c_int,
    g2l_tab: *const u32,
    out_lo: &mut uint32x4_t,
    out_hi: &mut uint32x4_t,
) {
    unsafe {
        let neg_shift = vdupq_n_s32(-shift_right);
        let half = vdupq_n_s32(if shift_right > 0 { 1 << (shift_right - 1) } else { 0 });
        let v_lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v16)));
        let v_hi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(v16)));
        let pos_lo = vshlq_s32(v_lo, neg_shift); // tab_pos
        let pos_hi = vshlq_s32(v_hi, neg_shift);
        let mut idx = [0i32; 8];
        let mut v0v = [0u32; 8];
        let mut v1v = [0u32; 8];
        vst1q_s32(idx.as_mut_ptr().add(0), pos_lo);
        vst1q_s32(idx.as_mut_ptr().add(4), pos_hi);
        for lane in 0..8 {
            v0v[lane] = *g2l_tab.add(idx[lane] as usize);
            v1v[lane] = *g2l_tab.add(idx[lane] as usize + 1);
        }
        let shift_amt = vdupq_n_s32(shift_right);
        let x_lo = vsubq_s32(v_lo, vshlq_s32(pos_lo, shift_amt));
        let x_hi = vsubq_s32(v_hi, vshlq_s32(pos_hi, shift_amt));
        let v0_lo = vreinterpretq_s32_u32(vld1q_u32(v0v.as_ptr().add(0)));
        let v0_hi = vreinterpretq_s32_u32(vld1q_u32(v0v.as_ptr().add(4)));
        let v1_lo = vreinterpretq_s32_u32(vld1q_u32(v1v.as_ptr().add(0)));
        let v1_hi = vreinterpretq_s32_u32(vld1q_u32(v1v.as_ptr().add(4)));
        // d (<=65536) * x (< 2^shift_right <= 16): fits comfortably in int32.
        let prod_lo = vmulq_s32(vsubq_s32(v1_lo, v0_lo), x_lo);
        let prod_hi = vmulq_s32(vsubq_s32(v1_hi, v0_hi), x_hi);
        let shifted_lo = vshlq_s32(vaddq_s32(prod_lo, half), neg_shift);
        let shifted_hi = vshlq_s32(vaddq_s32(prod_hi, half), neg_shift);
        *out_lo = vreinterpretq_u32_s32(vaddq_s32(v0_lo, shifted_lo));
        *out_hi = vreinterpretq_u32_s32(vaddq_s32(v0_hi, shifted_hi));
    }
}

/// Reverse direction: 8 16.16 fixed-point linear values -> 8 gamma samples
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn linear_to_gamma8_neon(
    y_lo: uint32x4_t,
    y_hi: uint32x4_t,
    out_shift: c_int,
    l2g_tab: *const u32,
) -> uint16x8_t {
    unsafe {
        let tab_pos_lo = vshrq_n_u32(y_lo, 7); // constant shift: the
        let tab_pos_hi = vshrq_n_u32(y_hi, 7); // table bits are fixed
        let x_lo = vsubq_u32(y_lo, vshlq_n_u32(tab_pos_lo, 7));
        let x_hi = vsubq_u32(y_hi, vshlq_n_u32(tab_pos_hi, 7));
        let mut idx = [0u32; 8];
        let mut v0v = [0u32; 8];
        let mut v1v = [0u32; 8];
        vst1q_u32(idx.as_mut_ptr().add(0), tab_pos_lo);
        vst1q_u32(idx.as_mut_ptr().add(4), tab_pos_hi);
        for lane in 0..8 {
            v0v[lane] = *l2g_tab.add(idx[lane] as usize) >> out_shift;
            v1v[lane] = *l2g_tab.add(idx[lane] as usize + 1) >> out_shift;
        }
        let v0_lo = vreinterpretq_s32_u32(vld1q_u32(v0v.as_ptr().add(0)));
        let v0_hi = vreinterpretq_s32_u32(vld1q_u32(v0v.as_ptr().add(4)));
        let v1_lo = vreinterpretq_s32_u32(vld1q_u32(v1v.as_ptr().add(0)));
        let v1_hi = vreinterpretq_s32_u32(vld1q_u32(v1v.as_ptr().add(4)));
        // d (<=65536) * x (< 128): fits comfortably in int32.
        let prod_lo = vmulq_s32(vsubq_s32(v1_lo, v0_lo), vreinterpretq_s32_u32(x_lo));
        let prod_hi = vmulq_s32(vsubq_s32(v1_hi, v0_hi), vreinterpretq_s32_u32(x_hi));
        let sum_lo = vaddq_s32(prod_lo, vdupq_n_s32(64));
        let sum_hi = vaddq_s32(prod_hi, vdupq_n_s32(64));
        let out_lo = vaddq_s32(v0_lo, vshrq_n_s32(sum_lo, 7));
        let out_hi = vaddq_s32(v0_hi, vshrq_n_s32(sum_hi, 7));
        // Truncating narrow (not saturating): matches the plain uint16_t cast in
        // FromLinear709()/FromLinearSrgb().
        vreinterpretq_u16_s16(vcombine_s16(vmovn_s32(out_lo), vmovn_s32(out_hi)))
    }
}

/// (13933*R + 46871*G + 4732*B + 32768) >> 16, in exact uint64_t precision.
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn sharp_yuv_rgb_to_gray4_neon(r: uint32x4_t, g: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
    unsafe {
        let bias = vdupq_n_u64(1 << (SHARPYUV_YUV_FIX - 1));
        let mut lo = vmlal_u32(bias, vget_low_u32(r), vdup_n_u32(13933));
        let mut hi = vmlal_u32(bias, vget_high_u32(r), vdup_n_u32(13933));
        lo = vmlal_u32(lo, vget_low_u32(g), vdup_n_u32(46871));
        hi = vmlal_u32(hi, vget_high_u32(g), vdup_n_u32(46871));
        lo = vmlal_u32(lo, vget_low_u32(b), vdup_n_u32(4732));
        hi = vmlal_u32(hi, vget_high_u32(b), vdup_n_u32(4732));
        lo = vshrq_n_u64(lo, SHARPYUV_YUV_FIX);
        hi = vshrq_n_u64(hi, SHARPYUV_YUV_FIX);
        vcombine_u32(vmovn_u64(lo), vmovn_u64(hi))
    }
}

#[cfg(target_feature = "neon")]
unsafe fn update_w_neon(
    src: *const u16,
    dst: *mut u16,
    w: c_int,
    bit_depth: c_int,
    transfer_type: SharpYuvTransferFunctionType,
    g2l_tab: *const u32,
    l2g_tab: *const u32,
) {
    unsafe {
        let shift_right = bit_depth - SHARPYUV_GAMMA_TO_LINEAR_TAB_BITS;
        let out_shift = SHARPYUV_GAMMA_TO_LINEAR_BITS - bit_depth;
        let mut i = 0;
        while i + 8 <= w {
            let mut r_lo = vdupq_n_u32(0);
            let mut r_hi = vdupq_n_u32(0);
            let mut g_lo = vdupq_n_u32(0);
            let mut g_hi = vdupq_n_u32(0);
            let mut b_lo = vdupq_n_u32(0);
            let mut b_hi = vdupq_n_u32(0);
            gamma_to_linear8_neon(
                vld1q_u16(src.add((0 * w + i) as usize)),
                shift_right,
                g2l_tab,
                &mut r_lo,
                &mut r_hi,
            );
            gamma_to_linear8_neon(
                vld1q_u16(src.add((1 * w + i) as usize)),
                shift_right,
                g2l_tab,
                &mut g_lo,
                &mut g_hi,
            );
            gamma_to_linear8_neon(
                vld1q_u16(src.add((2 * w + i) as usize)),
                shift_right,
                g2l_tab,
                &mut b_lo,
                &mut b_hi,
            );
            let y_lo = sharp_yuv_rgb_to_gray4_neon(r_lo, g_lo, b_lo);
            let y_hi = sharp_yuv_rgb_to_gray4_neon(r_hi, g_hi, b_hi);
            vst1q_u16(dst.add(i as usize), linear_to_gamma8_neon(y_lo, y_hi, out_shift, l2g_tab));
            i += 8;
        }
        while i < w {
            let r = SharpYuvGammaToLinear(*src.add((0 * w + i) as usize), bit_depth, transfer_type);
            let g = SharpYuvGammaToLinear(*src.add((1 * w + i) as usize), bit_depth, transfer_type);
            let b = SharpYuvGammaToLinear(*src.add((2 * w + i) as usize), bit_depth, transfer_type);
            let y = sharp_yuv_rgb_to_gray(r as i64, g as i64, b as i64);
            *dst.add(i as usize) = SharpYuvLinearToGamma(y as u32, bit_depth, transfer_type);
            i += 1;
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn sharp_yuv_update_w_709_neon(src: *const u16, dst: *mut u16, w: c_int, bit_depth: c_int) {
    let tables = gamma_tables();
    // SAFETY:
    // - NEON is enabled at compile time via `#[cfg(target_feature = "neon")]`.
    // - `tables` comes from `gamma_tables()` (`OnceLock<&'static GammaTables>`),
    //   so `gamma_to_linear_s` and `linear_to_gamma_s` are non-null, 4-byte
    //   aligned, immutable for `'static`, and valid for reads of 1026 and 514
    //   `u32` elements respectively.
    // - The enclosing `unsafe fn` caller guarantees valid `src`/`dst` buffers
    //   for `w` pixels and a supported `bit_depth`.
    unsafe {
        update_w_neon(
            src,
            dst,
            w,
            bit_depth,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt709,
            tables.gamma_to_linear_s.as_ptr(),
            tables.linear_to_gamma_s.as_ptr(),
        );
    }
}

#[cfg(target_feature = "neon")]
unsafe fn sharp_yuv_update_w_srgb_neon(src: *const u16, dst: *mut u16, w: c_int, bit_depth: c_int) {
    let tables = gamma_tables();
    // SAFETY:
    // - NEON is enabled at compile time via `#[cfg(target_feature = "neon")]`.
    // - `tables` comes from `gamma_tables()` (`OnceLock<&'static GammaTables>`),
    //   so `gamma_to_linear_srgb` and `linear_to_gamma_srgb` are non-null,
    //   4-byte aligned, immutable for `'static`, and valid for reads of 1026
    //   and 514 `u32` elements respectively.
    // - The enclosing `unsafe fn` caller guarantees valid `src`/`dst` buffers
    //   for `w` pixels and a supported `bit_depth`.
    unsafe {
        update_w_neon(
            src,
            dst,
            w,
            bit_depth,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb,
            tables.gamma_to_linear_srgb.as_ptr(),
            tables.linear_to_gamma_srgb.as_ptr(),
        );
    }
}

/// Box-downsamples 8 consecutive uv-position 2x2 groups (read from 2 rows,
/// deinterleaved via vld2q). cf. ScaleDown().
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn scale_down8_neon(
    p1: *const u16,
    p2: *const u16,
    shift_right: c_int,
    out_shift: c_int,
    g2l_tab: *const u32,
    l2g_tab: *const u32,
) -> uint16x8_t {
    unsafe {
        let ab = vld2q_u16(p1);
        let cd = vld2q_u16(p2);
        let mut a_lo = vdupq_n_u32(0);
        let mut a_hi = vdupq_n_u32(0);
        let mut b_lo = vdupq_n_u32(0);
        let mut b_hi = vdupq_n_u32(0);
        let mut c_lo = vdupq_n_u32(0);
        let mut c_hi = vdupq_n_u32(0);
        let mut d_lo = vdupq_n_u32(0);
        let mut d_hi = vdupq_n_u32(0);
        gamma_to_linear8_neon(ab.0, shift_right, g2l_tab, &mut a_lo, &mut a_hi);
        gamma_to_linear8_neon(ab.1, shift_right, g2l_tab, &mut b_lo, &mut b_hi);
        gamma_to_linear8_neon(cd.0, shift_right, g2l_tab, &mut c_lo, &mut c_hi);
        gamma_to_linear8_neon(cd.1, shift_right, g2l_tab, &mut d_lo, &mut d_hi);
        let two = vdupq_n_u32(2);
        let sum_lo = vaddq_u32(vaddq_u32(vaddq_u32(a_lo, b_lo), vaddq_u32(c_lo, d_lo)), two);
        let sum_hi = vaddq_u32(vaddq_u32(vaddq_u32(a_hi, b_hi), vaddq_u32(c_hi, d_hi)), two);
        linear_to_gamma8_neon(vshrq_n_u32(sum_lo, 2), vshrq_n_u32(sum_hi, 2), out_shift, l2g_tab)
    }
}

#[cfg(target_feature = "neon")]
unsafe fn update_chroma_neon(
    src1: *const u16,
    src2: *const u16,
    dst: *mut i16,
    uv_w: c_int,
    bit_depth: c_int,
    transfer_type: SharpYuvTransferFunctionType,
    g2l_tab: *const u32,
    l2g_tab: *const u32,
) {
    unsafe {
        let shift_right = bit_depth - SHARPYUV_GAMMA_TO_LINEAR_TAB_BITS;
        let out_shift = SHARPYUV_GAMMA_TO_LINEAR_BITS - bit_depth;
        let mut i = 0;
        while i + 8 <= uv_w {
            let off = 2 * i;
            let r16 = scale_down8_neon(
                src1.add((off + 0 * uv_w) as usize),
                src2.add((off + 0 * uv_w) as usize),
                shift_right,
                out_shift,
                g2l_tab,
                l2g_tab,
            );
            let g16 = scale_down8_neon(
                src1.add((off + 2 * uv_w) as usize),
                src2.add((off + 2 * uv_w) as usize),
                shift_right,
                out_shift,
                g2l_tab,
                l2g_tab,
            );
            let b16 = scale_down8_neon(
                src1.add((off + 4 * uv_w) as usize),
                src2.add((off + 4 * uv_w) as usize),
                shift_right,
                out_shift,
                g2l_tab,
                l2g_tab,
            );
            let r_lo = vmovl_u16(vget_low_u16(r16));
            let r_hi = vmovl_u16(vget_high_u16(r16));
            let g_lo = vmovl_u16(vget_low_u16(g16));
            let g_hi = vmovl_u16(vget_high_u16(g16));
            let b_lo = vmovl_u16(vget_low_u16(b16));
            let b_hi = vmovl_u16(vget_high_u16(b16));
            let w_lo = sharp_yuv_rgb_to_gray4_neon(r_lo, g_lo, b_lo);
            let w_hi = sharp_yuv_rgb_to_gray4_neon(r_hi, g_hi, b_hi);
            let dr = vcombine_s16(
                vmovn_s32(vsubq_s32(vreinterpretq_s32_u32(r_lo), vreinterpretq_s32_u32(w_lo))),
                vmovn_s32(vsubq_s32(vreinterpretq_s32_u32(r_hi), vreinterpretq_s32_u32(w_hi))),
            );
            let dg = vcombine_s16(
                vmovn_s32(vsubq_s32(vreinterpretq_s32_u32(g_lo), vreinterpretq_s32_u32(w_lo))),
                vmovn_s32(vsubq_s32(vreinterpretq_s32_u32(g_hi), vreinterpretq_s32_u32(w_hi))),
            );
            let db = vcombine_s16(
                vmovn_s32(vsubq_s32(vreinterpretq_s32_u32(b_lo), vreinterpretq_s32_u32(w_lo))),
                vmovn_s32(vsubq_s32(vreinterpretq_s32_u32(b_hi), vreinterpretq_s32_u32(w_hi))),
            );
            vst1q_s16(dst.add((i + 0 * uv_w) as usize), dr);
            vst1q_s16(dst.add((i + 1 * uv_w) as usize), dg);
            vst1q_s16(dst.add((i + 2 * uv_w) as usize), db);
            i += 8;
        }
        while i < uv_w {
            let off = 2 * i;
            let mut rgb = [0u32; 3];
            for c in 0..3 {
                let s1 = src1.add((off + 2 * c * uv_w) as usize);
                let s2 = src2.add((off + 2 * c * uv_w) as usize);
                let a = SharpYuvGammaToLinear(*s1.add(0), bit_depth, transfer_type);
                let b = SharpYuvGammaToLinear(*s1.add(1), bit_depth, transfer_type);
                let c_val = SharpYuvGammaToLinear(*s2.add(0), bit_depth, transfer_type);
                let d = SharpYuvGammaToLinear(*s2.add(1), bit_depth, transfer_type);
                rgb[c as usize] =
                    SharpYuvLinearToGamma((a + b + c_val + d + 2) >> 2, bit_depth, transfer_type)
                        as u32;
            }
            let w = sharp_yuv_rgb_to_gray(rgb[0] as i64, rgb[1] as i64, rgb[2] as i64);
            *dst.add((i + 0 * uv_w) as usize) = (rgb[0] as c_int - w) as i16;
            *dst.add((i + 1 * uv_w) as usize) = (rgb[1] as c_int - w) as i16;
            *dst.add((i + 2 * uv_w) as usize) = (rgb[2] as c_int - w) as i16;
            i += 1;
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn sharp_yuv_update_chroma_709_neon(
    src1: *const u16,
    src2: *const u16,
    dst: *mut i16,
    uv_w: c_int,
    bit_depth: c_int,
) {
    let tables = gamma_tables();
    // SAFETY:
    // - NEON is enabled at compile time via `#[cfg(target_feature = "neon")]`.
    // - `tables` comes from `gamma_tables()` (`OnceLock<&'static GammaTables>`),
    //   so `gamma_to_linear_s` and `linear_to_gamma_s` are non-null, 4-byte
    //   aligned, immutable for `'static`, and valid for reads of 1026 and 514
    //   `u32` elements respectively.
    // - The enclosing `unsafe fn` caller guarantees valid `src1`/`src2`/`dst`
    //   buffers for `uv_w` chroma samples and a supported `bit_depth`.
    unsafe {
        update_chroma_neon(
            src1,
            src2,
            dst,
            uv_w,
            bit_depth,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt709,
            tables.gamma_to_linear_s.as_ptr(),
            tables.linear_to_gamma_s.as_ptr(),
        );
    }
}

#[cfg(target_feature = "neon")]
unsafe fn sharp_yuv_update_chroma_srgb_neon(
    src1: *const u16,
    src2: *const u16,
    dst: *mut i16,
    uv_w: c_int,
    bit_depth: c_int,
) {
    let tables = gamma_tables();
    // SAFETY:
    // - NEON is enabled at compile time via `#[cfg(target_feature = "neon")]`.
    // - `tables` comes from `gamma_tables()` (`OnceLock<&'static GammaTables>`),
    //   so `gamma_to_linear_srgb` and `linear_to_gamma_srgb` are non-null,
    //   4-byte aligned, immutable for `'static`, and valid for reads of 1026
    //   and 514 `u32` elements respectively.
    // - The enclosing `unsafe fn` caller guarantees valid `src1`/`src2`/`dst`
    //   buffers for `uv_w` chroma samples and a supported `bit_depth`.
    unsafe {
        update_chroma_neon(
            src1,
            src2,
            dst,
            uv_w,
            bit_depth,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb,
            tables.gamma_to_linear_srgb.as_ptr(),
            tables.linear_to_gamma_srgb.as_ptr(),
        );
    }
}

//------------------------------------------------------------------------------

/// Installs NEON Sharp YUV DSP kernels into `dsp`.
///
/// # Safety
///
/// Callers must ensure the CPU supports NEON before invoking any function pointer installed into
/// `dsp`.
#[cfg(target_feature = "neon")]
pub(crate) unsafe fn InitSharpYuvNEON(dsp: &mut SharpYuvDsp) {
    dsp.update_y = Some(sharp_yuv_update_y_neon);
    dsp.update_rgb = Some(sharp_yuv_update_rgb_neon);
    dsp.filter_row = Some(sharp_yuv_filter_row_neon);
    dsp.update_w_709 = Some(sharp_yuv_update_w_709_neon);
    dsp.update_chroma_709 = Some(sharp_yuv_update_chroma_709_neon);
    dsp.update_w_srgb = Some(sharp_yuv_update_w_srgb_neon);
    dsp.update_chroma_srgb = Some(sharp_yuv_update_chroma_srgb_neon);
    dsp.convert_row_y = Some(sharp_yuv_convert_row_y_neon);
    dsp.convert_row_uv = Some(sharp_yuv_convert_row_uv_neon);
}

/// No-op NEON DSP initializer when NEON is not enabled at compile time.
///
/// # Safety
///
/// Matches the `neon` signature; safe to call on any target.
#[cfg(not(target_feature = "neon"))]
pub(crate) unsafe fn InitSharpYuvNEON(_dsp: &mut SharpYuvDsp) {}

#[cfg(test)]
#[cfg(target_feature = "neon")]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_sharp_yuv_update_y_neon() -> Result<()> {
        let bit_depth = 10;
        let len = 8;

        let ref_arr: [u16; 8] = [1023, 0, 500, 100, 0, 0, 0, 0];
        let src_arr: [u16; 8] = [0, 1023, 200, 200, 0, 0, 0, 0];
        let mut dst_arr: [u16; 8] = [100, 500, 300, 50, 0, 0, 0, 0];

        // diff_y:
        // [0]: 1023 - 0 = 1023
        // [1]: 0 - 1023 = -1023
        // [2]: 500 - 200 = 300
        // [3]: 100 - 200 = -100
        // new_y = dst + diff_y:
        // [0]: 100 + 1023 = 1123 -> clipped to 1023 (since max_y = 1023)
        // [1]: 500 - 1023 = -523 -> clipped to 0
        // [2]: 300 + 300 = 600
        // [3]: 50 - 100 = -50 -> clipped to 0

        let diff = unsafe {
            sharp_yuv_update_y_neon(
                ref_arr.as_ptr(),
                src_arr.as_ptr(),
                dst_arr.as_mut_ptr(),
                len,
                bit_depth,
            )
        };

        // diff sum = 1023 + 1023 + 300 + 100 = 2446
        verify_eq!(diff, 2446)?;
        verify_eq!(dst_arr[0], 1023)?;
        verify_eq!(dst_arr[1], 0)?;
        verify_eq!(dst_arr[2], 600)?;
        verify_eq!(dst_arr[3], 0)?;
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_update_y_neon_loop_mutant() -> Result<()> {
        let bit_depth = 10;
        let len = 8;

        let ref_arr: [u16; 8] = [65535, 0, 0, 0, 0, 0, 0, 0];
        let src_arr: [u16; 8] = [0, 0, 0, 0, 0, 0, 0, 0];
        let mut dst_arr: [u16; 8] = [0; 8];

        let diff = unsafe {
            sharp_yuv_update_y_neon(
                ref_arr.as_ptr(),
                src_arr.as_ptr(),
                dst_arr.as_mut_ptr(),
                len,
                bit_depth,
            )
        };

        // Scalar loop: diff_y = 65535 - 0 = 65535. diff = 65535.
        // NEON loop: diff_y = (i16)65535 = -1. abs(-1) = 1. diff = 1.
        verify_eq!(diff, 1)?;
        // Scalar loop: dst[0] = 65535, clipped to 1023.
        // NEON loop: dst[0] = 0 + (-1) = -1, clipped to 0.
        verify_eq!(dst_arr[0], 0)?;
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_update_rgb_neon_tail_wrapping() -> Result<()> {
        // len = 10 exercises both the 8-lane NEON loop and the 2-element scalar tail.
        let ref_arr: [i16; 10] = [16383, 0, 250, 0, 0, 0, 0, 0, 16383, 0];
        let src_arr: [i16; 10] = [0, 16383, 50, 0, 0, 0, 0, 0, 0, 16383];
        let mut dst_arr: [i16; 10] = [30000, -30000, 100, 0, 0, 0, 0, 0, 30000, -30000];

        unsafe {
            sharp_yuv_update_rgb_neon(
                ref_arr.as_ptr(),
                src_arr.as_ptr(),
                dst_arr.as_mut_ptr(),
                dst_arr.len() as c_int,
            );
        }

        verify_eq!(dst_arr[0], 30000i16.wrapping_add(16383))?;
        verify_eq!(dst_arr[1], (-30000i16).wrapping_add(-16383))?;
        verify_eq!(dst_arr[2], 300)?;
        verify_eq!(dst_arr[8], 30000i16.wrapping_add(16383))?;
        verify_eq!(dst_arr[9], (-30000i16).wrapping_add(-16383))?;
        Ok(())
    }
}
