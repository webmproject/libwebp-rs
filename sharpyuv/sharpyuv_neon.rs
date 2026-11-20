// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Speed-critical functions for Sharp YUV.

#[cfg(target_feature = "neon")]
use crate::{SharpYuvFilterRow, SharpYuvUpdateRGB, SharpYuvUpdateY};
#[cfg(target_feature = "neon")]
use libc::c_int;
#[cfg(target_feature = "neon")]
use std::arch::aarch64::{
    vabsq_s16, vaddl_s16, vaddq_s16, vaddq_s32, vaddw_s16, vcombine_u16, vdupq_n_s16, vdupq_n_u16,
    vdupq_n_u64, vget_high_s16, vget_low_s16, vgetq_lane_u64, vld1_s16, vld1q_s16, vld1q_u16,
    vmaxq_s16, vminq_s16, vminq_u16, vmovl_s16, vpadalq_u32, vpaddlq_u16, vqmovun_s32,
    vreinterpretq_s16_u16, vreinterpretq_u16_s16, vrhaddq_s16, vrhaddq_s32, vshrq_n_s16,
    vshrq_n_s32, vst1q_s16, vst1q_u16, vsubq_s16, vzip1q_s16, vzip1q_s32, vzip2q_s16, vzip2q_s32,
};

#[inline(always)]
#[cfg(target_feature = "neon")]
fn clip_neon(v: c_int, max: c_int) -> u16 {
    if v < 0 {
        0
    } else if v > max {
        max as u16
    } else {
        v as u16
    }
}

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
            *dst.add(i as usize) = clip_neon(new_y, max_y as c_int);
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
                clip_neon(*best_y.add(2 * i as usize + 0) as c_int + v0, max_y as c_int);
            *out.add(2 * i as usize + 1) =
                clip_neon(*best_y.add(2 * i as usize + 1) as c_int + v1, max_y as c_int);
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
                clip_neon(*best_y.add(2 * i as usize + 0) as c_int + v0, max_y as c_int);
            *out.add(2 * i as usize + 1) =
                clip_neon(*best_y.add(2 * i as usize + 1) as c_int + v1, max_y as c_int);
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

#[cfg(target_feature = "neon")]
pub unsafe fn InitSharpYuvNEON() {
    unsafe {
        SharpYuvUpdateY = Some(sharp_yuv_update_y_neon);
        SharpYuvUpdateRGB = Some(sharp_yuv_update_rgb_neon);
        SharpYuvFilterRow = Some(sharp_yuv_filter_row_neon);
    }
}

#[cfg(not(target_feature = "neon"))]
pub fn InitSharpYuvNEON() {}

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
