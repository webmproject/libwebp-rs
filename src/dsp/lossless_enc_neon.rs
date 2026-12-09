// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! NEON variant of methods for lossless encoder

use crate::dsp::{
    vp8l_fast_s_log2, VP8LCombinedShannonEntropy, VP8LMultipliers, VP8LSubtractGreenFromBlueAndRed,
    VP8LSubtractGreenFromBlueAndRed_C, VP8LTransformColor, VP8LTransformColor_C, WEBP_AARCH64,
};
use libc::c_int;
#[cfg(target_feature = "neon")]
use std::arch::aarch64::{
    uint32x4_t, uint8x16_t, uint8x8_t, vadd_u32, vaddq_s8, vaddq_u32, vaddvq_u32, vandq_u32,
    vcombine_u8, vdupq_n_u32, vget_high_u32, vget_high_u8, vget_lane_u32, vget_low_u32,
    vget_low_u8, vgetq_lane_u32, vld1_u8, vld1q_s16, vld1q_u32, vld1q_u8, vorr_u32, vorrq_u32,
    vpadd_u32, vqdmulhq_s16, vreinterpretq_s16_u8, vreinterpretq_s8_s16, vreinterpretq_s8_u32,
    vreinterpretq_s8_u8, vreinterpretq_u32_s16, vreinterpretq_u32_s8, vshlq_n_s16, vshrq_n_u32,
    vst1q_s8, vst1q_u8, vsubq_s8, vsubq_u8, vtbl1_u8,
};

//------------------------------------------------------------------------------
// Subtract-Green Transform

// TODO: b/425837989 - Consider porting or removing this. Rust doesn't support vtbl1q_u8
// // vtbl?_u8 are marked unavailable for iOS arm64 with Xcode < 6.3, use
// // non-standard versions there.
// #if defined(__APPLE__) && WEBP_AARCH64 && \
//     defined(__apple_build_version__) && (__apple_build_version__< 6020037)
// #define USE_VTBLQ
// #endif

// #ifdef USE_VTBLQ
// // 255 = byte will be zeroed
// static const uint8_t kGreenShuffle[16] = {
//   1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255
// };

// static WEBP_INLINE uint8x16_t do_green_shuffle_neon(const uint8x16_t argb,
//                                                   const uint8x16_t shuffle) {
//   return vcombine_u8(vtbl1q_u8(argb, vget_low_u8(shuffle)),
//                      vtbl1q_u8(argb, vget_high_u8(shuffle)));
// }
// #else  // !USE_VTBLQ

/// 255 = byte will be zeroed
const GREEN_SHUFFLE: [u8; 8] = [1, 255, 1, 255, 5, 255, 5, 255];

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn do_green_shuffle_neon(argb: uint8x16_t, shuffle: uint8x8_t) -> uint8x16_t {
    unsafe {
        vcombine_u8(vtbl1_u8(vget_low_u8(argb), shuffle), vtbl1_u8(vget_high_u8(argb), shuffle))
    }
}

#[cfg(target_feature = "neon")]
unsafe fn subtract_green_from_blue_and_red_neon(mut argb_data: *mut u32, num_pixels: c_int) {
    unsafe {
        let end = argb_data.add((num_pixels & !3) as usize);
        // TODO: b/425837989 - Consider porting or removing this.
        // #ifdef USE_VTBLQ
        // const uint8x16_t shuffle = vld1q_u8(kGreenShuffle);
        // #else
        let shuffle = vld1_u8(GREEN_SHUFFLE.as_ptr());

        while argb_data < end {
            let argb = vld1q_u8(argb_data as *const u8);
            let greens = do_green_shuffle_neon(argb, shuffle);
            vst1q_u8(argb_data as *mut u8, vsubq_u8(argb, greens));
            argb_data = argb_data.add(4);
        }
        // fallthrough and finish off with plain-Rust
        VP8LSubtractGreenFromBlueAndRed_C(argb_data, num_pixels & 3);
    }
}

//------------------------------------------------------------------------------
// Color Transform

#[cfg(target_feature = "neon")]
unsafe fn transform_color_neon(
    m: *const VP8LMultipliers, // WEBP_RESTRICT
    mut argb_data: *mut u32,   // WEBP_RESTRICT
    num_pixels: c_int,
) {
    unsafe {
        // sign-extended multiplying constants, pre-shifted by 6.
        #[inline(always)]
        fn cst(x: u8) -> i16 {
            ((x as i16) << 8) >> 6
        }

        let rb: [i16; 8] = [
            cst((*m).green_to_blue),
            cst((*m).green_to_red),
            cst((*m).green_to_blue),
            cst((*m).green_to_red),
            cst((*m).green_to_blue),
            cst((*m).green_to_red),
            cst((*m).green_to_blue),
            cst((*m).green_to_red),
        ];
        let mults_rb = vld1q_s16(rb.as_ptr());

        let b2: [i16; 8] = [
            0,
            cst((*m).red_to_blue),
            0,
            cst((*m).red_to_blue),
            0,
            cst((*m).red_to_blue),
            0,
            cst((*m).red_to_blue),
        ];
        let mults_b2 = vld1q_s16(b2.as_ptr());

        // TODO: b/425837989 - Consider porting or removing this.
        // #ifdef USE_VTBLQ
        //   static const uint8_t kg0g0[16] = {
        //     255, 1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13
        //   };
        //   const uint8x16_t shuffle = vld1q_u8(kg0g0);
        // #else
        let k0g0g: [u8; 8] = [255, 1, 255, 1, 255, 5, 255, 5];
        let shuffle = vld1_u8(k0g0g.as_ptr());

        let mask_rb = vdupq_n_u32(0x00ff00ffu32); // red-blue masks

        let mut i = 0;
        while i + 4 <= num_pixels {
            let in_ = vld1q_u8(argb_data.add(i as usize) as *const u8);

            // 0 g 0 g
            let greens = do_green_shuffle_neon(in_, shuffle);

            // x dr  x db1
            let a = vqdmulhq_s16(vreinterpretq_s16_u8(greens), mults_rb);

            // r 0   b   0
            let b = vshlq_n_s16(vreinterpretq_s16_u8(in_), 8);

            // x db2 0   0
            let c = vqdmulhq_s16(b, mults_b2);

            // 0 0   x db2
            let d = vshrq_n_u32(vreinterpretq_u32_s16(c), 16);

            // x dr  x  db
            let e = vaddq_s8(vreinterpretq_s8_u32(d), vreinterpretq_s8_s16(a));

            // 0 dr  0  db
            let f = vandq_u32(vreinterpretq_u32_s8(e), mask_rb);

            let out = vsubq_s8(vreinterpretq_s8_u8(in_), vreinterpretq_s8_u32(f));

            vst1q_s8(argb_data.add(i as usize) as *mut i8, out);

            i += 4;
        }
        // fallthrough and finish off with plain-Rust
        VP8LTransformColor_C(m, argb_data.add(i as usize), num_pixels - i);
    }
}

//------------------------------------------------------------------------------
// Shannon entropy

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn horizontal_sum_neon(v: uint32x4_t) -> u32 {
    unsafe {
        if WEBP_AARCH64 {
            vaddvq_u32(v)
        } else {
            let sum2 = vadd_u32(vget_low_u32(v), vget_high_u32(v));
            let sum1 = vpadd_u32(sum2, sum2);
            vget_lane_u32(sum1, 0)
        }
    }
}

/// Unconditional scalar sum of VP8LFastSLog2() over the 4 lanes
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn sum_fast_s_log2x4_neon(v: uint32x4_t) -> u64 {
    unsafe {
        vp8l_fast_s_log2(vgetq_lane_u32(v, 0))
            .wrapping_add(vp8l_fast_s_log2(vgetq_lane_u32(v, 1)))
            .wrapping_add(vp8l_fast_s_log2(vgetq_lane_u32(v, 2)))
            .wrapping_add(vp8l_fast_s_log2(vgetq_lane_u32(v, 3)))
    }
}

#[cfg(target_feature = "neon")]
unsafe fn combined_shannon_entropy_neon(x: &[u32; 256], y: &[u32; 256]) -> u64 {
    unsafe {
        let mut retval = 0u64;
        let sum_x;
        let sum_xy;
        let x_ptr = x.as_ptr();
        let y_ptr = y.as_ptr();

        // unconditionally process the non-zero elements of the array.
        // C uses WEBP_NO_UNROLL on the two 256-element loops below to avoid
        // 11x bloated code; stable Rust has no loop-unroll pragma counterpart.
        {
            let mut acc_x0 = vdupq_n_u32(0);
            let mut acc_x1 = vdupq_n_u32(0);
            let mut acc_x2 = vdupq_n_u32(0);
            let mut acc_x3 = vdupq_n_u32(0);
            let mut acc_y0 = vdupq_n_u32(0);
            let mut acc_y1 = vdupq_n_u32(0);
            let mut acc_y2 = vdupq_n_u32(0);
            let mut acc_y3 = vdupq_n_u32(0);
            let mut i = 0;
            while i < 256 {
                acc_x0 = vaddq_u32(acc_x0, vld1q_u32(x_ptr.add(i + 0)));
                acc_x1 = vaddq_u32(acc_x1, vld1q_u32(x_ptr.add(i + 4)));
                acc_x2 = vaddq_u32(acc_x2, vld1q_u32(x_ptr.add(i + 8)));
                acc_x3 = vaddq_u32(acc_x3, vld1q_u32(x_ptr.add(i + 12)));
                acc_y0 = vaddq_u32(acc_y0, vld1q_u32(y_ptr.add(i + 0)));
                acc_y1 = vaddq_u32(acc_y1, vld1q_u32(y_ptr.add(i + 4)));
                acc_y2 = vaddq_u32(acc_y2, vld1q_u32(y_ptr.add(i + 8)));
                acc_y3 = vaddq_u32(acc_y3, vld1q_u32(y_ptr.add(i + 12)));
                i += 16;
            }
            sum_x = horizontal_sum_neon(vaddq_u32(
                vaddq_u32(acc_x0, acc_x1),
                vaddq_u32(acc_x2, acc_x3),
            ));
            sum_xy = sum_x.wrapping_add(horizontal_sum_neon(vaddq_u32(
                vaddq_u32(acc_y0, acc_y1),
                vaddq_u32(acc_y2, acc_y3),
            )));
        }

        let mut i = 0;
        while i < 256 {
            let x0 = vld1q_u32(x_ptr.add(i + 0));
            let x1 = vld1q_u32(x_ptr.add(i + 4));
            let x2 = vld1q_u32(x_ptr.add(i + 8));
            let x3 = vld1q_u32(x_ptr.add(i + 12));
            let y0 = vld1q_u32(y_ptr.add(i + 0));
            let y1 = vld1q_u32(y_ptr.add(i + 4));
            let y2 = vld1q_u32(y_ptr.add(i + 8));
            let y3 = vld1q_u32(y_ptr.add(i + 12));
            // skip SLog2() if the 16-wide chunk is zero in both X and Y
            let or_xy = vorrq_u32(
                vorrq_u32(vorrq_u32(x0, x1), vorrq_u32(x2, x3)),
                vorrq_u32(vorrq_u32(y0, y1), vorrq_u32(y2, y3)),
            );
            let or2 = vorr_u32(vget_low_u32(or_xy), vget_high_u32(or_xy));
            if (vget_lane_u32(or2, 0) | vget_lane_u32(or2, 1)) != 0 {
                let xy0 = vaddq_u32(x0, y0);
                let xy1 = vaddq_u32(x1, y1);
                let xy2 = vaddq_u32(x2, y2);
                let xy3 = vaddq_u32(x3, y3);
                retval = retval
                    .wrapping_add(sum_fast_s_log2x4_neon(x0))
                    .wrapping_add(sum_fast_s_log2x4_neon(xy0))
                    .wrapping_add(sum_fast_s_log2x4_neon(x1))
                    .wrapping_add(sum_fast_s_log2x4_neon(xy1))
                    .wrapping_add(sum_fast_s_log2x4_neon(x2))
                    .wrapping_add(sum_fast_s_log2x4_neon(xy2))
                    .wrapping_add(sum_fast_s_log2x4_neon(x3))
                    .wrapping_add(sum_fast_s_log2x4_neon(xy3));
            }
            i += 16;
        }
        retval =
            vp8l_fast_s_log2(sum_x).wrapping_add(vp8l_fast_s_log2(sum_xy)).wrapping_sub(retval);
        retval
    }
}

//------------------------------------------------------------------------------
// Entry point

#[cfg(target_feature = "neon")]
pub unsafe fn VP8LEncDspInitNEON() {
    unsafe {
        VP8LSubtractGreenFromBlueAndRed = Some(subtract_green_from_blue_and_red_neon);
        VP8LTransformColor = Some(transform_color_neon);
        VP8LCombinedShannonEntropy = Some(combined_shannon_entropy_neon);
    }
}

#[cfg(not(target_feature = "neon"))]
pub unsafe fn VP8LEncDspInitNEON() {}
