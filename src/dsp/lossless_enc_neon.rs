// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! NEON variant of methods for lossless encoder

use crate::dsp::{
    VP8LMultipliers, VP8LSubtractGreenFromBlueAndRed, VP8LSubtractGreenFromBlueAndRed_C,
    VP8LTransformColor, VP8LTransformColor_C,
};
use libc::c_int;
#[cfg(target_feature = "neon")]
use std::arch::aarch64::{
    uint8x16_t, uint8x8_t, vaddq_s8, vandq_u32, vcombine_u8, vdupq_n_u32, vget_high_u8,
    vget_low_u8, vld1_u8, vld1q_s16, vld1q_u8, vqdmulhq_s16, vreinterpretq_s16_u8,
    vreinterpretq_s8_s16, vreinterpretq_s8_u32, vreinterpretq_s8_u8, vreinterpretq_u32_s16,
    vreinterpretq_u32_s8, vshlq_n_s16, vshrq_n_u32, vst1q_s8, vst1q_u8, vsubq_s8, vsubq_u8,
    vtbl1_u8,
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
// Entry point

#[cfg(target_feature = "neon")]
pub unsafe fn VP8LEncDspInitNEON() {
    unsafe {
        VP8LSubtractGreenFromBlueAndRed = Some(subtract_green_from_blue_and_red_neon);
        VP8LTransformColor = Some(transform_color_neon);
    }
}

#[cfg(not(target_feature = "neon"))]
pub unsafe fn VP8LEncDspInitNEON() {}
