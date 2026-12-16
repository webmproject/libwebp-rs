// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! NEON variant of methods for lossless decoder

#![allow(edition_2024_expr_fragment_specifier)]

use crate::dsp::{
    vp8l_add_green_to_blue_and_red_rust, vp8l_convert_bgra_to_bgr_rust,
    vp8l_convert_bgra_to_rgb_rust, vp8l_convert_bgra_to_rgba_rust,
    vp8l_transform_color_inverse_rust, VP8LAddGreenToBlueAndRed, VP8LConvertBGRAToBGR,
    VP8LConvertBGRAToRGB, VP8LConvertBGRAToRGBA, VP8LMultipliers, VP8LPredictors,
    VP8LPredictorsAdd, VP8LPredictorsAdd_C, VP8LTransformColorInverse,
};
use crate::webp::format_constants::ARGB_BLACK;
use libc::c_int;
#[cfg(target_feature = "neon")]
use std::arch::aarch64::{
    int16x8_t, uint16x8_t, uint32x4_t, uint8x16_t, uint8x16x3_t, uint8x8_t, vabdq_u8, vadd_u8,
    vaddq_s16, vaddq_s8, vaddq_u8, vaddw_s8, vandq_u32, vbslq_u8, vcgt_u8, vcgtq_u8, vcleq_u32,
    vcombine_u8, vdup_n_u32, vdupq_laneq_u32, vdupq_n_u32, vextq_u16, vextq_u8, vget_high_u8,
    vget_lane_u32, vget_low_u8, vgetq_lane_u32, vhadd_u8, vhaddq_u8, vhsub_u8, vhsubq_u8, vld1_u32,
    vld1q_s16, vld1q_u32, vld1q_u8, vld4q_u8, vmovl_u8, vorrq_u32, vpaddlq_u16, vpaddlq_u8,
    vqdmulhq_s16, vqmovun_s16, vqtbl1q_u8, vreinterpret_s8_u8, vreinterpret_u32_u8,
    vreinterpret_u8_u32, vreinterpretq_s16_s8, vreinterpretq_s16_u16, vreinterpretq_s16_u8,
    vreinterpretq_s8_s16, vreinterpretq_s8_u32, vreinterpretq_s8_u8, vreinterpretq_u16_s8,
    vreinterpretq_u32_s16, vreinterpretq_u32_u16, vreinterpretq_u32_u8, vreinterpretq_u8_u32,
    vshlq_n_s16, vshrq_n_u16, vshrq_n_u32, vst1_lane_u32, vst1q_lane_u32, vst1q_u32, vst1q_u8,
    vst3q_u8, vsubl_u8,
};

//------------------------------------------------------------------------------
// Colorspace conversion functions

#[cfg(target_feature = "neon")]
const BGRA_TO_RGBA_SHUFFLE_16: [u8; 16] =
    [2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15];

#[cfg(target_feature = "neon")]
unsafe fn convert_bgra_to_rgba_neon(
    src: *const u32, // WEBP_RESTRICT
    num_pixels: c_int,
    dst: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        let shuffle = vld1q_u8(BGRA_TO_RGBA_SHUFFLE_16.as_ptr());
        let n = num_pixels.max(0) as usize;
        let mut i = 0usize;
        while i + 16 <= n {
            let p0 = vld1q_u8(src.add(i) as *const u8);
            let p1 = vld1q_u8(src.add(i + 4) as *const u8);
            let p2 = vld1q_u8(src.add(i + 8) as *const u8);
            let p3 = vld1q_u8(src.add(i + 12) as *const u8);
            vst1q_u8(dst.add(i * 4), vqtbl1q_u8(p0, shuffle));
            vst1q_u8(dst.add((i + 4) * 4), vqtbl1q_u8(p1, shuffle));
            vst1q_u8(dst.add((i + 8) * 4), vqtbl1q_u8(p2, shuffle));
            vst1q_u8(dst.add((i + 12) * 4), vqtbl1q_u8(p3, shuffle));
            i += 16;
        }
        while i + 4 <= n {
            let p0 = vld1q_u8(src.add(i) as *const u8);
            vst1q_u8(dst.add(i * 4), vqtbl1q_u8(p0, shuffle));
            i += 4;
        }
        if i < n {
            vp8l_convert_bgra_to_rgba_rust(src.add(i), (n - i) as c_int, dst.add(i * 4));
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn convert_bgra_to_bgr_neon(
    src: *const u32, // WEBP_RESTRICT
    num_pixels: c_int,
    dst: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        let safe_pixels = (num_pixels.max(0) & !15) as usize;
        for i in (0..safe_pixels).step_by(16) {
            let pixel = vld4q_u8(src.add(i) as *const u8);
            let tmp = uint8x16x3_t(pixel.0, pixel.1, pixel.2);
            vst3q_u8(dst.add(i * 3), tmp);
        }
        vp8l_convert_bgra_to_bgr_rust(
            src.add(safe_pixels),
            num_pixels & 15,
            dst.add(safe_pixels * 3),
        ); // left-overs
    }
}

#[cfg(target_feature = "neon")]
unsafe fn convert_bgra_to_rgb_neon(
    src: *const u32, // WEBP_RESTRICT
    num_pixels: c_int,
    dst: *mut u8, // WEBP_RESTRICT
) {
    unsafe {
        let safe_pixels = (num_pixels.max(0) & !15) as usize;
        for i in (0..safe_pixels).step_by(16) {
            let pixel = vld4q_u8(src.add(i) as *const u8);
            let tmp = uint8x16x3_t(pixel.2, pixel.1, pixel.0);
            vst3q_u8(dst.add(i * 3), tmp);
        }
        vp8l_convert_bgra_to_rgb_rust(
            src.add(safe_pixels),
            num_pixels & 15,
            dst.add(safe_pixels * 3),
        ); // left-overs
    }
}

// TODO: b/425837989 - Consider removing the WORK_AROUND_GCC version.
// #else  // WORK_AROUND_GCC

// // gcc-4.6.0 fallback

// static const uint8_t kRGBAShuffle[8] = { 2, 1, 0, 3, 6, 5, 4, 7 };

// static void convert_bgra_to_rgba_neon(const uint32_t* WEBP_RESTRICT src,
//                                    int num_pixels, uint8_t* WEBP_RESTRICT dst) {
//   const uint32_t* const end = src + (num_pixels & ~1);
//   const uint8x8_t shuffle = vld1_u8(kRGBAShuffle);
//   for (; src < end; src += 2) {
//     const uint8x8_t pixels = vld1_u8((uint8_t*)src);
//     vst1_u8(dst, vtbl1_u8(pixels, shuffle));
//     dst += 8;
//   }
//   VP8LConvertBGRAToRGBA_C(src, num_pixels & 1, dst);  // left-overs
// }

// static const uint8_t kBGRShuffle[3][8] = {
//   {  0,  1,  2,  4,  5,  6,  8,  9 },
//   { 10, 12, 13, 14, 16, 17, 18, 20 },
//   { 21, 22, 24, 25, 26, 28, 29, 30 }
// };

// static void convert_bgra_to_bgr_neon(const uint32_t* WEBP_RESTRICT src,
//                                   int num_pixels, uint8_t* WEBP_RESTRICT dst) {
//   const uint32_t* const end = src + (num_pixels & ~7);
//   const uint8x8_t shuffle0 = vld1_u8(kBGRShuffle[0]);
//   const uint8x8_t shuffle1 = vld1_u8(kBGRShuffle[1]);
//   const uint8x8_t shuffle2 = vld1_u8(kBGRShuffle[2]);
//   for (; src < end; src += 8) {
//     uint8x8x4_t pixels;
//     INIT_VECTOR4(pixels,
//                  vld1_u8((const uint8_t*)(src + 0)),
//                  vld1_u8((const uint8_t*)(src + 2)),
//                  vld1_u8((const uint8_t*)(src + 4)),
//                  vld1_u8((const uint8_t*)(src + 6)));
//     vst1_u8(dst +  0, vtbl4_u8(pixels, shuffle0));
//     vst1_u8(dst +  8, vtbl4_u8(pixels, shuffle1));
//     vst1_u8(dst + 16, vtbl4_u8(pixels, shuffle2));
//     dst += 8 * 3;
//   }
//   VP8LConvertBGRAToBGR_C(src, num_pixels & 7, dst);  // left-overs
// }

// static const uint8_t kRGBShuffle[3][8] = {
//   {  2,  1,  0,  6,  5,  4, 10,  9 },
//   {  8, 14, 13, 12, 18, 17, 16, 22 },
//   { 21, 20, 26, 25, 24, 30, 29, 28 }
// };

// static void convert_bgra_to_rgb_neon(const uint32_t* WEBP_RESTRICT src,
//                                   int num_pixels, uint8_t* WEBP_RESTRICT dst) {
//   const uint32_t* const end = src + (num_pixels & ~7);
//   const uint8x8_t shuffle0 = vld1_u8(kRGBShuffle[0]);
//   const uint8x8_t shuffle1 = vld1_u8(kRGBShuffle[1]);
//   const uint8x8_t shuffle2 = vld1_u8(kRGBShuffle[2]);
//   for (; src < end; src += 8) {
//     uint8x8x4_t pixels;
//     INIT_VECTOR4(pixels,
//                  vld1_u8((const uint8_t*)(src + 0)),
//                  vld1_u8((const uint8_t*)(src + 2)),
//                  vld1_u8((const uint8_t*)(src + 4)),
//                  vld1_u8((const uint8_t*)(src + 6)));
//     vst1_u8(dst +  0, vtbl4_u8(pixels, shuffle0));
//     vst1_u8(dst +  8, vtbl4_u8(pixels, shuffle1));
//     vst1_u8(dst + 16, vtbl4_u8(pixels, shuffle2));
//     dst += 8 * 3;
//   }
//   VP8LConvertBGRAToRGB_C(src, num_pixels & 7, dst);  // left-overs
// }

// #endif   // !WORK_AROUND_GCC

//------------------------------------------------------------------------------
// Predictor Transform

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn load_u32_as_u8(in_: u32) -> uint8x8_t {
    unsafe { vreinterpret_u8_u32(vdup_n_u32(in_)) }
}
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn load_u32p_as_u8(in_: *const u32) -> uint8x8_t {
    unsafe { vreinterpret_u8_u32(vld1_u32(in_)) }
}
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn loadq_u32_as_u8(in_: u32) -> uint8x16_t {
    unsafe { vreinterpretq_u8_u32(vdupq_n_u32(in_)) }
}
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn loadq_u32p_as_u8(in_: *const u32) -> uint8x16_t {
    unsafe { vreinterpretq_u8_u32(vld1q_u32(in_)) }
}
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn get_u8_as_u32(in_: uint8x8_t) -> u32 {
    unsafe { vget_lane_u32(vreinterpret_u32_u8(in_), 0) }
}
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn getq_u8_as_u32(in_: uint8x16_t) -> u32 {
    unsafe { vgetq_lane_u32(vreinterpretq_u32_u8(in_), 0) }
}
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn storeq_u8_as_u32p(out: *mut u32, in_: uint8x16_t) {
    unsafe { vst1q_u32(out, vreinterpretq_u32_u8(in_)) }
}
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn rotate32_left(l: uint8x16_t) -> uint8x16_t {
    unsafe {
        vextq_u8(l, l, 12) // D|C|B|A -> C|B|A|D
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn average2_u8_neon(a0: u32, a1: u32) -> uint8x8_t {
    unsafe {
        let a0 = load_u32_as_u8(a0);
        let a1 = load_u32_as_u8(a1);
        vhadd_u8(a0, a1)
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn clamped_add_subtract_half_neon(c0: u32, c1: u32, c2: u32) -> u32 {
    unsafe {
        let avg = average2_u8_neon(c0, c1);
        // Remove one to c2 when bigger than avg.
        let c2 = load_u32_as_u8(c2);
        let cmp = vcgt_u8(c2, avg);
        let c2_1 = vadd_u8(c2, cmp);
        // Compute half of the difference between avg and c2.
        let diff_avg = vreinterpret_s8_u8(vhsub_u8(avg, c2_1));
        // Compute the sum with avg and saturate.
        let avg_16 = vreinterpretq_s16_u16(vmovl_u8(avg));
        let res = vqmovun_s16(vaddw_s8(avg_16, diff_avg));
        let output = get_u8_as_u32(res);
        output
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn average2_neon(a0: u32, a1: u32) -> u32 {
    unsafe {
        let avg_u8x8 = average2_u8_neon(a0, a1);
        let avg = get_u8_as_u32(avg_u8x8);
        avg
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn average3_neon(a0: u32, a1: u32, a2: u32) -> u32 {
    unsafe {
        let avg0 = average2_u8_neon(a0, a2);
        let a1 = load_u32_as_u8(a1);
        let avg = get_u8_as_u32(vhadd_u8(avg0, a1));
        avg
    }
}

#[cfg(target_feature = "neon")]
unsafe fn predictor5_neon(left: *const u32, top: *const u32) -> u32 {
    unsafe { average3_neon(*left, *top, *top.offset(1)) }
}

#[cfg(target_feature = "neon")]
unsafe fn predictor6_neon(left: *const u32, top: *const u32) -> u32 {
    unsafe { average2_neon(*left, *top.offset(-1)) }
}

#[cfg(target_feature = "neon")]
unsafe fn predictor7_neon(left: *const u32, top: *const u32) -> u32 {
    unsafe { average2_neon(*left, *top) }
}

#[cfg(target_feature = "neon")]
unsafe fn predictor13_neon(left: *const u32, top: *const u32) -> u32 {
    unsafe { clamped_add_subtract_half_neon(*left, *top, *top.offset(-1)) }
}

// Batch versions of those functions.

/// Predictor0: ARGB_BLACK.
#[cfg(target_feature = "neon")]
unsafe fn predictor_add0_neon(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let black = vreinterpretq_u8_u32(vdupq_n_u32(ARGB_BLACK));
        let n = num_pixels.max(0) as usize;
        let mut i = 0usize;
        while i + 8 <= n {
            let s0 = loadq_u32p_as_u8(in_.add(i));
            let s1 = loadq_u32p_as_u8(in_.add(i + 4));
            storeq_u8_as_u32p(out.add(i), vaddq_u8(s0, black));
            storeq_u8_as_u32p(out.add(i + 4), vaddq_u8(s1, black));
            i += 8;
        }
        if i + 4 <= n {
            let s0 = loadq_u32p_as_u8(in_.add(i));
            storeq_u8_as_u32p(out.add(i), vaddq_u8(s0, black));
            i += 4;
        }
        if i < n {
            VP8LPredictorsAdd_C[0].expect("VP8LPredictorsAdd_C[0] must be set")(
                in_.add(i),
                if upper.is_null() { upper } else { upper.add(i) },
                (n - i) as c_int,
                out.add(i),
            );
        }
    }
}

/// Predictor1: left.
#[cfg(target_feature = "neon")]
unsafe fn predictor_add1_neon(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let zero = loadq_u32_as_u8(0);
        let n = num_pixels.max(0) as usize;
        let safe_pixels = n & !3;
        if safe_pixels > 0 {
            let mut prev = loadq_u32_as_u8(*out.offset(-1));
            let mut i = 0usize;
            while i < safe_pixels {
                // a | b | c | d
                let src = loadq_u32p_as_u8(in_.add(i));
                // 0 | a | b | c
                let shift0 = vextq_u8(zero, src, 12);
                // a | a + b | b + c | c + d
                let sum0 = vaddq_u8(src, shift0);
                // 0 | 0 | a | a + b
                let shift1 = vextq_u8(zero, sum0, 8);
                // a | a + b | a + b + c | a + b + c + d
                let sum1 = vaddq_u8(sum0, shift1);
                let res = vaddq_u8(sum1, prev);
                storeq_u8_as_u32p(out.add(i), res);
                prev = vreinterpretq_u8_u32(vdupq_laneq_u32::<3>(vreinterpretq_u32_u8(res)));
                i += 4;
            }
        }
        if safe_pixels < n {
            VP8LPredictorsAdd_C[1].expect("VP8LPredictorsAdd_C[1] must be set")(
                in_.add(safe_pixels),
                if upper.is_null() { upper } else { upper.add(safe_pixels) },
                (n - safe_pixels) as c_int,
                out.add(safe_pixels),
            );
        }
    }
}

/// Macro that adds 32-bit integers from IN using mod 256 arithmetic
/// per 8 bit channel.
macro_rules! generate_predictor_1 {
    ($predictor_add_name:ident, $x:literal, $offset:expr) => {
        #[cfg(target_feature = "neon")]
        unsafe fn $predictor_add_name(
            in_: *const u32,
            upper: *const u32,
            num_pixels: c_int,
            out: *mut u32, //WEBP_RESTRICT
        ) {
            unsafe {
                let n = num_pixels.max(0) as usize;
                let mut i = 0usize;
                while i + 8 <= n {
                    let s0 = loadq_u32p_as_u8(in_.add(i));
                    let o0 = loadq_u32p_as_u8(upper.offset(i as isize + $offset));
                    let s1 = loadq_u32p_as_u8(in_.add(i + 4));
                    let o1 = loadq_u32p_as_u8(upper.offset(i as isize + 4 + $offset));
                    storeq_u8_as_u32p(out.add(i), vaddq_u8(s0, o0));
                    storeq_u8_as_u32p(out.add(i + 4), vaddq_u8(s1, o1));
                    i += 8;
                }
                if i + 4 <= n {
                    let s0 = loadq_u32p_as_u8(in_.add(i));
                    let o0 = loadq_u32p_as_u8(upper.offset(i as isize + $offset));
                    storeq_u8_as_u32p(out.add(i), vaddq_u8(s0, o0));
                    i += 4;
                }
                if i < n {
                    VP8LPredictorsAdd_C[$x].expect("VP8LPredictorsAdd_C[$x] must be set")(
                        in_.add(i),
                        upper.add(i),
                        (n - i) as c_int,
                        out.add(i),
                    );
                }
            }
        }
    };
}

/// Predictor2: Top.
generate_predictor_1!(predictor_add2_neon, 2, 0);
/// Predictor3: Top-right.
generate_predictor_1!(predictor_add3_neon, 3, 1);
/// Predictor4: Top-left.
generate_predictor_1!(predictor_add4_neon, 4, -1);

/// Predictor5: average(average(left, TR), T)
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn do_pred5<const LANE: c_int>(
    i: c_int,
    l: uint8x16_t,
    tr: uint8x16_t,
    t: uint8x16_t,
    src: uint8x16_t,
    out: *mut u32, //WEBP_RESTRICT
) -> uint8x16_t {
    unsafe {
        let avg_ltr = vhaddq_u8(l, tr);
        let avg = vhaddq_u8(avg_ltr, t);
        let res = vaddq_u8(avg, src);
        vst1q_lane_u32(out.offset((i + LANE) as isize), vreinterpretq_u32_u8(res), LANE);
        rotate32_left(res)
    }
}

#[cfg(target_feature = "neon")]
unsafe fn predictor_add5_neon(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, //WEBP_RESTRICT
) {
    unsafe {
        let mut l = loadq_u32_as_u8(*out.offset(-1));
        let safe_pixels = (num_pixels.max(0) & !3) as usize;
        for i in (0..safe_pixels).step_by(4) {
            let i = i as c_int;
            let src = loadq_u32p_as_u8(in_.offset(i as isize));
            let t = loadq_u32p_as_u8(upper.offset(i as isize + 0));
            let tr = loadq_u32p_as_u8(upper.offset(i as isize + 1));
            l = do_pred5::<0>(i, l, tr, t, src, out);
            l = do_pred5::<1>(i, l, tr, t, src, out);
            l = do_pred5::<2>(i, l, tr, t, src, out);
            l = do_pred5::<3>(i, l, tr, t, src, out);
        }
        VP8LPredictorsAdd_C[5].expect("VP8LPredictorsAdd_C[5] must be set")(
            in_.offset(safe_pixels as isize),
            upper.offset(safe_pixels as isize),
            num_pixels - safe_pixels as c_int,
            out.offset(safe_pixels as isize),
        );
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn do_pred67<const LANE: c_int>(
    i: c_int,
    l: uint8x16_t,
    top: uint8x16_t,
    src: uint8x16_t,
    out: *mut u32, //WEBP_RESTRICT
) -> uint8x16_t {
    unsafe {
        let avg = vhaddq_u8(l, top);
        let res = vaddq_u8(avg, src);
        vst1q_lane_u32(out.offset((i + LANE) as isize), vreinterpretq_u32_u8(res), LANE);
        rotate32_left(res)
    }
}

/// Predictor6: average(left, TL)
#[cfg(target_feature = "neon")]
unsafe fn predictor_add6_neon(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, //WEBP_RESTRICT
) {
    unsafe {
        let mut l = loadq_u32_as_u8(*out.offset(-1));
        let safe_pixels = (num_pixels.max(0) & !3) as usize;
        for i in (0..safe_pixels).step_by(4) {
            let i = i as c_int;
            let src = loadq_u32p_as_u8(in_.offset(i as isize));
            let top = loadq_u32p_as_u8(upper.offset(i as isize - 1));
            l = do_pred67::<0>(i, l, top, src, out);
            l = do_pred67::<1>(i, l, top, src, out);
            l = do_pred67::<2>(i, l, top, src, out);
            l = do_pred67::<3>(i, l, top, src, out);
        }
        VP8LPredictorsAdd_C[6].expect("VP8LPredictorsAdd_C[6] must be set")(
            in_.offset(safe_pixels as isize),
            upper.offset(safe_pixels as isize),
            num_pixels - safe_pixels as c_int,
            out.offset(safe_pixels as isize),
        );
    }
}

/// Predictor7: average(left, T)
#[cfg(target_feature = "neon")]
unsafe fn predictor_add7_neon(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, //WEBP_RESTRICT
) {
    unsafe {
        let mut l = loadq_u32_as_u8(*out.offset(-1));
        let safe_pixels = (num_pixels.max(0) & !3) as usize;
        for i in (0..safe_pixels).step_by(4) {
            let i = i as c_int;
            let src = loadq_u32p_as_u8(in_.offset(i as isize));
            let top = loadq_u32p_as_u8(upper.offset(i as isize));
            l = do_pred67::<0>(i, l, top, src, out);
            l = do_pred67::<1>(i, l, top, src, out);
            l = do_pred67::<2>(i, l, top, src, out);
            l = do_pred67::<3>(i, l, top, src, out);
        }
        VP8LPredictorsAdd_C[7].expect("VP8LPredictorsAdd_C[7] must be set")(
            in_.offset(safe_pixels as isize),
            upper.offset(safe_pixels as isize),
            num_pixels - safe_pixels as c_int,
            out.offset(safe_pixels as isize),
        );
    }
}

macro_rules! generate_predictor_2 {
    ($predictor_add_name:ident, $x:literal, $offset:expr) => {
        #[cfg(target_feature = "neon")]
        unsafe fn $predictor_add_name(
            in_: *const u32,
            upper: *const u32,
            num_pixels: c_int,
            out: *mut u32, //WEBP_RESTRICT
        ) {
            unsafe {
                let safe_pixels = (num_pixels.max(0) & !3) as usize;
                for i in (0..safe_pixels).step_by(4) {
                    let src = loadq_u32p_as_u8(in_.offset(i as isize));
                    let t_other = loadq_u32p_as_u8(upper.offset(i as isize + $offset));
                    let t = loadq_u32p_as_u8(upper.offset(i as isize));
                    let avg = vhaddq_u8(t, t_other);
                    let res = vaddq_u8(avg, src);
                    storeq_u8_as_u32p(out.offset(i as isize), res);
                }
                VP8LPredictorsAdd_C[$x].expect("VP8LPredictorsAdd_C[$x] must be set")(
                    in_.offset(safe_pixels as isize),
                    upper.offset(safe_pixels as isize),
                    num_pixels - safe_pixels as c_int,
                    out.offset(safe_pixels as isize),
                );
            }
        }
    };
}

/// Predictor8: average TL T.
generate_predictor_2!(predictor_add8_neon, 8, -1);
/// Predictor9: average T TR.
generate_predictor_2!(predictor_add9_neon, 9, 1);

/// Predictor10: average of (average of (L,TL), average of (T, TR)).
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn do_pred10<const LANE: c_int>(
    i: c_int,
    l: uint8x16_t,
    tl: uint8x16_t,
    avg_ttr: uint8x16_t,
    src: uint8x16_t,
    out: *mut u32, //WEBP_RESTRICT
) -> uint8x16_t {
    unsafe {
        let avg_ltl = vhaddq_u8(l, tl);
        let avg = vhaddq_u8(avg_ttr, avg_ltl);
        let res = vaddq_u8(avg, src);
        vst1q_lane_u32(out.offset((i + LANE) as isize), vreinterpretq_u32_u8(res), LANE);
        rotate32_left(res)
    }
}

#[cfg(target_feature = "neon")]
unsafe fn predictor_add10_neon(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, //WEBP_RESTRICT
) {
    unsafe {
        let mut l = loadq_u32_as_u8(*out.offset(-1));
        let safe_pixels = (num_pixels.max(0) & !3) as usize;
        for chunk in (0..safe_pixels).step_by(4) {
            let i = chunk as c_int;
            let src = loadq_u32p_as_u8(in_.offset(i as isize));
            let tl = loadq_u32p_as_u8(upper.offset(i as isize - 1));
            let t = loadq_u32p_as_u8(upper.offset(i as isize));
            let tr = loadq_u32p_as_u8(upper.offset(i as isize + 1));
            let avg_ttr = vhaddq_u8(t, tr);
            l = do_pred10::<0>(i, l, tl, avg_ttr, src, out);
            l = do_pred10::<1>(i, l, tl, avg_ttr, src, out);
            l = do_pred10::<2>(i, l, tl, avg_ttr, src, out);
            l = do_pred10::<3>(i, l, tl, avg_ttr, src, out);
        }
        VP8LPredictorsAdd_C[10].expect("VP8LPredictorsAdd_C[10] must be set")(
            in_.offset(safe_pixels as isize),
            upper.offset(safe_pixels as isize),
            num_pixels - safe_pixels as c_int,
            out.offset(safe_pixels as isize),
        );
    }
}

/// Predictor11: select.
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn do_pred11<const LANE: c_int>(
    i: c_int,
    l: uint8x16_t,
    tl: uint8x16_t,
    sum_tin: uint8x16_t,
    pb: uint32x4_t,
    src: uint8x16_t,
    out: *mut u32, //WEBP_RESTRICT
) -> uint8x16_t {
    unsafe {
        let sum_lin = vaddq_u8(l, src); /* in + L */
        let p_ltl = vabdq_u8(l, tl); /* |L - TL| */
        let sum_ltl = vpaddlq_u8(p_ltl);
        let pa = vpaddlq_u16(sum_ltl);
        let mask = vcleq_u32(pa, pb);
        let res = vbslq_u8(vreinterpretq_u8_u32(mask), sum_tin, sum_lin);
        vst1q_lane_u32(out.offset((i + LANE) as isize), vreinterpretq_u32_u8(res), LANE);
        rotate32_left(res)
    }
}

#[cfg(target_feature = "neon")]
unsafe fn predictor_add11_neon(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, //WEBP_RESTRICT
) {
    unsafe {
        let mut l = loadq_u32_as_u8(*out.offset(-1));
        let safe_pixels = (num_pixels.max(0) & !3) as usize;
        for chunk in (0..safe_pixels).step_by(4) {
            let i = chunk as c_int;
            let t = loadq_u32p_as_u8(upper.offset(i as isize));
            let tl = loadq_u32p_as_u8(upper.offset(i as isize - 1));
            let p_ttl = vabdq_u8(t, tl); // |T - TL|
            let sum_ttl = vpaddlq_u8(p_ttl);
            let pb = vpaddlq_u16(sum_ttl);
            let src = loadq_u32p_as_u8(in_.offset(i as isize));
            let sum_tin = vaddq_u8(t, src); // in + T
            l = do_pred11::<0>(i, l, tl, sum_tin, pb, src, out);
            l = do_pred11::<1>(i, l, tl, sum_tin, pb, src, out);
            l = do_pred11::<2>(i, l, tl, sum_tin, pb, src, out);
            l = do_pred11::<3>(i, l, tl, sum_tin, pb, src, out);
        }
        VP8LPredictorsAdd_C[11].expect("VP8LPredictorsAdd_C[11] must be set")(
            in_.offset(safe_pixels as isize),
            upper.offset(safe_pixels as isize),
            num_pixels - safe_pixels as c_int,
            out.offset(safe_pixels as isize),
        );
    }
}

/// Predictor12: ClampedAddSubtractFull.
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn do_pred12<const OFFSET: isize, const IS_HIGH: bool, const LANE_IDX: i32>(
    i: c_int,
    diff: int16x8_t,
    l: uint16x8_t,
    src: uint8x16_t,
    out: *mut u32, //WEBP_RESTRICT
) -> uint16x8_t {
    unsafe {
        let pred = vqmovun_s16(vaddq_s16(vreinterpretq_s16_u16(l), diff));
        let res = vadd_u8(pred, if IS_HIGH { vget_high_u8(src) } else { vget_low_u8(src) });
        let res16 = vmovl_u8(res);
        vst1_lane_u32(out.offset(i as isize + OFFSET), vreinterpret_u32_u8(res), LANE_IDX);
        /* rotate in the left predictor for next iteration */
        vextq_u16(res16, res16, 4)
    }
}

#[cfg(target_feature = "neon")]
unsafe fn predictor_add12_neon(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, //WEBP_RESTRICT
) {
    unsafe {
        let mut l = vmovl_u8(load_u32_as_u8(*out.offset(-1)));
        let safe_pixels = (num_pixels.max(0) & !3) as usize;
        for chunk in (0..safe_pixels).step_by(4) {
            let i = chunk as c_int;
            // load four pixels of source
            let src = loadq_u32p_as_u8(in_.offset(i as isize));
            // precompute the difference T - TL once for all, stored as s16
            let tl = loadq_u32p_as_u8(upper.offset(i as isize - 1));
            let t = loadq_u32p_as_u8(upper.offset(i as isize));
            let diff_lo = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(t), vget_low_u8(tl)));
            let diff_hi = vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(t), vget_high_u8(tl)));
            // loop over the four reconstructed pixels
            l = do_pred12::</* OFFSET= */ 0, /* IS_HIGH= */ false, /* LANE_IDX= */ 0>(
                i, diff_lo, l, src, out,
            );
            l = do_pred12::</* OFFSET= */ 1, /* IS_HIGH= */ false, /* LANE_IDX= */ 1>(
                i, diff_lo, l, src, out,
            );
            l = do_pred12::</* OFFSET= */ 2, /* IS_HIGH= */ true, /* LANE_IDX= */ 0>(
                i, diff_hi, l, src, out,
            );
            l = do_pred12::</* OFFSET= */ 3, /* IS_HIGH= */ true, /* LANE_IDX= */ 1>(
                i, diff_hi, l, src, out,
            );
        }
        VP8LPredictorsAdd_C[12].expect("VP8LPredictorsAdd_C[12] must be set")(
            in_.offset(safe_pixels as isize),
            upper.offset(safe_pixels as isize),
            num_pixels - safe_pixels as c_int,
            out.offset(safe_pixels as isize),
        );
    }
}

/// Predictor13: ClampedAddSubtractHalf
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn do_pred13<const OFFSET: isize, const LANE_IDX: i32>(
    i: c_int,
    low_or_hi: unsafe fn(uint8x16_t) -> uint8x8_t,
    l: uint8x16_t,
    t: uint8x16_t,
    tl: uint8x16_t,
    src: uint8x16_t,
    out: *mut u32, //WEBP_RESTRICT
) -> uint8x16_t {
    unsafe {
        let avg = vhaddq_u8(l, t);
        let cmp = vcgtq_u8(tl, avg);
        let tl_1 = vaddq_u8(tl, cmp);
        /* Compute half of the difference between avg and TL'. */
        let diff_avg = vreinterpret_s8_u8(low_or_hi(vhsubq_u8(avg, tl_1)));
        /* Compute the sum with avg and saturate. */
        let avg_16 = vreinterpretq_s16_u16(vmovl_u8(low_or_hi(avg)));
        let delta = vqmovun_s16(vaddw_s8(avg_16, diff_avg));
        let res = vadd_u8(low_or_hi(src), delta);
        let res2 = vcombine_u8(res, res);
        vst1_lane_u32(out.offset(i as isize + OFFSET), vreinterpret_u32_u8(res), LANE_IDX);
        rotate32_left(res2)
    }
}

#[cfg(target_feature = "neon")]
unsafe fn predictor_add13_neon(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, //WEBP_RESTRICT
) {
    unsafe {
        let mut l = loadq_u32_as_u8(*out.offset(-1));
        let safe_pixels = (num_pixels.max(0) & !3) as usize;
        for chunk in (0..safe_pixels).step_by(4) {
            let i = chunk as c_int;
            let src = loadq_u32p_as_u8(in_.offset(i as isize));
            let t = loadq_u32p_as_u8(upper.offset(i as isize));
            let tl = loadq_u32p_as_u8(upper.offset(i as isize - 1));
            l = do_pred13::</* OFFSET= */ 0, /* LANE_IDX= */ 0>(i, vget_low_u8, l, t, tl, src, out);
            l = do_pred13::</* OFFSET= */ 1, /* LANE_IDX= */ 1>(i, vget_low_u8, l, t, tl, src, out);
            l = do_pred13::</* OFFSET= */ 2, /* LANE_IDX= */ 0>(
                i,
                vget_high_u8,
                l,
                t,
                tl,
                src,
                out,
            );
            l = do_pred13::</* OFFSET= */ 3, /* LANE_IDX= */ 1>(
                i,
                vget_high_u8,
                l,
                t,
                tl,
                src,
                out,
            );
        }
        VP8LPredictorsAdd_C[13].expect("VP8LPredictorsAdd_C[13] must be set")(
            in_.offset(safe_pixels as isize),
            upper.offset(safe_pixels as isize),
            num_pixels - safe_pixels as c_int,
            out.offset(safe_pixels as isize),
        );
    }
}

//------------------------------------------------------------------------------
// Subtract-Green Transform

/// 255 = byte will be zeroed
#[cfg(target_feature = "neon")]
const GREEN_SHUFFLE_16: [u8; 16] =
    [1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255];

#[cfg(target_feature = "neon")]
unsafe fn add_green_to_blue_and_red_neon(src: *const u32, num_pixels: c_int, dst: *mut u32) {
    unsafe {
        let shuffle = vld1q_u8(GREEN_SHUFFLE_16.as_ptr());
        let n = num_pixels.max(0) as usize;
        let mut i = 0usize;
        while i + 8 <= n {
            let p0 = vld1q_u8(src.add(i) as *const u8);
            let p1 = vld1q_u8(src.add(i + 4) as *const u8);
            let g0 = vqtbl1q_u8(p0, shuffle);
            let g1 = vqtbl1q_u8(p1, shuffle);
            vst1q_u8(dst.add(i) as *mut u8, vaddq_u8(p0, g0));
            vst1q_u8(dst.add(i + 4) as *mut u8, vaddq_u8(p1, g1));
            i += 8;
        }
        if i + 4 <= n {
            let p0 = vld1q_u8(src.add(i) as *const u8);
            let g0 = vqtbl1q_u8(p0, shuffle);
            vst1q_u8(dst.add(i) as *mut u8, vaddq_u8(p0, g0));
            i += 4;
        }
        if i < n {
            vp8l_add_green_to_blue_and_red_rust(src.add(i), (n - i) as c_int, dst.add(i));
        }
    }
}

//------------------------------------------------------------------------------
// Color Transform

#[cfg(target_feature = "neon")]
const K0G0G_16: [u8; 16] = [255, 1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13];

#[cfg(target_feature = "neon")]
unsafe fn transform_color_inverse_neon(
    m: *const VP8LMultipliers,
    src: *const u32,
    num_pixels: c_int,
    dst: *mut u32,
) {
    unsafe {
        /// sign-extended multiplying constants, pre-shifted by 6.
        #[inline(always)]
        fn cst(x: u8) -> i16 {
            ((x as i16) << 8) >> 6
        }
        let rb = [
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
        let b2 = [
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
        let shuffle = vld1q_u8(K0G0G_16.as_ptr());
        let mask_ag = vdupq_n_u32(0xff00ff00u32);
        let safe_pixels = (num_pixels.max(0) & !3) as usize;
        for chunk in (0..safe_pixels).step_by(4) {
            let i = chunk as isize;
            let in_ = vld1q_u8(src.offset(i) as *const u8);
            let a0g0 = vandq_u32(vreinterpretq_u32_u8(in_), mask_ag);
            // 0 g 0 g
            let greens = vqtbl1q_u8(in_, shuffle);
            // x dr  x db1
            let a = vqdmulhq_s16(vreinterpretq_s16_u8(greens), mults_rb);
            // x r'  x   b'
            let b = vaddq_s8(vreinterpretq_s8_u8(in_), vreinterpretq_s8_s16(a));
            // r' 0   b' 0
            let c = vshlq_n_s16(vreinterpretq_s16_s8(b), 8);
            // x db2  0  0
            let d = vqdmulhq_s16(c, mults_b2);
            // 0  x db2  0
            let e = vshrq_n_u32(vreinterpretq_u32_s16(d), 8);
            // r' x  b'' 0
            let f = vaddq_s8(vreinterpretq_s8_u32(e), vreinterpretq_s8_s16(c));
            // 0  r'  0  b''
            let g = vshrq_n_u16(vreinterpretq_u16_s8(f), 8);
            let out = vorrq_u32(vreinterpretq_u32_u16(g), a0g0);
            vst1q_u32(dst.offset(i), out);
        }
        // Fall-back to C-version for left-overs.
        if safe_pixels < num_pixels.max(0) as usize {
            vp8l_transform_color_inverse_rust(
                m,
                src.add(safe_pixels),
                num_pixels - safe_pixels as c_int,
                dst.add(safe_pixels),
            );
        }
    }
}

//------------------------------------------------------------------------------
// Entry point

#[cfg(target_feature = "neon")]
pub unsafe fn VP8LDspInitNEON() {
    {
        let vp8l_predictors: &mut [crate::dsp::VP8LPredictorFunc] =
            unsafe { &mut *&raw mut VP8LPredictors };
        vp8l_predictors[5] = Some(predictor5_neon);
        vp8l_predictors[6] = Some(predictor6_neon);
        vp8l_predictors[7] = Some(predictor7_neon);
        vp8l_predictors[13] = Some(predictor13_neon);
    }

    {
        let vp8l_predictors_add: &mut [crate::dsp::VP8LPredictorAddSubFunc] =
            unsafe { &mut *&raw mut VP8LPredictorsAdd };
        vp8l_predictors_add[0] = Some(predictor_add0_neon);
        vp8l_predictors_add[1] = Some(predictor_add1_neon);
        vp8l_predictors_add[2] = Some(predictor_add2_neon);
        vp8l_predictors_add[3] = Some(predictor_add3_neon);
        vp8l_predictors_add[4] = Some(predictor_add4_neon);
        vp8l_predictors_add[5] = Some(predictor_add5_neon);
        vp8l_predictors_add[6] = Some(predictor_add6_neon);
        vp8l_predictors_add[7] = Some(predictor_add7_neon);
        vp8l_predictors_add[8] = Some(predictor_add8_neon);
        vp8l_predictors_add[9] = Some(predictor_add9_neon);
        vp8l_predictors_add[10] = Some(predictor_add10_neon);
        vp8l_predictors_add[11] = Some(predictor_add11_neon);
        vp8l_predictors_add[12] = Some(predictor_add12_neon);
        vp8l_predictors_add[13] = Some(predictor_add13_neon);
    }

    unsafe {
        VP8LConvertBGRAToRGBA = Some(convert_bgra_to_rgba_neon);
        VP8LConvertBGRAToBGR = Some(convert_bgra_to_bgr_neon);
        VP8LConvertBGRAToRGB = Some(convert_bgra_to_rgb_neon);

        VP8LAddGreenToBlueAndRed = Some(add_green_to_blue_and_red_neon);
        VP8LTransformColorInverse = Some(transform_color_inverse_neon);
    }
}

#[cfg(not(target_feature = "neon"))]
pub fn VP8LDspInitNEON() {}
