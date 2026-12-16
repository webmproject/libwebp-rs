// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! NEON variant of methods for lossless encoder

use crate::dsp::{
    kSLog2Table, vp8l_fast_s_log2, VP8LAddVector, VP8LAddVectorEq, VP8LBitEntropy,
    VP8LBundleColorMap, VP8LBundleColorMap_C, VP8LCollectColorBlueTransforms,
    VP8LCollectColorBlueTransforms_C, VP8LCollectColorRedTransforms,
    VP8LCollectColorRedTransforms_C, VP8LCombinedShannonEntropy, VP8LGetCombinedEntropyUnrefined,
    VP8LGetEntropyUnrefined, VP8LMultipliers, VP8LPredictorsSub, VP8LPredictorsSub_C, VP8LStreaks,
    VP8LSubtractGreenFromBlueAndRed, VP8LSubtractGreenFromBlueAndRed_C, VP8LTransformColor,
    VP8LTransformColor_C, VP8LVectorMismatch, WEBP_AARCH64,
};
use crate::enc::VP8L_NON_TRIVIAL_SYM;
use crate::webp::format_constants::ARGB_BLACK;
use libc::c_int;
#[cfg(target_feature = "neon")]
use std::arch::aarch64::{
    uint32x4_t, uint8x16_t, uint8x16x4_t, vabdq_u8, vaddq_s16, vaddq_s8, vaddq_u32, vaddq_u8,
    vaddvq_u32, vaddw_s8, vandq_u32, vandq_u8, vbslq_u8, vceqq_u32, vcgtq_u32, vcgtq_u8,
    vcombine_u8, vdup_n_s8, vdupq_n_s8, vdupq_n_u32, vdupq_n_u8, veorq_u32, vextq_u32,
    vget_high_u8, vget_lane_u64, vget_low_s8, vget_low_u8, vgetq_lane_u16, vgetq_lane_u32,
    vgetq_lane_u64, vhaddq_u8, vhsubq_u8, vld1q_s16, vld1q_u32, vld1q_u8, vld2q_u8, vld4_u8,
    vld4q_u8, vmaxq_u32, vmaxvq_u32, vmovl_u8, vmovn_u32, vmull_high_s8, vmull_s8, vorrq_u32,
    vorrq_u8, vpaddlq_u16, vpaddlq_u8, vpaddq_u8, vqdmulhq_s16, vqmovun_s16, vqtbl1q_u8,
    vreinterpret_s8_u8, vreinterpret_u64_u16, vreinterpret_u64_u8, vreinterpret_u8_s8,
    vreinterpretq_s16_u16, vreinterpretq_s16_u8, vreinterpretq_s8_s16, vreinterpretq_s8_u32,
    vreinterpretq_s8_u8, vreinterpretq_u16_u32, vreinterpretq_u16_u8, vreinterpretq_u32_s16,
    vreinterpretq_u32_s8, vreinterpretq_u32_u8, vreinterpretq_u64_u32, vreinterpretq_u64_u8,
    vreinterpretq_u8_s8, vreinterpretq_u8_u16, vreinterpretq_u8_u32, vshlq_n_s16, vshlq_n_u8,
    vshrn_high_n_s16, vshrn_n_s16, vshrq_n_u32, vst1q_s8, vst1q_u32, vst1q_u8, vst4q_u8,
    vsub_u8, vsubl_u8, vsubq_s8, vsubq_u8, vtstq_u32, vuzp1q_u16, vuzp1q_u8,
};
use std::ptr;

//------------------------------------------------------------------------------
// Subtract-Green Transform

/// 255 = byte will be zeroed
#[cfg(target_feature = "neon")]
const GREEN_SHUFFLE_16: [u8; 16] = [1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255];

#[cfg(target_feature = "neon")]
unsafe fn subtract_green_from_blue_and_red_neon(mut argb_data: *mut u32, num_pixels: c_int) {
    unsafe {
        let shuffle = vld1q_u8(GREEN_SHUFFLE_16.as_ptr());
        let mut i = 0;
        while i + 8 <= num_pixels {
            let p0 = vld1q_u8(argb_data.add(i as usize) as *const u8);
            let p1 = vld1q_u8(argb_data.add(i as usize + 4) as *const u8);
            let g0 = vqtbl1q_u8(p0, shuffle);
            let g1 = vqtbl1q_u8(p1, shuffle);
            vst1q_u8(argb_data.add(i as usize) as *mut u8, vsubq_u8(p0, g0));
            vst1q_u8(argb_data.add(i as usize + 4) as *mut u8, vsubq_u8(p1, g1));
            i += 8;
        }
        if i + 4 <= num_pixels {
            let p0 = vld1q_u8(argb_data.add(i as usize) as *const u8);
            let g0 = vqtbl1q_u8(p0, shuffle);
            vst1q_u8(argb_data.add(i as usize) as *mut u8, vsubq_u8(p0, g0));
            i += 4;
        }
        if i < num_pixels {
            argb_data = argb_data.add(i as usize);
            VP8LSubtractGreenFromBlueAndRed_C(argb_data, num_pixels - i);
        }
    }
}

//------------------------------------------------------------------------------
// Color Transform

#[cfg(target_feature = "neon")]
const K0G0G_16: [u8; 16] = [255, 1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13];

#[cfg(target_feature = "neon")]
unsafe fn transform_color_neon(
    m: *const VP8LMultipliers, // WEBP_RESTRICT
    argb_data: *mut u32,       // WEBP_RESTRICT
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

        let shuffle = vld1q_u8(K0G0G_16.as_ptr());
        let mask_rb = vdupq_n_u32(0x00ff00ffu32); // red-blue masks

        let mut i = 0;
        while i + 4 <= num_pixels {
            let in_ = vld1q_u8(argb_data.add(i as usize) as *const u8);
            // 0 g 0 g
            let greens = vqtbl1q_u8(in_, shuffle);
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
        if i < num_pixels {
            VP8LTransformColor_C(m, argb_data.add(i as usize), num_pixels - i);
        }
    }
}

//------------------------------------------------------------------------------
// Color Transform Histogram Collection (16-pixel vld4q_u8 + 2-bank histo)

#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn merge_histo_256_neon(dst: *mut u32, src: *const u32) {
    unsafe {
        let mut i = 0usize;
        while i < 256 {
            let a0 = vld1q_u32(dst.add(i));
            let b0 = vld1q_u32(src.add(i));
            let a1 = vld1q_u32(dst.add(i + 4));
            let b1 = vld1q_u32(src.add(i + 4));
            let a2 = vld1q_u32(dst.add(i + 8));
            let b2 = vld1q_u32(src.add(i + 8));
            let a3 = vld1q_u32(dst.add(i + 12));
            let b3 = vld1q_u32(src.add(i + 12));
            vst1q_u32(dst.add(i), vaddq_u32(a0, b0));
            vst1q_u32(dst.add(i + 4), vaddq_u32(a1, b1));
            vst1q_u32(dst.add(i + 8), vaddq_u32(a2, b2));
            vst1q_u32(dst.add(i + 12), vaddq_u32(a3, b3));
            i += 16;
        }
    }
}

#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn accum_u64_2bank(w: u64, h0: *mut u32, h1: *mut u32) {
    unsafe {
        *h0.add((w & 0xff) as usize) += 1;
        *h1.add(((w >> 8) & 0xff) as usize) += 1;
        *h0.add(((w >> 16) & 0xff) as usize) += 1;
        *h1.add(((w >> 24) & 0xff) as usize) += 1;
        *h0.add(((w >> 32) & 0xff) as usize) += 1;
        *h1.add(((w >> 40) & 0xff) as usize) += 1;
        *h0.add(((w >> 48) & 0xff) as usize) += 1;
        *h1.add((w >> 56) as usize) += 1;
    }
}

#[cfg(target_feature = "neon")]
unsafe fn collect_color_blue_transforms_neon(
    argb: *const u32, // WEBP_RESTRICT
    stride: c_int,
    tile_width: c_int,
    tile_height: c_int,
    green_to_blue: c_int,
    red_to_blue: c_int,
    histo: *mut u32,
) {
    unsafe {
        if tile_width >= 8 {
            let mg_q = vdupq_n_s8(green_to_blue as i8);
            let mg_d = vdup_n_s8(green_to_blue as i8);
            let mr_q = vdupq_n_s8(red_to_blue as i8);
            let mr_d = vdup_n_s8(red_to_blue as i8);
            let use_2bank = (tile_width as usize * tile_height as usize) >= 256;
            let mut h1 = [0u32; 256];
            let h1_ptr = if use_2bank { h1.as_mut_ptr() } else { histo };

            for y in 0..tile_height {
                let src = argb.offset(y as isize * stride as isize);
                let mut x = 0;
                while x + 16 <= tile_width {
                    let px = vld4q_u8(src.add(x as usize) as *const u8);
                    let g = vreinterpretq_s8_u8(px.1);
                    let r = vreinterpretq_s8_u8(px.2);
                    let dg = vshrn_high_n_s16::<5>(
                        vshrn_n_s16::<5>(vmull_s8(vget_low_s8(g), mg_d)),
                        vmull_high_s8(g, mg_q),
                    );
                    let dr = vshrn_high_n_s16::<5>(
                        vshrn_n_s16::<5>(vmull_s8(vget_low_s8(r), mr_d)),
                        vmull_high_s8(r, mr_q),
                    );
                    let nb = vsubq_u8(
                        vsubq_u8(px.0, vreinterpretq_u8_s8(dg)),
                        vreinterpretq_u8_s8(dr),
                    );
                    let nb64 = vreinterpretq_u64_u8(nb);
                    accum_u64_2bank(vgetq_lane_u64(nb64, 0), histo, h1_ptr);
                    accum_u64_2bank(vgetq_lane_u64(nb64, 1), histo, h1_ptr);
                    x += 16;
                }
                if x + 8 <= tile_width {
                    let px = vld4_u8(src.add(x as usize) as *const u8);
                    let dg = vshrn_n_s16::<5>(vmull_s8(vreinterpret_s8_u8(px.1), mg_d));
                    let dr = vshrn_n_s16::<5>(vmull_s8(vreinterpret_s8_u8(px.2), mr_d));
                    let nb = vsub_u8(
                        vsub_u8(px.0, vreinterpret_u8_s8(dg)),
                        vreinterpret_u8_s8(dr),
                    );
                    accum_u64_2bank(vget_lane_u64(vreinterpret_u64_u8(nb), 0), histo, h1_ptr);
                }
            }
            if use_2bank {
                merge_histo_256_neon(histo, h1.as_ptr());
            }
        }
        let left_over = tile_width & 7;
        if left_over > 0 {
            VP8LCollectColorBlueTransforms_C(
                argb.add((tile_width - left_over) as usize),
                stride,
                left_over,
                tile_height,
                green_to_blue,
                red_to_blue,
                histo,
            );
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn collect_color_red_transforms_neon(
    argb: *const u32, // WEBP_RESTRICT
    stride: c_int,
    tile_width: c_int,
    tile_height: c_int,
    green_to_red: c_int,
    histo: *mut u32,
) {
    unsafe {
        if tile_width >= 8 {
            let mg_q = vdupq_n_s8(green_to_red as i8);
            let mg_d = vdup_n_s8(green_to_red as i8);
            let use_2bank = (tile_width as usize * tile_height as usize) >= 256;
            let mut h1 = [0u32; 256];
            let h1_ptr = if use_2bank { h1.as_mut_ptr() } else { histo };

            for y in 0..tile_height {
                let src = argb.offset(y as isize * stride as isize);
                let mut x = 0;
                while x + 16 <= tile_width {
                    let px = vld4q_u8(src.add(x as usize) as *const u8);
                    let g = vreinterpretq_s8_u8(px.1);
                    let dg = vshrn_high_n_s16::<5>(
                        vshrn_n_s16::<5>(vmull_s8(vget_low_s8(g), mg_d)),
                        vmull_high_s8(g, mg_q),
                    );
                    let nr = vsubq_u8(px.2, vreinterpretq_u8_s8(dg));
                    let nr64 = vreinterpretq_u64_u8(nr);
                    accum_u64_2bank(vgetq_lane_u64(nr64, 0), histo, h1_ptr);
                    accum_u64_2bank(vgetq_lane_u64(nr64, 1), histo, h1_ptr);
                    x += 16;
                }
                if x + 8 <= tile_width {
                    let px = vld4_u8(src.add(x as usize) as *const u8);
                    let dg = vshrn_n_s16::<5>(vmull_s8(vreinterpret_s8_u8(px.1), mg_d));
                    let nr = vsub_u8(px.2, vreinterpret_u8_s8(dg));
                    accum_u64_2bank(vget_lane_u64(vreinterpret_u64_u8(nr), 0), histo, h1_ptr);
                }
            }
            if use_2bank {
                merge_histo_256_neon(histo, h1.as_ptr());
            }
        }
        let left_over = tile_width & 7;
        if left_over > 0 {
            VP8LCollectColorRedTransforms_C(
                argb.add((tile_width - left_over) as usize),
                stride,
                left_over,
                tile_height,
                green_to_red,
                histo,
            );
        }
    }
}

//------------------------------------------------------------------------------
// Vector Addition

#[cfg(target_feature = "neon")]
unsafe fn add_vector_neon(
    a: *const u32, // WEBP_RESTRICT
    b: *const u32, // WEBP_RESTRICT
    out: *mut u32, // WEBP_RESTRICT
    size: c_int,
) {
    unsafe {
        let mut i = 0;
        while i + 16 <= size {
            let a0 = vld1q_u32(a.add(i as usize));
            let a1 = vld1q_u32(a.add(i as usize + 4));
            let a2 = vld1q_u32(a.add(i as usize + 8));
            let a3 = vld1q_u32(a.add(i as usize + 12));
            let b0 = vld1q_u32(b.add(i as usize));
            let b1 = vld1q_u32(b.add(i as usize + 4));
            let b2 = vld1q_u32(b.add(i as usize + 8));
            let b3 = vld1q_u32(b.add(i as usize + 12));
            vst1q_u32(out.add(i as usize), vaddq_u32(a0, b0));
            vst1q_u32(out.add(i as usize + 4), vaddq_u32(a1, b1));
            vst1q_u32(out.add(i as usize + 8), vaddq_u32(a2, b2));
            vst1q_u32(out.add(i as usize + 12), vaddq_u32(a3, b3));
            i += 16;
        }
        while i + 4 <= size {
            let a0 = vld1q_u32(a.add(i as usize));
            let b0 = vld1q_u32(b.add(i as usize));
            vst1q_u32(out.add(i as usize), vaddq_u32(a0, b0));
            i += 4;
        }
        while i < size {
            *out.add(i as usize) = (*a.add(i as usize)).wrapping_add(*b.add(i as usize));
            i += 1;
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn add_vector_eq_neon(
    a: *const u32, // WEBP_RESTRICT
    out: *mut u32, // WEBP_RESTRICT
    size: c_int,
) {
    unsafe {
        let mut i = 0;
        while i + 16 <= size {
            let a0 = vld1q_u32(a.add(i as usize));
            let a1 = vld1q_u32(a.add(i as usize + 4));
            let a2 = vld1q_u32(a.add(i as usize + 8));
            let a3 = vld1q_u32(a.add(i as usize + 12));
            let b0 = vld1q_u32(out.add(i as usize));
            let b1 = vld1q_u32(out.add(i as usize + 4));
            let b2 = vld1q_u32(out.add(i as usize + 8));
            let b3 = vld1q_u32(out.add(i as usize + 12));
            vst1q_u32(out.add(i as usize), vaddq_u32(a0, b0));
            vst1q_u32(out.add(i as usize + 4), vaddq_u32(a1, b1));
            vst1q_u32(out.add(i as usize + 8), vaddq_u32(a2, b2));
            vst1q_u32(out.add(i as usize + 12), vaddq_u32(a3, b3));
            i += 16;
        }
        while i + 4 <= size {
            let a0 = vld1q_u32(a.add(i as usize));
            let b0 = vld1q_u32(out.add(i as usize));
            vst1q_u32(out.add(i as usize), vaddq_u32(a0, b0));
            i += 4;
        }
        while i < size {
            *out.add(i as usize) = (*out.add(i as usize)).wrapping_add(*a.add(i as usize));
            i += 1;
        }
    }
}

//------------------------------------------------------------------------------
// Shannon & Unrefined Entropy

#[cfg(target_feature = "neon")]
const BIT_MASK_16: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

#[cfg(target_feature = "neon")]
const BIT_MASK_4: [u32; 4] = [1, 2, 4, 8];

/// Packs 4x uint32x4_t comparison masks (0xFFFFFFFF or 0) into a 16-bit mask.
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn movemask_4x_u32x4_neon(
    m0: uint32x4_t,
    m1: uint32x4_t,
    m2: uint32x4_t,
    m3: uint32x4_t,
    bit_mask: uint8x16_t,
) -> u32 {
    unsafe {
        let p01 = vuzp1q_u16(vreinterpretq_u16_u32(m0), vreinterpretq_u16_u32(m1));
        let p23 = vuzp1q_u16(vreinterpretq_u16_u32(m2), vreinterpretq_u16_u32(m3));
        let bytes = vuzp1q_u8(vreinterpretq_u8_u16(p01), vreinterpretq_u8_u16(p23));
        let b = vandq_u8(bytes, bit_mask);
        let s1 = vpaddq_u8(b, b);
        let s2 = vpaddq_u8(s1, s1);
        let s3 = vpaddq_u8(s2, s2);
        vgetq_lane_u16(vreinterpretq_u16_u8(s3), 0) as u32
    }
}

/// Packs two sets of 4x uint32x4_t masks into two 16-bit masks using a shared addp tree
/// and a single SIMD-to-GPR transfer.
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn movemask_pair_4x_u32x4_neon(
    a0: uint32x4_t,
    a1: uint32x4_t,
    a2: uint32x4_t,
    a3: uint32x4_t,
    b0: uint32x4_t,
    b1: uint32x4_t,
    b2: uint32x4_t,
    b3: uint32x4_t,
    bit_mask: uint8x16_t,
) -> (u32, u32) {
    unsafe {
        let ap01 = vuzp1q_u16(vreinterpretq_u16_u32(a0), vreinterpretq_u16_u32(a1));
        let ap23 = vuzp1q_u16(vreinterpretq_u16_u32(a2), vreinterpretq_u16_u32(a3));
        let ab = vandq_u8(
            vuzp1q_u8(vreinterpretq_u8_u16(ap01), vreinterpretq_u8_u16(ap23)),
            bit_mask,
        );
        let bp01 = vuzp1q_u16(vreinterpretq_u16_u32(b0), vreinterpretq_u16_u32(b1));
        let bp23 = vuzp1q_u16(vreinterpretq_u16_u32(b2), vreinterpretq_u16_u32(b3));
        let bb = vandq_u8(
            vuzp1q_u8(vreinterpretq_u8_u16(bp01), vreinterpretq_u8_u16(bp23)),
            bit_mask,
        );
        let s1 = vpaddq_u8(ab, bb);
        let s2 = vpaddq_u8(s1, s1);
        let s3 = vpaddq_u8(s2, s2);
        let both = vgetq_lane_u32(vreinterpretq_u32_u8(s3), 0);
        (both & 0xffff, both >> 16)
    }
}

#[cfg(target_feature = "neon")]
unsafe fn combined_shannon_entropy_neon(x: &[u32; 256], y: &[u32; 256]) -> u64 {
    unsafe {
        let xp = x.as_ptr();
        let yp = y.as_ptr();
        let bit_mask = vld1q_u8(BIT_MASK_16.as_ptr());
        let mut acc_x = 0u64;
        let mut acc_xy = 0u64;
        let mut vsum_x = vdupq_n_u32(0);
        let mut vsum_y = vdupq_n_u32(0);

        let mut i = 0usize;
        while i < 256 {
            let x0 = vld1q_u32(xp.add(i));
            let y0 = vld1q_u32(yp.add(i));
            let x1 = vld1q_u32(xp.add(i + 4));
            let y1 = vld1q_u32(yp.add(i + 4));
            let x2 = vld1q_u32(xp.add(i + 8));
            let y2 = vld1q_u32(yp.add(i + 8));
            let x3 = vld1q_u32(xp.add(i + 12));
            let y3 = vld1q_u32(yp.add(i + 12));

            let or0 = vorrq_u32(x0, y0);
            let or1 = vorrq_u32(x1, y1);
            let or2 = vorrq_u32(x2, y2);
            let or3 = vorrq_u32(x3, y3);
            let any = vorrq_u32(vorrq_u32(or0, or1), vorrq_u32(or2, or3));
            if vmaxvq_u32(any) != 0 {
                vsum_x = vaddq_u32(vsum_x, vaddq_u32(vaddq_u32(x0, x1), vaddq_u32(x2, x3)));
                vsum_y = vaddq_u32(vsum_y, vaddq_u32(vaddq_u32(y0, y1), vaddq_u32(y2, y3)));

                let mut my = movemask_4x_u32x4_neon(
                    vtstq_u32(or0, or0),
                    vtstq_u32(or1, or1),
                    vtstq_u32(or2, or2),
                    vtstq_u32(or3, or3),
                    bit_mask,
                );
                while my != 0 {
                    let j = my.trailing_zeros() as usize;
                    let idx = i + j;
                    let xv = *xp.add(idx);
                    let yv = *yp.add(idx);
                    let xy = xv.wrapping_add(yv);
                    acc_x = acc_x.wrapping_add(vp8l_fast_s_log2(xv));
                    acc_xy = acc_xy.wrapping_add(vp8l_fast_s_log2(xy));
                    my &= my - 1;
                }
            }
            i += 16;
        }
        let sum_x = vaddvq_u32(vsum_x);
        let sum_xy = sum_x.wrapping_add(vaddvq_u32(vsum_y));
        let retval = acc_x.wrapping_add(acc_xy);
        vp8l_fast_s_log2(sum_x).wrapping_add(vp8l_fast_s_log2(sum_xy)).wrapping_sub(retval)
    }
}

#[cfg(target_feature = "neon")]
#[inline(always)]
fn push_streak_neon(
    is_nonzero: bool,
    streak: c_int,
    counts0: &mut c_int,
    counts1: &mut c_int,
    streaks0_short: &mut c_int,
    streaks0_long: &mut c_int,
    streaks1_short: &mut c_int,
    streaks1_long: &mut c_int,
) {
    let is_long = streak > 3;
    let add_long = if is_long { streak } else { 0 };
    let add_short = if is_long { 0 } else { streak };
    if is_nonzero {
        *counts1 += is_long as c_int;
        *streaks1_long += add_long;
        *streaks1_short += add_short;
    } else {
        *counts0 += is_long as c_int;
        *streaks0_long += add_long;
        *streaks0_short += add_short;
    }
}

#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn get_entropy_unrefined_neon_core<const COMBINED: bool>(
    x: &[u32],
    y: &[u32],
    bit_entropy: &mut VP8LBitEntropy,
    stats: &mut VP8LStreaks,
) {
    let len = if COMBINED { x.len().min(y.len()) } else { x.len() };
    if COMBINED {
        debug_assert_eq!(x.len(), y.len());
    }
    if len == 0 {
        *stats = VP8LStreaks::default();
        *bit_entropy =
            VP8LBitEntropy { nonzero_code: VP8L_NON_TRIVIAL_SYM as u32, ..Default::default() };
        return;
    }

    let xp = x.as_ptr();
    let yp = y.as_ptr();
    let slog2_ptr = kSLog2Table.as_ptr();
    let mut counts0: c_int = 0;
    let mut counts1: c_int = 0;
    let mut streaks0_short: c_int = 0;
    let mut streaks0_long: c_int = 0;
    let mut streaks1_short: c_int = 0;
    let mut streaks1_long: c_int = 0;

    let mut sum: u32 = 0;
    let mut max_val: u32 = 0;
    let mut nonzeros: c_int = 0;
    let mut e0: u64 = 0;
    let mut e1: u64 = 0;
    let mut e2: u64 = 0;
    let mut e3: u64 = 0;

    let first = if COMBINED { x[0].wrapping_add(y[0]) } else { x[0] };
    let mut i_prev: usize = 0;
    let mut prev_is_nonzero = first != 0;
    let mut nonzero_code: u32 = if prev_is_nonzero { 0 } else { VP8L_NON_TRIVIAL_SYM as u32 };
    let mut i: usize = 0;

    if len >= 4 {
        unsafe {
            let zero = vdupq_n_u32(0);
            let bit_mask16 = vld1q_u8(BIT_MASK_16.as_ptr());
            let bit_mask4 = vld1q_u32(BIT_MASK_4.as_ptr());
            let mut vsum = zero;
            let mut vmax = zero;
            let mut prev_vec = vdupq_n_u32(first);

            while i + 16 <= len {
                let vz0 = {
                    let vx = vld1q_u32(xp.add(i));
                    if COMBINED { vaddq_u32(vx, vld1q_u32(yp.add(i))) } else { vx }
                };
                let vz1 = {
                    let vx = vld1q_u32(xp.add(i + 4));
                    if COMBINED { vaddq_u32(vx, vld1q_u32(yp.add(i + 4))) } else { vx }
                };
                let vz2 = {
                    let vx = vld1q_u32(xp.add(i + 8));
                    if COMBINED { vaddq_u32(vx, vld1q_u32(yp.add(i + 8))) } else { vx }
                };
                let vz3 = {
                    let vx = vld1q_u32(xp.add(i + 12));
                    if COMBINED { vaddq_u32(vx, vld1q_u32(yp.add(i + 12))) } else { vx }
                };

                let any = vorrq_u32(vorrq_u32(vz0, vz1), vorrq_u32(vz2, vz3));
                let any_max = vmaxvq_u32(any);
                if any_max == 0 {
                    if prev_is_nonzero {
                        push_streak_neon(
                            true,
                            (i - i_prev) as c_int,
                            &mut counts0,
                            &mut counts1,
                            &mut streaks0_short,
                            &mut streaks0_long,
                            &mut streaks1_short,
                            &mut streaks1_long,
                        );
                        i_prev = i;
                        prev_is_nonzero = false;
                        prev_vec = zero;
                    }
                    i += 16;
                    continue;
                }

                vsum = vaddq_u32(vsum, vaddq_u32(vaddq_u32(vz0, vz1), vaddq_u32(vz2, vz3)));
                vmax = vmaxq_u32(vmax, vmaxq_u32(vmaxq_u32(vz0, vz1), vmaxq_u32(vz2, vz3)));

                let s0 = vextq_u32::<3>(prev_vec, vz0);
                let s1 = vextq_u32::<3>(vz0, vz1);
                let s2 = vextq_u32::<3>(vz1, vz2);
                let s3 = vextq_u32::<3>(vz2, vz3);

                let (nz16, eq16) = movemask_pair_4x_u32x4_neon(
                    vtstq_u32(vz0, vz0),
                    vtstq_u32(vz1, vz1),
                    vtstq_u32(vz2, vz2),
                    vtstq_u32(vz3, vz3),
                    vceqq_u32(vz0, s0),
                    vceqq_u32(vz1, s1),
                    vceqq_u32(vz2, s2),
                    vceqq_u32(vz3, s3),
                    bit_mask16,
                );
                let diff16 = (!eq16) & 0xffff;
                nonzeros += nz16.count_ones() as c_int;

                if diff16 != 0 {
                    let nz_starts = diff16 & nz16;
                    if nz_starts != 0 {
                        nonzero_code = (i + (31 - nz_starts.leading_zeros()) as usize) as u32;
                    }
                    let k_first = diff16.trailing_zeros() as usize;
                    push_streak_neon(
                        prev_is_nonzero,
                        (i + k_first - i_prev) as c_int,
                        &mut counts0,
                        &mut counts1,
                        &mut streaks0_short,
                        &mut streaks0_long,
                        &mut streaks1_short,
                        &mut streaks1_long,
                    );
                    let k_last = 31 - diff16.leading_zeros() as usize;
                    let d_int = diff16 ^ (1u32 << k_last);
                    if d_int != 0 {
                        let sh1 = diff16 >> 1;
                        let sh2 = diff16 >> 2;
                        let sh3 = diff16 >> 3;
                        let n1 = !sh1;
                        let m1 = d_int & sh1;
                        let m2 = d_int & n1 & sh2;
                        let m3 = d_int & n1 & !sh2 & sh3;
                        let mut m_long = d_int & n1 & !sh2 & !sh3;

                        streaks1_short += ((m1 & nz16).count_ones()
                            + 2 * (m2 & nz16).count_ones()
                            + 3 * (m3 & nz16).count_ones()) as c_int;
                        let z16 = !nz16;
                        streaks0_short += ((m1 & z16).count_ones()
                            + 2 * (m2 & z16).count_ones()
                            + 3 * (m3 & z16).count_ones()) as c_int;

                        while m_long != 0 {
                            let k = m_long.trailing_zeros();
                            let streak = ((diff16 >> (k + 1)).trailing_zeros() + 1) as c_int;
                            if ((nz16 >> k) & 1) != 0 {
                                counts1 += 1;
                                streaks1_long += streak;
                            } else {
                                counts0 += 1;
                                streaks0_long += streak;
                            }
                            m_long &= m_long - 1;
                        }
                    }
                    i_prev = i + k_last;
                    prev_is_nonzero = ((nz16 >> k_last) & 1) != 0;
                }

                if any_max < 256 {
                    if nz16.count_ones() <= 7 {
                        let mut m = nz16;
                        while m != 0 {
                            let idx = i + m.trailing_zeros() as usize;
                            let v = if COMBINED {
                                (*xp.add(idx)).wrapping_add(*yp.add(idx))
                            } else {
                                *xp.add(idx)
                            };
                            e0 = e0.wrapping_add(*slog2_ptr.add(v as usize));
                            m &= m - 1;
                        }
                    } else {
                        for vz in [vz0, vz1, vz2, vz3] {
                            let p64 = vreinterpretq_u64_u32(vz);
                            let p01 = vgetq_lane_u64(p64, 0);
                            let p23 = vgetq_lane_u64(p64, 1);
                            e0 = e0.wrapping_add(*slog2_ptr.add((p01 & 0xff) as usize));
                            e1 = e1.wrapping_add(*slog2_ptr.add(((p01 >> 32) & 0xff) as usize));
                            e2 = e2.wrapping_add(*slog2_ptr.add((p23 & 0xff) as usize));
                            e3 = e3.wrapping_add(*slog2_ptr.add(((p23 >> 32) & 0xff) as usize));
                        }
                    }
                } else {
                    let mut m = nz16;
                    while m != 0 {
                        let idx = i + m.trailing_zeros() as usize;
                        let v = if COMBINED {
                            (*xp.add(idx)).wrapping_add(*yp.add(idx))
                        } else {
                            *xp.add(idx)
                        };
                        e0 = e0.wrapping_add(vp8l_fast_s_log2(v));
                        m &= m - 1;
                    }
                }

                prev_vec = vz3;
                i += 16;
            }

            while i + 4 <= len {
                let vx = vld1q_u32(xp.add(i));
                let vz = if COMBINED { vaddq_u32(vx, vld1q_u32(yp.add(i))) } else { vx };
                let vz_max = vmaxvq_u32(vz);
                if vz_max == 0 {
                    if prev_is_nonzero {
                        push_streak_neon(
                            true,
                            (i - i_prev) as c_int,
                            &mut counts0,
                            &mut counts1,
                            &mut streaks0_short,
                            &mut streaks0_long,
                            &mut streaks1_short,
                            &mut streaks1_long,
                        );
                        i_prev = i;
                        prev_is_nonzero = false;
                        prev_vec = zero;
                    }
                    i += 4;
                    continue;
                }

                vsum = vaddq_u32(vsum, vz);
                vmax = vmaxq_u32(vmax, vz);

                let nz4 = vaddvq_u32(vandq_u32(vtstq_u32(vz, vz), bit_mask4));
                let s = vextq_u32::<3>(prev_vec, vz);
                let eq4 = vaddvq_u32(vandq_u32(vceqq_u32(vz, s), bit_mask4));
                let diff4 = (!eq4) & 0xf;
                nonzeros += nz4.count_ones() as c_int;

                if diff4 != 0 {
                    let nz_starts = diff4 & nz4;
                    if nz_starts != 0 {
                        nonzero_code = (i + (31 - nz_starts.leading_zeros()) as usize) as u32;
                    }
                    let k_first = diff4.trailing_zeros() as usize;
                    push_streak_neon(
                        prev_is_nonzero,
                        (i + k_first - i_prev) as c_int,
                        &mut counts0,
                        &mut counts1,
                        &mut streaks0_short,
                        &mut streaks0_long,
                        &mut streaks1_short,
                        &mut streaks1_long,
                    );
                    let k_last = 31 - diff4.leading_zeros() as usize;
                    let d_int = diff4 ^ (1u32 << k_last);
                    if d_int != 0 {
                        let sh1 = diff4 >> 1;
                        let sh2 = diff4 >> 2;
                        let sh3 = diff4 >> 3;
                        let n1 = !sh1;
                        let m1 = d_int & sh1;
                        let m2 = d_int & n1 & sh2;
                        let m3 = d_int & n1 & !sh2 & sh3;
                        streaks1_short += ((m1 & nz4).count_ones()
                            + 2 * (m2 & nz4).count_ones()
                            + 3 * (m3 & nz4).count_ones()) as c_int;
                        let z4 = !nz4;
                        streaks0_short += ((m1 & z4).count_ones()
                            + 2 * (m2 & z4).count_ones()
                            + 3 * (m3 & z4).count_ones()) as c_int;
                    }
                    i_prev = i + k_last;
                    prev_is_nonzero = ((nz4 >> k_last) & 1) != 0;
                }

                let mut m = nz4;
                if vz_max < 256 {
                    while m != 0 {
                        let idx = i + m.trailing_zeros() as usize;
                        let v = if COMBINED {
                            (*xp.add(idx)).wrapping_add(*yp.add(idx))
                        } else {
                            *xp.add(idx)
                        };
                        e0 = e0.wrapping_add(*slog2_ptr.add(v as usize));
                        m &= m - 1;
                    }
                } else {
                    while m != 0 {
                        let idx = i + m.trailing_zeros() as usize;
                        let v = if COMBINED {
                            (*xp.add(idx)).wrapping_add(*yp.add(idx))
                        } else {
                            *xp.add(idx)
                        };
                        e0 = e0.wrapping_add(vp8l_fast_s_log2(v));
                        m &= m - 1;
                    }
                }

                prev_vec = vz;
                i += 4;
            }

            sum = vaddvq_u32(vsum);
            max_val = vmaxvq_u32(vmax);
        }
    }

    let mut entropy = e0.wrapping_add(e1).wrapping_add(e2).wrapping_add(e3);

    if i < len {
        let mut prev_val = if i == 0 {
            if first != 0 {
                sum = first;
                max_val = first;
                nonzeros = 1;
                entropy = vp8l_fast_s_log2(first);
            }
            i = 1;
            first
        } else if COMBINED {
            x[i - 1].wrapping_add(y[i - 1])
        } else {
            x[i - 1]
        };
        while i < len {
            let z = if COMBINED { x[i].wrapping_add(y[i]) } else { x[i] };
            if z != prev_val {
                push_streak_neon(
                    prev_is_nonzero,
                    (i - i_prev) as c_int,
                    &mut counts0,
                    &mut counts1,
                    &mut streaks0_short,
                    &mut streaks0_long,
                    &mut streaks1_short,
                    &mut streaks1_long,
                );
                i_prev = i;
                prev_val = z;
                prev_is_nonzero = z != 0;
                if prev_is_nonzero {
                    nonzero_code = i as u32;
                }
            }
            if z != 0 {
                sum = sum.wrapping_add(z);
                max_val = max_val.max(z);
                nonzeros += 1;
                entropy = entropy.wrapping_add(vp8l_fast_s_log2(z));
            }
            i += 1;
        }
    }

    push_streak_neon(
        prev_is_nonzero,
        (len - i_prev) as c_int,
        &mut counts0,
        &mut counts1,
        &mut streaks0_short,
        &mut streaks0_long,
        &mut streaks1_short,
        &mut streaks1_long,
    );

    *stats = VP8LStreaks {
        counts: [counts0, counts1],
        streaks: [[streaks0_short, streaks0_long], [streaks1_short, streaks1_long]],
    };
    *bit_entropy = VP8LBitEntropy {
        entropy: vp8l_fast_s_log2(sum).wrapping_sub(entropy),
        sum,
        nonzeros,
        max_val,
        nonzero_code,
    };
}

#[cfg(target_feature = "neon")]
fn get_entropy_unrefined_neon(
    x: &[u32],
    bit_entropy: &mut VP8LBitEntropy,
    stats: &mut VP8LStreaks,
) {
    unsafe {
        get_entropy_unrefined_neon_core::<false>(x, &[], bit_entropy, stats);
    }
}

#[cfg(target_feature = "neon")]
fn get_combined_entropy_unrefined_neon(
    x: &[u32],
    y: &[u32],
    bit_entropy: &mut VP8LBitEntropy,
    stats: &mut VP8LStreaks,
) {
    unsafe {
        get_entropy_unrefined_neon_core::<true>(x, y, bit_entropy, stats);
    }
}

//------------------------------------------------------------------------------
// Vector Mismatch

#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn first_diff4_neon(diff: uint32x4_t) -> u64 {
    unsafe {
        let ne = vtstq_u32(diff, diff);
        vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(ne)), 0)
    }
}

#[cfg(target_feature = "neon")]
unsafe fn vector_mismatch_neon(array1: *const u32, array2: *const u32, length: c_int) -> c_int {
    unsafe {
        let mut match_len = 0;
        if length >= 4 {
            let d0 = veorq_u32(vld1q_u32(array1), vld1q_u32(array2));
            let m0 = first_diff4_neon(d0);
            if m0 != 0 {
                return (m0.trailing_zeros() >> 4) as c_int;
            }
            match_len = 4;
            while match_len + 8 <= length {
                let d0 = veorq_u32(
                    vld1q_u32(array1.add(match_len as usize)),
                    vld1q_u32(array2.add(match_len as usize)),
                );
                let d1 = veorq_u32(
                    vld1q_u32(array1.add(match_len as usize + 4)),
                    vld1q_u32(array2.add(match_len as usize + 4)),
                );
                if vmaxvq_u32(vorrq_u32(d0, d1)) != 0 {
                    let m0 = first_diff4_neon(d0);
                    if m0 != 0 {
                        return match_len + (m0.trailing_zeros() >> 4) as c_int;
                    }
                    let m1 = first_diff4_neon(d1);
                    return match_len + 4 + (m1.trailing_zeros() >> 4) as c_int;
                }
                match_len += 8;
            }
            if match_len + 4 <= length {
                let d0 = veorq_u32(
                    vld1q_u32(array1.add(match_len as usize)),
                    vld1q_u32(array2.add(match_len as usize)),
                );
                let m0 = first_diff4_neon(d0);
                if m0 != 0 {
                    return match_len + (m0.trailing_zeros() >> 4) as c_int;
                }
                match_len += 4;
            }
        }
        while match_len < length
            && *array1.add(match_len as usize) == *array2.add(match_len as usize)
        {
            match_len += 1;
        }
        match_len
    }
}

//------------------------------------------------------------------------------
// Bundle Color Map

#[cfg(target_feature = "neon")]
unsafe fn bundle_color_map_neon(
    row: *const u8, // WEBP_RESTRICT
    width: c_int,
    xbits: c_int,
    mut dst: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut x = 0;
        let zero = vdupq_n_u8(0);
        let ff = vdupq_n_u8(0xff);
        match xbits {
            0 => {
                while x + 16 <= width {
                    let g = vld1q_u8(row.add(x as usize));
                    vst4q_u8(dst as *mut u8, uint8x16x4_t(zero, g, zero, ff));
                    x += 16;
                    dst = dst.add(16);
                }
            }
            1 => {
                while x + 32 <= width {
                    let p = vld2q_u8(row.add(x as usize));
                    let g = vorrq_u8(p.0, vshlq_n_u8::<4>(p.1));
                    vst4q_u8(dst as *mut u8, uint8x16x4_t(zero, g, zero, ff));
                    x += 32;
                    dst = dst.add(16);
                }
            }
            2 => {
                while x + 64 <= width {
                    let p = vld4q_u8(row.add(x as usize));
                    let g = vorrq_u8(
                        vorrq_u8(p.0, vshlq_n_u8::<2>(p.1)),
                        vorrq_u8(vshlq_n_u8::<4>(p.2), vshlq_n_u8::<6>(p.3)),
                    );
                    vst4q_u8(dst as *mut u8, uint8x16x4_t(zero, g, zero, ff));
                    x += 64;
                    dst = dst.add(16);
                }
            }
            _ => {}
        }
        if x < width {
            VP8LBundleColorMap_C(row.add(x as usize), width - x, xbits, dst);
        }
    }
}

//------------------------------------------------------------------------------
// Batch version of Predictor Transform subtraction (all 14 predictors!)

#[cfg(target_feature = "neon")]
unsafe fn predictor_sub0_neon(
    in_: *const u32,
    _upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let black = vreinterpretq_u8_u32(vdupq_n_u32(ARGB_BLACK));
        let mut i = 0;
        while i + 8 <= num_pixels {
            let s0 = vld1q_u8(in_.add(i as usize) as *const u8);
            let s1 = vld1q_u8(in_.add(i as usize + 4) as *const u8);
            vst1q_u8(out.add(i as usize) as *mut u8, vsubq_u8(s0, black));
            vst1q_u8(out.add(i as usize + 4) as *mut u8, vsubq_u8(s1, black));
            i += 8;
        }
        if i + 4 <= num_pixels {
            let s0 = vld1q_u8(in_.add(i as usize) as *const u8);
            vst1q_u8(out.add(i as usize) as *mut u8, vsubq_u8(s0, black));
            i += 4;
        }
        if i < num_pixels {
            VP8LPredictorsSub_C[0].expect("VP8LPredictorsSub_C[0] must be set")(
                in_.add(i as usize),
                ptr::null(),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

macro_rules! generate_predictor_sub_1_neon {
    ($name:ident, $idx:expr, $in_var:ident, $upper_var:ident, $array:ident, $offset:expr) => {
        #[cfg(target_feature = "neon")]
        unsafe fn $name(
            $in_var: *const u32,
            $upper_var: *const u32,
            num_pixels: c_int,
            out: *mut u32, // WEBP_RESTRICT
        ) {
            unsafe {
                let mut i = 0;
                while i + 8 <= num_pixels {
                    let s0 = vld1q_u8($in_var.add(i as usize) as *const u8);
                    let p0 = vld1q_u8($array.add(i as usize).offset($offset) as *const u8);
                    let s1 = vld1q_u8($in_var.add(i as usize + 4) as *const u8);
                    let p1 = vld1q_u8($array.add(i as usize + 4).offset($offset) as *const u8);
                    vst1q_u8(out.add(i as usize) as *mut u8, vsubq_u8(s0, p0));
                    vst1q_u8(out.add(i as usize + 4) as *mut u8, vsubq_u8(s1, p1));
                    i += 8;
                }
                if i + 4 <= num_pixels {
                    let s0 = vld1q_u8($in_var.add(i as usize) as *const u8);
                    let p0 = vld1q_u8($array.add(i as usize).offset($offset) as *const u8);
                    vst1q_u8(out.add(i as usize) as *mut u8, vsubq_u8(s0, p0));
                    i += 4;
                }
                if i < num_pixels {
                    VP8LPredictorsSub_C[$idx].expect("VP8LPredictorsSub_C must be set")(
                        $in_var.add(i as usize),
                        if $upper_var.is_null() { ptr::null() } else { $upper_var.add(i as usize) },
                        num_pixels - i,
                        out.add(i as usize),
                    );
                }
            }
        }
    };
}

/// Predictor1: L
generate_predictor_sub_1_neon!(predictor_sub1_neon, 1, in_, upper, in_, -1);
/// Predictor2: T
generate_predictor_sub_1_neon!(predictor_sub2_neon, 2, in_, upper, upper, 0);
/// Predictor3: TR
generate_predictor_sub_1_neon!(predictor_sub3_neon, 3, in_, upper, upper, 1);
/// Predictor4: TL
generate_predictor_sub_1_neon!(predictor_sub4_neon, 4, in_, upper, upper, -1);

/// Predictor5: avg2(avg2(L, TR), T)
#[cfg(target_feature = "neon")]
unsafe fn predictor_sub5_neon(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        while i + 8 <= num_pixels {
            let l0 = vld1q_u8(in_.offset(i as isize - 1) as *const u8);
            let t0 = vld1q_u8(upper.add(i as usize) as *const u8);
            let tr0 = vld1q_u8(upper.add(i as usize + 1) as *const u8);
            let s0 = vld1q_u8(in_.add(i as usize) as *const u8);
            let l1 = vld1q_u8(in_.add(i as usize + 3) as *const u8);
            let t1 = vld1q_u8(upper.add(i as usize + 4) as *const u8);
            let tr1 = vld1q_u8(upper.add(i as usize + 5) as *const u8);
            let s1 = vld1q_u8(in_.add(i as usize + 4) as *const u8);
            let p0 = vhaddq_u8(vhaddq_u8(l0, tr0), t0);
            let p1 = vhaddq_u8(vhaddq_u8(l1, tr1), t1);
            vst1q_u8(out.add(i as usize) as *mut u8, vsubq_u8(s0, p0));
            vst1q_u8(out.add(i as usize + 4) as *mut u8, vsubq_u8(s1, p1));
            i += 8;
        }
        if i + 4 <= num_pixels {
            let l0 = vld1q_u8(in_.offset(i as isize - 1) as *const u8);
            let t0 = vld1q_u8(upper.add(i as usize) as *const u8);
            let tr0 = vld1q_u8(upper.add(i as usize + 1) as *const u8);
            let s0 = vld1q_u8(in_.add(i as usize) as *const u8);
            let p0 = vhaddq_u8(vhaddq_u8(l0, tr0), t0);
            vst1q_u8(out.add(i as usize) as *mut u8, vsubq_u8(s0, p0));
            i += 4;
        }
        if i < num_pixels {
            VP8LPredictorsSub_C[5].expect("VP8LPredictorsSub_C[5] must be set")(
                in_.add(i as usize),
                upper.add(i as usize),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

macro_rules! generate_predictor_sub_2_neon {
    ($name:ident, $idx:expr, $in_var:ident, $upper_var:ident, $a:ident, $a_off:expr, $b:ident, $b_off:expr) => {
        #[cfg(target_feature = "neon")]
        unsafe fn $name(
            $in_var: *const u32,
            $upper_var: *const u32,
            num_pixels: c_int,
            out: *mut u32, // WEBP_RESTRICT
        ) {
            unsafe {
                let mut i = 0;
                while i + 8 <= num_pixels {
                    let a0 = vld1q_u8($a.add(i as usize).offset($a_off) as *const u8);
                    let b0 = vld1q_u8($b.add(i as usize).offset($b_off) as *const u8);
                    let s0 = vld1q_u8($in_var.add(i as usize) as *const u8);
                    let a1 = vld1q_u8($a.add(i as usize + 4).offset($a_off) as *const u8);
                    let b1 = vld1q_u8($b.add(i as usize + 4).offset($b_off) as *const u8);
                    let s1 = vld1q_u8($in_var.add(i as usize + 4) as *const u8);
                    vst1q_u8(out.add(i as usize) as *mut u8, vsubq_u8(s0, vhaddq_u8(a0, b0)));
                    vst1q_u8(out.add(i as usize + 4) as *mut u8, vsubq_u8(s1, vhaddq_u8(a1, b1)));
                    i += 8;
                }
                if i + 4 <= num_pixels {
                    let a0 = vld1q_u8($a.add(i as usize).offset($a_off) as *const u8);
                    let b0 = vld1q_u8($b.add(i as usize).offset($b_off) as *const u8);
                    let s0 = vld1q_u8($in_var.add(i as usize) as *const u8);
                    vst1q_u8(out.add(i as usize) as *mut u8, vsubq_u8(s0, vhaddq_u8(a0, b0)));
                    i += 4;
                }
                if i < num_pixels {
                    VP8LPredictorsSub_C[$idx].expect("VP8LPredictorsSub_C must be set")(
                        $in_var.add(i as usize),
                        $upper_var.add(i as usize),
                        num_pixels - i,
                        out.add(i as usize),
                    );
                }
            }
        }
    };
}

/// Predictor6: avg2(L, TL)
generate_predictor_sub_2_neon!(predictor_sub6_neon, 6, in_, upper, in_, -1, upper, -1);
/// Predictor7: avg2(L, T)
generate_predictor_sub_2_neon!(predictor_sub7_neon, 7, in_, upper, in_, -1, upper, 0);
/// Predictor8: avg2(TL, T)
generate_predictor_sub_2_neon!(predictor_sub8_neon, 8, in_, upper, upper, -1, upper, 0);
/// Predictor9: avg2(T, TR)
generate_predictor_sub_2_neon!(predictor_sub9_neon, 9, in_, upper, upper, 0, upper, 1);

/// Predictor10: avg2(avg2(L, TL), avg2(T, TR))
#[cfg(target_feature = "neon")]
unsafe fn predictor_sub10_neon(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        while i + 4 <= num_pixels {
            let l = vld1q_u8(in_.offset(i as isize - 1) as *const u8);
            let s = vld1q_u8(in_.add(i as usize) as *const u8);
            let tl = vld1q_u8(upper.offset(i as isize - 1) as *const u8);
            let t = vld1q_u8(upper.add(i as usize) as *const u8);
            let tr = vld1q_u8(upper.add(i as usize + 1) as *const u8);
            let pred = vhaddq_u8(vhaddq_u8(l, tl), vhaddq_u8(t, tr));
            vst1q_u8(out.add(i as usize) as *mut u8, vsubq_u8(s, pred));
            i += 4;
        }
        if i < num_pixels {
            VP8LPredictorsSub_C[10].expect("VP8LPredictorsSub_C[10] must be set")(
                in_.add(i as usize),
                upper.add(i as usize),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

/// Predictor11: Select
#[cfg(target_feature = "neon")]
unsafe fn predictor_sub11_neon(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        while i + 4 <= num_pixels {
            let l = vld1q_u8(in_.offset(i as isize - 1) as *const u8);
            let s = vld1q_u8(in_.add(i as usize) as *const u8);
            let t = vld1q_u8(upper.add(i as usize) as *const u8);
            let tl = vld1q_u8(upper.offset(i as isize - 1) as *const u8);
            let pa = vpaddlq_u16(vpaddlq_u8(vabdq_u8(t, tl))); // sum |T - TL|
            let pb = vpaddlq_u16(vpaddlq_u8(vabdq_u8(l, tl))); // sum |L - TL|
            let mask = vcgtq_u32(pb, pa);
            let pred = vbslq_u8(vreinterpretq_u8_u32(mask), l, t);
            vst1q_u8(out.add(i as usize) as *mut u8, vsubq_u8(s, pred));
            i += 4;
        }
        if i < num_pixels {
            VP8LPredictorsSub_C[11].expect("VP8LPredictorsSub_C[11] must be set")(
                in_.add(i as usize),
                upper.add(i as usize),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

/// Predictor12: ClampedAddSubtractFull
#[cfg(target_feature = "neon")]
unsafe fn predictor_sub12_neon(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        while i + 4 <= num_pixels {
            let s = vld1q_u8(in_.add(i as usize) as *const u8);
            let l = vld1q_u8(in_.offset(i as isize - 1) as *const u8);
            let t = vld1q_u8(upper.add(i as usize) as *const u8);
            let tl = vld1q_u8(upper.offset(i as isize - 1) as *const u8);
            let d_lo = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(t), vget_low_u8(tl)));
            let d_hi = vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(t), vget_high_u8(tl)));
            let p_lo = vqmovun_s16(vaddq_s16(
                vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(l))),
                d_lo,
            ));
            let p_hi = vqmovun_s16(vaddq_s16(
                vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(l))),
                d_hi,
            ));
            let pred = vcombine_u8(p_lo, p_hi);
            vst1q_u8(out.add(i as usize) as *mut u8, vsubq_u8(s, pred));
            i += 4;
        }
        if i < num_pixels {
            VP8LPredictorsSub_C[12].expect("VP8LPredictorsSub_C[12] must be set")(
                in_.add(i as usize),
                upper.add(i as usize),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

/// Predictor13: ClampedAddSubtractHalf
#[cfg(target_feature = "neon")]
unsafe fn predictor_sub13_neon(
    in_: *const u32,
    upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    unsafe {
        let mut i = 0;
        while i + 4 <= num_pixels {
            let s = vld1q_u8(in_.add(i as usize) as *const u8);
            let l = vld1q_u8(in_.offset(i as isize - 1) as *const u8);
            let t = vld1q_u8(upper.add(i as usize) as *const u8);
            let tl = vld1q_u8(upper.offset(i as isize - 1) as *const u8);
            let avg = vhaddq_u8(l, t);
            let cmp = vcgtq_u8(tl, avg);
            let tl_1 = vaddq_u8(tl, cmp);
            let diff_avg = vhsubq_u8(avg, tl_1);
            let p_lo = vqmovun_s16(vaddw_s8(
                vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(avg))),
                vreinterpret_s8_u8(vget_low_u8(diff_avg)),
            ));
            let p_hi = vqmovun_s16(vaddw_s8(
                vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(avg))),
                vreinterpret_s8_u8(vget_high_u8(diff_avg)),
            ));
            let pred = vcombine_u8(p_lo, p_hi);
            vst1q_u8(out.add(i as usize) as *mut u8, vsubq_u8(s, pred));
            i += 4;
        }
        if i < num_pixels {
            VP8LPredictorsSub_C[13].expect("VP8LPredictorsSub_C[13] must be set")(
                in_.add(i as usize),
                upper.add(i as usize),
                num_pixels - i,
                out.add(i as usize),
            );
        }
    }
}

//------------------------------------------------------------------------------
// Entry point

#[cfg(target_feature = "neon")]
pub unsafe fn VP8LEncDspInitNEON() {
    let _ = WEBP_AARCH64;
    unsafe {
        VP8LSubtractGreenFromBlueAndRed = Some(subtract_green_from_blue_and_red_neon);
        VP8LTransformColor = Some(transform_color_neon);
        VP8LCollectColorBlueTransforms = Some(collect_color_blue_transforms_neon);
        VP8LCollectColorRedTransforms = Some(collect_color_red_transforms_neon);
        VP8LAddVector = Some(add_vector_neon);
        VP8LAddVectorEq = Some(add_vector_eq_neon);
        VP8LCombinedShannonEntropy = Some(combined_shannon_entropy_neon);
        VP8LGetEntropyUnrefined = Some(get_entropy_unrefined_neon);
        VP8LGetCombinedEntropyUnrefined = Some(get_combined_entropy_unrefined_neon);
        VP8LVectorMismatch = Some(vector_mismatch_neon);
        VP8LBundleColorMap = Some(bundle_color_map_neon);

        VP8LPredictorsSub[0] = Some(predictor_sub0_neon);
        VP8LPredictorsSub[1] = Some(predictor_sub1_neon);
        VP8LPredictorsSub[2] = Some(predictor_sub2_neon);
        VP8LPredictorsSub[3] = Some(predictor_sub3_neon);
        VP8LPredictorsSub[4] = Some(predictor_sub4_neon);
        VP8LPredictorsSub[5] = Some(predictor_sub5_neon);
        VP8LPredictorsSub[6] = Some(predictor_sub6_neon);
        VP8LPredictorsSub[7] = Some(predictor_sub7_neon);
        VP8LPredictorsSub[8] = Some(predictor_sub8_neon);
        VP8LPredictorsSub[9] = Some(predictor_sub9_neon);
        VP8LPredictorsSub[10] = Some(predictor_sub10_neon);
        VP8LPredictorsSub[11] = Some(predictor_sub11_neon);
        VP8LPredictorsSub[12] = Some(predictor_sub12_neon);
        VP8LPredictorsSub[13] = Some(predictor_sub13_neon);
        VP8LPredictorsSub[14] = Some(predictor_sub0_neon);
        VP8LPredictorsSub[15] = Some(predictor_sub0_neon);
    }
}

#[cfg(not(target_feature = "neon"))]
pub unsafe fn VP8LEncDspInitNEON() {}
