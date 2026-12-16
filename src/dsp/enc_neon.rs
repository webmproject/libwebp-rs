// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! ARM NEON version of speed-critical encoding functions.
//!
//! adapted from libvpx (https://www.webmproject.org/code/)

#[cfg(target_feature = "neon")]
use crate::dsp::{
    transpose_4x4_neon, vp8_set_histogram_data, VP8CollectHistogram, VP8Copy16x8, VP8Copy4x4,
    VP8DspScan, VP8EncPredChroma8, VP8EncPredLuma16, VP8EncPredLuma4, VP8EncQuantize2Blocks,
    VP8EncQuantizeBlock, VP8EncQuantizeBlockWHT, VP8FTransform, VP8FTransformWHT, VP8Histogram,
    VP8ITransform, VP8Mean16x4, VP8SSE16x16, VP8SSE16x8, VP8SSE4x4, VP8SSE8x8, VP8TDisto16x16,
    VP8TDisto4x4, BPS, MAX_COEFF_THRESH, WEBP_TRANSFORM_AC3_C1, WEBP_TRANSFORM_AC3_C2,
};
#[cfg(target_feature = "neon")]
use crate::enc::{VP8Matrix, MAX_LEVEL, QFIX};
#[cfg(target_feature = "neon")]
use crate::enc::{
    C8DC8, C8HE8, C8TM8, C8VE8, I16DC16, I16HE16, I16TM16, I16VE16, I4DC4, I4HD4, I4HU4, I4LD4,
    I4RD4, I4TM4, I4VE4, I4VL4, I4VR4,
};
#[cfg(target_feature = "neon")]
use crate::{init_vector2, init_vector4};
#[cfg(target_feature = "neon")]
use libc::c_int;
#[cfg(target_feature = "neon")]
use std::arch::aarch64::{
    int16x4_t, int16x4x4_t, int16x8_t, int16x8x2_t, int16x8x4_t, int32x2_t, int32x4x4_t,
    uint16x8_t, uint32x2_t, uint32x4_t, uint8x16_t, uint8x16x2_t, uint8x16x4_t, uint8x8_t,
    uint8x8x2_t, uint8x8x4_t, vabd_u8, vabdq_s16, vabdq_u8, vabs_s16, vabs_s32, vabsq_s16,
    vadd_s16, vadd_u32, vaddhn_s32, vaddl_s16, vaddl_u8, vaddlv_u8, vaddlvq_u8, vaddq_s16,
    vaddq_s32, vaddq_u16, vaddq_u32, vaddvq_s32, vaddvq_u32, vaddvq_u8, vaddw_u8, vceq_s16,
    vceqzq_u8, vcombine_s16, vcombine_s64, vcombine_u16, vcombine_u8, vdup_lane_u8, vdup_laneq_u8,
    vdup_n_s16, vdup_n_u32, vdup_n_u8, vdupq_laneq_u8, vdupq_n_s16, vdupq_n_s32, vdupq_n_u16,
    vdupq_n_u32, vdupq_n_u8,
    veorq_s16, vextq_u8, vget_high_s16, vget_high_s32, vget_high_u16, vget_high_u64, vget_high_u8,
    vget_lane_s32, vget_lane_u32, vget_lane_u64, vget_low_s16, vget_low_s32, vget_low_u16,
    vget_low_u64, vget_low_u8, vgetq_lane_s16, vgetq_lane_u32, vgetq_lane_u8, vhaddq_s32,
    vhaddq_u32, vhaddq_u8, vhsubq_s32, vld1_lane_s16, vld1_lane_u32, vld1_u8, vld1_u8_x2,
    vld1q_lane_u32, vld1q_s16, vld1q_u16, vld1q_u32, vld1q_u8, vld1q_u8_x4, vld4_dup_u8, vld4_s16,
    vmaxvq_u32, vminq_u16, vmlal_n_s16, vmlal_s16, vmlsl_n_s16, vmlsl_s16, vmovl_s16, vmovl_u8,
    vmovn_s32, vmovn_u16, vmull_high_u8, vmull_n_s16, vmull_s16, vmull_u16, vmull_u8, vmulq_s16,
    vorrq_s16, vorrq_u16, vpadalq_u16, vpadd_s32, vpaddlq_u16, vpaddlq_u32, vpaddlq_u8, vqadd_s16, vqaddq_s16,
    vqdmulhq_n_s16, vqmovun_s16, vqrshrnh_n_u16, vqsub_s16, vqsubq_s16, vqsubq_u16, vqtbl1q_u8,
    vqtbl2q_u8, vreinterpret_s16_s32, vreinterpret_s16_u16, vreinterpret_s32_s16,
    vreinterpret_s64_s32, vreinterpret_u32_u64, vreinterpret_u32_u8, vreinterpret_u64_u8,
    vreinterpret_u8_s16, vreinterpret_u8_u32, vreinterpretq_s16_s32, vreinterpretq_s16_s64,
    vreinterpretq_s16_u16, vreinterpretq_s16_u8, vreinterpretq_s32_s16, vreinterpretq_u16_s16, vreinterpretq_u16_u8,
    vreinterpretq_u32_s16, vreinterpretq_u32_u16, vreinterpretq_u32_u8, vreinterpretq_u8_s16, vreinterpretq_u8_u16,
    vreinterpretq_u8_u32, vrhaddq_u8, vrsraq_n_s16, vset_lane_u8, vsetq_lane_s16, vsetq_lane_u32,
    vsetq_lane_u8, vshlq_n_s16, vshr_n_s16, vshr_n_s32, vshrn_n_s32, vshrn_n_u16, vshrn_n_u32,
    vshrq_n_s16, vshrq_n_s32, vshrq_n_u16, vshrq_n_u8, vsraq_n_s16, vst1_lane_u32, vst1_s16,
    vst1_u8, vst1q_lane_u32, vst1q_s16, vst1q_u32, vst1q_u8, vsub_s16, vsubl_s16, vsubl_u8,
    vsubq_s16, vsubq_s32, vtrn_s16, vtrn_s32, vtrn_u32, vtrnq_s16, vtrnq_s32, vtstq_s16, vuzp1q_u8,
    vzipq_s16,
};
#[cfg(target_feature = "neon")]
use std::mem;

//------------------------------------------------------------------------------
// Transforms (Paragraph 14.4)

// Inverse transform.
// This code is pretty much the same as TransformOne in the dec_neon.c, except
// for subtraction to *ref. See the comments there for algorithmic explanations.

#[cfg(target_feature = "neon")]
const C1: i16 = WEBP_TRANSFORM_AC3_C1 as i16;
/// half of kC2, actually. See comment above.
#[cfg(target_feature = "neon")]
const C2: i16 = (WEBP_TRANSFORM_AC3_C2 / 2) as i16;

// This code works but is *slower* than the inlined-asm version below
// (with gcc-4.6). So we disable it for now. Later, it'll be conditional to
// WEBP_USE_INTRINSICS define.
// With gcc-4.8, it's a little faster speed than inlined-assembly.
// TODO: b/425837989 - Consider removing the assembly version.
// #if defined(WEBP_USE_INTRINSICS)

/// Treats 'v' as an uint8x8_t and zero extends to an int16x8_t.
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn convert_u8_to_s16_neon(v: uint32x2_t) -> int16x8_t {
    unsafe { vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(v))) }
}

/// Performs unsigned 8b saturation on 'dst01' and 'dst23' storing the result
/// to the corresponding rows of 'dst'.
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn saturate_and_store_4x4_neon(dst: *mut u8, dst01: int16x8_t, dst23: int16x8_t) {
    unsafe {
        // Unsigned saturate to 8b.
        let dst01_u8 = vqmovun_s16(dst01);
        let dst23_u8 = vqmovun_s16(dst23);

        // Store the results.
        vst1_lane_u32::<0>(dst.add(0 * BPS as usize) as *mut u32, vreinterpret_u32_u8(dst01_u8));
        vst1_lane_u32::<1>(dst.add(1 * BPS as usize) as *mut u32, vreinterpret_u32_u8(dst01_u8));
        vst1_lane_u32::<0>(dst.add(2 * BPS as usize) as *mut u32, vreinterpret_u32_u8(dst23_u8));
        vst1_lane_u32::<1>(dst.add(3 * BPS as usize) as *mut u32, vreinterpret_u32_u8(dst23_u8));
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn add_4x4_neon(
    row01: int16x8_t,
    row23: int16x8_t,
    ref_ptr: *const u8, // WEBP_RESTRICT
    dst: *mut u8,       // WEBP_RESTRICT
) {
    unsafe {
        let mut dst01 = vdup_n_u32(0);
        let mut dst23 = vdup_n_u32(0);

        // Load the source pixels.
        dst01 = vld1_lane_u32::<0>(ref_ptr.add(0 * BPS as usize) as *const u32, dst01);
        dst23 = vld1_lane_u32::<0>(ref_ptr.add(2 * BPS as usize) as *const u32, dst23);
        dst01 = vld1_lane_u32::<1>(ref_ptr.add(1 * BPS as usize) as *const u32, dst01);
        dst23 = vld1_lane_u32::<1>(ref_ptr.add(3 * BPS as usize) as *const u32, dst23);

        {
            // Convert to 16b.
            let dst01_s16 = convert_u8_to_s16_neon(dst01);
            let dst23_s16 = convert_u8_to_s16_neon(dst23);

            // Descale with rounding.
            let out01 = vrsraq_n_s16::<3>(dst01_s16, row01);
            let out23 = vrsraq_n_s16::<3>(dst23_s16, row23);
            // Add the inverse transform.
            saturate_and_store_4x4_neon(dst, out01, out23);
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn transpose_8x2_neon(in0: int16x8_t, in1: int16x8_t, out: &mut int16x8x2_t) {
    unsafe {
        // a0 a1 a2 a3 | b0 b1 b2 b3   => a0 b0 c0 d0 | a1 b1 c1 d1
        // c0 c1 c2 c3 | d0 d1 d2 d3      a2 b2 c2 d2 | a3 b3 c3 d3
        let tmp0 = vzipq_s16(in0, in1); // a0 c0 a1 c1 a2 c2 ...
                                        // b0 d0 b1 d1 b2 d2 ...
        *out = vzipq_s16(tmp0.0, tmp0.1);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn transform_pass_neon(rows: &mut int16x8x2_t) {
    unsafe {
        // {rows} = in0 | in4
        //          in8 | in12
        // B1 = in4 | in12
        let b1 = vcombine_s16(vget_high_s16(rows.0), vget_high_s16(rows.1));
        // C0 = kC1 * in4 | kC1 * in12
        // C1 = kC2 * in4 | kC2 * in12
        let c0 = vsraq_n_s16::<1>(b1, vqdmulhq_n_s16(b1, C1));
        let c1 = vqdmulhq_n_s16(b1, C2);
        let a = vqadd_s16(vget_low_s16(rows.0), vget_low_s16(rows.1)); // in0 + in8
        let b = vqsub_s16(vget_low_s16(rows.0), vget_low_s16(rows.1)); // in0 - in8

        // c = kC2 * in4 - kC1 * in12
        // d = kC1 * in4 + kC2 * in12
        let c = vqsub_s16(vget_low_s16(c1), vget_high_s16(c0));
        let d = vqadd_s16(vget_low_s16(c0), vget_high_s16(c1));
        let d0 = vcombine_s16(a, b); // D0 = a | b
        let d1 = vcombine_s16(d, c); // D1 = d | c
        let e0 = vqaddq_s16(d0, d1); // a+d | b+c
        let e_tmp = vqsubq_s16(d0, d1); // a-d | b-c
        let e1 = vcombine_s16(vget_high_s16(e_tmp), vget_low_s16(e_tmp));
        transpose_8x2_neon(e0, e1, rows);
    }
}

#[cfg(target_feature = "neon")]
unsafe fn i_transform_one_neon(
    ref_ptr: *const u8, // WEBP_RESTRICT
    in_: *const i16,    // WEBP_RESTRICT
    dst: *mut u8,       // WEBP_RESTRICT
) {
    unsafe {
        let mut rows: int16x8x2_t = mem::zeroed();
        init_vector2!(rows, vld1q_s16(in_.add(0)), vld1q_s16(in_.add(8)));
        transform_pass_neon(&mut rows);
        transform_pass_neon(&mut rows);
        add_4x4_neon(rows.0, rows.1, ref_ptr, dst);
    }
}

// TODO: b/425837989 - Consider removing the assembly version.
// #else

// static void ITransformOne_NEON(const uint8_t* WEBP_RESTRICT ref,
//                                const int16_t* WEBP_RESTRICT in,
//                                uint8_t* WEBP_RESTRICT dst) {
//   const int kBPS = BPS;
//   const int16_t kC1C2[] = { kC1, kC2, 0, 0 };

//   __asm__ volatile (
//     "vld1.16         {q1, q2}, [%[in]]           \n"
//     "vld1.16         {d0}, [%[kC1C2]]            \n"

//     // d2: in[0]
//     // d3: in[8]
//     // d4: in[4]
//     // d5: in[12]
//     "vswp            d3, d4                      \n"

//     // q8 = {in[4], in[12]} * kC1 * 2 >> 16
//     // q9 = {in[4], in[12]} * kC2 >> 16
//     "vqdmulh.s16     q8, q2, d0[0]               \n"
//     "vqdmulh.s16     q9, q2, d0[1]               \n"

//     // d22 = a = in[0] + in[8]
//     // d23 = b = in[0] - in[8]
//     "vqadd.s16       d22, d2, d3                 \n"
//     "vqsub.s16       d23, d2, d3                 \n"

//     //  q8 = in[4]/[12] * kC1 >> 16
//     "vshr.s16        q8, q8, #1                  \n"

//     // Add {in[4], in[12]} back after the multiplication.
//     "vqadd.s16       q8, q2, q8                  \n"

//     // d20 = c = in[4]*kC2 - in[12]*kC1
//     // d21 = d = in[4]*kC1 + in[12]*kC2
//     "vqsub.s16       d20, d18, d17               \n"
//     "vqadd.s16       d21, d19, d16               \n"

//     // d2 = tmp[0] = a + d
//     // d3 = tmp[1] = b + c
//     // d4 = tmp[2] = b - c
//     // d5 = tmp[3] = a - d
//     "vqadd.s16       d2, d22, d21                \n"
//     "vqadd.s16       d3, d23, d20                \n"
//     "vqsub.s16       d4, d23, d20                \n"
//     "vqsub.s16       d5, d22, d21                \n"

//     "vzip.16         q1, q2                      \n"
//     "vzip.16         q1, q2                      \n"

//     "vswp            d3, d4                      \n"

//     // q8 = {tmp[4], tmp[12]} * kC1 * 2 >> 16
//     // q9 = {tmp[4], tmp[12]} * kC2 >> 16
//     "vqdmulh.s16     q8, q2, d0[0]               \n"
//     "vqdmulh.s16     q9, q2, d0[1]               \n"

//     // d22 = a = tmp[0] + tmp[8]
//     // d23 = b = tmp[0] - tmp[8]
//     "vqadd.s16       d22, d2, d3                 \n"
//     "vqsub.s16       d23, d2, d3                 \n"

//     "vshr.s16        q8, q8, #1                  \n"
//     "vqadd.s16       q8, q2, q8                  \n"

//     // d20 = c = in[4]*kC2 - in[12]*kC1
//     // d21 = d = in[4]*kC1 + in[12]*kC2
//     "vqsub.s16       d20, d18, d17               \n"
//     "vqadd.s16       d21, d19, d16               \n"

//     // d2 = tmp[0] = a + d
//     // d3 = tmp[1] = b + c
//     // d4 = tmp[2] = b - c
//     // d5 = tmp[3] = a - d
//     "vqadd.s16       d2, d22, d21                \n"
//     "vqadd.s16       d3, d23, d20                \n"
//     "vqsub.s16       d4, d23, d20                \n"
//     "vqsub.s16       d5, d22, d21                \n"

//     "vld1.32         d6[0], [%[ref]], %[kBPS]    \n"
//     "vld1.32         d6[1], [%[ref]], %[kBPS]    \n"
//     "vld1.32         d7[0], [%[ref]], %[kBPS]    \n"
//     "vld1.32         d7[1], [%[ref]], %[kBPS]    \n"

//     "sub         %[ref], %[ref], %[kBPS], lsl #2 \n"

//     // (val) + 4 >> 3
//     "vrshr.s16       d2, d2, #3                  \n"
//     "vrshr.s16       d3, d3, #3                  \n"
//     "vrshr.s16       d4, d4, #3                  \n"
//     "vrshr.s16       d5, d5, #3                  \n"

//     "vzip.16         q1, q2                      \n"
//     "vzip.16         q1, q2                      \n"

//     // Must accumulate before saturating
//     "vmovl.u8        q8, d6                      \n"
//     "vmovl.u8        q9, d7                      \n"

//     "vqadd.s16       q1, q1, q8                  \n"
//     "vqadd.s16       q2, q2, q9                  \n"

//     "vqmovun.s16     d0, q1                      \n"
//     "vqmovun.s16     d1, q2                      \n"

//     "vst1.32         d0[0], [%[dst]], %[kBPS]    \n"
//     "vst1.32         d0[1], [%[dst]], %[kBPS]    \n"
//     "vst1.32         d1[0], [%[dst]], %[kBPS]    \n"
//     "vst1.32         d1[1], [%[dst]]             \n"

//     : [in] "+r"(in), [dst] "+r"(dst)               // modified registers
//     : [kBPS] "r"(kBPS), [kC1C2] "r"(kC1C2), [ref] "r"(ref)  // constants
//     : "memory", "q0", "q1", "q2", "q8", "q9", "q10", "q11"  // clobbered
//   );
// }

// #endif    // WEBP_USE_INTRINSICS

#[cfg(target_feature = "neon")]
unsafe fn i_transform_neon(
    ref_: *const u8, // WEBP_RESTRICT
    in_: *const i16, // WEBP_RESTRICT
    dst: *mut u8,    // WEBP_RESTRICT
    do_two: c_int,
) {
    unsafe {
        i_transform_one_neon(ref_, in_, dst);
        if do_two != 0 {
            i_transform_one_neon(ref_.add(4), in_.add(16), dst.add(4));
        }
    }
}

/// Load all 4x4 pixels into a single uint8x16_t variable.
#[cfg(target_feature = "neon")]
unsafe fn load_4x4_neon(src: *const u8) -> uint8x16_t {
    unsafe {
        let mut out = vdupq_n_u32(0);
        out = vld1q_lane_u32::<0>(src.add(0 * BPS as usize) as *const u32, out);
        out = vld1q_lane_u32::<1>(src.add(1 * BPS as usize) as *const u32, out);
        out = vld1q_lane_u32::<2>(src.add(2 * BPS as usize) as *const u32, out);
        out = vld1q_lane_u32::<3>(src.add(3 * BPS as usize) as *const u32, out);
        vreinterpretq_u8_u32(out)
    }
}

// Forward transform.

// TODO: b/425837989 - Consider removing the assembly version.
// #if defined(WEBP_USE_INTRINSICS)

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn transform_4x4_s16_neon(
    a: int16x4_t,
    b: int16x4_t,
    c: int16x4_t,
    d: int16x4_t,
    out01: &mut int16x8_t,
    out32: &mut int16x8_t,
) {
    unsafe {
        let ab = vtrn_s16(a, b);
        let cd = vtrn_s16(c, d);
        let tmp02 = vtrn_s32(vreinterpret_s32_s16(ab.0), vreinterpret_s32_s16(cd.0));
        let tmp13 = vtrn_s32(vreinterpret_s32_s16(ab.1), vreinterpret_s32_s16(cd.1));
        *out01 = vreinterpretq_s16_s64(vcombine_s64(
            vreinterpret_s64_s32(tmp02.0),
            vreinterpret_s64_s32(tmp13.0),
        ));
        *out32 = vreinterpretq_s16_s64(vcombine_s64(
            vreinterpret_s64_s32(tmp13.1),
            vreinterpret_s64_s32(tmp02.1),
        ));
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn diff_u8_to_s16_neon(a: uint8x8_t, b: uint8x8_t) -> int16x8_t {
    unsafe { vreinterpretq_s16_u16(vsubl_u8(a, b)) }
}

#[cfg(target_feature = "neon")]
unsafe fn f_transform_neon(
    src: *const u8,     // WEBP_RESTRICT
    ref_ptr: *const u8, // WEBP_RESTRICT
    out: *mut i16,      // WEBP_RESTRICT
) {
    unsafe {
        // working 4x4 int16 variables
        let mut d0d1 = vdupq_n_s16(0);
        let mut d3d2 = vdupq_n_s16(0);
        {
            let s0 = load_4x4_neon(src);
            let r0 = load_4x4_neon(ref_ptr);
            let d0d1_tmp = diff_u8_to_s16_neon(vget_low_u8(s0), vget_low_u8(r0));
            let d2d3_tmp = diff_u8_to_s16_neon(vget_high_u8(s0), vget_high_u8(r0));
            let d0 = vget_low_s16(d0d1_tmp);
            let d1 = vget_high_s16(d0d1_tmp);
            let d2 = vget_low_s16(d2d3_tmp);
            let d3 = vget_high_s16(d2d3_tmp);
            transform_4x4_s16_neon(d0, d1, d2, d3, &mut d0d1, &mut d3d2);
        }
        {
            // 1rst pass
            let k_cst_937 = vdupq_n_s32(937);
            let k_cst_1812 = vdupq_n_s32(1812);
            let a0a1 = vaddq_s16(d0d1, d3d2); // d0+d3 | d1+d2   (=a0|a1)
            let a3a2 = vsubq_s16(d0d1, d3d2); // d0-d3 | d1-d2   (=a3|a2)
            let a0a1_2 = vshlq_n_s16::<3>(a0a1);
            let tmp0 = vadd_s16(vget_low_s16(a0a1_2), vget_high_s16(a0a1_2));
            let tmp2 = vsub_s16(vget_low_s16(a0a1_2), vget_high_s16(a0a1_2));
            let a3_2217 = vmull_n_s16(vget_low_s16(a3a2), 2217);
            let a2_2217 = vmull_n_s16(vget_high_s16(a3a2), 2217);
            let a2_p_a3 = vmlal_n_s16(a2_2217, vget_low_s16(a3a2), 5352);
            let a3_m_a2 = vmlsl_n_s16(a3_2217, vget_high_s16(a3a2), 5352);
            let tmp1 = vshrn_n_s32::<9>(vaddq_s32(a2_p_a3, k_cst_1812));
            let tmp3 = vshrn_n_s32::<9>(vaddq_s32(a3_m_a2, k_cst_937));
            transform_4x4_s16_neon(tmp0, tmp1, tmp2, tmp3, &mut d0d1, &mut d3d2);
        }
        {
            // 2nd pass
            // the (1<<16) addition is for the replacement: a3!=0  <-> 1-(a3==0)
            let k_cst_12000 = vdupq_n_s32(12000 + (1 << 16));
            let k_cst_51000 = vdupq_n_s32(51000);
            let a0a1 = vaddq_s16(d0d1, d3d2); // d0+d3 | d1+d2   (=a0|a1)
            let a3a2 = vsubq_s16(d0d1, d3d2); // d0-d3 | d1-d2   (=a3|a2)
            let a0_k7 = vadd_s16(vget_low_s16(a0a1), vdup_n_s16(7));
            let out0 = vshr_n_s16::<4>(vadd_s16(a0_k7, vget_high_s16(a0a1)));
            let out2 = vshr_n_s16::<4>(vsub_s16(a0_k7, vget_high_s16(a0a1)));
            let a3_2217 = vmull_n_s16(vget_low_s16(a3a2), 2217);
            let a2_2217 = vmull_n_s16(vget_high_s16(a3a2), 2217);
            let a2_p_a3 = vmlal_n_s16(a2_2217, vget_low_s16(a3a2), 5352);
            let a3_m_a2 = vmlsl_n_s16(a3_2217, vget_high_s16(a3a2), 5352);
            let tmp1 = vaddhn_s32(a2_p_a3, k_cst_12000);
            let out3 = vaddhn_s32(a3_m_a2, k_cst_51000);
            let a3_eq_0 = vreinterpret_s16_u16(vceq_s16(vget_low_s16(a3a2), vdup_n_s16(0)));
            let out1 = vadd_s16(tmp1, a3_eq_0);
            vst1_s16(out.add(0), out0);
            vst1_s16(out.add(4), out1);
            vst1_s16(out.add(8), out2);
            vst1_s16(out.add(12), out3);
        }
    }
}

// TODO: b/425837989 - Consider removing the assembly version.
// #else

// // adapted from vp8/encoder/arm/neon/shortfdct_neon.asm
// static const int16_t kCoeff16[] = {
//   5352,  5352,  5352, 5352, 2217,  2217,  2217, 2217
// };
// static const int32_t kCoeff32[] = {
//    1812,  1812,  1812,  1812,
//     937,   937,   937,   937,
//   12000, 12000, 12000, 12000,
//   51000, 51000, 51000, 51000
// };

// static void FTransform_NEON(const uint8_t* WEBP_RESTRICT src,
//                             const uint8_t* WEBP_RESTRICT ref,
//                             int16_t* WEBP_RESTRICT out) {
//   const int kBPS = BPS;
//   const uint8_t* src_ptr = src;
//   const uint8_t* ref_ptr = ref;
//   const int16_t* coeff16 = kCoeff16;
//   const int32_t* coeff32 = kCoeff32;

//   __asm__ volatile (
//     // load src into q4, q5 in high half
//     "vld1.8 {d8},  [%[src_ptr]], %[kBPS]      \n"
//     "vld1.8 {d10}, [%[src_ptr]], %[kBPS]      \n"
//     "vld1.8 {d9},  [%[src_ptr]], %[kBPS]      \n"
//     "vld1.8 {d11}, [%[src_ptr]]               \n"

//     // load ref into q6, q7 in high half
//     "vld1.8 {d12}, [%[ref_ptr]], %[kBPS]      \n"
//     "vld1.8 {d14}, [%[ref_ptr]], %[kBPS]      \n"
//     "vld1.8 {d13}, [%[ref_ptr]], %[kBPS]      \n"
//     "vld1.8 {d15}, [%[ref_ptr]]               \n"

//     // Pack the high values in to q4 and q6
//     "vtrn.32     q4, q5                       \n"
//     "vtrn.32     q6, q7                       \n"

//     // d[0-3] = src - ref
//     "vsubl.u8    q0, d8, d12                  \n"
//     "vsubl.u8    q1, d9, d13                  \n"

//     // load coeff16 into q8(d16=5352, d17=2217)
//     "vld1.16     {q8}, [%[coeff16]]           \n"

//     // load coeff32 high half into q9 = 1812, q10 = 937
//     "vld1.32     {q9, q10}, [%[coeff32]]!     \n"

//     // load coeff32 low half into q11=12000, q12=51000
//     "vld1.32     {q11,q12}, [%[coeff32]]      \n"

//     // part 1
//     // Transpose. Register dN is the same as dN in C
//     "vtrn.32         d0, d2                   \n"
//     "vtrn.32         d1, d3                   \n"
//     "vtrn.16         d0, d1                   \n"
//     "vtrn.16         d2, d3                   \n"

//     "vadd.s16        d4, d0, d3               \n" // a0 = d0 + d3
//     "vadd.s16        d5, d1, d2               \n" // a1 = d1 + d2
//     "vsub.s16        d6, d1, d2               \n" // a2 = d1 - d2
//     "vsub.s16        d7, d0, d3               \n" // a3 = d0 - d3

//     "vadd.s16        d0, d4, d5               \n" // a0 + a1
//     "vshl.s16        d0, d0, #3               \n" // temp[0+i*4] = (a0+a1) << 3
//     "vsub.s16        d2, d4, d5               \n" // a0 - a1
//     "vshl.s16        d2, d2, #3               \n" // (temp[2+i*4] = (a0-a1) << 3

//     "vmlal.s16       q9, d7, d16              \n" // a3*5352 + 1812
//     "vmlal.s16       q10, d7, d17             \n" // a3*2217 + 937
//     "vmlal.s16       q9, d6, d17              \n" // a2*2217 + a3*5352 + 1812
//     "vmlsl.s16       q10, d6, d16             \n" // a3*2217 + 937 - a2*5352

//     // temp[1+i*4] = (d2*2217 + d3*5352 + 1812) >> 9
//     // temp[3+i*4] = (d3*2217 + 937 - d2*5352) >> 9
//     "vshrn.s32       d1, q9, #9               \n"
//     "vshrn.s32       d3, q10, #9              \n"

//     // part 2
//     // transpose d0=ip[0], d1=ip[4], d2=ip[8], d3=ip[12]
//     "vtrn.32         d0, d2                   \n"
//     "vtrn.32         d1, d3                   \n"
//     "vtrn.16         d0, d1                   \n"
//     "vtrn.16         d2, d3                   \n"

//     "vmov.s16        d26, #7                  \n"

//     "vadd.s16        d4, d0, d3               \n" // a1 = ip[0] + ip[12]
//     "vadd.s16        d5, d1, d2               \n" // b1 = ip[4] + ip[8]
//     "vsub.s16        d6, d1, d2               \n" // c1 = ip[4] - ip[8]
//     "vadd.s16        d4, d4, d26              \n" // a1 + 7
//     "vsub.s16        d7, d0, d3               \n" // d1 = ip[0] - ip[12]

//     "vadd.s16        d0, d4, d5               \n" // op[0] = a1 + b1 + 7
//     "vsub.s16        d2, d4, d5               \n" // op[8] = a1 - b1 + 7

//     "vmlal.s16       q11, d7, d16             \n" // d1*5352 + 12000
//     "vmlal.s16       q12, d7, d17             \n" // d1*2217 + 51000

//     "vceq.s16        d4, d7, #0               \n"

//     "vshr.s16        d0, d0, #4               \n"
//     "vshr.s16        d2, d2, #4               \n"

//     "vmlal.s16       q11, d6, d17             \n" // c1*2217 + d1*5352 + 12000
//     "vmlsl.s16       q12, d6, d16             \n" // d1*2217 - c1*5352 + 51000

//     "vmvn            d4, d4                   \n" // !(d1 == 0)
//     // op[4] = (c1*2217 + d1*5352 + 12000)>>16
//     "vshrn.s32       d1, q11, #16             \n"
//     // op[4] += (d1!=0)
//     "vsub.s16        d1, d1, d4               \n"
//     // op[12]= (d1*2217 - c1*5352 + 51000)>>16
//     "vshrn.s32       d3, q12, #16             \n"

//     // set result to out array
//     "vst1.16         {q0, q1}, [%[out]]   \n"
//     : [src_ptr] "+r"(src_ptr), [ref_ptr] "+r"(ref_ptr),
//       [coeff32] "+r"(coeff32)          // modified registers
//     : [kBPS] "r"(kBPS), [coeff16] "r"(coeff16),
//       [out] "r"(out)                   // constants
//     : "memory", "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9",
//       "q10", "q11", "q12", "q13"       // clobbered
//   );
// }

// #endif

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn load_lane_16b<const LANE: c_int>(
    src: &mut *const i16,
    value: &mut int16x4_t,
    stride: usize,
) {
    unsafe {
        *value = vld1_lane_s16(*src, *value, LANE);
        *src = (*src).add(stride);
    }
}

#[cfg(target_feature = "neon")]
unsafe fn f_transform_wht_neon(
    mut src: *const i16, // WEBP_RESTRICT
    out: *mut i16,       // WEBP_RESTRICT
) {
    unsafe {
        let stride = 16;
        let zero = vdup_n_s16(0);
        let mut tmp0: int32x4x4_t = mem::zeroed();
        let mut in_: int16x4x4_t = mem::zeroed();
        init_vector4!(in_, zero, zero, zero, zero);
        load_lane_16b::<0>(&mut src, &mut in_.0, stride);
        load_lane_16b::<0>(&mut src, &mut in_.1, stride);
        load_lane_16b::<0>(&mut src, &mut in_.2, stride);
        load_lane_16b::<0>(&mut src, &mut in_.3, stride);
        load_lane_16b::<1>(&mut src, &mut in_.0, stride);
        load_lane_16b::<1>(&mut src, &mut in_.1, stride);
        load_lane_16b::<1>(&mut src, &mut in_.2, stride);
        load_lane_16b::<1>(&mut src, &mut in_.3, stride);
        load_lane_16b::<2>(&mut src, &mut in_.0, stride);
        load_lane_16b::<2>(&mut src, &mut in_.1, stride);
        load_lane_16b::<2>(&mut src, &mut in_.2, stride);
        load_lane_16b::<2>(&mut src, &mut in_.3, stride);
        load_lane_16b::<3>(&mut src, &mut in_.0, stride);
        load_lane_16b::<3>(&mut src, &mut in_.1, stride);
        load_lane_16b::<3>(&mut src, &mut in_.2, stride);
        load_lane_16b::<3>(&mut src, &mut in_.3, stride);

        {
            // a0 = in[0 * 16] + in[2 * 16]
            // a1 = in[1 * 16] + in[3 * 16]
            // a2 = in[1 * 16] - in[3 * 16]
            // a3 = in[0 * 16] - in[2 * 16]
            let a0 = vaddl_s16(in_.0, in_.2);
            let a1 = vaddl_s16(in_.1, in_.3);
            let a2 = vsubl_s16(in_.1, in_.3);
            let a3 = vsubl_s16(in_.0, in_.2);
            tmp0.0 = vaddq_s32(a0, a1);
            tmp0.1 = vaddq_s32(a3, a2);
            tmp0.2 = vsubq_s32(a3, a2);
            tmp0.3 = vsubq_s32(a0, a1);
        }
        {
            let tmp1 = transpose_4x4_neon(tmp0);
            // a0 = tmp[0 + i] + tmp[ 8 + i]
            // a1 = tmp[4 + i] + tmp[12 + i]
            // a2 = tmp[4 + i] - tmp[12 + i]
            // a3 = tmp[0 + i] - tmp[ 8 + i]
            let a0 = vaddq_s32(tmp1.0, tmp1.2);
            let a1 = vaddq_s32(tmp1.1, tmp1.3);
            let a2 = vsubq_s32(tmp1.1, tmp1.3);
            let a3 = vsubq_s32(tmp1.0, tmp1.2);
            let b0 = vhaddq_s32(a0, a1); // (a0 + a1) >> 1
            let b1 = vhaddq_s32(a3, a2); // (a3 + a2) >> 1
            let b2 = vhsubq_s32(a3, a2); // (a3 - a2) >> 1
            let b3 = vhsubq_s32(a0, a1); // (a0 - a1) >> 1
            let out0 = vmovn_s32(b0);
            let out1 = vmovn_s32(b1);
            let out2 = vmovn_s32(b2);
            let out3 = vmovn_s32(b3);

            vst1_s16(out.add(0), out0);
            vst1_s16(out.add(4), out1);
            vst1_s16(out.add(8), out2);
            vst1_s16(out.add(12), out3);
        }
    }
}

//------------------------------------------------------------------------------
// Texture distortion
//
// We try to match the spectral content (weighted) between source and
// reconstructed samples.

// a 0123, b 0123
// a 4567, b 4567
// a 89ab, b 89ab
// a cdef, b cdef
//
// transpose
//
// a 048c, b 048c
// a 159d, b 159d
// a 26ae, b 26ae
// a 37bf, b 37bf
//
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn disto_transpose_4x4_s16_neon(mut q4_in: int16x8x4_t) -> int16x8x4_t {
    unsafe {
        let q2_tmp0 = vtrnq_s16(q4_in.0, q4_in.1);
        let q2_tmp1 = vtrnq_s16(q4_in.2, q4_in.3);
        let q2_tmp2 = vtrnq_s32(vreinterpretq_s32_s16(q2_tmp0.0), vreinterpretq_s32_s16(q2_tmp1.0));
        let q2_tmp3 = vtrnq_s32(vreinterpretq_s32_s16(q2_tmp0.1), vreinterpretq_s32_s16(q2_tmp1.1));
        q4_in.0 = vreinterpretq_s16_s32(q2_tmp2.0);
        q4_in.2 = vreinterpretq_s16_s32(q2_tmp2.1);
        q4_in.1 = vreinterpretq_s16_s32(q2_tmp3.0);
        q4_in.3 = vreinterpretq_s16_s32(q2_tmp3.1);
        q4_in
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn disto_horizontal_pass_neon(q4_in: int16x8x4_t) -> int16x8x4_t {
    unsafe {
        // {a0, a1} = {in[0] + in[2], in[1] + in[3]}
        // {a3, a2} = {in[0] - in[2], in[1] - in[3]}
        let q_a0 = vaddq_s16(q4_in.0, q4_in.2);
        let q_a1 = vaddq_s16(q4_in.1, q4_in.3);
        let q_a3 = vsubq_s16(q4_in.0, q4_in.2);
        let q_a2 = vsubq_s16(q4_in.1, q4_in.3);
        let mut q4_out: int16x8x4_t = mem::zeroed();
        // tmp[0] = a0 + a1
        // tmp[1] = a3 + a2
        // tmp[2] = a3 - a2
        // tmp[3] = a0 - a1
        init_vector4!(
            q4_out,
            vabsq_s16(vaddq_s16(q_a0, q_a1)),
            vabsq_s16(vaddq_s16(q_a3, q_a2)),
            vabdq_s16(q_a3, q_a2),
            vabdq_s16(q_a0, q_a1)
        );
        q4_out
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn disto_vertical_pass_neon(q4_in: uint8x8x4_t) -> int16x8x4_t {
    unsafe {
        let q_a0 = vreinterpretq_s16_u16(vaddl_u8(q4_in.0, q4_in.2));
        let q_a1 = vreinterpretq_s16_u16(vaddl_u8(q4_in.1, q4_in.3));
        let q_a2 = vreinterpretq_s16_u16(vsubl_u8(q4_in.1, q4_in.3));
        let q_a3 = vreinterpretq_s16_u16(vsubl_u8(q4_in.0, q4_in.2));
        let mut q4_out: int16x8x4_t = mem::zeroed();

        init_vector4!(
            q4_out,
            vaddq_s16(q_a0, q_a1),
            vaddq_s16(q_a3, q_a2),
            vsubq_s16(q_a3, q_a2),
            vsubq_s16(q_a0, q_a1)
        );
        q4_out
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn disto_load_w_neon(w: *const u16) -> int16x4x4_t {
    unsafe {
        let q_w07 = vld1q_u16(w.add(0));
        let q_w8f = vld1q_u16(w.add(8));
        let mut d4_w: int16x4x4_t = mem::zeroed();
        init_vector4!(
            d4_w,
            vget_low_s16(vreinterpretq_s16_u16(q_w07)),
            vget_high_s16(vreinterpretq_s16_u16(q_w07)),
            vget_low_s16(vreinterpretq_s16_u16(q_w8f)),
            vget_high_s16(vreinterpretq_s16_u16(q_w8f))
        );
        d4_w
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn disto_sum_neon(q4_in: int16x8x4_t, d4_w: int16x4x4_t) -> int32x2_t {
    unsafe {
        // sum += w[ 0] * abs(b0);
        // sum += w[ 4] * abs(b1);
        // sum += w[ 8] * abs(b2);
        // sum += w[12] * abs(b3);
        let mut q_sum0 = vmull_s16(d4_w.0, vget_low_s16(q4_in.0));
        let mut q_sum1 = vmull_s16(d4_w.1, vget_low_s16(q4_in.1));
        let mut q_sum2 = vmull_s16(d4_w.2, vget_low_s16(q4_in.2));
        let mut q_sum3 = vmull_s16(d4_w.3, vget_low_s16(q4_in.3));

        q_sum0 = vmlsl_s16(q_sum0, d4_w.0, vget_high_s16(q4_in.0));
        q_sum1 = vmlsl_s16(q_sum1, d4_w.1, vget_high_s16(q4_in.1));
        q_sum2 = vmlsl_s16(q_sum2, d4_w.2, vget_high_s16(q4_in.2));
        q_sum3 = vmlsl_s16(q_sum3, d4_w.3, vget_high_s16(q4_in.3));

        q_sum0 = vaddq_s32(q_sum0, q_sum1);
        q_sum2 = vaddq_s32(q_sum2, q_sum3);
        q_sum2 = vaddq_s32(q_sum0, q_sum2);
        let mut d_sum = vpadd_s32(vget_low_s32(q_sum2), vget_high_s32(q_sum2));
        d_sum = vpadd_s32(d_sum, d_sum);
        d_sum
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn load_lane_32b<const LANE: c_int>(src: *const u8, value: &mut uint32x2_t) {
    unsafe { *value = vld1_lane_u32(src as *const u32, *value, LANE) }
}

/// Hadamard transform
/// Returns the weighted sum of the absolute value of transformed coefficients.
/// w[] contains a row-major 4 by 4 symmetric matrix.
#[cfg(target_feature = "neon")]
unsafe fn disto_4x4_neon(
    a: *const u8,  // WEBP_RESTRICT
    b: *const u8,  // WEBP_RESTRICT
    w: *const u16, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let mut d_in_ab_0123 = vdup_n_u32(0);
        let mut d_in_ab_4567 = vdup_n_u32(0);
        let mut d_in_ab_89ab = vdup_n_u32(0);
        let mut d_in_ab_cdef = vdup_n_u32(0);
        let mut d4_in: uint8x8x4_t = mem::zeroed();

        // load data a, b
        load_lane_32b::<0>(a.add(0 * BPS as usize), &mut d_in_ab_0123);
        load_lane_32b::<0>(a.add(1 * BPS as usize), &mut d_in_ab_4567);
        load_lane_32b::<0>(a.add(2 * BPS as usize), &mut d_in_ab_89ab);
        load_lane_32b::<0>(a.add(3 * BPS as usize), &mut d_in_ab_cdef);
        load_lane_32b::<1>(b.add(0 * BPS as usize), &mut d_in_ab_0123);
        load_lane_32b::<1>(b.add(1 * BPS as usize), &mut d_in_ab_4567);
        load_lane_32b::<1>(b.add(2 * BPS as usize), &mut d_in_ab_89ab);
        load_lane_32b::<1>(b.add(3 * BPS as usize), &mut d_in_ab_cdef);

        init_vector4!(
            d4_in,
            vreinterpret_u8_u32(d_in_ab_0123),
            vreinterpret_u8_u32(d_in_ab_4567),
            vreinterpret_u8_u32(d_in_ab_89ab),
            vreinterpret_u8_u32(d_in_ab_cdef)
        );

        {
            // Vertical pass first to avoid a transpose (vertical and horizontal passes
            // are commutative because w/kWeightY is symmetric) and subsequent
            // transpose.
            let q4_v = disto_vertical_pass_neon(d4_in);
            let d4_w = disto_load_w_neon(w);
            // horizontal pass
            let q4_t = disto_transpose_4x4_s16_neon(q4_v);
            let q4_h = disto_horizontal_pass_neon(q4_t);
            let mut d_sum = disto_sum_neon(q4_h, d4_w);

            // abs(sum2 - sum1) >> 5
            d_sum = vabs_s32(d_sum);
            d_sum = vshr_n_s32::<5>(d_sum);
            vget_lane_s32::<0>(d_sum)
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn disto_16x16_neon(
    a: *const u8,  // WEBP_RESTRICT
    b: *const u8,  // WEBP_RESTRICT
    w: *const u16, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let mut d = 0;
        for y in (0..16 * BPS).step_by(4 * BPS as usize) {
            for x in (0..16).step_by(4) {
                d += disto_4x4_neon(a.add(x + y as usize), b.add(x + y as usize), w);
            }
        }
        d
    }
}

//------------------------------------------------------------------------------

#[cfg(target_feature = "neon")]
unsafe fn collect_histogram_neon(
    ref_ptr: *const u8, // WEBP_RESTRICT
    pred: *const u8,    // WEBP_RESTRICT
    start_block: c_int,
    end_block: c_int,
    histo: &mut VP8Histogram, // WEBP_RESTRICT
) {
    unsafe {
        let max_coeff_thresh = vdupq_n_u16(MAX_COEFF_THRESH as u16);
        let mut distribution = [0; (MAX_COEFF_THRESH + 1) as usize];
        let mut bins_arr = [0u8; 16];
        for j in start_block..end_block {
            let scan = VP8DspScan[j as usize] as usize;
            let (a0, b0) = ftransform_regs_neon(
                load_4x4_neon(ref_ptr.add(scan)),
                load_4x4_neon(pred.add(scan)),
            );
            let a1 = vreinterpretq_u16_s16(vabsq_s16(a0));
            let b1 = vreinterpretq_u16_s16(vabsq_s16(b0));
            let a3 = vminq_u16(vshrq_n_u16::<3>(a1), max_coeff_thresh);
            let b3 = vminq_u16(vshrq_n_u16::<3>(b1), max_coeff_thresh);
            let bins = vcombine_u8(vmovn_u16(a3), vmovn_u16(b3));
            if vmaxvq_u32(vreinterpretq_u32_u8(bins)) == 0 {
                distribution[0] += 16;
            } else {
                vst1q_u8(bins_arr.as_mut_ptr(), bins);
                for k in 0..16 {
                    *distribution.get_unchecked_mut(*bins_arr.get_unchecked(k) as usize) += 1;
                }
            }
        }
        vp8_set_histogram_data(&distribution, histo);
    }
}

//------------------------------------------------------------------------------

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn accumulate_sse16_neon(
    a: *const u8, // WEBP_RESTRICT
    b: *const u8, // WEBP_RESTRICT
    sum: &mut uint32x4_t,
) {
    unsafe {
        let a0 = vld1q_u8(a);
        let b0 = vld1q_u8(b);
        let abs_diff = vabdq_u8(a0, b0);
        let prod1 = vmull_u8(vget_low_u8(abs_diff), vget_low_u8(abs_diff));
        let prod2 = vmull_u8(vget_high_u8(abs_diff), vget_high_u8(abs_diff));
        /* pair-wise adds and widen */
        let sum1 = vpaddlq_u16(prod1);
        let sum2 = vpaddlq_u16(prod2);
        *sum = vaddq_u32(*sum, vaddq_u32(sum1, sum2));
    }
}

/// Horizontal sum of all four uint32_t values in 'sum'.
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn sum_to_int_neon(sum: uint32x4_t) -> c_int {
    unsafe {
        #[cfg(target_arch = "aarch64")]
        {
            vaddvq_u32(sum) as c_int
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let sum2 = vpaddlq_u32(sum);
            let sum3 = vadd_u32(
                vreinterpret_u32_u64(vget_low_u64(sum2)),
                vreinterpret_u32_u64(vget_high_u64(sum2)),
            );
            vget_lane_u32(sum3, 0) as c_int
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn sse_16x16_neon(
    a: *const u8, // WEBP_RESTRICT
    b: *const u8, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let mut sum = vdupq_n_u32(0);
        for y in 0..16 {
            accumulate_sse16_neon(a.add(y * BPS as usize), b.add(y * BPS as usize), &mut sum);
        }
        sum_to_int_neon(sum)
    }
}

#[cfg(target_feature = "neon")]
unsafe fn sse_16x8_neon(
    a: *const u8, // WEBP_RESTRICT
    b: *const u8, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let mut sum = vdupq_n_u32(0);
        for y in 0..8 {
            accumulate_sse16_neon(a.add(y * BPS as usize), b.add(y * BPS as usize), &mut sum);
        }
        sum_to_int_neon(sum)
    }
}

#[cfg(target_feature = "neon")]
unsafe fn sse_8x8_neon(
    a: *const u8, // WEBP_RESTRICT
    b: *const u8, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let mut sum = vdupq_n_u32(0);
        for y in 0..8 {
            let a0 = vld1_u8(a.add(y * BPS as usize));
            let b0 = vld1_u8(b.add(y * BPS as usize));
            let abs_diff = vabd_u8(a0, b0);
            let prod = vmull_u8(abs_diff, abs_diff);
            sum = vpadalq_u16(sum, prod);
        }
        sum_to_int_neon(sum)
    }
}

#[cfg(target_feature = "neon")]
unsafe fn sse_4x4_neon(
    a: *const u8, // WEBP_RESTRICT
    b: *const u8, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let a0 = load_4x4_neon(a);
        let b0 = load_4x4_neon(b);
        let abs_diff = vabdq_u8(a0, b0);
        let prod1 = vmull_u8(vget_low_u8(abs_diff), vget_low_u8(abs_diff));
        let prod2 = vmull_u8(vget_high_u8(abs_diff), vget_high_u8(abs_diff));
        /* pair-wise adds and widen */
        let sum1 = vpaddlq_u16(prod1);
        let sum2 = vpaddlq_u16(prod2);
        sum_to_int_neon(vaddq_u32(sum1, sum2))
    }
}

//------------------------------------------------------------------------------

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn quantize_neon(
    in_: *mut i16,         // WEBP_RESTRICT
    mtx: *const VP8Matrix, // WEBP_RESTRICT
    offset: usize,
) -> int16x8_t {
    unsafe {
        let sharp = vld1q_u16((*mtx).sharpen.as_ptr().add(offset));
        let q = vld1q_u16((*mtx).q.as_ptr().add(offset));
        let iq = vld1q_u16((*mtx).iq.as_ptr().add(offset));
        let bias0 = vld1q_u32((*mtx).bias.as_ptr().add(offset + 0));
        let bias1 = vld1q_u32((*mtx).bias.as_ptr().add(offset + 4));

        let a = vld1q_s16(in_.add(offset)); // in
        let b = vreinterpretq_u16_s16(vabsq_s16(a)); // coeff = abs(in)
        let sign = vshrq_n_s16::<15>(a); // sign
        let c = vaddq_u16(b, sharp); // + sharpen
        let m0 = vmull_u16(vget_low_u16(c), vget_low_u16(iq));
        let m1 = vmull_u16(vget_high_u16(c), vget_high_u16(iq));
        let m2 = vhaddq_u32(m0, bias0);
        let m3 = vhaddq_u32(m1, bias1); // (coeff * iQ + bias) >> 1
        let c0 = vcombine_u16(vshrn_n_u32::<16>(m2), vshrn_n_u32::<16>(m3)); // QFIX=17 = 16+1
        let c1 = vminq_u16(c0, vdupq_n_u16(MAX_LEVEL as u16));
        let c2 = veorq_s16(vreinterpretq_s16_u16(c1), sign);
        let c3 = vsubq_s16(c2, sign); // restore sign
        let c4 = vmulq_s16(c3, vreinterpretq_s16_u16(q));
        vst1q_s16(in_.add(offset), c4);
        debug_assert!(QFIX == 17); // this function can't work as is if QFIX != 16+1
        c3
    }
}

#[cfg(target_feature = "neon")]
#[rustfmt::skip]
const ZIGZAG_SHUFFLE_LO: [u8; 16] = [
     0,  1,  2,  3,  8,  9, 16, 17, 10, 11,  4,  5,  6,  7, 12, 13,
];
#[cfg(target_feature = "neon")]
#[rustfmt::skip]
const ZIGZAG_SHUFFLE_HI: [u8; 16] = [
    18, 19, 24, 25, 26, 27, 20, 21, 14, 15, 22, 23, 28, 29, 30, 31,
];

#[cfg(target_feature = "neon")]
unsafe fn quantize_block_neon(
    in_: *mut i16,
    out: *mut i16,
    mtx: *const VP8Matrix, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let out0 = quantize_neon(in_, mtx, 0);
        let out1 = quantize_neon(in_, mtx, 8);
        let all_out = uint8x16x2_t(vreinterpretq_u8_s16(out0), vreinterpretq_u8_s16(out1));
        let zz0 = vqtbl2q_u8(all_out, vld1q_u8(ZIGZAG_SHUFFLE_LO.as_ptr()));
        let zz1 = vqtbl2q_u8(all_out, vld1q_u8(ZIGZAG_SHUFFLE_HI.as_ptr()));
        vst1q_u8(out.add(0) as *mut u8, zz0);
        vst1q_u8(out.add(8) as *mut u8, zz1);
        (vmaxvq_u32(vreinterpretq_u32_s16(vorrq_s16(out0, out1))) != 0) as c_int
    }
}

//------------------------------------------------------------------------------
// Register-resident NEON primitives for fused quant_enc mode selection

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(crate) unsafe fn load_4x4_u8_neon(src: *const u8) -> uint8x16_t {
    unsafe { load_4x4_neon(src) }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(crate) unsafe fn store_4x4_u8_neon(dst: *mut u8, px: uint8x16_t) {
    unsafe {
        let px32 = vreinterpretq_u32_u8(px);
        vst1q_lane_u32::<0>(dst.add(0 * BPS as usize) as *mut u32, px32);
        vst1q_lane_u32::<1>(dst.add(1 * BPS as usize) as *mut u32, px32);
        vst1q_lane_u32::<2>(dst.add(2 * BPS as usize) as *mut u32, px32);
        vst1q_lane_u32::<3>(dst.add(3 * BPS as usize) as *mut u32, px32);
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(crate) unsafe fn ftransform_regs_neon(
    s0: uint8x16_t,
    r0: uint8x16_t,
) -> (int16x8_t, int16x8_t) {
    unsafe {
        let mut d0d1 = vdupq_n_s16(0);
        let mut d3d2 = vdupq_n_s16(0);
        {
            let d0d1_tmp = diff_u8_to_s16_neon(vget_low_u8(s0), vget_low_u8(r0));
            let d2d3_tmp = diff_u8_to_s16_neon(vget_high_u8(s0), vget_high_u8(r0));
            transform_4x4_s16_neon(
                vget_low_s16(d0d1_tmp),
                vget_high_s16(d0d1_tmp),
                vget_low_s16(d2d3_tmp),
                vget_high_s16(d2d3_tmp),
                &mut d0d1,
                &mut d3d2,
            );
        }
        {
            let k_cst_937 = vdupq_n_s32(937);
            let k_cst_1812 = vdupq_n_s32(1812);
            let a0a1 = vaddq_s16(d0d1, d3d2);
            let a3a2 = vsubq_s16(d0d1, d3d2);
            let a0a1_2 = vshlq_n_s16::<3>(a0a1);
            let tmp0 = vadd_s16(vget_low_s16(a0a1_2), vget_high_s16(a0a1_2));
            let tmp2 = vsub_s16(vget_low_s16(a0a1_2), vget_high_s16(a0a1_2));
            let a3_2217 = vmull_n_s16(vget_low_s16(a3a2), 2217);
            let a2_2217 = vmull_n_s16(vget_high_s16(a3a2), 2217);
            let a2_p_a3 = vmlal_n_s16(a2_2217, vget_low_s16(a3a2), 5352);
            let a3_m_a2 = vmlsl_n_s16(a3_2217, vget_high_s16(a3a2), 5352);
            let tmp1 = vshrn_n_s32::<9>(vaddq_s32(a2_p_a3, k_cst_1812));
            let tmp3 = vshrn_n_s32::<9>(vaddq_s32(a3_m_a2, k_cst_937));
            transform_4x4_s16_neon(tmp0, tmp1, tmp2, tmp3, &mut d0d1, &mut d3d2);
        }
        {
            let k_cst_12000 = vdupq_n_s32(12000 + (1 << 16));
            let k_cst_51000 = vdupq_n_s32(51000);
            let a0a1 = vaddq_s16(d0d1, d3d2);
            let a3a2 = vsubq_s16(d0d1, d3d2);
            let a0_k7 = vadd_s16(vget_low_s16(a0a1), vdup_n_s16(7));
            let out0 = vshr_n_s16::<4>(vadd_s16(a0_k7, vget_high_s16(a0a1)));
            let out2 = vshr_n_s16::<4>(vsub_s16(a0_k7, vget_high_s16(a0a1)));
            let a3_2217 = vmull_n_s16(vget_low_s16(a3a2), 2217);
            let a2_2217 = vmull_n_s16(vget_high_s16(a3a2), 2217);
            let a2_p_a3 = vmlal_n_s16(a2_2217, vget_low_s16(a3a2), 5352);
            let a3_m_a2 = vmlsl_n_s16(a3_2217, vget_high_s16(a3a2), 5352);
            let tmp1 = vaddhn_s32(a2_p_a3, k_cst_12000);
            let out3 = vaddhn_s32(a3_m_a2, k_cst_51000);
            let a3_eq_0 = vreinterpret_s16_u16(vceq_s16(vget_low_s16(a3a2), vdup_n_s16(0)));
            let out1 = vadd_s16(tmp1, a3_eq_0);
            (vcombine_s16(out0, out1), vcombine_s16(out2, out3))
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
unsafe fn quantize_half_mag_neon<const HAS_SHARPEN: bool>(
    a: int16x8_t,
    mtx: *const VP8Matrix,
    offset: usize,
) -> (uint16x8_t, int16x8_t) {
    unsafe {
        let iq = vld1q_u16((*mtx).iq.as_ptr().add(offset));
        let bias0 = vld1q_u32((*mtx).bias.as_ptr().add(offset + 0));
        let bias1 = vld1q_u32((*mtx).bias.as_ptr().add(offset + 4));

        let b = vreinterpretq_u16_s16(vabsq_s16(a));
        let sign = vshrq_n_s16::<15>(a);
        let c = if HAS_SHARPEN {
            vaddq_u16(b, vld1q_u16((*mtx).sharpen.as_ptr().add(offset)))
        } else {
            b
        };
        let m0 = vmull_u16(vget_low_u16(c), vget_low_u16(iq));
        let m1 = vmull_u16(vget_high_u16(c), vget_high_u16(iq));
        let m2 = vhaddq_u32(m0, bias0);
        let m3 = vhaddq_u32(m1, bias1);
        let c0 = vcombine_u16(vshrn_n_u32::<16>(m2), vshrn_n_u32::<16>(m3));
        (c0, sign)
    }
}

/// Quantizes a 4x4 block in registers, returning `(deq0, deq1, zz0, zz1, nz_nib_mask64)`.
/// `nz_nib_mask64` has nibble `k` (`0xf << (k * 4)`) set iff zigzag level `k` is non-zero.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(crate) unsafe fn do_quantize_block_regs_neon<const HAS_SHARPEN: bool>(
    c0: int16x8_t,
    c1: int16x8_t,
    mtx: *const VP8Matrix,
) -> (int16x8_t, int16x8_t, int16x8_t, int16x8_t, u64) {
    unsafe {
        let (mag0, sign0) = quantize_half_mag_neon::<HAS_SHARPEN>(c0, mtx, 0);
        let (mag1, sign1) = quantize_half_mag_neon::<HAS_SHARPEN>(c1, mtx, 8);
        if vmaxvq_u32(vreinterpretq_u32_u16(vorrq_u16(mag0, mag1))) == 0 {
            let z = vdupq_n_s16(0);
            return (z, z, z, z, 0);
        }
        let max_lvl = vdupq_n_u16(MAX_LEVEL as u16);
        let cl0 = vminq_u16(mag0, max_lvl);
        let cl1 = vminq_u16(mag1, max_lvl);
        let lvl0 = vsubq_s16(veorq_s16(vreinterpretq_s16_u16(cl0), sign0), sign0);
        let lvl1 = vsubq_s16(veorq_s16(vreinterpretq_s16_u16(cl1), sign1), sign1);
        let q0 = vreinterpretq_s16_u16(vld1q_u16((*mtx).q.as_ptr()));
        let q1 = vreinterpretq_s16_u16(vld1q_u16((*mtx).q.as_ptr().add(8)));
        let deq0 = vmulq_s16(lvl0, q0);
        let deq1 = vmulq_s16(lvl1, q1);
        let all_out = uint8x16x2_t(vreinterpretq_u8_s16(lvl0), vreinterpretq_u8_s16(lvl1));
        let zz0 = vreinterpretq_s16_u8(vqtbl2q_u8(all_out, vld1q_u8(ZIGZAG_SHUFFLE_LO.as_ptr())));
        let zz1 = vreinterpretq_s16_u8(vqtbl2q_u8(all_out, vld1q_u8(ZIGZAG_SHUFFLE_HI.as_ptr())));
        let nz0 = vtstq_s16(zz0, zz0);
        let nz1 = vtstq_s16(zz1, zz1);
        let nz8 = vuzp1q_u8(vreinterpretq_u8_u16(nz0), vreinterpretq_u8_u16(nz1));
        let nz_nib = vget_lane_u64(
            vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(nz8))),
            0,
        );
        (deq0, deq1, zz0, zz1, nz_nib)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(crate) unsafe fn itransform_one_regs_known_neon(
    ref_u8: uint8x16_t,
    d0: int16x8_t,
    d1: int16x8_t,
    ac_zero: bool,
) -> uint8x16_t {
    unsafe {
        if ac_zero {
            let dc = (vgetq_lane_s16::<0>(d0).wrapping_add(4)) >> 3;
            if dc == 0 {
                return ref_u8;
            }
            let vdc = vdupq_n_s16(dc);
            let out01 = vqmovun_s16(vaddq_s16(
                vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ref_u8))),
                vdc,
            ));
            let out23 = vqmovun_s16(vaddq_s16(
                vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(ref_u8))),
                vdc,
            ));
            return vcombine_u8(out01, out23);
        }
        let mut rows = int16x8x2_t(d0, d1);
        transform_pass_neon(&mut rows);
        transform_pass_neon(&mut rows);
        let ref01 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ref_u8)));
        let ref23 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(ref_u8)));
        let out01 = vqmovun_s16(vrsraq_n_s16::<3>(ref01, rows.0));
        let out23 = vqmovun_s16(vrsraq_n_s16::<3>(ref23, rows.1));
        vcombine_u8(out01, out23)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(crate) unsafe fn itransform_one_regs_neon(
    ref_u8: uint8x16_t,
    d0: int16x8_t,
    d1: int16x8_t,
) -> uint8x16_t {
    unsafe {
        let ac_or = vorrq_s16(vsetq_lane_s16::<0>(0, d0), d1);
        let ac_zero = vmaxvq_u32(vreinterpretq_u32_s16(ac_or)) == 0;
        itransform_one_regs_known_neon(ref_u8, d0, d1, ac_zero)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(crate) unsafe fn sse4x4_regs_neon(a: uint8x16_t, b: uint8x16_t) -> c_int {
    unsafe {
        let abs_diff = vabdq_u8(a, b);
        let p0 = vmull_u8(vget_low_u8(abs_diff), vget_low_u8(abs_diff));
        let p1 = vmull_high_u8(abs_diff, abs_diff);
        let sum = vpadalq_u16(vpaddlq_u16(p0), p1);
        vaddvq_u32(sum) as c_int
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(crate) unsafe fn disto_load_w_pub_neon(w: *const u16) -> int16x4x4_t {
    unsafe { disto_load_w_neon(w) }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(crate) unsafe fn wht_score_4x4_regs_neon(px: uint8x16_t, d4_w: int16x4x4_t) -> c_int {
    unsafe {
        let r01 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(px)));
        let r23 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(px)));
        let a01 = vaddq_s16(r01, r23);
        let a32 = vsubq_s16(r01, r23);
        let v0 = vadd_s16(vget_low_s16(a01), vget_high_s16(a01));
        let v1 = vadd_s16(vget_low_s16(a32), vget_high_s16(a32));
        let v2 = vsub_s16(vget_low_s16(a32), vget_high_s16(a32));
        let v3 = vsub_s16(vget_low_s16(a01), vget_high_s16(a01));

        let ab = vtrn_s16(v0, v1);
        let cd = vtrn_s16(v2, v3);
        let t02 = vtrn_s32(vreinterpret_s32_s16(ab.0), vreinterpret_s32_s16(cd.0));
        let t13 = vtrn_s32(vreinterpret_s32_s16(ab.1), vreinterpret_s32_s16(cd.1));
        let c01 = vcombine_s16(vreinterpret_s16_s32(t02.0), vreinterpret_s16_s32(t13.0));
        let c23 = vcombine_s16(vreinterpret_s16_s32(t02.1), vreinterpret_s16_s32(t13.1));

        let b01 = vaddq_s16(c01, c23);
        let b32 = vsubq_s16(c01, c23);
        let h0 = vabs_s16(vadd_s16(vget_low_s16(b01), vget_high_s16(b01)));
        let h1 = vabs_s16(vadd_s16(vget_low_s16(b32), vget_high_s16(b32)));
        let h2 = vabs_s16(vsub_s16(vget_low_s16(b32), vget_high_s16(b32)));
        let h3 = vabs_s16(vsub_s16(vget_low_s16(b01), vget_high_s16(b01)));

        let s0 = vmlal_s16(vmull_s16(d4_w.0, h0), d4_w.1, h1);
        let s1 = vmlal_s16(vmull_s16(d4_w.2, h2), d4_w.3, h3);
        vaddvq_s32(vaddq_s32(s0, s1))
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(crate) unsafe fn ftransform_wht_dense_regs_neon(dc_in: *const i16) -> (int16x8_t, int16x8_t) {
    unsafe {
        let in_ = vld4_s16(dc_in);
        let a0 = vaddl_s16(in_.0, in_.2);
        let a1 = vaddl_s16(in_.1, in_.3);
        let a2 = vsubl_s16(in_.1, in_.3);
        let a3 = vsubl_s16(in_.0, in_.2);
        let tmp0 = int32x4x4_t(
            vaddq_s32(a0, a1),
            vaddq_s32(a3, a2),
            vsubq_s32(a3, a2),
            vsubq_s32(a0, a1),
        );
        let tmp1 = transpose_4x4_neon(tmp0);
        let b_a0 = vaddq_s32(tmp1.0, tmp1.2);
        let b_a1 = vaddq_s32(tmp1.1, tmp1.3);
        let b_a2 = vsubq_s32(tmp1.1, tmp1.3);
        let b_a3 = vsubq_s32(tmp1.0, tmp1.2);
        let out0 = vmovn_s32(vhaddq_s32(b_a0, b_a1));
        let out1 = vmovn_s32(vhaddq_s32(b_a3, b_a2));
        let out2 = vmovn_s32(vhsubq_s32(b_a3, b_a2));
        let out3 = vmovn_s32(vhsubq_s32(b_a0, b_a1));
        (vcombine_s16(out0, out1), vcombine_s16(out2, out3))
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(crate) unsafe fn transform_wht_dense_regs_neon(d0: int16x8_t, d1: int16x8_t) -> [i16; 16] {
    unsafe {
        let r0 = vmovl_s16(vget_low_s16(d0));
        let r1 = vmovl_s16(vget_high_s16(d0));
        let r2 = vmovl_s16(vget_low_s16(d1));
        let r3 = vmovl_s16(vget_high_s16(d1));

        let a0 = vaddq_s32(r0, r3);
        let a1 = vaddq_s32(r1, r2);
        let a2 = vsubq_s32(r1, r2);
        let a3 = vsubq_s32(r0, r3);
        let c = transpose_4x4_neon(int32x4x4_t(
            vaddq_s32(a0, a1),
            vaddq_s32(a3, a2),
            vsubq_s32(a0, a1),
            vsubq_s32(a3, a2),
        ));

        let dc = vaddq_s32(c.0, vdupq_n_s32(3));
        let b0 = vaddq_s32(dc, c.3);
        let b1 = vaddq_s32(c.1, c.2);
        let b2 = vsubq_s32(c.1, c.2);
        let b3 = vsubq_s32(dc, c.3);
        let o0 = vshrq_n_s32::<3>(vaddq_s32(b0, b1));
        let o1 = vshrq_n_s32::<3>(vaddq_s32(b3, b2));
        let o2 = vshrq_n_s32::<3>(vsubq_s32(b0, b1));
        let o3 = vshrq_n_s32::<3>(vsubq_s32(b3, b2));

        let rows = transpose_4x4_neon(int32x4x4_t(o0, o1, o2, o3));
        let mut out = [0i16; 16];
        vst1q_s16(out.as_mut_ptr(), vcombine_s16(vmovn_s32(rows.0), vmovn_s32(rows.1)));
        vst1q_s16(out.as_mut_ptr().add(8), vcombine_s16(vmovn_s32(rows.2), vmovn_s32(rows.3)));
        out
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
unsafe fn load_8x4_split_neon(ptr: *const u8) -> (uint8x16_t, uint8x16_t) {
    unsafe {
        let r0 = vreinterpret_u32_u8(vld1_u8(ptr.add(0 * BPS as usize)));
        let r1 = vreinterpret_u32_u8(vld1_u8(ptr.add(1 * BPS as usize)));
        let r2 = vreinterpret_u32_u8(vld1_u8(ptr.add(2 * BPS as usize)));
        let r3 = vreinterpret_u32_u8(vld1_u8(ptr.add(3 * BPS as usize)));
        let p01 = vtrn_u32(r0, r1);
        let p23 = vtrn_u32(r2, r3);
        let left = vcombine_u8(vreinterpret_u8_u32(p01.0), vreinterpret_u8_u32(p23.0));
        let right = vcombine_u8(vreinterpret_u8_u32(p01.1), vreinterpret_u8_u32(p23.1));
        (left, right)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(crate) unsafe fn itransform_two_and_sse_neon(
    src: *const u8,
    ref_: *const u8,
    mut d0_0: int16x8_t,
    d0_1: int16x8_t,
    mut d1_0: int16x8_t,
    d1_1: int16x8_t,
    override_dc: bool,
    dc0_val: i16,
    dc1_val: i16,
    ac0_zero: bool,
    ac1_zero: bool,
    dst: *mut u8,
) -> c_int {
    unsafe {
        if override_dc {
            d0_0 = vsetq_lane_s16::<0>(dc0_val, d0_0);
            d1_0 = vsetq_lane_s16::<0>(dc1_val, d1_0);
        }
        let (ref0, ref1) = load_8x4_split_neon(ref_);
        let recon0 = itransform_one_regs_known_neon(ref0, d0_0, d0_1, ac0_zero);
        let recon1 = itransform_one_regs_known_neon(ref1, d1_0, d1_1, ac1_zero);

        let r01 = vtrn_u32(
            vreinterpret_u32_u8(vget_low_u8(recon0)),
            vreinterpret_u32_u8(vget_low_u8(recon1)),
        );
        let r23 = vtrn_u32(
            vreinterpret_u32_u8(vget_high_u8(recon0)),
            vreinterpret_u32_u8(vget_high_u8(recon1)),
        );
        vst1_u8(dst.add(0 * BPS as usize), vreinterpret_u8_u32(r01.0));
        vst1_u8(dst.add(1 * BPS as usize), vreinterpret_u8_u32(r01.1));
        vst1_u8(dst.add(2 * BPS as usize), vreinterpret_u8_u32(r23.0));
        vst1_u8(dst.add(3 * BPS as usize), vreinterpret_u8_u32(r23.1));

        let (src0, src1) = load_8x4_split_neon(src);
        let diff0 = vabdq_u8(src0, recon0);
        let diff1 = vabdq_u8(src1, recon1);
        let mut sum = vpaddlq_u16(vmull_u8(vget_low_u8(diff0), vget_low_u8(diff0)));
        sum = vpadalq_u16(sum, vmull_high_u8(diff0, diff0));
        sum = vpadalq_u16(sum, vmull_u8(vget_low_u8(diff1), vget_low_u8(diff1)));
        sum = vpadalq_u16(sum, vmull_high_u8(diff1, diff1));
        vaddvq_u32(sum) as c_int
    }
}

#[cfg(target_feature = "neon")]
unsafe fn quantize_2blocks_neon(
    in_: *mut i16,
    out: *mut i16,
    mtx: *const VP8Matrix, // WEBP_RESTRICT
) -> c_int {
    unsafe {
        let mut nz = quantize_block_neon(in_.add(0 * 16), out.add(0 * 16), mtx) << 0;
        nz |= quantize_block_neon(in_.add(1 * 16), out.add(1 * 16), mtx) << 1;
        nz
    }
}

#[inline(always)]
#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
unsafe fn dc4_ve4_he4_tm4_neon<const LANE: c_int>(
    dst: *mut u8,
    tbl: uint8x16_t,
    res: uint8x8_t,
    qcombined: uint8x16x2_t,
) {
    unsafe {
        let r = vqtbl2q_u8(qcombined, tbl);
        let r = vreinterpretq_u8_u32(vsetq_lane_u32(
            vget_lane_u32(vreinterpret_u32_u8(res), LANE),
            vreinterpretq_u32_u8(r),
            1,
        ));
        vst1q_u8(dst, r);
    }
}

#[inline(always)]
#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
unsafe fn rd4_vr4_ld4_vl4_neon(dst: *mut u8, tbl: uint8x16_t, qcombined: uint8x16x2_t) {
    unsafe {
        let r = vqtbl2q_u8(qcombined, tbl);
        vst1q_u8(dst, r);
    }
}

#[inline(always)]
#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
unsafe fn vld1_u8x2(ptr: *const u8) -> uint8x8x2_t {
    unsafe {
        // TODO: b/425837989 - Consider removing the code below, since Rust supports both versions.
        // #if LOCAL_CLANG_PREREQ(3, 4) || LOCAL_GCC_PREREQ(8, 5) || defined(_MSC_VER)
        vld1_u8_x2(ptr)
        // #else
        //   let mut res;
        //   init_vector2!(res, vld1_u8(ptr.add(0 * 8)), vld1_u8(ptr.add(1 * 8)));
        //   res
        // #endif
    }
}

#[inline(always)]
#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
unsafe fn vld1q_u8x4(ptr: *const u8) -> uint8x16x4_t {
    unsafe {
        // TODO: b/425837989 - Consider removing the code below, since Rust supports both versions.
        // #if LOCAL_CLANG_PREREQ(3, 4) || LOCAL_GCC_PREREQ(9, 4) || defined(_MSC_VER)
        vld1q_u8_x4(ptr)
        // #else
        // let mut res;
        // init_vector4!(
        //     res,
        //     vld1q_u8(ptr.add(0 * 16)),
        //     vld1q_u8(ptr.add(1 * 16)),
        //     vld1q_u8(ptr.add(2 * 16)),
        //     vld1q_u8(ptr.add(3 * 16))
        // );
        // res
        // #endif
    }
}

#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
unsafe fn intra_4preds_neon(
    dst: *mut u8,   // WEBP_RESTRICT
    top: *const u8, // WEBP_RESTRICT
) {
    unsafe {
        // 0   1   2   3   4   5   6   7   8   9  10  11  12  13
        //     L   K   J   I   X   A   B   C   D   E   F   G   H
        //    -5  -4  -3  -2  -1   0   1   2   3   4   5   6   7
        #[rustfmt::skip]
        let lookup_tbl1: [u8; 64] = [
            0,  0,  1,  2, 3,  4,  5,  6, 7,  8, 9, 10, 11, 12, 12, 12,
            3,  3,  3,  3, 2,  2,  2,  2, 1,  1, 1,  1,  0,  0,  0,  0,
            4, 20, 21, 22, 3, 18,  2, 17, 3, 19, 4, 20,  2, 17,  1, 16,
            2, 18,  3, 19, 1, 16, 31, 31, 1, 17, 2, 18, 31, 31, 31, 31,
        ];
        #[rustfmt::skip]
        let lookup_tbl2: [u8; 64] = [
            20, 21, 22, 23,  5,  6,  7,  8, 22, 23, 24, 25,  6,  7,  8,  9,
            19, 20, 21, 22, 20, 21, 22, 23, 23, 24, 25, 26, 22, 23, 24, 25,
            18, 19, 20, 21, 19,  5,  6,  7, 24, 25, 26, 27,  7,  8,  9, 26,
            17, 18, 19, 20, 18, 20, 21, 22, 25, 26, 27, 28, 23, 24, 25, 27,
        ];
        #[rustfmt::skip]
        let lookup_tbl3: [u8; 64] = [
            30, 30, 30, 30, 0, 0, 0, 0, 21, 22, 23, 24, 19, 19, 19, 19,
            30, 30, 30, 30, 0, 0, 0, 0, 21, 22, 23, 24, 18, 18, 18, 18,
            30, 30, 30, 30, 0, 0, 0, 0, 21, 22, 23, 24, 17, 17, 17, 17,
            30, 30, 30, 30, 0, 0, 0, 0, 21, 22, 23, 24, 16, 16, 16, 16,
        ];

        let lookup_avgs1 = vld1q_u8x4(lookup_tbl1.as_ptr());
        let lookup_avgs2 = vld1q_u8x4(lookup_tbl2.as_ptr());
        let lookup_avgs3 = vld1q_u8x4(lookup_tbl3.as_ptr());

        let preload = vld1q_u8(top.offset(-5));

        let a = vqtbl1q_u8(preload, lookup_avgs1.0);
        let b = preload;
        let c = vextq_u8(a, a, 2);

        let mut avg3_all = vrhaddq_u8(vhaddq_u8(a, c), b);
        let avg2_all = vrhaddq_u8(a, b);

        let mut preload_x8 = vget_low_u8(c);
        preload_x8 = vset_lane_u8::<3>(vgetq_lane_u8::<0>(preload), preload_x8);

        let result_u8 = ((vaddlv_u8(preload_x8) + 4) >> 3) as u8;

        avg3_all = vsetq_lane_u8::<15>(vgetq_lane_u8::<0>(preload), avg3_all);
        avg3_all = vsetq_lane_u8::<14>(result_u8, avg3_all);

        let qcombined = uint8x16x2_t(avg2_all, avg3_all);

        let sub_a = vdup_laneq_u8::<4>(preload);

        // preload = {a,b,c,d,...} => full_b = {d,d,d,d,c,c,c,c,b,b,b,b,a,a,a,a}
        let full_b = vqtbl1q_u8(preload, lookup_avgs1.1);
        // preload = {a,b,c,d,...} => sub_c = {a,b,c,d,a,b,c,d,a,b,c,d,a,b,c,d}
        let sub_c = vreinterpret_u8_u32(vdup_n_u32(vgetq_lane_u32::<0>(vreinterpretq_u32_u8(
            vextq_u8::<5>(preload, preload),
        ))));

        let sub = vsubl_u8(sub_c, sub_a);
        let sum_lo = vaddw_u8(sub, vget_low_u8(full_b));
        let res_lo = vqmovun_s16(vreinterpretq_s16_u16(sum_lo));

        let sum_hi = vaddw_u8(sub, vget_high_u8(full_b));
        let res_hi = vqmovun_s16(vreinterpretq_s16_u16(sum_hi));

        // DC4, VE4, HE4, TM4
        dc4_ve4_he4_tm4_neon::<0>(
            dst.add(I4DC4 + BPS as usize * 0),
            lookup_avgs3.0,
            res_lo,
            qcombined,
        );
        dc4_ve4_he4_tm4_neon::<1>(
            dst.add(I4DC4 + BPS as usize * 1),
            lookup_avgs3.1,
            res_lo,
            qcombined,
        );
        dc4_ve4_he4_tm4_neon::<0>(
            dst.add(I4DC4 + BPS as usize * 2),
            lookup_avgs3.2,
            res_hi,
            qcombined,
        );
        dc4_ve4_he4_tm4_neon::<1>(
            dst.add(I4DC4 + BPS as usize * 3),
            lookup_avgs3.3,
            res_hi,
            qcombined,
        );

        // RD4, VR4, LD4, VL4
        rd4_vr4_ld4_vl4_neon(dst.add(I4RD4 + BPS as usize * 0), lookup_avgs2.0, qcombined);
        rd4_vr4_ld4_vl4_neon(dst.add(I4RD4 + BPS as usize * 1), lookup_avgs2.1, qcombined);
        rd4_vr4_ld4_vl4_neon(dst.add(I4RD4 + BPS as usize * 2), lookup_avgs2.2, qcombined);
        rd4_vr4_ld4_vl4_neon(dst.add(I4RD4 + BPS as usize * 3), lookup_avgs2.3, qcombined);

        // HD4, HU4
        let result0 = vqtbl2q_u8(qcombined, lookup_avgs1.2);
        let result1 = vqtbl2q_u8(qcombined, lookup_avgs1.3);

        vst1_u8(dst.add(I4HD4 + BPS as usize * 0), vget_low_u8(result0));
        vst1_u8(dst.add(I4HD4 + BPS as usize * 1), vget_high_u8(result0));
        vst1_u8(dst.add(I4HD4 + BPS as usize * 2), vget_low_u8(result1));
        vst1_u8(dst.add(I4HD4 + BPS as usize * 3), vget_high_u8(result1));
    }
}

#[inline(always)]
#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
unsafe fn fill_neon(dst: *mut u8, value: u8) {
    unsafe {
        let a = vdupq_n_u8(value);
        for i in 0..16 {
            vst1q_u8(dst.add(BPS as usize * i), a);
        }
    }
}

#[inline(always)]
#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
unsafe fn fill16_neon(dst: *mut u8, src: *const u8) {
    unsafe {
        let a = vld1q_u8(src);
        for i in 0..16 {
            vst1q_u8(dst.add(BPS as usize * i), a);
        }
    }
}

#[inline(always)]
#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
unsafe fn horizontal_pred16_neon(dst: *mut u8, left: *const u8) {
    unsafe {
        if left.is_null() {
            fill_neon(dst, 129);
            return;
        }
        let a = vld1q_u8(left);
        vst1q_u8(dst.add(BPS as usize * 0), vdupq_laneq_u8::<0>(a));
        vst1q_u8(dst.add(BPS as usize * 1), vdupq_laneq_u8::<1>(a));
        vst1q_u8(dst.add(BPS as usize * 2), vdupq_laneq_u8::<2>(a));
        vst1q_u8(dst.add(BPS as usize * 3), vdupq_laneq_u8::<3>(a));
        vst1q_u8(dst.add(BPS as usize * 4), vdupq_laneq_u8::<4>(a));
        vst1q_u8(dst.add(BPS as usize * 5), vdupq_laneq_u8::<5>(a));
        vst1q_u8(dst.add(BPS as usize * 6), vdupq_laneq_u8::<6>(a));
        vst1q_u8(dst.add(BPS as usize * 7), vdupq_laneq_u8::<7>(a));
        vst1q_u8(dst.add(BPS as usize * 8), vdupq_laneq_u8::<8>(a));
        vst1q_u8(dst.add(BPS as usize * 9), vdupq_laneq_u8::<9>(a));
        vst1q_u8(dst.add(BPS as usize * 10), vdupq_laneq_u8::<10>(a));
        vst1q_u8(dst.add(BPS as usize * 11), vdupq_laneq_u8::<11>(a));
        vst1q_u8(dst.add(BPS as usize * 12), vdupq_laneq_u8::<12>(a));
        vst1q_u8(dst.add(BPS as usize * 13), vdupq_laneq_u8::<13>(a));
        vst1q_u8(dst.add(BPS as usize * 14), vdupq_laneq_u8::<14>(a));
        vst1q_u8(dst.add(BPS as usize * 15), vdupq_laneq_u8::<15>(a));
    }
}

#[inline(always)]
#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
unsafe fn vertical_pred16_neon(dst: *mut u8, top: *const u8) {
    unsafe {
        if !top.is_null() {
            fill16_neon(dst, top);
        } else {
            fill_neon(dst, 127);
        }
    }
}

#[inline(always)]
#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
unsafe fn dc_mode_neon(dst: *mut u8, left: *const u8, top: *const u8) {
    unsafe {
        let s: u8 = if !top.is_null() {
            let mut dc = vaddlvq_u8(vld1q_u8(top));
            if !left.is_null() {
                // top and left present.
                dc += vaddlvq_u8(vld1q_u8(left));
                vqrshrnh_n_u16(dc, 5)
            } else {
                // top but no left.
                vqrshrnh_n_u16(dc, 4)
            }
        } else if !left.is_null() {
            // left but no top.
            let dc = vaddlvq_u8(vld1q_u8(left));
            vqrshrnh_n_u16(dc, 4)
        } else {
            // No top, no left, nothing.
            0x80
        };
        fill_neon(dst, s);
    }
}

#[inline(always)]
#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
unsafe fn true_motion_helper_neon(
    dst: *mut u8,
    outer: uint8x8_t,
    inner: uint8x8x2_t,
    a: uint16x8_t,
    i: usize,
    n: usize,
) {
    unsafe {
        let r1 = vaddl_u8(outer, inner.0);
        let r1_sub = vqsubq_u16(r1, a);
        let d1 = vqmovun_s16(vreinterpretq_s16_u16(r1_sub));

        let r2 = vaddl_u8(outer, inner.1);
        let r2_sub = vqsubq_u16(r2, a);
        let d2 = vqmovun_s16(vreinterpretq_s16_u16(r2_sub));

        vst1_u8(dst.add(BPS as usize * (i * 4 + n)), d1);
        vst1_u8(dst.add(BPS as usize * (i * 4 + n) + 8), d2);
    }
}

#[inline(always)]
#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
unsafe fn true_motion_neon(dst: *mut u8, left: *const u8, top: *const u8) {
    unsafe {
        if left.is_null() {
            // True motion without left samples (hence: with default 129 value) is
            // equivalent to VE prediction where you just copy the top samples.
            // Note that if top samples are not available, the default value is then
            // 129, and not 127 as in the VerticalPred case.
            if !top.is_null() {
                vertical_pred16_neon(dst, top);
            } else {
                fill_neon(dst, 129);
            }
            return;
        }

        // left is not NULL.
        if top.is_null() {
            horizontal_pred16_neon(dst, left);
            return;
        }

        // Neither left nor top are NULL.
        let a = vdupq_n_u16(*left.offset(-1) as u16);
        let inner = vld1_u8x2(top);

        for i in 0..4 {
            let outer = vld4_dup_u8(left.add(i * 4));

            true_motion_helper_neon(dst, outer.0, inner, a, i, 0);
            true_motion_helper_neon(dst, outer.1, inner, a, i, 1);
            true_motion_helper_neon(dst, outer.2, inner, a, i, 2);
            true_motion_helper_neon(dst, outer.3, inner, a, i, 3);
        }
    }
}

#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
unsafe fn intra_16preds_neon(dst: *mut u8, left: *const u8, top: *const u8) {
    unsafe {
        dc_mode_neon(dst.add(I16DC16), left, top);
        vertical_pred16_neon(dst.add(I16VE16), top);
        horizontal_pred16_neon(dst.add(I16HE16), left);
        true_motion_neon(dst.add(I16TM16), left, top);
    }
}

#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn fill8_neon(dst: *mut u8, value: u8) {
    unsafe {
        let a = vdup_n_u8(value);
        for i in 0..8 {
            vst1_u8(dst.add(BPS as usize * i), a);
        }
    }
}

#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn vertical_pred8_neon(dst: *mut u8, top: *const u8) {
    unsafe {
        if !top.is_null() {
            let a = vld1_u8(top);
            for i in 0..8 {
                vst1_u8(dst.add(BPS as usize * i), a);
            }
        } else {
            fill8_neon(dst, 127);
        }
    }
}

#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn horizontal_pred8_neon(dst: *mut u8, left: *const u8) {
    unsafe {
        if left.is_null() {
            fill8_neon(dst, 129);
            return;
        }
        let a = vld1_u8(left);
        vst1_u8(dst.add(BPS as usize * 0), vdup_lane_u8::<0>(a));
        vst1_u8(dst.add(BPS as usize * 1), vdup_lane_u8::<1>(a));
        vst1_u8(dst.add(BPS as usize * 2), vdup_lane_u8::<2>(a));
        vst1_u8(dst.add(BPS as usize * 3), vdup_lane_u8::<3>(a));
        vst1_u8(dst.add(BPS as usize * 4), vdup_lane_u8::<4>(a));
        vst1_u8(dst.add(BPS as usize * 5), vdup_lane_u8::<5>(a));
        vst1_u8(dst.add(BPS as usize * 6), vdup_lane_u8::<6>(a));
        vst1_u8(dst.add(BPS as usize * 7), vdup_lane_u8::<7>(a));
    }
}

#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn dc_mode8_neon(dst: *mut u8, left: *const u8, top: *const u8) {
    unsafe {
        let s: u8 = if !top.is_null() {
            let dc = vaddlv_u8(vld1_u8(top));
            if !left.is_null() {
                vqrshrnh_n_u16::<4>(dc + vaddlv_u8(vld1_u8(left)))
            } else {
                vqrshrnh_n_u16::<3>(dc)
            }
        } else if !left.is_null() {
            vqrshrnh_n_u16::<3>(vaddlv_u8(vld1_u8(left)))
        } else {
            0x80
        };
        fill8_neon(dst, s);
    }
}

#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn true_motion8_neon(dst: *mut u8, left: *const u8, top: *const u8) {
    unsafe {
        if left.is_null() {
            if !top.is_null() {
                vertical_pred8_neon(dst, top);
            } else {
                fill8_neon(dst, 129);
            }
            return;
        }
        if top.is_null() {
            horizontal_pred8_neon(dst, left);
            return;
        }
        let a = vdupq_n_u16(*left.offset(-1) as u16);
        let top_v = vld1_u8(top);
        let l = vld1_u8(left);
        macro_rules! tm_row {
            ($r:literal) => {
                let s = vqsubq_u16(vaddl_u8(vdup_lane_u8::<$r>(l), top_v), a);
                vst1_u8(dst.add(BPS as usize * $r), vqmovun_s16(vreinterpretq_s16_u16(s)));
            };
        }
        tm_row!(0);
        tm_row!(1);
        tm_row!(2);
        tm_row!(3);
        tm_row!(4);
        tm_row!(5);
        tm_row!(6);
        tm_row!(7);
    }
}

#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
unsafe fn intra_chroma_preds_neon(mut dst: *mut u8, mut left: *const u8, mut top: *const u8) {
    unsafe {
        dc_mode8_neon(dst.add(C8DC8), left, top);
        vertical_pred8_neon(dst.add(C8VE8), top);
        horizontal_pred8_neon(dst.add(C8HE8), left);
        true_motion8_neon(dst.add(C8TM8), left, top);
        dst = dst.add(8);
        if !top.is_null() {
            top = top.add(8);
        }
        if !left.is_null() {
            left = left.add(16);
        }
        dc_mode8_neon(dst.add(C8DC8), left, top);
        vertical_pred8_neon(dst.add(C8VE8), top);
        horizontal_pred8_neon(dst.add(C8HE8), left);
        true_motion8_neon(dst.add(C8TM8), left, top);
    }
}

#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
unsafe fn copy4x4_neon(src: *const u8, dst: *mut u8) {
    unsafe {
        let r0 = (src.add(0 * BPS as usize) as *const u32).read_unaligned();
        let r1 = (src.add(1 * BPS as usize) as *const u32).read_unaligned();
        let r2 = (src.add(2 * BPS as usize) as *const u32).read_unaligned();
        let r3 = (src.add(3 * BPS as usize) as *const u32).read_unaligned();
        (dst.add(0 * BPS as usize) as *mut u32).write_unaligned(r0);
        (dst.add(1 * BPS as usize) as *mut u32).write_unaligned(r1);
        (dst.add(2 * BPS as usize) as *mut u32).write_unaligned(r2);
        (dst.add(3 * BPS as usize) as *mut u32).write_unaligned(r3);
    }
}

#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
unsafe fn copy16x8_neon(src: *const u8, dst: *mut u8) {
    unsafe {
        for y in 0..8 {
            let v = vld1q_u8(src.add(y * BPS as usize));
            vst1q_u8(dst.add(y * BPS as usize), v);
        }
    }
}

#[cfg(all(target_feature = "neon", target_arch = "aarch64"))]
unsafe fn mean16x4_neon(ref_: *const u8, dc: *mut u32) {
    unsafe {
        let r0 = vpaddlq_u8(vld1q_u8(ref_.add(0 * BPS as usize)));
        let r1 = vpaddlq_u8(vld1q_u8(ref_.add(1 * BPS as usize)));
        let r2 = vpaddlq_u8(vld1q_u8(ref_.add(2 * BPS as usize)));
        let r3 = vpaddlq_u8(vld1q_u8(ref_.add(3 * BPS as usize)));
        let s16 = vaddq_u16(vaddq_u16(r0, r1), vaddq_u16(r2, r3));
        let s32 = vpaddlq_u16(s16);
        vst1q_u32(dc, s32);
    }
}

//------------------------------------------------------------------------------
// Entry point

#[cfg(target_feature = "neon")]
pub unsafe fn VP8EncDspInitNEON() {
    unsafe {
        VP8ITransform = Some(i_transform_neon);
        VP8FTransform = Some(f_transform_neon);
        VP8FTransformWHT = Some(f_transform_wht_neon);
        VP8TDisto4x4 = Some(disto_4x4_neon);
        VP8TDisto16x16 = Some(disto_16x16_neon);
        VP8CollectHistogram = Some(collect_histogram_neon);
        VP8SSE16x16 = Some(sse_16x16_neon);
        VP8SSE16x8 = Some(sse_16x8_neon);
        VP8SSE8x8 = Some(sse_8x8_neon);
        VP8SSE4x4 = Some(sse_4x4_neon);

        #[cfg(target_arch = "aarch64")]
        {
            if BPS == 32 {
                VP8EncPredLuma4 = Some(intra_4preds_neon);
            }
            VP8EncPredLuma16 = Some(intra_16preds_neon);
            VP8EncPredChroma8 = Some(intra_chroma_preds_neon);
            VP8Copy4x4 = Some(copy4x4_neon);
            VP8Copy16x8 = Some(copy16x8_neon);
            VP8Mean16x4 = Some(mean16x4_neon);
        }

        VP8EncQuantizeBlock = Some(quantize_block_neon);
        VP8EncQuantize2Blocks = Some(quantize_2blocks_neon);
        VP8EncQuantizeBlockWHT = Some(quantize_block_neon);
    }
}

#[cfg(not(target_feature = "neon"))]
pub unsafe fn VP8EncDspInitNEON() {}
