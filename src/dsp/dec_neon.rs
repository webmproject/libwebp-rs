// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! ARM NEON version of dsp functions and loop filtering.

#[cfg(target_feature = "neon")]
use crate::dec::{
    VP8FInfo, B_DC_PRED, B_HD_PRED, B_HE_PRED, B_HU_PRED, B_LD_PRED, B_RD_PRED, B_TM_PRED,
    B_VE_PRED, B_VL_PRED, B_VR_PRED, DC_PRED, H_PRED, NUM_BMODES, NUM_B_DC_MODES, TM_PRED, V_PRED,
};
#[cfg(target_feature = "neon")]
use crate::dsp::{
    webp_transform_ac3_mul1, webp_transform_ac3_mul2, VP8HFilter16, VP8HFilter16i, VP8HFilter8,
    VP8HFilter8i, VP8PredChroma8, VP8PredLuma16, VP8PredLuma4, VP8SimpleHFilter16,
    VP8SimpleHFilter16i, VP8SimpleVFilter16, VP8SimpleVFilter16i, VP8Transform, VP8TransformAC3,
    VP8TransformDC, VP8TransformWHT, VP8VFilter16, VP8VFilter16i, VP8VFilter8, VP8VFilter8i, BPS,
    WEBP_AARCH64, WEBP_TRANSFORM_AC3_C1, WEBP_TRANSFORM_AC3_C2,
};
#[cfg(target_feature = "neon")]
use crate::{init_vector2, init_vector3, init_vector4};
#[cfg(target_feature = "neon")]
use libc::c_int;
#[cfg(target_feature = "neon")]
use std::arch::aarch64::*;
#[cfg(target_feature = "neon")]
use std::mem;

//------------------------------------------------------------------------------
// NxM Loading functions

/// This intrinsics version makes gcc-4.6.3 crash during Load4x??() compilation
/// (register alloc, probably). The variants somewhat mitigate the problem, but
/// not quite. HFilter16i() remains problematic.
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn load4x8_neon(src: *const u8, stride: c_int) -> uint8x8x4_t {
    unsafe {
        let zero = vdup_n_u8(0);
        let mut out: uint8x8x4_t = std::mem::zeroed();
        init_vector4!(out, zero, zero, zero, zero);
        out = vld4_lane_u8(src.offset(0 * stride as isize), out, 0);
        out = vld4_lane_u8(src.offset(1 * stride as isize), out, 1);
        out = vld4_lane_u8(src.offset(2 * stride as isize), out, 2);
        out = vld4_lane_u8(src.offset(3 * stride as isize), out, 3);
        out = vld4_lane_u8(src.offset(4 * stride as isize), out, 4);
        out = vld4_lane_u8(src.offset(5 * stride as isize), out, 5);
        out = vld4_lane_u8(src.offset(6 * stride as isize), out, 6);
        out = vld4_lane_u8(src.offset(7 * stride as isize), out, 7);
        out
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn load4x16_neon(
    src: *const u8,
    stride: c_int,
    p1: &mut uint8x16_t,
    p0: &mut uint8x16_t,
    q0: &mut uint8x16_t,
    q1: &mut uint8x16_t,
) {
    unsafe {
        // row0 = p1[0..7]|p0[0..7]|q0[0..7]|q1[0..7]
        // row8 = p1[8..15]|p0[8..15]|q0[8..15]|q1[8..15]
        let row0 = load4x8_neon(src.offset(-2 + 0 * stride as isize), stride);
        let row8 = load4x8_neon(src.offset(-2 + 8 * stride as isize), stride);
        *p1 = vcombine_u8(row0.0, row8.0);
        *p0 = vcombine_u8(row0.1, row8.1);
        *q0 = vcombine_u8(row0.2, row8.2);
        *q1 = vcombine_u8(row0.3, row8.3);
    }
}

// TODO: b/425837989 - Consider removing the WORK_AROUND_GCC version.
// #else  // WORK_AROUND_GCC

// #define LOADQ_LANE_32b(VALUE, LANE) do {                             \
//   (VALUE) = vld1q_lane_u32((const uint32_t*)src, (VALUE), (LANE));   \
//   src += stride;                                                     \
// } while (0)

// static WEBP_INLINE void Load4x16_NEON(const uint8_t* src, int stride,
//                                       uint8x16_t* const p1,
//                                       uint8x16_t* const p0,
//                                       uint8x16_t* const q0,
//                                       uint8x16_t* const q1) {
//   const uint32x4_t zero = vdupq_n_u32(0);
//   uint32x4x4_t in;
//   INIT_VECTOR4(in, zero, zero, zero, zero);
//   src -= 2;
//   LOADQ_LANE_32b(in.val[0], 0);
//   LOADQ_LANE_32b(in.val[1], 0);
//   LOADQ_LANE_32b(in.val[2], 0);
//   LOADQ_LANE_32b(in.val[3], 0);
//   LOADQ_LANE_32b(in.val[0], 1);
//   LOADQ_LANE_32b(in.val[1], 1);
//   LOADQ_LANE_32b(in.val[2], 1);
//   LOADQ_LANE_32b(in.val[3], 1);
//   LOADQ_LANE_32b(in.val[0], 2);
//   LOADQ_LANE_32b(in.val[1], 2);
//   LOADQ_LANE_32b(in.val[2], 2);
//   LOADQ_LANE_32b(in.val[3], 2);
//   LOADQ_LANE_32b(in.val[0], 3);
//   LOADQ_LANE_32b(in.val[1], 3);
//   LOADQ_LANE_32b(in.val[2], 3);
//   LOADQ_LANE_32b(in.val[3], 3);
//   // Transpose four 4x4 parts:
//   {
//     const uint8x16x2_t row01 = vtrnq_u8(vreinterpretq_u8_u32(in.val[0]),
//                                         vreinterpretq_u8_u32(in.val[1]));
//     const uint8x16x2_t row23 = vtrnq_u8(vreinterpretq_u8_u32(in.val[2]),
//                                         vreinterpretq_u8_u32(in.val[3]));
//     const uint16x8x2_t row02 = vtrnq_u16(vreinterpretq_u16_u8(row01.val[0]),
//                                          vreinterpretq_u16_u8(row23.val[0]));
//     const uint16x8x2_t row13 = vtrnq_u16(vreinterpretq_u16_u8(row01.val[1]),
//                                          vreinterpretq_u16_u8(row23.val[1]));
//     *p1 = vreinterpretq_u8_u16(row02.val[0]);
//     *p0 = vreinterpretq_u8_u16(row13.val[0]);
//     *q0 = vreinterpretq_u8_u16(row02.val[1]);
//     *q1 = vreinterpretq_u8_u16(row13.val[1]);
//   }
// }
// #undef LOADQ_LANE_32b

// #endif  // !WORK_AROUND_GCC

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn load8x16_neon(
    src: *const u8,
    stride: c_int,
    p3: &mut uint8x16_t,
    p2: &mut uint8x16_t,
    p1: &mut uint8x16_t,
    p0: &mut uint8x16_t,
    q0: &mut uint8x16_t,
    q1: &mut uint8x16_t,
    q2: &mut uint8x16_t,
    q3: &mut uint8x16_t,
) {
    unsafe {
        load4x16_neon(src.offset(-2), stride, p3, p2, p1, p0);
        load4x16_neon(src.offset(2), stride, q0, q1, q2, q3);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn load16x4_neon(
    src: *const u8,
    stride: c_int,
    p1: &mut uint8x16_t,
    p0: &mut uint8x16_t,
    q0: &mut uint8x16_t,
    q1: &mut uint8x16_t,
) {
    unsafe {
        *p1 = vld1q_u8(src.offset(-2 * stride as isize));
        *p0 = vld1q_u8(src.offset(-1 * stride as isize));
        *q0 = vld1q_u8(src.offset(0 * stride as isize));
        *q1 = vld1q_u8(src.offset(1 * stride as isize));
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn load16x8_neon(
    src: *const u8,
    stride: c_int,
    p3: &mut uint8x16_t,
    p2: &mut uint8x16_t,
    p1: &mut uint8x16_t,
    p0: &mut uint8x16_t,
    q0: &mut uint8x16_t,
    q1: &mut uint8x16_t,
    q2: &mut uint8x16_t,
    q3: &mut uint8x16_t,
) {
    unsafe {
        load16x4_neon(src.offset(-2 * stride as isize), stride, p3, p2, p1, p0);
        load16x4_neon(src.offset(2 * stride as isize), stride, q0, q1, q2, q3);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn load8x8x2_neon(
    u: *const u8,
    v: *const u8,
    stride: c_int,
    p3: &mut uint8x16_t,
    p2: &mut uint8x16_t,
    p1: &mut uint8x16_t,
    p0: &mut uint8x16_t,
    q0: &mut uint8x16_t,
    q1: &mut uint8x16_t,
    q2: &mut uint8x16_t,
    q3: &mut uint8x16_t,
) {
    unsafe {
        // We pack the 8x8 u-samples in the lower half of the uint8x16_t destination
        // and the v-samples on the higher half.
        *p3 = vcombine_u8(
            vld1_u8(u.offset(-4 * stride as isize)),
            vld1_u8(v.offset(-4 * stride as isize)),
        );
        *p2 = vcombine_u8(
            vld1_u8(u.offset(-3 * stride as isize)),
            vld1_u8(v.offset(-3 * stride as isize)),
        );
        *p1 = vcombine_u8(
            vld1_u8(u.offset(-2 * stride as isize)),
            vld1_u8(v.offset(-2 * stride as isize)),
        );
        *p0 = vcombine_u8(
            vld1_u8(u.offset(-1 * stride as isize)),
            vld1_u8(v.offset(-1 * stride as isize)),
        );
        *q0 = vcombine_u8(
            vld1_u8(u.offset(0 * stride as isize)),
            vld1_u8(v.offset(0 * stride as isize)),
        );
        *q1 = vcombine_u8(
            vld1_u8(u.offset(1 * stride as isize)),
            vld1_u8(v.offset(1 * stride as isize)),
        );
        *q2 = vcombine_u8(
            vld1_u8(u.offset(2 * stride as isize)),
            vld1_u8(v.offset(2 * stride as isize)),
        );
        *q3 = vcombine_u8(
            vld1_u8(u.offset(3 * stride as isize)),
            vld1_u8(v.offset(3 * stride as isize)),
        );
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn load_uv_8(u: *const u8, v: *const u8, stride: c_int, row: c_int) -> uint8x16_t {
    unsafe {
        vcombine_u8(
            vld1_u8(u.offset(-4 + row as isize * stride as isize)),
            vld1_u8(v.offset(-4 + row as isize * stride as isize)),
        )
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn load8x8x2t_neon(
    u: *const u8,
    v: *const u8,
    stride: c_int,
    p3: &mut uint8x16_t,
    p2: &mut uint8x16_t,
    p1: &mut uint8x16_t,
    p0: &mut uint8x16_t,
    q0: &mut uint8x16_t,
    q1: &mut uint8x16_t,
    q2: &mut uint8x16_t,
    q3: &mut uint8x16_t,
) {
    unsafe {
        // We pack the 8x8 u-samples in the lower half of the uint8x16_t destination
        // and the v-samples on the higher half.
        let row0 = load_uv_8(u, v, stride, 0);
        let row1 = load_uv_8(u, v, stride, 1);
        let row2 = load_uv_8(u, v, stride, 2);
        let row3 = load_uv_8(u, v, stride, 3);
        let row4 = load_uv_8(u, v, stride, 4);
        let row5 = load_uv_8(u, v, stride, 5);
        let row6 = load_uv_8(u, v, stride, 6);
        let row7 = load_uv_8(u, v, stride, 7);
        // Perform two side-by-side 8x8 transposes
        // u00 u01 u02 u03 u04 u05 u06 u07 | v00 v01 v02 v03 v04 v05 v06 v07
        // u10 u11 u12 u13 u14 u15 u16 u17 | v10 v11 v12 ...
        // u20 u21 u22 u23 u24 u25 u26 u27 | v20 v21 ...
        // u30 u31 u32 u33 u34 u35 u36 u37 | ...
        // u40 u41 u42 u43 u44 u45 u46 u47 | ...
        // u50 u51 u52 u53 u54 u55 u56 u57 | ...
        // u60 u61 u62 u63 u64 u65 u66 u67 | v60 ...
        // u70 u71 u72 u73 u74 u75 u76 u77 | v70 v71 v72 ...
        let row01 = vtrnq_u8(row0, row1); // u00 u10 u02 u12 ...
                                          // u01 u11 u03 u13 ...
        let row23 = vtrnq_u8(row2, row3); // u20 u30 u22 u32 ...
                                          // u21 u31 u23 u33 ...
        let row45 = vtrnq_u8(row4, row5); // ...
        let row67 = vtrnq_u8(row6, row7); // ...

        let row02 = vtrnq_u16(vreinterpretq_u16_u8(row01.0), vreinterpretq_u16_u8(row23.0));
        let row13 = vtrnq_u16(vreinterpretq_u16_u8(row01.1), vreinterpretq_u16_u8(row23.1));
        let row46 = vtrnq_u16(vreinterpretq_u16_u8(row45.0), vreinterpretq_u16_u8(row67.0));
        let row57 = vtrnq_u16(vreinterpretq_u16_u8(row45.1), vreinterpretq_u16_u8(row67.1));

        let row04 = vtrnq_u32(vreinterpretq_u32_u16(row02.0), vreinterpretq_u32_u16(row46.0));
        let row26 = vtrnq_u32(vreinterpretq_u32_u16(row02.1), vreinterpretq_u32_u16(row46.1));
        let row15 = vtrnq_u32(vreinterpretq_u32_u16(row13.0), vreinterpretq_u32_u16(row57.0));
        let row37 = vtrnq_u32(vreinterpretq_u32_u16(row13.1), vreinterpretq_u32_u16(row57.1));

        *p3 = vreinterpretq_u8_u32(row04.0);
        *p2 = vreinterpretq_u8_u32(row15.0);
        *p1 = vreinterpretq_u8_u32(row26.0);
        *p0 = vreinterpretq_u8_u32(row37.0);
        *q0 = vreinterpretq_u8_u32(row04.1);
        *q1 = vreinterpretq_u8_u32(row15.1);
        *q2 = vreinterpretq_u8_u32(row26.1);
        *q3 = vreinterpretq_u8_u32(row37.1);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store2x8_neon(v: uint8x8x2_t, dst: *mut u8, stride: c_int) {
    unsafe {
        vst2_lane_u8(dst.offset(0 * stride as isize), v, 0);
        vst2_lane_u8(dst.offset(1 * stride as isize), v, 1);
        vst2_lane_u8(dst.offset(2 * stride as isize), v, 2);
        vst2_lane_u8(dst.offset(3 * stride as isize), v, 3);
        vst2_lane_u8(dst.offset(4 * stride as isize), v, 4);
        vst2_lane_u8(dst.offset(5 * stride as isize), v, 5);
        vst2_lane_u8(dst.offset(6 * stride as isize), v, 6);
        vst2_lane_u8(dst.offset(7 * stride as isize), v, 7);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store2x16_neon(p0: uint8x16_t, q0: uint8x16_t, dst: *mut u8, stride: c_int) {
    unsafe {
        let mut lo: uint8x8x2_t = std::mem::zeroed();
        let mut hi: uint8x8x2_t = std::mem::zeroed();
        init_vector2!(lo, vget_low_u8(p0), vget_low_u8(q0));
        init_vector2!(hi, vget_high_u8(p0), vget_high_u8(q0));
        store2x8_neon(lo, dst.offset(-1 + 0 * stride as isize), stride);
        store2x8_neon(hi, dst.offset(-1 + 8 * stride as isize), stride);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store4x8_neon(v: uint8x8x4_t, dst: *mut u8, stride: c_int) {
    unsafe {
        vst4_lane_u8(dst.offset(0 * stride as isize), v, 0);
        vst4_lane_u8(dst.offset(1 * stride as isize), v, 1);
        vst4_lane_u8(dst.offset(2 * stride as isize), v, 2);
        vst4_lane_u8(dst.offset(3 * stride as isize), v, 3);
        vst4_lane_u8(dst.offset(4 * stride as isize), v, 4);
        vst4_lane_u8(dst.offset(5 * stride as isize), v, 5);
        vst4_lane_u8(dst.offset(6 * stride as isize), v, 6);
        vst4_lane_u8(dst.offset(7 * stride as isize), v, 7);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store4x16_neon(
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    dst: *mut u8,
    stride: c_int,
) {
    unsafe {
        let mut lo: uint8x8x4_t = std::mem::zeroed();
        let mut hi: uint8x8x4_t = std::mem::zeroed();
        init_vector4!(lo, vget_low_u8(p1), vget_low_u8(p0), vget_low_u8(q0), vget_low_u8(q1));
        init_vector4!(hi, vget_high_u8(p1), vget_high_u8(p0), vget_high_u8(q0), vget_high_u8(q1));
        store4x8_neon(lo, dst.offset(-2 + 0 * stride as isize), stride);
        store4x8_neon(hi, dst.offset(-2 + 8 * stride as isize), stride);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store16x2_neon(p0: uint8x16_t, q0: uint8x16_t, dst: *mut u8, stride: c_int) {
    unsafe {
        vst1q_u8(dst.offset(-stride as isize), p0);
        vst1q_u8(dst, q0);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store16x4_neon(
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    dst: *mut u8,
    stride: c_int,
) {
    unsafe {
        store16x2_neon(p1, p0, dst.offset(-stride as isize), stride);
        store16x2_neon(q0, q1, dst.offset(stride as isize), stride);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store8x2x2_neon(p0: uint8x16_t, q0: uint8x16_t, u: *mut u8, v: *mut u8, stride: c_int) {
    unsafe {
        // p0 and q0 contain the u+v samples packed in low/high halves.
        vst1_u8(u.offset(-stride as isize), vget_low_u8(p0));
        vst1_u8(u, vget_low_u8(q0));
        vst1_u8(v.offset(-stride as isize), vget_high_u8(p0));
        vst1_u8(v, vget_high_u8(q0));
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store8x4x2_neon(
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    u: *mut u8,
    v: *mut u8,
    stride: c_int,
) {
    unsafe {
        // The p1...q1 registers contain the u+v samples packed in low/high halves.
        store8x2x2_neon(p1, p0, u.offset(-stride as isize), v.offset(-stride as isize), stride);
        store8x2x2_neon(q0, q1, u.offset(stride as isize), v.offset(stride as isize), stride);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store6_lane<const LANE: c_int>(
    dst: &mut *mut u8,
    val0: uint8x8x3_t,
    val1: uint8x8x3_t,
    stride: c_int,
) {
    unsafe {
        vst3_lane_u8((*dst).offset(-3), val0, LANE);
        vst3_lane_u8((*dst).offset(0), val1, LANE);
        *dst = (*dst).offset(stride as isize);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store6x8x2_neon(
    p2: uint8x16_t,
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    q2: uint8x16_t,
    mut u: *mut u8,
    mut v: *mut u8,
    stride: c_int,
) {
    unsafe {
        let mut u0: uint8x8x3_t = std::mem::zeroed();
        let mut u1: uint8x8x3_t = std::mem::zeroed();
        let mut v0: uint8x8x3_t = std::mem::zeroed();
        let mut v1: uint8x8x3_t = std::mem::zeroed();
        init_vector3!(u0, vget_low_u8(p2), vget_low_u8(p1), vget_low_u8(p0));
        init_vector3!(u1, vget_low_u8(q0), vget_low_u8(q1), vget_low_u8(q2));
        init_vector3!(v0, vget_high_u8(p2), vget_high_u8(p1), vget_high_u8(p0));
        init_vector3!(v1, vget_high_u8(q0), vget_high_u8(q1), vget_high_u8(q2));
        store6_lane::<0>(&mut u, u0, u1, stride);
        store6_lane::<1>(&mut u, u0, u1, stride);
        store6_lane::<2>(&mut u, u0, u1, stride);
        store6_lane::<3>(&mut u, u0, u1, stride);
        store6_lane::<4>(&mut u, u0, u1, stride);
        store6_lane::<5>(&mut u, u0, u1, stride);
        store6_lane::<6>(&mut u, u0, u1, stride);
        store6_lane::<7>(&mut u, u0, u1, stride);
        store6_lane::<0>(&mut v, v0, v1, stride);
        store6_lane::<1>(&mut v, v0, v1, stride);
        store6_lane::<2>(&mut v, v0, v1, stride);
        store6_lane::<3>(&mut v, v0, v1, stride);
        store6_lane::<4>(&mut v, v0, v1, stride);
        store6_lane::<5>(&mut v, v0, v1, stride);
        store6_lane::<6>(&mut v, v0, v1, stride);
        store6_lane::<7>(&mut v, v0, v1, stride);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store4x8x2_neon(
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    u: *mut u8,
    v: *mut u8,
    stride: c_int,
) {
    unsafe {
        let mut u0: uint8x8x4_t = std::mem::zeroed();
        let mut v0: uint8x8x4_t = std::mem::zeroed();
        init_vector4!(u0, vget_low_u8(p1), vget_low_u8(p0), vget_low_u8(q0), vget_low_u8(q1));
        init_vector4!(v0, vget_high_u8(p1), vget_high_u8(p0), vget_high_u8(q0), vget_high_u8(q1));
        vst4_lane_u8(u.offset(-2 + 0 * stride as isize), u0, 0);
        vst4_lane_u8(u.offset(-2 + 1 * stride as isize), u0, 1);
        vst4_lane_u8(u.offset(-2 + 2 * stride as isize), u0, 2);
        vst4_lane_u8(u.offset(-2 + 3 * stride as isize), u0, 3);
        vst4_lane_u8(u.offset(-2 + 4 * stride as isize), u0, 4);
        vst4_lane_u8(u.offset(-2 + 5 * stride as isize), u0, 5);
        vst4_lane_u8(u.offset(-2 + 6 * stride as isize), u0, 6);
        vst4_lane_u8(u.offset(-2 + 7 * stride as isize), u0, 7);
        vst4_lane_u8(v.offset(-2 + 0 * stride as isize), v0, 0);
        vst4_lane_u8(v.offset(-2 + 1 * stride as isize), v0, 1);
        vst4_lane_u8(v.offset(-2 + 2 * stride as isize), v0, 2);
        vst4_lane_u8(v.offset(-2 + 3 * stride as isize), v0, 3);
        vst4_lane_u8(v.offset(-2 + 4 * stride as isize), v0, 4);
        vst4_lane_u8(v.offset(-2 + 5 * stride as isize), v0, 5);
        vst4_lane_u8(v.offset(-2 + 6 * stride as isize), v0, 6);
        vst4_lane_u8(v.offset(-2 + 7 * stride as isize), v0, 7);
    }
}

/// Zero extend 'v' to an int16x8_t.
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn convert_u8_to_s16_neon(v: uint8x8_t) -> int16x8_t {
    unsafe { vreinterpretq_s16_u16(vmovl_u8(v)) }
}

/// Performs unsigned 8b saturation on 'dst01' and 'dst23' storing the result
/// to the corresponding rows of 'dst'.
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn saturate_and_store4x4_neon(dst: *mut u8, dst01: int16x8_t, dst23: int16x8_t) {
    unsafe {
        // Unsigned saturate to 8b.
        let dst01_u8 = vqmovun_s16(dst01);
        let dst23_u8 = vqmovun_s16(dst23);

        // Store the results.
        vst1_lane_u32(dst.offset(0 * BPS as isize) as *mut u32, vreinterpret_u32_u8(dst01_u8), 0);
        vst1_lane_u32(dst.offset(1 * BPS as isize) as *mut u32, vreinterpret_u32_u8(dst01_u8), 1);
        vst1_lane_u32(dst.offset(2 * BPS as isize) as *mut u32, vreinterpret_u32_u8(dst23_u8), 0);
        vst1_lane_u32(dst.offset(3 * BPS as isize) as *mut u32, vreinterpret_u32_u8(dst23_u8), 1);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn add4x4_neon(row01: int16x8_t, row23: int16x8_t, dst: *mut u8) {
    unsafe {
        let mut dst01 = vdup_n_u32(0);
        let mut dst23 = vdup_n_u32(0);

        // Load the source pixels.
        dst01 = vld1_lane_u32(dst.offset(0 * BPS as isize) as *const u32, dst01, 0);
        dst23 = vld1_lane_u32(dst.offset(2 * BPS as isize) as *const u32, dst23, 0);
        dst01 = vld1_lane_u32(dst.offset(1 * BPS as isize) as *const u32, dst01, 1);
        dst23 = vld1_lane_u32(dst.offset(3 * BPS as isize) as *const u32, dst23, 1);

        {
            // Convert to 16b.
            let dst01_s16 = convert_u8_to_s16_neon(vreinterpret_u8_u32(dst01));
            let dst23_s16 = convert_u8_to_s16_neon(vreinterpret_u8_u32(dst23));

            // Descale with rounding.
            let out01 = vrsraq_n_s16::<3>(dst01_s16, row01);
            let out23 = vrsraq_n_s16::<3>(dst23_s16, row23);
            // Add the inverse transform.
            saturate_and_store4x4_neon(dst, out01, out23);
        }
    }
}

//-----------------------------------------------------------------------------
// Simple In-loop filtering (Paragraph 15.2)

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn needs_filter_neon(
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    thresh: c_int,
) -> uint8x16_t {
    unsafe {
        let thresh_v = vdupq_n_u8(thresh as u8);
        let a_p0_q0 = vabdq_u8(p0, q0); // abs(p0-q0)
        let a_p1_q1 = vabdq_u8(p1, q1); // abs(p1-q1)
        let a_p0_q0_2 = vqaddq_u8(a_p0_q0, a_p0_q0); // 2 * abs(p0-q0)
        let a_p1_q1_2 = vshrq_n_u8(a_p1_q1, 1); // abs(p1-q1) / 2
        let sum = vqaddq_u8(a_p0_q0_2, a_p1_q1_2);
        let mask = vcgeq_u8(thresh_v, sum);
        mask
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn flip_sign_neon(v: uint8x16_t) -> int8x16_t {
    unsafe {
        let sign_bit = vdupq_n_u8(0x80);
        vreinterpretq_s8_u8(veorq_u8(v, sign_bit))
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn flip_sign_back_neon(v: int8x16_t) -> uint8x16_t {
    unsafe {
        let sign_bit = vdupq_n_s8(0x80u8 as i8);
        vreinterpretq_u8_s8(veorq_s8(v, sign_bit))
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn get_base_delta_neon(
    p1: int8x16_t,
    p0: int8x16_t,
    q0: int8x16_t,
    q1: int8x16_t,
) -> int8x16_t {
    unsafe {
        let q0_p0 = vqsubq_s8(q0, p0); // (q0-p0)
        let p1_q1 = vqsubq_s8(p1, q1); // (p1-q1)
        let s1 = vqaddq_s8(p1_q1, q0_p0); // (p1-q1) + 1 * (q0 - p0)
        let s2 = vqaddq_s8(q0_p0, s1); // (p1-q1) + 2 * (q0 - p0)
        let s3 = vqaddq_s8(q0_p0, s2); // (p1-q1) + 3 * (q0 - p0)
        s3
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn get_base_delta0_neon(p0: int8x16_t, q0: int8x16_t) -> int8x16_t {
    unsafe {
        let q0_p0 = vqsubq_s8(q0, p0); // (q0-p0)
        let s1 = vqaddq_s8(q0_p0, q0_p0); // 2 * (q0 - p0)
        let s2 = vqaddq_s8(q0_p0, s1); // 3 * (q0 - p0)
        s2
    }
}

//------------------------------------------------------------------------------

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn apply_filter2_no_flip_neon(
    p0s: int8x16_t,
    q0s: int8x16_t,
    delta: int8x16_t,
    op0: &mut int8x16_t,
    oq0: &mut int8x16_t,
) {
    unsafe {
        let cst3 = vdupq_n_s8(0x03);
        let cst4 = vdupq_n_s8(0x04);
        let delta_p3 = vqaddq_s8(delta, cst3);
        let delta_p4 = vqaddq_s8(delta, cst4);
        let delta3 = vshrq_n_s8::<3>(delta_p3);
        let delta4 = vshrq_n_s8::<3>(delta_p4);
        *op0 = vqaddq_s8(p0s, delta3);
        *oq0 = vqsubq_s8(q0s, delta4);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn apply_filter2_neon(
    p0s: int8x16_t,
    q0s: int8x16_t,
    delta: int8x16_t,
    op0: &mut uint8x16_t,
    oq0: &mut uint8x16_t,
) {
    unsafe {
        let cst3 = vdupq_n_s8(0x03);
        let cst4 = vdupq_n_s8(0x04);
        let delta_p3 = vqaddq_s8(delta, cst3);
        let delta_p4 = vqaddq_s8(delta, cst4);
        let delta3 = vshrq_n_s8::<3>(delta_p3);
        let delta4 = vshrq_n_s8::<3>(delta_p4);
        let sp0 = vqaddq_s8(p0s, delta3);
        let sq0 = vqsubq_s8(q0s, delta4);
        *op0 = flip_sign_back_neon(sp0);
        *oq0 = flip_sign_back_neon(sq0);
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn do_filter2_neon(
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    mask: uint8x16_t,
    op0: &mut uint8x16_t,
    oq0: &mut uint8x16_t,
) {
    unsafe {
        let p1s = flip_sign_neon(p1);
        let p0s = flip_sign_neon(p0);
        let q0s = flip_sign_neon(q0);
        let q1s = flip_sign_neon(q1);
        let delta0 = get_base_delta_neon(p1s, p0s, q0s, q1s);
        let delta1 = vandq_s8(delta0, vreinterpretq_s8_u8(mask));
        apply_filter2_neon(p0s, q0s, delta1, op0, oq0);
    }
}

#[cfg(target_feature = "neon")]
unsafe fn simple_vfilter16_neon(p: *mut u8, stride: c_int, thresh: c_int) {
    unsafe {
        let mut p1 = mem::zeroed();
        let mut p0 = mem::zeroed();
        let mut q0 = mem::zeroed();
        let mut q1 = mem::zeroed();
        let mut op0 = mem::zeroed();
        let mut oq0 = mem::zeroed();
        load16x4_neon(p, stride, &mut p1, &mut p0, &mut q0, &mut q1);
        {
            let mask = needs_filter_neon(p1, p0, q0, q1, thresh);
            do_filter2_neon(p1, p0, q0, q1, mask, &mut op0, &mut oq0);
        }
        store16x2_neon(op0, oq0, p, stride);
    }
}

#[cfg(target_feature = "neon")]
unsafe fn simple_hfilter16_neon(p: *mut u8, stride: c_int, thresh: c_int) {
    unsafe {
        let mut p1 = mem::zeroed();
        let mut p0 = mem::zeroed();
        let mut q0 = mem::zeroed();
        let mut q1 = mem::zeroed();
        let mut oq0 = mem::zeroed();
        let mut op0 = mem::zeroed();
        load4x16_neon(p, stride, &mut p1, &mut p0, &mut q0, &mut q1);
        {
            let mask = needs_filter_neon(p1, p0, q0, q1, thresh);
            do_filter2_neon(p1, p0, q0, q1, mask, &mut op0, &mut oq0);
        }
        store2x16_neon(op0, oq0, p, stride);
    }
}

// TOOD: b/425837989 - Consider removing assembly versions.\/*
/*
#else WEBP_USE_INTRINSICS

// Load/Store vertical edge
#define LOAD8x4(c1, c2, c3, c4, b1, b2, stride)                                \
  "vld4.8 {" #c1 "[0]," #c2 "[0]," #c3 "[0]," #c4 "[0]}," #b1 "," #stride "\n" \
  "vld4.8 {" #c1 "[1]," #c2 "[1]," #c3 "[1]," #c4 "[1]}," #b2 "," #stride "\n" \
  "vld4.8 {" #c1 "[2]," #c2 "[2]," #c3 "[2]," #c4 "[2]}," #b1 "," #stride "\n" \
  "vld4.8 {" #c1 "[3]," #c2 "[3]," #c3 "[3]," #c4 "[3]}," #b2 "," #stride "\n" \
  "vld4.8 {" #c1 "[4]," #c2 "[4]," #c3 "[4]," #c4 "[4]}," #b1 "," #stride "\n" \
  "vld4.8 {" #c1 "[5]," #c2 "[5]," #c3 "[5]," #c4 "[5]}," #b2 "," #stride "\n" \
  "vld4.8 {" #c1 "[6]," #c2 "[6]," #c3 "[6]," #c4 "[6]}," #b1 "," #stride "\n" \
  "vld4.8 {" #c1 "[7]," #c2 "[7]," #c3 "[7]," #c4 "[7]}," #b2 "," #stride "\n"

#define STORE8x2(c1, c2, p, stride)                                            \
  "vst2.8   {" #c1 "[0], " #c2 "[0]}," #p "," #stride " \n"                    \
  "vst2.8   {" #c1 "[1], " #c2 "[1]}," #p "," #stride " \n"                    \
  "vst2.8   {" #c1 "[2], " #c2 "[2]}," #p "," #stride " \n"                    \
  "vst2.8   {" #c1 "[3], " #c2 "[3]}," #p "," #stride " \n"                    \
  "vst2.8   {" #c1 "[4], " #c2 "[4]}," #p "," #stride " \n"                    \
  "vst2.8   {" #c1 "[5], " #c2 "[5]}," #p "," #stride " \n"                    \
  "vst2.8   {" #c1 "[6], " #c2 "[6]}," #p "," #stride " \n"                    \
  "vst2.8   {" #c1 "[7], " #c2 "[7]}," #p "," #stride " \n"

#define QRegs "q0", "q1", "q2", "q3",                                          \
              "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15"

#define FLIP_SIGN_BIT2(a, b, s)                                                \
  "veor     " #a "," #a "," #s "               \n"                             \
  "veor     " #b "," #b "," #s "               \n"                             \

#define FLIP_SIGN_BIT4(a, b, c, d, s)                                          \
  FLIP_SIGN_BIT2(a, b, s)                                                      \
  FLIP_SIGN_BIT2(c, d, s)                                                      \

#define NEEDS_FILTER(p1, p0, q0, q1, thresh, mask)                             \
  "vabd.u8    q15," #p0 "," #q0 "         \n"  /* abs(p0 - q0) */              \
  "vabd.u8    q14," #p1 "," #q1 "         \n"  /* abs(p1 - q1) */              \
  "vqadd.u8   q15, q15, q15               \n"  /* abs(p0 - q0) * 2 */          \
  "vshr.u8    q14, q14, #1                \n"  /* abs(p1 - q1) / 2 */          \
  "vqadd.u8   q15, q15, q14     \n"  /* abs(p0 - q0) * 2 + abs(p1 - q1) / 2 */ \
  "vdup.8     q14, " #thresh "            \n"                                  \
  "vcge.u8   " #mask ", q14, q15          \n"  /* mask <= thresh */
#define GET_BASE_DELTA(p1, p0, q0, q1, o)                                      \
  "vqsub.s8   q15," #q0 "," #p0 "         \n"  /* (q0 - p0) */                 \
  "vqsub.s8  " #o "," #p1 "," #q1 "       \n"  /* (p1 - q1) */                 \
  "vqadd.s8  " #o "," #o ", q15           \n"  /* (p1 - q1) + 1 * (p0 - q0) */ \
  "vqadd.s8  " #o "," #o ", q15           \n"  /* (p1 - q1) + 2 * (p0 - q0) */ \
  "vqadd.s8  " #o "," #o ", q15           \n"  /* (p1 - q1) + 3 * (p0 - q0) */
#define DO_SIMPLE_FILTER(p0, q0, fl)                                           \
  "vmov.i8    q15, #0x03                  \n"                                  \
  "vqadd.s8   q15, q15, " #fl "           \n"  /* filter1 = filter + 3 */      \
  "vshr.s8    q15, q15, #3                \n"  /* filter1 >> 3 */              \
  "vqadd.s8  " #p0 "," #p0 ", q15         \n"  /* p0 += filter1 */             \
                                                                               \
  "vmov.i8    q15, #0x04                  \n"                                  \
  "vqadd.s8   q15, q15, " #fl "           \n"  /* filter1 = filter + 4 */      \
  "vshr.s8    q15, q15, #3                \n"  /* filter2 >> 3 */              \
  "vqsub.s8  " #q0 "," #q0 ", q15         \n"  /* q0 -= filter2 */
// Applies filter on 2 pixels (p0 and q0)
#define DO_FILTER2(p1, p0, q0, q1, thresh)                                     \
  NEEDS_FILTER(p1, p0, q0, q1, thresh, q9)     /* filter mask in q9 */         \
  "vmov.i8    q10, #0x80                  \n"  /* sign bit */                  \
  FLIP_SIGN_BIT4(p1, p0, q0, q1, q10)          /* convert to signed value */   \
  GET_BASE_DELTA(p1, p0, q0, q1, q11)          /* get filter level  */         \
  "vand       q9, q9, q11                 \n"  /* apply filter mask */         \
  DO_SIMPLE_FILTER(p0, q0, q9)                 /* apply filter */              \
  FLIP_SIGN_BIT2(p0, q0, q10)

static void SimpleVFilter16_NEON(uint8_t* p, int stride, int thresh) {
  __asm__ volatile (
    "sub        %[p], %[p], %[stride], lsl #1  \n"  // p -= 2 * stride

    "vld1.u8    {q1}, [%[p]], %[stride]        \n"  // p1
    "vld1.u8    {q2}, [%[p]], %[stride]        \n"  // p0
    "vld1.u8    {q3}, [%[p]], %[stride]        \n"  // q0
    "vld1.u8    {q12}, [%[p]]                  \n"  // q1

    DO_FILTER2(q1, q2, q3, q12, %[thresh])

    "sub        %[p], %[p], %[stride], lsl #1  \n"  // p -= 2 * stride

    "vst1.u8    {q2}, [%[p]], %[stride]        \n"  // store op0
    "vst1.u8    {q3}, [%[p]]                   \n"  // store oq0
    : [p] "+r"(p)
    : [stride] "r"(stride), [thresh] "r"(thresh)
    : "memory", QRegs
  );
}

static void SimpleHFilter16_NEON(uint8_t* p, int stride, int thresh) {
  __asm__ volatile (
    "sub        r4, %[p], #2                   \n"  // base1 = p - 2
    "lsl        r6, %[stride], #1              \n"  // r6 = 2 * stride
    "add        r5, r4, %[stride]              \n"  // base2 = base1 + stride

    LOAD8x4(d2, d3, d4, d5, [r4], [r5], r6)
    LOAD8x4(d24, d25, d26, d27, [r4], [r5], r6)
    "vswp       d3, d24                        \n"  // p1:q1 p0:q3
    "vswp       d5, d26                        \n"  // q0:q2 q1:q4
    "vswp       q2, q12                        \n"  // p1:q1 p0:q2 q0:q3 q1:q4

    DO_FILTER2(q1, q2, q12, q13, %[thresh])

    "sub        %[p], %[p], #1                 \n"  // p - 1

    "vswp        d5, d24                       \n"
    STORE8x2(d4, d5, [%[p]], %[stride])
    STORE8x2(d24, d25, [%[p]], %[stride])

    : [p] "+r"(p)
    : [stride] "r"(stride), [thresh] "r"(thresh)
    : "memory", "r4", "r5", "r6", QRegs
  );
}

#undef LOAD8x4
#undef STORE8x2

#endif    // WEBP_USE_INTRINSICS
*/

#[cfg(target_feature = "neon")]
unsafe fn simple_vfilter16i_neon(mut p: *mut u8, stride: c_int, thresh: c_int) {
    unsafe {
        for _ in 0..3 {
            p = p.offset(4 * stride as isize);
            simple_vfilter16_neon(p, stride, thresh);
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn simple_hfilter16i_neon(mut p: *mut u8, stride: c_int, thresh: c_int) {
    unsafe {
        for _ in 0..3 {
            p = p.add(4);
            simple_hfilter16_neon(p, stride, thresh);
        }
    }
}

//------------------------------------------------------------------------------
// Complex In-loop filtering (Paragraph 15.3)

#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn needs_hev_neon(
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    hev_thresh: c_int,
) -> uint8x16_t {
    unsafe {
        let hev_thresh_v = vdupq_n_u8(hev_thresh as u8);
        let a_p1_p0 = vabdq_u8(p1, p0); // abs(p1 - p0)
        let a_q1_q0 = vabdq_u8(q1, q0); // abs(q1 - q0)
        let a_max = vmaxq_u8(a_p1_p0, a_q1_q0);
        let mask = vcgtq_u8(a_max, hev_thresh_v);
        mask
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn needs_filter2_neon(
    p3: uint8x16_t,
    p2: uint8x16_t,
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    q2: uint8x16_t,
    q3: uint8x16_t,
    ithresh: c_int,
    thresh: c_int,
) -> uint8x16_t {
    unsafe {
        let ithresh_v = vdupq_n_u8(ithresh as u8);
        let a_p3_p2 = vabdq_u8(p3, p2); // abs(p3 - p2)
        let a_p2_p1 = vabdq_u8(p2, p1); // abs(p2 - p1)
        let a_p1_p0 = vabdq_u8(p1, p0); // abs(p1 - p0)
        let a_q3_q2 = vabdq_u8(q3, q2); // abs(q3 - q2)
        let a_q2_q1 = vabdq_u8(q2, q1); // abs(q2 - q1)
        let a_q1_q0 = vabdq_u8(q1, q0); // abs(q1 - q0)
        let max1 = vmaxq_u8(a_p3_p2, a_p2_p1);
        let max2 = vmaxq_u8(a_p1_p0, a_q3_q2);
        let max3 = vmaxq_u8(a_q2_q1, a_q1_q0);
        let max12 = vmaxq_u8(max1, max2);
        let max123 = vmaxq_u8(max12, max3);
        let mask2 = vcgeq_u8(ithresh_v, max123);
        let mask1 = needs_filter_neon(p1, p0, q0, q1, thresh);
        let mask = vandq_u8(mask1, mask2);
        mask
    }
}

//  4-points filter

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn apply_filter4_neon(
    p1: int8x16_t,
    p0: int8x16_t,
    q0: int8x16_t,
    q1: int8x16_t,
    delta0: int8x16_t,
    op1: &mut uint8x16_t,
    op0: &mut uint8x16_t,
    oq0: &mut uint8x16_t,
    oq1: &mut uint8x16_t,
) {
    unsafe {
        let cst3 = vdupq_n_s8(0x03);
        let cst4 = vdupq_n_s8(0x04);
        let delta1 = vqaddq_s8(delta0, cst4);
        let delta2 = vqaddq_s8(delta0, cst3);
        let a1 = vshrq_n_s8::<3>(delta1);
        let a2 = vshrq_n_s8::<3>(delta2);
        let a3 = vrshrq_n_s8(a1, 1); // a3 = (a1 + 1) >> 1
        *op0 = flip_sign_back_neon(vqaddq_s8(p0, a2)); // clip(p0 + a2)
        *oq0 = flip_sign_back_neon(vqsubq_s8(q0, a1)); // clip(q0 - a1)
        *op1 = flip_sign_back_neon(vqaddq_s8(p1, a3)); // clip(p1 + a3)
        *oq1 = flip_sign_back_neon(vqsubq_s8(q1, a3)); // clip(q1 - a3)
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn do_filter4_neon(
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    mask: uint8x16_t,
    hev_mask: uint8x16_t,
    op1: &mut uint8x16_t,
    op0: &mut uint8x16_t,
    oq0: &mut uint8x16_t,
    oq1: &mut uint8x16_t,
) {
    unsafe {
        // This is a fused version of DoFilter2() calling ApplyFilter2 directly
        let p1s = flip_sign_neon(p1);
        let mut p0s = flip_sign_neon(p0);
        let mut q0s = flip_sign_neon(q0);
        let q1s = flip_sign_neon(q1);
        let simple_lf_mask = vandq_u8(mask, hev_mask);

        // do_filter2 part (simple loopfilter on pixels with hev)
        {
            let delta = get_base_delta_neon(p1s, p0s, q0s, q1s);
            let simple_lf_delta = vandq_s8(delta, vreinterpretq_s8_u8(simple_lf_mask));
            apply_filter2_no_flip_neon(p0s, q0s, simple_lf_delta, &mut p0s, &mut q0s);
        }

        // do_filter4 part (complex loopfilter on pixels without hev)
        {
            let delta0 = get_base_delta0_neon(p0s, q0s);
            // we use: (mask & hev_mask) ^ mask = mask & !hev_mask
            let complex_lf_mask = veorq_u8(simple_lf_mask, mask);
            let complex_lf_delta = vandq_s8(delta0, vreinterpretq_s8_u8(complex_lf_mask));
            apply_filter4_neon(p1s, p0s, q0s, q1s, complex_lf_delta, op1, op0, oq0, oq1);
        }
    }
}

///  6-points filter
#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn apply_filter6_neon(
    p2: int8x16_t,
    p1: int8x16_t,
    p0: int8x16_t,
    q0: int8x16_t,
    q1: int8x16_t,
    q2: int8x16_t,
    delta: int8x16_t,
    op2: &mut uint8x16_t,
    op1: &mut uint8x16_t,
    op0: &mut uint8x16_t,
    oq0: &mut uint8x16_t,
    oq1: &mut uint8x16_t,
    oq2: &mut uint8x16_t,
) {
    unsafe {
        // We have to compute: X = (9*a+63) >> 7, Y = (18*a+63)>>7, Z = (27*a+63) >> 7
        // Turns out, there's a common sub-expression S=9 * a - 1 that can be used
        // with the special vqrshrn_n_s16 rounding-shift-and-narrow instruction:
        //   X = (S + 64) >> 7, Y = (S + 32) >> 6, Z = (18 * a + S + 64) >> 7
        let delta_lo = vget_low_s8(delta);
        let delta_hi = vget_high_s8(delta);
        let cst9 = vdup_n_s8(9);
        let cstm1 = vdupq_n_s16(-1);
        let cst18 = vdup_n_s8(18);
        let s_lo = vmlal_s8(cstm1, cst9, delta_lo); // S = 9 * a - 1
        let s_hi = vmlal_s8(cstm1, cst9, delta_hi);
        let z_lo = vmlal_s8(s_lo, cst18, delta_lo); // S + 18 * a
        let z_hi = vmlal_s8(s_hi, cst18, delta_hi);
        let a3_lo = vqrshrn_n_s16::<7>(s_lo); // (9 * a + 63) >> 7
        let a3_hi = vqrshrn_n_s16::<7>(s_hi);
        let a2_lo = vqrshrn_n_s16::<6>(s_lo); // (9 * a + 31) >> 6
        let a2_hi = vqrshrn_n_s16::<6>(s_hi);
        let a1_lo = vqrshrn_n_s16::<7>(z_lo); // (27 * a + 63) >> 7
        let a1_hi = vqrshrn_n_s16::<7>(z_hi);
        let a1 = vcombine_s8(a1_lo, a1_hi);
        let a2 = vcombine_s8(a2_lo, a2_hi);
        let a3 = vcombine_s8(a3_lo, a3_hi);

        *op0 = flip_sign_back_neon(vqaddq_s8(p0, a1)); // clip(p0 + a1)
        *oq0 = flip_sign_back_neon(vqsubq_s8(q0, a1)); // clip(q0 - q1)
        *oq1 = flip_sign_back_neon(vqsubq_s8(q1, a2)); // clip(q1 - a2)
        *op1 = flip_sign_back_neon(vqaddq_s8(p1, a2)); // clip(p1 + a2)
        *oq2 = flip_sign_back_neon(vqsubq_s8(q2, a3)); // clip(q2 - a3)
        *op2 = flip_sign_back_neon(vqaddq_s8(p2, a3)); // clip(p2 + a3)
    }
}

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn do_filter6_neon(
    p2: uint8x16_t,
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    q2: uint8x16_t,
    mask: uint8x16_t,
    hev_mask: uint8x16_t,
    op2: &mut uint8x16_t,
    op1: &mut uint8x16_t,
    op0: &mut uint8x16_t,
    oq0: &mut uint8x16_t,
    oq1: &mut uint8x16_t,
    oq2: &mut uint8x16_t,
) {
    unsafe {
        // This is a fused version of DoFilter2() calling ApplyFilter2 directly
        let p2s = flip_sign_neon(p2);
        let p1s = flip_sign_neon(p1);
        let mut p0s = flip_sign_neon(p0);
        let mut q0s = flip_sign_neon(q0);
        let q1s = flip_sign_neon(q1);
        let q2s = flip_sign_neon(q2);
        let simple_lf_mask = vandq_u8(mask, hev_mask);
        let delta0 = get_base_delta_neon(p1s, p0s, q0s, q1s);

        // do_filter2 part (simple loopfilter on pixels with hev)
        {
            let simple_lf_delta = vandq_s8(delta0, vreinterpretq_s8_u8(simple_lf_mask));
            apply_filter2_no_flip_neon(p0s, q0s, simple_lf_delta, &mut p0s, &mut q0s);
        }

        // do_filter6 part (complex loopfilter on pixels without hev)
        {
            // we use: (mask & hev_mask) ^ mask = mask & !hev_mask
            let complex_lf_mask = veorq_u8(simple_lf_mask, mask);
            let complex_lf_delta = vandq_s8(delta0, vreinterpretq_s8_u8(complex_lf_mask));
            apply_filter6_neon(
                p2s,
                p1s,
                p0s,
                q0s,
                q1s,
                q2s,
                complex_lf_delta,
                op2,
                op1,
                op0,
                oq0,
                oq1,
                oq2,
            );
        }
    }
}

// on macroblock edges

#[cfg(target_feature = "neon")]
unsafe fn vfilter16_neon(
    p: *mut u8,
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        let mut p3 = vdupq_n_u8(0);
        let mut p2 = vdupq_n_u8(0);
        let mut p1 = vdupq_n_u8(0);
        let mut p0 = vdupq_n_u8(0);
        let mut q0 = vdupq_n_u8(0);
        let mut q1 = vdupq_n_u8(0);
        let mut q2 = vdupq_n_u8(0);
        let mut q3 = vdupq_n_u8(0);
        load16x8_neon(
            p, stride, &mut p3, &mut p2, &mut p1, &mut p0, &mut q0, &mut q1, &mut q2, &mut q3,
        );
        {
            let mask = needs_filter2_neon(p3, p2, p1, p0, q0, q1, q2, q3, ithresh, thresh);
            let hev_mask = needs_hev_neon(p1, p0, q0, q1, hev_thresh);
            let mut op2 = vdupq_n_u8(0);
            let mut op1 = vdupq_n_u8(0);
            let mut op0 = vdupq_n_u8(0);
            let mut oq0 = vdupq_n_u8(0);
            let mut oq1 = vdupq_n_u8(0);
            let mut oq2 = vdupq_n_u8(0);
            do_filter6_neon(
                p2, p1, p0, q0, q1, q2, mask, hev_mask, &mut op2, &mut op1, &mut op0, &mut oq0,
                &mut oq1, &mut oq2,
            );
            store16x2_neon(op2, op1, p.offset(-2 * stride as isize), stride);
            store16x2_neon(op0, oq0, p, stride);
            store16x2_neon(oq1, oq2, p.offset(2 * stride as isize), stride);
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn hfilter16_neon(
    p: *mut u8,
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        let mut p3 = vdupq_n_u8(0);
        let mut p2 = vdupq_n_u8(0);
        let mut p1 = vdupq_n_u8(0);
        let mut p0 = vdupq_n_u8(0);
        let mut q0 = vdupq_n_u8(0);
        let mut q1 = vdupq_n_u8(0);
        let mut q2 = vdupq_n_u8(0);
        let mut q3 = vdupq_n_u8(0);
        load8x16_neon(
            p, stride, &mut p3, &mut p2, &mut p1, &mut p0, &mut q0, &mut q1, &mut q2, &mut q3,
        );
        {
            let mask = needs_filter2_neon(p3, p2, p1, p0, q0, q1, q2, q3, ithresh, thresh);
            let hev_mask = needs_hev_neon(p1, p0, q0, q1, hev_thresh);
            let mut op2 = vdupq_n_u8(0);
            let mut op1 = vdupq_n_u8(0);
            let mut op0 = vdupq_n_u8(0);
            let mut oq0 = vdupq_n_u8(0);
            let mut oq1 = vdupq_n_u8(0);
            let mut oq2 = vdupq_n_u8(0);
            do_filter6_neon(
                p2, p1, p0, q0, q1, q2, mask, hev_mask, &mut op2, &mut op1, &mut op0, &mut oq0,
                &mut oq1, &mut oq2,
            );
            store2x16_neon(op2, op1, p.offset(-2), stride);
            store2x16_neon(op0, oq0, p, stride);
            store2x16_neon(oq1, oq2, p.offset(2), stride);
        }
    }
}

/// on three inner edges
#[cfg(target_feature = "neon")]
unsafe fn vfilter16i_neon(
    mut p: *mut u8,
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        let mut p3 = vdupq_n_u8(0);
        let mut p2 = vdupq_n_u8(0);
        let mut p1 = vdupq_n_u8(0);
        let mut p0 = vdupq_n_u8(0);
        load16x4_neon(p.offset(2 * stride as isize), stride, &mut p3, &mut p2, &mut p1, &mut p0);
        for _ in 0..3 {
            let mut q0 = vdupq_n_u8(0);
            let mut q1 = vdupq_n_u8(0);
            let mut q2 = vdupq_n_u8(0);
            let mut q3 = vdupq_n_u8(0);
            p = p.offset(4 * stride as isize);
            load16x4_neon(
                p.offset(2 * stride as isize),
                stride,
                &mut q0,
                &mut q1,
                &mut q2,
                &mut q3,
            );
            {
                let mask = needs_filter2_neon(p3, p2, p1, p0, q0, q1, q2, q3, ithresh, thresh);
                let hev_mask = needs_hev_neon(p1, p0, q0, q1, hev_thresh);
                // p3 and p2 are not just temporary variables here: they will be
                // re-used for next span. And q2/q3 will become p1/p0 accordingly.
                do_filter4_neon(p1, p0, q0, q1, mask, hev_mask, &mut p1, &mut p0, &mut p3, &mut p2);
                store16x4_neon(p1, p0, p3, p2, p, stride);
                p1 = q2;
                p0 = q3;
            }
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn hfilter16i_neon(
    mut p: *mut u8,
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        let mut p3 = vdupq_n_u8(0);
        let mut p2 = vdupq_n_u8(0);
        let mut p1 = vdupq_n_u8(0);
        let mut p0 = vdupq_n_u8(0);
        load4x16_neon(p.offset(2), stride, &mut p3, &mut p2, &mut p1, &mut p0);
        for _ in 0..3 {
            let mut q0 = vdupq_n_u8(0);
            let mut q1 = vdupq_n_u8(0);
            let mut q2 = vdupq_n_u8(0);
            let mut q3 = vdupq_n_u8(0);
            p = p.add(4);
            load4x16_neon(p.offset(2), stride, &mut q0, &mut q1, &mut q2, &mut q3);
            {
                let mask = needs_filter2_neon(p3, p2, p1, p0, q0, q1, q2, q3, ithresh, thresh);
                let hev_mask = needs_hev_neon(p1, p0, q0, q1, hev_thresh);
                do_filter4_neon(p1, p0, q0, q1, mask, hev_mask, &mut p1, &mut p0, &mut p3, &mut p2);
                store4x16_neon(p1, p0, p3, p2, p, stride);
                p1 = q2;
                p0 = q3;
            }
        }
    }
}

/// 8-pixels wide variant, for chroma filtering
#[cfg(target_feature = "neon")]
unsafe fn vfilter8_neon(
    u: *mut u8, // WEBP_RESTRICT
    v: *mut u8, // WEBP_RESTRICT
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        let mut p3 = vdupq_n_u8(0);
        let mut p2 = vdupq_n_u8(0);
        let mut p1 = vdupq_n_u8(0);
        let mut p0 = vdupq_n_u8(0);
        let mut q0 = vdupq_n_u8(0);
        let mut q1 = vdupq_n_u8(0);
        let mut q2 = vdupq_n_u8(0);
        let mut q3 = vdupq_n_u8(0);
        load8x8x2_neon(
            u, v, stride, &mut p3, &mut p2, &mut p1, &mut p0, &mut q0, &mut q1, &mut q2, &mut q3,
        );
        {
            let mask = needs_filter2_neon(p3, p2, p1, p0, q0, q1, q2, q3, ithresh, thresh);
            let hev_mask = needs_hev_neon(p1, p0, q0, q1, hev_thresh);
            let mut op2 = vdupq_n_u8(0);
            let mut op1 = vdupq_n_u8(0);
            let mut op0 = vdupq_n_u8(0);
            let mut oq0 = vdupq_n_u8(0);
            let mut oq1 = vdupq_n_u8(0);
            let mut oq2 = vdupq_n_u8(0);
            do_filter6_neon(
                p2, p1, p0, q0, q1, q2, mask, hev_mask, &mut op2, &mut op1, &mut op0, &mut oq0,
                &mut oq1, &mut oq2,
            );
            store8x2x2_neon(
                op2,
                op1,
                u.offset(-2 * stride as isize),
                v.offset(-2 * stride as isize),
                stride,
            );
            store8x2x2_neon(
                op0,
                oq0,
                u.offset(0 * stride as isize),
                v.offset(0 * stride as isize),
                stride,
            );
            store8x2x2_neon(
                oq1,
                oq2,
                u.offset(2 * stride as isize),
                v.offset(2 * stride as isize),
                stride,
            );
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn vfilter8i_neon(
    mut u: *mut u8, // WEBP_RESTRICT
    mut v: *mut u8, // WEBP_RESTRICT
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        let mut p3 = vdupq_n_u8(0);
        let mut p2 = vdupq_n_u8(0);
        let mut p1 = vdupq_n_u8(0);
        let mut p0 = vdupq_n_u8(0);
        let mut q0 = vdupq_n_u8(0);
        let mut q1 = vdupq_n_u8(0);
        let mut q2 = vdupq_n_u8(0);
        let mut q3 = vdupq_n_u8(0);
        u = u.offset(4 * stride as isize);
        v = v.offset(4 * stride as isize);
        load8x8x2_neon(
            u, v, stride, &mut p3, &mut p2, &mut p1, &mut p0, &mut q0, &mut q1, &mut q2, &mut q3,
        );
        {
            let mask = needs_filter2_neon(p3, p2, p1, p0, q0, q1, q2, q3, ithresh, thresh);
            let hev_mask = needs_hev_neon(p1, p0, q0, q1, hev_thresh);
            let mut op1 = vdupq_n_u8(0);
            let mut op0 = vdupq_n_u8(0);
            let mut oq0 = vdupq_n_u8(0);
            let mut oq1 = vdupq_n_u8(0);
            do_filter4_neon(p1, p0, q0, q1, mask, hev_mask, &mut op1, &mut op0, &mut oq0, &mut oq1);
            store8x4x2_neon(op1, op0, oq0, oq1, u, v, stride);
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn hfilter8_neon(
    mut u: *mut u8, // WEBP_RESTRICT
    mut v: *mut u8, // WEBP_RESTRICT
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        let mut p3 = vdupq_n_u8(0);
        let mut p2 = vdupq_n_u8(0);
        let mut p1 = vdupq_n_u8(0);
        let mut p0 = vdupq_n_u8(0);
        let mut q0 = vdupq_n_u8(0);
        let mut q1 = vdupq_n_u8(0);
        let mut q2 = vdupq_n_u8(0);
        let mut q3 = vdupq_n_u8(0);
        load8x8x2t_neon(
            u, v, stride, &mut p3, &mut p2, &mut p1, &mut p0, &mut q0, &mut q1, &mut q2, &mut q3,
        );
        {
            let mask = needs_filter2_neon(p3, p2, p1, p0, q0, q1, q2, q3, ithresh, thresh);
            let hev_mask = needs_hev_neon(p1, p0, q0, q1, hev_thresh);
            let mut op2 = vdupq_n_u8(0);
            let mut op1 = vdupq_n_u8(0);
            let mut op0 = vdupq_n_u8(0);
            let mut oq0 = vdupq_n_u8(0);
            let mut oq1 = vdupq_n_u8(0);
            let mut oq2 = vdupq_n_u8(0);
            do_filter6_neon(
                p2, p1, p0, q0, q1, q2, mask, hev_mask, &mut op2, &mut op1, &mut op0, &mut oq0,
                &mut oq1, &mut oq2,
            );
            store6x8x2_neon(op2, op1, op0, oq0, oq1, oq2, u, v, stride);
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn hfilter8i_neon(
    mut u: *mut u8, // WEBP_RESTRICT
    mut v: *mut u8, // WEBP_RESTRICT
    stride: c_int,
    thresh: c_int,
    ithresh: c_int,
    hev_thresh: c_int,
) {
    unsafe {
        let mut p3 = vdupq_n_u8(0);
        let mut p2 = vdupq_n_u8(0);
        let mut p1 = vdupq_n_u8(0);
        let mut p0 = vdupq_n_u8(0);
        let mut q0 = vdupq_n_u8(0);
        let mut q1 = vdupq_n_u8(0);
        let mut q2 = vdupq_n_u8(0);
        let mut q3 = vdupq_n_u8(0);
        u = u.add(4);
        v = v.add(4);
        load8x8x2t_neon(
            u, v, stride, &mut p3, &mut p2, &mut p1, &mut p0, &mut q0, &mut q1, &mut q2, &mut q3,
        );
        {
            let mask = needs_filter2_neon(p3, p2, p1, p0, q0, q1, q2, q3, ithresh, thresh);
            let hev_mask = needs_hev_neon(p1, p0, q0, q1, hev_thresh);
            let mut op1 = vdupq_n_u8(0);
            let mut op0 = vdupq_n_u8(0);
            let mut oq0 = vdupq_n_u8(0);
            let mut oq1 = vdupq_n_u8(0);
            do_filter4_neon(p1, p0, q0, q1, mask, hev_mask, &mut op1, &mut op0, &mut oq0, &mut oq1);
            store4x8x2_neon(op1, op0, oq0, oq1, u, v, stride);
        }
    }
}

//-----------------------------------------------------------------------------
// Inverse transforms (Paragraph 14.4)

// Technically these are unsigned but vqdmulh is only available in signed.
// vqdmulh returns high half (effectively >> 16) but also doubles the value,
// changing the >> 16 to >> 15 and requiring an additional >> 1.
// We use this to our advantage with kC2. The canonical value is 35468.
// However, the high bit is set so treating it as signed will give incorrect
// results. We avoid this by down shifting by 1 here to clear the highest bit.
// Combined with the doubling effect of vqdmulh we get >> 16.
// This can not be applied to kC1 because the lowest bit is set. Down shifting
// the constant would reduce precision.

// libwebp uses a trick to avoid some extra addition that libvpx does.
// Instead of:
// temp2 = ip[12] + ((ip[12] * cospi8sqrt2minus1) >> 16);
// libwebp adds 1 << 16 to cospi8sqrt2minus1 (kC1). However, this causes the
// same issue with kC1 and vqdmulh that we work around by down shifting kC2

#[cfg(target_feature = "neon")]
const C1: i16 = WEBP_TRANSFORM_AC3_C1 as i16;
/// half of kC2, actually. See comment above.
#[cfg(target_feature = "neon")]
const C2: i16 = (WEBP_TRANSFORM_AC3_C2 / 2) as i16;

#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn transpose8x2_neon(in0: int16x8_t, in1: int16x8_t, out: &mut int16x8x2_t) {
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
        let c0 = vsraq_n_s16(b1, vqdmulhq_n_s16(b1, C1), 1);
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
        transpose8x2_neon(e0, e1, rows);
    }
}

#[cfg(target_feature = "neon")]
unsafe fn transform_one_neon(
    in_: *const i16, // WEBP_RESTRICT
    dst: *mut u8,    // WEBP_RESTRICT
) {
    unsafe {
        let mut rows: int16x8x2_t = std::mem::zeroed();
        init_vector2!(rows, vld1q_s16(in_.offset(0)), vld1q_s16(in_.offset(8)));
        transform_pass_neon(&mut rows);
        transform_pass_neon(&mut rows);
        add4x4_neon(rows.0, rows.1, dst);
    }
}

// TODO: b/425837989 - Consider removing assembly version.
/*
#else WEBP_USE_INTRINSICS

static void TransformOne_NEON(const int16_t* WEBP_RESTRICT in,
                              uint8_t* WEBP_RESTRICT dst) {
  const int kBPS = BPS;
  // kC1, kC2. Padded because vld1.16 loads 8 bytes
  const int16_t constants[4] = { kC1, kC2, 0, 0 };
  /* Adapted from libvpx: vp8/common/arm/neon/shortidct4x4llm_neon.asm */
  __asm__ volatile (
    "vld1.16         {q1, q2}, [%[in]]           \n"
    "vld1.16         {d0}, [%[constants]]        \n"

    /* d2: in[0]
     * d3: in[8]
     * d4: in[4]
     * d5: in[12]
     */
    "vswp            d3, d4                      \n"

    /* q8 = {in[4], in[12]} * kC1 * 2 >> 16
     * q9 = {in[4], in[12]} * kC2 >> 16
     */
    "vqdmulh.s16     q8, q2, d0[0]               \n"
    "vqdmulh.s16     q9, q2, d0[1]               \n"

    /* d22 = a = in[0] + in[8]
     * d23 = b = in[0] - in[8]
     */
    "vqadd.s16       d22, d2, d3                 \n"
    "vqsub.s16       d23, d2, d3                 \n"

    /* The multiplication should be x * kC1 >> 16
     * However, with vqdmulh we get x * kC1 * 2 >> 16
     * (multiply, double, return high half)
     * We avoided this in kC2 by pre-shifting the constant.
     * q8 = in[4]/[12] * kC1 >> 16
     */
    "vshr.s16        q8, q8, #1                  \n"

    /* Add {in[4], in[12]} back after the multiplication. This is handled by
     * adding 1 << 16 to kC1 in the libwebp C code.
     */
    "vqadd.s16       q8, q2, q8                  \n"

    /* d20 = c = in[4]*kC2 - in[12]*kC1
     * d21 = d = in[4]*kC1 + in[12]*kC2
     */
    "vqsub.s16       d20, d18, d17               \n"
    "vqadd.s16       d21, d19, d16               \n"

    /* d2 = tmp[0] = a + d
     * d3 = tmp[1] = b + c
     * d4 = tmp[2] = b - c
     * d5 = tmp[3] = a - d
     */
    "vqadd.s16       d2, d22, d21                \n"
    "vqadd.s16       d3, d23, d20                \n"
    "vqsub.s16       d4, d23, d20                \n"
    "vqsub.s16       d5, d22, d21                \n"

    "vzip.16         q1, q2                      \n"
    "vzip.16         q1, q2                      \n"

    "vswp            d3, d4                      \n"

    /* q8 = {tmp[4], tmp[12]} * kC1 * 2 >> 16
     * q9 = {tmp[4], tmp[12]} * kC2 >> 16
     */
    "vqdmulh.s16     q8, q2, d0[0]               \n"
    "vqdmulh.s16     q9, q2, d0[1]               \n"

    /* d22 = a = tmp[0] + tmp[8]
     * d23 = b = tmp[0] - tmp[8]
     */
    "vqadd.s16       d22, d2, d3                 \n"
    "vqsub.s16       d23, d2, d3                 \n"

    /* See long winded explanations prior */
    "vshr.s16        q8, q8, #1                  \n"
    "vqadd.s16       q8, q2, q8                  \n"

    /* d20 = c = in[4]*kC2 - in[12]*kC1
     * d21 = d = in[4]*kC1 + in[12]*kC2
     */
    "vqsub.s16       d20, d18, d17               \n"
    "vqadd.s16       d21, d19, d16               \n"

    /* d2 = tmp[0] = a + d
     * d3 = tmp[1] = b + c
     * d4 = tmp[2] = b - c
     * d5 = tmp[3] = a - d
     */
    "vqadd.s16       d2, d22, d21                \n"
    "vqadd.s16       d3, d23, d20                \n"
    "vqsub.s16       d4, d23, d20                \n"
    "vqsub.s16       d5, d22, d21                \n"

    "vld1.32         d6[0], [%[dst]], %[kBPS]    \n"
    "vld1.32         d6[1], [%[dst]], %[kBPS]    \n"
    "vld1.32         d7[0], [%[dst]], %[kBPS]    \n"
    "vld1.32         d7[1], [%[dst]], %[kBPS]    \n"

    "sub         %[dst], %[dst], %[kBPS], lsl #2 \n"

    /* (val) + 4 >> 3 */
    "vrshr.s16       d2, d2, #3                  \n"
    "vrshr.s16       d3, d3, #3                  \n"
    "vrshr.s16       d4, d4, #3                  \n"
    "vrshr.s16       d5, d5, #3                  \n"

    "vzip.16         q1, q2                      \n"
    "vzip.16         q1, q2                      \n"

    /* Must accumulate before saturating */
    "vmovl.u8        q8, d6                      \n"
    "vmovl.u8        q9, d7                      \n"

    "vqadd.s16       q1, q1, q8                  \n"
    "vqadd.s16       q2, q2, q9                  \n"

    "vqmovun.s16     d0, q1                      \n"
    "vqmovun.s16     d1, q2                      \n"

    "vst1.32         d0[0], [%[dst]], %[kBPS]    \n"
    "vst1.32         d0[1], [%[dst]], %[kBPS]    \n"
    "vst1.32         d1[0], [%[dst]], %[kBPS]    \n"
    "vst1.32         d1[1], [%[dst]]             \n"

    : [in] "+r"(in), [dst] "+r"(dst)  /* modified registers */
    : [kBPS] "r"(kBPS), [constants] "r"(constants)  /* constants */
    : "memory", "q0", "q1", "q2", "q8", "q9", "q10", "q11"  /* clobbered */
  );
}

#endif    // WEBP_USE_INTRINSICS
*/

#[cfg(target_feature = "neon")]
unsafe fn transform_two_neon(
    in_: *const i16, // WEBP_RESTRICT
    dst: *mut u8,    // WEBP_RESTRICT
    do_two: c_int,
) {
    unsafe {
        transform_one_neon(in_, dst);
        if do_two != 0 {
            transform_one_neon(in_.add(16), dst.add(4));
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn transform_dc_neon(
    in_: *const i16, // WEBP_RESTRICT
    dst: *mut u8,    // WEBP_RESTRICT
) {
    unsafe {
        let dc = vdupq_n_s16(*in_.offset(0));
        add4x4_neon(dc, dc, dst);
    }
}

//------------------------------------------------------------------------------

#[inline(always)]
#[cfg(target_feature = "neon")]
unsafe fn store_wht<const COL: c_int>(dst: &mut *mut i16, rows: int32x4x4_t) {
    unsafe {
        **dst = vgetq_lane_s32(rows.0, COL) as i16;
        *dst = (*dst).add(16);
        **dst = vgetq_lane_s32(rows.1, COL) as i16;
        *dst = (*dst).add(16);
        **dst = vgetq_lane_s32(rows.2, COL) as i16;
        *dst = (*dst).add(16);
        **dst = vgetq_lane_s32(rows.3, COL) as i16;
        *dst = (*dst).add(16);
    }
}

#[cfg(target_feature = "neon")]
unsafe fn transform_wht_neon(
    in_: *const i16,   // WEBP_RESTRICT
    mut out: *mut i16, // WEBP_RESTRICT
) {
    unsafe {
        let mut tmp: int32x4x4_t = std::mem::zeroed();

        {
            // Load the source.
            let in00_03 = vld1_s16(in_.offset(0));
            let in04_07 = vld1_s16(in_.offset(4));
            let in08_11 = vld1_s16(in_.offset(8));
            let in12_15 = vld1_s16(in_.offset(12));
            let a0 = vaddl_s16(in00_03, in12_15); // in[0..3] + in[12..15]
            let a1 = vaddl_s16(in04_07, in08_11); // in[4..7] + in[8..11]
            let a2 = vsubl_s16(in04_07, in08_11); // in[4..7] - in[8..11]
            let a3 = vsubl_s16(in00_03, in12_15); // in[0..3] - in[12..15]
            tmp.0 = vaddq_s32(a0, a1);
            tmp.1 = vaddq_s32(a3, a2);
            tmp.2 = vsubq_s32(a0, a1);
            tmp.3 = vsubq_s32(a3, a2);
            // Arrange the temporary results column-wise.
            tmp = crate::dsp::transpose_4x4_neon(tmp);
        }

        {
            let cst3 = vdupq_n_s32(3);
            let dc = vaddq_s32(tmp.0, cst3); // add rounder
            let a0 = vaddq_s32(dc, tmp.3);
            let a1 = vaddq_s32(tmp.1, tmp.2);
            let a2 = vsubq_s32(tmp.1, tmp.2);
            let a3 = vsubq_s32(dc, tmp.3);

            tmp.0 = vaddq_s32(a0, a1);
            tmp.1 = vaddq_s32(a3, a2);
            tmp.2 = vsubq_s32(a0, a1);
            tmp.3 = vsubq_s32(a3, a2);

            // right shift the results by 3.
            tmp.0 = vshrq_n_s32::<3>(tmp.0);
            tmp.1 = vshrq_n_s32::<3>(tmp.1);
            tmp.2 = vshrq_n_s32::<3>(tmp.2);
            tmp.3 = vshrq_n_s32::<3>(tmp.3);

            store_wht::<0>(&mut out, tmp);
            store_wht::<1>(&mut out, tmp);
            store_wht::<2>(&mut out, tmp);
            store_wht::<3>(&mut out, tmp);
        }
    }
}

//------------------------------------------------------------------------------

#[cfg(target_feature = "neon")]
unsafe fn transform_ac3_neon(
    in_: *const i16, // WEBP_RESTRICT
    dst: *mut u8,    // WEBP_RESTRICT
) {
    unsafe {
        let a = vld1_dup_s16(in_);
        let c4 = vdup_n_s16(webp_transform_ac3_mul2(*in_.offset(4) as i32) as i16);
        let d4 = vdup_n_s16(webp_transform_ac3_mul1(*in_.offset(4) as i32) as i16);
        let c1 = webp_transform_ac3_mul2(*in_.offset(1) as i32);
        let d1 = webp_transform_ac3_mul1(*in_.offset(1) as i32);
        let cd = (d1 as u64 & 0xffff) << 0
            | (c1 as u64 & 0xffff) << 16
            | (-c1 as u64 & 0xffff) << 32
            | (-d1 as u64 & 0xffff) << 48;
        let cd_vec = vcreate_s16(cd);
        let b = vqadd_s16(a, cd_vec);
        let m0_m1 = vcombine_s16(vqadd_s16(b, d4), vqadd_s16(b, c4));
        let m2_m3 = vcombine_s16(vqsub_s16(b, c4), vqsub_s16(b, d4));
        add4x4_neon(m0_m1, m2_m3, dst);
    }
}

//------------------------------------------------------------------------------
// 4x4

#[cfg(target_feature = "neon")]
unsafe fn dc4_neon(dst: *mut u8, // DC
) {
    unsafe {
        let a = vld1_u8(dst.offset(-(BPS as isize))); // top row
        let p0 = vpaddl_u8(a); // cascading summation of the top
        let p1 = vpadd_u16(p0, p0);
        let l0 = vld1_u8(dst.offset(0 * BPS as isize - 1));
        let l1 = vld1_u8(dst.offset(1 * BPS as isize - 1));
        let l2 = vld1_u8(dst.offset(2 * BPS as isize - 1));
        let l3 = vld1_u8(dst.offset(3 * BPS as isize - 1));
        let s0 = vaddl_u8(l0, l1);
        let s1 = vaddl_u8(l2, l3);
        let s01 = vaddq_u16(s0, s1);
        let sum = vaddq_u16(s01, vcombine_u16(p1, p1));
        let dc0 = vrshrn_n_u16::<3>(sum); // (sum + 4) >> 3
        let dc = vdup_lane_u8(dc0, 0);
        for i in 0..4 {
            vst1_lane_u32(dst.offset(i * BPS as isize) as *mut u32, vreinterpret_u32_u8(dc), 0);
        }
    }
}

/// TrueMotion (4x4 + 8x8)
#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn true_motion_neon(mut dst: *mut u8, size: c_int) {
    unsafe {
        let tl = vld1_dup_u8(dst.offset(-(BPS as isize) - 1)); // top-left pixel 'A[-1]'
        let t = vld1_u8(dst.offset(-(BPS as isize))); // top row 'A[0..3]'
        let d = vsubl_u8(t, tl); // A[c] - A[-1]
        for _ in (0..size).step_by(4) {
            // left edge
            let l0 = vld1_dup_u8(dst.offset(0 * BPS as isize - 1));
            let l1 = vld1_dup_u8(dst.offset(1 * BPS as isize - 1));
            let l2 = vld1_dup_u8(dst.offset(2 * BPS as isize - 1));
            let l3 = vld1_dup_u8(dst.offset(3 * BPS as isize - 1));
            // L[r] + A[c] - A[-1]
            let r0 = vreinterpretq_s16_u16(vaddw_u8(d, l0));
            let r1 = vreinterpretq_s16_u16(vaddw_u8(d, l1));
            let r2 = vreinterpretq_s16_u16(vaddw_u8(d, l2));
            let r3 = vreinterpretq_s16_u16(vaddw_u8(d, l3));
            // Saturate and store the result.
            let r0_u32 = vreinterpret_u32_u8(vqmovun_s16(r0));
            let r1_u32 = vreinterpret_u32_u8(vqmovun_s16(r1));
            let r2_u32 = vreinterpret_u32_u8(vqmovun_s16(r2));
            let r3_u32 = vreinterpret_u32_u8(vqmovun_s16(r3));
            if size == 4 {
                vst1_lane_u32(dst.offset(0 * BPS as isize) as *mut u32, r0_u32, 0);
                vst1_lane_u32(dst.offset(1 * BPS as isize) as *mut u32, r1_u32, 0);
                vst1_lane_u32(dst.offset(2 * BPS as isize) as *mut u32, r2_u32, 0);
                vst1_lane_u32(dst.offset(3 * BPS as isize) as *mut u32, r3_u32, 0);
            } else {
                vst1_u32(dst.offset(0 * BPS as isize) as *mut u32, r0_u32);
                vst1_u32(dst.offset(1 * BPS as isize) as *mut u32, r1_u32);
                vst1_u32(dst.offset(2 * BPS as isize) as *mut u32, r2_u32);
                vst1_u32(dst.offset(3 * BPS as isize) as *mut u32, r3_u32);
            }
            dst = dst.offset(4 * BPS as isize);
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn tm4_neon(dst: *mut u8) {
    unsafe {
        true_motion_neon(dst, 4);
    }
}

#[cfg(target_feature = "neon")]
unsafe fn ve4_neon(dst: *mut u8, // vertical
) {
    unsafe {
        // NB: avoid vld1_u64 here as an alignment hint may be added -> SIGBUS.
        let a0 = vreinterpret_u64_u8(vld1_u8(dst.offset(-(BPS as isize) - 1))); // top row
        let a1 = vshr_n_u64::<8>(a0);
        let a2 = vshr_n_u64::<16>(a0);
        let abcdefgh = vreinterpret_u8_u64(a0);
        let bcdefgh0 = vreinterpret_u8_u64(a1);
        let cdefgh00 = vreinterpret_u8_u64(a2);
        let b = vhadd_u8(abcdefgh, cdefgh00);
        let avg = vrhadd_u8(b, bcdefgh0);
        for i in 0..4 {
            vst1_lane_u32(dst.offset(i * BPS as isize) as *mut u32, vreinterpret_u32_u8(avg), 0);
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn rd4_neon(dst: *mut u8, // Down-right
) {
    unsafe {
        let xabcd_u8 = vld1_u8(dst.offset(-(BPS as isize) - 1));
        let xabcd = vreinterpret_u64_u8(xabcd_u8);
        let _xabc = vshl_n_u64::<32>(xabcd);
        let i = *dst.offset(-1 + 0 * BPS as isize) as u32;
        let j = *dst.offset(-1 + 1 * BPS as isize) as u32;
        let k = *dst.offset(-1 + 2 * BPS as isize) as u32;
        let l = *dst.offset(-1 + 3 * BPS as isize) as u32;
        let lkji_ =
            vcreate_u64(l as u64 | ((k as u64) << 8) | ((j as u64) << 16) | ((i as u64) << 24));
        let lkjixabc = vorr_u64(lkji_, _xabc);
        let kjixabc_ = vreinterpret_u8_u64(vshr_n_u64::<8>(lkjixabc));
        let jixabc__ = vreinterpret_u8_u64(vshr_n_u64::<16>(lkjixabc));
        let d = vget_lane_u8(xabcd_u8, 4);
        let jixabcd_ = vset_lane_u8(d, jixabc__, 6);
        let lkjixabc_u8 = vreinterpret_u8_u64(lkjixabc);
        let avg1 = vhadd_u8(jixabcd_, lkjixabc_u8);
        let avg2 = vrhadd_u8(avg1, kjixabc_);
        let avg2_u64 = vreinterpret_u64_u8(avg2);
        let r3 = vreinterpret_u32_u8(avg2);
        let r2 = vreinterpret_u32_u64(vshr_n_u64::<8>(avg2_u64));
        let r1 = vreinterpret_u32_u64(vshr_n_u64::<16>(avg2_u64));
        let r0 = vreinterpret_u32_u64(vshr_n_u64::<24>(avg2_u64));
        vst1_lane_u32(dst.offset(0 * BPS as isize) as *mut u32, r0, 0);
        vst1_lane_u32(dst.offset(1 * BPS as isize) as *mut u32, r1, 0);
        vst1_lane_u32(dst.offset(2 * BPS as isize) as *mut u32, r2, 0);
        vst1_lane_u32(dst.offset(3 * BPS as isize) as *mut u32, r3, 0);
    }
}

#[cfg(target_feature = "neon")]
unsafe fn ld4_neon(dst: *mut u8, // Down-left
) {
    unsafe {
        // Note using the same shift trick as VE4() is slower here.
        let abcdefgh = vld1_u8(dst.offset(-(BPS as isize) + 0));
        let bcdefgh0 = vld1_u8(dst.offset(-(BPS as isize) + 1));
        let cdefgh00 = vld1_u8(dst.offset(-(BPS as isize) + 2));
        let cdefghh0 = vset_lane_u8(*dst.offset(-(BPS as isize) + 7), cdefgh00, 6);
        let avg1 = vhadd_u8(abcdefgh, cdefghh0);
        let avg2 = vrhadd_u8(avg1, bcdefgh0);
        let avg2_u64 = vreinterpret_u64_u8(avg2);
        let r0 = vreinterpret_u32_u8(avg2);
        let r1 = vreinterpret_u32_u64(vshr_n_u64::<8>(avg2_u64));
        let r2 = vreinterpret_u32_u64(vshr_n_u64::<16>(avg2_u64));
        let r3 = vreinterpret_u32_u64(vshr_n_u64::<24>(avg2_u64));
        vst1_lane_u32(dst.offset(0 * BPS as isize) as *mut u32, r0, 0);
        vst1_lane_u32(dst.offset(1 * BPS as isize) as *mut u32, r1, 0);
        vst1_lane_u32(dst.offset(2 * BPS as isize) as *mut u32, r2, 0);
        vst1_lane_u32(dst.offset(3 * BPS as isize) as *mut u32, r3, 0);
    }
}

//------------------------------------------------------------------------------
// Chroma

#[cfg(target_feature = "neon")]
unsafe fn ve8uv_neon(dst: *mut u8, // vertical
) {
    unsafe {
        let top = vld1_u8(dst.offset(-(BPS as isize)));
        for j in 0..8 {
            vst1_u8(dst.offset(j * BPS as isize), top);
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn he8uv_neon(mut dst: *mut u8, // horizontal
) {
    unsafe {
        for _ in 0..8 {
            let left = vld1_dup_u8(dst.offset(-1));
            vst1_u8(dst, left);
            dst = dst.offset(BPS as isize);
        }
    }
}

#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn dc8_neon(dst: *mut u8, do_top: c_int, do_left: c_int) {
    unsafe {
        let sum_top = if do_top != 0 {
            let a = vld1_u8(dst.offset(-(BPS as isize))); // top row
            if WEBP_AARCH64 {
                let p2 = vaddlv_u8(a);
                vdupq_n_u16(p2)
            } else {
                let p0 = vpaddl_u8(a); // cascading summation of the top
                let p1 = vpadd_u16(p0, p0);
                let p2 = vpadd_u16(p1, p1);
                vcombine_u16(p2, p2)
            }
        } else {
            vdupq_n_u16(0)
        };

        let sum_left = if do_left != 0 {
            let l0 = vld1_u8(dst.offset(0 * BPS as isize - 1));
            let l1 = vld1_u8(dst.offset(1 * BPS as isize - 1));
            let l2 = vld1_u8(dst.offset(2 * BPS as isize - 1));
            let l3 = vld1_u8(dst.offset(3 * BPS as isize - 1));
            let l4 = vld1_u8(dst.offset(4 * BPS as isize - 1));
            let l5 = vld1_u8(dst.offset(5 * BPS as isize - 1));
            let l6 = vld1_u8(dst.offset(6 * BPS as isize - 1));
            let l7 = vld1_u8(dst.offset(7 * BPS as isize - 1));
            let s0 = vaddl_u8(l0, l1);
            let s1 = vaddl_u8(l2, l3);
            let s2 = vaddl_u8(l4, l5);
            let s3 = vaddl_u8(l6, l7);
            let s01 = vaddq_u16(s0, s1);
            let s23 = vaddq_u16(s2, s3);
            vaddq_u16(s01, s23)
        } else {
            vdupq_n_u16(0)
        };

        let dc0 = if do_top != 0 && do_left != 0 {
            let sum = vaddq_u16(sum_left, sum_top);
            vrshrn_n_u16::<4>(sum)
        } else if do_top != 0 {
            vrshrn_n_u16::<3>(sum_top)
        } else if do_left != 0 {
            vrshrn_n_u16::<3>(sum_left)
        } else {
            vdup_n_u8(0x80)
        };

        let dc = vdup_lane_u8(dc0, 0);
        for i in 0..8 {
            vst1_u32(dst.offset(i * BPS as isize) as *mut u32, vreinterpret_u32_u8(dc));
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn dc8uv_neon(dst: *mut u8) {
    unsafe {
        dc8_neon(dst, 1, 1);
    }
}

#[cfg(target_feature = "neon")]
unsafe fn dc8uv_no_top_neon(dst: *mut u8) {
    unsafe {
        dc8_neon(dst, 0, 1);
    }
}

#[cfg(target_feature = "neon")]
unsafe fn dc8uv_no_left_neon(dst: *mut u8) {
    unsafe {
        dc8_neon(dst, 1, 0);
    }
}

#[cfg(target_feature = "neon")]
unsafe fn dc8uv_no_top_left_neon(dst: *mut u8) {
    unsafe {
        dc8_neon(dst, 0, 0);
    }
}

#[cfg(target_feature = "neon")]
unsafe fn tm8uv_neon(dst: *mut u8) {
    unsafe {
        true_motion_neon(dst, 8);
    }
}

//------------------------------------------------------------------------------
// 16x16

#[cfg(target_feature = "neon")]
unsafe fn ve16_neon(dst: *mut u8, // vertical
) {
    unsafe {
        let top = vld1q_u8(dst.offset(-(BPS as isize)));
        for j in 0..16 {
            vst1q_u8(dst.offset(j * BPS as isize), top);
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn he16_neon(mut dst: *mut u8, // horizontal
) {
    unsafe {
        for _ in 0..16 {
            let left = vld1q_dup_u8(dst.offset(-1));
            vst1q_u8(dst, left);
            dst = dst.offset(BPS as isize);
        }
    }
}

#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn dc16_neon(dst: *mut u8, do_top: c_int, do_left: c_int) {
    unsafe {
        let sum_top = if do_top != 0 {
            let a = vld1q_u8(dst.offset(-(BPS as isize))); // top row
            if WEBP_AARCH64 {
                let p3 = vaddlvq_u8(a);
                vdupq_n_u16(p3)
            } else {
                let p0 = vpaddlq_u8(a); // cascading summation of the top
                let p1 = vadd_u16(vget_low_u16(p0), vget_high_u16(p0));
                let p2 = vpadd_u16(p1, p1);
                let p3 = vpadd_u16(p2, p2);
                vcombine_u16(p3, p3)
            }
        } else {
            vdupq_n_u16(0)
        };

        let sum_left = if do_left != 0 {
            let mut sum_left = vdupq_n_u16(0);
            for i in (0..16).step_by(8) {
                let l0 = vld1_u8(dst.offset((i + 0) * BPS as isize - 1));
                let l1 = vld1_u8(dst.offset((i + 1) * BPS as isize - 1));
                let l2 = vld1_u8(dst.offset((i + 2) * BPS as isize - 1));
                let l3 = vld1_u8(dst.offset((i + 3) * BPS as isize - 1));
                let l4 = vld1_u8(dst.offset((i + 4) * BPS as isize - 1));
                let l5 = vld1_u8(dst.offset((i + 5) * BPS as isize - 1));
                let l6 = vld1_u8(dst.offset((i + 6) * BPS as isize - 1));
                let l7 = vld1_u8(dst.offset((i + 7) * BPS as isize - 1));
                let s0 = vaddl_u8(l0, l1);
                let s1 = vaddl_u8(l2, l3);
                let s2 = vaddl_u8(l4, l5);
                let s3 = vaddl_u8(l6, l7);
                let s01 = vaddq_u16(s0, s1);
                let s23 = vaddq_u16(s2, s3);
                let sum = vaddq_u16(s01, s23);
                sum_left = vaddq_u16(sum_left, sum);
            }
            sum_left
        } else {
            vdupq_n_u16(0)
        };

        let dc0 = if do_top != 0 && do_left != 0 {
            let sum = vaddq_u16(sum_left, sum_top);
            vrshrn_n_u16::<5>(sum)
        } else if do_top != 0 {
            vrshrn_n_u16::<4>(sum_top)
        } else if do_left != 0 {
            vrshrn_n_u16::<4>(sum_left)
        } else {
            vdup_n_u8(0x80)
        };

        let dc = vdupq_lane_u8(dc0, 0);
        for i in 0..16 {
            vst1q_u8(dst.offset(i * BPS as isize), dc);
        }
    }
}

#[cfg(target_feature = "neon")]
unsafe fn dc16_top_left_neon(dst: *mut u8) {
    unsafe {
        dc16_neon(dst, 1, 1);
    }
}

#[cfg(target_feature = "neon")]
unsafe fn dc16_no_top_neon(dst: *mut u8) {
    unsafe {
        dc16_neon(dst, 0, 1);
    }
}

#[cfg(target_feature = "neon")]
unsafe fn dc16_no_left_neon(dst: *mut u8) {
    unsafe {
        dc16_neon(dst, 1, 0);
    }
}

#[cfg(target_feature = "neon")]
unsafe fn dc16_no_top_left_neon(dst: *mut u8) {
    unsafe {
        dc16_neon(dst, 0, 0);
    }
}

#[cfg(target_feature = "neon")]
unsafe fn tm16_neon(mut dst: *mut u8) {
    unsafe {
        let tl = vld1_dup_u8(dst.offset(-(BPS as isize) - 1)); // top-left pixel 'A[-1]'
        let t = vld1q_u8(dst.offset(-(BPS as isize))); // top row 'A[0..15]'
                                                       // A[c] - A[-1]
        let d_lo = vsubl_u8(vget_low_u8(t), tl);
        let d_hi = vsubl_u8(vget_high_u8(t), tl);
        for _ in (0..16).step_by(4) {
            // left edge
            let l0 = vld1_dup_u8(dst.offset(0 * BPS as isize - 1));
            let l1 = vld1_dup_u8(dst.offset(1 * BPS as isize - 1));
            let l2 = vld1_dup_u8(dst.offset(2 * BPS as isize - 1));
            let l3 = vld1_dup_u8(dst.offset(3 * BPS as isize - 1));
            // L[r] + A[c] - A[-1]
            let r0_lo = vreinterpretq_s16_u16(vaddw_u8(d_lo, l0));
            let r1_lo = vreinterpretq_s16_u16(vaddw_u8(d_lo, l1));
            let r2_lo = vreinterpretq_s16_u16(vaddw_u8(d_lo, l2));
            let r3_lo = vreinterpretq_s16_u16(vaddw_u8(d_lo, l3));
            let r0_hi = vreinterpretq_s16_u16(vaddw_u8(d_hi, l0));
            let r1_hi = vreinterpretq_s16_u16(vaddw_u8(d_hi, l1));
            let r2_hi = vreinterpretq_s16_u16(vaddw_u8(d_hi, l2));
            let r3_hi = vreinterpretq_s16_u16(vaddw_u8(d_hi, l3));
            // Saturate and store the result.
            let row0 = vcombine_u8(vqmovun_s16(r0_lo), vqmovun_s16(r0_hi));
            let row1 = vcombine_u8(vqmovun_s16(r1_lo), vqmovun_s16(r1_hi));
            let row2 = vcombine_u8(vqmovun_s16(r2_lo), vqmovun_s16(r2_hi));
            let row3 = vcombine_u8(vqmovun_s16(r3_lo), vqmovun_s16(r3_hi));
            vst1q_u8(dst.offset(0 * BPS as isize), row0);
            vst1q_u8(dst.offset(1 * BPS as isize), row1);
            vst1q_u8(dst.offset(2 * BPS as isize), row2);
            vst1q_u8(dst.offset(3 * BPS as isize), row3);
            dst = dst.offset(4 * BPS as isize);
        }
    }
}

//------------------------------------------------------------------------------
// Entry point

#[cfg(target_feature = "neon")]
pub unsafe fn VP8DspInitNEON() {
    unsafe {
        VP8Transform = Some(transform_two_neon);
        VP8TransformAC3 = Some(transform_ac3_neon);
        VP8TransformDC = Some(transform_dc_neon);
        VP8TransformWHT = Some(transform_wht_neon);

        VP8VFilter16 = Some(vfilter16_neon);
        VP8VFilter16i = Some(vfilter16i_neon);
        VP8HFilter16 = Some(hfilter16_neon);
        VP8HFilter16i = Some(hfilter16i_neon);
        VP8VFilter8 = Some(vfilter8_neon);
        VP8VFilter8i = Some(vfilter8i_neon);
        VP8HFilter8 = Some(hfilter8_neon);
        VP8HFilter8i = Some(hfilter8i_neon);

        VP8SimpleVFilter16 = Some(simple_vfilter16_neon);
        VP8SimpleHFilter16 = Some(simple_hfilter16_neon);
        VP8SimpleVFilter16i = Some(simple_vfilter16i_neon);
        VP8SimpleHFilter16i = Some(simple_hfilter16i_neon);

        VP8PredLuma4[0] = Some(dc4_neon);
        VP8PredLuma4[1] = Some(tm4_neon);
        VP8PredLuma4[2] = Some(ve4_neon);
        VP8PredLuma4[4] = Some(rd4_neon);
        VP8PredLuma4[6] = Some(ld4_neon);

        VP8PredLuma16[0] = Some(dc16_top_left_neon);
        VP8PredLuma16[1] = Some(tm16_neon);
        VP8PredLuma16[2] = Some(ve16_neon);
        VP8PredLuma16[3] = Some(he16_neon);
        VP8PredLuma16[4] = Some(dc16_no_top_neon);
        VP8PredLuma16[5] = Some(dc16_no_left_neon);
        VP8PredLuma16[6] = Some(dc16_no_top_left_neon);

        VP8PredChroma8[0] = Some(dc8uv_neon);
        VP8PredChroma8[1] = Some(tm8uv_neon);
        VP8PredChroma8[2] = Some(ve8uv_neon);
        VP8PredChroma8[3] = Some(he8uv_neon);
        VP8PredChroma8[4] = Some(dc8uv_no_top_neon);
        VP8PredChroma8[5] = Some(dc8uv_no_left_neon);
        VP8PredChroma8[6] = Some(dc8uv_no_top_left_neon);
    }
}

#[cfg(not(target_feature = "neon"))]
pub unsafe fn VP8DspInitNEON() {}
