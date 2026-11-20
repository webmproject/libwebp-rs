// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//!  NEON common code.

#![allow(edition_2024_expr_fragment_specifier)]

use crate::dsp::WEBP_AARCH64;
#[cfg(target_feature = "neon")]
use std::arch::aarch64::{
    int16x8_t, int16x8x2_t, int16x8x3_t, int16x8x4_t, int32x4x4_t, uint64x2x2_t, uint8x16_t,
    vcombine_u64, vget_high_u64, vget_low_u64, vreinterpretq_s32_u64, vreinterpretq_u16_u8,
    vreinterpretq_u64_s32, vst1q_u16, vst1q_u8, vtrnq_s32,
};

/// Right now, some intrinsics functions seem slower, so we disable them
/// everywhere except newer clang/gcc or aarch64 where the inline assembly is
/// incompatible.
/// use intrinsics when possible
pub const WEBP_USE_INTRINSICS: bool = WEBP_AARCH64;

#[macro_export]
#[cfg(target_feature = "neon")]
macro_rules! init_vector2 {
    ($v:expr, $a:expr, $b:expr) => {
        $v.0 = $a;
        $v.1 = $b;
    };
}

#[macro_export]
#[cfg(target_feature = "neon")]
macro_rules! init_vector3 {
    ($v:expr, $a:expr, $b:expr, $c:expr) => {
        $v.0 = $a;
        $v.1 = $b;
        $v.2 = $c;
    };
}

#[macro_export]
#[cfg(target_feature = "neon")]
macro_rules! init_vector4 {
    ($v:expr, $a:expr, $b:expr, $c:expr, $d:expr) => {
        $v.0 = $a;
        $v.1 = $b;
        $v.2 = $c;
        $v.3 = $d;
    };
}

#[cfg(target_feature = "neon")]
#[inline(always)]
pub unsafe fn transpose_4x4_neon(rows: int32x4x4_t) -> int32x4x4_t {
    unsafe {
        let mut row01 = uint64x2x2_t(vreinterpretq_u64_s32(rows.0), vreinterpretq_u64_s32(rows.1));
        let mut row23 = uint64x2x2_t(vreinterpretq_u64_s32(rows.2), vreinterpretq_u64_s32(rows.3));

        // Transpose 64-bit values (there's no vswp equivalent)
        {
            let row0h = vget_high_u64(row01.0);
            let row2l = vget_low_u64(row23.0);
            let row1h = vget_high_u64(row01.1);
            let row3l = vget_low_u64(row23.1);
            row01.0 = vcombine_u64(vget_low_u64(row01.0), row2l);
            row23.0 = vcombine_u64(row0h, vget_high_u64(row23.0));
            row01.1 = vcombine_u64(vget_low_u64(row01.1), row3l);
            row23.1 = vcombine_u64(row1h, vget_high_u64(row23.1));
        }

        let out01 = vtrnq_s32(vreinterpretq_s32_u64(row01.0), vreinterpretq_s32_u64(row01.1));
        let out23 = vtrnq_s32(vreinterpretq_s32_u64(row23.0), vreinterpretq_s32_u64(row23.1));

        int32x4x4_t(out01.0, out01.1, out23.0, out23.1)
    }
}

/// Useful debug function.
#[cfg(all(target_feature = "neon", test))]
#[allow(unused)]
pub unsafe fn print_reg(reg: uint8x16_t, name: &str, size: usize) {
    unsafe {
        print!("{} \t[{}]: 0x", name, size);
        if size == 8 {
            let mut tmp = [0u8; 16];
            vst1q_u8(tmp.as_mut_ptr(), reg);
            for i in 0..8 {
                print!("{:02x} ", tmp[i]);
            }
        } else if size == 16 {
            let mut tmp16 = [0u16; 8];
            vst1q_u16(tmp16.as_mut_ptr(), vreinterpretq_u16_u8(reg));
            for i in 0..4 {
                print!("{:04x} ", tmp16[i]);
            }
        }
        println!();
    }
}

#[cfg(test)]
#[cfg(target_feature = "neon")]
mod tests {
    use super::*;
    use std::arch::aarch64::{vld1q_s32, vst1q_s32};

    #[test]
    fn test_transpose_4x4_neon() {
        unsafe {
            let data: [i32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
            let row0 = vld1q_s32(data.as_ptr().add(0));
            let row1 = vld1q_s32(data.as_ptr().add(4));
            let row2 = vld1q_s32(data.as_ptr().add(8));
            let row3 = vld1q_s32(data.as_ptr().add(12));

            let input = int32x4x4_t(row0, row1, row2, row3);
            let output = transpose_4x4_neon(input);

            let mut out0 = [0i32; 4];
            let mut out1 = [0i32; 4];
            let mut out2 = [0i32; 4];
            let mut out3 = [0i32; 4];
            vst1q_s32(out0.as_mut_ptr(), output.0);
            vst1q_s32(out1.as_mut_ptr(), output.1);
            vst1q_s32(out2.as_mut_ptr(), output.2);
            vst1q_s32(out3.as_mut_ptr(), output.3);

            assert_eq!(out0, [0, 4, 8, 12]);
            assert_eq!(out1, [1, 5, 9, 13]);
            assert_eq!(out2, [2, 6, 10, 14]);
            assert_eq!(out3, [3, 7, 11, 15]);
        }
    }
}
