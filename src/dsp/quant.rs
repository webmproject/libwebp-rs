// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
// TODO: b/425837989 - This is only used in enc/quant_enc.rs, so we could move this file to enc/
use crate::dsp::BPS;
use libc::c_int;
use std::ptr;

#[cfg(target_feature = "neon")]
#[inline(always)]
pub fn is_flat(mut levels: *const i16, num_blocks: c_int, thresh: c_int) -> bool {
    #[cfg(target_arch = "aarch64")]
    use core::arch::aarch64::*;
    #[cfg(target_arch = "arm")]
    use core::arch::arm::*;

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn horizontal_add_uint32x4(a: uint32x4_t) -> u32 {
        return unsafe { vaddvq_u32(a) };
    }

    #[cfg(target_arch = "arm")]
    fn horizontal_add_uint32x4(a: uint32x4_t) -> u32 {
        unsafe {
            let b: uint64x2_t = vpaddlq_u32(a);
            let c: uint32x2_t = vadd_u32(
                vreinterpret_u32_u64(vget_low_u64(b)),
                vreinterpret_u32_u64(vget_high_u64(b)),
            );
            return vget_lane_u32(c, 0);
        }
    }

    unsafe {
        let tst_ones: int16x8_t = vdupq_n_s16(-1);
        let mut sum: uint32x4_t = vdupq_n_u32(0);

        for i in 0..num_blocks {
            // Set DC to zero.
            let a_0: int16x8_t = vsetq_lane_s16(0, vld1q_s16(levels), 0);
            let a_1: int16x8_t = vld1q_s16(levels.add(8));

            let b_0: uint16x8_t = vshrq_n_u16(vtstq_s16(a_0, tst_ones), 15);
            let b_1: uint16x8_t = vshrq_n_u16(vtstq_s16(a_1, tst_ones), 15);

            sum = vpadalq_u16(sum, b_0);
            sum = vpadalq_u16(sum, b_1);

            levels = levels.add(16);
        }
        return thresh >= horizontal_add_uint32x4(sum) as c_int;
    }
}

#[cfg(not(target_feature = "neon"))]
#[inline(always)]
pub fn is_flat(mut levels: *const i16, num_blocks: c_int, thresh: c_int) -> bool {
    let mut score = 0;
    for b in 0..num_blocks {
        // TODO(skal): refine positional scoring?
        for i in 1..16 {
            // omit DC, we're only interested in AC
            if unsafe { *levels.add(i) } != 0 {
                score += 1;
            }
            if score > thresh {
                return false;
            }
        }
        levels = unsafe { levels.add(16) };
    }
    return true;
}

#[inline(always)]
pub fn is_flat_source_16(mut src: *const u8) -> bool {
    unsafe {
        let mut v = *src as u32 * 0x01010101u32;
        for i in 0..16 {
            if (libc::memcmp(src.add(0).cast(), ptr::from_mut(&mut v).cast(), 4) != 0
                || libc::memcmp(src.add(4).cast(), ptr::from_mut(&mut v).cast(), 4) != 0
                || libc::memcmp(src.add(8).cast(), ptr::from_mut(&mut v).cast(), 4) != 0
                || libc::memcmp(src.add(12).cast(), ptr::from_mut(&mut v).cast(), 4) != 0)
            {
                return false;
            }
            src = src.add(BPS as usize);
        }
    }
    true
}
