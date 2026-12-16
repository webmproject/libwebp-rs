// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
// TODO: b/425837989 - This is only used in enc/quant_enc.rs, so we could move this file to enc/
use crate::dsp::BPS;
use libc::c_int;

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
    unsafe {
        #[cfg(target_feature = "sse2")]
        {
            #[cfg(target_arch = "x86")]
            use core::arch::x86::*;
            #[cfg(target_arch = "x86_64")]
            use core::arch::x86_64::*;

            if num_blocks <= 0 {
                return true;
            }
            let zero = _mm_setzero_si128();
            // Exclude DC (lane 0) and count non-zero AC coefficients (lanes 1..15).
            let ac_ones = _mm_set_epi8(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0);
            let mut sum = zero;
            for _ in 0..num_blocks {
                let a0 = _mm_loadu_si128(levels as *const __m128i);
                let a1 = _mm_loadu_si128(levels.add(8) as *const __m128i);
                let eq0 = _mm_cmpeq_epi16(a0, zero);
                let eq1 = _mm_cmpeq_epi16(a1, zero);
                let eq = _mm_packs_epi16(eq0, eq1);
                let nz = _mm_andnot_si128(eq, ac_ones);
                sum = _mm_add_epi32(sum, _mm_sad_epu8(nz, zero));
                levels = levels.add(16);
            }
            let hi = _mm_unpackhi_epi64(sum, sum);
            let score = _mm_cvtsi128_si32(_mm_add_epi32(sum, hi));
            score <= thresh
        }
        #[cfg(not(target_feature = "sse2"))]
        {
            let mut score = 0;
            for _ in 0..num_blocks {
                // TODO(skal): refine positional scoring?
                for i in 1..16 {
                    // omit DC, we're only interested in AC
                    if *levels.add(i) != 0 {
                        score += 1;
                    }
                    if score > thresh {
                        return false;
                    }
                }
                levels = levels.add(16);
            }
            true
        }
    }
}

#[inline(always)]
pub fn is_flat_source_16(mut src: *const u8) -> bool {
    unsafe {
        #[cfg(target_feature = "sse2")]
        {
            #[cfg(target_arch = "x86")]
            use core::arch::x86::*;
            #[cfg(target_arch = "x86_64")]
            use core::arch::x86_64::*;

            let v = _mm_set1_epi8(*src as i8);
            for _ in 0..16 {
                let row = _mm_loadu_si128(src as *const __m128i);
                if _mm_movemask_epi8(_mm_cmpeq_epi8(row, v)) != 0xffff {
                    return false;
                }
                src = src.add(BPS as usize);
            }
        }
        #[cfg(not(target_feature = "sse2"))]
        {
            let mut v = *src as u32 * 0x01010101u32;
            for _ in 0..16 {
                if libc::memcmp(src.add(0).cast(), std::ptr::from_mut(&mut v).cast(), 4) != 0
                    || libc::memcmp(src.add(4).cast(), std::ptr::from_mut(&mut v).cast(), 4) != 0
                    || libc::memcmp(src.add(8).cast(), std::ptr::from_mut(&mut v).cast(), 4) != 0
                    || libc::memcmp(src.add(12).cast(), std::ptr::from_mut(&mut v).cast(), 4) != 0
                {
                    return false;
                }
                src = src.add(BPS as usize);
            }
        }
    }
    true
}
