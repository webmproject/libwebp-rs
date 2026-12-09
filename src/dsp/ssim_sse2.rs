// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE2 version of distortion calculation

#[cfg(not(feature = "webp_disable_stats"))]
use crate::dsp::VP8AccumulateSSE;
#[cfg(not(feature = "webp_reduce_size"))]
use crate::dsp::VP8SSIMGet;
use crate::dsp::{VP8DistoStats, VP8SSIMFromStats, VP8_SSIM_KERNEL};
use libc::{c_double, c_int, ptrdiff_t};
#[cfg(target_feature = "sse2")]
use std::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_add_epi32, _mm_cvtsi128_si32, _mm_loadl_epi64, _mm_loadu_si128,
    _mm_madd_epi16, _mm_mullo_epi16, _mm_or_si128, _mm_set1_epi16, _mm_setzero_si128,
    _mm_srli_si128, _mm_storeu_si128, _mm_subs_epu8, _mm_unpackhi_epi8, _mm_unpacklo_epi8,
};

/// Helper function
#[inline(always)]
#[cfg(all(target_feature = "sse2", not(feature = "webp_disable_stats")))]
unsafe fn subtract_and_square_sse2(a: __m128i, b: __m128i) -> __m128i {
    unsafe {
        // take abs(a-b) in 8b
        let a_b = _mm_subs_epu8(a, b);
        let b_a = _mm_subs_epu8(b, a);
        let abs_a_b = _mm_or_si128(a_b, b_a);
        // zero-extend to 16b
        let zero = _mm_setzero_si128();
        let c0 = _mm_unpacklo_epi8(abs_a_b, zero);
        let c1 = _mm_unpackhi_epi8(abs_a_b, zero);
        // multiply with self
        let sum1 = _mm_madd_epi16(c0, c0);
        let sum2 = _mm_madd_epi16(c1, c1);
        _mm_add_epi32(sum1, sum2)
    }
}

//------------------------------------------------------------------------------
// SSIM / PSNR entry point

#[cfg(all(target_feature = "sse2", not(feature = "webp_disable_stats")))]
unsafe fn accumulate_sse_sse2(src1: *const u8, src2: *const u8, len: c_int) -> u32 {
    unsafe {
        let mut i = 0;
        let mut sse2 = 0u32;
        if len >= 16 {
            let limit = len - 32;
            let mut tmp = [0 as c_int; 4];
            let mut sum = _mm_setzero_si128();
            let mut a0 = _mm_loadu_si128(src1.add(i).cast());
            let mut b0 = _mm_loadu_si128(src2.add(i).cast());
            i += 16;
            while i as c_int <= limit {
                let a1 = _mm_loadu_si128(src1.add(i).cast());
                let b1 = _mm_loadu_si128(src2.add(i).cast());
                i += 16;
                let sum1 = subtract_and_square_sse2(a0, b0);
                sum = _mm_add_epi32(sum, sum1);
                a0 = _mm_loadu_si128(src1.add(i).cast());
                b0 = _mm_loadu_si128(src2.add(i).cast());
                i += 16;
                let sum2 = subtract_and_square_sse2(a1, b1);
                sum = _mm_add_epi32(sum, sum2);
            }
            let sum1 = subtract_and_square_sse2(a0, b0);
            sum = _mm_add_epi32(sum, sum1);
            _mm_storeu_si128(tmp.as_mut_ptr().cast(), sum);
            sse2 += (tmp[3] + tmp[2] + tmp[1] + tmp[0]) as u32;
        }

        while (i as c_int) < len {
            let diff = *src1.add(i) as c_int - *src2.add(i) as c_int;
            sse2 += (diff * diff) as u32;
            i += 1;
        }
        sse2
    }
}

#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
unsafe fn horizontal_add_16b_sse2(m: *const __m128i) -> u32 {
    unsafe {
        let mut tmp = [0u16; 8];
        let a = _mm_srli_si128(*m, 8);
        let b = _mm_add_epi16(*m, a);
        _mm_storeu_si128(tmp.as_mut_ptr().cast(), b);
        tmp[3] as u32 + tmp[2] as u32 + tmp[1] as u32 + tmp[0] as u32
    }
}

#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
unsafe fn horizontal_add_32b_sse2(m: *const __m128i) -> u32 {
    unsafe {
        let a = _mm_srli_si128(*m, 8);
        let b = _mm_add_epi32(*m, a);
        let c = _mm_add_epi32(b, _mm_srli_si128(b, 4));
        _mm_cvtsi128_si32(c) as u32
    }
}

#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
const WEIGHT: [u16; 8] = [1, 2, 3, 4, 3, 2, 1, 0];

#[inline(always)]
#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
unsafe fn accumulate_row(
    src1: &mut *const u8,
    src2: &mut *const u8,
    stride1: ptrdiff_t,
    stride2: ptrdiff_t,
    wx: __m128i,
    xm: &mut __m128i,
    ym: &mut __m128i,
    xxm: &mut __m128i,
    xym: &mut __m128i,
    yym: &mut __m128i,
    weight: i16,
) {
    unsafe {
        /* compute row weight (wx * wy) */
        let wy = _mm_set1_epi16(weight);
        let w = _mm_mullo_epi16(wx, wy);
        /* process 8 bytes at a time (7 bytes, actually) */
        let a0 = _mm_loadl_epi64(src1.cast());
        let b0 = _mm_loadl_epi64(src2.cast());
        /* convert to 16b and multiply by weight */
        let zero = _mm_setzero_si128();
        let a1 = _mm_unpacklo_epi8(a0, zero);
        let b1 = _mm_unpacklo_epi8(b0, zero);
        let wa1 = _mm_mullo_epi16(a1, w);
        let wb1 = _mm_mullo_epi16(b1, w);
        /* accumulate */
        *xm = _mm_add_epi16(*xm, wa1);
        *ym = _mm_add_epi16(*ym, wb1);
        *xxm = _mm_add_epi32(*xxm, _mm_madd_epi16(a1, wa1));
        *xym = _mm_add_epi32(*xym, _mm_madd_epi16(a1, wb1));
        *yym = _mm_add_epi32(*yym, _mm_madd_epi16(b1, wb1));
        *src1 = (*src1).offset(stride1);
        *src2 = (*src2).offset(stride2);
    }
}

#[cfg(all(target_feature = "sse2", not(feature = "webp_reduce_size")))]
unsafe fn ssim_get_sse2(
    mut src1: *const u8,
    stride1: ptrdiff_t,
    mut src2: *const u8,
    stride2: ptrdiff_t,
) -> c_double {
    unsafe {
        let zero = _mm_setzero_si128();
        // 16b accums
        let mut xm = zero;
        let mut ym = zero;
        // 32b accum
        let mut xxm = zero;
        let mut yym = zero;
        let mut xym = zero;
        let wx = _mm_loadu_si128(WEIGHT.as_ptr().cast());
        debug_assert!(2 * VP8_SSIM_KERNEL + 1 == 7);
        accumulate_row(
            &mut src1, &mut src2, stride1, stride2, wx, &mut xm, &mut ym, &mut xxm, &mut xym,
            &mut yym, 1,
        );
        accumulate_row(
            &mut src1, &mut src2, stride1, stride2, wx, &mut xm, &mut ym, &mut xxm, &mut xym,
            &mut yym, 2,
        );
        accumulate_row(
            &mut src1, &mut src2, stride1, stride2, wx, &mut xm, &mut ym, &mut xxm, &mut xym,
            &mut yym, 3,
        );
        accumulate_row(
            &mut src1, &mut src2, stride1, stride2, wx, &mut xm, &mut ym, &mut xxm, &mut xym,
            &mut yym, 4,
        );
        accumulate_row(
            &mut src1, &mut src2, stride1, stride2, wx, &mut xm, &mut ym, &mut xxm, &mut xym,
            &mut yym, 3,
        );
        accumulate_row(
            &mut src1, &mut src2, stride1, stride2, wx, &mut xm, &mut ym, &mut xxm, &mut xym,
            &mut yym, 2,
        );
        accumulate_row(
            &mut src1, &mut src2, stride1, stride2, wx, &mut xm, &mut ym, &mut xxm, &mut xym,
            &mut yym, 1,
        );
        let stats = VP8DistoStats {
            w: 0,
            xm: horizontal_add_16b_sse2(&xm),
            ym: horizontal_add_16b_sse2(&ym),
            xxm: horizontal_add_32b_sse2(&xxm),
            xym: horizontal_add_32b_sse2(&xym),
            yym: horizontal_add_32b_sse2(&yym),
        };
        VP8SSIMFromStats(&stats)
    }
}

#[cfg(target_feature = "sse2")]
pub unsafe fn VP8SSIMDspInitSSE2() {
    unsafe {
        if cfg!(not(feature = "webp_disable_stats")) {
            VP8AccumulateSSE = Some(accumulate_sse_sse2);
        }
        if cfg!(not(feature = "webp_reduce_size")) {
            VP8SSIMGet = Some(ssim_get_sse2);
        }
    }
}

#[cfg(not(target_feature = "sse2"))]
pub unsafe fn VP8SSIMDspInitSSE2() {}

// This test module is added as a part of the Rust port.
#[cfg(test)]
#[cfg(target_feature = "sse2")]
mod tests {
    use super::*;
    use googletest::prelude::*;

    fn generate_random_data(seed: u64, len: usize) -> Vec<u8> {
        let mut rng = seed;
        let mut data = Vec::with_capacity(len);
        for _ in 0..len {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            data.push((rng >> 33) as u8);
        }
        data
    }

    #[cfg(not(feature = "webp_disable_stats"))]
    #[gtest]
    fn test_accumulate_sse_sse2() -> Result<()> {
        let len = 255;
        let src1 = generate_random_data(1, len as usize);
        let src2 = generate_random_data(2, len as usize);

        unsafe {
            let result = accumulate_sse_sse2(src1.as_ptr(), src2.as_ptr(), len);
            verify_that!(result, eq(2753075))?;
        }
        Ok(())
    }

    #[cfg(not(feature = "webp_reduce_size"))]
    #[gtest]
    fn test_ssim_get_sse2() -> Result<()> {
        let stride = 32;
        let height = 16;
        let len = stride * height;
        let src1 = generate_random_data(3, len as usize);
        let src2 = generate_random_data(4, len as usize);

        unsafe {
            let result = ssim_get_sse2(
                src1.as_ptr(),
                stride as ptrdiff_t,
                src2.as_ptr(),
                stride as ptrdiff_t,
            );
            verify_that!(result, eq(0.004693767705697217))?;
        }
        Ok(())
    }
}
