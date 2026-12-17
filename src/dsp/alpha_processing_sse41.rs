// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Utilities for processing transparent channel, SSE4.1 variant.

use crate::dsp::{WebPExtractAlpha, WebPInitAlphaProcessing};
use libc::c_int;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, _mm_and_si128, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_or_si128,
    _mm_set1_epi32, _mm_set_epi8, _mm_shuffle_epi8, _mm_storeu_si128,
};

//------------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
unsafe fn extract_alpha_sse41(
    mut argb: *const u8, /* WEBP_RESTRICT */
    argb_stride: c_int,
    width: c_int,
    height: c_int,
    mut alpha: *mut u8, /* WEBP_RESTRICT */
    alpha_stride: c_int,
) -> c_int {
    unsafe {
        // alpha_and stores an 'and' operation of all the alpha[] values. The final
        // value is not 0xff if any of the alpha[] is not equal to 0xff.
        let mut alpha_and = 0xffu32;
        let all_0xff = _mm_set1_epi32(!0);
        let mut all_alphas = all_0xff;

        // We must be able to access 3 extra bytes after the last written byte
        // 'src[4 * width - 4]', because we don't know if alpha is the first or the
        // last byte of the quadruplet.
        let limit = (width - 1) & !15;
        let k_cst_alpha0 =
            _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 12, 8, 4, 0);
        let k_cst_alpha1 =
            _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 12, 8, 4, 0, -1, -1, -1, -1);
        let k_cst_alpha2 =
            _mm_set_epi8(-1, -1, -1, -1, 12, 8, 4, 0, -1, -1, -1, -1, -1, -1, -1, -1);
        let k_cst_alpha3 =
            _mm_set_epi8(12, 8, 4, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);

        for j in 0..height {
            let mut src = argb as *const __m128i;
            let mut i = 0;
            while i < limit {
                // load 64 argb bytes
                let a0 = _mm_loadu_si128(src.add(0));
                let a1 = _mm_loadu_si128(src.add(1));
                let a2 = _mm_loadu_si128(src.add(2));
                let a3 = _mm_loadu_si128(src.add(3));
                let b0 = _mm_shuffle_epi8(a0, k_cst_alpha0);
                let b1 = _mm_shuffle_epi8(a1, k_cst_alpha1);
                let b2 = _mm_shuffle_epi8(a2, k_cst_alpha2);
                let b3 = _mm_shuffle_epi8(a3, k_cst_alpha3);
                let c0 = _mm_or_si128(b0, b1);
                let c1 = _mm_or_si128(b2, b3);
                let d0 = _mm_or_si128(c0, c1);
                // store
                _mm_storeu_si128(alpha.add(i as usize) as *mut __m128i, d0);
                // accumulate sixteen alpha 'and' in parallel
                all_alphas = _mm_and_si128(all_alphas, d0);
                src = src.add(4);
                i += 16;
            }
            while i < width {
                let alpha_value = *argb.add((4 * i) as usize) as u32;
                *alpha.add(i as usize) = alpha_value as u8;
                alpha_and &= alpha_value;
                i += 1;
            }
            argb = argb.offset(argb_stride as isize);
            alpha = alpha.offset(alpha_stride as isize);
        }
        // Combine the sixteen alpha 'and' into an 8-bit mask.
        alpha_and |= 0xff00; // pretend the upper bits [8..15] were tested ok.
        alpha_and &= _mm_movemask_epi8(_mm_cmpeq_epi8(all_alphas, all_0xff)) as u32;
        (alpha_and == 0xffff) as c_int
    }
}

//------------------------------------------------------------------------------
// Entry point

#[cfg(target_arch = "x86_64")]
pub unsafe fn WebPInitAlphaProcessingSSE41() {
    unsafe {
        WebPExtractAlpha = Some(extract_alpha_sse41);
    }
}

// We only use SSE4.1 on x86_64.
#[cfg(not(target_arch = "x86_64"))]
pub fn WebPInitAlphaProcessingSSE41() {}

// This test module is added as a part of the Rust port.
#[cfg(test)]
#[cfg(target_arch = "x86_64")]
mod tests {
    use super::*;
    use crate::dsp::WebPExtractAlpha;
    use googletest::prelude::*;

    #[gtest]
    fn test_extract_alpha_sse41_all_opaque() -> Result<()> {
        let width = 32;
        let height = 2;
        let argb_stride = width * 4;
        let alpha_stride = width;
        let mut argb = vec![0u8; (height * argb_stride) as usize];
        let mut alpha = vec![0u8; (height * alpha_stride) as usize];

        for i in 0..width * height {
            argb[(i * 4) as usize] = 0xff;
            argb[(i * 4 + 1) as usize] = 100;
            argb[(i * 4 + 2) as usize] = 100;
            argb[(i * 4 + 3) as usize] = 100;
        }

        let is_opaque = unsafe {
            extract_alpha_sse41(
                argb.as_ptr(),
                argb_stride,
                width,
                height,
                alpha.as_mut_ptr(),
                alpha_stride,
            )
        };

        verify_eq!(is_opaque, 1)?;
        for i in 0..width * height {
            verify_eq!(alpha[i as usize], 0xff)?;
        }

        Ok(())
    }

    #[gtest]
    fn test_extract_alpha_sse41_some_transparent() -> Result<()> {
        let width = 17;
        let height = 1;
        let argb_stride = width * 4;
        let alpha_stride = width;
        let mut argb = vec![0u8; (height * argb_stride) as usize];
        let mut alpha = vec![0u8; (height * alpha_stride) as usize];

        for i in 0..width {
            argb[(i * 4) as usize] = if i % 2 == 0 { 0xff } else { 128 };
        }
        argb[4 * 4] = 128; // make 5th pixel transparent

        let is_opaque = unsafe {
            extract_alpha_sse41(
                argb.as_ptr(),
                argb_stride,
                width,
                height,
                alpha.as_mut_ptr(),
                alpha_stride,
            )
        };

        verify_eq!(is_opaque, 0)?;
        for i in 0..width {
            verify_eq!(alpha[i as usize], if i == 4 || i % 2 != 0 { 128 } else { 0xff })?;
        }
        Ok(())
    }

    #[gtest]
    fn test_init_alpha_processing_sse41() -> Result<()> {
        let _lock = crate::dsp::ALPHA_PROC_TEST_LOCK.lock().expect("ALPHA_PROC_TEST_LOCK poisoned");
        unsafe {
            WebPExtractAlpha = None;
            WebPInitAlphaProcessingSSE41();
            verify_true!(WebPExtractAlpha == Some(extract_alpha_sse41))?;
        }
        Ok(())
    }
}
