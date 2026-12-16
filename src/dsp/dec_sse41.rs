// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE4 version of some decoding functions.

/// No-op SSE4.1 DSP initializer on non-x86_64 architectures.
#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn VP8DspInitSSE41(_dsp: &mut crate::dsp::Vp8DecDsp) {}

// When the target arch is x86_64, we provide the SSE4.1 implementation.
#[cfg(target_arch = "x86_64")]
mod sse41 {
    use crate::dsp::BPS;
    use libc::size_t;
    use std::arch::x86_64::*;

    #[target_feature(enable = "sse4.1")]
    pub(crate) unsafe fn HE16_SSE41(mut dst: *mut u8) {
        unsafe {
            // horizontal
            let k_shuffle3 = _mm_set1_epi8(3);
            for _ in 0..16 {
                // Read 4 bytes, convert to i32.
                // This corresponds to WebPMemToInt32().
                let val = (dst.offset(-4) as *const i32).read_unaligned();
                let in_vec = _mm_cvtsi32_si128(val);

                // Broadcast the 4th byte to all positions.
                let values = _mm_shuffle_epi8(in_vec, k_shuffle3);

                // Store the result.
                _mm_storeu_si128(dst as *mut __m128i, values);

                // Move to the next row. BPS is the stride (bytes per scanline).
                dst = dst.add(BPS as size_t);
            }
        }
    }
}

//------------------------------------------------------------------------------
// Entry point
/// Installs SSE4.1 VP8 decoder DSP kernels into `dsp`.
#[cfg(target_arch = "x86_64")]
pub(crate) fn VP8DspInitSSE41(dsp: &mut crate::dsp::Vp8DecDsp) {
    dsp.pred_luma16[3] = Some(sse41::HE16_SSE41);
}

#[cfg(test)]
#[cfg(target_arch = "x86_64")]
mod tests {
    use super::sse41::HE16_SSE41;
    use crate::dsp::BPS;
    use googletest::prelude::*;

    #[gtest]
    fn test_he16_sse41() {
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return;
        }
        unsafe {
            // The function under test uses the global BPS constant for stride.
            // We create a buffer large enough for a 16-row block with that stride,
            // plus 4 bytes before the start for the predictor pixels.
            let mut buf = vec![0u8; (BPS as usize) * 16 + 4];

            // The predictor pixel is at dst[-1]. The function reads 4 bytes starting
            // at dst[-4]. Let's set a unique predictor value in the last of these 4
            // bytes for each row.
            for j in 0..16 {
                let predictor_value = (0xA0 + j) as u8;
                buf[3 + j * (BPS as usize)] = predictor_value;
            }

            // Get a pointer to the start of the 16x16 block.
            let dst = buf.as_mut_ptr().add(4);

            // Call the function
            HE16_SSE41(dst);

            // Check the result. The 16x16 area within our buffer should be filled
            // with the correct predictor value for each row.
            for j in 0..16 {
                let predictor_value = (0xA0 + j) as u8;
                for i in 0..16 {
                    let offset = j * (BPS as usize) + i;
                    expect_eq!(*dst.add(offset), predictor_value);
                }
            }
        }
    }
}
