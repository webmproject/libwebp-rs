// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Speed-critical functions for Sharp YUV.

use crate::SharpYuvDsp;
#[cfg(target_feature = "sse2")]
use libc::c_int;
#[cfg(target_feature = "sse2")]
use std::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_add_epi32, _mm_cmpgt_epi16, _mm_loadl_epi64, _mm_loadu_si128,
    _mm_madd_epi16, _mm_max_epi16, _mm_min_epi16, _mm_or_si128, _mm_packs_epi32, _mm_set1_epi16,
    _mm_set1_epi32, _mm_setzero_si128, _mm_srai_epi16, _mm_srai_epi32, _mm_storeu_si128,
    _mm_sub_epi16, _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpacklo_epi16, _mm_unpacklo_epi32,
};

#[cfg(target_feature = "sse2")]
fn clip_sse2(v: c_int, max: c_int) -> u16 {
    if v < 0 {
        0
    } else if v > max {
        max as u16
    } else {
        v as u16
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn sharp_yuv_update_y_sse2(
    ref_: *const u16,
    src: *const u16,
    dst: *mut u16,
    len: c_int,
    bit_depth: c_int,
) -> u64 {
    unsafe {
        let max_y = (1 << bit_depth) - 1;
        let mut tmp = [0u32; 4];
        let mut i = 0;
        let zero = _mm_setzero_si128();
        let max = _mm_set1_epi16(max_y);
        let one = _mm_set1_epi16(1);
        let mut sum = zero;

        while i + 8 <= len {
            let a = _mm_loadu_si128(ref_.add(i as usize).cast());
            let b = _mm_loadu_si128(src.add(i as usize).cast());
            let c = _mm_loadu_si128(dst.add(i as usize).cast());
            let d = _mm_sub_epi16(a, b); // diff_y
            let e = _mm_cmpgt_epi16(zero, d); // sign (-1 or 0)
            let f = _mm_add_epi16(c, d); // new_y
            let g = _mm_or_si128(e, one); // -1 or 1
            let h = _mm_max_epi16(_mm_min_epi16(f, max), zero);
            let i_ = _mm_madd_epi16(d, g); // sum(abs(...))
            _mm_storeu_si128(dst.add(i as usize).cast(), h);
            sum = _mm_add_epi32(sum, i_);
            i += 8;
        }
        _mm_storeu_si128(tmp.as_mut_ptr().cast(), sum);
        let mut diff = tmp[3] as u64 + tmp[2] as u64 + tmp[1] as u64 + tmp[0] as u64;
        while i < len {
            let diff_y = *ref_.add(i as usize) as c_int - *src.add(i as usize) as c_int;
            let new_y = *dst.add(i as usize) as c_int + diff_y;
            *dst.add(i as usize) = clip_sse2(new_y, max_y as c_int);
            diff += diff_y.abs() as u64;
            i += 1;
        }
        diff
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn sharp_yuv_update_rgb_sse2(ref_: *const i16, src: *const i16, dst: *mut i16, len: c_int) {
    unsafe {
        let mut i = 0;
        while i + 8 <= len {
            let a = _mm_loadu_si128(ref_.add(i as usize).cast());
            let b = _mm_loadu_si128(src.add(i as usize).cast());
            let c = _mm_loadu_si128(dst.add(i as usize).cast());
            let d = _mm_sub_epi16(a, b); // diff_uv
            let e = _mm_add_epi16(c, d); // new_uv
            _mm_storeu_si128(dst.add(i as usize).cast(), e);
            i += 8;
        }
        while i < len {
            let diff_uv = *ref_.add(i as usize) as c_int - *src.add(i as usize) as c_int;
            *dst.add(i as usize) = (*dst.add(i as usize)).wrapping_add(diff_uv as i16);
            i += 1;
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn sharp_yuv_filter_row16_sse2(
    a: *const i16,
    b: *const i16,
    len: c_int,
    best_y: *const u16,
    out: *mut u16,
    bit_depth: c_int,
) {
    unsafe {
        let max_y = (1 << bit_depth) - 1;
        let mut i = 0;
        let cst8 = _mm_set1_epi16(8);
        let max = _mm_set1_epi16(max_y);
        let zero = _mm_setzero_si128();
        while i + 8 <= len {
            let a0 = _mm_loadu_si128(a.add(i as usize + 0).cast());
            let a1 = _mm_loadu_si128(a.add(i as usize + 1).cast());
            let b0 = _mm_loadu_si128(b.add(i as usize + 0).cast());
            let b1 = _mm_loadu_si128(b.add(i as usize + 1).cast());
            let a0b1 = _mm_add_epi16(a0, b1);
            let a1b0 = _mm_add_epi16(a1, b0);
            let a0a1b0b1 = _mm_add_epi16(a0b1, a1b0); // A0+A1+B0+B1
            let a0a1b0b1_8 = _mm_add_epi16(a0a1b0b1, cst8);
            let a0b1_2 = _mm_add_epi16(a0b1, a0b1); // 2*(A0+B1)
            let a1b0_2 = _mm_add_epi16(a1b0, a1b0); // 2*(A1+B0)
            let c0 = _mm_srai_epi16(_mm_add_epi16(a0b1_2, a0a1b0b1_8), 3);
            let c1 = _mm_srai_epi16(_mm_add_epi16(a1b0_2, a0a1b0b1_8), 3);
            let d0 = _mm_add_epi16(c1, a0);
            let d1 = _mm_add_epi16(c0, a1);
            let e0 = _mm_srai_epi16(d0, 1);
            let e1 = _mm_srai_epi16(d1, 1);
            let f0 = _mm_unpacklo_epi16(e0, e1);
            let f1 = _mm_unpackhi_epi16(e0, e1);
            let g0 = _mm_loadu_si128(best_y.add(2 * i as usize + 0).cast());
            let g1 = _mm_loadu_si128(best_y.add(2 * i as usize + 8).cast());
            let h0 = _mm_add_epi16(g0, f0);
            let h1 = _mm_add_epi16(g1, f1);
            let i0 = _mm_max_epi16(_mm_min_epi16(h0, max), zero);
            let i1 = _mm_max_epi16(_mm_min_epi16(h1, max), zero);
            _mm_storeu_si128(out.add(2 * i as usize + 0).cast(), i0);
            _mm_storeu_si128(out.add(2 * i as usize + 8).cast(), i1);
            i += 8;
        }
        while i < len {
            //   (9 * A0 + 3 * A1 + 3 * B0 + B1 + 8) >> 4 =
            // = (8 * A0 + 2 * (A1 + B0) + (A0 + A1 + B0 + B1 + 8)) >> 4
            // We reuse the common sub-expressions.
            let a0b1 = *a.add(i as usize + 0) as c_int + *b.add(i as usize + 1) as c_int;
            let a1b0 = *a.add(i as usize + 1) as c_int + *b.add(i as usize + 0) as c_int;
            let a0a1b0b1 = a0b1 + a1b0 + 8;
            let v0 = (8 * *a.add(i as usize + 0) as c_int + 2 * a1b0 + a0a1b0b1) >> 4;
            let v1 = (8 * *a.add(i as usize + 1) as c_int + 2 * a0b1 + a0a1b0b1) >> 4;
            *out.add(2 * i as usize + 0) =
                clip_sse2(*best_y.add(2 * i as usize + 0) as c_int + v0, max_y as c_int);
            *out.add(2 * i as usize + 1) =
                clip_sse2(*best_y.add(2 * i as usize + 1) as c_int + v1, max_y as c_int);
            i += 1;
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn s16_to_s32(in_: __m128i) -> __m128i {
    unsafe { _mm_srai_epi32(_mm_unpacklo_epi16(in_, in_), 16) }
}

#[cfg(target_feature = "sse2")]
unsafe fn sharp_yuv_filter_row32_sse2(
    a: *const i16,
    b: *const i16,
    len: c_int,
    best_y: *const u16,
    out: *mut u16,
    bit_depth: c_int,
) {
    unsafe {
        let max_y = (1 << bit_depth) - 1;
        let mut i = 0;
        let cst8 = _mm_set1_epi32(8);
        let max = _mm_set1_epi16(max_y);
        let zero = _mm_setzero_si128();
        while i + 4 <= len {
            let a0 = s16_to_s32(_mm_loadl_epi64(a.add(i as usize + 0).cast()));
            let a1 = s16_to_s32(_mm_loadl_epi64(a.add(i as usize + 1).cast()));
            let b0 = s16_to_s32(_mm_loadl_epi64(b.add(i as usize + 0).cast()));
            let b1 = s16_to_s32(_mm_loadl_epi64(b.add(i as usize + 1).cast()));
            let a0b1 = _mm_add_epi32(a0, b1);
            let a1b0 = _mm_add_epi32(a1, b0);
            let a0a1b0b1 = _mm_add_epi32(a0b1, a1b0); // A0+A1+B0+B1
            let a0a1b0b1_8 = _mm_add_epi32(a0a1b0b1, cst8);
            let a0b1_2 = _mm_add_epi32(a0b1, a0b1); // 2*(A0+B1)
            let a1b0_2 = _mm_add_epi32(a1b0, a1b0); // 2*(A1+B0)
            let c0 = _mm_srai_epi32(_mm_add_epi32(a0b1_2, a0a1b0b1_8), 3);
            let c1 = _mm_srai_epi32(_mm_add_epi32(a1b0_2, a0a1b0b1_8), 3);
            let d0 = _mm_add_epi32(c1, a0);
            let d1 = _mm_add_epi32(c0, a1);
            let e0 = _mm_srai_epi32(d0, 1);
            let e1 = _mm_srai_epi32(d1, 1);
            let f0 = _mm_unpacklo_epi32(e0, e1);
            let f1 = _mm_unpackhi_epi32(e0, e1);
            let g = _mm_loadu_si128(best_y.add(2 * i as usize + 0).cast());
            let h_16 = _mm_add_epi16(g, _mm_packs_epi32(f0, f1));
            let final_ = _mm_max_epi16(_mm_min_epi16(h_16, max), zero);
            _mm_storeu_si128(out.add(2 * i as usize + 0).cast(), final_);
            i += 4;
        }
        while i < len {
            //   (9 * A0 + 3 * A1 + 3 * B0 + B1 + 8) >> 4 =
            // = (8 * A0 + 2 * (A1 + B0) + (A0 + A1 + B0 + B1 + 8)) >> 4
            // We reuse the common sub-expressions.
            let a0b1 = *a.add(i as usize + 0) as c_int + *b.add(i as usize + 1) as c_int;
            let a1b0 = *a.add(i as usize + 1) as c_int + *b.add(i as usize + 0) as c_int;
            let a0a1b0b1 = a0b1 + a1b0 + 8;
            let v0 = (8 * *a.add(i as usize + 0) as c_int + 2 * a1b0 + a0a1b0b1) >> 4;
            let v1 = (8 * *a.add(i as usize + 1) as c_int + 2 * a0b1 + a0a1b0b1) >> 4;
            *out.add(2 * i as usize + 0) =
                clip_sse2(*best_y.add(2 * i as usize + 0) as c_int + v0, max_y as c_int);
            *out.add(2 * i as usize + 1) =
                clip_sse2(*best_y.add(2 * i as usize + 1) as c_int + v1, max_y as c_int);
            i += 1;
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn sharp_yuv_filter_row_sse2(
    a: *const i16,
    b: *const i16,
    len: c_int,
    best_y: *const u16,
    out: *mut u16,
    bit_depth: c_int,
) {
    unsafe {
        if bit_depth <= 10 {
            sharp_yuv_filter_row16_sse2(a, b, len, best_y, out, bit_depth);
        } else {
            sharp_yuv_filter_row32_sse2(a, b, len, best_y, out, bit_depth);
        }
    }
}

//------------------------------------------------------------------------------

/// Installs SSE2 Sharp YUV DSP kernels into `dsp`.
///
/// # Safety
///
/// Callers must ensure the CPU supports SSE2 before invoking any function pointer installed into
/// `dsp`.
#[cfg(target_feature = "sse2")]
pub(crate) unsafe fn InitSharpYuvSSE2(dsp: &mut SharpYuvDsp) {
    dsp.update_y = Some(sharp_yuv_update_y_sse2);
    dsp.update_rgb = Some(sharp_yuv_update_rgb_sse2);
    dsp.filter_row = Some(sharp_yuv_filter_row_sse2);
}

/// No-op SSE2 DSP initializer when SSE2 is not enabled at compile time.
///
/// # Safety
///
/// Matches the `sse2` signature; safe to call on any target.
#[cfg(not(target_feature = "sse2"))]
pub(crate) unsafe fn InitSharpYuvSSE2(_dsp: &mut SharpYuvDsp) {}

#[cfg(test)]
#[cfg(target_feature = "sse2")]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_sharp_yuv_update_y_sse2() -> Result<()> {
        let bit_depth = 10;
        let len = 8;

        let ref_arr: [u16; 8] = [1023, 0, 500, 100, 0, 0, 0, 0];
        let src_arr: [u16; 8] = [0, 1023, 200, 200, 0, 0, 0, 0];
        let mut dst_arr: [u16; 8] = [100, 500, 300, 50, 0, 0, 0, 0];

        // diff_y:
        // [0]: 1023 - 0 = 1023
        // [1]: 0 - 1023 = -1023
        // [2]: 500 - 200 = 300
        // [3]: 100 - 200 = -100
        // new_y = dst + diff_y:
        // [0]: 100 + 1023 = 1123 -> clipped to 1023 (since max_y = 1023)
        // [1]: 500 - 1023 = -523 -> clipped to 0
        // [2]: 300 + 300 = 600
        // [3]: 50 - 100 = -50 -> clipped to 0

        let diff = unsafe {
            sharp_yuv_update_y_sse2(
                ref_arr.as_ptr(),
                src_arr.as_ptr(),
                dst_arr.as_mut_ptr(),
                len,
                bit_depth,
            )
        };

        // diff sum = 1023 + 1023 + 300 + 100 = 2446
        verify_eq!(diff, 2446)?;
        verify_eq!(dst_arr[0], 1023)?;
        verify_eq!(dst_arr[1], 0)?;
        verify_eq!(dst_arr[2], 600)?;
        verify_eq!(dst_arr[3], 0)?;
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_update_y_sse2_loop_mutant() -> Result<()> {
        let bit_depth = 10;
        let len = 8;

        let ref_arr: [u16; 8] = [65535, 0, 0, 0, 0, 0, 0, 0];
        let src_arr: [u16; 8] = [0, 0, 0, 0, 0, 0, 0, 0];
        let mut dst_arr: [u16; 8] = [0; 8];

        let diff = unsafe {
            sharp_yuv_update_y_sse2(
                ref_arr.as_ptr(),
                src_arr.as_ptr(),
                dst_arr.as_mut_ptr(),
                len,
                bit_depth,
            )
        };

        // Scalar loop: diff_y = 65535 - 0 = 65535. diff = 65535.
        // SSE2 loop: diff_y = (i16)65535 = -1. abs(-1) = 1. diff = 1.
        verify_eq!(diff, 1)?;
        // Scalar loop: dst[0] = 65535, clipped to 1023.
        // SSE2 loop: dst[0] = 0 + (-1) = -1, clipped to 0.
        verify_eq!(dst_arr[0], 0)?;
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_update_rgb_sse2_tail_wrapping() -> Result<()> {
        // len = 10 exercises both the 8-lane SIMD loop and the 2-element scalar tail.
        let ref_arr: [i16; 10] = [16383, 0, 250, 0, 0, 0, 0, 0, 16383, 0];
        let src_arr: [i16; 10] = [0, 16383, 50, 0, 0, 0, 0, 0, 0, 16383];
        let mut dst_arr: [i16; 10] = [30000, -30000, 100, 0, 0, 0, 0, 0, 30000, -30000];

        unsafe {
            sharp_yuv_update_rgb_sse2(
                ref_arr.as_ptr(),
                src_arr.as_ptr(),
                dst_arr.as_mut_ptr(),
                dst_arr.len() as c_int,
            );
        }

        verify_eq!(dst_arr[0], 30000i16.wrapping_add(16383))?;
        verify_eq!(dst_arr[1], (-30000i16).wrapping_add(-16383))?;
        verify_eq!(dst_arr[2], 300)?;
        verify_eq!(dst_arr[8], 30000i16.wrapping_add(16383))?;
        verify_eq!(dst_arr[9], (-30000i16).wrapping_add(-16383))?;
        Ok(())
    }
}
