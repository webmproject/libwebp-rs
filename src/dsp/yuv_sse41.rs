// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! YUV->RGB conversion functions

#[cfg(target_arch = "x86_64")]
use crate::dsp::{
    vp8_planar_to24b_sse41, vp8_rgb_to_y, vp8_yuv_to_bgr, vp8_yuv_to_rgb, vp8l_32b_to_planar_sse41,
    WebPConvertARGBToUV, WebPConvertARGBToUV_C, WebPConvertARGBToY, WebPConvertBGRToY,
    WebPConvertRGBA32ToUV, WebPConvertRGBA32ToUV_C, WebPConvertRGBToY, WebPSamplers, YUV_FIX,
    YUV_HALF,
};
use crate::utils::webp_mem_to_i32;
use crate::webp::decode::WebpCspMode;
use libc::{c_int, c_void};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_add_epi32, _mm_adds_epu16, _mm_avg_epu8, _mm_cvtsi32_si128,
    _mm_loadl_epi64, _mm_loadu_si128, _mm_madd_epi16, _mm_mulhi_epu16, _mm_or_si128,
    _mm_packs_epi32, _mm_packus_epi16, _mm_set1_epi16, _mm_set1_epi32, _mm_set_epi16, _mm_set_epi8,
    _mm_setzero_si128, _mm_shuffle_epi8, _mm_srai_epi16, _mm_srai_epi32, _mm_srli_epi16,
    _mm_storeu_si128, _mm_sub_epi16, _mm_subs_epu16, _mm_unpackhi_epi16, _mm_unpackhi_epi32,
    _mm_unpackhi_epi64, _mm_unpackhi_epi8, _mm_unpacklo_epi16, _mm_unpacklo_epi32,
    _mm_unpacklo_epi64, _mm_unpacklo_epi8,
};

//-----------------------------------------------------------------------------
// Convert spans of 32 pixels to various RGB formats for the fancy upsampler.

/// These constants are 14b fixed-point version of ITU-R BT.601 constants.
/// R = (19077 * y             + 26149 * v - 14234) >> 6
/// G = (19077 * y -  6419 * u - 13320 * v +  8708) >> 6
/// B = (19077 * y + 33050 * u             - 17685) >> 6
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn convert_yuv444_to_rgb_sse41(
    y0: &__m128i,
    u0: &__m128i,
    v0: &__m128i,
    r: &mut __m128i,
    g: &mut __m128i,
    b: &mut __m128i,
) {
    unsafe {
        let k19077 = _mm_set1_epi16(19077);
        let k26149 = _mm_set1_epi16(26149);
        let k14234 = _mm_set1_epi16(14234);
        // 33050 doesn't fit in a signed short: only use this with unsigned arithmetic
        let k33050 = _mm_set1_epi16(33050u16 as i16);
        let k17685 = _mm_set1_epi16(17685);
        let k6419 = _mm_set1_epi16(6419);
        let k13320 = _mm_set1_epi16(13320);
        let k8708 = _mm_set1_epi16(8708);

        let y1 = _mm_mulhi_epu16(*y0, k19077);

        let r0 = _mm_mulhi_epu16(*v0, k26149);
        let r1 = _mm_sub_epi16(y1, k14234);
        let r2 = _mm_add_epi16(r1, r0);

        let g0 = _mm_mulhi_epu16(*u0, k6419);
        let g1 = _mm_mulhi_epu16(*v0, k13320);
        let g2 = _mm_add_epi16(y1, k8708);
        let g3 = _mm_add_epi16(g0, g1);
        let g4 = _mm_sub_epi16(g2, g3);

        // be careful with the saturated *unsigned* arithmetic here!
        let b0 = _mm_mulhi_epu16(*u0, k33050);
        let b1 = _mm_adds_epu16(b0, y1);
        let b2 = _mm_subs_epu16(b1, k17685);

        // use logical shift for B2, which can be larger than 32767
        *r = _mm_srai_epi16(r2, 6); // range: [-14234, 30815]
        *g = _mm_srai_epi16(g4, 6); // range: [-10953, 27710]
        *b = _mm_srli_epi16(b2, 6); // range: [0, 34238]
    }
}

/// Load the bytes into the *upper* part of 16b words. That's "<< 8", basically.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn load_hi_16_sse41(src: *const u8) -> __m128i {
    unsafe {
        let zero = _mm_setzero_si128();
        _mm_unpacklo_epi8(zero, _mm_loadl_epi64(src as *const __m128i))
    }
}

/// Load and replicate the U/V samples
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn load_uv_hi_8_sse41(src: *const u8) -> __m128i {
    unsafe {
        let zero = _mm_setzero_si128();
        let tmp0 = _mm_cvtsi32_si128(webp_mem_to_i32(src));
        let tmp1 = _mm_unpacklo_epi8(zero, tmp0);
        _mm_unpacklo_epi16(tmp1, tmp1) // replicate samples
    }
}

/// Convert 32 samples of YUV444 to R/G/B
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn yuv444_to_rgb_sse41(
    y: *const u8, /* WEBP_RESTRICT */
    u: *const u8, /* WEBP_RESTRICT */
    v: *const u8, /* WEBP_RESTRICT */
    r: &mut __m128i,
    g: &mut __m128i,
    b: &mut __m128i,
) {
    unsafe {
        let y0 = load_hi_16_sse41(y);
        let u0 = load_hi_16_sse41(u);
        let v0 = load_hi_16_sse41(v);
        convert_yuv444_to_rgb_sse41(&y0, &u0, &v0, r, g, b);
    }
}

/// Convert 32 samples of YUV420 to R/G/B
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn yuv420_to_rgb_sse41(
    y: *const u8, /* WEBP_RESTRICT */
    u: *const u8, /* WEBP_RESTRICT */
    v: *const u8, /* WEBP_RESTRICT */
    r: &mut __m128i,
    g: &mut __m128i,
    b: &mut __m128i,
) {
    unsafe {
        let y0 = load_hi_16_sse41(y);
        let u0 = load_uv_hi_8_sse41(u);
        let v0 = load_uv_hi_8_sse41(v);
        convert_yuv444_to_rgb_sse41(&y0, &u0, &v0, r, g, b);
    }
}

/// Pack the planar buffers
/// rrrr... rrrr... gggg... gggg... bbbb... bbbb....
/// triplet by triplet in the output buffer rgb as rgbrgbrgbrgb ...
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn planar_to_24b_sse41(
    in0: &mut __m128i,
    in1: &mut __m128i,
    in2: &mut __m128i,
    in3: &mut __m128i,
    in4: &mut __m128i,
    in5: &mut __m128i,
    rgb: *mut u8,
) {
    unsafe {
        // The input is 6 registers of sixteen 8b but for the sake of explanation,
        // let's take 6 registers of four 8b values.
        // To pack, we will keep taking one every two 8b integer and move it
        // around as follows:
        // Input:
        //   r0r1r2r3 | r4r5r6r7 | g0g1g2g3 | g4g5g6g7 | b0b1b2b3 | b4b5b6b7
        // Split the 6 registers in two sets of 3 registers: the first set as the even
        // 8b bytes, the second the odd ones:
        //   r0r2r4r6 | g0g2g4g6 | b0b2b4b6 | r1r3r5r7 | g1g3g5g7 | b1b3b5b7
        // Repeat the same permutations twice more:
        //   r0r4g0g4 | b0b4r1r5 | g1g5b1b5 | r2r6g2g6 | b2b6r3r7 | g3g7b3b7
        //   r0g0b0r1 | g1b1r2g2 | b2r3g3b3 | r4g4b4r5 | g5b5r6g6 | b6r7g7b7
        vp8_planar_to24b_sse41(in0, in1, in2, in3, in4, in5);

        _mm_storeu_si128(rgb.add(0) as *mut __m128i, *in0);
        _mm_storeu_si128(rgb.add(16) as *mut __m128i, *in1);
        _mm_storeu_si128(rgb.add(32) as *mut __m128i, *in2);
        _mm_storeu_si128(rgb.add(48) as *mut __m128i, *in3);
        _mm_storeu_si128(rgb.add(64) as *mut __m128i, *in4);
        _mm_storeu_si128(rgb.add(80) as *mut __m128i, *in5);
    }
}

/// Process 32 pixels and store the result (16b, 24b or 32b per pixel) in *dst.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
pub unsafe fn VP8YuvToRgb32_SSE41(
    y: *const u8, /* WEBP_RESTRICT */
    u: *const u8, /* WEBP_RESTRICT */
    v: *const u8, /* WEBP_RESTRICT */
    dst: *mut u8, /* WEBP_RESTRICT */
) {
    unsafe {
        let mut r0 = _mm_setzero_si128();
        let mut r1 = _mm_setzero_si128();
        let mut r2 = _mm_setzero_si128();
        let mut r3 = _mm_setzero_si128();
        let mut g0 = _mm_setzero_si128();
        let mut g1 = _mm_setzero_si128();
        let mut g2 = _mm_setzero_si128();
        let mut g3 = _mm_setzero_si128();
        let mut b0 = _mm_setzero_si128();
        let mut b1 = _mm_setzero_si128();
        let mut b2 = _mm_setzero_si128();
        let mut b3 = _mm_setzero_si128();

        yuv444_to_rgb_sse41(y.add(0), u.add(0), v.add(0), &mut r0, &mut g0, &mut b0);
        yuv444_to_rgb_sse41(y.add(8), u.add(8), v.add(8), &mut r1, &mut g1, &mut b1);
        yuv444_to_rgb_sse41(y.add(16), u.add(16), v.add(16), &mut r2, &mut g2, &mut b2);
        yuv444_to_rgb_sse41(y.add(24), u.add(24), v.add(24), &mut r3, &mut g3, &mut b3);

        // Cast to 8b and store as RRRRGGGGBBBB.
        let mut rgb0 = _mm_packus_epi16(r0, r1);
        let mut rgb1 = _mm_packus_epi16(r2, r3);
        let mut rgb2 = _mm_packus_epi16(g0, g1);
        let mut rgb3 = _mm_packus_epi16(g2, g3);
        let mut rgb4 = _mm_packus_epi16(b0, b1);
        let mut rgb5 = _mm_packus_epi16(b2, b3);

        // Pack as RGBRGBRGBRGB.
        planar_to_24b_sse41(&mut rgb0, &mut rgb1, &mut rgb2, &mut rgb3, &mut rgb4, &mut rgb5, dst);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
pub unsafe fn VP8YuvToBgr32_SSE41(
    y: *const u8,
    u: *const u8,
    v: *const u8,
    dst: *mut u8,
) {
    unsafe {
        let mut r0 = _mm_setzero_si128();
        let mut r1 = _mm_setzero_si128();
        let mut r2 = _mm_setzero_si128();
        let mut r3 = _mm_setzero_si128();
        let mut g0 = _mm_setzero_si128();
        let mut g1 = _mm_setzero_si128();
        let mut g2 = _mm_setzero_si128();
        let mut g3 = _mm_setzero_si128();
        let mut b0 = _mm_setzero_si128();
        let mut b1 = _mm_setzero_si128();
        let mut b2 = _mm_setzero_si128();
        let mut b3 = _mm_setzero_si128();

        yuv444_to_rgb_sse41(y.add(0), u.add(0), v.add(0), &mut r0, &mut g0, &mut b0);
        yuv444_to_rgb_sse41(y.add(8), u.add(8), v.add(8), &mut r1, &mut g1, &mut b1);
        yuv444_to_rgb_sse41(y.add(16), u.add(16), v.add(16), &mut r2, &mut g2, &mut b2);
        yuv444_to_rgb_sse41(y.add(24), u.add(24), v.add(24), &mut r3, &mut g3, &mut b3);

        // Cast to 8b and store as BBBBGGGGRRRR.
        let mut bgr0 = _mm_packus_epi16(b0, b1);
        let mut bgr1 = _mm_packus_epi16(b2, b3);
        let mut bgr2 = _mm_packus_epi16(g0, g1);
        let mut bgr3 = _mm_packus_epi16(g2, g3);
        let mut bgr4 = _mm_packus_epi16(r0, r1);
        let mut bgr5 = _mm_packus_epi16(r2, r3);

        // Pack as BGRBGRBGRBGR.
        planar_to_24b_sse41(&mut bgr0, &mut bgr1, &mut bgr2, &mut bgr3, &mut bgr4, &mut bgr5, dst);
    }
}

//-----------------------------------------------------------------------------
// Arbitrary-length row conversion functions

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn yuv_to_rgb_row_sse41(
    mut y: *const u8, /* WEBP_RESTRICT */
    mut u: *const u8, /* WEBP_RESTRICT */
    mut v: *const u8, /* WEBP_RESTRICT */
    mut dst: *mut u8, /* WEBP_RESTRICT */
    len: c_int,
) {
    unsafe {
        let mut n = 0;
        while n + 32 <= len {
            let mut r0 = _mm_setzero_si128();
            let mut r1 = _mm_setzero_si128();
            let mut r2 = _mm_setzero_si128();
            let mut r3 = _mm_setzero_si128();
            let mut g0 = _mm_setzero_si128();
            let mut g1 = _mm_setzero_si128();
            let mut g2 = _mm_setzero_si128();
            let mut g3 = _mm_setzero_si128();
            let mut b0 = _mm_setzero_si128();
            let mut b1 = _mm_setzero_si128();
            let mut b2 = _mm_setzero_si128();
            let mut b3 = _mm_setzero_si128();

            yuv420_to_rgb_sse41(y.add(0), u.add(0), v.add(0), &mut r0, &mut g0, &mut b0);
            yuv420_to_rgb_sse41(y.add(8), u.add(4), v.add(4), &mut r1, &mut g1, &mut b1);
            yuv420_to_rgb_sse41(y.add(16), u.add(8), v.add(8), &mut r2, &mut g2, &mut b2);
            yuv420_to_rgb_sse41(y.add(24), u.add(12), v.add(12), &mut r3, &mut g3, &mut b3);

            // Cast to 8b and store as RRRRGGGGBBBB.
            let mut rgb0 = _mm_packus_epi16(r0, r1);
            let mut rgb1 = _mm_packus_epi16(r2, r3);
            let mut rgb2 = _mm_packus_epi16(g0, g1);
            let mut rgb3 = _mm_packus_epi16(g2, g3);
            let mut rgb4 = _mm_packus_epi16(b0, b1);
            let mut rgb5 = _mm_packus_epi16(b2, b3);

            // Pack as RGBRGBRGBRGB.
            planar_to_24b_sse41(
                &mut rgb0, &mut rgb1, &mut rgb2, &mut rgb3, &mut rgb4, &mut rgb5, dst,
            );

            y = y.add(32);
            u = u.add(16);
            v = v.add(16);
            dst = dst.add(32 * 3);
            n += 32;
        }
        while n < len {
            // Finish off
            vp8_yuv_to_rgb(*y as c_int, *u as c_int, *v as c_int, dst);
            dst = dst.add(3);
            y = y.add(1);
            u = u.add((n & 1) as usize);
            v = v.add((n & 1) as usize);
            n += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn yuv_to_bgr_row_sse41(
    mut y: *const u8, /* WEBP_RESTRICT */
    mut u: *const u8, /* WEBP_RESTRICT */
    mut v: *const u8, /* WEBP_RESTRICT */
    mut dst: *mut u8, /* WEBP_RESTRICT */
    len: c_int,
) {
    unsafe {
        let mut n = 0;
        while n + 32 <= len {
            let mut r0 = _mm_setzero_si128();
            let mut r1 = _mm_setzero_si128();
            let mut r2 = _mm_setzero_si128();
            let mut r3 = _mm_setzero_si128();
            let mut g0 = _mm_setzero_si128();
            let mut g1 = _mm_setzero_si128();
            let mut g2 = _mm_setzero_si128();
            let mut g3 = _mm_setzero_si128();
            let mut b0 = _mm_setzero_si128();
            let mut b1 = _mm_setzero_si128();
            let mut b2 = _mm_setzero_si128();
            let mut b3 = _mm_setzero_si128();

            yuv420_to_rgb_sse41(y.add(0), u.add(0), v.add(0), &mut r0, &mut g0, &mut b0);
            yuv420_to_rgb_sse41(y.add(8), u.add(4), v.add(4), &mut r1, &mut g1, &mut b1);
            yuv420_to_rgb_sse41(y.add(16), u.add(8), v.add(8), &mut r2, &mut g2, &mut b2);
            yuv420_to_rgb_sse41(y.add(24), u.add(12), v.add(12), &mut r3, &mut g3, &mut b3);

            // Cast to 8b and store as BBBBGGGGRRRR.
            let mut bgr0 = _mm_packus_epi16(b0, b1);
            let mut bgr1 = _mm_packus_epi16(b2, b3);
            let mut bgr2 = _mm_packus_epi16(g0, g1);
            let mut bgr3 = _mm_packus_epi16(g2, g3);
            let mut bgr4 = _mm_packus_epi16(r0, r1);
            let mut bgr5 = _mm_packus_epi16(r2, r3);

            // Pack as BGRBGRBGRBGR.
            planar_to_24b_sse41(
                &mut bgr0, &mut bgr1, &mut bgr2, &mut bgr3, &mut bgr4, &mut bgr5, dst,
            );

            y = y.add(32);
            u = u.add(16);
            v = v.add(16);
            dst = dst.add(32 * 3);
            n += 32;
        }
        while n < len {
            // Finish off
            vp8_yuv_to_bgr(*y as c_int, *u as c_int, *v as c_int, dst);
            dst = dst.add(3);
            y = y.add(1);
            u = u.add((n & 1) as usize);
            v = v.add((n & 1) as usize);
            n += 1;
        }
    }
}

//------------------------------------------------------------------------------
// Entry point

#[cfg(target_arch = "x86_64")]
pub unsafe fn WebPInitSamplersSSE41() {
    unsafe {
        WebPSamplers[WebpCspMode::MODE_RGB as usize] = Some(yuv_to_rgb_row_sse41);
        WebPSamplers[WebpCspMode::MODE_BGR as usize] = Some(yuv_to_bgr_row_sse41);
    }
}

//------------------------------------------------------------------------------
// RGB24/32 -> YUV converters

/// Load eight 16b-words from *src.
#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn load_16(src: *const u8) -> __m128i {
    unsafe { _mm_loadu_si128(src as *const __m128i) }
}

/// Store either 16b-words into *dst
#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn store_16(v: __m128i, dst: *mut u8) {
    unsafe { _mm_storeu_si128(dst as *mut __m128i, v) }
}

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn webp_sse41_shuff_helper(
    out: &mut [__m128i; 6],
    out_idx: usize,
    a0: __m128i,
    a1: __m128i,
    a2: __m128i,
    a3: __m128i,
    a4: __m128i,
    a5: __m128i,
    shuff0: __m128i,
    shuff1: __m128i,
    shuff2: __m128i,
) {
    unsafe {
        let tmp0 = _mm_shuffle_epi8(a0, shuff0);
        let tmp1 = _mm_shuffle_epi8(a1, shuff1);
        let tmp2 = _mm_shuffle_epi8(a2, shuff2);
        let tmp3 = _mm_shuffle_epi8(a3, shuff0);
        let tmp4 = _mm_shuffle_epi8(a4, shuff1);
        let tmp5 = _mm_shuffle_epi8(a5, shuff2);

        /* OR everything to get one channel */
        let tmp6 = _mm_or_si128(tmp0, tmp1);
        let tmp7 = _mm_or_si128(tmp3, tmp4);
        out[out_idx + 0] = _mm_or_si128(tmp6, tmp2);
        out[out_idx + 1] = _mm_or_si128(tmp7, tmp5);
    }
}

/// Unpack the 8b input rgbrgbrgbrgb ... as contiguous registers:
/// rrrr... rrrr... gggg... gggg... bbbb... bbbb....
/// Similar to PlanarTo24bHelper(), but in reverse order.
#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn rgb_packed_to_planar_sse41(
    rgb: *const u8, /* WEBP_RESTRICT */
    out: &mut [__m128i; 6],
) {
    unsafe {
        let a0 = _mm_loadu_si128(rgb.add(0) as *const __m128i);
        let a1 = _mm_loadu_si128(rgb.add(16) as *const __m128i);
        let a2 = _mm_loadu_si128(rgb.add(32) as *const __m128i);
        let a3 = _mm_loadu_si128(rgb.add(48) as *const __m128i);
        let a4 = _mm_loadu_si128(rgb.add(64) as *const __m128i);
        let a5 = _mm_loadu_si128(rgb.add(80) as *const __m128i);

        // Compute RR.
        {
            let shuff0 = _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 15, 12, 9, 6, 3, 0);
            let shuff1 = _mm_set_epi8(-1, -1, -1, -1, -1, 14, 11, 8, 5, 2, -1, -1, -1, -1, -1, -1);
            let shuff2 = _mm_set_epi8(13, 10, 7, 4, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
            webp_sse41_shuff_helper(out, 0, a0, a1, a2, a3, a4, a5, shuff0, shuff1, shuff2);
        }
        // Compute GG.
        {
            let shuff0 = _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 13, 10, 7, 4, 1);
            let shuff1 = _mm_set_epi8(-1, -1, -1, -1, -1, 15, 12, 9, 6, 3, 0, -1, -1, -1, -1, -1);
            let shuff2 = _mm_set_epi8(14, 11, 8, 5, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
            webp_sse41_shuff_helper(out, 2, a0, a1, a2, a3, a4, a5, shuff0, shuff1, shuff2);
        }
        // Compute BB.
        {
            let shuff0 = _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14, 11, 8, 5, 2);
            let shuff1 = _mm_set_epi8(-1, -1, -1, -1, -1, -1, 13, 10, 7, 4, 1, -1, -1, -1, -1, -1);
            let shuff2 = _mm_set_epi8(15, 12, 9, 6, 3, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
            webp_sse41_shuff_helper(out, 4, a0, a1, a2, a3, a4, a5, shuff0, shuff1, shuff2);
        }
    }
}

/// Unpack the 8b input rgbargbargba... as contiguous registers:
/// rrrr... rrrr... gggg... gggg... bbbb... bbbb....
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn rgba_packed_to_rgb_planar_sse41(
    rgba: *const u8, /* WEBP_RESTRICT */
    rgb: &mut [__m128i; 6],
) {
    unsafe {
        let mut a0 = _mm_loadu_si128(rgba.add(0) as *const __m128i);
        let mut a1 = _mm_loadu_si128(rgba.add(16) as *const __m128i);
        let mut a2 = _mm_loadu_si128(rgba.add(32) as *const __m128i);
        let mut a3 = _mm_loadu_si128(rgba.add(48) as *const __m128i);
        let mut a4 = _mm_loadu_si128(rgba.add(64) as *const __m128i);
        let mut a5 = _mm_loadu_si128(rgba.add(80) as *const __m128i);
        let mut a6 = _mm_loadu_si128(rgba.add(96) as *const __m128i);
        let mut a7 = _mm_loadu_si128(rgba.add(112) as *const __m128i);
        vp8l_32b_to_planar_sse41(&mut a0, &mut a1, &mut a2, &mut a3);
        rgb[0] = a3;
        rgb[2] = a2;
        rgb[4] = a1;
        vp8l_32b_to_planar_sse41(&mut a4, &mut a5, &mut a6, &mut a7);
        rgb[1] = a7;
        rgb[3] = a6;
        rgb[5] = a5;
    }
}

/// Unpack the 8b input argbargbargb... as contiguous registers:
/// 0r0r0r... 0r0r0r... 0g0g0g... 0g0g0g0... 0b0b0b... 0b0b0b....
#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn argb_packed_to_rgb_planar16_sse41(
    argb: *const u32, /* WEBP_RESTRICT */
    rgb: &mut [__m128i; 6],
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let mut a0 = _mm_loadu_si128(argb.add(0) as *const __m128i);
        let mut a1 = _mm_loadu_si128(argb.add(4) as *const __m128i);
        let mut a2 = _mm_loadu_si128(argb.add(8) as *const __m128i);
        let mut a3 = _mm_loadu_si128(argb.add(12) as *const __m128i);
        vp8l_32b_to_planar_sse41(&mut a0, &mut a1, &mut a2, &mut a3);
        rgb[0] = _mm_unpacklo_epi8(a1, zero);
        rgb[1] = _mm_unpackhi_epi8(a1, zero);
        rgb[2] = _mm_unpacklo_epi8(a2, zero);
        rgb[3] = _mm_unpackhi_epi8(a2, zero);
        rgb[4] = _mm_unpacklo_epi8(a3, zero);
        rgb[5] = _mm_unpackhi_epi8(a3, zero);
    }
}

/// This function computes (RG * MULT_RG + GB * MULT_GB + ROUNDER) >> DESCALE_FIX
#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn transform<const DESCALE_FIX: c_int>(
    rg_lo: __m128i,
    rg_hi: __m128i,
    gb_lo: __m128i,
    gb_hi: __m128i,
    mult_rg: __m128i,
    mult_gb: __m128i,
    rounder: __m128i,
    out: &mut __m128i,
) {
    unsafe {
        let v0_lo = _mm_madd_epi16(rg_lo, mult_rg);
        let v0_hi = _mm_madd_epi16(rg_hi, mult_rg);
        let v1_lo = _mm_madd_epi16(gb_lo, mult_gb);
        let v1_hi = _mm_madd_epi16(gb_hi, mult_gb);
        let v2_lo = _mm_add_epi32(v0_lo, v1_lo);
        let v2_hi = _mm_add_epi32(v0_hi, v1_hi);
        let v3_lo = _mm_add_epi32(v2_lo, rounder);
        let v3_hi = _mm_add_epi32(v2_hi, rounder);
        let v5_lo = _mm_srai_epi32(v3_lo, DESCALE_FIX);
        let v5_hi = _mm_srai_epi32(v3_hi, DESCALE_FIX);
        *out = _mm_packs_epi32(v5_lo, v5_hi);
    }
}

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn mk_cst_16(a: i16, b: i16) -> __m128i {
    unsafe { _mm_set_epi16(b, a, b, a, b, a, b, a) }
}

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn convert_rgb_to_y_impl_sse41(r: &__m128i, g: &__m128i, b: &__m128i, y: &mut __m128i) {
    unsafe {
        let rg_y = mk_cst_16(16839, (33059 - 16384) as i16);
        let gb_y = mk_cst_16(16384, 6420);
        let half_y = _mm_set1_epi32(((16 << YUV_FIX) + YUV_HALF) as i32);

        let rg_lo = _mm_unpacklo_epi16(*r, *g);
        let rg_hi = _mm_unpackhi_epi16(*r, *g);
        let gb_lo = _mm_unpacklo_epi16(*g, *b);
        let gb_hi = _mm_unpackhi_epi16(*g, *b);
        transform::<YUV_FIX>(rg_lo, rg_hi, gb_lo, gb_hi, rg_y, gb_y, half_y, y);
    }
}

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn convert_rgb_to_uv_sse41(
    r: &__m128i,
    g: &__m128i,
    b: &__m128i,
    u: &mut __m128i,
    v: &mut __m128i,
) {
    unsafe {
        let rg_u = mk_cst_16(-9719, -19081);
        let gb_u = mk_cst_16(0, 28800);
        let rg_v = mk_cst_16(28800, 0);
        let gb_v = mk_cst_16(-24116, -4684);
        let half_uv = _mm_set1_epi32((((128 << YUV_FIX) + YUV_HALF) << 2) as i32);

        let rg_lo = _mm_unpacklo_epi16(*r, *g);
        let rg_hi = _mm_unpackhi_epi16(*r, *g);
        let gb_lo = _mm_unpacklo_epi16(*g, *b);
        let gb_hi = _mm_unpackhi_epi16(*g, *b);
        transform::<{ YUV_FIX + 2 }>(rg_lo, rg_hi, gb_lo, gb_hi, rg_u, gb_u, half_uv, u);
        transform::<{ YUV_FIX + 2 }>(rg_lo, rg_hi, gb_lo, gb_hi, rg_v, gb_v, half_uv, v);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn convert_rgb_to_y_helper_sse41(
    rgb_plane: &[__m128i; 6],
    swap_rb: bool,
    i: &mut c_int,
    y: *mut u8, /* WEBP_RESTRICT */
) {
    unsafe {
        for j in 0..2 {
            let zero = _mm_setzero_si128();
            let mut y0 = _mm_setzero_si128();
            let mut y1 = _mm_setzero_si128();

            // Convert to 16-bit Y.
            let r = _mm_unpacklo_epi8(rgb_plane[if swap_rb { 4 } else { 0 } + j], zero);
            let g = _mm_unpacklo_epi8(rgb_plane[2 + j], zero);
            let b = _mm_unpacklo_epi8(rgb_plane[if swap_rb { 0 } else { 4 } + j], zero);
            convert_rgb_to_y_impl_sse41(&r, &g, &b, &mut y0);

            // Convert to 16-bit Y.
            let r = _mm_unpackhi_epi8(rgb_plane[if swap_rb { 4 } else { 0 } + j], zero);
            let g = _mm_unpackhi_epi8(rgb_plane[2 + j], zero);
            let b = _mm_unpackhi_epi8(rgb_plane[if swap_rb { 0 } else { 4 } + j], zero);
            convert_rgb_to_y_impl_sse41(&r, &g, &b, &mut y1);

            // Cast to 8-bit and store.
            store_16(_mm_packus_epi16(y0, y1), y.add(*i as usize));
            *i += 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn convert_rgb_to_y_sse41(
    mut rgb: *const u8, /* WEBP_RESTRICT */
    y: *mut u8,         /* WEBP_RESTRICT */
    width: c_int,
    step: c_int,
) {
    unsafe {
        let max_width = width & !31;
        let mut i = 0;
        if step == 3 {
            while i < max_width {
                let mut rgb_plane = [_mm_setzero_si128(); 6];
                rgb_packed_to_planar_sse41(rgb, &mut rgb_plane);
                convert_rgb_to_y_helper_sse41(&rgb_plane, /* swap_rb= */ false, &mut i, y);
                rgb = rgb.add(3 * 16 * 2);
            }
        } else {
            while i < max_width {
                let mut rgb_plane = [_mm_setzero_si128(); 6];
                rgba_packed_to_rgb_planar_sse41(rgb, &mut rgb_plane);
                convert_rgb_to_y_helper_sse41(&rgb_plane, /* swap_rb= */ false, &mut i, y);
                rgb = rgb.add(4 * 16 * 2);
            }
        }
        // left-over
        while i < width {
            *y.add(i as usize) = vp8_rgb_to_y(
                *rgb.add(0) as c_int,
                *rgb.add(1) as c_int,
                *rgb.add(2) as c_int,
                YUV_HALF,
            ) as u8;
            i += 1;
            rgb = rgb.offset(step as isize);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn convert_bgr_to_y_sse41(
    mut bgr: *const u8, /* WEBP_RESTRICT */
    y: *mut u8,         /* WEBP_RESTRICT */
    width: c_int,
    step: c_int,
) {
    unsafe {
        let max_width = width & !31;
        let mut i = 0;
        if step == 3 {
            while i < max_width {
                let mut bgr_plane = [_mm_setzero_si128(); 6];
                rgb_packed_to_planar_sse41(bgr, &mut bgr_plane);
                convert_rgb_to_y_helper_sse41(&bgr_plane, /* swap_rb= */ true, &mut i, y);
                bgr = bgr.add(3 * 16 * 2);
            }
        } else {
            while i < max_width {
                let mut bgr_plane = [_mm_setzero_si128(); 6];
                rgba_packed_to_rgb_planar_sse41(bgr, &mut bgr_plane);
                convert_rgb_to_y_helper_sse41(&bgr_plane, /* swap_rb= */ true, &mut i, y);
                bgr = bgr.add(4 * 16 * 2);
            }
        }
        // left-over
        while i < width {
            *y.add(i as usize) = vp8_rgb_to_y(
                *bgr.add(2) as c_int,
                *bgr.add(1) as c_int,
                *bgr.add(0) as c_int,
                YUV_HALF,
            ) as u8;
            i += 1;
            bgr = bgr.offset(step as isize);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn convert_argb_to_y_sse41(
    argb: *const u32, /* WEBP_RESTRICT */
    y: *mut u8,       /* WEBP_RESTRICT */
    width: c_int,
) {
    unsafe {
        let max_width = width & !15;
        let mut i = 0;
        while i < max_width {
            let mut y0 = _mm_setzero_si128();
            let mut y1 = _mm_setzero_si128();
            let mut rgb = [_mm_setzero_si128(); 6];
            argb_packed_to_rgb_planar16_sse41(argb.add(i as usize), &mut rgb);
            convert_rgb_to_y_impl_sse41(&rgb[0], &rgb[2], &rgb[4], &mut y0);
            convert_rgb_to_y_impl_sse41(&rgb[1], &rgb[3], &rgb[5], &mut y1);
            store_16(_mm_packus_epi16(y0, y1), y.add(i as usize));
            i += 16;
        }
        while i < width {
            // left-over
            let p = *argb.add(i as usize);
            *y.add(i as usize) = vp8_rgb_to_y(
                ((p >> 16) & 0xff) as c_int,
                ((p >> 8) & 0xff) as c_int,
                ((p >> 0) & 0xff) as c_int,
                YUV_HALF,
            ) as u8;
            i += 1;
        }
    }
}

/// Horizontal add (doubled) of two 16b values, result is 16b.
/// in: A | B | C | D | ... -> out: 2*(A+B) | 2*(C+D) | ...
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn horizontal_add_pack_sse41(a: __m128i, b: __m128i, out: &mut __m128i) {
    unsafe {
        let k2 = _mm_set1_epi16(2);
        let c = _mm_madd_epi16(a, k2);
        let d = _mm_madd_epi16(b, k2);
        *out = _mm_packs_epi32(c, d)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn convert_argb_to_uv_sse41(
    argb: *const u32, /* WEBP_RESTRICT */
    mut u: *mut u8,   /* WEBP_RESTRICT */
    mut v: *mut u8,   /* WEBP_RESTRICT */
    src_width: c_int,
    do_store: c_int,
) {
    unsafe {
        let max_width = src_width & !31;
        let mut i = 0;
        while i < max_width {
            let mut rgb = [_mm_setzero_si128(); 6];
            let mut u0 = _mm_setzero_si128();
            let mut v0 = _mm_setzero_si128();
            let mut u1 = _mm_setzero_si128();
            let mut v1 = _mm_setzero_si128();

            argb_packed_to_rgb_planar16_sse41(argb.add(i as usize), &mut rgb);
            horizontal_add_pack_sse41(rgb[0], rgb[1], &mut rgb[0]);
            horizontal_add_pack_sse41(rgb[2], rgb[3], &mut rgb[2]);
            horizontal_add_pack_sse41(rgb[4], rgb[5], &mut rgb[4]);
            convert_rgb_to_uv_sse41(&rgb[0], &rgb[2], &rgb[4], &mut u0, &mut v0);

            argb_packed_to_rgb_planar16_sse41(argb.add((i + 16) as usize), &mut rgb);
            horizontal_add_pack_sse41(rgb[0], rgb[1], &mut rgb[0]);
            horizontal_add_pack_sse41(rgb[2], rgb[3], &mut rgb[2]);
            horizontal_add_pack_sse41(rgb[4], rgb[5], &mut rgb[4]);
            convert_rgb_to_uv_sse41(&rgb[0], &rgb[2], &rgb[4], &mut u1, &mut v1);

            u0 = _mm_packus_epi16(u0, u1);
            v0 = _mm_packus_epi16(v0, v1);
            if do_store == 0 {
                let prev_u = load_16(u);
                let prev_v = load_16(v);
                u0 = _mm_avg_epu8(u0, prev_u);
                v0 = _mm_avg_epu8(v0, prev_v);
            }
            store_16(u0, u);
            store_16(v0, v);

            i += 32;
            u = u.add(16);
            v = v.add(16);
        }
        if i < src_width {
            // left-over
            WebPConvertARGBToUV_C(argb.add(i as usize), u, v, src_width - i, do_store);
        }
    }
}

/// Convert 16 packed ARGB 16b-values to r[], g[], b[]
#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn rgba_32_packed_to_planar_16b_sse41(
    rgbx: *const u16, /* WEBP_RESTRICT */
    r: &mut __m128i,
    g: &mut __m128i,
    b: &mut __m128i,
) {
    unsafe {
        let in0 = load_16(rgbx.add(0) as *const u8); // r0 | g0 | b0 |x| r1 | g1 | b1 |x
        let in1 = load_16(rgbx.add(8) as *const u8); // r2 | g2 | b2 |x| r3 | g3 | b3 |x
        let in2 = load_16(rgbx.add(16) as *const u8); // r4 | ...
        let in3 = load_16(rgbx.add(24) as *const u8); // r6 | ...
                                                      // aarrggbb as 16-bit.
        let shuff0 = _mm_set_epi8(-1, -1, -1, -1, 13, 12, 5, 4, 11, 10, 3, 2, 9, 8, 1, 0);
        let shuff1 = _mm_set_epi8(13, 12, 5, 4, -1, -1, -1, -1, 11, 10, 3, 2, 9, 8, 1, 0);
        let a0 = _mm_shuffle_epi8(in0, shuff0);
        let a1 = _mm_shuffle_epi8(in1, shuff1);
        let a2 = _mm_shuffle_epi8(in2, shuff0);
        let a3 = _mm_shuffle_epi8(in3, shuff1);
        // R0R1G0G1
        // B0B1****
        // R2R3G2G3
        // B2B3****
        // (OR is used to free port 5 for the unpack)
        let b0 = _mm_unpacklo_epi32(a0, a1);
        let b1 = _mm_or_si128(a0, a1);
        let b2 = _mm_unpacklo_epi32(a2, a3);
        let b3 = _mm_or_si128(a2, a3);
        // Gather the channels.
        *r = _mm_unpacklo_epi64(b0, b2);
        *g = _mm_unpackhi_epi64(b0, b2);
        *b = _mm_unpackhi_epi64(b1, b3);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn convert_rgba32_to_uv_sse41(
    mut rgb: *const u16, /* WEBP_RESTRICT */
    mut u: *mut u8,      /* WEBP_RESTRICT */
    mut v: *mut u8,      /* WEBP_RESTRICT */
    width: c_int,
) {
    unsafe {
        let max_width = width & !15;
        let last_rgb = rgb.add((4 * max_width) as usize);
        while rgb < last_rgb {
            let mut r = _mm_setzero_si128();
            let mut g = _mm_setzero_si128();
            let mut b = _mm_setzero_si128();
            let mut u0 = _mm_setzero_si128();
            let mut v0 = _mm_setzero_si128();
            let mut u1 = _mm_setzero_si128();
            let mut v1 = _mm_setzero_si128();

            rgba_32_packed_to_planar_16b_sse41(rgb.add(0), &mut r, &mut g, &mut b);
            convert_rgb_to_uv_sse41(&r, &g, &b, &mut u0, &mut v0);
            rgba_32_packed_to_planar_16b_sse41(rgb.add(32), &mut r, &mut g, &mut b);
            convert_rgb_to_uv_sse41(&r, &g, &b, &mut u1, &mut v1);
            store_16(_mm_packus_epi16(u0, u1), u);
            store_16(_mm_packus_epi16(v0, v1), v);
            u = u.add(16);
            v = v.add(16);
            rgb = rgb.add(2 * 32);
        }
        if max_width < width {
            // left-over
            WebPConvertRGBA32ToUV_C(rgb, u, v, width - max_width);
        }
    }
}

//------------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
pub unsafe fn WebPInitConvertARGBToYUVSSE41() {
    unsafe {
        WebPConvertARGBToY = Some(convert_argb_to_y_sse41);
        WebPConvertARGBToUV = Some(convert_argb_to_uv_sse41);

        WebPConvertRGBToY = Some(convert_rgb_to_y_sse41);
        WebPConvertBGRToY = Some(convert_bgr_to_y_sse41);

        WebPConvertRGBA32ToUV = Some(convert_rgba32_to_uv_sse41);
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub fn WebPInitSamplersSSE41() {}

#[cfg(not(target_arch = "x86_64"))]
pub fn WebPInitConvertARGBToYUVSSE41() {}
