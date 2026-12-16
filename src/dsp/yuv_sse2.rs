// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! YUV->RGB conversion functions

#[cfg(target_feature = "sse2")]
use crate::dsp::{
    vp8_planar_to24b_sse2, vp8_rgb_to_y, vp8_yuv_to_argb, vp8_yuv_to_bgr, vp8_yuv_to_bgra,
    vp8_yuv_to_rgb, vp8_yuv_to_rgba, vp8l_32b_to_planar_sse2, WebPConvertARGBToUV,
    WebPConvertARGBToUV_C, WebPConvertARGBToY, WebPConvertBGRToY, WebPConvertRGBA32ToUV,
    WebPConvertRGBA32ToUV_C, WebPConvertRGBToY, WebPSamplers, YUV_FIX, YUV_HALF,
};
use crate::utils::webp_mem_to_i32;
use crate::webp::decode::WebpCspMode;
use libc::{c_char, c_int};

#[cfg(target_feature = "sse2")]
use std::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_add_epi32, _mm_adds_epu16, _mm_and_si128, _mm_avg_epu8,
    _mm_cvtsi32_si128, _mm_loadl_epi64, _mm_loadu_si128, _mm_madd_epi16, _mm_mulhi_epu16,
    _mm_or_si128, _mm_packs_epi32, _mm_packus_epi16, _mm_set1_epi16, _mm_set1_epi32, _mm_set1_epi8,
    _mm_set_epi16, _mm_setzero_si128, _mm_slli_epi16, _mm_srai_epi16, _mm_srai_epi32,
    _mm_srli_epi16, _mm_storeu_si128, _mm_sub_epi16, _mm_subs_epu16, _mm_unpackhi_epi16,
    _mm_unpackhi_epi64, _mm_unpackhi_epi8, _mm_unpacklo_epi16, _mm_unpacklo_epi64,
    _mm_unpacklo_epi8,
};

//-----------------------------------------------------------------------------
// Convert spans of 32 pixels to various RGB formats for the fancy upsampler.

/// These constants are 14b fixed-point version of ITU-R BT.601 constants.
/// R = (19077 * y             + 26149 * v - 14234) >> 6
/// G = (19077 * y -  6419 * u - 13320 * v +  8708) >> 6
/// B = (19077 * y + 33050 * u             - 17685) >> 6
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn convert_yuv444_to_rgb_sse2(
    y0: __m128i,
    u0: __m128i,
    v0: __m128i,
) -> (__m128i, __m128i, __m128i) {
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

        let y1 = _mm_mulhi_epu16(y0, k19077);

        let r0 = _mm_mulhi_epu16(v0, k26149);
        let r1 = _mm_sub_epi16(y1, k14234);
        let r2 = _mm_add_epi16(r1, r0);

        let g0 = _mm_mulhi_epu16(u0, k6419);
        let g1 = _mm_mulhi_epu16(v0, k13320);
        let g2 = _mm_add_epi16(y1, k8708);
        let g3 = _mm_add_epi16(g0, g1);
        let g4 = _mm_sub_epi16(g2, g3);

        // be careful with the saturated *unsigned* arithmetic here!
        let b0 = _mm_mulhi_epu16(u0, k33050);
        let b1 = _mm_adds_epu16(b0, y1);
        let b2 = _mm_subs_epu16(b1, k17685);

        // use logical shift for b2, which can be larger than 32767
        let r = _mm_srai_epi16(r2, 6); // range: [-14234, 30815]
        let g = _mm_srai_epi16(g4, 6); // range: [-10953, 27710]
        let b = _mm_srli_epi16(b2, 6); // range: [0, 34238]
        (r, g, b)
    }
}

/// Load the bytes into the *upper* part of 16b words. That's "<< 8", basically.
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn load_hi_16_sse2(src: *const u8) -> __m128i {
    unsafe {
        let zero = _mm_setzero_si128();
        _mm_unpacklo_epi8(zero, _mm_loadl_epi64(src as *const __m128i))
    }
}

/// Load and replicate the U/V samples
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn load_uv_hi_8_sse2(src: *const u8) -> __m128i {
    unsafe {
        let zero = _mm_setzero_si128();
        let tmp0 = _mm_cvtsi32_si128(webp_mem_to_i32(src));
        let tmp1 = _mm_unpacklo_epi8(zero, tmp0);
        _mm_unpacklo_epi16(tmp1, tmp1) // replicate samples
    }
}

/// Convert 8 samples of YUV444 to R/G/B
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn yuv444_to_rgb_sse2(
    y: *const u8,
    u: *const u8,
    v: *const u8,
) -> (__m128i, __m128i, __m128i) {
    unsafe {
        let y0 = load_hi_16_sse2(y);
        let u0 = load_hi_16_sse2(u);
        let v0 = load_hi_16_sse2(v);
        convert_yuv444_to_rgb_sse2(y0, u0, v0)
    }
}

/// Convert 8 samples of YUV420 to R/G/B
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn yuv420_to_rgb_sse2(
    y: *const u8,
    u: *const u8,
    v: *const u8,
) -> (__m128i, __m128i, __m128i) {
    unsafe {
        let y0 = load_hi_16_sse2(y);
        let u0 = load_uv_hi_8_sse2(u);
        let v0 = load_uv_hi_8_sse2(v);
        convert_yuv444_to_rgb_sse2(y0, u0, v0)
    }
}

/// Pack R/G/B/A results into 32b output.
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn pack_and_store4_sse2(r: __m128i, g: __m128i, b: __m128i, a: __m128i, dst: *mut u8) {
    unsafe {
        let rb = _mm_packus_epi16(r, b);
        let ga = _mm_packus_epi16(g, a);
        let rg = _mm_unpacklo_epi8(rb, ga);
        let ba = _mm_unpackhi_epi8(rb, ga);
        let rgba_lo = _mm_unpacklo_epi16(rg, ba);
        let rgba_hi = _mm_unpackhi_epi16(rg, ba);
        _mm_storeu_si128(dst as *mut __m128i, rgba_lo);
        _mm_storeu_si128(dst.add(16) as *mut __m128i, rgba_hi);
    }
}

/// Pack R/G/B/A results into 16b output.
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn pack_and_store_4444_sse2(
    r: __m128i,
    g: __m128i,
    b: __m128i,
    a: __m128i,
    dst: *mut u8,
) {
    unsafe {
        let (rg0, ba0) = if !cfg!(feature = "webp_swap_16bit_csp") {
            (_mm_packus_epi16(r, g), _mm_packus_epi16(b, a))
        } else {
            (_mm_packus_epi16(b, a), _mm_packus_epi16(r, g))
        };

        let mask_0xf0 = _mm_set1_epi8(0xf0u8 as c_char);
        let rb1 = _mm_unpacklo_epi8(rg0, ba0); // rbrbrbrbrb...
        let ga1 = _mm_unpackhi_epi8(rg0, ba0); // gagagagaga...
        let rb2 = _mm_and_si128(rb1, mask_0xf0);
        let ga2 = _mm_srli_epi16(_mm_and_si128(ga1, mask_0xf0), 4);
        let rgba4444 = _mm_or_si128(rb2, ga2);
        _mm_storeu_si128(dst as *mut __m128i, rgba4444);
    }
}

/// Pack R/G/B results into 16b output.
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn pack_and_store_565_sse2(r: __m128i, g: __m128i, b: __m128i, dst: *mut u8) {
    unsafe {
        let r0 = _mm_packus_epi16(r, r);
        let g0 = _mm_packus_epi16(g, g);
        let b0 = _mm_packus_epi16(b, b);
        let r1 = _mm_and_si128(r0, _mm_set1_epi8(0xf8u8 as c_char));
        let b1 = _mm_and_si128(_mm_srli_epi16(b0, 3), _mm_set1_epi8(0x1f));
        let g1 = _mm_srli_epi16(_mm_and_si128(g0, _mm_set1_epi8(0xe0u8 as c_char)), 5);
        let g2 = _mm_slli_epi16(_mm_and_si128(g0, _mm_set1_epi8(0x1c)), 3);
        let rg = _mm_or_si128(r1, g1);
        let gb = _mm_or_si128(g2, b1);
        let rgb565 = if !cfg!(feature = "webp_swap_16bit_csp") {
            _mm_unpacklo_epi8(rg, gb)
        } else {
            _mm_unpacklo_epi8(gb, rg)
        };
        _mm_storeu_si128(dst as *mut __m128i, rgb565);
    }
}

/// Pack the planar buffers
/// rrrr... rrrr... gggg... gggg... bbbb... bbbb....
/// triplet by triplet in the output buffer rgb as rgbrgbrgbrgb ...
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn planar_to_24b_sse2(in_: [__m128i; 6], rgb: *mut u8) {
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
        let [out0, out1, out2, out3, out4, out5] = vp8_planar_to24b_sse2(in_);

        _mm_storeu_si128(rgb.add(0) as *mut __m128i, out0);
        _mm_storeu_si128(rgb.add(16) as *mut __m128i, out1);
        _mm_storeu_si128(rgb.add(32) as *mut __m128i, out2);
        _mm_storeu_si128(rgb.add(48) as *mut __m128i, out3);
        _mm_storeu_si128(rgb.add(64) as *mut __m128i, out4);
        _mm_storeu_si128(rgb.add(80) as *mut __m128i, out5);
    }
}

/// Process 32 pixels and store the result (16b, 24b or 32b per pixel) in *dst.
#[inline(always)]
#[cfg(target_feature = "sse2")]
pub unsafe fn VP8YuvToRgba32_SSE2(
    y: *const u8,     /* WEBP_RESTRICT */
    u: *const u8,     /* WEBP_RESTRICT */
    v: *const u8,     /* WEBP_RESTRICT */
    mut dst: *mut u8, /* WEBP_RESTRICT */
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let alpha = _mm_set1_epi16(255);
        for n in (0..32).step_by(16) {
            let y_raw = _mm_loadu_si128(y.add(n) as *const __m128i);
            let u_raw = _mm_loadu_si128(u.add(n) as *const __m128i);
            let v_raw = _mm_loadu_si128(v.add(n) as *const __m128i);
            let (r0, g0, b0) = convert_yuv444_to_rgb_sse2(
                _mm_unpacklo_epi8(zero, y_raw),
                _mm_unpacklo_epi8(zero, u_raw),
                _mm_unpacklo_epi8(zero, v_raw),
            );
            pack_and_store4_sse2(r0, g0, b0, alpha, dst);
            let (r1, g1, b1) = convert_yuv444_to_rgb_sse2(
                _mm_unpackhi_epi8(zero, y_raw),
                _mm_unpackhi_epi8(zero, u_raw),
                _mm_unpackhi_epi8(zero, v_raw),
            );
            pack_and_store4_sse2(r1, g1, b1, alpha, dst.add(32));
            dst = dst.add(64);
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
pub unsafe fn VP8YuvToBgra32_SSE2(
    y: *const u8,     /* WEBP_RESTRICT */
    u: *const u8,     /* WEBP_RESTRICT */
    v: *const u8,     /* WEBP_RESTRICT */
    mut dst: *mut u8, /* WEBP_RESTRICT */
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let alpha = _mm_set1_epi16(255);
        for n in (0..32).step_by(16) {
            let y_raw = _mm_loadu_si128(y.add(n) as *const __m128i);
            let u_raw = _mm_loadu_si128(u.add(n) as *const __m128i);
            let v_raw = _mm_loadu_si128(v.add(n) as *const __m128i);
            let (r0, g0, b0) = convert_yuv444_to_rgb_sse2(
                _mm_unpacklo_epi8(zero, y_raw),
                _mm_unpacklo_epi8(zero, u_raw),
                _mm_unpacklo_epi8(zero, v_raw),
            );
            pack_and_store4_sse2(b0, g0, r0, alpha, dst);
            let (r1, g1, b1) = convert_yuv444_to_rgb_sse2(
                _mm_unpackhi_epi8(zero, y_raw),
                _mm_unpackhi_epi8(zero, u_raw),
                _mm_unpackhi_epi8(zero, v_raw),
            );
            pack_and_store4_sse2(b1, g1, r1, alpha, dst.add(32));
            dst = dst.add(64);
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
pub unsafe fn VP8YuvToArgb32_SSE2(
    y: *const u8,     /* WEBP_RESTRICT */
    u: *const u8,     /* WEBP_RESTRICT */
    v: *const u8,     /* WEBP_RESTRICT */
    mut dst: *mut u8, /* WEBP_RESTRICT */
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let alpha = _mm_set1_epi16(255);
        for n in (0..32).step_by(16) {
            let y_raw = _mm_loadu_si128(y.add(n) as *const __m128i);
            let u_raw = _mm_loadu_si128(u.add(n) as *const __m128i);
            let v_raw = _mm_loadu_si128(v.add(n) as *const __m128i);
            let (r0, g0, b0) = convert_yuv444_to_rgb_sse2(
                _mm_unpacklo_epi8(zero, y_raw),
                _mm_unpacklo_epi8(zero, u_raw),
                _mm_unpacklo_epi8(zero, v_raw),
            );
            pack_and_store4_sse2(alpha, r0, g0, b0, dst);
            let (r1, g1, b1) = convert_yuv444_to_rgb_sse2(
                _mm_unpackhi_epi8(zero, y_raw),
                _mm_unpackhi_epi8(zero, u_raw),
                _mm_unpackhi_epi8(zero, v_raw),
            );
            pack_and_store4_sse2(alpha, r1, g1, b1, dst.add(32));
            dst = dst.add(64);
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
pub unsafe fn VP8YuvToRgba444432_SSE2(
    y: *const u8,     /* WEBP_RESTRICT */
    u: *const u8,     /* WEBP_RESTRICT */
    v: *const u8,     /* WEBP_RESTRICT */
    mut dst: *mut u8, /* WEBP_RESTRICT */
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let alpha = _mm_set1_epi16(255);
        for n in (0..32).step_by(16) {
            let y_raw = _mm_loadu_si128(y.add(n) as *const __m128i);
            let u_raw = _mm_loadu_si128(u.add(n) as *const __m128i);
            let v_raw = _mm_loadu_si128(v.add(n) as *const __m128i);
            let (r0, g0, b0) = convert_yuv444_to_rgb_sse2(
                _mm_unpacklo_epi8(zero, y_raw),
                _mm_unpacklo_epi8(zero, u_raw),
                _mm_unpacklo_epi8(zero, v_raw),
            );
            pack_and_store_4444_sse2(r0, g0, b0, alpha, dst);
            let (r1, g1, b1) = convert_yuv444_to_rgb_sse2(
                _mm_unpackhi_epi8(zero, y_raw),
                _mm_unpackhi_epi8(zero, u_raw),
                _mm_unpackhi_epi8(zero, v_raw),
            );
            pack_and_store_4444_sse2(r1, g1, b1, alpha, dst.add(16));
            dst = dst.add(32);
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
pub unsafe fn VP8YuvToRgb56532_SSE2(
    y: *const u8,     /* WEBP_RESTRICT */
    u: *const u8,     /* WEBP_RESTRICT */
    v: *const u8,     /* WEBP_RESTRICT */
    mut dst: *mut u8, /* WEBP_RESTRICT */
) {
    unsafe {
        let zero = _mm_setzero_si128();
        for n in (0..32).step_by(16) {
            let y_raw = _mm_loadu_si128(y.add(n) as *const __m128i);
            let u_raw = _mm_loadu_si128(u.add(n) as *const __m128i);
            let v_raw = _mm_loadu_si128(v.add(n) as *const __m128i);
            let (r0, g0, b0) = convert_yuv444_to_rgb_sse2(
                _mm_unpacklo_epi8(zero, y_raw),
                _mm_unpacklo_epi8(zero, u_raw),
                _mm_unpacklo_epi8(zero, v_raw),
            );
            pack_and_store_565_sse2(r0, g0, b0, dst);
            let (r1, g1, b1) = convert_yuv444_to_rgb_sse2(
                _mm_unpackhi_epi8(zero, y_raw),
                _mm_unpackhi_epi8(zero, u_raw),
                _mm_unpackhi_epi8(zero, v_raw),
            );
            pack_and_store_565_sse2(r1, g1, b1, dst.add(16));
            dst = dst.add(32);
        }
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
pub unsafe fn VP8YuvToRgb32_SSE2(
    y: *const u8, /* WEBP_RESTRICT */
    u: *const u8, /* WEBP_RESTRICT */
    v: *const u8, /* WEBP_RESTRICT */
    dst: *mut u8, /* WEBP_RESTRICT */
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let y01 = _mm_loadu_si128(y as *const __m128i);
        let u01 = _mm_loadu_si128(u as *const __m128i);
        let v01 = _mm_loadu_si128(v as *const __m128i);
        let (r0, g0, b0) = convert_yuv444_to_rgb_sse2(
            _mm_unpacklo_epi8(zero, y01),
            _mm_unpacklo_epi8(zero, u01),
            _mm_unpacklo_epi8(zero, v01),
        );
        let (r1, g1, b1) = convert_yuv444_to_rgb_sse2(
            _mm_unpackhi_epi8(zero, y01),
            _mm_unpackhi_epi8(zero, u01),
            _mm_unpackhi_epi8(zero, v01),
        );
        let y23 = _mm_loadu_si128(y.add(16) as *const __m128i);
        let u23 = _mm_loadu_si128(u.add(16) as *const __m128i);
        let v23 = _mm_loadu_si128(v.add(16) as *const __m128i);
        let (r2, g2, b2) = convert_yuv444_to_rgb_sse2(
            _mm_unpacklo_epi8(zero, y23),
            _mm_unpacklo_epi8(zero, u23),
            _mm_unpacklo_epi8(zero, v23),
        );
        let (r3, g3, b3) = convert_yuv444_to_rgb_sse2(
            _mm_unpackhi_epi8(zero, y23),
            _mm_unpackhi_epi8(zero, u23),
            _mm_unpackhi_epi8(zero, v23),
        );

        // Cast to 8b and store as RRRRGGGGBBBB.
        let rgb0 = _mm_packus_epi16(r0, r1);
        let rgb1 = _mm_packus_epi16(r2, r3);
        let rgb2 = _mm_packus_epi16(g0, g1);
        let rgb3 = _mm_packus_epi16(g2, g3);
        let rgb4 = _mm_packus_epi16(b0, b1);
        let rgb5 = _mm_packus_epi16(b2, b3);

        // Pack as RGBRGBRGBRGB.
        planar_to_24b_sse2([rgb0, rgb1, rgb2, rgb3, rgb4, rgb5], dst);
    }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
pub unsafe fn VP8YuvToBgr32_SSE2(
    y: *const u8, /* WEBP_RESTRICT */
    u: *const u8, /* WEBP_RESTRICT */
    v: *const u8, /* WEBP_RESTRICT */
    dst: *mut u8, /* WEBP_RESTRICT */
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let y01 = _mm_loadu_si128(y as *const __m128i);
        let u01 = _mm_loadu_si128(u as *const __m128i);
        let v01 = _mm_loadu_si128(v as *const __m128i);
        let (r0, g0, b0) = convert_yuv444_to_rgb_sse2(
            _mm_unpacklo_epi8(zero, y01),
            _mm_unpacklo_epi8(zero, u01),
            _mm_unpacklo_epi8(zero, v01),
        );
        let (r1, g1, b1) = convert_yuv444_to_rgb_sse2(
            _mm_unpackhi_epi8(zero, y01),
            _mm_unpackhi_epi8(zero, u01),
            _mm_unpackhi_epi8(zero, v01),
        );
        let y23 = _mm_loadu_si128(y.add(16) as *const __m128i);
        let u23 = _mm_loadu_si128(u.add(16) as *const __m128i);
        let v23 = _mm_loadu_si128(v.add(16) as *const __m128i);
        let (r2, g2, b2) = convert_yuv444_to_rgb_sse2(
            _mm_unpacklo_epi8(zero, y23),
            _mm_unpacklo_epi8(zero, u23),
            _mm_unpacklo_epi8(zero, v23),
        );
        let (r3, g3, b3) = convert_yuv444_to_rgb_sse2(
            _mm_unpackhi_epi8(zero, y23),
            _mm_unpackhi_epi8(zero, u23),
            _mm_unpackhi_epi8(zero, v23),
        );

        // Cast to 8b and store as BBBBGGGGRRRR.
        let bgr0 = _mm_packus_epi16(b0, b1);
        let bgr1 = _mm_packus_epi16(b2, b3);
        let bgr2 = _mm_packus_epi16(g0, g1);
        let bgr3 = _mm_packus_epi16(g2, g3);
        let bgr4 = _mm_packus_epi16(r0, r1);
        let bgr5 = _mm_packus_epi16(r2, r3);

        // Pack as BGRBGRBGRBGR.
        planar_to_24b_sse2([bgr0, bgr1, bgr2, bgr3, bgr4, bgr5], dst);
    }
}

//-----------------------------------------------------------------------------
// Arbitrary-length row conversion functions

#[cfg(target_feature = "sse2")]
unsafe fn yuv_to_rgba_row_sse2(
    mut y: *const u8,
    mut u: *const u8,
    mut v: *const u8,
    mut dst: *mut u8,
    len: c_int,
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let alpha = _mm_set1_epi16(255);
        let mut n = 0;
        while n + 16 <= len {
            let y_raw = _mm_loadu_si128(y as *const __m128i);
            let u_16 = _mm_unpacklo_epi8(zero, _mm_loadl_epi64(u as *const __m128i));
            let v_16 = _mm_unpacklo_epi8(zero, _mm_loadl_epi64(v as *const __m128i));
            let (r0, g0, b0) = convert_yuv444_to_rgb_sse2(
                _mm_unpacklo_epi8(zero, y_raw),
                _mm_unpacklo_epi16(u_16, u_16),
                _mm_unpacklo_epi16(v_16, v_16),
            );
            pack_and_store4_sse2(r0, g0, b0, alpha, dst);
            let (r1, g1, b1) = convert_yuv444_to_rgb_sse2(
                _mm_unpackhi_epi8(zero, y_raw),
                _mm_unpackhi_epi16(u_16, u_16),
                _mm_unpackhi_epi16(v_16, v_16),
            );
            pack_and_store4_sse2(r1, g1, b1, alpha, dst.add(32));
            y = y.add(16);
            u = u.add(8);
            v = v.add(8);
            dst = dst.add(64);
            n += 16;
        }
        if n + 8 <= len {
            let (r, g, b) = yuv420_to_rgb_sse2(y, u, v);
            pack_and_store4_sse2(r, g, b, alpha, dst);
            y = y.add(8);
            u = u.add(4);
            v = v.add(4);
            dst = dst.add(32);
            n += 8;
        }
        while n < len {
            // Finish off
            vp8_yuv_to_rgba(*y, *u, *v, dst);
            dst = dst.add(4);
            y = y.add(1);
            u = u.add((n & 1) as usize);
            v = v.add((n & 1) as usize);
            n += 1;
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn yuv_to_bgra_row_sse2(
    mut y: *const u8, /* WEBP_RESTRICT */
    mut u: *const u8, /* WEBP_RESTRICT */
    mut v: *const u8, /* WEBP_RESTRICT */
    mut dst: *mut u8, /* WEBP_RESTRICT */
    len: c_int,
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let alpha = _mm_set1_epi16(255);
        let mut n = 0;
        while n + 16 <= len {
            let y_raw = _mm_loadu_si128(y as *const __m128i);
            let u_16 = _mm_unpacklo_epi8(zero, _mm_loadl_epi64(u as *const __m128i));
            let v_16 = _mm_unpacklo_epi8(zero, _mm_loadl_epi64(v as *const __m128i));
            let (r0, g0, b0) = convert_yuv444_to_rgb_sse2(
                _mm_unpacklo_epi8(zero, y_raw),
                _mm_unpacklo_epi16(u_16, u_16),
                _mm_unpacklo_epi16(v_16, v_16),
            );
            pack_and_store4_sse2(b0, g0, r0, alpha, dst);
            let (r1, g1, b1) = convert_yuv444_to_rgb_sse2(
                _mm_unpackhi_epi8(zero, y_raw),
                _mm_unpackhi_epi16(u_16, u_16),
                _mm_unpackhi_epi16(v_16, v_16),
            );
            pack_and_store4_sse2(b1, g1, r1, alpha, dst.add(32));
            y = y.add(16);
            u = u.add(8);
            v = v.add(8);
            dst = dst.add(64);
            n += 16;
        }
        if n + 8 <= len {
            let (r, g, b) = yuv420_to_rgb_sse2(y, u, v);
            pack_and_store4_sse2(b, g, r, alpha, dst);
            y = y.add(8);
            u = u.add(4);
            v = v.add(4);
            dst = dst.add(32);
            n += 8;
        }
        while n < len {
            // Finish off
            vp8_yuv_to_bgra(*y, *u, *v, dst);
            dst = dst.add(4);
            y = y.add(1);
            u = u.add((n & 1) as usize);
            v = v.add((n & 1) as usize);
            n += 1;
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn yuv_to_argb_row_sse2(
    mut y: *const u8, /* WEBP_RESTRICT */
    mut u: *const u8, /* WEBP_RESTRICT */
    mut v: *const u8, /* WEBP_RESTRICT */
    mut dst: *mut u8, /* WEBP_RESTRICT */
    len: c_int,
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let alpha = _mm_set1_epi16(255);
        let mut n = 0;
        while n + 16 <= len {
            let y_raw = _mm_loadu_si128(y as *const __m128i);
            let u_16 = _mm_unpacklo_epi8(zero, _mm_loadl_epi64(u as *const __m128i));
            let v_16 = _mm_unpacklo_epi8(zero, _mm_loadl_epi64(v as *const __m128i));
            let (r0, g0, b0) = convert_yuv444_to_rgb_sse2(
                _mm_unpacklo_epi8(zero, y_raw),
                _mm_unpacklo_epi16(u_16, u_16),
                _mm_unpacklo_epi16(v_16, v_16),
            );
            pack_and_store4_sse2(alpha, r0, g0, b0, dst);
            let (r1, g1, b1) = convert_yuv444_to_rgb_sse2(
                _mm_unpackhi_epi8(zero, y_raw),
                _mm_unpackhi_epi16(u_16, u_16),
                _mm_unpackhi_epi16(v_16, v_16),
            );
            pack_and_store4_sse2(alpha, r1, g1, b1, dst.add(32));
            y = y.add(16);
            u = u.add(8);
            v = v.add(8);
            dst = dst.add(64);
            n += 16;
        }
        if n + 8 <= len {
            let (r, g, b) = yuv420_to_rgb_sse2(y, u, v);
            pack_and_store4_sse2(alpha, r, g, b, dst);
            y = y.add(8);
            u = u.add(4);
            v = v.add(4);
            dst = dst.add(32);
            n += 8;
        }
        while n < len {
            // Finish off
            vp8_yuv_to_argb(*y, *u, *v, dst);
            dst = dst.add(4);
            y = y.add(1);
            u = u.add((n & 1) as usize);
            v = v.add((n & 1) as usize);
            n += 1;
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn yuv_to_rgb_row_sse2(
    mut y: *const u8, /* WEBP_RESTRICT */
    mut u: *const u8, /* WEBP_RESTRICT */
    mut v: *const u8, /* WEBP_RESTRICT */
    mut dst: *mut u8, /* WEBP_RESTRICT */
    len: c_int,
) {
    unsafe {
        let mut n = 0;
        while n + 32 <= len {
            let (r0, g0, b0) = yuv420_to_rgb_sse2(y, u, v);
            let (r1, g1, b1) = yuv420_to_rgb_sse2(y.add(8), u.add(4), v.add(4));
            let (r2, g2, b2) = yuv420_to_rgb_sse2(y.add(16), u.add(8), v.add(8));
            let (r3, g3, b3) = yuv420_to_rgb_sse2(y.add(24), u.add(12), v.add(12));

            // Cast to 8b and store as RRRRGGGGBBBB.
            let rgb0 = _mm_packus_epi16(r0, r1);
            let rgb1 = _mm_packus_epi16(r2, r3);
            let rgb2 = _mm_packus_epi16(g0, g1);
            let rgb3 = _mm_packus_epi16(g2, g3);
            let rgb4 = _mm_packus_epi16(b0, b1);
            let rgb5 = _mm_packus_epi16(b2, b3);

            // Pack as RGBRGBRGBRGB.
            planar_to_24b_sse2([rgb0, rgb1, rgb2, rgb3, rgb4, rgb5], dst);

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

#[cfg(target_feature = "sse2")]
unsafe fn yuv_to_bgr_row_sse2(
    mut y: *const u8, /* WEBP_RESTRICT */
    mut u: *const u8, /* WEBP_RESTRICT */
    mut v: *const u8, /* WEBP_RESTRICT */
    mut dst: *mut u8, /* WEBP_RESTRICT */
    len: c_int,
) {
    unsafe {
        let mut n = 0;
        while n + 32 <= len {
            let (r0, g0, b0) = yuv420_to_rgb_sse2(y, u, v);
            let (r1, g1, b1) = yuv420_to_rgb_sse2(y.add(8), u.add(4), v.add(4));
            let (r2, g2, b2) = yuv420_to_rgb_sse2(y.add(16), u.add(8), v.add(8));
            let (r3, g3, b3) = yuv420_to_rgb_sse2(y.add(24), u.add(12), v.add(12));

            // Cast to 8b and store as BBBBGGGGRRRR.
            let bgr0 = _mm_packus_epi16(b0, b1);
            let bgr1 = _mm_packus_epi16(b2, b3);
            let bgr2 = _mm_packus_epi16(g0, g1);
            let bgr3 = _mm_packus_epi16(g2, g3);
            let bgr4 = _mm_packus_epi16(r0, r1);
            let bgr5 = _mm_packus_epi16(r2, r3);

            // Pack as BGRBGRBGRBGR.
            planar_to_24b_sse2([bgr0, bgr1, bgr2, bgr3, bgr4, bgr5], dst);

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

#[cfg(target_feature = "sse2")]
pub unsafe fn WebPInitSamplersSSE2() {
    unsafe {
        WebPSamplers[WebpCspMode::MODE_RGB as usize] = Some(yuv_to_rgb_row_sse2);
        WebPSamplers[WebpCspMode::MODE_RGBA as usize] = Some(yuv_to_rgba_row_sse2);
        WebPSamplers[WebpCspMode::MODE_BGR as usize] = Some(yuv_to_bgr_row_sse2);
        WebPSamplers[WebpCspMode::MODE_BGRA as usize] = Some(yuv_to_bgra_row_sse2);
        WebPSamplers[WebpCspMode::MODE_ARGB as usize] = Some(yuv_to_argb_row_sse2);
    }
}

//------------------------------------------------------------------------------
// RGB24/32 -> YUV converters

/// Load eight 16b-words from *src.
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn load_16(src: *const u8) -> __m128i {
    unsafe { _mm_loadu_si128(src as *const __m128i) }
}

/// Store either 16b-words into *dst
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn store_16(v: __m128i, dst: *mut u8) {
    unsafe {
        _mm_storeu_si128(dst as *mut __m128i, v);
    }
}

/// Function that inserts a value of the second half of the in buffer in between
/// every two char of the first half.
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn rgb24_packed_to_planar_helper_sse2(in_: &[__m128i; 6], out: &mut [__m128i; 6]) {
    unsafe {
        out[0] = _mm_unpacklo_epi8(in_[0], in_[3]);
        out[1] = _mm_unpackhi_epi8(in_[0], in_[3]);
        out[2] = _mm_unpacklo_epi8(in_[1], in_[4]);
        out[3] = _mm_unpackhi_epi8(in_[1], in_[4]);
        out[4] = _mm_unpacklo_epi8(in_[2], in_[5]);
        out[5] = _mm_unpackhi_epi8(in_[2], in_[5]);
    }
}

/// Unpack the 8b input rgbrgbrgbrgb ... as contiguous registers:
/// rrrr... rrrr... gggg... gggg... bbbb... bbbb....
/// Similar to PlanarTo24bHelper(), but in reverse order.
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn rgb_packed_to_planar_sse2(
    rgb: *const u8, /* WEBP_RESTRICT */
    out: &mut [__m128i; 6],
) {
    unsafe {
        let mut tmp = [_mm_setzero_si128(); 6];
        tmp[0] = _mm_loadu_si128(rgb as *const __m128i);
        tmp[1] = _mm_loadu_si128(rgb.add(16) as *const __m128i);
        tmp[2] = _mm_loadu_si128(rgb.add(32) as *const __m128i);
        tmp[3] = _mm_loadu_si128(rgb.add(48) as *const __m128i);
        tmp[4] = _mm_loadu_si128(rgb.add(64) as *const __m128i);
        tmp[5] = _mm_loadu_si128(rgb.add(80) as *const __m128i);

        rgb24_packed_to_planar_helper_sse2(&tmp, out);
        rgb24_packed_to_planar_helper_sse2(out, &mut tmp);
        rgb24_packed_to_planar_helper_sse2(&tmp, out);
        rgb24_packed_to_planar_helper_sse2(out, &mut tmp);
        rgb24_packed_to_planar_helper_sse2(&tmp, out);
    }
}

/// Unpack the 8b input rgbargbargba... as contiguous registers:
/// rrrr... rrrr... gggg... gggg... bbbb... bbbb....
#[cfg(target_feature = "sse2")]
#[inline(always)]
unsafe fn rgba_packed_to_rgb_planar_sse2(
    rgba: *const u8, /* WEBP_RESTRICT */
    rgb: &mut [__m128i; 6],
) {
    unsafe {
        let a0 = _mm_loadu_si128(rgba.add(0) as *const __m128i);
        let a1 = _mm_loadu_si128(rgba.add(16) as *const __m128i);
        let a2 = _mm_loadu_si128(rgba.add(32) as *const __m128i);
        let a3 = _mm_loadu_si128(rgba.add(48) as *const __m128i);
        let a4 = _mm_loadu_si128(rgba.add(64) as *const __m128i);
        let a5 = _mm_loadu_si128(rgba.add(80) as *const __m128i);
        let a6 = _mm_loadu_si128(rgba.add(96) as *const __m128i);
        let a7 = _mm_loadu_si128(rgba.add(112) as *const __m128i);
        let [_, a1, a2, a3] = vp8l_32b_to_planar_sse2([a0, a1, a2, a3]);
        rgb[0] = a3;
        rgb[2] = a2;
        rgb[4] = a1;
        let [_, a5, a6, a7] = vp8l_32b_to_planar_sse2([a4, a5, a6, a7]);
        rgb[1] = a7;
        rgb[3] = a6;
        rgb[5] = a5;
    }
}

/// Unpack the 8b input argbargbargb... as contiguous registers:
/// 0r0r0r... 0r0r0r... 0g0g0g... 0g0g0g0... 0b0b0b... 0b0b0b....
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn rgb32_packed_to_planar16_sse2(
    argb: *const u32, /* WEBP_RESTRICT */
    rgb: &mut [__m128i; 6],
) {
    unsafe {
        let zero = _mm_setzero_si128();
        let a0 = load_16(argb as *const u8);
        let a1 = load_16(argb.add(4) as *const u8);
        let a2 = load_16(argb.add(8) as *const u8);
        let a3 = load_16(argb.add(12) as *const u8);
        let [_, a1, a2, a3] = vp8l_32b_to_planar_sse2([a0, a1, a2, a3]);
        rgb[0] = _mm_unpacklo_epi8(a1, zero);
        rgb[1] = _mm_unpackhi_epi8(a1, zero);
        rgb[2] = _mm_unpacklo_epi8(a2, zero);
        rgb[3] = _mm_unpackhi_epi8(a2, zero);
        rgb[4] = _mm_unpacklo_epi8(a3, zero);
        rgb[5] = _mm_unpackhi_epi8(a3, zero);
    }
}

/// This function computes (rg * mult_rg + gb * mult_gb + rounder) >> descale_fix
#[inline(always)]
#[cfg(target_feature = "sse2")]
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

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn mk_cst_16(a: i16, b: i16) -> __m128i {
    unsafe { _mm_set_epi16(b, a, b, a, b, a, b, a) }
}

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn convert_rgb_to_y_impl_sse2(r: &__m128i, g: &__m128i, b: &__m128i, y: &mut __m128i) {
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

#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn convert_rgb_to_uv_sse2(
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

#[cfg(target_feature = "sse2")]
#[inline(always)]
unsafe fn convert_rgb_to_y_helper_sse2(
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
            convert_rgb_to_y_impl_sse2(&r, &g, &b, &mut y0);

            // Convert to 16-bit Y.
            let r = _mm_unpackhi_epi8(rgb_plane[if swap_rb { 4 } else { 0 } + j], zero);
            let g = _mm_unpackhi_epi8(rgb_plane[2 + j], zero);
            let b = _mm_unpackhi_epi8(rgb_plane[if swap_rb { 0 } else { 4 } + j], zero);
            convert_rgb_to_y_impl_sse2(&r, &g, &b, &mut y1);

            // Cast to 8-bit and store.
            store_16(_mm_packus_epi16(y0, y1), y.add(*i as usize));
            *i += 16;
        }
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn convert_rgb_to_y_sse2(
    mut rgb: *const u8, /* WEBP_RESTRICT */
    mut y: *mut u8,     /* WEBP_RESTRICT */
    width: c_int,
    step: c_int,
) {
    unsafe {
        let max_width = width & !31;
        let mut i = 0;
        if step == 3 {
            while i < max_width {
                let mut rgb_plane = [_mm_setzero_si128(); 6];
                rgb_packed_to_planar_sse2(rgb, &mut rgb_plane);
                convert_rgb_to_y_helper_sse2(&rgb_plane, /* swap_rb= */ false, &mut i, y);
                rgb = rgb.add(3 * 16 * 2);
            }
        } else {
            while i < max_width {
                let mut rgb_plane = [_mm_setzero_si128(); 6];
                rgba_packed_to_rgb_planar_sse2(rgb, &mut rgb_plane);
                convert_rgb_to_y_helper_sse2(&rgb_plane, /* swap_rb= */ false, &mut i, y);
                rgb = rgb.add(4 * 16 * 2);
            }
        }
        while i < width {
            // left-over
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

#[cfg(target_feature = "sse2")]
unsafe fn convert_bgr_to_y_sse2(
    mut bgr: *const u8, /* WEBP_RESTRICT */
    mut y: *mut u8,     /* WEBP_RESTRICT */
    width: c_int,
    step: c_int,
) {
    unsafe {
        let max_width = width & !31;
        let mut i = 0;
        if step == 3 {
            while i < max_width {
                let mut bgr_plane = [_mm_setzero_si128(); 6];
                rgb_packed_to_planar_sse2(bgr, &mut bgr_plane);
                convert_rgb_to_y_helper_sse2(&bgr_plane, /* swap_rb= */ true, &mut i, y);
                bgr = bgr.add(3 * 16 * 2);
            }
        } else {
            while i < max_width {
                let mut bgr_plane = [_mm_setzero_si128(); 6];
                rgba_packed_to_rgb_planar_sse2(bgr, &mut bgr_plane);
                convert_rgb_to_y_helper_sse2(&bgr_plane, /* swap_rb= */ true, &mut i, y);
                bgr = bgr.add(4 * 16 * 2);
            }
        }
        while i < width {
            // left-over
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

#[cfg(target_feature = "sse2")]
unsafe fn convert_argb_to_y_sse2(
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
            rgb32_packed_to_planar16_sse2(argb.add(i as usize), &mut rgb);
            convert_rgb_to_y_impl_sse2(&rgb[0], &rgb[2], &rgb[4], &mut y0);
            convert_rgb_to_y_impl_sse2(&rgb[1], &rgb[3], &rgb[5], &mut y1);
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
#[cfg(target_feature = "sse2")]
unsafe fn horizontal_add_pack_sse2(a: __m128i, b: __m128i, out: &mut __m128i) {
    unsafe {
        let k2 = _mm_set1_epi16(2);
        let c = _mm_madd_epi16(a, k2);
        let d = _mm_madd_epi16(b, k2);
        *out = _mm_packs_epi32(c, d)
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn convert_argb_to_uv_sse2(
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

            rgb32_packed_to_planar16_sse2(argb.add(i as usize), &mut rgb);
            horizontal_add_pack_sse2(rgb[0], rgb[1], &mut rgb[0]);
            horizontal_add_pack_sse2(rgb[2], rgb[3], &mut rgb[2]);
            horizontal_add_pack_sse2(rgb[4], rgb[5], &mut rgb[4]);
            convert_rgb_to_uv_sse2(&rgb[0], &rgb[2], &rgb[4], &mut u0, &mut v0);

            rgb32_packed_to_planar16_sse2(argb.add((i + 16) as usize), &mut rgb);
            horizontal_add_pack_sse2(rgb[0], rgb[1], &mut rgb[0]);
            horizontal_add_pack_sse2(rgb[2], rgb[3], &mut rgb[2]);
            horizontal_add_pack_sse2(rgb[4], rgb[5], &mut rgb[4]);
            convert_rgb_to_uv_sse2(&rgb[0], &rgb[2], &rgb[4], &mut u1, &mut v1);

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
#[inline(always)]
#[cfg(target_feature = "sse2")]
unsafe fn rgba_32_packed_to_planar_16b_sse2(
    rgbx: *const u16, /* WEBP_RESTRICT */
    r: &mut __m128i,
    g: &mut __m128i,
    b: &mut __m128i,
) {
    unsafe {
        let in0 = load_16(rgbx as *const u8); // r0 | g0 | b0 |x| r1 | g1 | b1 |x
        let in1 = load_16(rgbx.add(8) as *const u8); // r2 | g2 | b2 |x| r3 | g3 | b3 |x
        let in2 = load_16(rgbx.add(16) as *const u8); // r4 | ...
        let in3 = load_16(rgbx.add(24) as *const u8); // r6 | ...
                                                      // column-wise transpose
        let a0 = _mm_unpacklo_epi16(in0, in1);
        let a1 = _mm_unpackhi_epi16(in0, in1);
        let a2 = _mm_unpacklo_epi16(in2, in3);
        let a3 = _mm_unpackhi_epi16(in2, in3);
        let b0 = _mm_unpacklo_epi16(a0, a1); // r0 r1 r2 r3 | g0 g1 ..
        let b1 = _mm_unpackhi_epi16(a0, a1); // b0 b1 b2 b3 | x x x x
        let b2 = _mm_unpacklo_epi16(a2, a3); // r4 r5 r6 r7 | g4 g5 ..
        let b3 = _mm_unpackhi_epi16(a2, a3); // b4 b5 b6 b7 | x x x x
        *r = _mm_unpacklo_epi64(b0, b2);
        *g = _mm_unpackhi_epi64(b0, b2);
        *b = _mm_unpacklo_epi64(b1, b3);
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn convert_rgba32_to_uv_sse2(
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

            rgba_32_packed_to_planar_16b_sse2(rgb, &mut r, &mut g, &mut b);
            convert_rgb_to_uv_sse2(&r, &g, &b, &mut u0, &mut v0);
            rgba_32_packed_to_planar_16b_sse2(rgb.add(32), &mut r, &mut g, &mut b);
            convert_rgb_to_uv_sse2(&r, &g, &b, &mut u1, &mut v1);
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

#[cfg(target_feature = "sse2")]
pub unsafe fn WebPInitConvertARGBToYUVSSE2() {
    unsafe {
        WebPConvertARGBToY = Some(convert_argb_to_y_sse2);
        WebPConvertARGBToUV = Some(convert_argb_to_uv_sse2);

        WebPConvertRGBToY = Some(convert_rgb_to_y_sse2);
        WebPConvertBGRToY = Some(convert_bgr_to_y_sse2);

        WebPConvertRGBA32ToUV = Some(convert_rgba32_to_uv_sse2);
    }
}

#[cfg(not(target_feature = "sse2"))]
pub fn WebPInitSamplersSSE2() {}

#[cfg(not(target_feature = "sse2"))]
pub fn WebPInitConvertARGBToYUVSSE2() {}

// This test module is added as a part of the Rust port.
#[cfg(test)]
#[cfg(target_feature = "sse2")]
mod tests {
    use super::*;
    use crate::dsp::yuv::{
        vp8_rgb_to_u, vp8_rgb_to_v, vp8_rgb_to_y, vp8_yuv_to_argb, vp8_yuv_to_bgr, vp8_yuv_to_bgra,
        vp8_yuv_to_rgb, vp8_yuv_to_rgb565, vp8_yuv_to_rgba, vp8_yuv_to_rgba4444, YUV_HALF,
    };
    use googletest::prelude::*;

    /// A pseudo-random number generator for tests.
    struct Prng {
        state: u32,
    }

    impl Prng {
        fn new(seed: u32) -> Self {
            Self { state: seed }
        }

        fn next(&mut self) -> u8 {
            self.state = self.state.wrapping_mul(1103515245).wrapping_add(12345);
            ((self.state >> 16) & 0xFF) as u8
        }

        fn bytes(&mut self, len: usize) -> Vec<u8> {
            (0..len).map(|_| self.next()).collect()
        }
    }

    #[test]
    fn test_vp8_yuv_to_rgba32_sse2() {
        let mut rng = Prng::new(1);
        let y = rng.bytes(32);
        let u = rng.bytes(32);
        let v = rng.bytes(32);
        let mut dst = vec![0u8; 32 * 4];
        let mut expected = vec![0u8; 32 * 4];

        unsafe {
            VP8YuvToRgba32_SSE2(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst.as_mut_ptr());
        }

        for i in 0..32 {
            unsafe {
                vp8_yuv_to_rgba(y[i], u[i], v[i], expected.as_mut_ptr().add(i * 4));
            }
        }

        assert_that!(dst, eq(&expected));
    }

    #[test]
    fn test_vp8_yuv_to_bgra32_sse2() {
        let mut rng = Prng::new(2);
        let y = rng.bytes(32);
        let u = rng.bytes(32);
        let v = rng.bytes(32);
        let mut dst = vec![0u8; 32 * 4];
        let mut expected = vec![0u8; 32 * 4];

        unsafe {
            VP8YuvToBgra32_SSE2(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst.as_mut_ptr());
        }

        for i in 0..32 {
            unsafe {
                vp8_yuv_to_bgra(y[i], u[i], v[i], expected.as_mut_ptr().add(i * 4));
            }
        }

        assert_that!(dst, eq(&expected));
    }

    #[test]
    fn test_vp8_yuv_to_argb32_sse2() {
        let mut rng = Prng::new(3);
        let y = rng.bytes(32);
        let u = rng.bytes(32);
        let v = rng.bytes(32);
        let mut dst = vec![0u8; 32 * 4];
        let mut expected = vec![0u8; 32 * 4];

        unsafe {
            VP8YuvToArgb32_SSE2(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst.as_mut_ptr());
        }

        for i in 0..32 {
            unsafe {
                vp8_yuv_to_argb(y[i], u[i], v[i], expected.as_mut_ptr().add(i * 4));
            }
        }

        assert_that!(dst, eq(&expected));
    }

    #[test]
    fn test_vp8_yuv_to_rgba444432_sse2() {
        let mut rng = Prng::new(4);
        let y = rng.bytes(32);
        let u = rng.bytes(32);
        let v = rng.bytes(32);
        let mut dst = vec![0u8; 32 * 2];
        let mut expected = vec![0u8; 32 * 2];

        unsafe {
            VP8YuvToRgba444432_SSE2(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst.as_mut_ptr());
        }

        for i in 0..32 {
            unsafe {
                vp8_yuv_to_rgba4444(
                    y[i] as c_int,
                    u[i] as c_int,
                    v[i] as c_int,
                    expected.as_mut_ptr().add(i * 2),
                );
            }
        }

        assert_that!(dst, eq(&expected));
    }

    #[test]
    fn test_vp8_yuv_to_rgb56532_sse2() {
        let mut rng = Prng::new(5);
        let y = rng.bytes(32);
        let u = rng.bytes(32);
        let v = rng.bytes(32);
        let mut dst = vec![0u8; 32 * 2];
        let mut expected = vec![0u8; 32 * 2];

        unsafe {
            VP8YuvToRgb56532_SSE2(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst.as_mut_ptr());
        }

        for i in 0..32 {
            unsafe {
                vp8_yuv_to_rgb565(
                    y[i] as c_int,
                    u[i] as c_int,
                    v[i] as c_int,
                    expected.as_mut_ptr().add(i * 2),
                );
            }
        }

        assert_that!(dst, eq(&expected));
    }

    #[test]
    fn test_vp8_yuv_to_rgb32_sse2() {
        let mut rng = Prng::new(6);
        let y = rng.bytes(32);
        let u = rng.bytes(32);
        let v = rng.bytes(32);
        let mut dst = vec![0u8; 32 * 3];
        let mut expected = vec![0u8; 32 * 3];

        unsafe {
            VP8YuvToRgb32_SSE2(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst.as_mut_ptr());
        }

        for i in 0..32 {
            unsafe {
                vp8_yuv_to_rgb(
                    y[i] as c_int,
                    u[i] as c_int,
                    v[i] as c_int,
                    expected.as_mut_ptr().add(i * 3),
                );
            }
        }

        assert_that!(dst, eq(&expected));
    }

    #[test]
    fn test_vp8_yuv_to_bgr32_sse2() {
        let mut rng = Prng::new(7);
        let y = rng.bytes(32);
        let u = rng.bytes(32);
        let v = rng.bytes(32);
        let mut dst = vec![0u8; 32 * 3];
        let mut expected = vec![0u8; 32 * 3];

        unsafe {
            VP8YuvToBgr32_SSE2(y.as_ptr(), u.as_ptr(), v.as_ptr(), dst.as_mut_ptr());
        }

        for i in 0..32 {
            unsafe {
                vp8_yuv_to_bgr(
                    y[i] as c_int,
                    u[i] as c_int,
                    v[i] as c_int,
                    expected.as_mut_ptr().add(i * 3),
                );
            }
        }

        assert_that!(dst, eq(&expected));
    }

    #[test]
    fn test_convert_argb_to_y_sse2() {
        let mut rng = Prng::new(8);
        let width = 64;
        let mut argb = vec![0u32; width];
        for i in 0..width {
            argb[i] = rng.next() as u32
                | ((rng.next() as u32) << 8)
                | ((rng.next() as u32) << 16)
                | ((rng.next() as u32) << 24);
        }
        let mut y = vec![0u8; width];
        let mut expected = vec![0u8; width];

        unsafe {
            convert_argb_to_y_sse2(argb.as_ptr(), y.as_mut_ptr(), width as c_int);
        }

        for i in 0..width {
            let p = argb[i];
            let r = (p >> 16) & 0xff;
            let g = (p >> 8) & 0xff;
            let b = p & 0xff;
            expected[i] = vp8_rgb_to_y(r as c_int, g as c_int, b as c_int, YUV_HALF) as u8;
        }

        assert_that!(y, eq(&expected));
    }

    #[test]
    fn test_convert_rgb_to_y_sse2() {
        let mut rng = Prng::new(9);
        for step in [3, 4] {
            let width = 64;
            let rgb = rng.bytes(width * step);
            let mut y = vec![0u8; width];
            let mut expected = vec![0u8; width];

            unsafe {
                convert_rgb_to_y_sse2(rgb.as_ptr(), y.as_mut_ptr(), width as c_int, step as c_int);
            }

            for i in 0..width {
                let r = rgb[step * i];
                let g = rgb[step * i + 1];
                let b = rgb[step * i + 2];
                expected[i] = vp8_rgb_to_y(r as c_int, g as c_int, b as c_int, YUV_HALF) as u8;
            }

            assert_that!(y, eq(&expected));
        }
    }

    #[test]
    fn test_convert_bgr_to_y_sse2() {
        let mut rng = Prng::new(10);
        for step in [3, 4] {
            let width = 64;
            let bgr = rng.bytes(width * step);
            let mut y = vec![0u8; width];
            let mut expected = vec![0u8; width];

            unsafe {
                convert_bgr_to_y_sse2(bgr.as_ptr(), y.as_mut_ptr(), width as c_int, step as c_int);
            }

            for i in 0..width {
                let b = bgr[step * i];
                let g = bgr[step * i + 1];
                let r = bgr[step * i + 2];
                expected[i] = vp8_rgb_to_y(r as c_int, g as c_int, b as c_int, YUV_HALF) as u8;
            }

            assert_that!(y, eq(&expected));
        }
    }

    #[test]
    fn test_convert_argb_to_uv_sse2() {
        let mut rng = Prng::new(11);
        let width = 64;
        let mut argb = vec![0u32; width];
        for i in 0..width {
            argb[i] = rng.next() as u32
                | ((rng.next() as u32) << 8)
                | ((rng.next() as u32) << 16)
                | ((rng.next() as u32) << 24);
        }
        let uv_width = (width + 1) / 2;
        let mut u = vec![0u8; uv_width];
        let mut v = vec![0u8; uv_width];
        let mut expected_u = vec![0u8; uv_width];
        let mut expected_v = vec![0u8; uv_width];

        // Test with do_store = 1
        unsafe {
            convert_argb_to_uv_sse2(
                argb.as_ptr(),
                u.as_mut_ptr(),
                v.as_mut_ptr(),
                width as c_int,
                1,
            );
        }

        for i in 0..uv_width {
            let i2 = 2 * i;
            let p0 = argb[i2];
            let p1 = if i2 + 1 < width { argb[i2 + 1] } else { p0 };

            let r = ((p0 >> 16) & 0xff) + ((p1 >> 16) & 0xff);
            let g = ((p0 >> 8) & 0xff) + ((p1 >> 8) & 0xff);
            let b = (p0 & 0xff) + (p1 & 0xff);

            let v0 = p0;
            let v1 = p1;
            let r = ((v0 >> 15) & 0x1fe) + ((v1 >> 15) & 0x1fe);
            let g = ((v0 >> 7) & 0x1fe) + ((v1 >> 7) & 0x1fe);
            let b = ((v0 << 1) & 0x1fe) + ((v1 << 1) & 0x1fe);

            let tmp_u = vp8_rgb_to_u(r as c_int, g as c_int, b as c_int, YUV_HALF << 2);
            let tmp_v = vp8_rgb_to_v(r as c_int, g as c_int, b as c_int, YUV_HALF << 2);

            expected_u[i] = tmp_u as u8;
            expected_v[i] = tmp_v as u8;
        }

        assert_that!(u, eq(&expected_u));
        assert_that!(v, eq(&expected_v));

        // Test with do_store = 0 (average)
        // Initialize u/v with something
        for i in 0..uv_width {
            u[i] = 100;
            v[i] = 200;
        }

        unsafe {
            convert_argb_to_uv_sse2(
                argb.as_ptr(),
                u.as_mut_ptr(),
                v.as_mut_ptr(),
                width as c_int,
                0,
            );
        }

        for i in 0..uv_width {
            // Recompute tmp_u/v as above
            let i2 = 2 * i;
            let p0 = argb[i2];
            let p1 = if i2 + 1 < width { argb[i2 + 1] } else { p0 };

            let v0 = p0;
            let v1 = p1;
            let r = ((v0 >> 15) & 0x1fe) + ((v1 >> 15) & 0x1fe);
            let g = ((v0 >> 7) & 0x1fe) + ((v1 >> 7) & 0x1fe);
            let b = ((v0 << 1) & 0x1fe) + ((v1 << 1) & 0x1fe);

            let tmp_u = vp8_rgb_to_u(r as c_int, g as c_int, b as c_int, YUV_HALF << 2);
            let tmp_v = vp8_rgb_to_v(r as c_int, g as c_int, b as c_int, YUV_HALF << 2);

            // Average with previous value (100 and 200)
            expected_u[i] = ((100 + tmp_u + 1) >> 1) as u8;
            expected_v[i] = ((200 + tmp_v + 1) >> 1) as u8;
        }

        assert_that!(u, eq(&expected_u));
        assert_that!(v, eq(&expected_v));
    }

    #[test]
    fn test_convert_rgba32_to_uv_sse2() {
        let width = 64;
        let mut rgba = vec![0u16; width * 4];
        for i in 0..width {
            let r = (i * 3) as u16;
            let g = (i * 5) as u16;
            let b = (i * 7) as u16;
            let a = 0xFFFF;
            rgba[4 * i] = r;
            rgba[4 * i + 1] = g;
            rgba[4 * i + 2] = b;
            rgba[4 * i + 3] = a;
        }

        let mut u = vec![0u8; width];
        let mut v = vec![0u8; width];
        let mut expected_u = vec![0u8; width];
        let mut expected_v = vec![0u8; width];

        unsafe {
            convert_rgba32_to_uv_sse2(
                rgba.as_ptr(),
                u.as_mut_ptr(),
                v.as_mut_ptr(),
                width as c_int,
            );
        }

        for i in 0..width {
            let r = rgba[4 * i];
            let g = rgba[4 * i + 1];
            let b = rgba[4 * i + 2];

            expected_u[i] = vp8_rgb_to_u(r as c_int, g as c_int, b as c_int, YUV_HALF << 2) as u8;
            expected_v[i] = vp8_rgb_to_v(r as c_int, g as c_int, b as c_int, YUV_HALF << 2) as u8;
        }

        assert_that!(u, eq(&expected_u));
        assert_that!(v, eq(&expected_v));
    }
}
