// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! YUV to RGB upsampling functions.

#![allow(edition_2024_expr_fragment_specifier)]

use crate::dsp::upsampling_neon::WebPInitUpsamplersNEON;
use crate::dsp::upsampling_sse41::WebPInitYUV444ConvertersSSE41;
use crate::dsp::{
    vp8_yuv_to_argb, vp8_yuv_to_bgr, vp8_yuv_to_bgra, vp8_yuv_to_rgb, vp8_yuv_to_rgb565,
    vp8_yuv_to_rgba, vp8_yuv_to_rgba4444, CPUFeature, VP8GetCPUInfo, WebPInitUpsamplersSSE2,
    WebPInitUpsamplersSSE41, WebPInitYUV444ConvertersSSE2, WebPUpsampleLinePairFunc,
    WebPYUV444Converter, WEBP_NEON_OMIT_C_CODE,
};
use crate::webp::decode::WebpCspMode;
use crate::webp_dsp_init_func;
use libc::c_int;

//------------------------------------------------------------------------------
// Fancy upsampler

/// Fancy upsampling functions to convert YUV to RGB
#[unsafe(export_name = prefix!(WebPUpsamplers))]
#[cfg(feature = "fancy_upsampling")]
pub static mut WebPUpsamplers: [WebPUpsampleLinePairFunc; WebpCspMode::MODE_LAST as usize] =
    [None; WebpCspMode::MODE_LAST as usize];

// Given samples laid out in a square as:
//  [a b]
//  [c d]
// we interpolate u/v as:
//  ([9*a + 3*b + 3*c +   d    3*a + 9*b + 3*c +   d] + [8 8]) / 16
//  ([3*a +   b + 9*c + 3*d      a + 3*b + 3*c + 9*d]   [8 8]) / 16

/// We process u and v together stashed into 32bit (16bit each).
#[inline(always)]
fn load_uv(u: u8, v: u8) -> u32 {
    (u as u32) | ((v as u32) << 16)
}

#[cfg(feature = "fancy_upsampling")]
macro_rules! upsample_func {
    ($func_name:ident, $func:ident, $xstep:expr, $func_type:ty) => {
        pub unsafe extern "C" fn $func_name(
            top_y: *const u8,    /* WEBP_RESTRICT */
            bottom_y: *const u8, /* WEBP_RESTRICT */
            top_u: *const u8,    /* WEBP_RESTRICT */
            top_v: *const u8,    /* WEBP_RESTRICT */
            cur_u: *const u8,    /* WEBP_RESTRICT */
            cur_v: *const u8,    /* WEBP_RESTRICT */
            top_dst: *mut u8,    /* WEBP_RESTRICT */
            bottom_dst: *mut u8, /* WEBP_RESTRICT */
            len: c_int,
        ) {
            unsafe {
                let last_pixel_pair = (len - 1) >> 1;
                let mut tl_uv = load_uv(*top_u, *top_v);   /* top-left sample */
                let mut l_uv = load_uv(*cur_u, *cur_v);   /* left-sample */
                debug_assert!(!top_y.is_null());
                {
                    let uv0 = (3 * tl_uv + l_uv + 0x00020002) >> 2;
                    $func(
                        *top_y.offset(0) as $func_type,
                        (uv0 & 0xff) as $func_type,
                        (uv0 >> 16) as $func_type,
                        top_dst,
                    );
                }
                if !bottom_y.is_null() {
                    let uv0 = (3 * l_uv + tl_uv + 0x00020002) >> 2;
                    $func(
                        *bottom_y.offset(0) as $func_type,
                        (uv0 & 0xff) as $func_type,
                        (uv0 >> 16) as $func_type,
                        bottom_dst,
                    );
                }
                for x in 1..=last_pixel_pair {
                    let t_uv =
                         load_uv(*top_u.offset(x as isize), *top_v.offset(x as isize));  /* top sample */
                    let uv =
                        load_uv(*cur_u.offset(x as isize), *cur_v.offset(x as isize));  /* sample */
                    // precompute invariant values associated with first and second diagonals
                    let avg = tl_uv + t_uv + l_uv + uv + 0x00080008;
                    let diag_12 = (avg + 2 * (t_uv + l_uv)) >> 3;
                    let diag_03 = (avg + 2 * (tl_uv + uv)) >> 3;
                    {
                        let uv0 = (diag_12 + tl_uv) >> 1;
                        let uv1 = (diag_03 + t_uv) >> 1;
                        $func(
                            *top_y.offset(2 * x as isize - 1) as $func_type,
                            (uv0 & 0xff) as $func_type,
                            (uv0 >> 16) as $func_type,
                            top_dst.offset((2 * x as isize - 1) * $xstep),
                        );
                        $func(
                            *top_y.offset(2 * x as isize - 0) as $func_type,
                            (uv1 & 0xff) as $func_type,
                            (uv1 >> 16) as $func_type,
                            top_dst.offset((2 * x as isize - 0) * $xstep),
                        );
                    }
                    if !bottom_y.is_null() {
                        let uv0 = (diag_03 + l_uv) >> 1;
                        let uv1 = (diag_12 + uv) >> 1;
                        $func(
                            *bottom_y.offset(2 * x as isize - 1) as $func_type,
                            (uv0 & 0xff) as $func_type,
                            (uv0 >> 16) as $func_type,
                            bottom_dst.offset((2 * x as isize - 1) * $xstep),
                        );
                        $func(
                            *bottom_y.offset(2 * x as isize - 0) as $func_type,
                            (uv1 & 0xff) as $func_type,
                            (uv1 >> 16) as $func_type,
                            bottom_dst.offset((2 * x as isize - 0) * $xstep),
                        );
                    }
                    tl_uv = t_uv;
                    l_uv = uv;
                }
                if (len & 1) == 0 {
                    {
                        let uv0 = (3 * tl_uv + l_uv + 0x00020002) >> 2;
                        $func(
                            *top_y.offset(len as isize - 1) as $func_type,
                            (uv0 & 0xff) as $func_type,
                            (uv0 >> 16) as $func_type,
                            top_dst.offset((len as isize - 1) * $xstep),
                        );
                    }
                    if !bottom_y.is_null() {
                        let uv0 = (3 * l_uv + tl_uv + 0x00020002) >> 2;
                        $func(
                            *bottom_y.offset(len as isize - 1) as $func_type,
                            (uv0 & 0xff) as $func_type,
                            (uv0 >> 16) as $func_type,
                            bottom_dst.offset((len as isize - 1) * $xstep),
                        );
                    }
                }
            }
        }
    };
}

// All variants implemented.
#[cfg(feature = "fancy_upsampling")]
upsample_func!(upsample_rgba_line_pair_rust, vp8_yuv_to_rgba, 4, u8);
#[cfg(feature = "fancy_upsampling")]
upsample_func!(upsample_bgra_line_pair_rust, vp8_yuv_to_bgra, 4, u8);

#[cfg(all(feature = "fancy_upsampling", not(feature = "webp_reduce_csp")))]
upsample_func!(upsample_argb_line_pair_rust, vp8_yuv_to_argb, 4, u8);
#[cfg(all(feature = "fancy_upsampling", not(feature = "webp_reduce_csp")))]
upsample_func!(upsample_rgb_line_pair_rust, vp8_yuv_to_rgb, 3, c_int);
#[cfg(all(feature = "fancy_upsampling", not(feature = "webp_reduce_csp")))]
upsample_func!(upsample_bgr_line_pair_rust, vp8_yuv_to_bgr, 3, c_int);
#[cfg(all(feature = "fancy_upsampling", not(feature = "webp_reduce_csp")))]
upsample_func!(upsample_rgba4444_line_pair_rust, vp8_yuv_to_rgba4444, 2, c_int);
#[cfg(all(feature = "fancy_upsampling", not(feature = "webp_reduce_csp")))]
upsample_func!(upsample_rgb565_line_pair_rust, vp8_yuv_to_rgb565, 2, c_int);

#[cfg(all(feature = "fancy_upsampling", feature = "webp_reduce_csp"))]
unsafe extern "C" fn EmptyUpsampleFunc(
    _top_y: *const u8,
    _bottom_y: *const u8,
    _top_u: *const u8,
    _top_v: *const u8,
    _cur_u: *const u8,
    _cur_v: *const u8,
    _top_dst: *mut u8,
    _bottom_dst: *mut u8,
    _len: c_int,
) {
    unsafe {
        debug_assert!(false); // COLORSPACE SUPPORT NOT COMPILED
    }
}

#[cfg(all(feature = "fancy_upsampling", feature = "webp_reduce_csp"))]
use EmptyUpsampleFunc as upsample_argb_line_pair_rust;
#[cfg(all(feature = "fancy_upsampling", feature = "webp_reduce_csp"))]
use EmptyUpsampleFunc as upsample_rgb_line_pair_rust;
#[cfg(all(feature = "fancy_upsampling", feature = "webp_reduce_csp"))]
use EmptyUpsampleFunc as upsample_bgr_line_pair_rust;
#[cfg(all(feature = "fancy_upsampling", feature = "webp_reduce_csp"))]
use EmptyUpsampleFunc as upsample_rgba4444_line_pair_rust;
#[cfg(all(feature = "fancy_upsampling", feature = "webp_reduce_csp"))]
use EmptyUpsampleFunc as upsample_rgb565_line_pair_rust;

//------------------------------------------------------------------------------

#[cfg(not(feature = "fancy_upsampling"))]
macro_rules! dual_sample_func {
    ($func_name:ident, $func:expr) => {
        unsafe extern "C" fn $func_name(
            top_y: *const u8, /* WEBP_RESTRICT */
            bot_y: *const u8, /* WEBP_RESTRICT */
            top_u: *const u8, /* WEBP_RESTRICT */
            top_v: *const u8, /* WEBP_RESTRICT */
            bot_u: *const u8, /* WEBP_RESTRICT */
            bot_v: *const u8, /* WEBP_RESTRICT */
            top_dst: *mut u8, /* WEBP_RESTRICT */
            bot_dst: *mut u8, /* WEBP_RESTRICT */
            len: c_int,
        ) {
            let half_len = len >> 1;
            debug_assert!(!top_dst.is_null());
            {
                for x in 0..half_len {
                    $func(
                        *top_y.offset(2 * x as isize + 0),
                        *top_u.offset(x as isize),
                        *top_v.offset(x as isize),
                        top_dst.offset(8 * x as isize + 0),
                    );
                    $func(
                        *top_y.offset(2 * x as isize + 1),
                        *top_u.offset(x as isize),
                        *top_v.offset(x as isize),
                        top_dst.offset(8 * x as isize + 4),
                    );
                }
                if (len & 1) != 0 {
                    $func(
                        *top_y.offset(2 * half_len as isize + 0),
                        *top_u.offset(half_len as isize),
                        *top_v.offset(half_len as isize),
                        top_dst.offset(8 * half_len as isize),
                    );
                }
            }
            if !bot_dst.is_null() {
                for x in 0..half_len {
                    $func(
                        *bot_y.offset(2 * x as isize + 0),
                        *bot_u.offset(x as isize),
                        *bot_v.offset(x as isize),
                        bot_dst.offset(8 * x as isize + 0),
                    );
                    $func(
                        *bot_y.offset(2 * x as isize + 1),
                        *bot_u.offset(x as isize),
                        *bot_v.offset(x as isize),
                        bot_dst.offset(8 * x as isize + 4),
                    );
                }
                if (len & 1) != 0 {
                    $func(
                        *bot_y.offset(2 * half_len as isize + 0),
                        *bot_u.offset(half_len as isize),
                        *bot_v.offset(half_len as isize),
                        bot_dst.offset(8 * half_len as isize),
                    );
                }
            }
        }
    };
}

#[cfg(not(feature = "fancy_upsampling"))]
dual_sample_func!(DualLineSamplerBGRA, vp8_yuv_to_bgra);
#[cfg(not(feature = "fancy_upsampling"))]
dual_sample_func!(DualLineSamplerARGB, vp8_yuv_to_argb);

/// General function for converting two lines of ARGB or RGBA.
/// 'alpha_is_last' should be true if 0xff000000 is stored in memory as
/// as 0x00, 0x00, 0x00, 0xff (little endian).
pub unsafe fn WebPGetLinePairConverter(alpha_is_last: bool) -> WebPUpsampleLinePairFunc {
    WebPInitUpsamplers();
    #[cfg(feature = "fancy_upsampling")]
    unsafe {
        (&raw const WebPUpsamplers[if alpha_is_last {
            WebpCspMode::MODE_BGRA as usize
        } else {
            WebpCspMode::MODE_ARGB as usize
        }])
            .read()
    }
    #[cfg(not(feature = "fancy_upsampling"))]
    {
        if alpha_is_last {
            Some(DualLineSamplerBGRA)
        } else {
            Some(DualLineSamplerARGB)
        }
    }
}

//------------------------------------------------------------------------------
// YUV444 converter

macro_rules! yuv444_func {
    ($func_name:ident, $func:expr, $xstep:expr, $func_type:ty) => {
        pub unsafe extern "C" fn $func_name(
            y: *const u8, /* WEBP_RESTRICT */
            u: *const u8, /* WEBP_RESTRICT */
            v: *const u8, /* WEBP_RESTRICT */
            dst: *mut u8, /* WEBP_RESTRICT */
            len: c_int,
        ) {
            for i in 0..len {
                unsafe {
                    $func(
                        *y.offset(i as isize) as $func_type,
                        *u.offset(i as isize) as $func_type,
                        *v.offset(i as isize) as $func_type,
                        dst.offset(i as isize * $xstep),
                    );
                }
            }
        }
    };
}

yuv444_func!(WebPYuv444ToRgba_C, vp8_yuv_to_rgba, 4, u8);
yuv444_func!(WebPYuv444ToBgra_C, vp8_yuv_to_bgra, 4, u8);

#[cfg(not(feature = "webp_reduce_csp"))]
yuv444_func!(WebPYuv444ToRgb_C, vp8_yuv_to_rgb, 3, c_int);
#[cfg(not(feature = "webp_reduce_csp"))]
yuv444_func!(WebPYuv444ToBgr_C, vp8_yuv_to_bgr, 3, c_int);
#[cfg(not(feature = "webp_reduce_csp"))]
yuv444_func!(WebPYuv444ToArgb_C, vp8_yuv_to_argb, 4, u8);
#[cfg(not(feature = "webp_reduce_csp"))]
yuv444_func!(WebPYuv444ToRgba4444_C, vp8_yuv_to_rgba4444, 2, c_int);
#[cfg(not(feature = "webp_reduce_csp"))]
yuv444_func!(WebPYuv444ToRgb565_C, vp8_yuv_to_rgb565, 2, c_int);

#[cfg(feature = "webp_reduce_csp")]
unsafe extern "C" fn EmptyYuv444Func(
    _y: *const u8,
    _u: *const u8,
    _v: *const u8,
    _dst: *mut u8,
    _len: c_int,
) {
}

#[cfg(feature = "webp_reduce_csp")]
use EmptyYuv444Func as WebPYuv444ToRgb_C;
#[cfg(feature = "webp_reduce_csp")]
use EmptyYuv444Func as WebPYuv444ToBgr_C;
#[cfg(feature = "webp_reduce_csp")]
use EmptyYuv444Func as WebPYuv444ToArgb_C;
#[cfg(feature = "webp_reduce_csp")]
use EmptyYuv444Func as WebPYuv444ToRgba4444_C;
#[cfg(feature = "webp_reduce_csp")]
use EmptyYuv444Func as WebPYuv444ToRgb565_C;

#[unsafe(export_name = prefix!(WebPYUV444Converters))]
pub static mut WebPYUV444Converters: [WebPYUV444Converter; WebpCspMode::MODE_LAST as usize] =
    [None; WebpCspMode::MODE_LAST as usize];

/// Must be called before using WebPYUV444Converters[]
#[unsafe(export_name = prefix!(WebPInitYUV444Converters))]
pub extern "C" fn WebPInitYUV444Converters() {
    webp_init_yuv444_converters();
}

webp_dsp_init_func!(webp_init_yuv444_converters, {
    let webp_yuv444_converters: &mut [WebPYUV444Converter] =
        unsafe { &mut *&raw mut WebPYUV444Converters };
    webp_yuv444_converters[WebpCspMode::MODE_RGBA as usize] = Some(WebPYuv444ToRgba_C);
    webp_yuv444_converters[WebpCspMode::MODE_BGRA as usize] = Some(WebPYuv444ToBgra_C);
    webp_yuv444_converters[WebpCspMode::MODE_RGB as usize] = Some(WebPYuv444ToRgb_C);
    webp_yuv444_converters[WebpCspMode::MODE_BGR as usize] = Some(WebPYuv444ToBgr_C);
    webp_yuv444_converters[WebpCspMode::MODE_ARGB as usize] = Some(WebPYuv444ToArgb_C);
    webp_yuv444_converters[WebpCspMode::MODE_RGBA_4444 as usize] = Some(WebPYuv444ToRgba4444_C);
    webp_yuv444_converters[WebpCspMode::MODE_RGB_565 as usize] = Some(WebPYuv444ToRgb565_C);
    webp_yuv444_converters[WebpCspMode::MODE_rgbA as usize] = Some(WebPYuv444ToRgba_C);
    webp_yuv444_converters[WebpCspMode::MODE_bgrA as usize] = Some(WebPYuv444ToBgra_C);
    webp_yuv444_converters[WebpCspMode::MODE_Argb as usize] = Some(WebPYuv444ToArgb_C);
    webp_yuv444_converters[WebpCspMode::MODE_rgbA_4444 as usize] = Some(WebPYuv444ToRgba4444_C);

    if let Some(get_cpu_info) = unsafe { (&raw const VP8GetCPUInfo).read() } {
        #[cfg(target_feature = "sse2")]
        if get_cpu_info(CPUFeature::Sse2) != 0 {
            unsafe {
                WebPInitYUV444ConvertersSSE2();
            }
        }
        #[cfg(target_feature = "sse4.1")]
        if get_cpu_info(CPUFeature::Sse4_1) != 0 {
            unsafe {
                WebPInitYUV444ConvertersSSE41();
            }
        }
        #[cfg(target_feature = "mips")]
        if get_cpu_info(CPUFeature::MIPSdspR2) != 0 {
            unsafe {
                WebPInitYUV444ConvertersMIPSdspR2();
            }
        }
    }
});

//------------------------------------------------------------------------------
// Main calls

/// Must be called before using the WebPUpsamplers[] (and for premultiplied
/// colorspaces like rgbA, rgbA4444, etc)
#[unsafe(export_name = prefix!(WebPInitUpsamplers))]
pub extern "C" fn WebPInitUpsamplers() {
    webp_init_upsamplers();
}

webp_dsp_init_func!(webp_init_upsamplers, {
    #[cfg(feature = "fancy_upsampling")]
    {
        if !WEBP_NEON_OMIT_C_CODE {
            let webp_upsamplers: &mut [WebPUpsampleLinePairFunc] =
                unsafe { &mut *&raw mut WebPUpsamplers };

            webp_upsamplers[WebpCspMode::MODE_RGBA as usize] = Some(upsample_rgba_line_pair_rust);
            webp_upsamplers[WebpCspMode::MODE_BGRA as usize] = Some(upsample_bgra_line_pair_rust);
            webp_upsamplers[WebpCspMode::MODE_rgbA as usize] = Some(upsample_rgba_line_pair_rust);
            webp_upsamplers[WebpCspMode::MODE_bgrA as usize] = Some(upsample_bgra_line_pair_rust);
            webp_upsamplers[WebpCspMode::MODE_RGB as usize] = Some(upsample_rgb_line_pair_rust);
            webp_upsamplers[WebpCspMode::MODE_BGR as usize] = Some(upsample_bgr_line_pair_rust);
            webp_upsamplers[WebpCspMode::MODE_ARGB as usize] = Some(upsample_argb_line_pair_rust);
            webp_upsamplers[WebpCspMode::MODE_RGBA_4444 as usize] =
                Some(upsample_rgba4444_line_pair_rust);
            webp_upsamplers[WebpCspMode::MODE_RGB_565 as usize] =
                Some(upsample_rgb565_line_pair_rust);
            webp_upsamplers[WebpCspMode::MODE_Argb as usize] = Some(upsample_argb_line_pair_rust);
            webp_upsamplers[WebpCspMode::MODE_rgbA_4444 as usize] =
                Some(upsample_rgba4444_line_pair_rust);
        }

        // If defined, use CPUInfo() to overwrite some pointers with faster versions.
        if let Some(get_cpu_info) = unsafe { (&raw const VP8GetCPUInfo).read() } {
            #[cfg(target_feature = "sse2")]
            if get_cpu_info(CPUFeature::Sse2) != 0 {
                unsafe {
                    WebPInitUpsamplersSSE2();
                }
            }
            #[cfg(target_feature = "sse4.1")]
            if get_cpu_info(CPUFeature::Sse4_1) != 0 {
                unsafe {
                    WebPInitUpsamplersSSE41();
                }
            }
            #[cfg(target_feature = "mips")]
            if get_cpu_info(CPUFeature::MIPSdspR2) != 0 {
                unsafe {
                    WebPInitUpsamplersMIPSdspR2();
                }
            }
            #[cfg(target_feature = "mips")]
            if get_cpu_info(CPUFeature::Msa) != 0 {
                unsafe {
                    WebPInitUpsamplersMSA();
                }
            }
        }

        #[cfg(target_feature = "neon")]
        if WEBP_NEON_OMIT_C_CODE
            || (unsafe { (&raw const VP8GetCPUInfo).read() }.is_some()
                && (unsafe { (&raw const VP8GetCPUInfo).read() }.unwrap())(CPUFeature::Neon) != 0)
        {
            unsafe {
                WebPInitUpsamplersNEON();
            }
        }

        let webp_upsamplers: &mut [WebPUpsampleLinePairFunc] =
            unsafe { &mut *&raw mut WebPUpsamplers };

        debug_assert!(webp_upsamplers[WebpCspMode::MODE_RGBA as usize].is_some());
        debug_assert!(webp_upsamplers[WebpCspMode::MODE_BGRA as usize].is_some());
        debug_assert!(webp_upsamplers[WebpCspMode::MODE_rgbA as usize].is_some());
        debug_assert!(webp_upsamplers[WebpCspMode::MODE_bgrA as usize].is_some());
        if !cfg!(feature = "webp_reduce_csp") || !WEBP_NEON_OMIT_C_CODE {
            debug_assert!(webp_upsamplers[WebpCspMode::MODE_RGB as usize].is_some());
            debug_assert!(webp_upsamplers[WebpCspMode::MODE_BGR as usize].is_some());
            debug_assert!(webp_upsamplers[WebpCspMode::MODE_ARGB as usize].is_some());
            debug_assert!(webp_upsamplers[WebpCspMode::MODE_RGBA_4444 as usize].is_some());
            debug_assert!(webp_upsamplers[WebpCspMode::MODE_RGB_565 as usize].is_some());
            debug_assert!(webp_upsamplers[WebpCspMode::MODE_Argb as usize].is_some());
            debug_assert!(webp_upsamplers[WebpCspMode::MODE_rgbA_4444 as usize].is_some());
        }
    }
});
