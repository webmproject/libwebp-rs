// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! YUV->RGB conversion functions

use crate::dsp::{
    get_vp8_cpu_info, vp8_rgb_to_u, vp8_rgb_to_v, vp8_rgb_to_y, vp8_yuv_to_argb, vp8_yuv_to_bgr,
    vp8_yuv_to_bgra, vp8_yuv_to_rgb, vp8_yuv_to_rgb565, vp8_yuv_to_rgba, vp8_yuv_to_rgba4444,
    CPUFeature, WebPExtractAlpha, WebPInitConvertARGBToYUVNEON, WebPInitConvertARGBToYUVSSE2,
    WebPInitConvertARGBToYUVSSE41, WebPInitSamplersSSE2, WebPInitSamplersSSE41, WebPSamplerRowFunc,
    WEBP_MSAN, WEBP_NEON_OMIT_C_CODE, WEBP_USE_NEON, WEBP_USE_SSE2, WEBP_USE_SSE41, YUV_HALF,
};
use crate::webp::decode::WebpCspMode;
use crate::webp_dsp_init_func;
use libc::c_int;

//-----------------------------------------------------------------------------
// Plain-Rust version

macro_rules! row_func {
    ($func_name:ident, $func:ident, $xstep:literal, $func_type:ty) => {
        unsafe fn $func_name(
            y: *const u8, /* WEBP_RESTRICT */
            u: *const u8, /* WEBP_RESTRICT */
            v: *const u8, /* WEBP_RESTRICT */
            dst: *mut u8, /* WEBP_RESTRICT */
            len: c_int,
        ) {
            unsafe {
                let num_pairs = (len as usize) / 2;
                for i in 0..num_pairs {
                    $func(
                        *y.add(i * 2) as $func_type,
                        *u.add(i) as $func_type,
                        *v.add(i) as $func_type,
                        dst.add(i * 2 * $xstep),
                    );
                    $func(
                        *y.add(i * 2 + 1) as $func_type,
                        *u.add(i) as $func_type,
                        *v.add(i) as $func_type,
                        dst.add((i * 2 + 1) * $xstep),
                    );
                }
                if (len & 1) != 0 {
                    let last = num_pairs * 2;
                    $func(
                        *y.add(last) as $func_type,
                        *u.add(num_pairs) as $func_type,
                        *v.add(num_pairs) as $func_type,
                        dst.add(last * $xstep),
                    );
                }
            }
        }
    };
}

// All variants implemented.
// Some functions work with c_int type, while others work with u8. row_func macro
// will take care of the type conversion.
row_func!(yuv_to_rgb_row, vp8_yuv_to_rgb, 3, c_int);
row_func!(yuv_to_bgr_row, vp8_yuv_to_bgr, 3, c_int);
row_func!(yuv_to_rgba_row, vp8_yuv_to_rgba, 4, u8);
row_func!(yuv_to_bgra_row, vp8_yuv_to_bgra, 4, u8);
row_func!(yuv_to_argb_row, vp8_yuv_to_argb, 4, u8);
row_func!(yuv_to_rgba4444_row, vp8_yuv_to_rgba4444, 2, c_int);
row_func!(yuv_to_rgb565_row, vp8_yuv_to_rgb565, 2, c_int);

/// Main call for processing a plane with a WebPSamplerRowFunc function:
///
/// Generic function to apply 'WebPSamplerRowFunc' to the whole plane:
pub unsafe fn WebPSamplerProcessPlane(
    mut y: *const u8, /* WEBP_RESTRICT */
    y_stride: c_int,
    mut u: *const u8, /* WEBP_RESTRICT */
    mut v: *const u8, /* WEBP_RESTRICT */
    uv_stride: c_int,
    mut dst: *mut u8, /* WEBP_RESTRICT */
    dst_stride: c_int,
    width: c_int,
    height: c_int,
    func: WebPSamplerRowFunc,
) {
    unsafe {
        for j in 0..height {
            func.expect("WebPSamplerRowFunc must be set")(y, u, v, dst, width);
            y = y.offset(y_stride as isize);
            if (j & 1) != 0 {
                u = u.offset(uv_stride as isize);
                v = v.offset(uv_stride as isize);
            }
            dst = dst.offset(dst_stride as isize);
        }
    }
}

//-----------------------------------------------------------------------------
// Main call

/// Sampling functions to convert rows of YUV to RGB(A)
pub static mut WebPSamplers: [WebPSamplerRowFunc; WebpCspMode::MODE_LAST as usize] =
    [None; WebpCspMode::MODE_LAST as usize];

/// Must be called before using WebPSamplers[]
#[unsafe(export_name = prefix!(WebPInitSamplers))]
pub unsafe extern "C" fn WebPInitSamplers() {
    webp_init_samplers();
}

webp_dsp_init_func!(webp_init_samplers, {
    let webp_samplers: &mut [WebPSamplerRowFunc] = unsafe { &mut *&raw mut WebPSamplers };
    webp_samplers[WebpCspMode::MODE_RGB as usize] = Some(yuv_to_rgb_row);
    webp_samplers[WebpCspMode::MODE_RGBA as usize] = Some(yuv_to_rgba_row);
    webp_samplers[WebpCspMode::MODE_BGR as usize] = Some(yuv_to_bgr_row);
    webp_samplers[WebpCspMode::MODE_BGRA as usize] = Some(yuv_to_bgra_row);
    webp_samplers[WebpCspMode::MODE_ARGB as usize] = Some(yuv_to_argb_row);
    webp_samplers[WebpCspMode::MODE_RGBA_4444 as usize] = Some(yuv_to_rgba4444_row);
    webp_samplers[WebpCspMode::MODE_RGB_565 as usize] = Some(yuv_to_rgb565_row);
    webp_samplers[WebpCspMode::MODE_rgbA as usize] = Some(yuv_to_rgba_row);
    webp_samplers[WebpCspMode::MODE_bgrA as usize] = Some(yuv_to_bgra_row);
    webp_samplers[WebpCspMode::MODE_Argb as usize] = Some(yuv_to_argb_row);
    webp_samplers[WebpCspMode::MODE_rgbA_4444 as usize] = Some(yuv_to_rgba4444_row);

    // If defined, use CPUInfo() to overwrite some pointers with faster versions.
    if let Some(get_cpu_info) = get_vp8_cpu_info() {
        if WEBP_USE_SSE2 {
            if get_cpu_info(CPUFeature::Sse2) != 0 {
                unsafe {
                    WebPInitSamplersSSE2();
                }
            }
        }
        if WEBP_USE_SSE41 {
            if get_cpu_info(CPUFeature::Sse4_1) != 0 {
                unsafe {
                    WebPInitSamplersSSE41();
                }
            }
        }
    }
});

//-----------------------------------------------------------------------------
// ARGB -> YUV converters

pub(crate) unsafe fn convert_argb_to_y_rust(
    argb: *const u32, /* WEBP_RESTRICT */
    y: *mut u8,       /* WEBP_RESTRICT */
    width: c_int,
) {
    unsafe {
        for i in 0..width {
            let p = *argb.offset(i as isize);
            *y.offset(i as isize) = vp8_rgb_to_y(
                ((p >> 16) & 0xff) as c_int,
                ((p >> 8) & 0xff) as c_int,
                ((p >> 0) & 0xff) as c_int,
                YUV_HALF,
            ) as u8;
        }
    }
}

/// Used for plain-C fallback.
pub unsafe fn WebPConvertARGBToUV_C(
    argb: *const u32, /* WEBP_RESTRICT */
    u: *mut u8,       /* WEBP_RESTRICT */
    v: *mut u8,       /* WEBP_RESTRICT */
    src_width: c_int,
    do_store: c_int,
) {
    // No rounding. Last pixel is dealt with separately.
    let uv_width = src_width >> 1;
    for i in 0..uv_width {
        let v0 = unsafe { *argb.offset(2 * i as isize + 0) };
        let v1 = unsafe { *argb.offset(2 * i as isize + 1) };
        // vp8_rgb_to_u/v expects four accumulated pixels. Hence we need to
        // scale r/g/b value by a factor 2. We just shift v0/v1 one bit less.
        let r = ((v0 >> 15) & 0x1fe) + ((v1 >> 15) & 0x1fe);
        let g = ((v0 >> 7) & 0x1fe) + ((v1 >> 7) & 0x1fe);
        let b = ((v0 << 1) & 0x1fe) + ((v1 << 1) & 0x1fe);
        let tmp_u = vp8_rgb_to_u(r as c_int, g as c_int, b as c_int, YUV_HALF << 2);
        let tmp_v = vp8_rgb_to_v(r as c_int, g as c_int, b as c_int, YUV_HALF << 2);
        unsafe {
            if do_store != 0 {
                *u.offset(i as isize) = tmp_u as u8;
                *v.offset(i as isize) = tmp_v as u8;
            } else {
                // Approximated average-of-four. But it's an acceptable diff.
                *u.offset(i as isize) = ((*u.offset(i as isize) as c_int + tmp_u + 1) >> 1) as u8;
                *v.offset(i as isize) = ((*v.offset(i as isize) as c_int + tmp_v + 1) >> 1) as u8;
            }
        }
    }
    if (src_width & 1) != 0 {
        // last pixel
        let v0 = unsafe { *argb.offset(2 * uv_width as isize + 0) };
        let r = (v0 >> 14) & 0x3fc;
        let g = (v0 >> 6) & 0x3fc;
        let b = (v0 << 2) & 0x3fc;
        let tmp_u = vp8_rgb_to_u(r as c_int, g as c_int, b as c_int, YUV_HALF << 2);
        let tmp_v = vp8_rgb_to_v(r as c_int, g as c_int, b as c_int, YUV_HALF << 2);
        unsafe {
            if do_store != 0 {
                *u.offset(uv_width as isize) = tmp_u as u8;
                *v.offset(uv_width as isize) = tmp_v as u8;
            } else {
                *u.offset(uv_width as isize) =
                    ((*u.offset(uv_width as isize) as c_int + tmp_u + 1) >> 1) as u8;
                *v.offset(uv_width as isize) =
                    ((*v.offset(uv_width as isize) as c_int + tmp_v + 1) >> 1) as u8;
            }
        }
    }
}

//-----------------------------------------------------------------------------

pub(crate) unsafe fn convert_rgb_to_y_rust(
    mut rgb: *const u8, /* WEBP_RESTRICT */
    y: *mut u8,         /* WEBP_RESTRICT */
    width: c_int,
    step: c_int,
) {
    unsafe {
        for i in 0..width {
            *y.offset(i as isize) = vp8_rgb_to_y(
                *rgb.offset(0) as c_int,
                *rgb.offset(1) as c_int,
                *rgb.offset(2) as c_int,
                YUV_HALF,
            ) as u8;
            rgb = rgb.offset(step as isize);
        }
    }
}

pub(crate) unsafe fn convert_bgr_to_y_rust(
    mut bgr: *const u8, /* WEBP_RESTRICT */
    y: *mut u8,         /* WEBP_RESTRICT */
    width: c_int,
    step: c_int,
) {
    unsafe {
        for i in 0..width {
            *y.offset(i as isize) = vp8_rgb_to_y(
                *bgr.offset(2) as c_int,
                *bgr.offset(1) as c_int,
                *bgr.offset(0) as c_int,
                YUV_HALF,
            ) as u8;
            bgr = bgr.offset(step as isize);
        }
    }
}

pub unsafe fn WebPConvertRGBA32ToUV_C(
    mut rgb: *const u16, /* WEBP_RESTRICT */
    mut u: *mut u8,      /* WEBP_RESTRICT */
    mut v: *mut u8,      /* WEBP_RESTRICT */
    width: c_int,
) {
    unsafe {
        for i in 0..width {
            let r = *rgb.offset(0);
            let g = *rgb.offset(1);
            let b = *rgb.offset(2);
            *u.offset(i as isize) =
                vp8_rgb_to_u(r as c_int, g as c_int, b as c_int, YUV_HALF << 2) as u8;
            *v.offset(i as isize) =
                vp8_rgb_to_v(r as c_int, g as c_int, b as c_int, YUV_HALF << 2) as u8;
            rgb = rgb.offset(4);
        }
    }
}

//-----------------------------------------------------------------------------

/// Convert RGB or BGR to Y. Step is 3 or 4. If step is 4, data is RGBA or BGRA.
pub static mut WebPConvertRGBToY: Option<
    unsafe fn(
        rgb: *const u8, /* WEBP_RESTRICT */
        y: *mut u8,     /* WEBP_RESTRICT */
        width: c_int,
        step: c_int,
    ),
> = None;

/// Convert BGR to Y. Step is 3 or 4. If step is 4, data is RGBA or BGRA.
pub static mut WebPConvertBGRToY: Option<
    unsafe fn(
        bgr: *const u8, /* WEBP_RESTRICT */
        y: *mut u8,     /* WEBP_RESTRICT */
        width: c_int,
        step: c_int,
    ),
> = None;

/// Convert a row of accumulated (four-values) of rgba32 toward U/V
pub static mut WebPConvertRGBA32ToUV: Option<
    unsafe fn(
        rgb: *const u16, /* WEBP_RESTRICT */
        u: *mut u8,      /* WEBP_RESTRICT */
        v: *mut u8,      /* WEBP_RESTRICT */
        width: c_int,
    ),
> = None;

pub static mut WebPImportYUVAFromRGBA: Option<
    unsafe fn(
        r_ptr: *const u8,
        g_ptr: *const u8,
        b_ptr: *const u8,
        a_ptr: *const u8,
        step: c_int,       // bytes per pixel
        rgb_stride: c_int, // bytes per scanline
        has_alpha: c_int,
        width: c_int,
        height: c_int,
        tmp_rgb: *mut u16,
        y_stride: c_int,
        u_stride: c_int,
        v_stride: c_int,
        a_stride: c_int,
        dst_y: *mut u8,
        dst_u: *mut u8,
        dst_v: *mut u8,
        dst_a: *mut u8,
    ),
> = None;
pub static mut WebPImportYUVAFromRGBALastLine: Option<
    unsafe fn(
        r_ptr: *const u8,
        g_ptr: *const u8,
        b_ptr: *const u8,
        a_ptr: *const u8,
        step: c_int, // bytes per pixel
        has_alpha: c_int,
        width: c_int,
        tmp_rgb: *mut u16,
        dst_y: *mut u8,
        dst_u: *mut u8,
        dst_v: *mut u8,
        dst_a: *mut u8,
    ),
> = None;

/// Convert ARGB samples to luma Y.
pub static mut WebPConvertARGBToY: Option<
    unsafe fn(
        argb: *const u32, /* WEBP_RESTRICT */
        y: *mut u8,       /* WEBP_RESTRICT */
        width: c_int,
    ),
> = None;

/// Convert ARGB samples to U/V with downsampling. do_store should be '1' for
/// even lines and '0' for odd ones. 'src_width' is the original width, not
/// the U/V one.
pub static mut WebPConvertARGBToUV: Option<
    unsafe fn(
        argb: *const u32, /* WEBP_RESTRICT */
        u: *mut u8,       /* WEBP_RESTRICT */
        v: *mut u8,       /* WEBP_RESTRICT */
        src_width: c_int,
        do_store: c_int,
    ),
> = None;

//------------------------------------------------------------------------------
// Code for gamma correction

#[cfg(feature = "use_gamma_compression")]
mod gamma {
    use crate::webp_dsp_init_func;
    use libc::{c_double, c_int};
    use std::ptr;

    /// Gamma correction compensates loss of resolution during chroma subsampling.
    pub const GAMMA_FIX: c_int = 12; // fixed-point precision for linear values
    const GAMMA_TAB_FIX: c_int = 7; // fixed-point fractional bits precision
    const GAMMA_TAB_SIZE: c_int = 1 << (GAMMA_FIX - GAMMA_TAB_FIX);
    const GAMMA: c_double = 0.80;
    const GAMMA_SCALE: c_int = (1 << GAMMA_FIX) - 1;
    const GAMMA_TAB_SCALE: c_int = 1 << GAMMA_TAB_FIX;
    const GAMMA_TAB_ROUNDER: c_int = 1 << GAMMA_TAB_FIX >> 1;

    static mut LINEAR_TO_GAMMA_TAB: [c_int; (GAMMA_TAB_SIZE + 1) as usize] =
        [0; (GAMMA_TAB_SIZE + 1) as usize];
    static mut GAMMA_TO_LINEAR_TAB: [u16; 256] = [0; 256];
    static mut GAMMA_TABLES_OK: c_int = 0;

    webp_dsp_init_func!(init_gamma_tables, {
        if unsafe { ptr::read_volatile(&raw const GAMMA_TABLES_OK) == 0 } {
            let scale = (1 << GAMMA_TAB_FIX) as c_double / GAMMA_SCALE as c_double;
            let norm = 1. / 255.;

            let gamma_to_linear = unsafe { &mut *(&raw mut GAMMA_TO_LINEAR_TAB) };
            for v in 0..=255 {
                gamma_to_linear[v] =
                    ((norm * v as f64).powf(GAMMA) * (GAMMA_SCALE as f64) + 0.5) as u16;
            }

            let linear_to_gamma = unsafe { &mut *(&raw mut LINEAR_TO_GAMMA_TAB) };
            for v in 0..=GAMMA_TAB_SIZE {
                linear_to_gamma[v as usize] =
                    (255. * (scale * v as f64).powf(1. / GAMMA) + 0.5) as c_int;
            }

            unsafe {
                ptr::write_volatile(&raw mut GAMMA_TABLES_OK, 1);
            }
        }
    });

    pub unsafe fn init() {
        unsafe {
            init_gamma_tables();
        }
    }

    #[inline(always)]
    pub(super) fn gamma_to_linear(v: u8) -> u32 {
        unsafe { GAMMA_TO_LINEAR_TAB[v as usize] as u32 }
    }

    #[inline(always)]
    fn interpolate(v: c_int) -> c_int {
        let tab_pos = v >> (GAMMA_TAB_FIX + 2); // integer part
        let x = v & ((GAMMA_TAB_SCALE << 2) - 1); // fractional part
        debug_assert!((0..GAMMA_TAB_SIZE).contains(&tab_pos));
        let v0 = unsafe { LINEAR_TO_GAMMA_TAB[tab_pos as usize] };
        let v1 = unsafe { LINEAR_TO_GAMMA_TAB[(tab_pos + 1) as usize] };
        v1 * x + v0 * ((GAMMA_TAB_SCALE << 2) - x) // interpolate
    }

    #[cfg(feature = "use_gamma_compression")]
    pub(super) unsafe fn gamma_to_linear_ptr() -> *const u16 {
        (&raw const GAMMA_TO_LINEAR_TAB).cast::<u16>()
    }

    #[cfg(feature = "use_gamma_compression")]
    pub(super) unsafe fn linear_to_gamma_ptr() -> *const c_int {
        (&raw const LINEAR_TO_GAMMA_TAB).cast::<c_int>()
    }

    /// Convert a linear value 'v' to YUV_FIX+2 fixed-point precision
    /// U/V value, suitable for RGBToU/V calls.
    #[inline(always)]
    pub(super) fn linear_to_gamma(base_value: u32, shift: c_int) -> c_int {
        let y = interpolate((base_value << shift) as c_int); // final uplifted value
        (y + GAMMA_TAB_ROUNDER) >> GAMMA_TAB_FIX // descale
    }
}

#[cfg(not(feature = "use_gamma_compression"))]
mod gamma {
    use libc::c_int;

    pub unsafe fn init() {}

    #[inline(always)]
    pub(super) fn gamma_to_linear(v: u8) -> u32 {
        v as u32
    }

    #[inline(always)]
    pub(super) fn linear_to_gamma(base_value: u32, shift: c_int) -> c_int {
        (base_value << shift) as c_int
    }
}

#[cfg(feature = "use_gamma_compression")]
pub use gamma::GAMMA_FIX;
use gamma::{gamma_to_linear, linear_to_gamma};

/// Must be called before calling WebPAccumulateRGB*.
pub unsafe fn WebPInitGammaTables() {
    unsafe {
        gamma::init();
    }
}

//------------------------------------------------------------------------------
// "Fast" regular RGB->YUV

/// # Safety
///
/// `p` must point to accessible memory at offsets `0`, `step`, `rgb_stride`,
/// and `rgb_stride + step`.
#[inline(always)]
unsafe fn sum4(p: *const u8, step: c_int, rgb_stride: c_int) -> u32 {
    linear_to_gamma(
        unsafe {
            gamma_to_linear(*p.offset(0))
                + gamma_to_linear(*p.offset(step as isize))
                + gamma_to_linear(*p.offset(rgb_stride as isize))
                + gamma_to_linear(*p.offset((rgb_stride + step) as isize))
        },
        0,
    ) as u32
}

/// # Safety
///
/// `p` must point to accessible memory at offsets `0` and `rgb_stride`.
#[inline(always)]
unsafe fn sum2(p: *const u8, rgb_stride: c_int) -> u32 {
    linear_to_gamma(
        unsafe { gamma_to_linear(*p.offset(0)) + gamma_to_linear(*p.offset(rgb_stride as isize)) },
        1,
    ) as u32
}

/// # Safety
///
/// `p` must point to accessible memory at offsets `0` and `rgb_stride`.
#[inline(always)]
unsafe fn sum2_alpha(p: *const u8, rgb_stride: c_int) -> u32 {
    unsafe { *p.offset(0) as u32 + *p.offset(rgb_stride as isize) as u32 }
}

/// # Safety
///
/// `p` must point to accessible memory at offsets `0`, `4`, `rgb_stride`,
/// and `rgb_stride + 4`.
#[inline(always)]
unsafe fn sum4_alpha(p: *const u8, rgb_stride: c_int) -> u32 {
    unsafe { sum2_alpha(p, rgb_stride) + sum2_alpha(p.offset(4), rgb_stride) }
}

#[cfg(feature = "use_inverse_alpha_table")]
const K_ALPHA_FIX: c_int = 19;
/// Following table is `(1 << K_ALPHA_FIX) / a`. The `(v * K_INV_ALPHA[a]) >> K_ALPHA_FIX`
/// formula is then equal to `v / a` in most (99.6%) cases. Note that this table
/// and constant are adjusted very tightly to fit 32b arithmetic.
/// In particular, they use the fact that the operands for 'v / a' are actually
/// derived as v = (a0.p0 + a1.p1 + a2.p2 + a3.p3) and a = a0 + a1 + a2 + a3
/// with ai in [0..255] and pi in [0..1<<GAMMA_FIX). The constraint to avoid
/// overflow is: `GAMMA_FIX + K_ALPHA_FIX <= 31`.
#[cfg(feature = "use_inverse_alpha_table")]
#[rustfmt::skip]
const K_INV_ALPHA: [u32; 4 * 0xff + 1] = [
    0, /* alpha = 0 */
    524288, 262144, 174762, 131072, 104857, 87381, 74898, 65536, 58254, 52428,
    47662,  43690,  40329,  37449,  34952,  32768, 30840, 29127, 27594, 26214,
    24966,  23831,  22795,  21845,  20971,  20164, 19418, 18724, 18078, 17476,
    16912,  16384,  15887,  15420,  14979,  14563, 14169, 13797, 13443, 13107,
    12787,  12483,  12192,  11915,  11650,  11397, 11155, 10922, 10699, 10485,
    10280,  10082,  9892,   9709,   9532,   9362,  9198,  9039,  8886,  8738,
    8594,   8456,   8322,   8192,   8065,   7943,  7825,  7710,  7598,  7489,
    7384,   7281,   7182,   7084,   6990,   6898,  6808,  6721,  6636,  6553,
    6472,   6393,   6316,   6241,   6168,   6096,  6026,  5957,  5890,  5825,
    5761,   5698,   5637,   5577,   5518,   5461,  5405,  5349,  5295,  5242,
    5190,   5140,   5090,   5041,   4993,   4946,  4899,  4854,  4809,  4766,
    4723,   4681,   4639,   4599,   4559,   4519,  4481,  4443,  4405,  4369,
    4332,   4297,   4262,   4228,   4194,   4161,  4128,  4096,  4064,  4032,
    4002,   3971,   3942,   3912,   3883,   3855,  3826,  3799,  3771,  3744,
    3718,   3692,   3666,   3640,   3615,   3591,  3566,  3542,  3518,  3495,
    3472,   3449,   3426,   3404,   3382,   3360,  3339,  3318,  3297,  3276,
    3256,   3236,   3216,   3196,   3177,   3158,  3139,  3120,  3102,  3084,
    3066,   3048,   3030,   3013,   2995,   2978,  2962,  2945,  2928,  2912,
    2896,   2880,   2864,   2849,   2833,   2818,  2803,  2788,  2774,  2759,
    2744,   2730,   2716,   2702,   2688,   2674,  2661,  2647,  2634,  2621,
    2608,   2595,   2582,   2570,   2557,   2545,  2532,  2520,  2508,  2496,
    2484,   2473,   2461,   2449,   2438,   2427,  2416,  2404,  2394,  2383,
    2372,   2361,   2351,   2340,   2330,   2319,  2309,  2299,  2289,  2279,
    2269,   2259,   2250,   2240,   2231,   2221,  2212,  2202,  2193,  2184,
    2175,   2166,   2157,   2148,   2139,   2131,  2122,  2114,  2105,  2097,
    2088,   2080,   2072,   2064,   2056,   2048,  2040,  2032,  2024,  2016,
    2008,   2001,   1993,   1985,   1978,   1971,  1963,  1956,  1949,  1941,
    1934,   1927,   1920,   1913,   1906,   1899,  1892,  1885,  1879,  1872,
    1865,   1859,   1852,   1846,   1839,   1833,  1826,  1820,  1814,  1807,
    1801,   1795,   1789,   1783,   1777,   1771,  1765,  1759,  1753,  1747,
    1741,   1736,   1730,   1724,   1718,   1713,  1707,  1702,  1696,  1691,
    1685,   1680,   1675,   1669,   1664,   1659,  1653,  1648,  1643,  1638,
    1633,   1628,   1623,   1618,   1613,   1608,  1603,  1598,  1593,  1588,
    1583,   1579,   1574,   1569,   1565,   1560,  1555,  1551,  1546,  1542,
    1537,   1533,   1528,   1524,   1519,   1515,  1510,  1506,  1502,  1497,
    1493,   1489,   1485,   1481,   1476,   1472,  1468,  1464,  1460,  1456,
    1452,   1448,   1444,   1440,   1436,   1432,  1428,  1424,  1420,  1416,
    1413,   1409,   1405,   1401,   1398,   1394,  1390,  1387,  1383,  1379,
    1376,   1372,   1368,   1365,   1361,   1358,  1354,  1351,  1347,  1344,
    1340,   1337,   1334,   1330,   1327,   1323,  1320,  1317,  1314,  1310,
    1307,   1304,   1300,   1297,   1294,   1291,  1288,  1285,  1281,  1278,
    1275,   1272,   1269,   1266,   1263,   1260,  1257,  1254,  1251,  1248,
    1245,   1242,   1239,   1236,   1233,   1230,  1227,  1224,  1222,  1219,
    1216,   1213,   1210,   1208,   1205,   1202,  1199,  1197,  1194,  1191,
    1188,   1186,   1183,   1180,   1178,   1175,  1172,  1170,  1167,  1165,
    1162,   1159,   1157,   1154,   1152,   1149,  1147,  1144,  1142,  1139,
    1137,   1134,   1132,   1129,   1127,   1125,  1122,  1120,  1117,  1115,
    1113,   1110,   1108,   1106,   1103,   1101,  1099,  1096,  1094,  1092,
    1089,   1087,   1085,   1083,   1081,   1078,  1076,  1074,  1072,  1069,
    1067,   1065,   1063,   1061,   1059,   1057,  1054,  1052,  1050,  1048,
    1046,   1044,   1042,   1040,   1038,   1036,  1034,  1032,  1030,  1028,
    1026,   1024,   1022,   1020,   1018,   1016,  1014,  1012,  1010,  1008,
    1006,   1004,   1002,   1000,   998,    996,   994,   992,   991,   989,
    987,    985,    983,    981,    979,    978,   976,   974,   972,   970,
    969,    967,    965,    963,    961,    960,   958,   956,   954,   953,
    951,    949,    948,    946,    944,    942,   941,   939,   937,   936,
    934,    932,    931,    929,    927,    926,   924,   923,   921,   919,
    918,    916,    914,    913,    911,    910,   908,   907,   905,   903,
    902,    900,    899,    897,    896,    894,   893,   891,   890,   888,
    887,    885,    884,    882,    881,    879,   878,   876,   875,   873,
    872,    870,    869,    868,    866,    865,   863,   862,   860,   859,
    858,    856,    855,    853,    852,    851,   849,   848,   846,   845,
    844,    842,    841,    840,    838,    837,   836,   834,   833,   832,
    830,    829,    828,    826,    825,    824,   823,   821,   820,   819,
    817,    816,    815,    814,    812,    811,   810,   809,   807,   806,
    805,    804,    802,    801,    800,    799,   798,   796,   795,   794,
    793,    791,    790,    789,    788,    787,   786,   784,   783,   782,
    781,    780,    779,    777,    776,    775,   774,   773,   772,   771,
    769,    768,    767,    766,    765,    764,   763,   762,   760,   759,
    758,    757,    756,    755,    754,    753,   752,   751,   750,   748,
    747,    746,    745,    744,    743,    742,   741,   740,   739,   738,
    737,    736,    735,    734,    733,    732,   731,   730,   729,   728,
    727,    726,    725,    724,    723,    722,   721,   720,   719,   718,
    717,    716,    715,    714,    713,    712,   711,   710,   709,   708,
    707,    706,    705,    704,    703,    702,   701,   700,   699,   699,
    698,    697,    696,    695,    694,    693,   692,   691,   690,   689,
    688,    688,    687,    686,    685,    684,   683,   682,   681,   680,
    680,    679,    678,    677,    676,    675,   674,   673,   673,   672,
    671,    670,    669,    668,    667,    667,   666,   665,   664,   663,
    662,    661,    661,    660,    659,    658,   657,   657,   656,   655,
    654,    653,    652,    652,    651,    650,   649,   648,   648,   647,
    646,    645,    644,    644,    643,    642,   641,   640,   640,   639,
    638,    637,    637,    636,    635,    634,   633,   633,   632,   631,
    630,    630,    629,    628,    627,    627,   626,   625,   624,   624,
    623,    622,    621,    621,    620,    619,   618,   618,   617,   616,
    616,    615,    614,    613,    613,    612,   611,   611,   610,   609,
    608,    608,    607,    606,    606,    605,   604,   604,   603,   602,
    601,    601,    600,    599,    599,    598,   597,   597,   596,   595,
    595,    594,    593,    593,    592,    591,   591,   590,   589,   589,
    588,    587,    587,    586,    585,    585,   584,   583,   583,   582,
    581,    581,    580,    579,    579,    578,   578,   577,   576,   576,
    575,    574,    574,    573,    572,    572,   571,   571,   570,   569,
    569,    568,    568,    567,    566,    566,   565,   564,   564,   563,
    563,    562,    561,    561,    560,    560,   559,   558,   558,   557,
    557,    556,    555,    555,    554,    554,   553,   553,   552,   551,
    551,    550,    550,    549,    548,    548,   547,   547,   546,   546,
    545,    544,    544,    543,    543,    542,   542,   541,   541,   540,
    539,    539,    538,    538,    537,    537,   536,   536,   535,   534,
    534,    533,    533,    532,    532,    531,   531,   530,   530,   529,
    529,    528,    527,    527,    526,    526,   525,   525,   524,   524,
    523,    523,    522,    522,    521,    521,   520,   520,   519,   519,
    518,    518,    517,    517,    516,    516,   515,   515,   514,   514];

/// Note that `LINEAR_TO_GAMMA_TAB` expects the values to be premultiplied by 4,
/// so we incorporate this factor 4 inside the `divide_by_alpha` function directly.
#[cfg(feature = "use_inverse_alpha_table")]
#[inline(always)]
fn divide_by_alpha(sum: u32, a: u32) -> u32 {
    ((sum as u64 * K_INV_ALPHA[a as usize] as u64) >> (K_ALPHA_FIX as usize - 2)) as u32
}

#[cfg(not(feature = "use_inverse_alpha_table"))]
#[inline(always)]
fn divide_by_alpha(sum: u32, a: u32) -> u32 {
    4 * sum / a
}

/// # Safety
///
/// `src` and `a_ptr` must point to accessible memory at offsets `0` and `step`,
/// and if `step != 0`, at offsets `rgb_stride` and `rgb_stride + step`.
unsafe fn linear_to_gamma_weighted(
    src: *const u8,
    a_ptr: *const u8,
    total_a: u32,
    step: c_int,
    rgb_stride: c_int,
) -> u32 {
    let sum = unsafe {
        *a_ptr.offset(0) as u32 * gamma_to_linear(*src.offset(0))
            + *a_ptr.offset(step as isize) as u32 * gamma_to_linear(*src.offset(step as isize))
            + *a_ptr.offset(rgb_stride as isize) as u32
                * gamma_to_linear(*src.offset(rgb_stride as isize))
            + *a_ptr.offset((rgb_stride + step) as isize) as u32
                * gamma_to_linear(*src.offset((rgb_stride + step) as isize))
    };
    debug_assert!(total_a > 0 && total_a <= 4 * 0xff);
    #[cfg(feature = "use_inverse_alpha_table")]
    debug_assert!((sum as u64) * (K_INV_ALPHA[total_a as usize] as u64) < (1u64 << 32));
    linear_to_gamma(divide_by_alpha(sum, total_a), 0) as u32
}

/// Internal function to WebPImportYUVAFromRGBA* that can be reused.
pub unsafe fn WebPAccumulateRGBA(
    mut r_ptr: *const u8,
    mut g_ptr: *const u8,
    mut b_ptr: *const u8,
    mut a_ptr: *const u8,
    rgb_stride: c_int,
    mut dst: *mut u16,
    width: c_int,
) {
    // we loop over 2x2 blocks and produce one R/G/B/A value for each.
    for _ in 0..(width >> 1) {
        let a = unsafe { sum4_alpha(a_ptr, rgb_stride) };
        unsafe {
            let (r, g, b) = if a == 4 * 0xff || a == 0 {
                (sum4(r_ptr, 4, rgb_stride), sum4(g_ptr, 4, rgb_stride), sum4(b_ptr, 4, rgb_stride))
            } else {
                (
                    linear_to_gamma_weighted(r_ptr, a_ptr, a, 4, rgb_stride),
                    linear_to_gamma_weighted(g_ptr, a_ptr, a, 4, rgb_stride),
                    linear_to_gamma_weighted(b_ptr, a_ptr, a, 4, rgb_stride),
                )
            };
            *dst = r as u16;
            *(dst.add(1)) = g as u16;
            *(dst.add(2)) = b as u16;
            *(dst.add(3)) = a as u16;
            dst = dst.add(4);
            r_ptr = r_ptr.offset(8);
            g_ptr = g_ptr.offset(8);
            b_ptr = b_ptr.offset(8);
            a_ptr = a_ptr.offset(8);
        }
    }
    if width & 1 != 0 {
        let a = 2 * unsafe { sum2_alpha(a_ptr, rgb_stride) };
        unsafe {
            let (r, g, b) = if a == 4 * 0xff || a == 0 {
                (sum2(r_ptr, rgb_stride), sum2(g_ptr, rgb_stride), sum2(b_ptr, rgb_stride))
            } else {
                (
                    linear_to_gamma_weighted(r_ptr, a_ptr, a, 0, rgb_stride),
                    linear_to_gamma_weighted(g_ptr, a_ptr, a, 0, rgb_stride),
                    linear_to_gamma_weighted(b_ptr, a_ptr, a, 0, rgb_stride),
                )
            };
            *dst = r as u16;
            *(dst.add(1)) = g as u16;
            *(dst.add(2)) = b as u16;
            *(dst.add(3)) = a as u16;
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "sse2",
    feature = "use_gamma_compression"
))]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_rgb_avx2<const STEP: usize>(
    mut r_ptr: *const u8,
    mut g_ptr: *const u8,
    mut b_ptr: *const u8,
    rgb_stride: isize,
    mut dst: *mut u16,
    width: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        let g2l = gamma::gamma_to_linear_ptr();
        let l2g = gamma::linear_to_gamma_ptr();

        // Build 32-byte vpshufb lookup tables for LINEAR_TO_GAMMA_TAB[0..32] and [1..33].
        let mut t0_lo_arr = [0u8; 16];
        let mut t0_hi_arr = [0u8; 16];
        let mut t1_lo_arr = [0u8; 16];
        let mut t1_hi_arr = [0u8; 16];
        for i in 0..16 {
            t0_lo_arr[i] = *l2g.add(i) as u8;
            t0_hi_arr[i] = *l2g.add(i + 16) as u8;
            t1_lo_arr[i] = *l2g.add(i + 1) as u8;
            t1_hi_arr[i] = *l2g.add(i + 17) as u8;
        }
        let t0_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(t0_lo_arr.as_ptr() as *const __m128i));
        let t0_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(t0_hi_arr.as_ptr() as *const __m128i));
        let t1_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(t1_lo_arr.as_ptr() as *const __m128i));
        let t1_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(t1_hi_arr.as_ptr() as *const __m128i));
        let mask_frac = _mm256_set1_epi32(511);
        let mask_512 = _mm256_set1_epi32(512);
        let mask_64 = _mm256_set1_epi32(64);
        let mask_lo4 = _mm256_set1_epi32(15);
        let mask_bit4 = _mm256_set1_epi32(16);
        let mask_ff = _mm256_set1_epi32(0xff);
        let zero = _mm256_setzero_si256();

        #[inline(always)]
        unsafe fn l2g_8_avx2(
            v: __m256i,
            t0_lo: __m256i,
            t0_hi: __m256i,
            t1_lo: __m256i,
            t1_hi: __m256i,
            mask_frac: __m256i,
            mask_512: __m256i,
            mask_64: __m256i,
            mask_lo4: __m256i,
            mask_bit4: __m256i,
            mask_ff: __m256i,
            zero: __m256i,
        ) -> __m256i {
            unsafe {
                let tab_pos = _mm256_srli_epi32(v, 9);
                let x = _mm256_and_si256(v, mask_frac);
                let idx_lo = _mm256_and_si256(tab_pos, mask_lo4);
                let hi_sel = _mm256_cmpgt_epi32(_mm256_and_si256(tab_pos, mask_bit4), zero);
                let v0_l = _mm256_and_si256(_mm256_shuffle_epi8(t0_lo, idx_lo), mask_ff);
                let v0_h = _mm256_and_si256(_mm256_shuffle_epi8(t0_hi, idx_lo), mask_ff);
                let v0 = _mm256_blendv_epi8(v0_l, v0_h, hi_sel);
                let v1_l = _mm256_and_si256(_mm256_shuffle_epi8(t1_lo, idx_lo), mask_ff);
                let v1_h = _mm256_and_si256(_mm256_shuffle_epi8(t1_hi, idx_lo), mask_ff);
                let v1 = _mm256_blendv_epi8(v1_l, v1_h, hi_sel);
                let inv_x = _mm256_sub_epi32(mask_512, x);
                let y = _mm256_add_epi32(_mm256_mullo_epi32(v1, x), _mm256_mullo_epi32(v0, inv_x));
                _mm256_srai_epi32(_mm256_add_epi32(y, mask_64), 7)
            }
        }

        let pairs = width >> 1;
        let mut i = 0usize;
        let mut r_sum = [0i32; 8];
        let mut g_sum = [0i32; 8];
        let mut b_sum = [0i32; 8];
        let mut r_out = [0i32; 8];
        let mut g_out = [0i32; 8];
        let mut b_out = [0i32; 8];
        let s2 = 2 * STEP;
        while i + 8 <= pairs {
            for k in 0..8 {
                let off = (k * s2) as isize;
                let off1 = off + STEP as isize;
                let off2 = off + rgb_stride;
                let off3 = off2 + STEP as isize;
                *r_sum.get_unchecked_mut(k) = *g2l.add(*r_ptr.offset(off) as usize) as i32
                    + *g2l.add(*r_ptr.offset(off1) as usize) as i32
                    + *g2l.add(*r_ptr.offset(off2) as usize) as i32
                    + *g2l.add(*r_ptr.offset(off3) as usize) as i32;
                *g_sum.get_unchecked_mut(k) = *g2l.add(*g_ptr.offset(off) as usize) as i32
                    + *g2l.add(*g_ptr.offset(off1) as usize) as i32
                    + *g2l.add(*g_ptr.offset(off2) as usize) as i32
                    + *g2l.add(*g_ptr.offset(off3) as usize) as i32;
                *b_sum.get_unchecked_mut(k) = *g2l.add(*b_ptr.offset(off) as usize) as i32
                    + *g2l.add(*b_ptr.offset(off1) as usize) as i32
                    + *g2l.add(*b_ptr.offset(off2) as usize) as i32
                    + *g2l.add(*b_ptr.offset(off3) as usize) as i32;
            }
            let rv = l2g_8_avx2(
                _mm256_loadu_si256(r_sum.as_ptr() as *const __m256i),
                t0_lo, t0_hi, t1_lo, t1_hi, mask_frac, mask_512, mask_64, mask_lo4, mask_bit4,
                mask_ff, zero,
            );
            let gv = l2g_8_avx2(
                _mm256_loadu_si256(g_sum.as_ptr() as *const __m256i),
                t0_lo, t0_hi, t1_lo, t1_hi, mask_frac, mask_512, mask_64, mask_lo4, mask_bit4,
                mask_ff, zero,
            );
            let bv = l2g_8_avx2(
                _mm256_loadu_si256(b_sum.as_ptr() as *const __m256i),
                t0_lo, t0_hi, t1_lo, t1_hi, mask_frac, mask_512, mask_64, mask_lo4, mask_bit4,
                mask_ff, zero,
            );
            _mm256_storeu_si256(r_out.as_mut_ptr() as *mut __m256i, rv);
            _mm256_storeu_si256(g_out.as_mut_ptr() as *mut __m256i, gv);
            _mm256_storeu_si256(b_out.as_mut_ptr() as *mut __m256i, bv);
            for k in 0..8 {
                let d = dst.add(k * 4);
                *d = *r_out.get_unchecked(k) as u16;
                *d.add(1) = *g_out.get_unchecked(k) as u16;
                *d.add(2) = *b_out.get_unchecked(k) as u16;
                if WEBP_MSAN {
                    *d.add(3) = 0;
                }
            }
            dst = dst.add(32);
            r_ptr = r_ptr.add(8 * s2);
            g_ptr = g_ptr.add(8 * s2);
            b_ptr = b_ptr.add(8 * s2);
            i += 8;
        }
        while i < pairs {
            *dst = sum4(r_ptr, STEP as c_int, rgb_stride as c_int) as u16;
            *dst.add(1) = sum4(g_ptr, STEP as c_int, rgb_stride as c_int) as u16;
            *dst.add(2) = sum4(b_ptr, STEP as c_int, rgb_stride as c_int) as u16;
            if WEBP_MSAN {
                *dst.add(3) = 0;
            }
            dst = dst.add(4);
            r_ptr = r_ptr.add(s2);
            g_ptr = g_ptr.add(s2);
            b_ptr = b_ptr.add(s2);
            i += 1;
        }
        if (width & 1) != 0 {
            *dst = sum2(r_ptr, rgb_stride as c_int) as u16;
            *dst.add(1) = sum2(g_ptr, rgb_stride as c_int) as u16;
            *dst.add(2) = sum2(b_ptr, rgb_stride as c_int) as u16;
            if WEBP_MSAN {
                *dst.add(3) = 0;
            }
        }
    }
}

pub unsafe fn WebPAccumulateRGB(
    mut r_ptr: *const u8,
    mut g_ptr: *const u8,
    mut b_ptr: *const u8,
    step: c_int,
    rgb_stride: c_int,
    mut dst: *mut u16,
    width: c_int,
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        feature = "use_gamma_compression"
    ))]
    if width >= 16 && (step == 3 || step == 4) && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime CPU detection confirmed AVX2; pointer bounds match scalar loop.
        unsafe {
            if step == 3 {
                accumulate_rgb_avx2::<3>(r_ptr, g_ptr, b_ptr, rgb_stride as isize, dst, width as usize);
            } else {
                accumulate_rgb_avx2::<4>(r_ptr, g_ptr, b_ptr, rgb_stride as isize, dst, width as usize);
            }
        }
        return;
    }
    for _ in 0..(width >> 1) {
        unsafe {
            *dst = sum4(r_ptr, step, rgb_stride) as u16;
            *(dst.add(1)) = sum4(g_ptr, step, rgb_stride) as u16;
            *(dst.add(2)) = sum4(b_ptr, step, rgb_stride) as u16;
            // MemorySanitizer may raise false positives with data that passes through
            // RGBA32PackedToPlanar_16b_SSE41() due to incorrect modeling of shuffles.
            // See https://crbug.com/webp/573.
            if WEBP_MSAN {
                *(dst.add(3)) = 0;
            }
            dst = dst.add(4);
            r_ptr = r_ptr.offset((2 * step) as isize);
            g_ptr = g_ptr.offset((2 * step) as isize);
            b_ptr = b_ptr.offset((2 * step) as isize);
        }
    }
    if width & 1 != 0 {
        unsafe {
            *dst = sum2(r_ptr, rgb_stride) as u16;
            *(dst.add(1)) = sum2(g_ptr, rgb_stride) as u16;
            *(dst.add(2)) = sum2(b_ptr, rgb_stride) as u16;
            // MemorySanitizer may raise false positives with data that passes through
            // RGBA32PackedToPlanar_16b_SSE41() due to incorrect modeling of shuffles.
            // See https://crbug.com/webp/573.
            if WEBP_MSAN {
                *(dst.add(3)) = 0;
            }
        }
    }
}

unsafe fn ImportYUVAFromRGBA_C(
    mut r_ptr: *const u8,
    mut g_ptr: *const u8,
    mut b_ptr: *const u8,
    mut a_ptr: *const u8,
    step: c_int,       // bytes per pixel
    rgb_stride: c_int, // bytes per scanline
    mut has_alpha: c_int,
    width: c_int,
    height: c_int,
    tmp_rgb: *mut u16,
    y_stride: c_int,
    u_stride: c_int,
    v_stride: c_int,
    a_stride: c_int,
    mut dst_y: *mut u8,
    mut dst_u: *mut u8,
    mut dst_v: *mut u8,
    mut dst_a: *mut u8,
) {
    let is_rgb = r_ptr < b_ptr; // otherwise it's bgr
    let uv_width = (width + 1) >> 1;

    has_alpha &= (!dst_a.is_null()) as c_int;
    if has_alpha != 0 {
        #[cfg(all(feature = "use_gamma_compression", feature = "use_inverse_alpha_table"))]
        debug_assert!(K_ALPHA_FIX + GAMMA_FIX <= 31);
    }

    unsafe {
        WebPInitGammaTables();
    }

    // Downsample Y/U/V planes, two rows at a time
    for _y in 0..(height >> 1) {
        let mut rows_have_alpha = has_alpha;
        if is_rgb {
            unsafe {
                WebPConvertRGBToY.expect("WebPConvertRGBToY is set")(r_ptr, dst_y, width, step);
                WebPConvertRGBToY.expect("WebPConvertRGBToY is set")(
                    r_ptr.offset(rgb_stride as isize),
                    dst_y.offset(y_stride as isize),
                    width,
                    step,
                );
            }
        } else {
            unsafe {
                WebPConvertBGRToY.expect("WebPConvertBGRToY is set")(b_ptr, dst_y, width, step);
                WebPConvertBGRToY.expect("WebPConvertBGRToY is set")(
                    b_ptr.offset(rgb_stride as isize),
                    dst_y.offset(y_stride as isize),
                    width,
                    step,
                );
            }
        }
        dst_y = unsafe { dst_y.offset(2 * y_stride as isize) };
        if has_alpha != 0 {
            rows_have_alpha &= (unsafe {
                WebPExtractAlpha.expect("WebPExtractAlpha is set")(
                    a_ptr, rgb_stride, width, 2, dst_a, a_stride,
                )
            } == 0) as c_int;
            dst_a = unsafe { dst_a.offset(2 * a_stride as isize) };
        } else if !dst_a.is_null() {
            unsafe {
                for _i in 0..2 {
                    std::ptr::write_bytes(dst_a, 0xff, width as usize);
                    dst_a = dst_a.offset(a_stride as isize);
                }
            }
        }
        // Collect averaged R/G/B(/A)
        if rows_have_alpha == 0 {
            unsafe { WebPAccumulateRGB(r_ptr, g_ptr, b_ptr, step, rgb_stride, tmp_rgb, width) };
        } else {
            unsafe { WebPAccumulateRGBA(r_ptr, g_ptr, b_ptr, a_ptr, rgb_stride, tmp_rgb, width) };
        }
        // Convert to U/V
        unsafe {
            WebPConvertRGBA32ToUV.expect("WebPConvertRGBA32ToUV is set")(
                tmp_rgb, dst_u, dst_v, uv_width,
            );
        }
        dst_u = unsafe { dst_u.offset(u_stride as isize) };
        dst_v = unsafe { dst_v.offset(v_stride as isize) };
        r_ptr = r_ptr.wrapping_offset(2 * rgb_stride as isize);
        b_ptr = b_ptr.wrapping_offset(2 * rgb_stride as isize);
        g_ptr = g_ptr.wrapping_offset(2 * rgb_stride as isize);
        if has_alpha != 0 {
            a_ptr = a_ptr.wrapping_offset(2 * rgb_stride as isize);
        }
    }
}

unsafe fn ImportYUVAFromRGBALastLine_C(
    r_ptr: *const u8,
    g_ptr: *const u8,
    b_ptr: *const u8,
    a_ptr: *const u8,
    step: c_int, // bytes per pixel
    has_alpha: c_int,
    width: c_int,
    tmp_rgb: *mut u16,
    dst_y: *mut u8,
    dst_u: *mut u8,
    dst_v: *mut u8,
    dst_a: *mut u8,
) {
    let is_rgb = r_ptr < b_ptr; // otherwise it's bgr
    let uv_width = (width + 1) >> 1;
    let mut row_has_alpha = (has_alpha != 0 && !dst_a.is_null()) as c_int;

    if is_rgb {
        unsafe {
            WebPConvertRGBToY.expect("WebPConvertRGBToY is set")(r_ptr, dst_y, width, step);
        }
    } else {
        unsafe {
            WebPConvertBGRToY.expect("WebPConvertBGRToY is set")(b_ptr, dst_y, width, step);
        }
    }
    if row_has_alpha != 0 {
        row_has_alpha &= (unsafe {
            WebPExtractAlpha.expect("WebPExtractAlpha is set")(a_ptr, 0, width, 1, dst_a, 0)
        } == 0) as c_int;
    } else if !dst_a.is_null() {
        unsafe {
            std::ptr::write_bytes(dst_a, 0xff, width as usize);
        }
    }
    // Collect averaged R/G/B(/A)
    if row_has_alpha == 0 {
        // Collect averaged R/G/B
        unsafe {
            WebPAccumulateRGB(r_ptr, g_ptr, b_ptr, step, /* rgb_stride = */ 0, tmp_rgb, width)
        };
    } else {
        unsafe {
            WebPAccumulateRGBA(
                r_ptr, g_ptr, b_ptr, a_ptr, /* rgb_stride = */ 0, tmp_rgb, width,
            )
        };
    }
    // Convert to U/V
    unsafe {
        WebPConvertRGBA32ToUV.expect("WebPConvertRGBA32ToUV is set")(
            tmp_rgb, dst_u, dst_v, uv_width,
        );
    }
}

//-----------------------------------------------------------------------------

/// Must be called before using the `WebPConvert*To{Y,UV}` converters.
#[unsafe(export_name = prefix!(WebPInitConvertARGBToYUV))]
pub unsafe extern "C" fn WebPInitConvertARGBToYUV() {
    webp_init_convert_argb_to_yuv();
}

webp_dsp_init_func!(webp_init_convert_argb_to_yuv, {
    unsafe {
        std::ptr::write(&raw mut WebPConvertARGBToY, Some(convert_argb_to_y_rust));
        std::ptr::write(&raw mut WebPConvertARGBToUV, Some(WebPConvertARGBToUV_C));

        std::ptr::write(&raw mut WebPConvertRGBToY, Some(convert_rgb_to_y_rust));
        std::ptr::write(&raw mut WebPConvertBGRToY, Some(convert_bgr_to_y_rust));

        std::ptr::write(&raw mut WebPConvertRGBA32ToUV, Some(WebPConvertRGBA32ToUV_C));

        std::ptr::write(&raw mut WebPImportYUVAFromRGBA, Some(ImportYUVAFromRGBA_C));
        std::ptr::write(
            &raw mut WebPImportYUVAFromRGBALastLine,
            Some(ImportYUVAFromRGBALastLine_C),
        );

        let vp8_cpu_info = get_vp8_cpu_info();
        if let Some(get_cpu_info) = vp8_cpu_info {
            if WEBP_USE_SSE2 {
                if get_cpu_info(CPUFeature::Sse2) != 0 {
                    WebPInitConvertARGBToYUVSSE2();
                }
            }
            if WEBP_USE_SSE41 {
                if get_cpu_info(CPUFeature::Sse4_1) != 0 {
                    WebPInitConvertARGBToYUVSSE41();
                }
            }
        }

        if WEBP_USE_NEON {
            if WEBP_NEON_OMIT_C_CODE
                || vp8_cpu_info.map_or(false, |get_cpu_info| get_cpu_info(CPUFeature::Neon) != 0)
            {
                WebPInitConvertARGBToYUVNEON();
            }
        }

        debug_assert!((&raw const WebPConvertARGBToY).read().is_some());
        debug_assert!((&raw const WebPConvertARGBToUV).read().is_some());
        debug_assert!((&raw const WebPConvertRGBToY).read().is_some());
        debug_assert!((&raw const WebPConvertBGRToY).read().is_some());
        debug_assert!((&raw const WebPConvertRGBA32ToUV).read().is_some());
        debug_assert!((&raw const WebPImportYUVAFromRGBA).read().is_some());
        debug_assert!((&raw const WebPImportYUVAFromRGBALastLine).read().is_some());
    }
});

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_sum4() -> Result<()> {
        unsafe {
            WebPInitGammaTables();
            verify_eq!(
                sum4([1, 1, 1, 1].as_ptr(), 1, 2),
                linear_to_gamma(4 * gamma_to_linear(1), 0) as u32
            )?;
            verify_eq!(
                sum4([2, 0, 2, 0, 2, 0, 2, 0].as_ptr(), 2, 2),
                linear_to_gamma(4 * gamma_to_linear(2), 0) as u32
            )?;
        }
        Ok(())
    }

    #[gtest]
    fn test_sum2() -> Result<()> {
        unsafe {
            WebPInitGammaTables();
            verify_eq!(
                sum2([1, 1].as_ptr(), 1),
                linear_to_gamma(2 * gamma_to_linear(1), 1) as u32
            )?;
            verify_eq!(
                sum2([2, 0, 2, 0].as_ptr(), 2),
                linear_to_gamma(2 * gamma_to_linear(2), 1) as u32
            )?;
        }
        Ok(())
    }

    #[gtest]
    fn test_gamma_table_boundaries() -> Result<()> {
        // SAFETY: Thread-safe one-time initialization guarded by `webp_dsp_init_func!`.
        unsafe { WebPInitGammaTables() };
        verify_eq!(gamma_to_linear(0), 0)?;
        let max_linear = gamma_to_linear(255);
        verify_eq!(linear_to_gamma(0, 0), 0)?;
        verify_eq!(linear_to_gamma(4 * max_linear, 0), 255 << 2)?;
        // SAFETY: `sum4` reads offsets `0`, `step`, `rgb_stride`, and `rgb_stride + step`
        // (`0..=3`), all within the 4-element array.
        verify_eq!(unsafe { sum4([255, 255, 255, 255].as_ptr(), 1, 2) }, 255 << 2)?;
        for v in 0..=255u8 {
            let lin = gamma_to_linear(v);
            let roundtrip = (linear_to_gamma(4 * lin, 0) + 2) >> 2;
            verify_true!((roundtrip - v as c_int).abs() <= 1)?;
        }
        Ok(())
    }
}
