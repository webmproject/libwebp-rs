// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! WebPPicture utils for colorspace conversion

use libc::{c_double, c_float, c_int, c_void, memcpy};
use std::ptr;

#[cfg(target_endian = "big")]
use crate::dsp::WebPPackARGB;
use crate::dsp::{
    vp8_rgb_to_u, vp8_rgb_to_v, vp8_rgb_to_y, VP8CPUInfo, VP8GetCPUInfo, VP8LConvertBGRAToRGBA,
    VP8LDspInit, WebPAccumulateRGB, WebPAccumulateRGBA, WebPConvertBGRToY, WebPConvertRGBToY,
    WebPExtractAlpha, WebPGetLinePairConverter, WebPHasAlpha32b, WebPHasAlpha8b,
    WebPImportYUVAFromRGBA, WebPImportYUVAFromRGBALastLine, WebPInitAlphaProcessing,
    WebPInitConvertARGBToYUV, WebPInitGammaTables, WebPPackRGB, WEBP_MSAN, YUV_FIX, YUV_HALF,
};
use crate::enc::{
    webp_encoding_set_error, webp_picture_alloc_argb, webp_picture_alloc_yuva, WebPPictureAlloc,
};
use crate::utils::{try_vec_filled, vp8_init_random, vp8_random_bits, VP8Random};
use crate::webp::encode::{WebPEncCSP, WebPEncodingError, WebPPicture};
use crate::webp_dsp_init_func;

use sharpyuv_rs::{
    SharpYuvConversionMatrix, SharpYuvConvert, SharpYuvGetConversionMatrix, SharpYuvInit,
    SharpYuvMatrixType,
};

/// Gives the offset of each channel in a `u32` containing ARGB.
/// In big-endian memory, `0xff000000` is stored as `0xff, 0x00, 0x00, 0x00`.
#[cfg(target_endian = "big")]
#[inline(always)]
const fn channel_offset(i: isize) -> isize {
    i
}

/// Gives the offset of each channel in a `u32` containing ARGB.
/// In little-endian memory, `0xff000000` is stored as `0x00, 0x00, 0x00, 0xff`.
#[cfg(not(target_endian = "big"))]
#[inline(always)]
const fn channel_offset(i: isize) -> isize {
    3 - i
}

const ALPHA_OFFSET: isize = channel_offset(0);

//------------------------------------------------------------------------------
// Detection of non-trivial transparency

/// Returns true if alpha[] has non-0xff values.
fn check_non_opaque(
    mut alpha: *const u8,
    width: c_int,
    mut height: c_int,
    x_step: c_int,
    y_step: c_int,
) -> bool {
    if alpha.is_null() {
        return false;
    }
    unsafe { WebPInitAlphaProcessing() };
    if x_step == 1 {
        while height > 0 {
            height -= 1;
            if unsafe { WebPHasAlpha8b.expect("WebPHasAlpha8b is set")(alpha, width) } {
                return true;
            }
            alpha = unsafe { alpha.offset(y_step as isize) };
        }
    } else {
        while height > 0 {
            height -= 1;
            if unsafe { WebPHasAlpha32b.expect("WebPHasAlpha32b is set")(alpha, width) } {
                return true;
            }
            alpha = unsafe { alpha.offset(y_step as isize) };
        }
    }
    false
}

/// Checking for the presence of non-opaque alpha.
#[allow(non_snake_case)]
#[unsafe(export_name = prefix!(WebPPictureHasTransparency))]
pub extern "C" fn WebPPictureHasTransparency(picture: *const WebPPicture) -> c_int {
    if picture.is_null() {
        return 0;
    }
    if unsafe { (*picture).use_argb != 0 } {
        if !unsafe { (*picture).argb.is_null() } {
            return check_non_opaque(
                unsafe { ((*picture).argb as *const u8).offset(ALPHA_OFFSET) },
                unsafe { (*picture).width },
                unsafe { (*picture).height },
                4,
                unsafe { (*picture).argb_stride } * size_of::<u32>() as c_int,
            ) as c_int;
        }
        return 0;
    }
    return check_non_opaque(
        unsafe { (*picture).a },
        unsafe { (*picture).width },
        unsafe { (*picture).height },
        1,
        unsafe { (*picture).a_stride },
    ) as c_int;
}

//------------------------------------------------------------------------------
// Sharp RGB->YUV conversion

const MIN_DIMENSION_ITERATIVE_CONVERSION: c_int = 4;

//------------------------------------------------------------------------------
// Main function

unsafe fn preprocess_argb(
    r_ptr: *const u8,
    g_ptr: *const u8,
    b_ptr: *const u8,
    step: c_int,
    rgb_stride: c_int,
    picture: *const WebPPicture,
) -> c_int {
    let ok = unsafe {
        SharpYuvConvert(
            r_ptr as *const c_void,
            g_ptr as *const c_void,
            b_ptr as *const c_void,
            step,
            rgb_stride,
            /* rgb_bit_depth= */ 8,
            (*picture).y as (*mut c_void),
            (*picture).y_stride,
            (*picture).u as (*mut c_void),
            (*picture).uv_stride,
            (*picture).v as (*mut c_void),
            (*picture).uv_stride,
            /* yuv_bit_depth= */ 8,
            (*picture).width,
            (*picture).height,
            SharpYuvGetConversionMatrix(SharpYuvMatrixType::SharpYuvMatrixWebp),
        )
    };
    if ok == 0 {
        return unsafe {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorOutOfMemory)
        };
    }
    ok
}

#[inline(always)]
fn convert_row_to_y(
    r_ptr: *const u8,
    g_ptr: *const u8,
    b_ptr: *const u8,
    step: c_int,
    dst_y: *mut u8,
    width: c_int,
    rg: *mut VP8Random,
) {
    for (i, j) in (0..width).zip((0..width * step).step_by(step as usize)) {
        unsafe {
            *(dst_y.offset(i as isize)) = vp8_rgb_to_y(
                *(r_ptr.offset(j as isize)) as c_int,
                *(g_ptr.offset(j as isize)) as c_int,
                *(b_ptr.offset(j as isize)) as c_int,
                vp8_random_bits(rg, YUV_FIX),
            ) as u8;
        }
    }
}

#[inline(always)]
fn convert_rows_to_uv(
    mut rgb: *const u16,
    dst_u: *mut u8,
    dst_v: *mut u8,
    width: c_int,
    rg: *mut VP8Random,
) {
    for i in 0..width {
        let (r, g, b) = unsafe { (*rgb as c_int, *rgb.add(1) as c_int, *rgb.add(2) as c_int) };
        unsafe {
            *dst_u.offset(i as isize) =
                vp8_rgb_to_u(r, g, b, vp8_random_bits(rg, YUV_FIX + 2)) as u8;
            *dst_v.offset(i as isize) =
                vp8_rgb_to_v(r, g, b, vp8_random_bits(rg, YUV_FIX + 2)) as u8;
            rgb = rgb.add(4);
        }
    }
}

fn import_yuva_from_rgba(
    mut r_ptr: *const u8,
    mut g_ptr: *const u8,
    mut b_ptr: *const u8,
    mut a_ptr: *const u8,
    step: c_int,       // bytes per pixel
    rgb_stride: c_int, // bytes per scanline
    dithering: c_float,
    mut use_iterative_conversion: c_int,
    picture: *mut WebPPicture,
) -> c_int {
    let width = unsafe { (*picture).width };
    let height = unsafe { (*picture).height };
    let has_alpha = check_non_opaque(a_ptr, width, height, step, rgb_stride);

    unsafe {
        (*picture).colorspace =
            if has_alpha { WebPEncCSP::WEBP_YUV420A } else { WebPEncCSP::WebpYuv420 }
    };
    unsafe {
        (*picture).use_argb = 0;
    }

    // disable smart conversion if source is too small (overkill).
    if width < MIN_DIMENSION_ITERATIVE_CONVERSION || height < MIN_DIMENSION_ITERATIVE_CONVERSION {
        use_iterative_conversion = 0;
    }

    if unsafe { webp_picture_alloc_yuva(picture) } == 0 {
        return 0;
    }
    if has_alpha {
        debug_assert!(step == 4);
    }

    if use_iterative_conversion != 0 {
        unsafe { SharpYuvInit(std::mem::transmute(VP8GetCPUInfo)) };
        if unsafe { preprocess_argb(r_ptr, g_ptr, b_ptr, step, rgb_stride, picture) } == 0 {
            return 0;
        }
        if has_alpha {
            unsafe {
                WebPExtractAlpha.expect("WebPExtractAlpha is set")(
                    a_ptr,
                    rgb_stride,
                    width,
                    height,
                    (*picture).a,
                    (*picture).a_stride,
                )
            };
        }
    } else {
        let uv_width = (width + 1) >> 1;
        // temporary storage for accumulated R/G/B values during conversion to U/V
        let tmp_rgb_size = 4 * uv_width as usize;
        let mut dst_y = unsafe { (*picture).y };
        let mut dst_u = unsafe { (*picture).u };
        let mut dst_v = unsafe { (*picture).v };
        let mut dst_a = unsafe { (*picture).a };
        let mut base_rg = std::mem::MaybeUninit::<VP8Random>::uninit();
        let rg: *mut VP8Random = if dithering > 0. {
            unsafe { vp8_init_random(base_rg.as_mut_ptr(), dithering) };
            base_rg.as_mut_ptr()
        } else {
            ptr::null_mut()
        };
        unsafe { WebPInitConvertARGBToYUV() };
        unsafe { WebPInitGammaTables() };

        let Some(mut tmp_rgb) = try_vec_filled(tmp_rgb_size, 0) else {
            return unsafe {
                webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorOutOfMemory)
            };
        };

        if rg.is_null() {
            // Downsample Y/U/V planes, two rows at a time
            // SAFETY: `tmp_rgb` is initialized with length `4 * uv_width`, which is sufficient for
            // accumulating two rows of `width` pixels into `uv_width` groups of 4 elements. Source
            // and destination plane pointers and strides are valid per `WebPPictureAllocYUVA`.
            unsafe {
                WebPImportYUVAFromRGBA.expect("WebPImportYUVAFromRGBA is set")(
                    r_ptr,
                    g_ptr,
                    b_ptr,
                    a_ptr,
                    step,
                    rgb_stride,
                    has_alpha as c_int,
                    width,
                    height,
                    tmp_rgb.as_mut_ptr(),
                    (*picture).y_stride,
                    (*picture).uv_stride,
                    (*picture).a_stride,
                    dst_y,
                    dst_u,
                    dst_v,
                    dst_a,
                );
            }
            if height & 1 != 0 {
                dst_y =
                    unsafe { dst_y.offset(((height - 1) as isize * (*picture).y_stride as isize)) };
                dst_u = unsafe {
                    dst_u.offset(((height >> 1) as isize * (*picture).uv_stride as isize))
                };
                dst_v = unsafe {
                    dst_v.offset(((height >> 1) as isize * (*picture).uv_stride as isize))
                };
                r_ptr = unsafe { r_ptr.offset(((height - 1) as isize * rgb_stride as isize)) };
                b_ptr = unsafe { b_ptr.offset(((height - 1) as isize * rgb_stride as isize)) };
                g_ptr = unsafe { g_ptr.offset(((height - 1) as isize * rgb_stride as isize)) };
                if has_alpha {
                    dst_a = unsafe {
                        dst_a.offset(((height - 1) as isize * (*picture).a_stride as isize))
                    };
                    a_ptr = unsafe { a_ptr.offset(((height - 1) as isize * rgb_stride as isize)) };
                }
                // SAFETY: `tmp_rgb` is initialized with length `4 * uv_width`, and
                // source/destination pointers are offset to the final odd row
                // within the allocated image planes.
                unsafe {
                    WebPImportYUVAFromRGBALastLine.expect("WebPImportYUVAFromRGBALastLine is set")(
                        r_ptr,
                        g_ptr,
                        b_ptr,
                        a_ptr,
                        step,
                        has_alpha as c_int,
                        width,
                        tmp_rgb.as_mut_ptr(),
                        dst_y,
                        dst_u,
                        dst_v,
                        dst_a,
                    );
                }
            }
        } else {
            // Copy of WebPImportYUVAFromRGBA/WebPImportYUVAFromRGBALastLine,
            // but with dithering.
            for _y in 0..(height >> 1) {
                let mut rows_have_alpha = has_alpha;
                convert_row_to_y(r_ptr, g_ptr, b_ptr, step, dst_y, width, rg);
                convert_row_to_y(
                    unsafe { r_ptr.offset(rgb_stride as isize) },
                    unsafe { g_ptr.offset(rgb_stride as isize) },
                    unsafe { b_ptr.offset(rgb_stride as isize) },
                    step,
                    unsafe { dst_y.offset((*picture).y_stride as isize) },
                    width,
                    rg,
                );
                dst_y = unsafe { dst_y.offset((2 * (*picture).y_stride) as isize) };
                if has_alpha {
                    rows_have_alpha = rows_have_alpha
                        && unsafe {
                            WebPExtractAlpha.expect("WebPExtractAlpha is set")(
                                a_ptr,
                                rgb_stride,
                                width,
                                2,
                                dst_a,
                                (*picture).a_stride,
                            ) == 0
                        };
                    dst_a = unsafe { dst_a.offset((2 * (*picture).a_stride) as isize) };
                }
                // Collect averaged R/G/B(/A)
                if !rows_have_alpha {
                    // SAFETY: `tmp_rgb` has length `4 * uv_width` where `uv_width = (width + 1) >>
                    // 1`. `WebPAccumulateRGB` writes 4 `u16` elements per pair
                    // of pixels across `width` pixels (`uv_width` iterations),
                    // staying within `tmp_rgb`.
                    unsafe {
                        WebPAccumulateRGB(
                            r_ptr,
                            g_ptr,
                            b_ptr,
                            step,
                            rgb_stride,
                            tmp_rgb.as_mut_ptr(),
                            width,
                        );
                    }
                } else {
                    // SAFETY: `tmp_rgb` has length `4 * uv_width` (`uv_width = (width + 1) >> 1`),
                    // matching the `uv_width` groups of 4 `u16` values written by
                    // `WebPAccumulateRGBA`.
                    unsafe {
                        WebPAccumulateRGBA(
                            r_ptr,
                            g_ptr,
                            b_ptr,
                            a_ptr,
                            rgb_stride,
                            tmp_rgb.as_mut_ptr(),
                            width,
                        );
                    }
                }
                // Convert to U/V
                convert_rows_to_uv(tmp_rgb.as_ptr(), dst_u, dst_v, uv_width, rg);
                dst_u = unsafe { dst_u.offset((*picture).uv_stride as isize) };
                dst_v = unsafe { dst_v.offset((*picture).uv_stride as isize) };
                r_ptr = unsafe { r_ptr.offset((2 * rgb_stride) as isize) };
                b_ptr = unsafe { b_ptr.offset((2 * rgb_stride) as isize) };
                g_ptr = unsafe { g_ptr.offset((2 * rgb_stride) as isize) };
                if has_alpha {
                    a_ptr = unsafe { a_ptr.offset((2 * rgb_stride) as isize) };
                }
            }
            if height & 1 != 0 {
                // extra last row
                let mut row_has_alpha = has_alpha;
                convert_row_to_y(r_ptr, g_ptr, b_ptr, step, dst_y, width, rg);
                if row_has_alpha {
                    row_has_alpha = row_has_alpha
                        && unsafe {
                            WebPExtractAlpha.expect("WebPExtractAlpha is set")(
                                a_ptr, 0, width, 1, dst_a, 0,
                            ) == 0
                        };
                }
                // Collect averaged R/G/B(/A)
                if !row_has_alpha {
                    // Collect averaged R/G/B
                    // SAFETY: `tmp_rgb` has length `4 * uv_width` (`uv_width = (width + 1) >> 1`),
                    // matching the `uv_width` groups of 4 `u16` values written by
                    // `WebPAccumulateRGB`.
                    unsafe {
                        WebPAccumulateRGB(
                            r_ptr,
                            g_ptr,
                            b_ptr,
                            step,
                            /* rgb_stride = */ 0,
                            tmp_rgb.as_mut_ptr(),
                            width,
                        );
                    }
                } else {
                    // SAFETY: `tmp_rgb` has length `4 * uv_width` (`uv_width = (width + 1) >> 1`),
                    // matching the `uv_width` groups of 4 `u16` values written by
                    // `WebPAccumulateRGBA`.
                    unsafe {
                        WebPAccumulateRGBA(
                            r_ptr,
                            g_ptr,
                            b_ptr,
                            a_ptr,
                            /* rgb_stride = */ 0,
                            tmp_rgb.as_mut_ptr(),
                            width,
                        );
                    }
                }
                convert_rows_to_uv(tmp_rgb.as_ptr(), dst_u, dst_v, uv_width, rg);
            }
        }
    }
    1
}

//------------------------------------------------------------------------------
// call for ARGB->YUVA conversion

fn picture_argb_to_yuva(
    picture: *mut WebPPicture,
    colorspace: WebPEncCSP,
    dithering: c_float,
    use_iterative_conversion: c_int,
) -> c_int {
    if picture.is_null() {
        return 0;
    }
    if unsafe { (*picture).argb.is_null() } {
        unsafe { webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorNullParameter) }
    } else if (colorspace as c_int) & (WebPEncCSP::WebpCspUvMask as c_int)
        != (WebPEncCSP::WebpYuv420 as c_int)
    {
        unsafe {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorInvalidConfiguration)
        }
    } else {
        let argb = unsafe { (*picture).argb } as *const u8;
        let a = unsafe { argb.offset(channel_offset(0)) };
        let r = unsafe { argb.offset(channel_offset(1)) };
        let g = unsafe { argb.offset(channel_offset(2)) };
        let b = unsafe { argb.offset(channel_offset(3)) };
        unsafe { (*picture).colorspace = WebPEncCSP::WebpYuv420 };
        import_yuva_from_rgba(
            r,
            g,
            b,
            a,
            4,
            4 * unsafe { (*picture).argb_stride },
            dithering,
            use_iterative_conversion,
            picture,
        )
    }
}

/// Same as WebPPictureARGBToYUVA(), but the conversion is done using
/// pseudo-random dithering with a strength 'dithering' between
/// 0.0 (no dithering) and 1.0 (maximum dithering). This is useful
/// for photographic picture.
#[allow(non_snake_case)]
#[unsafe(export_name = prefix!(WebPPictureARGBToYUVADithered))]
#[must_use]
pub extern "C" fn WebPPictureARGBToYUVADithered(
    picture: *mut WebPPicture,
    colorspace: WebPEncCSP,
    dithering: c_float,
) -> c_int {
    picture_argb_to_yuva(picture, colorspace, dithering, 0)
}

/// Converts picture->argb data to the YUV420A format. The 'colorspace'
/// parameter is deprecated and should be equal to WEBP_YUV420.
/// Upon return, picture->use_argb is set to false. The presence of real
/// non-opaque transparent values is detected, and 'colorspace' will be
/// adjusted accordingly. Note that this method is lossy.
/// Returns false in case of error.
#[allow(non_snake_case)]
#[unsafe(export_name = prefix!(WebPPictureARGBToYUVA))]
#[must_use]
pub extern "C" fn WebPPictureARGBToYUVA(
    picture: *mut WebPPicture,
    colorspace: WebPEncCSP, /* colorspace = WEBP_YUV420 */
) -> c_int {
    picture_argb_to_yuva(picture, colorspace, 0., 0)
}

/// Performs 'sharp' RGBA->YUVA420 downsampling and colorspace conversion
/// Downsampling is handled with extra care in case of color clipping. This
/// method is roughly 2x slower than WebPPictureARGBToYUVA() but produces better
/// and sharper YUV representation.
/// Returns false in case of error.
#[allow(non_snake_case)]
#[unsafe(export_name = prefix!(WebPPictureSharpARGBToYUVA))]
#[must_use]
pub extern "C" fn WebPPictureSharpARGBToYUVA(picture: *mut WebPPicture) -> c_int {
    picture_argb_to_yuva(picture, WebPEncCSP::WebpYuv420, 0., 1)
}

/// kept for backward compatibility
#[allow(non_snake_case)]
#[unsafe(export_name = prefix!(WebPPictureSmartARGBToYUVA))]
#[must_use]
pub extern "C" fn WebPPictureSmartARGBToYUVA(picture: *mut WebPPicture) -> c_int {
    WebPPictureSharpARGBToYUVA(picture)
}

//------------------------------------------------------------------------------
// call for YUVA -> ARGB conversion

/// Converts picture->yuv to picture->argb and sets picture->use_argb to true.
/// The input format must be YUV_420 or YUV_420A. The conversion from YUV420 to
/// ARGB incurs a small loss too.
/// Note that the use of this colorspace is discouraged if one has access to the
/// raw ARGB samples, since using YUV420 is comparatively lossy.
/// Returns false in case of error.
#[allow(non_snake_case)]
#[unsafe(export_name = prefix!(WebPPictureYUVAToARGB))]
#[must_use]
pub extern "C" fn WebPPictureYUVAToARGB(picture: *mut WebPPicture) -> c_int {
    if picture.is_null() {
        return 0;
    }
    if unsafe { (*picture).y.is_null() || (*picture).u.is_null() || (*picture).v.is_null() } {
        return unsafe {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorNullParameter)
        };
    }
    if (unsafe { (*picture).colorspace } as c_int) & (WebPEncCSP::WEBP_CSP_ALPHA_BIT as c_int) != 0
        && unsafe { (*picture).a.is_null() }
    {
        return unsafe {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorNullParameter)
        };
    }
    if (unsafe { (*picture).colorspace } as c_int) & (WebPEncCSP::WebpCspUvMask as c_int)
        != (WebPEncCSP::WebpYuv420 as c_int)
    {
        return unsafe {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorInvalidConfiguration)
        };
    }
    if unsafe { webp_picture_alloc_argb(picture) } == 0 {
        return 0;
    }
    unsafe {
        (*picture).use_argb = 1;
    }

    // Convert
    {
        let width = unsafe { (*picture).width };
        let height = unsafe { (*picture).height };
        let argb_stride = 4 * unsafe { (*picture).argb_stride };
        let mut dst = unsafe { (*picture).argb } as *mut u8;
        let (mut cur_u, mut cur_v, mut cur_y) =
            (unsafe { (*picture).u }, unsafe { (*picture).v }, unsafe { (*picture).y });
        let upsample = unsafe { WebPGetLinePairConverter(ALPHA_OFFSET > 0) };

        // First row, with replicated top samples.
        unsafe {
            upsample.unwrap()(
                cur_y,
                ptr::null(),
                cur_u,
                cur_v,
                cur_u,
                cur_v,
                dst,
                ptr::null_mut(),
                width,
            )
        };
        cur_y = unsafe { cur_y.offset((*picture).y_stride as isize) };
        dst = unsafe { dst.offset(argb_stride as isize) };
        // Center rows.
        for y in (1..(height - 1)).step_by(2) {
            let top_u = cur_u;
            let top_v = cur_v;
            cur_u = unsafe { cur_u.offset((*picture).uv_stride as isize) };
            cur_v = unsafe { cur_v.offset((*picture).uv_stride as isize) };
            unsafe {
                upsample.unwrap()(
                    cur_y,
                    cur_y.offset((*picture).y_stride as isize),
                    top_u,
                    top_v,
                    cur_u,
                    cur_v,
                    dst,
                    dst.offset(argb_stride as isize),
                    width,
                )
            };
            cur_y = unsafe { cur_y.offset(2 * (*picture).y_stride as isize) };
            dst = unsafe { dst.offset(2 * argb_stride as isize) };
        }
        // Last row (if needed), with replicated bottom samples.
        if height > 1 && ((height & 1) == 0) {
            unsafe {
                upsample.unwrap()(
                    cur_y,
                    ptr::null(),
                    cur_u,
                    cur_v,
                    cur_u,
                    cur_v,
                    dst,
                    ptr::null_mut(),
                    width,
                )
            };
        }
        // Insert alpha values if needed, in replacement for the default 0xff ones.
        if (unsafe { (*picture).colorspace } as c_int) & (WebPEncCSP::WEBP_CSP_ALPHA_BIT as c_int)
            != 0
        {
            for y in 0..height {
                let argb_dst =
                    unsafe { (*picture).argb.offset((y * (*picture).argb_stride) as isize) };
                let src = unsafe { (*picture).a.offset((y * (*picture).a_stride) as isize) };
                for x in 0..width {
                    unsafe {
                        *(argb_dst.offset(x as isize)) = *(argb_dst.offset(x as isize))
                            & 0x00ffffff
                            | ((*(src.offset(x as isize)) as u32) << 24);
                    }
                }
            }
        }
    }
    1
}

//------------------------------------------------------------------------------
// automatic import / conversion

fn import(
    picture: *mut WebPPicture,
    mut rgb: *const u8,
    rgb_stride: c_int,
    step: c_int,
    swap_rb: c_int,
    import_alpha: c_int,
) -> c_int {
    // swap_rb -> b,g,r,a , !swap_rb -> r,g,b,a
    let mut r_ptr = unsafe { rgb.add(if swap_rb != 0 { 2 } else { 0 }) };
    let mut g_ptr = unsafe { rgb.add(1) };
    let mut b_ptr = unsafe { rgb.add(if swap_rb != 0 { 0 } else { 2 }) };
    let width = unsafe { (*picture).width };
    let height = unsafe { (*picture).height };

    if rgb_stride.abs() < (if import_alpha != 0 { 4 } else { 3 }) * width {
        return 0;
    }

    if unsafe { (*picture).use_argb == 0 } {
        let a_ptr = if import_alpha != 0 { unsafe { rgb.add(3) } } else { ptr::null() };
        return import_yuva_from_rgba(
            r_ptr, g_ptr, b_ptr, a_ptr, step, rgb_stride, 0., /* no dithering */
            0, picture,
        );
    }
    if unsafe { WebPPictureAlloc(picture) } == 0 {
        return 0;
    }
    unsafe { VP8LDspInit() };
    unsafe { WebPInitAlphaProcessing() };

    if import_alpha != 0 {
        // dst[] byte order is {a,r,g,b} for big-endian, {b,g,r,a} for little endian
        let mut dst = unsafe { (*picture).argb };
        let do_copy = ALPHA_OFFSET == 3 && swap_rb != 0;
        debug_assert!(step == 4);
        if do_copy {
            for y in 0..height {
                unsafe { memcpy(dst as *mut c_void, rgb as *const c_void, (width * 4) as usize) };
                rgb = unsafe { rgb.offset(rgb_stride as isize) };
                dst = unsafe { dst.offset((*picture).argb_stride as isize) };
            }
        } else {
            for y in 0..height {
                #[cfg(target_endian = "big")]
                {
                    // BGRA or RGBA input order.
                    // SAFETY: `WebPInitAlphaProcessing()` was called above, so `WebPPackARGB` is
                    // initialized and no concurrent writes occur. `WebPPictureAlloc` validated
                    // `width >= 1` and `height >= 1` and allocated `dst` with at least `width`
                    // aligned `u32` elements per row. The caller guarantees `rgb` (and `r_ptr`,
                    // `g_ptr`, `b_ptr`) points to a valid pixel row of at least `4 * width` bytes
                    // that does not overlap `dst`, and advancing `r_ptr`, `g_ptr`, and `b_ptr` by
                    // `rgb_stride` stays within the source buffer across all `height` rows.
                    unsafe {
                        let a_ptr = rgb.add(3);
                        WebPPackARGB.expect("WebPPackARGB is set")(
                            a_ptr,
                            r_ptr,
                            g_ptr,
                            b_ptr,
                            width as usize,
                            dst,
                        );
                        r_ptr = r_ptr.offset(rgb_stride as isize);
                        g_ptr = g_ptr.offset(rgb_stride as isize);
                        b_ptr = b_ptr.offset(rgb_stride as isize);
                    }
                }
                #[cfg(not(target_endian = "big"))]
                {
                    // RGBA input order. Need to swap R and B.
                    unsafe {
                        VP8LConvertBGRAToRGBA.expect("VP8LConvertBGRAToRGBA is set")(
                            rgb as *const u32,
                            width,
                            dst as *mut u8,
                        )
                    };
                }

                rgb = unsafe { rgb.offset(rgb_stride as isize) };
                dst = unsafe { dst.offset((*picture).argb_stride as isize) };
            }
        }
    } else {
        let mut dst = unsafe { (*picture).argb };
        debug_assert!(step >= 3);
        for y in 0..height {
            unsafe {
                WebPPackRGB.expect("WebPPackRGB is set")(r_ptr, g_ptr, b_ptr, width, step, dst)
            };
            r_ptr = unsafe { r_ptr.offset(rgb_stride as isize) };
            g_ptr = unsafe { g_ptr.offset(rgb_stride as isize) };
            b_ptr = unsafe { b_ptr.offset(rgb_stride as isize) };
            dst = unsafe { dst.offset((*picture).argb_stride as isize) };
        }
    }
    1
}

// Public API

/// Variants of the below, but taking BGR(A|X) input.
#[allow(non_snake_case)]
#[unsafe(export_name = prefix!(WebPPictureImportBGR))]
#[must_use]
#[cfg(not(feature = "webp_reduce_csp"))]
pub extern "C" fn WebPPictureImportBGR(
    picture: *mut WebPPicture,
    bgr: *const u8,
    bgr_stride: c_int,
) -> c_int {
    if !picture.is_null() && !bgr.is_null() {
        import(picture, bgr, bgr_stride, 3, 1, 0)
    } else {
        0
    }
}

#[allow(non_snake_case)]
#[unsafe(export_name = prefix!(WebPPictureImportBGRA))]
#[must_use]
#[cfg(not(feature = "webp_reduce_csp"))]
pub extern "C" fn WebPPictureImportBGRA(
    picture: *mut WebPPicture,
    bgra: *const u8,
    bgra_stride: c_int,
) -> c_int {
    if !picture.is_null() && !bgra.is_null() {
        import(picture, bgra, bgra_stride, 4, 1, 1)
    } else {
        0
    }
}

#[allow(non_snake_case)]
#[unsafe(export_name = prefix!(WebPPictureImportBGRX))]
#[must_use]
#[cfg(not(feature = "webp_reduce_csp"))]
pub extern "C" fn WebPPictureImportBGRX(
    picture: *mut WebPPicture,
    bgrx: *const u8,
    bgrx_stride: c_int,
) -> c_int {
    if !picture.is_null() && !bgrx.is_null() {
        import(picture, bgrx, bgrx_stride, 4, 1, 0)
    } else {
        0
    }
}

/// Colorspace conversion function to import RGB samples.
/// Previous buffer will be free'd, if any.
/// *rgb buffer should have a size of at least height * rgb_stride.
/// Returns false in case of memory error.
#[allow(non_snake_case)]
#[unsafe(export_name = prefix!(WebPPictureImportRGB))]
#[must_use]
pub extern "C" fn WebPPictureImportRGB(
    picture: *mut WebPPicture,
    rgb: *const u8,
    rgb_stride: c_int,
) -> c_int {
    if !picture.is_null() && !rgb.is_null() {
        import(picture, rgb, rgb_stride, 3, 0, 0)
    } else {
        0
    }
}

/// Same, but for RGBA buffer.
#[allow(non_snake_case)]
#[unsafe(export_name = prefix!(WebPPictureImportRGBA))]
#[must_use]
pub extern "C" fn WebPPictureImportRGBA(
    picture: *mut WebPPicture,
    rgba: *const u8,
    rgba_stride: c_int,
) -> c_int {
    if !picture.is_null() && !rgba.is_null() {
        import(picture, rgba, rgba_stride, 4, 0, 1)
    } else {
        0
    }
}

/// Same, but for RGBA buffer. Imports the RGB direct from the 32-bit format
/// input buffer ignoring the alpha channel. Avoids needing to copy the data
/// to a temporary 24-bit RGB buffer to import the RGB only.
#[allow(non_snake_case)]
#[unsafe(export_name = prefix!(WebPPictureImportRGBX))]
#[must_use]
pub extern "C" fn WebPPictureImportRGBX(
    picture: *mut WebPPicture,
    rgbx: *const u8,
    rgbx_stride: c_int,
) -> c_int {
    if !picture.is_null() && !rgbx.is_null() {
        import(picture, rgbx, rgbx_stride, 4, 0, 0)
    } else {
        0
    }
}

//------------------------------------------------------------------------------

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_check_non_opaque() -> Result<()> {
        verify_false!(check_non_opaque(ptr::null(), 1, 1, 1, 1))?;

        verify_true!(check_non_opaque([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,].as_ptr(), 1, 3, 1, 4))?;
        verify_false!(check_non_opaque(
            [0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0,].as_ptr(),
            1,
            3,
            1,
            4
        ))?;
        verify_false!(check_non_opaque(
            [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,].as_ptr(),
            1,
            3,
            1,
            4
        ))?;
        Ok(())
    }
}
