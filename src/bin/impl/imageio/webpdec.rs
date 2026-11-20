// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! WebP decode.

use crate::example_format_decode::imageio_util::{ImgIoUtilCheckSizeArgumentsOverflow, ImgIoUtilReadFile};
use crate::example_format_decode::metadata::{Metadata, MetadataCopy};
use webp_rs::webp::decode::{
    webp_get_features, webp_init_decoder_config, VP8StatusCode, WebPBitstreamFeatures, WebPDecode,
    WebPDecoderConfig, WebPFreeDecBuffer, WebPIDecode, WebPIDelete, WebPIUpdate, WebpCspMode,
};
use webp_rs::webp::demux::{
    webp_demux, WebPChunkIterator, WebPDemuxDelete, WebPDemuxGetChunk, WebPDemuxGetI,
    WebPDemuxReleaseChunkIterator, WebPFormatFeature,
};
use webp_rs::webp::encode::{WebPEncCSP, WebPPicture, WebPPictureAlloc, WebPPictureFree};
use webp_rs::webp::mux_types::{WebPData, WebPFeatureFlags};
use webp_rs::webp::types::WebPFree;

use libc::{c_char, c_int, c_void, size_t};
use std::ffi::CStr;
use std::ptr;

//------------------------------------------------------------------------------
// WebP decoding

static STATUS_MESSAGES: [&str; VP8StatusCode::Vp8StatusNotEnoughData as usize + 1] = [
    "OK",
    "OUT_OF_MEMORY",
    "INVALID_PARAM",
    "BITSTREAM_ERROR",
    "UNSUPPORTED_FEATURE",
    "SUSPENDED",
    "USER_ABORT",
    "NOT_ENOUGH_DATA",
];

unsafe fn print_animation_warning(config: *const WebPDecoderConfig) {
    if unsafe { (*config).input.has_animation != 0 } {
        eprintln!("Error! Decoding of an animated WebP file is not supported.");
        eprintln!("       Use webpmux to extract the individual frames or");
        eprintln!("       vwebp to view this image.");
    }
}

/// Prints an informative error message regarding decode failure of 'in_file'.
/// 'status' is treated as a VP8StatusCode and if valid will be printed as a
/// text string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PrintWebPError(in_file: *const c_char, status: c_int) {
    let in_file_str = unsafe { CStr::from_ptr(in_file).to_string_lossy() };
    eprintln!("Decoding of {} failed.", in_file_str);
    eprint!("Status: {}", status);
    if status >= (VP8StatusCode::Vp8StatusOk as c_int)
        && status <= (VP8StatusCode::Vp8StatusNotEnoughData as c_int)
    {
        eprint!("({})", STATUS_MESSAGES[status as usize]);
    }
    eprintln!("");
}

/// Reads a WebP from 'in_file', returning the contents and size in 'data' and
/// 'data_size'. If not NULL, 'bitstream' is populated using WebPGetFeatures().
/// Returns true on success.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LoadWebP(
    in_file: *const c_char,
    data: *mut *const u8,
    data_size: *mut size_t,
    bitstream: *mut WebPBitstreamFeatures,
) -> c_int {
    let status: VP8StatusCode;
    let mut local_features: WebPBitstreamFeatures = unsafe { std::mem::zeroed() };
    let mut bitstream_ptr = bitstream;

    if unsafe { ImgIoUtilReadFile(in_file, data, data_size) == 0 } {
        return 0;
    }

    if bitstream_ptr.is_null() {
        bitstream_ptr = &mut local_features;
    }

    status = unsafe { webp_get_features(*data, *data_size, bitstream_ptr) };
    if status != VP8StatusCode::Vp8StatusOk {
        unsafe { WebPFree(*data as *mut c_void) };
        unsafe { *data = ptr::null() };
        unsafe { *data_size = 0 };
        unsafe { PrintWebPError(in_file, status as c_int) };
        return 0;
    }
    1
}

//------------------------------------------------------------------------------

/// Decodes the WebP contained in 'data'.
/// 'config' is a structure previously initialized by WebPInitDecoderConfig().
/// 'config->output' should have the desired colorspace selected.
/// Returns the decoder status. On success 'config->output' will contain the
/// decoded picture.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn DecodeWebP(
    data: *const u8,
    data_size: size_t,
    config: *mut WebPDecoderConfig,
) -> VP8StatusCode {
    if config.is_null() {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }
    unsafe { print_animation_warning(config) };
    unsafe { WebPDecode(data, data_size, config) }
}

/// Same as DecodeWebP(), but using the incremental decoder.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn DecodeWebPIncremental(
    data: *const u8,
    data_size: size_t,
    config: *mut WebPDecoderConfig,
) -> VP8StatusCode {
    let status: VP8StatusCode;
    if config.is_null() {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }

    unsafe { print_animation_warning(config) };

    // Decoding call.
    {
        let idec = unsafe { WebPIDecode(data, data_size, config) };
        if idec.is_null() {
            eprintln!("Failed during WebPIDecode().");
            return VP8StatusCode::Vp8StatusOutOfMemory;
        } else {
            status = unsafe { WebPIUpdate(idec, data, data_size) };
            unsafe { WebPIDelete(idec) };
        }
    }
    status
}

// -----------------------------------------------------------------------------
// Metadata

unsafe fn extract_metadata(data: *const u8, data_size: size_t, metadata: *mut Metadata) -> bool {
    let webp_data = WebPData { bytes: data, size: data_size };
    let demux = webp_demux(&webp_data);
    let mut chunk_iter: WebPChunkIterator = unsafe { std::mem::zeroed() };
    let flags: u32;

    if demux.is_null() {
        return false;
    }
    debug_assert!(!metadata.is_null());

    flags = unsafe { WebPDemuxGetI(demux, WebPFormatFeature::WebpFfFormatFlags as c_int) };

    if (flags & (WebPFeatureFlags::IccpFlag as u32)) != 0
        && unsafe {
            WebPDemuxGetChunk(demux, b"ICCP\0".as_ptr() as *const c_char, 1, &mut chunk_iter) != 0
        }
    {
        unsafe {
            MetadataCopy(
                chunk_iter.chunk.bytes as *const c_char,
                chunk_iter.chunk.size,
                &mut (*metadata).iccp,
            )
        };
        unsafe { WebPDemuxReleaseChunkIterator(&mut chunk_iter) };
    }
    if (flags & (WebPFeatureFlags::ExifFlag as u32)) != 0
        && unsafe {
            WebPDemuxGetChunk(demux, b"EXIF\0".as_ptr() as *const c_char, 1, &mut chunk_iter) != 0
        }
    {
        unsafe {
            MetadataCopy(
                chunk_iter.chunk.bytes as *const c_char,
                chunk_iter.chunk.size,
                &mut (*metadata).exif,
            )
        };
        unsafe { WebPDemuxReleaseChunkIterator(&mut chunk_iter) };
    }
    if (flags & (WebPFeatureFlags::XmpFlag as u32)) != 0
        && unsafe {
            WebPDemuxGetChunk(demux, b"XMP \0".as_ptr() as *const c_char, 1, &mut chunk_iter) != 0
        }
    {
        unsafe {
            MetadataCopy(
                chunk_iter.chunk.bytes as *const c_char,
                chunk_iter.chunk.size,
                &mut (*metadata).xmp,
            )
        };
        unsafe { WebPDemuxReleaseChunkIterator(&mut chunk_iter) };
    }
    unsafe { WebPDemuxDelete(demux) };
    true
}

// -----------------------------------------------------------------------------

/// Decodes a WebP contained in 'data', returning the decoded output in 'pic'.
/// Output is RGBA or YUVA, depending on pic->use_argb value.
/// If 'keep_alpha' is true and the WebP has an alpha channel, the output is RGBA
/// or YUVA. Otherwise, alpha channel is dropped and output is RGB or YUV.
/// Returns true on success.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ReadWebP(
    data: *const u8,
    data_size: size_t,
    pic: *mut WebPPicture,
    keep_alpha: c_int,
    metadata: *mut Metadata,
) -> c_int {
    let mut ok = false;
    let mut status: VP8StatusCode;
    let mut config: WebPDecoderConfig = unsafe { std::mem::zeroed() };

    if data.is_null() || data_size == 0 || pic.is_null() {
        return 0;
    }

    if webp_init_decoder_config(&mut config) == 0 {
        eprintln!("Library version mismatch!");
        return 0;
    }

    status = webp_get_features(data, data_size, &mut config.input);
    if status != VP8StatusCode::Vp8StatusOk {
        unsafe { PrintWebPError(b"input data\0".as_ptr() as *const c_char, status as c_int) };
        return 0;
    }

    loop {
        // This loop never actually loops, but this allows to break out of it.
        let has_alpha = if keep_alpha != 0 && config.input.has_alpha != 0 { 1 } else { 0 };
        let stride: u64;
        unsafe { (*pic).width = config.input.width };
        unsafe { (*pic).height = config.input.height };
        if unsafe { (*pic).use_argb != 0 } {
            stride = (config.input.width as u64).wrapping_mul(4);
        } else {
            stride = (config.input.width as u64)
                .wrapping_mul(if has_alpha != 0 { 5 } else { 3 })
                .wrapping_div(2);
            unsafe {
                (*pic).colorspace = if has_alpha != 0 {
                    WebPEncCSP::WebpYuv420aOrWebpCspAlphaBit
                } else {
                    WebPEncCSP::WebpYuv420
                }
            };
        }

        if unsafe {
            ImgIoUtilCheckSizeArgumentsOverflow(stride, config.input.height as size_t) == 0
        } {
            status = VP8StatusCode::Vp8StatusOutOfMemory;
            break;
        }

        ok = unsafe { WebPPictureAlloc(pic) } != 0;
        if !ok {
            status = VP8StatusCode::Vp8StatusOutOfMemory;
            break;
        }
        if unsafe { (*pic).use_argb != 0 } {
            #[cfg(target_endian = "big")]
            {
                config.output.colorspace = WebpCspMode::MODE_ARGB;
            }
            #[cfg(not(target_endian = "big"))]
            {
                config.output.colorspace = WebpCspMode::MODE_BGRA;
            }
            unsafe { config.output.u.rgba.rgba = (*pic).argb as *mut u8 };
            unsafe {
                config.output.u.rgba.stride =
                    (*pic).argb_stride.wrapping_mul(std::mem::size_of::<u32>() as c_int)
            };
            unsafe {
                config.output.u.rgba.size =
                    (config.output.u.rgba.stride as size_t).wrapping_mul((*pic).height as size_t)
            };
        } else {
            config.output.colorspace =
                if has_alpha != 0 { WebpCspMode::MODE_YUVA } else { WebpCspMode::MODE_YUV };
            unsafe {
                config.output.u.yuva.y = (*pic).y;
                config.output.u.yuva.u = (*pic).u;
                config.output.u.yuva.v = (*pic).v;
                config.output.u.yuva.a = if has_alpha != 0 { (*pic).a } else { ptr::null_mut() };
                config.output.u.yuva.y_stride = (*pic).y_stride;
                config.output.u.yuva.u_stride = (*pic).uv_stride;
                config.output.u.yuva.v_stride = (*pic).uv_stride;
                config.output.u.yuva.a_stride = if has_alpha != 0 { (*pic).a_stride } else { 0 };
                config.output.u.yuva.y_size =
                    ((*pic).height as size_t).wrapping_mul((*pic).y_stride as size_t);
                config.output.u.yuva.u_size = (((*pic).height as size_t).wrapping_add(1))
                    .wrapping_div(2)
                    .wrapping_mul((*pic).uv_stride as size_t);
                config.output.u.yuva.v_size = (((*pic).height as size_t).wrapping_add(1))
                    .wrapping_div(2)
                    .wrapping_mul((*pic).uv_stride as size_t);
                config.output.u.yuva.a_size =
                    ((*pic).height as size_t).wrapping_mul((*pic).a_stride as size_t);
            }
        }
        config.output.is_external_memory = 1;

        status = unsafe { DecodeWebP(data, data_size, &mut config) };
        ok = status == VP8StatusCode::Vp8StatusOk;
        if ok && keep_alpha == 0 && unsafe { (*pic).use_argb != 0 } {
            // Need to wipe out the alpha value, as requested.
            let mut argb = unsafe { (*pic).argb };
            for _y in 0..unsafe { (*pic).height } {
                for x in 0..unsafe { (*pic).width } {
                    unsafe { *argb.add(x as usize) |= 0xff000000u32 };
                }
                argb = unsafe { argb.add((*pic).argb_stride as usize) };
            }
        }
        break;
    }

    if status != VP8StatusCode::Vp8StatusOk {
        unsafe { PrintWebPError(b"input data\0".as_ptr() as *const c_char, status as c_int) };
        ok = false;
    }

    unsafe { WebPFreeDecBuffer(&mut config.output) };

    if ok && !metadata.is_null() {
        ok = unsafe { extract_metadata(data, data_size, metadata) };
        if !ok {
            unsafe {
                PrintWebPError(
                    b"metadata\0".as_ptr() as *const c_char,
                    VP8StatusCode::Vp8StatusBitstreamError as c_int,
                )
            };
        }
    }
    if !ok {
        unsafe { WebPPictureFree(pic) };
    }
    if ok {
        1
    } else {
        0
    }
}
