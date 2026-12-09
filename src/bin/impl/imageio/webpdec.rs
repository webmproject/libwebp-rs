// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! WebP decode.

use crate::example_format_decode::imageio_util::{ImgIoUtilCheckSizeArgumentsOverflow, ImgIoUtilReadFile};
use crate::example_format_decode::metadata::Metadata;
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
#[cfg(not(fuzzing))]
use std::ffi::CStr;
use std::ptr;

//------------------------------------------------------------------------------
// WebP decoding

#[cfg(not(fuzzing))]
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

fn print_animation_warning(config: &WebPDecoderConfig) {
    #[cfg(not(fuzzing))]
    {
        if config.input.has_animation != 0 {
            eprintln!("Error! Decoding of an animated WebP file is not supported.");
            eprintln!("       Use webpmux to extract the individual frames or");
            eprintln!("       vwebp to view this image.");
        }
    }
    #[cfg(fuzzing)]
    let _ = config;
}

/// Prints an informative error message regarding decode failure of 'in_file'.
/// 'status' is treated as a VP8StatusCode and if valid will be printed as a
/// text string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PrintWebPError(in_file: *const c_char, status: c_int) {
    #[cfg(not(fuzzing))]
    {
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
    #[cfg(fuzzing)]
    {
        let _ = in_file;
        let _ = status;
    }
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
///
/// # Safety
///
/// The caller must ensure that, for the duration of the call:
/// - `config` is null or properly aligned for `WebPDecoderConfig`, initialized, valid for reads
///   and writes of `size_of::<WebPDecoderConfig>()` bytes within a single live allocation, and
///   exclusively accessible (not aliased or concurrently accessed).
/// - `data` is null or valid for reads of `data_size` initialized bytes (`data_size <=
///   isize::MAX as usize`) within a single live allocation, disjoint from `config`, and not
///   mutated.
/// - When `config` is non-null and external or pre-allocated output memory is configured
///   (`config.output.is_external_memory != 0`, or `is_external_memory <= 0 &&
///   !config.output.private_memory.is_null()`), the active union variant of `config.output.u`
///   (`rgba` or `yuva`, matching `config.output.colorspace`) is initialized and each active plane
///   pointer addresses a live, exclusively writable single allocation covering its declared `size`
///   bytes (and any negative-stride offset if `config.options.flip != 0`), disjoint from `data`
///   and `config`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn DecodeWebP(
    data: *const u8,
    data_size: size_t,
    config: *mut WebPDecoderConfig,
) -> VP8StatusCode {
    if config.is_null() {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }
    // SAFETY: `config` is checked non-null immediately above; by `# Safety`, it is properly
    // aligned for `WebPDecoderConfig`, dereferenceable for `size_of::<WebPDecoderConfig>()` bytes
    // within a single live allocation, initialized, and exclusively accessible. The shared borrow
    // ends when `print_animation_warning` returns, before `WebPDecode` runs.
    print_animation_warning(unsafe { &*config });
    unsafe { WebPDecode(data, data_size, config) }
}

/// Same as DecodeWebP(), but using the incremental decoder.
///
/// # Safety
///
/// The caller must uphold the same preconditions as [`DecodeWebP`].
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

    // SAFETY: `config` is checked non-null immediately above; by `# Safety`, it is properly
    // aligned for `WebPDecoderConfig`, dereferenceable for `size_of::<WebPDecoderConfig>()` bytes
    // within a single live allocation, initialized, and exclusively accessible. The shared borrow
    // ends when `print_animation_warning` returns, before `WebPIDecode` runs.
    print_animation_warning(unsafe { &*config });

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

/// Extracts ICCP, EXIF, and XMP metadata chunks from WebP `data` into `metadata`.
///
/// # Safety
///
/// If `data` is non-null:
/// - `data_size <= isize::MAX as usize`.
/// - `data` must point to at least `data_size` consecutive initialized bytes
///   within a single live allocation, valid for reads and not mutated
///   concurrently for the duration of this call.
/// - `data[..data_size]` must not overlap `*metadata` or any of its payload
///   buffers.
unsafe fn extract_metadata(data: *const u8, data_size: size_t, metadata: &mut Metadata) -> bool {
    let webp_data = WebPData { bytes: data, size: data_size };
    let demux = webp_demux(&webp_data);
    let mut chunk_iter: WebPChunkIterator = unsafe { std::mem::zeroed() };
    let flags: u32;
    let mut ok = true;

    if demux.is_null() {
        return false;
    }

    flags = unsafe { WebPDemuxGetI(demux, WebPFormatFeature::WebpFfFormatFlags as c_int) };

    for (flag, fourcc, dst) in [
        (WebPFeatureFlags::IccpFlag as u32, c"ICCP", &mut metadata.iccp),
        (WebPFeatureFlags::ExifFlag as u32, c"EXIF", &mut metadata.exif),
        (WebPFeatureFlags::XmpFlag as u32, c"XMP ", &mut metadata.xmp),
    ] {
        if (flags & flag) != 0 {
            // SAFETY: `demux` is a valid non-null demuxer handle returned by `webp_demux`
            // above, `fourcc.as_ptr()` is a static NUL-terminated 4-character CStr, and
            // `&mut chunk_iter` points to a zero-initialized `WebPChunkIterator` valid for
            // exclusive writes.
            let got_chunk =
                unsafe { WebPDemuxGetChunk(demux, fourcc.as_ptr(), 1, &mut chunk_iter) != 0 };
            if got_chunk {
                if ok {
                    ok = !chunk_iter.chunk.bytes.is_null()
                        && chunk_iter.chunk.size > 0
                        && chunk_iter.chunk.size <= isize::MAX as usize
                        && {
                            // SAFETY: `WebPDemuxGetChunk` succeeded with non-null `bytes`,
                            // `0 < chunk_iter.chunk.size <= isize::MAX` (checked above), and
                            // `u8` has alignment 1; `chunk_iter.chunk.bytes` points into `data`
                            // for `chunk_iter.chunk.size` initialized, non-concurrently-mutated
                            // bytes until `WebPDemuxReleaseChunkIterator`, and `data` is disjoint
                            // from `dst` (a field of `*metadata`) by `extract_metadata`'s
                            // `# Safety` contract.
                            let chunk_bytes = unsafe {
                                std::slice::from_raw_parts(
                                    chunk_iter.chunk.bytes,
                                    chunk_iter.chunk.size,
                                )
                            };
                            dst.copy_from(chunk_bytes)
                        };
                }
                // SAFETY: `chunk_iter` was initialized by the matching `WebPDemuxGetChunk`
                // call above and is valid for exclusive access during release.
                unsafe { WebPDemuxReleaseChunkIterator(&mut chunk_iter) };
            }
        }
    }
    unsafe { WebPDemuxDelete(demux) };
    ok
}

// -----------------------------------------------------------------------------

/// Decodes a WebP contained in 'data', returning the decoded output in 'pic'.
/// Output is RGBA or YUVA, depending on pic->use_argb value.
/// If 'keep_alpha' is true and the WebP has an alpha channel, the output is RGBA
/// or YUVA. Otherwise, alpha channel is dropped and output is RGB or YUV.
/// Returns true on success.
///
/// # Safety
///
/// - When `data` is non-null and `data_size > 0`, `data_size <= isize::MAX` and
///   `data` must point to at least `data_size` consecutive initialized bytes
///   within a single live allocation, valid for reads and not mutated
///   concurrently for the duration of this call.
/// - When `pic` is non-null, it must be properly aligned, initialized, and
///   valid for exclusive reads and writes of a [`WebPPicture`].
/// - When `metadata` is non-null, it must be properly aligned, initialized,
///   valid for exclusive reads and writes of a [`Metadata`], disjoint from
///   `data[..data_size]`, and have all payload buffers satisfy
///   [`Metadata::free`]'s `# Safety` contract.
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
        // SAFETY: `metadata` is non-null (checked above) and points to an initialized,
        // exclusively accessible `Metadata` per `ReadWebP`'s caller contract.
        let metadata_ref = unsafe { &mut *metadata };
        // SAFETY: `ReadWebP`'s caller contract guarantees `data[..data_size]` is valid
        // for reads of `<= isize::MAX` initialized bytes, not concurrently mutated, and
        // disjoint from `*metadata`.
        ok = unsafe { extract_metadata(data, data_size, metadata_ref) };
        if !ok {
            // SAFETY: `b"metadata\0"` is a valid NUL-terminated C string literal.
            unsafe {
                PrintWebPError(
                    b"metadata\0".as_ptr() as *const c_char,
                    VP8StatusCode::Vp8StatusBitstreamError as c_int,
                );
            }
            // SAFETY: Every payload in `metadata_ref` was either newly populated by
            // `extract_metadata` (`libc::malloc` or null) or untouched from entry, where
            // `ReadWebP`'s caller contract ensures incoming payloads satisfy
            // `Metadata::free`'s `# Safety` preconditions.
            unsafe { metadata_ref.free() };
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
