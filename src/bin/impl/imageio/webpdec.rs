// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! WebP decode.

#![deny(unsafe_code)]

use crate::example_format_decode::imageio_util::{ImgIoUtilCheckSizeArgumentsOverflow, ImgIoUtilReadFile};
use crate::example_format_decode::metadata::Metadata;
use webp_rs::webp::decode::{
    webp_get_features, webp_init_decoder_config, VP8StatusCode, WebPBitstreamFeatures,
    WebPDecBuffer, WebPDecode, WebPDecoderConfig, WebPFreeDecBuffer, WebPIDecode, WebPIDelete,
    WebPIUpdate, WebPRGBABuffer, WebPYUVABuffer, WebpCspMode,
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
use std::borrow::Cow;
#[cfg(all(not(fuzzing), not(target_os = "windows")))]
use std::ffi::CStr;
use std::mem::size_of;
use std::ptr;
use std::slice;

//------------------------------------------------------------------------------
// WebP decoding

#[cfg(not(fuzzing))]
const STATUS_MESSAGES: [&str; VP8StatusCode::Vp8StatusNotEnoughData as usize + 1] = [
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
    if config.input.has_animation != 0 {
        eprintln!("Error! Decoding of an animated WebP file is not supported.");
        eprintln!("       Use webpmux to extract the individual frames or");
        eprintln!("       vwebp to view this image.");
    }
    #[cfg(fuzzing)]
    let _ = config;
}

#[cfg(not(fuzzing))]
fn status_message(status: c_int) -> Option<&'static str> {
    usize::try_from(status).ok().and_then(|idx| STATUS_MESSAGES.get(idx).copied())
}

/// # Safety
///
/// `ptr` must be non-null and point to a valid NUL-terminated UTF-16 (`u16`)
/// string within a single live allocation of at most `isize::MAX` bytes
/// (including the trailing NUL) that remains valid for reads and unmutated for
/// the duration of this call.
#[cfg(all(any(target_os = "windows", test), not(fuzzing)))]
#[allow(unsafe_code)]
unsafe fn utf16_ptr_to_lossy_string(ptr: *const u16) -> String {
    let mut units = Vec::new();
    let mut len = 0usize;
    // SAFETY: By `# Safety`, `ptr` is non-null and points to a NUL-terminated
    // `u16` string within a single live allocation of at most `isize::MAX`
    // bytes, valid for reads and unmutated for this call.
    unsafe {
        loop {
            let unit = ptr::read_unaligned(ptr.add(len));
            if unit == 0 {
                break;
            }
            units.push(unit);
            len += 1;
        }
    }
    String::from_utf16_lossy(&units)
}

/// # Safety
///
/// When `ptr` is non-null, it must point to a valid NUL-terminated platform path
/// string (`c_char` C string on non-Windows, UTF-16 `W_CHAR` / `u16` string on
/// Windows) within a single live allocation of at most `isize::MAX` bytes
/// (including the trailing NUL) that remains valid for reads and unmutated for
/// the full lifetime `'a` of the returned `Cow<'a, str>`.
#[cfg(not(fuzzing))]
#[allow(unsafe_code)]
unsafe fn cstr_to_lossy_label<'a>(ptr: *const c_char) -> Cow<'a, str> {
    if ptr.is_null() {
        return Cow::Borrowed("(null)");
    }
    #[cfg(target_os = "windows")]
    {
        // SAFETY: `ptr` is non-null (checked above) and by `# Safety` points
        // to a valid NUL-terminated UTF-16 `u16` string within a single live
        // allocation of at most `isize::MAX` bytes, valid for reads and
        // unmutated for this call.
        Cow::Owned(unsafe { utf16_ptr_to_lossy_string(ptr.cast::<u16>()) })
    }
    #[cfg(not(target_os = "windows"))]
    {
        // SAFETY: `ptr` is non-null (checked above) and by `# Safety` points
        // to a valid NUL-terminated C string within a single live allocation
        // of at most `isize::MAX` bytes, valid for reads and unmutated for `'a`.
        unsafe { CStr::from_ptr(ptr) }.to_string_lossy()
    }
}

/// Prints an informative error message regarding decode failure of `in_file`.
/// `status` is treated as a [`VP8StatusCode`] and if valid will be printed as a
/// text string.
pub fn print_webp_error(in_file: &str, status: c_int) {
    #[cfg(not(fuzzing))]
    {
        eprintln!("Decoding of {in_file} failed.");
        eprint!("Status: {status}");
        if let Some(msg) = status_message(status) {
            eprint!("({msg})");
        }
        eprintln!();
    }
    #[cfg(fuzzing)]
    {
        let _ = in_file;
        let _ = status;
    }
}

/// Prints an informative error message regarding decode failure of `in_file`.
/// `status` is treated as a [`VP8StatusCode`] and if valid will be printed as a
/// text string.
///
/// # Safety
///
/// When `fuzzing` is not enabled and `in_file` is non-null, `in_file` must
/// point to a valid NUL-terminated platform path string (`c_char` C string on
/// non-Windows, UTF-16 `W_CHAR` / `u16` string on Windows) within a single live
/// allocation of at most `isize::MAX` bytes (including the trailing NUL) that
/// remains valid for reads and unmutated for the duration of this call.
#[allow(unsafe_code, non_snake_case)]
// SAFETY: Declared in `imageio/webpdec.h`; `prefix!` ensures the exported
// symbol name is globally unique under `capi_prefix` and matches the C ABI.
#[unsafe(export_name = prefix!(PrintWebPError))]
pub unsafe extern "C" fn PrintWebPError(in_file: *const c_char, status: c_int) {
    #[cfg(not(fuzzing))]
    {
        // SAFETY: By `# Safety`, non-null `in_file` points to a valid
        // NUL-terminated platform path string within a single live allocation
        // of at most `isize::MAX` bytes, valid for reads and unmutated for
        // this call.
        let in_file_str = unsafe { cstr_to_lossy_label(in_file) };
        print_webp_error(&in_file_str, status);
    }
    #[cfg(fuzzing)]
    {
        let _ = in_file;
        let _ = status;
    }
}

fn load_webp_features(
    in_file: &str,
    data: &[u8],
    bitstream: &mut WebPBitstreamFeatures,
) -> Result<(), VP8StatusCode> {
    let status = webp_get_features(data.as_ptr(), data.len(), bitstream);
    if status != VP8StatusCode::Vp8StatusOk {
        print_webp_error(in_file, status as c_int);
        return Err(status);
    }
    Ok(())
}

/// Reads a WebP from `in_file`, returning the contents and size in `data` and
/// `data_size`. If not null, `bitstream` is populated using `WebPGetFeatures()`.
/// Returns `1` on success and `0` on failure.
///
/// # Safety
///
/// - When `in_file` is non-null, it must point to a valid NUL-terminated
///   platform path string (`c_char` C string on non-Windows, UTF-16 `W_CHAR` /
///   `u16` string on Windows) within a single live allocation of at most
///   `isize::MAX` bytes (including the trailing NUL) that remains valid for
///   reads and unmutated for the duration of this call.
/// - When `data` and `data_size` are non-null, they must be properly aligned
///   and exclusively writable for `*const u8` and `size_t`, respectively. On
///   success (`1`), `*data` holds a `WebPMalloc`-allocated buffer that the
///   caller must later free via `WebPFree`.
/// - When `bitstream` is non-null, it must be properly aligned and exclusively
///   writable for `WebPBitstreamFeatures`.
/// - Any non-null pointers among `in_file`, `data`, `data_size`, and
///   `bitstream` must not overlap.
#[allow(unsafe_code, non_snake_case)]
// SAFETY: Declared in `imageio/webpdec.h`; `prefix!` ensures the exported
// symbol name is globally unique under `capi_prefix` and matches the C ABI.
#[unsafe(export_name = prefix!(LoadWebP))]
pub unsafe extern "C" fn LoadWebP(
    in_file: *const c_char,
    data: *mut *const u8,
    data_size: *mut size_t,
    bitstream: *mut WebPBitstreamFeatures,
) -> c_int {
    if data.is_null() || data_size.is_null() {
        return 0;
    }
    // SAFETY: `in_file`, `data`, and `data_size` satisfy `ImgIoUtilReadFile`
    // preconditions per `# Safety`.
    if unsafe { ImgIoUtilReadFile(in_file, data, data_size) } == 0 {
        return 0;
    }
    // SAFETY: `data` is non-null (checked above) and initialized by `ImgIoUtilReadFile`.
    let file_ptr = unsafe { *data };
    // SAFETY: `data_size` is non-null (checked above) and initialized by `ImgIoUtilReadFile`.
    let file_size = unsafe { *data_size };

    #[cfg(not(fuzzing))]
    // SAFETY: By `# Safety`, non-null `in_file` points to a valid
    // NUL-terminated platform path string within a single live allocation of at
    // most `isize::MAX` bytes, valid for reads and unmutated for this call.
    let in_file_label = unsafe { cstr_to_lossy_label(in_file) };
    #[cfg(fuzzing)]
    let in_file_label = "";

    let features_ok = if file_ptr.is_null() || file_size > isize::MAX as usize {
        if file_ptr.is_null() {
            print_webp_error(&in_file_label, VP8StatusCode::Vp8StatusInvalidParam as c_int);
        }
        false
    } else {
        let mut local_features = WebPBitstreamFeatures::default();
        let file_slice = if file_size == 0 {
            &[]
        } else {
            // SAFETY: `file_ptr` is non-null (checked above), `u8` has alignment 1,
            // `file_size <= isize::MAX as usize`, and `ImgIoUtilReadFile` allocated
            // `file_size + 1` initialized bytes in one allocation.
            unsafe { slice::from_raw_parts(file_ptr, file_size) }
        };
        let ok = load_webp_features(&in_file_label, file_slice, &mut local_features).is_ok();
        if !bitstream.is_null() {
            // SAFETY: `bitstream` is non-null (checked above) and by `# Safety`
            // is aligned and exclusively writable for `WebPBitstreamFeatures`.
            unsafe { ptr::write(bitstream, local_features) };
        }
        ok
    };

    if !features_ok {
        WebPFree(file_ptr.cast_mut().cast::<c_void>());
        // SAFETY: `data` is non-null, aligned, and exclusively writable per `# Safety`.
        unsafe { *data = ptr::null() };
        // SAFETY: `data_size` is non-null, aligned, and exclusively writable per `# Safety`.
        unsafe { *data_size = 0 };
        return 0;
    }
    1
}

//------------------------------------------------------------------------------

/// Decodes the WebP contained in `data`.
/// `config` is a structure previously initialized by [`webp_init_decoder_config`].
/// `config.output` should have the desired colorspace selected.
/// Returns the decoder status. On success `config.output` will contain the
/// decoded picture.
///
/// # Safety
///
/// `config` must satisfy `WebPDecode`'s preconditions:
/// - When external or pre-allocated output memory is configured
///   (`config.output.is_external_memory != 0`, or `is_external_memory <= 0 &&
///   !config.output.private_memory.is_null()`), the active union variant of
///   `config.output.u` (`rgba` or `yuva`, matching `config.output.colorspace`)
///   must be initialized and each active plane pointer must address a live,
///   exclusively writable single allocation covering its declared `size` bytes
///   (and any negative-stride offset if `config.options.flip != 0`), disjoint
///   from `data`.
#[allow(unsafe_code)]
pub unsafe fn decode_webp(data: &[u8], config: &mut WebPDecoderConfig) -> VP8StatusCode {
    print_animation_warning(config);
    // SAFETY: `data` is valid for reads of `data.len()` bytes, and `config`
    // satisfies `WebPDecode`'s output-buffer preconditions per `# Safety`.
    unsafe { WebPDecode(data.as_ptr(), data.len(), config) }
}

/// Decodes the WebP contained in `data`.
/// `config` is a structure previously initialized by `WebPInitDecoderConfig()`.
/// `config->output` should have the desired colorspace selected.
/// Returns the decoder status. On success `config->output` will contain the
/// decoded picture.
///
/// # Safety
///
/// - When `data` is non-null and `data_size > 0`, `data` must be valid for
///   reads of `data_size` initialized bytes (`data_size <= isize::MAX as usize`)
///   within a single live allocation, disjoint from `config`, and not mutated
///   for the duration of this call.
/// - When `config` is non-null, it must be aligned and exclusively accessible
///   as an initialized `WebPDecoderConfig` satisfying [`decode_webp`]'s safety
///   contract.
#[allow(unsafe_code, non_snake_case)]
// SAFETY: Declared in `imageio/webpdec.h`; `prefix!` ensures the exported
// symbol name is globally unique under `capi_prefix` and matches the C ABI.
#[unsafe(export_name = prefix!(DecodeWebP))]
pub unsafe extern "C" fn DecodeWebP(
    data: *const u8,
    data_size: size_t,
    config: *mut WebPDecoderConfig,
) -> VP8StatusCode {
    if config.is_null() {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }
    // SAFETY: `config` is non-null (checked above) and valid per `# Safety`.
    let config_ref = unsafe { &mut *config };
    if data.is_null() || data_size > isize::MAX as usize {
        print_animation_warning(config_ref);
        return VP8StatusCode::Vp8StatusInvalidParam;
    }
    let data_slice = if data_size == 0 {
        &[]
    } else {
        // SAFETY: `data` is non-null, `u8` has alignment 1, `data_size <= isize::MAX`,
        // and `# Safety` guarantees `data_size` initialized readable bytes.
        unsafe { slice::from_raw_parts(data, data_size) }
    };
    // SAFETY: `config_ref` satisfies `decode_webp` preconditions per `# Safety`.
    unsafe { decode_webp(data_slice, config_ref) }
}

/// Same as [`decode_webp`], but using the incremental decoder.
///
/// # Safety
///
/// The caller must uphold the same preconditions as [`decode_webp`].
#[allow(unsafe_code)]
pub unsafe fn decode_webp_incremental(
    data: &[u8],
    config: &mut WebPDecoderConfig,
) -> VP8StatusCode {
    print_animation_warning(config);

    // SAFETY: `data` is valid for reads of `data.len()` bytes, and `config`
    // satisfies `WebPIDecode`'s preconditions per `# Safety`.
    let idec = unsafe { WebPIDecode(data.as_ptr(), data.len(), config) };
    if idec.is_null() {
        eprintln!("Failed during WebPIDecode().");
        return VP8StatusCode::Vp8StatusOutOfMemory;
    }

    // SAFETY: `idec` is non-null (checked above) and `data` remains valid and
    // unmutated for the duration of `WebPIUpdate`.
    let status = unsafe { WebPIUpdate(idec, data.as_ptr(), data.len()) };
    // SAFETY: `idec` was allocated by `WebPIDecode` above and is not used after
    // this call.
    unsafe { WebPIDelete(idec) };
    status
}

/// Same as `DecodeWebP()`, but using the incremental decoder.
///
/// # Safety
///
/// The caller must uphold the same preconditions as [`DecodeWebP`].
#[allow(unsafe_code, non_snake_case)]
// SAFETY: Declared in `imageio/webpdec.h`; `prefix!` ensures the exported
// symbol name is globally unique under `capi_prefix` and matches the C ABI.
#[unsafe(export_name = prefix!(DecodeWebPIncremental))]
pub unsafe extern "C" fn DecodeWebPIncremental(
    data: *const u8,
    data_size: size_t,
    config: *mut WebPDecoderConfig,
) -> VP8StatusCode {
    if config.is_null() {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }
    // SAFETY: `config` is non-null (checked above) and valid per `# Safety`.
    let config_ref = unsafe { &mut *config };
    if data.is_null() || data_size > isize::MAX as usize {
        print_animation_warning(config_ref);
        return VP8StatusCode::Vp8StatusInvalidParam;
    }
    let data_slice = if data_size == 0 {
        &[]
    } else {
        // SAFETY: `data` is non-null, `u8` has alignment 1, `data_size <= isize::MAX`,
        // and `# Safety` guarantees `data_size` initialized readable bytes.
        unsafe { slice::from_raw_parts(data, data_size) }
    };
    // SAFETY: `config_ref` satisfies `decode_webp_incremental` preconditions per `# Safety`.
    unsafe { decode_webp_incremental(data_slice, config_ref) }
}

// -----------------------------------------------------------------------------
// Metadata

#[allow(unsafe_code)]
fn extract_metadata(data: &[u8], metadata: &mut Metadata) -> bool {
    let webp_data = WebPData { bytes: data.as_ptr(), size: data.len() };
    let demux = webp_demux(&webp_data);
    if demux.is_null() {
        return false;
    }

    // SAFETY: `demux` was created by `webp_demux` from `data` above and stays
    // valid until `WebPDemuxDelete(demux)` below.
    let flags = unsafe { WebPDemuxGetI(demux, WebPFormatFeature::WebpFfFormatFlags as c_int) };
    let mut chunk_iter = WebPChunkIterator::default();
    let mut ok = true;

    for (flag, fourcc, dst) in [
        (WebPFeatureFlags::IccpFlag as u32, c"ICCP", &mut metadata.iccp),
        (WebPFeatureFlags::ExifFlag as u32, c"EXIF", &mut metadata.exif),
        (WebPFeatureFlags::XmpFlag as u32, c"XMP ", &mut metadata.xmp),
    ] {
        if (flags & flag) == 0 {
            continue;
        }
        // SAFETY: `demux` is live, `fourcc` is a static 4-byte + NUL C string,
        // and `chunk_iter` is an exclusive stack local.
        let found = unsafe { WebPDemuxGetChunk(demux, fourcc.as_ptr(), 1, &mut chunk_iter) } != 0;
        if found {
            if ok {
                ok = !chunk_iter.chunk.bytes.is_null()
                    && chunk_iter.chunk.size > 0
                    && chunk_iter.chunk.size <= isize::MAX as usize
                    && {
                        // SAFETY: `WebPDemuxGetChunk` succeeded with non-null `bytes`,
                        // `0 < chunk_iter.chunk.size <= isize::MAX` (checked above),
                        // `u8` has alignment 1, and `chunk_iter.chunk.bytes` borrows
                        // initialized bytes from `data` until
                        // `WebPDemuxReleaseChunkIterator`.
                        let chunk_bytes = unsafe {
                            slice::from_raw_parts(chunk_iter.chunk.bytes, chunk_iter.chunk.size)
                        };
                        dst.copy_from(chunk_bytes)
                    };
            }
            // SAFETY: `chunk_iter` was populated by `WebPDemuxGetChunk` above and
            // `demux` is still alive.
            unsafe { WebPDemuxReleaseChunkIterator(&mut chunk_iter) };
        }
    }

    // SAFETY: `demux` was allocated by `webp_demux` above and is unused after
    // this call.
    unsafe { WebPDemuxDelete(demux) };
    ok
}

// -----------------------------------------------------------------------------

fn compute_picture_layout(
    pic: &mut WebPPicture,
    bitstream: &WebPBitstreamFeatures,
    keep_alpha: bool,
) -> Option<(bool, u64, usize)> {
    let has_alpha = keep_alpha && bitstream.has_alpha != 0;
    pic.width = bitstream.width;
    pic.height = bitstream.height;
    let width = u64::try_from(bitstream.width).ok()?;
    let height = usize::try_from(bitstream.height).ok()?;
    let stride = if pic.use_argb != 0 {
        width.checked_mul(4)?
    } else {
        pic.colorspace = if has_alpha {
            WebPEncCSP::WebpYuv420aOrWebpCspAlphaBit
        } else {
            WebPEncCSP::WebpYuv420
        };
        width.checked_mul(if has_alpha { 5 } else { 3 })? / 2
    };
    Some((has_alpha, stride, height))
}

fn configure_decoder_output(pic: &WebPPicture, has_alpha: bool, output: &mut WebPDecBuffer) {
    if pic.use_argb != 0 {
        output.colorspace = if cfg!(target_endian = "big") {
            WebpCspMode::MODE_ARGB
        } else {
            WebpCspMode::MODE_BGRA
        };
        let argb_stride_bytes = pic.argb_stride.saturating_mul(size_of::<u32>() as c_int);
        let argb_size = usize::try_from(argb_stride_bytes)
            .ok()
            .zip(usize::try_from(pic.height).ok())
            .and_then(|(s, h)| s.checked_mul(h))
            .unwrap_or(0);
        output.u.rgba = WebPRGBABuffer {
            rgba: pic.argb.cast::<u8>(),
            stride: argb_stride_bytes,
            size: argb_size,
        };
    } else {
        output.colorspace = if has_alpha { WebpCspMode::MODE_YUVA } else { WebpCspMode::MODE_YUV };
        let height = usize::try_from(pic.height).unwrap_or(0);
        let uv_height = height.saturating_add(1) / 2;
        let y_stride = usize::try_from(pic.y_stride).unwrap_or(0);
        let uv_stride = usize::try_from(pic.uv_stride).unwrap_or(0);
        let a_stride = usize::try_from(pic.a_stride).unwrap_or(0);
        output.u.yuva = WebPYUVABuffer {
            y: pic.y,
            u: pic.u,
            v: pic.v,
            a: if has_alpha { pic.a } else { ptr::null_mut() },
            y_stride: pic.y_stride,
            u_stride: pic.uv_stride,
            v_stride: pic.uv_stride,
            a_stride: if has_alpha { pic.a_stride } else { 0 },
            y_size: height.saturating_mul(y_stride),
            u_size: uv_height.saturating_mul(uv_stride),
            v_size: uv_height.saturating_mul(uv_stride),
            a_size: height.saturating_mul(a_stride),
        };
    }
    output.is_external_memory = 1;
}

fn wipe_argb_alpha(argb: &mut [u32], width: usize, height: usize, stride: usize) {
    if width == 0 || height == 0 || stride < width {
        return;
    }
    for row in argb.chunks_mut(stride).take(height) {
        for pixel in row.iter_mut().take(width) {
            *pixel |= 0xff00_0000;
        }
    }
}

/// # Safety
///
/// When `pic.argb` is non-null, `pic.argb` must be aligned for `u32`,
/// exclusively accessible via `pic`, and point to at least
/// `(pic.height - 1) * pic.argb_stride + pic.width` initialized `u32` elements
/// in a single live allocation.
#[allow(unsafe_code)]
unsafe fn pic_argb_slice_mut(pic: &mut WebPPicture) -> Option<(&mut [u32], usize, usize, usize)> {
    let width = usize::try_from(pic.width).ok()?;
    let height = usize::try_from(pic.height).ok()?;
    let stride = usize::try_from(pic.argb_stride).ok()?;
    if width == 0 || height == 0 || stride < width || pic.argb.is_null() {
        return None;
    }
    let len = (height - 1).checked_mul(stride)?.checked_add(width)?;
    if len.checked_mul(size_of::<u32>())? > isize::MAX as usize {
        return None;
    }
    // SAFETY: `pic.argb` is non-null, `len * size_of::<u32>() <= isize::MAX`,
    // `pic` is exclusively borrowed, and `# Safety` guarantees alignment,
    // allocation bounds, and initialization of `len` `u32` elements.
    let argb = unsafe { slice::from_raw_parts_mut(pic.argb, len) };
    Some((argb, width, height, stride))
}

/// # Safety
///
/// - `pic` must be a `WebPPicture` initialized via `webp_picture_init` whose
///   `memory_` and `memory_argb_` pointers are either null or valid
///   `WebPMalloc` allocations owned exclusively by `pic`, satisfying
///   `WebPPictureAlloc` preconditions.
/// - `config` must have been initialized via `webp_init_decoder_config`, with
///   `config.input` populated from `data`, `config.output.private_memory` null
///   (since `configure_decoder_output` sets `is_external_memory = 1`), and
///   `config.options` leaving `flip == 0`, `use_cropping == 0`, and
///   `use_scaling == 0` so `decode_webp` writes and initializes all
///   `pic.width * pic.height` ARGB pixels within `WebPPictureAlloc`'s
///   allocation without negative strides or out-of-bounds scaling.
#[allow(unsafe_code)]
unsafe fn decode_webp_into_picture(
    data: &[u8],
    pic: &mut WebPPicture,
    keep_alpha: bool,
    config: &mut WebPDecoderConfig,
) -> Result<(), VP8StatusCode> {
    let (has_alpha, stride, height) = compute_picture_layout(pic, &config.input, keep_alpha)
        .ok_or(VP8StatusCode::Vp8StatusOutOfMemory)?;
    // SAFETY: `ImgIoUtilCheckSizeArgumentsOverflow` checks integer bounds only.
    if unsafe { ImgIoUtilCheckSizeArgumentsOverflow(stride, height) } == 0 {
        return Err(VP8StatusCode::Vp8StatusOutOfMemory);
    }
    // SAFETY: Per `# Safety`, `pic` was initialized via `webp_picture_init`
    // and satisfies `WebPPictureAlloc` preconditions.
    if unsafe { WebPPictureAlloc(pic) } == 0 {
        return Err(VP8StatusCode::Vp8StatusOutOfMemory);
    }

    configure_decoder_output(pic, has_alpha, &mut config.output);

    // SAFETY: By `# Safety`, `config` was initialized via
    // `webp_init_decoder_config` with null `private_memory`, and
    // `config.output` points to the disjoint buffers freshly allocated in `pic`
    // by `WebPPictureAlloc`, matching `pic.width` and `pic.height`.
    let status = unsafe { decode_webp(data, config) };
    if status != VP8StatusCode::Vp8StatusOk {
        return Err(status);
    }

    if !keep_alpha && pic.use_argb != 0 {
        // SAFETY: Per `# Safety` (`flip == 0`, `use_cropping == 0`,
        // `use_scaling == 0`), `WebPPictureAlloc` allocated at least
        // `pic.height * pic.argb_stride` (with `argb_stride == width`) aligned
        // `u32` pixels at `pic.argb` in a single live allocation, and
        // `decode_webp` succeeded so all pixels are initialized.
        if let Some((argb, width, height, stride)) = unsafe { pic_argb_slice_mut(pic) } {
            wipe_argb_alpha(argb, width, height, stride);
        }
    }
    Ok(())
}

/// Decodes a WebP contained in `data`, returning the decoded output in `pic`.
/// Output is RGBA or YUVA, depending on `pic.use_argb`.
/// If `keep_alpha` is true and the WebP has an alpha channel, the output is RGBA
/// or YUVA. Otherwise, alpha channel is dropped and output is RGB or YUV.
/// Returns `true` on success.
///
/// # Safety
///
/// - `pic` must be a `WebPPicture` initialized via `webp_picture_init` whose
///   `memory_` and `memory_argb_` pointers are either null or valid
///   `WebPMalloc` allocations owned exclusively by `pic`.
/// - If `metadata` is `Some`, it must be initialized and have all payload
///   buffers satisfy [`Metadata::free`]'s `# Safety` contract.
#[allow(unsafe_code)]
pub unsafe fn read_webp(
    data: &[u8],
    pic: &mut WebPPicture,
    keep_alpha: bool,
    metadata: Option<&mut Metadata>,
) -> bool {
    if data.is_empty() {
        return false;
    }

    let mut config = WebPDecoderConfig::default();
    if webp_init_decoder_config(&mut config) == 0 {
        eprintln!("Library version mismatch!");
        return false;
    }

    let status = webp_get_features(data.as_ptr(), data.len(), &mut config.input);
    if status != VP8StatusCode::Vp8StatusOk {
        print_webp_error("input data", status as c_int);
        return false;
    }

    // SAFETY: `pic` satisfies `WebPPictureAlloc` preconditions per `# Safety`,
    // and `config` was initialized via `webp_init_decoder_config` with
    // `config.input` populated from `data`, null `private_memory`, and default
    // `options` (`flip == 0`, `use_cropping == 0`, `use_scaling == 0`).
    let decode_result = unsafe { decode_webp_into_picture(data, pic, keep_alpha, &mut config) };
    // SAFETY: `config.output` was initialized by `webp_init_decoder_config` and
    // either holds `is_external_memory = 1` or null `private_memory`.
    unsafe { WebPFreeDecBuffer(&mut config.output) };

    if let Err(err_status) = decode_result {
        print_webp_error("input data", err_status as c_int);
        // SAFETY: `pic` satisfies `WebPPictureFree` preconditions per `# Safety`.
        unsafe { WebPPictureFree(pic) };
        return false;
    }

    if let Some(meta) = metadata
        && !extract_metadata(data, meta)
    {
        print_webp_error("metadata", VP8StatusCode::Vp8StatusBitstreamError as c_int);
        // SAFETY: Every payload in `meta` was either newly populated by
        // `extract_metadata` (`libc::malloc` or null) or untouched from entry,
        // where `# Safety` ensures incoming payloads satisfy `Metadata::free`.
        unsafe { meta.free() };
        // SAFETY: `pic` satisfies `WebPPictureFree` preconditions per `# Safety`.
        unsafe { WebPPictureFree(pic) };
        return false;
    }
    true
}

/// Decodes a WebP contained in `data`, returning the decoded output in `pic`.
/// Output is RGBA or YUVA, depending on `pic->use_argb` value.
/// If `keep_alpha` is true and the WebP has an alpha channel, the output is RGBA
/// or YUVA. Otherwise, alpha channel is dropped and output is RGB or YUV.
/// Returns `1` on success and `0` on failure.
///
/// # Safety
///
/// - When `data` is non-null and `data_size > 0`, `data_size <= isize::MAX` and
///   `data` must point to at least `data_size` consecutive initialized bytes
///   within a single live allocation, valid for reads and not mutated
///   concurrently for the duration of this call.
/// - When `pic` is non-null, it must be properly aligned, initialized,
///   exclusively accessible, and satisfy [`read_webp`]'s `WebPPicture`
///   preconditions.
/// - When `metadata` is non-null, it must be properly aligned, initialized,
///   exclusively accessible, disjoint from `pic` and `data`, and have all
///   payload buffers satisfy [`Metadata::free`]'s `# Safety` contract.
#[allow(unsafe_code, non_snake_case)]
// SAFETY: Declared in `imageio/webpdec.h`; `prefix!` ensures the exported
// symbol name is globally unique under `capi_prefix` and matches the C ABI.
#[unsafe(export_name = prefix!(ReadWebP))]
pub unsafe extern "C" fn ReadWebP(
    data: *const u8,
    data_size: size_t,
    pic: *mut WebPPicture,
    keep_alpha: c_int,
    metadata: *mut Metadata,
) -> c_int {
    if data.is_null() || data_size == 0 || data_size > isize::MAX as usize || pic.is_null() {
        return 0;
    }
    // SAFETY: `data` is non-null (checked above), `u8` has alignment 1,
    // `data_size <= isize::MAX`, and `# Safety` guarantees `data_size`
    // initialized readable bytes for the duration of this call.
    let data_slice = unsafe { slice::from_raw_parts(data, data_size) };
    // SAFETY: `pic` is non-null (checked above) and valid per `# Safety`.
    let pic_ref = unsafe { &mut *pic };
    let metadata_ref = if metadata.is_null() {
        None
    } else {
        // SAFETY: `metadata` is non-null (checked above) and exclusively
        // accessible and disjoint per `# Safety`.
        Some(unsafe { &mut *metadata })
    };
    // SAFETY: `pic_ref` and `metadata_ref` satisfy `read_webp` preconditions per `# Safety`.
    c_int::from(unsafe { read_webp(data_slice, pic_ref, keep_alpha != 0, metadata_ref) })
}

#[cfg(test)]
#[deny(unsafe_code)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[cfg(not(fuzzing))]
    #[gtest]
    fn status_message_covers_valid_and_out_of_range_codes() {
        expect_eq!(status_message(0), Some("OK"));
        expect_eq!(status_message(1), Some("OUT_OF_MEMORY"));
        expect_eq!(status_message(2), Some("INVALID_PARAM"));
        expect_eq!(status_message(3), Some("BITSTREAM_ERROR"));
        expect_eq!(status_message(4), Some("UNSUPPORTED_FEATURE"));
        expect_eq!(status_message(5), Some("SUSPENDED"));
        expect_eq!(status_message(6), Some("USER_ABORT"));
        expect_eq!(status_message(7), Some("NOT_ENOUGH_DATA"));
        expect_eq!(status_message(-1), None);
        expect_eq!(status_message(c_int::MIN), None);
        expect_eq!(status_message(8), None);
        expect_eq!(status_message(c_int::MAX), None);
    }

    #[gtest]
    fn print_helpers_handle_normal_and_animated_configs() {
        print_webp_error("sample.webp", VP8StatusCode::Vp8StatusBitstreamError as c_int);
        print_webp_error("unknown.webp", -42);

        let mut cfg = WebPDecoderConfig::default();
        print_animation_warning(&cfg);
        cfg.input.has_animation = 1;
        print_animation_warning(&cfg);
    }

    #[gtest]
    fn wipe_argb_alpha_sets_opaque_alpha_within_width_and_height() {
        let mut pixels = [
            0x1234_5678u32,
            0x00ab_cdef,
            0x8011_2233,
            0x0102_0304, // stride padding in row 0
            0x4455_6677,
            0x0000_0000,
            0x7f99_aabb,
            0x0506_0708, // stride padding in row 1
        ];
        wipe_argb_alpha(&mut pixels, 3, 2, 4);
        expect_eq!(
            pixels,
            [
                0xff34_5678,
                0xffab_cdef,
                0xff11_2233,
                0x0102_0304,
                0xff55_6677,
                0xff00_0000,
                0xff99_aabb,
                0x0506_0708,
            ]
        );

        // Zero or invalid dimensions are safe no-ops without panicking.
        let mut untouched = [0x1122_3344u32];
        wipe_argb_alpha(&mut untouched, 0, 1, 1);
        wipe_argb_alpha(&mut untouched, 1, 0, 1);
        wipe_argb_alpha(&mut untouched, 1, 1, 0);
        wipe_argb_alpha(&mut untouched, 2, 1, 1);
        expect_eq!(untouched, [0x1122_3344]);
    }

    #[gtest]
    fn compute_picture_layout_sets_dimensions_and_colorspace() {
        let mut features = WebPBitstreamFeatures::default();
        features.width = 10;
        features.height = 6;
        features.has_alpha = 1;

        let mut argb_pic = WebPPicture::default();
        argb_pic.use_argb = 1;
        expect_eq!(compute_picture_layout(&mut argb_pic, &features, true), Some((true, 40, 6)));
        expect_eq!(argb_pic.width, 10);
        expect_eq!(argb_pic.height, 6);

        let mut yuva_pic = WebPPicture::default();
        expect_eq!(compute_picture_layout(&mut yuva_pic, &features, true), Some((true, 25, 6)));
        expect_eq!(yuva_pic.colorspace, WebPEncCSP::WebpYuv420aOrWebpCspAlphaBit);

        let mut yuv_pic = WebPPicture::default();
        expect_eq!(compute_picture_layout(&mut yuv_pic, &features, false), Some((false, 15, 6)));
        expect_eq!(yuv_pic.colorspace, WebPEncCSP::WebpYuv420);

        features.width = -1;
        expect_eq!(compute_picture_layout(&mut argb_pic, &features, true), None);
    }

    #[gtest]
    fn load_webp_features_and_extract_metadata_reject_empty_and_invalid_inputs() {
        let mut features = WebPBitstreamFeatures::default();
        expect_eq!(
            load_webp_features("empty.webp", &[], &mut features),
            Err(VP8StatusCode::Vp8StatusNotEnoughData)
        );
        expect_eq!(
            load_webp_features("bad.webp", b"not a webp image", &mut features),
            Err(VP8StatusCode::Vp8StatusBitstreamError)
        );

        let mut meta = Metadata::default();
        expect_false!(extract_metadata(&[], &mut meta));
        expect_false!(extract_metadata(b"not a webp image", &mut meta));
    }

    #[allow(unsafe_code)]
    mod ffi {
        use super::super::*;
        use googletest::prelude::*;
        use std::ffi::CString;
        use webp_rs::webp::encode::{webp_picture_init, WebPEncodeLosslessRGBA};

        struct OwnedPicture(WebPPicture);

        impl OwnedPicture {
            fn new() -> Option<Self> {
                let mut pic = WebPPicture::default();
                if webp_picture_init(&mut pic) == 0 {
                    return None;
                }
                Some(Self(pic))
            }
        }

        impl Drop for OwnedPicture {
            fn drop(&mut self) {
                // SAFETY: `self.0` was initialized via `webp_picture_init`.
                unsafe { WebPPictureFree(&mut self.0) };
            }
        }

        struct OwnedMetadata(Metadata);

        impl OwnedMetadata {
            fn new() -> Self {
                let mut meta = Metadata::default();
                meta.init();
                Self(meta)
            }
        }

        impl Drop for OwnedMetadata {
            fn drop(&mut self) {
                // SAFETY: `self.0` was initialized via `Metadata::init` and holds
                // null or `libc::malloc`-owned payload pointers.
                unsafe { self.0.free() };
            }
        }

        struct OwnedDecoderConfig(WebPDecoderConfig);

        impl OwnedDecoderConfig {
            fn new() -> Option<Self> {
                let mut cfg = WebPDecoderConfig::default();
                if webp_init_decoder_config(&mut cfg) == 0 {
                    return None;
                }
                Some(Self(cfg))
            }
        }

        impl Drop for OwnedDecoderConfig {
            fn drop(&mut self) {
                // SAFETY: `self.0` was initialized via `webp_init_decoder_config`.
                unsafe { WebPFreeDecBuffer(&mut self.0.output) };
            }
        }

        fn encode_sample_1x1_webp() -> Result<Vec<u8>> {
            let rgba = [0x11u8, 0x22, 0x33, 0x44];
            let mut out: *mut u8 = ptr::null_mut();
            // SAFETY: `rgba` has 4 initialized bytes for a 1x1 RGBA image with
            // stride 4, and `out` is a distinct aligned writable `*mut u8` slot.
            let size = unsafe { WebPEncodeLosslessRGBA(rgba.as_ptr(), 1, 1, 4, &mut out) };
            verify_false!(out.is_null())?;
            verify_gt!(size, 0)?;
            // SAFETY: `out` was allocated by `WebPEncodeLosslessRGBA` with `size`
            // initialized bytes.
            let bytes = unsafe { slice::from_raw_parts(out, size) }.to_vec();
            WebPFree(out.cast::<c_void>());
            Ok(bytes)
        }

        fn append_chunk(buf: &mut Vec<u8>, fourcc: &[u8; 4], payload: &[u8]) {
            buf.extend_from_slice(fourcc);
            buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            buf.extend_from_slice(payload);
            if payload.len() % 2 != 0 {
                buf.push(0);
            }
        }

        fn build_webp_with_metadata(iccp: &[u8], exif: &[u8], xmp: &[u8]) -> Result<Vec<u8>> {
            let base = encode_sample_1x1_webp()?;
            // `encode_sample_1x1_webp` produces RIFF (12 bytes) + VP8L chunk.
            let vp8l_chunk = &base[12..];
            let mut body = Vec::new();
            let flags = WebPFeatureFlags::IccpFlag as u32
                | WebPFeatureFlags::ExifFlag as u32
                | WebPFeatureFlags::XmpFlag as u32
                | WebPFeatureFlags::AlphaFlag as u32;
            let mut vp8x = [0u8; 10];
            vp8x[..4].copy_from_slice(&flags.to_le_bytes());
            append_chunk(&mut body, b"VP8X", &vp8x);
            append_chunk(&mut body, b"ICCP", iccp);
            append_chunk(&mut body, b"EXIF", exif);
            append_chunk(&mut body, b"XMP ", xmp);
            body.extend_from_slice(vp8l_chunk);

            let mut riff = Vec::with_capacity(12 + body.len());
            riff.extend_from_slice(b"RIFF");
            riff.extend_from_slice(&((4 + body.len()) as u32).to_le_bytes());
            riff.extend_from_slice(b"WEBP");
            riff.extend_from_slice(&body);
            Ok(riff)
        }

        #[gtest]
        fn decode_webp_and_incremental_decode_and_guard_null() -> Result<()> {
            // SAFETY: Null pointers are explicitly handled and return InvalidParam.
            expect_eq!(
                unsafe { DecodeWebP(ptr::null(), 0, ptr::null_mut()) },
                VP8StatusCode::Vp8StatusInvalidParam
            );
            // SAFETY: Null pointers are explicitly handled and return InvalidParam.
            expect_eq!(
                unsafe { DecodeWebPIncremental(ptr::null(), 0, ptr::null_mut()) },
                VP8StatusCode::Vp8StatusInvalidParam
            );

            let webp = encode_sample_1x1_webp()?;
            let mut cfg_null = OwnedDecoderConfig::new().or_fail()?;
            // SAFETY: `cfg_null.0` is valid and `null()` data returns InvalidParam.
            expect_eq!(
                unsafe { DecodeWebP(ptr::null(), 0, &mut cfg_null.0) },
                VP8StatusCode::Vp8StatusInvalidParam
            );
            // SAFETY: `cfg_null.0` is valid and `null()` data returns InvalidParam.
            expect_eq!(
                unsafe { DecodeWebPIncremental(ptr::null(), 0, &mut cfg_null.0) },
                VP8StatusCode::Vp8StatusInvalidParam
            );

            let mut cfg_once = OwnedDecoderConfig::new().or_fail()?;
            cfg_once.0.output.colorspace = WebpCspMode::MODE_RGBA;
            // SAFETY: `webp` is a valid encoded WebP and `cfg_once.0` is initialized.
            expect_eq!(
                unsafe { DecodeWebP(webp.as_ptr(), webp.len(), &mut cfg_once.0) },
                VP8StatusCode::Vp8StatusOk
            );

            let mut cfg_inc = OwnedDecoderConfig::new().or_fail()?;
            cfg_inc.0.output.colorspace = WebpCspMode::MODE_RGBA;
            // SAFETY: `webp` is a valid encoded WebP and `cfg_inc.0` is initialized.
            expect_eq!(
                unsafe { DecodeWebPIncremental(webp.as_ptr(), webp.len(), &mut cfg_inc.0) },
                VP8StatusCode::Vp8StatusOk
            );

            // SAFETY: `DecodeWebP` succeeded for 1x1 MODE_RGBA (`4` bytes).
            let rgba_once = unsafe { slice::from_raw_parts(cfg_once.0.output.u.rgba.rgba, 4) };
            // SAFETY: `DecodeWebPIncremental` succeeded for 1x1 MODE_RGBA (`4` bytes).
            let rgba_inc = unsafe { slice::from_raw_parts(cfg_inc.0.output.u.rgba.rgba, 4) };
            expect_eq!(rgba_once, [0x11u8, 0x22, 0x33, 0x44].as_slice());
            expect_eq!(rgba_inc, rgba_once);
            Ok(())
        }

        #[gtest]
        fn read_webp_decodes_and_extracts_metadata_and_wipes_alpha() -> Result<()> {
            let iccp = b"icc-profile";
            let exif = b"exif-data!";
            let xmp = b"<xmp/>";
            let webp = build_webp_with_metadata(iccp, exif, xmp)?;

            // Keep alpha + extract all 3 metadata payloads.
            let mut pic_alpha = OwnedPicture::new().or_fail()?;
            pic_alpha.0.use_argb = 1;
            let mut meta = OwnedMetadata::new();
            // SAFETY: `webp`, `pic_alpha.0`, and `meta.0` are valid and disjoint.
            let ok =
                unsafe { ReadWebP(webp.as_ptr(), webp.len(), &mut pic_alpha.0, 1, &mut meta.0) };
            expect_eq!(ok, 1);
            expect_eq!(pic_alpha.0.width, 1);
            expect_eq!(pic_alpha.0.height, 1);
            // SAFETY: `ReadWebP` decoded 1x1 ARGB pixel into `pic_alpha.0.argb`.
            expect_eq!(unsafe { *pic_alpha.0.argb }, 0x4411_2233);
            // SAFETY: `extract_metadata` populated `meta.0.iccp`.
            let got_iccp = unsafe { slice::from_raw_parts(meta.0.iccp.bytes, meta.0.iccp.size) };
            // SAFETY: `extract_metadata` populated `meta.0.exif`.
            let got_exif = unsafe { slice::from_raw_parts(meta.0.exif.bytes, meta.0.exif.size) };
            // SAFETY: `extract_metadata` populated `meta.0.xmp`.
            let got_xmp = unsafe { slice::from_raw_parts(meta.0.xmp.bytes, meta.0.xmp.size) };
            expect_eq!(got_iccp, iccp.as_slice());
            expect_eq!(got_exif, exif.as_slice());
            expect_eq!(got_xmp, xmp.as_slice());

            // Drop alpha (`keep_alpha = 0`) in ARGB mode.
            let mut pic_opaque = OwnedPicture::new().or_fail()?;
            pic_opaque.0.use_argb = 1;
            // SAFETY: `webp` and `pic_opaque.0` are valid and disjoint.
            let ok_opaque = unsafe {
                ReadWebP(webp.as_ptr(), webp.len(), &mut pic_opaque.0, 0, ptr::null_mut())
            };
            expect_eq!(ok_opaque, 1);
            // SAFETY: `ReadWebP` decoded 1x1 ARGB pixel with alpha wiped to `0xff`.
            expect_eq!(unsafe { *pic_opaque.0.argb }, 0xff11_2233);

            // YUV / YUVA mode.
            let mut pic_yuv = OwnedPicture::new().or_fail()?;
            pic_yuv.0.use_argb = 0;
            // SAFETY: `webp` and `pic_yuv.0` are valid and disjoint.
            expect_eq!(
                unsafe { ReadWebP(webp.as_ptr(), webp.len(), &mut pic_yuv.0, 0, ptr::null_mut()) },
                1
            );
            expect_eq!(pic_yuv.0.colorspace, WebPEncCSP::WebpYuv420);

            // Null / empty FFI boundary rejections.
            // SAFETY: Null `data` returns 0 without dereferencing invalid pointers.
            expect_eq!(unsafe { ReadWebP(ptr::null(), 0, &mut pic_yuv.0, 0, ptr::null_mut()) }, 0);
            // SAFETY: Zero `data_size` returns 0 without reading `data`.
            expect_eq!(
                unsafe { ReadWebP(webp.as_ptr(), 0, &mut pic_yuv.0, 0, ptr::null_mut()) },
                0
            );
            // SAFETY: Null `pic` returns 0 without dereferencing `pic`.
            expect_eq!(
                unsafe { ReadWebP(webp.as_ptr(), webp.len(), ptr::null_mut(), 0, ptr::null_mut()) },
                0
            );
            Ok(())
        }

        #[cfg(not(target_os = "windows"))]
        fn to_platform_path(path: &std::path::Path) -> Result<(CString, *const c_char)> {
            let c_str = CString::new(path.to_str().or_fail()?)?;
            let ptr = c_str.as_ptr();
            Ok((c_str, ptr))
        }

        #[cfg(target_os = "windows")]
        fn to_platform_path(path: &std::path::Path) -> Result<(Vec<u16>, *const c_char)> {
            use std::os::windows::ffi::OsStrExt;
            let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
            let ptr = wide.as_ptr().cast::<c_char>();
            Ok((wide, ptr))
        }

        #[gtest]
        fn load_webp_and_print_error_ffi_boundaries() -> Result<()> {
            // SAFETY: Null `in_file` is safely handled.
            unsafe { PrintWebPError(ptr::null(), 0) };
            // SAFETY: Null out-pointers are safely handled and return 0.
            expect_eq!(
                unsafe { LoadWebP(ptr::null(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()) },
                0
            );

            let pid = std::process::id();
            let valid_path = std::env::temp_dir().join(format!("test_load_webp_valid_{pid}.webp"));
            let bad_path = std::env::temp_dir().join(format!("test_load_webp_bad_{pid}.webp"));

            let webp = encode_sample_1x1_webp()?;
            std::fs::write(&valid_path, &webp)?;
            std::fs::write(&bad_path, b"corrupt-webp-bytes")?;

            let (_valid_holder, valid_ptr) = to_platform_path(&valid_path)?;
            let mut data: *const u8 = ptr::null();
            let mut size: size_t = 0;
            let mut features = WebPBitstreamFeatures::default();
            // SAFETY: Valid platform path and aligned writable out-pointers.
            let ok = unsafe { LoadWebP(valid_ptr, &mut data, &mut size, &mut features) };
            expect_eq!(ok, 1);
            expect_false!(data.is_null());
            expect_eq!(size, webp.len());
            expect_eq!(features.width, 1);
            expect_eq!(features.height, 1);
            expect_eq!(features.has_alpha, 1);
            WebPFree(data.cast_mut().cast::<c_void>());

            let (_bad_holder, bad_ptr) = to_platform_path(&bad_path)?;
            let mut bad_data: *const u8 = ptr::null();
            let mut bad_size: size_t = 99;
            // SAFETY: Valid platform path, aligned writable out-pointers, and null `bitstream`.
            let bad_ok = unsafe {
                LoadWebP(bad_ptr, &mut bad_data, &mut bad_size, ptr::null_mut())
            };
            expect_eq!(bad_ok, 0);
            expect_true!(bad_data.is_null());
            expect_eq!(bad_size, 0);

            let _ = std::fs::remove_file(&valid_path);
            let _ = std::fs::remove_file(&bad_path);
            Ok(())
        }

        #[cfg(not(fuzzing))]
        #[gtest]
        fn utf16_ptr_to_lossy_string_decodes_windows_paths() {
            let ascii_path: Vec<u16> = "C:\\dir\\image.webp\0".encode_utf16().collect();
            // SAFETY: `ascii_path` is a live NUL-terminated `u16` buffer within
            // a single allocation of at most `isize::MAX` bytes.
            let decoded = unsafe { utf16_ptr_to_lossy_string(ascii_path.as_ptr()) };
            expect_eq!(decoded, "C:\\dir\\image.webp");
        }
    }
}
