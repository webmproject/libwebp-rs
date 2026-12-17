// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Main decoding functions for WEBP images.

use crate::dec::{
    is_valid_colorspace, vp8_decode, vp8_delete, vp8_get_headers, vp8_get_info,
    vp8_get_thread_method, vp8_init_dithering, vp8_init_io, vp8_new, vp8l_check_signature,
    vp8l_decode_header, vp8l_decode_image, vp8l_get_info, webp_allocate_dec_buffer,
    webp_avoid_slow_memory, webp_copy_dec_buffer, webp_copy_dec_buffer_pixels, webp_flip_buffer,
    webp_init_custom_io, VP8Io, VP8LDelete, VP8LNew, WebPDecParams, WebPFreeDecBuffer,
    WebPHeaderStructure,
};
use crate::utils::WebPRescalerGetScaledDimensions;
use crate::webp::decode::{
    webp_init_dec_buffer, webp_is_rgb_mode, VP8StatusCode, WebPBitstreamFeatures, WebPDecBuffer,
    WebPDecoderConfig, WebPDecoderOptions, WebpCspMode, WEBP_DECODER_ABI_VERSION,
};
use crate::webp::format_constants::{
    CHUNK_HEADER_SIZE, MAX_CHUNK_PAYLOAD, MAX_IMAGE_AREA, RIFF_HEADER_SIZE, TAG_SIZE,
    VP8L_FRAME_HEADER_SIZE, VP8X_CHUNK_SIZE, VP8_FRAME_HEADER_SIZE,
};
use crate::webp::mux_types::WebPFeatureFlags;
use crate::webp::types::webp_abi_is_incompatible;
use libc::{c_int, size_t};
use std::mem::{size_of, MaybeUninit};
use std::{ptr, slice};

//------------------------------------------------------------------------------
// RIFF layout is:
//   Offset  tag
//   0...3   "RIFF" 4-byte tag
//   4...7   size of image data (including metadata) starting at offset 8
//   8...11  "WEBP"   our form-type signature
// The RIFF container (12 bytes) is followed by appropriate chunks:
//   12..15  "VP8 ": 4-bytes tags, signaling the use of VP8 video format
//   16..19  size of the raw VP8 image data, starting at offset 20
//   20....  the VP8 bytes
// Or,
//   12..15  "VP8L": 4-bytes tags, signaling the use of VP8L lossless format
//   16..19  size of the raw VP8L image data, starting at offset 20
//   20....  the VP8L bytes
// Or,
//   12..15  "VP8X": 4-bytes tags, describing the extended-VP8 chunk.
//   16..19  size of the VP8X chunk starting at offset 20.
//   20..23  VP8X flags bit-map corresponding to the chunk-types present.
//   24..26  Width of the Canvas Image.
//   27..29  Height of the Canvas Image.
// There can be extra chunks after the "VP8X" chunk (ICCP, ANMF, VP8, VP8L,
// XMP, EXIF  ...)
// All sizes are in little-endian order.
// Note: chunk data size must be padded to multiple of 2 when written.

#[inline]
fn read_le24(bytes: [u8; 3]) -> c_int {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0]) as c_int
}

#[inline]
fn split_chunk_header(data: &[u8]) -> Option<([u8; TAG_SIZE], u32, &[u8])> {
    let (header, rest) = data.split_first_chunk::<CHUNK_HEADER_SIZE>()?;
    let tag = [header[0], header[1], header[2], header[3]];
    let size = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
    Some((tag, size, rest))
}

struct Vp8xHeader {
    width: c_int,
    height: c_int,
    flags: u32,
}

struct Vp8Header {
    chunk_size: usize,
    is_lossless: bool,
}

struct ParsedHeaders {
    offset: usize,
    alpha: Option<(usize, usize)>,
    compressed_size: usize,
    riff_size: usize,
    is_lossless: bool,
}

/// Validates the RIFF container (if detected) and advances `data` past it.
/// Returns the extracted RIFF size, or `0` when no RIFF header is present.
/// Returns `Vp8StatusBitstreamError` for an invalid header and
/// `Vp8StatusNotEnoughData` for truncated data when `have_all_data` is true.
fn parse_riff(data: &mut &[u8], have_all_data: bool) -> Result<usize, VP8StatusCode> {
    let Some((header, rest)) = data.split_first_chunk::<RIFF_HEADER_SIZE>() else {
        return Ok(0); // Partial or absent container: default to no RIFF present.
    };
    if &header[..TAG_SIZE] != b"RIFF" {
        return Ok(0);
    }
    if &header[8..12] != b"WEBP" {
        return Err(VP8StatusCode::Vp8StatusBitstreamError); // Wrong image file signature.
    }
    let size = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
    // Check that we have at least one chunk (i.e "WEBP" + "VP8?nnnn").
    if !(TAG_SIZE + CHUNK_HEADER_SIZE..=MAX_CHUNK_PAYLOAD).contains(&size) {
        return Err(VP8StatusCode::Vp8StatusBitstreamError);
    }
    if have_all_data && size > data.len() - CHUNK_HEADER_SIZE {
        return Err(VP8StatusCode::Vp8StatusNotEnoughData); // Truncated bitstream.
    }
    // We have a RIFF container. Skip it.
    *data = rest;
    Ok(size)
}

/// Validates the VP8X header (if present) and advances `data` past it.
/// Returns `Ok(Some(_))` when a valid VP8X chunk is consumed, `Ok(None)` when
/// the next tag is not `VP8X`, `Err(Vp8StatusBitstreamError)` for an invalid
/// VP8X header, or `Err(Vp8StatusNotEnoughData)` when truncated.
fn parse_vp8x(data: &mut &[u8]) -> Result<Option<Vp8xHeader>, VP8StatusCode> {
    let (tag, chunk_size, payload) =
        split_chunk_header(data).ok_or(VP8StatusCode::Vp8StatusNotEnoughData)?;
    if &tag != b"VP8X" {
        return Ok(None);
    }
    if chunk_size != VP8X_CHUNK_SIZE as u32 {
        return Err(VP8StatusCode::Vp8StatusBitstreamError); // Wrong chunk size.
    }
    // Verify if enough data is available to validate the VP8X chunk.
    let (body, rest) = payload
        .split_first_chunk::<VP8X_CHUNK_SIZE>()
        .ok_or(VP8StatusCode::Vp8StatusNotEnoughData)?;
    let flags = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
    let width = 1 + read_le24([body[4], body[5], body[6]]);
    let height = 1 + read_le24([body[7], body[8], body[9]]);
    if (width as u64) * (height as u64) >= MAX_IMAGE_AREA {
        return Err(VP8StatusCode::Vp8StatusBitstreamError); // image is too large
    }
    // Skip over VP8X header bytes.
    *data = rest;
    Ok(Some(Vp8xHeader { width, height, flags }))
}

/// Skips optional chunks to the next `VP8 ` or `VP8L` chunk header given the
/// RIFF payload size `riff_size`. Returns `(relative_offset, size)` for the
/// last `ALPH` chunk payload seen before the image chunk, if any.
///
/// # Safety-usable invariant
///
/// When returning `Ok(Some((offset, size)))`, `offset + size <= initial_len`,
/// where `initial_len` is `data.len()` on entry, without arithmetic overflow.
fn parse_optional_chunks(
    data: &mut &[u8],
    riff_size: usize,
) -> Result<Option<(usize, usize)>, VP8StatusCode> {
    let mut total_size = (TAG_SIZE +               // "WEBP".
                          CHUNK_HEADER_SIZE +      // "VP8Xnnnn".
                          VP8X_CHUNK_SIZE) as u64; // data.
    let mut consumed = 0usize;
    let mut alpha = None;

    loop {
        let (tag, chunk_size, _) =
            split_chunk_header(data).ok_or(VP8StatusCode::Vp8StatusNotEnoughData)?;
        if chunk_size as usize > MAX_CHUNK_PAYLOAD {
            return Err(VP8StatusCode::Vp8StatusBitstreamError); // Not a valid chunk size.
        }
        // For odd-sized chunk payloads, there is one byte of padding at the end.
        let disk_chunk_size = (CHUNK_HEADER_SIZE as u32 + chunk_size + 1) & !1u32;
        total_size = total_size.saturating_add(u64::from(disk_chunk_size));

        // Check that total bytes skipped so far does not exceed riff_size.
        if riff_size > 0 && total_size > riff_size as u64 {
            return Err(VP8StatusCode::Vp8StatusBitstreamError); // Not a valid chunk size.
        }

        // Start of a (possibly incomplete) VP8/VP8L chunk implies that we have
        // parsed all the optional chunks.
        // Note: This check must occur before `split_at_checked` below to allow
        // incomplete VP8/VP8L chunks.
        if &tag == b"VP8 " || &tag == b"VP8L" {
            return Ok(alpha);
        }

        let (_, rest) = data
            .split_at_checked(disk_chunk_size as usize)
            .ok_or(VP8StatusCode::Vp8StatusNotEnoughData)?;

        if &tag == b"ALPH" {
            // A valid ALPH header.
            alpha = Some((consumed + CHUNK_HEADER_SIZE, chunk_size as usize));
        }

        // We have a full and valid chunk; skip it.
        *data = rest;
        consumed += disk_chunk_size as usize;
    }
}

/// Validates the VP8/VP8L header ("VP8 nnnn" or "VP8Lnnnn") and advances `data`
/// past it, or identifies a raw VP8/VP8L bitstream when neither tag is present.
fn parse_vp8_header(
    data: &mut &[u8],
    have_all_data: bool,
    riff_size: usize,
) -> Result<Vp8Header, VP8StatusCode> {
    const MINIMAL_SIZE: usize = TAG_SIZE + CHUNK_HEADER_SIZE; // "WEBP" + "VP8?nnnn"
    let (tag, size, rest) =
        split_chunk_header(data).ok_or(VP8StatusCode::Vp8StatusNotEnoughData)?;
    let is_vp8 = &tag == b"VP8 ";
    let is_vp8l = &tag == b"VP8L";

    if is_vp8 || is_vp8l {
        // Bitstream contains VP8/VP8L header.
        let size = size as usize;
        if let Some(max_payload) = riff_size.checked_sub(MINIMAL_SIZE)
            && size > max_payload
        {
            return Err(VP8StatusCode::Vp8StatusBitstreamError); // Inconsistent size information.
        }
        if have_all_data && size > rest.len() {
            return Err(VP8StatusCode::Vp8StatusNotEnoughData); // Truncated bitstream.
        }
        // Skip over CHUNK_HEADER_SIZE bytes from VP8/VP8L header.
        *data = rest;
        Ok(Vp8Header { chunk_size: size, is_lossless: is_vp8l })
    } else {
        // Raw VP8/VP8L bitstream (no header).
        // SAFETY: `data` is a live shared slice of at least `CHUNK_HEADER_SIZE`
        // initialized bytes within one allocation, with no concurrent mutation
        // for the duration of this call.
        let is_lossless = unsafe { vp8l_check_signature(data.as_ptr(), data.len()) } != 0;
        Ok(Vp8Header { chunk_size: data.len(), is_lossless })
    }
}

//------------------------------------------------------------------------------

/// Fetches `width`, `height`, `has_alpha`, `has_animation`, `format`, and
/// `headers` from `input`. When `headers` is `None`, only the minimal prefix
/// needed for bitstream features is required (matching libwebp behavior for
/// truncated VP8X inputs).
///
/// Accepted chunk sequences before raw VP8/VP8L data:
/// - RIFF + VP8(L)
/// - RIFF + VP8X + (optional chunks) + VP8(L)
/// - ALPH + VP8 (internal use only)
/// - VP8(L) (internal use only)
///
/// # Safety-usable invariant
///
/// Whenever `headers` is set to `Some(parsed)`, `parsed.offset <= input.len()`,
/// and if `parsed.alpha` is `Some((offset, size))`, `offset + size <= input.len()`
/// without arithmetic overflow.
#[allow(clippy::too_many_arguments)]
fn parse_headers_internal(
    input: &[u8],
    have_all_data: bool,
    width: Option<&mut c_int>,
    height: Option<&mut c_int>,
    mut has_alpha: Option<&mut c_int>,
    has_animation: Option<&mut c_int>,
    mut format: Option<&mut c_int>,
    headers: Option<&mut Option<ParsedHeaders>>,
) -> VP8StatusCode {
    if input.len() < RIFF_HEADER_SIZE {
        return VP8StatusCode::Vp8StatusNotEnoughData;
    }
    let mut data = input;
    let want_headers = headers.is_some();

    // Skip over RIFF header.
    let riff_size = match parse_riff(&mut data, have_all_data) {
        Ok(size) => size,
        Err(status) => return status, // Wrong RIFF header / insufficient data.
    };
    let found_riff = riff_size > 0;

    // Skip over VP8X.
    let (found_vp8x, canvas_width, canvas_height, flags) = match parse_vp8x(&mut data) {
        Ok(Some(vp8x)) => (true, vp8x.width, vp8x.height, vp8x.flags),
        Ok(None) => (false, 0, 0, 0),
        Err(status) => return status, // Wrong VP8X / insufficient data.
    };
    let animation_present = (flags & WebPFeatureFlags::AnimationFlag as u32) != 0;
    if !found_riff && found_vp8x {
        // Note: This restriction may be removed in the future, if it becomes
        // necessary to send VP8X chunk to the decoder.
        return VP8StatusCode::Vp8StatusBitstreamError;
    }
    if let Some(has_alpha) = has_alpha.as_deref_mut() {
        *has_alpha = c_int::from((flags & WebPFeatureFlags::AlphaFlag as u32) != 0);
    }
    if let Some(has_animation) = has_animation {
        *has_animation = c_int::from(animation_present);
    }
    if let Some(format) = format.as_deref_mut() {
        *format = 0; // default = undefined
    }

    let mut image_width = canvas_width;
    let mut image_height = canvas_height;
    let mut alpha = None;

    let status = 'return_width_height: {
        if found_vp8x && animation_present && !want_headers {
            // Just return features from VP8X header.
            break 'return_width_height VP8StatusCode::Vp8StatusOk;
        }

        let Some(tag) = data.first_chunk::<TAG_SIZE>() else {
            break 'return_width_height VP8StatusCode::Vp8StatusNotEnoughData;
        };

        // Skip over optional chunks if data started with "RIFF + VP8X" or "ALPH".
        if (found_riff && found_vp8x) || (!found_riff && !found_vp8x && tag == b"ALPH") {
            let opt_start = input.len() - data.len();
            alpha = match parse_optional_chunks(&mut data, riff_size) {
                Ok(parsed_alpha) => parsed_alpha.map(|(rel, size)| (opt_start + rel, size)),
                Err(status) => break 'return_width_height status,
            };
        }

        // Skip over VP8/VP8L header.
        let vp8_hdr = match parse_vp8_header(&mut data, have_all_data, riff_size) {
            Ok(hdr) => hdr,
            Err(status) => break 'return_width_height status,
        };
        if vp8_hdr.chunk_size > MAX_CHUNK_PAYLOAD {
            return VP8StatusCode::Vp8StatusBitstreamError;
        }

        if let Some(format) = format
            && !animation_present
        {
            *format = if vp8_hdr.is_lossless { 2 } else { 1 };
        }

        if !vp8_hdr.is_lossless {
            if data.len() < VP8_FRAME_HEADER_SIZE {
                break 'return_width_height VP8StatusCode::Vp8StatusNotEnoughData;
            }
            // Validates raw VP8 data.
            // SAFETY: `data` is a live shared slice of at least
            // `VP8_FRAME_HEADER_SIZE` initialized bytes in one allocation with
            // no concurrent mutation; `image_width` and `image_height` are
            // distinct aligned writable locals disjoint from `data`.
            let ok = unsafe {
                vp8_get_info(
                    data.as_ptr(),
                    data.len(),
                    vp8_hdr.chunk_size,
                    &mut image_width,
                    &mut image_height,
                )
            };
            if ok == 0 {
                return VP8StatusCode::Vp8StatusBitstreamError;
            }
        } else {
            if data.len() < VP8L_FRAME_HEADER_SIZE {
                break 'return_width_height VP8StatusCode::Vp8StatusNotEnoughData;
            }
            let has_alpha_ptr = has_alpha.as_deref_mut().map_or(ptr::null_mut(), ptr::from_mut);
            // Validates raw VP8L data.
            // SAFETY: `data` is a live shared slice of at least
            // `VP8L_FRAME_HEADER_SIZE` initialized bytes in one allocation with
            // no concurrent mutation; `image_width`, `image_height`, and (when
            // non-null) `has_alpha_ptr` come from distinct exclusive references
            // disjoint from `data`.
            let ok = unsafe {
                vp8l_get_info(
                    data.as_ptr(),
                    data.len(),
                    &mut image_width,
                    &mut image_height,
                    has_alpha_ptr,
                )
            };
            if ok == 0 {
                return VP8StatusCode::Vp8StatusBitstreamError;
            }
        }
        // Validates image size coherency.
        if found_vp8x && (canvas_width != image_width || canvas_height != image_height) {
            return VP8StatusCode::Vp8StatusBitstreamError;
        }
        if let Some(headers) = headers {
            let offset = input.len() - data.len();
            debug_assert!(offset < MAX_CHUNK_PAYLOAD);
            *headers = Some(ParsedHeaders {
                offset,
                alpha,
                compressed_size: vp8_hdr.chunk_size,
                riff_size,
                is_lossless: vp8_hdr.is_lossless,
            });
        }
        VP8StatusCode::Vp8StatusOk
    };

    if status == VP8StatusCode::Vp8StatusOk
        || (status == VP8StatusCode::Vp8StatusNotEnoughData && found_vp8x && !want_headers)
    {
        if let Some(has_alpha) = has_alpha {
            // If the data did not contain a VP8X/VP8L chunk the only definitive way
            // to set this is by looking for alpha data (from an ALPH chunk).
            *has_alpha |= c_int::from(alpha.is_some());
        }
        if let Some(width) = width {
            *width = image_width;
        }
        if let Some(height) = height {
            *height = image_height;
        }
        VP8StatusCode::Vp8StatusOk
    } else {
        status
    }
}

/// Skips over all valid chunks prior to the first VP8/VP8L frame header.
/// Returns `Vp8StatusOk`, `Vp8StatusBitstreamError` (invalid header/chunk),
/// `Vp8StatusNotEnoughData` (partial input), or `Vp8StatusUnsupportedFeature`
/// for non-decodable features such as animation.
/// In `headers`, `have_all_data` is reset to `false` and `offset`, `alpha_range`,
/// `compressed_size`, `riff_size`, and `is_lossless` are updated upon success.
///
/// # Safety
///
/// `headers.data` is a shared byte slice valid for reads of its full length; this
/// wrapper stays `unsafe` pending safety verification of `vp8_get_info`,
/// `vp8l_get_info`, and `vp8l_check_signature`.
///
/// On returning `VP8StatusCode::Vp8StatusOk`, `headers.offset <= headers.data.len()`,
/// and whenever `headers.alpha_range` is `Some(ref range)`,
/// `range.start <= range.end && range.end <= headers.data.len()`.
pub unsafe fn webp_parse_headers(headers: &mut WebPHeaderStructure<'_>) -> VP8StatusCode {
    let mut has_animation = 0;
    let mut parsed = None;
    let mut status = parse_headers_internal(
        headers.data,
        headers.have_all_data,
        None,
        None,
        None,
        Some(&mut has_animation),
        None,
        Some(&mut parsed),
    );
    if let Some(parsed) = parsed {
        *headers = WebPHeaderStructure {
            data: headers.data,
            have_all_data: false,
            offset: parsed.offset,
            alpha_range: parsed.alpha.map(|(start, size)| start..start + size),
            compressed_size: parsed.compressed_size,
            riff_size: parsed.riff_size,
            is_lossless: parsed.is_lossless,
        };
    }
    if (status == VP8StatusCode::Vp8StatusOk || status == VP8StatusCode::Vp8StatusNotEnoughData)
        && has_animation != 0
    {
        // The WebPDemux API + libwebp can be used to decode individual
        // uncomposited frames or the WebPAnimDecoder can be used to fully
        // reconstruct them (see webp/demux.h).
        status = VP8StatusCode::Vp8StatusUnsupportedFeature;
    }
    status
}

//------------------------------------------------------------------------------
// WebPDecParams

/// Should be called first, before any use of the WebPDecParams object.
pub unsafe fn webp_reset_dec_params(params: *mut WebPDecParams) {
    if !params.is_null() {
        // SAFETY: `params` is non-null and writable per the caller's contract.
        unsafe {
            ptr::write(params, WebPDecParams::default());
        }
    }
}

//------------------------------------------------------------------------------
// "Into" decoding variants

/// Main flow
///
/// # Safety
///
/// - If `data` is non-null, it must refer to a single live allocation containing
///   `data_size` initialized bytes that are not mutated concurrently for this
///   call.
/// - `params` must be non-null, properly aligned for `WebPDecParams`, and point
///   to an initialized `WebPDecParams` exclusively accessible for this call.
/// - When `data` is non-null and header parsing succeeds, `(*params).output`
///   must be non-null, properly aligned for `WebPDecBuffer`, and point to an
///   initialized `WebPDecBuffer` valid for reads and writes and exclusively
///   accessible (disjoint from `data`, `params`, and `(*params).options`). When
///   `(*(*params).output).is_external_memory != 0`, its active external plane
///   buffer(s) must be writable for the configured `size`/`stride` and disjoint
///   from `data`, `params`, `(*params).output`, and `(*params).options`.
/// - When `(*params).options` is non-null, it must be properly aligned for
///   `WebPDecoderOptions`, point to an initialized `WebPDecoderOptions` valid
///   for reads, not concurrently mutated, and disjoint from `params`,
///   `(*params).output`, and external output buffers.
#[must_use]
unsafe fn decode_into(
    data: *const u8,
    data_size: size_t,
    params: *mut WebPDecParams,
) -> VP8StatusCode {
    if data.is_null() {
        return VP8StatusCode::Vp8StatusNotEnoughData;
    }
    if data_size > isize::MAX as usize {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }
    let input = if data_size == 0 {
        &[]
    } else {
        // SAFETY: `data` is non-null, aligned for `u8`, and by `# Safety` valid
        // for reads of `data_size` initialized bytes in one allocation without
        // concurrent mutation; `data_size <= isize::MAX` was checked above.
        unsafe { std::slice::from_raw_parts(data, data_size) }
    };
    let mut io = VP8Io::default();
    let mut headers =
        WebPHeaderStructure { data: input, have_all_data: true, ..Default::default() };
    // SAFETY: `headers.data` borrows the validated caller input buffer.
    let mut status = unsafe { webp_parse_headers(&mut headers) }; // Process Pre-VP8 chunks.
    if status != VP8StatusCode::Vp8StatusOk {
        return status;
    }

    debug_assert!(!params.is_null());
    if vp8_init_io(&mut io) == 0 {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }
    // SAFETY: `webp_parse_headers` returned `Vp8StatusOk`, ensuring
    // `headers.offset <= data_size`, and `data` covers `data_size <= isize::MAX` bytes.
    io.data = unsafe { data.add(headers.offset) };
    io.data_size = data_size - headers.offset;
    unsafe { webp_init_custom_io(params, &mut io) }; // Plug the I/O functions.

    if !headers.is_lossless {
        let dec = unsafe { vp8_new() };
        if dec.is_null() {
            return VP8StatusCode::Vp8StatusOutOfMemory;
        }
        let (alpha_data, alpha_data_size) = match headers.alpha_range.clone() {
            Some(range) => (
                // SAFETY: `webp_parse_headers` returned `Vp8StatusOk`, ensuring
                // `range.start <= range.end <= data_size` within `data`.
                unsafe { data.add(range.start) },
                range.len(),
            ),
            None => (ptr::null(), 0),
        };
        // SAFETY: `dec` is non-null (checked above), aligned, initialized, and
        // exclusively owned from `vp8_new()`, and `alpha_data` (when non-null)
        // points into `data` for `alpha_data_size` bytes.
        unsafe {
            (*dec).alpha_data = alpha_data;
            (*dec).alpha_data_size = alpha_data_size;
        }

        // Decode bitstream header, update io->width/io->height.
        if unsafe { vp8_get_headers(dec, &mut io) } == 0 {
            status = unsafe { (*dec).status }; // An error occurred. Grab error status.
        } else {
            // Allocate/check output buffers.
            status = unsafe {
                webp_allocate_dec_buffer(io.width, io.height, (*params).options, (*params).output)
            };
            if status == VP8StatusCode::Vp8StatusOk {
                // Decode
                // This change must be done before calling vp8_decode()
                unsafe {
                    (*dec).mt_method =
                        vp8_get_thread_method((*params).options, &headers, io.width, io.height);
                    vp8_init_dithering((*params).options, dec);
                    if vp8_decode(dec, &mut io) == 0 {
                        status = if (*params).status != VP8StatusCode::Vp8StatusOk {
                            (*params).status
                        } else {
                            (*dec).status
                        };
                    }
                }
            }
        }
        unsafe { vp8_delete(dec) };
    } else {
        let dec = unsafe { VP8LNew() };
        if dec.is_null() {
            return VP8StatusCode::Vp8StatusOutOfMemory;
        }
        if unsafe { vp8l_decode_header(dec, &mut io) } == 0 {
            status = unsafe { (*dec).status }; // An error occurred. Grab error status.
        } else {
            // Allocate/check output buffers.
            status = unsafe {
                webp_allocate_dec_buffer(io.width, io.height, (*params).options, (*params).output)
            };
            if status == VP8StatusCode::Vp8StatusOk {
                // Decode
                if unsafe { vp8l_decode_image(dec) } == 0 {
                    status = unsafe { (*dec).status };
                }
            }
        }
        unsafe { VP8LDelete(dec) };
    }

    if status != VP8StatusCode::Vp8StatusOk {
        unsafe { WebPFreeDecBuffer((*params).output) };
    } else {
        if unsafe { !(*params).options.is_null() && (*(*params).options).flip != 0 } {
            // This restores the original stride values if options->flip was used
            // during the call to webp_allocate_dec_buffer above.
            status = unsafe { webp_flip_buffer((*params).output) };
        }
    }
    return status;
}

/// Helpers
#[must_use]
fn decode_into_rgba_buffer(
    colorspace: WebpCspMode,
    data: *const u8,
    data_size: size_t,
    rgba: *mut u8,
    stride: c_int,
    size: size_t,
) -> *mut u8 {
    let mut params = MaybeUninit::<WebPDecParams>::uninit();
    let mut buf = MaybeUninit::<WebPDecBuffer>::uninit();
    if rgba.is_null() || webp_init_dec_buffer(buf.as_mut_ptr()) == 0 {
        return ptr::null_mut();
    }
    unsafe { webp_reset_dec_params(params.as_mut_ptr()) };

    let mut params = unsafe { params.assume_init() };
    let mut buf = unsafe { buf.assume_init() };
    params.output = &mut buf as *mut WebPDecBuffer;

    buf.colorspace = colorspace;
    buf.u.rgba.rgba = rgba;
    buf.u.rgba.stride = stride;
    buf.u.rgba.size = size;
    buf.is_external_memory = 1;
    if unsafe { decode_into(data, data_size, &mut params as *mut WebPDecParams) }
        != VP8StatusCode::Vp8StatusOk
    {
        return ptr::null_mut();
    }
    rgba
}

/// These five functions (WebPDecodeRGBInto, WebPDecodeRGBAInto,
/// WebPDecodeARGBInto, WebPDecodeBGRInto, WebPDecodeBGRAInto) are variants of
/// WebPDecodeRGB(), WebPDecodeRGBA(), WebPDecodeARGB(), WebPDecodeBGR(), and
/// WebPDecodeBGRA() that decode the image directly into a pre-allocated buffer
/// 'output'. The maximum storage available in this buffer is indicated by
/// 'size'. If this storage is not sufficient (or an error occurred), NULL is
/// returned. Otherwise, output is returned, for convenience.
/// The parameter 'stride' specifies the distance (in bytes) between scanlines.
/// Hence, size is expected to be at least stride x picture-height. A negative
/// stride can be used to flip the image vertically. In this case, 'output'
/// should point to the start of the last row of the allocated buffer, and
/// 'size' should be at least abs(stride) x picture-height.
///
/// For the RGB and BGR variants (WebPDecodeRGBInto and WebPDecodeBGRInto),
/// transparency information, if present, will be dropped and ignored.
#[must_use]
#[unsafe(export_name = prefix!(WebPDecodeRGBInto))]
pub unsafe extern "C" fn WebPDecodeRGBInto(
    data: *const u8,
    data_size: size_t,
    output: *mut u8,
    size: size_t,
    stride: c_int,
) -> *mut u8 {
    decode_into_rgba_buffer(WebpCspMode::MODE_RGB, data, data_size, output, stride, size)
}

/// Variant of WebPDecodeRGBA() that decodes directly into pre-allocated buffer 'output'.
/// See WebPDecodeRGBInto() for parameter details.
#[must_use]
#[unsafe(export_name = prefix!(WebPDecodeRGBAInto))]
pub unsafe extern "C" fn WebPDecodeRGBAInto(
    data: *const u8,
    data_size: size_t,
    output: *mut u8,
    size: size_t,
    stride: c_int,
) -> *mut u8 {
    decode_into_rgba_buffer(WebpCspMode::MODE_RGBA, data, data_size, output, stride, size)
}

/// Variant of WebPDecodeARGB() that decodes directly into pre-allocated buffer 'output'.
/// See WebPDecodeRGBInto() for parameter details.
#[must_use]
#[unsafe(export_name = prefix!(WebPDecodeARGBInto))]
pub unsafe extern "C" fn WebPDecodeARGBInto(
    data: *const u8,
    data_size: size_t,
    output: *mut u8,
    size: size_t,
    stride: c_int,
) -> *mut u8 {
    decode_into_rgba_buffer(WebpCspMode::MODE_ARGB, data, data_size, output, stride, size)
}

/// Variant of WebPDecodeBGR() that decodes directly into pre-allocated buffer 'output'.
/// Transparency information, if present, is dropped and ignored.
/// See WebPDecodeRGBInto() for parameter details.
#[must_use]
#[unsafe(export_name = prefix!(WebPDecodeBGRInto))]
pub unsafe extern "C" fn WebPDecodeBGRInto(
    data: *const u8,
    data_size: size_t,
    output: *mut u8,
    size: size_t,
    stride: c_int,
) -> *mut u8 {
    decode_into_rgba_buffer(WebpCspMode::MODE_BGR, data, data_size, output, stride, size)
}

/// Variant of WebPDecodeBGRA() that decodes directly into pre-allocated buffer 'output'.
/// See WebPDecodeRGBInto() for parameter details.
#[must_use]
#[unsafe(export_name = prefix!(WebPDecodeBGRAInto))]
pub unsafe extern "C" fn WebPDecodeBGRAInto(
    data: *const u8,
    data_size: size_t,
    output: *mut u8,
    size: size_t,
    stride: c_int,
) -> *mut u8 {
    decode_into_rgba_buffer(WebpCspMode::MODE_BGRA, data, data_size, output, stride, size)
}

/// WebPDecodeYUVInto() is a variant of WebPDecodeYUV() that operates directly
/// into pre-allocated luma/chroma plane buffers. This function requires the
/// strides to be passed: one for the luma plane and one for each of the
/// chroma ones. The size of each plane buffer is passed as 'luma_size',
/// 'u_size' and 'v_size' respectively.
/// Pointer to the luma plane ('*luma') is returned or NULL if an error occurred
/// during decoding (or because some buffers were found to be too small).
/// Strides can be negative to flip the planes vertically. In this case, the
/// pointers ('luma', 'u', 'v') should point to the start of the last row of
/// the respective buffers. The sizes should be at least abs(luma_stride) x
/// height for the luma plane, and abs(u_stride) x ((height + 1) / 2) and
/// abs(v_stride) x ((height + 1) / 2) for the chroma planes.
#[must_use]
#[unsafe(export_name = prefix!(WebPDecodeYUVInto))]
pub unsafe extern "C" fn WebPDecodeYUVInto(
    data: *const u8,
    data_size: size_t,
    luma: *mut u8,
    luma_size: size_t,
    luma_stride: c_int,
    u: *mut u8,
    u_size: size_t,
    u_stride: c_int,
    v: *mut u8,
    v_size: size_t,
    v_stride: c_int,
) -> *mut u8 {
    let mut params = MaybeUninit::<WebPDecParams>::uninit();
    let mut output = MaybeUninit::<WebPDecBuffer>::uninit();
    if luma.is_null() || webp_init_dec_buffer(output.as_mut_ptr()) == 0 {
        return ptr::null_mut();
    }
    unsafe { webp_reset_dec_params(params.as_mut_ptr()) };

    let mut params = unsafe { params.assume_init() };
    let mut output = unsafe { output.assume_init() };
    params.output = &mut output as *mut WebPDecBuffer;

    output.colorspace = WebpCspMode::MODE_YUV;
    unsafe {
        output.u.yuva.y = luma;
        output.u.yuva.y_stride = luma_stride;
        output.u.yuva.y_size = luma_size;
        output.u.yuva.u = u;
        output.u.yuva.u_stride = u_stride;
        output.u.yuva.u_size = u_size;
        output.u.yuva.v = v;
        output.u.yuva.v_stride = v_stride;
        output.u.yuva.v_size = v_size;
    }
    output.is_external_memory = 1;
    if unsafe { decode_into(data, data_size, &mut params as *mut WebPDecParams) }
        != VP8StatusCode::Vp8StatusOk
    {
        return ptr::null_mut();
    }
    luma
}

//------------------------------------------------------------------------------

#[must_use]
unsafe fn decode(
    mode: WebpCspMode,
    data: *const u8,
    data_size: size_t,
    width: *mut c_int,
    height: *mut c_int,
    keep_info: *mut WebPDecBuffer,
) -> *mut u8 {
    unsafe {
        let mut params = MaybeUninit::<WebPDecParams>::uninit();
        let mut output = MaybeUninit::<WebPDecBuffer>::uninit();

        if webp_init_dec_buffer(output.as_mut_ptr()) == 0 {
            return ptr::null_mut();
        }
        webp_reset_dec_params(params.as_mut_ptr());

        let mut params = params.assume_init();
        let mut output = output.assume_init();
        params.output = &mut output as *mut WebPDecBuffer;
        output.colorspace = mode;

        // Retrieve (and report back) the required dimensions from bitstream.
        if WebPGetInfo(data, data_size, &mut output.width, &mut output.height) == 0 {
            return ptr::null_mut();
        }
        if !width.is_null() {
            *width = output.width;
        }
        if !height.is_null() {
            *height = output.height;
        }

        // Decode
        if decode_into(data, data_size, &mut params as *mut WebPDecParams)
            != VP8StatusCode::Vp8StatusOk
        {
            return ptr::null_mut();
        }
        if !keep_info.is_null() {
            // keep track of the side-info
            webp_copy_dec_buffer(&output, keep_info);
        }
        // return decoded samples (don't clear 'output'!)
        if webp_is_rgb_mode(mode) {
            output.u.rgba.rgba
        } else {
            output.u.yuva.y
        }
    }
}

/// Same as WebPDecodeRGBA, but returning R, G, B, R, G, B... ordered data.
/// If the bitstream contains transparency, it is ignored.
#[must_use]
#[unsafe(export_name = prefix!(WebPDecodeRGB))]
pub unsafe extern "C" fn WebPDecodeRGB(
    data: *const u8,
    data_size: size_t,
    width: *mut c_int,
    height: *mut c_int,
) -> *mut u8 {
    unsafe { decode(WebpCspMode::MODE_RGB, data, data_size, width, height, ptr::null_mut()) }
}

/// Decodes WebP images pointed to by 'data' and returns RGBA samples, along
/// with the dimensions in *width and *height. The ordering of samples in
/// memory is R, G, B, A, R, G, B, A... in scan order (endian-independent).
/// The returned pointer should be deleted calling WebPFree().
/// Returns NULL in case of error.
#[must_use]
#[unsafe(export_name = prefix!(WebPDecodeRGBA))]
pub unsafe extern "C" fn WebPDecodeRGBA(
    data: *const u8,
    data_size: size_t,
    width: *mut c_int,
    height: *mut c_int,
) -> *mut u8 {
    unsafe { decode(WebpCspMode::MODE_RGBA, data, data_size, width, height, ptr::null_mut()) }
}

/// Same as WebPDecodeRGBA, but returning A, R, G, B, A, R, G, B... ordered data.
#[must_use]
#[unsafe(export_name = prefix!(WebPDecodeARGB))]
pub unsafe extern "C" fn WebPDecodeARGB(
    data: *const u8,
    data_size: size_t,
    width: *mut c_int,
    height: *mut c_int,
) -> *mut u8 {
    unsafe { decode(WebpCspMode::MODE_ARGB, data, data_size, width, height, ptr::null_mut()) }
}

/// Same as WebPDecodeRGB, but returning B, G, R, B, G, R... ordered data.
#[must_use]
#[unsafe(export_name = prefix!(WebPDecodeBGR))]
pub unsafe extern "C" fn WebPDecodeBGR(
    data: *const u8,
    data_size: size_t,
    width: *mut c_int,
    height: *mut c_int,
) -> *mut u8 {
    unsafe { decode(WebpCspMode::MODE_BGR, data, data_size, width, height, ptr::null_mut()) }
}

/// Same as WebPDecodeRGBA, but returning B, G, R, A, B, G, R, A... ordered data.
#[must_use]
#[unsafe(export_name = prefix!(WebPDecodeBGRA))]
pub unsafe extern "C" fn WebPDecodeBGRA(
    data: *const u8,
    data_size: size_t,
    width: *mut c_int,
    height: *mut c_int,
) -> *mut u8 {
    unsafe { decode(WebpCspMode::MODE_BGRA, data, data_size, width, height, ptr::null_mut()) }
}

/// Decode WebP images pointed to by 'data' to Y'UV format(*). The pointer
/// returned is the Y samples buffer. Upon return, *u and *v will point to
/// the U and V chroma data. These U and V buffers need NOT be passed to
/// WebPFree(), unlike the returned Y luma one. The dimension of the U and V
/// planes are both (*width + 1) / 2 and (*height + 1) / 2.
/// Upon return, the Y buffer has a stride returned as '*stride', while U and V
/// have a common stride returned as '*uv_stride'.
/// 'width' and 'height' may be NULL, the other pointers must not be.
/// Returns NULL in case of error.
/// (*) Also named Y'CbCr. See: https://en.wikipedia.org/wiki/YCbCr
#[must_use]
#[unsafe(export_name = prefix!(WebPDecodeYUV))]
pub unsafe extern "C" fn WebPDecodeYUV(
    data: *const u8,
    data_size: size_t,
    width: *mut c_int,
    height: *mut c_int,
    u: *mut *mut u8,
    v: *mut *mut u8,
    stride: *mut c_int,
    uv_stride: *mut c_int,
) -> *mut u8 {
    // data, width and height are checked by Decode().
    if u.is_null() || v.is_null() || stride.is_null() || uv_stride.is_null() {
        return ptr::null_mut();
    }

    let mut output = WebPDecBuffer::default(); // only to preserve the side-infos
    let out = unsafe { decode(WebpCspMode::MODE_YUV, data, data_size, width, height, &mut output) };

    if !out.is_null() {
        let buf = unsafe { &output.u.yuva };
        unsafe {
            *u = buf.u;
            *v = buf.v;
            *stride = buf.y_stride;
            *uv_stride = buf.u_stride;
        }
        debug_assert!(buf.u_stride == buf.v_stride);
    }
    out
}

fn default_features(features: &mut WebPBitstreamFeatures) {
    *features = WebPBitstreamFeatures::default();
}

/// # Safety
///
/// If both `data` and `features` are non-null, the caller must ensure that:
/// - `features` is properly aligned for [`WebPBitstreamFeatures`], valid for
///   writes of `size_of::<WebPBitstreamFeatures>()` bytes within a single live
///   allocation, and exclusively accessed (disjoint from `data`) for the
///   duration of this call.
/// - If `RIFF_HEADER_SIZE <= data_size <= isize::MAX as usize`, `data` points
///   to `data_size` consecutive initialized bytes within a single live
///   allocation that are not mutated for the duration of this call.
unsafe fn get_features(
    data: *const u8,
    data_size: size_t,
    features: *mut WebPBitstreamFeatures,
) -> VP8StatusCode {
    if features.is_null() || data.is_null() {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }
    let mut out = WebPBitstreamFeatures::default();
    default_features(&mut out);
    if data_size < RIFF_HEADER_SIZE {
        // SAFETY: `features` is non-null (checked above) and, per `# Safety`, is
        // aligned, valid for writes of `WebPBitstreamFeatures`, and exclusively
        // accessed during this call; `ptr::write` does not read an uninitialized destination.
        unsafe { ptr::write(features, out) };
        return VP8StatusCode::Vp8StatusNotEnoughData;
    }
    if data_size > isize::MAX as usize {
        // SAFETY: Same alignment, write-validity, and exclusivity preconditions on `features`.
        unsafe { ptr::write(features, out) };
        return VP8StatusCode::Vp8StatusInvalidParam;
    }
    // SAFETY: `data` is non-null and `RIFF_HEADER_SIZE <= data_size <= isize::MAX as usize`
    // (checked above), `u8` has alignment 1, and per `# Safety`, `data` points
    // to `data_size` consecutive initialized bytes within one live allocation
    // disjoint from `*features` and unmutated during this call.
    let input = unsafe { slice::from_raw_parts(data, data_size) };

    // Only parse enough of the data to retrieve the features.
    let status = parse_headers_internal(
        input,
        false,
        Some(&mut out.width),
        Some(&mut out.height),
        Some(&mut out.has_alpha),
        Some(&mut out.has_animation),
        Some(&mut out.format),
        None,
    );
    // SAFETY: `features` is non-null (checked above) and, per `# Safety`, is
    // aligned, valid for writes of `WebPBitstreamFeatures`, and exclusively
    // accessed during this call; `ptr::write` does not read an uninitialized destination.
    unsafe { ptr::write(features, out) };
    status
}

//------------------------------------------------------------------------------
// WebPGetInfo()

/// Retrieve basic header information: width, height.
/// This function will also validate the header, returning true on success,
/// false otherwise. '*width' and '*height' are only valid on successful return.
/// Pointers 'width' and 'height' can be passed NULL if deemed irrelevant.
/// Note: The following chunk sequences (before the raw VP8/VP8L data) are
/// considered valid by this function:
/// RIFF + VP8(L)
/// RIFF + VP8X + (optional chunks) + VP8(L)
/// ALPH + VP8 <-- Not a valid WebP format: only allowed for internal purpose.
/// VP8(L)     <-- Not a valid WebP format: only allowed for internal purpose.
///
/// # Safety
///
/// - If `data` is non-null and `RIFF_HEADER_SIZE <= data_size <= isize::MAX as usize`,
///   `data` must point to `data_size` consecutive initialized bytes within one
///   live allocation not mutated during this call.
/// - If `width` or `height` is non-null, it must be properly aligned for `c_int`,
///   valid for writes, and exclusively accessed during this call (disjoint from
///   each other and from `data`).
#[must_use]
#[unsafe(export_name = prefix!(WebPGetInfo))]
pub unsafe extern "C" fn WebPGetInfo(
    data: *const u8,
    data_size: size_t,
    width: *mut c_int,
    height: *mut c_int,
) -> c_int {
    let mut features = WebPBitstreamFeatures::default();

    // SAFETY: `features` is a distinct aligned writable stack local, and `data`
    // and `data_size` satisfy `get_features`'s preconditions per `# Safety`.
    if unsafe { get_features(data, data_size, &mut features) } != VP8StatusCode::Vp8StatusOk {
        return 0;
    }

    if !width.is_null() {
        // SAFETY: `width` is non-null (checked above) and, per `# Safety`, is
        // aligned, valid for writes, and exclusively accessed during this call.
        unsafe { ptr::write(width, features.width) };
    }
    if !height.is_null() {
        // SAFETY: `height` is non-null (checked above) and, per `# Safety`, is
        // aligned, valid for writes, and exclusively accessed during this call.
        unsafe { ptr::write(height, features.height) };
    }

    1
}

//------------------------------------------------------------------------------
// Advance decoding API

/// Internal, version-checked, entry point
///
/// # Safety
///
/// If `config` is non-null, the caller must ensure that `config` is properly
/// aligned for [`WebPDecoderConfig`], valid for reads and writes of
/// `size_of::<WebPDecoderConfig>()` bytes within a single live allocation, and
/// exclusively accessed (no aliasing reads or writes) for the duration of this
/// call.
#[must_use]
#[unsafe(export_name = prefix!(WebPInitDecoderConfigInternal))]
pub unsafe extern "C" fn WebPInitDecoderConfigInternal(
    config: *mut WebPDecoderConfig,
    version: c_int,
) -> c_int {
    unsafe {
        if webp_abi_is_incompatible(version, WEBP_DECODER_ABI_VERSION) {
            return 0; // version mismatch
        }
        if config.is_null() {
            return 0;
        }
        // SAFETY: `config` is non-null (checked above) and by `WebPInitDecoderConfigInternal`'s
        // `# Safety` contract it is valid for writes and aligned; `ptr::write` doesn't read or
        // drop the old (possibly uninitialized) value.
        ptr::write(config, WebPDecoderConfig::default());
        // SAFETY: `config` is non-null and initialized above, and by
        // `WebPInitDecoderConfigInternal`'s `# Safety` contract it is properly aligned, valid
        // for reads and writes, and exclusively accessed, so `&mut (*config).input` is valid
        // and exclusive.
        default_features(&mut (*config).input);
        if webp_init_dec_buffer(&raw mut (*config).output) == 0 {
            return 0;
        }
        1
    }
}

fn webp_check_crop_dimensions_basic(x: c_int, y: c_int, w: c_int, h: c_int) -> bool {
    !(x < 0 || y < 0 || w <= 0 || h <= 0)
}

/// Returns true if 'config' is non-NULL and all configuration parameters are
/// within their valid ranges.
#[must_use]
#[unsafe(export_name = prefix!(WebPValidateDecoderConfig))]
pub unsafe extern "C" fn WebPValidateDecoderConfig(config: *const WebPDecoderConfig) -> c_int {
    unsafe {
        if config.is_null() {
            return 0;
        }
        if is_valid_colorspace((*config).output.colorspace as c_int) == 0 {
            return 0;
        }

        let options = &raw const (*config).options;
        // bypass_filtering, no_fancy_upsampling, use_cropping, use_scaling,
        // use_threads, flip can be any integer and are interpreted as boolean.

        // Check for cropping.
        if (*options).use_cropping != 0
            && !webp_check_crop_dimensions_basic(
                (*options).crop_left,
                (*options).crop_top,
                (*options).crop_width,
                (*options).crop_height,
            )
        {
            return 0;
        }
        // Check for scaling.
        if (*options).use_scaling != 0
            && ((*options).scaled_width < 0
                || (*options).scaled_height < 0
                || ((*options).scaled_width == 0 && (*options).scaled_height == 0))
        {
            return 0;
        }

        // In case the WebPBitstreamFeatures has been filled in, check further.
        if (*config).input.width > 0 || (*config).input.height > 0 {
            let mut width = (*config).input.width;
            let mut height = (*config).input.height;
            let mut scaled_width = (*options).scaled_width;
            let mut scaled_height = (*options).scaled_height;
            if (*options).use_cropping != 0 {
                if WebPCheckCropDimensions(
                    width,
                    height,
                    (*options).crop_left,
                    (*options).crop_top,
                    (*options).crop_width,
                    (*options).crop_height,
                ) == 0
                {
                    return 0;
                }
                width = (*options).crop_width;
                height = (*options).crop_height;
            }
            if (*options).use_scaling != 0
                && WebPRescalerGetScaledDimensions(
                    width,
                    height,
                    &mut scaled_width,
                    &mut scaled_height,
                ) == 0
            {
                return 0;
            }
        }

        // Check for dithering.
        if (*options).dithering_strength < 0
            || (*options).dithering_strength > 100
            || (*options).alpha_dithering_strength < 0
            || (*options).alpha_dithering_strength > 100
        {
            return 0;
        }

        1
    }
}

/// Internal, version-checked, entry point.
///
/// Returns `Vp8StatusInvalidParam` when `version` is incompatible, `data` or
/// `features` is null, or `data_size > isize::MAX as usize` (an intentional
/// Rust safety divergence from C required for `slice::from_raw_parts`).
///
/// # Safety
///
/// When `version` is ABI-compatible with `WEBP_DECODER_ABI_VERSION` (i.e.
/// `(version >> 8) == (WEBP_DECODER_ABI_VERSION >> 8)`) and both `data` and
/// `features` are non-null, `features` must be properly aligned, valid for
/// writes of `WebPBitstreamFeatures`, and exclusively accessed during this call;
/// if `RIFF_HEADER_SIZE <= data_size <= isize::MAX as usize`, `data` must point
/// to `data_size` consecutive initialized bytes within one live allocation
/// disjoint from `*features` and unmutated during this call.
#[unsafe(export_name = prefix!(WebPGetFeaturesInternal))]
pub unsafe extern "C" fn WebPGetFeaturesInternal(
    data: *const u8,
    data_size: size_t,
    features: *mut WebPBitstreamFeatures,
    version: c_int,
) -> VP8StatusCode {
    if webp_abi_is_incompatible(version, WEBP_DECODER_ABI_VERSION) {
        return VP8StatusCode::Vp8StatusInvalidParam; // version mismatch
    }
    if features.is_null() {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }
    // SAFETY: Version compatibility and non-null `features` are checked above;
    // the remaining pointer and buffer bounds preconditions hold per `# Safety`.
    unsafe { get_features(data, data_size, features) }
}

/// Non-incremental version. This version decodes the full data at once, taking
/// 'config' into account. Returns decoding status (which should be VP8_STATUS_OK
/// if the decoding was successful). Note that 'config' cannot be NULL.
#[unsafe(export_name = prefix!(WebPDecode))]
pub unsafe extern "C" fn WebPDecode(
    data: *const u8,
    data_size: size_t,
    config: *mut WebPDecoderConfig,
) -> VP8StatusCode {
    unsafe {
        let mut params = WebPDecParams::default();
        if config.is_null() {
            return VP8StatusCode::Vp8StatusInvalidParam;
        }

        // SAFETY: `config` is non-null (checked above); `data`, `data_size`, and
        // `(*config).input` satisfy `get_features`'s preconditions per `WebPDecode`'s
        // C API contract.
        let mut status = get_features(data, data_size, &raw mut (*config).input);
        if status != VP8StatusCode::Vp8StatusOk {
            if status == VP8StatusCode::Vp8StatusNotEnoughData {
                return VP8StatusCode::Vp8StatusBitstreamError; // Not-enough-data treated as error.
            }
            return status;
        }
        webp_reset_dec_params(&mut params);
        params.options = &raw mut (*config).options;
        params.output = &raw mut (*config).output;

        if webp_avoid_slow_memory(params.output, &raw const (*config).input) != 0 {
            // decoding to slow memory: use a temporary in-mem buffer to decode into.
            let mut in_mem_buffer = WebPDecBuffer::default();
            if webp_init_dec_buffer(&mut in_mem_buffer) == 0 {
                return VP8StatusCode::Vp8StatusInvalidParam;
            }
            in_mem_buffer.colorspace = (*config).output.colorspace;
            in_mem_buffer.width = (*config).input.width;
            in_mem_buffer.height = (*config).input.height;
            params.output = &mut in_mem_buffer;
            status = decode_into(data, data_size, &mut params);
            if status == VP8StatusCode::Vp8StatusOk {
                // do the slow-copy
                status = webp_copy_dec_buffer_pixels(&in_mem_buffer, &raw mut (*config).output);
            }
            WebPFreeDecBuffer(&mut in_mem_buffer);
        } else {
            status = decode_into(data, data_size, &mut params);
        }

        status
    }
}

//------------------------------------------------------------------------------
// Cropping and rescaling.

/// Returns true if crop dimensions are within image bounds.
#[must_use]
#[unsafe(export_name = prefix!(WebPCheckCropDimensions))]
pub extern "C" fn WebPCheckCropDimensions(
    image_width: c_int,
    image_height: c_int,
    x: c_int,
    y: c_int,
    w: c_int,
    h: c_int,
) -> c_int {
    if webp_check_crop_dimensions_basic(x, y, w, h)
        && !(x >= image_width
            || w > image_width
            || w > image_width - x
            || y >= image_height
            || h > image_height
            || h > image_height - y)
    {
        1
    } else {
        0
    }
}

/// Setup crop_xxx fields, mb_w and mb_h in io. 'src_colorspace' refers
/// to the *compressed* format, not the output one.
pub unsafe fn webp_io_init_from_options(
    options: *const WebPDecoderOptions,
    io: *mut VP8Io,
    src_colorspace: WebpCspMode,
) -> c_int {
    let io = unsafe { &mut *io };
    let image_width = io.width;
    let image_height = io.height;
    let (mut x, mut y, mut w, mut h) = (0, 0, image_width, image_height);

    // Cropping
    io.use_cropping =
        if !options.is_null() && unsafe { (*options).use_cropping != 0 } { 1 } else { 0 };
    if io.use_cropping != 0 {
        w = unsafe { (*options).crop_width };
        h = unsafe { (*options).crop_height };
        x = unsafe { (*options).crop_left };
        y = unsafe { (*options).crop_top };
        if !webp_is_rgb_mode(src_colorspace) {
            // only snap for YUV420
            x &= !1;
            y &= !1;
        }
        if unsafe { WebPCheckCropDimensions(image_width, image_height, x, y, w, h) } == 0 {
            return 0; // out of frame boundary error
        }
    }
    io.crop_left = x;
    io.crop_top = y;
    io.crop_right = x + w;
    io.crop_bottom = y + h;
    io.mb_w = w;
    io.mb_h = h;

    // Scaling
    io.use_scaling =
        if !options.is_null() && unsafe { (*options).use_scaling != 0 } { 1 } else { 0 };
    if io.use_scaling != 0 {
        let mut scaled_width = unsafe { (*options).scaled_width };
        let mut scaled_height = unsafe { (*options).scaled_height };
        if unsafe { WebPRescalerGetScaledDimensions(w, h, &mut scaled_width, &mut scaled_height) }
            == 0
        {
            return 0;
        }
        io.scaled_width = scaled_width;
        io.scaled_height = scaled_height;
    }

    // Filter
    io.bypass_filtering =
        if !options.is_null() && unsafe { (*options).bypass_filtering != 0 } { 1 } else { 0 };

    // Fancy upsampler
    if cfg!(feature = "fancy_upsampling") {
        io.fancy_upsampling =
            if options.is_null() || unsafe { (*options).no_fancy_upsampling == 0 } { 1 } else { 0 };
    }

    if io.use_scaling != 0 {
        // disable filter (only for large downscaling ratio).
        io.bypass_filtering |= if (io.scaled_width < image_width * 3 / 4)
            && (io.scaled_height < image_height * 3 / 4)
        {
            1
        } else {
            0
        };
        io.fancy_upsampling = 0;
    }
    1
}

//------------------------------------------------------------------------------

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::{
        parse_headers_internal, parse_optional_chunks, parse_vp8_header, webp_parse_headers,
    };
    use crate::dec::{
        vp8_init_io_internal, webp_io_init_from_options, VP8Io, WebPCheckCropDimensions,
        WebPDecode, WebPDecodeARGB, WebPDecodeARGBInto, WebPDecodeBGR, WebPDecodeBGRA,
        WebPDecodeBGRAInto, WebPDecodeBGRInto, WebPDecodeRGB, WebPDecodeRGBA, WebPDecodeRGBAInto,
        WebPDecodeRGBInto, WebPDecodeYUV, WebPDecodeYUVInto, WebPFreeDecBuffer,
        WebPGetDecoderVersion, WebPGetFeaturesInternal, WebPGetInfo, WebPHeaderStructure,
        WebPInitDecoderConfigInternal, WebPValidateDecoderConfig,
    };
    use crate::webp::decode::{
        VP8StatusCode, WebPBitstreamFeatures, WebPDecoderConfig, WebPDecoderOptions, WebpCspMode,
        WEBP_DECODER_ABI_VERSION,
    };
    use googletest::prelude::*;
    use libc::{c_int, c_void};
    use std::mem::MaybeUninit;
    use std::ptr;


    const WEBP_1X1_TRANSPARENT: &'static [u8] = &[
        0x52, 0x49, 0x46, 0x46, 0x1e, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38,
        0x4c, 0x12, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00, 0x01, 0x10, 0x07, 0x12, 0x12, 0x88, 0x88,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];

    const WEBP_1X1_OPAQUE_RED: &'static [u8] = &[
        0x52, 0x49, 0x46, 0x46, 0x1a, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38,
        0x4c, 0x0e, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00, 0x00, 0x10, 0x84, 0x04, 0x85, 0x44, 0x01,
        0x00, 0x00, 0x00, 0x00,
    ];

    const VALID_WEBP_WITH_OPTIONAL_CHUNKS: &'static [u8] = &[
        0x52, 0x49, 0x46, 0x46, 0x40, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42,
        0x50, // RIFF, size 64, WEBP
        0x56, 0x50, 0x38, 0x58, 0x0a, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00,
        0x00, // VP8X, size 10, alpha
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // 1x1 canvas
        0x44, 0x55, 0x4d, 0x4d, 0x04, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03,
        0x04, // DUMM chunk, size 4
        0x41, 0x4c, 0x50, 0x48, 0x01, 0x00, 0x00, 0x00, 0x00,
        0x00, // ALPH, size 1, data, padding
        0x56, 0x50, 0x38, 0x4c, 0x0b, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00,
        0x00, // VP8L, size 11
        0x10, 0x84, 0x04, 0x85, 0x44, 0x01, 0x00, 0x00, // data, padding
    ];

    #[gtest]
    fn test_webp_get_info() -> Result<()> {
        let mut width: c_int = 0;
        let mut height: c_int = 0;
        let result = unsafe {
            WebPGetInfo(
                WEBP_1X1_OPAQUE_RED.as_ptr(),
                WEBP_1X1_OPAQUE_RED.len(),
                &mut width,
                &mut height,
            )
        };
        verify_eq!(result, 1)?;
        verify_eq!(width, 1)?;
        verify_eq!(height, 1)?;
        Ok(())
    }

    #[gtest]
    fn test_webp_get_info_invalid_data() -> Result<()> {
        const INVALID_WEBP_DATA: &'static [u8] = &[0x00; 30];
        let mut width: c_int = 0;
        let mut height: c_int = 0;
        let result = unsafe {
            WebPGetInfo(
                INVALID_WEBP_DATA.as_ptr(),
                INVALID_WEBP_DATA.len(),
                &mut width,
                &mut height,
            )
        };
        verify_eq!(result, 0)?;
        Ok(())
    }

    #[gtest]
    fn test_webp_get_info_truncated_data() -> Result<()> {
        const TRUNCATED_WEBP_DATA: &'static [u8] =
            &[0x52, 0x49, 0x46, 0x46, 0x1a, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42]; // 11 bytes
        let mut width: c_int = 0;
        let mut height: c_int = 0;
        let result = unsafe {
            WebPGetInfo(
                TRUNCATED_WEBP_DATA.as_ptr(),
                TRUNCATED_WEBP_DATA.len(),
                &mut width,
                &mut height,
            )
        };
        verify_eq!(result, 0)?;
        Ok(())
    }

    #[gtest]
    fn test_webp_decode_rgba_into_insufficient_buffer() -> Result<()> {
        let mut output_buffer = [0u8; 3]; // one byte too small
        let output = unsafe {
            WebPDecodeRGBAInto(
                WEBP_1X1_OPAQUE_RED.as_ptr(),
                WEBP_1X1_OPAQUE_RED.len(),
                output_buffer.as_mut_ptr(),
                output_buffer.len(),
                4,
            )
        };
        verify_true!(output.is_null())?;
        Ok(())
    }

    #[gtest]
    fn test_webp_get_features_internal() -> Result<()> {
        let mut features = std::mem::MaybeUninit::<WebPBitstreamFeatures>::uninit();
        let status = unsafe {
            WebPGetFeaturesInternal(
                WEBP_1X1_OPAQUE_RED.as_ptr(),
                WEBP_1X1_OPAQUE_RED.len(),
                features.as_mut_ptr(),
                WEBP_DECODER_ABI_VERSION,
            )
        };
        verify_eq!(status, VP8StatusCode::Vp8StatusOk)?;
        let features = unsafe { features.assume_init() };
        verify_eq!(features.width, 1)?;
        verify_eq!(features.height, 1)?;
        verify_eq!(features.has_alpha, 1)?;
        verify_eq!(features.has_animation, 0)?;
        verify_eq!(features.format, 2)?; // lossless
        Ok(())
    }

    #[gtest]
    fn test_webp_get_features_internal_invalid_data() -> Result<()> {
        const INVALID_WEBP_DATA: &'static [u8] = &[0x00; 30];
        let mut features = std::mem::MaybeUninit::<WebPBitstreamFeatures>::uninit();
        let status = unsafe {
            WebPGetFeaturesInternal(
                INVALID_WEBP_DATA.as_ptr(),
                INVALID_WEBP_DATA.len(),
                features.as_mut_ptr(),
                WEBP_DECODER_ABI_VERSION,
            )
        };
        verify_that!(status, not(eq(VP8StatusCode::Vp8StatusOk)))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_get_features_internal_truncated_data() -> Result<()> {
        let mut features = std::mem::MaybeUninit::<WebPBitstreamFeatures>::uninit();
        let status = unsafe {
            WebPGetFeaturesInternal(
                WEBP_1X1_OPAQUE_RED.as_ptr(),
                10, // Not enough for header
                features.as_mut_ptr(),
                WEBP_DECODER_ABI_VERSION,
            )
        };
        verify_eq!(status, VP8StatusCode::Vp8StatusNotEnoughData)?;
        Ok(())
    }

    #[gtest]
    fn test_webp_validate_decoder_config() -> Result<()> {
        let mut config = std::mem::MaybeUninit::<WebPDecoderConfig>::uninit();
        unsafe {
            let status =
                WebPInitDecoderConfigInternal(config.as_mut_ptr(), WEBP_DECODER_ABI_VERSION);
            verify_eq!(status, 1)?;
            let mut config = config.assume_init();
            verify_eq!(WebPValidateDecoderConfig(&config), 1)?;

            // Invalid crop
            config.options.use_cropping = 1;
            config.options.crop_width = -1;
            verify_eq!(WebPValidateDecoderConfig(&config), 0)?;
            config.options.crop_width = 10;
            config.options.crop_height = 10;

            // Invalid scale
            config.options.use_scaling = 1;
            config.options.scaled_width = -1;
            verify_eq!(WebPValidateDecoderConfig(&config), 0)?;

            // Both scaled dimensions are 0
            config.options.scaled_width = 0;
            config.options.scaled_height = 0;
            verify_eq!(WebPValidateDecoderConfig(&config), 0)?;
            config.options.scaled_height = 10;
            verify_eq!(WebPValidateDecoderConfig(&config), 1)?;

            // Invalid dithering
            config.options.dithering_strength = -1;
            verify_eq!(WebPValidateDecoderConfig(&config), 0)?;
            config.options.dithering_strength = 101;
            verify_eq!(WebPValidateDecoderConfig(&config), 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_webp_io_init_from_options() -> Result<()> {
        let mut io = MaybeUninit::<VP8Io>::uninit();
        unsafe {
            let status = vp8_init_io_internal(io.as_mut_ptr(), WEBP_DECODER_ABI_VERSION);
            verify_eq!(status, 1)?;
            let mut io = io.assume_init();
            io.width = 100;
            io.height = 100;

            let mut options = MaybeUninit::<WebPDecoderOptions>::zeroed().assume_init();
            options.use_cropping = 1;
            options.crop_left = 10;
            options.crop_top = 20;
            options.crop_width = 30;
            options.crop_height = 40;
            options.use_scaling = 1;
            options.scaled_width = 15;
            options.scaled_height = 20;

            let result = webp_io_init_from_options(&options, &mut io, WebpCspMode::MODE_RGBA);
            verify_eq!(result, 1)?;
            verify_eq!(io.use_cropping, 1)?;
            verify_eq!(io.crop_left, 10)?;
            verify_eq!(io.crop_top, 20)?;
            verify_eq!(io.crop_right, 40)?;
            verify_eq!(io.crop_bottom, 60)?;
            verify_eq!(io.mb_w, 30)?;
            verify_eq!(io.mb_h, 40)?;
            verify_eq!(io.use_scaling, 1)?;
            verify_eq!(io.scaled_width, 15)?;
            verify_eq!(io.scaled_height, 20)?;

            // test invalid crop
            options.crop_width = 100;
            let result = webp_io_init_from_options(&options, &mut io, WebpCspMode::MODE_RGBA);
            verify_eq!(result, 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_parse_riff_errors() -> Result<()> {
        let mut width: c_int = 0;
        let mut height: c_int = 0;

        // Invalid RIFF signature
        const RIFF_BAD_SIGNATURE: &'static [u8] = &[
            0x52, 0x49, 0x46, 0x46, 0x1a, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42,
            0x51, // WEBP -> WEBQ
            0x56, 0x50, 0x38, 0x20, 0x0c, 0x00, 0x00, 0x00, 0x9d, 0x01, 0x2a, 0x01, 0x01, 0x01,
            0x00,
        ];
        verify_that!(
            unsafe {
                WebPGetInfo(
                    RIFF_BAD_SIGNATURE.as_ptr(),
                    RIFF_BAD_SIGNATURE.len(),
                    &mut width,
                    &mut height,
                )
            },
            eq(0)
        )?;

        // RIFF size too small
        const RIFF_SMALL_SIZE: &'static [u8] = &[
            0x52, 0x49, 0x46, 0x46, 0x04, 0x00, 0x00, 0x00, // Size=4
            0x57, 0x45, 0x42, 0x50,
        ];
        verify_that!(
            unsafe {
                WebPGetInfo(
                    RIFF_SMALL_SIZE.as_ptr(),
                    RIFF_SMALL_SIZE.len(),
                    &mut width,
                    &mut height,
                )
            },
            eq(0)
        )?;
        Ok(())
    }

    #[gtest]
    fn test_webp_decode_yuv_null_params() -> Result<()> {
        let mut width: c_int = 0;
        let mut height: c_int = 0;
        let mut u: *mut u8 = ptr::null_mut();
        let mut v: *mut u8 = ptr::null_mut();
        let mut stride: c_int = 0;

        let output = unsafe {
            WebPDecodeYUV(
                WEBP_1X1_OPAQUE_RED.as_ptr(),
                WEBP_1X1_OPAQUE_RED.len(),
                &mut width,
                &mut height,
                &mut u,
                &mut v,
                &mut stride,
                ptr::null_mut(),
            )
        };
        verify_true!(output.is_null())?;
        Ok(())
    }

    #[gtest]
    fn test_webp_init_decoder_config_invalid() -> Result<()> {
        verify_that!(
            unsafe { WebPInitDecoderConfigInternal(ptr::null_mut(), WEBP_DECODER_ABI_VERSION) },
            eq(0)
        )?;
        let mut config = MaybeUninit::<WebPDecoderConfig>::uninit();
        verify_eq!(unsafe { WebPInitDecoderConfigInternal(config.as_mut_ptr(), 0x0100) }, 0)?;
        Ok(())
    }

    #[gtest]
    fn test_webp_get_features_invalid() -> Result<()> {
        verify_that!(
            unsafe {
                WebPGetFeaturesInternal(
                    WEBP_1X1_OPAQUE_RED.as_ptr(),
                    WEBP_1X1_OPAQUE_RED.len(),
                    ptr::null_mut(),
                    WEBP_DECODER_ABI_VERSION,
                )
            },
            eq(VP8StatusCode::Vp8StatusInvalidParam)
        )?;
        Ok(())
    }

    #[gtest]
    fn test_webp_get_features_internal_version_mismatch() -> Result<()> {
        let mut features = std::mem::MaybeUninit::<WebPBitstreamFeatures>::uninit();
        let status = unsafe {
            WebPGetFeaturesInternal(
                WEBP_1X1_OPAQUE_RED.as_ptr(),
                WEBP_1X1_OPAQUE_RED.len(),
                features.as_mut_ptr(),
                0x0100, // Mismatched version
            )
        };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusInvalidParam))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_decode_invalid_config() -> Result<()> {
        let status = unsafe {
            WebPDecode(WEBP_1X1_OPAQUE_RED.as_ptr(), WEBP_1X1_OPAQUE_RED.len(), ptr::null_mut())
        };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusInvalidParam))?;
        Ok(())
    }

    #[gtest]
    fn test_webp_validate_decoder_config_more() -> Result<()> {
        let mut config = MaybeUninit::<WebPDecoderConfig>::uninit();
        unsafe {
            let status =
                WebPInitDecoderConfigInternal(config.as_mut_ptr(), WEBP_DECODER_ABI_VERSION);
            verify_eq!(status, 1)?;
            let mut config = config.assume_init();

            config.input.width = 100;
            config.input.height = 100;
            config.options.use_cropping = 1;
            config.options.crop_left = 10;
            config.options.crop_top = 10;
            config.options.crop_width = 110; // invalid
            config.options.crop_height = 10;
            verify_eq!(WebPValidateDecoderConfig(&config), 0)?;
            config.options.crop_width = 10;

            config.options.use_scaling = 1;
            config.options.scaled_width = 0;
            config.options.scaled_height = 0; // invalid
            verify_eq!(WebPValidateDecoderConfig(&config), 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_parse_vp8x_errors() -> Result<()> {
        let mut width: c_int = 0;
        let mut height: c_int = 0;

        // Truncated VP8X chunk
        const VP8X_TRUNCATED: &'static [u8] = &[
            0x52, 0x49, 0x46, 0x46, 0x1a, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x58, 0x0a, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, // Missing canvas size
        ];
        verify_that!(
            unsafe {
                WebPGetInfo(VP8X_TRUNCATED.as_ptr(), VP8X_TRUNCATED.len(), &mut width, &mut height)
            },
            eq(0)
        )?;

        // Wrong VP8X chunk size
        const VP8X_WRONG_SIZE: &'static [u8] = &[
            0x52, 0x49, 0x46, 0x46, 0x1a, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x58, 0x0b, 0x00, 0x00, 0x00, // Size=11, should be 10
            0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        verify_that!(
            unsafe {
                WebPGetInfo(
                    VP8X_WRONG_SIZE.as_ptr(),
                    VP8X_WRONG_SIZE.len(),
                    &mut width,
                    &mut height,
                )
            },
            eq(0)
        )?;
        Ok(())
    }

    #[gtest]
    fn test_webp_check_crop_dimensions() -> Result<()> {
        // Valid cases
        verify_eq!(WebPCheckCropDimensions(100, 100, 0, 0, 10, 10), 1)?;
        verify_eq!(WebPCheckCropDimensions(100, 100, 90, 90, 10, 10), 1)?;
        verify_eq!(WebPCheckCropDimensions(100, 100, 0, 0, 100, 100), 1)?;

        // Invalid cases
        verify_eq!(WebPCheckCropDimensions(100, 100, -1, 0, 10, 10), 0)?;
        verify_eq!(WebPCheckCropDimensions(100, 100, 0, -1, 10, 10), 0)?;
        verify_eq!(WebPCheckCropDimensions(100, 100, 0, 0, 0, 10), 0)?;
        verify_eq!(WebPCheckCropDimensions(100, 100, 0, 0, 10, 0), 0)?;
        verify_eq!(WebPCheckCropDimensions(100, 100, 100, 0, 1, 1), 0)?;
        verify_eq!(WebPCheckCropDimensions(100, 100, 0, 100, 1, 1), 0)?;
        verify_eq!(WebPCheckCropDimensions(100, 100, 95, 0, 10, 10), 0)?;
        verify_eq!(WebPCheckCropDimensions(100, 100, 0, 95, 10, 10), 0)?;
        Ok(())
    }

    #[gtest]
    fn test_parse_optional_chunks_coverage() -> Result<()> {
        let mut width: c_int = 0;
        let mut height: c_int = 0;

        // Valid case with optional chunks
        verify_that!(
            unsafe {
                WebPGetInfo(
                    VALID_WEBP_WITH_OPTIONAL_CHUNKS.as_ptr(),
                    VALID_WEBP_WITH_OPTIONAL_CHUNKS.len(),
                    &mut width,
                    &mut height,
                )
            },
            eq(1)
        )?;
        verify_eq!(width, 1)?;
        verify_eq!(height, 1)?;

        // Truncated optional chunk header
        verify_that!(
            unsafe {
                WebPGetInfo(
                    VALID_WEBP_WITH_OPTIONAL_CHUNKS.as_ptr(),
                    32, // RIFF + VP8X + start of DUMM
                    &mut width,
                    &mut height,
                )
            },
            eq(1)
        )?;

        // Truncated optional chunk payload
        verify_that!(
            unsafe {
                WebPGetInfo(
                    VALID_WEBP_WITH_OPTIONAL_CHUNKS.as_ptr(),
                    38, // RIFF + VP8X + DUMM header but not full payload
                    &mut width,
                    &mut height,
                )
            },
            eq(1)
        )?;

        // RIFF size too small for chunks
        const WEBP_BAD_RIFF_SIZE: &'static [u8] = &[
            0x52, 0x49, 0x46, 0x46, 0x20, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42,
            0x50, // RIFF, size 32
            0x56, 0x50, 0x38, 0x58, 0x0a, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, // VP8X
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x44, 0x55, 0x4d, 0x4d, 0x04, 0x00, 0x00, 0x00,
            0x01, 0x02, 0x03, 0x04, // DUMM
        ];
        verify_that!(
            unsafe {
                WebPGetInfo(
                    WEBP_BAD_RIFF_SIZE.as_ptr(),
                    WEBP_BAD_RIFF_SIZE.len(),
                    &mut width,
                    &mut height,
                )
            },
            eq(0)
        )?;
        Ok(())
    }

    #[gtest]
    fn test_parse_vp8_header_bounds_and_modes() -> Result<()> {
        for short in [&[][..], b"V", b"VP8", b"VP8 ", b"VP8 \x01\x02\x03"] {
            let mut slice = short;
            verify_eq!(
                parse_vp8_header(&mut slice, false, 0).err(),
                Some(VP8StatusCode::Vp8StatusNotEnoughData)
            )?;
            verify_eq!(slice.len(), short.len())?;
        }

        let mut vp8 = &b"VP8 \x04\x00\x00\x00abcd"[..];
        let hdr = parse_vp8_header(&mut vp8, true, 16).or_fail()?;
        verify_eq!(hdr.chunk_size, 4)?;
        verify_false!(hdr.is_lossless)?;
        verify_eq!(vp8, b"abcd")?;

        let mut truncated = &b"VP8L\x05\x00\x00\x00abcd"[..];
        verify_eq!(
            parse_vp8_header(&mut truncated, true, 20).err(),
            Some(VP8StatusCode::Vp8StatusNotEnoughData)
        )?;
        let hdr = parse_vp8_header(&mut truncated, false, 20).or_fail()?;
        verify_eq!(hdr.chunk_size, 5)?;
        verify_true!(hdr.is_lossless)?;

        let mut oversized = &b"VP8 \x05\x00\x00\x00abcde"[..];
        verify_eq!(
            parse_vp8_header(&mut oversized, true, 16).err(),
            Some(VP8StatusCode::Vp8StatusBitstreamError)
        )?;

        let mut raw_vp8l = &[0x2f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00][..];
        let hdr = parse_vp8_header(&mut raw_vp8l, true, 0).or_fail()?;
        verify_eq!(hdr.chunk_size, 8)?;
        verify_true!(hdr.is_lossless)?;
        verify_eq!(raw_vp8l.len(), 8)?;
        Ok(())
    }

    #[gtest]
    fn test_parse_optional_chunks_alpha_edges() -> Result<()> {
        // Zero-length ALPH chunk still reports Some((offset, 0)).
        let empty_alph = b"ALPH\x00\x00\x00\x00VP8 \x04\x00\x00\x00";
        let mut slice = &empty_alph[..];
        verify_eq!(parse_optional_chunks(&mut slice, 0).ok(), Some(Some((8, 0))))?;
        verify_eq!(&slice[..4], b"VP8 ")?;

        // Odd-sized ALPH chunk without its trailing pad byte is incomplete.
        let missing_pad = b"ALPH\x01\x00\x00\x00\xaa";
        let mut slice = &missing_pad[..];
        verify_eq!(
            parse_optional_chunks(&mut slice, 0).err(),
            Some(VP8StatusCode::Vp8StatusNotEnoughData)
        )?;

        // Truncated VP8X stream after an ALPH chunk (with AlphaFlag cleared) leaves has_alpha = 0.
        let mut vp8x_alph_truncated = VALID_WEBP_WITH_OPTIONAL_CHUNKS[..52].to_vec();
        vp8x_alph_truncated[20] = 0x00;
        let (mut w, mut h, mut has_alpha) = (0, 0, -1);
        let status = parse_headers_internal(
            &vp8x_alph_truncated,
            false,
            Some(&mut w),
            Some(&mut h),
            Some(&mut has_alpha),
            None,
            None,
            None,
        );
        verify_eq!(status, VP8StatusCode::Vp8StatusOk)?;
        verify_eq!(w, 1)?;
        verify_eq!(h, 1)?;
        verify_eq!(has_alpha, 0)?;
        Ok(())
    }

    #[gtest]
    fn test_webp_parse_headers_contract() -> Result<()> {
        let mut headers = WebPHeaderStructure {
            data: VALID_WEBP_WITH_OPTIONAL_CHUNKS,
            have_all_data: false,
            ..Default::default()
        };
        // SAFETY: `headers.data` is a valid static byte slice.
        verify_eq!(unsafe { webp_parse_headers(&mut headers) }, VP8StatusCode::Vp8StatusOk)?;
        verify_eq!(headers.riff_size, 64)?;
        verify_eq!(headers.alpha_range, Some(50..51))?;
        verify_eq!(headers.offset, 60)?;
        verify_eq!(headers.compressed_size, 11)?;
        verify_true!(headers.is_lossless)?;

        let mut animated = VALID_WEBP_WITH_OPTIONAL_CHUNKS[..30].to_vec();
        animated[20] = 0x02; // ANIMATION_FLAG
        let mut anim_headers = WebPHeaderStructure {
            data: &animated,
            have_all_data: false,
            ..Default::default()
        };
        // SAFETY: `anim_headers.data` is a valid local slice.
        verify_eq!(
            unsafe { webp_parse_headers(&mut anim_headers) },
            VP8StatusCode::Vp8StatusUnsupportedFeature
        )?;
        Ok(())
    }
}
