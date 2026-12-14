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
use crate::utils::{get_le24, get_le32, WebPRescalerGetScaledDimensions};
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
use libc::{c_int, c_void, memcmp, size_t};
use std::mem::{size_of, MaybeUninit};
use std::ptr;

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

/// Validates the RIFF container (if detected) and skips over it.
/// If a RIFF container is detected, returns:
///     VP8_STATUS_BITSTREAM_ERROR for invalid header,
///     VP8_STATUS_NOT_ENOUGH_DATA for truncated data if have_all_data is true,
/// and VP8_STATUS_OK otherwise.
/// In case there are not enough bytes (partial RIFF container), return 0 for
/// *riff_size. Else return the RIFF size extracted from the header.
///
/// `header` only needs to cover the leading `RIFF_HEADER_SIZE` (12) bytes so callers
/// do not have to form a slice over the entire `data_size` buffer; `data_size` holds
/// the full input length (used for the `have_all_data` truncation check and decremented
/// by `RIFF_HEADER_SIZE` when a RIFF header is consumed).
fn parse_riff(
    header: &[u8; RIFF_HEADER_SIZE],
    data_size: &mut size_t,
    have_all_data: bool,
    riff_size: &mut size_t,
) -> VP8StatusCode {
    *riff_size = 0; // Default: no RIFF present.
    if *data_size >= RIFF_HEADER_SIZE && &header[..TAG_SIZE] == b"RIFF" {
        if &header[8..8 + TAG_SIZE] != b"WEBP" {
            return VP8StatusCode::Vp8StatusBitstreamError; // Wrong image file signature.
        }
        let size = u32::from_le_bytes([
            header[TAG_SIZE],
            header[TAG_SIZE + 1],
            header[TAG_SIZE + 2],
            header[TAG_SIZE + 3],
        ]) as size_t;
        // Check that we have at least one chunk (i.e "WEBP" + "VP8?nnnn").
        if size < TAG_SIZE + CHUNK_HEADER_SIZE {
            return VP8StatusCode::Vp8StatusBitstreamError;
        }
        if size > MAX_CHUNK_PAYLOAD {
            return VP8StatusCode::Vp8StatusBitstreamError;
        }
        if have_all_data && (size > *data_size - CHUNK_HEADER_SIZE) {
            return VP8StatusCode::Vp8StatusNotEnoughData; // Truncated bitstream.
        }
        // We have a RIFF container. Skip it.
        *riff_size = size;
        *data_size -= RIFF_HEADER_SIZE;
    }
    VP8StatusCode::Vp8StatusOk
}

/// Validates the VP8X header and skips over it.
/// Returns VP8_STATUS_BITSTREAM_ERROR for invalid VP8X header,
///         VP8_STATUS_NOT_ENOUGH_DATA in case of insufficient data, and
///         VP8_STATUS_OK otherwise.
/// If a VP8X chunk is found, found_vp8x is set to true and *width_ptr,
/// *height_ptr and *flags_ptr are set to the corresponding values extracted
/// from the VP8X chunk.
unsafe fn parse_vp8x(
    data: *mut *const u8,
    data_size: *mut size_t,
    found_vp8x: *mut c_int,
    width_ptr: *mut c_int,
    height_ptr: *mut c_int,
    flags_ptr: *mut u32,
) -> VP8StatusCode {
    unsafe {
        let vp8x_size = (CHUNK_HEADER_SIZE + VP8X_CHUNK_SIZE) as u32;
        debug_assert!(!data.is_null());
        debug_assert!(!data_size.is_null());
        debug_assert!(!found_vp8x.is_null());

        *found_vp8x = 0;

        if *data_size < CHUNK_HEADER_SIZE {
            return VP8StatusCode::Vp8StatusNotEnoughData; // Insufficient data.
        }

        if memcmp((*data) as *const c_void, c"VP8X".as_ptr() as *const c_void, TAG_SIZE) == 0 {
            let chunk_size = get_le32((*data).add(TAG_SIZE));
            if chunk_size != VP8X_CHUNK_SIZE as u32 {
                return VP8StatusCode::Vp8StatusBitstreamError; // Wrong chunk size.
            }

            // Verify if enough data is available to validate the VP8X chunk.
            if (*data_size < vp8x_size as size_t) {
                return VP8StatusCode::Vp8StatusNotEnoughData; // Insufficient data.
            }
            let flags = get_le32((*data).add(8));
            let width = 1 + get_le24((*data).add(12));
            let height = 1 + get_le24((*data).add(15));
            if (width as u64 * height as u64 >= MAX_IMAGE_AREA as u64) {
                return VP8StatusCode::Vp8StatusBitstreamError; // image is too large
            }

            if !flags_ptr.is_null() {
                *flags_ptr = flags;
            }
            if !width_ptr.is_null() {
                *width_ptr = width;
            }
            if !height_ptr.is_null() {
                *height_ptr = height;
            }
            // Skip over VP8X header bytes.
            *data = (*data).add(vp8x_size as size_t);
            *data_size -= vp8x_size as size_t;
            *found_vp8x = 1;
        }
        VP8StatusCode::Vp8StatusOk
    }
}

/// Skips to the next VP8/VP8L chunk header in the data given the size of the
/// RIFF chunk 'riff_size'.
/// Returns VP8_STATUS_BITSTREAM_ERROR if any invalid chunk size is encountered,
///         VP8_STATUS_NOT_ENOUGH_DATA in case of insufficient data, and
///         VP8_STATUS_OK otherwise.
/// If an alpha chunk is found, *alpha_data and *alpha_size are set
/// appropriately.
unsafe fn parse_optional_chunks(
    data: *mut *const u8,
    data_size: *mut size_t,
    riff_size: size_t,
    alpha_data: *mut *const u8,
    alpha_size: *mut size_t,
) -> VP8StatusCode {
    let mut total_size = (TAG_SIZE +               // "WEBP".
                          CHUNK_HEADER_SIZE +      // "VP8Xnnnn".
                          VP8X_CHUNK_SIZE) as u64; // data.

    debug_assert!(!data.is_null());
    debug_assert!(!data_size.is_null());
    let mut buf = unsafe { *data };
    let mut buf_size = unsafe { *data_size };

    debug_assert!(!alpha_data.is_null());
    debug_assert!(!alpha_size.is_null());
    unsafe {
        *alpha_data = ptr::null();
        *alpha_size = 0;
    }

    loop {
        unsafe {
            *data = buf;
            *data_size = buf_size;
        }

        if buf_size < CHUNK_HEADER_SIZE {
            // Insufficient data.
            return VP8StatusCode::Vp8StatusNotEnoughData;
        }

        let chunk_size = unsafe { get_le32(buf.add(TAG_SIZE)) };
        if chunk_size as usize > MAX_CHUNK_PAYLOAD {
            return VP8StatusCode::Vp8StatusBitstreamError; // Not a valid chunk size.
        }
        // For odd-sized chunk-payload, there's one byte padding at the end.
        let disk_chunk_size = (CHUNK_HEADER_SIZE as u32 + chunk_size + 1) & !1u32;
        total_size += disk_chunk_size as u64;

        // Check that total bytes skipped so far does not exceed riff_size.
        if riff_size > 0 && (total_size > riff_size as u64) {
            return VP8StatusCode::Vp8StatusBitstreamError; // Not a valid chunk size.
        }

        // Start of a (possibly incomplete) VP8/VP8L chunk implies that we have
        // parsed all the optional chunks.
        // Note: This check must occur before the check 'buf_size < disk_chunk_size'
        // below to allow incomplete VP8/VP8L chunks.
        if unsafe {
            memcmp(buf as *const c_void, c"VP8 ".as_ptr() as *const c_void, TAG_SIZE) == 0
                || memcmp(buf as *const c_void, c"VP8L".as_ptr() as *const c_void, TAG_SIZE) == 0
        } {
            return VP8StatusCode::Vp8StatusOk;
        }

        if buf_size < disk_chunk_size as size_t {
            // Insufficient data.
            return VP8StatusCode::Vp8StatusNotEnoughData;
        }

        if unsafe { memcmp(buf as *const c_void, c"ALPH".as_ptr() as *const c_void, TAG_SIZE) == 0 }
        {
            // A valid ALPH header.
            unsafe {
                *alpha_data = buf.add(CHUNK_HEADER_SIZE);
                *alpha_size = chunk_size as size_t;
            }
        }

        // We have a full and valid chunk; skip it.
        buf = unsafe { buf.add(disk_chunk_size as usize) };
        buf_size -= disk_chunk_size as size_t;
    }
}

/// Validates the VP8/VP8L Header ("VP8 nnnn" or "VP8L nnnn") and skips over it.
/// Returns VP8_STATUS_BITSTREAM_ERROR for invalid (chunk larger than
///         riff_size) VP8/VP8L header,
///         VP8_STATUS_NOT_ENOUGH_DATA in case of insufficient data, and
///         VP8_STATUS_OK otherwise.
/// If a VP8/VP8L chunk is found, *chunk_size is set to the total number of bytes
/// extracted from the VP8/VP8L chunk header.
/// The flag '*is_lossless' is set to true in case of VP8L chunk / raw VP8L data.
unsafe fn parse_vp8_header(
    data_ptr: *mut *const u8,
    data_size: *mut size_t,
    have_all_data: bool,
    riff_size: size_t,
    chunk_size: *mut size_t,
    is_lossless: *mut bool,
) -> VP8StatusCode {
    let data = unsafe { *data_ptr };
    let is_vp8 =
        unsafe { memcmp(data as *const c_void, c"VP8 ".as_ptr() as *const c_void, TAG_SIZE) == 0 };
    let is_vp8l =
        unsafe { memcmp(data as *const c_void, c"VP8L".as_ptr() as *const c_void, TAG_SIZE) == 0 };
    let minimal_size = (TAG_SIZE + CHUNK_HEADER_SIZE) as u32; // "WEBP" + "VP8 nnnn" OR "WEBP" +
                                                              // "VP8Lnnnn"

    debug_assert!(!data.is_null());
    debug_assert!(!data_size.is_null());
    debug_assert!(!chunk_size.is_null());
    debug_assert!(!is_lossless.is_null());
    debug_assert!(unsafe { *data_size } >= TAG_SIZE); // what the two memcmp() above need

    if unsafe { *data_size } < CHUNK_HEADER_SIZE {
        return VP8StatusCode::Vp8StatusNotEnoughData; // Insufficient data.
    }

    if is_vp8 || is_vp8l {
        // Bitstream contains VP8/VP8L header.
        let size = unsafe { get_le32(data.add(TAG_SIZE)) };
        if (riff_size >= minimal_size as size_t)
            && (size as size_t > riff_size - minimal_size as size_t)
        {
            return VP8StatusCode::Vp8StatusBitstreamError; // Inconsistent size information.
        }
        if have_all_data && (size as size_t > unsafe { *data_size } - CHUNK_HEADER_SIZE) {
            return VP8StatusCode::Vp8StatusNotEnoughData; // Truncated bitstream.
        }
        // Skip over CHUNK_HEADER_SIZE bytes from VP8/VP8L Header.
        unsafe {
            *chunk_size = size as size_t;
            *data_ptr = (*data_ptr).add(CHUNK_HEADER_SIZE);
            *data_size -= CHUNK_HEADER_SIZE;
            *is_lossless = is_vp8l;
        }
    } else {
        // Raw VP8/VP8L bitstream (no header).
        unsafe {
            *is_lossless = vp8l_check_signature(data, *data_size) != 0;
            *chunk_size = *data_size;
        }
    }

    VP8StatusCode::Vp8StatusOk
}

//------------------------------------------------------------------------------

/// Fetch '*width', '*height', '*has_alpha' and fill out 'headers' based on
/// 'data'. All the output parameters may be NULL. If 'headers' is NULL only the
/// minimal amount will be read to fetch the remaining parameters.
/// If 'headers' is non-NULL this function will attempt to locate both alpha
/// data (with or without a VP8X chunk) and the bitstream chunk (VP8/VP8L).
/// Note: The following chunk sequences (before the raw VP8/VP8L data) are
/// considered valid by this function:
/// RIFF + VP8(L)
/// RIFF + VP8X + (optional chunks) + VP8(L)
/// ALPH + VP8 <-- Not a valid WebP format: only allowed for internal purpose.
/// VP8(L)     <-- Not a valid WebP format: only allowed for internal purpose.
///
/// # Safety
///
/// The caller must ensure that:
/// - If `data` is non-null and `data_size >= RIFF_HEADER_SIZE`, `data` points
///   to `data_size` consecutive readable, initialized bytes within a single
///   live allocation that are not mutated for the duration of this call.
/// - Each non-null output pointer (`width`, `height`, `has_alpha`,
///   `has_animation`, `format`, `headers`) is properly aligned, valid for
///   writes (and reads for `headers`, which must be initialized), within a
///   single live allocation, and non-aliasing with `data` and with each other
///   for the duration of this call.
unsafe fn parse_headers_internal(
    mut data: *const u8,
    mut data_size: size_t,
    width: *mut c_int,
    height: *mut c_int,
    has_alpha: *mut c_int,
    has_animation: *mut c_int,
    format: *mut c_int,
    headers: *mut WebPHeaderStructure<'_>,
) -> VP8StatusCode {
    unsafe {
        let base_data = data;
        let base_size = data_size;
        let mut canvas_width = 0;
        let mut canvas_height = 0;
        let mut image_width = 0;
        let mut image_height = 0;
        let mut found_riff = false;
        let mut found_vp8x = 0;
        let mut animation_present = false;
        let have_all_data = !headers.is_null() && unsafe { (*headers).have_all_data };

        if data.is_null() || data_size < RIFF_HEADER_SIZE {
            return VP8StatusCode::Vp8StatusNotEnoughData;
        }
        let mut riff_size: size_t = 0;
        let mut alpha_data: *const u8 = ptr::null();
        let mut alpha_data_size: size_t = 0;
        let mut compressed_size: size_t = 0;

        // Skip over RIFF header.
        // SAFETY: `data` is non-null and `data_size >= RIFF_HEADER_SIZE` (checked above),
        // `align_of::<[u8; RIFF_HEADER_SIZE]>() == 1`, and by `parse_headers_internal`'s
        // `# Safety` contract `data` points to at least `RIFF_HEADER_SIZE` consecutive
        // readable, initialized bytes within a single live allocation that are not mutated
        // for the lifetime of `header`.
        let header: &[u8; RIFF_HEADER_SIZE] = &*data.cast::<[u8; RIFF_HEADER_SIZE]>();
        let mut status = parse_riff(header, &mut data_size, have_all_data, &mut riff_size);
        if (status != VP8StatusCode::Vp8StatusOk) {
            return status; // Wrong RIFF header / insufficient data.
        }
        found_riff = riff_size > 0;
        if found_riff {
            // SAFETY: `data_size` was `>= RIFF_HEADER_SIZE` above, and `data` points to at
            // least `data_size` bytes within a single live allocation.
            data = data.add(RIFF_HEADER_SIZE);
        }

        // Skip over VP8X.
        {
            let mut flags = 0u32;
            status = parse_vp8x(
                &mut data,
                &mut data_size,
                &mut found_vp8x,
                &mut canvas_width,
                &mut canvas_height,
                &mut flags,
            );
            if status != VP8StatusCode::Vp8StatusOk {
                return status; // Wrong VP8X / insufficient data.
            }
            animation_present = (flags & WebPFeatureFlags::AnimationFlag as u32) != 0;
            if !found_riff && (found_vp8x != 0) {
                // Note: This restriction may be removed in the future, if it becomes
                // necessary to send VP8X chunk to the decoder.
                return VP8StatusCode::Vp8StatusBitstreamError;
            }
            if !has_alpha.is_null() {
                *has_alpha = if (flags & WebPFeatureFlags::AlphaFlag as u32) != 0 { 1 } else { 0 };
            }
            if !has_animation.is_null() {
                *has_animation = c_int::from(animation_present);
            }
            if !format.is_null() {
                *format = 0;
            } // default = undefined

            image_width = canvas_width;
            image_height = canvas_height;
            if (found_vp8x != 0) && animation_present && headers.is_null() {
                status = VP8StatusCode::Vp8StatusOk;
                return return_width_height(
                    status,
                    found_vp8x,
                    headers,
                    has_alpha,
                    !alpha_data.is_null(),
                    image_width,
                    image_height,
                    width,
                    height,
                ); // Just return features from VP8X header.
            }
        }

        if (data_size < TAG_SIZE) {
            status = VP8StatusCode::Vp8StatusNotEnoughData;
            return return_width_height(
                status,
                found_vp8x,
                headers,
                has_alpha,
                !alpha_data.is_null(),
                image_width,
                image_height,
                width,
                height,
            );
        }

        // Skip over optional chunks if data started with "RIFF + VP8X" or "ALPH".
        if (found_riff && found_vp8x != 0)
            || (!found_riff
                && found_vp8x == 0
                && memcmp(data as *const c_void, c"ALPH".as_ptr() as *const c_void, TAG_SIZE) == 0)
        {
            status = parse_optional_chunks(
                &mut data,
                &mut data_size,
                riff_size,
                &mut alpha_data,
                &mut alpha_data_size,
            );
            if status != VP8StatusCode::Vp8StatusOk {
                return return_width_height(
                    status,
                    found_vp8x,
                    headers,
                    has_alpha,
                    !alpha_data.is_null(),
                    image_width,
                    image_height,
                    width,
                    height,
                ); // Invalid chunk size / insufficient data.
            }
        }

        let mut is_lossless = false;
        // Skip over VP8/VP8L header.
        status = parse_vp8_header(
            &mut data,
            &mut data_size,
            have_all_data,
            riff_size,
            &mut compressed_size,
            &mut is_lossless,
        );
        if status != VP8StatusCode::Vp8StatusOk {
            return return_width_height(
                status,
                found_vp8x,
                headers,
                has_alpha,
                !alpha_data.is_null(),
                image_width,
                image_height,
                width,
                height,
            ); // Wrong VP8/VP8L chunk-header / insufficient data.
        }
        if (compressed_size > MAX_CHUNK_PAYLOAD) {
            return VP8StatusCode::Vp8StatusBitstreamError;
        }

        if !format.is_null() && !animation_present {
            *format = if is_lossless { 2 } else { 1 };
        }

        if !is_lossless {
            if (data_size < VP8_FRAME_HEADER_SIZE) {
                status = VP8StatusCode::Vp8StatusNotEnoughData;
                return return_width_height(
                    status,
                    found_vp8x,
                    headers,
                    has_alpha,
                    !alpha_data.is_null(),
                    image_width,
                    image_height,
                    width,
                    height,
                );
            }
            // Validates raw VP8 data.
            if vp8_get_info(
                data,
                data_size,
                compressed_size,
                &mut image_width as *mut c_int,
                &mut image_height as *mut c_int,
            ) == 0
            {
                return VP8StatusCode::Vp8StatusBitstreamError;
            }
        } else {
            if (data_size < VP8L_FRAME_HEADER_SIZE) {
                status = VP8StatusCode::Vp8StatusNotEnoughData;
                return return_width_height(
                    status,
                    found_vp8x,
                    headers,
                    has_alpha,
                    !alpha_data.is_null(),
                    image_width,
                    image_height,
                    width,
                    height,
                );
            }
            // Validates raw VP8L data.
            if vp8l_get_info(
                data,
                data_size,
                &mut image_width as *mut c_int,
                &mut image_height as *mut c_int,
                has_alpha as *mut c_int,
            ) == 0
            {
                return VP8StatusCode::Vp8StatusBitstreamError;
            }
        }
        // Validates image size coherency.
        if found_vp8x != 0 {
            if (canvas_width != image_width || canvas_height != image_height) {
                return VP8StatusCode::Vp8StatusBitstreamError;
            }
        }
        if !headers.is_null() {
            // SAFETY: When `headers` is non-null, the sole caller in this module
            // (`webp_parse_headers`) passes `base_data` and `base_size` from a shared
            // `&[u8]` slice (`headers.data`), so `base_data` is aligned for `u8`
            // (alignment 1) and points to a single allocated object of at most
            // `isize::MAX` readable bytes (non-empty because the early check above
            // requires `base_size >= RIFF_HEADER_SIZE`). The caller-side RIFF skip
            // above and the helpers `parse_vp8x`, `parse_optional_chunks`, and
            // `parse_vp8_header` only advance `data` via `ptr::add` by byte counts
            // checked against and subtracted from `data_size`, so `data` retains `base_data`'s provenance,
            // remains in-bounds or one-past-the-end of that same allocated object, and
            // lies at a byte offset in `0..=base_size` (fitting in `isize` and a
            // multiple of `size_of::<u8>()`).
            let Ok(offset) = usize::try_from(data.offset_from(base_data)) else {
                return VP8StatusCode::Vp8StatusBitstreamError;
            };
            if offset > base_size {
                return VP8StatusCode::Vp8StatusBitstreamError;
            }
            let alpha_range = if alpha_data.is_null() {
                None
            } else {
                // SAFETY: `alpha_data` starts null and is only set non-null inside
                // `parse_optional_chunks` to `buf.add(CHUNK_HEADER_SIZE)` after
                // verifying `buf_size >= disk_chunk_size` (with
                // `disk_chunk_size >= CHUNK_HEADER_SIZE`, computed without `u32`
                // overflow because `chunk_size <= MAX_CHUNK_PAYLOAD`), where `buf` is
                // derived solely by bounded `ptr::add` steps from `base_data`. Under
                // `webp_parse_headers` (the sole caller passing non-null `headers`),
                // `base_data` and `base_size` come from `headers.data: &[u8]` (single
                // allocated object, alignment 1, `base_size <= isize::MAX`), so
                // `alpha_data` and `base_data` share provenance in that same object
                // and their byte distance lies in `0..=base_size`, fitting in `isize`
                // and a multiple of `size_of::<u8>()`.
                let Ok(start) = usize::try_from(alpha_data.offset_from(base_data)) else {
                    return VP8StatusCode::Vp8StatusBitstreamError;
                };
                let Some(end) = start.checked_add(alpha_data_size) else {
                    return VP8StatusCode::Vp8StatusBitstreamError;
                };
                if end > base_size {
                    return VP8StatusCode::Vp8StatusBitstreamError;
                }
                Some(start..end)
            };
            debug_assert!(offset < MAX_CHUNK_PAYLOAD);
            debug_assert!(offset == base_size - data_size);
            *headers = WebPHeaderStructure {
                data: (*headers).data,
                have_all_data: false,
                offset,
                alpha_range,
                compressed_size,
                riff_size,
                is_lossless,
            };
        }
        #[inline(always)]
        unsafe fn return_width_height(
            status: VP8StatusCode,
            found_vp8x: i32,
            headers: *mut WebPHeaderStructure<'_>,
            has_alpha: *mut c_int,
            has_alpha_chunk: bool,
            image_width: c_int,
            image_height: c_int,
            width: *mut c_int,
            height: *mut c_int,
        ) -> VP8StatusCode {
            unsafe {
                if (status == VP8StatusCode::Vp8StatusOk
                    || (status == VP8StatusCode::Vp8StatusNotEnoughData
                        && found_vp8x != 0
                        && headers.is_null()))
                {
                    if !has_alpha.is_null() {
                        // If the data did not contain a VP8X/VP8L chunk the only definitive way
                        // to set this is by looking for alpha data (from an ALPH chunk).
                        *has_alpha |= c_int::from(has_alpha_chunk);
                    }
                    if !width.is_null() {
                        *width = image_width;
                    }
                    if !height.is_null() {
                        *height = image_height;
                    }
                    return VP8StatusCode::Vp8StatusOk;
                } else {
                    return status;
                }
            }
        }

        return_width_height(
            status,
            found_vp8x,
            headers,
            has_alpha,
            !alpha_data.is_null(),
            image_width,
            image_height,
            width,
            height,
        )
    }
}

/// Skips over all valid chunks prior to the first VP8/VP8L frame header.
/// Returns: VP8_STATUS_OK, VP8_STATUS_BITSTREAM_ERROR (invalid header/chunk),
/// VP8_STATUS_NOT_ENOUGH_DATA (partial input) or VP8_STATUS_UNSUPPORTED_FEATURE
/// in the case of non-decodable features (animation for instance).
/// In 'headers', compressed_size, offset, alpha_data, alpha_size, and lossless
/// fields are updated appropriately upon success.
/// # Safety
///
/// `headers.data` is a shared byte slice valid for reads of its full length; this
/// wrapper stays `unsafe` pending full slice conversion and safety verification of
/// `parse_headers_internal`, `vp8_get_info`, `vp8l_get_info`, and
/// `vp8l_check_signature`.
///
/// On returning `VP8StatusCode::Vp8StatusOk`, `headers.offset <= headers.data.len()`,
/// and whenever `headers.alpha_range` is `Some(ref range)`,
/// `range.start <= range.end && range.end <= headers.data.len()`.
pub unsafe fn webp_parse_headers(headers: &mut WebPHeaderStructure<'_>) -> VP8StatusCode {
    unsafe {
        // status is marked volatile as a workaround for a clang-3.8 (aarch64) bug
        // volatile VP8StatusCode status;
        let mut has_animation = 0;
        // fill out headers, ignore width/height/has_alpha.
        let mut status = parse_headers_internal(
            headers.data.as_ptr(),
            headers.data.len(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            &mut has_animation as *mut c_int,
            ptr::null_mut(),
            headers,
        );
        if status == VP8StatusCode::Vp8StatusOk || status == VP8StatusCode::Vp8StatusNotEnoughData {
            // The WebPDemux API + libwebp can be used to decode individual
            // uncomposited frames or the WebPAnimDecoder can be used to fully
            // reconstruct them (see webp/demux.h).
            if has_animation != 0 {
                status = VP8StatusCode::Vp8StatusUnsupportedFeature;
            }
        }
        status
    }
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
/// If `data` is non-null, it must refer to a single live allocation containing
/// `data_size` initialized bytes that are not mutated concurrently for the call.
/// `params` must be non-null, aligned, and point to an initialized `WebPDecParams`
/// exclusively accessible for this call, with `(*params).output` and (when
/// non-null) `(*params).options` valid and disjoint from `data`.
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
/// The caller must ensure that:
/// - If `features` is non-null, it is properly aligned for
///   [`WebPBitstreamFeatures`], valid for reads and writes of
///   `size_of::<WebPBitstreamFeatures>()` bytes within a single live
///   allocation, and exclusively accessed (disjoint from `data`) for the
///   duration of this call.
/// - If `data` is non-null and `data_size >= RIFF_HEADER_SIZE`, `data` points
///   to `data_size` consecutive readable, initialized bytes within a single
///   live allocation that are not mutated for the duration of this call.
unsafe fn get_features(
    data: *const u8,
    data_size: size_t,
    features: *mut WebPBitstreamFeatures,
) -> VP8StatusCode {
    if features.is_null() || data.is_null() {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }
    // SAFETY: `features` is checked non-null above, and by `get_features`'s `# Safety` contract
    // it is properly aligned, valid for reads and writes of `size_of::<WebPBitstreamFeatures>()`
    // bytes within a single live allocation, and exclusively accessed. Initialize it via
    // `ptr::write` before forming `&mut WebPBitstreamFeatures` in case the caller passed
    // uninitialized memory.
    let features = unsafe {
        ptr::write(features, WebPBitstreamFeatures::default());
        &mut *features
    };
    default_features(features);

    // Only parse enough of the data to retrieve the features.
    // SAFETY: `data` is non-null (checked above); by `get_features`'s `# Safety` contract `data`
    // is valid for `data_size` consecutive readable, initialized bytes within a single live
    // allocation and disjoint from `features`, and `features` fields are aligned, initialized,
    // and exclusively borrowed.
    return unsafe {
        parse_headers_internal(
            data,
            data_size,
            &mut features.width,
            &mut features.height,
            &mut features.has_alpha,
            &mut features.has_animation,
            &mut features.format,
            ptr::null_mut(),
        )
    };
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
#[must_use]
#[unsafe(export_name = prefix!(WebPGetInfo))]
pub unsafe extern "C" fn WebPGetInfo(
    data: *const u8,
    data_size: size_t,
    width: *mut c_int,
    height: *mut c_int,
) -> c_int {
    unsafe {
        let mut features = WebPBitstreamFeatures::default();

        if get_features(data, data_size, &mut features) != VP8StatusCode::Vp8StatusOk {
            return 0;
        }

        if !width.is_null() {
            *width = features.width;
        }
        if !height.is_null() {
            *height = features.height;
        }

        1
    }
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

/// Internal, version-checked, entry point
///
/// # Safety
///
/// The caller must ensure that:
/// - If `features` is non-null, it is properly aligned for
///   [`WebPBitstreamFeatures`], valid for reads and writes of
///   `size_of::<WebPBitstreamFeatures>()` bytes within a single live
///   allocation, and exclusively accessed (disjoint from `data`) for the
///   duration of this call.
/// - If `data` is non-null and `data_size >= RIFF_HEADER_SIZE`, `data` points
///   to `data_size` consecutive readable, initialized bytes within a single
///   live allocation that are not mutated for the duration of this call.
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
    // SAFETY: Upheld by `WebPGetFeaturesInternal`'s `# Safety` contract.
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
    use crate::dec::{
        vp8_init_io_internal, webp_io_init_from_options, VP8Io, WebPCheckCropDimensions,
        WebPDecode, WebPDecodeARGB, WebPDecodeARGBInto, WebPDecodeBGR, WebPDecodeBGRA,
        WebPDecodeBGRAInto, WebPDecodeBGRInto, WebPDecodeRGB, WebPDecodeRGBA, WebPDecodeRGBAInto,
        WebPDecodeRGBInto, WebPDecodeYUV, WebPDecodeYUVInto, WebPFreeDecBuffer,
        WebPGetDecoderVersion, WebPGetFeaturesInternal, WebPGetInfo, WebPInitDecoderConfigInternal,
        WebPValidateDecoderConfig,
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
}
