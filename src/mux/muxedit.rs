// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Set and delete APIs for mux.

use crate::dec::vp8l_check_signature;
use crate::mux::{
    chunk_append, chunk_assign_data, chunk_delete, chunk_get_id_from_tag, chunk_get_index_from_tag,
    chunk_get_tag_from_fourcc, chunk_init, chunk_list_delete, chunk_list_disk_size,
    chunk_list_emit, chunk_release, chunk_set_head, is_wpi, kChunks, mux_emit_riff_header,
    mux_get_chunk_list_from_id, mux_has_alpha, mux_image_count, mux_image_delete,
    mux_image_delete_nth, mux_image_disk_size, mux_image_emit, mux_image_finalize,
    mux_image_get_nth, mux_image_init, mux_image_push, mux_image_release, mux_validate, ChunkIndex,
    ChunkIndex::*, WebPChunk, WebPMux, WebPMuxImage, WebPMuxNumChunks,
};
use crate::utils::{get_le24, put_le16, put_le24, put_le32, webp_safe_free, webp_safe_malloc};
use crate::webp::{
    format_constants,
    mux::{
        webp_mux_create, WebPChunkId, WebPChunkId::*, WebPMuxAnimParams, WebPMuxError,
        WebPMuxError::*, WebPMuxFrameInfo, WEBP_MUX_ABI_VERSION,
    },
    mux_types::{self, WebPData, WebPMuxAnimBlend, WebPMuxAnimDispose},
    types::webp_abi_is_incompatible,
};
use libc::{c_char, c_int, c_void, memcmp, size_t};
use std::{mem, ptr};

//------------------------------------------------------------------------------
// Life of a mux object.

fn mux_init(mux: &mut mem::MaybeUninit<WebPMux>) {
    mux.write(WebPMux::default());
}

/// Internal, version-checked, entry point
#[unsafe(export_name = prefix!(WebPNewInternal))]
#[must_use]
pub extern "C" fn WebPNewInternal(version: c_int) -> *mut WebPMux {
    if webp_abi_is_incompatible(version, WEBP_MUX_ABI_VERSION) {
        ptr::null_mut()
    } else {
        let mux = webp_safe_malloc(1, size_of::<WebPMux>()) as *mut WebPMux;
        if !mux.is_null() {
            // SAFETY: `mux` is non-null (checked above), `ALLOC_ALIGN`-aligned
            // (`align_of::<MaxAlign>() >= align_of::<WebPMux>()`), and points to a single live,
            // unaliased allocation of `size_of::<WebPMux>()` bytes valid for reads and writes;
            // `MaybeUninit<WebPMux>` has the same layout and requires no prior initialization.
            let mux_uninit = unsafe { &mut *mux.cast::<mem::MaybeUninit<WebPMux>>() };
            mux_init(mux_uninit);
        }
        mux
    }
}

/// Delete all images in 'wpi_list'.
unsafe fn delete_all_images(wpi_list: *mut *mut WebPMuxImage) {
    unsafe {
        while !(*wpi_list).is_null() {
            *wpi_list = mux_image_delete(*wpi_list);
        }
    }
}

unsafe fn mux_release(mux: *mut WebPMux) {
    unsafe {
        debug_assert!(!mux.is_null());
        delete_all_images(&mut (*mux).images);
        chunk_list_delete(&mut (*mux).vp8x);
        chunk_list_delete(&mut (*mux).iccp);
        chunk_list_delete(&mut (*mux).anim);
        chunk_list_delete(&mut (*mux).exif);
        chunk_list_delete(&mut (*mux).xmp);
        chunk_list_delete(&mut (*mux).unknown);
    }
}

/// Deletes the mux object.
/// Parameters:
///   mux - (in/out) object to be deleted
#[unsafe(export_name = prefix!(WebPMuxDelete))]
pub unsafe extern "C" fn WebPMuxDelete(mux: *mut WebPMux) {
    unsafe {
        if !mux.is_null() {
            mux_release(mux);
            webp_safe_free(mux as *mut c_void);
        }
    }
}

//------------------------------------------------------------------------------
// Helper method(s).

unsafe fn delete_chunks(mut chunk_list: *mut *mut WebPChunk, tag: u32) -> WebPMuxError {
    unsafe {
        let mut err = WebpMuxNotFound;
        debug_assert!(!chunk_list.is_null());
        while !(*chunk_list).is_null() {
            let chunk: *mut WebPChunk = *chunk_list;
            if (*chunk).tag == tag {
                *chunk_list = chunk_delete(chunk);
                err = WebpMuxOk;
            } else {
                chunk_list = &mut (*chunk).next;
            }
        }
        err
    }
}

unsafe fn mux_delete_all_named_data(mux: *mut WebPMux, tag: u32) -> WebPMuxError {
    unsafe {
        let id: WebPChunkId = chunk_get_id_from_tag(tag);
        debug_assert!(!mux.is_null());
        if is_wpi(id) {
            return WebpMuxInvalidArgument;
        }
        delete_chunks(mux_get_chunk_list_from_id(mux, id), tag)
    }
}

unsafe fn mux_set(
    mux: *mut WebPMux,
    tag: u32,
    data: *const WebPData,
    copy_data: c_int,
) -> WebPMuxError {
    unsafe {
        let mut chunk = mem::MaybeUninit::<WebPChunk>::uninit();
        let idx: ChunkIndex = chunk_get_index_from_tag(tag);
        debug_assert!(!mux.is_null());
        if is_wpi(kChunks[idx as usize].id) {
            return WebpMuxInvalidArgument;
        }

        chunk_init(chunk.as_mut_ptr());
        let mut chunk = chunk.assume_init();

        let mut switch_id_list =
            |index: ChunkIndex, list: *mut *mut WebPChunk| -> Option<WebPMuxError> {
                if idx == index {
                    let mut err = chunk_assign_data(&mut chunk, data, copy_data, tag);
                    if err == WebpMuxOk {
                        let mut plist = list;
                        let _ = delete_chunks(plist, tag);
                        err = chunk_append(&mut chunk, &mut plist);
                        if err != WebpMuxOk {
                            chunk_release(&mut chunk);
                        }
                    }
                    return Some(err);
                }
                None
            };

        if let Some(err) = switch_id_list(IdxVp8x, &mut (*mux).vp8x) {
            return err;
        }
        if let Some(err) = switch_id_list(IdxIccp, &mut (*mux).iccp) {
            return err;
        }
        if let Some(err) = switch_id_list(IdxAnim, &mut (*mux).anim) {
            return err;
        }
        if let Some(err) = switch_id_list(IdxExif, &mut (*mux).exif) {
            return err;
        }
        if let Some(err) = switch_id_list(IdxXmp, &mut (*mux).xmp) {
            return err;
        }
        if let Some(err) = switch_id_list(IdxUnknown, &mut (*mux).unknown) {
            return err;
        }
        WebpMuxNotFound
    }
}

/// Create data for frame given image data, offsets and duration.
fn create_frame_data(
    width: c_int,
    height: c_int,
    info: &WebPMuxFrameInfo,
    frame: &mut WebPData,
) -> WebPMuxError {
    let frame_size: size_t = kChunks[IdxAnmf as usize].size as size_t;

    debug_assert!(width > 0 && height > 0 && info.duration >= 0);
    debug_assert!(info.dispose_method as c_int == (info.dispose_method as c_int & 1));
    // Note: assertion on upper bounds is done in put_le24().

    let frame_bytes = webp_safe_malloc(1, frame_size) as *mut u8;
    if frame_bytes.is_null() {
        return WebpMuxMemoryError;
    }

    // SAFETY: `frame_bytes` is a freshly allocated, non-null, exclusively writable buffer of
    // `frame_size` (`ANMF_CHUNK_SIZE == 16`) bytes, so offsets `0..16` (five 3-byte `put_le24`
    // writes at offsets 0, 3, 6, 9, 12 and one byte write at offset 15) are all in bounds.
    unsafe {
        put_le24(frame_bytes.add(0), info.x_offset / 2);
        put_le24(frame_bytes.add(3), info.y_offset / 2);

        put_le24(frame_bytes.add(6), width - 1);
        put_le24(frame_bytes.add(9), height - 1);
        put_le24(frame_bytes.add(12), info.duration);
        *frame_bytes.add(15) =
            (if info.blend_method == WebPMuxAnimBlend::WebpMuxNoBlend { 2 } else { 0 }
                | if info.dispose_method == WebPMuxAnimDispose::WebpMuxDisposeBackground {
                    1
                } else {
                    0
                }) as u8;
    }

    frame.bytes = frame_bytes;
    frame.size = frame_size;
    WebpMuxOk
}

/// Outputs image data given a bitstream. The bitstream can either be a
/// single-image WebP file or raw VP8/VP8L data.
/// Also outputs 'is_lossless' to be true if the given bitstream is lossless.
///
/// # Safety
///
/// The caller must ensure that:
/// - `bitstream.bytes` is non-null and valid for reads of `bitstream.size`
///   initialized `u8` bytes within a single live allocation.
/// - For the duration of this call, `bitstream.bytes[..bitstream.size]` is not
///   concurrently mutated and does not overlap the memory referenced by
///   `image`, `alpha`, or `is_lossless`.
///
/// On `WebpMuxOk`, `image.bytes` (and `alpha.bytes` when non-null) points to a
/// subslice of `bitstream.bytes[..bitstream.size]` of length `image.size`
/// (respectively `alpha.size`), valid for reads while `bitstream.bytes` remains
/// live and unmodified.
unsafe fn get_image_data(
    bitstream: &WebPData,
    image: &mut WebPData,
    alpha: &mut WebPData,
    is_lossless: &mut c_int,
) -> WebPMuxError {
    // SAFETY: `alpha: &mut WebPData` is non-null, aligned, and exclusively
    // writable for `size_of::<WebPData>()` bytes.
    unsafe { mux_types::webp_data_init(alpha) }; // Default: no alpha.
    let is_riff = bitstream.size >= format_constants::TAG_SIZE && {
        // SAFETY: `bitstream.size >= TAG_SIZE` and the caller guarantees
        // `bitstream.bytes[..bitstream.size]` is non-null, initialized, and
        // valid for shared reads within a single live allocation; `c"RIFF"`
        // is a static 5-byte C string.
        let cmp = unsafe {
            memcmp(bitstream.bytes.cast(), c"RIFF".as_ptr().cast(), format_constants::TAG_SIZE)
        };
        cmp == 0
    };
    if !is_riff {
        // It is NOT webp file data. Return input data as is.
        *image = *bitstream;
    } else {
        // It is webp file data. Extract image data from it.
        // SAFETY: The caller guarantees `bitstream.bytes[..bitstream.size]` is
        // non-null, initialized, within a single live allocation, and not
        // concurrently mutated for the duration of this call.
        let mux: *mut WebPMux = unsafe { webp_mux_create(bitstream, 0) };
        if mux.is_null() {
            return WebpMuxBadData;
        }
        // SAFETY: When `webp_mux_create` returns non-null, `mux_validate`
        // guarantees `mux` is aligned, initialized, live, and exclusively owned.
        let wpi: *const WebPMuxImage = unsafe { (*mux).images };
        // SAFETY: `mux_validate` guarantees `wpi` is non-null, aligned,
        // initialized, and live for reads within `mux`.
        let (img_chunk, alpha_chunk) = unsafe { ((*wpi).img, (*wpi).alpha) };
        debug_assert!(!wpi.is_null() && !img_chunk.is_null());
        // SAFETY: `mux_validate` guarantees `img_chunk` is non-null, aligned,
        // initialized, and live for reads within `mux`.
        *image = unsafe { (*img_chunk).data };
        if !alpha_chunk.is_null() {
            // SAFETY: `alpha_chunk` is non-null and `mux_validate` guarantees
            // it is aligned, initialized, and live for reads within `mux`.
            *alpha = unsafe { (*alpha_chunk).data };
        }
        // SAFETY: `mux` was allocated by `webp_mux_create`, is exclusively
        // owned, and is not accessed after this call.
        unsafe { WebPMuxDelete(mux) };
    }
    // SAFETY: Because `copy_data = 0` was passed to `webp_mux_create`,
    // `WebPMuxDelete(mux)` did not free `bitstream.bytes`. Thus
    // `image.bytes[..image.size]` (either `bitstream` or a subslice of
    // `bitstream`) remains non-null, live, and initialized for reads.
    *is_lossless = unsafe { vp8l_check_signature(image.bytes, image.size) };
    WebpMuxOk
}

//------------------------------------------------------------------------------
// Set API(s).

/// Adds a chunk with id 'fourcc' and data 'chunk_data' in the mux object.
/// Any existing chunk(s) with the same id will be removed.
/// Parameters:
///   mux - (in/out) object to which the chunk is to be added
///   fourcc - (in) a character array containing the fourcc of the given chunk;
///            e.g., "ICCP", "XMP ", "EXIF" etc.
///   chunk_data - (in) the chunk data to be added
///   copy_data - (in) value 1 indicates given data WILL be copied to the mux
///               object and value 0 indicates data will NOT be copied. If the
///               data is not copied, it must exist until a call to
///               WebPMuxAssemble() is made.
/// Returns:
///   WebpMuxInvalidArgument - if mux, fourcc or chunk_data is NULL
///                            or if fourcc corresponds to an image chunk.
///   WebpMuxMemoryError - on memory allocation error.
///   WebpMuxOk - on success.
#[unsafe(export_name = prefix!(WebPMuxSetChunk))]
#[must_use]
pub unsafe extern "C" fn WebPMuxSetChunk(
    mux: *mut WebPMux,
    fourcc: *const [c_char; 4],
    chunk_data: *const WebPData,
    copy_data: c_int,
) -> WebPMuxError {
    unsafe {
        if mux.is_null()
            || fourcc.is_null()
            || chunk_data.is_null()
            || (*chunk_data).bytes.is_null()
            || (*chunk_data).size > format_constants::MAX_CHUNK_PAYLOAD as size_t
        {
            return WebpMuxInvalidArgument;
        }
        let tag = chunk_get_tag_from_fourcc(fourcc as *const u8);

        // Add the given chunk (replacing any existing chunk(s) with the same fourcc).
        mux_set(mux, tag, chunk_data, copy_data)
    }
}

/// Creates a chunk from given 'data' and sets it as 1st chunk in 'chunk_list'.
///
/// # Safety
///
/// `data.bytes` must be valid for reads of `data.size` bytes (and remain live
/// until the chunk is released when `copy_data == 0`), and `*chunk_list` must
/// be null or a valid `WebPChunk` list head.
unsafe fn add_data_to_chunk_list(
    data: &WebPData,
    copy_data: c_int,
    tag: u32,
    chunk_list: &mut *mut WebPChunk,
) -> WebPMuxError {
    // SAFETY: `chunk` is initialized by `chunk_init`; caller guarantees `data`
    // and `*chunk_list` satisfy `chunk_assign_data` and `chunk_set_head`.
    unsafe {
        let mut chunk = mem::MaybeUninit::<WebPChunk>::uninit();
        chunk_init(chunk.as_mut_ptr());
        let mut chunk = chunk.assume_init();

        let goto_err = |chunk: &mut WebPChunk, err: WebPMuxError| -> WebPMuxError {
            chunk_release(chunk);
            err
        };

        let mut err = chunk_assign_data(&mut chunk, data, copy_data, tag);
        if err != WebpMuxOk {
            return goto_err(&mut chunk, err);
        }
        err = chunk_set_head(&mut chunk, chunk_list);
        if err != WebpMuxOk {
            return goto_err(&mut chunk, err);
        }
        WebpMuxOk
    }
}

/// Extracts image & alpha data from the given bitstream and then sets wpi.alpha
/// and wpi.img appropriately.
///
/// # Safety
///
/// The caller must ensure that:
/// - `bitstream` is non-null, properly aligned, initialized, and valid for
///   reads of `size_of::<WebPData>()` bytes with no concurrent mutable alias.
/// - `(*bitstream).bytes` is non-null and valid for reads of
///   `(*bitstream).size` initialized `u8` bytes within a single live
///   allocation, and is not concurrently mutated for the duration of this call
///   (and until the resulting chunks are released when `copy_data == 0`).
/// - `wpi` is non-null, properly aligned, initialized, and valid for exclusive
///   reads and writes of `size_of::<WebPMuxImage>()` bytes, and does not
///   overlap `bitstream` or `(*bitstream).bytes[..(*bitstream).size]`.
unsafe fn set_alpha_and_image_chunks(
    bitstream: *const WebPData,
    copy_data: c_int,
    wpi: *mut WebPMuxImage,
) -> WebPMuxError {
    let mut is_lossless = 0;
    let mut image: WebPData = Default::default();
    let mut alpha: WebPData = Default::default();
    // SAFETY: By `set_alpha_and_image_chunks`'s `# Safety` contract,
    // `bitstream` is non-null, aligned, initialized, and valid for shared reads
    // of `size_of::<WebPData>()` bytes, and `(*bitstream).bytes` is non-null
    // and valid for reads of `(*bitstream).size` initialized `u8` bytes within
    // a single live allocation without concurrent mutation. `image`, `alpha`,
    // and `is_lossless` are fresh stack locals, so `(*bitstream).bytes` cannot
    // overlap them.
    let mut err = unsafe { get_image_data(&*bitstream, &mut image, &mut alpha, &mut is_lossless) };
    let image_tag =
        if is_lossless != 0 { kChunks[IdxVp8l as usize].tag } else { kChunks[IdxVp8 as usize].tag };
    if err != WebpMuxOk {
        return err;
    }
    if !alpha.bytes.is_null() {
        // SAFETY: By `get_image_data`'s postcondition and this function's
        // `# Safety` contract, `alpha.bytes[..alpha.size]` is a valid
        // initialized subslice of `(*bitstream).bytes`, and `wpi` is non-null,
        // aligned, initialized, and exclusively writable without overlapping
        // `alpha`.
        err = unsafe {
            add_data_to_chunk_list(
                &alpha,
                copy_data,
                kChunks[IdxAlpha as usize].tag,
                &mut (*wpi).alpha,
            )
        };
        if err != WebpMuxOk {
            return err;
        }
    }
    // SAFETY: By `get_image_data`'s postcondition and this function's
    // `# Safety` contract, `image.bytes[..image.size]` is a valid initialized
    // subslice of `(*bitstream).bytes`, and `wpi` is non-null, aligned,
    // initialized, and exclusively writable without overlapping `image`.
    err = unsafe { add_data_to_chunk_list(&image, copy_data, image_tag, &mut (*wpi).img) };
    if err != WebpMuxOk {
        return err;
    }
    // SAFETY: By `set_alpha_and_image_chunks`'s `# Safety` contract, `wpi` is
    // non-null, aligned, initialized, and exclusively writable for
    // `size_of::<WebPMuxImage>()` bytes, with valid `img`/`alpha` chunk lists.
    if unsafe { mux_image_finalize(wpi) } {
        WebpMuxOk
    } else {
        WebpMuxInvalidArgument
    }
}

/// Sets the (non-animated) image in the mux object.
/// Note: Any existing images (including frames) will be removed.
/// Parameters:
///   mux - (in/out) object in which the image is to be set
///   bitstream - (in) can be a raw VP8/VP8L bitstream or a single-image
///               WebP file (non-animated)
///   copy_data - (in) value 1 indicates given data WILL be copied to the mux
///               object and value 0 indicates data will NOT be copied. If the
///               data is not copied, it must exist until a call to
///               WebPMuxAssemble() is made.
/// Returns:
///   WebpMuxInvalidArgument - if mux is NULL or bitstream is NULL.
///   WebpMuxMemoryError - on memory allocation error.
///   WebpMuxOk - on success.
#[unsafe(export_name = prefix!(WebPMuxSetImage))]
#[must_use]
pub unsafe extern "C" fn WebPMuxSetImage(
    mux: *mut WebPMux,
    bitstream: *const WebPData,
    copy_data: c_int,
) -> WebPMuxError {
    unsafe {
        if mux.is_null()
            || bitstream.is_null()
            || (*bitstream).bytes.is_null()
            || (*bitstream).size > format_constants::MAX_CHUNK_PAYLOAD as size_t
        {
            return WebpMuxInvalidArgument;
        }

        let mut wpi = mem::MaybeUninit::<WebPMuxImage>::uninit();
        mux_image_init(&mut wpi);
        let mut wpi = wpi.assume_init();

        let goto_err = |wpi: &mut WebPMuxImage, err: WebPMuxError| -> WebPMuxError {
            mux_image_release(wpi);
            err
        };

        let mut err = set_alpha_and_image_chunks(bitstream, copy_data, &mut wpi);
        if err != WebpMuxOk {
            return goto_err(&mut wpi, err);
        }

        if !(*mux).images.is_null() {
            // Only one 'simple image' can be added in mux. So, remove present images.
            delete_all_images(&mut (*mux).images);
        }

        // Add this WebPMuxImage to mux.
        err = mux_image_push(&mut wpi, &mut (*mux).images);
        if err != WebpMuxOk {
            return goto_err(&mut wpi, err);
        }

        // All is well.
        WebpMuxOk
    }
}

/// Adds a frame at the end of the mux object.
/// Notes: (1) info.id should be WEBP_CHUNK_ANMF
///        (2) For setting a non-animated image, use WebPMuxSetImage() instead.
///        (3) Type of frame being pushed must be same as the frames in mux.
///        (4) As WebP only supports even offsets, any odd offset will be snapped
///            to an even location using: offset &= ~1
/// Parameters:
///   mux - (in/out) object to which the frame is to be added
///   info - (in) frame data.
///   copy_data - (in) value 1 indicates given data WILL be copied to the mux
///               object and value 0 indicates data will NOT be copied. If the
///               data is not copied, it must exist until a call to
///               WebPMuxAssemble() is made.
/// Returns:
///   WebpMuxInvalidArgument - if mux or info is NULL
///                            or if content of 'info' is invalid.
///   WebpMuxMemoryError - on memory allocation error.
///   WebpMuxOk - on success.
#[unsafe(export_name = prefix!(WebPMuxPushFrame))]
#[must_use]
pub unsafe extern "C" fn WebPMuxPushFrame(
    mux: *mut WebPMux,
    info: *const WebPMuxFrameInfo,
    copy_data: c_int,
) -> WebPMuxError {
    unsafe {
        if mux.is_null() || info.is_null() {
            return WebpMuxInvalidArgument;
        }

        if (*info).id != WebpChunkAnmf {
            return WebpMuxInvalidArgument;
        }

        if (*info).bitstream.bytes.is_null()
            || (*info).bitstream.size > format_constants::MAX_CHUNK_PAYLOAD as size_t
        {
            return WebpMuxInvalidArgument;
        }

        if !(*mux).images.is_null() {
            let image: *const WebPMuxImage = (*mux).images;
            let image_id: WebPChunkId = if !(*image).header.is_null() {
                chunk_get_id_from_tag((*(*image).header).tag)
            } else {
                WebpChunkImage
            };
            if image_id != (*info).id {
                return WebpMuxInvalidArgument; // Conflicting frame types.
            }
        }

        let mut wpi = mem::MaybeUninit::<WebPMuxImage>::uninit();
        mux_image_init(&mut wpi);
        let mut wpi = wpi.assume_init();

        let goto_err = |wpi: &mut WebPMuxImage, err: WebPMuxError| -> WebPMuxError {
            mux_image_release(wpi);
            err
        };

        let mut err = set_alpha_and_image_chunks(&(*info).bitstream, copy_data, &mut wpi);
        if err != WebpMuxOk {
            return goto_err(&mut wpi, err);
        }
        debug_assert!(!wpi.img.is_null()); // As set_alpha_and_image_chunks() was successful.

        {
            let mut frame = WebPData::default();
            let tag: u32 = kChunks[IdxAnmf as usize].tag;
            let mut tmp: WebPMuxFrameInfo = ptr::read(info);
            tmp.x_offset &= !1; // Snap offsets to even.
            tmp.y_offset &= !1;
            if tmp.x_offset < 0
                || (tmp.x_offset as size_t) >= format_constants::MAX_POSITION_OFFSET
                || tmp.y_offset < 0
                || (tmp.y_offset as size_t) >= format_constants::MAX_POSITION_OFFSET
                || tmp.duration < 0
                || (tmp.duration as size_t) >= format_constants::MAX_DURATION
                || (tmp.dispose_method as c_int) != ((tmp.dispose_method as c_int) & 1)
            {
                return goto_err(&mut wpi, WebpMuxInvalidArgument);
            }
            err = create_frame_data(wpi.width, wpi.height, &tmp, &mut frame);
            if err != WebpMuxOk {
                return goto_err(&mut wpi, err);
            }
            // Add frame chunk (with copy_data = 1).
            err = add_data_to_chunk_list(&frame, 1, tag, &mut wpi.header);
            mux_types::webp_data_clear(&mut frame); // frame owned by wpi.header now.
            if err != WebpMuxOk {
                return goto_err(&mut wpi, err);
            }
        }

        // Add this WebPMuxImage to mux.
        err = mux_image_push(&mut wpi, &mut (*mux).images);
        if err != WebpMuxOk {
            return goto_err(&mut wpi, err);
        }

        // All is well.
        WebpMuxOk
    }
}

/// Sets the animation parameters in the mux object. Any existing ANIM chunks
/// will be removed.
/// Parameters:
///   mux - (in/out) object in which ANIM chunk is to be set/added
///   params - (in) animation parameters.
/// Returns:
///   WebpMuxInvalidArgument - if mux or params is NULL.
///   WebpMuxMemoryError - on memory allocation error.
///   WebpMuxOk - on success.
#[unsafe(export_name = prefix!(WebPMuxSetAnimationParams))]
#[must_use]
pub unsafe extern "C" fn WebPMuxSetAnimationParams(
    mux: *mut WebPMux,
    params: *const WebPMuxAnimParams,
) -> WebPMuxError {
    unsafe {
        if mux.is_null() || params.is_null() {
            return WebpMuxInvalidArgument;
        }
        if (*params).loop_count < 0
            || ((*params).loop_count as size_t) >= format_constants::MAX_LOOP_COUNT
        {
            return WebpMuxInvalidArgument;
        }

        let mut data: [u8; format_constants::ANIM_CHUNK_SIZE] =
            [0; format_constants::ANIM_CHUNK_SIZE];

        // Set the animation parameters.
        put_le32(data.as_mut_ptr().add(0), (*params).bgcolor);
        put_le16(data.as_mut_ptr().add(4), (*params).loop_count);

        let anim =
            WebPData { bytes: data.as_ptr(), size: format_constants::ANIM_CHUNK_SIZE as size_t };
        mux_set(mux, kChunks[IdxAnim as usize].tag, &anim, 1)
    }
}

/// Sets the canvas size for the mux object. The width and height can be
/// specified explicitly or left as zero (0, 0).
/// * When width and height are specified explicitly, then this frame bound is enforced during
///   subsequent calls to WebPMuxAssemble() and an error is reported if any animated frame does not
///   completely fit within the canvas.
/// * When unspecified (0, 0), the constructed canvas will get the frame bounds from the
///   bounding-box over all frames after calling WebPMuxAssemble().
/// Parameters:
///   mux - (in) object to which the canvas size is to be set
///   width - (in) canvas width
///   height - (in) canvas height
/// Returns:
///   WebpMuxInvalidArgument - if mux is NULL; or
///                               width or height are invalid or out of bounds
///   WebpMuxOk - on success.
#[unsafe(export_name = prefix!(WebPMuxSetCanvasSize))]
#[must_use]
pub unsafe extern "C" fn WebPMuxSetCanvasSize(
    mux: *mut WebPMux,
    width: c_int,
    height: c_int,
) -> WebPMuxError {
    unsafe {
        if mux.is_null() {
            return WebpMuxInvalidArgument;
        }
        if width < 0
            || height < 0
            || (width as size_t) > format_constants::MAX_CANVAS_SIZE
            || (height as size_t) > format_constants::MAX_CANVAS_SIZE
        {
            return WebpMuxInvalidArgument;
        }
        if (width as u64) * (height as u64) >= format_constants::MAX_IMAGE_AREA {
            return WebpMuxInvalidArgument;
        }
        if ((width as u64) * (height as u64)) == 0 && (width | height) != 0 {
            // one of width / height is zero, but not both -> invalid!
            return WebpMuxInvalidArgument;
        }
        // If we already assembled a VP8X chunk, invalidate it.
        let err = mux_delete_all_named_data(mux, kChunks[IdxVp8x as usize].tag);
        if err != WebpMuxOk && err != WebpMuxNotFound {
            return err;
        }

        (*mux).canvas_width = width;
        (*mux).canvas_height = height;
        WebpMuxOk
    }
}

//------------------------------------------------------------------------------
// Delete API(s).

/// Deletes the chunk with the given 'fourcc' from the mux object.
/// Parameters:
///   mux - (in/out) object from which the chunk is to be deleted
///   fourcc - (in) a character array containing the fourcc of the chunk;
///            e.g., "ICCP", "XMP ", "EXIF" etc.
/// Returns:
///   WebpMuxInvalidArgument - if mux or fourcc is NULL
///                            or if fourcc corresponds to an image chunk.
///   WebpMuxNotFound - If mux does not contain a chunk with the given fourcc.
///   WebpMuxOk - on success.
#[unsafe(export_name = prefix!(WebPMuxDeleteChunk))]
#[must_use]
pub unsafe extern "C" fn WebPMuxDeleteChunk(
    mux: *mut WebPMux,
    fourcc: *const [c_char; 4],
) -> WebPMuxError {
    unsafe {
        if mux.is_null() || fourcc.is_null() {
            return WebpMuxInvalidArgument;
        }
        mux_delete_all_named_data(mux, chunk_get_tag_from_fourcc(fourcc as *const u8))
    }
}

/// Deletes a frame from the mux object.
/// nth=0 has a special meaning - last position.
/// Parameters:
///   mux - (in/out) object from which a frame is to be deleted
///   nth - (in) The position from which the frame is to be deleted
/// Returns:
///   WebpMuxInvalidArgument - if mux is NULL.
///   WebpMuxNotFound - If there are less than nth frames in the mux object
///                        before deletion.
///   WebpMuxOk - on success.
#[unsafe(export_name = prefix!(WebPMuxDeleteFrame))]
#[must_use]
pub unsafe extern "C" fn WebPMuxDeleteFrame(mux: *mut WebPMux, nth: u32) -> WebPMuxError {
    unsafe {
        if mux.is_null() {
            return WebpMuxInvalidArgument;
        }
        mux_image_delete_nth(&mut (*mux).images, nth)
    }
}

//------------------------------------------------------------------------------
// Assembly of the WebP RIFF file.

/// # Safety
///
/// The caller must ensure that, for the duration of the call:
/// - `frame_chunk` is non-null, properly aligned for `WebPChunk`, valid for reads of an
///   initialized `WebPChunk` within a single live allocation, and not mutably aliased or
///   concurrently mutated.
/// - When `(*frame_chunk).data.size == ANMF_CHUNK_SIZE`, `(*frame_chunk).data.bytes` is non-null,
///   valid for reads of `ANMF_CHUNK_SIZE` (16) initialized bytes within a single live allocation,
///   and not concurrently mutated.
unsafe fn get_frame_info(
    frame_chunk: *const WebPChunk,
    x_offset: &mut c_int,
    y_offset: &mut c_int,
    duration: &mut c_int,
) -> WebPMuxError {
    // SAFETY:
    // - Dereferencing `frame_chunk`, creating `&(*frame_chunk).data`, and reading `(*data).size`
    //   and `(*data).bytes` are valid per `# Safety` (`frame_chunk` is non-null, aligned,
    //   initialized, live, and not mutably aliased or concurrently mutated).
    // - After checking `(*data).size == ANMF_CHUNK_SIZE` (16), `(*data).bytes` is valid for reads
    //   of 16 initialized bytes in a single live allocation per `# Safety`, so `.add(0)`, `.add(3)`,
    //   and `.add(12)` and each 3-byte `get_le24` read stay within `[0..16]` (`<= isize::MAX`).
    unsafe {
        debug_assert!(!frame_chunk.is_null());
        let data: *const WebPData = &(*frame_chunk).data;
        let expected_data_size: size_t = format_constants::ANMF_CHUNK_SIZE;
        debug_assert!((*frame_chunk).tag == kChunks[IdxAnmf as usize].tag);
        if (*data).size != expected_data_size {
            return WebpMuxInvalidArgument;
        }

        *x_offset = 2 * get_le24((*data).bytes.add(0));
        *y_offset = 2 * get_le24((*data).bytes.add(3));
        *duration = get_le24((*data).bytes.add(12));
        WebpMuxOk
    }
}

/// # Safety
///
/// The caller must ensure that, for the duration of the call, `wpi` is non-null, properly aligned
/// for `WebPMuxImage`, valid for reads of an initialized `WebPMuxImage` within a single live
/// allocation, and not concurrently mutated, and that `(*wpi).header` satisfies
/// `get_frame_info`'s `# Safety` contract.
unsafe fn get_image_info(
    wpi: *const WebPMuxImage,
    x_offset: &mut c_int,
    y_offset: &mut c_int,
    duration: &mut c_int,
    width: &mut c_int,
    height: &mut c_int,
) -> WebPMuxError {
    // SAFETY:
    // - Reading `(*wpi).header`, `(*wpi).width`, and `(*wpi).height` is valid per `# Safety`;
    //   `get_frame_info` neither mutates nor frees `wpi`, so `wpi` remains readable afterward.
    // - Calling `get_frame_info` is valid because `(*wpi).header` satisfies `get_frame_info`'s
    //   `# Safety` contract per `# Safety`, and `x_offset`, `y_offset`, `duration` are disjoint
    //   `&mut c_int` references.
    unsafe {
        debug_assert!(!wpi.is_null());
        let frame_chunk: *const WebPChunk = (*wpi).header;
        debug_assert!(!frame_chunk.is_null());

        // Get offsets and duration from ANMF chunk.
        let err = get_frame_info(frame_chunk, x_offset, y_offset, duration);
        if err != WebpMuxOk {
            return err;
        }

        // Get width and height from VP8/VP8L chunk.
        *width = (*wpi).width;
        *height = (*wpi).height;
        WebpMuxOk
    }
}

/// Returns the tightest dimension for the canvas considering the image list.
unsafe fn get_adjusted_canvas_size(
    mux: *const WebPMux,
    width: *mut c_int,
    height: *mut c_int,
) -> WebPMuxError {
    unsafe {
        debug_assert!(!mux.is_null());
        debug_assert!(!width.is_null() && !height.is_null());

        let mut wpi = (*mux).images;
        debug_assert!(!wpi.is_null());
        debug_assert!(!(*wpi).img.is_null());

        if !(*wpi).header.is_null() {
            let mut max_x = 0;
            let mut max_y = 0;
            // Aggregate the bounding box for animation frames.
            while !wpi.is_null() {
                let (mut x_offset, mut y_offset, mut duration, mut w, mut h) = (0, 0, 0, 0, 0);
                let err: WebPMuxError = get_image_info(
                    wpi,
                    &mut x_offset,
                    &mut y_offset,
                    &mut duration,
                    &mut w,
                    &mut h,
                );
                let max_x_pos = x_offset + w;
                let max_y_pos = y_offset + h;
                if err != WebpMuxOk {
                    return err;
                }
                if (x_offset as size_t) >= format_constants::MAX_POSITION_OFFSET
                    || (y_offset as size_t) >= format_constants::MAX_POSITION_OFFSET
                {
                    return WebpMuxInvalidArgument;
                }

                if max_x_pos > max_x {
                    max_x = max_x_pos;
                }
                if max_y_pos > max_y {
                    max_y = max_y_pos;
                }
                wpi = (*wpi).next;
            }
            *width = max_x;
            *height = max_y;
        } else {
            // For a single image, canvas dimensions are same as image dimensions.
            *width = (*wpi).width;
            *height = (*wpi).height;
        }
        WebpMuxOk
    }
}

/// VP8X format:
/// Total Size : 10,
/// Flags  : 4 bytes,
/// Width  : 3 bytes,
/// Height : 3 bytes.
unsafe fn create_vp8x_chunk(mux: *mut WebPMux) -> WebPMuxError {
    unsafe {
        debug_assert!(!mux.is_null());
        let images: *const WebPMuxImage = (*mux).images; // First image.
        if images.is_null() || (*images).img.is_null() || (*(*images).img).data.bytes.is_null() {
            return WebpMuxInvalidArgument;
        }

        // If VP8X chunk(s) is(are) already present, remove them (and later add new
        // VP8X chunk with updated flags).
        let mut err = mux_delete_all_named_data(mux, kChunks[IdxVp8x as usize].tag);
        if err != WebpMuxOk && err != WebpMuxNotFound {
            return err;
        }

        // Set flags.
        let mut flags: u32 = 0;
        if !(*mux).iccp.is_null() && !(*(*mux).iccp).data.bytes.is_null() {
            flags |= mux_types::WebPFeatureFlags::IccpFlag as u32;
        }
        if !(*mux).exif.is_null() && !(*(*mux).exif).data.bytes.is_null() {
            flags |= mux_types::WebPFeatureFlags::ExifFlag as u32;
        }
        if !(*mux).xmp.is_null() && !(*(*mux).xmp).data.bytes.is_null() {
            flags |= mux_types::WebPFeatureFlags::XmpFlag as u32;
        }
        if !(*images).header.is_null() {
            if (*(*images).header).tag == kChunks[IdxAnmf as usize].tag {
                // This is an image with animation.
                flags |= mux_types::WebPFeatureFlags::AnimationFlag as u32;
            }
        }
        if mux_image_count(images as *mut WebPMuxImage, WebpChunkAlpha) > 0 {
            // Some images have an alpha channel.
            flags |= mux_types::WebPFeatureFlags::AlphaFlag as u32;
        }

        let (mut width, mut height): (c_int, c_int) = (0, 0);
        err = get_adjusted_canvas_size(mux, &mut width, &mut height);
        if err != WebpMuxOk {
            return err;
        }

        if width <= 0 || height <= 0 {
            return WebpMuxInvalidArgument;
        }
        if (width as size_t) > format_constants::MAX_CANVAS_SIZE
            || (height as size_t) > format_constants::MAX_CANVAS_SIZE
            || (width as u64) * (height as u64) >= format_constants::MAX_IMAGE_AREA
        {
            return WebpMuxInvalidArgument;
        }

        if (*mux).canvas_width != 0 || (*mux).canvas_height != 0 {
            if width > (*mux).canvas_width || height > (*mux).canvas_height {
                return WebpMuxInvalidArgument;
            }
            width = (*mux).canvas_width;
            height = (*mux).canvas_height;
        }

        if flags == 0 && (*mux).unknown.is_null() {
            // For simple file format, VP8X chunk should not be added.
            return WebpMuxOk;
        }

        if mux_has_alpha(images as *mut WebPMuxImage) {
            // This means some frames explicitly/implicitly contain alpha.
            // Note: This 'flags' update must NOT be done for a lossless image
            // without a VP8X chunk!
            flags |= mux_types::WebPFeatureFlags::AlphaFlag as u32;
        }

        let mut data: [u8; format_constants::VP8X_CHUNK_SIZE] =
            [0; format_constants::VP8X_CHUNK_SIZE];

        put_le32(data.as_mut_ptr().add(0), flags); // VP8X chunk flags.
        put_le24(data.as_mut_ptr().add(4), width - 1); // canvas width.
        put_le24(data.as_mut_ptr().add(7), height - 1); // canvas height.

        let vp8x =
            WebPData { bytes: data.as_ptr(), size: format_constants::VP8X_CHUNK_SIZE as size_t };

        mux_set(mux, kChunks[IdxVp8x as usize].tag, &vp8x, 1)
    }
}

/// Cleans up 'mux' by removing any unnecessary chunks.
unsafe fn mux_cleanup(mux: *mut WebPMux) -> WebPMuxError {
    unsafe {
        let mut num_frames: c_int = 0;
        let mut num_anim_chunks: c_int = 0;

        // If we have an image with a single frame, and its rectangle
        // covers the whole canvas, convert it to a non-animated image
        // (to avoid writing ANMF chunk unnecessarily).
        let mut err = WebPMuxNumChunks(mux, kChunks[IdxAnmf as usize].id as c_int, &mut num_frames);
        if err != WebpMuxOk {
            return err;
        }
        if num_frames == 1 {
            let mut frame = ptr::null_mut();
            err = mux_image_get_nth(&mut (*mux).images, 1, &mut frame);
            if err != WebpMuxOk {
                return err;
            }
            // We know that one frame does exist.
            debug_assert!(!frame.is_null());
            if !(*frame).header.is_null()
                && (((*mux).canvas_width == 0 && (*mux).canvas_height == 0)
                    || ((*frame).width == (*mux).canvas_width
                        && (*frame).height == (*mux).canvas_height))
            {
                debug_assert!((*(*frame).header).tag == kChunks[IdxAnmf as usize].tag);
                chunk_delete((*frame).header); // Removes ANMF chunk.
                (*frame).header = ptr::null_mut();
                num_frames = 0;
            }
        }
        // Remove ANIM chunk if this is a non-animated image.
        err = WebPMuxNumChunks(mux, kChunks[IdxAnim as usize].id as c_int, &mut num_anim_chunks);
        if err != WebpMuxOk {
            return err;
        }
        if num_anim_chunks >= 1 && num_frames == 0 {
            err = mux_delete_all_named_data(mux, kChunks[IdxAnim as usize].tag);
            if err != WebpMuxOk {
                return err;
            }
        }
        WebpMuxOk
    }
}

/// Total size of a list of images.
unsafe fn image_list_disk_size(mut wpi_list: *const WebPMuxImage) -> size_t {
    unsafe {
        let mut size: size_t = 0;
        while !wpi_list.is_null() {
            size += mux_image_disk_size(wpi_list);
            wpi_list = (*wpi_list).next;
        }
        size
    }
}

/// Write out the given list of images into 'dst'.
unsafe fn image_list_emit(mut wpi_list: *const WebPMuxImage, mut dst: *mut u8) -> *mut u8 {
    unsafe {
        while !wpi_list.is_null() {
            dst = mux_image_emit(wpi_list as *mut WebPMuxImage, dst);
            wpi_list = (*wpi_list).next;
        }
        dst
    }
}

/// Assembles all chunks in WebP RIFF format and returns in 'assembled_data'.
/// This function also validates the mux object.
/// Note: The content of 'assembled_data' will be ignored and overwritten.
/// Also, the content of 'assembled_data' is allocated using WebPMalloc(), and
/// NOT owned by the 'mux' object. It MUST be deallocated by the caller by
/// calling WebPDataClear(). It's always safe to call WebPDataClear() upon
/// return, even in case of error.
/// Parameters:
///   mux - (in/out) object whose chunks are to be assembled
///   assembled_data - (out) assembled WebP data
/// Returns:
///   WebpMuxBadData - if mux object is invalid.
///   WebpMuxInvalidArgument - if mux or assembled_data is NULL.
///   WebpMuxMemoryError - on memory allocation error.
///   WebpMuxOk - on success.
#[unsafe(export_name = prefix!(WebPMuxAssemble))]
#[must_use]
pub unsafe extern "C" fn WebPMuxAssemble(
    mux: *mut WebPMux,
    assembled_data: *mut WebPData,
) -> WebPMuxError {
    unsafe {
        if assembled_data.is_null() {
            return WebpMuxInvalidArgument;
        }
        // Clean up returned data, in case something goes wrong.
        ptr::write(assembled_data, WebPData::default());

        if mux.is_null() {
            return WebpMuxInvalidArgument;
        }

        // Finalize mux.
        let mut err = mux_cleanup(mux);
        if err != WebpMuxOk {
            return err;
        }
        err = create_vp8x_chunk(mux);
        if err != WebpMuxOk {
            return err;
        }

        // Allocate data.
        let mut size = chunk_list_disk_size((*mux).vp8x)
            + chunk_list_disk_size((*mux).iccp)
            + chunk_list_disk_size((*mux).anim)
            + image_list_disk_size((*mux).images)
            + chunk_list_disk_size((*mux).exif)
            + chunk_list_disk_size((*mux).xmp)
            + chunk_list_disk_size((*mux).unknown)
            + format_constants::RIFF_HEADER_SIZE;

        let mut data = webp_safe_malloc(1, size) as *mut u8;
        if data.is_null() {
            return WebpMuxMemoryError;
        }

        // Emit header & chunks.
        let mut dst = mux_emit_riff_header(data, size);
        dst = chunk_list_emit((*mux).vp8x, dst);
        dst = chunk_list_emit((*mux).iccp, dst);
        dst = chunk_list_emit((*mux).anim, dst);
        dst = image_list_emit((*mux).images, dst);
        dst = chunk_list_emit((*mux).exif, dst);
        dst = chunk_list_emit((*mux).xmp, dst);
        dst = chunk_list_emit((*mux).unknown, dst);
        debug_assert!(dst == data.add(size));

        // Validate mux.
        err = mux_validate(mux);
        if err != WebpMuxOk {
            webp_safe_free(data as *mut c_void);
            data = ptr::null_mut();
            size = 0;
        }

        // Finalize data.
        (*assembled_data).bytes = data;
        (*assembled_data).size = size;

        err
    }
}

//------------------------------------------------------------------------------
