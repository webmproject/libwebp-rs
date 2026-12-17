// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Read APIs for mux.

use crate::dec::{vp8_get_info, vp8l_get_info};
use crate::mux::{
    chunk_append, chunk_assign_data, chunk_delete, chunk_disk_size, chunk_get_id_from_tag,
    chunk_get_index_from_fourcc, chunk_get_tag_from_fourcc, chunk_init, chunk_list_emit,
    chunk_release, chunk_search_list, chunk_set_head, is_wpi, kChunks, mux_emit_riff_header,
    mux_get_chunk_list_from_id, mux_image_count, mux_image_delete, mux_image_get_nth,
    mux_image_init, mux_image_push, mux_validate, size_with_padding, usize_to_chunk_index,
    ChunkIndex, ChunkIndex::*, WebPChunk, WebPMux, WebPMuxDelete, WebPMuxImage, NIL_TAG,
};
use crate::utils::{get_le16, get_le24, get_le32, put_le24, put_le32, webp_safe_malloc};
use crate::webp::format_constants::{
    mkfourcc, ANMF_CHUNK_SIZE, CHUNK_HEADER_SIZE, MAX_CANVAS_SIZE, MAX_CHUNK_PAYLOAD,
    MAX_IMAGE_AREA, RIFF_HEADER_SIZE, TAG_SIZE, VP8X_CHUNK_SIZE,
};
use crate::webp::types::webp_abi_is_incompatible;
use crate::webp::{mux::*, mux_types};
use libc::{c_char, c_int, size_t};
use std::mem::MaybeUninit;
use std::ptr;
use WebPChunkId::*;
use WebPMuxError::*;

//------------------------------------------------------------------------------
// Helper method(s).

/// Retrieves a chunk from the mux.
pub unsafe fn mux_get(
    mux: *const WebPMux,
    idx: ChunkIndex,
    nth: u32,
    data: *mut mux_types::WebPData,
) -> WebPMuxError {
    unsafe {
        debug_assert!(!mux.is_null());
        debug_assert!(idx != IdxLastChunk);
        debug_assert!(!is_wpi(kChunks[idx as usize].id));
        mux_types::webp_data_init(data);
        let switch_id_list = |index: ChunkIndex, list: *mut WebPChunk| {
            if index == idx {
                let chunk: *mut WebPChunk =
                    chunk_search_list(list, nth, kChunks[index as usize].tag);
                if !chunk.is_null() {
                    *data = (*chunk).data;
                    return Some(WebpMuxOk);
                } else {
                    return Some(WebpMuxNotFound);
                }
            }
            None
        };
        if let Some(data) = switch_id_list(IdxVp8x, (*mux).vp8x) {
            return data;
        }
        if let Some(data) = switch_id_list(IdxIccp, (*mux).iccp) {
            return data;
        }
        if let Some(data) = switch_id_list(IdxAnim, (*mux).anim) {
            return data;
        }
        if let Some(data) = switch_id_list(IdxExif, (*mux).exif) {
            return data;
        }
        if let Some(data) = switch_id_list(IdxXmp, (*mux).xmp) {
            return data;
        }
        debug_assert!(idx != IdxUnknown);
        WebpMuxNotFound
    }
}

/// Fill the chunk with the given data (includes chunk header bytes), after some
/// verifications.
unsafe fn chunk_verify_and_assign(
    chunk: &mut WebPChunk,
    data: *const u8,
    data_size: size_t,
    riff_size: size_t,
    copy_data: c_int,
) -> WebPMuxError {
    unsafe {
        // Correctness checks.
        if data_size < CHUNK_HEADER_SIZE {
            return WebpMuxNotEnoughData;
        }
        let chunk_size = get_le32(data.add(TAG_SIZE)) as size_t;
        if chunk_size > MAX_CHUNK_PAYLOAD {
            return WebpMuxBadData;
        }

        {
            let chunk_disk_size = size_with_padding(chunk_size);
            if chunk_disk_size > riff_size {
                return WebpMuxBadData;
            }
            if chunk_disk_size > data_size {
                return WebpMuxNotEnoughData;
            }
        }

        // Data assignment.
        let chunk_data =
            mux_types::WebPData { bytes: data.add(CHUNK_HEADER_SIZE), size: chunk_size };
        chunk_assign_data(chunk, &chunk_data, copy_data, get_le32(data))
    }
}

/// Update width/height/has_alpha info from chunks within wpi.
/// Also remove ALPH chunk if not needed.
#[must_use]
pub unsafe fn mux_image_finalize(wpi: *mut WebPMuxImage) -> bool {
    unsafe {
        let img = (*wpi).img;
        let image = &(*img).data;
        let is_lossless = (*img).tag == kChunks[IdxVp8l as usize].tag;
        let mut w = 0;
        let mut h = 0;
        let mut vp8l_has_alpha = 0;
        let ok = if is_lossless {
            vp8l_get_info((*image).bytes, (*image).size, &mut w, &mut h, &mut vp8l_has_alpha)
        } else {
            vp8_get_info((*image).bytes, (*image).size, (*image).size, &mut w, &mut h)
        };
        debug_assert!(!img.is_null());
        if ok != 0 {
            // Ignore ALPH chunk accompanying VP8L.
            if is_lossless && !(*wpi).alpha.is_null() {
                chunk_delete((*wpi).alpha);
                (*wpi).alpha = ptr::null_mut();
            }
            (*wpi).width = w;
            (*wpi).height = h;
            (*wpi).has_alpha = vp8l_has_alpha != 0 || !(*wpi).alpha.is_null();
        }
        ok != 0
    }
}

#[must_use]
unsafe fn mux_image_parse(chunk: &WebPChunk, copy_data: c_int, wpi: *mut WebPMuxImage) -> bool {
    unsafe {
        let mut bytes = chunk.data.bytes;
        let mut size = chunk.data.size;
        let last = if bytes.is_null() { ptr::null_mut() } else { bytes.add(size) };
        let mut subchunk = MaybeUninit::<WebPChunk>::uninit();
        let mut unknown_chunk_list = &raw mut (*wpi).unknown;
        chunk_init(subchunk.as_mut_ptr());
        let mut subchunk = subchunk.assume_init();

        debug_assert!(chunk.tag == kChunks[IdxAnmf as usize].tag);
        debug_assert!(!(*wpi).is_partial);

        // ANMF.
        {
            let hdr_size = ANMF_CHUNK_SIZE;
            let temp = mux_types::WebPData { bytes, size: hdr_size };
            // Each of ANMF chunk contain a header at the beginning. So, its size should
            // be at least 'hdr_size'.
            if size < hdr_size {
                return goto_fail(subchunk);
            }
            if chunk_assign_data(&mut subchunk, &temp, copy_data, chunk.tag) != WebpMuxOk {
                return goto_fail(subchunk);
            }
        }
        if chunk_set_head(&mut subchunk, &mut (*wpi).header) != WebpMuxOk {
            return goto_fail(subchunk);
        }
        (*wpi).is_partial = true; // Waiting for ALPH and/or VP8/VP8L chunks.

        // Rest of the chunks.
        let mut subchunk_size = chunk_disk_size(&subchunk) - CHUNK_HEADER_SIZE;
        bytes = bytes.add(subchunk_size);
        size -= subchunk_size;

        while bytes != last {
            chunk_init(&mut subchunk);
            if chunk_verify_and_assign(&mut subchunk, bytes, size, size, copy_data) != WebpMuxOk {
                return goto_fail(subchunk);
            }
            match chunk_get_id_from_tag(subchunk.tag) {
                WebpChunkAlpha => {
                    if !(*wpi).alpha.is_null() {
                        return goto_fail(subchunk); // Consecutive ALPH chunks.
                    }
                    if chunk_set_head(&mut subchunk, &mut (*wpi).alpha) != WebpMuxOk {
                        return goto_fail(subchunk);
                    }
                    (*wpi).is_partial = true; // Waiting for a VP8 chunk.
                }
                WebpChunkImage => {
                    if !(*wpi).img.is_null() {
                        return goto_fail(subchunk); // Only 1 image chunk allowed.
                    }
                    if chunk_set_head(&mut subchunk, &mut (*wpi).img) != WebpMuxOk {
                        return goto_fail(subchunk);
                    }
                    if !mux_image_finalize(wpi) {
                        return goto_fail(subchunk);
                    }
                    (*wpi).is_partial = false; // wpi is completely filled.
                }
                WebpChunkUnknown => {
                    if (*wpi).is_partial {
                        return goto_fail(subchunk); // Encountered an unknown chunk
                                                    // before some image chunks.
                    }
                    if chunk_append(&mut subchunk, &mut unknown_chunk_list) != WebpMuxOk {
                        return goto_fail(subchunk);
                    }
                }
                _ => return goto_fail(subchunk),
            }
            subchunk_size = chunk_disk_size(&subchunk);
            bytes = bytes.add(subchunk_size);
            size -= subchunk_size;
        }
        if (*wpi).is_partial {
            return goto_fail(subchunk);
        }
        return true;

        #[inline(always)]
        unsafe fn goto_fail(mut subchunk: WebPChunk) -> bool {
            unsafe {
                chunk_release(&mut subchunk);
                false
            }
        }
    }
}

//------------------------------------------------------------------------------
// Create a mux object from WebP-RIFF data.

/// Internal, version-checked, entry point.
///
/// # Safety
///
/// The caller must ensure that, for the duration of the call:
/// - `bitstream` is either null or properly aligned for `WebPData`, dereferenceable for reads of
///   `size_of::<WebPData>()` bytes within a single live allocation, initialized, and not
///   concurrently mutated.
/// - If `bitstream` is non-null and `(*bitstream).bytes` is non-null, `(*bitstream).bytes` is
///   valid for reads of `(*bitstream).size` initialized bytes within a single live allocation and
///   is not concurrently mutated (and if `copy_data == 0`, remains valid while the returned mux
///   references it).
#[unsafe(export_name = prefix!(WebPMuxCreateInternal))]
#[must_use]
pub unsafe extern "C" fn WebPMuxCreateInternal(
    bitstream: *const mux_types::WebPData,
    copy_data: c_int,
    version: c_int,
) -> *mut WebPMux {
    let wpi = ptr::null_mut();
    let mut chunk = MaybeUninit::<WebPChunk>::uninit();
    // Stores the end of the chunk lists so that it is faster to append data to
    // their ends.
    let mut chunk_list_ends = [ptr::null_mut() as *mut *mut WebPChunk; WebpChunkNil as usize + 1];
    // SAFETY: `chunk.as_mut_ptr()` is non-null, aligned, and exclusively writable for
    // `size_of::<WebPChunk>()` bytes; `chunk_init` initializes all fields.
    unsafe { chunk_init(chunk.as_mut_ptr()) };
    // SAFETY: `chunk_init` initialized all fields of `chunk` above.
    let mut chunk = unsafe { chunk.assume_init() };

    if webp_abi_is_incompatible(version, WEBP_MUX_ABI_VERSION) {
        return ptr::null_mut(); // version mismatch
    }
    if bitstream.is_null() {
        return ptr::null_mut();
    }

    // SAFETY: `bitstream` is non-null; by `# Safety`, it is aligned, dereferenceable for reads,
    // initialized, and not concurrently mutated.
    let (mut data, mut size) = unsafe { ((*bitstream).bytes, (*bitstream).size) };

    if data.is_null() {
        return ptr::null_mut();
    }
    if size < RIFF_HEADER_SIZE + CHUNK_HEADER_SIZE {
        return ptr::null_mut();
    }
    // SAFETY: `data` is non-null and `size >= RIFF_HEADER_SIZE + CHUNK_HEADER_SIZE` (20 bytes),
    // so reads at offsets 0..4 and `CHUNK_HEADER_SIZE..CHUNK_HEADER_SIZE + 4` are in bounds.
    let riff_ok = unsafe {
        get_le32(data) == mkfourcc(b'R', b'I', b'F', b'F')
            && get_le32(data.add(CHUNK_HEADER_SIZE)) == mkfourcc(b'W', b'E', b'B', b'P')
    };
    if !riff_ok {
        return ptr::null_mut();
    }

    let mux = webp_mux_new();
    if mux.is_null() {
        return ptr::null_mut();
    }

    // SAFETY: `size >= RIFF_HEADER_SIZE + CHUNK_HEADER_SIZE`, so reading 4 bytes at
    // `RIFF_HEADER_SIZE` is within `data`'s live allocation.
    let tag = unsafe { get_le32(data.add(RIFF_HEADER_SIZE)) };
    if tag != kChunks[IdxVp8 as usize].tag
        && tag != kChunks[IdxVp8l as usize].tag
        && tag != kChunks[IdxVp8x as usize].tag
    {
        // SAFETY: `chunk` is initialized, `wpi` is null, and `mux` was allocated by `webp_mux_new`.
        return unsafe { goto_error(chunk, wpi, mux) }; // First chunk should be VP8, VP8L or VP8X.
    }

    // SAFETY: `size >= RIFF_HEADER_SIZE + CHUNK_HEADER_SIZE`, so reading 4 bytes at `TAG_SIZE`
    // is within `data`'s live allocation.
    let riff_size = unsafe { get_le32(data.add(TAG_SIZE)) } as size_t;
    if riff_size > MAX_CHUNK_PAYLOAD {
        // SAFETY: `chunk` is initialized, `wpi` is null, and `mux` was allocated by `webp_mux_new`.
        return unsafe { goto_error(chunk, wpi, mux) };
    }

    // Note this padding is historical and differs from demux.c which does not
    // pad the file size.
    let riff_size = size_with_padding(riff_size);
    // Make sure the whole RIFF header is available.
    if riff_size < RIFF_HEADER_SIZE {
        // SAFETY: `chunk` is initialized, `wpi` is null, and `mux` was allocated by `webp_mux_new`.
        return unsafe { goto_error(chunk, wpi, mux) };
    }
    if riff_size > size {
        // SAFETY: `chunk` is initialized, `wpi` is null, and `mux` was allocated by `webp_mux_new`.
        return unsafe { goto_error(chunk, wpi, mux) };
    }
    // There's no point in reading past the end of the RIFF chunk. Note riff_size
    // includes CHUNK_HEADER_SIZE after size_with_padding().
    if size > riff_size {
        size = riff_size;
    }

    // SAFETY: `size <= (*bitstream).size` and `RIFF_HEADER_SIZE <= size`, so both `data.add(size)`
    // and `data.add(RIFF_HEADER_SIZE)` stay within (or one past the end of) `data`'s allocation.
    let end = unsafe { data.add(size) };
    // SAFETY: `RIFF_HEADER_SIZE <= size`, so advancing `data` stays within the same allocation.
    data = unsafe { data.add(RIFF_HEADER_SIZE) };
    size -= RIFF_HEADER_SIZE;

    let wpi = webp_safe_malloc(1, size_of::<WebPMuxImage>()) as *mut WebPMuxImage;
    if wpi.is_null() {
        // SAFETY: `chunk` is initialized, `wpi` is null, and `mux` was allocated by `webp_mux_new`.
        return unsafe { goto_error(chunk, wpi, mux) };
    }
    // SAFETY: `wpi` is non-null (checked above), freshly allocated via `webp_safe_malloc` for
    // `size_of::<WebPMuxImage>()` bytes with suitable alignment, and exclusively owned here.
    mux_image_init(unsafe { &mut *wpi.cast::<MaybeUninit<WebPMuxImage>>() });

    // Loop over chunks.
    while data != end {
        // SAFETY: `chunk` is initialized, and `data` has `size` readable bytes remaining.
        if unsafe { chunk_verify_and_assign(&mut chunk, data, size, riff_size, copy_data) }
            != WebpMuxOk
        {
            // SAFETY: `chunk`, `wpi`, and `mux` are valid and exclusively owned here.
            return unsafe { goto_error(chunk, wpi, mux) };
        }
        // SAFETY: `chunk` is initialized and exclusively owned.
        let data_size = unsafe { chunk_disk_size(&chunk) };
        let id = chunk_get_id_from_tag(chunk.tag);
        match id {
            WebpChunkAlpha => {
                // SAFETY: `wpi` is live, aligned, initialized, and exclusively owned here.
                if !unsafe { (*wpi).alpha }.is_null() {
                    // SAFETY: `chunk`, `wpi`, and `mux` are valid and exclusively owned here.
                    return unsafe { goto_error(chunk, wpi, mux) }; // Consecutive ALPH chunks.
                }
                // SAFETY: `chunk` and `(*wpi).alpha` are initialized and exclusively owned here.
                if unsafe { chunk_set_head(&mut chunk, &mut (*wpi).alpha) } != WebpMuxOk {
                    // SAFETY: `chunk`, `wpi`, and `mux` are valid and exclusively owned here.
                    return unsafe { goto_error(chunk, wpi, mux) };
                }
                // SAFETY: `wpi` is live, aligned, initialized, and exclusively owned here.
                unsafe { (*wpi).is_partial = true }; // Waiting for a VP8 chunk.
            }
            WebpChunkImage => {
                // SAFETY: `chunk` and `(*wpi).img` are initialized and exclusively owned here.
                if unsafe { chunk_set_head(&mut chunk, &mut (*wpi).img) } != WebpMuxOk {
                    // SAFETY: `chunk`, `wpi`, and `mux` are valid and exclusively owned here.
                    return unsafe { goto_error(chunk, wpi, mux) };
                }
                // SAFETY: `wpi` is live, aligned, initialized, and exclusively owned here.
                if !unsafe { mux_image_finalize(wpi) } {
                    // SAFETY: `chunk`, `wpi`, and `mux` are valid and exclusively owned here.
                    return unsafe { goto_error(chunk, wpi, mux) };
                }
                // SAFETY: `wpi` is live, aligned, initialized, and exclusively owned here.
                unsafe { (*wpi).is_partial = false }; // wpi is completely filled.
                                                      // Add this to (*mux).images list.
                                                      // SAFETY: `wpi` and `mux` are live, aligned, initialized, and exclusively owned.
                if unsafe { mux_image_push(wpi, &mut (*mux).images) } != WebpMuxOk {
                    // SAFETY: `chunk`, `wpi`, and `mux` are valid and exclusively owned here.
                    return unsafe { goto_error(chunk, wpi, mux) };
                }
                // SAFETY: `wpi` is the live, aligned, exclusively owned `WebPMuxImage`
                // allocation from `webp_safe_malloc` above.
                mux_image_init(unsafe { &mut *wpi.cast::<MaybeUninit<WebPMuxImage>>() }); // Reset for reading next image.
            }
            WebpChunkAnmf => {
                // SAFETY: `wpi` is live, aligned, initialized, and exclusively owned here.
                if unsafe { (*wpi).is_partial } {
                    // SAFETY: `chunk`, `wpi`, and `mux` are valid and exclusively owned here.
                    return unsafe { goto_error(chunk, wpi, mux) }; // Previous wpi is still incomplete.
                }
                // SAFETY: `chunk` and `wpi` are live, aligned, initialized, and exclusively owned.
                if !unsafe { mux_image_parse(&chunk, copy_data, wpi) } {
                    // SAFETY: `chunk`, `wpi`, and `mux` are valid and exclusively owned here.
                    return unsafe { goto_error(chunk, wpi, mux) };
                }
                // SAFETY: `chunk` is initialized and exclusively owned here.
                unsafe { chunk_release(&mut chunk) };
                // Add this to (*mux).images list.
                // SAFETY: `wpi` and `mux` are live, aligned, initialized, and exclusively owned.
                if unsafe { mux_image_push(wpi, &mut (*mux).images) } != WebpMuxOk {
                    // SAFETY: `chunk`, `wpi`, and `mux` are valid and exclusively owned here.
                    return unsafe { goto_error(chunk, wpi, mux) };
                }
                // SAFETY: `wpi` is the live, aligned, exclusively owned `WebPMuxImage`
                // allocation from `webp_safe_malloc` above.
                mux_image_init(unsafe { &mut *wpi.cast::<MaybeUninit<WebPMuxImage>>() }); // Reset for reading next image.
            }
            _ => {
                // A non-image chunk.
                // SAFETY: `wpi` is live, aligned, initialized, and exclusively owned here.
                if unsafe { (*wpi).is_partial } {
                    // SAFETY: `chunk`, `wpi`, and `mux` are valid and exclusively owned here.
                    return unsafe { goto_error(chunk, wpi, mux) }; // Encountered a non-image chunk before
                                                                   // getting all chunks of an image.
                }
                if chunk_list_ends[id as usize].is_null() {
                    // SAFETY: `mux` is non-null, aligned, initialized, and exclusively owned here.
                    chunk_list_ends[id as usize] = unsafe { mux_get_chunk_list_from_id(mux, id) };
                    // List to add this chunk.
                }
                // SAFETY: `chunk` is initialized and `chunk_list_ends[id as usize]` points to a
                // valid chunk list head/tail pointer inside `mux`.
                if unsafe { chunk_append(&mut chunk, &mut chunk_list_ends[id as usize]) }
                    != WebpMuxOk
                {
                    // SAFETY: `chunk`, `wpi`, and `mux` are valid and exclusively owned here.
                    return unsafe { goto_error(chunk, wpi, mux) };
                }
                if id == WebpChunkVp8x {
                    // grab global specs
                    if chunk.data.size < VP8X_CHUNK_SIZE {
                        // SAFETY: `chunk`, `wpi`, and `mux` are valid and exclusively owned here.
                        return unsafe { goto_error(chunk, wpi, mux) };
                    }
                    // SAFETY: `chunk.data.size >= VP8X_CHUNK_SIZE` (10), so `data` has at least
                    // `CHUNK_HEADER_SIZE + VP8X_CHUNK_SIZE` (18) readable bytes, covering offsets
                    // 12..15 and 15..18; `mux` is live, aligned, and exclusively owned.
                    unsafe {
                        (*mux).canvas_width = get_le24(data.add(12)) + 1;
                        (*mux).canvas_height = get_le24(data.add(15)) + 1;
                    }
                }
            }
        }
        // SAFETY: `chunk_verify_and_assign` verified `data_size <= size`, so advancing `data` by
        // `data_size` stays within (or one past the end of) the live bitstream allocation.
        data = unsafe { data.add(data_size) };
        size -= data_size;
        // SAFETY: `chunk` is exclusively owned and valid for writes of `size_of::<WebPChunk>()`.
        unsafe { chunk_init(&mut chunk) };
    }

    // Incomplete image.
    // SAFETY: `wpi` is live, aligned, initialized, and exclusively owned here.
    if unsafe { (*wpi).is_partial } {
        // SAFETY: `chunk`, `wpi`, and `mux` are valid and exclusively owned here.
        return unsafe { goto_error(chunk, wpi, mux) };
    }

    // Validate mux if complete.
    // SAFETY: `mux` is live, aligned, initialized, and exclusively owned here.
    if unsafe { mux_validate(mux) } != WebpMuxOk {
        // SAFETY: `chunk`, `wpi`, and `mux` are valid and exclusively owned here.
        return unsafe { goto_error(chunk, wpi, mux) };
    }

    // SAFETY: `wpi` was allocated via `webp_safe_malloc` and is exclusively owned here.
    unsafe { mux_image_delete(wpi) };
    return mux; // All OK;

    /// Something bad happened.
    ///
    /// # Safety
    ///
    /// `chunk` must be initialized, `wpi` must be null or a `webp_safe_malloc`-allocated
    /// `WebPMuxImage` exclusively owned by the caller, and `mux` must be null or a
    /// `webp_mux_new`-allocated `WebPMux` exclusively owned by the caller.
    unsafe fn goto_error(
        mut chunk: WebPChunk,
        wpi: *mut WebPMuxImage,
        mux: *mut WebPMux,
    ) -> *mut WebPMux {
        // SAFETY: `chunk` is an owned local `WebPChunk`.
        unsafe { chunk_release(&mut chunk) };
        // SAFETY: By `# Safety`, `wpi` is null or exclusively owned from `webp_safe_malloc`.
        unsafe { mux_image_delete(wpi) };
        // SAFETY: By `# Safety`, `mux` is null or exclusively owned from `webp_mux_new`.
        unsafe { WebPMuxDelete(mux) };
        ptr::null_mut()
    }
}

//------------------------------------------------------------------------------
// Get API(s).

/// Validates that the given mux has a single image.
pub unsafe fn validate_for_single_image(mux: *const WebPMux) -> WebPMuxError {
    unsafe {
        let num_images: i32 = mux_image_count((*mux).images, WebpChunkImage);
        let num_frames: i32 = mux_image_count((*mux).images, WebpChunkAnmf);

        if num_images == 0 {
            // No images in mux.
            WebpMuxNotFound
        } else if num_images == 1 && num_frames == 0 {
            // Valid case (single image).
            WebpMuxOk
        } else {
            // Frame case OR an invalid mux.
            WebpMuxInvalidArgument
        }
    }
}

/// Get the canvas width, height and flags after validating that VP8X/VP8/VP8L
/// chunk and canvas size are valid.
pub unsafe fn mux_get_canvas_info(
    mux: *const WebPMux,
    width: *mut i32,
    height: *mut i32,
    flags: *mut u32,
) -> WebPMuxError {
    unsafe {
        let mut w;
        let mut h;
        let mut f: u32 = 0;
        let mut data: mux_types::WebPData = Default::default();

        // Check if VP8X chunk is present.
        if mux_get(mux, IdxVp8x, 1, &mut data) == WebpMuxOk {
            if data.size < VP8X_CHUNK_SIZE {
                return WebpMuxBadData;
            }
            f = get_le32(data.bytes.wrapping_add(0));
            w = get_le24(data.bytes.wrapping_add(4)) + 1;
            h = get_le24(data.bytes.wrapping_add(7)) + 1;
        } else {
            let wpi: *mut WebPMuxImage = (*mux).images;
            // Grab user-forced canvas size as default.
            w = (*mux).canvas_width;
            h = (*mux).canvas_height;

            if w == 0 && h == 0 && validate_for_single_image(mux) == WebpMuxOk {
                // single image and not forced canvas size => use dimension of first frame
                debug_assert!(!wpi.is_null());
                w = (*wpi).width;
                h = (*wpi).height;
            }
            if !wpi.is_null() {
                if (*wpi).has_alpha {
                    f |= mux_types::WebPFeatureFlags::AlphaFlag as u32;
                }
            }
        }
        if w as u64 * h as u64 >= MAX_IMAGE_AREA {
            return WebpMuxBadData;
        }
        if !width.is_null() {
            *width = w;
        }
        if !height.is_null() {
            *height = h;
        }
        if !flags.is_null() {
            *flags = f;
        }
        WebpMuxOk
    }
}

/// Gets the canvas size from the mux object.
/// Note: This method assumes that the VP8X chunk, if present, is up-to-date.
/// That is, the mux object hasn't been modified since the last call to
/// WebPMuxAssemble() or WebPMuxCreate().
/// Parameters:
///   mux - (in) object from which the canvas size is to be fetched
///   width - (out) canvas width
///   height - (out) canvas height
/// Returns:
///   WebpMuxInvalidArgument - if mux, width or height is NULL.
///   WebpMuxBadData - if VP8X/VP8/VP8L chunk or canvas size is invalid.
///   WebpMuxOk - on success.
#[unsafe(export_name = prefix!(WebPMuxGetCanvasSize))]
pub unsafe extern "C" fn WebPMuxGetCanvasSize(
    mux: *const WebPMux,
    width: *mut c_int,
    height: *mut c_int,
) -> WebPMuxError {
    unsafe {
        if mux.is_null() || width.is_null() || height.is_null() {
            return WebPMuxError::WebpMuxInvalidArgument;
        }
        mux_get_canvas_info(mux, width, height, ptr::null_mut())
    }
}

/// Gets the feature flags from the mux object.
/// Note: This method assumes that the VP8X chunk, if present, is up-to-date.
/// That is, the mux object hasn't been modified since the last call to
/// WebPMuxAssemble() or WebPMuxCreate().
/// Parameters:
///   mux - (in) object from which the features are to be fetched
///   flags - (out) the flags specifying which features are present in the
///           mux object. This will be an OR of various flag values.
///           Enum 'WebPFeatureFlags' can be used to test individual flag values.
/// Returns:
///   WebpMuxInvalidArgument - if mux or flags is NULL.
///   WebpMuxBadData - if VP8X/VP8/VP8L chunk or canvas size is invalid.
///   WebpMuxOk - on success.
#[unsafe(export_name = prefix!(WebPMuxGetFeatures))]
pub unsafe extern "C" fn WebPMuxGetFeatures(mux: *mut WebPMux, flags: *mut u32) -> WebPMuxError {
    unsafe {
        if mux.is_null() || flags.is_null() {
            return WebpMuxInvalidArgument;
        }
        return mux_get_canvas_info(mux, ptr::null_mut(), ptr::null_mut(), flags);
    }
}

unsafe fn emit_vp8x_chunk(
    dst: *mut u8,
    width: c_int,
    height: c_int,
    flags: mux_types::WebPFeatureFlags,
) -> *mut u8 {
    unsafe {
        let vp8x_size = CHUNK_HEADER_SIZE + VP8X_CHUNK_SIZE;
        debug_assert!(width >= 1 && height >= 1);
        debug_assert!(width <= MAX_CANVAS_SIZE as c_int && height <= MAX_CANVAS_SIZE as c_int);
        debug_assert!((width as u64 * height as u64) < MAX_IMAGE_AREA);
        put_le32(dst, mkfourcc(b'V', b'P', b'8', b'X'));
        put_le32(dst.add(TAG_SIZE), VP8X_CHUNK_SIZE as u32);
        put_le32(dst.add(CHUNK_HEADER_SIZE), flags as u32);
        put_le24(dst.add(CHUNK_HEADER_SIZE + 4), width - 1);
        put_le24(dst.add(CHUNK_HEADER_SIZE + 7), height - 1);
        dst.add(vp8x_size)
    }
}

/// Assemble a single image WebP bitstream from 'wpi'.
unsafe fn synthesize_bitstream(
    wpi: *const WebPMuxImage,
    bitstream: &mut mux_types::WebPData,
) -> WebPMuxError {
    unsafe {
        // Allocate data.
        let need_vp8x = !(*wpi).alpha.is_null();
        let vp8x_size = if need_vp8x { CHUNK_HEADER_SIZE + VP8X_CHUNK_SIZE } else { 0 };
        let alpha_size = if need_vp8x { chunk_disk_size((*wpi).alpha) } else { 0 };
        // Note: No need to output ANMF chunk for a single image.
        let size = RIFF_HEADER_SIZE + vp8x_size + alpha_size + chunk_disk_size((*wpi).img);
        let data = webp_safe_malloc(1, size) as *mut u8;
        if data.is_null() {
            return WebpMuxMemoryError;
        }

        // There should be at most one alpha chunk and exactly one img chunk.
        debug_assert!((*wpi).alpha.is_null() || (*(*wpi).alpha).next.is_null());
        debug_assert!(!(*wpi).img.is_null() && (*(*wpi).img).next.is_null());

        // Main RIFF header.
        let mut dst = mux_emit_riff_header(data, size);

        if need_vp8x {
            dst = emit_vp8x_chunk(
                dst,
                (*wpi).width,
                (*wpi).height,
                mux_types::WebPFeatureFlags::AlphaFlag,
            ); // VP8X.
            dst = chunk_list_emit((*wpi).alpha, dst); // ALPH.
        }

        // Bitstream.
        dst = chunk_list_emit((*wpi).img, dst);
        debug_assert!(dst == data.add(size));

        // Output.
        bitstream.bytes = data;
        bitstream.size = size;
        WebpMuxOk
    }
}

/// Gets a reference to the data of the chunk with id 'fourcc' in the mux object.
/// The caller should NOT free the returned data.
/// The returned reference points to storage owned by 'mux' and is only valid
/// until the next call that modifies 'mux' or until WebPMuxDelete(). In
/// particular, it must not be passed back to WebPMuxSetChunk() for any value of
/// 'copy_data': that call deletes any existing chunk with the same 'fourcc',
/// releasing the referenced storage, before storing the new data.
/// Parameters:
///   mux - (in) object from which the chunk data is to be fetched
///   fourcc - (in) a character array containing the fourcc of the chunk;
///            e.g., "ICCP", "XMP ", "EXIF" etc.
///   chunk_data - (out) returned chunk data
/// Returns:
///   WebpMuxInvalidArgument - if mux, fourcc or chunk_data is NULL
///                            or if fourcc corresponds to an image chunk.
///   WebpMuxNotFound - If mux does not contain a chunk with the given id.
///   WebpMuxOk - on success.
#[unsafe(export_name = prefix!(WebPMuxGetChunk))]
pub unsafe extern "C" fn WebPMuxGetChunk(
    mux: *const WebPMux,
    fourcc: *const c_char,
    chunk_data: *mut mux_types::WebPData,
) -> WebPMuxError {
    unsafe {
        if mux.is_null() || fourcc.is_null() || chunk_data.is_null() {
            return WebpMuxInvalidArgument;
        }
        mux_types::webp_data_init(chunk_data);
        let idx = chunk_get_index_from_fourcc(fourcc as *const u8);
        debug_assert!(idx != IdxLastChunk);
        if is_wpi(kChunks[idx as usize].id) {
            // An image chunk.
            return WebpMuxInvalidArgument;
        } else if idx != IdxUnknown {
            // A known chunk type.
            return mux_get(mux, idx, 1, chunk_data);
        } else {
            // An unknown chunk type.
            let chunk = chunk_search_list(
                (*mux).unknown,
                1,
                chunk_get_tag_from_fourcc(fourcc as *const u8),
            );
            if chunk.is_null() {
                return WebpMuxNotFound;
            }
            *chunk_data = (*chunk).data;
            return WebpMuxOk;
        }
    }
}

/// # Safety
/// The caller must ensure that for the duration of the call:
/// - `wpi.img` is non-null, aligned, dereferenceable for reads of an initialized `WebPChunk` with
///   `next.is_null()`, and not mutated through any alias; when `data.size > 0`, its `data.bytes`
///   is non-null and valid for reads of `data.size` bytes.
/// - `wpi.alpha` is either null or satisfies the same requirements as `wpi.img`.
unsafe fn mux_get_image_internal(wpi: &WebPMuxImage, info: &mut WebPMuxFrameInfo) -> WebPMuxError {
    // Set some defaults for unrelated fields.
    info.x_offset = 0;
    info.y_offset = 0;
    info.duration = 1;
    info.dispose_method = mux_types::WebPMuxAnimDispose::WebpMuxDisposeNone;
    info.blend_method = mux_types::WebPMuxAnimBlend::WebpMuxBlend;
    // Extract data for related fields.
    // SAFETY: Caller guarantees `wpi.img` points to a valid initialized `WebPChunk`.
    info.id = chunk_get_id_from_tag(unsafe { (*wpi.img).tag });
    // SAFETY: Caller guarantees `wpi` has valid `img` and optional `alpha` chunks.
    unsafe { synthesize_bitstream(wpi, &mut info.bitstream) }
}

unsafe fn mux_get_frame_internal(
    wpi: *const WebPMuxImage,
    frame: *mut WebPMuxFrameInfo,
) -> WebPMuxError {
    unsafe {
        let is_frame = (*(*wpi).header).tag == kChunks[IdxAnmf as usize].tag;
        if !is_frame {
            return WebpMuxInvalidArgument;
        }
        debug_assert!(!(*wpi).header.is_null()); // Already checked by WebPMuxGetFrame().
                                                 // Get frame chunk.
        let frame_data = &(*(*wpi).header).data;
        if (*frame_data).size < kChunks[IdxAnmf as usize].size as size_t {
            return WebpMuxBadData;
        }
        // Extract info.
        (*frame).x_offset = 2 * get_le24((*frame_data).bytes.add(0));
        (*frame).y_offset = 2 * get_le24((*frame_data).bytes.add(3));
        {
            let bits = *(*frame_data).bytes.add(15);
            (*frame).duration = get_le24((*frame_data).bytes.add(12));
            (*frame).dispose_method = if (bits & 1) != 0 {
                mux_types::WebPMuxAnimDispose::WebpMuxDisposeBackground
            } else {
                mux_types::WebPMuxAnimDispose::WebpMuxDisposeNone
            };
            (*frame).blend_method = if (bits & 2) != 0 {
                mux_types::WebPMuxAnimBlend::WebpMuxNoBlend
            } else {
                mux_types::WebPMuxAnimBlend::WebpMuxBlend
            };
        }
        (*frame).id = chunk_get_id_from_tag((*(*wpi).header).tag);
        synthesize_bitstream(wpi, &mut (*frame).bitstream)
    }
}

/// Gets the nth frame from the mux object.
/// The content of 'frame->bitstream' is allocated using WebPMalloc(), and NOT
/// owned by the 'mux' object. It MUST be deallocated by the caller by calling
/// WebPDataClear().
/// nth=0 has a special meaning - last position.
/// Parameters:
///   mux - (in) object from which the info is to be fetched
///   nth - (in) index of the frame in the mux object
///   frame - (out) data of the returned frame
/// Returns:
///   WebpMuxInvalidArgument - if mux or frame is NULL.
///   WebpMuxNotFound - if there are less than nth frames in the mux object.
///   WebpMuxBadData - if nth frame chunk in mux is invalid.
///   WebpMuxMemoryError - on memory allocation error.
///   WebpMuxOk - on success.
#[unsafe(export_name = prefix!(WebPMuxGetFrame))]
pub unsafe extern "C" fn WebPMuxGetFrame(
    mux: *mut WebPMux,
    nth: u32,
    frame: *mut WebPMuxFrameInfo,
) -> WebPMuxError {
    unsafe {
        let mut wpi = MaybeUninit::<*mut WebPMuxImage>::uninit();
        if mux.is_null() || frame.is_null() {
            return WebpMuxInvalidArgument;
        }
        ptr::write_bytes(frame, 0, 1);

        // Get the nth WebPMuxImage.
        let err = mux_image_get_nth(&mut (*mux).images, nth, wpi.as_mut_ptr());
        if err != WebpMuxOk {
            return err;
        }
        let wpi = wpi.assume_init();

        // Get frame info.
        if (*wpi).header.is_null() {
            // SAFETY: By `WebPMuxGetFrame`'s caller contract, `frame` is aligned and exclusively
            // accessible (not aliasing `wpi`), and `ptr::write_bytes` zero-initialized it (0 is a
            // valid discriminant for `WebPChunkId`, `WebPMuxAnimDispose`, and `WebPMuxAnimBlend`).
            // `wpi` is aligned, initialized, and not mutated during the call, and `mux`'s image
            // list invariant ensures `wpi.img` and optional `wpi.alpha` are valid single-element
            // `WebPChunk`s with readable `data.bytes` of length `data.size`.
            return mux_get_image_internal(&*wpi, &mut *frame);
        } else {
            return mux_get_frame_internal(wpi, frame);
        }
    }
}

/// Gets the animation parameters from the mux object.
/// Parameters:
///   mux - (in) object from which the animation parameters to be fetched
///   params - (out) animation parameters extracted from the ANIM chunk
/// Returns:
///   WebpMuxInvalidArgument - if mux or params is NULL.
///   WebpMuxNotFound - if ANIM chunk is not present in mux object.
///   WebpMuxOk - on success.
#[unsafe(export_name = prefix!(WebPMuxGetAnimationParams))]
pub unsafe extern "C" fn WebPMuxGetAnimationParams(
    mux: *const WebPMux,
    params: *mut WebPMuxAnimParams,
) -> WebPMuxError {
    unsafe {
        let mut anim = MaybeUninit::<mux_types::WebPData>::uninit();

        if mux.is_null() || params.is_null() {
            return WebpMuxInvalidArgument;
        }

        let err = mux_get(mux, IdxAnim, 1, anim.as_mut_ptr());
        if err != WebpMuxOk {
            return err;
        }
        let anim = anim.assume_init();
        if anim.size < kChunks[IdxAnim as usize].size as size_t {
            return WebpMuxBadData;
        }
        (*params).bgcolor = get_le32(anim.bytes);
        (*params).loop_count = get_le16(anim.bytes.add(4));

        WebpMuxOk
    }
}

/// Get chunk index from chunk id. Returns IdxNil if not found.
fn chunk_get_index_from_id(id: WebPChunkId) -> ChunkIndex {
    let mut i = 0;
    while kChunks[i].id != WebpChunkNil {
        if id == kChunks[i].id {
            return usize_to_chunk_index(i).unwrap_or(IdxNil);
        }
        i += 1
    }
    IdxNil
}

/// Count number of chunks matching 'tag' in the 'chunk_list'.
/// If tag == NIL_TAG, any tag will be matched.
pub unsafe fn count_chunks(chunk_list: *mut WebPChunk, tag: u32) -> i32 {
    unsafe {
        let mut count = 0;
        let mut current: *mut WebPChunk = chunk_list;
        while !current.is_null() {
            if tag == NIL_TAG || (*current).tag == tag {
                count += 1; // Count chunks whose tags match.
            }
            current = (*current).next;
        }
        return count;
    }
}

/// Gets number of chunks with the given 'id' in the mux object.
/// Parameters:
///   mux - (in) object from which the info is to be fetched
///   id - (in) chunk id specifying the type of chunk
///   num_elements - (out) number of chunks with the given chunk id
/// Returns:
///   WebpMuxInvalidArgument - if mux, or num_elements is NULL.
///   WebpMuxOk - on success.
#[unsafe(export_name = prefix!(WebPMuxNumChunks))]
pub unsafe extern "C" fn WebPMuxNumChunks(
    mux: *mut WebPMux,
    id: c_int,
    num_elements: *mut i32,
) -> WebPMuxError {
    unsafe {
        if mux.is_null() || num_elements.is_null() {
            return WebpMuxInvalidArgument;
        }
        let id = WebPChunkId::from(id);
        if is_wpi(id) {
            *num_elements = mux_image_count((*mux).images, id);
        } else {
            let chunk_list = mux_get_chunk_list_from_id(mux, id);
            let idx = chunk_get_index_from_id(id);
            *num_elements = count_chunks(*chunk_list, kChunks[idx as usize].tag);
        }
        WebpMuxOk
    }
}

//------------------------------------------------------------------------------

#[cfg(test)]
mod tests {

    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_validate_for_single_image() -> Result<()> {
        let mut mux = WebPMux {
            images: ptr::null_mut(),
            iccp: ptr::null_mut(),
            exif: ptr::null_mut(),
            xmp: ptr::null_mut(),
            anim: ptr::null_mut(),
            vp8x: ptr::null_mut(),
            unknown: ptr::null_mut(),
            canvas_width: 0,
            canvas_height: 0,
        };
        unsafe {
            // No images -> NOT_FOUND
            verify_eq!(validate_for_single_image(&mut mux), WebpMuxNotFound)?;

            let mut chunk = WebPChunk { tag: kChunks[IdxVp8 as usize].tag, ..Default::default() };
            let mut wpi = WebPMuxImage { img: &mut chunk, ..Default::default() };
            mux.images = &mut wpi;

            // One image -> OK
            verify_eq!(validate_for_single_image(&mut mux), WebpMuxOk)?;

            let mut chunk2 = WebPChunk { tag: kChunks[IdxVp8l as usize].tag, ..Default::default() };
            let mut wpi2 = WebPMuxImage { img: &mut chunk2, ..Default::default() };
            #[allow(unused_assignments)] // False positive due to pointer usage.
            {
                wpi.next = &mut wpi2;
            }

            // Two images -> INVALID_ARGUMENT
            verify_eq!(validate_for_single_image(&mut mux), WebpMuxInvalidArgument)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_mux_get() -> Result<()> {
        let mut mux = WebPMux {
            images: ptr::null_mut(),
            iccp: ptr::null_mut(),
            exif: ptr::null_mut(),
            xmp: ptr::null_mut(),
            anim: ptr::null_mut(),
            vp8x: ptr::null_mut(),
            unknown: ptr::null_mut(),
            canvas_width: 0,
            canvas_height: 0,
        };
        let mut chunk = WebPChunk::default();
        chunk.tag = kChunks[IdxIccp as usize].tag;
        chunk.data.size = 10;
        chunk.data.bytes = b"iccp_data".as_ptr();
        mux.iccp = &mut chunk;

        let mut data = mux_types::WebPData::default();
        unsafe {
            let res = mux_get(&mut mux, IdxIccp, 1, &mut data);
            verify_eq!(res, WebpMuxOk)?;
            verify_eq!(data.size, 10)?;
            verify_eq!(data.bytes, chunk.data.bytes)?;

            let res_not_found = mux_get(&mut mux, IdxExif, 1, &mut data);
            verify_eq!(res_not_found, WebpMuxNotFound)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_mux_get_canvas_info() -> Result<()> {
        let mut mux = WebPMux {
            images: ptr::null_mut(),
            iccp: ptr::null_mut(),
            exif: ptr::null_mut(),
            xmp: ptr::null_mut(),
            anim: ptr::null_mut(),
            vp8x: ptr::null_mut(),
            unknown: ptr::null_mut(),
            canvas_width: 320,
            canvas_height: 240,
        };
        let mut w = 0;
        let mut h = 0;
        let mut f = 0;
        unsafe {
            let res = mux_get_canvas_info(&mut mux, &mut w, &mut h, &mut f);
            verify_eq!(res, WebpMuxOk)?;
            verify_eq!(w, 320)?;
            verify_eq!(h, 240)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_count_chunks() -> Result<()> {
        let mut chunk3 = WebPChunk { tag: 456, ..Default::default() };
        let mut chunk2 = WebPChunk { tag: 123, next: &mut chunk3, ..Default::default() };
        let mut chunk1 = WebPChunk { tag: 123, next: &mut chunk2, ..Default::default() };

        unsafe {
            verify_eq!(count_chunks(&mut chunk1, 123), 2)?;
            verify_eq!(count_chunks(&mut chunk1, 456), 1)?;
            verify_eq!(count_chunks(&mut chunk1, NIL_TAG), 3)?;
            verify_eq!(count_chunks(ptr::null_mut(), 123), 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_web_pmux_get_features() -> Result<()> {
        let mut mux = WebPMux {
            images: ptr::null_mut(),
            iccp: ptr::null_mut(),
            exif: ptr::null_mut(),
            xmp: ptr::null_mut(),
            anim: ptr::null_mut(),
            vp8x: ptr::null_mut(),
            unknown: ptr::null_mut(),
            canvas_width: 0,
            canvas_height: 0,
        };
        let mut flags = 0;
        unsafe {
            let res = WebPMuxGetFeatures(&mut mux, &mut flags);
            verify_eq!(res, WebpMuxOk)?;
            verify_eq!(flags, 0)?;
        }

        // now check with non-null vp8x chunk
        let mut vp8x_chunk = WebPChunk::default();
        let vp8x_data: [u8; 10] = [2, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        vp8x_chunk.tag = kChunks[IdxVp8x as usize].tag;
        vp8x_chunk.data.size = 10;
        vp8x_chunk.data.bytes = vp8x_data.as_ptr();
        mux.vp8x = &mut vp8x_chunk;
        unsafe {
            let res = WebPMuxGetFeatures(&mut mux, &mut flags);
            verify_eq!(res, WebpMuxOk)?;
            verify_eq!(flags, 2)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_chunk_get_index_from_id() -> Result<()> {
        verify_eq!(chunk_get_index_from_id(WebpChunkVp8x), IdxVp8x)?;
        verify_eq!(chunk_get_index_from_id(WebpChunkIccp), IdxIccp)?;
        verify_eq!(chunk_get_index_from_id(WebpChunkNil), IdxNil)?;
        Ok(())
    }

    #[gtest]
    fn test_web_pmux_num_chunks() -> Result<()> {
        let mut mux = WebPMux {
            images: ptr::null_mut(),
            iccp: ptr::null_mut(),
            exif: ptr::null_mut(),
            xmp: ptr::null_mut(),
            anim: ptr::null_mut(),
            vp8x: ptr::null_mut(),
            unknown: ptr::null_mut(),
            canvas_width: 0,
            canvas_height: 0,
        };
        let mut num = 0;
        unsafe {
            let res = WebPMuxNumChunks(&mut mux, WebpChunkIccp as c_int, &mut num);
            verify_eq!(res, WebpMuxOk)?;
            verify_eq!(num, 0)?;

            // Add an ICCP chunk.
            let mut iccp_chunk = WebPChunk::default();
            iccp_chunk.tag = kChunks[IdxIccp as usize].tag;
            mux.iccp = &mut iccp_chunk;
            let res = WebPMuxNumChunks(&mut mux, WebpChunkIccp as c_int, &mut num);
            verify_eq!(res, WebpMuxOk)?;
            verify_eq!(num, 1)?;

            // Add an image chunk.
            let mut img_chunk = WebPChunk::default();
            img_chunk.tag = kChunks[IdxVp8 as usize].tag;
            let mut wpi = WebPMuxImage::default();
            wpi.img = &mut img_chunk;
            mux.images = &mut wpi;
            let res = WebPMuxNumChunks(&mut mux, WebpChunkImage as c_int, &mut num);
            verify_eq!(res, WebpMuxOk)?;
            verify_eq!(num, 1)?;
        }
        Ok(())
    }
}
