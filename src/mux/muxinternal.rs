// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Internal objects and utils for mux.

use super::muxi::{
    chunk_disk_size, usize_to_chunk_index, ChunkIndex, ChunkInfo, WebPChunk, WebPMux, WebPMuxImage,
    MUX_MAJ_VERSION, MUX_MIN_VERSION, MUX_REV_VERSION, NIL_TAG,
};
use super::muxread::*;
use crate::utils::{put_le32, webp_safe_free, webp_safe_malloc};
use crate::webp::{
    format_constants,
    mux::{WebPChunkId, WebPChunkId::*, WebPMuxError},
    mux_types,
    mux_types::WebPFeatureFlags,
};
use libc::{c_void, size_t};
use std::mem::MaybeUninit;
use std::ptr::{self, NonNull};

const UNDEFINED_CHUNK_SIZE: u32 = u32::MAX;

const TAG_SIZE: usize = 4;

pub static kChunks: [ChunkInfo; 11] = [
    ChunkInfo {
        tag: format_constants::mkfourcc(b'V', b'P', b'8', b'X'),
        id: WebpChunkVp8x,
        size: format_constants::VP8X_CHUNK_SIZE as u32,
    },
    ChunkInfo {
        tag: format_constants::mkfourcc(b'I', b'C', b'C', b'P'),
        id: WebpChunkIccp,
        size: UNDEFINED_CHUNK_SIZE,
    },
    ChunkInfo {
        tag: format_constants::mkfourcc(b'A', b'N', b'I', b'M'),
        id: WebpChunkAnim,
        size: format_constants::ANIM_CHUNK_SIZE as u32,
    },
    ChunkInfo {
        tag: format_constants::mkfourcc(b'A', b'N', b'M', b'F'),
        id: WebpChunkAnmf,
        size: format_constants::ANMF_CHUNK_SIZE as u32,
    },
    ChunkInfo {
        tag: format_constants::mkfourcc(b'A', b'L', b'P', b'H'),
        id: WebpChunkAlpha,
        size: UNDEFINED_CHUNK_SIZE,
    },
    ChunkInfo {
        tag: format_constants::mkfourcc(b'V', b'P', b'8', b' '),
        id: WebpChunkImage,
        size: UNDEFINED_CHUNK_SIZE,
    },
    ChunkInfo {
        tag: format_constants::mkfourcc(b'V', b'P', b'8', b'L'),
        id: WebpChunkImage,
        size: UNDEFINED_CHUNK_SIZE,
    },
    ChunkInfo {
        tag: format_constants::mkfourcc(b'E', b'X', b'I', b'F'),
        id: WebpChunkExif,
        size: UNDEFINED_CHUNK_SIZE,
    },
    ChunkInfo {
        tag: format_constants::mkfourcc(b'X', b'M', b'P', b' '),
        id: WebpChunkXmp,
        size: UNDEFINED_CHUNK_SIZE,
    },
    ChunkInfo { tag: NIL_TAG, id: WebpChunkUnknown, size: UNDEFINED_CHUNK_SIZE },
    ChunkInfo { tag: NIL_TAG, id: WebpChunkNil, size: UNDEFINED_CHUNK_SIZE },
];

//------------------------------------------------------------------------------

/// Returns the version number of the mux library, packed in hexadecimal using
/// 8bits for each of major/minor/revision. E.g: v2.5.7 is 0x020507.
#[unsafe(export_name = prefix!(WebPGetMuxVersion))]
pub extern "C" fn WebPGetMuxVersion() -> i32 {
    MUX_MAJ_VERSION << 16 | MUX_MIN_VERSION << 8 | MUX_REV_VERSION
}

//------------------------------------------------------------------------------
// Chunk object management.
//------------------------------------------------------------------------------
// Life of a chunk object.

/// Initialize.
pub unsafe fn chunk_init(chunk: *mut WebPChunk) {
    unsafe {
        debug_assert!(!chunk.is_null());
        *chunk = WebPChunk::default();
        (*chunk).tag = NIL_TAG;
    }
}

/// Releases chunk and returns chunk->next.
pub unsafe fn chunk_release(chunk: *mut WebPChunk) -> *mut WebPChunk {
    unsafe {
        if chunk.is_null() {
            return ptr::null_mut();
        }
        if (*chunk).owner != 0 {
            mux_types::webp_data_clear(&mut (*chunk).data);
        }
        let next = (*chunk).next;
        chunk_init(chunk);
        next
    }
}

//------------------------------------------------------------------------------
// Chunk misc methods.
use ChunkIndex::*;

/// Get chunk index from chunk tag. Returns IdxUnknown if not found.
pub fn chunk_get_index_from_tag(tag: u32) -> ChunkIndex {
    for i in 0..kChunks.len() {
        if kChunks[i].tag == NIL_TAG {
            break;
        }
        if kChunks[i].tag == tag {
            return usize_to_chunk_index(i).unwrap_or(IdxUnknown);
        }
    }
    IdxUnknown
}

/// Get chunk id from chunk tag. Returns WebpChunkUnknown if not found.
pub fn chunk_get_id_from_tag(tag: u32) -> WebPChunkId {
    for i in 0..kChunks.len() {
        if kChunks[i].tag == NIL_TAG {
            break;
        }
        if kChunks[i].tag == tag {
            return kChunks[i].id;
        }
    }
    WebpChunkUnknown
}

/// Convert a fourcc string to a tag.
pub unsafe fn chunk_get_tag_from_fourcc(fourcc: *const u8) -> u32 {
    unsafe {
        format_constants::mkfourcc(*fourcc.add(0), *fourcc.add(1), *fourcc.add(2), *fourcc.add(3))
    }
}

/// Get chunk index from fourcc. Returns IdxUnknown if given fourcc is unknown.
pub unsafe fn chunk_get_index_from_fourcc(fourcc: *const u8) -> ChunkIndex {
    unsafe {
        let tag: u32 = chunk_get_tag_from_fourcc(fourcc);
        chunk_get_index_from_tag(tag)
    }
}

//------------------------------------------------------------------------------
// Chunk search methods.

/// Returns next chunk in the chunk list with the given tag.
///
/// # Safety
///
/// The caller must ensure that, for the duration of the call:
/// - `chunk` is null or the head of a null-terminated singly linked list (`next`) where every
///   reachable `WebPChunk` pointer is properly aligned for `WebPChunk`, dereferenceable for reads
///   of `size_of::<WebPChunk>()` bytes within a single live allocation, and points to an
///   initialized `WebPChunk` (at least `tag` and `next` initialized).
/// - No reachable `WebPChunk` node is aliased by an active `&mut WebPChunk`, and no reachable node
///   is mutated through any alias or concurrently from another thread during traversal.
unsafe fn chunk_search_next_in_list(mut chunk: *mut WebPChunk, tag: u32) -> *mut WebPChunk {
    // SAFETY: `chunk` is checked non-null by the loop condition; by `# Safety`, `chunk` and every
    // reachable `(*chunk).next` are aligned for `WebPChunk`, dereferenceable for reads of
    // `size_of::<WebPChunk>()` bytes within a single live allocation, initialized (`tag` and
    // `next`), not aliased by an active `&mut WebPChunk`, and not mutated during traversal.
    while !chunk.is_null() && unsafe { (*chunk).tag } != tag {
        // SAFETY: Same preconditions as the loop condition above.
        chunk = unsafe { (*chunk).next };
    }
    chunk
}

/// Search for nth chunk with given 'tag' in the chunk list.
/// nth = 0 means "last of the list".
///
/// # Safety
///
/// The caller must ensure that, for the duration of the call:
/// - `first` is null or the head of a null-terminated singly linked list (`next`) where every
///   reachable `WebPChunk` pointer is properly aligned for `WebPChunk`, dereferenceable for reads
///   of `size_of::<WebPChunk>()` bytes within a single live allocation, and points to an
///   initialized `WebPChunk` (at least `tag` and `next` initialized).
/// - No reachable `WebPChunk` node is aliased by an active `&mut WebPChunk`, and no reachable node
///   is mutated through any alias or concurrently from another thread during traversal.
pub unsafe fn chunk_search_list(mut first: *mut WebPChunk, nth: u32, tag: u32) -> *mut WebPChunk {
    debug_assert!(nth > 0);
    let mut iter: u32 = nth.wrapping_sub(1);
    // SAFETY: By `# Safety`, `first` satisfies `chunk_search_next_in_list`'s preconditions.
    first = unsafe { chunk_search_next_in_list(first, tag) };
    if first.is_null() {
        return first;
    }
    while iter != 0 {
        // SAFETY: `first` is non-null and reachable from the input list; by `# Safety`, it is
        // aligned, dereferenceable for reads, initialized, and not aliased by `&mut` or mutated.
        let next = unsafe { (*first).next };
        // SAFETY: `next` is a tail of the same valid null-terminated list and satisfies `# Safety`.
        let next_chunk: *mut WebPChunk = unsafe { chunk_search_next_in_list(next, tag) };
        if next_chunk.is_null() {
            break;
        }
        first = next_chunk;
        iter = iter.wrapping_sub(1);
    }
    if (nth > 0) && (iter > 0) {
        ptr::null_mut()
    } else {
        first
    }
}

//------------------------------------------------------------------------------
// Chunk writer methods.
use WebPMuxError::*;

/// Fill the chunk with the given data.
pub unsafe fn chunk_assign_data(
    chunk: *mut WebPChunk,
    data: *const mux_types::WebPData,
    mut copy_data: i32,
    tag: u32,
) -> WebPMuxError {
    unsafe {
        // For internally allocated chunks, always copy data & make it owner of data.
        if tag == kChunks[IdxVp8x as usize].tag || tag == kChunks[IdxAnim as usize].tag {
            copy_data = 1;
        }

        chunk_release(chunk);
        if !data.is_null() {
            if copy_data != 0 {
                // Copy data.
                if !mux_types::webp_data_copy(data, &mut (*chunk).data) {
                    return WebpMuxMemoryError;
                }
                (*chunk).owner = 1; // Chunk is owner of data.
            } else {
                // Don't copy data.
                (*chunk).data = *data;
            }
        }
        (*chunk).tag = tag;
        WebpMuxOk
    }
}

/// Sets 'chunk' as the only element in 'chunk_list' if it is empty.
/// On success ownership is transferred from 'chunk' to the 'chunk_list'.
pub unsafe fn chunk_set_head(
    chunk: *mut WebPChunk,
    chunk_list: *mut *mut WebPChunk,
) -> WebPMuxError {
    unsafe {
        debug_assert!(!chunk_list.is_null());
        if !(*chunk_list).is_null() {
            return WebpMuxNotFound;
        }
        let new_chunk = webp_safe_malloc(1, std::mem::size_of::<WebPChunk>()) as *mut WebPChunk;
        if new_chunk.is_null() {
            return WebpMuxMemoryError;
        }
        *new_chunk = *chunk;
        (*chunk).owner = 0;
        (*new_chunk).next = ptr::null_mut();
        *chunk_list = new_chunk;
        WebpMuxOk
    }
}

/// Sets 'chunk' at last position in the 'chunk_list'.
/// On success ownership is transferred from 'chunk' to the 'chunk_list'.
/// *chunk_list also points towards the last valid element of the initial
/// *chunk_list.
pub unsafe fn chunk_append(
    chunk: *mut WebPChunk,
    chunk_list: *mut *mut *mut WebPChunk,
) -> WebPMuxError {
    unsafe {
        debug_assert!((!chunk_list.is_null()) && !(*chunk_list).is_null());
        if (**chunk_list).is_null() {
            chunk_set_head(chunk, *chunk_list)
        } else {
            let mut last_chunk = **chunk_list;
            while !((*last_chunk).next.is_null()) {
                last_chunk = (*last_chunk).next;
            }
            let err = chunk_set_head(chunk, &mut (*last_chunk).next);
            if err == WebpMuxOk {
                *chunk_list = &mut (*last_chunk).next;
            }
            err
        }
    }
}

//------------------------------------------------------------------------------
// Chunk deletion method(s)

/// Deletes given chunk & returns chunk->next.
pub unsafe fn chunk_delete(chunk: *mut WebPChunk) -> *mut WebPChunk {
    unsafe {
        let next: *mut WebPChunk = chunk_release(chunk);
        webp_safe_free(chunk as *mut c_void);
        next
    }
}

/// Deletes all chunks in the given chunk list.
pub unsafe fn chunk_list_delete(chunk_list: *mut *mut WebPChunk) {
    unsafe {
        while !(*chunk_list).is_null() {
            *chunk_list = chunk_delete(*chunk_list);
        }
    }
}

//------------------------------------------------------------------------------
// Chunk serialization methods.

/// Returns size of the chunk including chunk header and padding byte (if any).

fn chunk_emit(chunk: *const WebPChunk, dst: *mut u8) -> *mut u8 {
    debug_assert!(!chunk.is_null());
    let chunk_size: size_t = unsafe { (*chunk).data.size };
    unsafe {
        // Do not check chunk->tag != NIL as NIL_TAG could have been read from a file.
        put_le32(dst.add(0), (*chunk).tag);
        put_le32(dst.add(TAG_SIZE), chunk_size as u32);
        debug_assert!(u32::try_from(chunk_size).is_ok());
        if chunk_size > 0 {
            std::ptr::copy_nonoverlapping(
                (*chunk).data.bytes,
                dst.add(format_constants::CHUNK_HEADER_SIZE),
                chunk_size,
            );
        }
    }
    if (chunk_size & 1) != 0 {
        unsafe {
            dst.add(format_constants::CHUNK_HEADER_SIZE + chunk_size).write(0);
        }
        // Add padding.
    }
    unsafe { dst.add(chunk_disk_size(chunk)) }
}

/// Write out the given list of chunks into 'dst'.
pub unsafe fn chunk_list_emit(mut chunk_list: *const WebPChunk, mut dst: *mut u8) -> *mut u8 {
    unsafe {
        while !chunk_list.is_null() {
            dst = chunk_emit(chunk_list, dst);
            chunk_list = (*chunk_list).next;
        }
        dst
    }
}

/// Total size of a list of chunks.
pub unsafe fn chunk_list_disk_size(mut chunk_list: *const WebPChunk) -> size_t {
    unsafe {
        let mut size: size_t = 0;
        while !chunk_list.is_null() {
            size += chunk_disk_size(chunk_list);
            chunk_list = (*chunk_list).next;
        }
        size
    }
}

//------------------------------------------------------------------------------
// Life of a MuxImage object.

/// Initialize.
pub fn mux_image_init(wpi: &mut MaybeUninit<WebPMuxImage>) -> &mut WebPMuxImage {
    wpi.write(WebPMuxImage::default())
}

/// Releases image 'wpi' and returns wpi->next.
///
/// # Safety
///
/// The caller must ensure that, for the duration of the call:
/// - `wpi` is either null or properly aligned for `WebPMuxImage`, dereferenceable for reads and
///   writes of `size_of::<WebPMuxImage>()` bytes within a single live allocation, points to an
///   initialized `WebPMuxImage`, and is exclusively accessible (no aliasing or concurrent access).
/// - If `wpi` is non-null, each of its chunk list heads (`header`, `alpha`, `img`, `unknown`) is
///   null or a valid null-terminated singly linked list of `WebPChunk` nodes allocated via
///   `webp_safe_malloc` (with owned chunk data allocated via `WebPMalloc` / `webp_safe_malloc`),
///   exclusively owned by `wpi` so `chunk_list_delete` can release and free them.
pub unsafe fn mux_image_release(wpi: *mut WebPMuxImage) -> *mut WebPMuxImage {
    if wpi.is_null() {
        return ptr::null_mut();
    }
    // There should be at most one chunk of 'header', 'alpha', 'img' but we call
    // chunk_list_delete to be safe.
    // SAFETY: `wpi` is non-null; by `# Safety`, `wpi` is aligned, initialized, exclusively
    // accessible, and `(*wpi).header` is a valid exclusively owned chunk list.
    unsafe { chunk_list_delete(&mut (*wpi).header) };
    // SAFETY: Same preconditions as above for `(*wpi).alpha`.
    unsafe { chunk_list_delete(&mut (*wpi).alpha) };
    // SAFETY: Same preconditions as above for `(*wpi).img`.
    unsafe { chunk_list_delete(&mut (*wpi).img) };
    // SAFETY: Same preconditions as above for `(*wpi).unknown`.
    unsafe { chunk_list_delete(&mut (*wpi).unknown) };
    // SAFETY: `wpi` is non-null; by `# Safety`, it is aligned, dereferenceable for reads,
    // initialized, and exclusively accessible.
    let next = unsafe { (*wpi).next };
    // SAFETY: `wpi` is non-null; by `# Safety`, it is aligned for `WebPMuxImage`, dereferenceable
    // for writes of `size_of::<WebPMuxImage>()` bytes within a single live allocation, and
    // exclusively accessible for this call.
    let wpi_uninit = unsafe { &mut *wpi.cast::<MaybeUninit<WebPMuxImage>>() };
    mux_image_init(wpi_uninit);
    next
}

//------------------------------------------------------------------------------
// MuxImage search methods.

/// Get the non-null chunk list head within an image for the given chunk tag.
fn get_chunk_list_from_id(wpi: &WebPMuxImage, id: WebPChunkId) -> Option<NonNull<WebPChunk>> {
    let chunk = match id {
        WebpChunkAnmf => wpi.header,
        WebpChunkAlpha => wpi.alpha,
        WebpChunkImage => wpi.img,
        _ => ptr::null_mut(),
    };
    NonNull::new(chunk)
}

/// Count number of images matching the given tag id in the 'wpi_list'.
/// If id == WebpChunkNil, all images will be matched.
///
/// # Safety
///
/// The caller must ensure that, for the duration of the call:
/// - `wpi_list` is null or the head of a null-terminated singly linked list (`next`) where every
///   reachable `WebPMuxImage` pointer is properly aligned for `WebPMuxImage`, dereferenceable
///   within a live allocation, and points to an initialized `WebPMuxImage`.
/// - For every reachable `WebPMuxImage` node, each non-null chunk head pointer (`header`,
///   `alpha`, `img`) is properly aligned for `WebPChunk`, dereferenceable within a live
///   allocation, and points to an initialized `WebPChunk` (at least `tag` initialized).
/// - No reachable `WebPMuxImage` node is aliased by an active `&mut WebPMuxImage`, and neither
///   the nodes nor their referenced chunks are mutated through any alias or concurrently from
///   another thread.
pub unsafe fn mux_image_count(wpi_list: *mut WebPMuxImage, id: WebPChunkId) -> i32 {
    unsafe {
        let mut count = 0;
        let mut current: *mut WebPMuxImage = wpi_list;
        while !current.is_null() {
            if id == WebpChunkNil {
                count += 1; // Special case: count all images.
            } else {
                // SAFETY: `current` is checked non-null by `while !current.is_null()`; by
                // `# Safety`, it is aligned for `WebPMuxImage`, dereferenceable within a live
                // allocation, initialized, and not mutably aliased or concurrently mutated during
                // this borrow.
                if let Some(wpi_chunk) = get_chunk_list_from_id(&*current, id) {
                    // SAFETY: `wpi_chunk` is non-null (`NonNull`) and came from one of
                    // `current`'s chunk list heads (`header`, `alpha`, `img`); by `# Safety`, it
                    // is aligned for `WebPChunk`, dereferenceable within a live allocation,
                    // initialized (including `tag`), and not concurrently mutated.
                    let wpi_chunk_id = chunk_get_id_from_tag(wpi_chunk.as_ref().tag);
                    if wpi_chunk_id == id {
                        count += 1; // Count images with a matching 'id'.
                    }
                }
            }
            current = (*current).next;
        }
        count
    }
}

/// Outputs a pointer to 'prev_wpi->next',
/// where 'prev_wpi' is the pointer to the image at position (nth - 1).
/// Returns true if nth image was found.
#[must_use]
fn search_image_to_get_or_delete(
    mut wpi_list: *mut *mut WebPMuxImage,
    mut nth: u32,
    location: *mut *mut *mut WebPMuxImage,
) -> i32 {
    let mut count: u32 = 0;
    debug_assert!(!wpi_list.is_null());
    unsafe { *location = wpi_list };
    if nth == 0 {
        nth = unsafe { mux_image_count(*wpi_list, WebpChunkNil) as u32 };
        if nth == 0 {
            return 0; // Not found.
        }
    }
    while !unsafe { (*wpi_list).is_null() } {
        let cur_wpi = unsafe { *wpi_list };
        count += 1;
        if count == nth {
            return 1; // Found.
        }
        unsafe {
            wpi_list = &mut (*cur_wpi).next;
            *location = wpi_list;
        }
    }
    0 // Not found.
}

//------------------------------------------------------------------------------
// MuxImage writer methods.

/// Pushes 'wpi' at the end of 'wpi_list'.
pub unsafe fn mux_image_push(
    wpi: *mut WebPMuxImage,
    mut wpi_list: *mut *mut WebPMuxImage,
) -> WebPMuxError {
    unsafe {
        while !(*wpi_list).is_null() {
            let cur_wpi = *wpi_list;
            if (*cur_wpi).next.is_null() {
                break;
            }
            wpi_list = &mut (*cur_wpi).next;
        }
        let new_wpi = webp_safe_malloc(1, std::mem::size_of::<WebPMuxImage>()) as *mut WebPMuxImage;
        if new_wpi.is_null() {
            return WebpMuxMemoryError;
        }
        *new_wpi = *wpi;
        (*new_wpi).next = ptr::null_mut();
        if !(*wpi_list).is_null() {
            (*(*wpi_list)).next = new_wpi;
        } else {
            *wpi_list = new_wpi;
        }
        WebpMuxOk
    }
}

//------------------------------------------------------------------------------
// MuxImage deletion methods.

/// Delete image 'wpi' and return the next image in the list or NULL.
/// 'wpi' can be NULL.
pub unsafe fn mux_image_delete(wpi: *mut WebPMuxImage) -> *mut WebPMuxImage {
    unsafe {
        let next: *mut WebPMuxImage = mux_image_release(wpi);
        webp_safe_free(wpi as *mut c_void);
        next
    }
}

/// Delete nth image in the image list.
pub unsafe fn mux_image_delete_nth(mut wpi_list: *mut *mut WebPMuxImage, nth: u32) -> WebPMuxError {
    unsafe {
        debug_assert!(!wpi_list.is_null());
        if search_image_to_get_or_delete(wpi_list, nth, &mut wpi_list) == 0 {
            return WebpMuxNotFound;
        }
        *wpi_list = mux_image_delete(*wpi_list);
        WebpMuxOk
    }
}

//------------------------------------------------------------------------------
// MuxImage reader methods.

/// Get nth image in the image list.
pub unsafe fn mux_image_get_nth(
    mut wpi_list: *mut *mut WebPMuxImage,
    nth: u32,
    wpi: *mut *mut WebPMuxImage,
) -> WebPMuxError {
    unsafe {
        debug_assert!(!wpi_list.is_null());
        debug_assert!(!wpi.is_null());
        if search_image_to_get_or_delete(wpi_list, nth, &mut wpi_list) == 0 {
            return WebpMuxNotFound;
        }
        *wpi = *wpi_list;
        WebpMuxOk
    }
}

//------------------------------------------------------------------------------
// MuxImage serialization methods.

/// Total size of the given image.
pub unsafe fn mux_image_disk_size(wpi: *const WebPMuxImage) -> size_t {
    unsafe {
        let mut size: size_t = 0;
        if !(*wpi).header.is_null() {
            size += chunk_disk_size((*wpi).header);
        }
        if !(*wpi).alpha.is_null() {
            size += chunk_disk_size((*wpi).alpha);
        }
        if !(*wpi).img.is_null() {
            size += chunk_disk_size((*wpi).img);
        }
        if !(*wpi).unknown.is_null() {
            size += chunk_list_disk_size((*wpi).unknown);
        }
        size
    }
}

/// Special case as ANMF chunk encapsulates other image chunks.

fn chunk_emit_special(header: *mut WebPChunk, total_size: size_t, dst: *mut u8) -> *mut u8 {
    let header_size: size_t = unsafe { (*header).data.size };
    let offset_to_next = total_size - format_constants::CHUNK_HEADER_SIZE;
    unsafe {
        debug_assert!((*header).tag == kChunks[IdxAnmf as usize].tag);
        put_le32(dst.add(0), (*header).tag);
        put_le32(dst.add(TAG_SIZE), offset_to_next as u32);
        debug_assert!(u32::try_from(header_size).is_ok());
        std::ptr::copy_nonoverlapping(
            (*header).data.bytes,
            dst.add(format_constants::CHUNK_HEADER_SIZE),
            header_size,
        );
    }
    if (header_size & 1) != 0 {
        unsafe {
            dst.add(format_constants::CHUNK_HEADER_SIZE + header_size).write(0);
        }
        // Add padding.
    }
    unsafe { dst.add(chunk_disk_size(header)) }
}

/// Write out the given image into 'dst'.
pub unsafe fn mux_image_emit(wpi: *mut WebPMuxImage, mut dst: *mut u8) -> *mut u8 {
    unsafe {
        // Ordering of chunks to be emitted is strictly as follows:
        // 1. ANMF chunk (if present).
        // 2. ALPH chunk (if present).
        // 3. VP8/VP8L chunk.
        debug_assert!(!wpi.is_null());
        if !(*wpi).header.is_null() {
            dst = chunk_emit_special((*wpi).header, mux_image_disk_size(wpi), dst);
        }
        if !(*wpi).alpha.is_null() {
            dst = chunk_emit((*wpi).alpha, dst);
        }
        if !(*wpi).img.is_null() {
            dst = chunk_emit((*wpi).img, dst);
        }
        if !(*wpi).unknown.is_null() {
            dst = chunk_list_emit((*wpi).unknown, dst);
        }
        dst
    }
}

//------------------------------------------------------------------------------
// Helper methods for mux.

/// Checks if the given image list contains at least one image with alpha.
pub unsafe fn mux_has_alpha(mut images: *mut WebPMuxImage) -> bool {
    unsafe {
        while !images.is_null() {
            if (*images).has_alpha {
                return true;
            }
            images = (*images).next;
        }
        false
    }
}

/// Write out RIFF header into 'data', given total data size 'size'.
pub unsafe fn mux_emit_riff_header(data: *mut u8, size: size_t) -> *mut u8 {
    unsafe {
        put_le32(data.add(0), format_constants::mkfourcc(b'R', b'I', b'F', b'F'));
        put_le32(data.add(TAG_SIZE), size as u32 - format_constants::CHUNK_HEADER_SIZE as u32);
        debug_assert!(u32::try_from(size).is_ok());
        put_le32(
            data.add(TAG_SIZE).add(format_constants::CHUNK_SIZE_BYTES),
            format_constants::mkfourcc(b'W', b'E', b'B', b'P'),
        );
        data.add(format_constants::RIFF_HEADER_SIZE)
    }
}

/// Returns the list where chunk with given ID is to be inserted in mux.
pub unsafe fn mux_get_chunk_list_from_id(
    mux: *mut WebPMux,
    id: WebPChunkId,
) -> *mut *mut WebPChunk {
    unsafe {
        debug_assert!(!mux.is_null());
        match id {
            WebpChunkVp8x => &mut (*mux).vp8x,
            WebpChunkIccp => &mut (*mux).iccp,
            WebpChunkAnim => &mut (*mux).anim,
            WebpChunkExif => &mut (*mux).exif,
            WebpChunkXmp => &mut (*mux).xmp,
            _ => &mut (*mux).unknown,
        }
    }
}

fn is_not_compatible(feature: i32, num_items: i32) -> bool {
    (feature != 0) != (num_items > 0)
}

/// Test basic constraints:
/// retrieval, maximum number of chunks by index (use -1 to skip)
/// and feature incompatibility (use NoFlag to skip).
/// On success returns WebpMuxOk and stores the chunk count in *num.
///
/// # Safety
/// - `mux`'s internal image and chunk linked lists must be valid for the duration of the call.
unsafe fn validate_chunk(
    mux: &mut WebPMux,
    idx: ChunkIndex,
    feature: WebPFeatureFlags,
    vp8x_flags: u32,
    max: i32,
    num: &mut i32,
) -> WebPMuxError {
    // SAFETY: `mux` and `num` are valid non-aliasing references, and `mux`'s internal lists are
    // valid by `# Safety`.
    let err: WebPMuxError = unsafe { WebPMuxNumChunks(mux, kChunks[idx as usize].id as i32, num) };
    if err != WebpMuxOk {
        return err;
    }
    if max > -1 && *num > max {
        return WebpMuxInvalidArgument;
    }
    if feature != NoFlag && is_not_compatible(vp8x_flags as i32 & feature as i32, *num) {
        return WebpMuxInvalidArgument;
    }
    WebpMuxOk
}

use WebPFeatureFlags::*;
/// Validates the given mux object.
pub unsafe fn mux_validate(mux: *mut WebPMux) -> WebPMuxError {
    unsafe {
        // Verify mux is not NULL.
        if mux.is_null() {
            return WebpMuxInvalidArgument;
        }
        // Verify mux has at least one image.
        if (*mux).images.is_null() {
            return WebpMuxInvalidArgument;
        }

        let mut flags: u32 = 0;
        let mut err = WebPMuxGetFeatures(mux, &mut flags);
        if err != WebpMuxOk {
            return err;
        }

        // At most one color profile chunk.
        let mut num_iccp: i32 = 0;
        err = validate_chunk(&mut *mux, IdxIccp, IccpFlag, flags, 1, &mut num_iccp);
        if err != WebpMuxOk {
            return err;
        }

        // At most one EXIF metadata.
        let mut num_exif: i32 = 0;
        err = validate_chunk(&mut *mux, IdxExif, ExifFlag, flags, 1, &mut num_exif);
        if err != WebpMuxOk {
            return err;
        }

        // At most one XMP metadata.
        let mut num_xmp: i32 = 0;
        err = validate_chunk(&mut *mux, IdxXmp, XmpFlag, flags, 1, &mut num_xmp);
        if err != WebpMuxOk {
            return err;
        }

        // Verify either VP8X chunk is present OR there is only one elem in
        // mux->images.
        let mut num_vp8x: i32 = 0;
        err = validate_chunk(&mut *mux, IdxVp8x, NoFlag, flags, 1, &mut num_vp8x);
        if err != WebpMuxOk {
            return err;
        }
        let mut num_images: i32 = 0;
        err = validate_chunk(&mut *mux, IdxVp8, NoFlag, flags, -1, &mut num_images);
        if err != WebpMuxOk {
            return err;
        }
        if num_vp8x == 0 && num_images != 1 {
            return WebpMuxInvalidArgument;
        }

        // Animation: ANIMATION_FLAG, ANIM chunk and ANMF chunk(s) are consistent.
        // At most one ANIM chunk.
        let mut num_anim: i32 = 0;
        err = validate_chunk(&mut *mux, IdxAnim, NoFlag, flags, 1, &mut num_anim);
        if err != WebpMuxOk {
            return err;
        }
        let mut num_frames: i32 = 0;
        err = validate_chunk(&mut *mux, IdxAnmf, NoFlag, flags, -1, &mut num_frames);
        if err != WebpMuxOk {
            return err;
        }
        {
            let has_animation: i32 = if flags as i32 & AnimationFlag as i32 != 0 { 1 } else { 0 };
            // An ANIM chunk must be present when has_animation is true, and all images
            // must be contained in ANMF chunks.
            if has_animation == 1 && (num_anim == 0 || num_frames == 0 || num_frames != num_images)
            {
                return WebpMuxInvalidArgument;
            }
            if has_animation == 0 && (num_anim == 1 || num_frames > 0) {
                return WebpMuxInvalidArgument;
            }
            if has_animation == 0 {
                let images: *mut WebPMuxImage = (*mux).images;
                // There can be only one image.
                if images.is_null() || !(*images).next.is_null() {
                    return WebpMuxInvalidArgument;
                }
                // Size must match.
                if (*mux).canvas_width > 0 {
                    if (*images).width != (*mux).canvas_width
                        || (*images).height != (*mux).canvas_height
                    {
                        return WebpMuxInvalidArgument;
                    }
                }
            }
        }

        // ALPHA_FLAG & alpha chunk(s) are consistent.
        // Note: ALPHA_FLAG can be set when there is actually no Alpha data present.
        if mux_has_alpha((*mux).images) {
            if num_vp8x > 0 {
                // VP8X chunk is present, so it should contain ALPHA_FLAG.
                if (flags as i32 & AlphaFlag as i32) == 0 {
                    return WebpMuxInvalidArgument;
                }
            } else {
                // VP8X chunk is not present, so ALPH chunks should NOT be present either.
                let mut num_alpha: i32 = 0;
                err = WebPMuxNumChunks(mux, WebpChunkAlpha as i32, &mut num_alpha);
                if err != WebpMuxOk {
                    return err;
                }
                if num_alpha > 0 {
                    return WebpMuxInvalidArgument;
                }
            }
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
    fn test_chunk_get_tag_from_four_cc() -> Result<()> {
        let fourcc = b"VP8X";
        let tag = unsafe { chunk_get_tag_from_fourcc(fourcc.as_ptr()) };
        // 'V' | 'P'<<8 | '8'<<16 | 'X'<<24
        // 0x56 | 0x5000 | 0x380000 | 0x58000000 = 0x58385056
        verify_eq!(tag, 0x58385056)?;
        Ok(())
    }

    #[gtest]
    fn test_webp_get_mux_version() -> Result<()> {
        let version = WebPGetMuxVersion();
        // MUX_MAJ_VERSION << 16 | MUX_MIN_VERSION << 8 | MUX_REV_VERSION
        // 1 << 16 | 6 << 8 | 0 = 0x010600
        verify_eq!(version, 0x010600)?;
        Ok(())
    }

    #[gtest]
    fn test_chunk_init() -> Result<()> {
        let mut chunk = WebPChunk::default();
        chunk.tag = 0x12345678;
        unsafe { chunk_init(&mut chunk) };
        verify_eq!(chunk.tag, NIL_TAG)?;
        verify_eq!(chunk.owner, 0)?;
        verify_eq!(chunk.next, ptr::null_mut())?;
        Ok(())
    }

    #[gtest]
    fn test_chunk_get_index_from_four_cc() -> Result<()> {
        let fourcc = b"VP8X";
        unsafe {
            let idx = chunk_get_index_from_fourcc(fourcc.as_ptr());
            verify_eq!(idx, ChunkIndex::IdxVp8x)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_chunk_disk_size() -> Result<()> {
        let mut chunk = WebPChunk::default();
        chunk.data.size = 10;
        // size_with_padding(10) = header(8) + data(10) + padding(0) = 18
        unsafe {
            verify_eq!(chunk_disk_size(&chunk), 18)?;
        }
        chunk.data.size = 11;
        // size_with_padding(11) = header(8) + data(11) + padding(1) = 20
        unsafe {
            verify_eq!(chunk_disk_size(&chunk), 20)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_chunk_list_disk_size() -> Result<()> {
        let mut chunk1 = WebPChunk::default();
        chunk1.data.size = 10; // size 18
        let mut chunk2 = WebPChunk::default();
        chunk2.data.size = 5; // size 8 + 5 + 1 = 14
        chunk1.next = &mut chunk2;

        unsafe {
            verify_eq!(chunk_list_disk_size(&mut chunk1), 18 + 14)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_mux_image_init() -> Result<()> {
        let mut wpi = WebPMuxImage::default();
        wpi.width = 10;
        let mut wpi = MaybeUninit::new(wpi);
        let wpi = mux_image_init(&mut wpi);
        verify_eq!(wpi.width, 0)?;
        verify_eq!(wpi.header, ptr::null_mut())?;
        Ok(())
    }

    #[gtest]
    fn test_mux_has_alpha() -> Result<()> {
        let mut wpi1 = WebPMuxImage::default();
        wpi1.has_alpha = false;
        let mut wpi2 = WebPMuxImage::default();
        wpi2.has_alpha = true;
        wpi1.next = &mut wpi2;

        unsafe {
            verify_true!(mux_has_alpha(&mut wpi1))?;
            verify_true!(mux_has_alpha(&mut wpi2))?;
            verify_false!(mux_has_alpha(ptr::null_mut()))?;
        }
        Ok(())
    }

    #[gtest]
    fn test_mux_emit_riff_header() -> Result<()> {
        let mut buf = [0u8; 12];
        unsafe {
            mux_emit_riff_header(buf.as_mut_ptr(), 100);
        }
        // RIFF (100-8) WEBP
        // 'R' 'I' 'F' 'F' = 0x46464952
        // size = 92 = 0x5c
        // 'W' 'E' 'B' 'P' = 0x50424557
        verify_eq!(&buf[0..4], b"RIFF")?;
        verify_eq!(u32::from_le_bytes(buf[4..8].try_into().unwrap()), 92)?;
        verify_eq!(&buf[8..12], b"WEBP")?;
        Ok(())
    }

    #[gtest]
    fn test_chunk_append() -> Result<()> {
        let mut chunk_list: *mut WebPChunk = ptr::null_mut();
        let mut list_ptr: *mut *mut WebPChunk = &mut chunk_list;
        let list_ptr_ptr: *mut *mut *mut WebPChunk = &mut list_ptr;

        let mut chunk1 = WebPChunk::default();
        chunk1.tag = 0x11111111;
        let mut chunk2 = WebPChunk::default();
        chunk2.tag = 0x22222222;

        unsafe {
            let _ = chunk_append(&mut chunk1, list_ptr_ptr);
            verify_ne!(chunk_list, ptr::null_mut())?;
            verify_eq!((*chunk_list).tag, 0x11111111)?;

            let _ = chunk_append(&mut chunk2, list_ptr_ptr);
            verify_ne!((*chunk_list).next, ptr::null_mut())?;
            verify_eq!((*(*chunk_list).next).tag, 0x22222222)?;

            // Cleanup
            chunk_list_delete(&mut chunk_list);
        }
        Ok(())
    }

    #[gtest]
    fn test_chunk_get_index_from_tag() -> Result<()> {
        let vp8x_tag = 0x58385056; // 'VP8X'
        verify_eq!(chunk_get_index_from_tag(vp8x_tag), ChunkIndex::IdxVp8x)?;
        verify_eq!(chunk_get_index_from_tag(0), ChunkIndex::IdxUnknown)?;
        Ok(())
    }

    #[gtest]
    fn test_chunk_get_id_from_tag() -> Result<()> {
        let vp8x_tag = 0x58385056; // 'VP8X'
        verify_eq!(chunk_get_id_from_tag(vp8x_tag), WebPChunkId::WebpChunkVp8x)?;
        verify_eq!(chunk_get_id_from_tag(0), WebPChunkId::WebpChunkUnknown)?;
        verify_eq!(chunk_get_id_from_tag(0x12345678), WebPChunkId::WebpChunkUnknown)?;
        Ok(())
    }

    #[gtest]
    fn test_chunk_release() -> Result<()> {
        let mut chunk = WebPChunk::default();
        chunk.tag = 0x12345678;
        chunk.owner = 1;
        unsafe {
            chunk_release(&mut chunk);
            verify_eq!(chunk.tag, NIL_TAG)?;
            verify_eq!(chunk.owner, 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_chunk_search_list() -> Result<()> {
        let mut chunk3 = WebPChunk { tag: 0x11111111, ..Default::default() };
        let mut chunk2 = WebPChunk { tag: 0x22222222, next: &mut chunk3, ..Default::default() };
        let mut chunk1 = WebPChunk { tag: 0x11111111, next: &mut chunk2, ..Default::default() };

        unsafe {
            let found1 = chunk_search_list(&mut chunk1, 1, 0x11111111);
            verify_eq!(found1, &mut chunk1 as *mut _)?;

            let found2 = chunk_search_list(&mut chunk1, 2, 0x11111111);
            verify_eq!(found2, &mut chunk3 as *mut _)?;

            let found_none = chunk_search_list(&mut chunk1, 3, 0x11111111);
            verify_eq!(found_none, ptr::null_mut())?;
        }
        Ok(())
    }

    #[gtest]
    fn test_chunk_assign_data() -> Result<()> {
        let mut chunk = WebPChunk::default();
        let data = mux_types::WebPData { bytes: b"test".as_ptr(), size: 4 };
        unsafe {
            let res = chunk_assign_data(&mut chunk, &data, 0, 0x12345678);
            verify_eq!(res, WebpMuxOk)?;
            verify_eq!(chunk.tag, 0x12345678)?;
            verify_eq!(chunk.data.size, 4)?;
            verify_eq!(chunk.owner, 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_chunk_set_head() -> Result<()> {
        let mut chunk = WebPChunk::default();
        chunk.tag = 0x12345678;
        let mut list: *mut WebPChunk = ptr::null_mut();
        unsafe {
            let res = chunk_set_head(&mut chunk, &mut list);
            verify_eq!(res, WebpMuxOk)?;
            verify_ne!(list, ptr::null_mut())?;
            verify_eq!((*list).tag, 0x12345678)?;
            chunk_delete(list);
        }
        Ok(())
    }

    #[gtest]
    fn test_mux_image_release() -> Result<()> {
        let mut wpi = WebPMuxImage::default();
        wpi.width = 100;
        unsafe {
            mux_image_release(&mut wpi);
            verify_eq!(wpi.width, 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_mux_image_count() -> Result<()> {
        let mut wpi1 = WebPMuxImage::default();
        let mut wpi2 = WebPMuxImage::default();
        wpi1.next = &mut wpi2;

        unsafe {
            verify_eq!(mux_image_count(&mut wpi1, WebpChunkNil), 2)?;
            verify_eq!(mux_image_count(ptr::null_mut(), WebpChunkNil), 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_mux_image_push() -> Result<()> {
        let mut wpi_list: *mut WebPMuxImage = ptr::null_mut();
        let mut wpi = WebPMuxImage::default();
        wpi.width = 123;

        unsafe {
            let res = mux_image_push(&mut wpi, &mut wpi_list);
            verify_eq!(res, WebpMuxOk)?;
            verify_ne!(wpi_list, ptr::null_mut())?;
            verify_eq!((*wpi_list).width, 123)?;

            mux_image_delete(wpi_list);
        }
        Ok(())
    }

    #[gtest]
    fn test_mux_image_get_nth() -> Result<()> {
        let mut wpi1 = WebPMuxImage::default();
        wpi1.width = 1;
        let mut wpi2 = WebPMuxImage::default();
        wpi2.width = 2;
        wpi1.next = &mut wpi2;

        let mut list = &mut wpi1 as *mut _;
        let mut found: *mut WebPMuxImage = ptr::null_mut();

        unsafe {
            let res = mux_image_get_nth(&mut list, 2, &mut found);
            verify_eq!(res, WebpMuxOk)?;
            verify_eq!(found, &mut wpi2 as *mut _)?;

            let res = mux_image_get_nth(&mut list, 3, &mut found);
            verify_eq!(res, WebpMuxNotFound)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_mux_image_disk_size() -> Result<()> {
        let mut wpi = WebPMuxImage::default();
        // size with 0 chunks is 0
        unsafe {
            verify_eq!(mux_image_disk_size(&mut wpi), 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_mux_get_chunk_list_from_id() -> Result<()> {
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
            let list = mux_get_chunk_list_from_id(&mut mux, WebpChunkVp8x);
            verify_eq!(list, &mut mux.vp8x as *mut _)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_chunk_list_emit() -> Result<()> {
        let mut chunk1 = WebPChunk::default();
        chunk1.tag = 0x41424344; // 'ABCD'
        chunk1.data.size = 2;
        chunk1.data.bytes = b"XY".as_ptr();

        let mut buf = [0u8; 12]; // 8 + 2 + padding(0) = 10. 12 is safe.
        unsafe {
            let next_ptr = chunk_list_emit(&chunk1, buf.as_mut_ptr());
            verify_eq!(&buf[0..4], b"DCBA")?;
            verify_eq!(u32::from_le_bytes(buf[4..8].try_into().unwrap()), 2)?;
            verify_eq!(&buf[8..10], b"XY")?;
            verify_eq!(next_ptr, buf.as_mut_ptr().add(10))?;
        }
        Ok(())
    }

    #[gtest]
    fn test_mux_image_delete_nth() -> Result<()> {
        let mut wpi_list: *mut WebPMuxImage = ptr::null_mut();
        let mut wpi = WebPMuxImage::default();
        unsafe {
            let _ = mux_image_push(&mut wpi, &mut wpi_list);
            let _ = mux_image_push(&mut wpi, &mut wpi_list);

            verify_eq!(mux_image_count(wpi_list, WebpChunkNil), 2)?;

            // Deleting with n > count should fail.
            let res_not_found = mux_image_delete_nth(&mut wpi_list, 3);
            verify_eq!(res_not_found, WebpMuxNotFound)?;
            verify_eq!(mux_image_count(wpi_list, WebpChunkNil), 2)?;

            let res = mux_image_delete_nth(&mut wpi_list, 1);
            verify_eq!(res, WebpMuxOk)?;
            verify_eq!(mux_image_count(wpi_list, WebpChunkNil), 1)?;

            mux_image_delete(wpi_list);
        }
        Ok(())
    }

    #[gtest]
    fn test_mux_image_emit() -> Result<()> {
        let mut wpi = WebPMuxImage::default();
        // size 0 image
        let mut buf = [0u8; 4];
        unsafe {
            let next_ptr = mux_image_emit(&mut wpi, buf.as_mut_ptr());
            verify_eq!(next_ptr, buf.as_mut_ptr())?;
        }
        Ok(())
    }
}
