// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//  WebP container demux.
//

use crate::utils::{get_le16, get_le24, get_le32, webp_safe_calloc, webp_safe_free};
use crate::webp::decode::{webp_get_features, VP8StatusCode, WebPBitstreamFeatures};
use crate::webp::demux::{WebPChunkIterator, WebPDemuxState, WebPIterator, WEBP_DEMUX_ABI_VERSION};
use crate::webp::format_constants::{
    mkfourcc, ANIM_CHUNK_SIZE, ANMF_CHUNK_SIZE, CHUNK_HEADER_SIZE, CHUNK_SIZE_BYTES,
    MAX_CHUNK_PAYLOAD, MAX_IMAGE_AREA, RIFF_HEADER_SIZE, TAG_SIZE, VP8X_CHUNK_SIZE,
};
use crate::webp::mux_types::{WebPData, WebPFeatureFlags, WebPMuxAnimBlend, WebPMuxAnimDispose};
use crate::webp::types::webp_abi_is_incompatible;

use libc::{c_char, c_int, c_void, memcmp, memcpy, size_t};
use std::{mem, ptr};

const DMUX_MAJ_VERSION: c_int = 1;
const DMUX_MIN_VERSION: c_int = 6;
const DMUX_REV_VERSION: c_int = 0;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MemBuffer {
    /// Start location of the data.
    pub start: size_t,
    /// End location.
    pub end: size_t,
    /// RIFF chunk end location, can be > end.
    pub riff_end: size_t,
    /// Size of the buffer.
    pub buf_size: size_t,
    pub buf: *const u8,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ChunkData {
    pub offset: size_t,
    pub size: size_t,
}

#[repr(C)]
pub struct Frame {
    pub x_offset: c_int,
    pub y_offset: c_int,
    pub width: c_int,
    pub height: c_int,
    pub has_alpha: c_int,
    pub duration: c_int,
    pub dispose_method: WebPMuxAnimDispose,
    pub blend_method: WebPMuxAnimBlend,
    pub frame_num: c_int,
    /// `img_components` contains a full image.
    pub complete: c_int,
    /// 0=VP8{,L} 1=ALPH.
    pub img_components: [ChunkData; 2],
    pub next: *mut Frame,
}

#[repr(C)]
pub struct Chunk {
    pub data: ChunkData,
    pub next: *mut Chunk,
}

#[repr(C)]
pub struct WebPDemuxer {
    pub mem: MemBuffer,
    pub state: WebPDemuxState,
    pub is_ext_format: c_int,
    pub feature_flags: u32,
    pub canvas_width: c_int,
    pub canvas_height: c_int,
    pub loop_count: c_int,
    pub bgcolor: u32,
    pub num_frames: c_int,
    pub frames: *mut Frame,
    pub frames_tail: *mut *mut Frame,
    // non-image chunks
    pub chunks: *mut Chunk,
    pub chunks_tail: *mut *mut Chunk,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum ParseStatus {
    ParseOk,
    ParseNeedMoreData,
    ParseError,
}

#[derive(Copy, Clone)]
struct ChunkParser {
    id: [u8; 4],
    parse: unsafe fn(*mut WebPDemuxer) -> ParseStatus,
    valid: unsafe fn(*const WebPDemuxer) -> bool,
}

const MASTER_CHUNKS: [ChunkParser; 3] = [
    ChunkParser { id: *b"VP8 ", parse: parse_single_image, valid: is_valid_simple_format },
    ChunkParser { id: *b"VP8L", parse: parse_single_image, valid: is_valid_simple_format },
    ChunkParser { id: *b"VP8X", parse: parse_vp8x, valid: is_valid_extended_format },
];

// -----------------------------------------------------------------------------

/// Returns the version number of the demux library, packed in hexadecimal using
/// 8bits for each of major/minor/revision. E.g: v2.5.7 is 0x020507.
#[unsafe(export_name = prefix!(WebPGetDemuxVersion))]
pub extern "C" fn WebPGetDemuxVersion() -> c_int {
    (DMUX_MAJ_VERSION << 16) | (DMUX_MIN_VERSION << 8) | DMUX_REV_VERSION
}

// -----------------------------------------------------------------------------
// MemBuffer

fn remap_mem_buffer(mem: &mut MemBuffer, data: *const u8, size: size_t) -> bool {
    if size < mem.buf_size {
        return false; // can't remap to a shorter buffer!
    }
    mem.buf = data;
    mem.end = size;
    mem.buf_size = size;
    true
}

fn init_mem_buffer(mem: &mut MemBuffer, data: *const u8, size: size_t) -> bool {
    *mem = MemBuffer::default();
    remap_mem_buffer(mem, data, size)
}

/// Return the remaining data size available in 'mem'.
#[inline(always)]
fn mem_data_size(mem: &MemBuffer) -> size_t {
    mem.end - mem.start
}

/// Return true if 'size' exceeds the end of the RIFF chunk.
#[inline(always)]
fn size_is_invalid(mem: &MemBuffer, size: size_t) -> bool {
    size > mem.riff_end - mem.start
}

#[inline(always)]
fn skip(mem: &mut MemBuffer, size: size_t) {
    mem.start += size;
}

#[inline(always)]
fn rewind(mem: &mut MemBuffer, size: size_t) {
    mem.start -= size;
}

/// Returns pointer to current position in buffer.
///
/// # Safety
///
/// The caller must ensure `mem.start` is within bounds of allocation `mem.buf`.
#[inline(always)]
unsafe fn get_buffer(mem: &MemBuffer) -> *const u8 {
    // SAFETY: Caller guarantees `mem.start` is within bounds of `mem.buf`.
    unsafe { mem.buf.add(mem.start) }
}

/// Read from 'mem' and skip the read bytes.
#[inline(always)]
fn read_byte(mem: &mut MemBuffer) -> u8 {
    let byte = unsafe { *mem.buf.add(mem.start) };
    skip(mem, 1);
    byte
}

#[inline(always)]
fn read_le16s(mem: &mut MemBuffer) -> c_int {
    let data = unsafe { mem.buf.add(mem.start) };
    let val = unsafe { get_le16(data) };
    skip(mem, 2);
    val
}

#[inline(always)]
fn read_le24s(mem: &mut MemBuffer) -> c_int {
    let data = unsafe { mem.buf.add(mem.start) };
    let val = unsafe { get_le24(data) };
    skip(mem, 3);
    val
}

#[inline(always)]
fn read_le32(mem: &mut MemBuffer) -> u32 {
    let data = unsafe { mem.buf.add(mem.start) };
    let val = unsafe { get_le32(data) };
    skip(mem, 4);
    val
}

// -----------------------------------------------------------------------------
// Secondary chunk parsing

unsafe fn add_chunk(dmux: *mut WebPDemuxer, chunk: *mut Chunk) {
    unsafe {
        *(*dmux).chunks_tail = chunk;
        (*chunk).next = ptr::null_mut();
        (*dmux).chunks_tail = &mut (*chunk).next;
    }
}

/// Add a frame to the end of the list, ensuring the last frame is complete.
/// Returns true on success, false otherwise.
unsafe fn add_frame(dmux: *mut WebPDemuxer, frame: *mut Frame) -> bool {
    unsafe {
        let last_frame = *(*dmux).frames_tail;
        if !last_frame.is_null() && (*last_frame).complete == 0 {
            return false;
        }
        *(*dmux).frames_tail = frame;
        (*frame).next = ptr::null_mut();
        (*dmux).frames_tail = &mut (*frame).next;
        true
    }
}

unsafe fn set_frame_info(
    start_offset: size_t,
    size: size_t,
    frame_num: c_int,
    complete: c_int,
    features: *const WebPBitstreamFeatures,
    frame: *mut Frame,
) {
    unsafe {
        (*frame).img_components[0].offset = start_offset;
        (*frame).img_components[0].size = size;
        (*frame).width = (*features).width;
        (*frame).height = (*features).height;
        (*frame).has_alpha |= (*features).has_alpha;
        (*frame).frame_num = frame_num;
        (*frame).complete = complete;
    }
}

/// Store image bearing chunks to 'frame'. 'min_size' is an optional size
/// requirement, it may be zero.
unsafe fn store_frame(
    frame_num: c_int,
    min_size: u32,
    mem: &mut MemBuffer,
    frame: *mut Frame,
) -> ParseStatus {
    unsafe {
        if mem_data_size(mem) < CHUNK_HEADER_SIZE || mem_data_size(mem) < min_size as size_t {
            return ParseStatus::ParseNeedMoreData;
        }

        let mut alpha_chunks = 0;
        let mut image_chunks = 0;
        let mut is_done = false;
        let mut status = ParseStatus::ParseOk;

        let done = |mem: &mut MemBuffer| -> bool {
            rewind(mem, CHUNK_HEADER_SIZE);
            true
        };

        loop {
            let chunk_start_offset = mem.start;
            let fourcc = read_le32(mem);
            let payload_size = read_le32(mem);

            if payload_size as size_t > MAX_CHUNK_PAYLOAD {
                return ParseStatus::ParseError;
            }

            let payload_size_padded = payload_size + (payload_size & 1);
            let payload_available = if payload_size_padded as size_t > mem_data_size(mem) {
                mem_data_size(mem)
            } else {
                payload_size_padded as size_t
            };
            let chunk_size = CHUNK_HEADER_SIZE + payload_available;
            if size_is_invalid(mem, payload_size_padded as size_t) {
                return ParseStatus::ParseError;
            }
            if payload_size_padded as size_t > mem_data_size(mem) {
                status = ParseStatus::ParseNeedMoreData;
            }

            if fourcc == mkfourcc(b'A', b'L', b'P', b'H') {
                if alpha_chunks == 0 {
                    alpha_chunks += 1;
                    (*frame).img_components[1].offset = chunk_start_offset;
                    (*frame).img_components[1].size = chunk_size;
                    (*frame).has_alpha = 1;
                    (*frame).frame_num = frame_num;
                    skip(mem, payload_available);
                } else {
                    is_done = done(mem);
                }
            } else if fourcc == mkfourcc(b'V', b'P', b'8', b'L')
                || fourcc == mkfourcc(b'V', b'P', b'8', b' ')
            {
                if fourcc == mkfourcc(b'V', b'P', b'8', b'L') && alpha_chunks > 0 {
                    return ParseStatus::ParseError;
                }
                if image_chunks == 0 {
                    // Extract the bitstream features, tolerating failures when the data
                    // is incomplete.
                    let mut features = std::mem::zeroed::<WebPBitstreamFeatures>();
                    let vp8_status = webp_get_features(
                        mem.buf.add(chunk_start_offset),
                        chunk_size,
                        &mut features,
                    );
                    if status == ParseStatus::ParseNeedMoreData
                        && vp8_status == VP8StatusCode::Vp8StatusNotEnoughData
                    {
                        return ParseStatus::ParseNeedMoreData;
                    } else if vp8_status != VP8StatusCode::Vp8StatusOk {
                        // We have enough data, and yet WebPGetFeatures() failed.
                        return ParseStatus::ParseError;
                    }
                    image_chunks += 1;
                    set_frame_info(
                        chunk_start_offset,
                        chunk_size,
                        frame_num,
                        (status == ParseStatus::ParseOk) as c_int,
                        &features,
                        frame,
                    );
                    skip(mem, payload_available);
                } else {
                    // Restore fourcc/size when moving up one level in parsing.
                    is_done = done(mem);
                }
            } else {
                // Restore fourcc/size when moving up one level in parsing.
                is_done = done(mem);
            }

            if mem.start == mem.riff_end {
                is_done = true;
            } else if mem_data_size(mem) < CHUNK_HEADER_SIZE {
                status = ParseStatus::ParseNeedMoreData;
            }

            if is_done || status != ParseStatus::ParseOk {
                break;
            }
        }

        status
    }
}

/// Creates a new Frame if 'actual_size' is within bounds and 'mem' contains
/// enough data ('min_size') to parse the payload.
/// Returns PARSE_OK on success with *frame pointing to the new Frame.
/// Returns PARSE_NEED_MORE_DATA with insufficient data, PARSE_ERROR otherwise.
unsafe fn new_frame(
    mem: &MemBuffer,
    min_size: u32,
    actual_size: u32,
    frame: *mut *mut Frame,
) -> ParseStatus {
    unsafe {
        if size_is_invalid(mem, min_size as size_t) {
            return ParseStatus::ParseError;
        }
        if actual_size < min_size {
            return ParseStatus::ParseError;
        }
        if mem_data_size(mem) < min_size as size_t {
            return ParseStatus::ParseNeedMoreData;
        }

        *frame = webp_safe_calloc(1, mem::size_of::<Frame>()) as *mut Frame;
        if (*frame).is_null() {
            ParseStatus::ParseError
        } else {
            ParseStatus::ParseOk
        }
    }
}

/// Parse a 'ANMF' chunk and any image bearing chunks that immediately follow.
/// 'frame_chunk_size' is the previously validated, padded chunk size.
unsafe fn parse_animation_frame(dmux: *mut WebPDemuxer, frame_chunk_size: u32) -> ParseStatus {
    unsafe {
        let mem = &mut (*dmux).mem;
        let mut frame: *mut Frame = ptr::null_mut();
        let status = new_frame(mem, ANMF_CHUNK_SIZE as u32, frame_chunk_size, &mut frame);
        if status != ParseStatus::ParseOk {
            return status;
        }

        (*frame).x_offset = 2 * read_le24s(mem);
        (*frame).y_offset = 2 * read_le24s(mem);
        (*frame).width = 1 + read_le24s(mem);
        (*frame).height = 1 + read_le24s(mem);
        (*frame).duration = read_le24s(mem);
        let bits = read_byte(mem) as c_int;
        (*frame).dispose_method = if (bits & 1) != 0 {
            WebPMuxAnimDispose::WebpMuxDisposeBackground
        } else {
            WebPMuxAnimDispose::WebpMuxDisposeNone
        };
        (*frame).blend_method = if (bits & 2) != 0 {
            WebPMuxAnimBlend::WebpMuxNoBlend
        } else {
            WebPMuxAnimBlend::WebpMuxBlend
        };
        if (*frame).width as u64 * (*frame).height as u64 >= MAX_IMAGE_AREA {
            webp_safe_free(frame as *mut c_void);
            return ParseStatus::ParseError;
        }

        // Store a frame only if the animation flag is set there is some data for
        // this frame is available.
        let start_offset = mem.start;
        let anmf_payload_size = frame_chunk_size - ANMF_CHUNK_SIZE as u32;
        let mut status = store_frame((*dmux).num_frames + 1, anmf_payload_size, mem, frame);
        if status != ParseStatus::ParseError
            && mem.start - start_offset > anmf_payload_size as size_t
        {
            status = ParseStatus::ParseError;
        }
        let is_animation = ((*dmux).feature_flags & WebPFeatureFlags::AnimationFlag as u32) != 0;
        let mut added_frame = false;
        if status != ParseStatus::ParseError && is_animation && (*frame).frame_num > 0 {
            added_frame = add_frame(dmux, frame);
            if added_frame {
                (*dmux).num_frames += 1;
            } else {
                status = ParseStatus::ParseError;
            }
        }

        if !added_frame {
            webp_safe_free(frame as *mut c_void);
        }
        status
    }
}

/// General chunk storage, starting with the header at 'start_offset', allowing
/// the user to request the payload via a fourcc string. 'size' includes the
/// header and the unpadded payload size.
/// Returns true on success, false otherwise.
unsafe fn store_chunk(dmux: *mut WebPDemuxer, start_offset: size_t, size: u32) -> bool {
    unsafe {
        let chunk = webp_safe_calloc(1, mem::size_of::<Chunk>()) as *mut Chunk;
        if chunk.is_null() {
            return false;
        }

        (*chunk).data.offset = start_offset;
        (*chunk).data.size = size as size_t;
        add_chunk(dmux, chunk);
        true
    }
}

// -----------------------------------------------------------------------------
// Primary chunk parsing

unsafe fn read_header(mem: &mut MemBuffer) -> ParseStatus {
    let min_size = RIFF_HEADER_SIZE + CHUNK_HEADER_SIZE;
    // Basic file level validation.
    if mem_data_size(mem) < min_size {
        return ParseStatus::ParseNeedMoreData;
    }

    unsafe {
        let buf_riff = get_buffer(mem);
        let buf_webp = get_buffer(mem).add(CHUNK_HEADER_SIZE);
        if memcmp(buf_riff as *const c_void, b"RIFF".as_ptr() as *const c_void, CHUNK_SIZE_BYTES)
            != 0
            || memcmp(
                buf_webp as *const c_void,
                b"WEBP".as_ptr() as *const c_void,
                CHUNK_SIZE_BYTES,
            ) != 0
        {
            return ParseStatus::ParseError;
        }
    }

    let riff_size = unsafe { get_le32(get_buffer(mem).add(TAG_SIZE)) };
    if (riff_size as size_t) < CHUNK_HEADER_SIZE {
        return ParseStatus::ParseError;
    }
    if riff_size as size_t > MAX_CHUNK_PAYLOAD {
        return ParseStatus::ParseError;
    }

    // There's no point in reading past the end of the RIFF chunk
    mem.riff_end = riff_size as size_t + CHUNK_HEADER_SIZE;
    if mem.buf_size > mem.riff_end {
        mem.end = mem.riff_end;
        mem.buf_size = mem.riff_end;
    }

    skip(mem, RIFF_HEADER_SIZE);
    ParseStatus::ParseOk
}

unsafe fn parse_single_image(dmux: *mut WebPDemuxer) -> ParseStatus {
    unsafe {
        let min_size = CHUNK_HEADER_SIZE;
        let mem = &mut (*dmux).mem;

        if !(*dmux).frames.is_null() {
            return ParseStatus::ParseError;
        }
        if size_is_invalid(mem, min_size) {
            return ParseStatus::ParseError;
        }
        if mem_data_size(mem) < min_size {
            return ParseStatus::ParseNeedMoreData;
        }

        let frame = webp_safe_calloc(1, mem::size_of::<Frame>()) as *mut Frame;
        if frame.is_null() {
            return ParseStatus::ParseError;
        }

        // For the single image case we allow parsing of a partial frame, so no
        // minimum size is imposed here.
        let mut image_added = false;
        let mut status = store_frame(1, 0, mem, frame);
        if status != ParseStatus::ParseError {
            let has_alpha = ((*dmux).feature_flags & WebPFeatureFlags::AlphaFlag as u32) != 0;
            // Clear any alpha when the alpha flag is missing.
            if !has_alpha && (*frame).img_components[1].size > 0 {
                (*frame).img_components[1].offset = 0;
                (*frame).img_components[1].size = 0;
                (*frame).has_alpha = 0;
            }

            // Use the frame width/height as the canvas values for non-vp8x files.
            // Also, set ALPHA_FLAG if this is a lossless image with alpha.
            if (*dmux).is_ext_format == 0 && (*frame).width > 0 && (*frame).height > 0 {
                (*dmux).state = WebPDemuxState::WebpDemuxParsedHeader;
                (*dmux).canvas_width = (*frame).width;
                (*dmux).canvas_height = (*frame).height;
                (*dmux).feature_flags |=
                    if (*frame).has_alpha != 0 { WebPFeatureFlags::AlphaFlag as u32 } else { 0 };
            }
            if !add_frame(dmux, frame) {
                status = ParseStatus::ParseError; // last frame was left incomplete
            } else {
                image_added = true;
                (*dmux).num_frames = 1;
            }
        }

        if !image_added {
            webp_safe_free(frame as *mut c_void);
        }
        status
    }
}

unsafe fn parse_vp8x_chunks(dmux: *mut WebPDemuxer) -> ParseStatus {
    unsafe {
        let is_animation = ((*dmux).feature_flags & WebPFeatureFlags::AnimationFlag as u32) != 0;
        let mem = &mut (*dmux).mem;
        let mut anim_chunks = 0;
        let mut status = ParseStatus::ParseOk;

        loop {
            let mut should_store_chunk = true;
            let chunk_start_offset = mem.start;
            let fourcc = read_le32(mem);
            let chunk_size = read_le32(mem);

            if chunk_size as size_t > MAX_CHUNK_PAYLOAD {
                return ParseStatus::ParseError;
            }

            let chunk_size_padded = chunk_size + (chunk_size & 1);
            if size_is_invalid(mem, chunk_size_padded as size_t) {
                return ParseStatus::ParseError;
            }

            if fourcc == mkfourcc(b'V', b'P', b'8', b'X') {
                return ParseStatus::ParseError;
            } else if fourcc == mkfourcc(b'A', b'L', b'P', b'H')
                || fourcc == mkfourcc(b'V', b'P', b'8', b' ')
                || fourcc == mkfourcc(b'V', b'P', b'8', b'L')
            {
                // check that this isn't an animation (all frames should be in an ANMF).
                if anim_chunks > 0 || is_animation {
                    return ParseStatus::ParseError;
                }
                rewind(mem, CHUNK_HEADER_SIZE);
                status = parse_single_image(dmux);
            } else if fourcc == mkfourcc(b'A', b'N', b'I', b'M') {
                if (chunk_size_padded as size_t) < ANIM_CHUNK_SIZE {
                    return ParseStatus::ParseError;
                }
                if mem_data_size(mem) < chunk_size_padded as size_t {
                    status = ParseStatus::ParseNeedMoreData;
                } else if anim_chunks == 0 {
                    anim_chunks += 1;
                    (*dmux).bgcolor = read_le32(mem);
                    (*dmux).loop_count = read_le16s(mem);
                    skip(mem, chunk_size_padded as size_t - ANIM_CHUNK_SIZE);
                } else {
                    should_store_chunk = false;
                    if chunk_size_padded as size_t <= mem_data_size(mem) {
                        if should_store_chunk {
                            // Store only the chunk header and unpadded size as only the payload
                            // will be returned to the user.
                            if !store_chunk(
                                dmux,
                                chunk_start_offset,
                                (CHUNK_HEADER_SIZE + chunk_size as size_t) as u32,
                            ) {
                                return ParseStatus::ParseError;
                            }
                        }
                        skip(mem, chunk_size_padded as size_t);
                    } else {
                        status = ParseStatus::ParseNeedMoreData;
                    }
                }
            } else if fourcc == mkfourcc(b'A', b'N', b'M', b'F') {
                if anim_chunks == 0 {
                    // 'ANIM' precedes frames.
                    return ParseStatus::ParseError;
                }
                if (chunk_size_padded as size_t) < ANMF_CHUNK_SIZE {
                    return ParseStatus::ParseError;
                }
                status = parse_animation_frame(dmux, chunk_size_padded);
            } else if fourcc == mkfourcc(b'I', b'C', b'C', b'P') {
                should_store_chunk =
                    ((*dmux).feature_flags & WebPFeatureFlags::IccpFlag as u32) != 0;
                if chunk_size_padded as size_t <= mem_data_size(mem) {
                    if should_store_chunk {
                        // Store only the chunk header and unpadded size as only the payload
                        // will be returned to the user.
                        if !store_chunk(
                            dmux,
                            chunk_start_offset,
                            (CHUNK_HEADER_SIZE + chunk_size as size_t) as u32,
                        ) {
                            return ParseStatus::ParseError;
                        }
                    }
                    skip(mem, chunk_size_padded as size_t);
                } else {
                    status = ParseStatus::ParseNeedMoreData;
                }
            } else if fourcc == mkfourcc(b'E', b'X', b'I', b'F') {
                should_store_chunk =
                    ((*dmux).feature_flags & WebPFeatureFlags::ExifFlag as u32) != 0;
                if chunk_size_padded as size_t <= mem_data_size(mem) {
                    if should_store_chunk {
                        // Store only the chunk header and unpadded size as only the payload
                        // will be returned to the user.
                        if !store_chunk(
                            dmux,
                            chunk_start_offset,
                            (CHUNK_HEADER_SIZE + chunk_size as size_t) as u32,
                        ) {
                            return ParseStatus::ParseError;
                        }
                    }
                    skip(mem, chunk_size_padded as size_t);
                } else {
                    status = ParseStatus::ParseNeedMoreData;
                }
            } else if fourcc == mkfourcc(b'X', b'M', b'P', b' ') {
                should_store_chunk =
                    ((*dmux).feature_flags & WebPFeatureFlags::XmpFlag as u32) != 0;
                if chunk_size_padded as size_t <= mem_data_size(mem) {
                    if should_store_chunk {
                        // Store only the chunk header and unpadded size as only the payload
                        // will be returned to the user.
                        if !store_chunk(
                            dmux,
                            chunk_start_offset,
                            (CHUNK_HEADER_SIZE + chunk_size as size_t) as u32,
                        ) {
                            return ParseStatus::ParseError;
                        }
                    }
                    skip(mem, chunk_size_padded as size_t);
                } else {
                    status = ParseStatus::ParseNeedMoreData;
                }
            } else {
                if chunk_size_padded as size_t <= mem_data_size(mem) {
                    if should_store_chunk {
                        // Store only the chunk header and unpadded size as only the payload
                        // will be returned to the user.
                        if !store_chunk(
                            dmux,
                            chunk_start_offset,
                            (CHUNK_HEADER_SIZE + chunk_size as size_t) as u32,
                        ) {
                            return ParseStatus::ParseError;
                        }
                    }
                    skip(mem, chunk_size_padded as size_t);
                } else {
                    status = ParseStatus::ParseNeedMoreData;
                }
            }

            if mem.start == mem.riff_end {
                break;
            } else if mem_data_size(mem) < CHUNK_HEADER_SIZE {
                status = ParseStatus::ParseNeedMoreData;
            }

            if status != ParseStatus::ParseOk {
                break;
            }
        }

        status
    }
}

unsafe fn parse_vp8x(dmux: *mut WebPDemuxer) -> ParseStatus {
    unsafe {
        let mem = &mut (*dmux).mem;

        if mem_data_size(mem) < CHUNK_HEADER_SIZE {
            return ParseStatus::ParseNeedMoreData;
        }

        (*dmux).is_ext_format = 1;
        skip(mem, TAG_SIZE);
        let vp8x_size = read_le32(mem);
        if vp8x_size as size_t > MAX_CHUNK_PAYLOAD {
            return ParseStatus::ParseError;
        }
        if (vp8x_size as size_t) < VP8X_CHUNK_SIZE {
            return ParseStatus::ParseError;
        }
        let vp8x_size = vp8x_size + (vp8x_size & 1);
        if size_is_invalid(mem, vp8x_size as size_t) {
            return ParseStatus::ParseError;
        }
        if mem_data_size(mem) < vp8x_size as size_t {
            return ParseStatus::ParseNeedMoreData;
        }

        (*dmux).feature_flags = read_byte(mem) as u32;
        skip(mem, 3); // Reserved.
        (*dmux).canvas_width = 1 + read_le24s(mem);
        (*dmux).canvas_height = 1 + read_le24s(mem);
        if (*dmux).canvas_width as u64 * (*dmux).canvas_height as u64 >= MAX_IMAGE_AREA {
            return ParseStatus::ParseError; // image final dimension is too large
        }
        skip(mem, vp8x_size as size_t - VP8X_CHUNK_SIZE); // skip any trailing data.
        (*dmux).state = WebPDemuxState::WebpDemuxParsedHeader;

        if size_is_invalid(mem, CHUNK_HEADER_SIZE) {
            return ParseStatus::ParseError;
        }
        if mem_data_size(mem) < CHUNK_HEADER_SIZE {
            return ParseStatus::ParseNeedMoreData;
        }

        parse_vp8x_chunks(dmux)
    }
}

// -----------------------------------------------------------------------------
// Format validation

unsafe fn is_valid_simple_format(dmux: *const WebPDemuxer) -> bool {
    unsafe {
        let frame = (*dmux).frames;
        if (*dmux).state == WebPDemuxState::WebpDemuxParsingHeader {
            return true;
        }

        if (*dmux).canvas_width <= 0 || (*dmux).canvas_height <= 0 {
            return false;
        }
        if (*dmux).state == WebPDemuxState::WebpDemuxDone && frame.is_null() {
            return false;
        }

        if (*frame).width <= 0 || (*frame).height <= 0 {
            return false;
        }
        true
    }
}

/// If 'exact' is true, check that the image resolution matches the canvas.
/// If 'exact' is false, check that the x/y offsets do not exceed the canvas.
unsafe fn check_frame_bounds(
    frame: *const Frame,
    exact: bool,
    canvas_width: c_int,
    canvas_height: c_int,
) -> bool {
    unsafe {
        if exact {
            if (*frame).x_offset != 0 || (*frame).y_offset != 0 {
                return false;
            }
            if (*frame).width != canvas_width || (*frame).height != canvas_height {
                return false;
            }
        } else {
            if (*frame).x_offset < 0 || (*frame).y_offset < 0 {
                return false;
            }
            if (*frame).width + (*frame).x_offset > canvas_width {
                return false;
            }
            if (*frame).height + (*frame).y_offset > canvas_height {
                return false;
            }
        }
        true
    }
}

unsafe fn is_valid_extended_format(dmux: *const WebPDemuxer) -> bool {
    unsafe {
        let is_animation = ((*dmux).feature_flags & WebPFeatureFlags::AnimationFlag as u32) != 0;
        let mut f = (*dmux).frames;

        if (*dmux).state == WebPDemuxState::WebpDemuxParsingHeader {
            return true;
        }

        if (*dmux).canvas_width <= 0 || (*dmux).canvas_height <= 0 {
            return false;
        }
        if (*dmux).loop_count < 0 {
            return false;
        }
        if (*dmux).state == WebPDemuxState::WebpDemuxDone && (*dmux).frames.is_null() {
            return false;
        }
        if ((*dmux).feature_flags & !(WebPFeatureFlags::AllValidFlags as u32)) != 0 {
            return false; // invalid bitstream
        }

        while !f.is_null() {
            let cur_frame_set = (*f).frame_num;

            // Check frame properties.
            while !f.is_null() && (*f).frame_num == cur_frame_set {
                let image = &(*f).img_components[0] as *const ChunkData;
                let alpha = &(*f).img_components[1] as *const ChunkData;

                if !is_animation && (*f).frame_num > 1 {
                    return false;
                }

                if (*f).complete != 0 {
                    if (*alpha).size == 0 && (*image).size == 0 {
                        return false;
                    }
                    // Ensure alpha precedes image bitstream.
                    if (*alpha).size > 0 && (*alpha).offset > (*image).offset {
                        return false;
                    }
                    if (*f).width <= 0 || (*f).height <= 0 {
                        return false;
                    }
                } else {
                    // There shouldn't be a partial frame in a complete file.
                    if (*dmux).state == WebPDemuxState::WebpDemuxDone {
                        return false;
                    }
                    // Ensure alpha precedes image bitstream.
                    if (*alpha).size > 0 && (*image).size > 0 && (*alpha).offset > (*image).offset {
                        return false;
                    }
                    // There shouldn't be any frames after an incomplete one.
                    if !(*f).next.is_null() {
                        return false;
                    }
                }

                if (*f).width > 0
                    && (*f).height > 0
                    && !check_frame_bounds(
                        f,
                        !is_animation,
                        (*dmux).canvas_width,
                        (*dmux).canvas_height,
                    )
                {
                    return false;
                }

                f = (*f).next;
            }
        }
        true
    }
}

// -----------------------------------------------------------------------------
// WebPDemuxer object

unsafe fn init_demux(dmux: *mut WebPDemuxer, mem: &MemBuffer) {
    unsafe {
        (*dmux).state = WebPDemuxState::WebpDemuxParsingHeader;
        (*dmux).loop_count = 1;
        (*dmux).bgcolor = 0xFFFFFFFF; // White background by default.
        (*dmux).canvas_width = -1;
        (*dmux).canvas_height = -1;
        (*dmux).frames_tail = &mut (*dmux).frames;
        (*dmux).chunks_tail = &mut (*dmux).chunks;
        (*dmux).mem = *mem;
    }
}

unsafe fn create_raw_image_demuxer(
    mem: &mut MemBuffer,
    demuxer: *mut *mut WebPDemuxer,
) -> ParseStatus {
    unsafe {
        let mut features = mem::zeroed::<WebPBitstreamFeatures>();
        let status = webp_get_features(mem.buf, mem.buf_size, &mut features);
        *demuxer = ptr::null_mut();
        if status != VP8StatusCode::Vp8StatusOk {
            return if status == VP8StatusCode::Vp8StatusNotEnoughData {
                ParseStatus::ParseNeedMoreData
            } else {
                ParseStatus::ParseError
            };
        }

        let dmux = webp_safe_calloc(1, mem::size_of::<WebPDemuxer>()) as *mut WebPDemuxer;
        let frame = webp_safe_calloc(1, mem::size_of::<Frame>()) as *mut Frame;
        if dmux.is_null() || frame.is_null() {
            webp_safe_free(dmux as *mut c_void);
            webp_safe_free(frame as *mut c_void);
            return ParseStatus::ParseError;
        }

        init_demux(dmux, mem);
        set_frame_info(
            0,
            mem.buf_size,
            1, /* frame_num */
            1, /* complete */
            &features,
            frame,
        );
        if !add_frame(dmux, frame) {
            webp_safe_free(dmux as *mut c_void);
            webp_safe_free(frame as *mut c_void);
            return ParseStatus::ParseError;
        }

        (*dmux).state = WebPDemuxState::WebpDemuxDone;
        (*dmux).canvas_width = (*frame).width;
        (*dmux).canvas_height = (*frame).height;
        (*dmux).feature_flags |=
            if (*frame).has_alpha != 0 { WebPFeatureFlags::AlphaFlag as u32 } else { 0 };
        (*dmux).num_frames = 1;

        debug_assert!(is_valid_simple_format(dmux));
        *demuxer = dmux;
        ParseStatus::ParseOk
    }
}

/// Internal, version-checked, entry point.
#[must_use]
#[unsafe(export_name = prefix!(WebPDemuxInternal))]
pub unsafe extern "C" fn WebPDemuxInternal(
    data: *const WebPData,
    allow_partial: c_int,
    state: *mut WebPDemuxState,
    version: c_int,
) -> *mut WebPDemuxer {
    unsafe {
        if !state.is_null() {
            *state = WebPDemuxState::WebpDemuxParseError;
        }

        if webp_abi_is_incompatible(version, WEBP_DEMUX_ABI_VERSION) {
            return ptr::null_mut();
        }
        if data.is_null() || (*data).bytes.is_null() || (*data).size == 0 {
            return ptr::null_mut();
        }

        let mut mem = mem::zeroed::<MemBuffer>();
        if !init_mem_buffer(&mut mem, (*data).bytes, (*data).size) {
            return ptr::null_mut();
        }

        let mut status = read_header(&mut mem);
        if status != ParseStatus::ParseOk {
            // If parsing of the webp file header fails attempt to handle a raw
            // VP8/VP8L frame. Note 'allow_partial' is ignored in this case.
            if status == ParseStatus::ParseError {
                let mut dmux: *mut WebPDemuxer = ptr::null_mut();
                status = create_raw_image_demuxer(&mut mem, &mut dmux);
                if status == ParseStatus::ParseOk {
                    if !state.is_null() {
                        *state = WebPDemuxState::WebpDemuxDone;
                    }
                    return dmux;
                }
            }
            if !state.is_null() {
                *state = if status == ParseStatus::ParseNeedMoreData {
                    WebPDemuxState::WebpDemuxParsingHeader
                } else {
                    WebPDemuxState::WebpDemuxParseError
                };
            }
            return ptr::null_mut();
        }

        let partial = mem.buf_size < mem.riff_end;
        if allow_partial == 0 && partial {
            return ptr::null_mut();
        }

        let dmux = webp_safe_calloc(1, mem::size_of::<WebPDemuxer>()) as *mut WebPDemuxer;
        if dmux.is_null() {
            return ptr::null_mut();
        }
        init_demux(dmux, &mem);

        let buf = get_buffer(&(*dmux).mem);
        let mut tag = [0u8; 4];
        memcpy(tag.as_mut_ptr() as *mut c_void, buf as *const c_void, 4);

        let mut status = ParseStatus::ParseError;
        for parser in &MASTER_CHUNKS {
            if tag == parser.id {
                status = (parser.parse)(dmux);
                if status == ParseStatus::ParseOk {
                    (*dmux).state = WebPDemuxState::WebpDemuxDone;
                }
                if status == ParseStatus::ParseNeedMoreData && !partial {
                    status = ParseStatus::ParseError;
                }
                if status != ParseStatus::ParseError && !(parser.valid)(dmux) {
                    status = ParseStatus::ParseError;
                }
                if status == ParseStatus::ParseError {
                    (*dmux).state = WebPDemuxState::WebpDemuxParseError;
                }
                break;
            }
        }

        if !state.is_null() {
            *state = (*dmux).state;
        }

        if status == ParseStatus::ParseError {
            WebPDemuxDelete(dmux);
            return ptr::null_mut();
        }
        dmux
    }
}

/// Frees memory associated with 'dmux'.
#[unsafe(export_name = prefix!(WebPDemuxDelete))]
pub unsafe extern "C" fn WebPDemuxDelete(dmux: *mut WebPDemuxer) {
    unsafe {
        if dmux.is_null() {
            return;
        }

        let mut f = (*dmux).frames;
        while !f.is_null() {
            let cur_frame = f;
            f = (*f).next;
            webp_safe_free(cur_frame as *mut c_void);
        }

        let mut c = (*dmux).chunks;
        while !c.is_null() {
            let cur_chunk = c;
            c = (*c).next;
            webp_safe_free(cur_chunk as *mut c_void);
        }

        webp_safe_free(dmux as *mut c_void);
    }
}

// -----------------------------------------------------------------------------

/// Get the 'feature' value from the 'dmux'.
/// NOTE: values are only valid if WebPDemux() was used or WebPDemuxPartial()
/// returned a state > WEBP_DEMUX_PARSING_HEADER.
/// If 'feature' is WEBP_FF_FORMAT_FLAGS, the returned value is a bit-wise
/// combination of WebPFeatureFlags values.
/// If 'feature' is WEBP_FF_LOOP_COUNT, WEBP_FF_BACKGROUND_COLOR, the returned
/// value is only meaningful if the bitstream is animated.
#[unsafe(export_name = prefix!(WebPDemuxGetI))]
pub unsafe extern "C" fn WebPDemuxGetI(dmux: *const WebPDemuxer, feature: c_int) -> u32 {
    unsafe {
        if dmux.is_null() {
            return 0;
        }

        match feature {
            0 => (*dmux).feature_flags,
            1 => (*dmux).canvas_width as u32,
            2 => (*dmux).canvas_height as u32,
            3 => (*dmux).loop_count as u32,
            4 => (*dmux).bgcolor,
            5 => (*dmux).num_frames as u32,
            _ => 0,
        }
    }
}

// -----------------------------------------------------------------------------
// Frame iteration

unsafe fn get_frame(dmux: *const WebPDemuxer, frame_num: c_int) -> *const Frame {
    unsafe {
        let mut f = (*dmux).frames as *const Frame;
        while !f.is_null() {
            if frame_num == (*f).frame_num {
                break;
            }
            f = (*f).next as *const Frame;
        }
        f
    }
}

unsafe fn get_frame_payload(
    mem_buf: *const u8,
    frame: *const Frame,
    data_size: *mut size_t,
) -> *const u8 {
    unsafe {
        *data_size = 0;
        if !frame.is_null() {
            let image = &(*frame).img_components[0] as *const ChunkData;
            let alpha = &(*frame).img_components[1] as *const ChunkData;
            let mut start_offset = (*image).offset;
            *data_size = (*image).size;

            // if alpha exists it precedes image, update the size allowing for
            // intervening chunks.
            if (*alpha).size > 0 {
                let inter_size = if (*image).offset > 0 {
                    (*image).offset - ((*alpha).offset + (*alpha).size)
                } else {
                    0
                };
                start_offset = (*alpha).offset;
                *data_size += (*alpha).size + inter_size;
            }
            return mem_buf.add(start_offset);
        }
        ptr::null()
    }
}

/// Create a whole 'frame' from VP8 (+ alpha) or lossless.
unsafe fn synthesize_frame(
    dmux: *const WebPDemuxer,
    frame: *const Frame,
    iter: *mut WebPIterator,
) -> bool {
    unsafe {
        let mem_buf = (*dmux).mem.buf;
        let mut payload_size: size_t = 0;
        let payload = get_frame_payload(mem_buf, frame, &mut payload_size);
        if payload.is_null() {
            return false;
        }
        debug_assert!(!frame.is_null());

        (*iter).frame_num = (*frame).frame_num;
        (*iter).num_frames = (*dmux).num_frames;
        (*iter).x_offset = (*frame).x_offset;
        (*iter).y_offset = (*frame).y_offset;
        (*iter).width = (*frame).width;
        (*iter).height = (*frame).height;
        (*iter).has_alpha = (*frame).has_alpha;
        (*iter).duration = (*frame).duration;
        (*iter).dispose_method = (*frame).dispose_method;
        (*iter).blend_method = (*frame).blend_method;
        (*iter).complete = (*frame).complete;
        (*iter).fragment.bytes = payload;
        (*iter).fragment.size = payload_size;
        true
    }
}

unsafe fn set_frame(frame_num: c_int, iter: *mut WebPIterator) -> bool {
    unsafe {
        let dmux = (*iter).private_ as *const WebPDemuxer;
        if dmux.is_null() || frame_num < 0 {
            return false;
        }
        if frame_num > (*dmux).num_frames {
            return false;
        }
        let mut real_frame_num = frame_num;
        if real_frame_num == 0 {
            real_frame_num = (*dmux).num_frames;
        }

        let frame = get_frame(dmux, real_frame_num);
        if frame.is_null() {
            return false;
        }

        synthesize_frame(dmux, frame, iter)
    }
}

/// Retrieves frame 'frame' from 'dmux'.
/// 'iter->fragment' points to the frame on return from this function.
/// Setting 'frame' equal to 0 will return the last frame of the image.
/// Returns false if 'dmux' is NULL or frame 'frame' is not present.
/// Call WebPDemuxReleaseIterator() when use of the iterator is complete.
/// NOTE: 'dmux' must persist for the lifetime of 'iter'.
#[must_use]
#[unsafe(export_name = prefix!(WebPDemuxGetFrame))]
pub unsafe extern "C" fn WebPDemuxGetFrame(
    dmux: *const WebPDemuxer,
    frame: c_int,
    iter: *mut WebPIterator,
) -> c_int {
    unsafe {
        if iter.is_null() {
            return 0;
        }

        ptr::write(iter, WebPIterator::default());
        (*iter).private_ = dmux as *mut c_void;
        set_frame(frame, iter) as c_int
    }
}

/// Sets 'iter->fragment' to point to the next ('iter->frame_num' + 1) or
/// previous ('iter->frame_num' - 1) frame. These functions do not loop.
/// Returns true on success, false otherwise.
#[must_use]
#[unsafe(export_name = prefix!(WebPDemuxNextFrame))]
pub unsafe extern "C" fn WebPDemuxNextFrame(iter: *mut WebPIterator) -> c_int {
    unsafe {
        if iter.is_null() {
            return 0;
        }
        set_frame((*iter).frame_num + 1, iter) as c_int
    }
}

#[must_use]
#[unsafe(export_name = prefix!(WebPDemuxPrevFrame))]
pub unsafe extern "C" fn WebPDemuxPrevFrame(iter: *mut WebPIterator) -> c_int {
    unsafe {
        if iter.is_null() {
            return 0;
        }
        if (*iter).frame_num <= 1 {
            return 0;
        }
        set_frame((*iter).frame_num - 1, iter) as c_int
    }
}

/// Releases any memory associated with 'iter'.
/// Must be called before any subsequent calls to WebPDemuxGetChunk() on the same
/// iter. Also, must be called before destroying the associated WebPDemuxer with
/// WebPDemuxDelete().
#[unsafe(export_name = prefix!(WebPDemuxReleaseIterator))]
pub unsafe extern "C" fn WebPDemuxReleaseIterator(iter: *mut WebPIterator) {
    let _ = iter;
}

// -----------------------------------------------------------------------------
// Chunk iteration

unsafe fn chunk_count(dmux: *const WebPDemuxer, fourcc: *const c_char) -> c_int {
    unsafe {
        let mem_buf = (*dmux).mem.buf;
        let mut c = (*dmux).chunks;
        let mut count = 0;
        while !c.is_null() {
            let header = mem_buf.add((*c).data.offset);
            if memcmp(header as *const c_void, fourcc as *const c_void, TAG_SIZE) == 0 {
                count += 1;
            }
            c = (*c).next;
        }
        count
    }
}

unsafe fn get_chunk(
    dmux: *const WebPDemuxer,
    fourcc: *const c_char,
    chunk_num: c_int,
) -> *const Chunk {
    unsafe {
        let mem_buf = (*dmux).mem.buf;
        let mut c = (*dmux).chunks;
        let mut count = 0;
        while !c.is_null() {
            let header = mem_buf.add((*c).data.offset);
            if memcmp(header as *const c_void, fourcc as *const c_void, TAG_SIZE) == 0 {
                count += 1;
            }
            if count == chunk_num {
                break;
            }
            c = (*c).next;
        }
        c
    }
}

unsafe fn set_chunk(fourcc: *const c_char, chunk_num: c_int, iter: *mut WebPChunkIterator) -> bool {
    unsafe {
        let dmux = (*iter).private_ as *const WebPDemuxer;
        if dmux.is_null() || fourcc.is_null() || chunk_num < 0 {
            return false;
        }
        let count = chunk_count(dmux, fourcc);
        if count == 0 {
            return false;
        }
        let mut real_chunk_num = chunk_num;
        if real_chunk_num == 0 {
            real_chunk_num = count;
        }

        if real_chunk_num <= count {
            let mem_buf = (*dmux).mem.buf;
            let chunk = get_chunk(dmux, fourcc, real_chunk_num);
            (*iter).chunk.bytes = mem_buf.add((*chunk).data.offset + CHUNK_HEADER_SIZE);
            (*iter).chunk.size = (*chunk).data.size - CHUNK_HEADER_SIZE;
            (*iter).num_chunks = count;
            (*iter).chunk_num = real_chunk_num;
            return true;
        }
        false
    }
}

/// Retrieves the 'chunk_num' instance of the chunk with id 'fourcc' from
/// 'dmux'.
/// 'fourcc' is a character array containing the fourcc of the chunk to return,
/// e.g., "ICCP", "XMP ", "EXIF", etc.
/// Setting 'chunk_num' equal to 0 will return the last chunk in a set.
/// Returns true if the chunk is found, false otherwise. Image related chunk
/// payloads are accessed through WebPDemuxGetFrame() and related functions.
/// Call WebPDemuxReleaseChunkIterator() when use of the iterator is complete.
/// NOTE: 'dmux' must persist for the lifetime of the iterator.
#[must_use]
#[unsafe(export_name = prefix!(WebPDemuxGetChunk))]
pub unsafe extern "C" fn WebPDemuxGetChunk(
    dmux: *const WebPDemuxer,
    /* intended size: 4 */ fourcc: *const c_char,
    chunk_num: c_int,
    iter: *mut WebPChunkIterator,
) -> c_int {
    unsafe {
        if iter.is_null() {
            return 0;
        }

        ptr::write(iter, WebPChunkIterator::default());
        (*iter).private_ = dmux as *mut c_void;
        set_chunk(fourcc, chunk_num, iter) as c_int
    }
}

/// Sets 'iter->chunk' to point to the next ('iter->chunk_num' + 1) or previous
/// ('iter->chunk_num' - 1) chunk. These functions do not loop.
/// Returns true on success, false otherwise.
#[must_use]
#[unsafe(export_name = prefix!(WebPDemuxNextChunk))]
pub unsafe extern "C" fn WebPDemuxNextChunk(iter: *mut WebPChunkIterator) -> c_int {
    unsafe {
        if !iter.is_null() {
            let fourcc = (*iter).chunk.bytes.sub(CHUNK_HEADER_SIZE) as *const c_char;
            return set_chunk(fourcc, (*iter).chunk_num + 1, iter) as c_int;
        }
        0
    }
}

#[must_use]
#[unsafe(export_name = prefix!(WebPDemuxPrevChunk))]
pub unsafe extern "C" fn WebPDemuxPrevChunk(iter: *mut WebPChunkIterator) -> c_int {
    unsafe {
        if !iter.is_null() && (*iter).chunk_num > 1 {
            let fourcc = (*iter).chunk.bytes.sub(CHUNK_HEADER_SIZE) as *const c_char;
            return set_chunk(fourcc, (*iter).chunk_num - 1, iter) as c_int;
        }
        0
    }
}

/// Releases any memory associated with '_iter'.
/// Must be called before destroying the associated WebPDemuxer with
/// WebPDemuxDelete().
#[unsafe(export_name = prefix!(WebPDemuxReleaseChunkIterator))]
pub unsafe extern "C" fn WebPDemuxReleaseChunkIterator(_iter: *mut WebPChunkIterator) {}
