// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//  WebP container demux.
//

use crate::utils::{webp_safe_calloc, webp_safe_free};
use crate::webp::decode::{webp_get_features, VP8StatusCode, WebPBitstreamFeatures};
use crate::webp::demux::{WebPChunkIterator, WebPDemuxState, WebPIterator, WEBP_DEMUX_ABI_VERSION};
use crate::webp::format_constants::{
    mkfourcc, ANIM_CHUNK_SIZE, ANMF_CHUNK_SIZE, CHUNK_HEADER_SIZE, CHUNK_SIZE_BYTES,
    MAX_CHUNK_PAYLOAD, MAX_IMAGE_AREA, RIFF_HEADER_SIZE, TAG_SIZE, VP8X_CHUNK_SIZE,
};
use crate::webp::mux_types::{WebPData, WebPFeatureFlags, WebPMuxAnimBlend, WebPMuxAnimDispose};
use crate::webp::types::webp_abi_is_incompatible;

use libc::{c_char, c_int, c_void, memcmp, size_t};
use std::{mem, ptr, slice};

const DMUX_MAJ_VERSION: c_int = 1;
const DMUX_MIN_VERSION: c_int = 6;
const DMUX_REV_VERSION: c_int = 0;

#[derive(Copy, Clone, Debug, Default)]
struct MemBuffer<'buf> {
    buf: &'buf [u8],
    /// Start location of the remaining data.
    start: size_t,
    /// RIFF chunk end location, can be > `buf.len()`.
    riff_end: size_t,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct ChunkData {
    offset: size_t,
    size: size_t,
}

#[repr(C)]
struct Frame {
    x_offset: c_int,
    y_offset: c_int,
    width: c_int,
    height: c_int,
    has_alpha: c_int,
    duration: c_int,
    dispose_method: WebPMuxAnimDispose,
    blend_method: WebPMuxAnimBlend,
    frame_num: c_int,
    /// `img_components` contains a full image.
    complete: c_int,
    /// 0=VP8{,L} 1=ALPH.
    img_components: [ChunkData; 2],
    next: *mut Frame,
}

#[repr(C)]
struct Chunk {
    data: ChunkData,
    next: *mut Chunk,
}

#[repr(C)]
pub struct WebPDemuxer {
    // Safety invariant: Derived from `(*data).bytes` passed to `WebPDemuxInternal` (valid for
    // reads and unmodified until `WebPDemuxDelete`), and every stored `Frame::img_components`
    // and `Chunk::data` `[offset, offset + size)` range lies within that allocation and fits in
    // `isize::MAX`.
    data_ptr: *const u8,
    state: WebPDemuxState,
    is_ext_format: c_int,
    feature_flags: u32,
    canvas_width: c_int,
    canvas_height: c_int,
    loop_count: c_int,
    bgcolor: u32,
    num_frames: c_int,
    frames: *mut Frame,
    frames_tail: *mut *mut Frame,
    // non-image chunks
    chunks: *mut Chunk,
    chunks_tail: *mut *mut Chunk,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[must_use]
enum ParseStatus {
    ParseOk,
    ParseNeedMoreData,
    ParseError,
}

#[derive(Copy, Clone)]
struct ChunkParser {
    id: [u8; 4],
    parse: unsafe fn(*mut WebPDemuxer, &mut MemBuffer<'_>) -> ParseStatus,
    valid: unsafe fn(&WebPDemuxer) -> bool,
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

impl<'buf> MemBuffer<'buf> {
    fn new(buf: &'buf [u8]) -> Self {
        Self { buf, start: 0, riff_end: 0 }
    }

    /// Returns the remaining data size available in `self`.
    #[inline(always)]
    #[must_use]
    fn data_size(&self) -> size_t {
        self.buf.len() - self.start
    }

    #[inline(always)]
    #[must_use]
    fn buf_size(&self) -> size_t {
        self.buf.len()
    }

    #[inline(always)]
    #[must_use]
    fn as_slice(&self) -> &'buf [u8] {
        self.buf
    }

    #[inline(always)]
    #[must_use]
    fn start(&self) -> size_t {
        self.start
    }

    #[inline(always)]
    #[must_use]
    fn riff_end(&self) -> size_t {
        self.riff_end
    }

    #[inline(always)]
    #[must_use]
    fn at_riff_end(&self) -> bool {
        self.start == self.riff_end
    }

    /// Returns true if `size` exceeds the end of the RIFF chunk.
    #[inline(always)]
    #[must_use]
    fn size_is_invalid(&self, size: size_t) -> bool {
        size > self.riff_end - self.start
    }

    #[inline(always)]
    fn skip(&mut self, size: size_t) {
        self.start += size;
        debug_assert!(self.start <= self.buf.len());
    }

    #[inline(always)]
    fn rewind(&mut self, size: size_t) {
        self.start -= size;
    }

    #[inline(always)]
    #[must_use]
    fn remaining(&self) -> &'buf [u8] {
        &self.buf[self.start..]
    }

    #[inline(always)]
    #[must_use]
    fn slice_at(&self, offset: size_t, size: size_t) -> &'buf [u8] {
        &self.buf[offset..offset + size]
    }

    fn truncate_to_riff_end(&mut self, riff_end: size_t) {
        self.riff_end = riff_end;
        if self.buf.len() > riff_end {
            self.buf = &self.buf[..riff_end];
        }
    }

    #[must_use]
    fn peek_tag(&self) -> Option<[u8; TAG_SIZE]> {
        self.remaining().first_chunk::<TAG_SIZE>().copied()
    }

    #[inline(always)]
    fn read_bytes<const N: usize>(&mut self) -> [u8; N] {
        let bytes = *self.remaining().first_chunk::<N>().expect("MemBuffer read out of bounds");
        self.start += N;
        bytes
    }

    /// Reads one byte from `self` and advances `start`.
    #[inline(always)]
    fn read_byte(&mut self) -> u8 {
        self.read_bytes::<1>()[0]
    }

    /// Reads a 16-bit little-endian value from `self` and advances `start`.
    #[inline(always)]
    fn read_le16s(&mut self) -> c_int {
        u16::from_le_bytes(self.read_bytes::<2>()) as c_int
    }

    /// Reads a 24-bit little-endian value from `self` and advances `start`.
    #[inline(always)]
    fn read_le24s(&mut self) -> c_int {
        let [b0, b1, b2] = self.read_bytes::<3>();
        u32::from_le_bytes([b0, b1, b2, 0]) as c_int
    }

    /// Reads a 32-bit little-endian value from `self` and advances `start`.
    #[inline(always)]
    fn read_le32(&mut self) -> u32 {
        u32::from_le_bytes(self.read_bytes::<4>())
    }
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
#[must_use]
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

fn set_frame_info(
    start_offset: size_t,
    size: size_t,
    frame_num: c_int,
    complete: c_int,
    features: &WebPBitstreamFeatures,
    frame: &mut Frame,
) {
    frame.img_components[0].offset = start_offset;
    frame.img_components[0].size = size;
    frame.width = features.width;
    frame.height = features.height;
    frame.has_alpha |= features.has_alpha;
    frame.frame_num = frame_num;
    frame.complete = complete;
}

/// Store image bearing chunks to 'frame'. 'min_size' is an optional size
/// requirement, it may be zero.
///
/// # Safety
///
/// The caller must ensure that `frame` is non-null, properly aligned for `Frame`, dereferenceable
/// for reads and writes of `size_of::<Frame>()` bytes within a single live allocation, points to a
/// valid, initialized `Frame` value (including valid `WebPMuxAnimDispose` and `WebPMuxAnimBlend`
/// discriminants), and is exclusively accessible with no aliasing references for the duration of
/// this call.
unsafe fn store_frame(
    frame_num: c_int,
    min_size: u32,
    mem: &mut MemBuffer<'_>,
    frame: *mut Frame,
) -> ParseStatus {
    unsafe {
        if mem.data_size() < CHUNK_HEADER_SIZE || mem.data_size() < min_size as size_t {
            return ParseStatus::ParseNeedMoreData;
        }

        let mut alpha_chunks = 0;
        let mut image_chunks = 0;
        let mut is_done = false;
        let mut status = ParseStatus::ParseOk;

        let done = |mem: &mut MemBuffer<'_>| -> bool {
            mem.rewind(CHUNK_HEADER_SIZE);
            true
        };

        loop {
            let chunk_start_offset = mem.start();
            let fourcc = mem.read_le32();
            let payload_size = mem.read_le32();

            if payload_size as size_t > MAX_CHUNK_PAYLOAD {
                return ParseStatus::ParseError;
            }

            let payload_size_padded = payload_size + (payload_size & 1);
            let payload_available = if payload_size_padded as size_t > mem.data_size() {
                mem.data_size()
            } else {
                payload_size_padded as size_t
            };
            let chunk_size = CHUNK_HEADER_SIZE + payload_available;
            if mem.size_is_invalid(payload_size_padded as size_t) {
                return ParseStatus::ParseError;
            }
            if payload_size_padded as size_t > mem.data_size() {
                status = ParseStatus::ParseNeedMoreData;
            }

            if fourcc == mkfourcc(b'A', b'L', b'P', b'H') {
                if alpha_chunks == 0 {
                    alpha_chunks += 1;
                    (*frame).img_components[1].offset = chunk_start_offset;
                    (*frame).img_components[1].size = chunk_size;
                    (*frame).has_alpha = 1;
                    (*frame).frame_num = frame_num;
                    mem.skip(payload_available);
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
                    let mut features = WebPBitstreamFeatures::default();
                    let chunk_slice = mem.slice_at(chunk_start_offset, chunk_size);
                    let vp8_status =
                        webp_get_features(chunk_slice.as_ptr(), chunk_slice.len(), &mut features);
                    if status == ParseStatus::ParseNeedMoreData
                        && vp8_status == VP8StatusCode::Vp8StatusNotEnoughData
                    {
                        return ParseStatus::ParseNeedMoreData;
                    } else if vp8_status != VP8StatusCode::Vp8StatusOk {
                        // We have enough data, and yet WebPGetFeatures() failed.
                        return ParseStatus::ParseError;
                    }
                    image_chunks += 1;
                    // SAFETY: The caller of `store_frame` guarantees `frame` is non-null, properly
                    // aligned, dereferenceable for reads and writes of `size_of::<Frame>()` bytes
                    // within a single live allocation, points to a valid, initialized `Frame`
                    // value (including valid `WebPMuxAnimDispose` and `WebPMuxAnimBlend`
                    // discriminants), and is exclusively accessible with no aliasing references
                    // during this call.
                    set_frame_info(
                        chunk_start_offset,
                        chunk_size,
                        frame_num,
                        (status == ParseStatus::ParseOk) as c_int,
                        &features,
                        &mut *frame,
                    );
                    mem.skip(payload_available);
                } else {
                    // Restore fourcc/size when moving up one level in parsing.
                    is_done = done(mem);
                }
            } else {
                // Restore fourcc/size when moving up one level in parsing.
                is_done = done(mem);
            }

            if mem.at_riff_end() {
                is_done = true;
            } else if mem.data_size() < CHUNK_HEADER_SIZE {
                status = ParseStatus::ParseNeedMoreData;
            }

            if is_done || status != ParseStatus::ParseOk {
                break;
            }
        }

        if status == ParseStatus::ParseOk && image_chunks == 0 {
            ParseStatus::ParseError
        } else {
            status
        }
    }
}

/// Creates a new Frame if 'actual_size' is within bounds and 'mem' contains
/// enough data ('min_size') to parse the payload.
/// Returns PARSE_OK on success with *frame pointing to the new Frame.
/// Returns PARSE_NEED_MORE_DATA with insufficient data, PARSE_ERROR otherwise.
unsafe fn new_frame(
    mem: &MemBuffer<'_>,
    min_size: u32,
    actual_size: u32,
    frame: *mut *mut Frame,
) -> ParseStatus {
    unsafe {
        if mem.size_is_invalid(min_size as size_t) {
            return ParseStatus::ParseError;
        }
        if actual_size < min_size {
            return ParseStatus::ParseError;
        }
        if mem.data_size() < min_size as size_t {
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
unsafe fn parse_animation_frame(
    dmux: *mut WebPDemuxer,
    mem: &mut MemBuffer<'_>,
    frame_chunk_size: u32,
) -> ParseStatus {
    unsafe {
        let mut frame: *mut Frame = ptr::null_mut();
        let status = new_frame(mem, ANMF_CHUNK_SIZE as u32, frame_chunk_size, &mut frame);
        if status != ParseStatus::ParseOk {
            return status;
        }

        (*frame).x_offset = 2 * mem.read_le24s();
        (*frame).y_offset = 2 * mem.read_le24s();
        (*frame).width = 1 + mem.read_le24s();
        (*frame).height = 1 + mem.read_le24s();
        (*frame).duration = mem.read_le24s();
        let bits = mem.read_byte() as c_int;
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
        let start_offset = mem.start();
        let anmf_payload_size = frame_chunk_size - ANMF_CHUNK_SIZE as u32;
        let mut status = store_frame((*dmux).num_frames + 1, anmf_payload_size, mem, frame);
        if status != ParseStatus::ParseError
            && mem.start() - start_offset > anmf_payload_size as size_t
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
#[must_use]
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

fn read_header(mem: &mut MemBuffer<'_>) -> ParseStatus {
    let min_size = RIFF_HEADER_SIZE + CHUNK_HEADER_SIZE;
    // Basic file level validation.
    if mem.data_size() < min_size {
        return ParseStatus::ParseNeedMoreData;
    }

    let remaining = mem.remaining();
    if &remaining[..TAG_SIZE] != b"RIFF"
        || &remaining[CHUNK_HEADER_SIZE..CHUNK_HEADER_SIZE + CHUNK_SIZE_BYTES] != b"WEBP"
    {
        return ParseStatus::ParseError;
    }

    let riff_size = u32::from_le_bytes(
        remaining[TAG_SIZE..TAG_SIZE + CHUNK_SIZE_BYTES]
            .try_into()
            .expect("4-byte RIFF size slice"),
    );
    if (riff_size as size_t) < CHUNK_HEADER_SIZE {
        return ParseStatus::ParseError;
    }
    if riff_size as size_t > MAX_CHUNK_PAYLOAD {
        return ParseStatus::ParseError;
    }

    // There's no point in reading past the end of the RIFF chunk
    mem.truncate_to_riff_end(riff_size as size_t + CHUNK_HEADER_SIZE);
    mem.skip(RIFF_HEADER_SIZE);
    ParseStatus::ParseOk
}

unsafe fn parse_single_image(dmux: *mut WebPDemuxer, mem: &mut MemBuffer<'_>) -> ParseStatus {
    unsafe {
        let min_size = CHUNK_HEADER_SIZE;

        if !(*dmux).frames.is_null() {
            return ParseStatus::ParseError;
        }
        if mem.size_is_invalid(min_size) {
            return ParseStatus::ParseError;
        }
        if mem.data_size() < min_size {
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
        if status != ParseStatus::ParseError && (*frame).frame_num > 0 {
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

/// Parses the chunks that follow the 'VP8X' chunk.
///
/// # Panics
///
/// Panics if `mem.data_size() < CHUNK_HEADER_SIZE`.
///
/// # Safety
///
/// The caller must ensure that:
/// - `dmux` is non-null, aligned, and points to an initialized `WebPDemuxer`, and that no
///   reference to `*dmux` or any of its fields is live during the call;
/// - `(*dmux).frames_tail` and `(*dmux).chunks_tail` point to the tail links of the frame and
///   chunk lists, and every node in those lists is a valid allocation.
unsafe fn parse_vp8x_chunks(dmux: *mut WebPDemuxer, mem: &mut MemBuffer<'_>) -> ParseStatus {
    unsafe {
        let is_animation = ((*dmux).feature_flags & WebPFeatureFlags::AnimationFlag as u32) != 0;
        let mut anim_chunks = 0;
        let mut status = ParseStatus::ParseOk;

        loop {
            let mut should_store_chunk = true;
            let chunk_start_offset = mem.start();
            let fourcc = mem.read_le32();
            let chunk_size = mem.read_le32();

            if chunk_size as size_t > MAX_CHUNK_PAYLOAD {
                return ParseStatus::ParseError;
            }

            let chunk_size_padded = chunk_size + (chunk_size & 1);
            if mem.size_is_invalid(chunk_size_padded as size_t) {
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
                mem.rewind(CHUNK_HEADER_SIZE);
                status = parse_single_image(dmux, mem);
            } else if fourcc == mkfourcc(b'A', b'N', b'I', b'M') {
                if (chunk_size_padded as size_t) < ANIM_CHUNK_SIZE {
                    return ParseStatus::ParseError;
                }
                if mem.data_size() < chunk_size_padded as size_t {
                    status = ParseStatus::ParseNeedMoreData;
                } else if anim_chunks == 0 {
                    anim_chunks += 1;
                    (*dmux).bgcolor = mem.read_le32();
                    (*dmux).loop_count = mem.read_le16s();
                    mem.skip(chunk_size_padded as size_t - ANIM_CHUNK_SIZE);
                } else {
                    should_store_chunk = false;
                    if chunk_size_padded as size_t <= mem.data_size() {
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
                        mem.skip(chunk_size_padded as size_t);
                    } else {
                        status = ParseStatus::ParseNeedMoreData;
                    }
                }
            } else if fourcc == mkfourcc(b'A', b'N', b'M', b'F') {
                if anim_chunks == 0 {
                    // 'ANIM' precedes frames.
                    return ParseStatus::ParseError;
                }
                status = parse_animation_frame(dmux, mem, chunk_size_padded);
            } else if fourcc == mkfourcc(b'I', b'C', b'C', b'P') {
                should_store_chunk =
                    ((*dmux).feature_flags & WebPFeatureFlags::IccpFlag as u32) != 0;
                if chunk_size_padded as size_t <= mem.data_size() {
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
                    mem.skip(chunk_size_padded as size_t);
                } else {
                    status = ParseStatus::ParseNeedMoreData;
                }
            } else if fourcc == mkfourcc(b'E', b'X', b'I', b'F') {
                should_store_chunk =
                    ((*dmux).feature_flags & WebPFeatureFlags::ExifFlag as u32) != 0;
                if chunk_size_padded as size_t <= mem.data_size() {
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
                    mem.skip(chunk_size_padded as size_t);
                } else {
                    status = ParseStatus::ParseNeedMoreData;
                }
            } else if fourcc == mkfourcc(b'X', b'M', b'P', b' ') {
                should_store_chunk =
                    ((*dmux).feature_flags & WebPFeatureFlags::XmpFlag as u32) != 0;
                if chunk_size_padded as size_t <= mem.data_size() {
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
                    mem.skip(chunk_size_padded as size_t);
                } else {
                    status = ParseStatus::ParseNeedMoreData;
                }
            } else {
                if chunk_size_padded as size_t <= mem.data_size() {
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
                    mem.skip(chunk_size_padded as size_t);
                } else {
                    status = ParseStatus::ParseNeedMoreData;
                }
            }

            if mem.at_riff_end() {
                break;
            } else if mem.data_size() < CHUNK_HEADER_SIZE {
                status = ParseStatus::ParseNeedMoreData;
            }

            if status != ParseStatus::ParseOk {
                break;
            }
        }

        status
    }
}

unsafe fn parse_vp8x(dmux: *mut WebPDemuxer, mem: &mut MemBuffer<'_>) -> ParseStatus {
    unsafe {
        if mem.data_size() < CHUNK_HEADER_SIZE {
            return ParseStatus::ParseNeedMoreData;
        }

        (*dmux).is_ext_format = 1;
        mem.skip(TAG_SIZE);
        let vp8x_size = mem.read_le32();
        if vp8x_size as size_t > MAX_CHUNK_PAYLOAD {
            return ParseStatus::ParseError;
        }
        if (vp8x_size as size_t) < VP8X_CHUNK_SIZE {
            return ParseStatus::ParseError;
        }
        let vp8x_size = vp8x_size + (vp8x_size & 1);
        if mem.size_is_invalid(vp8x_size as size_t) {
            return ParseStatus::ParseError;
        }
        if mem.data_size() < vp8x_size as size_t {
            return ParseStatus::ParseNeedMoreData;
        }

        (*dmux).feature_flags = mem.read_byte() as u32;
        mem.skip(3); // Reserved.
        (*dmux).canvas_width = 1 + mem.read_le24s();
        (*dmux).canvas_height = 1 + mem.read_le24s();
        if (*dmux).canvas_width as u64 * (*dmux).canvas_height as u64 >= MAX_IMAGE_AREA {
            return ParseStatus::ParseError; // image final dimension is too large
        }
        mem.skip(vp8x_size as size_t - VP8X_CHUNK_SIZE); // skip any trailing data.
        (*dmux).state = WebPDemuxState::WebpDemuxParsedHeader;

        if mem.size_is_invalid(CHUNK_HEADER_SIZE) {
            return ParseStatus::ParseError;
        }
        if mem.data_size() < CHUNK_HEADER_SIZE {
            return ParseStatus::ParseNeedMoreData;
        }

        parse_vp8x_chunks(dmux, mem)
    }
}

// -----------------------------------------------------------------------------
// Format validation

/// # Safety
/// `dmux.frames` must be null or point to a valid, aligned, initialized `Frame`
/// allocation with no concurrent mutable aliasing during this call.
#[must_use]
unsafe fn is_valid_simple_format(dmux: &WebPDemuxer) -> bool {
    if dmux.state == WebPDemuxState::WebpDemuxParsingHeader {
        return true;
    }

    if dmux.canvas_width <= 0 || dmux.canvas_height <= 0 {
        return false;
    }
    // SAFETY: Caller guarantees `dmux.frames` is null or a valid, aligned, initialized `Frame`.
    let Some(frame) = (unsafe { dmux.frames.as_ref() }) else {
        return false;
    };

    if frame.width <= 0 || frame.height <= 0 {
        return false;
    }
    true
}

/// If 'exact' is true, check that the image resolution matches the canvas.
/// If 'exact' is false, check that the x/y offsets do not exceed the canvas.
#[must_use]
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

/// # Safety
/// `dmux.frames` must be null or the head of a valid, null-terminated list of aligned,
/// initialized `Frame` allocations with no concurrent mutable aliasing during this call.
#[must_use]
unsafe fn is_valid_extended_format(dmux: &WebPDemuxer) -> bool {
    unsafe {
        let is_animation = (dmux.feature_flags & WebPFeatureFlags::AnimationFlag as u32) != 0;
        let mut f = dmux.frames;

        if dmux.state == WebPDemuxState::WebpDemuxParsingHeader {
            return true;
        }

        if dmux.canvas_width <= 0 || dmux.canvas_height <= 0 {
            return false;
        }
        if dmux.loop_count < 0 {
            return false;
        }
        if dmux.state == WebPDemuxState::WebpDemuxDone && dmux.frames.is_null() {
            return false;
        }
        if (dmux.feature_flags & !(WebPFeatureFlags::AllValidFlags as u32)) != 0 {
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
                    if dmux.state == WebPDemuxState::WebpDemuxDone {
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
                    && !check_frame_bounds(f, !is_animation, dmux.canvas_width, dmux.canvas_height)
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

/// Initializes `dmux` header state and caches `mem.as_slice().as_ptr()` in `data_ptr`.
///
/// # Safety
///
/// - `dmux` must be non-null, properly aligned, and valid for exclusive writes to `WebPDemuxer`.
/// - The allocation backing `mem.as_slice()` must remain valid and unmodified until
///   `WebPDemuxDelete` is called on `dmux` (per `WebPDemuxInternal`'s `# Safety` contract), since
///   `(*dmux).data_ptr` stores `mem.as_slice().as_ptr()` beyond `'buf`.
unsafe fn init_demux(dmux: *mut WebPDemuxer, mem: &MemBuffer<'_>) {
    unsafe {
        (*dmux).state = WebPDemuxState::WebpDemuxParsingHeader;
        (*dmux).loop_count = 1;
        (*dmux).bgcolor = 0xFFFFFFFF; // White background by default.
        (*dmux).canvas_width = -1;
        (*dmux).canvas_height = -1;
        (*dmux).frames_tail = &mut (*dmux).frames;
        (*dmux).chunks_tail = &mut (*dmux).chunks;
        (*dmux).data_ptr = mem.as_slice().as_ptr();
    }
}

/// Creates a single-frame `WebPDemuxer` from a raw VP8/VP8L bitstream when no RIFF header exists.
///
/// # Safety
///
/// - `demuxer` must be non-null, properly aligned, and valid for exclusive writes, and must not
///   overlap `mem.as_slice()`.
/// - The allocation backing `mem.as_slice()` must remain valid and unmodified until
///   `WebPDemuxDelete` is called on any non-null `*demuxer` returned (per `WebPDemuxInternal`'s
///   `# Safety` contract), since `data_ptr` retains `mem.as_slice().as_ptr()` beyond `'buf`.
unsafe fn create_raw_image_demuxer(
    mem: &MemBuffer<'_>,
    demuxer: *mut *mut WebPDemuxer,
) -> ParseStatus {
    unsafe {
        let mut features = WebPBitstreamFeatures::default();
        let data_slice = mem.as_slice();
        let status = webp_get_features(data_slice.as_ptr(), data_slice.len(), &mut features);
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
        // SAFETY: `frame` was just allocated by `webp_safe_calloc(1, size_of::<Frame>())`,
        // checked non-null, is properly aligned and dereferenceable for reads and writes of
        // `size_of::<Frame>()` bytes within a single live allocation, is fully initialized (all
        // zero bytes are valid for every `Frame` field, including
        // `WebPMuxAnimDispose::WebpMuxDisposeNone` and `WebPMuxAnimBlend::WebpMuxBlend`), and has
        // not yet been linked into `dmux`, so no aliasing references exist.
        set_frame_info(
            0,
            mem.buf_size(),
            1, /* frame_num */
            1, /* complete */
            &features,
            &mut *frame,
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

        // SAFETY: `dmux` was allocated and initialized above.
        debug_assert!(is_valid_simple_format(&*dmux));
        *demuxer = dmux;
        ParseStatus::ParseOk
    }
}

/// Internal, version-checked, entry point.
///
/// # Safety
///
/// - `data` must either be null or be properly aligned for `WebPData`, valid for reads of
///   `size_of::<WebPData>()` initialized bytes, and not concurrently mutated during this call.
/// - When `data` is non-null, `(*data).bytes` (if non-null and `(*data).size > 0`) must point to
///   `(*data).size` initialized, readable bytes within a single live allocation, and must remain
///   valid and unmodified for the entire duration of this call and (if a non-null `WebPDemuxer` is
///   returned) until `WebPDemuxDelete` is called on it.
/// - `state` must either be null or be properly aligned for `WebPDemuxState`, valid for writes
///   of `size_of::<WebPDemuxState>()` bytes, must not overlap `data` or (when `(*data).bytes` is
///   non-null and `(*data).size > 0`) `(*data).bytes[..(*data).size]`, and must not be
///   concurrently accessed during this call.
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
        if data.is_null()
            || (*data).bytes.is_null()
            || (*data).size == 0
            || (*data).size > isize::MAX as usize
        {
            return ptr::null_mut();
        }

        // SAFETY: `(*data).bytes` is non-null, `u8` has alignment 1, `(*data).size <= isize::MAX`,
        // and the function's `# Safety` contract guarantees `(*data).size` initialized readable
        // bytes in a single live allocation that is not mutated during this call.
        let data_slice = slice::from_raw_parts((*data).bytes, (*data).size);
        let mut mem = MemBuffer::new(data_slice);

        let mut status = read_header(&mut mem);
        if status != ParseStatus::ParseOk {
            // If parsing of the webp file header fails attempt to handle a raw
            // VP8/VP8L frame. Note 'allow_partial' is ignored in this case.
            if status == ParseStatus::ParseError {
                let mut dmux: *mut WebPDemuxer = ptr::null_mut();
                // SAFETY: `dmux` is a local exclusive out-pointer and `WebPDemuxInternal`'s
                // `# Safety` contract keeps `(*data).bytes[..(*data).size]` live and unmodified
                // until `WebPDemuxDelete`.
                status = create_raw_image_demuxer(&mem, &mut dmux);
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

        let partial = mem.buf_size() < mem.riff_end();
        if allow_partial == 0 && partial {
            return ptr::null_mut();
        }

        let dmux = webp_safe_calloc(1, mem::size_of::<WebPDemuxer>()) as *mut WebPDemuxer;
        if dmux.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: `dmux` was just allocated and `WebPDemuxInternal`'s `# Safety` contract keeps
        // `(*data).bytes[..(*data).size]` live and unmodified until `WebPDemuxDelete`.
        init_demux(dmux, &mem);

        let Some(tag) = mem.peek_tag() else {
            WebPDemuxDelete(dmux);
            return ptr::null_mut();
        };

        let mut status = ParseStatus::ParseError;
        for parser in &MASTER_CHUNKS {
            if tag == parser.id {
                status = (parser.parse)(dmux, &mut mem);
                if status == ParseStatus::ParseOk {
                    (*dmux).state = WebPDemuxState::WebpDemuxDone;
                }
                if status == ParseStatus::ParseNeedMoreData && !partial {
                    status = ParseStatus::ParseError;
                }
                // SAFETY: `dmux` is non-null, aligned, initialized, and not mutably aliased during
                // the call; `dmux.frames` is null or a valid, null-terminated list of initialized
                // `Frame` allocations populated by `parser.parse`.
                if status != ParseStatus::ParseError && !(parser.valid)(&*dmux) {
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
#[must_use]
unsafe fn synthesize_frame(
    dmux: *const WebPDemuxer,
    frame: *const Frame,
    iter: *mut WebPIterator,
) -> bool {
    unsafe {
        let mem_buf = (*dmux).data_ptr;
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

#[must_use]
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
        let mem_buf = (*dmux).data_ptr;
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
        let mem_buf = (*dmux).data_ptr;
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

#[must_use]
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
            let mem_buf = (*dmux).data_ptr;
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

#[cfg(test)]
mod tests {

    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn mem_buffer_reads_little_endian_and_skips_rewinds() {
        let data =
            [0x12u8, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x01, 0x02, b'V', b'P', b'8', b' '];
        let mut mem = MemBuffer::new(&data);

        expect_eq!(mem.data_size(), 14);
        expect_eq!(mem.read_byte(), 0x12);
        expect_eq!(mem.read_le16s(), 0x5634);
        expect_eq!(mem.read_le24s(), 0xbc9a78);
        expect_eq!(mem.read_le32(), 0x0201f0de);
        expect_eq!(mem.start(), 10);
        expect_eq!(mem.peek_tag(), Some(*b"VP8 "));

        mem.rewind(4);
        expect_eq!(mem.start(), 6);
        mem.skip(4);
        expect_eq!(mem.start(), 10);
        expect_eq!(mem.data_size(), 4);
    }

    #[gtest]
    fn read_header_parses_valid_riff_and_truncates_extra_bytes() {
        let mut data = Vec::new();
        data.extend_from_slice(b"RIFF");
        data.extend_from_slice(&12u32.to_le_bytes()); // riff_end = 12 + 8 = 20
        data.extend_from_slice(b"WEBP");
        data.extend_from_slice(b"VP8 ");
        data.extend_from_slice(&0u32.to_le_bytes());
        data.extend_from_slice(b"EXTRA");

        let mut mem = MemBuffer::new(&data);
        expect_eq!(read_header(&mut mem), ParseStatus::ParseOk);
        expect_eq!(mem.riff_end(), 20);
        expect_eq!(mem.buf_size(), 20);
        expect_eq!(mem.start(), RIFF_HEADER_SIZE);
        expect_eq!(mem.peek_tag(), Some(*b"VP8 "));
    }

    #[gtest]
    fn read_header_rejects_short_and_invalid_headers() {
        let short = [0u8; 19];
        let mut mem_short = MemBuffer::new(&short);
        expect_eq!(read_header(&mut mem_short), ParseStatus::ParseNeedMoreData);

        let mut bad_riff = *b"NOPE\x10\x00\x00\x00WEBPVP8 \x00\x00\x00\x00";
        let mut mem_bad_riff = MemBuffer::new(&bad_riff);
        expect_eq!(read_header(&mut mem_bad_riff), ParseStatus::ParseError);

        bad_riff[..4].copy_from_slice(b"RIFF");
        bad_riff[8..12].copy_from_slice(b"NOPE");
        let mut mem_bad_webp = MemBuffer::new(&bad_riff);
        expect_eq!(read_header(&mut mem_bad_webp), ParseStatus::ParseError);

        let mut small_size = *b"RIFF\x07\x00\x00\x00WEBPVP8 \x00\x00\x00\x00";
        let mut mem_small = MemBuffer::new(&small_size);
        expect_eq!(read_header(&mut mem_small), ParseStatus::ParseError);

        let oversized = (MAX_CHUNK_PAYLOAD as u32 + 1).to_le_bytes();
        small_size[4..8].copy_from_slice(&oversized);
        let mut mem_large = MemBuffer::new(&small_size);
        expect_eq!(read_header(&mut mem_large), ParseStatus::ParseError);
    }
}
