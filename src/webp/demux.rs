// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Demux API.
//! Enables extraction of image and extended format data from WebP files.

use super::decode::WebpCspMode;
use super::mux_types::{WebPData, WebPMuxAnimBlend, WebPMuxAnimDispose};
use libc::{c_int, c_void};
use std::ptr;

pub use crate::demux::{
    WebPAnimDecoder, WebPAnimDecoderDelete, WebPAnimDecoderGetDemuxer, WebPAnimDecoderGetInfo,
    WebPAnimDecoderGetNext, WebPAnimDecoderHasMoreFrames, WebPAnimDecoderNewInternal,
    WebPAnimDecoderOptionsInitInternal, WebPAnimDecoderReset, WebPDemuxDelete, WebPDemuxGetChunk,
    WebPDemuxGetFrame, WebPDemuxGetI, WebPDemuxInternal, WebPDemuxNextChunk, WebPDemuxNextFrame,
    WebPDemuxPrevChunk, WebPDemuxPrevFrame, WebPDemuxReleaseChunkIterator,
    WebPDemuxReleaseIterator, WebPDemuxer, WebPGetDemuxVersion,
};

/// MAJOR(8b) + MINOR(8b).
pub const WEBP_DEMUX_ABI_VERSION: c_int = 0x0107;

//------------------------------------------------------------------------------
// Life of a Demux object

#[repr(C)]
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum WebPDemuxState {
    /// An error occurred while parsing.
    WebpDemuxParseError = -1,
    /// Not enough data to parse full header.
    WebpDemuxParsingHeader = 0,
    /// Header parsing complete, data may be available.
    WebpDemuxParsedHeader = 1,
    /// Entire file has been parsed.
    WebpDemuxDone = 2,
}

/// Parses the full WebP file given by 'data'. For single images the WebP file
/// header alone or the file header and the chunk header may be absent.
/// Returns a WebPDemuxer object on successful parse, NULL otherwise.
#[inline(always)]
#[must_use]
pub fn webp_demux(data: *const WebPData) -> *mut WebPDemuxer {
    unsafe {
        WebPDemuxInternal(data, /* partial= */ 0, ptr::null_mut(), WEBP_DEMUX_ABI_VERSION)
    }
}

/// Parses the possibly incomplete WebP file given by 'data'.
/// If 'state' is non-NULL it will be set to indicate the status of the demuxer.
/// Returns NULL in case of error or if there isn't enough data to start parsing;
/// and a WebPDemuxer object on successful parse.
/// Note that WebPDemuxer keeps internal pointers to 'data' memory segment.
/// If this data is volatile, the demuxer object should be deleted (by calling
/// WebPDemuxDelete()) and webp_demux_partial() called again on the new data.
/// This is usually an inexpensive operation.
#[inline(always)]
#[must_use]
pub fn webp_demux_partial(data: *const WebPData, state: *mut WebPDemuxState) -> *mut WebPDemuxer {
    unsafe {
        return WebPDemuxInternal(data, /* partial= */ 1, state, WEBP_DEMUX_ABI_VERSION);
    }
}

//------------------------------------------------------------------------------
// Data/information extraction.

#[repr(C)]
pub enum WebPFormatFeature {
    /// bit-wise combination of WebPFeatureFlags
    /// corresponding to the 'VP8X' chunk (if present).
    WebpFfFormatFlags,
    WebpFfCanvasWidth,
    WebpFfCanvasHeight,
    /// only relevant for animated file
    WebpFfLoopCount,
    /// idem.
    WebpFfBackgroundColor,
    /// Number of frames present in the demux object.
    /// In case of a partial demux, this is the number
    /// of frames seen so far, with the last frame
    /// possibly being partial.
    WebpFfFrameCount,
}

//------------------------------------------------------------------------------
// Frame iteration.

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct WebPIterator {
    pub frame_num: c_int,
    /// Equivalent to WEBP_FF_FRAME_COUNT.
    pub num_frames: c_int,
    /// Offset relative to the canvas.
    pub x_offset: c_int,
    /// Idem.
    pub y_offset: c_int,
    /// Dimensions of this frame.
    pub width: c_int,
    /// Dimensions of this frame.
    pub height: c_int,
    /// Display duration in milliseconds.
    pub duration: c_int,
    /// Assuming an enum or similar for WebPMuxAnimDispose.
    pub dispose_method: WebPMuxAnimDispose,
    /// True if 'fragment' contains a full frame. Partial images may still be decoded with the WebP
    /// incremental decoder.
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub complete: c_int,
    /// The frame given by 'frame_num'. Note for historical reasons this is called a fragment.
    pub fragment: WebPData,
    /// True if the frame contains transparency.
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub has_alpha: c_int,
    /// Assuming an enum or similar for WebPMuxAnimBlend.
    pub blend_method: WebPMuxAnimBlend,

    /// Padding for later use.
    pad: [u32; 2],
    /// For internal use only.
    pub private_: *mut c_void,
}

//------------------------------------------------------------------------------
// Chunk iteration.

#[repr(C)]
#[derive(Debug, Default)]
pub struct WebPChunkIterator {
    /// The current and total number of chunks with the fourcc given to
    /// WebPDemuxGetChunk().
    pub chunk_num: c_int,
    pub num_chunks: c_int,
    /// The payload of the chunk.
    pub chunk: WebPData,

    /// Padding for later use.
    pad: [u32; 6],
    /// For internal use only.
    pub private_: *mut c_void,
}

//------------------------------------------------------------------------------
// WebPAnimDecoder API
//
// This API allows decoding (possibly) animated WebP images.

/// Global options.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct WebPAnimDecoderOptions {
    /// Output colorspace. Only the following modes are supported:
    /// MODE_RGBA, MODE_BGRA, MODE_rgbA and MODE_bgrA.
    pub color_mode: WebpCspMode,
    /// If true, use multi-threaded decoding.
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub use_threads: c_int,

    /// padding for later use.
    pad: [u32; 7],
}

/// Should always be called, to initialize a fresh WebPAnimDecoderOptions
/// structure before modification. Returns false in case of version mismatch.
/// WebPAnimDecoderOptionsInit() must have succeeded before using the
/// 'dec_options' object.
///
/// # Safety
///
/// `dec_options` must either be null or point to a properly aligned, live
/// allocation valid for writes of `size_of::<WebPAnimDecoderOptions>()` bytes
/// with no concurrent accesses or aliasing references for the duration of this call.
#[must_use]
#[inline(always)]
pub unsafe fn webp_anim_decoder_options_init(dec_options: *mut WebPAnimDecoderOptions) -> c_int {
    // SAFETY: Caller upholds the alignment, write-validity, and exclusivity
    // preconditions on `dec_options`.
    unsafe { WebPAnimDecoderOptionsInitInternal(dec_options, WEBP_DEMUX_ABI_VERSION) }
}

/// Creates and initializes a WebPAnimDecoder object.
/// Parameters:
///   webp_data - (in) WebP bitstream. This should remain unchanged during the
///                    lifetime of the output WebPAnimDecoder object.
///   dec_options - (in) decoding options. Can be passed NULL to choose
///                      reasonable defaults (in particular, color mode MODE_RGBA
///                      will be picked).
/// Returns:
///   A pointer to the newly created WebPAnimDecoder object, or NULL in case of
///   parsing error, invalid option or memory error.
///
/// # Safety
///
/// - `webp_data` must either be null or point to a properly aligned, initialized `WebPData`
///   dereferenceable for `size_of::<WebPData>()` bytes whose `bytes` pointer is valid for reads
///   of `size` bytes (or `size == 0`) and remains unmutated for the lifetime of the returned
///   `WebPAnimDecoder` (and for the duration of this call if null is returned).
/// - `dec_options` must either be null or point to a properly aligned, initialized
///   `WebPAnimDecoderOptions` dereferenceable for `size_of::<WebPAnimDecoderOptions>()` bytes
///   that is not mutated through any alias for the duration of this call.
#[must_use]
#[inline(always)]
pub unsafe fn webp_anim_decoder_new(
    webp_data: *const WebPData,
    dec_options: *const WebPAnimDecoderOptions,
) -> *mut WebPAnimDecoder {
    // SAFETY: Caller upholds the `webp_data` and `dec_options` preconditions required
    // by `WebPAnimDecoderNewInternal`.
    unsafe { WebPAnimDecoderNewInternal(webp_data, dec_options, WEBP_DEMUX_ABI_VERSION) }
}

/// Global information about the animation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct WebPAnimInfo {
    pub canvas_width: u32,
    pub canvas_height: u32,
    pub loop_count: u32,
    pub bgcolor: u32,
    pub frame_count: u32,

    /// padding for later use.
    pad: [u32; 4],
}

// Compile-time static assertions for C ABI layout compatibility.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<WebPIterator>() == 80);
    assert!(std::mem::align_of::<WebPIterator>() == 8);
    assert!(core::mem::offset_of!(WebPIterator, frame_num) == 0);
    assert!(core::mem::offset_of!(WebPIterator, num_frames) == 4);
    assert!(core::mem::offset_of!(WebPIterator, x_offset) == 8);
    assert!(core::mem::offset_of!(WebPIterator, y_offset) == 12);
    assert!(core::mem::offset_of!(WebPIterator, width) == 16);
    assert!(core::mem::offset_of!(WebPIterator, height) == 20);
    assert!(core::mem::offset_of!(WebPIterator, duration) == 24);
    assert!(core::mem::offset_of!(WebPIterator, dispose_method) == 28);
    assert!(core::mem::offset_of!(WebPIterator, complete) == 32);
    assert!(core::mem::offset_of!(WebPIterator, fragment) == 40);
    assert!(core::mem::offset_of!(WebPIterator, has_alpha) == 56);
    assert!(core::mem::offset_of!(WebPIterator, blend_method) == 60);
    assert!(core::mem::offset_of!(WebPIterator, pad) == 64);
    assert!(core::mem::offset_of!(WebPIterator, private_) == 72);

    assert!(std::mem::size_of::<WebPChunkIterator>() == 56);
    assert!(std::mem::align_of::<WebPChunkIterator>() == 8);
    assert!(core::mem::offset_of!(WebPChunkIterator, chunk_num) == 0);
    assert!(core::mem::offset_of!(WebPChunkIterator, num_chunks) == 4);
    assert!(core::mem::offset_of!(WebPChunkIterator, chunk) == 8);
    assert!(core::mem::offset_of!(WebPChunkIterator, pad) == 24);
    assert!(core::mem::offset_of!(WebPChunkIterator, private_) == 48);

    assert!(std::mem::size_of::<WebPAnimDecoderOptions>() == 36);
    assert!(std::mem::align_of::<WebPAnimDecoderOptions>() == 4);
    assert!(core::mem::offset_of!(WebPAnimDecoderOptions, color_mode) == 0);
    assert!(core::mem::offset_of!(WebPAnimDecoderOptions, use_threads) == 4);
    assert!(core::mem::offset_of!(WebPAnimDecoderOptions, pad) == 8);

    assert!(std::mem::size_of::<WebPAnimInfo>() == 36);
    assert!(std::mem::align_of::<WebPAnimInfo>() == 4);
    assert!(core::mem::offset_of!(WebPAnimInfo, canvas_width) == 0);
    assert!(core::mem::offset_of!(WebPAnimInfo, canvas_height) == 4);
    assert!(core::mem::offset_of!(WebPAnimInfo, loop_count) == 8);
    assert!(core::mem::offset_of!(WebPAnimInfo, bgcolor) == 12);
    assert!(core::mem::offset_of!(WebPAnimInfo, frame_count) == 16);
    assert!(core::mem::offset_of!(WebPAnimInfo, pad) == 20);
};

#[cfg(target_pointer_width = "32")]
const _: () = {
    assert!(std::mem::size_of::<WebPIterator>() == 64);
    assert!(std::mem::align_of::<WebPIterator>() == 4);
    assert!(core::mem::offset_of!(WebPIterator, frame_num) == 0);
    assert!(core::mem::offset_of!(WebPIterator, num_frames) == 4);
    assert!(core::mem::offset_of!(WebPIterator, x_offset) == 8);
    assert!(core::mem::offset_of!(WebPIterator, y_offset) == 12);
    assert!(core::mem::offset_of!(WebPIterator, width) == 16);
    assert!(core::mem::offset_of!(WebPIterator, height) == 20);
    assert!(core::mem::offset_of!(WebPIterator, duration) == 24);
    assert!(core::mem::offset_of!(WebPIterator, dispose_method) == 28);
    assert!(core::mem::offset_of!(WebPIterator, complete) == 32);
    assert!(core::mem::offset_of!(WebPIterator, fragment) == 36);
    assert!(core::mem::offset_of!(WebPIterator, has_alpha) == 44);
    assert!(core::mem::offset_of!(WebPIterator, blend_method) == 48);
    assert!(core::mem::offset_of!(WebPIterator, pad) == 52);
    assert!(core::mem::offset_of!(WebPIterator, private_) == 60);

    assert!(std::mem::size_of::<WebPChunkIterator>() == 44);
    assert!(std::mem::align_of::<WebPChunkIterator>() == 4);
    assert!(core::mem::offset_of!(WebPChunkIterator, chunk_num) == 0);
    assert!(core::mem::offset_of!(WebPChunkIterator, num_chunks) == 4);
    assert!(core::mem::offset_of!(WebPChunkIterator, chunk) == 8);
    assert!(core::mem::offset_of!(WebPChunkIterator, pad) == 16);
    assert!(core::mem::offset_of!(WebPChunkIterator, private_) == 40);

    assert!(std::mem::size_of::<WebPAnimDecoderOptions>() == 36);
    assert!(std::mem::align_of::<WebPAnimDecoderOptions>() == 4);
    assert!(core::mem::offset_of!(WebPAnimDecoderOptions, color_mode) == 0);
    assert!(core::mem::offset_of!(WebPAnimDecoderOptions, use_threads) == 4);
    assert!(core::mem::offset_of!(WebPAnimDecoderOptions, pad) == 8);

    assert!(std::mem::size_of::<WebPAnimInfo>() == 36);
    assert!(std::mem::align_of::<WebPAnimInfo>() == 4);
    assert!(core::mem::offset_of!(WebPAnimInfo, canvas_width) == 0);
    assert!(core::mem::offset_of!(WebPAnimInfo, canvas_height) == 4);
    assert!(core::mem::offset_of!(WebPAnimInfo, loop_count) == 8);
    assert!(core::mem::offset_of!(WebPAnimInfo, bgcolor) == 12);
    assert!(core::mem::offset_of!(WebPAnimInfo, frame_count) == 16);
    assert!(core::mem::offset_of!(WebPAnimInfo, pad) == 20);
};

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_webp_anim_decoder_options_init() -> Result<()> {
        // SAFETY: Passing a null pointer is explicitly handled and returns 0.
        verify_eq!(unsafe { webp_anim_decoder_options_init(ptr::null_mut()) }, 0)?;
        let mut options = std::mem::MaybeUninit::<WebPAnimDecoderOptions>::zeroed();
        // SAFETY: `options.as_mut_ptr()` points to a valid, aligned `WebPAnimDecoderOptions`
        // allocation.
        verify_eq!(unsafe { webp_anim_decoder_options_init(options.as_mut_ptr()) }, 1)?;
        // SAFETY: `options` was zero-initialized (including padding) and its fields were
        // populated by `webp_anim_decoder_options_init`.
        let options = unsafe { options.assume_init() };
        verify_eq!(options.color_mode, WebpCspMode::MODE_RGBA)?;
        verify_eq!(options.use_threads, 0)
    }

    #[gtest]
    fn test_webp_anim_decoder_new_null() -> Result<()> {
        // SAFETY: Null pointers are explicitly handled and return null.
        verify_eq!(unsafe { webp_anim_decoder_new(ptr::null(), ptr::null()) }, ptr::null_mut())?;
        let empty = WebPData::default();
        // SAFETY: `empty` is a valid initialized `WebPData` with `size == 0`, and `dec_options`
        // is null.
        verify_eq!(unsafe { webp_anim_decoder_new(&empty, ptr::null()) }, ptr::null_mut())
    }
}
