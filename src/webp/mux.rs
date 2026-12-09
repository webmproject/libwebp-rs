// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! RIFF container manipulation and encoding for WebP images.

use crate::webp::mux_types::{WebPData, WebPMuxAnimBlend, WebPMuxAnimDispose};
use libc::c_int;

pub use crate::mux::{
    WebPAnimEncoder, WebPAnimEncoderAdd, WebPAnimEncoderAssemble, WebPAnimEncoderDelete,
    WebPAnimEncoderDeleteChunk, WebPAnimEncoderGetChunk, WebPAnimEncoderGetError,
    WebPAnimEncoderNewInternal, WebPAnimEncoderOptionsInitInternal, WebPAnimEncoderSetChunk,
    WebPGetMuxVersion, WebPMux, WebPMuxAssemble, WebPMuxCreateInternal, WebPMuxDelete,
    WebPMuxDeleteChunk, WebPMuxDeleteFrame, WebPMuxGetAnimationParams, WebPMuxGetCanvasSize,
    WebPMuxGetChunk, WebPMuxGetFeatures, WebPMuxGetFrame, WebPMuxNumChunks, WebPMuxPushFrame,
    WebPMuxSetAnimationParams, WebPMuxSetCanvasSize, WebPMuxSetChunk, WebPMuxSetImage,
    WebPNewInternal,
};

/// MAJOR(8b) + MINOR(8b)
pub const WEBP_MUX_ABI_VERSION: c_int = 0x0109;

//------------------------------------------------------------------------------
// Mux API
//
// This API allows manipulation of WebP container images containing features
// like color profile, metadata, animation.
//
// Code Example#1: Create a WebPMux object with image data, color profile and
// XMP metadata.
/*
  int copy_data = 0;
  WebPMux* mux = WebPMuxNew();
  // ... (Prepare image data).
  WebPMuxSetImage(mux, &image, copy_data);
  // ... (Prepare ICCP color profile data).
  WebPMuxSetChunk(mux, "ICCP", &icc_profile, copy_data);
  // ... (Prepare XMP metadata).
  WebPMuxSetChunk(mux, "XMP ", &xmp, copy_data);
  // Get data from mux in WebP RIFF format.
  WebPMuxAssemble(mux, &output_data);
  WebPMuxDelete(mux);
  // ... (Consume output_data; e.g. write output_data.bytes to file).
  WebPDataClear(&output_data);
*/

// Code Example#2: Get image and color profile data from a WebP file.
/*
  int copy_data = 0;
  // ... (Read data from file).
  WebPMux* mux = WebPMuxCreate(&data, copy_data);
  WebPMuxGetFrame(mux, 1, &image);
  // ... (Consume image; e.g. call WebPDecode() to decode the data).
  WebPMuxGetChunk(mux, "ICCP", &icc_profile);
  // ... (Consume icc_data).
  WebPMuxDelete(mux);
  WebPFree(data);
*/

/// Error codes
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
#[must_use]
pub enum WebPMuxError {
    WebpMuxOk = 1,
    WebpMuxNotFound = 0,
    WebpMuxInvalidArgument = -1,
    WebpMuxBadData = -2,
    WebpMuxMemoryError = -3,
    WebpMuxNotEnoughData = -4,
}

/// IDs for different types of chunks.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub enum WebPChunkId {
    /// VP8X
    #[default]
    WebpChunkVp8x,
    /// ICCP
    WebpChunkIccp,
    /// ANIM
    WebpChunkAnim,
    /// ANMF
    WebpChunkAnmf,
    /// (deprecated from FRGM)
    WebpChunkDeprecated,
    /// ALPH
    WebpChunkAlpha,
    /// VP8/VP8L
    WebpChunkImage,
    /// EXIF
    WebpChunkExif,
    /// XMP
    WebpChunkXmp,
    /// Other chunks.
    WebpChunkUnknown,
    WebpChunkNil,
}

impl From<c_int> for WebPChunkId {
    fn from(id: c_int) -> Self {
        match id {
            0 => Self::WebpChunkVp8x,
            1 => Self::WebpChunkIccp,
            2 => Self::WebpChunkAnim,
            3 => Self::WebpChunkAnmf,
            4 => Self::WebpChunkDeprecated,
            5 => Self::WebpChunkAlpha,
            6 => Self::WebpChunkImage,
            7 => Self::WebpChunkExif,
            8 => Self::WebpChunkXmp,
            9 => Self::WebpChunkUnknown,
            _ => Self::WebpChunkNil,
        }
    }
}

//------------------------------------------------------------------------------

/// Creates an empty mux object.
/// Returns:
///   A pointer to the newly created empty mux object.
///   Or NULL in case of memory error.
#[must_use]
#[inline(always)]
pub fn webp_mux_new() -> *mut WebPMux {
    WebPNewInternal(WEBP_MUX_ABI_VERSION)
}

/// Creates a mux object from raw data given in WebP RIFF format.
/// Parameters:
///   bitstream - (in) the bitstream data in WebP RIFF format
///   copy_data - (in) value 1 indicates given data WILL be copied to the mux
///               object and value 0 indicates data will NOT be copied. If the
///               data is not copied, it must exist for the lifetime of the
///               mux object.
/// Returns:
///   A pointer to the mux object created from given data - on success.
///   NULL - In case of invalid data or memory error.
#[must_use]
#[inline(always)]
pub fn webp_mux_create(bitstream: *const WebPData, copy_data: c_int) -> *mut WebPMux {
    unsafe { WebPMuxCreateInternal(bitstream, copy_data, WEBP_MUX_ABI_VERSION) }
}

//------------------------------------------------------------------------------
// Non-image chunks.

// Note: Only non-image related chunks should be managed through chunk APIs.
// (Image related chunks are: "ANMF", "VP8 ", "VP8L" and "ALPH").
// To add, get and delete images, use WebPMuxSetImage(), WebPMuxPushFrame(),
// WebPMuxGetFrame() and WebPMuxDeleteFrame().

//------------------------------------------------------------------------------
// Images.

/// Encapsulates data about a single frame.
#[repr(C)]
#[derive(Default)]
pub struct WebPMuxFrameInfo {
    /// image data: can be a raw VP8/VP8L bitstream or a single-image WebP file.
    pub bitstream: WebPData,
    /// x-offset of the frame.
    pub x_offset: c_int,
    /// y-offset of the frame.
    pub y_offset: c_int,
    /// duration of the frame (in milliseconds).
    pub duration: c_int,
    /// frame type: should be one of WEBP_CHUNK_ANMF or WEBP_CHUNK_IMAGE
    pub id: WebPChunkId,
    /// Disposal method for the frame.
    pub dispose_method: WebPMuxAnimDispose,
    /// Blend operation for the frame.
    pub blend_method: WebPMuxAnimBlend,
    /// padding for later use
    pub pad: [u32; 1],
}

//------------------------------------------------------------------------------
// Animation.

/// Animation parameters.
#[repr(C)]
#[derive(Default)]
pub struct WebPMuxAnimParams {
    /// Background color of the canvas stored (in MSB order) as:
    /// Bits 00 to 07: Alpha.
    /// Bits 08 to 15: Red.
    /// Bits 16 to 23: Green.
    /// Bits 24 to 31: Blue.
    pub bgcolor: u32,
    /// Number of times to repeat the animation [0 = infinite].
    pub loop_count: c_int,
}

//------------------------------------------------------------------------------
// WebPAnimEncoder API
//
// This API allows encoding (possibly) animated WebP images.
//
// Code Example:
/*
  WebPAnimEncoderOptions enc_options;
  WebPAnimEncoderOptionsInit(&enc_options);
  // Tune 'enc_options' as needed.
  WebPAnimEncoder* enc = WebPAnimEncoderNew(width, height, &enc_options);
  while(<there are more frames>) {
    WebPConfig config;
    WebPConfigInit(&config);
    // Tune 'config' as needed.
    WebPAnimEncoderAdd(enc, frame, timestamp_ms, &config);
  }
  WebPAnimEncoderAdd(enc, NULL, timestamp_ms, NULL);
  WebPAnimEncoderAssemble(enc, webp_data);
  WebPAnimEncoderDelete(enc);
  // Write the 'webp_data' to a file, or re-mux it further.
*/

/// Global options.
#[repr(C)]
pub struct WebPAnimEncoderOptions {
    /// Animation parameters.
    pub anim_params: WebPMuxAnimParams,
    /// If true, minimize the output size (slow). Implicitly disables key-frame insertion.
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub minimize_size: c_int,
    pub kmin: c_int,
    /// Minimum and maximum distance between consecutive key frames in the output. The library may
    /// insert some key frames as needed to satisfy this criteria. Note that these conditions
    /// should hold: kmax > kmin and kmin >= kmax / 2 + 1. Also, if kmax <= 0, then key-frame
    /// insertion is disabled; and if kmax == 1, then all frames will be key-frames (kmin value
    /// does not matter for these special cases).
    pub kmax: c_int,
    /// If true, use mixed compression mode; may choose either lossy and lossless for each frame.
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub allow_mixed: c_int,
    /// If true, print info and warning messages to stderr.
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub verbose: c_int,
    /// Padding for later use.
    pub(crate) padding: [u32; 4],
}

/// Should always be called, to initialize a fresh WebPAnimEncoderOptions
/// structure before modification. Returns false in case of version mismatch.
/// WebPAnimEncoderOptionsInit() must have succeeded before using the
/// 'enc_options' object.
#[must_use]
#[inline(always)]
pub fn webp_anim_encoder_options_init(enc_options: *mut WebPAnimEncoderOptions) -> c_int {
    unsafe { WebPAnimEncoderOptionsInitInternal(enc_options, WEBP_MUX_ABI_VERSION) }
}

/// Creates and initializes a WebPAnimEncoder object.
/// Parameters:
///   width/height - (in) canvas width and height of the animation.
///   enc_options - (in) encoding options; can be passed NULL to pick
///                      reasonable defaults.
/// Returns:
///   A pointer to the newly created WebPAnimEncoder object.
///   Or NULL in case of memory error.
#[must_use]
#[inline(always)]
pub fn webp_anim_encoder_new(
    width: c_int,
    height: c_int,
    enc_options: *const WebPAnimEncoderOptions,
) -> *mut WebPAnimEncoder {
    unsafe { WebPAnimEncoderNewInternal(width, height, enc_options, WEBP_MUX_ABI_VERSION) }
}

// Compile-time static assertions for C ABI layout compatibility.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<WebPMuxAnimParams>() == 8);
    assert!(std::mem::align_of::<WebPMuxAnimParams>() == 4);
    assert!(core::mem::offset_of!(WebPMuxAnimParams, bgcolor) == 0);
    assert!(core::mem::offset_of!(WebPMuxAnimParams, loop_count) == 4);

    assert!(std::mem::size_of::<WebPMuxFrameInfo>() == 48);
    assert!(std::mem::align_of::<WebPMuxFrameInfo>() == 8);
    assert!(core::mem::offset_of!(WebPMuxFrameInfo, bitstream) == 0);
    assert!(core::mem::offset_of!(WebPMuxFrameInfo, x_offset) == 16);
    assert!(core::mem::offset_of!(WebPMuxFrameInfo, y_offset) == 20);
    assert!(core::mem::offset_of!(WebPMuxFrameInfo, duration) == 24);
    assert!(core::mem::offset_of!(WebPMuxFrameInfo, id) == 28);
    assert!(core::mem::offset_of!(WebPMuxFrameInfo, dispose_method) == 32);
    assert!(core::mem::offset_of!(WebPMuxFrameInfo, blend_method) == 36);
    assert!(core::mem::offset_of!(WebPMuxFrameInfo, pad) == 40);

    assert!(std::mem::size_of::<WebPAnimEncoderOptions>() == 44);
    assert!(std::mem::align_of::<WebPAnimEncoderOptions>() == 4);
    assert!(core::mem::offset_of!(WebPAnimEncoderOptions, anim_params) == 0);
    assert!(core::mem::offset_of!(WebPAnimEncoderOptions, minimize_size) == 8);
    assert!(core::mem::offset_of!(WebPAnimEncoderOptions, kmin) == 12);
    assert!(core::mem::offset_of!(WebPAnimEncoderOptions, kmax) == 16);
    assert!(core::mem::offset_of!(WebPAnimEncoderOptions, allow_mixed) == 20);
    assert!(core::mem::offset_of!(WebPAnimEncoderOptions, verbose) == 24);
    assert!(core::mem::offset_of!(WebPAnimEncoderOptions, padding) == 28);
};

#[cfg(target_pointer_width = "32")]
const _: () = {
    assert!(std::mem::size_of::<WebPMuxAnimParams>() == 8);
    assert!(std::mem::align_of::<WebPMuxAnimParams>() == 4);
    assert!(core::mem::offset_of!(WebPMuxAnimParams, bgcolor) == 0);
    assert!(core::mem::offset_of!(WebPMuxAnimParams, loop_count) == 4);

    assert!(std::mem::size_of::<WebPMuxFrameInfo>() == 36);
    assert!(std::mem::align_of::<WebPMuxFrameInfo>() == 4);
    assert!(core::mem::offset_of!(WebPMuxFrameInfo, bitstream) == 0);
    assert!(core::mem::offset_of!(WebPMuxFrameInfo, x_offset) == 8);
    assert!(core::mem::offset_of!(WebPMuxFrameInfo, y_offset) == 12);
    assert!(core::mem::offset_of!(WebPMuxFrameInfo, duration) == 16);
    assert!(core::mem::offset_of!(WebPMuxFrameInfo, id) == 20);
    assert!(core::mem::offset_of!(WebPMuxFrameInfo, dispose_method) == 24);
    assert!(core::mem::offset_of!(WebPMuxFrameInfo, blend_method) == 28);
    assert!(core::mem::offset_of!(WebPMuxFrameInfo, pad) == 32);

    assert!(std::mem::size_of::<WebPAnimEncoderOptions>() == 44);
    assert!(std::mem::align_of::<WebPAnimEncoderOptions>() == 4);
    assert!(core::mem::offset_of!(WebPAnimEncoderOptions, anim_params) == 0);
    assert!(core::mem::offset_of!(WebPAnimEncoderOptions, minimize_size) == 8);
    assert!(core::mem::offset_of!(WebPAnimEncoderOptions, kmin) == 12);
    assert!(core::mem::offset_of!(WebPAnimEncoderOptions, kmax) == 16);
    assert!(core::mem::offset_of!(WebPAnimEncoderOptions, allow_mixed) == 20);
    assert!(core::mem::offset_of!(WebPAnimEncoderOptions, verbose) == 24);
    assert!(core::mem::offset_of!(WebPAnimEncoderOptions, padding) == 28);
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mux::WebPMuxDelete;
    use googletest::prelude::*;

    #[gtest]
    fn test_webp_mux_new_delete() -> Result<()> {
        let mux = webp_mux_new();
        verify_false!(mux.is_null())?;
        unsafe {
            WebPMuxDelete(mux);
        }
        Ok(())
    }

    #[gtest]
    fn test_webp_anim_encoder_options_init() -> Result<()> {
        let mut options = std::mem::MaybeUninit::<WebPAnimEncoderOptions>::uninit();
        let success = webp_anim_encoder_options_init(options.as_mut_ptr());
        verify_eq!(success, 1)?;
        let options = unsafe { options.assume_init() };
        verify_eq!(options.anim_params.loop_count, 0)?;
        Ok(())
    }

    #[gtest]
    fn test_webp_anim_encoder_new_delete() -> Result<()> {
        let mut options = std::mem::MaybeUninit::<WebPAnimEncoderOptions>::uninit();
        let _ = webp_anim_encoder_options_init(options.as_mut_ptr());
        let enc = webp_anim_encoder_new(100, 100, options.as_ptr());
        verify_false!(enc.is_null())?;
        unsafe {
            WebPAnimEncoderDelete(enc);
        }
        Ok(())
    }
}
