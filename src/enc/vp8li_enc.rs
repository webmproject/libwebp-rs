// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Lossless encoder: internal header.

use crate::enc::backward_references_enc::{VP8LBackwardRefs, VP8LHashChain};
use crate::utils::VP8LBitWriter;
use crate::webp::encode::{WebPConfig, WebPPicture};
use crate::webp::format_constants::{MAX_PALETTE_SIZE, MIN_TRANSFORM_BITS, NUM_TRANSFORM_BITS};
use libc::{c_int, size_t};

// Either WEBP_NEAR_LOSSLESS is defined as 0 in config.h when compiling to
// disable near-lossless, or it is enabled by default.

/// maximum value of 'transform_bits' in VP8LEncoder.
pub const MAX_TRANSFORM_BITS: usize = MIN_TRANSFORM_BITS + (1 << NUM_TRANSFORM_BITS) - 1;

#[repr(C)]
#[derive(PartialEq, Eq, Debug)]
pub enum VP8LEncoderARGBContent {
    EncoderNone = 0,
    EncoderARGB = 1,
    EncoderNearLossless = 2,
    EncoderPalette = 3,
}

#[repr(C)]
pub struct VP8LEncoder {
    /// user configuration and parameters
    pub config: *const WebPConfig,
    /// input picture.
    pub pic: *const WebPPicture,

    /// Transformed argb image data.
    pub argb: *mut u32,
    /// Content type of the argb buffer.
    pub argb_content: VP8LEncoderARGBContent,
    /// Scratch memory for argb rows
    /// (used for prediction).
    pub argb_scratch: *mut u32,
    /// Scratch memory for transform data.
    pub transform_data: *mut u32,
    /// Currently allocated memory.
    pub transform_mem: *mut u32,
    /// Currently allocated memory size.
    pub transform_mem_size: size_t,

    /// Corresponds to packed image width.
    pub current_width: c_int,

    /// Encoding parameters derived from quality parameter.
    pub histo_bits: c_int,
    /// <= MAX_TRANSFORM_BITS
    pub predictor_transform_bits: c_int,
    /// <= MAX_TRANSFORM_BITS
    pub cross_color_transform_bits: c_int,
    /// If equal to 0, don't use color cache.
    pub cache_bits: c_int,

    /// Encoding parameters derived from image characteristics.
    pub use_cross_color: c_int,
    pub use_subtract_green: c_int,
    pub use_predict: c_int,
    pub use_palette: c_int,
    pub palette_size: c_int,
    pub palette: [u32; MAX_PALETTE_SIZE],
    /// Sorted version of palette for cache purposes.
    pub palette_sorted: [u32; MAX_PALETTE_SIZE],

    /// Some 'scratch' (potentially large) objects.
    /// Backward Refs array for temporaries.
    pub refs: [VP8LBackwardRefs; 4],
    /// HashChain data for constructing
    /// backward references.
    pub hash_chain: VP8LHashChain,
}
