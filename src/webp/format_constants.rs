// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Internal header for constants related to WebP file format.

// This file, `third_party/libwebp_rs/rust_port/src/utils/format_constants.rs`, is
// ported from `third_party/libwebp_rs/rust_port/src/webp/format_constants.h`. The
// file's path is modified to resolve a circular dependency between build target
// `webp_utils_rs` and `webp_rs`, caused by constant `MAX_ALLOWED_CODE_LENGTH` being
// defined in `webp_rs` and used in `webp_utils_rs`. And `webp_utils_rs` is a transitive
// dependency of `webp_rs`. Consequently, this file was moved to the build target
// `webp_utils_rs`.

use libc::{c_int, size_t};

/// Create fourcc of the chunk from the chunk tag characters.
pub const fn mkfourcc(a: u8, b: u8, c: u8, d: u8) -> u32 {
    // TODO(felipeamp): see if we can change this to use u32::from_le_bytes and receive a [u8;4].
    // This might not work if the callers have a slice of unknown size. Could also receive a &[u8],
    // assert len is ==4, and then copy the contents of the slice into a MaybeUninit array of len 4.
    (a as u32) | (b as u32) << 8 | (c as u32) << 16 | (d as u32) << 24
}

// VP8 related constants.
/// Signature in VP8 data.
pub const VP8_SIGNATURE: u32 = 0x9d012a;
/// Maximum size of mode partition.
pub const VP8_MAX_PARTITION0_SIZE: u64 = 1 << 19;
/// Maximum size for token partition.
pub const VP8_MAX_PARTITION_SIZE: size_t = 1 << 24;
/// Size of the frame header within VP8 data.
pub const VP8_FRAME_HEADER_SIZE: size_t = 10;

// VP8L related constants.
/// VP8L signature size.
pub const VP8L_SIGNATURE_SIZE: size_t = 1;
/// VP8L signature byte.
pub const VP8L_MAGIC_BYTE: u8 = 0x2f;
/// Number of bits used to store width and height.
pub const VP8L_IMAGE_SIZE_BITS: c_int = 14;
/// 3 bits reserved for version.
pub const VP8L_VERSION_BITS: c_int = 3;
/// VP8L lossless bitstream format version (currently `0`).
pub const VP8L_VERSION: u32 = 0;
/// Size of the VP8L frame header.
pub const VP8L_FRAME_HEADER_SIZE: size_t = 5;

pub const MAX_PALETTE_SIZE: size_t = 256;
pub const MAX_CACHE_BITS: c_int = 11;
pub const HUFFMAN_CODES_PER_META_CODE: size_t = 5;
pub const ARGB_BLACK: u32 = 0xff000000;

pub const DEFAULT_CODE_LENGTH: size_t = 8;
pub const MAX_ALLOWED_CODE_LENGTH: size_t = 15;

pub const NUM_LITERAL_CODES: u16 = 256;
pub const NUM_LENGTH_CODES: c_int = 24;
pub const NUM_DISTANCE_CODES: size_t = 40;
pub const CODE_LENGTH_CODES: size_t = 19;

pub const MAX_LENGTH_BITS: c_int = 12;
pub const LZ77_WINDOW_SIZE_BITS: c_int = 20;
/// We want the max value to be attainable and stored in MAX_LENGTH_BITS bits.
pub const MAX_LENGTH: usize = (1 << MAX_LENGTH_BITS) - 1;
/// 1M window (4M bytes) minus 120 special codes for short distances.
pub const LZ77_WINDOW_SIZE: c_int = (1 << LZ77_WINDOW_SIZE_BITS) - 120;

/// Minimum number of Huffman bits.
pub const MIN_HUFFMAN_BITS: c_int = 2;
pub const NUM_HUFFMAN_BITS: c_int = 3;

/// The maximum number of bits defining a transform is
/// `MIN_TRANSFORM_BITS + (1 << NUM_TRANSFORM_BITS) - 1`.
pub const MIN_TRANSFORM_BITS: size_t = 2;
pub const NUM_TRANSFORM_BITS: c_int = 3;

/// The bit to be written when next data to be read is a transform.
pub const TRANSFORM_PRESENT: u32 = 1;
/// Maximum number of allowed transform in a bitstream.
pub const NUM_TRANSFORMS: c_int = 4;
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum VP8LImageTransformType {
    #[default]
    PredictorTransform = 0,
    CrossColorTransform = 1,
    SubtractGreenTransform = 2,
    ColorIndexingTransform = 3,
}

// Alpha related constants.
pub const ALPHA_HEADER_LEN: size_t = 1;
pub const ALPHA_NO_COMPRESSION: c_int = 0;
pub const ALPHA_LOSSLESS_COMPRESSION: c_int = 1;
pub const ALPHA_PREPROCESSED_LEVELS: c_int = 1;

// Mux related constants.
/// Size of a chunk tag (e.g. "VP8L").
pub const TAG_SIZE: size_t = 4;
/// Size needed to store chunk's size.
pub const CHUNK_SIZE_BYTES: size_t = 4;
/// Size of a chunk header.
pub const CHUNK_HEADER_SIZE: size_t = 8;
/// Size of the RIFF header ("RIFFnnnnWEBP").
pub const RIFF_HEADER_SIZE: size_t = 12;
/// Size of an ANMF chunk.
pub const ANMF_CHUNK_SIZE: size_t = 16;
/// Size of an ANIM chunk.
pub const ANIM_CHUNK_SIZE: size_t = 6;
/// Size of a VP8X chunk.
pub const VP8X_CHUNK_SIZE: size_t = 10;

/// 24-bit max for VP8X width/height.
pub const MAX_CANVAS_SIZE: size_t = 1 << 24;
/// 32-bit max for width x height.
pub const MAX_IMAGE_AREA: u64 = (1 as u64) << 32;
/// Maximum value for loop-count.
pub const MAX_LOOP_COUNT: size_t = 1 << 16;
/// Maximum duration.
pub const MAX_DURATION: size_t = 1 << 24;
/// Maximum frame x/y offset.
pub const MAX_POSITION_OFFSET: size_t = 1 << 24;

/// Maximum chunk payload is such that adding the header and padding won't
/// overflow a uint32_t.
pub const MAX_CHUNK_PAYLOAD: size_t = (u32::MAX as size_t) - CHUNK_HEADER_SIZE - 1;
