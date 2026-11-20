// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Internal header for mux library.

use crate::webp::format_constants::{CHUNK_HEADER_SIZE, MAX_CHUNK_PAYLOAD};
use crate::webp::mux::WebPChunkId;
use crate::webp::mux_types::WebPData;
use libc::{c_int, size_t};

//------------------------------------------------------------------------------
// Defines and constants.

pub const MUX_MAJ_VERSION: c_int = 1;
pub const MUX_MIN_VERSION: c_int = 6;
pub const MUX_REV_VERSION: c_int = 0;

/// Chunk object.
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct WebPChunk {
    pub tag: u32,
    // True if *data memory is owned internally.
    // VP8X, ANIM, and other internally created chunks
    // like ANMF are always owned.
    pub owner: c_int,
    pub data: WebPData,
    pub next: *mut WebPChunk,
}

/// MuxImage object. Store a full WebP image (including ANMF chunk, ALPH
/// chunk and VP8/VP8L chunk).
/// Note: Internal struct for WebPMux; not part of public C ABI.
#[repr(C)]
#[derive(Default, Copy, Clone)]
pub struct WebPMuxImage {
    pub header: *mut WebPChunk,  // Corresponds to WebpChunkAnmf.
    pub alpha: *mut WebPChunk,   // Corresponds to WebpChunkAlpha.
    pub img: *mut WebPChunk,     // Corresponds to WebpChunkImage.
    pub unknown: *mut WebPChunk, // Corresponds to WebpChunkUnknown.
    pub width: c_int,
    pub height: c_int,
    pub has_alpha: bool,  // Through ALPH chunk or as part of VP8L.
    pub is_partial: bool, // True if only some of the chunks are filled.
    pub next: *mut WebPMuxImage,
}

/// Main mux object. Stores data chunks.
#[repr(C)]
#[derive(Default)]
pub struct WebPMux {
    pub images: *mut WebPMuxImage,
    pub iccp: *mut WebPChunk,
    pub exif: *mut WebPChunk,
    pub xmp: *mut WebPChunk,
    pub anim: *mut WebPChunk,
    pub vp8x: *mut WebPChunk,

    pub unknown: *mut WebPChunk,
    pub canvas_width: c_int,
    pub canvas_height: c_int,
}

/// ChunkIndex enum: used for indexing within 'kChunks' (defined below) only.
/// Note: the reason for having two enums ('WebPChunkId' and 'ChunkIndex') is to
/// allow two different chunks to have the same id (e.g. WebPChunkId
/// 'WebpChunkImage' can correspond to ChunkIndex 'IdxVp8' or 'IdxVp8l').
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(i32)]
pub enum ChunkIndex {
    IdxVp8x = 0,
    IdxIccp,
    IdxAnim,
    IdxAnmf,
    IdxAlpha,
    IdxVp8,
    IdxVp8l,
    IdxExif,
    IdxXmp,
    IdxUnknown,

    IdxNil,
    IdxLastChunk,
}

use ChunkIndex::*;
pub fn usize_to_chunk_index(value: usize) -> Result<ChunkIndex, &'static str> {
    match value {
        0 => Ok(IdxVp8x),
        1 => Ok(IdxIccp),
        2 => Ok(IdxAnim),
        3 => Ok(IdxAnmf),
        4 => Ok(IdxAlpha),
        5 => Ok(IdxVp8),
        6 => Ok(IdxVp8l),
        7 => Ok(IdxExif),
        8 => Ok(IdxXmp),
        9 => Ok(IdxUnknown),
        10 => Ok(IdxNil),
        11 => Ok(IdxLastChunk),
        _ => Err(&"Invalid value for CHUNK_INDEX"),
    }
}

/// To signal void chunk.
pub const NIL_TAG: u32 = 0x00000000u32;

#[repr(C)]
pub struct ChunkInfo {
    pub tag: u32,
    pub id: WebPChunkId,
    pub size: u32,
}

/// Returns size of the chunk including chunk header and padding byte (if any).
#[inline(always)]
pub fn size_with_padding(chunk_size: size_t) -> size_t {
    debug_assert!(chunk_size <= MAX_CHUNK_PAYLOAD);
    CHUNK_HEADER_SIZE + ((chunk_size + 1) & !1 as size_t)
}

/// Size of a chunk including header and padding.
#[inline(always)]
pub unsafe fn chunk_disk_size(chunk: *const WebPChunk) -> size_t {
    unsafe {
        let data_size = (*chunk).data.size;
        size_with_padding(data_size)
    }
}

/// Check if given ID corresponds to an image related chunk.
#[inline(always)]
pub fn is_wpi(id: WebPChunkId) -> bool {
    match id {
        WebPChunkId::WebpChunkAnmf | WebPChunkId::WebpChunkAlpha | WebPChunkId::WebpChunkImage => {
            true
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_size_with_padding() {
        expect_eq!(size_with_padding(0), CHUNK_HEADER_SIZE + 0);
        expect_eq!(size_with_padding(1), CHUNK_HEADER_SIZE + 2);
        expect_eq!(size_with_padding(2), CHUNK_HEADER_SIZE + 2);
        expect_eq!(size_with_padding(3), CHUNK_HEADER_SIZE + 4);
        expect_eq!(
            size_with_padding(MAX_CHUNK_PAYLOAD),
            CHUNK_HEADER_SIZE + ((MAX_CHUNK_PAYLOAD + 1) & !1 as size_t)
        );
    }

    #[gtest]
    fn test_chunk_disk_size() {
        let mut chunk = WebPChunk {
            tag: 0,
            owner: 0,
            data: WebPData { bytes: std::ptr::null(), size: 10 },
            next: std::ptr::null_mut(),
        };
        unsafe {
            expect_eq!(chunk_disk_size(&mut chunk), size_with_padding(10));
        }
        chunk.data.size = 11;
        unsafe {
            expect_eq!(chunk_disk_size(&mut chunk), size_with_padding(11));
        }
    }

    #[gtest]
    fn test_is_wpi() {
        expect_eq!(is_wpi(WebPChunkId::WebpChunkAnmf), true);
        expect_eq!(is_wpi(WebPChunkId::WebpChunkAlpha), true);
        expect_eq!(is_wpi(WebPChunkId::WebpChunkImage), true);
        expect_eq!(is_wpi(WebPChunkId::WebpChunkVp8x), false);
        expect_eq!(is_wpi(WebPChunkId::WebpChunkIccp), false);
        expect_eq!(is_wpi(WebPChunkId::WebpChunkAnim), false);
        expect_eq!(is_wpi(WebPChunkId::WebpChunkExif), false);
        expect_eq!(is_wpi(WebPChunkId::WebpChunkXmp), false);
        expect_eq!(is_wpi(WebPChunkId::WebpChunkUnknown), false);
        expect_eq!(is_wpi(WebPChunkId::WebpChunkNil), false);
    }
}
