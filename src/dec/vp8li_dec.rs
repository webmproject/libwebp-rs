// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Lossless decoder: internal header.

use crate::dec::alphai_dec::ALPHDecoder;
use crate::dec::vp8_dec::VP8Io;
use crate::utils::{HTreeGroup, HuffmanTables, VP8LBitReader, VP8LColorCache, WebPRescaler};
use crate::webp::decode::{VP8StatusCode, WebPDecBuffer};
use crate::webp::format_constants::{VP8LImageTransformType, NUM_TRANSFORMS};
use libc::{c_int, size_t};

pub const NUM_ARGB_CACHE_ROWS: c_int = 16;

#[derive(PartialEq, Clone, Copy)]
#[repr(C)]
pub enum VP8LDecodeState {
    ReadData = 0,
    ReadHdr = 1,
    ReadDim = 2,
}

#[repr(C)]
pub struct VP8LTransform {
    pub type_: VP8LImageTransformType, // transform type.
    pub bits: c_int,                   // subsampling bits defining transform window.
    pub xsize: c_int,                  // transform window X index.
    pub ysize: c_int,                  // transform window Y index.
    pub data: *mut u32,                // transform data.
}

#[repr(C)]
#[derive(Default)]
pub struct VP8LMetadata {
    pub color_cache_size: c_int,
    pub color_cache: VP8LColorCache,
    pub saved_color_cache: VP8LColorCache, // for incremental

    pub huffman_mask: c_int,
    pub huffman_subsample_bits: c_int,
    pub huffman_xsize: c_int,
    pub huffman_image: *mut u32,
    pub num_htree_groups: c_int,
    pub htree_groups: *mut HTreeGroup,
    pub huffman_tables: HuffmanTables,
}

#[repr(C)]
pub struct VP8LDecoder {
    pub status: VP8StatusCode,
    pub state: VP8LDecodeState,
    pub io: *mut VP8Io,

    pub output: *const WebPDecBuffer, // shortcut to io->opaque->output

    pub pixels: *mut u32, // Internal data: either *mut u8 for alpha
    // or u32* for BGRA.
    pub argb_cache: *mut u32, // Scratch buffer for temporary BGRA storage.
    pub accumulated_rgb_pixels: *mut u16, // Scratch buffer for accumulated RGB for YUV conversion.

    pub br: VP8LBitReader,
    pub incremental: c_int,      // if true, incremental decoding is expected
    pub saved_br: VP8LBitReader, // note: could be local variables too
    pub saved_last_pixel: c_int,

    pub width: c_int,
    pub height: c_int,
    pub last_row: c_int,   // last input row decoded so far.
    pub last_pixel: c_int, // last pixel decoded so far. However, it may
    // not be transformed, scaled and
    // color-converted yet.
    pub last_out_row: c_int,     // last row output so far.
    pub num_window_rows: c_int,  // number of rows allocated in dec->pixels.
    pub window_start_row: c_int, // first image row currently stored in dec->pixels.

    pub hdr: VP8LMetadata,

    pub next_transform: c_int,
    pub transforms: [VP8LTransform; NUM_TRANSFORMS as usize],
    // or'd bitset storing the transforms types.
    pub transforms_seen: u32,

    pub rescaler_memory: *mut u8, // Working memory for rescaling work.
    pub rescaler: *mut WebPRescaler, // Common rescaler for all channels.
}
