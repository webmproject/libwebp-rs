// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Lossless decoder: internal header.

#![deny(unsafe_code)]

use crate::dec::vp8_dec::VP8Io;
use crate::utils::{HTreeGroup, HuffmanTables, VP8LBitReader, VP8LColorCache, WebPRescaler};
use crate::webp::decode::{VP8StatusCode, WebPDecBuffer};
use crate::webp::format_constants::{VP8LImageTransformType, NUM_TRANSFORMS};
use libc::c_int;

/// Maximum number of pixel rows cached in `VP8LDecoder::argb_cache`.
pub const NUM_ARGB_CACHE_ROWS: c_int = 16;

/// Incremental decoding phase of a `VP8LDecoder`.
// Kept #[repr(C)] because it precedes `VP8LDecoder::br`, whose C-ABI offset (48)
// is asserted by `tests/fuzzer/huffman_fuzzer.cc`.
#[derive(Debug, Default, PartialEq, Eq, Clone, Copy)]
#[repr(C)]
pub enum VP8LDecodeState {
    #[default]
    ReadData = 0,
    ReadHdr = 1,
    ReadDim = 2,
}

/// Lossless image transform parameters and decoded transform data.
#[derive(Default)]
pub struct VP8LTransform {
    pub type_: VP8LImageTransformType, // transform type.
    pub bits: c_int,                   // subsampling bits defining transform window.
    pub xsize: c_int,                  // transform window X index.
    pub ysize: c_int,                  // transform window Y index.
    pub data: *mut u32,                // transform data.
}

/// Lossless metadata holding color-cache and Huffman-table state.
#[derive(Default)]
pub struct VP8LMetadata {
    pub color_cache_size: c_int,
    pub color_cache: Option<VP8LColorCache>,
    pub saved_color_cache: Option<VP8LColorCache>, // for incremental

    pub huffman_mask: c_int,
    pub huffman_subsample_bits: c_int,
    pub huffman_xsize: c_int,
    pub huffman_image: *mut u32,
    pub num_htree_groups: c_int,
    pub htree_groups: *mut HTreeGroup,
    pub huffman_tables: HuffmanTables,
}

/// Lossless WebP decoder state.
// Kept #[repr(C)] through `br` because `VP8LNew`, `VP8LDelete`, and
// `ReadHuffmanCodesHelper` cross C++ FFI for `tests/fuzzer/huffman_fuzzer.cc`,
// which reads `dec->br` and asserts `offsetof(VP8LDecoder, br) == 48` against
// `src/dec/vp8li_dec.h`. Only the prefix through `br` is C ABI; `hdr`
// (`VP8LMetadata`) and `transforms` (`VP8LTransform`) use Rust layout and
// fields from `hdr` onward must not be accessed from C/C++.
#[repr(C)]
#[derive(Default)]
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

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_vp8li_defaults_and_abi_offset() {
        expect_eq!(VP8LDecodeState::default(), VP8LDecodeState::ReadData);

        let transform = VP8LTransform::default();
        expect_eq!(transform.type_, VP8LImageTransformType::PredictorTransform);
        expect_eq!(transform.bits, 0);
        expect_eq!(transform.xsize, 0);
        expect_eq!(transform.ysize, 0);
        expect_true!(transform.data.is_null());

        let dec = VP8LDecoder::default();
        expect_eq!(dec.status, VP8StatusCode::Vp8StatusOk);
        expect_eq!(dec.state, VP8LDecodeState::ReadData);
        expect_true!(dec.io.is_null());
        expect_true!(dec.output.is_null());
        expect_true!(dec.pixels.is_null());
        expect_true!(dec.argb_cache.is_null());
        expect_true!(dec.accumulated_rgb_pixels.is_null());
        expect_eq!(dec.incremental, 0);
        expect_eq!(dec.next_transform, 0);
        expect_eq!(dec.transforms_seen, 0);
        expect_true!(dec.rescaler_memory.is_null());
        expect_true!(dec.rescaler.is_null());
        #[cfg(target_pointer_width = "64")]
        expect_eq!(std::mem::offset_of!(VP8LDecoder, br), 48);
        #[cfg(target_pointer_width = "32")]
        expect_eq!(
            std::mem::offset_of!(VP8LDecoder, br),
            (std::mem::size_of::<VP8StatusCode>()
                + std::mem::size_of::<VP8LDecodeState>()
                + 5 * std::mem::size_of::<*const ()>())
            .next_multiple_of(std::mem::align_of::<VP8LBitReader>())
        );
    }
}
