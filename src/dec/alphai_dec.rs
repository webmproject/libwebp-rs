// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
#![deny(unsafe_code)]
//! Alpha decoder: internal header.
//
// Author: Urvang (urvang@google.com)

use crate::dec::vp8_dec::VP8Io;
use crate::dec::vp8li_dec::VP8LDecoder;
use crate::dsp::WebPFilterType;

/// Internal state for alpha-plane decoding.
pub struct ALPHDecoder {
    /// Image width in pixels.
    pub width: i32,
    /// Image height in pixels.
    pub height: i32,
    /// Alpha compression method (`ALPHA_NO_COMPRESSION` or `ALPHA_LOSSLESS_COMPRESSION`).
    pub method: i32,
    /// Spatial unfilter type applied to decoded alpha rows.
    pub filter: WebPFilterType,
    /// Alpha preprocessing mode (`0` for none, `ALPHA_PREPROCESSED_LEVELS` for levels).
    pub pre_processing: i32,
    /// Lossless decoder instance used for lossless-compressed alpha streams.
    pub vp8l_dec: *mut VP8LDecoder,
    /// Internal I/O state passed to the lossless alpha decoder.
    pub io: VP8Io,
    /// Although alpha channel requires only 1 byte per
    /// pixel, sometimes VP8LDecoder may need to allocate
    /// 4 bytes per pixel internally during decode.
    pub use_8b_decode: bool,
    /// Output alpha buffer (sliding window or full plane).
    pub output: *mut u8,
    /// Last output row (or null before the first row).
    pub prev_line: *const u8,
    /// Number of rows allocated in `output`.
    pub num_output_rows: i32,
    /// Image row index corresponding to `output[0]`.
    pub output_start_row: i32,
    /// Earliest row still needed by the caller.
    pub min_needed_row: i32,
}

/// Returns the pixel offset of image row `row` relative to the start of the
/// alpha sliding window buffer (`alph_dec.output`).
#[inline(always)]
pub fn get_alpha_window_row_offset(alph_dec: &ALPHDecoder, row: i32) -> isize {
    isize::try_from(
        (i64::from(row) - i64::from(alph_dec.output_start_row)) * i64::from(alph_dec.width),
    )
    .expect("alpha window row offset overflows isize")
}

#[cfg(test)]
mod tests {

    use super::*;
    use googletest::prelude::*;
    use std::ptr;

    fn make_alph_decoder(width: i32, output_start_row: i32) -> ALPHDecoder {
        ALPHDecoder {
            width,
            height: 16,
            method: 0,
            filter: WebPFilterType::None,
            pre_processing: 0,
            vp8l_dec: ptr::null_mut(),
            io: VP8Io::default(),
            use_8b_decode: false,
            output: ptr::null_mut(),
            prev_line: ptr::null(),
            num_output_rows: 8,
            output_start_row,
            min_needed_row: 0,
        }
    }

    #[gtest]
    fn test_get_alpha_window_row_offset_basic() {
        let dec = make_alph_decoder(/* width= */ 64, /* output_start_row= */ 0);
        expect_eq!(get_alpha_window_row_offset(&dec, 0), 0);
        expect_eq!(get_alpha_window_row_offset(&dec, 5), 320);

        let shifted = make_alph_decoder(/* width= */ 64, /* output_start_row= */ 10);
        expect_eq!(get_alpha_window_row_offset(&shifted, 10), 0);
        expect_eq!(get_alpha_window_row_offset(&shifted, 13), 192);
        expect_eq!(get_alpha_window_row_offset(&shifted, 9), -64);
    }

    #[cfg(target_pointer_width = "64")]
    #[gtest]
    fn test_get_alpha_window_row_offset_widens_before_multiply() {
        let dec = make_alph_decoder(/* width= */ 1 << 20, /* output_start_row= */ -1);
        expect_eq!(
            get_alpha_window_row_offset(&dec, i32::MAX),
            ((i64::from(i32::MAX) + 1) * (1_i64 << 20)) as isize
        );
    }
}
