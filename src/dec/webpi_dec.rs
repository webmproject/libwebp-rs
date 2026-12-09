// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Internal header: WebP decoding parameters and custom IO on buffer

use super::VP8Io;
use crate::utils::WebPRescaler;
use crate::webp::decode::{VP8StatusCode, WebpCspMode};
use crate::webp::decode::{WebPBitstreamFeatures, WebPDecBuffer, WebPDecoderOptions};
use libc::{c_int, c_void, size_t};

//------------------------------------------------------------------------------
// WebPDecParams: Decoding output parameters. Transient internal object.

pub type OutputFunc = Option<unsafe fn(io: *const VP8Io, p: *mut WebPDecParams) -> c_int>;
pub type OutputAlphaFunc = Option<
    unsafe fn(io: *const VP8Io, p: *mut WebPDecParams, expected_num_out_lines: c_int) -> c_int,
>;
pub type OutputRowFunc =
    Option<unsafe fn(p: *mut WebPDecParams, y_pos: c_int, max_out_lines: c_int) -> c_int>;

#[repr(C)]
#[derive(Default)]
pub struct WebPDecParams {
    /// output buffer.
    pub output: *mut WebPDecBuffer,
    /// cache for the fancy upsampler or used for tmp rescaling
    pub tmp_y: *mut u8,
    pub tmp_u: *mut u8,
    pub tmp_v: *mut u8,

    /// coordinate of the line that was last output
    pub last_y: c_int,
    /// if not NULL, use alt decoding features
    pub options: *const WebPDecoderOptions,

    /// Precise reason for a setup() failure, VP8_STATUS_OK otherwise.
    pub status: VP8StatusCode,

    /// rescalers
    pub scaler_y: *mut WebPRescaler,
    pub scaler_u: *mut WebPRescaler,
    pub scaler_v: *mut WebPRescaler,
    pub scaler_a: *mut WebPRescaler,
    /// overall scratch memory for the output work.
    pub memory: *mut c_void,

    /// output RGB or YUV samples
    pub emit: OutputFunc,
    /// output alpha channel
    pub emit_alpha: OutputAlphaFunc,
    /// output one line of rescaled alpha values
    pub emit_alpha_row: OutputRowFunc,
}

//------------------------------------------------------------------------------
// Header parsing helpers

/// Structure storing a description of the RIFF headers.
#[repr(C)]
#[derive(Clone, Default)]
pub struct WebPHeaderStructure {
    /// input buffer
    pub data: *const u8,
    /// input buffer size
    pub data_size: size_t,
    /// true if all data is known to be available
    pub have_all_data: c_int,
    /// offset to main data chunk (VP8 or VP8L)
    pub offset: size_t,
    /// points to alpha chunk (if present)
    pub alpha_data: *const u8,
    /// alpha chunk size
    pub alpha_data_size: size_t,
    /// VP8/VP8L compressed data size
    pub compressed_size: size_t,
    /// size of the riff payload (or 0 if absent)
    pub riff_size: size_t,
    /// true if a VP8L chunk is present
    pub is_lossless: c_int,
}

//------------------------------------------------------------------------------
// Misc utils
