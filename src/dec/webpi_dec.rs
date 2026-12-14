// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Internal header: WebP decoding parameters and custom IO on buffer

#![deny(unsafe_code)]

use super::VP8Io;
use crate::utils::WebPRescaler;
use crate::webp::decode::{VP8StatusCode, WebPDecBuffer, WebPDecoderOptions};
use libc::{c_int, c_void};
use std::ops::Range;

//------------------------------------------------------------------------------
// WebPDecParams: Decoding output parameters. Transient internal object.

// The callback aliases take safe Rust references to `VP8Io` and `WebPDecParams`,
// but remain `unsafe fn` because their implementations in `io_dec` dereference
// unchecked public raw-pointer fields on `VP8Io`, `WebPDecParams`, and
// `WebPRescaler` and dispatch through raw-pointer DSP tables.

/// Internal callback emitting decoded RGB or YUV rows for one macroblock band.
///
/// # Safety
///
/// Callers must ensure that:
/// - Active sample plane pointers in `io` (`y`, `u`, `v`, and `a` when non-null)
///   are valid for reads covering the band at `io.mb_y` of size `io.mb_w` by
///   `io.mb_h` (with their respective strides and crop bounds), and `io.y` is
///   also writable when rescaling alpha-bearing YUV modes.
/// - `p.output` is non-null, aligned, initialized for the configured colorspace,
///   disjoint from `io`'s input planes and `p`'s scratch allocations, and its
///   active plane buffers are writable for the destination rows written by this
///   band.
/// - Any mode-specific scratch buffers (`p.tmp_y`, `p.tmp_u`, `p.tmp_v`) and
///   rescalers (`p.scaler_y`, `p.scaler_u`, `p.scaler_v`) were initialized for
///   this decode session and remain exclusively accessible for the call.
/// - Required decoder DSP dispatch tables for the active mode are initialized
///   and not concurrently mutated during the call.
pub type OutputFunc = Option<unsafe fn(io: &VP8Io, p: &mut WebPDecParams) -> c_int>;

/// Internal callback emitting alpha rows matching a decoded color band.
///
/// # Safety
///
/// Callers must ensure that:
/// - When `io.a` is non-null, it is valid for reads covering the source rows
///   required for `io.mb_y`, `io.mb_h`, and `io.mb_w` with stride `io.width`
///   (including one preceding row when `io.fancy_upsampling != 0 && io.mb_y > 0`).
/// - `p.output` is non-null, aligned, initialized for the configured colorspace,
///   disjoint from `io.a` and `p.scaler_a`, and its destination buffer is valid
///   for the reads and writes performed for `expected_num_out_lines` rows
///   (including opaque fills when `io.a` is null and YUVA `a` is non-null).
/// - For rescaled modes, `p.scaler_a` (and `p.emit_alpha_row` for rescaled RGB
///   modes) is initialized and exclusively accessible for the call, with any
///   required alpha-processing DSP dispatch pointers initialized and free of
///   concurrent mutation.
pub type OutputAlphaFunc =
    Option<unsafe fn(io: &VP8Io, p: &mut WebPDecParams, expected_num_out_lines: c_int) -> c_int>;

/// Internal callback exporting up to `max_out_lines` rescaled alpha rows at `y_pos`.
///
/// # Safety
///
/// Callers must ensure that `p.output` and `p.scaler_a` are non-null, aligned,
/// initialized, disjoint, and exclusively accessible for the call, that the
/// destination RGBA/RGBA4444 buffer holds writable (and initialized, for alpha
/// blending or premultiplication) storage for `max_out_lines` rows starting at
/// `y_pos`, and that required alpha-processing DSP dispatch pointers are
/// initialized and not concurrently mutated.
pub type OutputRowFunc =
    Option<unsafe fn(p: &mut WebPDecParams, y_pos: c_int, max_out_lines: c_int) -> c_int>;

/// Transient decoding output parameters shared across internal decoder modules.
///
/// Rust-internal representation; never crosses the C ABI (`WebPIDecoder` is
/// opaque in public headers and `VP8Io::opaque` only round-trips this type
/// inside Rust).
#[derive(Default)]
pub struct WebPDecParams {
    /// Output buffer.
    pub output: *mut WebPDecBuffer,
    /// Luma row cache for fancy upsampling or temporary rescaling.
    pub tmp_y: *mut u8,
    /// U chroma row cache for fancy upsampling or temporary rescaling.
    pub tmp_u: *mut u8,
    /// V chroma row cache for fancy upsampling or temporary rescaling.
    pub tmp_v: *mut u8,

    /// Coordinate of the line that was last output.
    pub last_y: c_int,
    /// Optional decoding features; null selects defaults.
    pub options: *const WebPDecoderOptions,

    /// Precise reason for a setup() failure, `Vp8StatusOk` otherwise.
    pub status: VP8StatusCode,

    /// Luma rescaler.
    pub scaler_y: *mut WebPRescaler,
    /// U chroma rescaler.
    pub scaler_u: *mut WebPRescaler,
    /// V chroma rescaler.
    pub scaler_v: *mut WebPRescaler,
    /// Alpha rescaler.
    pub scaler_a: *mut WebPRescaler,
    /// Overall scratch memory allocation for output work.
    pub memory: *mut c_void,

    /// Output RGB or YUV samples.
    pub(super) emit: OutputFunc,
    /// Output alpha channel.
    pub(super) emit_alpha: OutputAlphaFunc,
    /// Output one line of rescaled alpha values.
    pub(super) emit_alpha_row: OutputRowFunc,
}

//------------------------------------------------------------------------------
// Header parsing helpers

/// Structure storing a parsed description of the RIFF container headers.
///
/// Rust-internal representation; never crosses the C ABI. Alpha payload
/// location is stored as a byte range relative to `data` so callers deriving
/// raw pointers retain their original buffer provenance.
#[derive(Clone, Default)]
pub struct WebPHeaderStructure<'data> {
    /// Input buffer slice starting at the container header.
    pub data: &'data [u8],
    /// Whether all input bytes are known to be available.
    pub have_all_data: bool,
    /// Byte offset within `data` to the main VP8 or VP8L chunk payload.
    pub offset: usize,
    /// Byte range within `data` of the alpha chunk payload, if present.
    pub alpha_range: Option<Range<usize>>,
    /// VP8/VP8L compressed data size in bytes.
    pub compressed_size: usize,
    /// Size of the RIFF payload in bytes (or 0 if absent).
    pub riff_size: usize,
    /// Whether a VP8L (lossless) chunk is present.
    pub is_lossless: bool,
}

//------------------------------------------------------------------------------
// Misc utils

#[cfg(test)]
mod tests {

    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn default_dec_params_are_null_and_ok() {
        let params = WebPDecParams::default();
        expect_true!(params.output.is_null());
        expect_true!(params.tmp_y.is_null());
        expect_true!(params.tmp_u.is_null());
        expect_true!(params.tmp_v.is_null());
        expect_eq!(params.last_y, 0);
        expect_true!(params.options.is_null());
        expect_eq!(params.status, VP8StatusCode::Vp8StatusOk);
        expect_true!(params.scaler_y.is_null());
        expect_true!(params.scaler_u.is_null());
        expect_true!(params.scaler_v.is_null());
        expect_true!(params.scaler_a.is_null());
        expect_true!(params.memory.is_null());
        expect_true!(params.emit.is_none());
        expect_true!(params.emit_alpha.is_none());
        expect_true!(params.emit_alpha_row.is_none());
    }

    #[gtest]
    fn default_header_structure_is_empty() {
        let headers = WebPHeaderStructure::default();
        expect_true!(headers.data.is_empty());
        expect_false!(headers.have_all_data);
        expect_eq!(headers.offset, 0);
        expect_eq!(headers.alpha_range, None);
        expect_eq!(headers.compressed_size, 0);
        expect_eq!(headers.riff_size, 0);
        expect_false!(headers.is_lossless);
    }

    #[gtest]
    fn header_structure_clone_preserves_empty_alpha_range() {
        let bytes = [0u8; 16];
        let headers = WebPHeaderStructure {
            data: &bytes,
            have_all_data: true,
            offset: 12,
            alpha_range: Some(8..8),
            compressed_size: 4,
            riff_size: 8,
            is_lossless: false,
        };
        let cloned = headers.clone();
        expect_eq!(cloned.data.len(), 16);
        expect_true!(cloned.have_all_data);
        expect_eq!(cloned.offset, 12);
        expect_eq!(cloned.alpha_range, Some(8..8));
        expect_eq!(cloned.compressed_size, 4);
        expect_eq!(cloned.riff_size, 8);
        expect_false!(cloned.is_lossless);
    }
}
