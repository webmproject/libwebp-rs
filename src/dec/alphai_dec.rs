// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Alpha decoder: internal header.
//
// Author: Urvang (urvang@google.com)

use crate::dec::vp8_dec::VP8Io;
use crate::dec::vp8li_dec::VP8LDecoder;
use crate::dec::VP8Decoder;
use crate::dsp::WebPFilterType;
use libc::c_int;

#[repr(C)]
pub struct ALPHDecoder {
    pub width: c_int,
    pub height: c_int,
    pub method: c_int,
    pub filter: WebPFilterType,
    pub pre_processing: c_int,
    pub vp8l_dec: *mut VP8LDecoder,
    pub io: VP8Io,
    // Although alpha channel requires only 1 byte per
    // pixel, sometimes VP8LDecoder may need to allocate
    // 4 bytes per pixel internally during decode.
    pub use_8b_decode: bool,
    pub output: *mut u8,
    pub prev_line: *const u8, // last output row (or NULL)
}
