// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! VP8 decoder: internal header.
//
// Author: Skal (pascal.massimino@gmail.com)

use crate::dec::alphai_dec::ALPHDecoder;
use crate::dec::common_dec::*;
use crate::dec::vp8_dec::VP8Io;
use crate::dec::WebPHeaderStructure;
use crate::dsp::BPS;
use crate::utils::{VP8BitReader, VP8Random, WebPWorker};
use crate::webp::decode::{VP8StatusCode, WebPDecoderOptions};
use libc::{c_char, c_int, c_void, size_t};

//------------------------------------------------------------------------------
// Various defines and enums

// version numbers
/// Major version number.
pub const DEC_MAJ_VERSION: u32 = 1;
/// Minor version number.
pub const DEC_MIN_VERSION: u32 = 6;
/// Revision version number.
pub const DEC_REV_VERSION: u32 = 0;

// YUV-cache parameters. Cache is 32-bytes wide (= one cacheline).
// Constraints are: We need to store one 16x16 block of luma samples (y),
// and two 8x8 chroma blocks (u/v). These are better be 16-bytes aligned,
// in order to be SIMD-friendly. We also need to store the top, left and
// top-left samples (from previously decoded blocks), along with four
// extra top-right samples for luma (intra4x4 prediction only).
// One possible layout is, using 32 * (17 + 9) bytes:
//
//   .+------   <- only 1 pixel high
//   .|yyyyt.
//   .|yyyyt.
//   .|yyyyt.
//   .|yyyy..
//   .+--.+--   <- only 1 pixel high
//   .|uu.|vv
//   .|uu.|vv
//
// Every character is a 4x4 block, with legend:
//  '.' = unused
//  'y' = y-samples   'u' = u-samples     'v' = u-samples
//  '|' = left sample,   '-' = top sample,    '+' = top-left sample
//  't' = extra top-right sample for 4x4 modes
pub const YUV_SIZE: u32 = BPS * 17 + BPS * 9;
pub const Y_OFF: u32 = BPS * 1 + 8;
pub const U_OFF: u32 = Y_OFF + BPS * 16 + BPS;
pub const V_OFF: u32 = U_OFF + 16;

/// Minimal width under which lossy multi-threading is always disabled.
pub const MIN_WIDTH_FOR_THREADS: u32 = 512;

//------------------------------------------------------------------------------
// Headers

#[repr(C)]
pub struct VP8FrameHeader {
    pub key_frame: u8,
    pub profile: u8,
    pub show: u8,
    pub partition_length: u32,
}

#[repr(C)]
pub struct VP8PictureHeader {
    pub width: u16,
    pub height: u16,
    pub xscale: u8,
    pub yscale: u8,
    pub colorspace: u8, // 0 = YCbCr
    pub clamp_type: u8,
}

/// Segment features.
#[repr(C)]
pub struct VP8SegmentHeader {
    pub use_segment: bool,
    pub update_map: bool,     // whether to update the segment map or not
    pub absolute_delta: bool, // absolute or delta values for quantizer and filter
    pub quantizer: [i8; NUM_MB_SEGMENTS as usize], // quantization changes
    pub filter_strength: [i8; NUM_MB_SEGMENTS as usize], // filter strength for segments
}

/// Probas associated to one of the contexts.
pub type VP8ProbaArray = [u8; NUM_PROBAS as usize];

#[repr(C)]
pub struct VP8BandProbas {
    // all the probas associated to one band
    pub probas: [VP8ProbaArray; NUM_CTX as usize],
}

/// Struct collecting all frame-persistent probabilities.
#[repr(C)]
pub struct VP8Proba {
    pub segments: [u8; MB_FEATURE_TREE_PROBS as usize],
    // Type: 0:Intra16-AC  1:Intra16-DC   2:Chroma   3:Intra4
    pub bands: [[VP8BandProbas; NUM_BANDS as usize]; NUM_TYPES as usize],
    pub bands_ptr: [[*const VP8BandProbas; 16 + 1]; NUM_TYPES as usize],
}

/// Filter parameters.
#[repr(C)]
pub struct VP8FilterHeader {
    pub simple: bool,     // false=complex, true=simple
    pub level: c_int,     // [0..63]
    pub sharpness: c_int, // [0..7]
    pub use_lf_delta: bool,
    pub ref_lf_delta: [c_int; NUM_REF_LF_DELTAS as usize],
    pub mode_lf_delta: [c_int; NUM_MODE_LF_DELTAS as usize],
}

//------------------------------------------------------------------------------
// Informations about the macroblocks.

#[repr(C)]
#[derive(Clone)]
pub struct VP8FInfo {
    // filter specs
    pub f_limit: u8,    // filter limit in [3..189], or 0 if no filtering
    pub f_ilevel: u8,   // inner limit in [1..63]
    pub f_inner: u8,    // do inner filtering?
    pub hev_thresh: u8, // high edge variance threshold in [0..2]
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VP8MB {
    // Top/Left Contexts used for syntax-parsing
    pub nz: u8,    // non-zero AC/DC coeffs (4bit for luma + 4bit for chroma)
    pub nz_dc: u8, // non-zero DC coeff (1bit)
}

/// Dequantization matrices. Can be 'uint16_t[2]' too (~slower).
pub type QuantT = [c_int; 2]; // [DC / AC].
#[repr(C)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VP8QuantMatrix {
    pub y1_mat: QuantT,
    pub y2_mat: QuantT,
    pub uv_mat: QuantT,

    pub uv_quant: c_int, // U/V quantizer value
    pub dither: c_int,   // dithering amplitude (0 = off, max=255)
}

/// Data needed to reconstruct a macroblock.
#[repr(C)]
pub struct VP8MBData {
    pub coeffs: [i16; 384], // 384 coeffs = (16+4+4) * 4*4
    pub is_i4x4: u8,        // true if intra4x4
    pub imodes: [u8; 16],   // one 16x16 mode (#0) or sixteen 4x4 modes
    pub uvmode: u8,         // chroma prediction mode
    // bit-wise info about the content of each sub-4x4 blocks (in decoding order).
    // Each of the 4x4 blocks for y/u/v is associated with a 2b code according to:
    //   code=0 -> no coefficient
    //   code=1 -> only DC
    //   code=2 -> first three coefficients are non-zero
    //   code=3 -> more than three coefficients are non-zero
    // This allows to call specialized transform functions.
    pub non_zero_y: u32,
    pub non_zero_uv: u32,
    pub dither: u8, // local dithering strength (deduced from non_zero*)
    pub skip: u8,
    pub segment: u8,
}

/// Persistent information needed by the parallel processing.
#[repr(C)]
pub struct VP8ThreadContext {
    pub id: c_int,               // cache row to process (in [0..2])
    pub mb_y: c_int,             // macroblock position of the row
    pub filter_row: bool,        // true if row-filtering is needed
    pub f_info: *mut VP8FInfo,   // filter strengths (swapped with dec->f_info)
    pub mb_data: *mut VP8MBData, // reconstruction data (swapped with dec->mb_data)
    pub io: VP8Io,               // copy of the VP8Io to pass to put()
}

/// Saved top samples, per macroblock. Fits into a cache-line.
#[repr(C)]
pub struct VP8TopSamples {
    pub y: [u8; 16],
    pub u: [u8; 8],
    pub v: [u8; 8],
}

//------------------------------------------------------------------------------
// VP8Decoder: the main opaque structure handed over to user

#[repr(C)]
pub struct VP8Decoder {
    pub status: VP8StatusCode,
    pub ready: bool, // true if ready to decode a picture with vp8_decode()
    pub error_msg: *const c_char, // set when status is not OK.

    // Main data source
    pub br: VP8BitReader,
    pub incremental: bool, // if true, incremental decoding is expected

    // headers
    pub frm_hdr: VP8FrameHeader,
    pub pic_hdr: VP8PictureHeader,
    pub filter_hdr: VP8FilterHeader,
    pub segment_hdr: VP8SegmentHeader,

    // Worker
    pub worker: WebPWorker,
    pub mt_method: c_int, // multi-thread method: 0=off, 1=[parse+recon][filter]
    // 2=[parse][recon+filter]
    pub cache_id: c_int,              // current cache row
    pub num_caches: c_int,            // number of cached rows of 16 pixels (1, 2 or 3)
    pub thread_ctx: VP8ThreadContext, // Thread context

    // dimension, in macroblock units.
    pub mb_w: c_int,
    pub mb_h: c_int,

    // Macroblock to process/filter, depending on cropping and filter_type.
    pub tl_mb_x: c_int,
    pub tl_mb_y: c_int, // top-left MB that must be in-loop filtered
    pub br_mb_x: c_int,
    pub br_mb_y: c_int, // last bottom-right MB that must be decoded

    // number of partitions minus one.
    pub num_parts_minus_one: u32,
    // per-partition boolean decoders.
    pub parts: [VP8BitReader; MAX_NUM_PARTITIONS as usize],

    // Dithering strength, deduced from decoding options
    pub dither: c_int,           // whether to use dithering or not
    pub dithering_rg: VP8Random, // random generator for dithering

    // dequantization (one set of DC/AC dequant factor per segment)
    pub dqm: [VP8QuantMatrix; NUM_MB_SEGMENTS as usize],

    // probabilities
    pub proba: VP8Proba,
    pub use_skip_proba: bool,
    pub skip_p: u8,

    // Boundary data cache and persistent buffers.
    pub intra_t: *mut u8, // top intra modes values: 4 * mb_w
    pub intra_l: [u8; 4], // left intra modes values

    pub yuv_t: *mut VP8TopSamples, // top y/u/v samples

    pub mb_info: *mut VP8MB,   // contextual macroblock info (mb_w + 1)
    pub f_info: *mut VP8FInfo, // filter strength info
    pub yuv_b: *mut u8,        // main block for Y/U/V (size = YUV_SIZE)

    pub cache_y: *mut u8, // macroblock row for storing unfiltered samples
    pub cache_u: *mut u8,
    pub cache_v: *mut u8,
    pub cache_y_stride: c_int,
    pub cache_uv_stride: c_int,

    // main memory chunk for the above data. Persistent.
    pub mem: *mut c_void,
    pub mem_size: size_t,

    // Per macroblock non-persistent infos.
    pub mb_x: c_int,
    pub mb_y: c_int,             // current position, in macroblock units
    pub mb_data: *mut VP8MBData, // parsed reconstruction data

    // Filtering side-info
    pub filter_type: c_int, // 0=off, 1=simple, 2=complex
    pub fstrengths: [[VP8FInfo; 2]; NUM_MB_SEGMENTS as usize], // precalculated per-segment/type

    // Alpha
    pub alph_dec: *mut ALPHDecoder, // alpha-plane decoder object
    pub alpha_data: *const u8,      // compressed alpha data (if present)
    pub alpha_data_size: size_t,
    pub is_alpha_decoded: bool, // true if alpha_data is decoded in alpha_plane
    pub alpha_plane_mem: *mut u8, // memory allocated for alpha_plane
    pub alpha_plane: *mut u8,   // output. Persistent, contains the whole data.
    pub alpha_prev_line: *const u8, // last decoded alpha row (or NULL)
    pub alpha_dithering: c_int, // derived from decoding options (0=off, 100=full)
}
