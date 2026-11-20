// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Definitions and macros common to encoding and decoding.

use libc::c_int;

// intra prediction modes
pub const B_DC_PRED: c_int = 0; // 4x4 modes
pub const B_TM_PRED: c_int = 1;
pub const B_VE_PRED: c_int = 2;
pub const B_HE_PRED: c_int = 3;
pub const B_RD_PRED: c_int = 4;
pub const B_VR_PRED: c_int = 5;
pub const B_LD_PRED: c_int = 6;
pub const B_VL_PRED: c_int = 7;
pub const B_HD_PRED: c_int = 8;
pub const B_HU_PRED: c_int = 9;
pub const NUM_BMODES: c_int = B_HU_PRED + 1 - B_DC_PRED; // = 10

// Luma16 or UV modes
pub const DC_PRED: c_int = B_DC_PRED;
pub const V_PRED: c_int = B_VE_PRED;
pub const H_PRED: c_int = B_HE_PRED;
pub const TM_PRED: c_int = B_TM_PRED;
pub const B_PRED: c_int = NUM_BMODES; // refined I4x4 mode
pub const NUM_PRED_MODES: c_int = 4;

// special modes
pub const B_DC_PRED_NOTOP: c_int = 4;
pub const B_DC_PRED_NOLEFT: c_int = 5;
pub const B_DC_PRED_NOTOPLEFT: c_int = 6;
pub const NUM_B_DC_MODES: c_int = 7;

pub const MB_FEATURE_TREE_PROBS: c_int = 3;
pub const NUM_MB_SEGMENTS: c_int = 4;
pub const NUM_REF_LF_DELTAS: c_int = 4;
pub const NUM_MODE_LF_DELTAS: c_int = 4; // I4x4, ZERO, *, SPLIT
pub const MAX_NUM_PARTITIONS: c_int = 8;
// Probabilities
pub const NUM_TYPES: c_int = 4; // 0: i16-AC,  1: i16-DC,  2:chroma-AC,  3:i4-AC
pub const NUM_BANDS: c_int = 8;
pub const NUM_CTX: c_int = 3;
pub const NUM_PROBAS: c_int = 11;

/// Lossless: maximum number of histogram images (sub-blocks). This is defined
/// for encoding efficiency, the standard allows for more.
pub const MAX_HUFF_IMAGE_SIZE: c_int = 2600;
