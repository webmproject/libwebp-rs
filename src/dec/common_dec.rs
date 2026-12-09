// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
#![deny(unsafe_code)]
//! Definitions and macros common to encoding and decoding.

// Intra 4x4 prediction modes.
/// Intra 4x4 DC prediction mode.
pub const B_DC_PRED: i32 = 0;
/// Intra 4x4 TrueMotion prediction mode.
pub const B_TM_PRED: i32 = 1;
/// Intra 4x4 vertical prediction mode.
pub const B_VE_PRED: i32 = 2;
/// Intra 4x4 horizontal prediction mode.
pub const B_HE_PRED: i32 = 3;
/// Intra 4x4 diagonal-down-right prediction mode.
pub const B_RD_PRED: i32 = 4;
/// Intra 4x4 vertical-right prediction mode.
pub const B_VR_PRED: i32 = 5;
/// Intra 4x4 diagonal-down-left prediction mode.
pub const B_LD_PRED: i32 = 6;
/// Intra 4x4 vertical-left prediction mode.
pub const B_VL_PRED: i32 = 7;
/// Intra 4x4 horizontal-down prediction mode.
pub const B_HD_PRED: i32 = 8;
/// Intra 4x4 horizontal-up prediction mode.
pub const B_HU_PRED: i32 = 9;
/// Total number of intra 4x4 prediction modes (`= 10`).
pub const NUM_BMODES: usize = (B_HU_PRED + 1 - B_DC_PRED) as usize;

// Luma16 or UV modes.
/// Luma16/UV DC prediction mode.
pub const DC_PRED: i32 = B_DC_PRED;
/// Luma16/UV vertical prediction mode.
pub const V_PRED: i32 = B_VE_PRED;
/// Luma16/UV horizontal prediction mode.
pub const H_PRED: i32 = B_HE_PRED;
/// Luma16/UV TrueMotion prediction mode.
pub const TM_PRED: i32 = B_TM_PRED;
/// Refined I4x4 prediction mode sentinel.
pub const B_PRED: i32 = NUM_BMODES as i32;
/// Number of Luma16/UV prediction modes.
pub const NUM_PRED_MODES: usize = 4;

// Special DC modes.
/// DC prediction mode when top boundary samples are unavailable.
pub const B_DC_PRED_NOTOP: i32 = 4;
/// DC prediction mode when left boundary samples are unavailable.
pub const B_DC_PRED_NOLEFT: i32 = 5;
/// DC prediction mode when neither top nor left boundary samples are available.
pub const B_DC_PRED_NOTOPLEFT: i32 = 6;
/// Number of DC prediction variants including boundary-missing modes.
pub const NUM_B_DC_MODES: usize = 7;

/// Number of segment-tree probability entries.
pub const MB_FEATURE_TREE_PROBS: usize = 3;
/// Maximum number of macroblock segments.
pub const NUM_MB_SEGMENTS: usize = 4;
/// Number of reference-frame loop-filter deltas.
pub const NUM_REF_LF_DELTAS: usize = 4;
/// Number of mode loop-filter deltas (`I4x4`, `ZERO`, `*`, `SPLIT`).
pub const NUM_MODE_LF_DELTAS: usize = 4;
/// Maximum number of token partitions per VP8 frame.
pub const MAX_NUM_PARTITIONS: usize = 8;

// Probabilities.
/// Number of coefficient block types (`0`: i16-AC, `1`: i16-DC, `2`: chroma-AC, `3`: i4-AC).
pub const NUM_TYPES: usize = 4;
/// Number of frequency bands in coefficient probability tables.
pub const NUM_BANDS: usize = 8;
/// Number of contexts per band in coefficient probability tables.
pub const NUM_CTX: usize = 3;
/// Number of probability entries per context.
pub const NUM_PROBAS: usize = 11;

/// Lossless: maximum number of histogram images (sub-blocks). This is defined
/// for encoding efficiency, the standard allows for more.
pub const MAX_HUFF_IMAGE_SIZE: usize = 2600;

#[cfg(test)]
mod tests {

    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_common_dec_constant_relations() {
        expect_eq!(NUM_BMODES, 10);
        expect_eq!(B_PRED, NUM_BMODES as i32);
        expect_eq!(DC_PRED, B_DC_PRED);
        expect_eq!(V_PRED, B_VE_PRED);
        expect_eq!(H_PRED, B_HE_PRED);
        expect_eq!(TM_PRED, B_TM_PRED);
        expect_eq!(NUM_B_DC_MODES, 7);
        expect_eq!(NUM_PRED_MODES, 4);
        expect_eq!(MAX_HUFF_IMAGE_SIZE, 2600);
    }
}
