// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Coding trees and probas

#![deny(unsafe_code)]

use crate::dec::{
    VP8BandProbas, VP8Decoder, VP8MBData, VP8Proba, B_DC_PRED, B_HD_PRED, B_HE_PRED, B_HU_PRED,
    B_LD_PRED, B_RD_PRED, B_TM_PRED, B_VE_PRED, B_VL_PRED, B_VR_PRED, DC_PRED, H_PRED,
    MB_FEATURE_TREE_PROBS, NUM_BANDS, NUM_BMODES, NUM_CTX, NUM_PROBAS, NUM_TYPES, TM_PRED, V_PRED,
};
use crate::utils::{vp8_get, vp8_get_bit, vp8_get_value, VP8BitReader, VP8LocalBitReader};
use libc::c_int;
use std::ffi::CStr;
use std::mem::MaybeUninit;

// Hardcoded decision tree avoids bounds checks and YMODES_INTRA4 loads on every node
// and gives each tree level its own branch predictor entry.
const USE_GENERIC_TREE: bool = false;

const YMODES_INTRA4: [i8; 18] = [
    -B_DC_PRED as i8,
    1,
    -B_TM_PRED as i8,
    2,
    -B_VE_PRED as i8,
    3,
    4,
    6,
    -B_HE_PRED as i8,
    5,
    -B_RD_PRED as i8,
    -B_VR_PRED as i8,
    -B_LD_PRED as i8,
    7,
    -B_VL_PRED as i8,
    8,
    -B_HD_PRED as i8,
    -B_HU_PRED as i8,
];

//------------------------------------------------------------------------------
// Default probabilities

/// Paragraph 13.5
const COEFFS_PROBA0: [[[[u8; NUM_PROBAS as usize]; NUM_CTX as usize]; NUM_BANDS as usize];
    NUM_TYPES as usize] = [
    [
        [
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
        [
            [253, 136, 254, 255, 228, 219, 128, 128, 128, 128, 128],
            [189, 129, 242, 255, 227, 213, 255, 219, 128, 128, 128],
            [106, 126, 227, 252, 214, 209, 255, 255, 128, 128, 128],
        ],
        [
            [1, 98, 248, 255, 236, 226, 255, 255, 128, 128, 128],
            [181, 133, 238, 254, 221, 234, 255, 154, 128, 128, 128],
            [78, 134, 202, 247, 198, 180, 255, 219, 128, 128, 128],
        ],
        [
            [1, 185, 249, 255, 243, 255, 128, 128, 128, 128, 128],
            [184, 150, 247, 255, 236, 224, 128, 128, 128, 128, 128],
            [77, 110, 216, 255, 236, 230, 128, 128, 128, 128, 128],
        ],
        [
            [1, 101, 251, 255, 241, 255, 128, 128, 128, 128, 128],
            [170, 139, 241, 252, 236, 209, 255, 255, 128, 128, 128],
            [37, 116, 196, 243, 228, 255, 255, 255, 128, 128, 128],
        ],
        [
            [1, 204, 254, 255, 245, 255, 128, 128, 128, 128, 128],
            [207, 160, 250, 255, 238, 128, 128, 128, 128, 128, 128],
            [102, 103, 231, 255, 211, 171, 128, 128, 128, 128, 128],
        ],
        [
            [1, 152, 252, 255, 240, 255, 128, 128, 128, 128, 128],
            [177, 135, 243, 255, 234, 225, 128, 128, 128, 128, 128],
            [80, 129, 211, 255, 194, 224, 128, 128, 128, 128, 128],
        ],
        [
            [1, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [246, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [255, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
    ],
    [
        [
            [198, 35, 237, 223, 193, 187, 162, 160, 145, 155, 62],
            [131, 45, 198, 221, 172, 176, 220, 157, 252, 221, 1],
            [68, 47, 146, 208, 149, 167, 221, 162, 255, 223, 128],
        ],
        [
            [1, 149, 241, 255, 221, 224, 255, 255, 128, 128, 128],
            [184, 141, 234, 253, 222, 220, 255, 199, 128, 128, 128],
            [81, 99, 181, 242, 176, 190, 249, 202, 255, 255, 128],
        ],
        [
            [1, 129, 232, 253, 214, 197, 242, 196, 255, 255, 128],
            [99, 121, 210, 250, 201, 198, 255, 202, 128, 128, 128],
            [23, 91, 163, 242, 170, 187, 247, 210, 255, 255, 128],
        ],
        [
            [1, 200, 246, 255, 234, 255, 128, 128, 128, 128, 128],
            [109, 178, 241, 255, 231, 245, 255, 255, 128, 128, 128],
            [44, 130, 201, 253, 205, 192, 255, 255, 128, 128, 128],
        ],
        [
            [1, 132, 239, 251, 219, 209, 255, 165, 128, 128, 128],
            [94, 136, 225, 251, 218, 190, 255, 255, 128, 128, 128],
            [22, 100, 174, 245, 186, 161, 255, 199, 128, 128, 128],
        ],
        [
            [1, 182, 249, 255, 232, 235, 128, 128, 128, 128, 128],
            [124, 143, 241, 255, 227, 234, 128, 128, 128, 128, 128],
            [35, 77, 181, 251, 193, 211, 255, 205, 128, 128, 128],
        ],
        [
            [1, 157, 247, 255, 236, 231, 255, 255, 128, 128, 128],
            [121, 141, 235, 255, 225, 227, 255, 255, 128, 128, 128],
            [45, 99, 188, 251, 195, 217, 255, 224, 128, 128, 128],
        ],
        [
            [1, 1, 251, 255, 213, 255, 128, 128, 128, 128, 128],
            [203, 1, 248, 255, 255, 128, 128, 128, 128, 128, 128],
            [137, 1, 177, 255, 224, 255, 128, 128, 128, 128, 128],
        ],
    ],
    [
        [
            [253, 9, 248, 251, 207, 208, 255, 192, 128, 128, 128],
            [175, 13, 224, 243, 193, 185, 249, 198, 255, 255, 128],
            [73, 17, 171, 221, 161, 179, 236, 167, 255, 234, 128],
        ],
        [
            [1, 95, 247, 253, 212, 183, 255, 255, 128, 128, 128],
            [239, 90, 244, 250, 211, 209, 255, 255, 128, 128, 128],
            [155, 77, 195, 248, 188, 195, 255, 255, 128, 128, 128],
        ],
        [
            [1, 24, 239, 251, 218, 219, 255, 205, 128, 128, 128],
            [201, 51, 219, 255, 196, 186, 128, 128, 128, 128, 128],
            [69, 46, 190, 239, 201, 218, 255, 228, 128, 128, 128],
        ],
        [
            [1, 191, 251, 255, 255, 128, 128, 128, 128, 128, 128],
            [223, 165, 249, 255, 213, 255, 128, 128, 128, 128, 128],
            [141, 124, 248, 255, 255, 128, 128, 128, 128, 128, 128],
        ],
        [
            [1, 16, 248, 255, 255, 128, 128, 128, 128, 128, 128],
            [190, 36, 230, 255, 236, 255, 128, 128, 128, 128, 128],
            [149, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
        [
            [1, 226, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [247, 192, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [240, 128, 255, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
        [
            [1, 134, 252, 255, 255, 128, 128, 128, 128, 128, 128],
            [213, 62, 250, 255, 255, 128, 128, 128, 128, 128, 128],
            [55, 93, 255, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
        [
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
    ],
    [
        [
            [202, 24, 213, 235, 186, 191, 220, 160, 240, 175, 255],
            [126, 38, 182, 232, 169, 184, 228, 174, 255, 187, 128],
            [61, 46, 138, 219, 151, 178, 240, 170, 255, 216, 128],
        ],
        [
            [1, 112, 230, 250, 199, 191, 247, 159, 255, 255, 128],
            [166, 109, 228, 252, 211, 215, 255, 174, 128, 128, 128],
            [39, 77, 162, 232, 172, 180, 245, 178, 255, 255, 128],
        ],
        [
            [1, 52, 220, 246, 198, 199, 249, 220, 255, 255, 128],
            [124, 74, 191, 243, 183, 193, 250, 221, 255, 255, 128],
            [24, 71, 130, 219, 154, 170, 243, 182, 255, 255, 128],
        ],
        [
            [1, 182, 225, 249, 219, 240, 255, 224, 128, 128, 128],
            [149, 150, 226, 252, 216, 205, 255, 171, 128, 128, 128],
            [28, 108, 170, 242, 183, 194, 254, 223, 255, 255, 128],
        ],
        [
            [1, 81, 230, 252, 204, 203, 255, 192, 128, 128, 128],
            [123, 102, 209, 247, 188, 196, 255, 233, 128, 128, 128],
            [20, 95, 153, 243, 164, 173, 255, 203, 128, 128, 128],
        ],
        [
            [1, 222, 248, 255, 216, 213, 128, 128, 128, 128, 128],
            [168, 175, 246, 252, 235, 205, 255, 255, 128, 128, 128],
            [47, 116, 215, 255, 211, 212, 255, 255, 128, 128, 128],
        ],
        [
            [1, 121, 236, 253, 212, 214, 255, 255, 128, 128, 128],
            [141, 84, 213, 252, 201, 202, 255, 219, 128, 128, 128],
            [42, 80, 160, 240, 162, 185, 255, 205, 128, 128, 128],
        ],
        [
            [1, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [244, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [238, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
    ],
];

/// Paragraph 11.5
const BMODES_PROBA: [[[u8; NUM_BMODES as usize - 1]; NUM_BMODES as usize]; NUM_BMODES as usize] = [
    [
        [231, 120, 48, 89, 115, 113, 120, 152, 112],
        [152, 179, 64, 126, 170, 118, 46, 70, 95],
        [175, 69, 143, 80, 85, 82, 72, 155, 103],
        [56, 58, 10, 171, 218, 189, 17, 13, 152],
        [114, 26, 17, 163, 44, 195, 21, 10, 173],
        [121, 24, 80, 195, 26, 62, 44, 64, 85],
        [144, 71, 10, 38, 171, 213, 144, 34, 26],
        [170, 46, 55, 19, 136, 160, 33, 206, 71],
        [63, 20, 8, 114, 114, 208, 12, 9, 226],
        [81, 40, 11, 96, 182, 84, 29, 16, 36],
    ],
    [
        [134, 183, 89, 137, 98, 101, 106, 165, 148],
        [72, 187, 100, 130, 157, 111, 32, 75, 80],
        [66, 102, 167, 99, 74, 62, 40, 234, 128],
        [41, 53, 9, 178, 241, 141, 26, 8, 107],
        [74, 43, 26, 146, 73, 166, 49, 23, 157],
        [65, 38, 105, 160, 51, 52, 31, 115, 128],
        [104, 79, 12, 27, 217, 255, 87, 17, 7],
        [87, 68, 71, 44, 114, 51, 15, 186, 23],
        [47, 41, 14, 110, 182, 183, 21, 17, 194],
        [66, 45, 25, 102, 197, 189, 23, 18, 22],
    ],
    [
        [88, 88, 147, 150, 42, 46, 45, 196, 205],
        [43, 97, 183, 117, 85, 38, 35, 179, 61],
        [39, 53, 200, 87, 26, 21, 43, 232, 171],
        [56, 34, 51, 104, 114, 102, 29, 93, 77],
        [39, 28, 85, 171, 58, 165, 90, 98, 64],
        [34, 22, 116, 206, 23, 34, 43, 166, 73],
        [107, 54, 32, 26, 51, 1, 81, 43, 31],
        [68, 25, 106, 22, 64, 171, 36, 225, 114],
        [34, 19, 21, 102, 132, 188, 16, 76, 124],
        [62, 18, 78, 95, 85, 57, 50, 48, 51],
    ],
    [
        [193, 101, 35, 159, 215, 111, 89, 46, 111],
        [60, 148, 31, 172, 219, 228, 21, 18, 111],
        [112, 113, 77, 85, 179, 255, 38, 120, 114],
        [40, 42, 1, 196, 245, 209, 10, 25, 109],
        [88, 43, 29, 140, 166, 213, 37, 43, 154],
        [61, 63, 30, 155, 67, 45, 68, 1, 209],
        [100, 80, 8, 43, 154, 1, 51, 26, 71],
        [142, 78, 78, 16, 255, 128, 34, 197, 171],
        [41, 40, 5, 102, 211, 183, 4, 1, 221],
        [51, 50, 17, 168, 209, 192, 23, 25, 82],
    ],
    [
        [138, 31, 36, 171, 27, 166, 38, 44, 229],
        [67, 87, 58, 169, 82, 115, 26, 59, 179],
        [63, 59, 90, 180, 59, 166, 93, 73, 154],
        [40, 40, 21, 116, 143, 209, 34, 39, 175],
        [47, 15, 16, 183, 34, 223, 49, 45, 183],
        [46, 17, 33, 183, 6, 98, 15, 32, 183],
        [57, 46, 22, 24, 128, 1, 54, 17, 37],
        [65, 32, 73, 115, 28, 128, 23, 128, 205],
        [40, 3, 9, 115, 51, 192, 18, 6, 223],
        [87, 37, 9, 115, 59, 77, 64, 21, 47],
    ],
    [
        [104, 55, 44, 218, 9, 54, 53, 130, 226],
        [64, 90, 70, 205, 40, 41, 23, 26, 57],
        [54, 57, 112, 184, 5, 41, 38, 166, 213],
        [30, 34, 26, 133, 152, 116, 10, 32, 134],
        [39, 19, 53, 221, 26, 114, 32, 73, 255],
        [31, 9, 65, 234, 2, 15, 1, 118, 73],
        [75, 32, 12, 51, 192, 255, 160, 43, 51],
        [88, 31, 35, 67, 102, 85, 55, 186, 85],
        [56, 21, 23, 111, 59, 205, 45, 37, 192],
        [55, 38, 70, 124, 73, 102, 1, 34, 98],
    ],
    [
        [125, 98, 42, 88, 104, 85, 117, 175, 82],
        [95, 84, 53, 89, 128, 100, 113, 101, 45],
        [75, 79, 123, 47, 51, 128, 81, 171, 1],
        [57, 17, 5, 71, 102, 57, 53, 41, 49],
        [38, 33, 13, 121, 57, 73, 26, 1, 85],
        [41, 10, 67, 138, 77, 110, 90, 47, 114],
        [115, 21, 2, 10, 102, 255, 166, 23, 6],
        [101, 29, 16, 10, 85, 128, 101, 196, 26],
        [57, 18, 10, 102, 102, 213, 34, 20, 43],
        [117, 20, 15, 36, 163, 128, 68, 1, 26],
    ],
    [
        [102, 61, 71, 37, 34, 53, 31, 243, 192],
        [69, 60, 71, 38, 73, 119, 28, 222, 37],
        [68, 45, 128, 34, 1, 47, 11, 245, 171],
        [62, 17, 19, 70, 146, 85, 55, 62, 70],
        [37, 43, 37, 154, 100, 163, 85, 160, 1],
        [63, 9, 92, 136, 28, 64, 32, 201, 85],
        [75, 15, 9, 9, 64, 255, 184, 119, 16],
        [86, 6, 28, 5, 64, 255, 25, 248, 1],
        [56, 8, 17, 132, 137, 255, 55, 116, 128],
        [58, 15, 20, 82, 135, 57, 26, 121, 40],
    ],
    [
        [164, 50, 31, 137, 154, 133, 25, 35, 218],
        [51, 103, 44, 131, 131, 123, 31, 6, 158],
        [86, 40, 64, 135, 148, 224, 45, 183, 128],
        [22, 26, 17, 131, 240, 154, 14, 1, 209],
        [45, 16, 21, 91, 64, 222, 7, 1, 197],
        [56, 21, 39, 155, 60, 138, 23, 102, 213],
        [83, 12, 13, 54, 192, 255, 68, 47, 28],
        [85, 26, 85, 85, 128, 128, 32, 146, 171],
        [18, 11, 7, 63, 144, 171, 4, 4, 246],
        [35, 27, 10, 146, 174, 171, 12, 26, 128],
    ],
    [
        [190, 80, 35, 99, 180, 80, 126, 54, 45],
        [85, 126, 47, 87, 176, 51, 41, 20, 32],
        [101, 75, 128, 139, 118, 146, 116, 128, 85],
        [56, 41, 15, 176, 236, 85, 37, 9, 62],
        [71, 30, 17, 119, 118, 255, 17, 18, 138],
        [101, 38, 60, 138, 55, 70, 43, 26, 142],
        [146, 36, 19, 30, 171, 255, 97, 27, 20],
        [138, 45, 61, 62, 219, 1, 81, 188, 64],
        [32, 41, 20, 117, 151, 142, 20, 21, 163],
        [112, 19, 12, 61, 195, 128, 48, 4, 24],
    ],
];

/// Resets the segment probabilities in `proba` to their default values.
pub fn vp8_reset_proba(proba: &mut VP8Proba) {
    proba.segments.fill(255);
    // proba->bands[][] is initialized later
}

#[inline(always)]
fn decode_intra4_mode<const USE_GENERIC: bool>(
    prob: &[u8; NUM_BMODES as usize - 1],
    read_bit: &mut impl FnMut(u8, &'static CStr) -> c_int,
) -> u8 {
    if USE_GENERIC {
        // Generic tree-parsing
        let mut i = YMODES_INTRA4[read_bit(prob[0], c"pred-modes") as usize] as c_int;
        while i > 0 {
            i = YMODES_INTRA4[(2 * i + read_bit(prob[i as usize], c"pred-modes")) as usize]
                as c_int;
        }
        (-i) as u8
    } else if read_bit(prob[0], c"pred-modes") == 0 {
        B_DC_PRED as u8
    } else if read_bit(prob[1], c"pred-modes") == 0 {
        B_TM_PRED as u8
    } else if read_bit(prob[2], c"pred-modes") == 0 {
        B_VE_PRED as u8
    } else if read_bit(prob[3], c"pred-modes") == 0 {
        if read_bit(prob[4], c"pred-modes") == 0 {
            B_HE_PRED as u8
        } else if read_bit(prob[5], c"pred-modes") == 0 {
            B_RD_PRED as u8
        } else {
            B_VR_PRED as u8
        }
    } else if read_bit(prob[6], c"pred-modes") == 0 {
        B_LD_PRED as u8
    } else if read_bit(prob[7], c"pred-modes") == 0 {
        B_VL_PRED as u8
    } else if read_bit(prob[8], c"pred-modes") == 0 {
        B_HD_PRED as u8
    } else {
        B_HU_PRED as u8
    }
}

struct ParsedIntraMode {
    segment: u8,
    skip: Option<u8>,
    is_i4x4: u8,
    imodes: [u8; 16],
    uvmode: u8,
}

#[inline(always)]
fn parse_intra_mode(
    read_bit: &mut impl FnMut(u8, &'static CStr) -> c_int,
    top: &mut [u8; 4],
    left: &mut [u8; 4],
    update_map: bool,
    segment_probas: &[u8; MB_FEATURE_TREE_PROBS as usize],
    skip_proba: Option<u8>,
) -> ParsedIntraMode {
    // Note: we don't save segment map (yet), as we don't expect
    // to decode more than 1 keyframe.
    let segment = if update_map {
        // Hardcoded tree parsing
        if read_bit(segment_probas[0], c"segments") == 0 {
            read_bit(segment_probas[1], c"segments") as u8
        } else {
            read_bit(segment_probas[2], c"segments") as u8 + 2
        }
    } else {
        0 // default for intra
    };
    let skip = skip_proba.map(|skip_p| read_bit(skip_p, c"skip") as u8);

    let is_i4x4 = u8::from(read_bit(145, c"block-size") == 0);
    let mut imodes = [0u8; 16];
    if is_i4x4 == 0 {
        // Hardcoded 16x16 intra-mode decision tree.
        let ymode = if read_bit(156, c"pred-modes") != 0 {
            if read_bit(128, c"pred-modes") != 0 {
                TM_PRED
            } else {
                H_PRED
            }
        } else if read_bit(163, c"pred-modes") != 0 {
            V_PRED
        } else {
            DC_PRED
        } as u8;
        imodes[0] = ymode;
        top.fill(ymode);
        left.fill(ymode);
    } else {
        let (imode_rows, _) = imodes.as_chunks_mut::<4>();
        for (left_mode, modes_row) in left.iter_mut().zip(imode_rows.iter_mut()) {
            let mut ymode = *left_mode;
            for top_mode in top.iter_mut() {
                let prob = &BMODES_PROBA[*top_mode as usize][ymode as usize];
                ymode = decode_intra4_mode::<USE_GENERIC_TREE>(prob, read_bit);
                *top_mode = ymode;
            }
            *modes_row = *top;
            *left_mode = ymode;
        }
    }
    // Hardcoded UVMode decision tree
    let uvmode = if read_bit(142, c"pred-modes-uv") == 0 {
        DC_PRED as u8
    } else if read_bit(114, c"pred-modes-uv") == 0 {
        V_PRED as u8
    } else if read_bit(183, c"pred-modes-uv") != 0 {
        TM_PRED as u8
    } else {
        H_PRED as u8
    };
    ParsedIntraMode { segment, skip, is_i4x4, imodes, uvmode }
}

#[allow(unsafe_code)]
fn write_mb_intra_mode(slot: &mut MaybeUninit<VP8MBData>, parsed: &ParsedIntraMode) {
    let block_ptr = slot.as_mut_ptr();
    // SAFETY: `block_ptr` comes from an exclusive `&mut MaybeUninit<VP8MBData>` aligned for
    // `VP8MBData`, so writing `segment` via `&raw mut` does not read uninitialized fields or
    // form `&mut VP8MBData`.
    unsafe { (&raw mut (*block_ptr).segment).write(parsed.segment) };
    if let Some(skip) = parsed.skip {
        // SAFETY: `block_ptr` is valid for aligned writes to `VP8MBData::skip` without reading
        // uninitialized fields.
        unsafe { (&raw mut (*block_ptr).skip).write(skip) };
    }
    // SAFETY: `block_ptr` is valid for aligned writes to `VP8MBData::is_i4x4` without reading
    // uninitialized fields.
    unsafe { (&raw mut (*block_ptr).is_i4x4).write(parsed.is_i4x4) };
    if parsed.is_i4x4 == 0 {
        // SAFETY: `block_ptr` is valid for aligned writes to `VP8MBData::imodes[0]` without
        // reading uninitialized fields.
        unsafe { (&raw mut (*block_ptr).imodes).cast::<u8>().write(parsed.imodes[0]) };
    } else {
        // SAFETY: `block_ptr` is valid for aligned writes to `VP8MBData::imodes` without
        // reading uninitialized fields.
        unsafe { (&raw mut (*block_ptr).imodes).write(parsed.imodes) };
    }
    // SAFETY: `block_ptr` is valid for aligned writes to `VP8MBData::uvmode` without reading
    // uninitialized fields.
    unsafe { (&raw mut (*block_ptr).uvmode).write(parsed.uvmode) };
}

/// Parses one row of intra mode data in partition 0, returning `!eof` (`1` when not at EOF,
/// `0` on EOF or invalid arguments).
///
/// # Safety
///
/// - `br` and `dec` must be non-null (null pointers return `0`), properly aligned, and point to
///   live, initialized `VP8BitReader` and `VP8Decoder` structs for the duration of the call.
///   `(*dec).mb_w` must remain immutable (no concurrent writes; concurrent reads in MT mode are
///   sound), and there must be no concurrent accesses to `*br` or the remaining `VP8Decoder` fields
///   accessed here (`segment_hdr.update_map`, `proba.segments`, `use_skip_proba`, `skip_p`,
///   `intra_l`, `intra_t`, `mb_data`, `br.eof`). `br` may alias `&raw mut (*dec).br` because
///   `(*dec).br.eof` is only read after all `br` accesses complete.
/// - `*br` must hold valid internal bit-reader state (as initialized and maintained by
///   `vp8_init_bit_reader` and `vp8_get*`) whose buffer pointers (`buf`, `buf_end`, `buf_max`)
///   refer to a live, readable byte buffer for the duration of the call.
/// - When `(*dec).mb_w > 0`, `(*dec).intra_t` must be non-null and valid for reads and writes of
///   `4 * (*dec).mb_w as usize` initialized `u8` elements in a single allocation, and
///   `(*dec).mb_data` must be non-null, aligned for `VP8MBData`, and valid for writes of
///   `(*dec).mb_w as usize` `VP8MBData` elements (which may be uninitialized) in a single
///   allocation.
/// - `*br`, `(*dec).intra_t`, `(*dec).mb_data`, and `(*dec).intra_l` must be mutually disjoint,
///   and `(*dec).intra_t` and `(*dec).mb_data` must also be disjoint from `(*dec).mb_w`,
///   `(*dec).segment_hdr.update_map`, `(*dec).proba.segments`, `(*dec).use_skip_proba`,
///   `(*dec).skip_p`, and `(*dec).br.eof`.
#[allow(unsafe_code)]
#[must_use]
pub unsafe fn vp8_parse_intra_mode_row(br: *mut VP8BitReader, dec: *mut VP8Decoder) -> c_int {
    if br.is_null() || dec.is_null() {
        return 0;
    }
    // SAFETY: `dec` is non-null (checked above) and by `# Safety` points to an aligned,
    // initialized `VP8Decoder` whose `mb_w` field is valid for reads without aliasing `br`.
    let mb_w_raw = unsafe { *(&raw const (*dec).mb_w) };
    if let Ok(mb_w) = usize::try_from(mb_w_raw)
        && mb_w > 0
    {
        let Some(intra_t_len) = mb_w.checked_mul(4) else {
            return 0;
        };
        let Some(mb_data_bytes) = mb_w.checked_mul(size_of::<VP8MBData>()) else {
            return 0;
        };
        if intra_t_len > isize::MAX as usize || mb_data_bytes > isize::MAX as usize {
            return 0;
        }
        // SAFETY: `dec` is non-null, aligned, and `(*dec).intra_t` is initialized per `# Safety`.
        let intra_t_ptr = unsafe { *(&raw mut (*dec).intra_t) };
        // SAFETY: `dec` is non-null, aligned, and `(*dec).mb_data` is initialized per `# Safety`.
        let mb_data_ptr = unsafe { *(&raw mut (*dec).mb_data) };
        if intra_t_ptr.is_null() || mb_data_ptr.is_null() || !mb_data_ptr.is_aligned() {
            return 0;
        }
        // SAFETY: `intra_t_ptr` is non-null, `u8` has alignment 1, `intra_t_len <= isize::MAX`,
        // and by `# Safety` `intra_t_ptr` points to `4 * mb_w` initialized `u8` values in one
        // live allocation disjoint from `mb_data`, `intra_l`, `br`, and the other accessed
        // `VP8Decoder` fields for this call.
        let intra_t = unsafe { core::slice::from_raw_parts_mut(intra_t_ptr, intra_t_len) };
        // SAFETY: `mb_data_ptr` is non-null, aligned for `VP8MBData` (and `MaybeUninit<VP8MBData>`),
        // `mb_data_bytes <= isize::MAX`, and `MaybeUninit<VP8MBData>` requires no initialization;
        // by `# Safety`, `mb_data_ptr` points to `mb_w` writable `VP8MBData` slots in one live
        // allocation disjoint from `intra_t`, `intra_l`, `br`, and the other accessed `VP8Decoder`
        // fields for this call.
        let mb_data = unsafe {
            core::slice::from_raw_parts_mut(mb_data_ptr.cast::<MaybeUninit<VP8MBData>>(), mb_w)
        };
        // SAFETY: `dec` is non-null and aligned, and `(*dec).intra_l` is an initialized `[u8; 4]`
        // disjoint from `intra_t`, `mb_data`, and `br`; copy to/from a stack `[u8; 4]` so no
        // `&mut` borrow of `(*dec).intra_l` or `*br` is held across the row loop while a worker
        // thread may access disjoint fields of `dec`.
        let mut intra_l = unsafe { *(&raw const (*dec).intra_l) };
        // SAFETY: `dec` is non-null and aligned, and `segment_hdr.update_map` is initialized.
        let update_map = unsafe { *(&raw const (*dec).segment_hdr.update_map) };
        // SAFETY: `dec` is non-null and aligned, and `proba.segments` is initialized.
        let segment_probas = unsafe { *(&raw const (*dec).proba.segments) };
        // SAFETY: `dec` is non-null and aligned, and `use_skip_proba` is initialized.
        let use_skip_proba = unsafe { *(&raw const (*dec).use_skip_proba) };
        let skip_proba = if use_skip_proba {
            // SAFETY: `dec` is non-null and aligned, and `skip_p` is initialized.
            Some(unsafe { *(&raw const (*dec).skip_p) })
        } else {
            None
        };
        #[inline(always)]
        fn run_intra_mode_row<const USE_LZCNT: bool>(
            br: &mut VP8BitReader,
            intra_t: &mut [u8],
            mb_data: &mut [MaybeUninit<VP8MBData>],
            intra_l: &mut [u8; 4],
            update_map: bool,
            segment_probas: &[u8; MB_FEATURE_TREE_PROBS as usize],
            skip_proba: Option<u8>,
        ) {
            // SAFETY: Caller guarantees `br` points to a valid `VP8BitReader` with valid buffer
            // state and no concurrent accesses.
            #[allow(unsafe_code)]
            let mut local_br = unsafe { VP8LocalBitReader::from_br(br) };
            let mut read_bit = |prob: u8, _label: &'static CStr| {
                c_int::from(local_br.get_bit_branch::<USE_LZCNT>(prob))
            };
            let (top_chunks, _) = intra_t.as_chunks_mut::<4>();
            for (top, slot) in top_chunks.iter_mut().zip(mb_data.iter_mut()) {
                let parsed = parse_intra_mode(
                    &mut read_bit,
                    top,
                    intra_l,
                    update_map,
                    segment_probas,
                    skip_proba,
                );
                write_mb_intra_mode(slot, &parsed);
            }
            local_br.write_back();
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
        #[inline(never)]
        fn run_intra_mode_row_bmi2(
            br: &mut VP8BitReader,
            intra_t: &mut [u8],
            mb_data: &mut [MaybeUninit<VP8MBData>],
            intra_l: &mut [u8; 4],
            update_map: bool,
            segment_probas: &[u8; MB_FEATURE_TREE_PROBS as usize],
            skip_proba: Option<u8>,
        ) {
            run_intra_mode_row::<true>(
                br,
                intra_t,
                mb_data,
                intra_l,
                update_map,
                segment_probas,
                skip_proba,
            );
        }
        // SAFETY: `br` is non-null (checked above), aligned, and points to a valid
        // `VP8BitReader` with valid buffer state and no concurrent accesses per `# Safety`.
        let br_ref = unsafe { &mut *br };
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("lzcnt")
        {
            // SAFETY: Runtime CPU feature check above confirmed AVX2+BMI1+BMI2+LZCNT support.
            unsafe {
                run_intra_mode_row_bmi2(
                    br_ref,
                    intra_t,
                    mb_data,
                    &mut intra_l,
                    update_map,
                    &segment_probas,
                    skip_proba,
                );
            }
        } else {
            run_intra_mode_row::<false>(
                br_ref,
                intra_t,
                mb_data,
                &mut intra_l,
                update_map,
                &segment_probas,
                skip_proba,
            );
        }
        #[cfg(target_arch = "aarch64")]
        run_intra_mode_row::<true>(
            br_ref,
            intra_t,
            mb_data,
            &mut intra_l,
            update_map,
            &segment_probas,
            skip_proba,
        );
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        run_intra_mode_row::<false>(
            br_ref,
            intra_t,
            mb_data,
            &mut intra_l,
            update_map,
            &segment_probas,
            skip_proba,
        );
        // SAFETY: `(*dec).intra_l` is valid, aligned, writable, and disjoint from
        // `intra_t`, `mb_data`, and `br` per `# Safety`.
        unsafe {
            *(&raw mut (*dec).intra_l) = intra_l;
        }
    }
    // SAFETY: `dec` is non-null and aligned, all `br` accesses finished in the loop above (so
    // reading `(*dec).br.eof` cannot alias any live `&mut` borrow of `br`), and `eof` is an
    // initialized `c_int`.
    let eof = unsafe { *(&raw const (*dec).br.eof) };
    c_int::from(eof == 0)
}

//------------------------------------------------------------------------------
// Paragraph 13

const COEFFS_UPDATE_PROBA: [[[[u8; NUM_PROBAS as usize]; NUM_CTX as usize]; NUM_BANDS as usize];
    NUM_TYPES as usize] = [
    [
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [176, 246, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [223, 241, 252, 255, 255, 255, 255, 255, 255, 255, 255],
            [249, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 244, 252, 255, 255, 255, 255, 255, 255, 255, 255],
            [234, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 246, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [239, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [251, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [251, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 253, 255, 254, 255, 255, 255, 255, 255, 255],
            [250, 255, 254, 255, 254, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
    [
        [
            [217, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [225, 252, 241, 253, 255, 255, 254, 255, 255, 255, 255],
            [234, 250, 241, 250, 253, 255, 253, 254, 255, 255, 255],
        ],
        [
            [255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [223, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [238, 253, 254, 254, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [249, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 253, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [247, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [252, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
    [
        [
            [186, 251, 250, 255, 255, 255, 255, 255, 255, 255, 255],
            [234, 251, 244, 254, 255, 255, 255, 255, 255, 255, 255],
            [251, 251, 243, 253, 254, 255, 254, 255, 255, 255, 255],
        ],
        [
            [255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [236, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [251, 253, 253, 254, 254, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
    [
        [
            [248, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [250, 254, 252, 254, 255, 255, 255, 255, 255, 255, 255],
            [248, 254, 249, 253, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [246, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [252, 254, 251, 254, 254, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 252, 255, 255, 255, 255, 255, 255, 255, 255],
            [248, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [245, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 251, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [252, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 252, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [249, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
];

/// Paragraph 9.9
const BANDS: [u8; 16 + 1] = [
    0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, //
    0, // extra entry as sentinel
];

/// Parses coefficient update probabilities and skip probability from `br` into `dec`.
///
/// # Safety
///
/// - `br` and `dec` must be non-null (null pointers return early), properly aligned, and point
///   to live, initialized structs for the duration of the call with no concurrent accesses to
///   `*br` or `(*dec).proba`, `(*dec).use_skip_proba`, and `(*dec).skip_p`.
/// - `*br` must hold valid internal bit-reader state (as initialized and maintained by
///   `vp8_init_bit_reader` and `vp8_get*`) whose buffer pointers (`buf`, `buf_end`, `buf_max`)
///   refer to a live, readable byte buffer for the duration of the call.
/// - `*br` must be disjoint from `(*dec).proba`, `(*dec).use_skip_proba`, and `(*dec).skip_p`;
///   `br` may alias `&raw mut (*dec).br` because `vp8_parse_proba` only accesses `proba`,
///   `use_skip_proba`, and `skip_p` on `dec` via disjoint field accesses.
#[allow(unsafe_code)]
pub unsafe fn vp8_parse_proba(br: *mut VP8BitReader, dec: *mut VP8Decoder) {
    if br.is_null() || dec.is_null() {
        return;
    }
    {
        // SAFETY: `dec` is non-null (checked above), aligned, and by `# Safety`
        // `(*dec).proba.bands` is initialized and disjoint from `br`. This mutable borrow ends at
        // the end of the block before `bands_ptr` is populated from raw pointers.
        let bands = unsafe { &mut *(&raw mut (*dec).proba.bands) };
        for ((band_dsts, update_bands), default_bands) in
            bands.iter_mut().zip(COEFFS_UPDATE_PROBA.iter()).zip(COEFFS_PROBA0.iter())
        {
            for ((band_dst, update_ctxs), default_ctxs) in
                band_dsts.iter_mut().zip(update_bands.iter()).zip(default_bands.iter())
            {
                for ((ctx_dst, update_probs), default_probs) in
                    band_dst.probas.iter_mut().zip(update_ctxs.iter()).zip(default_ctxs.iter())
                {
                    for ((dst, &update_prob), &default_prob) in
                        ctx_dst.iter_mut().zip(update_probs.iter()).zip(default_probs.iter())
                    {
                        // SAFETY: `br` is a valid `*mut VP8BitReader` per `# Safety`, and
                        // `"global-header"` is a `'static` NUL-terminated string literal.
                        let updated = unsafe {
                            vp8_get_bit(br, update_prob as c_int, c"global-header".as_ptr())
                        } != 0;
                        *dst = if updated {
                            // SAFETY: `vp8_get_value` is a safe `fn` that dereferences `br`; `br`
                            // satisfies `vp8_parse_proba`'s `# Safety` contract and
                            // `"global-header"` is a `'static` NUL-terminated string literal.
                            vp8_get_value(br, 8, c"global-header".as_ptr()) as u8
                        } else {
                            default_prob
                        };
                    }
                }
            }
        }
    }
    // SAFETY: `dec` is non-null and aligned, and no `&mut` borrow of `(*dec).proba` is live.
    // Projecting directly from `dec` preserves `dec`'s raw provenance across subsequent
    // `&mut *dec` reborrows in `vp8_init_frame`.
    let bands_base: *const [VP8BandProbas; NUM_BANDS as usize] =
        unsafe { (&raw const (*dec).proba.bands).cast() };
    // SAFETY: `dec` is non-null and aligned, and `(*dec).proba.bands_ptr` is writable and
    // disjoint from `(*dec).proba.bands`.
    let bands_ptr_base: *mut [*const VP8BandProbas; 16 + 1] =
        unsafe { (&raw mut (*dec).proba.bands_ptr).cast() };
    for t in 0..NUM_TYPES as usize {
        // SAFETY: `t < NUM_TYPES`, so `.add(t)` stays within `bands` and `bands_ptr`.
        let type_bands: *const VP8BandProbas = unsafe { bands_base.add(t).cast() };
        // SAFETY: `t < NUM_TYPES`, so `.add(t)` stays within `bands_ptr`.
        let type_ptrs: *mut *const VP8BandProbas = unsafe { bands_ptr_base.add(t).cast() };
        for (b, &band_idx) in BANDS.iter().enumerate() {
            // SAFETY: `band_idx < NUM_BANDS` (`0..=7`) and `b < 17`, so `.add(...)` stays within
            // the inner arrays of `bands` and `bands_ptr`.
            unsafe {
                type_ptrs.add(b).write(type_bands.add(band_idx as usize));
            }
        }
    }
    // SAFETY: `vp8_get` is a safe `fn` that dereferences `br`; `br` satisfies
    // `vp8_parse_proba`'s `# Safety` contract and `"global-header"` is a `'static` NUL-terminated
    // string literal.
    let use_skip = vp8_get(br, c"global-header".as_ptr()) != 0;
    // SAFETY: `dec` is non-null, aligned, and `(*dec).use_skip_proba` is writable and disjoint
    // from `br` per `# Safety`.
    unsafe { *(&raw mut (*dec).use_skip_proba) = use_skip };
    if use_skip {
        // SAFETY: `vp8_get_value` is a safe `fn` that dereferences `br`; `br` satisfies
        // `vp8_parse_proba`'s `# Safety` contract and `"global-header"` is a `'static`
        // NUL-terminated string literal.
        let skip_val = vp8_get_value(br, 8, c"global-header".as_ptr()) as u8;
        // SAFETY: `dec` is non-null, aligned, and `(*dec).skip_p` is writable and disjoint from
        // `br` per `# Safety`.
        unsafe { *(&raw mut (*dec).skip_p) = skip_val };
    }
}

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::{decode_intra4_mode, parse_intra_mode, BANDS, COEFFS_PROBA0};
    use crate::dec::{
        vp8_delete, vp8_init_frame, vp8_init_io_internal, vp8_new, vp8_parse_intra_mode_row,
        vp8_parse_proba, vp8_reset_proba, VP8BandProbas, VP8Decoder, VP8Io, VP8Proba, B_DC_PRED,
        B_HD_PRED, B_HE_PRED, B_HU_PRED, B_LD_PRED, B_RD_PRED, B_TM_PRED, B_VE_PRED, B_VL_PRED,
        B_VR_PRED, DC_PRED, H_PRED, MB_FEATURE_TREE_PROBS, NUM_BMODES, NUM_CTX, NUM_PROBAS,
        NUM_TYPES, TM_PRED, V_PRED,
    };
    use crate::dsp::VP8DspInit;
    use crate::utils::{vp8_init_bit_reader, VP8BitReader};
    use crate::webp::decode::WEBP_DECODER_ABI_VERSION;
    use googletest::prelude::*;
    use libc::c_int;
    use std::ffi::CStr;
    use std::ptr;


    #[gtest]
    fn test_vp8_reset_proba() {
        let mut proba = VP8Proba {
            segments: [0; MB_FEATURE_TREE_PROBS as usize],
            bands: std::array::from_fn(|_| {
                std::array::from_fn(|_| VP8BandProbas {
                    probas: [[0; NUM_PROBAS as usize]; NUM_CTX as usize],
                })
            }),
            bands_ptr: [[ptr::null(); 16 + 1]; NUM_TYPES as usize],
        };
        proba.bands[0][0].probas[0][0] = 42;

        vp8_reset_proba(&mut proba);

        expect_eq!(proba.segments, [255; MB_FEATURE_TREE_PROBS as usize]);
        expect_eq!(proba.bands[0][0].probas[0][0], 42);
    }

    #[gtest]
    fn test_decode_intra4_mode_generic_matches_hardcoded() {
        let prob: [u8; NUM_BMODES as usize - 1] = std::array::from_fn(|i| 10 + (i as u8) * 20);
        let paths: &[(&[c_int], &[usize], u8)] = &[
            (&[0], &[0], B_DC_PRED as u8),
            (&[1, 0], &[0, 1], B_TM_PRED as u8),
            (&[1, 1, 0], &[0, 1, 2], B_VE_PRED as u8),
            (&[1, 1, 1, 0, 0], &[0, 1, 2, 3, 4], B_HE_PRED as u8),
            (&[1, 1, 1, 0, 1, 0], &[0, 1, 2, 3, 4, 5], B_RD_PRED as u8),
            (&[1, 1, 1, 0, 1, 1], &[0, 1, 2, 3, 4, 5], B_VR_PRED as u8),
            (&[1, 1, 1, 1, 0], &[0, 1, 2, 3, 6], B_LD_PRED as u8),
            (&[1, 1, 1, 1, 1, 0], &[0, 1, 2, 3, 6, 7], B_VL_PRED as u8),
            (&[1, 1, 1, 1, 1, 1, 0], &[0, 1, 2, 3, 6, 7, 8], B_HD_PRED as u8),
            (&[1, 1, 1, 1, 1, 1, 1], &[0, 1, 2, 3, 6, 7, 8], B_HU_PRED as u8),
        ];

        for &(bits, expected_indices, expected_mode) in paths {
            let expected_probs: Vec<u8> = expected_indices.iter().map(|&idx| prob[idx]).collect();

            let mut gen_iter = bits.iter().copied();
            let mut gen_probs = Vec::new();
            let mut gen_read = |p: u8, _: &'static CStr| {
                gen_probs.push(p);
                gen_iter.next().unwrap_or(0)
            };
            let generic_mode = decode_intra4_mode::<true>(&prob, &mut gen_read);

            let mut hard_iter = bits.iter().copied();
            let mut hard_probs = Vec::new();
            let mut hard_read = |p: u8, _: &'static CStr| {
                hard_probs.push(p);
                hard_iter.next().unwrap_or(0)
            };
            let hardcoded_mode = decode_intra4_mode::<false>(&prob, &mut hard_read);

            expect_eq!(generic_mode, expected_mode);
            expect_eq!(hardcoded_mode, expected_mode);
            expect_eq!(gen_probs, expected_probs);
            expect_eq!(hard_probs, expected_probs);
            expect_eq!(gen_iter.next(), None);
            expect_eq!(hard_iter.next(), None);
        }
    }

    #[gtest]
    fn test_parse_intra_mode_i16x16_updates_context_and_segment() {
        // segment: [1, 1] -> 3, skip: 1, block-size: 1 (is_i4x4 = 0),
        // ymode: [1, 1] -> TM_PRED, uvmode: [1, 0] -> V_PRED.
        let bits = [1, 1, 1, 1, 1, 1, 1, 0];
        let mut iter = bits.iter().copied();
        let mut read_bit = |_: u8, _: &'static CStr| iter.next().unwrap_or(0);

        let mut top = [9u8; 4];
        let mut left = [8u8; 4];
        let segment_probas = [100, 110, 120];

        let parsed =
            parse_intra_mode(&mut read_bit, &mut top, &mut left, true, &segment_probas, Some(200));

        expect_eq!(parsed.segment, 3);
        expect_eq!(parsed.skip, Some(1));
        expect_eq!(parsed.is_i4x4, 0);
        expect_eq!(parsed.imodes[0], TM_PRED as u8);
        expect_eq!(top, [TM_PRED as u8; 4]);
        expect_eq!(left, [TM_PRED as u8; 4]);
        expect_eq!(parsed.uvmode, V_PRED as u8);
        expect_eq!(iter.next(), None);
    }

    #[gtest]
    fn test_parse_intra_mode_i4x4_updates_rows_top_and_left() {
        // update_map=false, skip_proba=None, block-size=0 (is_i4x4=1),
        // 16 subblocks: alternate [0] (B_DC_PRED) and [1, 0] (B_TM_PRED),
        // uvmode: [1, 1, 0] -> H_PRED (and check DC_PRED/TM_PRED branches separately).
        let mut bits = vec![0]; // is_i4x4 = 1
        let expected_modes = [B_DC_PRED as u8, B_TM_PRED as u8, B_VE_PRED as u8, B_HE_PRED as u8];
        // Row 0..3 each decode 4 modes: DC, TM, VE, HE
        for _ in 0..4 {
            bits.extend_from_slice(&[0]); // B_DC_PRED
            bits.extend_from_slice(&[1, 0]); // B_TM_PRED
            bits.extend_from_slice(&[1, 1, 0]); // B_VE_PRED
            bits.extend_from_slice(&[1, 1, 1, 0, 0]); // B_HE_PRED
        }
        bits.extend_from_slice(&[1, 1, 0]); // uvmode: H_PRED

        let mut iter = bits.iter().copied();
        let mut read_bit = |_: u8, _: &'static CStr| iter.next().unwrap_or(0);

        let mut top = [B_DC_PRED as u8; 4];
        let mut left = [B_DC_PRED as u8; 4];

        let parsed = parse_intra_mode(&mut read_bit, &mut top, &mut left, false, &[0; 3], None);

        expect_eq!(parsed.segment, 0);
        expect_eq!(parsed.skip, None);
        expect_eq!(parsed.is_i4x4, 1);
        for row in parsed.imodes.chunks_exact(4) {
            expect_eq!(row, expected_modes);
        }
        expect_eq!(top, expected_modes);
        expect_eq!(left, [B_HE_PRED as u8; 4]);
        expect_eq!(parsed.uvmode, H_PRED as u8);
        expect_eq!(iter.next(), None);
    }

    #[gtest]
    fn test_parse_intra_mode_uv_and_16x16_variants() {
        // Test DC_PRED + uvmode DC_PRED and H_PRED + uvmode TM_PRED.
        let bits = [1, 0, 0, 0, 0]; // is_i4x4=0, ymode=[0, 0]->DC_PRED, uvmode=[0]->DC_PRED
        let mut iter = bits.iter().copied();
        let mut read_bit = |_: u8, _: &'static CStr| iter.next().unwrap_or(0);
        let mut top = [0u8; 4];
        let mut left = [0u8; 4];
        let parsed = parse_intra_mode(&mut read_bit, &mut top, &mut left, false, &[0; 3], None);
        expect_eq!(parsed.imodes[0], DC_PRED as u8);
        expect_eq!(parsed.uvmode, DC_PRED as u8);

        let bits2 = [1, 1, 0, 1, 1, 1]; // is_i4x4=0, ymode=[1, 0]->H_PRED, uvmode=[1, 1, 1]->TM_PRED
        let mut iter2 = bits2.iter().copied();
        let mut read_bit2 = |_: u8, _: &'static CStr| iter2.next().unwrap_or(0);
        let parsed2 = parse_intra_mode(&mut read_bit2, &mut top, &mut left, false, &[0; 3], None);
        expect_eq!(parsed2.imodes[0], H_PRED as u8);
        expect_eq!(parsed2.uvmode, TM_PRED as u8);
    }

    struct TestDecoder(*mut VP8Decoder);

    impl Drop for TestDecoder {
        #[allow(unsafe_code)]
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was allocated by `vp8_new()` and has not been freed yet.
                unsafe { vp8_delete(self.0) };
            }
        }
    }

    #[allow(unsafe_code)]
    fn create_initialized_decoder(mb_w: c_int, mb_h: c_int) -> Result<TestDecoder> {
        {
            let _lock = crate::CPU_TEST_LOCK.lock().expect("CPU_TEST_LOCK poisoned");
            VP8DspInit();
        }
        // SAFETY: `vp8_new` allocates and initializes a `VP8Decoder` or returns null on OOM.
        let raw_dec = unsafe { vp8_new() };
        let dec = TestDecoder(raw_dec);
        verify_false!(dec.0.is_null())?;
        // SAFETY: `VP8Io` is a `#[repr(C)]` FFI struct whose zeroed representation is valid for
        // `vp8_init_io_internal`.
        let mut io: VP8Io = unsafe { std::mem::zeroed() };
        // SAFETY: `io` points to a valid `VP8Io` struct for initialization.
        let io_res = unsafe { vp8_init_io_internal(&mut io, WEBP_DECODER_ABI_VERSION) };
        verify_eq!(io_res, 1)?;
        // SAFETY: `dec.0` is non-null (verified above) and exclusively owned here.
        let dec_ref = unsafe { &mut *dec.0 };
        dec_ref.mb_w = mb_w;
        dec_ref.mb_h = mb_h;
        // SAFETY: `dec.0` and `io` point to valid initialized structs.
        let frame_res = unsafe { vp8_init_frame(dec.0, &mut io) };
        verify_eq!(frame_res, 1)?;
        Ok(dec)
    }

    #[allow(unsafe_code)]
    #[gtest]
    fn test_vp8_parse_intra_mode_row_simple() -> Result<()> {
        let dec = create_initialized_decoder(1, 1)?;
        // SAFETY: `VP8BitReader` is `#[repr(C)]` and zeroed storage is valid before init.
        let mut br: VP8BitReader = unsafe { std::mem::zeroed() };
        let data: [u8; 20] = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13,
        ];
        // SAFETY: `br` and `data` are valid and live for this initialization.
        verify_eq!(unsafe { vp8_init_bit_reader(&mut br, data.as_ptr(), data.len()) }, 1)?;
        // SAFETY: `dec.0` is valid and exclusively owned here.
        let dec_ref = unsafe { &mut *dec.0 };
        dec_ref.segment_hdr.update_map = false;
        dec_ref.use_skip_proba = false;

        // SAFETY: `br` and `dec.0` satisfy all preconditions of `vp8_parse_intra_mode_row`.
        let res = unsafe { vp8_parse_intra_mode_row(&mut br, dec.0) };
        expect_ne!(res, 0);
        Ok(())
    }

    #[allow(unsafe_code)]
    #[gtest]
    fn test_vp8_parse_intra_mode_row_guards_and_aliased_br() -> Result<()> {
        let dec = create_initialized_decoder(2, 1)?;
        // SAFETY: `VP8BitReader` is `#[repr(C)]` and zeroed storage is valid.
        let mut br: VP8BitReader = unsafe { std::mem::zeroed() };
        // Null pointers fail closed with `0`.
        // SAFETY: Null pointers are explicitly accepted and return `0`.
        expect_eq!(unsafe { vp8_parse_intra_mode_row(ptr::null_mut(), dec.0) }, 0);
        // SAFETY: Null pointers are explicitly accepted and return `0`.
        expect_eq!(unsafe { vp8_parse_intra_mode_row(&mut br, ptr::null_mut()) }, 0);

        // Real decoder callers pass `&raw mut (*dec).br` alongside `dec`; test non-EOF and EOF.
        let data = [0x00u8; 32];
        // SAFETY: `dec.0` is valid and `(&raw mut (*dec.0).br)` is valid and disjoint from `data`.
        let br_ptr = unsafe { &raw mut (*dec.0).br };
        // SAFETY: `br_ptr` and `data` are valid and live for this initialization.
        verify_eq!(unsafe { vp8_init_bit_reader(br_ptr, data.as_ptr(), data.len()) }, 1)?;
        // SAFETY: `br_ptr` aliases `&raw mut (*dec.0).br` per the function's `# Safety` contract.
        let ok_res = unsafe { vp8_parse_intra_mode_row(br_ptr, dec.0) };
        expect_eq!(ok_res, 1);

        let tiny = [0x00u8; 1];
        // SAFETY: `br_ptr` and `tiny` are valid and live for this initialization.
        verify_eq!(unsafe { vp8_init_bit_reader(br_ptr, tiny.as_ptr(), tiny.len()) }, 1)?;
        // SAFETY: `br_ptr` is valid and exclusively owned here; force EOF on the next bit read.
        let br_mut = unsafe { &mut *br_ptr };
        br_mut.buf = br_mut.buf_end;
        br_mut.bits = -1;
        // SAFETY: `br_ptr` aliases `&raw mut (*dec.0).br` and `dec.0` has valid `mb_w = 2` buffers.
        let eof_res = unsafe { vp8_parse_intra_mode_row(br_ptr, dec.0) };
        expect_eq!(eof_res, 0);
        Ok(())
    }

    #[allow(unsafe_code)]
    #[gtest]
    fn test_vp8_parse_proba_no_skip() -> Result<()> {
        let dec = create_initialized_decoder(1, 1)?;
        // SAFETY: `VP8BitReader` is `#[repr(C)]` and zeroed storage is valid before init.
        let mut br: VP8BitReader = unsafe { std::mem::zeroed() };
        // This data is just a placeholder to initialize the bit reader.
        // The actual probabilities will be read from the stream.
        let data: [u8; 1024] = [0; 1024];
        // SAFETY: `br` and `data` are valid and live for this initialization.
        verify_eq!(unsafe { vp8_init_bit_reader(&mut br, data.as_ptr(), data.len()) }, 1)?;

        // SAFETY: `dec.0` is valid and exclusively owned here.
        let dec_ref = unsafe { &mut *dec.0 };
        dec_ref.use_skip_proba = true;
        // SAFETY: `br` and `dec.0` satisfy all preconditions of `vp8_parse_proba`.
        unsafe { vp8_parse_proba(&mut br, dec.0) };

        // SAFETY: `dec.0` is valid and no live mutable reference aliases `(*dec.0)`.
        let proba = unsafe { &*(&raw const (*dec.0).proba) };
        // SAFETY: `dec.0` is valid and no live mutable reference aliases `use_skip_proba`.
        expect_false!(unsafe { *(&raw const (*dec.0).use_skip_proba) });
        for ((band_ptrs, band_arr), default_bands) in
            proba.bands_ptr.iter().zip(proba.bands.iter()).zip(COEFFS_PROBA0.iter())
        {
            for (&band_ptr, &band_idx) in band_ptrs.iter().zip(BANDS.iter()) {
                let expected_ptr: *const VP8BandProbas = &raw const band_arr[band_idx as usize];
                expect_eq!(band_ptr, expected_ptr);
            }
            for (band, default_ctxs) in band_arr.iter().zip(default_bands.iter()) {
                expect_eq!(band.probas, *default_ctxs);
            }
        }
        Ok(())
    }

    #[allow(unsafe_code)]
    #[gtest]
    fn test_vp8_parse_proba_with_skip_and_null_guards() -> Result<()> {
        let dec = create_initialized_decoder(1, 1)?;
        // SAFETY: `VP8BitReader` is `#[repr(C)]` and zeroed storage is valid before init.
        let mut br: VP8BitReader = unsafe { std::mem::zeroed() };
        // Null pointers return without UB.
        // SAFETY: Null pointers are explicitly handled by early return.
        unsafe { vp8_parse_proba(ptr::null_mut(), dec.0) };
        // SAFETY: Null pointers are explicitly handled by early return.
        unsafe { vp8_parse_proba(&mut br, ptr::null_mut()) };

        // All-ones (except first byte != 0xff for vp8_init_bit_reader) updates probabilities and
        // sets `use_skip_proba = true` and `skip_p`.
        let mut data = [0xffu8; 2048];
        data[0] = 0xfe;
        // SAFETY: `br` and `data` are valid and live for this initialization.
        verify_eq!(unsafe { vp8_init_bit_reader(&mut br, data.as_ptr(), data.len()) }, 1)?;
        // SAFETY: `br` and `dec.0` satisfy all preconditions of `vp8_parse_proba`.
        unsafe { vp8_parse_proba(&mut br, dec.0) };
        // SAFETY: `dec.0` is valid and no live mutable reference aliases `use_skip_proba`.
        expect_true!(unsafe { *(&raw const (*dec.0).use_skip_proba) });
        // SAFETY: `dec.0` is valid and no live mutable reference aliases `skip_p`.
        expect_eq!(unsafe { *(&raw const (*dec.0).skip_p) }, 255);
        Ok(())
    }

    // Regression test specifically for Miri under Stacked Borrows: normal builds (and Tree
    // Borrows) pass even on the pre-fix code because stored addresses match, whereas Stacked
    // Borrows catches `&mut *dec` reborrows invalidating `bands_ptr` provenance.
    #[allow(unsafe_code)]
    #[gtest]
    fn test_vp8_parse_proba_pointers_remain_valid_after_vp8_init_frame() -> Result<()> {
        let dec = create_initialized_decoder(1, 1)?;
        // SAFETY: `VP8BitReader` is `#[repr(C)]` and zeroed storage is valid before init.
        let mut br: VP8BitReader = unsafe { std::mem::zeroed() };
        let data = [0x00u8; 1024];
        // SAFETY: `br` and `data` are valid and live for this initialization.
        verify_eq!(unsafe { vp8_init_bit_reader(&mut br, data.as_ptr(), data.len()) }, 1)?;
        // SAFETY: `br` and `dec.0` satisfy all preconditions of `vp8_parse_proba`.
        unsafe { vp8_parse_proba(&mut br, dec.0) };

        // Mimic `vp8_get_headers` -> `vp8_init_frame`, which creates `&mut *dec` over `VP8Decoder`.
        // SAFETY: `VP8Io` is `#[repr(C)]` and zeroed storage is valid for `vp8_init_io_internal`.
        let mut io: VP8Io = unsafe { std::mem::zeroed() };
        // SAFETY: `io` points to a valid `VP8Io` struct.
        verify_eq!(unsafe { vp8_init_io_internal(&mut io, WEBP_DECODER_ABI_VERSION) }, 1)?;
        // SAFETY: `dec.0` and `io` point to valid initialized structs.
        verify_eq!(unsafe { vp8_init_frame(dec.0, &mut io) }, 1)?;

        for (t, default_bands) in COEFFS_PROBA0.iter().enumerate() {
            for (b, &band_idx) in BANDS.iter().enumerate() {
                // SAFETY: `dec.0` is valid, `t < NUM_TYPES`, `b < 17`, and `bands_ptr[t][b]`
                // retains raw provenance from `dec.0` across `vp8_init_frame`.
                let band_ptr = unsafe { *(&raw const (*dec.0).proba.bands_ptr[t][b]) };
                // SAFETY: `band_ptr` points to `(*dec.0).proba.bands[t][band_idx]` with valid
                // raw provenance.
                let probas = unsafe { (*band_ptr).probas };
                expect_eq!(probas, default_bands[band_idx as usize]);
            }
        }
        Ok(())
    }
}
