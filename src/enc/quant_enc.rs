// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//!   Quantization

use crate::dec::{NUM_BMODES, NUM_MB_SEGMENTS, NUM_PRED_MODES};
use crate::dsp::{
    is_flat, is_flat_source_16, vp8_dec_dsp, VP8Copy16x8, VP8Copy4x4, VP8EncPredChroma8,
    VP8EncPredLuma16, VP8EncPredLuma4, VP8EncQuantize2Blocks, VP8EncQuantizeBlock,
    VP8EncQuantizeBlockWHT, VP8FTransform, VP8FTransform2, VP8FTransformWHT, VP8ITransform,
    VP8SSE16x16, VP8SSE16x8, VP8SSE4x4, VP8TDisto16x16, VP8TDisto4x4, BPS, VP8_ENC_BANDS,
    VP8_LEVEL_FIXED_COSTS,
};
use crate::enc::vp8i_enc::{
    bias, quantdiv, ScoreT, VP8EncIterator, VP8Encoder, VP8ModeScore, C8DC8, C8HE8, C8TM8, C8VE8,
    I16DC16, I16HE16, I16TM16, I16VE16, I4DC4, I4HD4, I4HE4, I4HU4, I4LD4, I4RD4, I4TM4, I4TMP,
    I4VE4, I4VL4, I4VR4, MAX_COST, MAX_VARIABLE_LEVEL, QFIX,
};
use crate::enc::{
    vp8_bit_cost, vp8_filter_strength_from_delta, vp8_get_cost_luma16, vp8_get_cost_luma4,
    vp8_get_cost_uv, vp8_iterator_nz_to_bytes, vp8_iterator_rotate_i4, vp8_iterator_start_i4,
    vp8_level_cost, vp8_set_intra16_mode, vp8_set_intra4_mode, vp8_set_intra_uv_mode, vp8_set_skip,
    VP8FixedCostsI16, VP8FixedCostsI4, VP8FixedCostsUV, VP8MBInfoSize, VP8Matrix, VP8RDLevel,
    VP8SegmentInfo, MAX_LEVEL, U_OFF_ENC, Y_OFF_ENC,
};
use libc::{c_double, c_float, c_int, memcpy, memset};
use std::cmp;
use std::mem;
use std::ptr;

const DO_TRELLIS_I4: bool = true;
/// Not a huge gain, but ok at low bitrate.
const DO_TRELLIS_I16: bool = true;
/// Disable trellis for UV. Risky. Not worth.
const DO_TRELLIS_UV: bool = false;
const USE_TDISTO: bool = true;

/// Neutral value for susceptibility
const MID_ALPHA: c_int = 64;
/// Lowest usable value for susceptibility
const MIN_ALPHA: c_int = 30;
/// Higher meaningful value for susceptibility
const MAX_ALPHA: c_int = 100;

/// Scaling constant between the sns value and the QP
/// power-law modulation. Must be strictly less than 1.
const SNS_TO_DQ: c_double = 0.9;

/// Number of non-zero coeffs below which we consider the block very flat
/// (and apply a penalty to complex predictions)
/// I16 mode (special case)
const FLATNESS_LIMIT_I16: c_int = 0;
/// I4 mode
const FLATNESS_LIMIT_I4: c_int = 3;
/// UV mode
const FLATNESS_LIMIT_UV: c_int = 2;
/// Roughly ~1bit per block
const FLATNESS_PENALTY: c_int = 140;

#[inline(always)]
fn mult_8b(a: c_int, b: c_int) -> c_int {
    (a * b + 128) >> 8
}

/// Distortion multiplier (equivalent of lambda)
const RD_DISTO_MULT: c_int = 256;

const ZIGZAG: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

const DC_TABLE: [u8; 128] = [
    4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13, 14, 15, 16, 17, 17, 18, 19, 20, 20, 21, 21, 22, 22, 23,
    23, 24, 25, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 37, 38, 39, 40, 41, 42, 43, 44,
    45, 46, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67,
    68, 69, 70, 71, 72, 73, 74, 75, 76, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 91,
    93, 95, 96, 98, 100, 101, 102, 104, 106, 108, 110, 112, 114, 116, 118, 122, 124, 126, 128, 130,
    132, 134, 136, 138, 140, 143, 145, 148, 151, 154, 157,
];

const AC_TABLE: [u16; 128] = [
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
    29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52,
    53, 54, 55, 56, 57, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94,
    96, 98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 119, 122, 125, 128, 131, 134, 137, 140,
    143, 146, 149, 152, 155, 158, 161, 164, 167, 170, 173, 177, 181, 185, 189, 193, 197, 201, 205,
    209, 213, 217, 221, 225, 229, 234, 239, 245, 249, 254, 259, 264, 269, 274, 279, 284,
];

const AC_TABLE_2: [u16; 128] = [
    8, 8, 9, 10, 12, 13, 15, 17, 18, 20, 21, 23, 24, 26, 27, 29, 31, 32, 34, 35, 37, 38, 40, 41,
    43, 44, 46, 48, 49, 51, 52, 54, 55, 57, 58, 60, 62, 63, 65, 66, 68, 69, 71, 72, 74, 75, 77, 79,
    80, 82, 83, 85, 86, 88, 89, 93, 96, 99, 102, 105, 108, 111, 114, 117, 120, 124, 127, 130, 133,
    136, 139, 142, 145, 148, 151, 155, 158, 161, 164, 167, 170, 173, 176, 179, 184, 189, 193, 198,
    203, 207, 212, 217, 221, 226, 230, 235, 240, 244, 249, 254, 258, 263, 268, 274, 280, 286, 292,
    299, 305, 311, 317, 323, 330, 336, 342, 348, 354, 362, 370, 379, 385, 393, 401, 409, 416, 424,
    432, 440,
];

/// [luma-ac,luma-dc,chroma][dc,ac]
const BIAS_MATRICES: [[u8; 2]; 3] = [[96, 110], [96, 108], [110, 115]];

// Sharpening by (slightly) raising the hi-frequency coeffs.
// Hack-ish but helpful for mid-bitrate range. Use with care.
/// Number of descaling bits for sharpening bias.
const SHARPEN_BITS: usize = 11;
const FREQ_SHARPENING: [u8; 16] = [0, 30, 60, 90, 30, 60, 90, 90, 60, 90, 90, 90, 90, 90, 90, 90];

//------------------------------------------------------------------------------
// Initialize quantization parameters in VP8Matrix

/// Returns the average quantizer
fn expand_matrix(m: &mut VP8Matrix, type_: c_int) -> c_int {
    for i in 0..2 {
        let is_ac_coeff = if i > 0 { 1 } else { 0 };
        let b = BIAS_MATRICES[type_ as usize][is_ac_coeff];
        m.iq[i] = ((1 << QFIX) / m.q[i] as u32) as u16;
        m.bias[i] = bias(b as usize) as u32;
        // zthresh is the exact value such that QUANTDIV(coeff, i_q, b) is:
        //   * zero if coeff <= zthresh
        //   * non-zero if coeff > zthresh
        m.zthresh[i] = ((1 << QFIX) - 1 - m.bias[i]) / m.iq[i] as u32;
    }
    for i in 2..16 {
        m.q[i] = m.q[1];
        m.iq[i] = m.iq[1];
        m.bias[i] = m.bias[1];
        m.zthresh[i] = m.zthresh[1];
    }
    let mut sum: c_int = 0;
    for i in 0..16 {
        if type_ == 0 {
            // we only use sharpening for AC luma coeffs
            m.sharpen[i] = ((FREQ_SHARPENING[i] as u32 * m.q[i] as u32) >> SHARPEN_BITS) as u16;
        } else {
            m.sharpen[i] = 0;
        }
        sum += m.q[i] as c_int;
    }
    (sum + 8) >> 4
}

fn check_lambda_value(v: &mut c_int) {
    if *v < 1 {
        *v = 1
    }
}

fn setup_matrices(enc: *mut VP8Encoder) {
    unsafe {
        let tlambda_scale = if (*enc).method >= 4 { (*(*enc).config).sns_strength } else { 0 };
        let num_segments = (*enc).segment_hdr.num_segments as usize;
        for i in 0..num_segments {
            let m = &mut (*enc).dqm[i];
            let q = (*m).quant;
            (*m).y1.q[0] = DC_TABLE[(q + (*enc).dq_y1_dc).clamp(0, 127) as usize] as u16;
            (*m).y1.q[1] = AC_TABLE[q.clamp(0, 127) as usize];

            (*m).y2.q[0] = DC_TABLE[(q + (*enc).dq_y2_dc).clamp(0, 127) as usize] as u16 * 2;
            (*m).y2.q[1] = AC_TABLE_2[(q + (*enc).dq_y2_ac).clamp(0, 127) as usize];

            // The "117" is not a typo. The dequant_init function in the spec's
            // Reference Decoder Source Code
            // (http://tools.ietf.org/html/rfc6386#section-9.6 Page 145)
            // says to clamp the LHS value at 132, which is equal to
            // DC_TABLE[117].
            (*m).uv.q[0] = DC_TABLE[(q + (*enc).dq_uv_dc).clamp(0, 117) as usize] as u16;
            (*m).uv.q[1] = AC_TABLE[(q + (*enc).dq_uv_ac).clamp(0, 127) as usize];

            let q_i4 = expand_matrix(&mut (*m).y1, 0);
            let q_i16 = expand_matrix(&mut (*m).y2, 1);
            let q_uv = expand_matrix(&mut (*m).uv, 2);

            (*m).lambda_i4 = (3 * q_i4 * q_i4) >> 7;
            (*m).lambda_i16 = (3 * q_i16 * q_i16);
            (*m).lambda_uv = (3 * q_uv * q_uv) >> 6;
            (*m).lambda_mode = (1 * q_i4 * q_i4) >> 7;
            (*m).lambda_trellis_i4 = (7 * q_i4 * q_i4) >> 3;
            (*m).lambda_trellis_i16 = (q_i16 * q_i16) >> 2;
            (*m).lambda_trellis_uv = (q_uv * q_uv) << 1;
            (*m).tlambda = (tlambda_scale * q_i4) >> 5;

            // none of these constants should be < 1
            check_lambda_value(&mut (*m).lambda_i4);
            check_lambda_value(&mut (*m).lambda_i16);
            check_lambda_value(&mut (*m).lambda_uv);
            check_lambda_value(&mut (*m).lambda_mode);
            check_lambda_value(&mut (*m).lambda_trellis_i4);
            check_lambda_value(&mut (*m).lambda_trellis_i16);
            check_lambda_value(&mut (*m).lambda_trellis_uv);
            check_lambda_value(&mut (*m).tlambda);

            (*m).min_disto = 20 * (*m).y1.q[0] as i32; // quantization-aware min disto
            (*m).max_edge = 0;

            (*m).i4_penalty = 1000 * q_i4 as i64 * q_i4 as i64;
        }
    }
}

//------------------------------------------------------------------------------
// Initialize filtering parameters

/// Very small filter-strength values have close to no visual effect. So we can
/// save a little decoding-CPU by turning filtering off for these.
const FSTRENGTH_CUTOFF: c_int = 2;

fn setup_filter_strength(enc: *mut VP8Encoder) {
    // level0 is in [0..500]. Using '-f 50' as filter_strength is mid-filtering.
    unsafe {
        let level0 = 5 * (*(*enc).config).filter_strength;
        for i in 0..NUM_MB_SEGMENTS as usize {
            let m = &mut (*enc).dqm[i];
            // We focus on the quantization of AC coeffs.
            let qstep = (AC_TABLE[(*m).quant.clamp(0, 127) as usize] as c_int) >> 2;
            let base_strength = vp8_filter_strength_from_delta((*enc).filter_hdr.sharpness, qstep);
            // Segments with lower complexity ('beta') will be less filtered.
            let f = base_strength * level0 / (256 + (*m).beta) as c_int;
            (*m).fstrength = if f < FSTRENGTH_CUTOFF {
                0
            } else if f > 63 {
                63
            } else {
                f
            };
        }
        // We record the initial strength (mainly for the case of 1-segment only).
        (*enc).filter_hdr.level = (*enc).dqm[0].fstrength;
        (*enc).filter_hdr.simple = if (*(*enc).config).filter_type == 0 { 1 } else { 0 };
        (*enc).filter_hdr.sharpness = (*(*enc).config).filter_sharpness;
    }
}

// Note: if you change the values below, remember that the max range
// allowed by the syntax for DQ_UV is [-16,16].
const MIN_DQ_UV: c_int = -4;
const MAX_DQ_UV: c_int = 6;

/// We want to emulate jpeg-like behaviour where the expected "good" quality
/// is around q=75. Internally, our "good" middle is around c=50. So we
/// map accordingly using linear piece-wise function
fn quality_to_compression(c: c_double) -> c_double {
    let linear_c = if c < 0.75 { c * (2. / 3.) } else { 2. * c - 1. };
    // The file size roughly scales as pow(quantizer, 3.). Actually, the
    // exponent is somewhere between 2.8 and 3.2, but we're mostly interested
    // in the mid-quant range. So we scale the compressibility inversely to
    // this power-law: quant ~= compression ^ 1/3. This law holds well for
    // low quant. Finer modeling for high-quant would make use of kAcTable[]
    // more explicitly.
    linear_c.powf(1. / 3.)
}

fn quality_to_jpeg_compression(c: c_double, alpha: c_double) -> c_double {
    // We map the complexity 'alpha' and quality setting 'c' to a compression
    // exponent empirically matched to the compression curve of libjpeg6b.
    // On average, the WebP output size will be roughly similar to that of a
    // JPEG file compressed with same quality factor.
    const AMIN: c_double = 0.30;
    const AMAX: c_double = 0.85;
    const EXP_MIN: c_double = 0.4;
    const EXP_MAX: c_double = 0.9;
    const SLOPE: c_double = (EXP_MIN - EXP_MAX) / (AMAX - AMIN);
    // Linearly interpolate 'expn' from EXP_MIN to EXP_MAX
    // in the [AMIN, AMAX] range.
    let expn = if alpha > AMAX {
        EXP_MIN
    } else if alpha < AMIN {
        EXP_MAX
    } else {
        EXP_MAX + SLOPE * (alpha - AMIN)
    };
    c.powf(expn)
}

fn segments_are_equivalent(s1: &VP8SegmentInfo, s2: &VP8SegmentInfo) -> bool {
    s1.quant == s2.quant && s1.fstrength == s2.fstrength
}

fn simplify_segments(enc: *mut VP8Encoder) {
    unsafe {
        let mut map: [c_int; NUM_MB_SEGMENTS as usize] = [0, 1, 2, 3];
        // TODO: b/425837989 - We could probably skip this boundary check in Rust?
        // 'num_segments' is previously validated and <= NUM_MB_SEGMENTS, but an
        // explicit check is needed to avoid a spurious warning about 'i' exceeding
        // array bounds of 'dqm' with some compilers (noticed with gcc-4.9).
        let num_segments = if (*enc).segment_hdr.num_segments < NUM_MB_SEGMENTS as c_int {
            (*enc).segment_hdr.num_segments
        } else {
            NUM_MB_SEGMENTS as c_int
        };
        let mut num_final_segments = 1;
        for s1 in 1..num_segments {
            // find similar segments
            let segment1 = &(*enc).dqm[s1 as usize];
            let mut found = false;
            for s2 in 0..num_final_segments {
                let segment2 = &(*enc).dqm[s2 as usize];
                if segments_are_equivalent(segment1, segment2) {
                    found = true;
                    map[s1 as usize] = s2;
                    break;
                }
            }
            if !found {
                map[s1 as usize] = num_final_segments;
                if num_final_segments != s1 {
                    (*enc).dqm[num_final_segments as usize] = (*enc).dqm[s1 as usize].clone()
                }
                num_final_segments += 1;
            }
        }
        if num_final_segments < num_segments {
            // Remap
            for i in (0..((*enc).mb_w * (*enc).mb_h) as usize).rev() {
                (*(*enc).mb_info.add(i))
                    .set_segment(map[(*(*enc).mb_info.add(i)).segment() as usize] as VP8MBInfoSize);
            }
            (*enc).segment_hdr.num_segments = num_final_segments;
            // Replicate the trailing segment infos (it's mostly cosmetics)
            for i in num_final_segments..num_segments {
                (*enc).dqm[i as usize] = (*enc).dqm[(num_final_segments - 1) as usize].clone();
            }
        }
    }
}

/// Sets up segment's quantization values, 'base_quant' and filter strengths.
pub fn vp8_set_segment_params(enc: *mut VP8Encoder, quality: c_float) {
    unsafe {
        let num_segments = (*enc).segment_hdr.num_segments;
        let amp = SNS_TO_DQ * (*(*enc).config).sns_strength as c_double / 100. / 128.;
        let qual = (quality as c_double) / 100.;
        let c_base = if (*(*enc).config).emulate_jpeg_size != 0 {
            quality_to_jpeg_compression(qual, (*enc).alpha as c_double / 255.)
        } else {
            quality_to_compression(qual)
        };
        for i in 0..num_segments {
            // We modulate the base coefficient to accommodate for the quantization
            // susceptibility and allow denser segments to be quantized more.
            let expn = 1. - amp * (*enc).dqm[i as usize].alpha as c_double;
            let c = c_base.powf(expn);
            let q = (127. * (1. - c)) as c_int;
            debug_assert!(expn > 0.);
            (*enc).dqm[i as usize].quant = q.clamp(0, 127);
        }

        // purely indicative in the bitstream (except for the 1-segment case)
        (*enc).base_quant = (*enc).dqm[0].quant;

        // fill-in values for the unused segments (required by the syntax)
        for i in num_segments..NUM_MB_SEGMENTS as c_int {
            (*enc).dqm[i as usize].quant = (*enc).base_quant;
        }

        // uv_alpha is normally spread around ~60. The useful range is
        // typically ~30 (quite bad) to ~100 (ok to decimate UV more).
        // We map it to the safe maximal range of MAX/MIN_DQ_UV for dq_uv.
        let dq_uv_ac =
            ((*enc).uv_alpha - MID_ALPHA) * (MAX_DQ_UV - MIN_DQ_UV) / (MAX_ALPHA - MIN_ALPHA);
        // we rescale by the user-defined strength of adaptation
        let dq_uv_ac = dq_uv_ac * (*(*enc).config).sns_strength / 100;
        // and make it safe.
        let dq_uv_ac = dq_uv_ac.clamp(MIN_DQ_UV, MAX_DQ_UV);
        // We also boost the dc-uv-quant a little, based on sns-strength, since
        // U/V channels are quite more reactive to high quants (flat DC-blocks
        // tend to appear, and are unpleasant).
        let dq_uv_dc = -4 * (*(*enc).config).sns_strength / 100;
        let dq_uv_dc = dq_uv_dc.clamp(-15, 15); // 4bit-signed max allowed

        (*enc).dq_y1_dc = 0; // TODO(skal): dq-lum
        (*enc).dq_y2_dc = 0;
        (*enc).dq_y2_ac = 0;
        (*enc).dq_uv_dc = dq_uv_dc;
        (*enc).dq_uv_ac = dq_uv_ac;

        setup_filter_strength(enc); // initialize segments' filtering, eventually

        if num_segments > 1 {
            simplify_segments(enc);
        }
    }

    setup_matrices(enc); // finalize quantization matrices
}

//------------------------------------------------------------------------------
// Form the predictions in cache

/// Must be ordered using {DC_PRED, TM_PRED, V_PRED, H_PRED} as index
pub static VP8I16ModeOffsets: [u16; 4] =
    [I16DC16 as u16, I16TM16 as u16, I16VE16 as u16, I16HE16 as u16];
pub static VP8UVModeOffsets: [u16; 4] = [C8DC8 as u16, C8TM8 as u16, C8VE8 as u16, C8HE8 as u16];

/// Must be indexed using {B_DC_PRED -> B_HU_PRED} as index
pub static VP8I4ModeOffsets: [u16; NUM_BMODES as usize] = [
    I4DC4 as u16,
    I4TM4 as u16,
    I4VE4 as u16,
    I4HE4 as u16,
    I4RD4 as u16,
    I4VR4 as u16,
    I4LD4 as u16,
    I4VL4 as u16,
    I4HD4 as u16,
    I4HU4 as u16,
];

/// Form all the four Intra16x16 predictions in the 'yuv_p' cache
pub fn vp8_make_luma16_preds(it: *mut VP8EncIterator) {
    unsafe {
        let left = if (*it).x != 0 { (*it).y_left } else { ptr::null() };
        let top = if (*it).y != 0 { (*it).y_top } else { ptr::null() };
        VP8EncPredLuma16.expect("VP8EncPredLuma16 must be set")((*it).yuv_p, left, top);
    }
}

/// Form all the four Chroma8x8 predictions in the 'yuv_p' cache
pub fn vp8_make_chroma8_preds(it: *mut VP8EncIterator) {
    unsafe {
        let left = if (*it).x != 0 { (*it).u_left } else { ptr::null() };
        let top = if (*it).y != 0 { (*it).uv_top } else { ptr::null() };
        VP8EncPredChroma8.expect("VP8EncPredChroma8 must be set")((*it).yuv_p, left, top);
    }
}

/// Form all the ten Intra4x4 predictions in the 'yuv_p' cache
/// for the 4x4 block it->i4
fn make_intra_4_preds(it: *mut VP8EncIterator) {
    unsafe {
        VP8EncPredLuma4.expect("VP8EncPredLuma4 must be set")((*it).yuv_p, (*it).i4_top);
    }
}

//------------------------------------------------------------------------------
// Quantize

// Layout:
// +----+----+
// |YYYY|UUVV| 0
// |YYYY|UUVV| 4
// |YYYY|....| 8
// |YYYY|....| 12
// +----+----+

pub static VP8Scan: [u16; 16] = [
    // Luma
    0 + 0 * BPS as u16,
    4 + 0 * BPS as u16,
    8 + 0 * BPS as u16,
    12 + 0 * BPS as u16,
    0 + 4 * BPS as u16,
    4 + 4 * BPS as u16,
    8 + 4 * BPS as u16,
    12 + 4 * BPS as u16,
    0 + 8 * BPS as u16,
    4 + 8 * BPS as u16,
    8 + 8 * BPS as u16,
    12 + 8 * BPS as u16,
    0 + 12 * BPS as u16,
    4 + 12 * BPS as u16,
    8 + 12 * BPS as u16,
    12 + 12 * BPS as u16,
];

pub static VP8ScanUV: [u16; 4 + 4] = [
    0 + 0 * BPS as u16,
    4 + 0 * BPS as u16,
    0 + 4 * BPS as u16,
    4 + 4 * BPS as u16, // U
    8 + 0 * BPS as u16,
    12 + 0 * BPS as u16,
    8 + 4 * BPS as u16,
    12 + 4 * BPS as u16, // V
];

//------------------------------------------------------------------------------
// Distortion measurement

const WEIGHT_Y: [u16; 16] = [38, 32, 20, 9, 32, 28, 17, 7, 20, 17, 10, 4, 9, 7, 4, 2];

const WEIGHT_TRELLIS: [u16; 16] = if USE_TDISTO {
    [30, 27, 19, 11, 27, 24, 17, 10, 19, 17, 12, 8, 11, 10, 8, 6]
} else {
    [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16]
};

const WEIGHT_TRELLIS_ZZ: [u16; 16] = {
    let mut w = [0u16; 16];
    let mut i = 0;
    while i < 16 {
        w[i] = WEIGHT_TRELLIS[ZIGZAG[i] as usize];
        i += 1;
    }
    w
};

const INV_ZIGZAG: [u8; 16] = {
    let mut inv = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        inv[ZIGZAG[i] as usize] = i as u8;
        i += 1;
    }
    inv
};

const fn make_zigzag_last_table(offset: usize) -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut m = 1usize;
    while m < 256 {
        let mut max_idx = 0u8;
        let mut b = 0usize;
        while b < 8 {
            if (m & (1 << b)) != 0 {
                let idx = INV_ZIGZAG[offset + b];
                if idx > max_idx {
                    max_idx = idx;
                }
            }
            b += 1;
        }
        table[m] = if max_idx < 15 { max_idx + 1 } else { 15 };
        m += 1;
    }
    table
}

const ZIGZAG_LAST_LO: [u8; 256] = make_zigzag_last_table(0);
const ZIGZAG_LAST_HI: [u8; 256] = make_zigzag_last_table(8);

/// Init/Copy the common fields in score.
fn init_score(rd: *mut VP8ModeScore) {
    unsafe {
        (*rd).d = 0;
        (*rd).sd = 0;
        (*rd).r = 0;
        (*rd).h = 0;
        (*rd).nz = 0;
        (*rd).score = MAX_COST;
    }
}

fn copy_score(dst: *mut VP8ModeScore, src: *const VP8ModeScore) {
    unsafe {
        (*dst).d = (*src).d;
        (*dst).sd = (*src).sd;
        (*dst).r = (*src).r;
        (*dst).h = (*src).h;
        (*dst).nz = (*src).nz; // note that nz is not accumulated, but just copied.
        (*dst).score = (*src).score;
    }
}

fn add_score(dst: *mut VP8ModeScore, src: *const VP8ModeScore) {
    unsafe {
        (*dst).d += (*src).d;
        (*dst).sd += (*src).sd;
        (*dst).r += (*src).r;
        (*dst).h += (*src).h;
        (*dst).nz |= (*src).nz; // here, new nz bits are accumulated.
        (*dst).score += (*src).score;
    }
}

//------------------------------------------------------------------------------
// Performs trellis-optimized quantization.

/// Trellis node
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Node {
    prev: i8,   // best previous node
    sign: i8,   // sign of coeff_i
    level: i16, // level
}

/// Score state
#[repr(C)]
#[derive(Debug, Default)]
pub struct ScoreState {
    pub score: ScoreT,   // partial RD score
    pub costs: *mut u16, // shortcut to cost tables
}

// If a coefficient was quantized to a value Q (using a neutral bias),
// we test all alternate possibilities between [Q-MIN_DELTA, Q+MAX_DELTA]
// We don't test negative values though.
/// How much lower level to try.
const MIN_DELTA: c_int = 0;
/// How much higher level to try.
const MAX_DELTA: c_int = 1;
const NUM_NODES: c_int = MIN_DELTA + 1 + MAX_DELTA;

#[inline(always)]
fn set_rd_score(lambda: c_int, rd: *mut VP8ModeScore) {
    unsafe {
        (*rd).score =
            ((*rd).r + (*rd).h) * lambda as ScoreT + RD_DISTO_MULT as ScoreT * ((*rd).d + (*rd).sd);
    }
}

/// Coefficient type.
#[derive(Debug)]
pub enum CoefficientType {
    TypeI16AC = 0,
    TypeI16DC = 1,
    TypeChromaA = 2,
    TypeI4AC = 3,
}

#[inline(always)]
fn trellis_quantize_block<
    const FIRST: usize,
    const SKIP_ZERO_CLEAR: bool,
    const COMPUTE_COST: bool,
>(
    enc: *const VP8Encoder,
    in_: *mut i16,
    out: *mut i16,
    ctx0: c_int,
    coeff_type: c_int,
    mtx: *const VP8Matrix,
    lambda: c_int,
) -> (c_int, c_int) {
    unsafe {
        let q0 = *(*mtx).q.get_unchecked(0) as c_int;
        let q1 = *(*mtx).q.get_unchecked(1) as c_int;
        let iq0 = *(*mtx).iq.get_unchecked(0) as u32;
        let iq1 = *(*mtx).iq.get_unchecked(1) as u32;
        let thresh_k = q1 >> 1;

        // Compute the position of the last interesting coefficient.
        // We only need to inspect up to last + 1 (inclusive).
        let mut last: usize = FIRST;
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            use std::arch::x86_64::{
                __m128i, _mm_cmpgt_epi16, _mm_cmplt_epi16, _mm_loadu_si128, _mm_movemask_epi8,
                _mm_or_si128, _mm_packs_epi16, _mm_set1_epi16,
            };
            let v0 = _mm_loadu_si128(in_.cast::<__m128i>());
            let v1 = _mm_loadu_si128(in_.add(8).cast::<__m128i>());
            let tk = _mm_set1_epi16(thresh_k as i16);
            let ntk = _mm_set1_epi16(-(thresh_k as i16));
            let m0 = _mm_or_si128(_mm_cmpgt_epi16(v0, tk), _mm_cmplt_epi16(v0, ntk));
            let m1 = _mm_or_si128(_mm_cmpgt_epi16(v1, tk), _mm_cmplt_epi16(v1, ntk));
            let mask = (_mm_movemask_epi8(_mm_packs_epi16(m0, m1)) as u32)
                & (if FIRST == 1 { 0xfffeu32 } else { 0xffffu32 });
            if mask != 0 {
                let lo = *ZIGZAG_LAST_LO.get_unchecked((mask & 0xff) as usize) as usize;
                let hi = *ZIGZAG_LAST_HI.get_unchecked((mask >> 8) as usize) as usize;
                last = if hi > lo { hi } else { lo };
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use std::arch::aarch64::{
                vandq_u8, vcgtq_s16, vcltq_s16, vdupq_n_s16, vld1q_s16, vld1q_u8, vmaxvq_u8,
                vorrq_u16, vreinterpretq_u8_u16, vuzp1q_u8,
            };
            const POS_F0: [u8; 16] = {
                let mut t = [0u8; 16];
                let mut j = 0;
                while j < 16 {
                    let idx = INV_ZIGZAG[j];
                    t[j] = if idx < 15 { idx + 1 } else { 15 };
                    j += 1;
                }
                t
            };
            const POS_F1: [u8; 16] = {
                let mut t = POS_F0;
                t[0] = 0;
                t
            };
            let v0 = vld1q_s16(in_);
            let v1 = vld1q_s16(in_.add(8));
            let tk = vdupq_n_s16(thresh_k as i16);
            let ntk = vdupq_n_s16(-(thresh_k as i16));
            let m0 = vorrq_u16(vcgtq_s16(v0, tk), vcltq_s16(v0, ntk));
            let m1 = vorrq_u16(vcgtq_s16(v1, tk), vcltq_s16(v1, ntk));
            let m8 = vuzp1q_u8(vreinterpretq_u8_u16(m0), vreinterpretq_u8_u16(m1));
            let pos_tbl = if FIRST == 1 { &POS_F1 } else { &POS_F0 };
            let mx = vmaxvq_u8(vandq_u8(m8, vld1q_u8(pos_tbl.as_ptr()))) as usize;
            if mx > FIRST {
                last = mx;
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            let thresh_2k = (thresh_k << 1) as u32;
            let mut idx_n: usize = 16;
            while idx_n > FIRST {
                idx_n -= 1;
                let j = *ZIGZAG.get_unchecked(idx_n) as usize;
                let v = *in_.add(j) as c_int;
                if (v.wrapping_add(thresh_k) as u32) > thresh_2k {
                    last = if idx_n < 15 { idx_n + 1 } else { 15 };
                    break;
                }
            }
        }

        // Fast exit for all-zero blocks where the only candidate position cannot
        // produce a non-zero level (raw_level0 == 0 && !m1_alive).
        if last == FIRST {
            let j0 = *ZIGZAG.get_unchecked(FIRST) as usize;
            let val0 = *in_.add(j0) as c_int;
            let abs0 = if val0 < 0 { val0.wrapping_neg() } else { val0 };
            let coeff0 = abs0.unchecked_add(*(*mtx).sharpen.get_unchecked(j0) as c_int);
            let iq_first = if FIRST == 1 { iq1 } else { iq0 };
            let prod0 = (coeff0 as u32).unchecked_mul(iq_first);
            if (prod0 >> (QFIX - 1)) == 0 {
                if !SKIP_ZERO_CLEAR {
                    if FIRST == 1 {
                        let in0 = *in_;
                        let out0 = *out;
                        ptr::write_bytes(in_, 0, 16);
                        ptr::write_bytes(out, 0, 16);
                        *in_ = in0;
                        *out = out0;
                    } else {
                        ptr::write_bytes(in_, 0, 16);
                        ptr::write_bytes(out, 0, 16);
                    }
                }
                let skip_r = if COMPUTE_COST && FIRST == 1 {
                    let p0 = (*enc)
                        .proba
                        .coeffs
                        .get_unchecked(coeff_type as usize)
                        .get_unchecked(FIRST)
                        .get_unchecked(ctx0 as usize)[0];
                    vp8_bit_cost(0, p0)
                } else {
                    0
                };
                return (0, skip_r);
            }
        }

        let probas = (*enc).proba.coeffs.get_unchecked(coeff_type as usize);
        let costs = (*enc).proba.remapped_costs.get_unchecked(coeff_type as usize);
        let mut nodes = mem::MaybeUninit::<[[Node; 2]; 16]>::uninit();
        let nodes_ptr = nodes.as_mut_ptr().cast::<Node>();
        let lambda64 = lambda as ScoreT;
        let fixed_cost1_mul_lambda = (256 as ScoreT).unchecked_mul(lambda64);

        let mut best_last: c_int = -1;
        let mut best_node_idx: usize = 0;

        let last_proba: u8 = probas
            .get_unchecked(*VP8_ENC_BANDS.get_unchecked(FIRST) as usize)
            .get_unchecked(ctx0 as usize)[0];

        // Compute 'skip' score. This is the max score one can do.
        let skip_cost = vp8_bit_cost(0, last_proba) as ScoreT;
        let mut best_score: ScoreT = skip_cost.unchecked_mul(lambda64);

        // Initialize source node (kept in scalar registers; NUM_NODES == 2).
        // Keeping prev_score1 = MAX_COST whenever m=1 is dead lets predecessor
        // selection stay branchless (s1 >= MAX_COST > s0 is always false).
        let init_rate: ScoreT =
            if ctx0 == 0 { vp8_bit_cost(1, last_proba) as ScoreT } else { 0 };
        let init_score: ScoreT = init_rate.unchecked_mul(lambda64);
        let init_costs: *const u16 =
            *costs.get_unchecked(FIRST).get_unchecked(ctx0 as usize) as *const u16;

        let mut prev_score0: ScoreT = init_score;
        let mut prev_costs0: *const u16 = init_costs;
        let mut prev_score1: ScoreT = MAX_COST;
        let mut prev_costs1: *const u16 = init_costs;

        // Traverse trellis.
        for n in FIRST..=last {
            let j = *ZIGZAG.get_unchecked(n) as usize;
            let q = if FIRST == 1 || n != 0 { q1 } else { q0 };
            let i_q = if FIRST == 1 || n != 0 { iq1 } else { iq0 };

            // Note: take sign of the _original_ coeff so level >= 0 afterward.
            let val = *in_.add(j) as c_int;
            let sign = (val < 0) as i8;
            let abs_val = if val < 0 { val.wrapping_neg() } else { val };
            let coeff0 = abs_val.unchecked_add(*(*mtx).sharpen.get_unchecked(j) as c_int);

            // level0 = quantdiv(coeff0, i_q, bias(0x00)) = (coeff0 * i_q) >> QFIX
            // thresh_level = quantdiv(coeff0, i_q, bias(0x80))
            //              = (coeff0 * i_q + (1 << (QFIX - 1))) >> QFIX
            let prod = (coeff0 as u32).unchecked_mul(i_q);
            let raw_level0 = (prod >> QFIX) as c_int;
            let m1_alive = ((prod >> (QFIX - 1)) & 1) != 0 && raw_level0 < MAX_LEVEL as c_int;

            let cur_score0: ScoreT;
            let cur_score1: ScoreT;
            let ctx0_next: usize;
            let ctx1_next: usize;

            if raw_level0 == 0 {
                // Fast path for level0 == 0 (most AC coefficients).
                // m = 0 (level = 0): delta_error = 0, fixed_cost = 0, never terminal.
                let s0 = prev_score0.unchecked_add((*prev_costs0 as ScoreT).unchecked_mul(lambda64));
                let s1 = prev_score1.unchecked_add((*prev_costs1 as ScoreT).unchecked_mul(lambda64));
                let (cs0, best_prev0) = if s1 < s0 { (s1, 1i8) } else { (s0, 0i8) };
                cur_score0 = cs0;
                nodes_ptr.add(n * 2).write(Node { prev: best_prev0, sign, level: 0 });
                ctx0_next = 0;

                if m1_alive {
                    // m = 1 (level = 1): fixed_cost = VP8_LEVEL_FIXED_COSTS[1] = 256.
                    let delta_error1 = (*WEIGHT_TRELLIS_ZZ.get_unchecked(n) as c_int).unchecked_mul(
                        q.unchecked_mul(q.unchecked_sub(coeff0.unchecked_add(coeff0))),
                    );
                    let base_score1 = (delta_error1 as ScoreT)
                        .unchecked_mul(RD_DISTO_MULT as ScoreT)
                        .unchecked_add(fixed_cost1_mul_lambda);
                    let s0 = prev_score0
                        .unchecked_add((*prev_costs0.add(1) as ScoreT).unchecked_mul(lambda64));
                    let s1 = prev_score1
                        .unchecked_add((*prev_costs1.add(1) as ScoreT).unchecked_mul(lambda64));
                    let (best_s, best_prev1) = if s1 < s0 { (s1, 1i8) } else { (s0, 0i8) };
                    let cs1 = best_s.unchecked_add(base_score1);
                    nodes_ptr.add(n * 2 + 1).write(Node { prev: best_prev1, sign, level: 1 });
                    cur_score1 = cs1;
                    ctx1_next = 1;

                    if cs1 < best_score {
                        let last_pos_cost: ScoreT = if n < 15 {
                            let band = *VP8_ENC_BANDS.get_unchecked(n + 1) as usize;
                            vp8_bit_cost(0, probas.get_unchecked(band).get_unchecked(1)[0])
                                as ScoreT
                        } else {
                            0
                        };
                        let score = cs1.unchecked_add(last_pos_cost.unchecked_mul(lambda64));
                        if score < best_score {
                            best_score = score;
                            best_last = n as c_int;
                            best_node_idx = 1;
                        }
                    }
                } else {
                    cur_score1 = MAX_COST;
                    ctx1_next = 0;
                }
            } else {
                let level0 = if raw_level0 > MAX_LEVEL as c_int {
                    MAX_LEVEL as c_int
                } else {
                    raw_level0
                };
                let weight = *WEIGHT_TRELLIS_ZZ.get_unchecked(n) as c_int;
                let coeff0_sq = coeff0.unchecked_mul(coeff0);

                // m = 0 (level = level0 >= 1)
                let new_error0 = coeff0.unchecked_sub(level0.unchecked_mul(q));
                let delta_error0 = weight
                    .unchecked_mul(new_error0.unchecked_mul(new_error0).unchecked_sub(coeff0_sq));
                let idx0 = if level0 > MAX_VARIABLE_LEVEL as c_int {
                    MAX_VARIABLE_LEVEL
                } else {
                    level0 as usize
                };
                let fixed_cost0 = *VP8_LEVEL_FIXED_COSTS.get_unchecked(level0 as usize) as ScoreT;
                let base_score0 = (delta_error0 as ScoreT)
                    .unchecked_mul(RD_DISTO_MULT as ScoreT)
                    .unchecked_add(fixed_cost0.unchecked_mul(lambda64));
                let s0 = prev_score0
                    .unchecked_add((*prev_costs0.add(idx0) as ScoreT).unchecked_mul(lambda64));
                let s1 = prev_score1
                    .unchecked_add((*prev_costs1.add(idx0) as ScoreT).unchecked_mul(lambda64));
                let (best_s0, best_prev0) = if s1 < s0 { (s1, 1i8) } else { (s0, 0i8) };
                let cs0 = best_s0.unchecked_add(base_score0);
                nodes_ptr.add(n * 2).write(Node { prev: best_prev0, sign, level: level0 as i16 });
                cur_score0 = cs0;
                ctx0_next = if level0 > 2 { 2 } else { level0 as usize };

                if cs0 < best_score {
                    let last_pos_cost: ScoreT = if n < 15 {
                        let band = *VP8_ENC_BANDS.get_unchecked(n + 1) as usize;
                        vp8_bit_cost(0, probas.get_unchecked(band).get_unchecked(ctx0_next)[0])
                            as ScoreT
                    } else {
                        0
                    };
                    let score = cs0.unchecked_add(last_pos_cost.unchecked_mul(lambda64));
                    if score < best_score {
                        best_score = score;
                        best_last = n as c_int;
                        best_node_idx = 0;
                    }
                }

                // m = 1 (level = level0 + 1 >= 2, ctx is always 2)
                if m1_alive {
                    let level1 = level0.unchecked_add(1);
                    let new_error1 = new_error0.unchecked_sub(q);
                    let delta_error1 = weight.unchecked_mul(
                        new_error1.unchecked_mul(new_error1).unchecked_sub(coeff0_sq),
                    );
                    let idx1 = if level1 > MAX_VARIABLE_LEVEL as c_int {
                        MAX_VARIABLE_LEVEL
                    } else {
                        level1 as usize
                    };
                    let fixed_cost1 =
                        *VP8_LEVEL_FIXED_COSTS.get_unchecked(level1 as usize) as ScoreT;
                    let base_score1 = (delta_error1 as ScoreT)
                        .unchecked_mul(RD_DISTO_MULT as ScoreT)
                        .unchecked_add(fixed_cost1.unchecked_mul(lambda64));
                    let s0 = prev_score0
                        .unchecked_add((*prev_costs0.add(idx1) as ScoreT).unchecked_mul(lambda64));
                    let s1 = prev_score1
                        .unchecked_add((*prev_costs1.add(idx1) as ScoreT).unchecked_mul(lambda64));
                    let (best_s1, best_prev1) = if s1 < s0 { (s1, 1i8) } else { (s0, 0i8) };
                    let cs1 = best_s1.unchecked_add(base_score1);
                    nodes_ptr
                        .add(n * 2 + 1)
                        .write(Node { prev: best_prev1, sign, level: level1 as i16 });
                    cur_score1 = cs1;
                    ctx1_next = 2;

                    if cs1 < best_score {
                        let last_pos_cost: ScoreT = if n < 15 {
                            let band = *VP8_ENC_BANDS.get_unchecked(n + 1) as usize;
                            vp8_bit_cost(0, probas.get_unchecked(band).get_unchecked(2)[0])
                                as ScoreT
                        } else {
                            0
                        };
                        let score = cs1.unchecked_add(last_pos_cost.unchecked_mul(lambda64));
                        if score < best_score {
                            best_score = score;
                            best_last = n as c_int;
                            best_node_idx = 1;
                        }
                    }
                } else {
                    cur_score1 = MAX_COST;
                    ctx1_next = 2;
                }
            }

            prev_score0 = cur_score0;
            prev_score1 = cur_score1;
            if n < last {
                let next_costs = costs.get_unchecked(n + 1);
                let nc0 = *next_costs.get_unchecked(ctx0_next) as *const u16;
                prev_costs0 = nc0;
                prev_costs1 = if m1_alive {
                    *next_costs.get_unchecked(ctx1_next) as *const u16
                } else {
                    nc0
                };
            }
        }

        if best_last == -1 {
            if !SKIP_ZERO_CLEAR {
                if FIRST == 1 {
                    let in0 = *in_;
                    let out0 = *out;
                    ptr::write_bytes(in_, 0, 16);
                    ptr::write_bytes(out, 0, 16);
                    *in_ = in0;
                    *out = out0;
                } else {
                    ptr::write_bytes(in_, 0, 16);
                    ptr::write_bytes(out, 0, 16);
                }
            }
            return (0, skip_cost as c_int); // skip!
        }

        // Fresh start.
        // Beware! We must preserve in[0]/out[0] value for TYPE_I16_AC case (FIRST == 1).
        if FIRST == 1 {
            let in0 = *in_;
            let out0 = *out;
            ptr::write_bytes(in_, 0, 16);
            ptr::write_bytes(out, 0, 16);
            *in_ = in0;
            *out = out0;
        } else {
            ptr::write_bytes(in_, 0, 16);
            ptr::write_bytes(out, 0, 16);
        }

        // Unwind the best path. For FIRST == 0, also count non-zero AC coeffs
        // so callers can test flatness without rescanning `out`. When COMPUTE_COST
        // is true, accumulate the exact residual bit cost directly along the path.
        let mut ac_nz: c_int = 0;
        let mut n = best_last as usize;
        let mut cur = nodes_ptr.add(n * 2 + best_node_idx).read();
        let mut bit_cost: c_int = if COMPUTE_COST {
            let v_last = cur.level as usize;
            let eob = if n < 15 {
                let b = *VP8_ENC_BANDS.get_unchecked(n + 1) as usize;
                let ctx_end = if v_last == 1 { 1 } else { 2 };
                vp8_bit_cost(0, probas.get_unchecked(b).get_unchecked(ctx_end)[0])
            } else {
                0
            };
            init_rate as c_int + eob
        } else {
            0
        };
        loop {
            let j = *ZIGZAG.get_unchecked(n) as usize;
            let level = cur.level;
            let signed_level = if cur.sign != 0 { level.wrapping_neg() } else { level };
            *out.add(n) = signed_level;
            if FIRST == 0 {
                ac_nz += ((n != 0) & (level != 0)) as c_int;
            }
            let q_cur = if FIRST == 1 || n != 0 { q1 as i16 } else { q0 as i16 };
            *in_.add(j) = signed_level.wrapping_mul(q_cur);
            if n == FIRST {
                if COMPUTE_COST {
                    let v = level as usize;
                    let clamped = if v > MAX_VARIABLE_LEVEL { MAX_VARIABLE_LEVEL } else { v };
                    let t = *costs.get_unchecked(FIRST).get_unchecked(ctx0 as usize);
                    bit_cost += *VP8_LEVEL_FIXED_COSTS.get_unchecked(v) as c_int
                        + *t.add(clamped) as c_int;
                }
                break;
            }
            let prev = nodes_ptr.add((n - 1) * 2 + cur.prev as usize).read();
            if COMPUTE_COST {
                let v = level as usize;
                let clamped = if v > MAX_VARIABLE_LEVEL { MAX_VARIABLE_LEVEL } else { v };
                let prev_ctx = if prev.level > 2 { 2 } else { prev.level as usize };
                let t = *costs.get_unchecked(n).get_unchecked(prev_ctx);
                bit_cost += *VP8_LEVEL_FIXED_COSTS.get_unchecked(v) as c_int
                    + *t.add(clamped) as c_int;
            }
            cur = prev;
            n -= 1;
        }
        (if FIRST == 0 { ac_nz + 1 } else { 1 }, bit_cost)
    }
}

//------------------------------------------------------------------------------
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(never)]
unsafe fn trellis_quantize_block_neon<
    const FIRST: usize,
    const SKIP_ZERO_CLEAR: bool,
    const COMPUTE_COST: bool,
>(
    enc: *const VP8Encoder,
    in_: *mut i16,
    out: *mut i16,
    ctx0: c_int,
    coeff_type: c_int,
    mtx: *const VP8Matrix,
    lambda: c_int,
) -> (c_int, c_int) {
    trellis_quantize_block::<FIRST, SKIP_ZERO_CLEAR, COMPUTE_COST>(
        enc, in_, out, ctx0, coeff_type, mtx, lambda,
    )
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,sse4.1,popcnt,bmi1,bmi2,lzcnt")]
#[inline(never)]
unsafe fn trellis_quantize_block_avx2<
    const FIRST: usize,
    const SKIP_ZERO_CLEAR: bool,
    const COMPUTE_COST: bool,
>(
    enc: *const VP8Encoder,
    in_: *mut i16,
    out: *mut i16,
    ctx0: c_int,
    coeff_type: c_int,
    mtx: *const VP8Matrix,
    lambda: c_int,
) -> (c_int, c_int) {
    unsafe {
        trellis_quantize_block::<FIRST, SKIP_ZERO_CLEAR, COMPUTE_COST>(
            enc, in_, out, ctx0, coeff_type, mtx, lambda,
        )
    }
}

/// Performs: difference, transform, quantize, back-transform, add
/// all at once. Output is the reconstructed block in *yuv_out, and the
/// quantized levels in *levels.
fn reconstruct_intra_16<const COMPUTE_COST: bool>(
    it: *mut VP8EncIterator,
    rd: *mut VP8ModeScore,
    yuv_out: *mut u8,
    mode: c_int,
) -> (c_int, c_int) {
    let mut nz: c_int = 0;
    let mut ac_cost: c_int = 0;
    unsafe {
        let enc = (*it).enc;
        let ref_ = (*it).yuv_p.add(VP8I16ModeOffsets[mode as usize] as usize);
        let src = (*it).yuv_in.add(Y_OFF_ENC);
        // Keep as a raw pointer: callers hold a raw pointer to `(*enc).dqm` across
        // this call, and forming a whole-struct `&mut` here would invalidate it.
        let dqm = &raw mut (*enc).dqm[(*(*it).mb).segment() as usize];
        let mut tmp = mem::MaybeUninit::<[[i16; 16]; 16]>::uninit();
        let tmp_ptr = tmp.as_mut_ptr().cast::<[i16; 16]>();
        let mut dc_tmp = mem::MaybeUninit::<[i16; 16]>::uninit();
        let dc_tmp_ptr = dc_tmp.as_mut_ptr().cast::<i16>();

        let ftransform2 = VP8FTransform2.expect("VP8FTransform2 must be set");
        for n in (0..16).step_by(2) {
            let scan = *VP8Scan.get_unchecked(n) as usize;
            ftransform2(src.add(scan), ref_.add(scan), tmp_ptr.add(n).cast::<i16>());
        }
        VP8FTransformWHT.expect("VP8FTransformWHT must be set")(
            tmp_ptr.cast::<i16>(),
            dc_tmp_ptr,
        );
        nz |= VP8EncQuantizeBlockWHT.expect("VP8EncQuantizeBlockWHT must be set")(
            dc_tmp_ptr,
            &mut (*rd).y_dc_levels[0],
            &(*dqm).y2,
        ) << 24;

        if DO_TRELLIS_I16 && (*it).do_trellis != 0 {
            vp8_iterator_nz_to_bytes(it);
            let mut n = 0;
            for y in 0..4 {
                for x in 0..4 {
                    let ctx: c_int = (*it).top_nz[x] + (*it).left_nz[y];
                    let (non_zero, block_cost) = trellis_quantize_block::<1, false, COMPUTE_COST>(
                        enc,
                        tmp_ptr.add(n).cast::<i16>(),
                        &mut (*rd).y_ac_levels[n][0],
                        ctx,
                        CoefficientType::TypeI16AC as c_int,
                        &mut (*dqm).y1,
                        (*dqm).lambda_trellis_i16,
                    );
                    (*it).left_nz[y] = non_zero;
                    (*it).top_nz[x] = non_zero;
                    (*rd).y_ac_levels[n][0] = 0;
                    nz |= non_zero << n as c_int;
                    if COMPUTE_COST {
                        ac_cost += block_cost;
                    }
                    n += 1;
                }
            }
        } else {
            let quantize_2blocks = VP8EncQuantize2Blocks.expect("VP8EncQuantize2Blocks must be set");
            for n in (0..16).step_by(2) {
                // Zero-out the first coeff, so that: a) nz is correct below, and
                // b) finding 'last' non-zero coeffs in SetResidualCoeffs() is simplified.
                (*tmp_ptr.add(n))[0] = 0;
                (*tmp_ptr.add(n + 1))[0] = 0;
                nz |= quantize_2blocks(
                    tmp_ptr.add(n).cast::<i16>(),
                    &mut (*rd).y_ac_levels[n][0],
                    &(*dqm).y1,
                ) << n;
                debug_assert!((*rd).y_ac_levels[n + 0][0] == 0);
                debug_assert!((*rd).y_ac_levels[n + 1][0] == 0);
            }
        }

        // Transform back
        (vp8_dec_dsp().transform_wht.expect("VP8TransformWHT must be set"))(
            dc_tmp_ptr,
            tmp_ptr.cast::<i16>(),
        );
        let itransform = VP8ITransform.expect("VP8ITransform must be set");
        for n in (0..16).step_by(2) {
            let scan = *VP8Scan.get_unchecked(n) as usize;
            itransform(ref_.add(scan), tmp_ptr.add(n).cast::<i16>(), yuv_out.add(scan), 1);
        }
    }
    (nz, ac_cost)
}

#[inline]
fn reconstruct_intra_4(
    it: *mut VP8EncIterator,
    levels: *mut i16,
    src: *mut u8,
    yuv_out: *mut u8,
    mode: c_int,
) -> c_int {
    let mut nz: c_int = 0;
    unsafe {
        let enc = (*it).enc;
        let ref_ = (*it).yuv_p.add(*VP8I4ModeOffsets.get_unchecked(mode as usize) as usize);
        // Keep as a raw pointer: callers hold a raw pointer to `(*enc).dqm` across
        // this call, and forming a whole-struct `&mut` here would invalidate it.
        let dqm = &raw mut (*enc).dqm[(*(*it).mb).segment() as usize];
        let mut tmp = mem::MaybeUninit::<[i16; 16]>::uninit();
        let tmp_ptr = tmp.as_mut_ptr().cast::<i16>();

        VP8FTransform.expect("VP8FTransform must be set")(src, ref_, tmp_ptr);
        if DO_TRELLIS_I4 && (*it).do_trellis != 0 {
            let x = ((*it).i4 & 3) as usize;
            let y = ((*it).i4 >> 2) as usize;
            let ctx: c_int = *(*it).top_nz.get_unchecked(x) + *(*it).left_nz.get_unchecked(y);
            nz = (trellis_quantize_block::<0, false, false>(
                enc,
                tmp_ptr,
                levels,
                ctx,
                CoefficientType::TypeI4AC as c_int,
                &mut (*dqm).y1,
                (*dqm).lambda_trellis_i4,
            )
            .0 != 0) as c_int;
        } else {
            nz = VP8EncQuantizeBlock.expect("VP8EncQuantizeBlock must be set")(
                tmp_ptr,
                levels,
                &mut (*dqm).y1,
            );
        }
        VP8ITransform.expect("VP8ITransform must be set")(ref_, tmp_ptr, yuv_out, 0);
    }
    nz
}

//------------------------------------------------------------------------------
// DC-error diffusion

// Diffusion weights. We under-correct a bit (15/16th of the error is actually
// diffused) to avoid 'rainbow' chessboard pattern of blocks at q~=0.
/// Fraction of error sent to the 4x4 block below.
const C1: c_int = 7;
/// Fraction of error sent to the 4x4 block on the right.
const C2: c_int = 8;
const DSHIFT: c_int = 4;
/// Storage descaling, needed to make the error fit int8_t.
const DSCALE: c_int = 1;

/// Quantize as usual, but also compute and return the quantization error.
/// Error is already divided by DSHIFT.
#[inline(always)]
fn quantize_single(v: *mut i16, zthresh0: c_int, iq0: u32, bias0: u32, q0: c_int) -> c_int {
    unsafe {
        let mut val = *v as c_int;
        let sign = val < 0;
        if sign {
            val = -val;
        }
        if val > zthresh0 {
            let q_v: c_int = quantdiv(val as u32, iq0, bias0) * q0;
            let err = val - q_v;
            *v = if sign { -q_v as i16 } else { q_v as i16 };
            return if sign { -err >> DSCALE } else { err >> DSCALE };
        }
        *v = 0;
        if sign {
            -val >> DSCALE
        } else {
            val >> DSCALE
        }
    }
}

fn correct_dc_values(
    it: *const VP8EncIterator,
    mtx: *const VP8Matrix,
    tmp: *mut i16,
    rd: *mut VP8ModeScore,
) {
    //         | top[0] | top[1]
    // --------+--------+---------
    // left[0] | tmp[0]   tmp[1]  <->   err0 err1
    // left[1] | tmp[2]   tmp[3]        err2 err3
    //
    // Final errors {err1,err2,err3} are preserved and later restored
    // as top[]/left[] on the next block.

    // This const has a poor name because it was introduced in the port from C
    // to Rust and I'm not sure what these subarrays represent.
    // This is coming from the difference in type. In C, tmp was declared as
    // int16_t tmp[][16].
    const TMP_SUBARRAY_SIZE: usize = 16;
    unsafe {
        let zthresh0 = (*mtx).zthresh[0] as c_int;
        let iq0 = (*mtx).iq[0] as u32;
        let bias0 = (*mtx).bias[0];
        let q0 = (*mtx).q[0] as c_int;
        for ch in 0..=1 {
            let top: *const i8 = &(*((*it).top_derr).add((*it).x as usize))[ch][0];
            let left: *const i8 = &(*it).left_derr[ch][0];
            let c: *mut i16 = tmp.add(ch * 4 * TMP_SUBARRAY_SIZE);
            *c.add(0 * TMP_SUBARRAY_SIZE) +=
                ((C1 * *top as i32 + C2 * *left as i32) >> (DSHIFT - DSCALE)) as i16;
            let err0 = quantize_single(&mut *c.add(0 * TMP_SUBARRAY_SIZE), zthresh0, iq0, bias0, q0);
            *c.add(1 * TMP_SUBARRAY_SIZE) +=
                ((C1 * *top.add(1) as i32 + C2 * err0) >> (DSHIFT - DSCALE)) as i16;
            let err1 = quantize_single(&mut *c.add(1 * TMP_SUBARRAY_SIZE), zthresh0, iq0, bias0, q0);
            *c.add(2 * TMP_SUBARRAY_SIZE) +=
                ((C1 * err0 + C2 * *left.add(1) as i32) >> (DSHIFT - DSCALE)) as i16;
            let err2 = quantize_single(&mut *c.add(2 * TMP_SUBARRAY_SIZE), zthresh0, iq0, bias0, q0);
            *c.add(3 * TMP_SUBARRAY_SIZE) += ((C1 * err1 + C2 * err2) >> (DSHIFT - DSCALE)) as i16;
            let err3 = quantize_single(&mut *c.add(3 * TMP_SUBARRAY_SIZE), zthresh0, iq0, bias0, q0);
            // error 'err' is bounded by mtx->q[0] which is 132 at max. Hence
            // err >> DSCALE will fit in an int8_t type if DSCALE>=1.
            debug_assert!(err1.abs() <= 127 && err2.abs() <= 127 && err3.abs() <= 127);
            (*rd).derr[ch][0] = err1 as i8;
            (*rd).derr[ch][1] = err2 as i8;
            (*rd).derr[ch][2] = err3 as i8;
        }
    }
}

fn store_diffusion_errors(it: *mut VP8EncIterator, rd: *const VP8ModeScore) {
    unsafe {
        for ch in (0..=1) {
            let top: *mut i8 = &mut (*(*it).top_derr.add((*it).x as usize))[ch][0];
            let left: *mut i8 = &mut (*it).left_derr[ch][0];
            // restore err1
            *left.add(0) = (*rd).derr[ch][0];
            //     ... 3/4th of err3
            *left.add(1) = 3 * (*rd).derr[ch][2] >> 2;
            //     ... err2
            *top.add(0) = (*rd).derr[ch][1];
            //     ... 1/4th of err3.
            *top.add(1) = (*rd).derr[ch][2] - *left.add(1);
        }
    }
}

//------------------------------------------------------------------------------

fn reconstruct_uv(
    it: *mut VP8EncIterator,
    rd: *mut VP8ModeScore,
    yuv_out: *mut u8,
    mode: c_int,
) -> c_int {
    let mut nz: c_int = 0;
    unsafe {
        let enc = (*it).enc;
        let ref_ = (*it).yuv_p.add(VP8UVModeOffsets[mode as usize] as usize);
        let src = (*it).yuv_in.add(U_OFF_ENC);
        let dqm = &mut (*enc).dqm[(*(*it).mb).segment() as usize];
        let mut tmp = mem::MaybeUninit::<[[i16; 16]; 8]>::uninit();
        let tmp_ptr = tmp.as_mut_ptr().cast::<[i16; 16]>();

        let ftransform2 = VP8FTransform2.expect("VP8FTransform2 must be set");
        for n in (0..8).step_by(2) {
            let scan = *VP8ScanUV.get_unchecked(n) as usize;
            ftransform2(src.add(scan), ref_.add(scan), tmp_ptr.add(n).cast::<i16>());
        }
        if !(*it).top_derr.is_null() {
            correct_dc_values(it, &(*dqm).uv, tmp_ptr.cast::<i16>(), rd);
        }

        if (DO_TRELLIS_UV && (*it).do_trellis != 0) {
            let mut n = 0;
            for ch in (0..=2).step_by(2) {
                for y in 0..2 {
                    for x in 0..2 {
                        let ctx = (*it).top_nz[4 + ch + x] + (*it).left_nz[4 + ch + y];
                        let non_zero = (trellis_quantize_block::<0, false, false>(
                            enc,
                            tmp_ptr.add(n).cast::<i16>(),
                            &mut (*rd).uv_levels[n][0],
                            ctx,
                            CoefficientType::TypeChromaA as c_int,
                            &mut (*dqm).uv,
                            (*dqm).lambda_trellis_uv,
                        )
                        .0 != 0) as c_int;
                        (*it).left_nz[4 + ch + y] = non_zero;
                        (*it).top_nz[4 + ch + x] = non_zero;
                        nz |= non_zero << n;
                        n += 1;
                    }
                }
            }
        } else {
            let quantize_2blocks = VP8EncQuantize2Blocks.expect("VP8EncQuantize2Blocks must be set");
            for n in (0..8).step_by(2) {
                nz |= quantize_2blocks(
                    tmp_ptr.add(n).cast::<i16>(),
                    &mut (*rd).uv_levels[n][0],
                    &(*dqm).uv,
                ) << n;
            }
        }

        let itransform = VP8ITransform.expect("VP8ITransform must be set");
        for n in (0..8).step_by(2) {
            let scan = *VP8ScanUV.get_unchecked(n) as usize;
            itransform(ref_.add(scan), tmp_ptr.add(n).cast::<i16>(), yuv_out.add(scan), 1);
        }
    }
    nz << 16
}

//------------------------------------------------------------------------------
// RD-opt decision. Reconstruct each modes, evalue distortion and bit-cost.
// Pick the mode is lower RD-cost = Rate + lambda * Distortion.

fn store_max_delta(dqm: &mut VP8SegmentInfo, dcs: &[i16; 16]) {
    // We look at the first three AC coefficients to determine what is the average
    // delta between each sub-4x4 block.
    let v0 = dcs[1].abs();
    let v1 = dcs[2].abs();
    let v2 = dcs[4].abs();
    let mut max_v = if v1 > v0 { v1 } else { v0 };
    max_v = if v2 > max_v { v2 } else { max_v };
    if max_v as i32 > dqm.max_edge {
        dqm.max_edge = max_v as i32
    };
}

fn swap_out(it: *mut VP8EncIterator) {
    unsafe {
        mem::swap(&mut (*it).yuv_out, &mut (*it).yuv_out2);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,sse4.1,popcnt,bmi1,bmi2,lzcnt")]
unsafe fn pick_best_intra_16_avx2(it: *mut VP8EncIterator, rd: *mut VP8ModeScore) {
    use crate::dsp::{
        do_quantize_block_regs_avx2, ftransform_dual_regs_avx2, ftransform_wht_dense_regs_avx2,
        itransform_two_and_sse_avx2, load_4x4_u8_avx2, transform_wht_dense_regs_avx2,
        wht_score_4x4_regs_avx2,
    };
    use crate::enc::cost_enc_impl::residual_cost_block_known_last;
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_castsi256_si128, _mm256_cmpeq_epi16, _mm256_loadu_si256,
        _mm256_movemask_epi8, _mm256_permute2x128_si256, _mm256_set_epi16, _mm256_setzero_si256,
        _mm256_storeu_si256, _mm_cvtsi128_si32,
    };

    unsafe {
        let enc = (*it).enc;
        let dqm = &raw mut (*enc).dqm[(*(*it).mb).segment() as usize];
        let lambda = (*dqm).lambda_i16 as ScoreT;
        let tlambda = (*dqm).tlambda;
        let src: *mut u8 = (*it).yuv_in.add(Y_OFF_ENC);
        let yuv_p = (*it).yuv_p;
        let do_trellis = DO_TRELLIS_I16 && (*it).do_trellis != 0;
        let y1_mtx = &raw const (*dqm).y1;
        let y1_sharpen = (*y1_mtx).sharpen.as_ptr();
        let y2_mtx = &raw const (*dqm).y2;
        let lambda_trellis = (*dqm).lambda_trellis_i16;

        let ac_prob = (*enc).proba.coeffs[0].as_ptr();
        let ac_costs = (*enc).proba.remapped_costs[0].as_ptr();
        let dc_prob = (*enc).proba.coeffs[1].as_ptr();
        let dc_costs = (*enc).proba.remapped_costs[1].as_ptr();

        let zero_256 = _mm256_setzero_si256();
        let mask_no_dc = _mm256_set_epi16(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0);
        let w_all = _mm256_loadu_si256(WEIGHT_Y.as_ptr() as *const __m256i);

        let mut rd_tmp = mem::MaybeUninit::<VP8ModeScore>::uninit();
        let mut rd_cur: *mut VP8ModeScore = rd_tmp.as_mut_ptr();
        let mut rd_best: *mut VP8ModeScore = rd;
        let mut flat = is_flat_source_16(src);
        let mut src_wht_valid = false;
        let mut src_wht = [0i32; 16];

        let mut tmp_buf = mem::MaybeUninit::<[[i16; 16]; 16]>::uninit();
        let tmp_buf_ptr = tmp_buf.as_mut_ptr().cast::<[i16; 16]>();
        let mut dc_in = [0i16; 16];

        (*rd).mode_i16 = -1;
        for mode in 0..NUM_PRED_MODES as c_int {
            let tmp_dst: *mut u8 = (*it).yuv_out2.add(Y_OFF_ENC);
            let ref_ = yuv_p.add(*VP8I16ModeOffsets.get_unchecked(mode as usize) as usize);
            (*rd_cur).mode_i16 = mode;

            vp8_iterator_nz_to_bytes(it);
            let mut top_nz = [(*it).top_nz[0], (*it).top_nz[1], (*it).top_nz[2], (*it).top_nz[3]];
            let mut left_nz =
                [(*it).left_nz[0], (*it).left_nz[1], (*it).left_nz[2], (*it).left_nz[3]];
            let dc_ctx = ((*it).top_nz[8] + (*it).left_nz[8]) as usize;

            let mut nz: c_int = 0;
            let mut ac_cost: c_int = 0;

            if !do_trellis {
                let mut n = 0usize;
                for y in 0..4 {
                    let mut left = left_nz[y];
                    for pair in 0..2 {
                        let x0 = pair * 2;
                        let scan = *VP8Scan.get_unchecked(n) as usize;
                        let (d0_g1, d2_f3) = ftransform_dual_regs_avx2(src.add(scan), ref_.add(scan));
                        let blk0 = _mm256_permute2x128_si256(d0_g1, d2_f3, 0x20);
                        let blk1 = _mm256_permute2x128_si256(d0_g1, d2_f3, 0x31);
                        *dc_in.get_unchecked_mut(n) =
                            _mm_cvtsi128_si32(_mm256_castsi256_si128(blk0)) as i16;
                        *dc_in.get_unchecked_mut(n + 1) =
                            _mm_cvtsi128_si32(_mm256_castsi256_si128(blk1)) as i16;

                        let blk0_ac = _mm256_and_si256(blk0, mask_no_dc);
                        let (deq0, lvl0, is_nz0) =
                            do_quantize_block_regs_avx2(blk0_ac, y1_sharpen, y1_mtx);
                        _mm256_storeu_si256(tmp_buf_ptr.add(n) as *mut __m256i, deq0);
                        let lvl0_ptr = (*rd_cur).y_ac_levels[n].as_mut_ptr();
                        _mm256_storeu_si256(lvl0_ptr as *mut __m256i, lvl0);
                        let ctx0 = (top_nz[x0] + left) as usize;
                        if is_nz0 {
                            nz |= 1 << n;
                            let eq = _mm256_cmpeq_epi16(lvl0, zero_256);
                            let nz_bytes = !(_mm256_movemask_epi8(eq) as u32);
                            let last = ((31 - nz_bytes.leading_zeros()) >> 1) as usize;
                            ac_cost += residual_cost_block_known_last::<1>(
                                ctx0, lvl0_ptr, last, ac_prob, ac_costs,
                            );
                            top_nz[x0] = 1;
                            left = 1;
                        } else {
                            let p0 = *(*ac_prob.add(1)).get_unchecked(ctx0).get_unchecked(0);
                            ac_cost += vp8_bit_cost(0, p0);
                            top_nz[x0] = 0;
                            left = 0;
                        }

                        let blk1_ac = _mm256_and_si256(blk1, mask_no_dc);
                        let (deq1, lvl1, is_nz1) =
                            do_quantize_block_regs_avx2(blk1_ac, y1_sharpen, y1_mtx);
                        _mm256_storeu_si256(tmp_buf_ptr.add(n + 1) as *mut __m256i, deq1);
                        let lvl1_ptr = (*rd_cur).y_ac_levels[n + 1].as_mut_ptr();
                        _mm256_storeu_si256(lvl1_ptr as *mut __m256i, lvl1);
                        let ctx1 = (top_nz[x0 + 1] + left) as usize;
                        if is_nz1 {
                            nz |= 1 << (n + 1);
                            let eq = _mm256_cmpeq_epi16(lvl1, zero_256);
                            let nz_bytes = !(_mm256_movemask_epi8(eq) as u32);
                            let last = ((31 - nz_bytes.leading_zeros()) >> 1) as usize;
                            ac_cost += residual_cost_block_known_last::<1>(
                                ctx1, lvl1_ptr, last, ac_prob, ac_costs,
                            );
                            top_nz[x0 + 1] = 1;
                            left = 1;
                        } else {
                            let p0 = *(*ac_prob.add(1)).get_unchecked(ctx1).get_unchecked(0);
                            ac_cost += vp8_bit_cost(0, p0);
                            top_nz[x0 + 1] = 0;
                            left = 0;
                        }
                        n += 2;
                    }
                    left_nz[y] = left;
                }
            } else {
                for n in (0..16).step_by(2) {
                    let scan = *VP8Scan.get_unchecked(n) as usize;
                    let (d0_g1, d2_f3) = ftransform_dual_regs_avx2(src.add(scan), ref_.add(scan));
                    let blk0 = _mm256_permute2x128_si256(d0_g1, d2_f3, 0x20);
                    let blk1 = _mm256_permute2x128_si256(d0_g1, d2_f3, 0x31);
                    *dc_in.get_unchecked_mut(n) =
                        _mm_cvtsi128_si32(_mm256_castsi256_si128(blk0)) as i16;
                    *dc_in.get_unchecked_mut(n + 1) =
                        _mm_cvtsi128_si32(_mm256_castsi256_si128(blk1)) as i16;
                    _mm256_storeu_si256(tmp_buf_ptr.add(n) as *mut __m256i, blk0);
                    _mm256_storeu_si256(tmp_buf_ptr.add(n + 1) as *mut __m256i, blk1);
                }
                let mut n = 0usize;
                for y in 0..4 {
                    let mut left = left_nz[y];
                    for x in 0..4 {
                        let ctx = top_nz[x] + left;
                        let (non_zero, block_cost) = trellis_quantize_block_avx2::<1, false, true>(
                            enc,
                            tmp_buf_ptr.add(n).cast::<i16>(),
                            &mut (*rd_cur).y_ac_levels[n][0],
                            ctx,
                            CoefficientType::TypeI16AC as c_int,
                            y1_mtx,
                            lambda_trellis,
                        );
                        (*rd_cur).y_ac_levels[n][0] = 0;
                        top_nz[x] = non_zero;
                        left = non_zero;
                        nz |= non_zero << n as c_int;
                        ac_cost += block_cost;
                        n += 1;
                    }
                    left_nz[y] = left;
                }
            }

            (*it).top_nz[0] = top_nz[0];
            (*it).top_nz[1] = top_nz[1];
            (*it).top_nz[2] = top_nz[2];
            (*it).top_nz[3] = top_nz[3];
            (*it).left_nz[0] = left_nz[0];
            (*it).left_nz[1] = left_nz[1];
            (*it).left_nz[2] = left_nz[2];
            (*it).left_nz[3] = left_nz[3];

            let dc_v = ftransform_wht_dense_regs_avx2(dc_in.as_ptr());
            let (dc_deq, dc_lvl, dc_is_nz) =
                do_quantize_block_regs_avx2(dc_v, ptr::null(), y2_mtx);
            let dc_lvl_ptr = (*rd_cur).y_dc_levels.as_mut_ptr();
            _mm256_storeu_si256(dc_lvl_ptr as *mut __m256i, dc_lvl);
            let dc_cost = if dc_is_nz {
                nz |= 1 << 24;
                let eq = _mm256_cmpeq_epi16(dc_lvl, zero_256);
                let nz_bytes = !(_mm256_movemask_epi8(eq) as u32);
                let last = ((31 - nz_bytes.leading_zeros()) >> 1) as usize;
                residual_cost_block_known_last::<0>(dc_ctx, dc_lvl_ptr, last, dc_prob, dc_costs)
            } else {
                let dc_p0 = *(*dc_prob).get_unchecked(dc_ctx).get_unchecked(0);
                vp8_bit_cost(0, dc_p0)
            };
            (*rd_cur).nz = nz as u32;

            // Update `flat` before any early-out so subsequent modes see identical state.
            if flat {
                flat = (nz & 0xffff) == 0;
            }

            let h = *VP8FixedCostsI16.get_unchecked(mode as usize) as i64;
            let r = (ac_cost + dc_cost) as i64;
            let rate_term = (r + h) * lambda;
            if mode > 0 && rate_term >= (*rd_best).score {
                continue;
            }

            let dc_out =
                if dc_is_nz { transform_wht_dense_regs_avx2(dc_deq) } else { [0i16; 16] };
            let mut d: i64 = 0;
            for n in (0..16).step_by(2) {
                let scan = *VP8Scan.get_unchecked(n) as usize;
                d += itransform_two_and_sse_avx2(
                    src.add(scan),
                    ref_.add(scan),
                    _mm256_loadu_si256(tmp_buf_ptr.add(n) as *const __m256i),
                    _mm256_loadu_si256(tmp_buf_ptr.add(n + 1) as *const __m256i),
                    true,
                    *dc_out.get_unchecked(n),
                    *dc_out.get_unchecked(n + 1),
                    tmp_dst.add(scan),
                ) as i64;
            }
            let d_eff = if flat { d * 2 } else { d };
            let score_no_sd = rate_term + RD_DISTO_MULT as ScoreT * d_eff;
            if mode > 0 && score_no_sd >= (*rd_best).score {
                continue;
            }
            let mut sd = if tlambda != 0 {
                if !src_wht_valid {
                    for i in 0..16 {
                        let scan = *VP8Scan.get_unchecked(i) as usize;
                        *src_wht.get_unchecked_mut(i) =
                            wht_score_4x4_regs_avx2(load_4x4_u8_avx2(src.add(scan)), w_all);
                    }
                    src_wht_valid = true;
                }
                let mut disto_sum = 0i32;
                for i in 0..16 {
                    let scan = *VP8Scan.get_unchecked(i) as usize;
                    let b_wht =
                        wht_score_4x4_regs_avx2(load_4x4_u8_avx2(tmp_dst.add(scan)), w_all);
                    disto_sum += (*src_wht.get_unchecked(i) - b_wht).abs() >> 5;
                }
                mult_8b(tlambda, disto_sum) as i64
            } else {
                0
            };
            if flat {
                sd *= 2;
            }
            let score = score_no_sd + RD_DISTO_MULT as ScoreT * sd;

            if mode == 0 || score < (*rd_best).score {
                (*rd_cur).d = d_eff;
                (*rd_cur).sd = sd;
                (*rd_cur).h = h;
                (*rd_cur).r = r;
                (*rd_cur).score = score;
                mem::swap(&mut rd_cur, &mut rd_best);
                swap_out(it);
            }
        }
        if rd_best != rd {
            (*rd).d = (*rd_best).d;
            (*rd).sd = (*rd_best).sd;
            (*rd).h = (*rd_best).h;
            (*rd).r = (*rd_best).r;
            (*rd).score = (*rd_best).score;
            (*rd).mode_i16 = (*rd_best).mode_i16;
            (*rd).nz = (*rd_best).nz;
            ptr::copy_nonoverlapping(
                (*rd_best).y_dc_levels.as_ptr(),
                (*rd).y_dc_levels.as_mut_ptr(),
                16,
            );
            ptr::copy_nonoverlapping(
                (*rd_best).y_ac_levels.as_ptr(),
                (*rd).y_ac_levels.as_mut_ptr(),
                16,
            );
        }
        set_rd_score((*dqm).lambda_mode, rd);
        vp8_set_intra16_mode(it, (*rd).mode_i16);

        if ((*rd).nz & 0x100ffff) == 0x1000000 && (*rd).d > (*dqm).min_disto as i64 {
            store_max_delta(&mut *dqm, &(*rd).y_dc_levels);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn pick_best_intra_16_neon(it: *mut VP8EncIterator, rd: *mut VP8ModeScore) {
    use crate::dsp::{
        disto_load_w_pub_neon, do_quantize_block_regs_neon, ftransform_regs_neon,
        ftransform_wht_dense_regs_neon, itransform_two_and_sse_neon, load_4x4_u8_neon,
        transform_wht_dense_regs_neon, wht_score_4x4_regs_neon,
    };
    use crate::enc::cost_enc_impl::residual_cost_block_known_last;
    use std::arch::aarch64::{vgetq_lane_s16, vld1q_s16, vsetq_lane_s16, vst1q_s16};

    unsafe {
        let enc = (*it).enc;
        let dqm = &raw mut (*enc).dqm[(*(*it).mb).segment() as usize];
        let lambda = (*dqm).lambda_i16 as ScoreT;
        let tlambda = (*dqm).tlambda;
        let src: *mut u8 = (*it).yuv_in.add(Y_OFF_ENC);
        let yuv_p = (*it).yuv_p;
        let do_trellis = DO_TRELLIS_I16 && (*it).do_trellis != 0;
        let y1_mtx = &raw const (*dqm).y1;
        let y2_mtx = &raw const (*dqm).y2;
        let lambda_trellis = (*dqm).lambda_trellis_i16;
        let ac_prob = (*enc).proba.coeffs[0].as_ptr();
        let ac_costs = (*enc).proba.remapped_costs[0].as_ptr();
        let dc_prob = (*enc).proba.coeffs[1].as_ptr();
        let dc_costs = (*enc).proba.remapped_costs[1].as_ptr();
        let d4_w = disto_load_w_pub_neon(WEIGHT_Y.as_ptr());

        let mut rd_tmp = mem::MaybeUninit::<VP8ModeScore>::uninit();
        let mut rd_cur: *mut VP8ModeScore = rd_tmp.as_mut_ptr();
        let mut rd_best: *mut VP8ModeScore = rd;
        let mut flat = is_flat_source_16(src);
        let mut src_wht_valid = false;
        let mut src_wht = [0i32; 16];

        let mut tmp_buf = mem::MaybeUninit::<[[i16; 16]; 16]>::uninit();
        let tmp_buf_ptr = tmp_buf.as_mut_ptr().cast::<[i16; 16]>();
        let mut dc_in = [0i16; 16];

        (*rd).mode_i16 = -1;
        for mode in 0..NUM_PRED_MODES as c_int {
            let tmp_dst: *mut u8 = (*it).yuv_out2.add(Y_OFF_ENC);
            let ref_ = yuv_p.add(*VP8I16ModeOffsets.get_unchecked(mode as usize) as usize);
            (*rd_cur).mode_i16 = mode;

            vp8_iterator_nz_to_bytes(it);
            let mut top_nz = [(*it).top_nz[0], (*it).top_nz[1], (*it).top_nz[2], (*it).top_nz[3]];
            let mut left_nz =
                [(*it).left_nz[0], (*it).left_nz[1], (*it).left_nz[2], (*it).left_nz[3]];
            let dc_ctx = ((*it).top_nz[8] + (*it).left_nz[8]) as usize;

            let mut nz: c_int = 0;
            let mut ac_cost: c_int = 0;

            if !do_trellis {
                let mut n = 0usize;
                for y in 0..4 {
                    let mut left = left_nz[y];
                    for x in 0..4 {
                        let scan = *VP8Scan.get_unchecked(n) as usize;
                        let (b0, b1) = ftransform_regs_neon(
                            load_4x4_u8_neon(src.add(scan)),
                            load_4x4_u8_neon(ref_.add(scan)),
                        );
                        *dc_in.get_unchecked_mut(n) = vgetq_lane_s16::<0>(b0);
                        let b0_ac = vsetq_lane_s16::<0>(0, b0);
                        let (deq0, deq1, zz0, zz1, nz_nib) =
                            do_quantize_block_regs_neon::<true>(b0_ac, b1, y1_mtx);
                        let tp = tmp_buf_ptr.add(n).cast::<i16>();
                        vst1q_s16(tp, deq0);
                        vst1q_s16(tp.add(8), deq1);
                        let lvl_ptr = (*rd_cur).y_ac_levels[n].as_mut_ptr();
                        vst1q_s16(lvl_ptr, zz0);
                        vst1q_s16(lvl_ptr.add(8), zz1);
                        let ctx = (top_nz[x] + left) as usize;
                        if nz_nib != 0 {
                            nz |= 1 << n;
                            let last = ((63 - nz_nib.leading_zeros()) >> 2) as usize;
                            ac_cost += residual_cost_block_known_last::<1>(
                                ctx, lvl_ptr, last, ac_prob, ac_costs,
                            );
                            top_nz[x] = 1;
                            left = 1;
                        } else {
                            let p0 = *(*ac_prob.add(1)).get_unchecked(ctx).get_unchecked(0);
                            ac_cost += vp8_bit_cost(0, p0);
                            top_nz[x] = 0;
                            left = 0;
                        }
                        n += 1;
                    }
                    left_nz[y] = left;
                }
            } else {
                for n in 0..16 {
                    let scan = *VP8Scan.get_unchecked(n) as usize;
                    let (b0, b1) = ftransform_regs_neon(
                        load_4x4_u8_neon(src.add(scan)),
                        load_4x4_u8_neon(ref_.add(scan)),
                    );
                    *dc_in.get_unchecked_mut(n) = vgetq_lane_s16::<0>(b0);
                    let tp = tmp_buf_ptr.add(n).cast::<i16>();
                    vst1q_s16(tp, b0);
                    vst1q_s16(tp.add(8), b1);
                }
                let mut n = 0usize;
                for y in 0..4 {
                    let mut left = left_nz[y];
                    for x in 0..4 {
                        let ctx = top_nz[x] + left;
                        let (non_zero, block_cost) = trellis_quantize_block_neon::<1, false, true>(
                            enc,
                            tmp_buf_ptr.add(n).cast::<i16>(),
                            &mut (*rd_cur).y_ac_levels[n][0],
                            ctx,
                            CoefficientType::TypeI16AC as c_int,
                            y1_mtx,
                            lambda_trellis,
                        );
                        (*rd_cur).y_ac_levels[n][0] = 0;
                        top_nz[x] = non_zero;
                        left = non_zero;
                        nz |= non_zero << n as c_int;
                        ac_cost += block_cost;
                        n += 1;
                    }
                    left_nz[y] = left;
                }
            }

            (*it).top_nz[0] = top_nz[0];
            (*it).top_nz[1] = top_nz[1];
            (*it).top_nz[2] = top_nz[2];
            (*it).top_nz[3] = top_nz[3];
            (*it).left_nz[0] = left_nz[0];
            (*it).left_nz[1] = left_nz[1];
            (*it).left_nz[2] = left_nz[2];
            (*it).left_nz[3] = left_nz[3];

            let (dc_v0, dc_v1) = ftransform_wht_dense_regs_neon(dc_in.as_ptr());
            let (dc_deq0, dc_deq1, dc_zz0, dc_zz1, dc_nz_nib) =
                do_quantize_block_regs_neon::<false>(dc_v0, dc_v1, y2_mtx);
            let dc_lvl_ptr = (*rd_cur).y_dc_levels.as_mut_ptr();
            vst1q_s16(dc_lvl_ptr, dc_zz0);
            vst1q_s16(dc_lvl_ptr.add(8), dc_zz1);
            let dc_cost = if dc_nz_nib != 0 {
                nz |= 1 << 24;
                let last = ((63 - dc_nz_nib.leading_zeros()) >> 2) as usize;
                residual_cost_block_known_last::<0>(dc_ctx, dc_lvl_ptr, last, dc_prob, dc_costs)
            } else {
                let dc_p0 = *(*dc_prob).get_unchecked(dc_ctx).get_unchecked(0);
                vp8_bit_cost(0, dc_p0)
            };
            (*rd_cur).nz = nz as u32;

            if flat {
                flat = (nz & 0xffff) == 0;
            }

            let h = *VP8FixedCostsI16.get_unchecked(mode as usize) as i64;
            let r = (ac_cost + dc_cost) as i64;
            let rate_term = (r + h) * lambda;
            if mode > 0 && rate_term >= (*rd_best).score {
                continue;
            }

            let dc_out = if dc_nz_nib != 0 {
                transform_wht_dense_regs_neon(dc_deq0, dc_deq1)
            } else {
                [0i16; 16]
            };
            let mut d: i64 = 0;
            for n in (0..16).step_by(2) {
                let scan = *VP8Scan.get_unchecked(n) as usize;
                let p0 = tmp_buf_ptr.add(n).cast::<i16>();
                let p1 = tmp_buf_ptr.add(n + 1).cast::<i16>();
                d += itransform_two_and_sse_neon(
                    src.add(scan),
                    ref_.add(scan),
                    vld1q_s16(p0),
                    vld1q_s16(p0.add(8)),
                    vld1q_s16(p1),
                    vld1q_s16(p1.add(8)),
                    true,
                    *dc_out.get_unchecked(n),
                    *dc_out.get_unchecked(n + 1),
                    (nz & (1 << n)) == 0,
                    (nz & (1 << (n + 1))) == 0,
                    tmp_dst.add(scan),
                ) as i64;
            }
            let d_eff = if flat { d * 2 } else { d };
            let score_no_sd = rate_term + RD_DISTO_MULT as ScoreT * d_eff;
            if mode > 0 && score_no_sd >= (*rd_best).score {
                continue;
            }
            let mut sd = if tlambda != 0 {
                if !src_wht_valid {
                    for i in 0..16 {
                        let scan = *VP8Scan.get_unchecked(i) as usize;
                        *src_wht.get_unchecked_mut(i) =
                            wht_score_4x4_regs_neon(load_4x4_u8_neon(src.add(scan)), d4_w);
                    }
                    src_wht_valid = true;
                }
                let mut disto_sum = 0i32;
                for i in 0..16 {
                    let scan = *VP8Scan.get_unchecked(i) as usize;
                    let b_wht =
                        wht_score_4x4_regs_neon(load_4x4_u8_neon(tmp_dst.add(scan)), d4_w);
                    disto_sum += (*src_wht.get_unchecked(i) - b_wht).abs() >> 5;
                }
                mult_8b(tlambda, disto_sum) as i64
            } else {
                0
            };
            if flat {
                sd *= 2;
            }
            let score = score_no_sd + RD_DISTO_MULT as ScoreT * sd;

            if mode == 0 || score < (*rd_best).score {
                (*rd_cur).d = d_eff;
                (*rd_cur).sd = sd;
                (*rd_cur).h = h;
                (*rd_cur).r = r;
                (*rd_cur).score = score;
                mem::swap(&mut rd_cur, &mut rd_best);
                swap_out(it);
            }
        }
        if rd_best != rd {
            (*rd).d = (*rd_best).d;
            (*rd).sd = (*rd_best).sd;
            (*rd).h = (*rd_best).h;
            (*rd).r = (*rd_best).r;
            (*rd).score = (*rd_best).score;
            (*rd).mode_i16 = (*rd_best).mode_i16;
            (*rd).nz = (*rd_best).nz;
            ptr::copy_nonoverlapping(
                (*rd_best).y_dc_levels.as_ptr(),
                (*rd).y_dc_levels.as_mut_ptr(),
                16,
            );
            ptr::copy_nonoverlapping(
                (*rd_best).y_ac_levels.as_ptr(),
                (*rd).y_ac_levels.as_mut_ptr(),
                16,
            );
        }
        set_rd_score((*dqm).lambda_mode, rd);
        vp8_set_intra16_mode(it, (*rd).mode_i16);

        if ((*rd).nz & 0x100ffff) == 0x1000000 && (*rd).d > (*dqm).min_disto as i64 {
            store_max_delta(&mut *dqm, &(*rd).y_dc_levels);
        }
    }
}

fn pick_best_intra_16(it: *mut VP8EncIterator, rd: *mut VP8ModeScore) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { pick_best_intra_16_neon(it, rd) };
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("sse4.1")
        && std::arch::is_x86_feature_detected!("popcnt")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("lzcnt")
    {
        // SAFETY: Runtime CPU detection confirmed AVX2+SSE4.1+POPCNT+BMI1+BMI2+LZCNT.
        unsafe { pick_best_intra_16_avx2(it, rd) };
        return;
    }
    unsafe {
        let enc = (*it).enc;
        // Keep as a raw pointer: helpers in this call stack access `(*enc).dqm`
        // via `it`, so holding `&mut` across calls causes aliasing UB.
        let dqm = &raw mut (*enc).dqm[(*(*it).mb).segment() as usize];
        let lambda = (*dqm).lambda_i16 as ScoreT;
        let tlambda = (*dqm).tlambda;
        let src: *mut u8 = (*it).yuv_in.add(Y_OFF_ENC);
        let sse16x16 = VP8SSE16x16.expect("VP8SSE16x16 must be set");
        let tdisto16x16 = VP8TDisto16x16.expect("VP8TDisto16x16 must be set");
        let do_trellis = DO_TRELLIS_I16 && (*it).do_trellis != 0;
        let mut rd_tmp = mem::MaybeUninit::<VP8ModeScore>::uninit();
        let mut rd_cur: *mut VP8ModeScore = rd_tmp.as_mut_ptr();
        let mut rd_best: *mut VP8ModeScore = rd;
        let mut flat = is_flat_source_16(src);

        (*rd).mode_i16 = -1;
        for mode in 0..NUM_PRED_MODES as c_int {
            let tmp_dst: *mut u8 = (*it).yuv_out2.add(Y_OFF_ENC); // scratch buffer
            (*rd_cur).mode_i16 = mode;

            // Reconstruct
            let (nz, ac_cost) = reconstruct_intra_16::<true>(it, rd_cur, tmp_dst, mode);
            (*rd_cur).nz = nz as u32;

            // Measure RD-score
            let d = sse16x16(src, tmp_dst) as i64;
            let h = *VP8FixedCostsI16.get_unchecked(mode as usize) as i64;
            let r = if do_trellis {
                // AC cost was already accumulated during trellis quantization;
                // only the single 4x4 DC block cost remains.
                let dc_prob = (*enc).proba.coeffs[1].as_ptr();
                let dc_costs = (*enc).proba.remapped_costs[1].as_ptr();
                let dc_ctx = ((*it).top_nz[8] + (*it).left_nz[8]) as usize;
                let dc_p0 = *(*dc_prob).get_unchecked(dc_ctx).get_unchecked(0);
                let dc_cost = if (nz & (1 << 24)) == 0 {
                    vp8_bit_cost(0, dc_p0)
                } else {
                    let coeffs = (*rd_cur).y_dc_levels.as_ptr();
                    let mut last = 15usize;
                    while last > 0 && *coeffs.add(last) == 0 {
                        last -= 1;
                    }
                    let mut cost = if dc_ctx == 0 { vp8_bit_cost(1, dc_p0) } else { 0 };
                    let mut t = *(*dc_costs).get_unchecked(dc_ctx);
                    let mut n = 0usize;
                    while n < last {
                        let v = (*coeffs.add(n)).unsigned_abs() as usize;
                        let clamped = if v > MAX_VARIABLE_LEVEL { MAX_VARIABLE_LEVEL } else { v };
                        let flevel = if v > MAX_LEVEL { MAX_LEVEL } else { v };
                        cost += *VP8_LEVEL_FIXED_COSTS.get_unchecked(flevel) as c_int
                            + *t.add(clamped) as c_int;
                        let ctx = if v > 2 { 2 } else { v };
                        n += 1;
                        t = *(*dc_costs.add(n)).get_unchecked(ctx);
                    }
                    let v = (*coeffs.add(last)).unsigned_abs() as usize;
                    let clamped = if v > MAX_VARIABLE_LEVEL { MAX_VARIABLE_LEVEL } else { v };
                    let flevel = if v > MAX_LEVEL { MAX_LEVEL } else { v };
                    cost += *VP8_LEVEL_FIXED_COSTS.get_unchecked(flevel) as c_int
                        + *t.add(clamped) as c_int;
                    if last < 15 {
                        let b = usize::from(*VP8_ENC_BANDS.get_unchecked(last + 1));
                        let ctx = if v == 1 { 1 } else { 2 };
                        cost += vp8_bit_cost(
                            0,
                            *(*dc_prob.add(b)).get_unchecked(ctx).get_unchecked(0),
                        );
                    }
                    cost
                };
                (ac_cost + dc_cost) as i64
            } else {
                vp8_get_cost_luma16(it, rd_cur) as i64
            };
            let mut d_eff = d;
            if flat {
                // refine the first impression (which was in pixel space):
                // FLATNESS_LIMIT_I16 == 0, so all 16 AC blocks are zero iff (nz & 0xffff) == 0.
                flat = (nz & 0xffff) == 0;
                if flat {
                    // Block is very flat. We put emphasis on the distortion being very low!
                    d_eff *= 2;
                }
            }
            let score_no_sd = (r + h) * lambda + RD_DISTO_MULT as ScoreT * d_eff;
            if mode > 0 && score_no_sd >= (*rd_best).score {
                continue;
            }
            let mut sd = if tlambda != 0 {
                mult_8b(tlambda, tdisto16x16(src, tmp_dst, &WEIGHT_Y[0])) as i64
            } else {
                0
            };
            if flat {
                sd *= 2;
            }
            let score = score_no_sd + RD_DISTO_MULT as ScoreT * sd;

            // Since we always examine Intra16 first, we can overwrite *rd directly.
            if mode == 0 || score < (*rd_best).score {
                (*rd_cur).d = d_eff;
                (*rd_cur).sd = sd;
                (*rd_cur).h = h;
                (*rd_cur).r = r;
                (*rd_cur).score = score;
                mem::swap(&mut rd_cur, &mut rd_best);
                swap_out(it);
            }
        }
        if rd_best != rd {
            (*rd).d = (*rd_best).d;
            (*rd).sd = (*rd_best).sd;
            (*rd).h = (*rd_best).h;
            (*rd).r = (*rd_best).r;
            (*rd).score = (*rd_best).score;
            (*rd).mode_i16 = (*rd_best).mode_i16;
            (*rd).nz = (*rd_best).nz;
            ptr::copy_nonoverlapping(
                (*rd_best).y_dc_levels.as_ptr(),
                (*rd).y_dc_levels.as_mut_ptr(),
                16,
            );
            ptr::copy_nonoverlapping(
                (*rd_best).y_ac_levels.as_ptr(),
                (*rd).y_ac_levels.as_mut_ptr(),
                16,
            );
        }
        set_rd_score((*dqm).lambda_mode, rd); // finalize score for mode decision.
        vp8_set_intra16_mode(it, (*rd).mode_i16);

        // we have a blocky macroblock (only DCs are non-zero) with fairly high
        // distortion, record max delta so we can later adjust the minimal filtering
        // strength needed to smooth these blocks out.
        if ((*rd).nz & 0x100ffff) == 0x1000000 && (*rd).d > (*dqm).min_disto as i64 {
            store_max_delta(&mut *dqm, &(*rd).y_dc_levels);
        }
    }
}

//------------------------------------------------------------------------------

/// Returns the cost array corresponding to the surrounding prediction modes.
fn get_cost_mode_i4(it: *mut VP8EncIterator, modes: *const u8) -> *const u16 {
    unsafe {
        let preds_w = (*(*it).enc).preds_w;
        let x = ((*it).i4 & 3);
        let y = ((*it).i4 >> 2);
        let left = if x == 0 {
            *(*it).preds.offset((y * preds_w - 1) as isize) as usize
        } else {
            *modes.add(((*it).i4 - 1) as usize) as usize
        };
        let top = if y == 0 {
            *(*it).preds.offset((-preds_w + x) as isize) as usize
        } else {
            *modes.add(((*it).i4 - 4) as usize) as usize
        };
        &VP8FixedCostsI4[top][left][0]
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,sse4.1,popcnt,bmi1,bmi2,lzcnt")]
unsafe fn pick_best_intra_4_avx2(it: *mut VP8EncIterator, rd: *mut VP8ModeScore) -> c_int {
    use crate::dsp::{
        do_quantize_block_regs_avx2, ftransform_regs_avx2, itransform_one_regs_avx2,
        load_4x4_u8_avx2, prep_ftransform_src_avx2, sse4x4_regs_avx2, store_4x4_u8_avx2,
        wht_score_4x4_regs_avx2,
    };
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi16, _mm256_cvtepu8_epi16, _mm256_loadu_si256,
        _mm256_movemask_epi8, _mm256_setzero_si256, _mm256_storeu_si256, _mm_setzero_si128,
    };

    unsafe {
        let enc = (*it).enc;
        let dqm = &raw mut (*enc).dqm[(*(*it).mb).segment() as usize];
        let lambda = (*dqm).lambda_i4 as ScoreT;
        let lambda_mode = (*dqm).lambda_mode as ScoreT;
        let tlambda = (*dqm).tlambda;
        let src0: *mut u8 = (*it).yuv_in.add(Y_OFF_ENC);
        let best_blocks: *mut u8 = (*it).yuv_out2.add(Y_OFF_ENC);
        let mut total_header_bits = 0;

        if (*enc).max_i4_header_bits == 0 {
            return 0;
        }

        let do_trellis = DO_TRELLIS_I4 && (*it).do_trellis != 0;
        let y1_mtx = &raw const (*dqm).y1;
        let y1_sharpen = (*y1_mtx).sharpen.as_ptr();
        let lambda_trellis = (*dqm).lambda_trellis_i4;
        let yuv_p = (*it).yuv_p;
        let i4_prob = (*enc).proba.coeffs[3].as_ptr();
        let i4_costs = (*enc).proba.remapped_costs[3].as_ptr();
        let i4_probas = (*enc).proba.coeffs.get_unchecked(3).get_unchecked(0);
        let w_all = _mm256_loadu_si256(WEIGHT_Y.as_ptr() as *const __m256i);
        let zero_256 = _mm256_setzero_si256();

        let mut best_d: ScoreT = 0;
        let mut best_sd: ScoreT = 0;
        let mut best_r: ScoreT = 0;
        let mut best_h: ScoreT = 211;
        let mut best_nz: u32 = 0;
        let mut best_score: ScoreT = best_h * lambda_mode;
        let mut best_y_ac_levels = mem::MaybeUninit::<[[i16; 16]; 16]>::uninit();
        let best_y_ac_ptr = best_y_ac_levels.as_mut_ptr().cast::<[i16; 16]>();
        let mut tmp_levels = mem::MaybeUninit::<[i16; 16]>::uninit();
        let tmp_levels_ptr = tmp_levels.as_mut_ptr().cast::<i16>();
        let mut tmp_coeffs = mem::MaybeUninit::<[i16; 16]>::uninit();
        let tmp_coeffs_ptr = tmp_coeffs.as_mut_ptr().cast::<i16>();

        vp8_iterator_start_i4(it);
        loop {
            const NUM_BLOCKS: c_int = 1;
            let i4 = (*it).i4 as usize;
            let mut i4_d: ScoreT = 0;
            let mut i4_sd: ScoreT = 0;
            let mut i4_r: ScoreT = 0;
            let mut i4_h: ScoreT = 0;
            let mut i4_nz: u32 = 0;
            let mut i4_score: ScoreT = MAX_COST;
            let mut best_mode = -1;
            let scan_off = *VP8Scan.get_unchecked(i4) as usize;
            let src: *mut u8 = src0.add(scan_off);
            let mode_costs: *const u16 = get_cost_mode_i4(it, &(*rd).modes_i4[0]);
            let dst_slot: *mut u8 = best_blocks.add(scan_off);

            let src_u8 = load_4x4_u8_avx2(src);
            let src_16 = _mm256_cvtepu8_epi16(src_u8);
            let (src_ft_01, src_ft_23) = prep_ftransform_src_avx2(src_u8);
            let mut src_wht_valid = false;
            let mut src_wht_score: i32 = 0;
            let mut best_pixels = _mm_setzero_si128();
            let mut best_levels = zero_256;

            let x = i4 & 3;
            let y = i4 >> 2;
            let ctx: c_int = *(*it).top_nz.get_unchecked(x) + *(*it).left_nz.get_unchecked(y);
            let p0 = *i4_probas.get_unchecked(ctx as usize).get_unchecked(0);
            let skip_r = vp8_bit_cost(0, p0) as i64;
            let nz_min_r = vp8_bit_cost(1, p0) as i64;
            let min_r = if skip_r < nz_min_r { skip_r } else { nz_min_r };

            make_intra_4_preds(it);
            for mode in 0..NUM_BMODES as c_int {
                let h = *mode_costs.add(mode as usize) as i64;
                if best_mode >= 0 && (h + min_r) * lambda >= i4_score {
                    continue;
                }

                let ref_ = yuv_p.add(*VP8I4ModeOffsets.get_unchecked(mode as usize) as usize);
                let ref_u8 = load_4x4_u8_avx2(ref_);
                let coeffs_v = ftransform_regs_avx2(src_ft_01, src_ft_23, ref_u8);

                if do_trellis {
                    _mm256_storeu_si256(tmp_coeffs_ptr as *mut __m256i, coeffs_v);
                    let (nz_ret, trellis_r) = trellis_quantize_block_avx2::<0, true, true>(
                        enc,
                        tmp_coeffs_ptr,
                        tmp_levels_ptr,
                        ctx,
                        CoefficientType::TypeI4AC as c_int,
                        y1_mtx,
                        lambda_trellis,
                    );
                    if nz_ret == 0 {
                        let r = (if mode > 0 { FLATNESS_PENALTY as i64 } else { 0 }) + skip_r;
                        let rate_term = (r + h) * lambda;
                        if best_mode >= 0 && rate_term >= i4_score {
                            continue;
                        }
                        let d = sse4x4_regs_avx2(src_16, ref_u8) as i64;
                        let score_no_sd = rate_term + RD_DISTO_MULT as ScoreT * d;
                        if best_mode >= 0 && score_no_sd >= i4_score {
                            continue;
                        }
                        let sd = if tlambda != 0 {
                            if !src_wht_valid {
                                src_wht_score = wht_score_4x4_regs_avx2(src_u8, w_all);
                                src_wht_valid = true;
                            }
                            let b_wht = wht_score_4x4_regs_avx2(ref_u8, w_all);
                            mult_8b(tlambda, (src_wht_score - b_wht).abs() >> 5) as i64
                        } else {
                            0
                        };
                        let score = score_no_sd + RD_DISTO_MULT as ScoreT * sd;
                        if best_mode < 0 || score < i4_score {
                            i4_d = d;
                            i4_sd = sd;
                            i4_r = r;
                            i4_h = h;
                            i4_nz = 0;
                            i4_score = score;
                            best_mode = mode;
                            best_pixels = ref_u8;
                        }
                    } else {
                        let r_flat = if mode > 0 && nz_ret <= FLATNESS_LIMIT_I4 + 1 {
                            (FLATNESS_PENALTY * NUM_BLOCKS) as i64
                        } else {
                            0
                        };
                        let r = r_flat + trellis_r as i64;
                        let rate_term = (r + h) * lambda;
                        if best_mode >= 0 && rate_term >= i4_score {
                            continue;
                        }
                        let dequant_v = _mm256_loadu_si256(tmp_coeffs_ptr as *const __m256i);
                        let recon_u8 = itransform_one_regs_avx2(ref_u8, dequant_v);
                        let d = sse4x4_regs_avx2(src_16, recon_u8) as i64;
                        let score_no_sd = rate_term + RD_DISTO_MULT as ScoreT * d;
                        if best_mode >= 0 && score_no_sd >= i4_score {
                            continue;
                        }
                        let sd = if tlambda != 0 {
                            if !src_wht_valid {
                                src_wht_score = wht_score_4x4_regs_avx2(src_u8, w_all);
                                src_wht_valid = true;
                            }
                            let b_wht = wht_score_4x4_regs_avx2(recon_u8, w_all);
                            mult_8b(tlambda, (src_wht_score - b_wht).abs() >> 5) as i64
                        } else {
                            0
                        };
                        let score = score_no_sd + RD_DISTO_MULT as ScoreT * sd;
                        if best_mode < 0 || score < i4_score {
                            i4_d = d;
                            i4_sd = sd;
                            i4_r = r;
                            i4_h = h;
                            i4_nz = 1u32 << i4;
                            i4_score = score;
                            best_mode = mode;
                            best_pixels = recon_u8;
                            best_levels = _mm256_loadu_si256(tmp_levels_ptr as *const __m256i);
                        }
                    }
                } else {
                    let (dequant_v, levels_z, is_nz) =
                        do_quantize_block_regs_avx2(coeffs_v, y1_sharpen, y1_mtx);
                    if !is_nz {
                        let r = (if mode > 0 { FLATNESS_PENALTY as i64 } else { 0 }) + skip_r;
                        let rate_term = (r + h) * lambda;
                        if best_mode >= 0 && rate_term >= i4_score {
                            continue;
                        }
                        let d = sse4x4_regs_avx2(src_16, ref_u8) as i64;
                        let score_no_sd = rate_term + RD_DISTO_MULT as ScoreT * d;
                        if best_mode >= 0 && score_no_sd >= i4_score {
                            continue;
                        }
                        let sd = if tlambda != 0 {
                            if !src_wht_valid {
                                src_wht_score = wht_score_4x4_regs_avx2(src_u8, w_all);
                                src_wht_valid = true;
                            }
                            let b_wht = wht_score_4x4_regs_avx2(ref_u8, w_all);
                            mult_8b(tlambda, (src_wht_score - b_wht).abs() >> 5) as i64
                        } else {
                            0
                        };
                        let score = score_no_sd + RD_DISTO_MULT as ScoreT * sd;
                        if best_mode < 0 || score < i4_score {
                            i4_d = d;
                            i4_sd = sd;
                            i4_r = r;
                            i4_h = h;
                            i4_nz = 0;
                            i4_score = score;
                            best_mode = mode;
                            best_pixels = ref_u8;
                        }
                    } else {
                        let eq = _mm256_cmpeq_epi16(levels_z, zero_256);
                        let nz_bytes = !(_mm256_movemask_epi8(eq) as u32);
                        let r_flat = if mode > 0 {
                            let nz_ac_bytes = nz_bytes & !0x3u32;
                            if nz_ac_bytes.count_ones() <= (FLATNESS_LIMIT_I4 as u32) * 2 {
                                (FLATNESS_PENALTY * NUM_BLOCKS) as i64
                            } else {
                                0
                            }
                        } else {
                            0
                        };
                        let min_rate_term = (r_flat + nz_min_r + h) * lambda;
                        if best_mode >= 0 && min_rate_term >= i4_score {
                            continue;
                        }
                        let recon_u8 = itransform_one_regs_avx2(ref_u8, dequant_v);
                        let d = sse4x4_regs_avx2(src_16, recon_u8) as i64;
                        let disto_d = RD_DISTO_MULT as ScoreT * d;
                        if best_mode >= 0 && min_rate_term + disto_d >= i4_score {
                            continue;
                        }
                        _mm256_storeu_si256(tmp_levels_ptr as *mut __m256i, levels_z);
                        let last = ((31 - nz_bytes.leading_zeros()) >> 1) as usize;
                        let r = r_flat
                            + crate::enc::cost_enc_impl::residual_cost_block_known_last::<0>(
                                ctx as usize,
                                tmp_levels_ptr,
                                last,
                                i4_prob,
                                i4_costs,
                            ) as i64;
                        let score_no_sd = (r + h) * lambda + disto_d;
                        if best_mode >= 0 && score_no_sd >= i4_score {
                            continue;
                        }
                        let sd = if tlambda != 0 {
                            if !src_wht_valid {
                                src_wht_score = wht_score_4x4_regs_avx2(src_u8, w_all);
                                src_wht_valid = true;
                            }
                            let b_wht = wht_score_4x4_regs_avx2(recon_u8, w_all);
                            mult_8b(tlambda, (src_wht_score - b_wht).abs() >> 5) as i64
                        } else {
                            0
                        };
                        let score = score_no_sd + RD_DISTO_MULT as ScoreT * sd;
                        if best_mode < 0 || score < i4_score {
                            i4_d = d;
                            i4_sd = sd;
                            i4_r = r;
                            i4_h = h;
                            i4_nz = 1u32 << i4;
                            i4_score = score;
                            best_mode = mode;
                            best_pixels = recon_u8;
                            best_levels = levels_z;
                        }
                    }
                }
            }
            let block_score =
                (i4_r + i4_h) * lambda_mode + RD_DISTO_MULT as ScoreT * (i4_d + i4_sd);
            best_d += i4_d;
            best_sd += i4_sd;
            best_r += i4_r;
            best_h += i4_h;
            best_nz |= i4_nz;
            best_score += block_score;
            if best_score >= (*rd).score {
                return 0;
            }
            total_header_bits += i4_h as c_int;
            if total_header_bits > (*enc).max_i4_header_bits {
                return 0;
            }
            store_4x4_u8_avx2(dst_slot, best_pixels);
            _mm256_storeu_si256(
                best_y_ac_ptr.add(i4) as *mut __m256i,
                if i4_nz != 0 { best_levels } else { zero_256 },
            );
            *(*rd).modes_i4.get_unchecked_mut(i4) = best_mode as u8;
            let nz = if i4_nz != 0 { 1 } else { 0 };
            *(*it).top_nz.get_unchecked_mut(x) = nz;
            *(*it).left_nz.get_unchecked_mut(y) = nz;
            if vp8_iterator_rotate_i4(it, best_blocks) == 0 {
                break;
            }
        }

        (*rd).d = best_d;
        (*rd).sd = best_sd;
        (*rd).r = best_r;
        (*rd).h = best_h;
        (*rd).nz = best_nz;
        (*rd).score = best_score;
        vp8_set_intra4_mode(it, &(*rd).modes_i4[0]);
        swap_out(it);
        ptr::copy_nonoverlapping(best_y_ac_ptr, (*rd).y_ac_levels.as_mut_ptr(), 16);
    }
    1
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn pick_best_intra_4_neon(it: *mut VP8EncIterator, rd: *mut VP8ModeScore) -> c_int {
    use crate::dsp::{
        disto_load_w_pub_neon, do_quantize_block_regs_neon, ftransform_regs_neon,
        itransform_one_regs_known_neon, itransform_one_regs_neon, load_4x4_u8_neon,
        sse4x4_regs_neon, store_4x4_u8_neon, wht_score_4x4_regs_neon,
    };
    use std::arch::aarch64::{vdupq_n_s16, vdupq_n_u8, vld1q_s16, vst1q_s16};

    unsafe {
        let enc = (*it).enc;
        let dqm = &raw mut (*enc).dqm[(*(*it).mb).segment() as usize];
        let lambda = (*dqm).lambda_i4 as ScoreT;
        let lambda_mode = (*dqm).lambda_mode as ScoreT;
        let tlambda = (*dqm).tlambda;
        let src0: *mut u8 = (*it).yuv_in.add(Y_OFF_ENC);
        let best_blocks: *mut u8 = (*it).yuv_out2.add(Y_OFF_ENC);
        let mut total_header_bits = 0;

        if (*enc).max_i4_header_bits == 0 {
            return 0;
        }

        let do_trellis = DO_TRELLIS_I4 && (*it).do_trellis != 0;
        let y1_mtx = &raw const (*dqm).y1;
        let lambda_trellis = (*dqm).lambda_trellis_i4;
        let yuv_p = (*it).yuv_p;
        let i4_prob = (*enc).proba.coeffs[3].as_ptr();
        let i4_costs = (*enc).proba.remapped_costs[3].as_ptr();
        let i4_probas = (*enc).proba.coeffs.get_unchecked(3).get_unchecked(0);
        let d4_w = disto_load_w_pub_neon(WEIGHT_Y.as_ptr());
        let zero_s16 = vdupq_n_s16(0);

        let mut best_d: ScoreT = 0;
        let mut best_sd: ScoreT = 0;
        let mut best_r: ScoreT = 0;
        let mut best_h: ScoreT = 211;
        let mut best_nz: u32 = 0;
        let mut best_score: ScoreT = best_h * lambda_mode;
        let mut best_y_ac_levels = mem::MaybeUninit::<[[i16; 16]; 16]>::uninit();
        let best_y_ac_ptr = best_y_ac_levels.as_mut_ptr().cast::<[i16; 16]>();
        let mut tmp_levels = mem::MaybeUninit::<[i16; 16]>::uninit();
        let tmp_levels_ptr = tmp_levels.as_mut_ptr().cast::<i16>();
        let mut tmp_coeffs = mem::MaybeUninit::<[i16; 16]>::uninit();
        let tmp_coeffs_ptr = tmp_coeffs.as_mut_ptr().cast::<i16>();

        vp8_iterator_start_i4(it);
        loop {
            const NUM_BLOCKS: c_int = 1;
            let i4 = (*it).i4 as usize;
            let mut i4_d: ScoreT = 0;
            let mut i4_sd: ScoreT = 0;
            let mut i4_r: ScoreT = 0;
            let mut i4_h: ScoreT = 0;
            let mut i4_nz: u32 = 0;
            let mut i4_score: ScoreT = MAX_COST;
            let mut best_mode = -1;
            let scan_off = *VP8Scan.get_unchecked(i4) as usize;
            let src: *mut u8 = src0.add(scan_off);
            let mode_costs: *const u16 = get_cost_mode_i4(it, &(*rd).modes_i4[0]);
            let dst_slot: *mut u8 = best_blocks.add(scan_off);

            let src_u8 = load_4x4_u8_neon(src);
            let mut src_wht_valid = false;
            let mut src_wht_score: i32 = 0;
            let mut best_pixels = vdupq_n_u8(0);
            let mut best_lvl0 = zero_s16;
            let mut best_lvl1 = zero_s16;

            let x = i4 & 3;
            let y = i4 >> 2;
            let ctx: c_int = *(*it).top_nz.get_unchecked(x) + *(*it).left_nz.get_unchecked(y);
            let p0 = *i4_probas.get_unchecked(ctx as usize).get_unchecked(0);
            let skip_r = vp8_bit_cost(0, p0) as i64;
            let nz_min_r = vp8_bit_cost(1, p0) as i64;
            let min_r = if skip_r < nz_min_r { skip_r } else { nz_min_r };

            make_intra_4_preds(it);
            for mode in 0..NUM_BMODES as c_int {
                let h = *mode_costs.add(mode as usize) as i64;
                if best_mode >= 0 && (h + min_r) * lambda >= i4_score {
                    continue;
                }

                let ref_ = yuv_p.add(*VP8I4ModeOffsets.get_unchecked(mode as usize) as usize);
                let ref_u8 = load_4x4_u8_neon(ref_);
                let (c0, c1) = ftransform_regs_neon(src_u8, ref_u8);

                if do_trellis {
                    vst1q_s16(tmp_coeffs_ptr, c0);
                    vst1q_s16(tmp_coeffs_ptr.add(8), c1);
                    let (nz_ret, trellis_r) = trellis_quantize_block_neon::<0, true, true>(
                        enc,
                        tmp_coeffs_ptr,
                        tmp_levels_ptr,
                        ctx,
                        CoefficientType::TypeI4AC as c_int,
                        y1_mtx,
                        lambda_trellis,
                    );
                    if nz_ret == 0 {
                        let r = (if mode > 0 { FLATNESS_PENALTY as i64 } else { 0 }) + skip_r;
                        let rate_term = (r + h) * lambda;
                        if best_mode >= 0 && rate_term >= i4_score {
                            continue;
                        }
                        let d = sse4x4_regs_neon(src_u8, ref_u8) as i64;
                        let score_no_sd = rate_term + RD_DISTO_MULT as ScoreT * d;
                        if best_mode >= 0 && score_no_sd >= i4_score {
                            continue;
                        }
                        let sd = if tlambda != 0 {
                            if !src_wht_valid {
                                src_wht_score = wht_score_4x4_regs_neon(src_u8, d4_w);
                                src_wht_valid = true;
                            }
                            let b_wht = wht_score_4x4_regs_neon(ref_u8, d4_w);
                            mult_8b(tlambda, (src_wht_score - b_wht).abs() >> 5) as i64
                        } else {
                            0
                        };
                        let score = score_no_sd + RD_DISTO_MULT as ScoreT * sd;
                        if best_mode < 0 || score < i4_score {
                            i4_d = d;
                            i4_sd = sd;
                            i4_r = r;
                            i4_h = h;
                            i4_nz = 0;
                            i4_score = score;
                            best_mode = mode;
                            best_pixels = ref_u8;
                        }
                    } else {
                        let r_flat = if mode > 0 && nz_ret <= FLATNESS_LIMIT_I4 + 1 {
                            (FLATNESS_PENALTY * NUM_BLOCKS) as i64
                        } else {
                            0
                        };
                        let r = r_flat + trellis_r as i64;
                        let rate_term = (r + h) * lambda;
                        if best_mode >= 0 && rate_term >= i4_score {
                            continue;
                        }
                        let recon_u8 = itransform_one_regs_neon(
                            ref_u8,
                            vld1q_s16(tmp_coeffs_ptr),
                            vld1q_s16(tmp_coeffs_ptr.add(8)),
                        );
                        let d = sse4x4_regs_neon(src_u8, recon_u8) as i64;
                        let score_no_sd = rate_term + RD_DISTO_MULT as ScoreT * d;
                        if best_mode >= 0 && score_no_sd >= i4_score {
                            continue;
                        }
                        let sd = if tlambda != 0 {
                            if !src_wht_valid {
                                src_wht_score = wht_score_4x4_regs_neon(src_u8, d4_w);
                                src_wht_valid = true;
                            }
                            let b_wht = wht_score_4x4_regs_neon(recon_u8, d4_w);
                            mult_8b(tlambda, (src_wht_score - b_wht).abs() >> 5) as i64
                        } else {
                            0
                        };
                        let score = score_no_sd + RD_DISTO_MULT as ScoreT * sd;
                        if best_mode < 0 || score < i4_score {
                            i4_d = d;
                            i4_sd = sd;
                            i4_r = r;
                            i4_h = h;
                            i4_nz = 1u32 << i4;
                            i4_score = score;
                            best_mode = mode;
                            best_pixels = recon_u8;
                            best_lvl0 = vld1q_s16(tmp_levels_ptr);
                            best_lvl1 = vld1q_s16(tmp_levels_ptr.add(8));
                        }
                    }
                } else {
                    let (deq0, deq1, zz0, zz1, nz_nib) =
                        do_quantize_block_regs_neon::<true>(c0, c1, y1_mtx);
                    if nz_nib == 0 {
                        let r = (if mode > 0 { FLATNESS_PENALTY as i64 } else { 0 }) + skip_r;
                        let rate_term = (r + h) * lambda;
                        if best_mode >= 0 && rate_term >= i4_score {
                            continue;
                        }
                        let d = sse4x4_regs_neon(src_u8, ref_u8) as i64;
                        let score_no_sd = rate_term + RD_DISTO_MULT as ScoreT * d;
                        if best_mode >= 0 && score_no_sd >= i4_score {
                            continue;
                        }
                        let sd = if tlambda != 0 {
                            if !src_wht_valid {
                                src_wht_score = wht_score_4x4_regs_neon(src_u8, d4_w);
                                src_wht_valid = true;
                            }
                            let b_wht = wht_score_4x4_regs_neon(ref_u8, d4_w);
                            mult_8b(tlambda, (src_wht_score - b_wht).abs() >> 5) as i64
                        } else {
                            0
                        };
                        let score = score_no_sd + RD_DISTO_MULT as ScoreT * sd;
                        if best_mode < 0 || score < i4_score {
                            i4_d = d;
                            i4_sd = sd;
                            i4_r = r;
                            i4_h = h;
                            i4_nz = 0;
                            i4_score = score;
                            best_mode = mode;
                            best_pixels = ref_u8;
                        }
                    } else {
                        let ac_bits = nz_nib & 0x1111_1111_1111_1110u64;
                        let ac_b1 = ac_bits & ac_bits.wrapping_sub(1);
                        let ac_b2 = ac_b1 & ac_b1.wrapping_sub(1);
                        let r_flat = if mode > 0 && (ac_b2 & ac_b2.wrapping_sub(1)) == 0 {
                            (FLATNESS_PENALTY * NUM_BLOCKS) as i64
                        } else {
                            0
                        };
                        let min_rate_term = (r_flat + nz_min_r + h) * lambda;
                        if best_mode >= 0 && min_rate_term >= i4_score {
                            continue;
                        }
                        let recon_u8 =
                            itransform_one_regs_known_neon(ref_u8, deq0, deq1, ac_bits == 0);
                        let d = sse4x4_regs_neon(src_u8, recon_u8) as i64;
                        let disto_d = RD_DISTO_MULT as ScoreT * d;
                        if best_mode >= 0 && min_rate_term + disto_d >= i4_score {
                            continue;
                        }
                        vst1q_s16(tmp_levels_ptr, zz0);
                        vst1q_s16(tmp_levels_ptr.add(8), zz1);
                        let last = ((63 - nz_nib.leading_zeros()) >> 2) as usize;
                        let r = r_flat
                            + crate::enc::cost_enc_impl::residual_cost_block_known_last::<0>(
                                ctx as usize,
                                tmp_levels_ptr,
                                last,
                                i4_prob,
                                i4_costs,
                            ) as i64;
                        let score_no_sd = (r + h) * lambda + disto_d;
                        if best_mode >= 0 && score_no_sd >= i4_score {
                            continue;
                        }
                        let sd = if tlambda != 0 {
                            if !src_wht_valid {
                                src_wht_score = wht_score_4x4_regs_neon(src_u8, d4_w);
                                src_wht_valid = true;
                            }
                            let b_wht = wht_score_4x4_regs_neon(recon_u8, d4_w);
                            mult_8b(tlambda, (src_wht_score - b_wht).abs() >> 5) as i64
                        } else {
                            0
                        };
                        let score = score_no_sd + RD_DISTO_MULT as ScoreT * sd;
                        if best_mode < 0 || score < i4_score {
                            i4_d = d;
                            i4_sd = sd;
                            i4_r = r;
                            i4_h = h;
                            i4_nz = 1u32 << i4;
                            i4_score = score;
                            best_mode = mode;
                            best_pixels = recon_u8;
                            best_lvl0 = zz0;
                            best_lvl1 = zz1;
                        }
                    }
                }
            }
            let block_score =
                (i4_r + i4_h) * lambda_mode + RD_DISTO_MULT as ScoreT * (i4_d + i4_sd);
            best_d += i4_d;
            best_sd += i4_sd;
            best_r += i4_r;
            best_h += i4_h;
            best_nz |= i4_nz;
            best_score += block_score;
            if best_score >= (*rd).score {
                return 0;
            }
            total_header_bits += i4_h as c_int;
            if total_header_bits > (*enc).max_i4_header_bits {
                return 0;
            }
            store_4x4_u8_neon(dst_slot, best_pixels);
            let dst_lvl = best_y_ac_ptr.add(i4).cast::<i16>();
            if i4_nz != 0 {
                vst1q_s16(dst_lvl, best_lvl0);
                vst1q_s16(dst_lvl.add(8), best_lvl1);
            } else {
                vst1q_s16(dst_lvl, zero_s16);
                vst1q_s16(dst_lvl.add(8), zero_s16);
            }
            *(*rd).modes_i4.get_unchecked_mut(i4) = best_mode as u8;
            let nz = if i4_nz != 0 { 1 } else { 0 };
            *(*it).top_nz.get_unchecked_mut(x) = nz;
            *(*it).left_nz.get_unchecked_mut(y) = nz;
            if vp8_iterator_rotate_i4(it, best_blocks) == 0 {
                break;
            }
        }

        (*rd).d = best_d;
        (*rd).sd = best_sd;
        (*rd).r = best_r;
        (*rd).h = best_h;
        (*rd).nz = best_nz;
        (*rd).score = best_score;
        vp8_set_intra4_mode(it, &(*rd).modes_i4[0]);
        swap_out(it);
        ptr::copy_nonoverlapping(best_y_ac_ptr, (*rd).y_ac_levels.as_mut_ptr(), 16);
    }
    1
}

fn pick_best_intra_4(it: *mut VP8EncIterator, rd: *mut VP8ModeScore) -> c_int {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        return unsafe { pick_best_intra_4_neon(it, rd) };
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("sse4.1")
        && std::arch::is_x86_feature_detected!("popcnt")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("lzcnt")
    {
        // SAFETY: Runtime CPU detection confirmed AVX2+SSE4.1+POPCNT+BMI1+BMI2+LZCNT.
        return unsafe { pick_best_intra_4_avx2(it, rd) };
    }
    unsafe {
        let enc = (*it).enc;
        // Keep as a raw pointer: helpers in this call stack access `(*enc).dqm`
        // via `it`, so holding `&mut` across calls causes aliasing UB.
        let dqm = &raw mut (*enc).dqm[(*(*it).mb).segment() as usize];
        let lambda = (*dqm).lambda_i4 as ScoreT;
        let lambda_mode = (*dqm).lambda_mode as ScoreT;
        let tlambda = (*dqm).tlambda;
        let src0: *mut u8 = (*it).yuv_in.add(Y_OFF_ENC);
        let best_blocks: *mut u8 = (*it).yuv_out2.add(Y_OFF_ENC);
        let mut total_header_bits = 0;

        if (*enc).max_i4_header_bits == 0 {
            return 0;
        }

        let ftransform = VP8FTransform.expect("VP8FTransform must be set");
        let itransform = VP8ITransform.expect("VP8ITransform must be set");
        let quantize_block = VP8EncQuantizeBlock.expect("VP8EncQuantizeBlock must be set");
        let sse4x4 = VP8SSE4x4.expect("VP8SSE4x4 must be set");
        let tdisto4x4 = VP8TDisto4x4.expect("VP8TDisto4x4 must be set");
        let copy4x4 = VP8Copy4x4.expect("VP8Copy4x4 must be set");
        let do_trellis = DO_TRELLIS_I4 && (*it).do_trellis != 0;
        let y1_mtx = &raw const (*dqm).y1;
        let lambda_trellis = (*dqm).lambda_trellis_i4;
        let yuv_p = (*it).yuv_p;
        let i4_prob = (*enc).proba.coeffs[3].as_ptr();
        let i4_costs = (*enc).proba.remapped_costs[3].as_ptr();
        let i4_probas = (*enc).proba.coeffs.get_unchecked(3).get_unchecked(0);

        // Accumulate scalar score fields directly instead of zero-initializing
        // full 880-byte VP8ModeScore structs 160+ times per macroblock.
        let mut best_d: ScoreT = 0;
        let mut best_sd: ScoreT = 0;
        let mut best_r: ScoreT = 0;
        let mut best_h: ScoreT = 211; // '211' is the value of vp8_bit_cost(0, 145)
        let mut best_nz: u32 = 0;
        let mut best_score: ScoreT = best_h * lambda_mode;
        let mut best_y_ac_levels = mem::MaybeUninit::<[[i16; 16]; 16]>::uninit();
        let best_y_ac_ptr = best_y_ac_levels.as_mut_ptr().cast::<[i16; 16]>();
        let mut tmp_levels = mem::MaybeUninit::<[i16; 16]>::uninit();
        let tmp_levels_ptr = tmp_levels.as_mut_ptr().cast::<i16>();
        let mut tmp_coeffs = mem::MaybeUninit::<[i16; 16]>::uninit();
        let tmp_coeffs_ptr = tmp_coeffs.as_mut_ptr().cast::<i16>();

        vp8_iterator_start_i4(it);
        loop {
            const NUM_BLOCKS: c_int = 1;
            let i4 = (*it).i4 as usize;
            let mut i4_d: ScoreT = 0;
            let mut i4_sd: ScoreT = 0;
            let mut i4_r: ScoreT = 0;
            let mut i4_h: ScoreT = 0;
            let mut i4_nz: u32 = 0;
            let mut i4_score: ScoreT = MAX_COST;
            let mut best_mode = -1;
            let scan_off = *VP8Scan.get_unchecked(i4) as usize;
            let src: *mut u8 = src0.add(scan_off);
            let mode_costs: *const u16 = get_cost_mode_i4(it, &(*rd).modes_i4[0]);
            let dst_slot: *mut u8 = best_blocks.add(scan_off);
            let scratch_slot: *mut u8 = yuv_p.add(I4TMP);
            let mut best_src: *mut u8 = dst_slot;
            let mut tmp_dst: *mut u8 = scratch_slot;

            let x = i4 & 3;
            let y = i4 >> 2;
            let ctx: c_int = *(*it).top_nz.get_unchecked(x) + *(*it).left_nz.get_unchecked(y);
            let p0 = *i4_probas.get_unchecked(ctx as usize).get_unchecked(0);
            let skip_r = vp8_bit_cost(0, p0) as i64;
            let nz_min_r = vp8_bit_cost(1, p0) as i64;
            let min_r = if skip_r < nz_min_r { skip_r } else { nz_min_r };

            make_intra_4_preds(it);
            for mode in 0..NUM_BMODES as c_int {
                let h = *mode_costs.add(mode as usize) as i64;
                // Exact lower-bound pruning before transform/quantize:
                // d >= 0, sd >= 0, r >= min_r.
                if best_mode >= 0 && (h + min_r) * lambda >= i4_score {
                    continue;
                }

                let ref_ = yuv_p.add(*VP8I4ModeOffsets.get_unchecked(mode as usize) as usize);
                ftransform(src, ref_, tmp_coeffs_ptr);
                let (nz_ret, trellis_r) = if do_trellis {
                    trellis_quantize_block::<0, true, true>(
                        enc,
                        tmp_coeffs_ptr,
                        tmp_levels_ptr,
                        ctx,
                        CoefficientType::TypeI4AC as c_int,
                        y1_mtx,
                        lambda_trellis,
                    )
                } else {
                    (quantize_block(tmp_coeffs_ptr, tmp_levels_ptr, &*y1_mtx), 0)
                };

                if nz_ret == 0 {
                    // All-zero block: IDCT(ref_, 0) == ref_, is_flat is always true,
                    // and residual bit cost is the loop-invariant skip_r.
                    let r = (if mode > 0 { FLATNESS_PENALTY as i64 } else { 0 }) + skip_r;
                    let rate_term = (r + h) * lambda;
                    if best_mode >= 0 && rate_term >= i4_score {
                        continue;
                    }
                    let d = sse4x4(src, ref_) as i64;
                    let score_no_sd = rate_term + RD_DISTO_MULT as ScoreT * d;
                    if best_mode >= 0 && score_no_sd >= i4_score {
                        continue;
                    }
                    let sd = if tlambda != 0 {
                        mult_8b(tlambda, tdisto4x4(src, ref_, &WEIGHT_Y[0])) as i64
                    } else {
                        0
                    };
                    let score = score_no_sd + RD_DISTO_MULT as ScoreT * sd;
                    if best_mode < 0 || score < i4_score {
                        i4_d = d;
                        i4_sd = sd;
                        i4_r = r;
                        i4_h = h;
                        i4_nz = 0;
                        i4_score = score;
                        best_mode = mode;
                        best_src = ref_;
                    }
                } else if do_trellis {
                    // Exact residual bit cost `trellis_r` was already computed during trellis
                    // unwind: prune BEFORE IDCT/SSE4x4/TDisto4x4 using the exact rate term
                    // and bypass vp8_get_cost_luma4 completely.
                    let r_flat = if mode > 0 && nz_ret <= FLATNESS_LIMIT_I4 + 1 {
                        (FLATNESS_PENALTY * NUM_BLOCKS) as i64
                    } else {
                        0
                    };
                    let r = r_flat + trellis_r as i64;
                    let rate_term = (r + h) * lambda;
                    if best_mode >= 0 && rate_term >= i4_score {
                        continue;
                    }

                    itransform(ref_, tmp_coeffs_ptr, tmp_dst, 0);
                    let d = sse4x4(src, tmp_dst) as i64;
                    let score_no_sd = rate_term + RD_DISTO_MULT as ScoreT * d;
                    if best_mode >= 0 && score_no_sd >= i4_score {
                        continue;
                    }

                    let sd = if tlambda != 0 {
                        mult_8b(tlambda, tdisto4x4(src, tmp_dst, &WEIGHT_Y[0])) as i64
                    } else {
                        0
                    };
                    let score = score_no_sd + RD_DISTO_MULT as ScoreT * sd;
                    if best_mode < 0 || score < i4_score {
                        i4_d = d;
                        i4_sd = sd;
                        i4_r = r;
                        i4_h = h;
                        i4_nz = 1u32 << i4;
                        i4_score = score;
                        best_mode = mode;
                        best_src = tmp_dst;
                        tmp_dst = if tmp_dst == scratch_slot { dst_slot } else { scratch_slot };
                        ptr::copy_nonoverlapping(
                            tmp_levels_ptr,
                            best_y_ac_ptr.add(i4).cast::<i16>(),
                            16,
                        );
                    }
                } else {
                    let r_flat =
                        if mode > 0 && is_flat(tmp_levels_ptr, NUM_BLOCKS, FLATNESS_LIMIT_I4) {
                            (FLATNESS_PENALTY * NUM_BLOCKS) as i64
                        } else {
                            0
                        };
                    let min_rate_term = (r_flat + nz_min_r + h) * lambda;
                    if best_mode >= 0 && min_rate_term >= i4_score {
                        continue;
                    }

                    itransform(ref_, tmp_coeffs_ptr, tmp_dst, 0);
                    let d = sse4x4(src, tmp_dst) as i64;
                    let disto_d = RD_DISTO_MULT as ScoreT * d;
                    if best_mode >= 0 && min_rate_term + disto_d >= i4_score {
                        continue;
                    }

                    let r = r_flat + vp8_get_cost_luma4(it, tmp_levels_ptr) as i64;
                    let score_no_sd = (r + h) * lambda + disto_d;
                    if best_mode >= 0 && score_no_sd >= i4_score {
                        continue;
                    }

                    let sd = if tlambda != 0 {
                        mult_8b(tlambda, tdisto4x4(src, tmp_dst, &WEIGHT_Y[0])) as i64
                    } else {
                        0
                    };
                    let score = score_no_sd + RD_DISTO_MULT as ScoreT * sd;
                    if best_mode < 0 || score < i4_score {
                        i4_d = d;
                        i4_sd = sd;
                        i4_r = r;
                        i4_h = h;
                        i4_nz = 1u32 << i4;
                        i4_score = score;
                        best_mode = mode;
                        best_src = tmp_dst;
                        tmp_dst = if tmp_dst == scratch_slot { dst_slot } else { scratch_slot };
                        ptr::copy_nonoverlapping(
                            tmp_levels_ptr,
                            best_y_ac_ptr.add(i4).cast::<i16>(),
                            16,
                        );
                    }
                }
            }
            let block_score =
                (i4_r + i4_h) * lambda_mode + RD_DISTO_MULT as ScoreT * (i4_d + i4_sd);
            best_d += i4_d;
            best_sd += i4_sd;
            best_r += i4_r;
            best_h += i4_h;
            best_nz |= i4_nz;
            best_score += block_score;
            if best_score >= (*rd).score {
                return 0;
            }
            total_header_bits += i4_h as c_int; // <- equal to mode_costs[best_mode];
            if total_header_bits > (*enc).max_i4_header_bits {
                return 0;
            }
            // Copy selected samples if not in the right place already.
            if best_src != dst_slot {
                copy4x4(best_src, dst_slot);
            }
            if i4_nz == 0 {
                ptr::write_bytes(best_y_ac_ptr.add(i4).cast::<i16>(), 0, 16);
            }
            *(*rd).modes_i4.get_unchecked_mut(i4) = best_mode as u8;
            let nz = if i4_nz != 0 { 1 } else { 0 };
            *(*it).top_nz.get_unchecked_mut(x) = nz;
            *(*it).left_nz.get_unchecked_mut(y) = nz;
            if vp8_iterator_rotate_i4(it, best_blocks) == 0 {
                break;
            }
        }

        // finalize state
        (*rd).d = best_d;
        (*rd).sd = best_sd;
        (*rd).r = best_r;
        (*rd).h = best_h;
        (*rd).nz = best_nz;
        (*rd).score = best_score;
        vp8_set_intra4_mode(it, &(*rd).modes_i4[0]);
        swap_out(it);
        ptr::copy_nonoverlapping(best_y_ac_ptr, (*rd).y_ac_levels.as_mut_ptr(), 16);
    }
    1 // select intra4x4 over intra16x16
}

//------------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,sse4.1,popcnt,bmi1,bmi2,lzcnt")]
unsafe fn pick_best_uv_avx2(it: *mut VP8EncIterator, rd: *mut VP8ModeScore) {
    use crate::dsp::{
        do_quantize_block_regs_avx2, ftransform_dual_regs_avx2, itransform_two_and_sse_avx2,
    };
    use crate::enc::cost_enc_impl::residual_cost_block_known_last;
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi16, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_permute2x128_si256, _mm256_setzero_si256, _mm256_storeu_si256,
    };

    unsafe {
        const NUM_BLOCKS: c_int = 8;
        let enc = (*it).enc;
        let dqm = &raw mut (*enc).dqm[(*(*it).mb).segment() as usize];
        let lambda = (*dqm).lambda_uv as ScoreT;
        let src: *const u8 = (*it).yuv_in.add(U_OFF_ENC);
        let yuv_p = (*it).yuv_p;
        let mut tmp_dst: *mut u8 = (*it).yuv_out2.add(U_OFF_ENC);
        let dst0: *mut u8 = (*it).yuv_out.add(U_OFF_ENC);
        let mut dst: *mut u8 = dst0;
        let has_derr = !(*it).top_derr.is_null();
        let uv_mtx = &raw const (*dqm).uv;
        let uv_sharpen = (*uv_mtx).sharpen.as_ptr();
        let uv_prob = (*enc).proba.coeffs[2].as_ptr();
        let uv_costs = (*enc).proba.remapped_costs[2].as_ptr();
        let zero_256 = _mm256_setzero_si256();

        let mut best_d: ScoreT = 0;
        let mut best_r: ScoreT = 0;
        let mut best_h: ScoreT = 0;
        let mut best_nz: u32 = 0;
        let mut best_score: ScoreT = MAX_COST;
        let mut rd_uv = mem::MaybeUninit::<VP8ModeScore>::uninit();
        let rd_uv_ptr = rd_uv.as_mut_ptr();
        let mut tmp_deq = [zero_256; 8];
        let mut tmp_derr = mem::MaybeUninit::<[[i16; 16]; 8]>::uninit();
        let tmp_derr_ptr = tmp_derr.as_mut_ptr().cast::<[i16; 16]>();

        (*rd).mode_uv = -1;
        for mode in 0..NUM_PRED_MODES as c_int {
            let ref_ = yuv_p.add(*VP8UVModeOffsets.get_unchecked(mode as usize) as usize);
            vp8_iterator_nz_to_bytes(it);

            if has_derr {
                for n in (0..8).step_by(2) {
                    let scan = *VP8ScanUV.get_unchecked(n) as usize;
                    let (d0_g1, d2_f3) = ftransform_dual_regs_avx2(src.add(scan), ref_.add(scan));
                    let blk0 = _mm256_permute2x128_si256(d0_g1, d2_f3, 0x20);
                    let blk1 = _mm256_permute2x128_si256(d0_g1, d2_f3, 0x31);
                    _mm256_storeu_si256(tmp_derr_ptr.add(n) as *mut __m256i, blk0);
                    _mm256_storeu_si256(tmp_derr_ptr.add(n + 1) as *mut __m256i, blk1);
                }
                correct_dc_values(it, uv_mtx, tmp_derr_ptr.cast::<i16>(), rd_uv_ptr);
            }

            let mut nz: u32 = 0;
            let mut r_cost: c_int = 0;
            let mut nz_ac_x2: u32 = 0;

            for ch in (0..=2).step_by(2) {
                let mut top0 = (*it).top_nz[4 + ch];
                let mut top1 = (*it).top_nz[4 + ch + 1];
                for y in 0..2 {
                    let mut left = (*it).left_nz[4 + ch + y];
                    let base = ch * 2 + y * 2;
                    let (blk0, blk1) = if has_derr {
                        (
                            _mm256_loadu_si256(tmp_derr_ptr.add(base) as *const __m256i),
                            _mm256_loadu_si256(tmp_derr_ptr.add(base + 1) as *const __m256i),
                        )
                    } else {
                        let scan = *VP8ScanUV.get_unchecked(base) as usize;
                        let (d0_g1, d2_f3) =
                            ftransform_dual_regs_avx2(src.add(scan), ref_.add(scan));
                        (
                            _mm256_permute2x128_si256(d0_g1, d2_f3, 0x20),
                            _mm256_permute2x128_si256(d0_g1, d2_f3, 0x31),
                        )
                    };

                    let (deq0, lvl0, is_nz0) =
                        do_quantize_block_regs_avx2(blk0, uv_sharpen, uv_mtx);
                    *tmp_deq.get_unchecked_mut(base) = deq0;
                    let lvl0_ptr = (*rd_uv_ptr).uv_levels[base].as_mut_ptr();
                    _mm256_storeu_si256(lvl0_ptr as *mut __m256i, lvl0);
                    let ctx0 = (top0 + left) as usize;
                    if is_nz0 {
                        nz |= 1u32 << (16 + base);
                        let eq = _mm256_cmpeq_epi16(lvl0, zero_256);
                        let nz_bytes = !(_mm256_movemask_epi8(eq) as u32);
                        nz_ac_x2 += (nz_bytes & !0x3u32).count_ones();
                        let last = ((31 - nz_bytes.leading_zeros()) >> 1) as usize;
                        r_cost += residual_cost_block_known_last::<0>(
                            ctx0, lvl0_ptr, last, uv_prob, uv_costs,
                        );
                        top0 = 1;
                        left = 1;
                    } else {
                        let p0 = *(*uv_prob).get_unchecked(ctx0).get_unchecked(0);
                        r_cost += vp8_bit_cost(0, p0);
                        top0 = 0;
                        left = 0;
                    }

                    let (deq1, lvl1, is_nz1) =
                        do_quantize_block_regs_avx2(blk1, uv_sharpen, uv_mtx);
                    *tmp_deq.get_unchecked_mut(base + 1) = deq1;
                    let lvl1_ptr = (*rd_uv_ptr).uv_levels[base + 1].as_mut_ptr();
                    _mm256_storeu_si256(lvl1_ptr as *mut __m256i, lvl1);
                    let ctx1 = (top1 + left) as usize;
                    if is_nz1 {
                        nz |= 1u32 << (16 + base + 1);
                        let eq = _mm256_cmpeq_epi16(lvl1, zero_256);
                        let nz_bytes = !(_mm256_movemask_epi8(eq) as u32);
                        nz_ac_x2 += (nz_bytes & !0x3u32).count_ones();
                        let last = ((31 - nz_bytes.leading_zeros()) >> 1) as usize;
                        r_cost += residual_cost_block_known_last::<0>(
                            ctx1, lvl1_ptr, last, uv_prob, uv_costs,
                        );
                        top1 = 1;
                        (*it).left_nz[4 + ch + y] = 1;
                    } else {
                        let p0 = *(*uv_prob).get_unchecked(ctx1).get_unchecked(0);
                        r_cost += vp8_bit_cost(0, p0);
                        top1 = 0;
                        (*it).left_nz[4 + ch + y] = 0;
                    }
                }
                (*it).top_nz[4 + ch] = top0;
                (*it).top_nz[4 + ch + 1] = top1;
            }

            let h = *VP8FixedCostsUV.get_unchecked(mode as usize) as i64;
            let mut r = r_cost as i64;
            if mode > 0 && nz_ac_x2 <= (FLATNESS_LIMIT_UV as u32) * 2 {
                r += (FLATNESS_PENALTY * NUM_BLOCKS) as i64;
            }
            let rate_term = (r + h) * lambda;
            if mode > 0 && rate_term >= best_score {
                continue;
            }

            let mut d: i64 = 0;
            for n in (0..8).step_by(2) {
                let scan = *VP8ScanUV.get_unchecked(n) as usize;
                d += itransform_two_and_sse_avx2(
                    src.add(scan),
                    ref_.add(scan),
                    *tmp_deq.get_unchecked(n),
                    *tmp_deq.get_unchecked(n + 1),
                    false,
                    0,
                    0,
                    tmp_dst.add(scan),
                ) as i64;
            }
            let score = rate_term + RD_DISTO_MULT as ScoreT * d;
            if mode == 0 || score < best_score {
                best_d = d;
                best_r = r;
                best_h = h;
                best_nz = nz;
                best_score = score;
                (*rd).mode_uv = mode;
                ptr::copy_nonoverlapping(
                    (*rd_uv_ptr).uv_levels.as_ptr(),
                    (*rd).uv_levels.as_mut_ptr(),
                    8,
                );
                if has_derr {
                    (*rd).derr = (*rd_uv_ptr).derr;
                }
                mem::swap(&mut dst, &mut tmp_dst);
            }
        }
        vp8_set_intra_uv_mode(it, (*rd).mode_uv);
        (*rd).d += best_d;
        (*rd).r += best_r;
        (*rd).h += best_h;
        (*rd).nz |= best_nz;
        (*rd).score += best_score;
        if dst != dst0 {
            VP8Copy16x8.expect("VP8Copy16x8 must be set")(dst, dst0);
        }
        if has_derr {
            store_diffusion_errors(it, rd);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn pick_best_uv_neon(it: *mut VP8EncIterator, rd: *mut VP8ModeScore) {
    use crate::dsp::{
        do_quantize_block_regs_neon, ftransform_regs_neon, itransform_two_and_sse_neon,
        load_4x4_u8_neon,
    };
    use crate::enc::cost_enc_impl::residual_cost_block_known_last;
    use std::arch::aarch64::{vdupq_n_s16, vld1q_s16, vst1q_s16};

    unsafe {
        const NUM_BLOCKS: c_int = 8;
        let enc = (*it).enc;
        let dqm = &raw mut (*enc).dqm[(*(*it).mb).segment() as usize];
        let lambda = (*dqm).lambda_uv as ScoreT;
        let src: *const u8 = (*it).yuv_in.add(U_OFF_ENC);
        let yuv_p = (*it).yuv_p;
        let mut tmp_dst: *mut u8 = (*it).yuv_out2.add(U_OFF_ENC);
        let dst0: *mut u8 = (*it).yuv_out.add(U_OFF_ENC);
        let mut dst: *mut u8 = dst0;
        let has_derr = !(*it).top_derr.is_null();
        let uv_mtx = &raw const (*dqm).uv;
        let uv_prob = (*enc).proba.coeffs[2].as_ptr();
        let uv_costs = (*enc).proba.remapped_costs[2].as_ptr();
        let zero_s16 = vdupq_n_s16(0);

        let mut best_d: ScoreT = 0;
        let mut best_r: ScoreT = 0;
        let mut best_h: ScoreT = 0;
        let mut best_nz: u32 = 0;
        let mut best_score: ScoreT = MAX_COST;
        let mut rd_uv = mem::MaybeUninit::<VP8ModeScore>::uninit();
        let rd_uv_ptr = rd_uv.as_mut_ptr();
        let mut tmp_deq = [(zero_s16, zero_s16); 8];
        let mut tmp_derr = mem::MaybeUninit::<[[i16; 16]; 8]>::uninit();
        let tmp_derr_ptr = tmp_derr.as_mut_ptr().cast::<[i16; 16]>();

        (*rd).mode_uv = -1;
        for mode in 0..NUM_PRED_MODES as c_int {
            let ref_ = yuv_p.add(*VP8UVModeOffsets.get_unchecked(mode as usize) as usize);
            vp8_iterator_nz_to_bytes(it);

            if has_derr {
                for n in 0..8 {
                    let scan = *VP8ScanUV.get_unchecked(n) as usize;
                    let (b0, b1) = ftransform_regs_neon(
                        load_4x4_u8_neon(src.add(scan)),
                        load_4x4_u8_neon(ref_.add(scan)),
                    );
                    let dp = tmp_derr_ptr.add(n).cast::<i16>();
                    vst1q_s16(dp, b0);
                    vst1q_s16(dp.add(8), b1);
                }
                correct_dc_values(it, uv_mtx, tmp_derr_ptr.cast::<i16>(), rd_uv_ptr);
            }

            let mut nz: u32 = 0;
            let mut ac_nz_mask: u8 = 0;
            let mut r_cost: c_int = 0;
            let mut nz_ac: u32 = 0;

            for ch in (0..=2).step_by(2) {
                let mut top0 = (*it).top_nz[4 + ch];
                let mut top1 = (*it).top_nz[4 + ch + 1];
                for y in 0..2 {
                    let mut left = (*it).left_nz[4 + ch + y];
                    let base = ch * 2 + y * 2;
                    let (blk0_0, blk0_1) = if has_derr {
                        let dp = tmp_derr_ptr.add(base).cast::<i16>();
                        (vld1q_s16(dp), vld1q_s16(dp.add(8)))
                    } else {
                        let scan = *VP8ScanUV.get_unchecked(base) as usize;
                        ftransform_regs_neon(
                            load_4x4_u8_neon(src.add(scan)),
                            load_4x4_u8_neon(ref_.add(scan)),
                        )
                    };
                    let (deq0_0, deq0_1, zz0_0, zz0_1, nz_nib0) =
                        do_quantize_block_regs_neon::<false>(blk0_0, blk0_1, uv_mtx);
                    *tmp_deq.get_unchecked_mut(base) = (deq0_0, deq0_1);
                    let lvl0_ptr = (*rd_uv_ptr).uv_levels[base].as_mut_ptr();
                    vst1q_s16(lvl0_ptr, zz0_0);
                    vst1q_s16(lvl0_ptr.add(8), zz0_1);
                    let ctx0 = (top0 + left) as usize;
                    if nz_nib0 != 0 {
                        nz |= 1u32 << (16 + base);
                        let mut ac_b = nz_nib0 & 0x1111_1111_1111_1110u64;
                        if ac_b != 0 {
                            ac_nz_mask |= 1u8 << base;
                            if mode > 0 {
                                while ac_b != 0 && nz_ac <= FLATNESS_LIMIT_UV as u32 {
                                    nz_ac += 1;
                                    ac_b &= ac_b.wrapping_sub(1);
                                }
                            }
                        }
                        let last = ((63 - nz_nib0.leading_zeros()) >> 2) as usize;
                        r_cost += residual_cost_block_known_last::<0>(
                            ctx0, lvl0_ptr, last, uv_prob, uv_costs,
                        );
                        top0 = 1;
                        left = 1;
                    } else {
                        let p0 = *(*uv_prob).get_unchecked(ctx0).get_unchecked(0);
                        r_cost += vp8_bit_cost(0, p0);
                        top0 = 0;
                        left = 0;
                    }

                    let (blk1_0, blk1_1) = if has_derr {
                        let dp = tmp_derr_ptr.add(base + 1).cast::<i16>();
                        (vld1q_s16(dp), vld1q_s16(dp.add(8)))
                    } else {
                        let scan = *VP8ScanUV.get_unchecked(base + 1) as usize;
                        ftransform_regs_neon(
                            load_4x4_u8_neon(src.add(scan)),
                            load_4x4_u8_neon(ref_.add(scan)),
                        )
                    };
                    let (deq1_0, deq1_1, zz1_0, zz1_1, nz_nib1) =
                        do_quantize_block_regs_neon::<false>(blk1_0, blk1_1, uv_mtx);
                    *tmp_deq.get_unchecked_mut(base + 1) = (deq1_0, deq1_1);
                    let lvl1_ptr = (*rd_uv_ptr).uv_levels[base + 1].as_mut_ptr();
                    vst1q_s16(lvl1_ptr, zz1_0);
                    vst1q_s16(lvl1_ptr.add(8), zz1_1);
                    let ctx1 = (top1 + left) as usize;
                    if nz_nib1 != 0 {
                        nz |= 1u32 << (16 + base + 1);
                        let mut ac_b = nz_nib1 & 0x1111_1111_1111_1110u64;
                        if ac_b != 0 {
                            ac_nz_mask |= 1u8 << (base + 1);
                            if mode > 0 {
                                while ac_b != 0 && nz_ac <= FLATNESS_LIMIT_UV as u32 {
                                    nz_ac += 1;
                                    ac_b &= ac_b.wrapping_sub(1);
                                }
                            }
                        }
                        let last = ((63 - nz_nib1.leading_zeros()) >> 2) as usize;
                        r_cost += residual_cost_block_known_last::<0>(
                            ctx1, lvl1_ptr, last, uv_prob, uv_costs,
                        );
                        top1 = 1;
                        (*it).left_nz[4 + ch + y] = 1;
                    } else {
                        let p0 = *(*uv_prob).get_unchecked(ctx1).get_unchecked(0);
                        r_cost += vp8_bit_cost(0, p0);
                        top1 = 0;
                        (*it).left_nz[4 + ch + y] = 0;
                    }
                }
                (*it).top_nz[4 + ch] = top0;
                (*it).top_nz[4 + ch + 1] = top1;
            }

            let h = *VP8FixedCostsUV.get_unchecked(mode as usize) as i64;
            let mut r = r_cost as i64;
            if mode > 0 && nz_ac <= FLATNESS_LIMIT_UV as u32 {
                r += (FLATNESS_PENALTY * NUM_BLOCKS) as i64;
            }
            let rate_term = (r + h) * lambda;
            if mode > 0 && rate_term >= best_score {
                continue;
            }

            let mut d: i64 = 0;
            for n in (0..8).step_by(2) {
                let scan = *VP8ScanUV.get_unchecked(n) as usize;
                let (d0_0, d0_1) = *tmp_deq.get_unchecked(n);
                let (d1_0, d1_1) = *tmp_deq.get_unchecked(n + 1);
                d += itransform_two_and_sse_neon(
                    src.add(scan),
                    ref_.add(scan),
                    d0_0,
                    d0_1,
                    d1_0,
                    d1_1,
                    false,
                    0,
                    0,
                    (ac_nz_mask & (1u8 << n)) == 0,
                    (ac_nz_mask & (1u8 << (n + 1))) == 0,
                    tmp_dst.add(scan),
                ) as i64;
            }
            let score = rate_term + RD_DISTO_MULT as ScoreT * d;
            if mode == 0 || score < best_score {
                best_d = d;
                best_r = r;
                best_h = h;
                best_nz = nz;
                best_score = score;
                (*rd).mode_uv = mode;
                ptr::copy_nonoverlapping(
                    (*rd_uv_ptr).uv_levels.as_ptr(),
                    (*rd).uv_levels.as_mut_ptr(),
                    8,
                );
                if has_derr {
                    (*rd).derr = (*rd_uv_ptr).derr;
                }
                mem::swap(&mut dst, &mut tmp_dst);
            }
        }
        vp8_set_intra_uv_mode(it, (*rd).mode_uv);
        (*rd).d += best_d;
        (*rd).r += best_r;
        (*rd).h += best_h;
        (*rd).nz |= best_nz;
        (*rd).score += best_score;
        if dst != dst0 {
            VP8Copy16x8.expect("VP8Copy16x8 must be set")(dst, dst0);
        }
        if has_derr {
            store_diffusion_errors(it, rd);
        }
    }
}

fn pick_best_uv(it: *mut VP8EncIterator, rd: *mut VP8ModeScore) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if !DO_TRELLIS_UV {
        unsafe { pick_best_uv_neon(it, rd) };
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if !DO_TRELLIS_UV
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("sse4.1")
        && std::arch::is_x86_feature_detected!("popcnt")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("lzcnt")
    {
        // SAFETY: Runtime CPU detection confirmed AVX2+SSE4.1+POPCNT+BMI1+BMI2+LZCNT.
        unsafe { pick_best_uv_avx2(it, rd) };
        return;
    }
    unsafe {
        const NUM_BLOCKS: c_int = 8;
        let dqm = &mut (*(*it).enc).dqm[(*(*it).mb).segment() as usize];
        let lambda = (*dqm).lambda_uv as ScoreT;
        let src: *const u8 = (*it).yuv_in.add(U_OFF_ENC);
        let mut tmp_dst: *mut u8 = (*it).yuv_out2.add(U_OFF_ENC); // scratch buffer
        let dst0: *mut u8 = (*it).yuv_out.add(U_OFF_ENC);
        let mut dst: *mut u8 = dst0;
        let sse16x8 = VP8SSE16x8.expect("VP8SSE16x8 must be set");
        let has_derr = !(*it).top_derr.is_null();

        let mut best_d: ScoreT = 0;
        let mut best_r: ScoreT = 0;
        let mut best_h: ScoreT = 0;
        let mut best_nz: u32 = 0;
        let mut best_score: ScoreT = MAX_COST;
        let mut rd_uv = mem::MaybeUninit::<VP8ModeScore>::uninit();
        let rd_uv_ptr = rd_uv.as_mut_ptr();

        (*rd).mode_uv = -1;
        for mode in 0..NUM_PRED_MODES as c_int {
            // Reconstruct
            let nz = reconstruct_uv(it, rd_uv_ptr, tmp_dst, mode) as u32;

            // Compute RD-score
            let d = sse16x8(src, tmp_dst) as i64;
            let h = *VP8FixedCostsUV.get_unchecked(mode as usize) as i64;
            let base_score = h * lambda + RD_DISTO_MULT as ScoreT * d;
            if mode > 0 && base_score >= best_score {
                continue;
            }
            let mut r = vp8_get_cost_uv(it, rd_uv_ptr) as i64;
            if mode > 0 && is_flat(&(*rd_uv_ptr).uv_levels[0][0], NUM_BLOCKS, FLATNESS_LIMIT_UV) {
                r += (FLATNESS_PENALTY * NUM_BLOCKS) as i64;
            }
            let score = base_score + r * lambda;
            if mode == 0 || score < best_score {
                best_d = d;
                best_r = r;
                best_h = h;
                best_nz = nz;
                best_score = score;
                (*rd).mode_uv = mode;
                ptr::copy_nonoverlapping(
                    (*rd_uv_ptr).uv_levels.as_ptr(),
                    (*rd).uv_levels.as_mut_ptr(),
                    8,
                );
                if has_derr {
                    (*rd).derr = (*rd_uv_ptr).derr;
                }
                mem::swap(&mut dst, &mut tmp_dst);
            }
        }
        vp8_set_intra_uv_mode(it, (*rd).mode_uv);
        (*rd).d += best_d;
        (*rd).r += best_r;
        (*rd).h += best_h;
        (*rd).nz |= best_nz;
        (*rd).score += best_score;
        if dst != dst0 {
            // copy 16x8 block if needed
            VP8Copy16x8.expect("VP8Copy16x8 must be set")(dst, dst0);
        }
        if has_derr {
            // store diffusion errors for next block
            store_diffusion_errors(it, rd);
        }
    }
}

//------------------------------------------------------------------------------
// Final reconstruction and quantization.

fn simple_quantize(it: *mut VP8EncIterator, rd: *mut VP8ModeScore) {
    unsafe {
        let enc = (*it).enc;
        let is_i16 = (*(*it).mb).type_() == 1;
        let mut nz = if is_i16 {
            reconstruct_intra_16::<false>(it, rd, (*it).yuv_out.add(Y_OFF_ENC), *(*it).preds as i32)
                .0
        } else {
            let mut nz = 0;
            vp8_iterator_start_i4(it);
            loop {
                let mode =
                    (*it).preds.add((((*it).i4 & 3) + ((*it).i4 >> 2) * (*enc).preds_w) as usize);
                let src: *mut u8 =
                    (*it).yuv_in.add((Y_OFF_ENC + VP8Scan[(*it).i4 as usize] as usize));
                let dst: *mut u8 =
                    (*it).yuv_out.add((Y_OFF_ENC + VP8Scan[(*it).i4 as usize] as usize));
                make_intra_4_preds(it);
                nz |= reconstruct_intra_4(
                    it,
                    &mut (*rd).y_ac_levels[(*it).i4 as usize][0],
                    src,
                    dst,
                    *mode as i32,
                ) << (*it).i4;
                if vp8_iterator_rotate_i4(it, (*it).yuv_out.add(Y_OFF_ENC)) == 0 {
                    break;
                }
            }
            nz
        };

        nz |= reconstruct_uv(it, rd, (*it).yuv_out.add(U_OFF_ENC), (*(*it).mb).uv_mode() as i32);
        (*rd).nz = nz as u32;
    }
}

/// Refine intra16/intra4 sub-modes based on distortion only (not rate).
fn refine_using_distortion(
    it: *mut VP8EncIterator,
    mut try_both_modes: c_int,
    refine_uv_mode: c_int,
    rd: *mut VP8ModeScore,
) {
    unsafe {
        let mut best_score: ScoreT = MAX_COST;
        let mut nz: c_int = 0;
        let mut is_i16 = try_both_modes != 0 || ((*(*it).mb).type_() == 1);

        let dqm: *mut VP8SegmentInfo = &mut (*(*it).enc).dqm[(*(*it).mb).segment() as usize];
        // Some empiric constants, of approximate order of magnitude.
        let lambda_d_i16: c_int = 106;
        let lambda_d_i4: c_int = 11;
        let lambda_d_uv: c_int = 120;
        let mut score_i4: ScoreT = (*dqm).i4_penalty;
        let mut i4_bit_sum: ScoreT = 0;
        let bit_limit: ScoreT = if try_both_modes != 0 {
            (*(*it).enc).mb_header_limit as ScoreT
        } else {
            MAX_COST // no early-out allowed
        };

        if is_i16 {
            // First, evaluate Intra16 distortion
            let mut best_mode = -1;
            let src: *mut u8 = (*it).yuv_in.add(Y_OFF_ENC);
            for mode in 0..NUM_PRED_MODES as c_int {
                let ref_: *mut u8 = (*it).yuv_p.add(VP8I16ModeOffsets[mode as usize] as usize);
                let score = VP8SSE16x16.expect("VP8SSE16x16 must be set")(src, ref_) as ScoreT
                    * RD_DISTO_MULT as ScoreT
                    + VP8FixedCostsI16[mode as usize] as ScoreT * lambda_d_i16 as ScoreT;
                if mode > 0 && VP8FixedCostsI16[mode as usize] as i64 > bit_limit {
                    continue;
                }

                if (score < best_score) {
                    best_mode = mode;
                    best_score = score;
                }
            }
            if (*it).x == 0 || (*it).y == 0 {
                // avoid starting a checkerboard resonance from the border. See bug #432.
                if is_flat_source_16(src) {
                    best_mode = if (*it).x == 0 { 0 } else { 2 };
                    try_both_modes = 0; // stick to i16
                }
            }
            vp8_set_intra16_mode(it, best_mode);
            // we'll reconstruct later, if i16 mode actually gets selected
        }

        // Next, evaluate Intra4
        if try_both_modes != 0 || !is_i16 {
            // We don't evaluate the rate here, but just account for it through a
            // constant penalty (i4 mode usually needs more bits compared to i16).
            is_i16 = false;
            vp8_iterator_start_i4(it);
            loop {
                let mut best_i4_mode = -1;
                let mut best_i4_score: ScoreT = MAX_COST;
                let src: *mut u8 =
                    (*it).yuv_in.add(Y_OFF_ENC + VP8Scan[(*it).i4 as usize] as usize);
                let mode_costs: *const u16 = get_cost_mode_i4(it, &(*rd).modes_i4[0]);

                make_intra_4_preds(it);
                for mode in 0..NUM_BMODES as c_int {
                    let ref_: *mut u8 = (*it).yuv_p.add(VP8I4ModeOffsets[mode as usize] as usize);
                    let score = VP8SSE4x4.expect("VP8SSE4x4 must be set")(src, ref_) as ScoreT
                        * RD_DISTO_MULT as ScoreT
                        + mode_costs.add(mode as usize) as ScoreT * lambda_d_i4 as ScoreT;
                    if score < best_i4_score {
                        best_i4_mode = mode;
                        best_i4_score = score;
                    }
                }
                i4_bit_sum += *mode_costs.add(best_i4_mode as usize) as i64;
                (*rd).modes_i4[(*it).i4 as usize] = best_i4_mode as u8;
                score_i4 += best_i4_score;
                if score_i4 >= best_score || i4_bit_sum > bit_limit {
                    // Intra4 won't be better than Intra16. Bail out and pick Intra16.
                    is_i16 = true;
                    break;
                } else {
                    // reconstruct partial block inside yuv_out2 buffer
                    let tmp_dst: *mut u8 =
                        (*it).yuv_out2.add(Y_OFF_ENC + VP8Scan[(*it).i4 as usize] as usize);
                    nz |= reconstruct_intra_4(
                        it,
                        &mut (*rd).y_ac_levels[(*it).i4 as usize][0],
                        src,
                        tmp_dst,
                        best_i4_mode,
                    ) << (*it).i4;
                }
                if vp8_iterator_rotate_i4(it, (*it).yuv_out2.add(Y_OFF_ENC)) == 0 {
                    break;
                }
            }
        }

        // Final reconstruction, depending on which mode is selected.
        if !is_i16 {
            vp8_set_intra4_mode(it, &mut (*rd).modes_i4[0]);
            swap_out(it);
            best_score = score_i4;
        } else {
            nz = reconstruct_intra_16::<false>(
                it,
                rd,
                (*it).yuv_out.add(Y_OFF_ENC),
                *(*it).preds as i32,
            )
            .0;
        }

        // ... and UV!
        if refine_uv_mode != 0 {
            let mut best_mode = -1;
            let mut best_uv_score: ScoreT = MAX_COST;
            let src: *mut u8 = (*it).yuv_in.add(U_OFF_ENC);
            for mode in 0..NUM_PRED_MODES as c_int {
                let ref_: *mut u8 = (*it).yuv_p.add(VP8UVModeOffsets[mode as usize] as usize);
                let score: ScoreT = (VP8SSE16x8.expect("VP8SSE16x8 must be set")(src, ref_)
                    * RD_DISTO_MULT
                    + VP8FixedCostsUV[mode as usize] as i32 * lambda_d_uv)
                    as i64;
                if score < best_uv_score {
                    best_mode = mode;
                    best_uv_score = score;
                }
            }
            vp8_set_intra_uv_mode(it, best_mode);
        }
        nz |= reconstruct_uv(it, rd, (*it).yuv_out.add(U_OFF_ENC), (*(*it).mb).uv_mode() as i32);

        (*rd).nz = nz as u32;
        (*rd).score = best_score;
    }
}

//------------------------------------------------------------------------------
// Entry point

/// Pick best modes and fills the levels. Returns true if skipped.
///
/// # Safety
/// - `it` must be a valid, aligned, non-null pointer to an initialized `VP8EncIterator` with a
///   valid `enc` pointer.
/// - `rd` must be a valid, aligned, non-null pointer to a `VP8ModeScore`.
pub unsafe fn vp8_decimate(
    it: *mut VP8EncIterator,
    rd: *mut VP8ModeScore,
    rd_opt: VP8RDLevel,
) -> c_int {
    let method = unsafe { (*(*it).enc).method };

    init_score(rd);

    // We can perform predictions for Luma16x16 and Chroma8x8 already.
    // Luma4x4 predictions needs to be done as-we-go.
    unsafe {
        vp8_make_luma16_preds(it);
        vp8_make_chroma8_preds(it);
    }

    if rd_opt > VP8RDLevel::RdOptNone {
        unsafe { (*it).do_trellis = (rd_opt >= VP8RDLevel::RdOptTrellisAll) as c_int };
        pick_best_intra_16(it, rd);
        if method >= 2 {
            pick_best_intra_4(it, rd);
        }
        pick_best_uv(it, rd);
        if rd_opt == VP8RDLevel::RdOptTrellis {
            // finish off with trellis-optim now
            unsafe { (*it).do_trellis = 1 };
            simple_quantize(it, rd);
        }
    } else {
        // At this point we have heuristically decided intra16 / intra4.
        // For method >= 2, pick the best intra4/intra16 based on SSE (~tad slower).
        // For method <= 1, we don't re-examine the decision but just go ahead with
        // quantization/reconstruction.
        refine_using_distortion(it, (method >= 2) as c_int, (method >= 1) as c_int, rd);
    }
    let is_skipped = unsafe { ((*rd).nz == 0) as c_int };
    unsafe { vp8_set_skip(it, is_skipped) };
    is_skipped
}

#[cfg(test)]
mod tests {
    use googletest::prelude::*;

    use crate::dec::{NUM_BANDS, NUM_CTX, NUM_PROBAS, NUM_TYPES};
    use crate::enc::quant_enc::{
        add_score, copy_score, expand_matrix, init_score, quality_to_compression,
        quality_to_jpeg_compression, segments_are_equivalent, setup_filter_strength,
        setup_matrices, simplify_segments, vp8_set_segment_params,
    };
    use crate::enc::vp8i_enc::{
        VP8EncFilterHeader, VP8Encoder, VP8MBInfo, VP8ModeScore, MAX_VARIABLE_LEVEL,
    };
    use crate::enc::{VP8MBInfoSize, VP8Matrix, VP8SegmentInfo};
    use crate::webp::encode::WebPConfig;
    use libc::{c_double, c_float, c_int};
    use std::mem::MaybeUninit;

    #[gtest]
    fn test_expand_matrix() -> Result<()> {
        // This test has been written when porting C code to Rust.
        // It tests the observed behavior, not necessarily the intended one.
        // The numbers have been chosen randomly.
        let want_mat = [
            // With sharpening (type = 0)
            VP8Matrix {
                q: [
                    60060, 9029, 9029, 9029, 9029, 9029, 9029, 9029, 9029, 9029, 9029, 9029, 9029,
                    9029, 9029, 9029,
                ],
                iq: [2, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14],
                bias: [
                    49152, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320,
                    56320, 56320, 56320, 56320, 56320,
                ],
                zthresh: [
                    40959, 5339, 5339, 5339, 5339, 5339, 5339, 5339, 5339, 5339, 5339, 5339, 5339,
                    5339, 5339, 5339,
                ],
                sharpen: [
                    0, 132, 264, 396, 132, 264, 396, 396, 264, 396, 396, 396, 396, 396, 396, 396,
                ],
            },
            // Without sharpening (type != 0)
            VP8Matrix {
                q: [
                    60060, 9029, 9029, 9029, 9029, 9029, 9029, 9029, 9029, 9029, 9029, 9029, 9029,
                    9029, 9029, 9029,
                ],
                iq: [2, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14],
                bias: [
                    49152, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296,
                    55296, 55296, 55296, 55296, 55296,
                ],
                zthresh: [
                    40959, 5412, 5412, 5412, 5412, 5412, 5412, 5412, 5412, 5412, 5412, 5412, 5412,
                    5412, 5412, 5412,
                ],
                sharpen: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            },
        ];

        for type_ in [0, 1] {
            let mut mat = VP8Matrix {
                q: [
                    0xea9c, 0x2345, 0xd427, 0x406f, 0x3462, 0xcbfc, 0xc098, 0x47e6, 0xcfd3, 0xe400,
                    0x474e, 0x0348, 0xd644, 0x094d, 0x0a91, 0x501d,
                ],
                iq: [
                    0xb06f, 0x158b, 0x3f48, 0x6f90, 0x12ef, 0x4e79, 0x7628, 0xaf16, 0x9407, 0x15d1,
                    0x6891, 0x4973, 0xe24e, 0x300b, 0x192e, 0x82e7,
                ],
                bias: [
                    0x2ffa5d85, 0xb4cd5026, 0x10eac494, 0xf544f7a6, 0x7568d0ba, 0xf7ca1b72,
                    0x93570433, 0x11835a81, 0x14d195ae, 0xd2239a93, 0x315f4abe, 0xa4a595af,
                    0x7626e6f6, 0x1c75553d, 0x7c9b1dca, 0xc0e5fd09,
                ],
                zthresh: [
                    0x27895c3a, 0x46ae0d6a, 0x068b856c, 0xbb677a7c, 0x42024a5d, 0x9587c85f,
                    0x87f4b686, 0x821b45ca, 0xba7be190, 0x721bef7e, 0x80546541, 0x7b2557f1,
                    0x548919a2, 0xbee48de5, 0x023efa6b, 0xd0049737,
                ],
                sharpen: [
                    0xb505, 0xc592, 0x9a7c, 0x9bd7, 0x4adb, 0xf62e, 0xcfd2, 0x4187, 0xe2c2, 0xb348,
                    0x9ef5, 0x3bb1, 0xd2d5, 0x1d51, 0x6c9f, 0x2f86,
                ],
            };

            let ret = expand_matrix(&mut mat, type_);

            verify_eq!(ret, 12218)?;
            verify_eq!(mat, want_mat[type_ as usize])?;
        }

        Ok(())
    }

    #[gtest]
    fn test_setup_matrices() -> Result<()> {
        let want_segment_info = [
            // For method = 0, note in particular tlambda = 1 in all segment infos.
            VP8SegmentInfo {
                y1: VP8Matrix {
                    q: [40, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48],
                    iq: [
                        3276, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730,
                        2730, 2730, 2730, 2730,
                    ],
                    bias: [
                        49152, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320,
                        56320, 56320, 56320, 56320, 56320, 56320,
                    ],
                    zthresh: [25, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27],
                    sharpen: [0, 0, 1, 2, 0, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2],
                },
                y2: VP8Matrix {
                    q: [80, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74],
                    iq: [
                        1638, 1771, 1771, 1771, 1771, 1771, 1771, 1771, 1771, 1771, 1771, 1771,
                        1771, 1771, 1771, 1771,
                    ],
                    bias: [
                        49152, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296,
                        55296, 55296, 55296, 55296, 55296, 55296,
                    ],
                    zthresh: [50, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42],
                    sharpen: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                },
                uv: VP8Matrix {
                    q: [40, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48],
                    iq: [
                        3276, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730,
                        2730, 2730, 2730, 2730,
                    ],
                    bias: [
                        56320, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880,
                        58880, 58880, 58880, 58880, 58880, 58880,
                    ],
                    zthresh: [22, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26],
                    sharpen: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                },
                alpha: 0,
                beta: 0,
                quant: 44,
                fstrength: 0,
                max_edge: 0,
                min_disto: 800,
                lambda_i16: 16428,
                lambda_i4: 54,
                lambda_uv: 108,
                lambda_mode: 18,
                tlambda: 1,
                lambda_trellis_i16: 1369,
                lambda_trellis_i4: 2016,
                lambda_trellis_uv: 4608,
                i4_penalty: 2304000,
            },
            VP8SegmentInfo {
                y1: VP8Matrix {
                    q: [
                        157, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284,
                        284,
                    ],
                    iq: [
                        834, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461,
                        461,
                    ],
                    bias: [
                        49152, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320,
                        56320, 56320, 56320, 56320, 56320, 56320,
                    ],
                    zthresh: [
                        98, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162,
                        162,
                    ],
                    sharpen: [0, 4, 8, 12, 4, 8, 12, 12, 8, 12, 12, 12, 12, 12, 12, 12],
                },
                y2: VP8Matrix {
                    q: [
                        314, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440,
                        440,
                    ],
                    iq: [
                        417, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297,
                        297,
                    ],
                    bias: [
                        49152, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296,
                        55296, 55296, 55296, 55296, 55296, 55296,
                    ],
                    zthresh: [
                        196, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
                        255,
                    ],
                    sharpen: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                },
                uv: VP8Matrix {
                    q: [
                        132, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284,
                        284,
                    ],
                    iq: [
                        992, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461,
                        461,
                    ],
                    bias: [
                        56320, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880,
                        58880, 58880, 58880, 58880, 58880, 58880,
                    ],
                    zthresh: [
                        75, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156,
                        156,
                    ],
                    sharpen: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                },
                alpha: 0,
                beta: 0,
                quant: 154,
                fstrength: 0,
                max_edge: 0,
                min_disto: 3140,
                lambda_i16: 559872,
                lambda_i4: 1785,
                lambda_uv: 3544,
                lambda_mode: 595,
                tlambda: 1,
                lambda_trellis_i16: 46656,
                lambda_trellis_i4: 66654,
                lambda_trellis_uv: 151250,
                i4_penalty: 76176000,
            },
            VP8SegmentInfo {
                y1: VP8Matrix {
                    q: [52, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64],
                    iq: [
                        2520, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048,
                        2048, 2048, 2048, 2048,
                    ],
                    bias: [
                        49152, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320,
                        56320, 56320, 56320, 56320, 56320, 56320,
                    ],
                    zthresh: [32, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36],
                    sharpen: [0, 0, 1, 2, 0, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2],
                },
                y2: VP8Matrix {
                    q: [104, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99],
                    iq: [
                        1260, 1323, 1323, 1323, 1323, 1323, 1323, 1323, 1323, 1323, 1323, 1323,
                        1323, 1323, 1323, 1323,
                    ],
                    bias: [
                        49152, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296,
                        55296, 55296, 55296, 55296, 55296, 55296,
                    ],
                    zthresh: [65, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57],
                    sharpen: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                },
                uv: VP8Matrix {
                    q: [52, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64],
                    iq: [
                        2520, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048,
                        2048, 2048, 2048, 2048,
                    ],
                    bias: [
                        56320, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880,
                        58880, 58880, 58880, 58880, 58880, 58880,
                    ],
                    zthresh: [29, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35],
                    sharpen: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                },
                alpha: 0,
                beta: 0,
                quant: 57,
                fstrength: 0,
                max_edge: 0,
                min_disto: 1040,
                lambda_i16: 29403,
                lambda_i4: 93,
                lambda_uv: 186,
                lambda_mode: 31,
                tlambda: 1,
                lambda_trellis_i16: 2450,
                lambda_trellis_i4: 3472,
                lambda_trellis_uv: 7938,
                i4_penalty: 3969000,
            },
            VP8SegmentInfo {
                y1: VP8Matrix {
                    q: [
                        157, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284,
                        284,
                    ],
                    iq: [
                        834, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461,
                        461,
                    ],
                    bias: [
                        49152, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320,
                        56320, 56320, 56320, 56320, 56320, 56320,
                    ],
                    zthresh: [
                        98, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162,
                        162,
                    ],
                    sharpen: [0, 4, 8, 12, 4, 8, 12, 12, 8, 12, 12, 12, 12, 12, 12, 12],
                },
                y2: VP8Matrix {
                    q: [
                        314, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440,
                        440,
                    ],
                    iq: [
                        417, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297,
                        297,
                    ],
                    bias: [
                        49152, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296,
                        55296, 55296, 55296, 55296, 55296, 55296,
                    ],
                    zthresh: [
                        196, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
                        255,
                    ],
                    sharpen: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                },
                uv: VP8Matrix {
                    q: [
                        132, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284,
                        284,
                    ],
                    iq: [
                        992, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461,
                        461,
                    ],
                    bias: [
                        56320, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880,
                        58880, 58880, 58880, 58880, 58880, 58880,
                    ],
                    zthresh: [
                        75, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156,
                        156,
                    ],
                    sharpen: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                },
                alpha: 0,
                beta: 0,
                quant: 215,
                fstrength: 0,
                max_edge: 0,
                min_disto: 3140,
                lambda_i16: 559872,
                lambda_i4: 1785,
                lambda_uv: 3544,
                lambda_mode: 595,
                tlambda: 1,
                lambda_trellis_i16: 46656,
                lambda_trellis_i4: 66654,
                lambda_trellis_uv: 151250,
                i4_penalty: 76176000,
            },
            // For method = 4, note in particular tlambda > 1 in all segment infos.
            VP8SegmentInfo {
                y1: VP8Matrix {
                    q: [40, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48],
                    iq: [
                        3276, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730,
                        2730, 2730, 2730, 2730,
                    ],
                    bias: [
                        49152, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320,
                        56320, 56320, 56320, 56320, 56320, 56320,
                    ],
                    zthresh: [25, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27],
                    sharpen: [0, 0, 1, 2, 0, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2],
                },
                y2: VP8Matrix {
                    q: [80, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74],
                    iq: [
                        1638, 1771, 1771, 1771, 1771, 1771, 1771, 1771, 1771, 1771, 1771, 1771,
                        1771, 1771, 1771, 1771,
                    ],
                    bias: [
                        49152, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296,
                        55296, 55296, 55296, 55296, 55296, 55296,
                    ],
                    zthresh: [50, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42],
                    sharpen: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                },
                uv: VP8Matrix {
                    q: [40, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48],
                    iq: [
                        3276, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730,
                        2730, 2730, 2730, 2730,
                    ],
                    bias: [
                        56320, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880,
                        58880, 58880, 58880, 58880, 58880, 58880,
                    ],
                    zthresh: [22, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26],
                    sharpen: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                },
                alpha: 0,
                beta: 0,
                quant: 44,
                fstrength: 0,
                max_edge: 0,
                min_disto: 800,
                lambda_i16: 16428,
                lambda_i4: 54,
                lambda_uv: 108,
                lambda_mode: 18,
                tlambda: 63,
                lambda_trellis_i16: 1369,
                lambda_trellis_i4: 2016,
                lambda_trellis_uv: 4608,
                i4_penalty: 2304000,
            },
            VP8SegmentInfo {
                y1: VP8Matrix {
                    q: [
                        157, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284,
                        284,
                    ],
                    iq: [
                        834, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461,
                        461,
                    ],
                    bias: [
                        49152, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320,
                        56320, 56320, 56320, 56320, 56320, 56320,
                    ],
                    zthresh: [
                        98, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162,
                        162,
                    ],
                    sharpen: [0, 4, 8, 12, 4, 8, 12, 12, 8, 12, 12, 12, 12, 12, 12, 12],
                },
                y2: VP8Matrix {
                    q: [
                        314, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440,
                        440,
                    ],
                    iq: [
                        417, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297,
                        297,
                    ],
                    bias: [
                        49152, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296,
                        55296, 55296, 55296, 55296, 55296, 55296,
                    ],
                    zthresh: [
                        196, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
                        255,
                    ],
                    sharpen: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                },
                uv: VP8Matrix {
                    q: [
                        132, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284,
                        284,
                    ],
                    iq: [
                        992, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461,
                        461,
                    ],
                    bias: [
                        56320, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880,
                        58880, 58880, 58880, 58880, 58880, 58880,
                    ],
                    zthresh: [
                        75, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156,
                        156,
                    ],
                    sharpen: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                },
                alpha: 0,
                beta: 0,
                quant: 154,
                fstrength: 0,
                max_edge: 0,
                min_disto: 3140,
                lambda_i16: 559872,
                lambda_i4: 1785,
                lambda_uv: 3544,
                lambda_mode: 595,
                tlambda: 362,
                lambda_trellis_i16: 46656,
                lambda_trellis_i4: 66654,
                lambda_trellis_uv: 151250,
                i4_penalty: 76176000,
            },
            VP8SegmentInfo {
                y1: VP8Matrix {
                    q: [52, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64],
                    iq: [
                        2520, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048,
                        2048, 2048, 2048, 2048,
                    ],
                    bias: [
                        49152, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320,
                        56320, 56320, 56320, 56320, 56320, 56320,
                    ],
                    zthresh: [32, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36],
                    sharpen: [0, 0, 1, 2, 0, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2],
                },
                y2: VP8Matrix {
                    q: [104, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99],
                    iq: [
                        1260, 1323, 1323, 1323, 1323, 1323, 1323, 1323, 1323, 1323, 1323, 1323,
                        1323, 1323, 1323, 1323,
                    ],
                    bias: [
                        49152, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296,
                        55296, 55296, 55296, 55296, 55296, 55296,
                    ],
                    zthresh: [65, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57],
                    sharpen: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                },
                uv: VP8Matrix {
                    q: [52, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64],
                    iq: [
                        2520, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048,
                        2048, 2048, 2048, 2048,
                    ],
                    bias: [
                        56320, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880,
                        58880, 58880, 58880, 58880, 58880, 58880,
                    ],
                    zthresh: [29, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35],
                    sharpen: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                },
                alpha: 0,
                beta: 0,
                quant: 57,
                fstrength: 0,
                max_edge: 0,
                min_disto: 1040,
                lambda_i16: 29403,
                lambda_i4: 93,
                lambda_uv: 186,
                lambda_mode: 31,
                tlambda: 82,
                lambda_trellis_i16: 2450,
                lambda_trellis_i4: 3472,
                lambda_trellis_uv: 7938,
                i4_penalty: 3969000,
            },
            VP8SegmentInfo {
                y1: VP8Matrix {
                    q: [
                        157, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284,
                        284,
                    ],
                    iq: [
                        834, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461,
                        461,
                    ],
                    bias: [
                        49152, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320,
                        56320, 56320, 56320, 56320, 56320, 56320,
                    ],
                    zthresh: [
                        98, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162,
                        162,
                    ],
                    sharpen: [0, 4, 8, 12, 4, 8, 12, 12, 8, 12, 12, 12, 12, 12, 12, 12],
                },
                y2: VP8Matrix {
                    q: [
                        314, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440, 440,
                        440,
                    ],
                    iq: [
                        417, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297, 297,
                        297,
                    ],
                    bias: [
                        49152, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296,
                        55296, 55296, 55296, 55296, 55296, 55296,
                    ],
                    zthresh: [
                        196, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
                        255,
                    ],
                    sharpen: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                },
                uv: VP8Matrix {
                    q: [
                        132, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284,
                        284,
                    ],
                    iq: [
                        992, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461, 461,
                        461,
                    ],
                    bias: [
                        56320, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880,
                        58880, 58880, 58880, 58880, 58880, 58880,
                    ],
                    zthresh: [
                        75, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156,
                        156,
                    ],
                    sharpen: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                },
                alpha: 0,
                beta: 0,
                quant: 215,
                fstrength: 0,
                max_edge: 0,
                min_disto: 3140,
                lambda_i16: 559872,
                lambda_i4: 1785,
                lambda_uv: 3544,
                lambda_mode: 595,
                tlambda: 362,
                lambda_trellis_i16: 46656,
                lambda_trellis_i4: 66654,
                lambda_trellis_uv: 151250,
                i4_penalty: 76176000,
            },
        ];
        for method in [0, 4] {
            let mut enc: VP8Encoder = unsafe { MaybeUninit::zeroed().assume_init() };
            enc.method = method as c_int;
            let mut config: WebPConfig = unsafe { MaybeUninit::zeroed().assume_init() };
            config.sns_strength = 42; // Some random value between 0 and 100.
            enc.config = &mut config;
            let num_segments = 4;
            enc.segment_hdr.num_segments = num_segments;
            let params = [
                44, 54, 249, 213, 162, 48, 79, 124, 167, 154, 114, 170, 101, 36, 129, 60, 121, 219,
                57, 190, 139, 112, 176, 32, 144, 150, 174, 215, 9, 108, 94, 33, 146, 69, 209, 59,
            ];
            let mut mat = VP8Matrix {
                q: [
                    0xea9c, 0x2345, 0xd427, 0x406f, 0x3462, 0xcbfc, 0xc098, 0x47e6, 0xcfd3, 0xe400,
                    0x474e, 0x0348, 0xd644, 0x094d, 0x0a91, 0x501d,
                ],
                iq: [
                    0xb06f, 0x158b, 0x3f48, 0x6f90, 0x12ef, 0x4e79, 0x7628, 0xaf16, 0x9407, 0x15d1,
                    0x6891, 0x4973, 0xe24e, 0x300b, 0x192e, 0x82e7,
                ],
                bias: [
                    0x2ffa5d85, 0xb4cd5026, 0x10eac494, 0xf544f7a6, 0x7568d0ba, 0xf7ca1b72,
                    0x93570433, 0x11835a81, 0x14d195ae, 0xd2239a93, 0x315f4abe, 0xa4a595af,
                    0x7626e6f6, 0x1c75553d, 0x7c9b1dca, 0xc0e5fd09,
                ],
                zthresh: [
                    0x27895c3a, 0x46ae0d6a, 0x068b856c, 0xbb677a7c, 0x42024a5d, 0x9587c85f,
                    0x87f4b686, 0x821b45ca, 0xba7be190, 0x721bef7e, 0x80546541, 0x7b2557f1,
                    0x548919a2, 0xbee48de5, 0x023efa6b, 0xd0049737,
                ],
                sharpen: [
                    0xb505, 0xc592, 0x9a7c, 0x9bd7, 0x4adb, 0xf62e, 0xcfd2, 0x4187, 0xe2c2, 0xb348,
                    0x9ef5, 0x3bb1, 0xd2d5, 0x1d51, 0x6c9f, 0x2f86,
                ],
            };
            for i in 0..num_segments as usize {
                enc.dqm[i].quant = params[9 * i];
                enc.dqm[i].y1 = mat.clone();
                enc.dqm[i].y2 = mat.clone();
                enc.dqm[i].uv = mat.clone();
                enc.dqm[i].lambda_i4 = params[9 * i + 1];
                enc.dqm[i].lambda_i16 = params[9 * i + 2];
                enc.dqm[i].lambda_uv = params[9 * i + 3];
                enc.dqm[i].lambda_mode = params[9 * i + 4];
                enc.dqm[i].lambda_trellis_i4 = params[9 * i + 5];
                enc.dqm[i].lambda_trellis_i16 = params[9 * i + 6];
                enc.dqm[i].lambda_trellis_uv = params[9 * i + 7];
                enc.dqm[i].tlambda = params[9 * i + 8];
            }

            setup_matrices(&mut enc);

            for i in 0..num_segments as usize {
                verify_eq!(
                    (enc.method, i, &enc.dqm[i]),
                    (method as c_int, i, &want_segment_info[method + i])
                )?;
            }
        }

        Ok(())
    }

    #[gtest]
    fn test_setup_filter_strength() -> Result<()> {
        for filter_type in [0, 1] {
            let mut enc: VP8Encoder = unsafe { MaybeUninit::zeroed().assume_init() };
            let mut config: WebPConfig = unsafe { MaybeUninit::zeroed().assume_init() };
            // Set all the fields used by the function.
            // filter_strength in [0..500]
            config.filter_strength = 50;
            // The function only cares whether filter_type = 0 or != 0, let's test both.
            config.filter_type = filter_type;
            config.filter_sharpness = 42;
            enc.config = &mut config;
            enc.dqm[0].quant = 159;
            enc.dqm[0].beta = 91;
            enc.dqm[1].quant = 150;
            enc.dqm[1].beta = 142;
            enc.dqm[2].quant = 95;
            enc.dqm[2].beta = 223;
            enc.dqm[3].quant = 191;
            enc.dqm[3].beta = 67;

            setup_filter_strength(&mut enc);

            let failure_message = format!("For filter_type={filter_type}");
            verify_eq!(enc.filter_hdr.level, 45).failure_message(&failure_message)?;
            verify_eq!(enc.filter_hdr.simple, 1 - filter_type).failure_message(&failure_message)?;
            verify_eq!(enc.filter_hdr.sharpness, 42).failure_message(&failure_message)?;
            verify_eq!(enc.dqm[0].fstrength, 45).failure_message(&failure_message)?;
            verify_eq!(enc.dqm[1].fstrength, 39).failure_message(&failure_message)?;
            verify_eq!(enc.dqm[2].fstrength, 19).failure_message(&failure_message)?;
            verify_eq!(enc.dqm[3].fstrength, 48).failure_message(&failure_message)?;
        }

        Ok(())
    }

    #[gtest]
    fn test_quality_to_compression() -> Result<()> {
        let cases = [
            (0., 0.),
            (0.1, 0.4054801330382267),
            (0.2, 0.5108729549290354),
            (0.25, 0.5503212081491045),
            (0.3, 0.5848035476425733),
            (0.4, 0.6436595897370865),
            (0.5, 0.6933612743506347),
            (0.6, 0.7368062997280773),
            (0.7, 0.7756555904835206),
            (0.75, 0.7937005259840998),
            (0.8, 0.8434326653017493),
            (0.9, 0.9283177667225558),
            (1., 1.),
            // Supposedly invalid inputs?
            (10., 2.668401648721945),
        ];

        for (input, want) in cases.into_iter() {
            verify_float_eq!(quality_to_compression(input), want)
                .failure_message(format!("quality_to_compression({input}) != {want}"))?;
        }

        // Invalid inputs, returning NAN
        verify_true!(quality_to_compression(-10.).is_nan())?;
        verify_true!(quality_to_compression(-1.).is_nan())?;

        Ok(())
    }

    #[gtest]
    fn test_quality_to_jpeg_compression() -> Result<()> {
        let cases = [
            // Tests all combinations of c = [0, 0.5, 1] and alpha = [0, 0.3, 0.5, 0.85, 1].
            // The values from alpha are chosen because AMIN == 0.3 and AMAX == 0.85.
            (0.0, 0.0, 0.),
            (0.0, 0.3, 0.),
            (0.0, 0.5, 0.),
            (0.0, 0.85, 0.),
            (0.0, 1.0, 0.),
            (0.5, 0.0, 0.5358867312681466),
            (0.5, 0.3, 0.5358867312681466),
            (0.5, 0.5, 0.6078630297558534),
            (0.5, 0.85, 0.757858283255199),
            (0.5, 1.0, 0.757858283255199),
            (1.0, 0.0, 1.),
            (1.0, 0.3, 1.),
            (1.0, 0.5, 1.),
            (1.0, 0.85, 1.),
            (1.0, 1.0, 1.),
            // A few other cases for more variety, especially on c.
            (0.2, 0.4, 0.27193789017744413),
            (0.7, 0.7, 0.8258786162678639),
            // Supposedly invalid inputs?
            (0.0, -1.0, 0.),
            (0.5, -1.0, 0.5358867312681466),
            (1.0, -1.0, 1.),
            (5.0, -1.0, 4.256699612603923),
            (5.0, 100.0, 1.9036539387158786),
        ];

        for (c, alpha, want) in cases.into_iter() {
            verify_float_eq!(quality_to_jpeg_compression(c, alpha), want)
                .failure_message(format!("quality_to_jpeg_compression({c}, {alpha}) != {want}"))?;
        }

        // Invalid inputs, returning NAN
        verify_true!(quality_to_jpeg_compression(-5., -3.).is_nan())?;
        verify_true!(quality_to_jpeg_compression(-1., 0.).is_nan())?;

        Ok(())
    }

    #[gtest]
    fn test_segments_are_equivalent() -> Result<()> {
        let mut s1 = VP8SegmentInfo::default();
        // Mostly random numbers, the important thing is no field is 0, to be different than the
        // default on every dimension.
        let s2 = VP8SegmentInfo {
            y1: VP8Matrix {
                q: [40, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48],
                iq: [
                    3276, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730,
                    2730, 2730, 2730,
                ],
                bias: [
                    49152, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320, 56320,
                    56320, 56320, 56320, 56320, 56320,
                ],
                zthresh: [25, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27],
                sharpen: [1, 1, 1, 2, 1, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2],
            },
            y2: VP8Matrix {
                q: [80, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74],
                iq: [
                    1638, 1771, 1771, 1771, 1771, 1771, 1771, 1771, 1771, 1771, 1771, 1771, 1771,
                    1771, 1771, 1771,
                ],
                bias: [
                    49152, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296, 55296,
                    55296, 55296, 55296, 55296, 55296,
                ],
                zthresh: [50, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42],
                sharpen: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            },
            uv: VP8Matrix {
                q: [40, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48],
                iq: [
                    3276, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730, 2730,
                    2730, 2730, 2730,
                ],
                bias: [
                    56320, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880, 58880,
                    58880, 58880, 58880, 58880, 58880,
                ],
                zthresh: [22, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26],
                sharpen: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            },
            alpha: 1,
            beta: 1,
            quant: 44,
            fstrength: 3,
            max_edge: 1,
            min_disto: 800,
            lambda_i16: 16428,
            lambda_i4: 54,
            lambda_uv: 108,
            lambda_mode: 18,
            tlambda: 1,
            lambda_trellis_i16: 1369,
            lambda_trellis_i4: 2016,
            lambda_trellis_uv: 4608,
            i4_penalty: 2304000,
        };

        verify_false!(segments_are_equivalent(&s1, &s2))?;
        s1.quant = 44;
        // equal quants, but different fstrengths
        verify_false!(segments_are_equivalent(&s1, &s2))?;
        s1.fstrength = 3;
        // equal quants and fstrengths
        verify_true!(segments_are_equivalent(&s1, &s2))?;
        // equal fstrengths, but different quants
        s1.quant = 43;
        verify_false!(segments_are_equivalent(&s1, &s2))?;

        Ok(())
    }

    #[gtest]
    fn test_simplify_segments() -> Result<()> {
        struct TestCase {
            name: String,
            num_segments: c_int,
            // alphas is just used as a way to have equivalent segments that are differents
            alphas: Vec<c_int>,
            quants: Vec<c_int>,
            fstrengths: Vec<c_int>,
            mb_w: c_int,
            mb_h: c_int,
            // mb_info is the representation of the VP8MBInfo bitfield
            mb_info: Vec<u32>,
            want_num_segments: c_int,
            // want_segments is a list of indices of the input segments we want in output
            want_segments: Vec<usize>,
            // want_mb_info is the representation of the VP8MBInfo bitfield
            want_mb_info: Vec<u32>,
        };
        let cases = [
            TestCase {
                name: "Four segments, all different".to_string(),
                num_segments: 4,
                alphas: vec![0, 1, 2, 3],
                quants: vec![0, 1, 2, 3],
                fstrengths: vec![4, 5, 6, 7],
                mb_w: 2,
                mb_h: 2,
                mb_info: vec![0x0123, 0x4567, 0x89ab, 0xcdef],
                want_num_segments: 4,
                want_segments: vec![0, 1, 2, 3],
                want_mb_info: vec![0x0123, 0x4567, 0x89ab, 0xcdef],
            },
            TestCase {
                name: "Four segments, all identicals".to_string(),
                num_segments: 4,
                alphas: vec![0, 0, 0, 0],
                quants: vec![1, 1, 1, 1],
                fstrengths: vec![2, 2, 2, 2],
                mb_w: 2,
                mb_h: 2,
                mb_info: vec![0x0123, 0x4567, 0x89ab, 0xcdef],
                want_num_segments: 1,
                want_segments: vec![0],
                // Segments are updated in macroblocks.
                want_mb_info: vec![0x0103, 0x4507, 0x898b, 0xcd8f],
            },
            TestCase {
                name: "Four segments, all equivalents".to_string(),
                num_segments: 4,
                alphas: vec![0, 1, 2, 3],
                quants: vec![1, 1, 1, 1],
                fstrengths: vec![2, 2, 2, 2],
                mb_w: 2,
                mb_h: 2,
                mb_info: vec![0x0123, 0x4567, 0x89ab, 0xcdef],
                want_num_segments: 1,
                // Although num_segments is set to 1, the 4 dqms are still here
                // and they are now all equals.
                want_segments: vec![0, 0, 0, 0],
                // Segments are updated in macroblocks.
                want_mb_info: vec![0x0103, 0x4507, 0x898b, 0xcd8f],
            },
            TestCase {
                name: "Four segments, 2 pairs are equivalents".to_string(),
                num_segments: 4,
                alphas: vec![0, 1, 2, 3],
                quants: vec![1, 2, 2, 1],
                fstrengths: vec![2, 1, 1, 2],
                mb_w: 2,
                mb_h: 2,
                mb_info: vec![0x0123, 0x4567, 0x89ab, 0xcdef],
                want_num_segments: 2,
                // Although num_segments is set to 2, the 4 dqms are still here
                // and the useless ones are copied from the last.
                want_segments: vec![0, 1, 1, 1],
                // Segments are updated in macroblocks.
                want_mb_info: vec![0x0123, 0x4507, 0x89ab, 0xcd8f],
            },
            TestCase {
                // This should never happen in practice, but the C code is written in a way to cap
                // num_segments.
                name: "Invalid num_segments is capped to NUM_MB_SEGMENTS".to_string(),
                num_segments: 5,
                alphas: vec![0, 1, 2, 3],
                quants: vec![1, 2, 2, 1],
                fstrengths: vec![2, 1, 1, 2],
                mb_w: 2,
                mb_h: 2,
                mb_info: vec![0x0123, 0x4567, 0x89ab, 0xcdef],
                want_num_segments: 2,
                // Although num_segments is set to 2, the 4 dqms are still here
                // and the useless ones are copied from the last.
                want_segments: vec![0, 1, 1, 1],
                // Segments are updated in macroblocks.
                want_mb_info: vec![0x0123, 0x4507, 0x89ab, 0xcd8f],
            },
        ];
        for test in cases {
            let mut enc: VP8Encoder = unsafe { MaybeUninit::zeroed().assume_init() };
            enc.segment_hdr.num_segments = test.num_segments;
            let mut in_segments = vec![];
            for (i, _) in test.alphas.iter().enumerate() {
                enc.dqm[i].alpha = test.alphas[i];
                enc.dqm[i].quant = test.quants[i];
                enc.dqm[i].fstrength = test.fstrengths[i];
                in_segments.push(enc.dqm[i].clone());
            }
            enc.mb_w = test.mb_w;
            enc.mb_h = test.mb_h;
            let mut mb_infos =
                test.mb_info.iter().map(|v| VP8MBInfo(*v as VP8MBInfoSize)).collect::<Vec<_>>();
            enc.mb_info = mb_infos.as_mut_ptr();

            simplify_segments(&mut enc);

            verify_eq!(enc.segment_hdr.num_segments, test.want_num_segments)
                .failure_message(format!("In test case {}", test.name))?;

            for (i, want) in test.want_segments.iter().enumerate() {
                verify_eq!(enc.dqm[i], in_segments[*want])
                    .failure_message(format!("In test case {} for segment {i}", test.name))?;
            }
            for i in 0..(enc.mb_w * enc.mb_h) as usize {
                verify_eq!(
                    unsafe { (*enc.mb_info.add(i)).clone() },
                    VP8MBInfo(test.want_mb_info[i] as VP8MBInfoSize)
                )
                .failure_message(format!("In test case {} for macroblock {i}", test.name))?;
            }
        }

        Ok(())
    }

    #[gtest]
    fn test_vp8_set_segment_params() -> Result<()> {
        struct TestCase {
            name: String,
            quality: c_float,
            sns_strength: c_int,
            emulate_jpeg_size: c_int,

            // These 'want' fields are set by the vp8_set_segment_params function itself
            want_base_quant: c_int,
            want_quants: Vec<c_int>,
            want_dq_y1_dc: c_int,
            want_dq_y2_ac: c_int,
            want_dq_y2_dc: c_int,
            want_dq_uv_ac: c_int,
            want_dq_uv_dc: c_int,

            // These 'want' fields are set by callee functions (setup_filter_strength,
            // simplify_segments and setup_matrices respectively) and are an indirect way to verify
            // these functions are called, though full validation of their logic is done by their
            // own tests.
            want_filter_level: c_int,
            want_num_segments: c_int,
            want_tlambdas: Vec<c_int>,
        };
        let cases = [
            TestCase {
                name: "quality=0.2 sns_strength=42 emulate_jpeg_size=true".to_string(),
                quality: 20.,
                sns_strength: 42,
                emulate_jpeg_size: 1,
                want_base_quant: 97,
                want_quants: vec![97, 93, 88, 83],
                want_dq_y1_dc: 0,
                want_dq_y2_ac: 0,
                want_dq_y2_dc: 0,
                want_dq_uv_ac: -2,
                want_dq_uv_dc: -1,
                want_filter_level: 63,
                want_num_segments: 4,
                want_tlambdas: vec![1, 1, 1, 1],
            },
            TestCase {
                name: "quality=0.5 sns_strength=42 emulate_jpeg_size=true".to_string(),
                quality: 50.,
                sns_strength: 42,
                emulate_jpeg_size: 1,
                want_base_quant: 58,
                want_quants: vec![58, 55, 50, 46],
                want_dq_y1_dc: 0,
                want_dq_y2_ac: 0,
                want_dq_y2_dc: 0,
                want_dq_uv_ac: -2,
                want_dq_uv_dc: -1,
                want_filter_level: 63,
                want_num_segments: 4,
                want_tlambdas: vec![1, 1, 1, 1],
            },
            TestCase {
                name: "quality=1.0 sns_strength=42 emulate_jpeg_size=true".to_string(),
                quality: 100.,
                sns_strength: 42,
                emulate_jpeg_size: 1,
                want_base_quant: 0,
                want_quants: vec![0, 0, 0, 0],
                want_dq_y1_dc: 0,
                want_dq_y2_ac: 0,
                want_dq_y2_dc: 0,
                want_dq_uv_ac: -2,
                want_dq_uv_dc: -1,
                want_filter_level: 4,
                want_num_segments: 1,
                want_tlambdas: vec![1, 0, 0, 0],
            },
            TestCase {
                name: "quality=0.5 sns_strength=42 emulate_jpeg_size=false".to_string(),
                quality: 50.,
                sns_strength: 42,
                emulate_jpeg_size: 0,
                want_base_quant: 38,
                want_quants: vec![38, 36, 33, 29],
                want_dq_y1_dc: 0,
                want_dq_y2_ac: 0,
                want_dq_y2_dc: 0,
                want_dq_uv_ac: -2,
                want_dq_uv_dc: -1,
                want_filter_level: 63,
                want_num_segments: 4,
                want_tlambdas: vec![1, 1, 1, 1],
            },
            TestCase {
                name: "quality=0.5 sns_strength=21 emulate_jpeg_size=true".to_string(),
                quality: 50.,
                sns_strength: 21,
                emulate_jpeg_size: 1,
                want_base_quant: 58,
                want_quants: vec![58, 57, 55, 53],
                want_dq_y1_dc: 0,
                want_dq_y2_ac: 0,
                want_dq_y2_dc: 0,
                want_dq_uv_ac: -1,
                want_dq_uv_dc: 0,
                want_filter_level: 63,
                want_num_segments: 4,
                want_tlambdas: vec![1, 1, 1, 1],
            },
            // Boundary quality where f32 division (quality / 100.) yielded quant=2 instead of
            // C's f64-division quant=3.
            TestCase {
                name: "quality=96.539734 sns_strength=0 emulate_jpeg_size=false".to_string(),
                quality: 96.539734f32,
                sns_strength: 0,
                emulate_jpeg_size: 0,
                want_base_quant: 3,
                want_quants: vec![3, 3, 3, 3],
                want_dq_y1_dc: 0,
                want_dq_y2_ac: 0,
                want_dq_y2_dc: 0,
                want_dq_uv_ac: 0,
                want_dq_uv_dc: 0,
                want_filter_level: 4,
                want_num_segments: 1,
                want_tlambdas: vec![1, 0, 0, 0],
            },
        ];
        for test in cases {
            let num_segments = 4;
            let mut enc: VP8Encoder = unsafe { MaybeUninit::zeroed().assume_init() };
            let mut config: WebPConfig = unsafe { MaybeUninit::zeroed().assume_init() };
            config.sns_strength = test.sns_strength;
            config.emulate_jpeg_size = test.emulate_jpeg_size;
            config.filter_strength = 250; // Needed for setup_filter_strength to have an effect
            enc.config = &mut config;
            enc.segment_hdr.num_segments = num_segments;
            enc.alpha = 17;
            enc.uv_alpha = 29;
            enc.filter_hdr.sharpness = 6;

            for i in 0..num_segments {
                enc.dqm[i as usize].alpha = 30 * i;
            }

            vp8_set_segment_params(&mut enc, test.quality);

            for i in 0..num_segments {
                verify_eq!(enc.dqm[i as usize].quant, test.want_quants[i as usize])
                    .failure_message(format!(
                        "For test '{}', unexpected enc.dqm[{i}].quant",
                        test.name
                    ))?;
                verify_eq!(enc.dqm[i as usize].tlambda, test.want_tlambdas[i as usize])
                    .failure_message(format!(
                        "For test '{}', unexpected enc.dqm[{i}].tlambda",
                        test.name
                    ))?;
            }
            verify_eq!(enc.base_quant, test.want_base_quant)
                .failure_message(format!("For test '{}'", test.name))?;
            verify_eq!(enc.dq_y1_dc, test.want_dq_y1_dc)
                .failure_message(format!("For test '{}'", test.name))?;
            verify_eq!(enc.dq_y2_ac, test.want_dq_y2_ac)
                .failure_message(format!("For test '{}'", test.name))?;
            verify_eq!(enc.dq_y2_dc, test.want_dq_y2_dc)
                .failure_message(format!("For test '{}'", test.name))?;
            verify_eq!(enc.dq_uv_ac, test.want_dq_uv_ac)
                .failure_message(format!("For test '{}'", test.name))?;
            verify_eq!(enc.dq_uv_dc, test.want_dq_uv_dc)
                .failure_message(format!("For test '{}'", test.name))?;
            verify_eq!(enc.filter_hdr.level, test.want_filter_level)
                .failure_message(format!("For test '{}'", test.name))?;
            verify_eq!(enc.segment_hdr.num_segments, test.want_num_segments)
                .failure_message(format!("For test '{}'", test.name))?;
        }

        Ok(())
    }

    #[gtest]
    fn test_vp8_init_score() -> Result<()> {
        let mut score1 = VP8ModeScore::default();

        score1.d = 42;
        score1.sd = 42;
        score1.r = 42;
        score1.h = 42;
        score1.nz = 42;

        let mut score2 = VP8ModeScore::default();
        score2.score = 0x7fffffffffffff;

        init_score(&mut score1);

        verify_eq!(score1, score2)
    }

    #[gtest]
    fn test_vp8_copy_score() -> Result<()> {
        let mut score1 = VP8ModeScore::default();

        score1.d = 42;
        score1.sd = 42;
        score1.r = 42;
        score1.h = 42;
        score1.nz = 42;

        let mut score2 = VP8ModeScore::default();

        copy_score(&mut score2, &score1);

        verify_eq!(score1, score2)
    }

    #[gtest]
    fn test_vp8_add_score() -> Result<()> {
        let mut score1 = VP8ModeScore::default();
        score1.d = 1;
        score1.sd = 2;
        score1.r = 3;
        score1.h = 4;
        score1.nz = 5;

        let mut score2 = VP8ModeScore::default();
        score1.d = 3;
        score1.sd = 5;
        score1.r = 7;
        score1.h = 9;
        score1.nz = 11;

        add_score(&mut score2, &score1);

        let mut want_score = VP8ModeScore::default();
        want_score.d = 4;
        want_score.sd = 7;
        want_score.r = 10;
        want_score.h = 13;
        want_score.nz = 15;

        verify_eq!(score1, score2)
    }
}
