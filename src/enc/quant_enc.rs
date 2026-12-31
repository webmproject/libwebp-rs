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

/// Init/Copy the common fields in score.
fn init_score(rd: &mut VP8ModeScore) {
    rd.d = 0;
    rd.sd = 0;
    rd.r = 0;
    rd.h = 0;
    rd.nz = 0;
    rd.score = MAX_COST;
}

fn copy_score(dst: &mut VP8ModeScore, src: &VP8ModeScore) {
    dst.d = src.d;
    dst.sd = src.sd;
    dst.r = src.r;
    dst.h = src.h;
    dst.nz = src.nz; // note that nz is not accumulated, but just copied.
    dst.score = src.score;
}

fn add_score(dst: &mut VP8ModeScore, src: &VP8ModeScore) {
    dst.d += src.d;
    dst.sd += src.sd;
    dst.r += src.r;
    dst.h += src.h;
    dst.nz |= src.nz; // here, new nz bits are accumulated.
    dst.score += src.score;
}

//------------------------------------------------------------------------------
// Performs trellis-optimized quantization.

/// Trellis node
#[repr(C)]
#[derive(Clone, Debug, Default)]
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
unsafe fn node(nodes: &mut [[Node; NUM_NODES as usize]; 16], n: usize, l: usize) -> *mut Node {
    unsafe { nodes.get_unchecked_mut(n).get_unchecked_mut(l + MIN_DELTA as usize) }
}

#[inline(always)]
unsafe fn score_state(
    score_states: &mut [[ScoreState; NUM_NODES as usize]; 2],
    n: usize,
    l: usize,
) -> *mut ScoreState {
    unsafe { score_states.get_unchecked_mut(n).get_unchecked_mut(l + MIN_DELTA as usize) }
}

#[inline(always)]
fn set_rd_score(lambda: c_int, rd: *mut VP8ModeScore) {
    unsafe {
        (*rd).score =
            ((*rd).r + (*rd).h) * lambda as ScoreT + RD_DISTO_MULT as ScoreT * ((*rd).d + (*rd).sd);
    }
}

#[inline(always)]
fn rd_score_trellis(lambda: c_int, rate: ScoreT, distortion: ScoreT) -> ScoreT {
    unsafe {
        rate.unchecked_mul(lambda as ScoreT)
            .unchecked_add((RD_DISTO_MULT as ScoreT).unchecked_mul(distortion))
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

// TODO: b/425837989 - Porting this function to Rust introduced a performance
// regression of ~3% on the first 4 tests of encoding (no effect on the last 2):
// go/cl828855852-regression
// Some effort has been spent reducing the performance impact by using wrapping
// arithmetic (unchecked_add/mul and wrapping_add/offset/div) but couldn't fully
// eliminate the regression.
// Attempts to use `get_unchecked` on arrays didn't bring a significant
// performance gain.
fn trellis_quantize_block(
    enc: *const VP8Encoder,
    in_: *mut i16,
    out: *mut i16,
    ctx0: c_int,
    coeff_type: c_int,
    mtx: *const VP8Matrix,
    lambda: c_int,
) -> c_int {
    unsafe {
        let probas = &(*enc).proba.coeffs[coeff_type as usize];
        let costs = &(*enc).proba.remapped_costs[coeff_type as usize];
        let first = if coeff_type == CoefficientType::TypeI16AC as c_int { 1 } else { 0 };
        let mut nodes: [[Node; NUM_NODES as usize]; 16] =
            mem::MaybeUninit::<_>::zeroed().assume_init();
        let mut score_states: [[ScoreState; NUM_NODES as usize]; 2] =
            mem::MaybeUninit::<_>::zeroed().assume_init();
        let mut ss_cur: *mut ScoreState = score_state(&mut score_states, 0, MIN_DELTA as usize);
        let mut ss_prev: *mut ScoreState = score_state(&mut score_states, 1, MIN_DELTA as usize);
        let mut best_path: [c_int; 3] = [-1, -1, -1]; // store best-last/best-level/best-previous
        let mut best_score: ScoreT = 0;
        let mut n: c_int = 0;
        let mut m: c_int = 0;
        let mut p: c_int = 0;
        let mut last: c_int = 0;

        {
            let mut cost: ScoreT = 0;
            let thresh = ((*mtx).q[1] as c_int).unchecked_mul((*mtx).q[1] as c_int).wrapping_div(4);
            let last_proba: c_int = (*probas)
                .get_unchecked(VP8_ENC_BANDS[first as usize] as usize)
                .get_unchecked(ctx0 as usize)[0] as c_int;

            // compute the position of the last interesting coefficient
            last = first - 1;

            for n in (first..16).rev() {
                let j = *ZIGZAG.get_unchecked(n as usize) as usize;
                let err =
                    (*in_.wrapping_add(j) as c_int).unchecked_mul((*in_.wrapping_add(j) as c_int));
                if err > thresh {
                    last = n;
                    break;
                }
            }

            // we don't need to go inspect up to n = 16 coeffs. We can just go up
            // to last + 1 (inclusive) without losing much.
            if last < 15 {
                last += 1;
            }

            // compute 'skip' score. This is the max score one can do.
            cost = vp8_bit_cost(0, last_proba as u8) as ScoreT;
            best_score = rd_score_trellis(lambda, cost, 0);

            // initialize source node.
            for m in -MIN_DELTA..=MAX_DELTA {
                let rate = if ctx0 == 0 { vp8_bit_cost(1, last_proba as u8) as ScoreT } else { 0 };
                (*ss_cur.wrapping_offset(m as isize)).score = rd_score_trellis(lambda, rate, 0);
                (*ss_cur.wrapping_offset(m as isize)).costs =
                    *(*costs).get_unchecked(first as usize).get_unchecked(ctx0 as usize);
            }
        }

        // traverse trellis.
        for n in first..=last {
            let j = *ZIGZAG.get_unchecked(n as usize) as usize;
            let q = (*mtx).q[j] as u32;
            let i_q = (*mtx).iq[j] as u32;
            let b = bias(0x00 as usize) as u32; // neutral bias

            // note: it's important to take sign of the _original_ coeff,
            // so we don't have to consider level < 0 afterward.
            let sign = (*in_.wrapping_add(j) < 0) as c_int;
            let coeff0: i32 =
                (*in_.wrapping_add(j) as i32).abs().unchecked_add((*mtx).sharpen[j] as i32);
            let mut level0: c_int = quantdiv(coeff0 as u32, i_q, b);
            let mut thresh_level: c_int = quantdiv(coeff0 as u32, i_q, bias(0x80 as usize) as u32);
            if thresh_level > MAX_LEVEL as c_int {
                thresh_level = MAX_LEVEL as c_int;
            }
            if level0 > MAX_LEVEL as c_int {
                level0 = MAX_LEVEL as c_int;
            }

            {
                // Swap current and previous score states
                let tmp = ss_cur;
                ss_cur = ss_prev;
                ss_prev = tmp;
            }

            // test all alternate level values around level0.
            for m in -MIN_DELTA..=MAX_DELTA {
                let cur = node(&mut nodes, n as usize, m as usize);
                let level: c_int = level0.unchecked_add(m);
                let ctx: c_int = if level > 2 { 2 } else { level };
                let band = *VP8_ENC_BANDS.get_unchecked(n.unchecked_add(1) as usize) as c_int;
                let mut base_score: ScoreT = 0;
                let mut best_cur_score: ScoreT = 0;
                let mut best_prev: c_int = 0;
                let mut cost: ScoreT = 0;
                let mut score: ScoreT = 0;
                // costs is [16][NUM_CTX == 3] but ss_cur[m].costs is only read after
                // being swapped with ss_prev: the last value can be NULL.
                (*ss_cur.wrapping_offset(m as isize)).costs = if n.unchecked_add(1) < 16 {
                    *(*costs).get_unchecked(n.unchecked_add(1) as usize).get_unchecked(ctx as usize)
                } else {
                    ptr::null_mut()
                };
                if level < 0 || level > thresh_level {
                    (*ss_cur.wrapping_offset(m as isize)).score = MAX_COST;
                    // Node is dead.
                    continue;
                }

                {
                    // Compute delta_error = how much coding this level will
                    // subtract to max_error as distortion.
                    // Here, distortion = sum of (|coeff_i| - level_i * Q_i)^2
                    let new_error = coeff0.unchecked_sub(level.unchecked_mul(q as c_int));
                    let delta_error = (*WEIGHT_TRELLIS.get_unchecked(j) as c_int).unchecked_mul(
                        new_error
                            .unchecked_mul(new_error)
                            .unchecked_sub(coeff0.unchecked_mul(coeff0)),
                    );
                    base_score = rd_score_trellis(lambda, 0, delta_error as i64);
                }

                // Inspect all possible non-dead predecessors. Retain only the best one.
                // The base_score is added to all scores so it is only added for the final
                // value after the loop.
                cost = vp8_level_cost((*ss_prev.wrapping_offset(-MIN_DELTA as isize)).costs, level)
                    as ScoreT;
                best_cur_score = (*ss_prev.wrapping_offset(-MIN_DELTA as isize))
                    .score
                    .unchecked_add(rd_score_trellis(lambda, cost, 0));
                best_prev = -MIN_DELTA;
                for p in -MIN_DELTA + 1..=MAX_DELTA {
                    // Dead nodes (with ss_prev[p].score >= MAX_COST) are automatically
                    // eliminated since their score can't be better than the current best.
                    cost = vp8_level_cost((*ss_prev.wrapping_offset(p as isize)).costs, level)
                        as ScoreT;
                    // Examine node assuming it's a non-terminal one.
                    score = (*ss_prev.wrapping_offset(p as isize))
                        .score
                        .unchecked_add(rd_score_trellis(lambda, cost, 0));
                    if score < best_cur_score {
                        best_cur_score = score;
                        best_prev = p;
                    }
                }
                best_cur_score = best_cur_score.unchecked_add(base_score);
                // Store best finding in current node.
                (*cur).sign = sign as i8;
                (*cur).level = level as i16;
                (*cur).prev = best_prev as i8;
                (*ss_cur.wrapping_offset(m as isize)).score = best_cur_score;

                // Now, record best terminal node (and thus best entry in the graph).
                if level != 0 && best_cur_score < best_score {
                    let last_pos_cost: ScoreT = if n < 15 {
                        vp8_bit_cost(
                            0,
                            (*probas).get_unchecked(band as usize).get_unchecked(ctx as usize)[0],
                        ) as ScoreT
                    } else {
                        0
                    };
                    let last_pos_score = rd_score_trellis(lambda, last_pos_cost, 0);
                    score = best_cur_score.unchecked_add(last_pos_score);
                    if score < best_score {
                        best_score = score;
                        best_path[0] = n; // best eob position
                        best_path[1] = m; // best node index
                        best_path[2] = best_prev; // best predecessor
                    }
                }
            }
        }

        // Fresh start
        // Beware! We must preserve in[0]/out[0] value for TYPE_I16_AC case.
        if coeff_type == CoefficientType::TypeI16AC as c_int {
            memset(in_.wrapping_add(1).cast(), 0, 15 * size_of::<i16>());
            memset(out.wrapping_add(1).cast(), 0, 15 * size_of::<i16>());
        } else {
            memset(in_.cast(), 0, 16 * size_of::<i16>());
            memset(out.cast(), 0, 16 * size_of::<i16>());
        }
        if (best_path[0] == -1) {
            return 0; // skip!
        }

        {
            // Unwind the best path.
            // Note: best-prev on terminal node is not necessarily equal to the
            // best_prev for non-terminal. So we patch best_path[2] in.
            let mut nz: c_int = 0;
            let mut best_node = best_path[1];
            n = best_path[0];
            (*node(&mut nodes, n as usize, best_node as usize)).prev = best_path[2] as i8; // force best-prev for terminal

            while n >= first {
                let node = node(&mut nodes, n as usize, best_node as usize);
                let j = *ZIGZAG.get_unchecked(n as usize) as usize;
                (*out.wrapping_add(n as usize)) =
                    if (*node).sign != 0 { (*node).level.wrapping_neg() } else { (*node).level };
                nz |= (*node).level as i32;
                *in_.wrapping_add(j) =
                    (*out.wrapping_add(n as usize)).wrapping_mul((*mtx).q[j] as i16);
                best_node = (*node).prev as i32;
                n -= 1;
            }
            return (nz != 0) as c_int;
        }
    }

    0
}

//------------------------------------------------------------------------------
/// Performs: difference, transform, quantize, back-transform, add
/// all at once. Output is the reconstructed block in *yuv_out, and the
/// quantized levels in *levels.
fn reconstruct_intra_16(
    it: *mut VP8EncIterator,
    rd: *mut VP8ModeScore,
    yuv_out: *mut u8,
    mode: c_int,
) -> c_int {
    let mut nz: c_int = 0;
    unsafe {
        let enc = (*it).enc;
        let ref_ = (*it).yuv_p.add(VP8I16ModeOffsets[mode as usize] as usize);
        let src = (*it).yuv_in.add(Y_OFF_ENC);
        // Keep as a raw pointer: callers hold a raw pointer to `(*enc).dqm` across
        // this call, and forming a whole-struct `&mut` here would invalidate it.
        let dqm = &raw mut (*enc).dqm[(*(*it).mb).segment() as usize];
        let mut tmp: [[i16; 16]; 16] = Default::default();
        let mut dc_tmp: [i16; 16] = Default::default();

        for n in (0..16).step_by(2) {
            VP8FTransform2.expect("VP8FTransform2 must be set")(
                src.add(VP8Scan[n] as usize),
                ref_.add(VP8Scan[n] as usize),
                &mut tmp[n][0],
            );
        }
        VP8FTransformWHT.expect("VP8FTransformWHT must be set")(&tmp[0][0], &mut dc_tmp[0]);
        nz |= VP8EncQuantizeBlockWHT.expect("VP8EncQuantizeBlockWHT must be set")(
            &mut dc_tmp[0],
            &mut (*rd).y_dc_levels[0],
            &(*dqm).y2,
        ) << 24;

        if DO_TRELLIS_I16 && (*it).do_trellis != 0 {
            vp8_iterator_nz_to_bytes(it);
            let mut n = 0;
            for y in 0..4 {
                for x in 0..4 {
                    let ctx: c_int = (*it).top_nz[x] + (*it).left_nz[y];
                    let non_zero: c_int = trellis_quantize_block(
                        enc,
                        &mut tmp[n][0],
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
                    n += 1;
                }
            }
        } else {
            for n in (0..16).step_by(2) {
                // Zero-out the first coeff, so that: a) nz is correct below, and
                // b) finding 'last' non-zero coeffs in SetResidualCoeffs() is simplified.
                tmp[n][0] = 0;
                tmp[n + 1][0] = 0;
                nz |= VP8EncQuantize2Blocks.expect("VP8EncQuantize2Blocks must be set")(
                    &mut tmp[n][0],
                    &mut (*rd).y_ac_levels[n][0],
                    &(*dqm).y1,
                ) << n;
                debug_assert!((*rd).y_ac_levels[n + 0][0] == 0);
                debug_assert!((*rd).y_ac_levels[n + 1][0] == 0);
            }
        }

        // Transform back
        (vp8_dec_dsp().transform_wht.expect("VP8TransformWHT must be set"))(
            &mut dc_tmp[0],
            &mut tmp[0][0],
        );
        for n in (0..16).step_by(2) {
            VP8ITransform.expect("VP8ITransform must be set")(
                ref_.add(VP8Scan[n] as usize),
                &tmp[n][0],
                yuv_out.add(VP8Scan[n] as usize),
                1,
            );
        }
    }
    nz
}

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
        let ref_ = (*it).yuv_p.add(VP8I4ModeOffsets[mode as usize] as usize);
        // Keep as a raw pointer: callers hold a raw pointer to `(*enc).dqm` across
        // this call, and forming a whole-struct `&mut` here would invalidate it.
        let dqm = &raw mut (*enc).dqm[(*(*it).mb).segment() as usize];
        let mut tmp: [i16; 16] = Default::default();

        VP8FTransform.expect("VP8FTransform must be set")(src, ref_, &mut tmp[0]);
        if DO_TRELLIS_I4 && (*it).do_trellis != 0 {
            let x: c_int = (*it).i4 & 3;
            let y: c_int = (*it).i4 >> 2;
            let ctx: c_int = (*it).top_nz[x as usize] + (*it).left_nz[y as usize];
            nz = trellis_quantize_block(
                enc,
                &mut tmp[0],
                levels,
                ctx,
                CoefficientType::TypeI4AC as c_int,
                &mut (*dqm).y1,
                (*dqm).lambda_trellis_i4,
            );
        } else {
            nz = VP8EncQuantizeBlock.expect("VP8EncQuantizeBlock must be set")(
                &mut tmp[0],
                levels,
                &mut (*dqm).y1,
            );
        }
        VP8ITransform.expect("VP8ITransform must be set")(ref_, &mut tmp[0], yuv_out, 0);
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
fn quantize_single(v: *mut i16, mtx: *const VP8Matrix) -> c_int {
    unsafe {
        let mut val = *v;
        let sign = val < 0;
        if sign {
            val = -val;
        }
        if val as c_int > (*mtx).zthresh[0] as c_int {
            let q_v: c_int =
                quantdiv(val as u32, (*mtx).iq[0] as u32, (*mtx).bias[0]) * (*mtx).q[0] as c_int;
            let err = val as c_int - q_v;
            *v = if sign { -q_v as i16 } else { q_v as i16 };
            return if sign { -err >> DSCALE } else { err >> DSCALE };
        }
        *v = 0;
        if sign {
            -val as c_int >> DSCALE
        } else {
            val as c_int >> DSCALE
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
        for ch in (0..=1) {
            let top: *const i8 = &(*((*it).top_derr).add((*it).x as usize))[ch][0];
            let left: *const i8 = &(*it).left_derr[ch][0];
            let c: *mut i16 = tmp.add(ch * 4 * TMP_SUBARRAY_SIZE);
            *c.add(0 * TMP_SUBARRAY_SIZE) +=
                ((C1 * *top as i32 + C2 * *left as i32) >> (DSHIFT - DSCALE)) as i16;
            let err0 = quantize_single(&mut *c.add(0 * TMP_SUBARRAY_SIZE), mtx);
            *c.add(1 * TMP_SUBARRAY_SIZE) +=
                ((C1 * *top.add(1) as i32 + C2 * err0) >> (DSHIFT - DSCALE)) as i16;
            let err1 = quantize_single(&mut *c.add(1 * TMP_SUBARRAY_SIZE), mtx);
            *c.add(2 * TMP_SUBARRAY_SIZE) +=
                ((C1 * err0 + C2 * *left.add(1) as i32) >> (DSHIFT - DSCALE)) as i16;
            let err2 = quantize_single(&mut *c.add(2 * TMP_SUBARRAY_SIZE), mtx);
            *c.add(3 * TMP_SUBARRAY_SIZE) += ((C1 * err1 + C2 * err2) >> (DSHIFT - DSCALE)) as i16;
            let err3 = quantize_single(&mut *c.add(3 * TMP_SUBARRAY_SIZE), mtx);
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
        let mut tmp: [[i16; 16]; 8] = Default::default();

        for n in (0..8).step_by(2) {
            VP8FTransform2.expect("VP8FTransform2 must be set")(
                src.add(VP8ScanUV[n] as usize),
                ref_.add(VP8ScanUV[n] as usize),
                &mut tmp[n][0],
            );
        }
        if !(*it).top_derr.is_null() {
            correct_dc_values(it, &(*dqm).uv, &mut tmp[0][0], rd);
        }

        if (DO_TRELLIS_UV && (*it).do_trellis != 0) {
            let mut n = 0;
            for ch in (0..=2).step_by(2) {
                for y in 0..2 {
                    for x in 0..2 {
                        let ctx = (*it).top_nz[4 + ch + x] + (*it).left_nz[4 + ch + y];
                        let non_zero = trellis_quantize_block(
                            enc,
                            &mut tmp[n][0],
                            &mut (*rd).uv_levels[n][0],
                            ctx,
                            CoefficientType::TypeChromaA as c_int,
                            &mut (*dqm).uv,
                            (*dqm).lambda_trellis_uv,
                        );
                        (*it).left_nz[4 + ch + y] = non_zero;
                        (*it).top_nz[4 + ch + x] = non_zero;
                        nz |= non_zero << n;
                        n += 1;
                    }
                }
            }
        } else {
            for n in (0..8).step_by(2) {
                nz |= VP8EncQuantize2Blocks.expect("VP8EncQuantize2Blocks must be set")(
                    &mut tmp[n][0],
                    &mut (*rd).uv_levels[n][0],
                    &(*dqm).uv,
                ) << n;
            }
        }

        for n in (0..8).step_by(2) {
            VP8ITransform.expect("VP8ITransform must be set")(
                ref_.add(VP8ScanUV[n] as usize),
                &mut tmp[n][0],
                yuv_out.add(VP8ScanUV[n] as usize),
                1,
            );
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

fn pick_best_intra_16(it: *mut VP8EncIterator, rd: *mut VP8ModeScore) {
    const NUM_BLOCKS: c_int = 16;
    unsafe {
        // Keep as a raw pointer: helpers in this call stack access `(*enc).dqm`
        // via `it`, so holding `&mut` across calls causes aliasing UB.
        let dqm = &raw mut (*(*it).enc).dqm[(*(*it).mb).segment() as usize];
        let lambda = (*dqm).lambda_i16;
        let tlambda = (*dqm).tlambda;
        let src: *mut u8 = (*it).yuv_in.add(Y_OFF_ENC);
        let mut rd_tmp = VP8ModeScore::default();
        let mut rd_cur: *mut VP8ModeScore = &mut rd_tmp;
        let mut rd_best: *mut VP8ModeScore = rd;
        let mut flat = is_flat_source_16((*it).yuv_in.add(Y_OFF_ENC));

        (*rd).mode_i16 = -1;
        for mode in 0..NUM_PRED_MODES as c_int {
            let tmp_dst: *mut u8 = (*it).yuv_out2.add(Y_OFF_ENC); // scratch buffer
            (*rd_cur).mode_i16 = mode;

            // Reconstruct
            (*rd_cur).nz = reconstruct_intra_16(it, rd_cur, tmp_dst, mode) as u32;

            // Measure RD-score
            (*rd_cur).d = VP8SSE16x16.expect("VP8SSE16x16 must be set")(src, tmp_dst) as i64;
            (*rd_cur).sd = if tlambda != 0 {
                mult_8b(
                    tlambda,
                    VP8TDisto16x16.expect("VP8TDisto16x16 must be set")(src, tmp_dst, &WEIGHT_Y[0]),
                ) as i64
            } else {
                0
            };
            (*rd_cur).h = VP8FixedCostsI16[mode as usize] as i64;
            (*rd_cur).r = vp8_get_cost_luma16(it, rd_cur) as i64;
            if flat {
                // refine the first impression (which was in pixel space)
                flat = is_flat(&(*rd_cur).y_ac_levels[0][0], NUM_BLOCKS, FLATNESS_LIMIT_I16);
                if flat {
                    // Block is very flat. We put emphasis on the distortion being very low!
                    (*rd_cur).d *= 2;
                    (*rd_cur).sd *= 2;
                }
            }

            // Since we always examine Intra16 first, we can overwrite *rd directly.
            set_rd_score(lambda, rd_cur);
            if (mode == 0 || (*rd_cur).score < (*rd_best).score) {
                mem::swap(&mut rd_cur, &mut rd_best);
                swap_out(it);
            }
        }
        if (rd_best != rd) {
            libc::memcpy(rd.cast(), rd_best.cast(), size_of::<VP8ModeScore>());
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
        VP8FixedCostsI4[top][left].as_ptr()
    }
}

fn pick_best_intra_4(it: *mut VP8EncIterator, rd: *mut VP8ModeScore) -> c_int {
    unsafe {
        let enc = (*it).enc;
        // Keep as a raw pointer: helpers in this call stack access `(*enc).dqm`
        // via `it`, so holding `&mut` across calls causes aliasing UB.
        let dqm = &raw mut (*enc).dqm[(*(*it).mb).segment() as usize];
        let lambda = (*dqm).lambda_i4;
        let tlambda = (*dqm).tlambda;
        let src0: *mut u8 = (*it).yuv_in.add(Y_OFF_ENC);
        let best_blocks: *mut u8 = (*it).yuv_out2.add(Y_OFF_ENC);
        let mut total_header_bits = 0;
        let mut rd_best = VP8ModeScore::default();

        if ((*enc).max_i4_header_bits == 0) {
            return 0;
        }

        init_score(&mut rd_best);
        rd_best.h = 211; // '211' is the value of vp8_bit_cost(0, 145)
        set_rd_score((*dqm).lambda_mode, &mut rd_best);
        vp8_iterator_start_i4(it);
        loop {
            const NUM_BLOCKS: c_int = 1;
            let mut rd_i4 = VP8ModeScore::default();
            let mut best_mode = -1;
            let src: *mut u8 = src0.add(VP8Scan[(*it).i4 as usize] as usize);
            let mode_costs: *const u16 = get_cost_mode_i4(it, &(*rd).modes_i4[0]);
            let mut best_block: *mut u8 = best_blocks.add(VP8Scan[(*it).i4 as usize] as usize);
            let mut tmp_dst: *mut u8 = (*it).yuv_p.add(I4TMP); // scratch buffer.

            init_score(&mut rd_i4);
            make_intra_4_preds(it);
            for mode in 0..NUM_BMODES as c_int {
                let mut rd_tmp = VP8ModeScore::default();
                let mut tmp_levels: [i16; 16] = Default::default();

                // Reconstruct
                rd_tmp.nz = (reconstruct_intra_4(it, &mut tmp_levels[0], src, tmp_dst, mode)
                    << (*it).i4) as u32;

                // Compute RD-score
                rd_tmp.d = VP8SSE4x4.expect("VP8SSE4x4 must be set")(src, tmp_dst) as i64;
                rd_tmp.sd = if tlambda != 0 {
                    mult_8b(
                        tlambda,
                        VP8TDisto4x4.expect("VP8TDisto4x4 must be set")(src, tmp_dst, &WEIGHT_Y[0]),
                    ) as i64
                } else {
                    0
                };
                rd_tmp.h = *mode_costs.add(mode as usize) as i64;

                // Add flatness penalty, to avoid flat area to be mispredicted
                // by a complex mode.
                rd_tmp.r = if mode > 0 && is_flat(&tmp_levels[0], NUM_BLOCKS, FLATNESS_LIMIT_I4) {
                    (FLATNESS_PENALTY * NUM_BLOCKS) as i64
                } else {
                    0
                };

                // early-out check
                set_rd_score(lambda, &mut rd_tmp);
                if best_mode >= 0 && rd_tmp.score >= rd_i4.score {
                    continue;
                }

                // finish computing score
                rd_tmp.r += vp8_get_cost_luma4(it, tmp_levels.as_ptr()) as i64;
                set_rd_score(lambda, &mut rd_tmp);

                if best_mode < 0 || rd_tmp.score < rd_i4.score {
                    copy_score(&mut rd_i4, &rd_tmp);
                    best_mode = mode;
                    mem::swap(&mut tmp_dst, &mut best_block);
                    libc::memcpy(
                        ptr::from_mut(&mut rd_best.y_ac_levels[(*it).i4 as usize][0]).cast(),
                        ptr::from_mut(&mut tmp_levels[0]).cast(),
                        size_of::<[i16; 16]>(),
                    );
                }
            }
            set_rd_score((*dqm).lambda_mode, &mut rd_i4);
            add_score(&mut rd_best, &rd_i4);
            if (rd_best.score >= (*rd).score) {
                return 0;
            }
            total_header_bits += rd_i4.h as c_int; // <- equal to mode_costs[best_mode];
            if (total_header_bits > (*enc).max_i4_header_bits) {
                return 0;
            }
            // Copy selected samples if not in the right place already.
            if (best_block != best_blocks.add(VP8Scan[(*it).i4 as usize] as usize)) {
                VP8Copy4x4.expect("VP8Copy4x4 must be set")(
                    best_block,
                    best_blocks.add(VP8Scan[(*it).i4 as usize] as usize),
                );
            }
            (*rd).modes_i4[(*it).i4 as usize] = best_mode as u8;
            let nz = if rd_i4.nz != 0 { 1 } else { 0 };
            (*it).top_nz[((*it).i4 & 3) as usize] = nz;
            (*it).left_nz[((*it).i4 >> 2) as usize] = nz;
            if vp8_iterator_rotate_i4(it, best_blocks) == 0 {
                break;
            }
        }

        // finalize state
        // SAFETY: `rd` is non-null, aligned, initialized, valid for reads/writes, and exclusively
        // accessible during the call per `vp8_decimate`; `rd_best` is a disjoint local.
        copy_score(&mut *rd, &rd_best);
        vp8_set_intra4_mode(it, &(*rd).modes_i4[0]);
        swap_out(it);
        libc::memcpy(
            ptr::from_mut(&mut (*rd).y_ac_levels[0][0]).cast(),
            ptr::from_mut(&mut rd_best.y_ac_levels[0][0]).cast(),
            size_of::<[[i16; 16]; 16]>(),
        );
    }
    1 // select intra4x4 over intra16x16
}

//------------------------------------------------------------------------------

fn pick_best_uv(it: *mut VP8EncIterator, rd: *mut VP8ModeScore) {
    unsafe {
        const NUM_BLOCKS: c_int = 8;
        let dqm = &mut (*(*it).enc).dqm[(*(*it).mb).segment() as usize];
        let lambda = (*dqm).lambda_uv;
        let src: *const u8 = (*it).yuv_in.add(U_OFF_ENC);
        let mut tmp_dst: *mut u8 = (*it).yuv_out2.add(U_OFF_ENC); // scratch buffer
        let dst0: *mut u8 = (*it).yuv_out.add(U_OFF_ENC);
        let mut dst: *mut u8 = dst0;
        let mut rd_best = VP8ModeScore::default();

        (*rd).mode_uv = -1;
        init_score(&mut rd_best);
        for mode in 0..NUM_PRED_MODES as c_int {
            let mut rd_uv = VP8ModeScore::default();

            // Reconstruct
            rd_uv.nz = reconstruct_uv(it, &mut rd_uv, tmp_dst, mode) as u32;

            // Compute RD-score
            rd_uv.d = VP8SSE16x8.expect("VP8SSE16x8 must be set")(src, tmp_dst) as i64;
            rd_uv.sd = 0; // not calling TDisto here: it tends to flatten areas.
            rd_uv.h = VP8FixedCostsUV[mode as usize] as i64;
            rd_uv.r = vp8_get_cost_uv(it, &rd_uv) as i64;
            if mode > 0 && is_flat(&rd_uv.uv_levels[0][0], NUM_BLOCKS, FLATNESS_LIMIT_UV) {
                rd_uv.r += (FLATNESS_PENALTY * NUM_BLOCKS) as i64;
            }

            set_rd_score(lambda, &mut rd_uv);
            if mode == 0 || rd_uv.score < rd_best.score {
                copy_score(&mut rd_best, &rd_uv);
                (*rd).mode_uv = mode;
                libc::memcpy(
                    ptr::from_mut(&mut (*rd).uv_levels[0][0]).cast(),
                    ptr::from_mut(&mut rd_uv.uv_levels[0][0]).cast(),
                    size_of::<[[i16; 16]; 4 + 4]>(),
                );
                if !(*it).top_derr.is_null() {
                    libc::memcpy(
                        ptr::from_mut(&mut (*rd).derr).cast(),
                        ptr::from_mut(&mut rd_uv.derr).cast(),
                        size_of::<[[i8; 3]; 2]>(),
                    );
                }
                mem::swap(&mut dst, &mut tmp_dst);
            }
        }
        vp8_set_intra_uv_mode(it, (*rd).mode_uv);
        // SAFETY: `rd` is non-null, aligned, initialized, valid for reads/writes, and exclusively
        // accessible during the call per `vp8_decimate`; `rd_best` is a disjoint local.
        add_score(&mut *rd, &rd_best);
        if (dst != dst0) {
            // copy 16x8 block if needed
            VP8Copy16x8.expect("VP8Copy16x8 must be set")(dst, dst0);
        }
        if !(*it).top_derr.is_null() {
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
            reconstruct_intra_16(it, rd, (*it).yuv_out.add(Y_OFF_ENC), *(*it).preds as i32)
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
                        + *mode_costs.add(mode as usize) as ScoreT * lambda_d_i4 as ScoreT;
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
            nz = reconstruct_intra_16(it, rd, (*it).yuv_out.add(Y_OFF_ENC), *(*it).preds as i32);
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
/// - `rd` must be a non-null, aligned pointer valid for reads and writes of an initialized
///   `VP8ModeScore`, and must not be aliased or accessed via any other pointer (such as `it`)
///   for the duration of the call.
pub unsafe fn vp8_decimate(
    it: *mut VP8EncIterator,
    rd: *mut VP8ModeScore,
    rd_opt: VP8RDLevel,
) -> c_int {
    let method = unsafe { (*(*it).enc).method };

    // SAFETY: `rd` is non-null, aligned, initialized, valid for reads/writes, and exclusively
    // accessible for the duration of the borrow per the caller contract.
    init_score(unsafe { &mut *rd });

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
    use crate::dsp::{VP8EncDspInit, BPS};
    use crate::enc::quant_enc::{
        add_score, copy_score, expand_matrix, init_score, quality_to_compression,
        quality_to_jpeg_compression, refine_using_distortion, segments_are_equivalent,
        setup_filter_strength, setup_matrices, simplify_segments, vp8_make_chroma8_preds,
        vp8_make_luma16_preds, vp8_set_segment_params,
    };
    use crate::enc::vp8i_enc::{
        VP8EncFilterHeader, VP8EncIterator, VP8Encoder, VP8MBInfo, VP8ModeScore, MAX_COST,
        MAX_VARIABLE_LEVEL,
    };
    use crate::enc::{
        vp8_iterator_init, VP8FixedCostsI4, VP8MBInfoSize, VP8Matrix, VP8SegmentInfo,
    };
    use crate::enc::{U_OFF_ENC, Y_OFF_ENC};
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

    fn run_refine_using_distortion_case(
        initial_mb_type: VP8MBInfoSize,
        neighbor_mode: u8,
        try_both_modes: c_int,
        fill_yuv_in: impl FnOnce(*mut u8),
    ) -> (VP8ModeScore, VP8MBInfoSize) {
        // SAFETY: `VP8EncDspInit` initializes global DSP function pointers before test calls.
        unsafe { VP8EncDspInit() };

        // SAFETY: All-zero bit-pattern is valid for `WebPConfig`.
        let mut config: WebPConfig = unsafe { MaybeUninit::zeroed().assume_init() };
        config.sns_strength = 0;

        // SAFETY: All-zero bit-pattern is valid for `VP8Encoder`.
        let mut enc: VP8Encoder = unsafe { MaybeUninit::zeroed().assume_init() };
        enc.config = &config;
        enc.mb_w = 1;
        enc.mb_h = 1;
        enc.preds_w = 4 * enc.mb_w + 1;
        enc.num_parts = 1;
        enc.segment_hdr.num_segments = 1;
        enc.mb_header_limit = 100_000;

        let mut mb_infos = [VP8MBInfo::default(), VP8MBInfo::default()];
        mb_infos[0].set_type(initial_mb_type);
        // +1 trailing byte keeps the final `offset(preds_w)` in `vp8_set_intra{16,4}_mode`
        // within one-past-the-end (offset 26 when `preds_w == 5`, `mb_h == 1`).
        let mut preds = vec![neighbor_mode; (enc.preds_w * (4 * enc.mb_h + 1) + 1) as usize];
        let mut nz = [0u32; 3];
        let mut y_top = [127u8; 32];

        enc.mb_info = mb_infos.as_mut_ptr();
        // SAFETY: `preds` has `(4 * mb_w + 1) * (4 * mb_h + 1) + 1` elements, so offsetting past
        // the first border row and left border column leaves valid `-preds_w` and `-1` neighbors
        // plus 1 trailing byte for `vp8_set_intra{16,4}_mode`'s final `offset(preds_w)`.
        enc.preds = unsafe { preds.as_mut_ptr().add(1 + enc.preds_w as usize) };
        // SAFETY: `nz` has 3 elements, so `add(1)` leaves valid `offset(-1)` and `[0]`.
        enc.nz = unsafe { nz.as_mut_ptr().add(1) };
        enc.y_top = y_top.as_mut_ptr();
        // SAFETY: `y_top` has 32 bytes (16 Y + 16 UV).
        enc.uv_top = unsafe { enc.y_top.add(16) };

        vp8_set_segment_params(&mut enc, 90.0);
        enc.dqm[0].i4_penalty = 0;

        // SAFETY: All-zero bit-pattern is valid for `VP8EncIterator`.
        let mut it: VP8EncIterator = unsafe { MaybeUninit::zeroed().assume_init() };
        // SAFETY: `enc` and all its backing buffers outlive `it`.
        unsafe { vp8_iterator_init(&mut enc, &mut it) };

        // SAFETY: `it.y_left` has addressable offsets `[-1..16)` inside `it.yuv_left_mem`, and
        // `it.yuv_in` points to `YUV_SIZE_ENC` bytes inside `it.yuv_mem`.
        unsafe {
            std::ptr::write_bytes(it.y_left.offset(-1), 127, 17);
            std::ptr::write_bytes(it.yuv_in, 127, crate::enc::YUV_SIZE_ENC);
        }
        fill_yuv_in(it.yuv_in);
        // SAFETY: `it` is initialized and all top, left, and `yuv_in` buffers are populated.
        unsafe {
            vp8_make_luma16_preds(&mut it);
            vp8_make_chroma8_preds(&mut it);
        }

        let mut rd = VP8ModeScore::default();
        refine_using_distortion(&mut it, try_both_modes, 0, &mut rd);

        (rd, mb_infos[0].type_())
    }

    #[gtest]
    fn test_refine_using_distortion_derefs_mode_costs() -> Result<()> {
        // Case 1: try_both_modes = 0, Intra4 forced (mb.type_ == 0), uniform 127 input/border.
        // Initialize all border and macroblock prediction modes to mode 8 (B_HD_PRED), where
        // VP8FixedCostsI4[8][8] is minimized at mode 8 (cost 203) rather than mode 0 (cost 968).
        // All 10 Intra4 predictions produce 127 (SSE == 0), so mode selection depends solely on
        // `*mode_costs.add(mode)`. Without dereferencing `mode_costs`, mode 0 (lowest pointer
        // address) is chosen instead of mode 8, and `rd.score` reflects `.rodata` pointer values.
        const NEIGHBOR_MODE: u8 = 8;
        let (rd, mb_type) = run_refine_using_distortion_case(0, NEIGHBOR_MODE, 0, |_| {});

        let want_mode = NEIGHBOR_MODE;
        let want_cost = VP8FixedCostsI4[NEIGHBOR_MODE as usize][NEIGHBOR_MODE as usize]
            [want_mode as usize] as i64;
        verify_eq!(rd.modes_i4, [want_mode; 16])?;
        verify_eq!(rd.score, 16 * want_cost * 11)?;
        verify_eq!(mb_type, 0)?;

        // Case 2: try_both_modes = 1 (method >= 2) with a sharp horizontal step edge where Intra4
        // easily beats Intra16. Without dereferencing `mode_costs`, `score_i4` adds
        // `pointer_addr * 11 >= best_score` on sub-block 0 and always bails out to Intra16.
        let (rd_both, mb_type_both) = run_refine_using_distortion_case(1, 0, 1, |yuv_in| {
            // SAFETY: `yuv_in` points to `YUV_SIZE_ENC` (`16 * BPS`) bytes inside `it.yuv_mem`
            // with `Y_OFF_ENC == 0`, `U_OFF_ENC == 16`, and `BPS == 32`, so row writes stay in
            // bounds and `U_OFF_ENC..U_OFF_ENC + 16` covers U (8 bytes) and V (8 bytes).
            unsafe {
                for row in 0..16 {
                    let val = if row < 4 { 127 } else { 255 };
                    std::ptr::write_bytes(yuv_in.add(Y_OFF_ENC + row * BPS as usize), val, 16);
                }
                for row in 0..8 {
                    std::ptr::write_bytes(yuv_in.add(U_OFF_ENC + row * BPS as usize), 128, 16);
                }
            }
        });

        verify_eq!(mb_type_both, 0)?;
        verify_lt!(rd_both.score, MAX_COST)?;

        Ok(())
    }
}
