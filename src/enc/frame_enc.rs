// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//!   frame coding and analysis

use crate::dec::{NUM_BANDS, NUM_CTX, NUM_MB_SEGMENTS, NUM_PROBAS, NUM_TYPES};
use crate::dsp::{get_vp8_set_residual_coeffs, VP8SSE16x16, VP8SSE8x8, BPS, VP8_ENC_BANDS};
use crate::enc::{
    vp8_adjust_filter_strength, vp8_bit_cost, vp8_calculate_level_costs, vp8_decimate,
    vp8_emit_tokens, vp8_enc_free_bit_writers, vp8_estimate_token_size, vp8_init_filter,
    vp8_init_residual, vp8_iterator_bytes_to_nz, vp8_iterator_export, vp8_iterator_import,
    vp8_iterator_init, vp8_iterator_next, vp8_iterator_nz_to_bytes, vp8_iterator_progress,
    vp8_iterator_save_boundary, vp8_record_coeff_tokens, vp8_record_coeffs, vp8_set_segment_params,
    vp8_store_filter_stats, vp8_tbuffer_clear, webp_encoding_set_error, webp_report_progress,
    VP8CoeffsProba0, VP8CoeffsUpdateProba, VP8EncIterator, VP8EncProba, VP8Encoder, VP8ModeScore,
    VP8RDLevel, VP8Residual, VP8TBuffer, U_OFF_ENC, V_OFF_ENC, Y_OFF_ENC,
};
use crate::utils::{
    vp8_bit_writer_finish, vp8_bit_writer_init, vp8_bit_writer_pos, vp8_put_bit,
    vp8_put_bit_uniform, VP8BitWriter,
};
use crate::webp::encode::WebPEncodingError;
use crate::webp::format_constants::{
    CHUNK_HEADER_SIZE, RIFF_HEADER_SIZE, VP8_FRAME_HEADER_SIZE, VP8_MAX_PARTITION0_SIZE,
};
use libc::{c_double, c_float, c_int, c_void, memset};
use std::mem::{size_of_val, MaybeUninit};
use std::ptr;

const SEGMENT_VISU: bool = false;
/// useful to track search convergence
const DEBUG_SEARCH: bool = false;

//------------------------------------------------------------------------------
// multi-pass convergence

const HEADER_SIZE_ESTIMATE: u64 =
    (RIFF_HEADER_SIZE + CHUNK_HEADER_SIZE + VP8_FRAME_HEADER_SIZE) as u64;
/// convergence is considered reached if dq < DQ_LIMIT
const DQ_LIMIT: c_float = 0.4;
/// we allow 2k of extra head-room in PARTITION0 limit.
const PARTITION0_SIZE_LIMIT: u64 = (VP8_MAX_PARTITION0_SIZE - 2048) << 11;

/// struct for organizing convergence in either size or PSNR
#[derive(Default)]
struct PassStats {
    is_first: c_int,
    dq: c_float,
    q: c_float,
    last_q: c_float,
    qmin: c_float,
    qmax: c_float,
    /// PSNR or size
    value: c_double,
    last_value: c_double,
    target: c_double,
    do_size_search: c_int,
}

fn init_pass_stats(enc: &VP8Encoder, s: &mut PassStats) -> c_int {
    let target_size = unsafe { (*enc.config).target_size as u64 };
    let do_size_search = (target_size != 0) as c_int;
    let target_psnr = unsafe { (*enc.config).target_psnr };

    s.is_first = 1;
    s.dq = 10.;
    unsafe {
        s.qmin = 1. * (*enc.config).qmin as c_float;
        s.qmax = 1. * (*enc.config).qmax as c_float;
        s.q = (*enc.config).quality.clamp(s.qmin, s.qmax);
    }
    s.last_q = s.q;
    s.target = if do_size_search != 0 {
        target_size as c_double
    } else if target_psnr > 0. {
        target_psnr as c_double
    } else {
        40. // default, just in case
    };
    s.value = 0.;
    s.last_value = s.value;
    s.do_size_search = do_size_search;
    do_size_search
}

fn compute_next_q(s: &mut PassStats) -> c_float {
    let dq = if s.is_first != 0 {
        s.is_first = 0;
        if s.value > s.target {
            -s.dq
        } else {
            s.dq
        }
    } else if s.value != s.last_value {
        let slope = (s.target - s.value) / (s.last_value - s.value);
        (slope * (s.last_q - s.q) as c_double) as c_float
    } else {
        0. // we're done?!
    };
    // Limit variable to avoid large swings.
    s.dq = dq.clamp(-30., 30.);
    s.last_q = s.q;
    s.last_value = s.value;
    s.q = (s.q + s.dq).clamp(s.qmin, s.qmax);
    s.q
}

//------------------------------------------------------------------------------
// Tables for level coding

pub static mut VP8Cat3: *const u8 = [173, 148, 140].as_ptr();
pub static mut VP8Cat4: *const u8 = [176, 155, 140, 135].as_ptr();
pub static mut VP8Cat5: *const u8 = [180, 157, 141, 134, 130].as_ptr();
pub static mut VP8Cat6: *const u8 =
    [254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129].as_ptr();

// //------------------------------------------------------------------------------
// // Reset the statistics about: number of skips, token proba, level cost,...

fn reset_stats(enc: &mut VP8Encoder) {
    unsafe {
        vp8_calculate_level_costs(&mut enc.proba);
    }
    enc.proba.nb_skip = 0;
}

//------------------------------------------------------------------------------
// Skip decision probability

/// value below which using skip_proba is OK.
const SKIP_PROBA_THRESHOLD: u8 = 250;

fn calc_skip_proba(nb: u64, total: u64) -> c_int {
    if total != 0 {
        ((total - nb) * 255 / total) as c_int
    } else {
        255
    }
}

/// Returns the bit-cost for coding the skip probability.
fn finalize_skip_proba(enc: &mut VP8Encoder) -> c_int {
    let proba = &mut enc.proba;
    let nb_mbs = enc.mb_w * enc.mb_h;
    let nb_events = proba.nb_skip;
    proba.skip_proba = calc_skip_proba(nb_events as u64, nb_mbs as u64) as u8;
    proba.use_skip_proba = (proba.skip_proba < SKIP_PROBA_THRESHOLD) as c_int;
    let mut size = 256; // 'use_skip_proba' bit
    if proba.use_skip_proba != 0 {
        size += (nb_events as c_int * vp8_bit_cost(1, proba.skip_proba)
            + (nb_mbs - nb_events) as c_int * vp8_bit_cost(0, proba.skip_proba))
            as c_int;
        size += 8 * 256; // cost of signaling the 'skip_proba' itself.
    }
    size
}

/// Collect statistics and deduce probabilities for next coding pass.
/// Return the total bit-cost for coding the probability updates.
fn calc_token_proba(nb: c_int, total: c_int) -> c_int {
    debug_assert!(nb <= total);
    if nb != 0 {
        255 - nb * 255 / total
    } else {
        255
    }
}

/// Cost of coding 'nb' 1's and 'total-nb' 0's using 'proba' probability.
fn branch_cost(nb: c_int, total: c_int, proba: c_int) -> c_int {
    (nb * vp8_bit_cost(1, proba as u8) + (total - nb) * vp8_bit_cost(0, proba as u8)) as c_int
}

fn reset_token_stats(enc: &mut VP8Encoder) {
    let proba = &mut enc.proba;
    unsafe {
        memset(proba.stats.as_mut_ptr() as *mut c_void, 0, size_of_val(&proba.stats));
    }
}

fn finalize_token_probas(proba: &mut VP8EncProba) -> c_int {
    let mut has_changed = 0;
    let mut size = 0;
    for t in 0..NUM_TYPES as usize {
        for b in 0..NUM_BANDS as usize {
            for c in 0..NUM_CTX as usize {
                for p in 0..NUM_PROBAS as usize {
                    let stats = proba.stats[t][b][c][p];
                    let nb = (stats >> 0) & 0xffff;
                    let total = (stats >> 16) & 0xffff;
                    let update_proba = VP8CoeffsUpdateProba[t][b][c][p];
                    let old_p = VP8CoeffsProba0[t][b][c][p];
                    let new_p = calc_token_proba(nb as c_int, total as c_int);
                    let old_cost = branch_cost(nb as c_int, total as c_int, old_p as c_int)
                        + vp8_bit_cost(0, update_proba);
                    let new_cost = branch_cost(nb as c_int, total as c_int, new_p as c_int)
                        + vp8_bit_cost(1, update_proba)
                        + 8 * 256;
                    let use_new_p = (old_cost > new_cost) as c_int;
                    size += vp8_bit_cost(use_new_p as c_int, update_proba);
                    if use_new_p != 0 {
                        // only use proba that seem meaningful enough.
                        proba.coeffs[t][b][c][p] = new_p as u8;
                        has_changed |= (new_p != old_p as c_int) as c_int;
                        size += 8 * 256;
                    } else {
                        proba.coeffs[t][b][c][p] = old_p;
                    }
                }
            }
        }
    }
    proba.dirty = has_changed;
    size as c_int
}

//------------------------------------------------------------------------------
// Finalize Segment probability based on the coding tree

fn get_proba(a: c_int, b: c_int) -> c_int {
    let total = a + b;
    if total == 0 {
        255 // that's the default probability.
    } else {
        (255 * a + total / 2) / total // rounded proba
    }
}

fn reset_segments(enc: &mut VP8Encoder) {
    for n in 0..enc.mb_w * enc.mb_h {
        unsafe {
            (*enc.mb_info.add(n as usize)).set_segment(0);
        }
    }
}

fn set_segment_probas(enc: &mut VP8Encoder) {
    let mut p = [0; NUM_MB_SEGMENTS as usize];
    for n in 0..enc.mb_w * enc.mb_h {
        unsafe {
            let mb = enc.mb_info.add(n as usize);
            p[(*mb).segment() as usize] += 1;
        }
    }
    if cfg!(not(feature = "webp_disable_stats")) {
        if unsafe { !(*enc.pic).stats.is_null() } {
            for n in 0..NUM_MB_SEGMENTS {
                unsafe {
                    (*(*enc.pic).stats).segment_size[n as usize] = p[n as usize];
                }
            }
        }
    }
    if enc.segment_hdr.num_segments > 1 {
        let probas = &mut enc.proba.segments;
        probas[0] = get_proba(p[0] + p[1], p[2] + p[3]) as u8;
        probas[1] = get_proba(p[0], p[1]) as u8;
        probas[2] = get_proba(p[2], p[3]) as u8;

        enc.segment_hdr.update_map =
            ((probas[0] != 255) || (probas[1] != 255) || (probas[2] != 255)) as c_int;
        if enc.segment_hdr.update_map == 0 {
            reset_segments(enc);
        }
        let probas = &mut enc.proba.segments;
        enc.segment_hdr.size = (p[0] as i64
            * (vp8_bit_cost(0, probas[0]) + vp8_bit_cost(0, probas[1])) as i64
            + p[1] as i64 * (vp8_bit_cost(0, probas[0]) + vp8_bit_cost(1, probas[1])) as i64
            + p[2] as i64 * (vp8_bit_cost(1, probas[0]) + vp8_bit_cost(0, probas[2])) as i64
            + p[3] as i64 * (vp8_bit_cost(1, probas[0]) + vp8_bit_cost(1, probas[2])) as i64)
            as c_int;
    } else {
        enc.segment_hdr.update_map = 0;
        enc.segment_hdr.size = 0;
    }
}

//------------------------------------------------------------------------------
// Coefficient coding

fn put_coeffs(bw: &mut VP8BitWriter, ctx: c_int, res: &VP8Residual) -> c_int {
    let mut n = res.first;
    // should be prob[VP8_ENC_BANDS[n]], but it's equivalent for n=0 or 1
    let mut p = unsafe { &(*res.prob.add(n as usize))[ctx as usize] };
    if unsafe { vp8_put_bit(bw, (res.last >= 0) as c_int, p[0] as c_int) } == 0 {
        return 0;
    }

    while n < 16 {
        let c = unsafe { *res.coeffs.add(n as usize) };
        n += 1;
        let sign = (c < 0) as c_int;
        let mut v = if sign != 0 { -c } else { c };
        if unsafe { vp8_put_bit(bw, (v != 0) as c_int, p[1] as c_int) } == 0 {
            p = unsafe { &(*res.prob.add(VP8_ENC_BANDS[n as usize] as usize))[0] };
            continue;
        }
        if unsafe { vp8_put_bit(bw, (v > 1) as c_int, p[2] as c_int) } == 0 {
            p = unsafe { &(*res.prob.add(VP8_ENC_BANDS[n as usize] as usize))[1] };
        } else {
            if unsafe { vp8_put_bit(bw, (v > 4) as c_int, p[3] as c_int) } == 0 {
                if unsafe { vp8_put_bit(bw, (v != 2) as c_int, p[4] as c_int) } != 0 {
                    unsafe { vp8_put_bit(bw, (v == 4) as c_int, p[5] as c_int) };
                }
            } else if unsafe { vp8_put_bit(bw, (v > 10) as c_int, p[6] as c_int) } == 0 {
                if unsafe { vp8_put_bit(bw, (v > 6) as c_int, p[7] as c_int) } == 0 {
                    unsafe { vp8_put_bit(bw, (v == 6) as c_int, 159) };
                } else {
                    unsafe {
                        vp8_put_bit(bw, (v >= 9) as c_int, 165);
                        vp8_put_bit(bw, (v & 1 == 0) as c_int, 145);
                    }
                }
            } else {
                let (mut mask, mut tab) = if v < 3 + (8 << 1) {
                    // VP8Cat3  (3b)
                    unsafe {
                        vp8_put_bit(bw, 0, p[8] as c_int);
                        vp8_put_bit(bw, 0, p[9] as c_int);
                    }
                    v -= 3 + (8 << 0);
                    (1 << 2, unsafe { VP8Cat3 })
                } else if v < 3 + (8 << 2) {
                    // VP8Cat4  (4b)
                    unsafe {
                        vp8_put_bit(bw, 0, p[8] as c_int);
                        vp8_put_bit(bw, 1, p[9] as c_int);
                    }
                    v -= 3 + (8 << 1);
                    (1 << 3, unsafe { VP8Cat4 })
                } else if v < 3 + (8 << 3) {
                    // VP8Cat5  (5b)
                    unsafe {
                        vp8_put_bit(bw, 1, p[8] as c_int);
                        vp8_put_bit(bw, 0, p[10] as c_int);
                    }
                    v -= 3 + (8 << 2);
                    (1 << 4, unsafe { VP8Cat5 })
                } else {
                    // VP8Cat6 (11b)
                    unsafe {
                        vp8_put_bit(bw, 1, p[8] as c_int);
                        vp8_put_bit(bw, 1, p[10] as c_int);
                    }
                    v -= 3 + (8 << 3);
                    (1 << 10, unsafe { VP8Cat6 })
                };
                while mask != 0 {
                    unsafe {
                        vp8_put_bit(bw, ((v & mask) != 0) as c_int, *tab as c_int);
                        tab = tab.add(1);
                    }
                    mask >>= 1;
                }
            }
            p = unsafe { &(*res.prob.add(VP8_ENC_BANDS[n as usize] as usize))[2] };
        }
        unsafe { vp8_put_bit_uniform(bw, sign) };
        if n == 16 || unsafe { vp8_put_bit(bw, (n <= res.last) as c_int, p[0] as c_int) } == 0 {
            return 1;
        }
    }
    1
}

unsafe fn code_residuals(bw: &mut VP8BitWriter, it: &mut VP8EncIterator, rd: &VP8ModeScore) {
    let mut res = VP8Residual::default();
    let i16 = (unsafe { (*it.mb).type_() } == 1) as c_int;
    let segment = unsafe { (*it.mb).segment() };
    let enc = unsafe { &mut *it.enc };

    unsafe { vp8_iterator_nz_to_bytes(it) };

    let pos1 = unsafe { vp8_bit_writer_pos(bw) };
    if i16 != 0 {
        unsafe {
            vp8_init_residual(0, 1, enc, &mut res);
            get_vp8_set_residual_coeffs().expect("VP8SetResidualCoeffs must be set")(
                rd.y_dc_levels.as_ptr(),
                &mut res,
            );
        }
        it.top_nz[8] = put_coeffs(bw, it.top_nz[8] + it.left_nz[8], &res);
        it.left_nz[8] = it.top_nz[8];
        unsafe { vp8_init_residual(1, 0, enc, &mut res) };
    } else {
        unsafe { vp8_init_residual(0, 3, enc, &mut res) };
    }

    // luma-AC
    for y in 0..4 {
        for x in 0..4 {
            let ctx = it.top_nz[x] + it.left_nz[y];
            unsafe {
                get_vp8_set_residual_coeffs().expect("VP8SetResidualCoeffs must be set")(
                    rd.y_ac_levels[x + y * 4].as_ptr(),
                    &mut res,
                );
            }
            it.top_nz[x] = put_coeffs(bw, ctx, &res);
            it.left_nz[y] = it.top_nz[x];
        }
    }
    let pos2 = unsafe { vp8_bit_writer_pos(bw) };

    // U/V
    unsafe { vp8_init_residual(0, 2, enc, &mut res) };
    for ch in (0..=2).step_by(2) {
        for y in 0..2 {
            for x in 0..2 {
                let ctx = it.top_nz[4 + ch + x] + it.left_nz[4 + ch + y];
                unsafe {
                    get_vp8_set_residual_coeffs().expect("VP8SetResidualCoeffs must be set")(
                        rd.uv_levels[ch * 2 + x + y * 2].as_ptr(),
                        &mut res,
                    );
                }
                it.top_nz[4 + ch + x] = put_coeffs(bw, ctx, &res);
                it.left_nz[4 + ch + y] = it.top_nz[4 + ch + x];
            }
        }
    }
    let pos3 = unsafe { vp8_bit_writer_pos(bw) };
    it.luma_bits = pos2 - pos1;
    it.uv_bits = pos3 - pos2;
    it.bit_count[segment as usize][i16 as usize] += it.luma_bits;
    it.bit_count[segment as usize][2] += it.uv_bits;
    unsafe { vp8_iterator_bytes_to_nz(it) };
}

/// Same as code_residuals, but doesn't actually write anything.
/// Instead, it just records the event distribution.
unsafe fn record_residuals(it: &mut VP8EncIterator, rd: &VP8ModeScore) {
    unsafe {
        let mut res = VP8Residual::default();
        let enc = &mut *it.enc;

        vp8_iterator_nz_to_bytes(it);

        if (*it.mb).type_() == 1 {
            // i16x16
            vp8_init_residual(0, 1, enc, &mut res);
            get_vp8_set_residual_coeffs().expect("VP8SetResidualCoeffs must be set")(
                rd.y_dc_levels.as_ptr(),
                &mut res,
            );
            it.top_nz[8] = vp8_record_coeffs(it.top_nz[8] + it.left_nz[8], &res);
            it.left_nz[8] = it.top_nz[8];
            vp8_init_residual(1, 0, enc, &mut res);
        } else {
            vp8_init_residual(0, 3, enc, &mut res);
        }

        // luma-AC
        for y in 0..4 {
            for x in 0..4 {
                let ctx = it.top_nz[x] + it.left_nz[y];
                get_vp8_set_residual_coeffs().expect("VP8SetResidualCoeffs must be set")(
                    rd.y_ac_levels[x + y * 4].as_ptr(),
                    &mut res,
                );
                it.top_nz[x] = vp8_record_coeffs(ctx, &res);
                it.left_nz[y] = it.top_nz[x];
            }
        }

        // U/V
        vp8_init_residual(0, 2, enc, &mut res);
        for ch in (0..=2).step_by(2) {
            for y in 0..2 {
                for x in 0..2 {
                    let ctx = it.top_nz[4 + ch + x] + it.left_nz[4 + ch + y];
                    get_vp8_set_residual_coeffs().expect("VP8SetResidualCoeffs must be set")(
                        rd.uv_levels[ch * 2 + x + y * 2].as_ptr(),
                        &mut res,
                    );
                    it.top_nz[4 + ch + x] = vp8_record_coeffs(ctx, &res);
                    it.left_nz[4 + ch + y] = it.top_nz[4 + ch + x];
                }
            }
        }

        vp8_iterator_bytes_to_nz(it);
    }
}

//------------------------------------------------------------------------------
// Token buffer

#[cfg(not(feature = "webp_disable_token_buffer"))]
#[must_use]
unsafe fn record_tokens(
    it: &mut VP8EncIterator,
    rd: &VP8ModeScore,
    tokens: &mut VP8TBuffer,
) -> c_int {
    unsafe {
        let mut res = VP8Residual::default();
        let enc = &mut *it.enc;

        vp8_iterator_nz_to_bytes(it);
        if (*it.mb).type_() == 1 {
            // i16x16
            let ctx = it.top_nz[8] + it.left_nz[8];
            vp8_init_residual(0, 1, enc, &mut res);
            get_vp8_set_residual_coeffs().expect("VP8SetResidualCoeffs must be set")(
                rd.y_dc_levels.as_ptr(),
                &mut res,
            );
            it.top_nz[8] = vp8_record_coeff_tokens(ctx, &res, tokens);
            it.left_nz[8] = it.top_nz[8];
            vp8_init_residual(1, 0, enc, &mut res);
        } else {
            vp8_init_residual(0, 3, enc, &mut res);
        }

        // luma-AC
        for y in 0..4 {
            for x in 0..4 {
                let ctx = it.top_nz[x] + it.left_nz[y];
                get_vp8_set_residual_coeffs().expect("VP8SetResidualCoeffs must be set")(
                    rd.y_ac_levels[x + y * 4].as_ptr(),
                    &mut res,
                );
                it.top_nz[x] = vp8_record_coeff_tokens(ctx, &res, tokens);
                it.left_nz[y] = it.top_nz[x];
            }
        }

        // U/V
        vp8_init_residual(0, 2, enc, &mut res);
        for ch in (0..=2).step_by(2) {
            for y in 0..2 {
                for x in 0..2 {
                    let ctx = it.top_nz[4 + ch + x] + it.left_nz[4 + ch + y];
                    get_vp8_set_residual_coeffs().expect("VP8SetResidualCoeffs must be set")(
                        rd.uv_levels[ch * 2 + x + y * 2].as_ptr(),
                        &mut res,
                    );
                    it.top_nz[4 + ch + x] = vp8_record_coeff_tokens(ctx, &res, tokens);
                    it.left_nz[4 + ch + y] = it.top_nz[4 + ch + x];
                }
            }
        }
        vp8_iterator_bytes_to_nz(it);
        !tokens.error as c_int
    }
}

//------------------------------------------------------------------------------
// ExtraInfo map / Debug function

#[cfg(not(feature = "webp_disable_stats"))]
fn set_block(mut p: *mut u8, value: c_int, size: c_int) {
    for y in 0..size {
        unsafe {
            memset(p as *mut c_void, value, size as usize);
            p = p.add(BPS as usize);
        }
    }
}

#[cfg(not(feature = "webp_disable_stats"))]
fn reset_sse(enc: &mut VP8Encoder) {
    enc.sse[0] = 0;
    enc.sse[1] = 0;
    enc.sse[2] = 0;
    // Note: enc.sse[3] is managed by alpha.c
    enc.sse_count = 0;
}

#[cfg(not(feature = "webp_disable_stats"))]
fn store_sse(it: &VP8EncIterator) {
    let mut enc = unsafe { &mut *it.enc };
    let in_ = it.yuv_in;
    let out = it.yuv_out;
    // Note: not totally accurate at boundary. And doesn't include in-loop filter.
    enc.sse[0] += unsafe {
        VP8SSE16x16.expect("VP8SSE16x16 must be set")(in_.add(Y_OFF_ENC), out.add(Y_OFF_ENC)) as u64
    };
    enc.sse[1] += unsafe {
        VP8SSE8x8.expect("VP8SSE8x8 must be set")(in_.add(U_OFF_ENC), out.add(U_OFF_ENC)) as u64
    };
    enc.sse[2] += unsafe {
        VP8SSE8x8.expect("VP8SSE8x8 must be set")(in_.add(V_OFF_ENC), out.add(V_OFF_ENC)) as u64
    };
    enc.sse_count += 16 * 16;
}

#[cfg(not(feature = "webp_disable_stats"))]
fn store_side_info(it: &VP8EncIterator) {
    let enc = unsafe { &mut *it.enc };
    let mb = unsafe { &*it.mb };
    let pic = enc.pic;
    if unsafe { !(*pic).stats.is_null() } {
        store_sse(it);
        enc.block_count[0] += (mb.type_() == 0) as i32;
        enc.block_count[1] += (mb.type_() == 1) as i32;
        enc.block_count[2] += mb.skip() as i32;
    }
    if unsafe { !(*pic).extra_info.is_null() } {
        let info = unsafe { &mut *(*pic).extra_info.add((it.x + it.y * enc.mb_w) as usize) };
        match unsafe { (*pic).extra_info_type } {
            1 => *info = mb.type_() as u8,
            2 => *info = mb.segment() as u8,
            3 => *info = enc.dqm[mb.segment() as usize].quant as u8,
            4 => *info = if mb.type_() == 1 { unsafe { *it.preds } } else { 0xff },
            5 => *info = mb.uv_mode() as u8,
            6 => {
                let b = (it.luma_bits + it.uv_bits + 7) >> 3;
                *info = if b > 255 { 255 } else { b as u8 };
            }
            7 => *info = mb.alpha(),
            _ => *info = 0,
        }
    }
    if cfg!(SEGMENT_VISU) {
        // visualize segments and prediction modes
        unsafe {
            set_block(it.yuv_out.add(Y_OFF_ENC), mb.segment() as c_int * 64, 16);
            set_block(it.yuv_out.add(U_OFF_ENC), *it.preds as c_int * 64, 8);
            set_block(it.yuv_out.add(V_OFF_ENC), mb.uv_mode() as c_int * 64, 8);
        }
    }
}

#[cfg(not(feature = "webp_disable_stats"))]
fn reset_side_info(it: &VP8EncIterator) {
    let enc = unsafe { &mut *it.enc };
    let pic = enc.pic;
    if unsafe { !(*pic).stats.is_null() } {
        unsafe {
            memset(enc.block_count.as_mut_ptr() as *mut c_void, 0, size_of_val(&enc.block_count));
        }
    }
    reset_sse(enc);
}

#[cfg(feature = "webp_disable_stats")]
fn reset_sse(_enc: &mut VP8Encoder) {}

#[cfg(feature = "webp_disable_stats")]
fn store_side_info(it: &VP8EncIterator) {
    let enc = unsafe { &*it.enc };
    let pic = enc.pic;
    if unsafe { !(*pic).extra_info.is_null() } {
        if it.x == 0 && it.y == 0 {
            // only do it once, at start
            unsafe {
                memset(
                    (*pic).extra_info as *mut c_void,
                    0,
                    (enc.mb_w * enc.mb_h) as usize * size_of_val(&*(*pic).extra_info),
                );
            }
        }
    }
}

#[cfg(feature = "webp_disable_stats")]
fn reset_side_info(_it: &VP8EncIterator) {}

fn get_psnr(mse: u64, size: u64) -> c_double {
    if mse > 0 && size > 0 {
        10. * (255. * 255. * size as c_double / mse as c_double).log10()
    } else {
        99.
    }
}

//------------------------------------------------------------------------------
//  StatLoop(): only collect statistics (number of skips, token usage, ...).
//  This is used for deciding optimal probabilities. It also modifies the
//  quantizer value if some target (size, PSNR) was specified.

fn set_loop_params(enc: &mut VP8Encoder, q: c_float) {
    // Make sure the quality parameter is inside valid bounds
    let q = q.clamp(0., 100.);

    vp8_set_segment_params(enc, q); // setup segment quantizations and filters
    set_segment_probas(enc); // compute segment probabilities

    reset_stats(enc);
    reset_sse(enc);
}

/// Returns false if user aborted. '*size_p0' is partition #0's estimated size,
/// legitimately 0 with RD_OPT_NONE.
#[must_use]
unsafe fn one_stat_pass(
    enc: &mut VP8Encoder,
    rd_opt: VP8RDLevel,
    mut nb_mbs: c_int,
    percent_delta: c_int,
    s: &mut PassStats,
    size_p0: &mut u64,
) -> c_int {
    let mut it = unsafe { MaybeUninit::<VP8EncIterator>::zeroed().assume_init() };
    let mut size = 0;
    let mut p0 = 0;
    let mut distortion = 0;
    let pixel_count = nb_mbs as u64 * 384;

    unsafe { vp8_iterator_init(enc, &mut it) };
    set_loop_params(enc, s.q);
    loop {
        let mut info = VP8ModeScore::default();
        unsafe { vp8_iterator_import(&mut it, ptr::null_mut()) };
        if unsafe { vp8_decimate(&mut it, &mut info, rd_opt.clone()) } != 0 {
            // Just record the number of skips and act like skip_proba is not used.
            enc.proba.nb_skip += 1;
        }
        unsafe { record_residuals(&mut it, &info) };
        size += (info.r + info.h) as u64;
        p0 += info.h as u64;
        distortion += info.d as u64;
        if percent_delta != 0 && unsafe { vp8_iterator_progress(&it, percent_delta) } == 0 {
            return 0;
        }
        unsafe { vp8_iterator_save_boundary(&mut it) };
        nb_mbs -= 1;
        if !(unsafe { vp8_iterator_next(&mut it) } != 0 && nb_mbs > 0) {
            break;
        }
    }

    p0 += enc.segment_hdr.size as u64;
    if s.do_size_search != 0 {
        size += finalize_skip_proba(enc) as u64;
        size += finalize_token_probas(&mut enc.proba) as u64;
        size = ((size + p0 + 1024) >> 11) + HEADER_SIZE_ESTIMATE;
        s.value = size as c_double;
    } else {
        s.value = get_psnr(distortion, pixel_count);
    }
    *size_p0 = p0;
    1
}

#[must_use]
fn stat_loop(enc: &mut VP8Encoder) -> c_int {
    let method = enc.method;
    let do_search = enc.do_search;
    let fast_probe = (method == 0 || method == 3) && do_search == 0;
    let mut num_pass_left = unsafe { (*enc.config).pass };
    let task_percent = 20;
    let percent_per_pass = (task_percent + num_pass_left / 2) / num_pass_left;
    let final_percent = enc.percent + task_percent;
    let rd_opt =
        if method >= 3 || do_search != 0 { VP8RDLevel::RdOptBasic } else { VP8RDLevel::RdOptNone };
    let mut nb_mbs = enc.mb_w * enc.mb_h;
    let mut stats = PassStats::default();

    init_pass_stats(enc, &mut stats);
    reset_token_stats(enc);

    // Fast mode: quick analysis pass over few mbs. Better than nothing.
    if fast_probe {
        if method == 3 {
            // we need more stats for method 3 to be reliable.
            nb_mbs = if nb_mbs > 200 { nb_mbs >> 1 } else { 100 };
        } else {
            nb_mbs = if nb_mbs > 200 { nb_mbs >> 2 } else { 50 };
        }
    }

    while num_pass_left > 0 {
        num_pass_left -= 1;
        let is_last_pass =
            stats.dq.abs() <= DQ_LIMIT || num_pass_left == 0 || enc.max_i4_header_bits == 0;
        let mut size_p0 = 0;
        if unsafe {
            one_stat_pass(enc, rd_opt.clone(), nb_mbs, percent_per_pass, &mut stats, &mut size_p0)
        } == 0
        {
            return 0;
        }
        if cfg!(DEBUG_SEARCH) {
            println!(
                "#{} value:{:.1} -> {:.1}   q:{:.2} -> {:.2}",
                num_pass_left, stats.last_value, stats.value, stats.last_q, stats.q
            );
        }
        if enc.max_i4_header_bits > 0 && size_p0 > PARTITION0_SIZE_LIMIT {
            num_pass_left += 1;
            enc.max_i4_header_bits >>= 1; // strengthen header bit limitation...
            continue; // ...and start over
        }
        if is_last_pass {
            break;
        }
        // If no target size: just do several pass without changing 'q'
        if do_search != 0 {
            compute_next_q(&mut stats);
            if stats.dq.abs() <= DQ_LIMIT {
                break;
            }
        }
    }
    if do_search == 0 || stats.do_size_search == 0 {
        // Need to finalize probas now, since it wasn't done during the search.
        finalize_skip_proba(enc);
        finalize_token_probas(&mut enc.proba);
    }
    unsafe {
        vp8_calculate_level_costs(&mut enc.proba); // finalize costs
        webp_report_progress(enc.pic, final_percent, &mut enc.percent)
    }
}

//------------------------------------------------------------------------------
// Main loops

const AVERAGE_BYTES_PER_MB: [u8; 8] = [50, 24, 16, 9, 7, 5, 3, 2];

/// Uses 'base_quant' -> must be called after vp8_set_segment_params().
#[must_use]
fn init_bit_writers(enc: &mut VP8Encoder) -> c_int {
    let mut ok = 1;
    let average_bytes_per_mb = AVERAGE_BYTES_PER_MB[enc.base_quant as usize >> 4] as c_int;
    let bytes_per_parts = enc.mb_w * enc.mb_h * average_bytes_per_mb / enc.num_parts;
    // Initialize the bit-writers
    for p in 0..enc.num_parts {
        if ok == 0 {
            break;
        }
        ok = unsafe {
            vp8_bit_writer_init(enc.parts.as_mut_ptr().add(p as usize), bytes_per_parts as usize)
        };
    }
    if ok == 0 {
        let num_parts = enc.num_parts as usize;
        unsafe {
            vp8_enc_free_bit_writers(&mut enc.bw, &mut enc.parts[..num_parts]); // malloc error occurred
            return webp_encoding_set_error(enc.pic, WebPEncodingError::Vp8EncErrorOutOfMemory);
        }
    }
    ok
}

#[must_use]
fn post_loop_finalize(it: &mut VP8EncIterator, mut ok: c_int) -> c_int {
    let enc = unsafe { &mut *it.enc };
    if ok != 0 {
        // Finalize the partitions, check for extra errors.
        for p in 0..enc.num_parts {
            unsafe {
                vp8_bit_writer_finish(enc.parts.as_mut_ptr().add(p as usize));
            }
            ok &= (enc.parts[p as usize].error == 0) as c_int;
        }
    }

    if ok != 0 {
        // All good. Finish up.
        if cfg!(WEBP_DISABLE_STATS) {
            if unsafe { !(*enc.pic).stats.is_null() } {
                // finalize byte counters...
                for i in 0..=2 {
                    for s in 0..NUM_MB_SEGMENTS {
                        enc.residual_bytes[i][s as usize] =
                            (((*it).bit_count[s as usize][i] + 7) >> 3) as c_int;
                    }
                }
            }
        }
        vp8_adjust_filter_strength(it); // ...and store filter stats.
    } else {
        // Something bad happened -> need to do some memory cleanup.
        let num_parts = enc.num_parts as usize;
        unsafe {
            vp8_enc_free_bit_writers(&mut enc.bw, &mut enc.parts[..num_parts]);
            return webp_encoding_set_error(enc.pic, WebPEncodingError::Vp8EncErrorOutOfMemory);
        }
    }
    ok
}

//------------------------------------------------------------------------------
//  vp8_enc_loop(): does the final bitstream coding.

fn reset_after_skip(it: &mut VP8EncIterator) {
    if unsafe { (*it.mb).type_() == 1 } {
        unsafe {
            *it.nz = 0; // reset all predictors
        }
        it.left_nz[8] = 0;
    } else {
        unsafe {
            *it.nz &= 1 << 24; // preserve the dc_nz bit
        }
    }
}

/// Main coding calls
#[must_use]
pub unsafe fn vp8_enc_loop(enc: &mut VP8Encoder) -> c_int {
    unsafe {
        let mut it = MaybeUninit::<VP8EncIterator>::zeroed().assume_init();
        let mut ok = 1;

        if stat_loop(enc) == 0 {
            // stats-collection loop
            return 0;
        }
        if init_bit_writers(enc) == 0 {
            return 0;
        }

        vp8_iterator_init(enc, &mut it);
        vp8_init_filter(&mut it);
        loop {
            let mut info = VP8ModeScore::default();
            let dont_use_skip = (*enc).proba.use_skip_proba == 0;
            let rd_opt = (*enc).rd_opt_level.clone();

            vp8_iterator_import(&mut it, ptr::null_mut());
            // Warning! order is important: first call vp8_decimate() and
            // *then* decide how to code the skip decision if there's one.
            if vp8_decimate(&mut it, &mut info, rd_opt) == 0 || dont_use_skip {
                code_residuals(&mut *it.bw, &mut it, &info);
                if (*it.bw).error != 0 {
                    // enc->pic->error_code is set in PostLoopFinalize().
                    ok = 0;
                    break;
                }
            } else {
                // reset predictors after a skip
                reset_after_skip(&mut it);
            }
            store_side_info(&it);
            vp8_store_filter_stats(&mut it);
            vp8_iterator_export(&mut it);
            ok = vp8_iterator_progress(&it, 20);
            vp8_iterator_save_boundary(&mut it);
            if !(ok != 0 && vp8_iterator_next(&mut it) != 0) {
                break;
            }
        }

        post_loop_finalize(&mut it, ok)
    }
}

//------------------------------------------------------------------------------
// Single pass using Token Buffer.

/// minimum number of macroblocks before updating stats
#[cfg(not(feature = "webp_disable_token_buffer"))]
const MIN_COUNT: c_int = 96;

/// Main coding calls
#[cfg(not(feature = "webp_disable_token_buffer"))]
#[must_use]
pub unsafe fn vp8_enc_token_loop(enc: *mut VP8Encoder) -> c_int {
    unsafe {
        // Roughly refresh the proba eight times per pass
        let mut max_count = ((*enc).mb_w * (*enc).mb_h) >> 3;
        let mut num_pass_left = (*(*enc).config).pass;
        let mut remaining_progress = 40; // percents
        let do_search = (*enc).do_search;
        let mut it: VP8EncIterator = MaybeUninit::<VP8EncIterator>::zeroed().assume_init();
        let proba = &mut (*enc).proba;
        let rd_opt = (*enc).rd_opt_level.clone();
        let pixel_count = (*enc).mb_w as u64 * (*enc).mb_h as u64 * 384;
        let mut stats = PassStats::default();
        let mut ok: c_int = 1;

        init_pass_stats(&*enc, &mut stats);

        if (max_count < MIN_COUNT) {
            max_count = MIN_COUNT;
        }

        debug_assert!((*enc).num_parts == 1);
        debug_assert!((*enc).use_tokens != 0);
        debug_assert!((*proba).use_skip_proba == 0);
        debug_assert!(rd_opt >= VP8RDLevel::RdOptBasic); // otherwise, token-buffer won't be useful
        debug_assert!(num_pass_left > 0);

        while ok != 0 && num_pass_left > 0 {
            num_pass_left -= 1;
            let is_last_pass = (stats.dq.abs() <= DQ_LIMIT)
                || (num_pass_left == 0)
                || ((*enc).max_i4_header_bits == 0);
            let mut size_p0 = 0u64;
            let mut distortion = 0u64;
            let mut cnt = max_count;
            // The final number of passes is not trivial to know in advance.
            let pass_progress = remaining_progress / (2 + num_pass_left);
            remaining_progress -= pass_progress;
            vp8_iterator_init(enc, &mut it);
            set_loop_params(&mut *enc, stats.q);
            if is_last_pass {
                reset_token_stats(&mut *enc);
                vp8_init_filter(&mut it); // don't collect stats until last pass (too costly)
            }
            vp8_tbuffer_clear(&mut (*enc).tokens);
            loop {
                let mut info = VP8ModeScore::default();
                vp8_iterator_import(&mut it, ptr::null_mut());
                cnt -= 1;
                if cnt < 0 {
                    finalize_token_probas(proba);
                    vp8_calculate_level_costs(proba); // refresh cost tables for rd-opt
                    cnt = max_count;
                }
                vp8_decimate(&mut it, &mut info, rd_opt.clone());
                ok = record_tokens(&mut it, &info, &mut (*enc).tokens);
                if ok == 0 {
                    webp_encoding_set_error((*enc).pic, WebPEncodingError::Vp8EncErrorOutOfMemory);
                    break;
                }
                size_p0 += info.h as u64;
                distortion += info.d as u64;
                if (is_last_pass) {
                    store_side_info(&it);
                    vp8_store_filter_stats(&mut it);
                    vp8_iterator_export(&it);
                    ok = vp8_iterator_progress(&it, pass_progress);
                }
                vp8_iterator_save_boundary(&mut it);
                if !(ok != 0 && vp8_iterator_next(&mut it) != 0) {
                    break;
                }
            }
            if ok == 0 {
                break;
            }

            size_p0 += (*enc).segment_hdr.size as u64;
            if stats.do_size_search != 0 {
                let mut size = finalize_token_probas(&mut (*enc).proba) as u64;
                size += vp8_estimate_token_size(
                    &mut (*enc).tokens,
                    (*proba).coeffs.as_ptr() as *const u8,
                ) as u64;
                size = (size + size_p0 + 1024) >> 11; // -> size in bytes
                size += HEADER_SIZE_ESTIMATE;
                stats.value = size as c_double;
            } else {
                // compute and store PSNR
                stats.value = get_psnr(distortion, pixel_count);
            }

            if cfg!(DEBUG_SEARCH) {
                println!(
                    "#{:2} metric:{:.1} -> {:.1}   last_q={:.2} q={:.2} dq={:.2}  range:[{:.1}, {:.1}]",
                    num_pass_left,
                    stats.last_value,
                    stats.value,
                    stats.last_q,
                    stats.q,
                    stats.dq,
                    stats.qmin,
                    stats.qmax
                );
            }
            if (*enc).max_i4_header_bits > 0 && size_p0 > PARTITION0_SIZE_LIMIT {
                num_pass_left += 1;
                (*enc).max_i4_header_bits >>= 1; // strengthen header bit limitation...
                if is_last_pass {
                    reset_side_info(&it);
                }
                continue; // ...and start over
            }
            if is_last_pass {
                break; // done
            }
            if do_search != 0 {
                compute_next_q(&mut stats); // Adjust q
            }
        }
        if ok != 0 {
            if stats.do_size_search == 0 {
                finalize_token_probas(&mut (*enc).proba);
            }
            // writer only needed now, when 'base_quant' is final
            ok = (init_bit_writers(&mut *enc) != 0
                && vp8_emit_tokens(
                    &mut (*enc).tokens,
                    (*enc).parts.as_mut_ptr(),
                    (*proba).coeffs.as_ptr() as *const u8,
                    1,
                ) != 0) as c_int;
        }
        ok = (ok != 0
            && webp_report_progress(
                (*enc).pic,
                (*enc).percent + remaining_progress,
                &mut (*enc).percent,
            ) != 0) as c_int;
        post_loop_finalize(&mut it, ok)
    }
}

/// Main coding calls
#[cfg(feature = "webp_disable_token_buffer")]
#[must_use]
pub unsafe fn vp8_enc_token_loop(enc: *mut VP8Encoder) -> c_int {
    unsafe {
        0 // we shouldn't be here.
    }
}

//------------------------------------------------------------------------------

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::{
        branch_cost, calc_skip_proba, calc_token_proba, get_proba, get_psnr, vp8_bit_cost,
    };
    use googletest::prelude::*;

    #[gtest]
    fn test_calc_skip_proba() {
        expect_eq!(calc_skip_proba(0, 100), 255);
        expect_eq!(calc_skip_proba(100, 100), 0);
        expect_eq!(calc_skip_proba(50, 100), 127);
        expect_eq!(calc_skip_proba(0, 0), 255);
    }

    #[gtest]
    fn test_get_proba() {
        expect_eq!(get_proba(0, 100), 0);
        expect_eq!(get_proba(100, 0), 255);
        expect_eq!(get_proba(50, 50), 128);
        expect_eq!(get_proba(0, 0), 255);
        expect_eq!(get_proba(1, 3), 64);
        expect_eq!(get_proba(1, 1), 128);
    }

    #[gtest]
    fn test_get_psnr() {
        expect_eq!(get_psnr(0, 100), 99.0);
        expect_eq!(get_psnr(100, 0), 99.0);
        // For mse=1 on 1 sample: 10 * log10(255^2 / 1) = 48.1308
        expect_that!(get_psnr(1, 1), near(48.1308, 1e-4));
        // High MSE -> low PSNR: 10 * log10(255^2 / 10000) = 8.1308
        expect_that!(get_psnr(10000, 1), near(8.1308, 1e-4));
    }

    #[gtest]
    fn test_calc_token_proba() {
        expect_eq!(calc_token_proba(0, 100), 255);
        expect_eq!(calc_token_proba(100, 100), 0);
        expect_eq!(calc_token_proba(50, 100), 128);
        expect_eq!(calc_token_proba(0, 0), 255);
    }

    #[gtest]
    fn test_branch_cost() {
        expect_eq!(branch_cost(0, 0, 128), 0);
        // cost of 10 1s with p=~0.5 + 90 0s with p=~0.5 => 100 * cost-of-p=0.5
        expect_eq!(branch_cost(10, 100, 128), 100 * vp8_bit_cost(0, 128));
        // cost of 10 1s with p=1 (for 0) => 10*cost-of-1 with p=255 for 1
        expect_eq!(
            branch_cost(10, 100, 255),
            10 * vp8_bit_cost(1, 255) + 90 * vp8_bit_cost(0, 255)
        );
    }
}
