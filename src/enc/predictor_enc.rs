// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Image transform methods for lossless encoder.

use crate::dsp::{
    vp8l_add_pixels, vp8l_fast_s_log2, vp8l_near_lossless_bits, vp8l_sub_pixels,
    vp8l_sub_sample_size, VP8LAddVectorEq, VP8LCollectColorBlueTransforms,
    VP8LCollectColorRedTransforms, VP8LMultipliers, VP8LPredictors, VP8LPredictorsSub,
    VP8LShannonEntropy, VP8LTransformColor, LOG_2_PRECISION_BITS,
};
use crate::enc::{webp_encoding_set_error, webp_report_progress, MAX_TRANSFORM_BITS};
use crate::utils::try_vec_filled;
use crate::webp::encode::{WebPEncodingError, WebPPicture};
use crate::webp::format_constants::ARGB_BLACK;
use libc::{c_int, memcmp, memcpy, memset};
use std::mem::MaybeUninit;
use std::ptr;

const HISTO_SIZE: usize = 4 * 256;
const SPATIAL_PREDICTOR_BIAS: i64 = 15 << LOG_2_PRECISION_BITS;
const PRED_LOW_EFFORT: c_int = 11;
const MASK_ALPHA: u32 = 0xff000000;
const NUM_PRED_MODES: usize = 14;

//------------------------------------------------------------------------------
// Methods to calculate Entropy (Shannon).

const fn build_exp_vals(init_exp_val: u64) -> [u64; 15] {
    let mut out = [0u64; 15];
    let mut exp_val = init_exp_val << LOG_2_PRECISION_BITS;
    let mut i = 0;
    while i < 15 {
        out[i] = exp_val;
        exp_val = (6 * exp_val + 5) / 10;
        i += 1;
    }
    out
}

const SPATIAL_EXP_VALS: [u64; 15] = build_exp_vals(94);
const CROSS_COLOR_EXP_VALS: [u64; 15] = build_exp_vals(240);

#[derive(Clone)]
struct AccumulatedHisto {
    counts: [u32; 256],
    slog2: [u64; 256],
    sum: u32,
    slog2_sum: u64,
}

impl AccumulatedHisto {
    fn zero() -> Self {
        Self { counts: [0; 256], slog2: [0; 256], sum: 0, slog2_sum: 0 }
    }

    #[inline(always)]
    fn shannon_entropy(&self) -> u64 {
        vp8l_fast_s_log2(self.sum).wrapping_sub(self.slog2_sum)
    }

    #[inline(always)]
    fn combined_base_term(&self, tile_pixels: u32) -> u64 {
        vp8l_fast_s_log2(tile_pixels)
            .wrapping_add(vp8l_fast_s_log2(tile_pixels.wrapping_add(self.sum)))
            .wrapping_sub(self.slog2_sum)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    unsafe fn add_histo_avx2_bmi2(&mut self, histo: &[u32; 256]) {
        use std::arch::x86_64::{
            __m256i, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_epi8,
            _mm256_packs_epi16, _mm256_packs_epi32, _mm256_permutevar8x32_epi32, _mm256_set_epi32,
            _mm256_setzero_si256,
        };
        let zero = _mm256_setzero_si256();
        let perm = _mm256_set_epi32(7, 3, 6, 2, 5, 1, 4, 0);
        let hp = histo.as_ptr();
        let yp = self.counts.as_mut_ptr();
        let sp = self.slog2.as_mut_ptr();
        let mut sum = self.sum;
        let mut slog2_sum = self.slog2_sum;
        for i in (0..256).step_by(32) {
            // SAFETY: `i + 32 <= 256` and `hp` points to `[u32; 256]`.
            let (z0, z1, z2, z3) = unsafe {
                let h0 = _mm256_loadu_si256(hp.add(i) as *const __m256i);
                let h1 = _mm256_loadu_si256(hp.add(i + 8) as *const __m256i);
                let h2 = _mm256_loadu_si256(hp.add(i + 16) as *const __m256i);
                let h3 = _mm256_loadu_si256(hp.add(i + 24) as *const __m256i);
                (
                    _mm256_cmpeq_epi32(h0, zero),
                    _mm256_cmpeq_epi32(h1, zero),
                    _mm256_cmpeq_epi32(h2, zero),
                    _mm256_cmpeq_epi32(h3, zero),
                )
            };
            let p = _mm256_permutevar8x32_epi32(
                _mm256_packs_epi16(_mm256_packs_epi32(z0, z1), _mm256_packs_epi32(z2, z3)),
                perm,
            );
            let mut mask = !(_mm256_movemask_epi8(p) as u32);
            while mask != 0 {
                let idx = i + mask.trailing_zeros() as usize;
                // SAFETY: `idx < 256` so all three 256-element arrays are in bounds.
                unsafe {
                    let v = *hp.add(idx);
                    let new_count = (*yp.add(idx)).wrapping_add(v);
                    *yp.add(idx) = new_count;
                    sum = sum.wrapping_add(v);
                    let old_s = *sp.add(idx);
                    let new_s = vp8l_fast_s_log2(new_count);
                    *sp.add(idx) = new_s;
                    slog2_sum = slog2_sum.wrapping_sub(old_s).wrapping_add(new_s);
                }
                mask &= mask - 1;
            }
        }
        self.sum = sum;
        self.slog2_sum = slog2_sum;
    }

    #[inline(always)]
    fn add_histo(&mut self, histo: &[u32; 256]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("lzcnt")
        {
            // SAFETY: Runtime CPU feature detection above confirmed AVX2+BMI1+BMI2+LZCNT.
            unsafe {
                self.add_histo_avx2_bmi2(histo);
            }
            return;
        }
        for ((hs, ys), sy) in histo
            .chunks_exact(8)
            .zip(self.counts.chunks_exact_mut(8))
            .zip(self.slog2.chunks_exact_mut(8))
        {
            if (hs[0] | hs[1] | hs[2] | hs[3] | hs[4] | hs[5] | hs[6] | hs[7]) == 0 {
                continue;
            }
            for j in 0..8 {
                let v = hs[j];
                if v != 0 {
                    let new_count = ys[j].wrapping_add(v);
                    ys[j] = new_count;
                    self.sum = self.sum.wrapping_add(v);
                    let old_s = sy[j];
                    let new_s = vp8l_fast_s_log2(new_count);
                    sy[j] = new_s;
                    self.slog2_sum = self.slog2_sum.wrapping_sub(old_s).wrapping_add(new_s);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    unsafe fn combined_shannon_entropy_avx2_bmi2(&self, x: &[u32; 256], base_term: u64) -> u64 {
        use std::arch::x86_64::{
            __m256i, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_epi8,
            _mm256_packs_epi16, _mm256_packs_epi32, _mm256_permutevar8x32_epi32, _mm256_set_epi32,
            _mm256_setzero_si256,
        };
        let zero = _mm256_setzero_si256();
        let perm = _mm256_set_epi32(7, 3, 6, 2, 5, 1, 4, 0);
        let xp = x.as_ptr();
        let mut acc_x = 0u64;
        if self.sum == 0 {
            for i in (0..256).step_by(32) {
                // SAFETY: `i + 32 <= 256` and `xp` points to `[u32; 256]`.
                let (z0, z1, z2, z3) = unsafe {
                    let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
                    let x1 = _mm256_loadu_si256(xp.add(i + 8) as *const __m256i);
                    let x2 = _mm256_loadu_si256(xp.add(i + 16) as *const __m256i);
                    let x3 = _mm256_loadu_si256(xp.add(i + 24) as *const __m256i);
                    (
                        _mm256_cmpeq_epi32(x0, zero),
                        _mm256_cmpeq_epi32(x1, zero),
                        _mm256_cmpeq_epi32(x2, zero),
                        _mm256_cmpeq_epi32(x3, zero),
                    )
                };
                let p = _mm256_permutevar8x32_epi32(
                    _mm256_packs_epi16(_mm256_packs_epi32(z0, z1), _mm256_packs_epi32(z2, z3)),
                    perm,
                );
                let mut mask = !(_mm256_movemask_epi8(p) as u32);
                while mask != 0 {
                    let idx = i + mask.trailing_zeros() as usize;
                    // SAFETY: `idx < 256` within `x`.
                    let x_val = unsafe { *xp.add(idx) };
                    acc_x = acc_x.wrapping_add(vp8l_fast_s_log2(x_val));
                    mask &= mask - 1;
                }
            }
            return base_term.wrapping_sub(acc_x.wrapping_add(acc_x));
        }
        let yp = self.counts.as_ptr();
        let sp = self.slog2.as_ptr();
        let mut acc_y_diff = 0u64;
        for i in (0..256).step_by(32) {
            // SAFETY: `i + 32 <= 256` and `xp` points to `[u32; 256]`.
            let (z0, z1, z2, z3) = unsafe {
                let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
                let x1 = _mm256_loadu_si256(xp.add(i + 8) as *const __m256i);
                let x2 = _mm256_loadu_si256(xp.add(i + 16) as *const __m256i);
                let x3 = _mm256_loadu_si256(xp.add(i + 24) as *const __m256i);
                (
                    _mm256_cmpeq_epi32(x0, zero),
                    _mm256_cmpeq_epi32(x1, zero),
                    _mm256_cmpeq_epi32(x2, zero),
                    _mm256_cmpeq_epi32(x3, zero),
                )
            };
            let p = _mm256_permutevar8x32_epi32(
                _mm256_packs_epi16(_mm256_packs_epi32(z0, z1), _mm256_packs_epi32(z2, z3)),
                perm,
            );
            let mut mask = !(_mm256_movemask_epi8(p) as u32);
            while mask != 0 {
                let idx = i + mask.trailing_zeros() as usize;
                // SAFETY: `idx < 256` so `xp`, `yp`, and `sp` are all in bounds.
                unsafe {
                    let x_val = *xp.add(idx);
                    let xy = x_val.wrapping_add(*yp.add(idx));
                    acc_x = acc_x.wrapping_add(vp8l_fast_s_log2(x_val));
                    acc_y_diff = acc_y_diff.wrapping_add(vp8l_fast_s_log2(xy).wrapping_sub(*sp.add(idx)));
                }
                mask &= mask - 1;
            }
        }
        base_term.wrapping_sub(acc_x.wrapping_add(acc_y_diff))
    }

    #[inline(always)]
    fn combined_shannon_entropy(&self, x: &[u32; 256], base_term: u64) -> u64 {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("lzcnt")
        {
            // SAFETY: Runtime CPU feature detection above confirmed AVX2+BMI1+BMI2+LZCNT.
            return unsafe { self.combined_shannon_entropy_avx2_bmi2(x, base_term) };
        }
        let mut acc_x = 0u64;
        if self.sum == 0 {
            for xs in x.chunks_exact(8) {
                if (xs[0] | xs[1] | xs[2] | xs[3] | xs[4] | xs[5] | xs[6] | xs[7]) == 0 {
                    continue;
                }
                for j in 0..8 {
                    let x_val = xs[j];
                    if x_val != 0 {
                        acc_x = acc_x.wrapping_add(vp8l_fast_s_log2(x_val));
                    }
                }
            }
            return base_term.wrapping_sub(acc_x.wrapping_add(acc_x));
        }
        let mut acc_y_diff = 0u64;
        for ((xs, ys), sy) in x
            .chunks_exact(8)
            .zip(self.counts.chunks_exact(8))
            .zip(self.slog2.chunks_exact(8))
        {
            if (xs[0] | xs[1] | xs[2] | xs[3] | xs[4] | xs[5] | xs[6] | xs[7]) == 0 {
                continue;
            }
            for j in 0..8 {
                let x_val = xs[j];
                if x_val != 0 {
                    let xy = x_val.wrapping_add(ys[j]);
                    acc_x = acc_x.wrapping_add(vp8l_fast_s_log2(x_val));
                    acc_y_diff = acc_y_diff.wrapping_add(vp8l_fast_s_log2(xy).wrapping_sub(sy[j]));
                }
            }
        }
        base_term.wrapping_sub(acc_x.wrapping_add(acc_y_diff))
    }
}

/// Compute a bias for prediction entropy using a global heuristic to favor
/// values closer to 0. Hence the final negative sign.
#[inline(always)]
fn prediction_cost_bias(counts: &[u32; 256], weight_0: u64, exp_vals: &[u64; 15]) -> i64 {
    let mut bits = (weight_0 * counts[0] as u64) << LOG_2_PRECISION_BITS;
    for i in 1..16 {
        let sum = counts[i] as u64 + counts[256 - i] as u64;
        bits += (exp_vals[i - 1] * sum + 50) / 100;
    }
    -(((bits + 5) / 10) as i64)
}

fn prediction_cost_spatial_histogram(
    accumulated: &[AccumulatedHisto; 4],
    base_terms: &[u64; 4],
    tile: &[u32; HISTO_SIZE],
    mode: c_int,
    left_mode: c_int,
    above_mode: c_int,
    diff_mask: u32,
) -> i64 {
    let mut retval: i64 = 0;
    for i in 0..4 {
        if ((diff_mask >> i) & 1) != 0 {
            let plane_tile: &[u32; 256] = tile[i * 256..(i * 256 + 256)]
                .try_into()
                .expect("We should always have 256 elements");
            retval += prediction_cost_bias(plane_tile, 1, &SPATIAL_EXP_VALS);
            // Compute the new cost if 'tile' is added to 'accumulate' but also add
            // the cost of the current histogram to guide the spatial predictor
            // selection. Basically, favor low entropy, locally and globally.
            retval += accumulated[i].combined_shannon_entropy(plane_tile, base_terms[i]) as i64;
        }
    }
    // Favor keeping the areas locally similar.
    if mode == left_mode {
        retval -= SPATIAL_PREDICTOR_BIAS;
    }
    if mode == above_mode {
        retval -= SPATIAL_PREDICTOR_BIAS;
    }
    retval
}

#[inline(always)]
unsafe fn update_histo(histo_argb: *mut u32, residuals: *const u32, max_x: c_int, diff_mask: u32) {
    unsafe {
        let len = max_x as usize;
        if diff_mask == 0xe {
            let hr = histo_argb.add(256);
            let hg = histo_argb.add(512);
            let hb = histo_argb.add(768);
            let mut x = 0usize;
            while x + 2 <= len {
                let v0 = *residuals.add(x);
                let v1 = *residuals.add(x + 1);
                let pr0 = hr.add(((v0 >> 16) & 0xff) as usize);
                *pr0 = (*pr0).wrapping_add(1);
                let pg0 = hg.add(((v0 >> 8) & 0xff) as usize);
                *pg0 = (*pg0).wrapping_add(1);
                let pb0 = hb.add((v0 & 0xff) as usize);
                *pb0 = (*pb0).wrapping_add(1);
                let pr1 = hr.add(((v1 >> 16) & 0xff) as usize);
                *pr1 = (*pr1).wrapping_add(1);
                let pg1 = hg.add(((v1 >> 8) & 0xff) as usize);
                *pg1 = (*pg1).wrapping_add(1);
                let pb1 = hb.add((v1 & 0xff) as usize);
                *pb1 = (*pb1).wrapping_add(1);
                x += 2;
            }
            if x < len {
                let v = *residuals.add(x);
                let pr = hr.add(((v >> 16) & 0xff) as usize);
                *pr = (*pr).wrapping_add(1);
                let pg = hg.add(((v >> 8) & 0xff) as usize);
                *pg = (*pg).wrapping_add(1);
                let pb = hb.add((v & 0xff) as usize);
                *pb = (*pb).wrapping_add(1);
            }
        } else if diff_mask == 0xf {
            let ha = histo_argb;
            let hr = histo_argb.add(256);
            let hg = histo_argb.add(512);
            let hb = histo_argb.add(768);
            let mut x = 0usize;
            while x + 2 <= len {
                let v0 = *residuals.add(x);
                let v1 = *residuals.add(x + 1);
                let pa0 = ha.add((v0 >> 24) as usize);
                *pa0 = (*pa0).wrapping_add(1);
                let pr0 = hr.add(((v0 >> 16) & 0xff) as usize);
                *pr0 = (*pr0).wrapping_add(1);
                let pg0 = hg.add(((v0 >> 8) & 0xff) as usize);
                *pg0 = (*pg0).wrapping_add(1);
                let pb0 = hb.add((v0 & 0xff) as usize);
                *pb0 = (*pb0).wrapping_add(1);
                let pa1 = ha.add((v1 >> 24) as usize);
                *pa1 = (*pa1).wrapping_add(1);
                let pr1 = hr.add(((v1 >> 16) & 0xff) as usize);
                *pr1 = (*pr1).wrapping_add(1);
                let pg1 = hg.add(((v1 >> 8) & 0xff) as usize);
                *pg1 = (*pg1).wrapping_add(1);
                let pb1 = hb.add((v1 & 0xff) as usize);
                *pb1 = (*pb1).wrapping_add(1);
                x += 2;
            }
            if x < len {
                let v = *residuals.add(x);
                let pa = ha.add((v >> 24) as usize);
                *pa = (*pa).wrapping_add(1);
                let pr = hr.add(((v >> 16) & 0xff) as usize);
                *pr = (*pr).wrapping_add(1);
                let pg = hg.add(((v >> 8) & 0xff) as usize);
                *pg = (*pg).wrapping_add(1);
                let pb = hb.add((v & 0xff) as usize);
                *pb = (*pb).wrapping_add(1);
            }
        } else {
            for plane in 0..4 {
                if ((diff_mask >> plane) & 1) != 0 {
                    let histo = histo_argb.add(plane * 256);
                    let shift = (3 - plane) * 8;
                    for x in 0..len {
                        let p = histo.add(((*residuals.add(x) >> shift) & 0xff) as usize);
                        *p = (*p).wrapping_add(1);
                    }
                }
            }
        }
    }
}

/// Returns a 4-bit mask (bit 0 = Alpha, 1 = Red, 2 = Green, 3 = Blue) where bit
/// i is set if plane i is non-constant and must be included in residual
/// histograms and entropy calculations.
/// Sets *min_mode to 1 if predictor mode 0 (ARGB_BLACK) must be skipped, or 0
/// otherwise.
// TODO(skal): could be SIMD'd
unsafe fn get_plane_diff_mask(
    argb: *const u32,
    width: c_int,
    height: c_int,
    max_quantization: c_int,
    exact: c_int,
    min_mode: &mut c_int,
) -> u32 {
    unsafe {
        let n = width * height;
        let mut has_diff = 0u32;
        let mut diff_mask = 0u32;
        *min_mode = 0;
        // In near-lossless mode, GetResidual() modifies pixels in-place based on
        // local smoothness, so an initially constant plane may not remain constant.
        if max_quantization > 1 {
            return 0xf;
        }
        let first = *argb;
        for i in 1..n {
            has_diff |= *argb.add(i as usize) ^ first;
        }
        if exact == 0 {
            // When !exact, GetResidual() zeroes RGB residuals on transparent pixels
            // (alpha == 0) and overwrites their RGB values with the prediction.
            if (has_diff & 0xff000000) == 0 {
                if (first & 0xff000000) == 0 {
                    // Alpha is constantly 0: all RGB residuals are forced to 0 and alpha
                    // is constant. Skip mode 0 (which predicts alpha = 0xff) and all
                    // planes.
                    *min_mode = 1;
                    return 0;
                }
            } else {
                // Alpha varies, so some pixels have alpha == 0 and others have
                // alpha != 0. A constant RGB channel remains constant after transparent
                // pixel cleanup only if its constant value is 0 (and mode 0 is also
                // fine since ARGB_BLACK has RGB == 0).
                has_diff |= first & 0x00ffffff;
            }
        }
        if (has_diff & 0xff000000) != 0 {
            diff_mask |= 1;
        }
        if (has_diff & 0x00ff0000) != 0 {
            diff_mask |= 2;
        }
        if (has_diff & 0x0000ff00) != 0 {
            diff_mask |= 4;
        }
        if (has_diff & 0x000000ff) != 0 {
            diff_mask |= 8;
        }
        // For a constant plane i, predictors 1..13 predict from neighboring pixels
        // and yield 0 residuals everywhere (except at (0, 0)), whereas mode 0
        // predicts ARGB_BLACK on interior pixels (x > 0, y > 0). If the constant
        // plane value differs from ARGB_BLACK, skip mode 0 so it cannot be selected
        // and pollute the constant plane with non-zero residuals.
        for i in 0..4 {
            if ((diff_mask >> i) & 1) == 0 {
                let mask = 0xff000000u32 >> (8 * i);
                if (first & mask) != (ARGB_BLACK & mask) {
                    *min_mode = 1;
                }
            }
        }
        diff_mask
    }
}

//------------------------------------------------------------------------------
// Spatial transform functions.

#[inline(always)]
unsafe fn predict_batch(
    mode: c_int,
    mut x_start: c_int,
    y: c_int,
    mut num_pixels: c_int,
    current: *const u32,
    upper: *const u32,
    mut out: *mut u32,
) {
    unsafe {
        if x_start == 0 {
            if y == 0 {
                // ARGB_BLACK.
                VP8LPredictorsSub[0].expect("VP8LPredictorsSub[0] not set")(
                    current,
                    ptr::null(),
                    1,
                    out,
                );
            } else {
                // Top one.
                VP8LPredictorsSub[2].expect("VP8LPredictorsSub[2] not set")(current, upper, 1, out);
            }
            x_start += 1;
            out = out.add(1);
            num_pixels -= 1;
        }
        if num_pixels > 0 {
            if y == 0 {
                // Left one.
                VP8LPredictorsSub[1].expect("VP8LPredictorsSub[1] not set")(
                    current.offset(x_start as isize),
                    ptr::null(),
                    num_pixels,
                    out,
                );
            } else {
                VP8LPredictorsSub[mode as usize].expect("VP8LPredictorsSub[mode] not set")(
                    current.offset(x_start as isize),
                    upper.offset(x_start as isize),
                    num_pixels,
                    out,
                );
            }
        }
    }
}

#[cfg(feature = "webp_near_lossless")]
fn max_diff_between_pixels(p1: u32, p2: u32) -> c_int {
    let diff_a = ((p1 >> 24) as i32).wrapping_sub((p2 >> 24) as i32).abs();
    let diff_r = (((p1 >> 16) & 0xff) as i32).wrapping_sub(((p2 >> 16) & 0xff) as i32).abs();
    let diff_g = (((p1 >> 8) & 0xff) as i32).wrapping_sub(((p2 >> 8) & 0xff) as i32).abs();
    let diff_b = ((p1 & 0xff) as i32).wrapping_sub((p2 & 0xff) as i32).abs();
    diff_a.max(diff_r).max(diff_g).max(diff_b)
}

#[cfg(feature = "webp_near_lossless")]
fn max_diff_around_pixel(current: u32, up: u32, down: u32, left: u32, right: u32) -> c_int {
    let diff_up = max_diff_between_pixels(current, up);
    let diff_down = max_diff_between_pixels(current, down);
    let diff_left = max_diff_between_pixels(current, left);
    let diff_right = max_diff_between_pixels(current, right);
    diff_up.max(diff_down).max(diff_left).max(diff_right)
}

#[cfg(feature = "webp_near_lossless")]
fn add_green_to_blue_and_red(argb: u32) -> u32 {
    let green = (argb >> 8) & 0xff;
    let mut red_blue = argb & 0x00ff00ff;
    red_blue = red_blue.wrapping_add((green << 16) | green);
    red_blue &= 0x00ff00ff;
    (argb & 0xff00ff00) | red_blue
}

#[cfg(feature = "webp_near_lossless")]
unsafe fn max_diffs_for_row(
    width: c_int,
    stride: c_int,
    argb: *const u32,
    max_diffs: *mut u8,
    used_subtract_green: c_int,
) {
    unsafe {
        if width <= 2 {
            return;
        }
        let mut current = *argb.offset(0);
        let mut right = *argb.offset(1);
        if used_subtract_green != 0 {
            current = add_green_to_blue_and_red(current);
            right = add_green_to_blue_and_red(right);
        }
        // max_diffs[0] and max_diffs[width - 1] are never used.
        for x in 1..width - 1 {
            let mut up = *argb.offset((-(stride as isize)).wrapping_add(x as isize));
            let mut down = *argb.offset((stride as isize).wrapping_add(x as isize));
            let left = current;
            current = right;
            right = *argb.offset((x as isize).wrapping_add(1));
            if used_subtract_green != 0 {
                up = add_green_to_blue_and_red(up);
                down = add_green_to_blue_and_red(down);
                right = add_green_to_blue_and_red(right);
            }
            *max_diffs.offset(x as isize) =
                max_diff_around_pixel(current, up, down, left, right) as u8;
        }
    }
}

/// Quantize the difference between the actual component value and its prediction
/// to a multiple of quantization, working modulo 256, taking care not to cross
/// a boundary (inclusive upper limit).
#[cfg(feature = "webp_near_lossless")]
fn near_lossless_component(value: u8, predict: u8, boundary: u8, quantization_int: c_int) -> u8 {
    let quantization = quantization_int as u8;
    let residual = value.wrapping_sub(predict);
    let boundary_residual = boundary.wrapping_sub(predict);
    let lower = residual & !(quantization.wrapping_sub(1));
    // Resolve ties towards a value closer to the prediction (i.e. towards lower
    // if value comes after prediction and towards upper otherwise).
    let bias = if boundary.wrapping_sub(value) < boundary_residual { 1 } else { 0 };

    let diff_lower = residual.wrapping_sub(lower);
    let diff_upper = quantization.wrapping_sub(diff_lower);

    if diff_lower < diff_upper.wrapping_add(bias) {
        // lower is closer to residual than upper.
        if residual > boundary_residual && lower <= boundary_residual {
            // Halve quantization step to avoid crossing boundary. This midpoint is
            // on the same side of boundary as residual because midpoint >= residual
            // (since lower is closer than upper) and residual is above the boundary.
            lower.wrapping_add(quantization >> 1)
        } else {
            lower
        }
    } else {
        // upper is closer to residual than lower.
        let upper = lower.wrapping_add(quantization);
        let upper_u16 = (lower as u16).wrapping_add(quantization as u16);
        if residual <= boundary_residual && upper_u16 > boundary_residual as u16 {
            // Halve quantization step to avoid crossing boundary. This midpoint is
            // on the same side of boundary as residual because midpoint <= residual
            // (since upper is closer than lower) and residual is below the boundary.
            lower.wrapping_add(quantization >> 1)
        } else {
            upper
        }
    }
}

#[cfg(feature = "webp_near_lossless")]
#[inline(always)]
fn near_lossless_diff(a: u8, b: u8) -> u8 {
    a.wrapping_sub(b)
}

/// Quantize every component of the difference between the actual pixel value and
/// its prediction to a multiple of a quantization (a power of 2, not larger than
/// max_quantization which is a power of 2, smaller than max_diff). Take care if
/// value and predict have undergone subtract green, which means that red and
/// blue are represented as offsets from green.
#[cfg(feature = "webp_near_lossless")]
fn near_lossless(
    value: u32,
    predict: u32,
    max_quantization: c_int,
    max_diff: c_int,
    used_subtract_green: c_int,
) -> u32 {
    if max_diff <= 2 {
        return vp8l_sub_pixels(value, predict);
    }
    let mut quantization = max_quantization;
    while quantization >= max_diff {
        quantization >>= 1;
    }
    let a = if (value >> 24) == 0 || (value >> 24) == 0xff {
        // Preserve transparency of fully transparent or fully opaque pixels.
        near_lossless_diff(((value >> 24) & 0xff) as u8, ((predict >> 24) & 0xff) as u8)
    } else {
        near_lossless_component((value >> 24) as u8, (predict >> 24) as u8, 0xff, quantization)
    };
    let g = near_lossless_component(
        ((value >> 8) & 0xff) as u8,
        ((predict >> 8) & 0xff) as u8,
        0xff,
        quantization,
    );
    let (new_green, green_diff) = if used_subtract_green != 0 {
        // The green offset will be added to red and blue components during decoding
        // to obtain the actual red and blue values.
        let new_green = ((predict >> 8) as u8).wrapping_add(g);
        // The amount by which green has been adjusted during quantization. It is
        // subtracted from red and blue for compensation, to avoid accumulating two
        // quantization errors in them.
        let green_diff = near_lossless_diff(new_green, ((value >> 8) & 0xff) as u8);
        (new_green, green_diff)
    } else {
        (0, 0)
    };
    let r = near_lossless_component(
        near_lossless_diff(((value >> 16) & 0xff) as u8, green_diff),
        ((predict >> 16) & 0xff) as u8,
        0xffu8.wrapping_sub(new_green),
        quantization,
    );
    let b = near_lossless_component(
        near_lossless_diff((value & 0xff) as u8, green_diff),
        (predict & 0xff) as u8,
        0xffu8.wrapping_sub(new_green),
        quantization,
    );
    ((a as u32) << 24) | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

/// Stores the difference between the pixel and its prediction in "out".
/// In case of a lossy encoding, updates the source image to avoid propagating
/// the deviation further to pixels which depend on the current pixel for their
/// predictions.
#[allow(unused_variables)]
unsafe fn get_residual(
    width: c_int,
    height: c_int,
    upper_row: *mut u32,
    current_row: *mut u32,
    max_diffs: *const u8,
    mode: c_int,
    x_start: c_int,
    x_end: c_int,
    y: c_int,
    max_quantization: c_int,
    exact: c_int,
    used_subtract_green: c_int,
    out: *mut u32,
) {
    unsafe {
        let use_batch = if exact != 0 {
            true
        } else if max_quantization == 1 {
            let mut has_zero_alpha = false;
            for x in x_start..x_end {
                if (*current_row.offset(x as isize) & MASK_ALPHA) == 0 {
                    has_zero_alpha = true;
                    break;
                }
            }
            !has_zero_alpha
        } else {
            false
        };
        if use_batch {
            predict_batch(
                mode,
                x_start,
                y,
                x_end.wrapping_sub(x_start),
                current_row,
                upper_row,
                out,
            );
        } else {
            let pred_func = VP8LPredictors[mode as usize].expect("VP8LPredictors[mode] not set");
            for x in x_start..x_end {
                let predict = if y == 0 {
                    if x == 0 {
                        ARGB_BLACK
                    } else {
                        *current_row.offset((x as isize).wrapping_sub(1))
                    } // Left.
                } else if x == 0 {
                    *upper_row.offset(x as isize) // Top.
                } else {
                    pred_func(
                        current_row.offset((x as isize).wrapping_sub(1)),
                        upper_row.offset(x as isize),
                    )
                };
                #[cfg(feature = "webp_near_lossless")]
                let mut residual = if max_quantization == 1
                    || mode == 0
                    || y == 0
                    || y == height.wrapping_sub(1)
                    || x == 0
                    || x == width.wrapping_sub(1)
                {
                    vp8l_sub_pixels(*current_row.offset(x as isize), predict)
                } else {
                    let residual = near_lossless(
                        *current_row.offset(x as isize),
                        predict,
                        max_quantization,
                        *max_diffs.offset(x as isize) as c_int,
                        used_subtract_green,
                    );
                    // Update the source image.
                    *current_row.offset(x as isize) = vp8l_add_pixels(predict, residual);
                    // x is never 0 here so we do not need to update upper_row like below.
                    residual
                };
                #[cfg(not(feature = "webp_near_lossless"))]
                let mut residual = vp8l_sub_pixels(*current_row.offset(x as isize), predict);

                if (*current_row.offset(x as isize) & MASK_ALPHA) == 0 {
                    // If alpha is 0, cleanup RGB. We can choose the RGB values of the
                    // residual for best compression. The prediction of alpha itself can be
                    // non-zero and must be kept though. We choose RGB of the residual to be
                    // 0.
                    residual &= MASK_ALPHA;
                    // Update the source image.
                    *current_row.offset(x as isize) = predict & !MASK_ALPHA;
                    // The prediction for the rightmost pixel in a row uses the leftmost
                    // pixel
                    // in that row as its top-right context pixel. Hence if we change the
                    // leftmost pixel of current_row, the corresponding change must be
                    // applied
                    // to upper_row as well where top-right context is being read from.
                    if x == 0 && y != 0 {
                        *upper_row.offset(width as isize) = *current_row.offset(0);
                    }
                }
                *out.offset((x as isize).wrapping_sub(x_start as isize)) = residual;
            }
        }
    }
}

/// Accessors to residual histograms.
#[inline(always)]
unsafe fn get_histo_argb(all_histos: *mut u32, subsampling_index: c_int, mode: c_int) -> *mut u32 {
    unsafe {
        all_histos.add((subsampling_index as usize * NUM_PRED_MODES + mode as usize) * HISTO_SIZE)
    }
}

#[inline(always)]
unsafe fn get_histo_argb_const(
    all_histos: *const u32,
    subsampling_index: c_int,
    mode: c_int,
) -> *const u32 {
    unsafe {
        all_histos.add((subsampling_index as usize * NUM_PRED_MODES + mode as usize) * HISTO_SIZE)
    }
}

/// Find and store the best predictor for a tile at subsampling
/// 'subsampling_index'.
unsafe fn get_best_predictor_for_tile(
    all_argb: *const u32,
    subsampling_index: c_int,
    tile_x: c_int,
    tile_y: c_int,
    tiles_per_row: c_int,
    tile_pixels: u32,
    accumulated_argb: &mut [AccumulatedHisto; 4],
    all_modes: *mut *mut u32,
    all_pred_histos: *mut u32,
    min_mode: c_int,
    diff_mask: u32,
) {
    unsafe {
        let modes = *all_modes.add(subsampling_index as usize);
        let pred_histos = all_pred_histos.add(subsampling_index as usize * NUM_PRED_MODES);
        // Prediction modes of the left and above neighbor tiles.
        let left_mode = if tile_x > 0 {
            (*modes.offset((tile_y * tiles_per_row + tile_x - 1) as isize) >> 8) & 0xff
        } else {
            0xff
        };
        let above_mode = if tile_y > 0 {
            (*modes.offset(((tile_y - 1) * tiles_per_row + tile_x) as isize) >> 8) & 0xff
        } else {
            0xff
        };
        let mut base_terms = [0u64; 4];
        for plane in 0..4 {
            if ((diff_mask >> plane) & 1) != 0 {
                base_terms[plane] = accumulated_argb[plane].combined_base_term(tile_pixels);
            }
        }
        let mut best_diff = i64::MAX;
        let mut best_mode = min_mode as usize;
        let mut best_histo = get_histo_argb_const(all_argb, subsampling_index, best_mode as c_int);
        for mode in (min_mode as usize)..NUM_PRED_MODES {
            let histo_argb = get_histo_argb_const(all_argb, subsampling_index, mode as c_int);
            let cur_diff = prediction_cost_spatial_histogram(
                accumulated_argb,
                &base_terms,
                std::slice::from_raw_parts(histo_argb, HISTO_SIZE)
                    .try_into()
                    .expect("Slize size is incorrect"),
                mode as c_int,
                left_mode as c_int,
                above_mode as c_int,
                diff_mask,
            );

            if cur_diff < best_diff {
                best_histo = histo_argb;
                best_diff = cur_diff;
                best_mode = mode;
            }
        }
        // Update the accumulated histogram.
        let best_histo_slice = std::slice::from_raw_parts(best_histo, HISTO_SIZE);
        for plane in 0..4 {
            if ((diff_mask >> plane) & 1) != 0 {
                let plane_histo: &[u32; 256] = best_histo_slice[plane * 256..(plane + 1) * 256]
                    .try_into()
                    .expect("Slice size is incorrect");
                debug_assert_eq!(plane_histo.iter().copied().sum::<u32>(), tile_pixels);
                accumulated_argb[plane].add_histo(plane_histo);
            }
        }
        *modes.offset((tile_y * tiles_per_row + tile_x) as isize) =
            ARGB_BLACK | ((best_mode as u32) << 8);
        *pred_histos.add(best_mode) += 1;
    }
}

/// Computes the residuals for the different predictors.
/// If max_quantization > 1, assumes that near lossless processing will be
/// applied, quantizing residuals to multiples of quantization levels up to
/// max_quantization (the actual quantization level depends on smoothness near
/// the given pixel).
#[allow(unused_variables)]
unsafe fn compute_residuals_for_tile(
    width: c_int,
    height: c_int,
    tile_x: c_int,
    tile_y: c_int,
    min_bits: c_int,
    update_up_to_index: u32,
    all_argb: *mut u32,
    argb_scratch: *mut u32,
    argb: *const u32,
    max_quantization: c_int,
    exact: c_int,
    used_subtract_green: c_int,
    min_mode: c_int,
    diff_mask: u32,
) {
    unsafe {
        let start_x = tile_x.wrapping_shl(min_bits as u32);
        let start_y = tile_y.wrapping_shl(min_bits as u32);
        let one: c_int = 1;
        let tile_size = one.wrapping_shl(min_bits as u32);
        let max_y = tile_size.min(height.wrapping_sub(start_y));
        let max_x = tile_size.min(width.wrapping_sub(start_x));
        // Whether there exist columns just outside the tile.
        let have_left = if start_x > 0 { 1 } else { 0 };
        // Position and size of the strip covering the tile and adjacent columns if
        // they exist.
        let context_start_x = start_x.wrapping_sub(have_left);
        #[cfg(feature = "webp_near_lossless")]
        let context_width = max_x
            .wrapping_add(have_left)
            .wrapping_add(if max_x < width.wrapping_sub(start_x) { 1 } else { 0 });

        // The width of upper_row and current_row is one pixel larger than image width
        // to allow the top right pixel to point to the leftmost pixel of the next row
        // when at the right edge.
        let mut upper_row = argb_scratch;
        let mut current_row = upper_row.add(width as usize + 1);
        let max_diffs = current_row.add(width as usize + 1) as *mut u8;

        // Need pointers to be able to swap arrays.
        let mut residuals: MaybeUninit<[u32; 1 << MAX_TRANSFORM_BITS]> = MaybeUninit::uninit();
        debug_assert!(max_x <= (1 << MAX_TRANSFORM_BITS));
        if exact != 0 {
            let residuals_mut = residuals.as_mut_ptr() as *mut u32;
            let residuals_ptr = residuals.as_ptr().cast::<u32>();
            for mode in (min_mode as usize)..NUM_PRED_MODES {
                let histo_argb =
                    get_histo_argb(all_argb, /* subsampling_index= */ 0, mode as c_int);
                for relative_y in 0..max_y as usize {
                    let y = start_y.wrapping_add(relative_y as c_int);
                    let cur_row = argb.add((y.wrapping_mul(width)) as usize);
                    let up_row = if y > 0 {
                        argb.add(((y.wrapping_sub(1)).wrapping_mul(width)) as usize)
                    } else {
                        ptr::null()
                    };
                    predict_batch(
                        mode as c_int,
                        start_x,
                        y,
                        max_x,
                        cur_row,
                        up_row,
                        residuals_mut,
                    );
                    update_histo(histo_argb, residuals_ptr, max_x, diff_mask);
                    if update_up_to_index > 0 {
                        for subsampling_index in 1..=update_up_to_index {
                            let super_histo = get_histo_argb(
                                all_argb,
                                subsampling_index as c_int,
                                mode as c_int,
                            );
                            update_histo(super_histo, residuals_ptr, max_x, diff_mask);
                        }
                    }
                }
            }
            return;
        }
        for mode in (min_mode as usize)..NUM_PRED_MODES {
            let histo_argb =
                get_histo_argb(all_argb, /* subsampling_index= */ 0, mode as c_int);
            if start_y > 0 {
                // Read the row above the tile which will become the first upper_row.
                // Include a pixel to the left if it exists; include a pixel to the right
                // in all cases (wrapping to the leftmost pixel of the next row if it does
                // not exist).
                memcpy(
                    current_row.offset(context_start_x as isize).cast(),
                    argb.offset(
                        ((start_y.wrapping_sub(1).wrapping_mul(width))
                            .wrapping_add(context_start_x)) as isize,
                    )
                    .cast(),
                    size_of::<u32>() * (max_x.wrapping_add(have_left).wrapping_add(1)) as usize,
                );
            }
            for relative_y in 0..max_y as usize {
                let y = start_y.wrapping_add(relative_y as c_int);
                let tmp = upper_row;
                upper_row = current_row;
                current_row = tmp;
                // Read current_row. Include a pixel to the left if it exists; include a
                // pixel to the right in all cases except at the bottom right corner of
                // the image (wrapping to the leftmost pixel of the next row if it does
                // not exist in the current row).
                memcpy(
                    current_row.offset(context_start_x as isize).cast(),
                    argb.offset(((y.wrapping_mul(width)).wrapping_add(context_start_x)) as isize)
                        .cast(),
                    size_of::<u32>()
                        * (max_x
                            .wrapping_add(have_left)
                            .wrapping_add(if y.wrapping_add(1) < height { 1 } else { 0 }))
                            as usize,
                );
                #[cfg(feature = "webp_near_lossless")]
                if max_quantization > 1 && y >= 1 && y.wrapping_add(1) < height {
                    max_diffs_for_row(
                        context_width,
                        width,
                        argb.offset(
                            ((y.wrapping_mul(width)).wrapping_add(context_start_x)) as isize,
                        ),
                        max_diffs.offset(context_start_x as isize),
                        used_subtract_green,
                    );
                }

                get_residual(
                    width,
                    height,
                    upper_row,
                    current_row,
                    max_diffs,
                    mode as c_int,
                    start_x,
                    start_x.wrapping_add(max_x),
                    y,
                    max_quantization,
                    exact,
                    used_subtract_green,
                    residuals.as_mut_ptr() as *mut u32,
                );
                let residuals_ptr = residuals.as_ptr().cast::<u32>();
                update_histo(histo_argb, residuals_ptr, max_x, diff_mask);
                if update_up_to_index > 0 {
                    for subsampling_index in 1..=update_up_to_index {
                        let super_histo =
                            get_histo_argb(all_argb, subsampling_index as c_int, mode as c_int);
                        update_histo(super_histo, residuals_ptr, max_x, diff_mask);
                    }
                }
            }
        }
    }
}

/// Converts pixels of the image to residuals with respect to predictions.
/// If max_quantization > 1, applies near lossless processing, quantizing
/// residuals to multiples of quantization levels up to max_quantization
/// (the actual quantization level depends on smoothness near the given pixel).
unsafe fn copy_image_with_prediction(
    width: c_int,
    height: c_int,
    bits: c_int,
    modes: *const u32,
    argb_scratch: *mut u32,
    argb: *mut u32,
    low_effort: c_int,
    max_quantization: c_int,
    exact: c_int,
    used_subtract_green: c_int,
) {
    unsafe {
        let tiles_per_row = vp8l_sub_sample_size(width as u32, bits as u32) as c_int;
        // The width of upper_row and current_row is one pixel larger than image width
        // to allow the top right pixel to point to the leftmost pixel of the next row
        // when at the right edge.
        let mut upper_row = argb_scratch;
        let mut current_row = upper_row.add(width as usize + 1);
        let mut current_max_diffs = current_row.add(width as usize + 1) as *mut u8;
        #[cfg(feature = "webp_near_lossless")]
        let mut lower_max_diffs = current_max_diffs.add(width as usize);

        for y in 0..height {
            let tmp32 = upper_row;
            upper_row = current_row;
            current_row = tmp32;
            memcpy(
                current_row.cast(),
                argb.offset((y * width) as isize).cast(),
                size_of::<u32>() * (width + if y + 1 < height { 1 } else { 0 }) as usize,
            );

            if low_effort != 0 {
                predict_batch(
                    PRED_LOW_EFFORT,
                    0,
                    y,
                    width,
                    current_row,
                    upper_row,
                    argb.offset((y * width) as isize),
                );
            } else {
                #[cfg(feature = "webp_near_lossless")]
                if max_quantization > 1 {
                    // Compute max_diffs for the lower row now, because that needs the
                    // contents of argb for the current row, which we will overwrite with
                    // residuals before proceeding with the next row.
                    let tmp8 = current_max_diffs;
                    current_max_diffs = lower_max_diffs;
                    lower_max_diffs = tmp8;
                    if y + 2 < height {
                        max_diffs_for_row(
                            width,
                            width,
                            argb.offset(((y + 1) * width) as isize),
                            lower_max_diffs,
                            used_subtract_green,
                        );
                    }
                }
                let mut x = 0;
                while x < width {
                    let mode =
                        (*modes.offset(((y >> bits) * tiles_per_row + (x >> bits)) as isize) >> 8)
                            & 0xff;
                    let mut x_end = x + (1 << bits);
                    if x_end > width {
                        x_end = width;
                    }
                    get_residual(
                        width,
                        height,
                        upper_row,
                        current_row,
                        current_max_diffs,
                        mode as c_int,
                        x,
                        x_end,
                        y,
                        max_quantization,
                        exact,
                        used_subtract_green,
                        argb.offset((y * width + x) as isize),
                    );
                    x = x_end;
                }
            }
        }
    }
}

/// Checks whether 'image' can be subsampled by finding the biggest power of 2
/// squares (defined by 'best_bits') of uniform value it is made out of.
pub unsafe fn vp8l_optimize_sampling(
    image: *mut u32,
    full_width: c_int,
    full_height: c_int,
    bits: c_int,
    max_bits: c_int,
    best_bits_out: *mut c_int,
) {
    unsafe {
        let mut width = vp8l_sub_sample_size(full_width as u32, bits as u32) as c_int;
        let mut height = vp8l_sub_sample_size(full_height as u32, bits as u32) as c_int;
        let mut best_bits = bits;
        *best_bits_out = bits;
        // Check rows first.
        while best_bits < max_bits {
            let new_square_size = 1 << (best_bits + 1 - bits);
            let mut is_good = true;
            let square_size = 1 << (best_bits - bits);
            for y in (0..(height - square_size)).step_by(new_square_size) {
                // Check the first lines of consecutive line groups.
                if memcmp(
                    image.offset((y * width) as isize).cast(),
                    image.offset(((y + square_size) * width) as isize).cast(),
                    (width as usize * size_of::<u32>()),
                ) != 0
                {
                    is_good = false;
                    break;
                }
            }
            if is_good {
                best_bits += 1;
            } else {
                break;
            }
        }
        if best_bits == bits {
            return;
        }

        // Check columns.
        while best_bits > bits {
            let mut is_good = true;
            let square_size = 1 << (best_bits - bits);
            for y in 0..height {
                if !is_good {
                    break;
                }
                for x in (0..(width as usize)).step_by(square_size) {
                    if !is_good {
                        break;
                    }
                    for i in x + 1..(x + square_size).min(width as usize) {
                        if *image.offset((y as usize * width as usize + i) as isize)
                            != *image.offset((y as usize * width as usize + x) as isize)
                        {
                            is_good = false;
                            break;
                        }
                    }
                }
            }
            if is_good {
                break;
            }
            best_bits -= 1;
        }
        if best_bits == bits {
            return;
        }

        // Subsample the image.
        let old_width = width;
        let square_size = 1 << (best_bits - bits);
        width = vp8l_sub_sample_size(full_width as u32, best_bits as u32) as c_int;
        height = vp8l_sub_sample_size(full_height as u32, best_bits as u32) as c_int;
        for y in 0..height {
            for x in 0..width {
                *image.offset((y * width + x) as isize) =
                    *image.offset((square_size * (y * old_width + x)) as isize);
            }
        }
        *best_bits_out = best_bits;
    }
}

/// Computes the best predictor image.
/// Finds the best predictors per tile. Once done, finds the best predictor image
/// sampling.
/// best_bits is set to 0 in case of error.
/// The following requires some glossary:
/// - a tile is a square of side 2^min_bits pixels.
/// - a super-tile of a tile is a square of side 2^bits pixels with bits in
/// [min_bits+1, max_bits].
/// - the max-tile of a tile is the square of 2^max_bits pixels containing it. If this max-tile
///   crosses the border of an image, it is cropped.
/// - tile, super-tiles and max_tile are aligned on powers of 2 in the original image.
/// - coordinates for tile, super-tile, max-tile are respectively named tile_x, super_tile_x,
///   max_tile_x at their bit scale.
/// - in the max-tile, a tile has local coordinates (local_tile_x, local_tile_y).
/// The tiles are processed in the following zigzag order to complete the
/// super-tiles as soon as possible:
///   1  2|  5  6
///   3  4|  7  8
/// --------------
///   9 10| 13 14
///  11 12| 15 16
/// When computing the residuals for a tile, the histogram of the above
/// super-tile is updated. If this super-tile is finished, its histogram is used
/// to update the histogram of the next super-tile and so on up to the max-tile.
/// # Safety
/// - `min_bits <= max_bits`, `width > 0`, `height > 0`, `argb`/`argb_scratch`/`all_modes`/
///   `best_bits`/`best_mode`/`pic`/`percent` must satisfy the tile residual and mode buffer
///   preconditions of `get_best_predictors_and_sub_sampling`.
/// - `VP8LEncDspInit()` must have completed before this call, and no thread may concurrently
///   execute DSP initialization (`VP8LEncDspInit()` / `replace_vp8_cpu_info()`) or mutate
///   `VP8LShannonEntropy` for the duration of this call.
unsafe fn get_best_predictors_and_sub_sampling(
    width: c_int,
    height: c_int,
    min_bits: c_int,
    max_bits: c_int,
    argb_scratch: *mut u32,
    argb: *const u32,
    max_quantization: c_int,
    exact: c_int,
    used_subtract_green: c_int,
    min_mode: c_int,
    diff_mask: u32,
    pic: *const WebPPicture,
    percent_range: c_int,
    percent: *mut c_int,
    all_modes: *mut *mut u32,
    best_bits: *mut c_int,
    best_mode: *mut *mut u32,
) {
    unsafe {
        let tiles_per_row = vp8l_sub_sample_size(width as u32, min_bits as u32) as c_int;
        let tiles_per_col = vp8l_sub_sample_size(height as u32, min_bits as u32) as c_int;
        let max_subsampling_index = (max_bits - min_bits) as u32;
        // Compute the needed memory size for residual histograms and predictor histograms.
        let num_argb = (max_subsampling_index as usize + 1) * NUM_PRED_MODES * HISTO_SIZE;
        let num_predictors = (max_subsampling_index as usize + 1) * NUM_PRED_MODES;
        let raw_data_size = num_argb + num_predictors;
        let num_accumulated_planes = (max_subsampling_index as usize + 1) * 4;
        let max_tile_size = 1 << max_subsampling_index; // in tile size
        let percent_start = *percent;
        // When using the residuals of a tile for its super-tiles, you can either:
        // - use each residual to update the histogram of the super-tile, with a cost of 4 *
        //   (1<<n)^2 increment operations (4 for the number of channels, and (1<<n)^2 for the
        //   number of pixels in the tile)
        // - use the histogram of the tile to update the histogram of the super-tile, with a cost of
        //   HISTO_SIZE (1024)
        // The first method is therefore faster until n==4. 'update_up_to_index'
        // defines the maximum subsampling_index for which the residuals should be
        // individually added to the super-tile histogram.
        let update_up_to_index = 4.min(max_bits).max(min_bits) as u32 - min_bits as u32;
        // Coordinates in the max-tile in tile units.
        let mut local_tile_x = 0;
        let mut local_tile_y = 0;
        let mut max_tile_x = 0;
        let mut max_tile_y = 0;
        let mut tile_x = 0;
        let mut tile_y = 0;

        *best_bits = 0;
        *best_mode = ptr::null_mut();
        let Some(mut raw_data) = try_vec_filled(raw_data_size, 0) else {
            webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory);
            return;
        };
        let Some(mut all_accumulated) =
            try_vec_filled(num_accumulated_planes, AccumulatedHisto::zero())
        else {
            webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory);
            return;
        };
        let all_argb = raw_data.as_mut_ptr();
        let all_pred_histos = all_argb.add(num_argb);

        while tile_y < tiles_per_col {
            compute_residuals_for_tile(
                width,
                height,
                tile_x,
                tile_y,
                min_bits,
                update_up_to_index,
                all_argb,
                argb_scratch,
                argb,
                max_quantization,
                exact,
                used_subtract_green,
                min_mode,
                diff_mask,
            );

            // Update all the super-tiles that are complete.
            let mut subsampling_index = 0;
            loop {
                let super_bits = min_bits + subsampling_index as c_int;
                let super_tile_size = 1 << super_bits;
                let super_tile_x = tile_x >> subsampling_index;
                let super_tile_y = tile_y >> subsampling_index;
                let super_tiles_per_row =
                    vp8l_sub_sample_size(width as u32, super_bits as u32) as c_int;
                let tile_w = super_tile_size.min(width - super_tile_x * super_tile_size);
                let tile_h = super_tile_size.min(height - super_tile_y * super_tile_size);
                let tile_pixels = (tile_w * tile_h) as u32;
                let acc_idx = subsampling_index as usize * 4;
                let accumulated_argb: &mut [AccumulatedHisto; 4] =
                    (&mut all_accumulated[acc_idx..acc_idx + 4])
                        .try_into()
                        .expect("Accumulated slice size is incorrect");
                get_best_predictor_for_tile(
                    all_argb,
                    subsampling_index as c_int,
                    super_tile_x,
                    super_tile_y,
                    super_tiles_per_row,
                    tile_pixels,
                    accumulated_argb,
                    all_modes,
                    all_pred_histos,
                    min_mode,
                    diff_mask,
                );
                if subsampling_index == max_subsampling_index {
                    break;
                }

                // Update the following super-tile histogram if it has not been updated
                // yet.
                subsampling_index += 1;
                if subsampling_index > update_up_to_index
                    && subsampling_index <= max_subsampling_index
                {
                    for mode in (min_mode as usize)..NUM_PRED_MODES {
                        let src = get_histo_argb_const(
                            all_argb,
                            (subsampling_index - 1) as c_int,
                            mode as c_int,
                        );
                        let dst =
                            get_histo_argb(all_argb, subsampling_index as c_int, mode as c_int);
                        for plane in 0..4 {
                            if ((diff_mask >> plane) & 1) != 0 {
                                VP8LAddVectorEq.expect("VP8LAddVectorEq not set")(
                                    src.add(plane * 256),
                                    dst.add(plane * 256),
                                    256,
                                );
                            }
                        }
                    }
                }
                // Check whether the super-tile is not complete (if the smallest tile
                // is not at the end of a line/column or at the beginning of a super-tile
                // of size (1 << subsampling_index)).
                if !((tile_x == (tiles_per_row - 1)
                    || (local_tile_x + 1) % (1 << subsampling_index) == 0)
                    && (tile_y == (tiles_per_col - 1)
                        || (local_tile_y + 1) % (1 << subsampling_index) == 0))
                {
                    subsampling_index -= 1;
                    // subsampling_index now is the index of the last finished super-tile.
                    break;
                }
            }
            // Reset all the histograms belonging to finished tiles.
            if diff_mask == 0xf {
                // If all planes are used, we can just zero the whole buffer.
                memset(
                    all_argb.cast(),
                    0,
                    HISTO_SIZE
                        * NUM_PRED_MODES
                        * (subsampling_index as usize + 1)
                        * size_of::<u32>(),
                );
            } else if diff_mask == 0xe {
                for s in 0..=subsampling_index {
                    for mode in (min_mode as usize)..NUM_PRED_MODES {
                        let histo = get_histo_argb(all_argb, s as c_int, mode as c_int);
                        memset(histo.add(256).cast(), 0, 3 * 256 * size_of::<u32>());
                    }
                }
            } else {
                for s in 0..=subsampling_index {
                    for mode in (min_mode as usize)..NUM_PRED_MODES {
                        let histo = get_histo_argb(all_argb, s as c_int, mode as c_int);
                        for plane in 0..4 {
                            if ((diff_mask >> plane) & 1) != 0 {
                                memset(histo.add(plane * 256).cast(), 0, 256 * size_of::<u32>());
                            }
                        }
                    }
                }
            }

            if subsampling_index == max_subsampling_index {
                // If a new max-tile is started.
                if tile_x == tiles_per_row - 1 {
                    max_tile_x = 0;
                    max_tile_y += 1;
                } else {
                    max_tile_x += 1;
                }
                local_tile_x = 0;
                local_tile_y = 0;
            } else {
                // Proceed with the Z traversal.
                let mut coord_x = local_tile_x >> subsampling_index;
                let mut coord_y = local_tile_y >> subsampling_index;
                if tile_x == tiles_per_row - 1 && coord_x % 2 == 0 {
                    coord_y += 1;
                } else {
                    if coord_x % 2 == 0 {
                        coord_x += 1;
                    } else {
                        // Z traversal.
                        coord_y += 1;
                        coord_x -= 1;
                    }
                }
                local_tile_x = coord_x << subsampling_index;
                local_tile_y = coord_y << subsampling_index;
            }
            tile_x = max_tile_x * max_tile_size + local_tile_x;
            tile_y = max_tile_y * max_tile_size + local_tile_y;

            if tile_x == 0 {
                if webp_report_progress(
                    pic,
                    percent_start + percent_range * tile_y / tiles_per_col,
                    percent,
                ) == 0
                {
                    return;
                }
            }
        }

        // Figure out the best sampling.
        let (_, all_pred_slice) = raw_data.split_at(num_argb);
        // SAFETY: By `# Safety`, `VP8LEncDspInit()` has already initialized
        // `VP8LShannonEntropy` and no thread concurrently mutates or re-initializes DSP
        // pointers; copying the `Option<fn(...)>` by value avoids creating a reference to
        // `static mut`.
        let shannon_entropy = VP8LShannonEntropy.expect("VP8LShannonEntropy not set");
        let mut best_cost = i64::MAX;
        for subsampling_index in 0..=max_subsampling_index {
            let pred_offset = subsampling_index as usize * NUM_PRED_MODES;
            let mut cost =
                shannon_entropy(&all_pred_slice[pred_offset..pred_offset + NUM_PRED_MODES]) as i64;
            let acc_offset = subsampling_index as usize * 4;
            for plane in 0..4 {
                if ((diff_mask >> plane) & 1) != 0 {
                    cost += all_accumulated[acc_offset + plane].shannon_entropy() as i64;
                }
            }
            if cost < best_cost {
                best_cost = cost;
                *best_bits = min_bits + subsampling_index as c_int;
                *best_mode = *all_modes.add(subsampling_index as usize);
            }
        }

        drop(all_accumulated);
        drop(raw_data);

        vp8l_optimize_sampling(
            *best_mode,
            width,
            height,
            *best_bits,
            MAX_TRANSFORM_BITS as c_int,
            best_bits,
        );
    }
}

/// Finds the best predictor for each tile, and converts the image to residuals
/// with respect to predictions. If near_lossless_quality < 100, applies
/// near lossless processing, shaving off more bits of residuals for lower
/// qualities.
/// pic and percent are for progress.
/// Returns false in case of error (stored in pic->error_code).
#[must_use]
pub unsafe fn vp8l_residual_image(
    width: c_int,
    height: c_int,
    min_bits: c_int,
    max_bits: c_int,
    low_effort: c_int,
    argb: *mut u32,
    argb_scratch: *mut u32,
    image: *mut u32,
    near_lossless_quality: c_int,
    exact: c_int,
    used_subtract_green: c_int,
    pic: *const WebPPicture,
    percent_range: c_int,
    percent: *mut c_int,
    best_bits: *mut c_int,
) -> c_int {
    unsafe {
        let percent_start = *percent;
        let max_quantization = 1 << vp8l_near_lossless_bits(near_lossless_quality);
        let mut effective_exact = exact;
        if low_effort != 0 {
            let tiles_per_row = vp8l_sub_sample_size(width as u32, max_bits as u32) as c_int;
            let tiles_per_col = vp8l_sub_sample_size(height as u32, max_bits as u32) as c_int;
            for i in 0..(tiles_per_row * tiles_per_col) {
                *image.offset(i as isize) = ARGB_BLACK | ((PRED_LOW_EFFORT as u32) << 8);
            }
            *best_bits = max_bits;
        } else {
            // Allocate data to try all samplings from min_bits to max_bits.
            let mut min_mode = 0;
            let mut sum_num_pixels = 0u32;
            let mut best_mode: *mut u32 = ptr::null_mut();
            let mut modes = [ptr::null_mut::<u32>(); MAX_TRANSFORM_BITS + 1];
            let mut num_pixels = [0u32; MAX_TRANSFORM_BITS + 1];
            let diff_mask =
                get_plane_diff_mask(argb, width, height, max_quantization, exact, &mut min_mode);
            if effective_exact == 0
                && max_quantization == 1
                && (diff_mask & 1) == 0
                && (*argb & MASK_ALPHA) != 0
            {
                effective_exact = 1;
            }
            for bits in min_bits..=max_bits {
                let tiles_per_row = vp8l_sub_sample_size(width as u32, bits as u32) as c_int;
                let tiles_per_col = vp8l_sub_sample_size(height as u32, bits as u32) as c_int;
                num_pixels[bits as usize] = (tiles_per_row * tiles_per_col) as u32;
                sum_num_pixels += num_pixels[bits as usize];
            }
            let Some(mut modes_raw) = try_vec_filled(sum_num_pixels as usize, 0) else {
                return webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory);
            };
            // Have modes point to the right global memory modes_raw.
            modes[min_bits as usize] = modes_raw.as_mut_ptr();
            for bits in (min_bits + 1)..=max_bits {
                modes[bits as usize] =
                    modes[(bits - 1) as usize].add(num_pixels[(bits - 1) as usize] as usize);
            }
            // Find the best sampling.
            get_best_predictors_and_sub_sampling(
                width,
                height,
                min_bits,
                max_bits,
                argb_scratch,
                argb,
                max_quantization,
                effective_exact,
                used_subtract_green,
                min_mode,
                diff_mask,
                pic,
                percent_range,
                percent,
                modes.as_mut_ptr().add(min_bits as usize),
                best_bits,
                &mut best_mode,
            );
            if *best_bits == 0 {
                return 0;
            }
            // Keep the best predictor image.
            memcpy(
                image.cast(),
                best_mode.cast(),
                (vp8l_sub_sample_size(width as u32, *best_bits as u32)
                    * vp8l_sub_sample_size(height as u32, *best_bits as u32))
                    as usize
                    * size_of::<u32>(),
            );
        }

        copy_image_with_prediction(
            width,
            height,
            *best_bits,
            image,
            argb_scratch,
            argb,
            low_effort,
            max_quantization,
            effective_exact,
            used_subtract_green,
        );
        webp_report_progress(pic, percent_start + percent_range, percent)
    }
}

//------------------------------------------------------------------------------
// Color transform functions.

#[inline(always)]
fn multipliers_clear(m: &mut VP8LMultipliers) {
    m.green_to_red = 0;
    m.green_to_blue = 0;
    m.red_to_blue = 0;
}

#[inline(always)]
fn color_code_to_multipliers(color_code: u32, m: &mut VP8LMultipliers) {
    m.green_to_red = ((color_code >> 0) & 0xff) as u8;
    m.green_to_blue = ((color_code >> 8) & 0xff) as u8;
    m.red_to_blue = ((color_code >> 16) & 0xff) as u8;
}

#[inline(always)]
fn multipliers_to_color_code(m: &VP8LMultipliers) -> u32 {
    0xff000000u32
        | ((m.red_to_blue as u32) << 16)
        | ((m.green_to_blue as u32) << 8)
        | (m.green_to_red as u32)
}

#[inline(always)]
fn prediction_cost_cross_color(
    accumulated: &AccumulatedHisto,
    base_term: u64,
    counts: &[u32; 256],
) -> i64 {
    // Favor low entropy, locally and globally.
    // Favor small absolute values for PredictionCostSpatial
    (accumulated.combined_shannon_entropy(counts, base_term) as i64)
        + prediction_cost_bias(counts, 3, &CROSS_COLOR_EXP_VALS)
}

unsafe fn get_prediction_cost_cross_color_red(
    argb: *const u32,
    stride: c_int,
    tile_width: c_int,
    tile_height: c_int,
    prev_x: VP8LMultipliers,
    prev_y: VP8LMultipliers,
    green_to_red: c_int,
    accumulated_red_histo: &AccumulatedHisto,
    base_term: u64,
) -> i64 {
    unsafe {
        let mut histo = [0u32; 256];

        VP8LCollectColorRedTransforms.expect("VP8LCollectColorRedTransforms not set")(
            argb,
            stride,
            tile_width,
            tile_height,
            green_to_red,
            histo.as_mut_ptr(),
        );

        let mut cur_diff = prediction_cost_cross_color(accumulated_red_histo, base_term, &histo);
        if green_to_red as u8 == prev_x.green_to_red {
            // favor keeping the areas locally similar
            cur_diff -= 3 << LOG_2_PRECISION_BITS;
        }
        if green_to_red as u8 == prev_y.green_to_red {
            // favor keeping the areas locally similar
            cur_diff -= 3 << LOG_2_PRECISION_BITS;
        }
        if green_to_red == 0 {
            cur_diff -= 3 << LOG_2_PRECISION_BITS;
        }
        cur_diff
    }
}

unsafe fn get_best_green_to_red(
    argb: *const u32,
    stride: c_int,
    tile_width: c_int,
    tile_height: c_int,
    prev_x: VP8LMultipliers,
    prev_y: VP8LMultipliers,
    quality: c_int,
    accumulated_red_histo: &AccumulatedHisto,
    best_tx: &mut VP8LMultipliers,
) {
    unsafe {
        let max_iters = 4 + ((7 * quality) >> 8); // in range [4..6]
        let base_term = accumulated_red_histo.combined_base_term((tile_width * tile_height) as u32);
        let mut green_to_red_best = 0;
        let mut best_diff = get_prediction_cost_cross_color_red(
            argb,
            stride,
            tile_width,
            tile_height,
            prev_x,
            prev_y,
            green_to_red_best,
            accumulated_red_histo,
            base_term,
        );
        for iter in 0..max_iters {
            // ColorTransformDelta is a 3.5 bit fixed point, so 32 is equal to
            // one in color computation. Having initial delta here as 1 is sufficient
            // to explore the range of (-2, 2).
            let delta = (32 >> iter) as c_int;
            // Try a negative and a positive delta from the best known value.
            let green_to_red_neg = green_to_red_best - delta;
            let cur_diff = get_prediction_cost_cross_color_red(
                argb,
                stride,
                tile_width,
                tile_height,
                prev_x,
                prev_y,
                green_to_red_neg,
                accumulated_red_histo,
                base_term,
            );
            if cur_diff < best_diff {
                best_diff = cur_diff;
                green_to_red_best = green_to_red_neg;
                // A +delta probe from the new best would re-evaluate the previous best.
            } else {
                let green_to_red_pos = green_to_red_best + delta;
                let cur_diff = get_prediction_cost_cross_color_red(
                    argb,
                    stride,
                    tile_width,
                    tile_height,
                    prev_x,
                    prev_y,
                    green_to_red_pos,
                    accumulated_red_histo,
                    base_term,
                );
                if cur_diff < best_diff {
                    best_diff = cur_diff;
                    green_to_red_best = green_to_red_pos;
                }
            }
        }
        best_tx.green_to_red = (green_to_red_best & 0xff) as u8;
    }
}

unsafe fn get_prediction_cost_cross_color_blue(
    argb: *const u32,
    stride: c_int,
    tile_width: c_int,
    tile_height: c_int,
    prev_x: VP8LMultipliers,
    prev_y: VP8LMultipliers,
    green_to_blue: c_int,
    red_to_blue: c_int,
    accumulated_blue_histo: &AccumulatedHisto,
    base_term: u64,
) -> i64 {
    unsafe {
        let mut histo = [0u32; 256];

        VP8LCollectColorBlueTransforms.expect("VP8LCollectColorBlueTransforms not set")(
            argb,
            stride,
            tile_width,
            tile_height,
            green_to_blue,
            red_to_blue,
            histo.as_mut_ptr(),
        );

        let mut cur_diff = prediction_cost_cross_color(accumulated_blue_histo, base_term, &histo);
        if green_to_blue as u8 == prev_x.green_to_blue {
            // favor keeping the areas locally similar
            cur_diff -= 3 << LOG_2_PRECISION_BITS;
        }
        if green_to_blue as u8 == prev_y.green_to_blue {
            // favor keeping the areas locally similar
            cur_diff -= 3 << LOG_2_PRECISION_BITS;
        }
        if red_to_blue as u8 == prev_x.red_to_blue {
            // favor keeping the areas locally similar
            cur_diff -= 3 << LOG_2_PRECISION_BITS;
        }
        if red_to_blue as u8 == prev_y.red_to_blue {
            // favor keeping the areas locally similar
            cur_diff -= 3 << LOG_2_PRECISION_BITS;
        }
        if green_to_blue == 0 {
            cur_diff -= 3 << LOG_2_PRECISION_BITS;
        }
        if red_to_blue == 0 {
            cur_diff -= 3 << LOG_2_PRECISION_BITS;
        }
        cur_diff
    }
}

unsafe fn get_best_green_red_to_blue(
    argb: *const u32,
    stride: c_int,
    tile_width: c_int,
    tile_height: c_int,
    prev_x: VP8LMultipliers,
    prev_y: VP8LMultipliers,
    quality: c_int,
    accumulated_blue_histo: &AccumulatedHisto,
    best_tx: &mut VP8LMultipliers,
) {
    unsafe {
        const K_GREEN_RED_TO_BLUE_NUM_AXIS: usize = 8;
        const K_GREEN_RED_TO_BLUE_MAX_ITERS: usize = 7;
        let offset: [[i8; 2]; K_GREEN_RED_TO_BLUE_NUM_AXIS] =
            [[0, -1], [0, 1], [-1, 0], [1, 0], [-1, -1], [-1, 1], [1, -1], [1, 1]];
        // Must stay positive and non-increasing: skip_delta below assumes a value
        // never recurs once a smaller one has been tried, and uses -1 as "none".
        let delta_lut: [i8; K_GREEN_RED_TO_BLUE_MAX_ITERS] = [16, 16, 8, 4, 2, 2, 2];
        // Only axis aligned diffs for lower quality.
        let iters = if quality < 25 {
            1
        } else if quality > 50 {
            K_GREEN_RED_TO_BLUE_MAX_ITERS
        } else {
            4
        };
        let base_term =
            accumulated_blue_histo.combined_base_term((tile_width * tile_height) as u32);
        const SEEN_CAP: usize = 128; // power of 2, > 1 + 7 * 8 = 57
        const SEEN_MASK: usize = SEEN_CAP - 1;
        let mut seen = [(c_int::MIN, c_int::MIN); SEEN_CAP];
        let mut mark_seen = |g: c_int, r: c_int| -> bool {
            let mut idx = ((g.wrapping_mul(73) ^ r.wrapping_mul(31)) as usize) & SEEN_MASK;
            loop {
                let entry = seen[idx];
                if entry == (g, r) {
                    return false;
                }
                if entry.0 == c_int::MIN {
                    seen[idx] = (g, r);
                    return true;
                }
                idx = (idx + 1) & SEEN_MASK;
            }
        };
        let mut green_to_blue_best = 0;
        let mut red_to_blue_best = 0;
        // The delta that just found nothing, if any: repeating it would re-probe
        // the same eight points around the same centre for the same result.
        let mut skip_delta = -1;
        // Initial value at origin:
        mark_seen(green_to_blue_best, red_to_blue_best);
        let mut best_diff = get_prediction_cost_cross_color_blue(
            argb,
            stride,
            tile_width,
            tile_height,
            prev_x,
            prev_y,
            green_to_blue_best,
            red_to_blue_best,
            accumulated_blue_histo,
            base_term,
        );
        for iter in 0..iters {
            let delta = delta_lut[iter] as c_int;
            if delta == skip_delta {
                continue;
            }
            skip_delta = delta;
            for axis in 0..K_GREEN_RED_TO_BLUE_NUM_AXIS {
                let green_to_blue_cur = offset[axis][0] as c_int * delta + green_to_blue_best;
                let red_to_blue_cur = offset[axis][1] as c_int * delta + red_to_blue_best;
                if !mark_seen(green_to_blue_cur, red_to_blue_cur) {
                    continue;
                }
                let cur_diff = get_prediction_cost_cross_color_blue(
                    argb,
                    stride,
                    tile_width,
                    tile_height,
                    prev_x,
                    prev_y,
                    green_to_blue_cur,
                    red_to_blue_cur,
                    accumulated_blue_histo,
                    base_term,
                );
                if cur_diff < best_diff {
                    best_diff = cur_diff;
                    green_to_blue_best = green_to_blue_cur;
                    red_to_blue_best = red_to_blue_cur;
                    skip_delta = -1;
                }
            }
            if delta == 2 && green_to_blue_best == 0 && red_to_blue_best == 0 {
                // Further iterations would not help.
                break; // out of iter-loop.
            }
        }
        best_tx.green_to_blue = (green_to_blue_best & 0xff) as u8;
        best_tx.red_to_blue = (red_to_blue_best & 0xff) as u8;
    }
}

unsafe fn get_best_color_transform_for_tile(
    tile_x: c_int,
    tile_y: c_int,
    bits: c_int,
    prev_x: VP8LMultipliers,
    prev_y: VP8LMultipliers,
    quality: c_int,
    xsize: c_int,
    ysize: c_int,
    accumulated_red_histo: &AccumulatedHisto,
    accumulated_blue_histo: &AccumulatedHisto,
    argb: *const u32,
    tile_buf: &mut Vec<u32>,
) -> VP8LMultipliers {
    unsafe {
        let max_tile_size = 1 << bits;
        let tile_y_offset = tile_y * max_tile_size;
        let tile_x_offset = tile_x * max_tile_size;
        let all_x_max = (tile_x_offset + max_tile_size).min(xsize);
        let all_y_max = (tile_y_offset + max_tile_size).min(ysize);
        let tile_width = all_x_max - tile_x_offset;
        let tile_height = all_y_max - tile_y_offset;
        let tile_argb = argb.offset((tile_y_offset * xsize + tile_x_offset) as isize);
        let mut best_tx = VP8LMultipliers { green_to_red: 0, green_to_blue: 0, red_to_blue: 0 };
        multipliers_clear(&mut best_tx);

        // Pack the tile into a flat contiguous L1-resident buffer once so all ~30-70
        // cross-color histogram probes run a single linear SIMD loop with no row stride.
        let n_pix = (tile_width * tile_height) as usize;
        let (eval_ptr, eval_stride, eval_w, eval_h) = if tile_height > 1 && n_pix <= 65536 {
            tile_buf.clear();
            tile_buf.reserve(n_pix);
            let dst = tile_buf.as_mut_ptr();
            let w = tile_width as usize;
            let s = xsize as usize;
            for y in 0..tile_height as usize {
                ptr::copy_nonoverlapping(tile_argb.add(y * s), dst.add(y * w), w);
            }
            tile_buf.set_len(n_pix);
            (tile_buf.as_ptr(), n_pix as c_int, n_pix as c_int, 1)
        } else {
            (tile_argb, xsize, tile_width, tile_height)
        };

        get_best_green_to_red(
            eval_ptr,
            eval_stride,
            eval_w,
            eval_h,
            prev_x,
            prev_y,
            quality,
            accumulated_red_histo,
            &mut best_tx,
        );
        get_best_green_red_to_blue(
            eval_ptr,
            eval_stride,
            eval_w,
            eval_h,
            prev_x,
            prev_y,
            quality,
            accumulated_blue_histo,
            &mut best_tx,
        );
        best_tx
    }
}

unsafe fn copy_tile_with_color_transform(
    xsize: c_int,
    ysize: c_int,
    tile_x: c_int,
    tile_y: c_int,
    max_tile_size: c_int,
    color_transform: VP8LMultipliers,
    mut argb: *mut u32,
) {
    unsafe {
        let xscan = max_tile_size.min(xsize - tile_x);
        let mut yscan = max_tile_size.min(ysize - tile_y);
        argb = argb.offset((tile_y * xsize + tile_x) as isize);
        while yscan > 0 {
            yscan -= 1;
            VP8LTransformColor.expect("VP8LTransformColor not set")(&color_transform, argb, xscan);
            argb = argb.offset(xsize as isize);
        }
    }
}

#[must_use]
pub unsafe fn vp8l_color_space_transform(
    width: c_int,
    height: c_int,
    bits: c_int,
    quality: c_int,
    argb: *mut u32,
    image: *mut u32,
    pic: *const WebPPicture,
    percent_range: c_int,
    percent: *mut c_int,
    best_bits: *mut c_int,
) -> c_int {
    unsafe {
        let max_tile_size = 1 << bits;
        let tile_xsize = vp8l_sub_sample_size(width as u32, bits as u32) as c_int;
        let tile_ysize = vp8l_sub_sample_size(height as u32, bits as u32) as c_int;
        let percent_start = *percent;
        let mut accumulated_red_histo = AccumulatedHisto::zero();
        let mut accumulated_blue_histo = AccumulatedHisto::zero();
        let mut prev_x = MaybeUninit::<VP8LMultipliers>::zeroed();
        let mut prev_y = MaybeUninit::<VP8LMultipliers>::zeroed();
        multipliers_clear(&mut *prev_y.as_mut_ptr());
        multipliers_clear(&mut *prev_x.as_mut_ptr());
        let mut prev_x = prev_x.assume_init();
        let mut prev_y = prev_y.assume_init();
        let mut tile_buf = Vec::<u32>::new();
        for tile_y in 0..tile_ysize {
            for tile_x in 0..tile_xsize {
                let tile_x_offset = tile_x * max_tile_size;
                let tile_y_offset = tile_y * max_tile_size;
                let all_x_max = (tile_x_offset + max_tile_size).min(width);
                let all_y_max = (tile_y_offset + max_tile_size).min(height);
                let offset = tile_y * tile_xsize + tile_x;
                if tile_y != 0 {
                    color_code_to_multipliers(
                        *image.offset((offset - tile_xsize) as isize),
                        &mut prev_y,
                    );
                }
                prev_x = get_best_color_transform_for_tile(
                    tile_x,
                    tile_y,
                    bits,
                    prev_x,
                    prev_y,
                    quality,
                    width,
                    height,
                    &accumulated_red_histo,
                    &accumulated_blue_histo,
                    argb,
                    &mut tile_buf,
                );
                *image.offset(offset as isize) = multipliers_to_color_code(&prev_x);
                copy_tile_with_color_transform(
                    width,
                    height,
                    tile_x_offset,
                    tile_y_offset,
                    max_tile_size,
                    prev_x,
                    argb,
                );

                // Gather accumulated histogram data.
                let mut tile_red = [0u32; 256];
                let mut tile_blue = [0u32; 256];
                for y in tile_y_offset..all_y_max {
                    let ix_start = y * width + tile_x_offset;
                    let ix_end = ix_start + all_x_max - tile_x_offset;
                    for ix in ix_start..ix_end {
                        let pix = *argb.offset(ix as isize);
                        if ix >= 2
                            && pix == *argb.offset((ix - 2) as isize)
                            && pix == *argb.offset((ix - 1) as isize)
                        {
                            continue; // repeated pixels are handled by backward references
                        }
                        if ix >= width + 2
                            && *argb.offset((ix - 2) as isize)
                                == *argb.offset((ix - width - 2) as isize)
                            && *argb.offset((ix - 1) as isize)
                                == *argb.offset((ix - width - 1) as isize)
                            && pix == *argb.offset((ix - width) as isize)
                        {
                            continue; // repeated pixels are handled by backward references
                        }
                        tile_red[((pix >> 16) & 0xff) as usize] += 1;
                        tile_blue[((pix >> 0) & 0xff) as usize] += 1;
                    }
                }
                accumulated_red_histo.add_histo(&tile_red);
                accumulated_blue_histo.add_histo(&tile_blue);
            }
            if webp_report_progress(
                pic,
                percent_start + percent_range * tile_y / tile_ysize,
                percent,
            ) == 0
            {
                return 0;
            }
        }
        vp8l_optimize_sampling(image, width, height, bits, MAX_TRANSFORM_BITS as c_int, best_bits);
        1
    }
}
