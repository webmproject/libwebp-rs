// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Selecting filter level

use crate::dec::NUM_MB_SEGMENTS;
use crate::dsp::{vp8_dec_dsp, VP8SSIMDspInit, VP8SSIMGetClipped, BPS, VP8_SSIM_KERNEL};
use crate::enc::{
    VP8EncIterator, VP8SegmentInfo, MAX_LF_LEVELS, U_OFF_ENC, V_OFF_ENC, YUV_SIZE_ENC, Y_OFF_ENC,
};

use libc::{c_double, c_int, memcpy, ptrdiff_t};

const MAX_DELTA_SIZE: usize = 64;

/// This table gives, for a given sharpness, the filtering strength to be
/// used (at least) in order to filter a given edge step delta.
/// This is constructed by brute force inspection: for all delta, we iterate
/// over all possible filtering strength / thresh until needs_filter() returns
/// true.
#[rustfmt::skip]
const LEVELS_FROM_DELTA: [[u8; MAX_DELTA_SIZE]; 8] = [
  [ 0,   1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
    48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63 ],
  [ 0,  1,  2,  3,  5,  6,  7,  8,  9, 11, 12, 13, 14, 15, 17, 18,
    20, 21, 23, 24, 26, 27, 29, 30, 32, 33, 35, 36, 38, 39, 41, 42,
    44, 45, 47, 48, 50, 51, 53, 54, 56, 57, 59, 60, 62, 63, 63, 63,
    63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63 ],
  [  0,  1,  2,  3,  5,  6,  7,  8,  9, 11, 12, 13, 14, 16, 17, 19,
    20, 22, 23, 25, 26, 28, 29, 31, 32, 34, 35, 37, 38, 40, 41, 43,
    44, 46, 47, 49, 50, 52, 53, 55, 56, 58, 59, 61, 62, 63, 63, 63,
    63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63 ],
  [  0,  1,  2,  3,  5,  6,  7,  8,  9, 11, 12, 13, 15, 16, 18, 19,
    21, 22, 24, 25, 27, 28, 30, 31, 33, 34, 36, 37, 39, 40, 42, 43,
    45, 46, 48, 49, 51, 52, 54, 55, 57, 58, 60, 61, 63, 63, 63, 63,
    63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63 ],
  [  0,  1,  2,  3,  5,  6,  7,  8,  9, 11, 12, 14, 15, 17, 18, 20,
    21, 23, 24, 26, 27, 29, 30, 32, 33, 35, 36, 38, 39, 41, 42, 44,
    45, 47, 48, 50, 51, 53, 54, 56, 57, 59, 60, 62, 63, 63, 63, 63,
    63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63 ],
  [  0,  1,  2,  4,  5,  7,  8,  9, 11, 12, 13, 15, 16, 17, 19, 20,
    22, 23, 25, 26, 28, 29, 31, 32, 34, 35, 37, 38, 40, 41, 43, 44,
    46, 47, 49, 50, 52, 53, 55, 56, 58, 59, 61, 62, 63, 63, 63, 63,
    63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63 ],
  [  0,  1,  2,  4,  5,  7,  8,  9, 11, 12, 13, 15, 16, 18, 19, 21,
    22, 24, 25, 27, 28, 30, 31, 33, 34, 36, 37, 39, 40, 42, 43, 45,
    46, 48, 49, 51, 52, 54, 55, 57, 58, 60, 61, 63, 63, 63, 63, 63,
    63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63 ],
  [  0,  1,  2,  4,  5,  7,  8,  9, 11, 12, 14, 15, 17, 18, 20, 21,
    23, 24, 26, 27, 29, 30, 32, 33, 35, 36, 38, 39, 41, 42, 44, 45,
    47, 48, 50, 51, 53, 54, 56, 57, 59, 60, 62, 63, 63, 63, 63, 63,
    63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63 ]
];

/// Returns the approximate filtering strength needed to smooth a edge
/// step of 'delta', given a sharpness parameter 'sharpness'.
pub fn vp8_filter_strength_from_delta(sharpness: c_int, delta: c_int) -> c_int {
    let pos = if delta < MAX_DELTA_SIZE as c_int { delta as usize } else { MAX_DELTA_SIZE - 1 };
    debug_assert!(sharpness >= 0 && sharpness <= 7);
    LEVELS_FROM_DELTA[sharpness as usize][pos] as c_int
}

//------------------------------------------------------------------------------
// Paragraph 15.4: compute the inner-edge filtering strength

#[cfg(not(feature = "webp_reduce_size"))]
fn get_ilevel(sharpness: c_int, mut level: c_int) -> c_int {
    if sharpness > 0 {
        if sharpness > 4 {
            level >>= 2;
        } else {
            level >>= 1;
        }
        if level > 9 - sharpness {
            level = 9 - sharpness;
        }
    }
    if level < 1 {
        level = 1;
    }
    level
}

#[cfg(not(feature = "webp_reduce_size"))]
fn do_filter(it: *mut VP8EncIterator, level: c_int) {
    unsafe {
        let enc = (*it).enc;
        let ilevel = get_ilevel((*(*enc).config).filter_sharpness, level);
        let limit = 2 * level + ilevel;

        let y_dst: *mut u8 = (*it).yuv_out2.wrapping_add(Y_OFF_ENC);
        let u_dst: *mut u8 = (*it).yuv_out2.wrapping_add(U_OFF_ENC);
        let v_dst: *mut u8 = (*it).yuv_out2.wrapping_add(V_OFF_ENC);

        // copy current block to yuv_out2
        memcpy(y_dst.cast(), (*it).yuv_out.cast(), YUV_SIZE_ENC * size_of::<u8>());

        let dsp = vp8_dec_dsp();
        if (*enc).filter_hdr.simple == 1 {
            // simple
            dsp.simple_hfilter16i.expect("VP8SimpleHFilter16i must be set")(
                y_dst,
                BPS as c_int,
                limit,
            );
            dsp.simple_vfilter16i.expect("VP8SimpleVFilter16i must be set")(
                y_dst,
                BPS as c_int,
                limit,
            );
        } else {
            // complex
            let hev_thresh: c_int = match level {
                ..15 => 0,
                15..40 => 1,
                40.. => 2,
            };
            dsp.hfilter16i.expect("VP8HFilter16i must be set")(
                y_dst,
                BPS as c_int,
                limit,
                ilevel,
                hev_thresh,
            );
            dsp.hfilter8i.expect("VP8HFilter8i must be set")(
                u_dst,
                v_dst,
                BPS as c_int,
                limit,
                ilevel,
                hev_thresh,
            );
            dsp.vfilter16i.expect("VP8VFilter16i must be set")(
                y_dst,
                BPS as c_int,
                limit,
                ilevel,
                hev_thresh,
            );
            dsp.vfilter8i.expect("VP8VFilter8i must be set")(
                u_dst,
                v_dst,
                BPS as c_int,
                limit,
                ilevel,
                hev_thresh,
            );
        }
    }
}

//------------------------------------------------------------------------------
// SSIM metric for one macroblock

/// # Safety
/// - `VP8SSIMDspInit()` must have been called before invoking this function, with no concurrent
///   writes to `VP8SSIMGetClipped`.
#[cfg(not(feature = "webp_reduce_size"))]
unsafe fn get_mbssim(yuv1: &[u8; YUV_SIZE_ENC], yuv2: &[u8; YUV_SIZE_ENC]) -> c_double {
    let mut sum: c_double = 0.;

    // compute SSIM in a 10 x 10 window
    for y in VP8_SSIM_KERNEL..(16 - VP8_SSIM_KERNEL) {
        for x in VP8_SSIM_KERNEL..(16 - VP8_SSIM_KERNEL) {
            // SAFETY: By `# Safety`, reading `VP8SSIMGetClipped` copies the `Copy` function
            // pointer by value after one-time `VP8SSIMDspInit()` initialization with no concurrent
            // writes. With `Y_OFF_ENC == 0`, stride `BPS` (32), and dimensions `(16, 16)`, all
            // clipped kernel reads stay within `YUV_SIZE_ENC` (512) bytes (max offset `495 < 512`).
            unsafe {
                sum += VP8SSIMGetClipped.expect("VP8SSIMGetClipped must be set")(
                    yuv1[Y_OFF_ENC..].as_ptr(),
                    BPS as ptrdiff_t,
                    yuv2[Y_OFF_ENC..].as_ptr(),
                    BPS as ptrdiff_t,
                    x,
                    y,
                    16,
                    16,
                );
            }
        }
    }
    for x in 1..7 {
        for y in 1..7 {
            // SAFETY: By `# Safety`, reading `VP8SSIMGetClipped` copies the `Copy` function
            // pointer by value after one-time `VP8SSIMDspInit()` initialization with no concurrent
            // writes. With `U_OFF_ENC == 16`, `V_OFF_ENC == 24`, stride `BPS` (32), and dimensions
            // `(8, 8)`, all clipped kernel reads stay within `YUV_SIZE_ENC` (512) bytes (max
            // offsets `247` and `255`, both `< 512`).
            unsafe {
                sum += VP8SSIMGetClipped.expect("VP8SSIMGetClipped must be set")(
                    yuv1[U_OFF_ENC..].as_ptr(),
                    BPS as ptrdiff_t,
                    yuv2[U_OFF_ENC..].as_ptr(),
                    BPS as ptrdiff_t,
                    x,
                    y,
                    8,
                    8,
                );
                sum += VP8SSIMGetClipped.expect("VP8SSIMGetClipped must be set")(
                    yuv1[V_OFF_ENC..].as_ptr(),
                    BPS as ptrdiff_t,
                    yuv2[V_OFF_ENC..].as_ptr(),
                    BPS as ptrdiff_t,
                    x,
                    y,
                    8,
                    8,
                );
            }
        }
    }

    sum
}

//------------------------------------------------------------------------------
// Exposed APIs: Encoder should call the following 3 functions to adjust
// loop filter strength

pub fn vp8_init_filter(it: *mut VP8EncIterator) {
    if cfg!(not(feature = "webp_reduce_size")) {
        unsafe {
            if !(*it).lf_stats.is_null() {
                for s in 0..NUM_MB_SEGMENTS {
                    for i in 0..MAX_LF_LEVELS {
                        (*(*it).lf_stats)[s as usize][i as usize] = 0.;
                    }
                }
                VP8SSIMDspInit();
            }
        }
    }
}

/// # Safety
/// - `it` must be non-null, aligned for `VP8EncIterator`, and point to a live `VP8EncIterator`
///   initialized via `vp8_iterator_init`.
/// - `(*it).enc` and `(*it).mb` must be non-null, aligned, and valid for reads (with
///   `(*(*it).mb).segment() < NUM_MB_SEGMENTS`).
/// - If `(*it).lf_stats` is non-null, it must be aligned and exclusively writable for the call,
///   `(*it).yuv_in`, `(*it).yuv_out`, and `(*it).yuv_out2` must be non-null, disjoint, and point
///   to live, fully initialized `YUV_SIZE_ENC`-byte (512-byte) regions within `it.yuv_mem` (with
///   `yuv_out2` exclusively writable for `do_filter`), and `VP8SSIMDspInit()` must have been
///   called with no concurrent writes to `VP8SSIMGetClipped`.
pub unsafe fn vp8_store_filter_stats(it: *mut VP8EncIterator) {
    if cfg!(not(feature = "webp_reduce_size")) {
        unsafe {
            let enc = (*it).enc;
            let s = (*(*it).mb).segment();
            let level0 = (*enc).dqm[s as usize].fstrength;

            // explore +/-quant range of values around level0
            let delta_min = -(*enc).dqm[s as usize].quant;
            let delta_max = (*enc).dqm[s as usize].quant;
            let step_size = if delta_max - delta_min >= 4 { 4 } else { 1 };

            if (*it).lf_stats.is_null() {
                return;
            }

            // NOTE: Currently we are applying filter only across the sublock edges
            // There are two reasons for that.
            // 1. Applying filter on macro block edges will change the pixels in
            // the left and top macro blocks. That will be hard to restore
            // 2. Macro Blocks on the bottom and right are not yet compressed. So we
            // cannot apply filter on the right and bottom macro block edges.
            if (*(*it).mb).type_() == 1 && (*(*it).mb).skip() != 0 {
                return;
            }

            // Always try filter level  zero
            // SAFETY: By `# Safety`, `(*it).yuv_in` and `(*it).yuv_out` are non-null, align-1,
            // disjoint, and point to live, fully initialized `YUV_SIZE_ENC`-byte (512-byte)
            // regions within `it.yuv_mem`; the shared references are read-only and expire before
            // `do_filter` mutates `yuv_out2`; and `VP8SSIMDspInit()` has run with no concurrent
            // writes to `VP8SSIMGetClipped`.
            (*(*it).lf_stats)[s as usize][0] += get_mbssim(
                &*(*it).yuv_in.cast::<[u8; YUV_SIZE_ENC]>(),
                &*(*it).yuv_out.cast::<[u8; YUV_SIZE_ENC]>(),
            );

            for d in (delta_min..=delta_max).step_by(step_size) {
                let level = level0 + d;
                if level <= 0 || level >= MAX_LF_LEVELS as c_int {
                    continue;
                }
                do_filter(it, level);
                // SAFETY: By `# Safety`, `(*it).yuv_in` and `(*it).yuv_out2` are non-null,
                // align-1, disjoint, and point to live, fully initialized `YUV_SIZE_ENC`-byte
                // (512-byte) regions within `it.yuv_mem` (`do_filter` copies all `YUV_SIZE_ENC`
                // bytes into `yuv_out2` before filtering); the shared references expire before the
                // next `do_filter` call; and `VP8SSIMDspInit()` has run with no concurrent writes.
                (*(*it).lf_stats)[s as usize][level as usize] += get_mbssim(
                    &*(*it).yuv_in.cast::<[u8; YUV_SIZE_ENC]>(),
                    &*(*it).yuv_out2.cast::<[u8; YUV_SIZE_ENC]>(),
                );
            }
        }
    }
}

pub fn vp8_adjust_filter_strength(it: *mut VP8EncIterator) {
    unsafe {
        let enc = (*it).enc;
        #[cfg(not(feature = "webp_reduce_size"))]
        if !(*it).lf_stats.is_null() {
            for s in 0..NUM_MB_SEGMENTS {
                let mut best_level = 0;
                // Improvement over filter level 0 should be at least 1e-5 (relatively)
                let mut best_v = 1.00001 * (*(*it).lf_stats)[s as usize][0];
                for i in 1..MAX_LF_LEVELS {
                    let v = (*(*it).lf_stats)[s as usize][i as usize];
                    if v > best_v {
                        best_v = v;
                        best_level = i;
                    }
                }
                (*enc).dqm[s as usize].fstrength = best_level as c_int;
            }
            return;
        }
        if (*(*enc).config).filter_strength > 0 {
            let mut max_level = 0;
            for s in 0..NUM_MB_SEGMENTS {
                let dqm: *mut VP8SegmentInfo = &mut (*enc).dqm[s as usize];
                // this '>> 3' accounts for some inverse WHT scaling
                let delta = ((*dqm).max_edge * (*dqm).y2.q[1] as c_int) >> 3;
                let level = vp8_filter_strength_from_delta((*enc).filter_hdr.sharpness, delta);
                if level > (*dqm).fstrength {
                    (*dqm).fstrength = level;
                }
                if max_level < (*dqm).fstrength {
                    max_level = (*dqm).fstrength;
                }
            }
            (*enc).filter_hdr.level = max_level;
        }
    }
}
