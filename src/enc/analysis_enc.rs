// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Macroblock analysis

use crate::dec::NUM_MB_SEGMENTS;
use crate::dsp::{VP8CollectHistogram, VP8Histogram, VP8Mean16x4, BPS};
use crate::enc::{
    vp8_iterator_import, vp8_iterator_init, vp8_iterator_is_done, vp8_iterator_next,
    vp8_iterator_progress, vp8_iterator_set_count_down, vp8_iterator_set_row,
    vp8_make_chroma8_preds, vp8_make_luma16_preds, vp8_set_intra16_mode, vp8_set_intra4_mode,
    vp8_set_intra_uv_mode, vp8_set_segment, vp8_set_skip, webp_encoding_set_error,
    webp_report_progress, VP8EncIterator, VP8Encoder, VP8I16ModeOffsets, VP8MBInfo,
    VP8UVModeOffsets, U_OFF_ENC, Y_OFF_ENC,
};
use crate::utils::{
    try_vec_filled, webp_align, WebPGetWorkerInterface, WebPWorker, WEBP_ALIGN_CST,
};
use crate::webp::encode::WebPEncodingError;
use libc::{c_int, c_void};
use std::mem::MaybeUninit;

const MAX_ITERS_K_MEANS: c_int = 6;

//------------------------------------------------------------------------------
// Smooth the segment map by replacing isolated block by the majority of its
// neighbours.

fn smooth_segment_map(enc: &VP8Encoder) {
    let w = enc.mb_w;
    let h = enc.mb_h;
    let majority_cnt_3_x_3_grid = 5;
    if w <= 0 || h <= 0 {
        return;
    }
    debug_assert!(!w.overflowing_mul(h).1); // no overflow, as per spec
    let Some(total_size) = (w as usize).checked_mul(h as usize) else {
        return;
    };
    let Some(mut tmp) = try_vec_filled(total_size, 0) else {
        return;
    };

    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let mut cnt = [0; NUM_MB_SEGMENTS as usize];
            unsafe {
                let mb = enc.mb_info.add(x as usize + w as usize * y as usize);
                let mut majority_seg = (*mb).segment() as u8;
                // Check the 8 neighbouring segment values.
                cnt[(*mb.offset(-w as isize - 1)).segment() as usize] += 1; // top-left
                cnt[(*mb.offset(-w as isize + 0)).segment() as usize] += 1; // top
                cnt[(*mb.offset(-w as isize + 1)).segment() as usize] += 1; // top-right
                cnt[(*mb.offset(0 - 1)).segment() as usize] += 1; // left
                cnt[(*mb.offset(0 + 1)).segment() as usize] += 1; // right
                cnt[(*mb.offset(w as isize - 1)).segment() as usize] += 1; // bottom-left
                cnt[(*mb.offset(w as isize + 0)).segment() as usize] += 1; // bottom
                cnt[(*mb.offset(w as isize + 1)).segment() as usize] += 1; // bottom-right
                for n in 0..NUM_MB_SEGMENTS {
                    if cnt[n as usize] >= majority_cnt_3_x_3_grid {
                        majority_seg = n as u8;
                        break;
                    }
                }
                tmp[x as usize + y as usize * w as usize] = majority_seg;
            }
        }
    }
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            unsafe {
                let mb = &mut *enc.mb_info.add(x as usize + w as usize * y as usize);
                mb.set_segment(
                    tmp[x as usize + y as usize * w as usize]
                        .try_into()
                        .expect("u8 must be converted to u32 or u64"),
                );
            }
        }
    }
}

//------------------------------------------------------------------------------
// set segment susceptibility 'alpha' / 'beta'

fn set_segment_alphas(
    enc: &mut VP8Encoder,
    centers: &[c_int; NUM_MB_SEGMENTS as usize],
    mid: c_int,
) {
    let nb = enc.segment_hdr.num_segments;
    let mut min = centers[0];
    let mut max = centers[0];

    if nb > 1 {
        for n in 0..nb {
            let n = n as usize;
            if min > centers[n] {
                min = centers[n];
            }
            if max < centers[n] {
                max = centers[n];
            }
        }
    }
    if max == min {
        max = min + 1;
    }
    debug_assert!(mid <= max && mid >= min);
    for n in 0..nb {
        let n = n as usize;
        let alpha = 255 * (centers[n] - mid) / (max - min);
        let beta = 255 * (centers[n] - min) / (max - min);
        enc.dqm[n].alpha = alpha.clamp(-127, 127);
        enc.dqm[n].beta = beta.clamp(0, 255);
    }
}

//------------------------------------------------------------------------------
// Compute susceptibility based on DCT-coeff histograms:
// the higher, the "easier" the macroblock is to compress.

/// 8b of precision for susceptibilities.
const MAX_ALPHA: c_int = 255;
/// scaling factor for alpha.
const ALPHA_SCALE: c_int = 2 * MAX_ALPHA;
const DEFAULT_ALPHA: c_int = -1;

#[inline(always)]
fn is_better_alpha(alpha: c_int, best_alpha: c_int) -> bool {
    alpha > best_alpha
}

fn final_alpha_value(alpha: c_int) -> c_int {
    let alpha = MAX_ALPHA - alpha;
    alpha.clamp(0, MAX_ALPHA)
}

fn get_alpha(histo: &VP8Histogram) -> c_int {
    // 'alpha' will later be clipped to [0..MAX_ALPHA] range, clamping outer
    // values which happen to be mostly noise. This leaves the maximum precision
    // for handling the useful small values which contribute most.
    let max_value = histo.max_value;
    let last_non_zero = histo.last_non_zero;
    let alpha = if max_value > 1 { ALPHA_SCALE * last_non_zero / max_value } else { 0 };
    alpha
}

fn init_histogram(histo: &mut VP8Histogram) {
    histo.max_value = 0;
    histo.last_non_zero = 1;
}

//------------------------------------------------------------------------------
// Simplified k-Means, to assign Nb segments based on alpha-histogram

fn assign_segments(enc: &mut VP8Encoder, alphas: &[c_int; MAX_ALPHA as usize + 1]) {
    // 'num_segments' is previously validated and <= NUM_MB_SEGMENTS, but an
    // explicit check is needed to avoid spurious warning about 'n + 1' exceeding
    // array bounds of 'centers' with some compilers (noticed with gcc-4.9).
    let nb = if enc.segment_hdr.num_segments < NUM_MB_SEGMENTS as c_int {
        enc.segment_hdr.num_segments
    } else {
        NUM_MB_SEGMENTS as c_int
    };
    let mut centers = [0 as c_int; NUM_MB_SEGMENTS as usize];
    let mut weighted_average = 0;
    let mut map = [0 as c_int; MAX_ALPHA as usize + 1];
    // 'int' type is ok for histo, and won't overflow
    let mut accum = [0 as c_int; NUM_MB_SEGMENTS as usize];
    let mut dist_accum = [0 as c_int; NUM_MB_SEGMENTS as usize];

    debug_assert!(nb >= 1);
    debug_assert!(nb <= NUM_MB_SEGMENTS as c_int);

    // bracket the input
    let mut min_a = 0usize;
    while min_a <= MAX_ALPHA as usize && alphas[min_a] == 0 {
        min_a += 1;
    }
    let mut max_a = MAX_ALPHA as usize;
    while max_a > min_a && alphas[max_a] == 0 {
        max_a -= 1;
    }
    let range_a = max_a - min_a;

    // Spread initial centers evenly
    for k in 0..nb {
        let n = 2 * k as usize + 1;
        debug_assert!(n < 2 * nb as usize);
        centers[k as usize] = (min_a + (n * range_a) / (2 * nb as usize)) as c_int;
    }

    for k in 0..MAX_ITERS_K_MEANS {
        // few iters are enough
        // Reset stats
        for n in 0..nb {
            let n = n as usize;
            accum[n] = 0;
            dist_accum[n] = 0;
        }
        // Assign nearest center for each 'a'
        let mut n = 0; // track the nearest center for current 'a'
        for a in min_a..=max_a {
            if alphas[a] != 0 {
                while n + 1 < nb as usize
                    && (a as c_int - centers[n + 1]).abs() < (a as c_int - centers[n]).abs()
                {
                    n += 1;
                }
                map[a] = n as c_int;
                // accumulate contribution into best centroid
                dist_accum[n] += a as c_int * alphas[a];
                accum[n] += alphas[a];
            }
        }
        // All point are classified. Move the centroids to the
        // center of their respective cloud.
        let mut displaced = 0;
        weighted_average = 0;
        let mut total_weight = 0;
        for n in 0..nb as usize {
            if accum[n] != 0 {
                let new_center = (dist_accum[n] + accum[n] / 2) / accum[n];
                displaced += (centers[n] - new_center).abs();
                centers[n] = new_center;
                weighted_average += new_center * accum[n];
                total_weight += accum[n];
            }
        }
        weighted_average = (weighted_average + total_weight / 2) / total_weight;
        if displaced < 5 {
            // no need to keep on looping...
            break;
        }
    }

    // Map each original value to the closest centroid
    for n in 0..(enc.mb_w as usize * enc.mb_h as usize) {
        let mb = unsafe { &mut *enc.mb_info.add(n) };
        let alpha = mb.alpha();
        mb.set_segment(
            map[alpha as usize].try_into().expect("map[alpha] must be converted to u32 or u64"),
        );
        mb.set_alpha(centers[map[alpha as usize] as usize] as u8); // for the record.
    }

    if nb > 1 {
        let smooth = unsafe { (*enc.config).preprocessing & 1 };
        if smooth != 0 {
            smooth_segment_map(enc);
        }
    }

    set_segment_alphas(enc, &centers, weighted_average); // pick some alphas.
}

//------------------------------------------------------------------------------
// Macroblock analysis: collect histogram for each mode, deduce the maximal
// susceptibility and set best modes for this macroblock.
// Segment assignment is done later.

/// Number of modes to inspect for 'alpha' evaluation. We don't need to test all
/// the possible modes during the analysis phase: we risk falling into a local
/// optimum, or be subject to boundary effect
const MAX_INTRA16_MODE: c_int = 2;
const MAX_INTRA4_MODE: c_int = 2;
const MAX_UV_MODE: c_int = 2;

fn mb_analyze_best_intra16_mode(it: &mut VP8EncIterator) -> c_int {
    let max_mode = MAX_INTRA16_MODE;
    let mut best_alpha = DEFAULT_ALPHA;
    let mut best_mode = 0;

    vp8_make_luma16_preds(it);
    for mode in 0..max_mode {
        let mut histo = MaybeUninit::<VP8Histogram>::zeroed();

        let alpha = unsafe {
            init_histogram(&mut *histo.as_mut_ptr());
            let mut histo = histo.assume_init();
            VP8CollectHistogram.expect("VP8CollectHistogram must be set")(
                it.yuv_in.add(Y_OFF_ENC),
                it.yuv_p.add(VP8I16ModeOffsets[mode as usize] as usize),
                0,
                16,
                &mut histo,
            );
            get_alpha(&histo)
        };
        if is_better_alpha(alpha, best_alpha) {
            best_alpha = alpha;
            best_mode = mode;
        }
    }
    unsafe {
        vp8_set_intra16_mode(it, best_mode);
    }
    best_alpha
}

fn fast_mb_analyze(it: &mut VP8EncIterator) -> c_int {
    // Empirical cut-off value, should be around 16 (~=block size). We use the
    // [8-17] range and favor intra4 at high quality, intra16 for low quality.
    let q = unsafe { (*(*it.enc).config).quality as c_int };
    let threshold = 8 + (17 - 8) * q as u64 / 100;
    let mut dc = [0u32; 16];
    for k in (0..16).step_by(4) {
        unsafe {
            VP8Mean16x4.expect("VP8Mean16x4 must be set")(
                it.yuv_in.add(Y_OFF_ENC + k * BPS as usize),
                dc.as_mut_ptr().add(k),
            );
        }
    }
    let mut m = 0u64;
    let mut m2 = 0u64;
    for k in 0..16 {
        // dc[k] is at most 16 (for loop of 16)*(16*255) (max value in dc after
        // Mean16x4, which uses two nested loops of 4). Squared as (16*16*255)^2, it
        // fits in a uint32_t.
        let dc2 = dc[k] * dc[k];
        m += dc[k] as u64;
        m2 += dc2 as u64;
    }
    if threshold * m2 < m * m {
        unsafe {
            vp8_set_intra16_mode(it, 0); // DC16
        }
    } else {
        let modes = [0u8; 16]; // DC4
        unsafe {
            vp8_set_intra4_mode(it, modes.as_ptr());
        }
    }
    0
}

fn mb_analyze_best_uv_mode(it: &mut VP8EncIterator) -> c_int {
    let mut best_alpha = DEFAULT_ALPHA;
    let mut smallest_alpha = 0;
    let mut best_mode = 0;
    let max_mode = MAX_UV_MODE;

    vp8_make_chroma8_preds(it);
    for mode in 0..max_mode {
        let mut histo = MaybeUninit::<VP8Histogram>::zeroed();
        let alpha = unsafe {
            init_histogram(&mut *histo.as_mut_ptr());
            let mut histo = histo.assume_init();
            VP8CollectHistogram.expect("VP8CollectHistogram must be set")(
                it.yuv_in.add(U_OFF_ENC),
                it.yuv_p.add(VP8UVModeOffsets[mode as usize] as usize),
                16,
                16 + 4 + 4,
                &mut histo,
            );
            get_alpha(&histo)
        };
        if is_better_alpha(alpha, best_alpha) {
            best_alpha = alpha;
        }
        // The best prediction mode tends to be the one with the smallest alpha.
        if mode == 0 || alpha < smallest_alpha {
            smallest_alpha = alpha;
            best_mode = mode;
        }
    }
    unsafe {
        vp8_set_intra_uv_mode(it, best_mode);
    }
    best_alpha
}

fn mb_analyze(
    it: &mut VP8EncIterator,
    alphas: &mut [c_int; MAX_ALPHA as usize + 1],
    alpha: &mut c_int,
    uv_alpha: &mut c_int,
) {
    let enc = it.enc;

    unsafe {
        vp8_set_intra16_mode(it, 0); // default: Intra16, DC_PRED
        vp8_set_skip(it, 0); // not skipped
        vp8_set_segment(it, 0); // default segment, spec-wise.
    }

    let best_alpha = if unsafe { (*enc).method } <= 1 {
        fast_mb_analyze(it)
    } else {
        mb_analyze_best_intra16_mode(it)
    };
    let best_uv_alpha = mb_analyze_best_uv_mode(it);

    // Final susceptibility mix
    let best_alpha = (3 * best_alpha + best_uv_alpha + 2) >> 2;
    let best_alpha = final_alpha_value(best_alpha);
    alphas[best_alpha as usize] += 1;
    unsafe {
        (*it.mb).set_alpha(best_alpha as u8); // for later remapping.
    }

    // Accumulate for later complexity analysis.
    *alpha += best_alpha; // mixed susceptibility (not just luma)
    *uv_alpha += best_uv_alpha;
}

fn default_mb_info(mb: &mut VP8MBInfo) {
    mb.set_type(1); // I16x16
    mb.set_uv_mode(0);
    mb.set_skip(0); // not skipped
    mb.set_segment(0); // default segment
    mb.set_alpha(0);
}

//------------------------------------------------------------------------------
// Main analysis loop:
// Collect all susceptibilities for each macroblock and record their
// distribution in alphas[]. Segments is assigned a-posteriori, based on
// this histogram.
// We also pick an intra16 prediction mode, which shouldn't be considered
// final except for fast-encode settings. We can also pick some intra4 modes
// and decide intra4/intra16, but that's usually almost always a bad choice at
// this stage.

#[must_use]
fn reset_all_mb_info(enc: &mut VP8Encoder) -> c_int {
    for n in 0..(enc.mb_w as usize * enc.mb_h as usize) {
        default_mb_info(unsafe { &mut (*enc.mb_info.add(n)) });
    }
    // Default susceptibilities.
    enc.dqm[0].alpha = 0;
    enc.dqm[0].beta = 0;
    // Note: we can't compute this 'alpha' / 'uv_alpha' -> set to default value.
    enc.alpha = 0;
    enc.uv_alpha = 0;
    unsafe { webp_report_progress(enc.pic, enc.percent + 20, &mut enc.percent) }
}

/// struct used to collect job result
struct SegmentJob {
    worker: WebPWorker,
    alphas: [c_int; MAX_ALPHA as usize + 1],
    alpha: c_int,
    uv_alpha: c_int,
    it: VP8EncIterator,
    delta_progress: c_int,
}

/// Worker hook that analyzes the macroblocks in this job's row range,
/// accumulating the alpha histogram used for segment assignment.
#[must_use]
unsafe extern "C" fn do_segments_job(arg1: *mut c_void, arg2: *mut c_void) -> c_int {
    let job = arg1 as *mut SegmentJob;
    let it = arg2 as *mut VP8EncIterator;
    let mut ok = 1;
    if unsafe { vp8_iterator_is_done(it) } == 0 {
        let mut tmp = [0u8; 32 + WEBP_ALIGN_CST];
        let scratch = webp_align(tmp.as_mut_ptr()) as *mut u8;
        loop {
            // Let's pretend we have perfect lossless reconstruction.
            unsafe {
                vp8_iterator_import(it, scratch);
                mb_analyze(&mut *it, &mut (*job).alphas, &mut (*job).alpha, &mut (*job).uv_alpha);
                ok = vp8_iterator_progress(it, (*job).delta_progress);
            }
            if !(ok != 0 && unsafe { vp8_iterator_next(it) } != 0) {
                break;
            }
        }
    }
    ok
}

#[cfg(feature = "webp_use_thread")]
fn merge_jobs(src: &SegmentJob, dst: &mut SegmentJob) {
    for i in 0..=(MAX_ALPHA as usize) {
        dst.alphas[i] += src.alphas[i];
    }
    dst.alpha += src.alpha;
    dst.uv_alpha += src.uv_alpha;
}

/// initialize the job struct with some tasks to perform
fn init_segment_job(enc: &mut VP8Encoder, job: &mut SegmentJob, start_row: c_int, end_row: c_int) {
    unsafe {
        (*WebPGetWorkerInterface()).init.expect("init must be set")(&mut job.worker);
    }
    job.worker.data1 = job as *mut SegmentJob as *mut c_void;
    job.worker.data2 = &mut job.it as *mut VP8EncIterator as *mut c_void;
    job.worker.hook = Some(do_segments_job);
    unsafe {
        vp8_iterator_init(enc, &mut job.it);
        vp8_iterator_set_row(&mut job.it, start_row);
        vp8_iterator_set_count_down(&mut job.it, (end_row - start_row) * enc.mb_w);
    }
    job.alphas.fill(0);
    job.alpha = 0;
    job.uv_alpha = 0;
    // only one of both jobs can record the progress, since we don't
    // expect the user's hook to be multi-thread safe
    job.delta_progress = if start_row == 0 { 20 } else { 0 };
}

/// main entry point
///
/// Main analysis loop. Decides the segmentations and complexity.
/// Assigns a first guess for Intra16 and 'uvmode' prediction modes.
#[must_use]
pub unsafe fn vp8_enc_analyze(enc: *mut VP8Encoder) -> c_int {
    let enc = unsafe { &mut *enc };
    let mut ok = 1;
    let do_segments = unsafe{(*enc.config).emulate_jpeg_size != 0} ||   // We need the complexity evaluation.
      enc.segment_hdr.num_segments > 1 ||
      enc.method <= 1; // for method 0 - 1, we need preds[] to be filled.
    if do_segments {
        let last_row = enc.mb_h;
        let total_mb = last_row * enc.mb_w;
        #[cfg(feature = "webp_use_thread")]
        let (split_row, do_mt) = {
            // We give a little more than a half work to the main thread.
            let split_row = (9 * last_row + 15) >> 4;
            /// minimal rows needed for mt to be worth it
            const MIN_SPLIT_ROW: c_int = 2;
            (split_row, (enc.thread_level > 0) && (split_row >= MIN_SPLIT_ROW))
        };
        #[cfg(not(feature = "webp_use_thread"))]
        let do_mt = false;
        let worker_interface = WebPGetWorkerInterface();
        let mut main_job = unsafe { MaybeUninit::<SegmentJob>::zeroed().assume_init() };
        if do_mt {
            #[cfg(feature = "webp_use_thread")]
            {
                let mut side_job = unsafe { MaybeUninit::<SegmentJob>::zeroed().assume_init() };
                // Note the use of '&' instead of '&&' because we must call the functions
                // no matter what.
                init_segment_job(enc, &mut main_job, 0, split_row);
                init_segment_job(enc, &mut side_job, split_row, last_row);
                // we don't need to call Reset() on main_job.worker, since we're calling
                // WebPWorkerExecute() on it
                ok &= unsafe {
                    (*worker_interface).reset.expect("reset must be set")(&mut side_job.worker)
                };
                // launch the two jobs in parallel
                if ok != 0 {
                    unsafe {
                        (*worker_interface).launch.expect("launch must be set")(
                            &mut side_job.worker,
                        );
                        (*worker_interface).execute.expect("execute must be set")(
                            &mut main_job.worker,
                        );
                        ok &= (*worker_interface).sync.expect("sync must be set")(
                            &mut side_job.worker,
                        );
                        ok &= (*worker_interface).sync.expect("sync must be set")(
                            &mut main_job.worker,
                        );
                    }
                }
                unsafe {
                    (*worker_interface).end.expect("end must be set")(&mut side_job.worker);
                }
                if ok != 0 {
                    // merge results together
                    merge_jobs(&side_job, &mut main_job);
                }
            }
        } else {
            // Even for single-thread case, we use the generic Worker tools.
            init_segment_job(enc, &mut main_job, 0, last_row);
            unsafe {
                (*worker_interface).execute.expect("execute must be set")(&mut main_job.worker);
                ok &= (*worker_interface).sync.expect("sync must be set")(&mut main_job.worker);
            }
        }
        unsafe {
            (*worker_interface).end.expect("end must be set")(&mut main_job.worker);
        }
        if ok != 0 {
            enc.alpha = main_job.alpha / total_mb;
            enc.uv_alpha = main_job.uv_alpha / total_mb;
            assign_segments(enc, &main_job.alphas);
        }
    } else {
        // Use only one default segment.
        ok = reset_all_mb_info(enc);
    }
    if ok == 0 {
        return unsafe {
            if (*enc.pic).error_code != WebPEncodingError::Vp8EncOk {
                0
            } else {
                // imprecise
                webp_encoding_set_error(enc.pic, WebPEncodingError::Vp8EncErrorOutOfMemory)
            }
        };
    }
    ok
}

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::{
        default_mb_info, final_alpha_value, get_alpha, init_histogram, is_better_alpha,
        set_segment_alphas,
    };
    use crate::dsp::VP8Histogram;
    use crate::enc::{VP8Encoder, VP8MBInfo, VP8SegmentInfo};
    use googletest::prelude::*;
    use libc::c_int;
    use std::mem;

    #[gtest]
    fn test_is_better_alpha() {
        expect_true!(is_better_alpha(10, 5));
        expect_false!(is_better_alpha(5, 10));
        expect_false!(is_better_alpha(5, 5));
    }

    #[gtest]
    fn test_final_alpha_value() {
        expect_eq!(final_alpha_value(55), 200);
        expect_eq!(final_alpha_value(-10), 255);
        expect_eq!(final_alpha_value(300), 0);
    }

    #[gtest]
    fn test_init_histogram() {
        let mut histo = VP8Histogram { max_value: 10, last_non_zero: 5 };
        init_histogram(&mut histo);
        expect_eq!(histo.max_value, 0);
        expect_eq!(histo.last_non_zero, 1);
    }

    #[gtest]
    fn test_get_alpha() {
        let mut histo = VP8Histogram { max_value: 10, last_non_zero: 5 };
        expect_eq!(get_alpha(&histo), 255);

        histo.max_value = 1;
        histo.last_non_zero = 5;
        expect_eq!(get_alpha(&histo), 0);
    }

    #[gtest]
    fn test_default_mb_info() {
        let mut mb_info = VP8MBInfo::default();
        default_mb_info(&mut mb_info);
        expect_eq!(mb_info.type_(), 1);
        expect_eq!(mb_info.uv_mode(), 0);
        expect_eq!(mb_info.skip(), 0);
        expect_eq!(mb_info.segment(), 0);
        expect_eq!(mb_info.alpha(), 0);
    }

    #[gtest]
    fn test_set_segment_alphas() {
        let mut enc: VP8Encoder = unsafe { mem::zeroed() };
        let centers = [10, 20, 30, 40];
        enc.segment_hdr.num_segments = 4;
        enc.dqm[0] = VP8SegmentInfo::default();
        enc.dqm[1] = VP8SegmentInfo::default();
        enc.dqm[2] = VP8SegmentInfo::default();
        enc.dqm[3] = VP8SegmentInfo::default();
        set_segment_alphas(&mut enc, &centers, 25);
        expect_eq!(enc.dqm[0].alpha, -127);
        expect_eq!(enc.dqm[0].beta, 0);
        expect_eq!(enc.dqm[1].alpha, -42);
        expect_eq!(enc.dqm[1].beta, 85);
        expect_eq!(enc.dqm[2].alpha, 42);
        expect_eq!(enc.dqm[2].beta, 170);
        expect_eq!(enc.dqm[3].alpha, 127);
        expect_eq!(enc.dqm[3].beta, 255);
    }
}
