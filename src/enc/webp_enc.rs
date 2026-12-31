// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! WebP encoder: main entry point

use crate::dec::{B_DC_PRED, NUM_MB_SEGMENTS};
use crate::dsp::{VP8EncDspCostInit, VP8EncDspInit};
use crate::enc::{
    vp8_default_probas, vp8_enc_analyze, vp8_enc_delete_alpha, vp8_enc_finish_alpha,
    vp8_enc_free_bit_writers, vp8_enc_init_alpha, vp8_enc_loop, vp8_enc_start_alpha,
    vp8_enc_token_loop, vp8_enc_write, vp8_tbuffer_clear, vp8_tbuffer_init, vp8l_encode_image,
    webp_validate_picture, DError, LFStats, ScoreT, VP8EncIterator, VP8EncProba, VP8Encoder,
    VP8MBInfo, VP8ModeScore, VP8RDLevel, VP8SegmentInfo, WebPCleanupTransparentArea,
    WebPPictureARGBToYUVADithered, WebPPictureSharpARGBToYUVA, WebPPictureYUVAToARGB,
    WebPReplaceTransparentPixels, WebPValidateConfig, ENC_MAJ_VERSION, ENC_MIN_VERSION,
    ENC_REV_VERSION, ERROR_DIFFUSION_QUALITY,
};
use crate::utils::{webp_align, webp_safe_free, webp_safe_malloc, WEBP_ALIGN_CST};
use crate::webp::encode::{
    WebPAuxStats, WebPConfig, WebPEncCSP, WebPEncodingError, WebPPicture, WEBP_MAX_DIMENSION,
};
use libc::{c_double, c_float, c_int, c_void};
use std::mem::size_of;
use std::ptr;

//------------------------------------------------------------------------------

/// Return the encoder's version number, packed in hexadecimal using 8bits for
/// each of major/minor/revision. E.g: v2.5.7 is 0x020507.
#[unsafe(export_name = prefix!(WebPGetEncoderVersion))]
pub unsafe extern "C" fn WebPGetEncoderVersion() -> c_int {
    ((ENC_MAJ_VERSION << 16) | (ENC_MIN_VERSION << 8) | ENC_REV_VERSION) as c_int
}

//------------------------------------------------------------------------------
// VP8Encoder
//------------------------------------------------------------------------------

fn reset_segment_header(enc: &mut VP8Encoder) {
    let hdr = &mut enc.segment_hdr;
    hdr.num_segments = unsafe { (*enc.config).segments };
    hdr.update_map = (hdr.num_segments > 1) as c_int;
    hdr.size = 0;
}

fn reset_filter_header(enc: &mut VP8Encoder) {
    let hdr = &mut enc.filter_hdr;
    hdr.simple = 1;
    hdr.level = 0;
    hdr.sharpness = 0;
    hdr.i4x4_lf_delta = 0;
}

fn reset_boundary_predictions(enc: &mut VP8Encoder) {
    unsafe {
        // init boundary values once for all
        // Note: actually, initializing the 'preds[]' is only needed for intra4.
        let top = enc.preds.offset(-enc.preds_w as isize);
        let left = enc.preds.sub(1);
        for i in -1..(4 * enc.mb_w) {
            *top.offset(i as isize) = B_DC_PRED as u8;
        }
        for i in 0..(4 * enc.mb_h) {
            *left.offset(i as isize * enc.preds_w as isize) = B_DC_PRED as u8;
        }
        *enc.nz.sub(1) = 0; // constant
    }
}

// Mapping from config->method to coding tools used.
//-------------------+---+---+---+---+---+---+---+
//   Method          | 0 | 1 | 2 | 3 |(4)| 5 | 6 |
//-------------------+---+---+---+---+---+---+---+
// fast probe        | x |   |   | x |   |   |   |
//-------------------+---+---+---+---+---+---+---+
// dynamic proba     | ~ | x | x | x | x | x | x |
//-------------------+---+---+---+---+---+---+---+
// fast mode analysis|[x]|[x]|   |   | x | x | x |
//-------------------+---+---+---+---+---+---+---+
// basic rd-opt      |   |   |   | x | x | x | x |
//-------------------+---+---+---+---+---+---+---+
// disto-refine i4/16| x | x | x |   |   |   |   |
//-------------------+---+---+---+---+---+---+---+
// disto-refine uv   |   | x | x |   |   |   |   |
//-------------------+---+---+---+---+---+---+---+
// rd-opt i4/16      |   |   | ~ | x | x | x | x |
//-------------------+---+---+---+---+---+---+---+
// token buffer (opt)|   |   |   | x | x | x | x |
//-------------------+---+---+---+---+---+---+---+
// Trellis           |   |   |   |   |   | x |Ful|
//-------------------+---+---+---+---+---+---+---+
// full-SNS          |   |   |   |   | x | x | x |
//-------------------+---+---+---+---+---+---+---+

fn map_config_to_tools(enc: &mut VP8Encoder) {
    let config = unsafe { &*enc.config };
    let method = config.method;
    let limit = 100 - config.partition_limit;
    enc.method = method;
    enc.rd_opt_level = if method >= 6 {
        VP8RDLevel::RdOptTrellisAll
    } else if method >= 5 {
        VP8RDLevel::RdOptTrellis
    } else if method >= 3 {
        VP8RDLevel::RdOptBasic
    } else {
        VP8RDLevel::RdOptNone
    };
    enc.max_i4_header_bits = 256 * 16 * 16 *                 // upper bound: up to 16bit per 4x4 block
      (limit * limit)
        / (100 * 100); // ... modulated with a quadratic curve.

    // partition0 = 512k max.
    enc.mb_header_limit =
        (256 * 510 * 8 * 1024 / (enc.mb_w as ScoreT * enc.mb_h as ScoreT)) as c_int;

    enc.thread_level = config.thread_level;

    enc.do_search = (config.target_size > 0 || config.target_psnr > 0.) as c_int;
    if config.low_memory == 0 {
        if cfg!(not(feature = "webp_disable_token_buffer")) {
            enc.use_tokens = (enc.rd_opt_level >= VP8RDLevel::RdOptBasic) as c_int;
            // need rd stats
        }
        if enc.use_tokens != 0 {
            enc.num_parts = 1; // doesn't work with multi-partition
        }
    }
}

// Memory scaling with dimensions:
//  memory (bytes) ~= 2.25 * w + 0.0625 * w * h
//
// Typical memory footprint (614x440 picture)
//              encoder: 22111
//                 info: 4368
//                preds: 17741
//          top samples: 1263
//             non-zero: 175
//             lf-stats: 0
//                total: 45658
// Transient object sizes:
//       VP8EncIterator: 3360
//         VP8ModeScore: 872
//       VP8SegmentInfo: 732
//          VP8EncProba: 18352
//              LFStats: 2048
// Picture size (yuv): 419328

#[must_use]
unsafe fn init_vp8_encoder(config: &WebPConfig, picture: &mut WebPPicture) -> *mut VP8Encoder {
    unsafe {
        let use_filter = ((config.filter_strength > 0) || (config.autofilter > 0)) as c_int;
        let mb_w = (picture.width + 15) >> 4;
        let mb_h = (picture.height + 15) >> 4;
        let preds_w = 4 * mb_w + 1;
        let preds_h = 4 * mb_h + 1;
        let preds_size = preds_w as usize * preds_h as usize * size_of::<u8>();
        let top_stride = mb_w * 16;
        let nz_size = (mb_w as usize + 1) * size_of::<u32>() + WEBP_ALIGN_CST;
        let info_size = mb_w as usize * mb_h as usize * size_of::<VP8MBInfo>();
        let samples_size = 2 * top_stride as usize * size_of::<u8>()   // top-luma/u/v
          + WEBP_ALIGN_CST; // align all
        let lf_stats_size =
            if config.autofilter != 0 { size_of::<LFStats>() + WEBP_ALIGN_CST } else { 0 };
        let top_derr_size =
            if (config.quality <= ERROR_DIFFUSION_QUALITY as c_float || config.pass > 1) {
                mb_w as usize * size_of::<DError>()
            } else {
                0
            };
        let size = size_of::<VP8Encoder>() as u64           // main struct
                          + WEBP_ALIGN_CST as u64           // cache alignment
                          + info_size as u64                // modes info
                          + preds_size as u64               // prediction modes
                          + samples_size as u64             // top/left samples
                          + top_derr_size as u64            // top diffusion error
                          + nz_size as u64                  // coeff context bits
                          + lf_stats_size as u64; // autofilter stats

        if cfg!(feature = "print_mem_info") {
            println!("===================================");
            println!("Memory used:");
            println!("             encoder: {}", size_of::<VP8Encoder>() + WEBP_ALIGN_CST);
            println!("                info: {}", info_size);
            println!("               preds: {}", preds_size);
            println!("         top samples: {}", samples_size);
            println!("       top diffusion: {}", top_derr_size);
            println!("            non-zero: {}", nz_size);
            println!("            lf-stats: {}", lf_stats_size);
            println!("               total: {}", size);
            println!("Transient object sizes:");
            println!("      VP8EncIterator: {}", size_of::<VP8EncIterator>());
            println!("        VP8ModeScore: {}", size_of::<VP8ModeScore>());
            println!("      VP8SegmentInfo: {}", size_of::<VP8SegmentInfo>());
            println!("         VP8EncProba: {}", size_of::<VP8EncProba>());
            println!("             LFStats: {}", size_of::<LFStats>());
            println!(
                "Picture size (yuv): {}",
                mb_w as usize * mb_h as usize * 384 * size_of::<u8>()
            );
            println!("===================================");
        }
        let mut mem = webp_safe_malloc(size, size_of::<u8>()) as *mut u8;
        if mem.is_null() {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorOutOfMemory);
            return ptr::null_mut();
        }
        let enc = mem as *mut VP8Encoder;
        mem = webp_align(mem.add(size_of::<VP8Encoder>()));
        // SAFETY: `enc` points to the start of the `webp_safe_malloc` allocation (checked non-null
        // above), which is at least `size_of::<VP8Encoder>()` bytes and malloc-aligned.
        ptr::write(enc, VP8Encoder::default());
        (*enc).num_parts = 1 << config.partitions;
        (*enc).mb_w = mb_w;
        (*enc).mb_h = mb_h;
        (*enc).preds_w = preds_w;
        (*enc).mb_info = mem as *mut VP8MBInfo;
        mem = mem.add(info_size as usize);
        (*enc).preds = mem.add(1).offset((*enc).preds_w as isize);
        mem = mem.add(preds_size as usize);
        (*enc).nz = (webp_align(mem) as *mut u32).add(1);
        mem = mem.add(nz_size as usize);
        (*enc).lf_stats =
            if lf_stats_size != 0 { webp_align(mem) as *mut LFStats } else { ptr::null_mut() };
        mem = mem.add(lf_stats_size);

        // top samples (all 16-aligned)
        mem = webp_align(mem) as *mut u8;
        (*enc).y_top = mem;
        (*enc).uv_top = (*enc).y_top.offset(top_stride as isize);
        mem = mem.add(2 * top_stride as usize);
        (*enc).top_derr = if top_derr_size != 0 { mem as *mut DError } else { ptr::null_mut() };
        mem = mem.add(top_derr_size as usize);
        debug_assert!(mem <= (enc as *mut u8).add(size as usize));

        (*enc).config = config;
        (*enc).profile =
            if use_filter != 0 { (if config.filter_type == 1 { 0 } else { 1 }) } else { 2 };
        (*enc).pic = picture;
        (*enc).percent = 0;

        map_config_to_tools(&mut *enc);
        VP8EncDspInit();
        vp8_default_probas(enc);
        reset_segment_header(&mut *enc);
        reset_filter_header(&mut *enc);
        reset_boundary_predictions(&mut *enc);
        VP8EncDspCostInit();
        vp8_enc_init_alpha(enc);

        // lower quality means smaller output -> we modulate a little the page
        // size based on quality. This is just a crude 1rst-order prediction.
        {
            let scale = 1. as c_float + config.quality * 5. / 100.; // in [1,6]
            vp8_tbuffer_init(&mut (*enc).tokens, ((mb_w * mb_h * 4) as c_float * scale) as c_int);
        }
        enc
    }
}

/// Clears alpha state and token buffers and frees `enc`.
///
/// # Safety
///
/// `enc` must be null or a valid, exclusively owned pointer returned by `init_vp8_encoder`
/// that has not yet been freed. After this call returns, `enc` must not be used again.
#[must_use]
unsafe fn delete_vp8_encoder(enc: *mut VP8Encoder) -> c_int {
    let mut ok = 1;
    if !enc.is_null() {
        // SAFETY: `enc` is non-null and points to an initialized, exclusively owned `VP8Encoder`.
        ok = unsafe { vp8_enc_delete_alpha(enc) };
        // SAFETY: `enc` is non-null and exclusively owned; `(*enc).tokens` was initialized by
        // `init_vp8_encoder`.
        unsafe { vp8_tbuffer_clear(&raw mut (*enc).tokens) };
        webp_safe_free(enc as *mut c_void);
    }
    ok
}

//------------------------------------------------------------------------------

#[cfg(not(feature = "webp_disable_stats"))]
fn get_psnr(err: u64, size: u64) -> c_double {
    if err > 0 && size > 0 {
        10. * (255. * 255. * size as c_double / err as c_double).log10()
    } else {
        99.
    }
}

#[cfg(not(feature = "webp_disable_stats"))]
fn finalize_psnr(enc: &VP8Encoder, stats: &mut WebPAuxStats) {
    let size = enc.sse_count;
    let sse = &enc.sse;
    stats.psnr[0] = get_psnr(sse[0], size) as c_float;
    stats.psnr[1] = get_psnr(sse[1], size / 4) as c_float;
    stats.psnr[2] = get_psnr(sse[2], size / 4) as c_float;
    stats.psnr[3] = get_psnr(sse[0] + sse[1] + sse[2], size * 3 / 2) as c_float;
    stats.psnr[4] = get_psnr(sse[3], size) as c_float;
}

/// Stores final encoding statistics into `(*enc.pic).stats` (if non-null) and reports 100%
/// progress.
///
/// # Safety
///
/// - `enc.pic` must be non-null, properly aligned, non-aliasing with `enc`, readable for `stats`
///   and `progress_hook`, and writable for `error_code` (on the abort path via
///   `webp_encoding_set_error`) for the duration of this call.
/// - If `(*enc.pic).stats` is non-null, it must be properly aligned, non-aliasing with `enc` and
///   `enc.pic`, and point to an initialized, exclusively writable `WebPAuxStats`.
/// - If `(*enc.pic).progress_hook` is `Some`, invoking it via `webp_report_progress` must not
///   free, alias, or invalidate `enc`, `enc.pic`, or `enc.percent`.
#[must_use]
unsafe fn store_stats(enc: &mut VP8Encoder) -> c_int {
    #[cfg(not(feature = "webp_disable_stats"))]
    {
        // SAFETY: Caller guarantees `enc.pic` is non-null, aligned, and readable for `stats`.
        let stats = unsafe { (*enc.pic).stats };
        // SAFETY: If non-null, caller guarantees `stats` is aligned, initialized, and exclusively
        // writable as `WebPAuxStats`.
        if let Some(stats) = unsafe { stats.as_mut() } {
            for i in 0..(NUM_MB_SEGMENTS as usize) {
                stats.segment_level[i] = enc.dqm[i].fstrength;
                stats.segment_quant[i] = enc.dqm[i].quant;
                for s in 0..=2 {
                    stats.residual_bytes[s][i] = enc.residual_bytes[s][i];
                }
            }
            finalize_psnr(enc, stats);
            stats.coded_size = enc.coded_size;
            for i in 0..3 {
                stats.block_count[i] = enc.block_count[i];
            }
        }
    }
    // SAFETY: Caller guarantees `enc.pic` is readable for `progress_hook` and writable for
    // `error_code`, any `progress_hook` does not invalidate `enc`/`enc.pic`/`enc.percent`, and
    // `&mut enc.percent` is a valid aligned pointer.
    unsafe { webp_report_progress(enc.pic, 100, &mut enc.percent) } // done!
}

/// Assign an error code to a picture. Return false for convenience.
pub unsafe fn webp_encoding_set_error(pic: *const WebPPicture, error: WebPEncodingError) -> c_int {
    debug_assert!((error as c_int) < WebPEncodingError::Vp8EncErrorLast as c_int);
    debug_assert!((error as c_int) >= WebPEncodingError::Vp8EncOk as c_int);
    // The oldest error reported takes precedence over the new one.
    unsafe {
        if (*pic).error_code == WebPEncodingError::Vp8EncOk {
            (*(pic as *mut WebPPicture)).error_code = error;
        }
    }
    0
}

/// Reports encoding progress via `(*pic).progress_hook` when `percent` advances.
///
/// # Safety
///
/// - `pic` must be non-null, aligned, and valid for reads of a live `WebPPicture` (including an
///   initialized `error_code`), and writable for `(*pic).error_code` if the hook requests an
///   abort, for the duration of this call with no concurrent access from other threads.
/// - If `(*pic).progress_hook` is `Some(hook)`, the caller must ensure any hook-specific
///   preconditions on `(*pic).user_data` and `pic` hold for the duration of `hook(percent, pic)`,
///   and that `hook(percent, pic)` does not free, alias, or invalidate `pic` or `percent_store`, or
///   concurrently read/write `(*pic).error_code`.
/// - If `percent_store` is non-null, it must be aligned, initialized, and exclusively writable for
///   the duration of this call.
#[must_use]
pub unsafe fn webp_report_progress(
    pic: *const WebPPicture,
    percent: c_int,
    percent_store: *mut c_int,
) -> c_int {
    // SAFETY: Caller guarantees `percent_store` is aligned, initialized, and exclusively writable
    // when non-null for the duration of this call.
    if !percent_store.is_null() && percent != unsafe { *percent_store } {
        // SAFETY: `percent_store` was checked non-null above and is exclusively writable for this call.
        unsafe { *percent_store = percent };
        // SAFETY: Caller guarantees `pic` is a non-null, aligned, live `WebPPicture` for this call,
        // and any hook-specific preconditions on `(*pic).user_data` and `pic` hold across `hook`.
        if unsafe { (*pic).progress_hook }.is_some_and(|hook| unsafe { hook(percent, pic) } == 0) {
            // user abort requested
            // SAFETY: `pic` remains non-null, aligned, readable for initialized `error_code`, and
            // writable for `error_code` without having been invalidated by `hook` returning `0`.
            return unsafe {
                webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorUserAbort)
            };
        }
    }
    1 // ok
}
//------------------------------------------------------------------------------

/// Main encoding call, after config and picture have been initialized.
/// 'pic' must be less than 16384x16384 in dimension (cf WEBP_MAX_DIMENSION),
/// and the 'config' object must be a valid one.
/// Returns false in case of error, true otherwise.
/// In case of error, pic->error_code is updated accordingly.
/// 'pic' can hold the source samples in both YUV(A) or ARGB input, depending
/// on the value of 'pic->use_argb'. It is highly recommended to use
/// the former for lossy encoding, and the latter for lossless encoding
/// (when config.lossless is true). Automatic conversion from one format to
/// another is provided but they both incur some loss.
#[must_use]
#[unsafe(export_name = prefix!(WebPEncode))]
pub unsafe extern "C" fn WebPEncode(config: *const WebPConfig, pic: *mut WebPPicture) -> c_int {
    let mut ok = 0;
    if pic.is_null() {
        return 0;
    }

    unsafe { (*pic).error_code = WebPEncodingError::Vp8EncOk }; // all ok so far
    if config.is_null() {
        // bad params
        return unsafe {
            webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorNullParameter)
        };
    }
    if unsafe { WebPValidateConfig(config) } == 0 {
        return unsafe {
            webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorInvalidConfiguration)
        };
    }
    let config = unsafe { &*config };
    if unsafe { webp_validate_picture(pic) } == 0 {
        return 0;
    }
    if unsafe {
        (*pic).width > WEBP_MAX_DIMENSION as c_int || (*pic).height > WEBP_MAX_DIMENSION as c_int
    } {
        return unsafe { webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorBadDimension) };
    }

    if unsafe { !(*pic).stats.is_null() } {
        // SAFETY: `(*pic).stats` was checked non-null above; caller guarantees it is valid for
        // writes and properly aligned for `WebPAuxStats`.
        unsafe { ptr::write((*pic).stats, WebPAuxStats::default()) };
    }

    if config.lossless == 0 {
        if unsafe {
            (*pic).use_argb != 0 || (*pic).y.is_null() || (*pic).u.is_null() || (*pic).v.is_null()
        } {
            // Make sure we have YUVA samples.
            if config.use_sharp_yuv != 0 || (config.preprocessing & 4) != 0 {
                if unsafe { WebPPictureSharpARGBToYUVA(pic) } == 0 {
                    return 0;
                }
            } else {
                let dithering: c_float = if (config.preprocessing & 2) != 0 {
                    let x: c_float = config.quality / 100.;
                    let x2: c_float = x * x;
                    // slowly decreasing from max dithering at low quality (q->0)
                    // to 0.5 dithering amplitude at high quality (q->100)
                    1.0 + (0.5 - 1.0) * x2 * x2
                } else {
                    0.
                };
                if unsafe { WebPPictureARGBToYUVADithered(pic, WebPEncCSP::WebpYuv420, dithering) }
                    == 0
                {
                    return 0;
                }
            }
        }

        if config.exact == 0 {
            unsafe { WebPCleanupTransparentArea(pic) };
        }

        let enc = unsafe { init_vp8_encoder(config, &mut *pic) };
        if enc.is_null() {
            return 0; // pic->error is already set.
        }
        // Note: each of the tasks below account for 20% in the progress report.
        ok = unsafe { vp8_enc_analyze(enc) };

        // Analysis is done, proceed to actual coding.
        ok = (ok != 0 && unsafe { vp8_enc_start_alpha(enc) } != 0) as c_int; // possibly done in
                                                                             // parallel
        if unsafe { (*enc).use_tokens == 0 } {
            ok = (ok != 0 && unsafe { vp8_enc_loop(&mut *enc) } != 0) as c_int;
        } else {
            ok = (ok != 0 && unsafe { vp8_enc_token_loop(enc) } != 0) as c_int;
        }
        ok = (ok != 0 && unsafe { vp8_enc_finish_alpha(enc) } != 0) as c_int;

        ok = (ok != 0 && unsafe { vp8_enc_write(enc) } != 0) as c_int;
        // SAFETY: `enc` is a valid, exclusively owned `VP8Encoder` allocated by
        // `init_vp8_encoder` (distinct from `pic`); `WebPEncode`'s caller guarantees `pic`
        // (including `(*pic).stats`, if non-null, and any `(*pic).progress_hook`) satisfies
        // `store_stats`'s preconditions for the duration of `WebPEncode`.
        ok = (ok != 0 && unsafe { store_stats(&mut *enc) } != 0) as c_int;
        if ok == 0 {
            // SAFETY: `enc` is valid from `init_vp8_encoder`. `compress_alpha_job` only reads
            // `config`/`pic` and writes `sse[3]`/`alpha_data`/`alpha_data_size`, and the worker
            // thread only touches `alpha_worker`, so `num_parts`, `bw`, and `parts` are accessed
            // exclusively by this thread. Every `buf` starts null from `VP8Encoder::default()`,
            // is only set by the bit writer's own allocation, and is zeroed by
            // `vp8_bit_writer_wipe_out`, so each non-null `buf` is a distinct live allocation
            // that has not yet been freed.
            unsafe {
                let num_parts = (*enc).num_parts as usize;
                let parts = &mut *(&raw mut (*enc).parts);
                vp8_enc_free_bit_writers(&mut *(&raw mut (*enc).bw), &mut parts[..num_parts]);
            }
        }
        // SAFETY: `enc` was returned non-null by `init_vp8_encoder`, has not been freed,
        // and is not used after this call.
        ok &= unsafe { delete_vp8_encoder(enc) }; // must always be called, even if !ok
    } else {
        // Make sure we have ARGB samples.
        if unsafe {
            ((*pic).use_argb == 0 || (*pic).argb.is_null()) && WebPPictureYUVAToARGB(pic) == 0
        } {
            return 0;
        }

        if config.exact == 0 {
            unsafe { WebPReplaceTransparentPixels(pic, 0x000000) };
        }

        ok = unsafe { vp8l_encode_image(config, pic) }; // Sets pic->error in case of problem.
    }

    ok
}
