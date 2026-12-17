// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Alpha-plane compression.

use crate::dsp::{
    VP8FiltersInit, WebPDispatchAlphaToGreen, WebPFilterFunc, WebPFilterType, WebPFilters,
    WebPInitAlphaProcessing,
};
use crate::enc::{
    vp8l_encode_stream, webp_encoding_set_error, webp_report_progress, VP8Encoder,
    WebPPictureAlloc, WebPPictureFree, WebPPictureHasTransparency,
};
use crate::utils::{
    quantize_levels, try_vec_filled, vp8_bit_writer_append, vp8_bit_writer_buf,
    vp8_bit_writer_init, vp8_bit_writer_size, vp8_bit_writer_wipe_out, vp8l_bit_writer_finish,
    vp8l_bit_writer_init, vp8l_bit_writer_num_bytes, vp8l_bit_writer_wipe_out,
    webp_estimate_best_filter, webp_safe_free, VP8BitWriter, VP8LBitWriter, WebPCopyPlane,
    WebPGetWorkerInterface,
};
use crate::webp::encode::{
    webp_config_init, webp_picture_init, WebPAuxStats, WebPConfig, WebPEncodingError, WebPPicture,
};
use crate::webp::format_constants::{
    ALPHA_HEADER_LEN, ALPHA_LOSSLESS_COMPRESSION, ALPHA_NO_COMPRESSION, ALPHA_PREPROCESSED_LEVELS,
};
use libc::{c_int, c_void, size_t};
use std::mem::MaybeUninit;
use std::{mem, ptr};

// -----------------------------------------------------------------------------
/// Encodes the given alpha data via specified compression method 'method'.
/// The pre-processing (quantization) is performed if 'quality' is less than 100.
/// For such cases, the encoding is lossy. The valid range is [0, 100] for
/// 'quality' and [0, 1] for 'method':
///   'method = 0' - No compression;
///   'method = 1' - Use lossless coder on the alpha plane only
/// 'filter' values [0, 4] correspond to prediction modes none, horizontal,
/// vertical & gradient filters. The prediction mode 4 will try all the
/// prediction modes 0 to 3 and pick the best one.
/// 'effort_level': specifies how much effort must be spent to try and reduce
///  the compressed output size. In range 0 (quick) to 6 (slow).
///
/// 'output' corresponds to the buffer containing compressed alpha data.
///          This buffer is allocated by this method and caller should call
///          webp_safe_free(*output) when done.
/// 'output_size' corresponds to size of this compressed alpha buffer.
///
/// Returns true on successfully encoding the alpha and
///         false if either:
///           invalid quality or method, or
///           memory allocation for the compressed data fails.
#[must_use]
unsafe fn encode_lossless(
    data: *const u8,
    width: c_int,
    height: c_int,
    effort_level: c_int, // in [0..6] range
    use_quality_100: bool,
    bw: *mut VP8LBitWriter,
    stats: *mut WebPAuxStats,
) -> bool {
    unsafe {
        let mut ok = false;
        let mut config = MaybeUninit::<WebPConfig>::uninit();
        let mut picture = MaybeUninit::<WebPPicture>::uninit();

        // Both are ABI version checks: do them before allocating.
        if webp_picture_init(picture.as_mut_ptr()) == 0
            || webp_config_init(config.as_mut_ptr()) == 0
        {
            return false;
        }
        let mut picture = picture.assume_init();
        let mut config = config.assume_init();
        picture.width = width;
        picture.height = height;
        picture.use_argb = 1;
        picture.stats = stats;
        if WebPPictureAlloc(&mut picture) == 0 {
            return false;
        }

        // Transfer the alpha values to the green channel.
        WebPDispatchAlphaToGreen.expect("WebPDispatchAlphaToGreen must be set")(
            data,
            width,
            picture.width,
            picture.height,
            picture.argb,
            picture.argb_stride,
        );

        config.lossless = 1;
        // Enable exact, or it would alter RGB values of transparent alpha, which is
        // normally OK but not here since we are not encoding the input image but  an
        // internal encoding-related image containing necessary exact information in
        // RGB channels.
        config.exact = 1;
        config.method = effort_level; // impact is very small

        // Set a low default quality for encoding alpha. Ensure that Alpha quality at
        // lower methods (3 and below) is less than the threshold for triggering
        // costly 'BackwardReferencesTraceBackwards'.
        // If the alpha quality is set to 100 and the method to 6, allow for a high
        // lossless quality to trigger the cruncher.
        config.quality =
            if use_quality_100 && effort_level == 6 { 100. } else { 8. * effort_level as f32 };
        debug_assert!(config.quality >= 0. && config.quality <= 100.);

        // SAFETY: `config` and `picture` are live, initialized locals (`&raw mut picture`
        // preserves exclusive write provenance for `picture.error_code` with no overlapping
        // `&picture` borrow); `picture.progress_hook` is `None` (from `webp_picture_init`),
        // `picture.stats` is the caller-supplied `stats` pointer (null or exclusively valid
        // `WebPAuxStats`), and `bw` is a valid, exclusively accessible `VP8LBitWriter`.
        ok = vp8l_encode_stream(&config, (&raw mut picture).cast_const(), bw) != 0;
        WebPPictureFree(&mut picture);
        ok = ok && ((*bw).error == 0);
        if !ok {
            vp8l_bit_writer_wipe_out(bw);
            return false;
        }
        true
    }
}

// -----------------------------------------------------------------------------

/// Small struct to hold the result of a filter mode compression attempt.
#[derive(Default)]
struct FilterTrial {
    score: size_t,
    bw: VP8BitWriter,
    stats: WebPAuxStats,
}

/// This function always returns an initialized 'bw' object, even upon error.
#[must_use]
unsafe fn encode_alpha_internal(
    data: *const u8,
    width: c_int,
    height: c_int,
    mut method: c_int,
    filter: WebPFilterType,
    reduce_levels: bool,
    effort_level: c_int, // in [0..6] range
    tmp_alpha: *mut u8,
    result: &mut FilterTrial,
) -> bool {
    let mut ok = false;
    let mut header: u8 = 0;
    let data_size = width as size_t * height as size_t;
    let mut output: *const u8 = ptr::null();
    let mut output_size: size_t = 0;
    let mut tmp_bw = VP8LBitWriter::default();

    debug_assert!(data_size as u64 == width as u64 * height as u64); // as per spec
    debug_assert!(filter as c_int >= 0 && filter < WebPFilterType::Last);
    debug_assert!(method >= ALPHA_NO_COMPRESSION);
    debug_assert!(method <= ALPHA_LOSSLESS_COMPRESSION);
    debug_assert!(size_of_val(&header) == ALPHA_HEADER_LEN);

    let filter_func = unsafe { WebPFilters[filter as usize] };
    let alpha_src = if filter_func.is_some() {
        unsafe {
            filter_func.expect("filter_func must be set")(data, width, height, width, tmp_alpha);
        }
        tmp_alpha
    } else {
        data
    };

    if method != ALPHA_NO_COMPRESSION {
        ok = unsafe { vp8l_bit_writer_init(&mut tmp_bw, data_size >> 3) } != 0;
        ok = ok
            && unsafe {
                encode_lossless(
                    alpha_src,
                    width,
                    height,
                    effort_level,
                    !reduce_levels,
                    &mut tmp_bw,
                    &mut result.stats,
                )
            };

        if ok {
            output = unsafe { vp8l_bit_writer_finish(&mut tmp_bw) };
            if tmp_bw.error != 0 {
                unsafe {
                    vp8l_bit_writer_wipe_out(&mut tmp_bw);
                }
                result.bw = VP8BitWriter::default();
                return false;
            }
            output_size = unsafe { vp8l_bit_writer_num_bytes(&tmp_bw) };
            if output_size > data_size {
                // compressed size is larger than source! Revert to uncompressed mode.
                method = ALPHA_NO_COMPRESSION;
                unsafe {
                    vp8l_bit_writer_wipe_out(&mut tmp_bw);
                }
            }
        } else {
            unsafe {
                vp8l_bit_writer_wipe_out(&mut tmp_bw);
            }
            result.bw = VP8BitWriter::default();
            return false;
        }
    }

    if method == ALPHA_NO_COMPRESSION {
        output = alpha_src;
        output_size = data_size;
        ok = true;
    }

    // Emit final result.
    header = (method as u8) | ((filter as u8) << 2);
    if reduce_levels {
        header |= (ALPHA_PREPROCESSED_LEVELS << 4) as u8;
    }

    if unsafe { vp8_bit_writer_init(&mut result.bw, ALPHA_HEADER_LEN + output_size) } == 0 {
        ok = false;
    }
    unsafe {
        ok = ok && vp8_bit_writer_append(&mut result.bw, &header, ALPHA_HEADER_LEN) != 0;
        ok = ok && vp8_bit_writer_append(&mut result.bw, output, output_size) != 0;
    }

    if method != ALPHA_NO_COMPRESSION {
        unsafe {
            vp8l_bit_writer_wipe_out(&mut tmp_bw);
        }
    }
    ok = ok && (result.bw.error == 0);
    result.score = unsafe { vp8_bit_writer_size(&result.bw) };
    ok
}

fn get_num_colors(data: *const u8, width: c_int, height: c_int, stride: c_int) -> c_int {
    let mut colors = 0;
    let mut color = [0u8; 256];

    for j in 0..height {
        let p = unsafe { data.offset(j as isize * stride as isize) };
        for i in 0..width {
            color[unsafe { *p.offset(i as isize) } as usize] = 1;
        }
    }
    for j in 0..256 {
        if color[j] > 0 {
            colors += 1;
        }
    }
    colors
}

const FILTER_TRY_NONE: u32 = 1 << (WebPFilterType::None as u32);
const FILTER_TRY_ALL: u32 = (1 << (WebPFilterType::Last as u32)) - 1;

/// Given the input 'filter' option, return an OR'd bit-set of filters to try.
fn get_filter_map(
    alpha: *const u8,
    width: c_int,
    height: c_int,
    mut filter: WebPFilterType,
    effort_level: c_int,
) -> u32 {
    let mut bit_map = 0u32;
    if filter == WebPFilterType::Fast {
        // Quick estimate of the best candidate.
        let try_filter_none = (effort_level > 3);
        let min_colors_for_filter_none = 16;
        let max_colors_for_filter_none = 192;
        let num_colors = get_num_colors(alpha, width, height, width);
        // For low number of colors, NONE yields better compression.
        filter = if num_colors <= min_colors_for_filter_none {
            WebPFilterType::None
        } else {
            unsafe { webp_estimate_best_filter(alpha, width, height) }
        };
        bit_map |= 1 << (filter as u32);
        // For large number of colors, try FILTER_NONE in addition to the best
        // filter as well.
        if try_filter_none || num_colors > max_colors_for_filter_none {
            bit_map |= FILTER_TRY_NONE;
        }
    } else if filter == WebPFilterType::None {
        bit_map = FILTER_TRY_NONE;
    } else {
        // WebPFilterType::Best -> try all
        bit_map = FILTER_TRY_ALL;
    }
    bit_map
}

fn init_filter_trial(score: &mut FilterTrial) {
    score.score = !0u32 as size_t;
    // SAFETY: `score.bw` is a valid, exclusively borrowed `VP8BitWriter`.
    unsafe {
        let _ = vp8_bit_writer_init(&mut score.bw, 0);
    }
}

#[must_use]
unsafe fn apply_filters_and_encode(
    alpha: *const u8,
    width: c_int,
    height: c_int,
    data_size: size_t,
    method: c_int,
    filter: WebPFilterType,
    reduce_levels: bool,
    effort_level: c_int,
    output: *mut *mut u8,
    output_size: *mut size_t,
    stats: *mut WebPAuxStats,
) -> bool {
    unsafe {
        let mut ok = true;
        let mut best = FilterTrial::default();
        let mut try_map = get_filter_map(alpha, width, height, filter, effort_level);
        init_filter_trial(&mut best);

        if try_map != FILTER_TRY_NONE {
            let Some(mut filtered_alpha) = try_vec_filled(data_size, 0) else {
                return false;
            };

            let mut filter = WebPFilterType::None;
            while ok && try_map != 0 {
                if (try_map & 1) != 0 {
                    let mut trial = FilterTrial::default();
                    ok = encode_alpha_internal(
                        alpha,
                        width,
                        height,
                        method,
                        filter,
                        reduce_levels,
                        effort_level,
                        filtered_alpha.as_mut_ptr(),
                        &mut trial,
                    );
                    if ok && trial.score < best.score {
                        vp8_bit_writer_wipe_out(&mut best.bw);
                        best = trial;
                    } else {
                        vp8_bit_writer_wipe_out(&mut trial.bw);
                    }
                }

                filter = mem::transmute(filter as c_int + 1);
                try_map >>= 1
            }
        } else {
            ok = encode_alpha_internal(
                alpha,
                width,
                height,
                method,
                WebPFilterType::None,
                reduce_levels,
                effort_level,
                ptr::null_mut(),
                &mut best,
            );
        }
        if ok {
            if cfg!(not(feature = "webp_disable_stats")) {
                if !stats.is_null() {
                    (*stats).lossless_features = best.stats.lossless_features;
                    (*stats).histogram_bits = best.stats.histogram_bits;
                    (*stats).transform_bits = best.stats.transform_bits;
                    (*stats).cross_color_transform_bits = best.stats.cross_color_transform_bits;
                    (*stats).cache_bits = best.stats.cache_bits;
                    (*stats).palette_size = best.stats.palette_size;
                    (*stats).lossless_size = best.stats.lossless_size;
                    (*stats).lossless_hdr_size = best.stats.lossless_hdr_size;
                    (*stats).lossless_data_size = best.stats.lossless_data_size;
                }
            }
            *output_size = vp8_bit_writer_size(&best.bw);
            *output = vp8_bit_writer_buf(&best.bw);
        } else {
            vp8_bit_writer_wipe_out(&mut best.bw);
        }
        ok
    }
}

#[must_use]
unsafe fn encode_alpha(
    enc: *mut VP8Encoder,
    quality: c_int,
    method: c_int,
    mut filter: WebPFilterType,
    effort_level: c_int,
    output: *mut *mut u8,
    output_size: *mut size_t,
) -> bool {
    unsafe {
        let pic = (*enc).pic;
        let width = (*pic).width;
        let height = (*pic).height;

        let data_size = width as size_t * height as size_t;
        let mut sse = 0u64;
        let mut ok = true;
        let reduce_levels = quality < 100;

        // quick correctness checks
        debug_assert!(data_size as u64 == width as u64 * height as u64); // as per spec
        debug_assert!(!enc.is_null() && !pic.is_null() && !(*pic).a.is_null());
        debug_assert!(!output.is_null() && !output_size.is_null());
        debug_assert!(width > 0 && height > 0);
        debug_assert!((*pic).a_stride >= width);
        debug_assert!(filter >= WebPFilterType::None && filter <= WebPFilterType::Fast);

        if quality < 0 || quality > 100 {
            return webp_encoding_set_error(
                pic,
                WebPEncodingError::Vp8EncErrorInvalidConfiguration,
            ) != 0;
        }

        if method < ALPHA_NO_COMPRESSION || method > ALPHA_LOSSLESS_COMPRESSION {
            return webp_encoding_set_error(
                pic,
                WebPEncodingError::Vp8EncErrorInvalidConfiguration,
            ) != 0;
        }

        if method == ALPHA_NO_COMPRESSION {
            // Don't filter, as filtering will make no impact on compressed size.
            filter = WebPFilterType::None;
        }

        let Some(mut quant_alpha) = try_vec_filled(data_size, 0) else {
            return webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory) != 0;
        };

        // Extract alpha data (width x height) from raw_data (stride x height).
        WebPCopyPlane((*pic).a, (*pic).a_stride, quant_alpha.as_mut_ptr(), width, width, height);

        if reduce_levels {
            // No Quantization required for 'quality = 100'.
            // 16 alpha levels gives quite a low MSE w.r.t original alpha plane hence
            // mapped to moderate quality 70. Hence Quality:[0, 70] -> Levels:[2, 16]
            // and Quality:]70, 100] -> Levels:]16, 256].
            let alpha_levels =
                if quality <= 70 { 2 + quality / 5 } else { 16 + (quality - 70) * 8 };
            ok = quantize_levels(quant_alpha.as_mut_ptr(), width, height, alpha_levels, &mut sse)
                != 0;
        }

        if ok {
            VP8FiltersInit();
            ok = apply_filters_and_encode(
                quant_alpha.as_ptr(),
                width,
                height,
                data_size,
                method,
                filter,
                reduce_levels,
                effort_level,
                output,
                output_size,
                (*pic).stats,
            );
            if cfg!(not(feature = "webp_disable_stats")) {
                if !(*pic).stats.is_null() {
                    // need stats?
                    (*enc).sse[3] = sse;
                }
            }
        }
        if !ok {
            webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory);
            // imprecise
        }

        ok
    }
}

//------------------------------------------------------------------------------
// Main calls

#[must_use]
unsafe extern "C" fn compress_alpha_job(arg1: *mut c_void, unused: *mut c_void) -> c_int {
    unsafe {
        let mut enc = arg1 as *mut VP8Encoder;
        let config = (*enc).config;
        let mut alpha_data: *mut u8 = ptr::null_mut();
        let mut alpha_size = 0;
        let effort_level = (*config).method; // maps to [0..6]
        let filter = if (*config).alpha_filtering == 0 {
            WebPFilterType::None
        } else if (*config).alpha_filtering == 1 {
            WebPFilterType::Fast
        } else {
            WebPFilterType::Best
        };
        if !encode_alpha(
            enc,
            (*config).alpha_quality,
            (*config).alpha_compression,
            filter,
            effort_level,
            &mut alpha_data,
            &mut alpha_size,
        ) {
            return 0;
        }
        if alpha_size != alpha_size as u32 as size_t {
            // Soundness check.
            webp_safe_free(alpha_data as *mut c_void);
            return webp_encoding_set_error((*enc).pic, WebPEncodingError::Vp8EncErrorFileTooBig);
        }
        (*enc).alpha_data_size = alpha_size as u32;
        (*enc).alpha_data = alpha_data;
        1
    }
}

/// initialize alpha compression
pub unsafe fn vp8_enc_init_alpha(enc: *mut VP8Encoder) {
    unsafe {
        WebPInitAlphaProcessing();
        (*enc).has_alpha = WebPPictureHasTransparency((*enc).pic);
        (*enc).alpha_data = ptr::null_mut();
        (*enc).alpha_data_size = 0;
        if (*enc).thread_level > 0 {
            let worker = &mut (*enc).alpha_worker;
            (*WebPGetWorkerInterface()).init.expect("init must be set")(worker);
            (*worker).data1 = enc as *mut c_void;
            (*worker).data2 = ptr::null_mut();
            (*worker).hook = Some(compress_alpha_job);
        }
    }
}

/// start alpha coding process
#[must_use]
pub unsafe fn vp8_enc_start_alpha(enc: *mut VP8Encoder) -> c_int {
    unsafe {
        if (*enc).has_alpha != 0 {
            if (*enc).thread_level > 0 {
                let worker = &mut (*enc).alpha_worker;
                // Makes sure worker is good to go.
                if (*WebPGetWorkerInterface()).reset.expect("reset must be set")(worker) == 0 {
                    return webp_encoding_set_error(
                        (*enc).pic,
                        WebPEncodingError::Vp8EncErrorOutOfMemory,
                    );
                }
                (*WebPGetWorkerInterface()).launch.expect("launch must be set")(worker);
                return 1;
            } else {
                // Just do the job right away.
                return compress_alpha_job(enc as *mut c_void, ptr::null_mut());
            }
        }
        1
    }
}

/// finalize compressed data
#[must_use]
pub unsafe fn vp8_enc_finish_alpha(enc: *mut VP8Encoder) -> c_int {
    unsafe {
        if (*enc).has_alpha != 0 {
            if (*enc).thread_level > 0 {
                let worker = &mut (*enc).alpha_worker;
                if (*WebPGetWorkerInterface()).sync.expect("sync must be set")(worker) == 0 {
                    return 0; // error
                }
            }
        }
        webp_report_progress((*enc).pic, (*enc).percent + 20, &mut (*enc).percent)
    }
}

/// delete compressed data
#[must_use]
pub unsafe fn vp8_enc_delete_alpha(enc: *mut VP8Encoder) -> c_int {
    unsafe {
        let mut ok = 1;
        if (*enc).thread_level > 0 {
            let worker = &mut (*enc).alpha_worker;
            // finish anything left in flight
            ok = (*WebPGetWorkerInterface()).sync.expect("sync must be set")(worker);
            // still need to end the worker, even if !ok
            (*WebPGetWorkerInterface()).end.expect("end must be set")(worker);
        }
        webp_safe_free((*enc).alpha_data as *mut c_void);
        (*enc).alpha_data = ptr::null_mut();
        (*enc).alpha_data_size = 0;
        (*enc).has_alpha = 0;
        ok
    }
}
