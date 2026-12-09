// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//!  AnimDecoder implementation.

use super::WebPDemuxer;
use crate::dec::WebPDecode;
use crate::demux::WebPDemuxDelete;
use crate::demux::WebPDemuxGetFrame;
use crate::demux::WebPDemuxGetI;
use crate::demux::WebPDemuxReleaseIterator;
use crate::utils::check_size_overflow;
use crate::utils::webp_safe_calloc;
use crate::utils::webp_safe_free;
use crate::webp::decode::webp_get_features;
use crate::webp::decode::webp_init_decoder_config;
use crate::webp::decode::VP8StatusCode;
use crate::webp::decode::WebPBitstreamFeatures;
use crate::webp::decode::WebPDecoderConfig;
use crate::webp::decode::WebpCspMode;
use crate::webp::demux::webp_demux;
use crate::webp::demux::WebPAnimDecoderOptions;
use crate::webp::demux::WebPAnimInfo;
use crate::webp::demux::WebPFormatFeature;
use crate::webp::demux::WebPIterator;
use crate::webp::demux::WEBP_DEMUX_ABI_VERSION;
use crate::webp::mux_types::WebPData;
use crate::webp::mux_types::WebPMuxAnimBlend;
use crate::webp::mux_types::WebPMuxAnimDispose;
use crate::webp::types::webp_abi_is_incompatible;
use libc::c_int;
use libc::c_ulong;
use libc::c_ulonglong;
use std::mem;
use std::ptr;
use std::slice;

const NUM_CHANNELS: u32 = 4;

/// Channel extraction from a uint32_t representation of a uint8_t RGBA/BGRA buffer.
fn channel_shift(i: c_int) -> c_int {
    cfg_select! {
        target_endian = "big" => 24 - i * 8,
        _ => i * 8,
    }
}

pub type BlendRowFunc = unsafe fn(*mut u32, *const u32, c_int);

#[repr(C)]
pub struct WebPAnimDecoder {
    /// Demuxer created from given WebP bitstream.
    pub demux: *mut WebPDemuxer,
    /// Decoder config.
    pub config: WebPDecoderConfig,
    /// Pointer to the chose blend row function.
    pub blend_func: BlendRowFunc, /* Note: we use a pointer to a function blending multiple
                                   * pixels at a time to */
    // allow possible inlining of per-pixel blending function.
    /// Global info about the animation.
    pub info: WebPAnimInfo,
    /// Current canvas (not disposed).
    pub curr_frame: *mut u8,
    /// Previous canvas (properly disposed).
    pub prev_frame_disposed: *mut u8,
    /// Previous frame timestamp (milliseconds).
    pub prev_frame_timestamp: c_int,
    /// Iterator object for previous frame.
    pub prev_iter: WebPIterator,
    /// True if previous frame was a keyframe.
    pub prev_frame_was_keyframe: c_int,
    /// Index of the next frame to be decoded (starting from 1).
    pub next_frame: c_int,
}

fn default_decoder_options(dec_options: &mut WebPAnimDecoderOptions) {
    dec_options.color_mode = WebpCspMode::MODE_RGBA;
    dec_options.use_threads = 0;
}

/// Should always be called to initialize a fresh WebPAnimDecoderOptions
/// structure before modification. Returns 0 in case of version mismatch.
/// WebPAnimDecoderOptionsInit() must have succeeded before using the
/// 'dec_options' object.
///
/// Internal, version-checked, entry point.
///
/// # Safety
///
/// The caller must ensure that `dec_options` is either null or points to a
/// properly aligned, live allocation valid for writes of
/// `size_of::<WebPAnimDecoderOptions>()` bytes with no concurrent accesses or
/// aliasing references for the duration of this call.
#[unsafe(export_name = prefix!(WebPAnimDecoderOptionsInitInternal))]
pub unsafe extern "C" fn WebPAnimDecoderOptionsInitInternal(
    dec_options: *mut WebPAnimDecoderOptions,
    abi_version: c_int,
) -> c_int {
    // SAFETY: Caller upholds the same alignment, write-validity, and exclusivity
    // preconditions on `dec_options` required by `webp_anim_decoder_options_init_internal`.
    unsafe { webp_anim_decoder_options_init_internal(dec_options, abi_version) as c_int }
}

/// # Safety
///
/// The caller must ensure that `dec_options` is either null or points to a
/// properly aligned, live allocation valid for writes of
/// `size_of::<WebPAnimDecoderOptions>()` bytes with no concurrent accesses or
/// aliasing references for the duration of this call.
pub unsafe fn webp_anim_decoder_options_init_internal(
    dec_options: *mut WebPAnimDecoderOptions,
    abi_version: c_int,
) -> bool {
    if dec_options.is_null() || webp_abi_is_incompatible(abi_version, WEBP_DEMUX_ABI_VERSION) {
        return false;
    }
    // SAFETY: `dec_options` is non-null (checked above) and, per the `# Safety` contract,
    // is properly aligned (`align_of::<WebPAnimDecoderOptions>() == 4`), valid for writes
    // of `size_of::<WebPAnimDecoderOptions>()` bytes, and exclusively accessed (no aliasing
    // references or concurrent accesses) for this call. Zero-initializing writes valid bit
    // patterns to all fields (`WebpCspMode::MODE_RGB == 0`, integer `use_threads` and `pad`)
    // before forming `&mut WebPAnimDecoderOptions`.
    let dec_options = unsafe {
        ptr::write_bytes(dec_options, 0, 1);
        &mut *dec_options
    };
    default_decoder_options(dec_options);
    true
}

#[must_use]
fn apply_decoder_options(
    dec_options: Option<&WebPAnimDecoderOptions>,
    dec: &mut WebPAnimDecoder,
) -> bool {
    let (mode, use_threads) = match dec_options {
        Some(opts) => (opts.color_mode, opts.use_threads),
        None => (WebpCspMode::MODE_RGBA, 0),
    };
    match mode {
        WebpCspMode::MODE_RGBA | WebpCspMode::MODE_BGRA => {
            dec.blend_func = blend_pixel_row_non_premult;
        }
        WebpCspMode::MODE_rgbA | WebpCspMode::MODE_bgrA => {
            dec.blend_func = blend_pixel_row_premult;
        }
        _ => return false,
    }
    if webp_init_decoder_config(&mut dec.config) == 0 {
        return false;
    }
    dec.config.output.colorspace = mode;
    dec.config.output.is_external_memory = 1;
    dec.config.options.use_threads = use_threads;
    // Note: config->output.u.RGBA is set at the time of decoding each frame.
    true
}

/// Creates and initializes a WebPAnimDecoder object.
/// Parameters:
///   webp_data - (in) WebP bitstream. This should remain unchanged during the
///                    lifetime of the output WebPAnimDecoder object.
///   dec_options - (in) decoding options. Can be passed NULL to choose
///                      reasonable defaults (in particular, color mode MODE_RGBA
///                      will be picked).
/// Returns:
///   A pointer to the newly created WebPAnimDecoder object, or NULL in case of
///   parsing error, invalid option or memory error.
///
/// Internal, version-checked, entry point.
///
/// # Safety
///
/// The caller must ensure that:
/// - `webp_data` is either null or points to a properly aligned, initialized `WebPData`
///   dereferenceable for `size_of::<WebPData>()` bytes whose `bytes` pointer is valid for
///   reads of `size` bytes (or `size == 0`) and remains unmutated for the lifetime of the
///   returned `WebPAnimDecoder` (and for the duration of this call if null is returned).
/// - `dec_options` is either null or points to a properly aligned, initialized
///   `WebPAnimDecoderOptions` dereferenceable for `size_of::<WebPAnimDecoderOptions>()`
///   bytes that is not mutated through any alias for the duration of this call.
#[unsafe(export_name = prefix!(WebPAnimDecoderNewInternal))]
pub unsafe extern "C" fn WebPAnimDecoderNewInternal(
    webp_data: *const WebPData,
    dec_options: *const WebPAnimDecoderOptions,
    abi_version: c_int,
) -> *mut WebPAnimDecoder {
    // SAFETY: Caller upholds the identical `webp_data` and `dec_options` preconditions
    // required by `webp_anim_decoder_new_internal`.
    unsafe { webp_anim_decoder_new_internal(webp_data, dec_options, abi_version) }
}

/// # Safety
///
/// The caller must ensure that:
/// - `webp_data` is either null or points to a properly aligned, initialized `WebPData`
///   dereferenceable for `size_of::<WebPData>()` bytes whose `bytes` pointer is valid for
///   reads of `size` bytes (or `size == 0`) and remains unmutated for the lifetime of the
///   returned `WebPAnimDecoder` (and for the duration of this call if null is returned).
/// - `dec_options` is either null or points to a properly aligned, initialized
///   `WebPAnimDecoderOptions` dereferenceable for `size_of::<WebPAnimDecoderOptions>()`
///   bytes that is not mutated through any alias for the duration of this call.
pub unsafe fn webp_anim_decoder_new_internal(
    webp_data: *const WebPData,
    dec_options: *const WebPAnimDecoderOptions,
    abi_version: c_int,
) -> *mut WebPAnimDecoder {
    if webp_data.is_null() || webp_abi_is_incompatible(abi_version, WEBP_DEMUX_ABI_VERSION) {
        return ptr::null_mut();
    }

    // Validate the bitstream before doing expensive allocations. The demuxer may
    // be more tolerant than the decoder.
    let mut features = mem::MaybeUninit::<WebPBitstreamFeatures>::uninit();
    if unsafe { webp_get_features((*webp_data).bytes, (*webp_data).size, features.as_mut_ptr()) }
        != VP8StatusCode::Vp8StatusOk
    {
        return ptr::null_mut();
    }
    unsafe { features.assume_init() };

    // Note: calloc() so that the pointer members are initialized to NULL.
    let dec = webp_safe_calloc(1, mem::size_of::<WebPAnimDecoder>()) as *mut WebPAnimDecoder;
    if dec.is_null() {
        return goto_err(dec);
    }

    // SAFETY: `dec` is a freshly calloc'd, aligned, non-aliasing `WebPAnimDecoder`;
    // initialize non-null `blend_func` before forming `&mut WebPAnimDecoder`.
    let dec = unsafe {
        ptr::write(&raw mut (*dec).blend_func, blend_pixel_row_non_premult);
        &mut *dec
    };
    // SAFETY: Per the `# Safety` contract, `dec_options` is either null or properly
    // aligned, initialized, dereferenceable for `size_of::<WebPAnimDecoderOptions>()`
    // bytes, and not mutated through any alias for the duration of `apply_decoder_options`.
    if !apply_decoder_options(unsafe { dec_options.as_ref() }, dec) {
        return goto_err(dec);
    }
    dec.demux = webp_demux(webp_data);
    if dec.demux.is_null() {
        return goto_err(dec);
    }

    unsafe {
        dec.info.canvas_width =
            WebPDemuxGetI(dec.demux, WebPFormatFeature::WebpFfCanvasWidth as c_int);
        dec.info.canvas_height =
            WebPDemuxGetI(dec.demux, WebPFormatFeature::WebpFfCanvasHeight as c_int);
        dec.info.loop_count = WebPDemuxGetI(dec.demux, WebPFormatFeature::WebpFfLoopCount as c_int);
        dec.info.bgcolor =
            WebPDemuxGetI(dec.demux, WebPFormatFeature::WebpFfBackgroundColor as c_int);
        dec.info.frame_count =
            WebPDemuxGetI(dec.demux, WebPFormatFeature::WebpFfFrameCount as c_int);
    }

    // Note: calloc() because we fill frame with zeroes as well.
    dec.curr_frame = webp_safe_calloc(
        (dec.info.canvas_width * NUM_CHANNELS) as u64,
        dec.info.canvas_height as usize,
    ) as *mut u8;
    if dec.curr_frame.is_null() {
        return goto_err(dec);
    }
    dec.prev_frame_disposed = webp_safe_calloc(
        (dec.info.canvas_width * NUM_CHANNELS) as u64,
        dec.info.canvas_height as usize,
    ) as *mut u8;
    if dec.prev_frame_disposed.is_null() {
        return goto_err(dec);
    }

    let dec = dec as *mut WebPAnimDecoder;
    webp_anim_decoder_reset(dec);
    return dec;

    fn goto_err(dec: *mut WebPAnimDecoder) -> *mut WebPAnimDecoder {
        webp_anim_decoder_delete(dec);
        ptr::null_mut()
    }
}

/// Get global information about the animation.
/// Parameters:
///   dec - (in) decoder instance to get information from.
///   info - (out) global information fetched from the animation.
/// Returns:
///   True on success.
#[must_use]
#[unsafe(export_name = prefix!(WebPAnimDecoderGetInfo))]
pub extern "C" fn WebPAnimDecoderGetInfo(
    dec: *const WebPAnimDecoder,
    info: *mut WebPAnimInfo,
) -> c_int {
    webp_anim_decoder_get_info(dec, info) as c_int
}

pub fn webp_anim_decoder_get_info(dec: *const WebPAnimDecoder, info: *mut WebPAnimInfo) -> bool {
    if dec.is_null() || info.is_null() {
        return false;
    }
    unsafe { *info = (*dec).info.clone() };
    true
}

/// Returns true if the frame covers the full canvas.
fn is_full_frame(width: c_int, height: c_int, canvas_width: c_int, canvas_height: c_int) -> bool {
    return width == canvas_width && height == canvas_height;
}

/// Clear the canvas to transparent.
#[must_use]
fn zero_fill_canvas(buf: *mut u8, canvas_width: u32, canvas_height: u32) -> bool {
    let size = (canvas_width as u64)
        .wrapping_mul(canvas_height as u64)
        .wrapping_mul(NUM_CHANNELS as u64)
        .wrapping_mul(mem::size_of::<u8>() as u64);
    if !check_size_overflow(size) {
        return false;
    }
    unsafe { buf.write_bytes(0u8, size as usize) };
    true
}

/// Clear given frame rectangle to transparent.
fn zero_fill_frame_rect(
    mut buf: *mut u8,
    buf_stride: c_int,
    x_offset: c_int,
    y_offset: c_int,
    width: c_int,
    height: c_int,
) {
    let x = x_offset as u32 * NUM_CHANNELS; // 26 bits
    let y = y_offset as u64 * buf_stride as u64;
    debug_assert!(width * NUM_CHANNELS as c_int <= buf_stride);
    unsafe { buf = buf.offset((y + x as u64) as isize) };
    for _ in 0..height {
        unsafe { buf.write_bytes(0, (width * NUM_CHANNELS as c_int) as usize) };
        unsafe { buf = buf.offset(buf_stride as isize) };
    }
}

/// Copy width * height pixels from 'src' to 'dst'.
#[must_use]
fn copy_canvas(src: *const u8, dst: *mut u8, width: u32, height: u32) -> bool {
    let size = (width as u64).wrapping_mul(height as u64).wrapping_mul(NUM_CHANNELS as u64);
    if !check_size_overflow(size) {
        return false;
    }
    debug_assert!(!src.is_null() && !dst.is_null());
    unsafe { dst.copy_from(src, size as usize) };
    true
}

/// Returns true if the current frame is a key-frame.
fn is_key_frame(
    curr: &WebPIterator,
    prev: Option<&WebPIterator>,
    prev_frame_was_key_frame: bool,
    canvas_width: c_int,
    canvas_height: c_int,
) -> bool {
    if curr.frame_num == 1 {
        true
    } else if (curr.has_alpha == 0 || curr.blend_method == WebPMuxAnimBlend::WebpMuxNoBlend)
        && is_full_frame(curr.width, curr.height, canvas_width, canvas_height)
    {
        true
    } else if let Some(prev) = prev {
        prev.dispose_method == WebPMuxAnimDispose::WebpMuxDisposeBackground
            && (is_full_frame(prev.width, prev.height, canvas_width, canvas_height)
                || prev_frame_was_key_frame)
    } else {
        false
    }
}

/// Blend a single channel of 'src' over 'dst', given their alpha channel values. 'src' and 'dst'
/// are assumed to be NOT pre-multiplied by alpha.
fn blend_channel_non_premult(
    src: u32,
    src_a: u8,
    dst: u32,
    dst_a: u8,
    scale: u32,
    shift: c_int,
) -> u8 {
    let src_channel = (src >> shift) as u8;
    let dst_channel = (dst >> shift) as u8;
    let blend_unscaled = src_channel as u32 * src_a as u32 + dst_channel as u32 * dst_a as u32;
    debug_assert!(
        (blend_unscaled as c_ulonglong) < ((1 as c_ulonglong) << 32) / scale as c_ulonglong
    );
    ((blend_unscaled * scale) >> channel_shift(3)) as u8
}

/// Blend 'src' over 'dst' assuming they are NOT pre-multiplied by alpha.
fn blend_pixel_non_premult(src: u32, dst: u32) -> u32 {
    let src_a = (src >> channel_shift(3)) as u8;
    if src_a == 0 {
        return dst;
    }
    let dst_a = (dst >> channel_shift(3)) as u8;
    // This is the approximate integer arithmetic for the actual formula:
    // dst_factor_a = (dst_a * (255 - src_a)) / 255.
    let dst_factor_a = ((dst_a as c_int * (256 - src_a as c_int)) >> 8) as u8;
    let blend_a = src_a + dst_factor_a;
    let scale = (((1 as c_ulong) << 24) / blend_a as c_ulong) as u32;

    let blend_r = blend_channel_non_premult(src, src_a, dst, dst_factor_a, scale, channel_shift(0));
    let blend_g = blend_channel_non_premult(src, src_a, dst, dst_factor_a, scale, channel_shift(1));
    let blend_b = blend_channel_non_premult(src, src_a, dst, dst_factor_a, scale, channel_shift(2));
    debug_assert!((src_a as c_int + dst_factor_a as c_int) < 256);

    ((blend_r as u32) << channel_shift(0))
        | ((blend_g as u32) << channel_shift(1))
        | ((blend_b as u32) << channel_shift(2))
        | ((blend_a as u32) << channel_shift(3))
}

/// Blend 'num_pixels' in 'src' over 'dst' assuming they are NOT pre-multiplied by alpha.
unsafe fn blend_pixel_row_non_premult(src: *mut u32, dst: *const u32, num_pixels: c_int) {
    let num_pixels = num_pixels as usize;
    let src = unsafe { slice::from_raw_parts_mut(src, num_pixels) };
    let dst = unsafe { slice::from_raw_parts(dst, num_pixels) };
    for i in 0..num_pixels {
        let src_alpha: u8 = (src[i] >> channel_shift(3)) as u8;
        if src_alpha != 0xFF {
            src[i] = blend_pixel_non_premult(src[i], dst[i]);
        }
    }
}

/// Individually multiply each channel in 'pix' by 'scale'.
#[inline(always)]
fn channelwise_multiply(pix: u32, scale: u32) -> u32 {
    let mask = 0x00FF00FF;
    let rb = ((pix & mask) * scale) >> 8;
    let ag = ((pix >> 8) & mask) * scale;
    (rb & mask) | (ag & !mask)
}

/// Blend 'src' over 'dst' assuming they are pre-multiplied by alpha.
fn blend_pixel_premult(src: u32, dst: u32) -> u32 {
    let src_a = (src >> channel_shift(3)) as u8;
    src + channelwise_multiply(dst, 256 - src_a as u32)
}

/// Blend 'num_pixels' in 'src' over 'dst' assuming they are pre-multiplied by alpha.
unsafe fn blend_pixel_row_premult(src: *mut u32, dst: *const u32, num_pixels: c_int) {
    let num_pixels = num_pixels as usize;
    let src = unsafe { slice::from_raw_parts_mut(src, num_pixels) };
    let dst = unsafe { slice::from_raw_parts(dst, num_pixels) };
    for i in 0..num_pixels {
        let src_alpha = (src[i] >> channel_shift(3)) as u8;
        if src_alpha != 0xFF {
            src[i] = blend_pixel_premult(src[i], dst[i]);
        }
    }
}

/// Returns two ranges (<left, width> pairs) at row 'canvas_y', that belong to
/// 'src' but not 'dst'. A point range is empty if the corresponding width is 0.
fn find_blend_range_at_row(
    src: &WebPIterator,
    dst: *const WebPIterator,
    canvas_y: c_int,
    left1: &mut c_int,
    width1: &mut c_int,
    left2: &mut c_int,
    width2: &mut c_int,
) {
    let src_max_x = src.x_offset + src.width;
    let dst_max_x = unsafe { (*dst).x_offset + (*dst).width };
    let dst_max_y = unsafe { (*dst).y_offset + (*dst).height };
    debug_assert!(canvas_y >= src.y_offset && canvas_y < (src.y_offset + src.height));
    *left1 = -1;
    *width1 = 0;
    *left2 = -1;
    *width2 = 0;

    if canvas_y < unsafe { (*dst).y_offset }
        || canvas_y >= dst_max_y
        || src.x_offset >= dst_max_x
        || src_max_x <= unsafe { (*dst).x_offset }
    {
        *left1 = src.x_offset;
        *width1 = src.width;
        return;
    }

    if src.x_offset < unsafe { (*dst).x_offset } {
        *left1 = src.x_offset;
        *width1 = unsafe { (*dst).x_offset } - src.x_offset;
    }

    if src_max_x > dst_max_x {
        *left2 = dst_max_x;
        *width2 = src_max_x - dst_max_x;
    }
}

/// Fetch the next frame from 'dec' based on options supplied to
/// WebPAnimDecoderNew(). This will be a fully reconstructed canvas of size
/// 'canvas_width * 4 * canvas_height', and not just the frame sub-rectangle. The
/// returned buffer 'buf_ptr' is valid only until the next call to
/// WebPAnimDecoderGetNext(), WebPAnimDecoderReset() or WebPAnimDecoderDelete().
/// Parameters:
///   dec - (in/out) decoder instance from which the next frame is to be fetched.
///   buf_ptr - (out) decoded frame.
///   timestamp_ptr - (out) timestamp of the frame in milliseconds.
/// Returns:
///   False if any of the arguments are NULL, or if there is a parsing or
///   decoding error, or if there are no more frames. Otherwise, returns true.
/// # Safety
///
/// The caller must ensure that:
/// - `dec` is either null or points to a live, properly aligned `WebPAnimDecoder`
///   created by `WebPAnimDecoderNewInternal` with exclusive access (no aliasing
///   references or concurrent accesses) for the duration of this call.
/// - `buf_ptr` and `timestamp_ptr` are each either null or properly aligned, valid
///   for writes, and non-aliasing with `dec` and with each other.
#[must_use]
#[unsafe(export_name = prefix!(WebPAnimDecoderGetNext))]
pub unsafe extern "C" fn WebPAnimDecoderGetNext(
    dec: *mut WebPAnimDecoder,
    buf_ptr: *mut *mut u8,
    timestamp_ptr: *mut c_int,
) -> c_int {
    // SAFETY: Caller upholds the identical `dec`, `buf_ptr`, and `timestamp_ptr`
    // preconditions required by `webp_anim_decoder_get_next`.
    unsafe { webp_anim_decoder_get_next(dec, buf_ptr, timestamp_ptr) as c_int }
}

/// # Safety
///
/// The caller must ensure that:
/// - `dec` is either null or points to a live, properly aligned `WebPAnimDecoder`
///   created by `WebPAnimDecoderNewInternal` with exclusive access (no aliasing
///   references or concurrent accesses) for the duration of this call.
/// - `buf_ptr` and `timestamp_ptr` are each either null or properly aligned, valid
///   for writes, and non-aliasing with `dec` and with each other.
pub unsafe fn webp_anim_decoder_get_next(
    dec: *mut WebPAnimDecoder,
    buf_ptr: *mut *mut u8,
    timestamp_ptr: *mut c_int,
) -> bool {
    if dec.is_null() || buf_ptr.is_null() || timestamp_ptr.is_null() {
        return false;
    }
    if !webp_anim_decoder_has_more_frames(dec) {
        return false;
    }

    let width = unsafe { (*dec).info.canvas_width };
    let height = unsafe { (*dec).info.canvas_height };

    // Get compressed frame.
    let mut iter = mem::MaybeUninit::<WebPIterator>::uninit();
    if unsafe { WebPDemuxGetFrame((*dec).demux, (*dec).next_frame, iter.as_mut_ptr()) } == 0 {
        return false;
    }
    let iter = unsafe { iter.assume_init() };
    let timestamp = ((unsafe { (*dec).prev_frame_timestamp } as u32)
        .wrapping_add(iter.duration as u32)) as c_int;

    // Initialize.
    let is_key_frame = is_key_frame(
        &iter,
        // SAFETY: `dec` is non-null (checked above) and, per the `# Safety` contract, is
        // properly aligned and dereferenceable for a live `WebPAnimDecoder` with exclusive
        // access (no mutable reference or concurrent mutation aliases `(*dec).prev_iter`
        // during `is_key_frame`). `prev_iter` is always initialized: zero-initialized on
        // decoder creation/reset and populated from initialized `WebPDemuxGetFrame` output
        // on prior frames.
        Some(unsafe { &(*dec).prev_iter }),
        unsafe { (*dec).prev_frame_was_keyframe } != 0,
        width as c_int,
        height as c_int,
    );
    if is_key_frame {
        if !zero_fill_canvas(unsafe { (*dec).curr_frame }, width, height) {
            return goto_err(iter);
        }
    } else {
        if !copy_canvas(
            unsafe { (*dec).prev_frame_disposed },
            unsafe { (*dec).curr_frame },
            width,
            height,
        ) {
            return goto_err(iter);
        }
    }

    // Decode.
    {
        let in_bytes = iter.fragment.bytes;
        let in_size = iter.fragment.size;
        let stride = width as u32 * NUM_CHANNELS; // at most 25 + 2 bits
        let out_offset =
            iter.y_offset as u64 * stride as u64 + iter.x_offset as u64 * NUM_CHANNELS as u64; // 53b
        let size = (iter.height as u64).wrapping_mul(stride as u64); // at most 25 + 27b
        let config = unsafe { &raw mut (*dec).config };
        let buf = unsafe { &raw mut (*config).output.u.rgba };
        if !check_size_overflow(size) {
            return goto_err(iter);
        }
        unsafe { (*buf).stride = stride as c_int };
        unsafe { (*buf).size = size as usize };
        unsafe { (*buf).rgba = (*dec).curr_frame.offset(out_offset as isize) };

        if unsafe { WebPDecode(in_bytes, in_size, config) } != VP8StatusCode::Vp8StatusOk {
            return goto_err(iter);
        }
    }

    // During the decoding of current frame, we may have set some pixels to be
    // transparent (i.e. alpha < 255). However, the value of each of these
    // pixels should have been determined by blending it against the value of
    // that pixel in the previous frame if blending method of is WEBP_MUX_BLEND.
    if iter.frame_num > 1 && iter.blend_method == WebPMuxAnimBlend::WebpMuxBlend && !is_key_frame {
        let blend_row = unsafe { (*dec).blend_func };
        if unsafe { (*dec).prev_iter.dispose_method == WebPMuxAnimDispose::WebpMuxDisposeNone } {
            // Blend transparent pixels with pixels in previous canvas.
            for y in 0..iter.height {
                let offset = (iter.y_offset + y) * width as c_int + iter.x_offset;
                unsafe {
                    blend_row(
                        ((*dec).curr_frame as *mut u32).offset(offset as isize),
                        ((*dec).prev_frame_disposed as *const u32).offset(offset as isize),
                        iter.width,
                    );
                }
            }
        } else {
            debug_assert!(unsafe {
                (*dec).prev_iter.dispose_method == WebPMuxAnimDispose::WebpMuxDisposeBackground
            });
            // We need to blend a transparent pixel with its value just after
            // initialization. That is, blend it with:
            // * Fully transparent pixel if it belongs to prevRect <-- No-op.
            // * The pixel in the previous canvas otherwise <-- Need alpha-blending.
            for y in 0..iter.height {
                let canvas_y = iter.y_offset + y;
                let mut left1 = 0;
                let mut width1 = 0;
                let mut left2 = 0;
                let mut width2 = 0;
                find_blend_range_at_row(
                    &iter,
                    unsafe { &raw const (*dec).prev_iter },
                    canvas_y,
                    &mut left1,
                    &mut width1,
                    &mut left2,
                    &mut width2,
                );
                if width1 > 0 {
                    let offset1 = canvas_y * width as c_int + left1;
                    unsafe {
                        blend_row(
                            ((*dec).curr_frame as *mut u32).offset(offset1 as isize),
                            ((*dec).prev_frame_disposed as *const u32).offset(offset1 as isize),
                            width1,
                        );
                    }
                }
                if width2 > 0 {
                    let offset2 = canvas_y * width as c_int + left2;
                    unsafe {
                        blend_row(
                            ((*dec).curr_frame as *mut u32).offset(offset2 as isize),
                            ((*dec).prev_frame_disposed as *const u32).offset(offset2 as isize),
                            width2,
                        );
                    }
                }
            }
        }
    }

    // Update info of the previous frame and dispose it for the next iteration.
    unsafe { (*dec).prev_frame_timestamp = timestamp };
    unsafe { WebPDemuxReleaseIterator(&raw mut (*dec).prev_iter) };
    unsafe { (*dec).prev_iter = iter };
    unsafe { (*dec).prev_frame_was_keyframe = is_key_frame as c_int };
    if unsafe { !copy_canvas((*dec).curr_frame, (*dec).prev_frame_disposed, width, height) } {
        return goto_err(iter);
    }
    if unsafe { (*dec).prev_iter.dispose_method == WebPMuxAnimDispose::WebpMuxDisposeBackground } {
        zero_fill_frame_rect(
            unsafe { (*dec).prev_frame_disposed },
            (width * NUM_CHANNELS) as c_int,
            unsafe { (*dec).prev_iter.x_offset },
            unsafe { (*dec).prev_iter.y_offset },
            unsafe { (*dec).prev_iter.width },
            unsafe { (*dec).prev_iter.height },
        );
    }
    unsafe { (*dec).next_frame += 1 };

    // All OK, fill in the values.
    unsafe { *buf_ptr = (*dec).curr_frame };
    unsafe { *timestamp_ptr = timestamp };
    return true;

    fn goto_err(mut iter: WebPIterator) -> bool {
        unsafe { WebPDemuxReleaseIterator(&raw mut iter) };
        false
    }
}

/// Check if there are more frames left to decode.
/// Parameters:
///   dec - (in) decoder instance to be checked.
/// Returns:
///   True if 'dec' is not NULL and some frames are yet to be decoded.
///   Otherwise, returns false.
#[must_use]
#[unsafe(export_name = prefix!(WebPAnimDecoderHasMoreFrames))]
pub extern "C" fn WebPAnimDecoderHasMoreFrames(dec: *const WebPAnimDecoder) -> c_int {
    webp_anim_decoder_has_more_frames(dec) as c_int
}

pub fn webp_anim_decoder_has_more_frames(dec: *const WebPAnimDecoder) -> bool {
    if dec.is_null() {
        return false;
    }
    unsafe { (*dec).next_frame <= (*dec).info.frame_count as c_int }
}

/// Resets the WebPAnimDecoder object, so that next call to
/// WebPAnimDecoderGetNext() will restart decoding from 1st frame. This would be
/// helpful when all frames need to be decoded multiple times (e.g.
/// info.loop_count times) without destroying and recreating the 'dec' object.
/// Parameters:
///   dec - (in/out) decoder instance to be reset
#[unsafe(export_name = prefix!(WebPAnimDecoderReset))]
pub extern "C" fn WebPAnimDecoderReset(dec: *mut WebPAnimDecoder) {
    webp_anim_decoder_reset(dec);
}

pub fn webp_anim_decoder_reset(dec: *mut WebPAnimDecoder) {
    if !dec.is_null() {
        let dec = unsafe { dec.as_mut_unchecked() };
        dec.prev_frame_timestamp = 0;
        unsafe {
            WebPDemuxReleaseIterator(&raw mut dec.prev_iter);
        };
        dec.prev_iter = WebPIterator::default();
        dec.prev_frame_was_keyframe = 0;
        dec.next_frame = 1;
    }
}

/// Grab the internal demuxer object.
/// Getting the demuxer object can be useful if one wants to use operations only
/// available through demuxer; e.g. to get XMP/EXIF/ICC metadata. The returned
/// demuxer object is owned by 'dec' and is valid only until the next call to
/// WebPAnimDecoderDelete().
///
/// Parameters:
///   dec - (in) decoder instance from which the demuxer object is to be fetched.
#[must_use]
#[unsafe(export_name = prefix!(WebPAnimDecoderGetDemuxer))]
pub extern "C" fn WebPAnimDecoderGetDemuxer(dec: *const WebPAnimDecoder) -> *const WebPDemuxer {
    webp_anim_decoder_get_demuxer(dec)
}

pub fn webp_anim_decoder_get_demuxer(dec: *const WebPAnimDecoder) -> *const WebPDemuxer {
    if dec.is_null() {
        ptr::null()
    } else {
        unsafe { (*dec).demux.cast_const() }
    }
}

/// Deletes the WebPAnimDecoder object.
/// Parameters:
///   dec - (in/out) decoder instance to be deleted
#[unsafe(export_name = prefix!(WebPAnimDecoderDelete))]
pub extern "C" fn WebPAnimDecoderDelete(dec: *mut WebPAnimDecoder) {
    webp_anim_decoder_delete(dec);
}

pub fn webp_anim_decoder_delete(dec: *mut WebPAnimDecoder) {
    if !dec.is_null() {
        let dec = unsafe { dec.as_mut_unchecked() };
        unsafe {
            WebPDemuxReleaseIterator(&raw mut dec.prev_iter);
            WebPDemuxDelete(dec.demux);
        }
        webp_safe_free(dec.curr_frame as *mut _);
        webp_safe_free(dec.prev_frame_disposed as *mut _);
        webp_safe_free(dec as *mut WebPAnimDecoder as *mut _);
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use googletest::prelude::*;
    use std::mem;
    use std::ptr;

    fn dummy_decoder() -> WebPAnimDecoder {
        let mut config = WebPDecoderConfig::default();
        let _ = webp_init_decoder_config(&mut config);
        WebPAnimDecoder {
            demux: ptr::null_mut(),
            config,
            blend_func: blend_pixel_row_non_premult,
            info: WebPAnimInfo::default(),
            curr_frame: ptr::null_mut(),
            prev_frame_disposed: ptr::null_mut(),
            prev_frame_timestamp: 0,
            prev_iter: WebPIterator::default(),
            prev_frame_was_keyframe: 0,
            next_frame: 0,
        }
    }

    #[gtest]
    fn test_default_decoder_options() {
        // SAFETY: All-zeroes is a valid bit pattern for `WebPAnimDecoderOptions`.
        let mut options =
            unsafe { mem::MaybeUninit::<WebPAnimDecoderOptions>::zeroed().assume_init() };
        default_decoder_options(&mut options);
        expect_eq!(options.color_mode, WebpCspMode::MODE_RGBA);
        expect_eq!(options.use_threads, 0);
    }

    #[gtest]
    fn test_webp_anim_decoder_options_init_internal() -> Result<()> {
        // SAFETY: Null pointer is explicitly permitted by the `# Safety` contract.
        let result = unsafe {
            webp_anim_decoder_options_init_internal(ptr::null_mut(), WEBP_DEMUX_ABI_VERSION)
        };
        expect_false!(result);

        let mut options = mem::MaybeUninit::<WebPAnimDecoderOptions>::uninit();
        // SAFETY: `options` is a properly aligned, exclusively owned stack allocation.
        let result = unsafe {
            webp_anim_decoder_options_init_internal(
                options.as_mut_ptr(),
                WEBP_DEMUX_ABI_VERSION - (1 << 8), // lower major version
            )
        };
        expect_false!(result);

        // SAFETY: `options` is a properly aligned, exclusively owned stack allocation.
        let result = unsafe {
            webp_anim_decoder_options_init_internal(options.as_mut_ptr(), WEBP_DEMUX_ABI_VERSION)
        };
        verify_true!(result)?;
        let options = unsafe { options.assume_init() };
        expect_eq!(options.color_mode, WebpCspMode::MODE_RGBA);
        expect_eq!(options.use_threads, 0);
        Ok(())
    }

    #[gtest]
    fn test_channel_shift() {
        #[cfg(not(target_endian = "big"))]
        {
            expect_eq!(channel_shift(0), 0);
            expect_eq!(channel_shift(1), 8);
            expect_eq!(channel_shift(2), 16);
            expect_eq!(channel_shift(3), 24);
        }
        #[cfg(target_endian = "big")]
        {
            expect_eq!(channel_shift(0), 24);
            expect_eq!(channel_shift(1), 16);
            expect_eq!(channel_shift(2), 8);
            expect_eq!(channel_shift(3), 0);
        }
    }

    #[gtest]
    fn test_apply_decoder_options() -> Result<()> {
        let mut options = mem::MaybeUninit::<WebPAnimDecoderOptions>::uninit();
        // SAFETY: `options` is a properly aligned, exclusively owned stack allocation.
        let result = unsafe {
            webp_anim_decoder_options_init_internal(options.as_mut_ptr(), WEBP_DEMUX_ABI_VERSION)
        };
        verify_true!(result)?;
        let mut options = unsafe { options.assume_init() };

        let mut dec = dummy_decoder();

        options.color_mode = WebpCspMode::MODE_RGBA;
        let result = apply_decoder_options(Some(&options), &mut dec);
        expect_true!(result);
        expect_eq!(dec.config.output.colorspace, WebpCspMode::MODE_RGBA);

        options.use_threads = 1;
        let result = apply_decoder_options(Some(&options), &mut dec);
        expect_true!(result);
        expect_eq!(dec.config.options.use_threads, 1);

        options.color_mode = WebpCspMode::MODE_YUV;
        let result = apply_decoder_options(Some(&options), &mut dec);
        expect_false!(result);
        Ok(())
    }

    #[gtest]
    fn test_blend_channel_non_premult() {
        let src_a: u8 = 100;
        let dst_a: u8 = 150;
        let blend_a: u8 = src_a + dst_a;
        let scale: u32 = (((1 as c_ulong) << 24) / blend_a as c_ulong) as u32;

        let src: u32 = 100;
        let dst: u32 = 200;
        let result = blend_channel_non_premult(src, src_a, dst, dst_a, scale, 0);

        let blend_unscaled: u32 = 100 * 100 + 200 * 150;
        let expected = ((blend_unscaled as u64 * scale as u64) >> channel_shift(3)) as u8;
        expect_eq!(result, expected);
    }

    #[gtest]
    fn test_blend_pixel_non_premult() {
        let src = 0x00123456;
        let dst = 0xFF654321;
        expect_eq!(blend_pixel_non_premult(src, dst), dst);

        let src = (0xFF << channel_shift(3)) | (100 << channel_shift(0));
        let dst = 0x00000000;
        let expected = (0xFF << channel_shift(3)) | (99 << channel_shift(0));
        expect_eq!(blend_pixel_non_premult(src, dst), expected);
    }

    #[gtest]
    fn test_blend_pixel_row_non_premult() {
        let mut src = vec![0x80102030, 0xFF405060];
        let dst = vec![0x80A0B0C0, 0x80D0E0F0];

        unsafe { blend_pixel_row_non_premult(src.as_mut_ptr(), dst.as_ptr(), 2) };

        expect_eq!(src[1], 0xFF405060);
        let expected_0 = blend_pixel_non_premult(0x80102030, 0x80A0B0C0);
        expect_eq!(src[0], expected_0);
    }

    #[gtest]
    fn test_channelwise_multiply() {
        let pix = 0x12345678;
        let scale = 128;
        let result = channelwise_multiply(pix, scale);

        let mask: u32 = 0x00FF00FF;
        let rb: u32 = ((pix & mask) * scale) >> 8;
        let ag: u32 = ((pix >> 8) & mask) * scale;
        let expected = (rb & mask) | (ag & !mask);

        expect_eq!(result, expected);
    }

    #[gtest]
    fn test_blend_pixel_premult() {
        let src = 0x80102030;
        let dst = 0x80405060;

        let result = blend_pixel_premult(src, dst);

        let src_a: u8 = (src >> channel_shift(3)) as u8;
        let expected = src + channelwise_multiply(dst, 256 - src_a as u32);

        expect_eq!(result, expected);
    }

    #[gtest]
    fn test_blend_pixel_row_premult() {
        let mut src = vec![0x80102030, 0xFF405060];
        let dst = vec![0x80A0B0C0, 0x80D0E0F0];

        unsafe { blend_pixel_row_premult(src.as_mut_ptr(), dst.as_ptr(), 2) };

        expect_eq!(src[1], 0xFF405060);
        let expected_0 = blend_pixel_premult(0x80102030, 0x80A0B0C0);
        expect_eq!(src[0], expected_0);
    }

    const WEBP_1X1_LL: &'static [u8] = &[
        0x52, 0x49, 0x46, 0x46, 0x1e, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38,
        0x4c, 0x11, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00, 0x00, 0x10, 0x07, 0xd0, 0xbc, 0xfa, 0x37,
        0xaf, 0xc3, 0x81, 0x88, 0xe8, 0x7f, 0x00, 0x00,
    ];

    #[gtest]
    fn test_webp_anim_decoder_new_internal_invalid() -> Result<()> {
        // SAFETY: Null arguments are explicitly permitted by the `# Safety` contract.
        let dec = unsafe {
            webp_anim_decoder_new_internal(ptr::null(), ptr::null(), WEBP_DEMUX_ABI_VERSION)
        };
        expect_true!(dec.is_null());

        let webp_data = WebPData { bytes: WEBP_1X1_LL.as_ptr(), size: WEBP_1X1_LL.len() };

        // SAFETY: `webp_data` is valid and `dec_options` is null.
        let dec = unsafe {
            webp_anim_decoder_new_internal(
                &raw const webp_data,
                ptr::null(),
                WEBP_DEMUX_ABI_VERSION - (1 << 8),
            )
        };
        expect_true!(dec.is_null());

        let invalid_bytes = [0u8; 32];
        let invalid_webp_data =
            WebPData { bytes: invalid_bytes.as_ptr(), size: invalid_bytes.len() };
        // SAFETY: `invalid_webp_data` points to `invalid_bytes` and `dec_options` is null.
        let dec = unsafe {
            webp_anim_decoder_new_internal(
                &raw const invalid_webp_data,
                ptr::null(),
                WEBP_DEMUX_ABI_VERSION,
            )
        };
        expect_true!(dec.is_null());

        let mut options = mem::MaybeUninit::<WebPAnimDecoderOptions>::uninit();
        // SAFETY: `options` is a properly aligned, exclusively owned stack allocation.
        let result = unsafe {
            webp_anim_decoder_options_init_internal(options.as_mut_ptr(), WEBP_DEMUX_ABI_VERSION)
        };
        verify_that!(result, eq(true))?;
        let mut options = unsafe { options.assume_init() };
        options.color_mode = WebpCspMode::MODE_YUV;
        // SAFETY: `webp_data` and `options` are initialized and valid for this call.
        let dec = unsafe {
            webp_anim_decoder_new_internal(
                &raw const webp_data,
                &raw const options,
                WEBP_DEMUX_ABI_VERSION,
            )
        };
        expect_true!(dec.is_null());
        Ok(())
    }

    #[gtest]
    fn test_webp_anim_decoder_new_internal_valid() -> Result<()> {
        let webp_data = WebPData { bytes: WEBP_1X1_LL.as_ptr(), size: WEBP_1X1_LL.len() };

        // SAFETY: `webp_data` is backed by static `WEBP_1X1_LL` and `dec_options` is null.
        let dec = unsafe {
            webp_anim_decoder_new_internal(
                &raw const webp_data,
                ptr::null(),
                WEBP_DEMUX_ABI_VERSION,
            )
        };
        verify_true!(!dec.is_null())?;

        let dec_ref = unsafe { &*dec };
        expect_eq!(dec_ref.info.canvas_width, 1);
        expect_eq!(dec_ref.info.canvas_height, 1);
        expect_true!(!dec_ref.curr_frame.is_null());
        expect_true!(!dec_ref.prev_frame_disposed.is_null());

        webp_anim_decoder_delete(dec);
        Ok(())
    }

    #[gtest]
    fn test_webp_anim_decoder_reset() -> Result<()> {
        let webp_data = WebPData { bytes: WEBP_1X1_LL.as_ptr(), size: WEBP_1X1_LL.len() };

        // SAFETY: `webp_data` is backed by static `WEBP_1X1_LL` and `dec_options` is null.
        let dec = unsafe {
            webp_anim_decoder_new_internal(
                &raw const webp_data,
                ptr::null(),
                WEBP_DEMUX_ABI_VERSION,
            )
        };
        verify_true!(!dec.is_null())?;

        unsafe {
            (*dec).prev_frame_timestamp = 100;
            (*dec).prev_frame_was_keyframe = 1;
            (*dec).next_frame = 5;
        }

        webp_anim_decoder_reset(dec);

        unsafe {
            expect_eq!((*dec).prev_frame_timestamp, 0);
            expect_eq!((*dec).prev_frame_was_keyframe, 0);
            expect_eq!((*dec).next_frame, 1);
        }

        webp_anim_decoder_delete(dec);

        // Verify that resetting null does not crash.
        webp_anim_decoder_reset(ptr::null_mut());
        Ok(())
    }

    #[gtest]
    fn test_webp_anim_decoder_delete() {
        // Verify that deleting null does not crash.
        webp_anim_decoder_delete(ptr::null_mut());
    }

    #[gtest]
    fn test_webp_anim_decoder_get_info() {
        let mut info = unsafe { mem::MaybeUninit::<WebPAnimInfo>::zeroed().assume_init() };
        // Null decoder
        expect_false!(webp_anim_decoder_get_info(ptr::null(), &mut info));

        let mut dec = dummy_decoder();

        dec.info.canvas_width = 10;
        dec.info.canvas_height = 20;
        dec.info.loop_count = 3;
        dec.info.bgcolor = 0xFF0000FF;
        dec.info.frame_count = 5;

        // Null info
        expect_false!(webp_anim_decoder_get_info(&dec, ptr::null_mut()));

        // Valid case
        expect_true!(webp_anim_decoder_get_info(&dec, &mut info));
        expect_eq!(info.canvas_width, 10);
        expect_eq!(info.canvas_height, 20);
        expect_eq!(info.loop_count, 3);
        expect_eq!(info.bgcolor, 0xFF0000FF);
        expect_eq!(info.frame_count, 5);
    }

    #[gtest]
    fn test_is_full_frame() {
        expect_true!(is_full_frame(10, 20, 10, 20));
        expect_false!(is_full_frame(9, 20, 10, 20));
        expect_false!(is_full_frame(10, 19, 10, 20));
        expect_false!(is_full_frame(9, 19, 10, 20));
    }

    #[gtest]
    fn test_zero_fill_canvas() {
        let width = 10;
        let height = 10;
        let mut buf = vec![1u8; (width * height * 4) as usize];
        let result = zero_fill_canvas(buf.as_mut_ptr(), width, height);
        expect_true!(result);
        expect_true!(buf.iter().all(|&x| x == 0));
    }

    #[gtest]
    fn test_zero_fill_frame_rect() {
        let canvas_width = 10;
        let canvas_height = 10;
        let stride = canvas_width * 4;
        let mut buf = vec![1u8; (stride * canvas_height) as usize];

        let rect_x = 2;
        let rect_y = 3;
        let rect_w = 4;
        let rect_h = 5;

        zero_fill_frame_rect(buf.as_mut_ptr(), stride as c_int, rect_x, rect_y, rect_w, rect_h);

        for y in 0..canvas_height {
            for x in 0..canvas_width {
                let idx = (y * stride + x * 4) as usize;
                let is_in_rect = x >= rect_x as u32
                    && x < (rect_x + rect_w) as u32
                    && y >= rect_y as u32
                    && y < (rect_y + rect_h) as u32;
                if is_in_rect {
                    expect_eq!(buf[idx], 0);
                    expect_eq!(buf[idx + 1], 0);
                    expect_eq!(buf[idx + 2], 0);
                    expect_eq!(buf[idx + 3], 0);
                } else {
                    expect_eq!(buf[idx], 1);
                    expect_eq!(buf[idx + 1], 1);
                    expect_eq!(buf[idx + 2], 1);
                    expect_eq!(buf[idx + 3], 1);
                }
            }
        }
    }

    #[gtest]
    fn test_copy_canvas() {
        let width = 10;
        let height = 10;
        let src = vec![2u8; (width * height * 4) as usize];
        let mut dst = vec![0u8; (width * height * 4) as usize];

        let result = copy_canvas(src.as_ptr(), dst.as_mut_ptr(), width, height);
        expect_true!(result);
        expect_eq!(dst, src);
    }

    #[gtest]
    fn test_is_key_frame() {
        let canvas_width = 100;
        let canvas_height = 100;

        // Case 1: curr.frame_num == 1
        let mut curr: WebPIterator = unsafe { std::mem::zeroed() };
        curr.frame_num = 1;
        let prev: WebPIterator = unsafe { std::mem::zeroed() };
        expect_true!(is_key_frame(&curr, Some(&prev), false, canvas_width, canvas_height));

        // Case 2: curr.frame_num > 1, !curr.has_alpha, is_full_frame
        let mut curr: WebPIterator = unsafe { std::mem::zeroed() };
        curr.frame_num = 2;
        curr.has_alpha = 0;
        curr.width = canvas_width;
        curr.height = canvas_height;
        let prev: WebPIterator = unsafe { std::mem::zeroed() };
        expect_true!(is_key_frame(&curr, Some(&prev), false, canvas_width, canvas_height));

        // Case 3: curr.frame_num > 1, curr.blend_method == WebpMuxNoBlend, is_full_frame
        let mut curr: WebPIterator = unsafe { std::mem::zeroed() };
        curr.frame_num = 2;
        curr.has_alpha = 1;
        curr.blend_method = WebPMuxAnimBlend::WebpMuxNoBlend;
        curr.width = canvas_width;
        curr.height = canvas_height;
        let prev: WebPIterator = unsafe { std::mem::zeroed() };
        expect_true!(is_key_frame(&curr, Some(&prev), false, canvas_width, canvas_height));

        // Case 4: Not full frame, depends on prev
        let mut curr: WebPIterator = unsafe { std::mem::zeroed() };
        curr.frame_num = 2;
        curr.has_alpha = 1;
        curr.blend_method = WebPMuxAnimBlend::WebpMuxBlend;
        curr.width = canvas_width - 10;
        curr.height = canvas_height;

        // Subcase 4a: prev.dispose_method == WebpMuxDisposeBackground, is_full_frame(prev)
        let mut prev: WebPIterator = unsafe { std::mem::zeroed() };
        prev.dispose_method = WebPMuxAnimDispose::WebpMuxDisposeBackground;
        prev.width = canvas_width;
        prev.height = canvas_height;
        expect_true!(is_key_frame(&curr, Some(&prev), false, canvas_width, canvas_height));

        // Subcase 4b: prev.dispose_method == WebpMuxDisposeBackground, !is_full_frame(prev),
        // prev_frame_was_key_frame = true
        let mut prev: WebPIterator = unsafe { std::mem::zeroed() };
        prev.dispose_method = WebPMuxAnimDispose::WebpMuxDisposeBackground;
        prev.width = canvas_width - 10;
        prev.height = canvas_height;
        expect_true!(is_key_frame(&curr, Some(&prev), true, canvas_width, canvas_height));

        // Subcase 4c: prev.dispose_method == WebpMuxDisposeBackground, !is_full_frame(prev),
        // prev_frame_was_key_frame = false
        let mut prev: WebPIterator = unsafe { std::mem::zeroed() };
        prev.dispose_method = WebPMuxAnimDispose::WebpMuxDisposeBackground;
        prev.width = canvas_width - 10;
        prev.height = canvas_height;
        expect_false!(is_key_frame(&curr, Some(&prev), false, canvas_width, canvas_height));

        // Subcase 4d: prev.dispose_method == WebpMuxDisposeNone
        let mut prev: WebPIterator = unsafe { std::mem::zeroed() };
        prev.dispose_method = WebPMuxAnimDispose::WebpMuxDisposeNone;
        prev.width = canvas_width;
        prev.height = canvas_height;
        expect_false!(is_key_frame(&curr, Some(&prev), true, canvas_width, canvas_height));
    }

    #[gtest]
    fn test_webp_anim_decoder_get_demuxer() -> Result<()> {
        expect_true!(webp_anim_decoder_get_demuxer(ptr::null()).is_null());

        let webp_data = WebPData { bytes: WEBP_1X1_LL.as_ptr(), size: WEBP_1X1_LL.len() };
        // SAFETY: `webp_data` is backed by static `WEBP_1X1_LL` and `dec_options` is null.
        let dec = unsafe {
            webp_anim_decoder_new_internal(
                &raw const webp_data,
                ptr::null(),
                WEBP_DEMUX_ABI_VERSION,
            )
        };
        verify_true!(!dec.is_null())?;

        let demux = webp_anim_decoder_get_demuxer(dec);
        expect_true!(!demux.is_null());
        expect_eq!(demux, unsafe { (*dec).demux as *const _ });

        webp_anim_decoder_delete(dec);
        Ok(())
    }

    #[gtest]
    fn test_webp_anim_decoder_has_more_frames() -> Result<()> {
        expect_false!(webp_anim_decoder_has_more_frames(ptr::null()));

        let webp_data = WebPData { bytes: WEBP_1X1_LL.as_ptr(), size: WEBP_1X1_LL.len() };
        // SAFETY: `webp_data` is backed by static `WEBP_1X1_LL` and `dec_options` is null.
        let dec = unsafe {
            webp_anim_decoder_new_internal(
                &raw const webp_data,
                ptr::null(),
                WEBP_DEMUX_ABI_VERSION,
            )
        };
        verify_true!(!dec.is_null())?;

        // WEBP_1X1_LL has 1 frame.
        // Initially, next_frame is 1, frame_count is 1.
        expect_true!(webp_anim_decoder_has_more_frames(dec));

        // Manually advance next_frame to simulate decoding.
        unsafe { (*dec).next_frame = 2 };
        expect_false!(webp_anim_decoder_has_more_frames(dec));

        webp_anim_decoder_delete(dec);
        Ok(())
    }

    #[gtest]
    fn test_find_blend_range_at_row() {
        let mut src: WebPIterator = unsafe { std::mem::zeroed() };
        let mut dst: WebPIterator = unsafe { std::mem::zeroed() };

        src.x_offset = 10;
        src.width = 20;
        src.y_offset = 5;
        src.height = 10;

        dst.x_offset = 15;
        dst.width = 10;
        dst.y_offset = 7;
        dst.height = 5;

        let mut left1 = 0;
        let mut width1 = 0;
        let mut left2 = 0;
        let mut width2 = 0;

        // Row above dst
        find_blend_range_at_row(&src, &dst, 6, &mut left1, &mut width1, &mut left2, &mut width2);
        expect_eq!(left1, 10);
        expect_eq!(width1, 20);
        expect_eq!(width2, 0);

        // Row intersecting dst (dst is from x=15 to 25, src is from x=10 to 30)
        // Left part: 10 to 15 (width 5)
        // Right part: 25 to 30 (width 5)
        find_blend_range_at_row(&src, &dst, 8, &mut left1, &mut width1, &mut left2, &mut width2);
        expect_eq!(left1, 10);
        expect_eq!(width1, 5);
        expect_eq!(left2, 25);
        expect_eq!(width2, 5);

        // Src completely to the left of dst
        dst.x_offset = 40;
        find_blend_range_at_row(&src, &dst, 8, &mut left1, &mut width1, &mut left2, &mut width2);
        expect_eq!(left1, 10);
        expect_eq!(width1, 20);
        expect_eq!(width2, 0);
    }

    #[gtest]
    fn test_webp_anim_decoder_get_next() -> Result<()> {
        let mut buf: *mut u8 = ptr::null_mut();
        let mut timestamp: c_int = 0;

        // Null arguments
        // SAFETY: Null decoder is explicitly permitted; `buf` and `timestamp` are valid locals.
        expect_false!(unsafe {
            webp_anim_decoder_get_next(ptr::null_mut(), &mut buf, &mut timestamp)
        });

        let webp_data = WebPData { bytes: WEBP_1X1_LL.as_ptr(), size: WEBP_1X1_LL.len() };
        // SAFETY: `webp_data` is backed by static `WEBP_1X1_LL` and `dec_options` is null.
        let dec = unsafe {
            webp_anim_decoder_new_internal(
                &raw const webp_data,
                ptr::null(),
                WEBP_DEMUX_ABI_VERSION,
            )
        };
        verify_true!(!dec.is_null())?;

        // SAFETY: `dec` is a live decoder; null out-pointers are explicitly permitted.
        expect_false!(unsafe { webp_anim_decoder_get_next(dec, ptr::null_mut(), &mut timestamp) });
        // SAFETY: `dec` is a live decoder; null out-pointers are explicitly permitted.
        expect_false!(unsafe { webp_anim_decoder_get_next(dec, &mut buf, ptr::null_mut()) });

        // First frame
        // SAFETY: `dec` is a live decoder and `buf`/`timestamp` are valid non-aliasing locals.
        expect_true!(unsafe { webp_anim_decoder_get_next(dec, &mut buf, &mut timestamp) });
        expect_true!(!buf.is_null());
        expect_eq!(timestamp, 0);

        // No more frames
        let mut buf2: *mut u8 = ptr::null_mut();
        // SAFETY: `dec` is a live decoder and `buf2`/`timestamp` are valid non-aliasing locals.
        expect_false!(unsafe { webp_anim_decoder_get_next(dec, &mut buf2, &mut timestamp) });

        webp_anim_decoder_delete(dec);
        Ok(())
    }
}
