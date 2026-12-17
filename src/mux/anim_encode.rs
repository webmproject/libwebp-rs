// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//!  AnimEncoder implementation.

use crate::dec::WebPDecode;
use crate::enc::{
    WebPEncode, WebPMemoryWrite, WebPMemoryWriterClear, WebPMemoryWriterInit, WebPPictureAlloc,
    WebPPictureCopy, WebPPictureFree, WebPPictureView, WebPValidateConfig,
};
use crate::mux::{muxi::*, *};
use crate::utils::*;
use crate::webp::mux_types::*;
use crate::webp::{decode::*, encode::*, format_constants::*, mux::*, types::*};
use libc::{c_char, c_int, c_void, memset, size_t};
use std::ffi::CStr;
use std::{mem, ptr};

// Link against the Microsoft C Runtime on Windows
#[cfg(target_os = "windows")]
#[link(name = "msvcrt")]
unsafe extern "C" {
    pub fn snprintf(s: *mut c_char, maxlen: size_t, format: *const c_char, ...) -> c_int;
}

// Unix-like systems (Linux/macOS) automatically link the C standard library
#[cfg(not(target_os = "windows"))]
unsafe extern "C" {
    pub fn snprintf(s: *mut c_char, maxlen: size_t, format: *const c_char, ...) -> c_int;
}

const ERROR_STR_MAX_LENGTH: usize = 100;

//------------------------------------------------------------------------------
// Internal structs.

/// Stores frame rectangle dimensions.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct FrameRectangle {
    pub x_offset: c_int,
    pub y_offset: c_int,
    pub width: c_int,
    pub height: c_int,
}

/// Used to store two candidates of encoded data for an animation frame. One of
/// the two will be chosen later.
#[repr(C)]
#[derive(Default)]
pub struct EncodedFrame {
    /// Encoded frame rectangle.
    pub sub_frame: WebPMuxFrameInfo,
    /// Encoded frame if it is a keyframe.
    pub key_frame: WebPMuxFrameInfo,
    /// True if 'key_frame' has been chosen.
    pub is_key_frame: c_int,
}

/// Main opaque object.
#[repr(C)]
pub struct WebPAnimEncoder {
    /// Canvas width.
    pub canvas_width: c_int,
    /// Canvas height.
    pub canvas_height: c_int,
    /// Global encoding options.
    pub options: WebPAnimEncoderOptions,

    /// Cached in case a re-encode is needed.
    pub last_config: WebPConfig,
    /// If 'last_config' uses lossless, then
    /// this config uses lossy and vice versa;
    /// only valid if 'options.allow_mixed'
    /// is true.
    pub last_config_reversed: WebPConfig,

    /// Only pointer; we don't own memory.
    pub curr_canvas: *mut WebPPicture,

    // Canvas buffers.
    /// Possibly modified current canvas.
    pub curr_canvas_copy: WebPPicture,
    /// True if pixels in 'curr_canvas_copy'
    /// differ from those in 'curr_canvas'.
    pub curr_canvas_copy_modified: c_int,

    /// Previous canvas (original animation).
    /// Also used temporarily to store canvas_carryover_disposed pixel values.
    pub prev_canvas: WebPPicture,
    /// canvas_carryover contains the previous original input frame's pixels
    /// (prev_canvas) with some parts carried over from even earlier original input
    /// frames, to approximate the current state of the canvas at decoding.
    /// canvas_carryover is compared to curr_canvas at encoding to see what parts
    /// of the current frame are similar enough to not be explicitly encoded.
    pub canvas_carryover: WebPPicture,

    /// Buffer of the size of a subframe, with one boolean value per pixel.
    /// Used when encoding a subframe to remember the pixels that may change when
    /// decoding that frame (0 means the pixel is explicitly encoded, 1 means
    /// carrying over the pixel value of the previous frame).
    pub candidate_carryover_mask: *mut u8,
    /// True if at least one pixel is carried over by the best candidate subframe.
    pub best_candidate_carries_over: c_int,
    /// Same as candidate_carryover_mask but for the best candidate subframe.
    pub best_candidate_carryover_mask: *mut u8,

    // Encoded data.
    /// Array of encoded frames.
    pub encoded_frames: *mut EncodedFrame,
    /// Number of allocated frames.
    pub size: size_t,
    /// Frame start index.
    pub start: size_t,
    /// Number of valid frames.
    pub count: size_t,
    /// If >0, 'flush_count' frames starting from
    /// 'start' are ready to be added to mux.
    pub flush_count: size_t,

    // keyframe related.
    /// min(canvas size - frame size) over the frames.
    /// Can be negative in certain cases due to
    /// transparent pixels in a frame.
    pub best_delta: i64,
    /// Index of selected keyframe relative to 'start'.
    pub keyframe: c_int,
    /// Frames seen since the last keyframe.
    pub count_since_key_frame: c_int,

    /// Timestamp of the first frame.
    pub first_timestamp: c_int,
    /// Timestamp of the last added frame.
    pub prev_timestamp: c_int,
    /// True if it's not yet decided if previous
    /// frame would be a subframe or a keyframe.
    pub prev_candidate_undecided: c_int,

    /// Previous WebP frame rectangle. Only valid if
    /// prev_candidate_undecided is true.
    pub prev_rect: FrameRectangle,

    // Misc.
    /// True if first frame is yet to be added/being added.
    pub is_first_frame: c_int,
    /// True if WebPAnimEncoderAdd() has already been called
    /// with a NULL frame.
    pub got_null_frame: c_int,

    /// Number of input frames processed so far.
    pub in_frame_count: size_t,
    /// Number of frames added to mux so far. This may be
    /// different from 'in_frame_count' due to merging.
    pub out_frame_count: size_t,

    /// Muxer to assemble the WebP bitstream.
    pub mux: *mut WebPMux,
    /// Error string. Empty if no error.
    pub error_str: [c_char; ERROR_STR_MAX_LENGTH],
}

// -----------------------------------------------------------------------------
// Life of WebPAnimEncoder object.

const DELTA_INFINITY: i64 = 1i64 << 32;
const KEYFRAME_NONE: c_int = -1;

/// Reset the counters in the WebPAnimEncoder.
fn reset_counters(enc: &mut WebPAnimEncoder) {
    enc.start = 0;
    enc.count = 0;
    enc.flush_count = 0;
    enc.best_delta = DELTA_INFINITY;
    enc.keyframe = KEYFRAME_NONE;
}

fn disable_keyframes(enc_options: &mut WebPAnimEncoderOptions) {
    enc_options.kmax = c_int::MAX;
    enc_options.kmin = enc_options.kmax - 1;
}

const MAX_CACHED_FRAMES: c_int = 30;

fn sanitize_encoder_options(enc_options: &mut WebPAnimEncoderOptions) {
    let mut print_warning = enc_options.verbose;

    if enc_options.minimize_size != 0 {
        disable_keyframes(enc_options);
    }

    if enc_options.kmax == 1 {
        // All frames will be keyframes.
        enc_options.kmin = 0;
        enc_options.kmax = 0;
        return;
    } else if enc_options.kmax <= 0 {
        disable_keyframes(enc_options);
        print_warning = 0;
    }

    if enc_options.kmin >= enc_options.kmax {
        enc_options.kmin = enc_options.kmax - 1;
        if print_warning != 0 {
            eprintln!("WARNING: Setting kmin = {}, so that kmin < kmax.", enc_options.kmin);
        }
    } else {
        let kmin_limit = enc_options.kmax / 2 + 1;
        if enc_options.kmin < kmin_limit && kmin_limit < enc_options.kmax {
            // This ensures that enc.keyframe + kmin >= kmax is always true. So, we
            // can flush all the frames in the 'count_since_key_frame == kmax' case.
            enc_options.kmin = kmin_limit;
            if print_warning != 0 {
                eprintln!(
                    "WARNING: Setting kmin = {}, so that kmin >= kmax / 2 + 1.",
                    enc_options.kmin
                );
            }
        }
    }
    // Limit the max number of frames that are allocated.
    // Note: kmax >= 2 here, so 'kmax - MAX_CACHED_FRAMES' cannot overflow (unlike
    // 'kmax - kmin' for a very negative user-provided kmin).
    if enc_options.kmin < enc_options.kmax - MAX_CACHED_FRAMES {
        enc_options.kmin = enc_options.kmax - MAX_CACHED_FRAMES;
        if print_warning != 0 {
            eprintln!(
                "WARNING: Setting kmin = {}, so that kmax - kmin <= {}.",
                enc_options.kmin, MAX_CACHED_FRAMES
            );
        }
    }
    debug_assert!(enc_options.kmin < enc_options.kmax);
}

fn default_encoder_options() -> WebPAnimEncoderOptions {
    let mut enc_options = WebPAnimEncoderOptions {
        anim_params: WebPMuxAnimParams { loop_count: 0, bgcolor: 0xffffffff }, // White.
        minimize_size: 0,
        kmin: 0,
        kmax: 0,
        allow_mixed: 0,
        verbose: 0,
        padding: [0; 4],
    };
    disable_keyframes(&mut enc_options);
    enc_options
}

/// Internal, version-checked, entry point.
///
/// # Safety
///
/// The caller must ensure that, if `enc_options` is non-null, it is properly aligned,
/// valid for writes of `size_of::<WebPAnimEncoderOptions>()` bytes within a single live
/// allocation for the duration of the call, and not aliased by any other reference or
/// concurrent access.
#[must_use]
#[unsafe(export_name = prefix!(WebPAnimEncoderOptionsInitInternal))]
pub unsafe extern "C" fn WebPAnimEncoderOptionsInitInternal(
    enc_options: *mut WebPAnimEncoderOptions,
    abi_version: c_int,
) -> c_int {
    if enc_options.is_null() || webp_abi_is_incompatible(abi_version, WEBP_MUX_ABI_VERSION) {
        return 0;
    }
    // SAFETY: `enc_options` is non-null (checked above), properly aligned, valid for writes
    // of `size_of::<WebPAnimEncoderOptions>()` bytes within a single live allocation, and
    // unaliased per `# Safety`.
    unsafe { ptr::write(enc_options, default_encoder_options()) };
    1
}

/// This value is used to match a later call to WebPReplaceTransparentPixels(),
/// making it a no-op for lossless (see WebPEncode()).
const TRANSPARENT_COLOR: u32 = 0x00000000;

unsafe fn clear_rectangle(
    picture: *mut WebPPicture,
    left: c_int,
    top: c_int,
    width: c_int,
    height: c_int,
) {
    unsafe {
        for j in top..(top + height) {
            let dst = (*picture).argb.offset((j as isize) * ((*picture).argb_stride as isize));
            for i in left..(left + width) {
                *dst.offset(i as isize) = TRANSPARENT_COLOR;
            }
        }
    }
}

/// Clears the specified rectangle in `picture` to `TRANSPARENT_COLOR`, or the
/// entire picture if `rect` is `None`.
///
/// # Safety
///
/// The caller must ensure that for the duration of this call:
/// - `picture` is non-null, properly aligned, initialized, and valid for reads
///   and writes of `size_of::<WebPPicture>()` bytes within a single live
///   allocation.
/// - Letting `(left, top, width, height)` be
///   `(rect.x_offset, rect.y_offset, rect.width, rect.height)` when `rect` is
///   `Some`, or `(0, 0, (*picture).width, (*picture).height)` when `None`,
///   `top + height` and `left + width` do not overflow `c_int`.
/// - If `height > 0`, `(*picture).argb` is non-null and properly aligned for
///   `u32`, and for every `j in top..(top + height)`, the row offset
///   `(j as isize) * ((*picture).argb_stride as isize)` and every pixel offset
///   `i in left..(left + width)` from that row stay within `isize` bounds and
///   within the single live `(*picture).argb` allocation, with exclusive write
///   access to all written pixels.
unsafe fn webp_util_clear_pic(picture: *mut WebPPicture, rect: Option<&FrameRectangle>) {
    if let Some(rect) = rect {
        // SAFETY: The caller guarantees `picture` is valid, `rect` bounds do
        // not overflow `c_int`, and `(*picture).argb` is aligned and valid for
        // exclusive writes over `rect` with stride `(*picture).argb_stride`
        // for the duration of this call.
        unsafe {
            clear_rectangle(picture, rect.x_offset, rect.y_offset, rect.width, rect.height);
        }
    } else {
        // SAFETY: The caller guarantees `picture` is valid for reads of
        // `width`/`height` and `(*picture).argb` is aligned and valid for
        // exclusive writes over `0..width` by `0..height` with stride
        // `(*picture).argb_stride` for the duration of this call.
        unsafe {
            clear_rectangle(picture, 0, 0, (*picture).width, (*picture).height);
        }
    }
}

fn mark_no_error(enc: &mut WebPAnimEncoder) {
    enc.error_str[0] = 0; // Empty string.
}

fn mark_error(enc: &mut WebPAnimEncoder, str: &CStr) {
    // SAFETY: `enc.error_str` has length `ERROR_STR_MAX_LENGTH` and `str` is NUL-terminated.
    unsafe {
        if snprintf(enc.error_str.as_mut_ptr(), ERROR_STR_MAX_LENGTH, c"%s.".as_ptr(), str.as_ptr())
            < 0
        {
            debug_assert!(false); // FIX ME!
        }
    }
}

fn mark_error2(enc: &mut WebPAnimEncoder, str: &CStr, error_code: c_int) {
    // SAFETY: `enc.error_str` has length `ERROR_STR_MAX_LENGTH` and `str` is NUL-terminated.
    unsafe {
        if snprintf(
            enc.error_str.as_mut_ptr(),
            ERROR_STR_MAX_LENGTH,
            c"%s: %d.".as_ptr(),
            str.as_ptr(),
            error_code,
        ) < 0
        {
            debug_assert!(false); // FIX ME!
        }
    }
}

/// Internal, version-checked, entry point.
///
/// # Safety
///
/// The caller must ensure that if `enc_options` is non-null, it is properly
/// aligned, initialized, and valid for shared reads of
/// `size_of::<WebPAnimEncoderOptions>()` bytes for the duration of this call.
#[must_use]
#[unsafe(export_name = prefix!(WebPAnimEncoderNewInternal))]
pub unsafe extern "C" fn WebPAnimEncoderNewInternal(
    width: c_int,
    height: c_int,
    enc_options: *const WebPAnimEncoderOptions,
    abi_version: c_int,
) -> *mut WebPAnimEncoder {
    if webp_abi_is_incompatible(abi_version, WEBP_MUX_ABI_VERSION) {
        return ptr::null_mut();
    }
    if width <= 0 || height <= 0 || (width as u64 * height as u64) >= MAX_IMAGE_AREA as u64 {
        return ptr::null_mut();
    }

    let enc_ptr =
        webp_safe_calloc(1, mem::size_of::<WebPAnimEncoder>() as size_t) as *mut WebPAnimEncoder;
    if enc_ptr.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `enc_ptr` is non-null (checked above) and points to a single live, exclusively
    // owned allocation from `webp_safe_calloc` of `size_of::<WebPAnimEncoder>()` bytes with
    // `ALLOC_ALIGN` (`align_of::<MaxAlign>() >= align_of::<WebPAnimEncoder>()`), valid for
    // reads and writes. All-zero bytes form a valid, initialized `WebPAnimEncoder` (every
    // field is a primitive integer, raw pointer, null-pointer-optimized `Option<extern "C" fn>`,
    // or `#[repr(C)]` enum where `0` is a valid discriminant). `enc_ptr` is not used again.
    let enc = unsafe { &mut *enc_ptr };
    mark_no_error(enc);

    // Dimensions and options.
    enc.canvas_width = width;
    enc.canvas_height = height;

    if !enc_options.is_null() {
        // SAFETY: By `WebPAnimEncoderNewInternal`'s `# Safety` contract,
        // non-null `enc_options` is properly aligned, initialized, and valid
        // for shared reads of `size_of::<WebPAnimEncoderOptions>()` bytes.
        enc.options = unsafe { std::ptr::read(enc_options) };
        sanitize_encoder_options(&mut enc.options);
    } else {
        enc.options = default_encoder_options();
    }

    // Canvas buffers.
    let init_ok = webp_picture_init(&mut enc.curr_canvas_copy) != 0
        && webp_picture_init(&mut enc.prev_canvas) != 0
        && webp_picture_init(&mut enc.canvas_carryover) != 0;
    if !init_ok {
        // SAFETY: `enc` is exclusively owned and not used after `goto_error`.
        return unsafe { goto_error(enc) };
    }
    enc.curr_canvas_copy.width = width;
    enc.curr_canvas_copy.height = height;
    enc.curr_canvas_copy.use_argb = 1;
    // SAFETY: Each canvas field is initialized and exclusively owned by `enc`.
    let alloc_ok = unsafe { WebPPictureAlloc(&mut enc.curr_canvas_copy) } != 0
        && unsafe { WebPPictureCopy(&mut enc.curr_canvas_copy, &mut enc.prev_canvas) } != 0
        && unsafe { WebPPictureCopy(&mut enc.curr_canvas_copy, &mut enc.canvas_carryover) } != 0;
    if !alloc_ok {
        // SAFETY: `enc` is exclusively owned and not used after `goto_error`.
        return unsafe { goto_error(enc) };
    }
    // SAFETY: `enc.canvas_carryover` was just allocated by `WebPPictureCopy`
    // with `width > 0`, `height > 0`, and `width * height < MAX_IMAGE_AREA`,
    // so `argb` is non-null, `u32`-aligned, and valid for exclusive writes over
    // `0..width` by `0..height` with stride `argb_stride` for this call.
    unsafe { webp_util_clear_pic(&mut enc.canvas_carryover, None) };
    enc.curr_canvas_copy_modified = 1;

    // Allocate for the whole canvas so that it can be reused for any subframe.
    enc.candidate_carryover_mask =
        webp_safe_malloc((width as u64) * (height as u64), mem::size_of::<u8>() as size_t)
            as *mut u8;
    if enc.candidate_carryover_mask.is_null() {
        // SAFETY: `enc` is exclusively owned and not used after `goto_error`.
        return unsafe { goto_error(enc) };
    }
    enc.best_candidate_carryover_mask =
        webp_safe_malloc((width as u64) * (height as u64), mem::size_of::<u8>() as size_t)
            as *mut u8;
    if enc.best_candidate_carryover_mask.is_null() {
        // SAFETY: `enc` is exclusively owned and not used after `goto_error`.
        return unsafe { goto_error(enc) };
    }

    // Encoded frames.
    reset_counters(enc);
    // Note: one extra storage is for the previous frame.
    enc.size = (enc.options.kmax - enc.options.kmin + 1) as size_t;
    // We need space for at least 2 frames. But when kmin, kmax are both zero,
    // enc->size will be 1. So we handle that special case below.
    if enc.size < 2 {
        enc.size = 2;
    }
    enc.encoded_frames = webp_safe_calloc(enc.size as u64, mem::size_of::<EncodedFrame>() as size_t)
        as *mut EncodedFrame;
    if enc.encoded_frames.is_null() {
        // SAFETY: `enc` is exclusively owned and not used after `goto_error`.
        return unsafe { goto_error(enc) };
    }

    enc.mux = webp_mux_new();
    if enc.mux.is_null() {
        // SAFETY: `enc` is exclusively owned and not used after `goto_error`.
        return unsafe { goto_error(enc) };
    }

    enc.count_since_key_frame = 0;
    enc.first_timestamp = 0;
    enc.prev_timestamp = 0;
    enc.prev_candidate_undecided = 0;
    enc.is_first_frame = 1;
    enc.got_null_frame = 0;

    return enc; // All OK.

    #[inline(always)]
    unsafe fn goto_error(enc: *mut WebPAnimEncoder) -> *mut WebPAnimEncoder {
        // SAFETY: Caller guarantees `enc` is exclusively owned for teardown.
        unsafe { WebPAnimEncoderDelete(enc) };
        ptr::null_mut()
    }
}

/// Release the data contained by 'encoded_frame'.
///
/// # Safety
///
/// The caller must ensure that `encoded_frame.sub_frame.bitstream.bytes` and
/// `encoded_frame.key_frame.bitstream.bytes` are each either null or point to a
/// live allocation of at least their respective `size` bytes allocated by
/// `WebPMalloc` (or `webp_safe_malloc`) that has not yet been freed and is not
/// aliased by another owner.
unsafe fn frame_release(encoded_frame: &mut EncodedFrame) {
    // SAFETY: The caller guarantees both bitstream `bytes` pointers are null or
    // valid owned `WebPMalloc` allocations of at least `size` bytes, and `&mut`
    // guarantees exclusive, aligned, dereferenceable access to each `WebPData`.
    unsafe {
        webp_data_clear(&mut encoded_frame.sub_frame.bitstream);
        webp_data_clear(&mut encoded_frame.key_frame.bitstream);
    }
    *encoded_frame = EncodedFrame::default();
}

/// Deletes the WebPAnimEncoder object.
/// Parameters:
///   enc - (in/out) object to be deleted
///
/// # Safety
///
/// The caller must ensure that `enc` is either null or a live, properly
/// aligned, initialized `WebPAnimEncoder` created by
/// `WebPAnimEncoderNewInternal`, valid for exclusive reads and writes of
/// `size_of::<WebPAnimEncoder>()` bytes, not previously deleted, and not used
/// after this call.
#[unsafe(export_name = prefix!(WebPAnimEncoderDelete))]
pub unsafe extern "C" fn WebPAnimEncoderDelete(enc: *mut WebPAnimEncoder) {
    if enc.is_null() {
        return;
    }
    // SAFETY: By `WebPAnimEncoderDelete`'s `# Safety` contract, non-null `enc`
    // was created by `WebPAnimEncoderNewInternal` (`webp_safe_calloc`), is
    // aligned, initialized, valid for reads and writes of
    // `size_of::<WebPAnimEncoder>()` bytes, and exclusively owned for teardown.
    // `enc` is not accessed again until after `enc_ref`'s last use.
    let enc_ref = unsafe { &mut *enc };
    // SAFETY: `curr_canvas_copy` is an initialized `WebPPicture` owned by `enc_ref`.
    unsafe { WebPPictureFree(&mut enc_ref.curr_canvas_copy) };
    // SAFETY: `prev_canvas` is an initialized `WebPPicture` owned by `enc_ref`.
    unsafe { WebPPictureFree(&mut enc_ref.prev_canvas) };
    // SAFETY: `canvas_carryover` is an initialized `WebPPicture` owned by `enc_ref`.
    unsafe { WebPPictureFree(&mut enc_ref.canvas_carryover) };
    webp_safe_free(enc_ref.candidate_carryover_mask as *mut c_void);
    webp_safe_free(enc_ref.best_candidate_carryover_mask as *mut c_void);
    if !enc_ref.encoded_frames.is_null() {
        for i in 0..enc_ref.size {
            // SAFETY: `enc_ref.encoded_frames` is a live `webp_safe_calloc`
            // allocation of `enc_ref.size` zero-initialized `EncodedFrame`s, so
            // index `i` is non-null, aligned, initialized, and exclusively
            // accessible during teardown; its bitstreams are null or owned
            // `WebPMalloc` buffers.
            unsafe { frame_release(&mut *enc_ref.encoded_frames.add(i)) };
        }
        webp_safe_free(enc_ref.encoded_frames as *mut c_void);
    }
    // SAFETY: `enc_ref.mux` is null or an owned `WebPMux` from `webp_mux_new`.
    unsafe { WebPMuxDelete(enc_ref.mux) };
    webp_safe_free(enc.cast::<c_void>());
}

// -----------------------------------------------------------------------------
// Frame addition.

/// Returns cached frame at the given 'position'.
///
/// # Safety
///
/// `enc.encoded_frames` must point to an allocation of at least `enc.size`
/// `EncodedFrame`s and `enc.start + position < enc.size`.
unsafe fn get_frame(enc: &WebPAnimEncoder, position: size_t) -> *mut EncodedFrame {
    debug_assert!(enc.start + position < enc.size);
    // SAFETY: Caller guarantees `enc.start + position < enc.size` within `enc.encoded_frames`.
    unsafe { enc.encoded_frames.offset((enc.start + position) as isize) }
}

type ComparePixelsFunc = unsafe fn(*const u32, c_int, *const u32, c_int, c_int, c_int) -> bool;

/// Returns true if 'length' number of pixels in 'src' and 'dst' are equal,
/// assuming the given step sizes between pixels.
/// 'max_allowed_diff' is unused and only there to allow function pointer use.
#[inline(always)]
unsafe fn compare_pixels_lossless(
    mut src: *const u32,
    src_step: c_int,
    mut dst: *const u32,
    dst_step: c_int,
    length: c_int,
    max_allowed_diff: c_int,
) -> bool {
    unsafe {
        let _ = max_allowed_diff;
        debug_assert!(length > 0);
        for _ in 0..length {
            if *src != *dst {
                return false;
            }
            src = src.offset(src_step as isize);
            dst = dst.offset(dst_step as isize);
        }
        true
    }
}

/// Helper to check if each channel in 'src' and 'dst' is at most off by
/// 'max_allowed_diff'.
#[inline(always)]
fn pixels_are_similar(src: u32, dst: u32, max_allowed_diff: c_int) -> bool {
    if max_allowed_diff < 0 {
        return false;
    }
    let max_diff = max_allowed_diff.saturating_mul(255) as u32;
    let src_a = (src >> 24) & 0xff;
    let src_r = (src >> 16) & 0xff;
    let src_g = (src >> 8) & 0xff;
    let src_b = (src >> 0) & 0xff;
    let dst_a = (dst >> 24) & 0xff;
    let dst_r = (dst >> 16) & 0xff;
    let dst_g = (dst >> 8) & 0xff;
    let dst_b = (dst >> 0) & 0xff;

    src_a == dst_a
        && ((src_r as i32 - dst_r as i32).abs() as u32) * dst_a <= max_diff
        && ((src_g as i32 - dst_g as i32).abs() as u32) * dst_a <= max_diff
        && ((src_b as i32 - dst_b as i32).abs() as u32) * dst_a <= max_diff
}

/// Returns true if 'length' number of pixels in 'src' and 'dst' are within an
/// error bound, assuming the given step sizes between pixels.
#[inline(always)]
unsafe fn compare_pixels_lossy(
    mut src: *const u32,
    src_step: c_int,
    mut dst: *const u32,
    dst_step: c_int,
    length: c_int,
    max_allowed_diff: c_int,
) -> bool {
    unsafe {
        debug_assert!(length > 0);
        for _ in 0..length {
            if !pixels_are_similar(*src, *dst, max_allowed_diff) {
                return false;
            }
            src = src.offset(src_step as isize);
            dst = dst.offset(dst_step as isize);
        }
        true
    }
}

unsafe fn is_empty_rect(rect: *const FrameRectangle) -> bool {
    unsafe { (*rect).width == 0 || (*rect).height == 0 }
}

fn quality_to_max_diff(quality: f32) -> c_int {
    let val = ((quality as f64) / 100.0).powf(0.5);
    let max_diff = 31.0 * (1.0 - val) + 1.0 * val;
    (max_diff + 0.5) as c_int
}

/// Assumes that an initial valid guess of change rectangle 'rect' is passed.
unsafe fn minimize_change_rectangle(
    src: *const WebPPicture,
    dst: *const WebPPicture,
    rect: *mut FrameRectangle,
    is_lossless: c_int,
    quality: f32,
) {
    unsafe {
        let compare_pixels: ComparePixelsFunc =
            if is_lossless != 0 { compare_pixels_lossless } else { compare_pixels_lossy };
        let max_allowed_diff_lossy = quality_to_max_diff(quality);
        let max_allowed_diff = if is_lossless != 0 { 0 } else { max_allowed_diff_lossy };

        // Assumption/correctness checks.
        debug_assert!((*src).width == (*dst).width && (*src).height == (*dst).height);
        debug_assert!((*rect).x_offset + (*rect).width <= (*dst).width);
        debug_assert!((*rect).y_offset + (*rect).height <= (*dst).height);
        if is_empty_rect(rect) {
            return goto_no_change(rect);
        }

        // Left boundary.
        for i in (*rect).x_offset..(*rect).x_offset + (*rect).width {
            let src_argb = (*src)
                .argb
                .offset(((*rect).y_offset as isize) * ((*src).argb_stride as isize) + (i as isize));
            let dst_argb = (*dst)
                .argb
                .offset(((*rect).y_offset as isize) * ((*dst).argb_stride as isize) + (i as isize));
            if compare_pixels(
                src_argb,
                (*src).argb_stride,
                dst_argb,
                (*dst).argb_stride,
                (*rect).height,
                max_allowed_diff,
            ) {
                (*rect).width -= 1; // Redundant column.
                (*rect).x_offset += 1;
            } else {
                break;
            }
        }
        if (*rect).width == 0 {
            return goto_no_change(rect);
        }

        // Right boundary.
        for i in (0..(*rect).x_offset + (*rect).width).rev() {
            if i < (*rect).x_offset {
                break;
            }
            let src_argb = (*src)
                .argb
                .offset(((*rect).y_offset as isize) * ((*src).argb_stride as isize) + (i as isize));
            let dst_argb = (*dst)
                .argb
                .offset(((*rect).y_offset as isize) * ((*dst).argb_stride as isize) + (i as isize));
            if compare_pixels(
                src_argb,
                (*src).argb_stride,
                dst_argb,
                (*dst).argb_stride,
                (*rect).height,
                max_allowed_diff,
            ) {
                (*rect).width -= 1; // Redundant column.
            } else {
                break;
            }
        }
        if (*rect).width == 0 {
            return goto_no_change(rect);
        }

        // Top boundary.
        for j in (*rect).y_offset..(*rect).y_offset + (*rect).height {
            let src_argb = (*src)
                .argb
                .offset((j as isize) * ((*src).argb_stride as isize) + ((*rect).x_offset as isize));
            let dst_argb = (*dst)
                .argb
                .offset((j as isize) * ((*dst).argb_stride as isize) + ((*rect).x_offset as isize));
            if compare_pixels(src_argb, 1, dst_argb, 1, (*rect).width, max_allowed_diff) {
                (*rect).height -= 1; // Redundant row.
                (*rect).y_offset += 1;
            } else {
                break;
            }
        }
        if (*rect).height == 0 {
            return goto_no_change(rect);
        }

        // Bottom boundary.
        for j in (0..(*rect).y_offset + (*rect).height).rev() {
            if j < (*rect).y_offset {
                break;
            }
            let src_argb = (*src)
                .argb
                .offset((j as isize) * ((*src).argb_stride as isize) + ((*rect).x_offset as isize));
            let dst_argb = (*dst)
                .argb
                .offset((j as isize) * ((*dst).argb_stride as isize) + ((*rect).x_offset as isize));
            if compare_pixels(src_argb, 1, dst_argb, 1, (*rect).width, max_allowed_diff) {
                (*rect).height -= 1; // Redundant row.
            } else {
                break;
            }
        }
        if (*rect).height == 0 {
            return goto_no_change(rect);
        }

        if is_empty_rect(rect) {
            return goto_no_change(rect);
        }

        #[inline(always)]
        unsafe fn goto_no_change(rect: *mut FrameRectangle) {
            unsafe {
                (*rect).x_offset = 0;
                (*rect).y_offset = 0;
                (*rect).width = 0;
                (*rect).height = 0;
            }
        }
    }
}

/// Snap rectangle to even offsets (and adjust dimensions if needed).
#[inline(always)]
unsafe fn snap_to_even_offsets(rect: *mut FrameRectangle) {
    unsafe {
        (*rect).width += (*rect).x_offset & 1;
        (*rect).height += (*rect).y_offset & 1;
        (*rect).x_offset &= !1;
        (*rect).y_offset &= !1;
    }
}

#[repr(C)]
struct SubFrameParams {
    /// Should try this set of parameters.
    pub should_try: c_int,
    /// Frame with empty rectangle can be skipped.
    pub empty_rect_allowed: c_int,
    /// Frame rectangle for lossless compression.
    pub rect_ll: FrameRectangle,
    /// subframe pic for lossless compression.
    pub sub_frame_ll: WebPPicture,
    /// Frame rectangle for lossy compression.
    /// Could be smaller than 'rect_ll' as pixels
    /// with small diffs can be ignored.
    pub rect_lossy: FrameRectangle,
    /// subframe pic for lossy compression.
    pub sub_frame_lossy: WebPPicture,
}

#[must_use]
unsafe fn sub_frame_params_init(
    params: *mut SubFrameParams,
    should_try: c_int,
    empty_rect_allowed: c_int,
) -> bool {
    unsafe {
        (*params).should_try = should_try;
        (*params).empty_rect_allowed = empty_rect_allowed;
        if webp_picture_init(&mut (*params).sub_frame_ll) == 0
            || webp_picture_init(&mut (*params).sub_frame_lossy) == 0
        {
            return false;
        }
        true
    }
}

unsafe fn sub_frame_params_free(params: *mut SubFrameParams) {
    unsafe {
        WebPPictureFree(&mut (*params).sub_frame_ll);
        WebPPictureFree(&mut (*params).sub_frame_lossy);
    }
}

/// Given previous and current canvas, picks the optimal rectangle for the
/// current frame based on 'is_lossless' and other parameters. Assumes that the
/// initial guess 'rect' is valid.
#[must_use]
unsafe fn get_sub_rect(
    prev_canvas: *const WebPPicture,
    curr_canvas: *const WebPPicture,
    is_key_frame: c_int,
    is_first_frame: c_int,
    empty_rect_allowed: c_int,
    is_lossless: c_int,
    quality: f32,
    rect: *mut FrameRectangle,
    sub_frame: *mut WebPPicture,
) -> c_int {
    unsafe {
        if is_key_frame == 0 || is_first_frame != 0 {
            // Optimize frame rectangle.
            // Note: This behaves as expected for first frame, as 'prev_canvas' is
            // initialized to a fully transparent canvas in the beginning.
            minimize_change_rectangle(prev_canvas, curr_canvas, rect, is_lossless, quality);
        }

        if is_empty_rect(rect) {
            if empty_rect_allowed != 0 {
                // No need to get 'sub_frame'.
                return 1;
            } else {
                // Force a 1x1 rectangle.
                (*rect).width = 1;
                (*rect).height = 1;
                debug_assert!((*rect).x_offset == 0);
                debug_assert!((*rect).y_offset == 0);
            }
        }

        snap_to_even_offsets(rect);
        WebPPictureView(
            curr_canvas,
            (*rect).x_offset,
            (*rect).y_offset,
            (*rect).width,
            (*rect).height,
            sub_frame,
        )
    }
}

/// Picks optimal frame rectangle for both lossless and lossy compression. The
/// initial guess for frame rectangles will be the full canvas.
#[must_use]
unsafe fn get_sub_rects(
    prev_canvas: *const WebPPicture,
    curr_canvas: *const WebPPicture,
    is_key_frame: c_int,
    is_first_frame: c_int,
    quality: f32,
    params: *mut SubFrameParams,
) -> c_int {
    unsafe {
        // Lossless frame rectangle.
        (*params).rect_ll.x_offset = 0;
        (*params).rect_ll.y_offset = 0;
        (*params).rect_ll.width = (*curr_canvas).width;
        (*params).rect_ll.height = (*curr_canvas).height;
        if get_sub_rect(
            prev_canvas,
            curr_canvas,
            is_key_frame,
            is_first_frame,
            (*params).empty_rect_allowed,
            1,
            quality,
            &mut (*params).rect_ll,
            &mut (*params).sub_frame_ll,
        ) == 0
        {
            return 0;
        }
        // Lossy frame rectangle.
        (*params).rect_lossy = (*params).rect_ll; // seed with lossless rect.
        get_sub_rect(
            prev_canvas,
            curr_canvas,
            is_key_frame,
            is_first_frame,
            (*params).empty_rect_allowed,
            0,
            quality,
            &mut (*params).rect_lossy,
            &mut (*params).sub_frame_lossy,
        )
    }
}

#[inline(always)]
fn clip(v: i64, min_v: c_int, max_v: c_int) -> c_int {
    if v < min_v as i64 {
        min_v
    } else if v > max_v as i64 {
        max_v
    } else {
        v as c_int
    }
}

/// Validates that 'picture' has valid dimensions, colorspace, strides, and
/// allocated plane buffers.
#[must_use]
unsafe fn validate_allocated_picture(picture: *const WebPPicture) -> c_int {
    unsafe {
        let mut view: WebPPicture = mem::zeroed();
        if picture.is_null() {
            return 0;
        }
        WebPPictureView(picture, 0, 0, (*picture).width, (*picture).height, &mut view)
    }
}

/// Picks the optimal rectangle between two pictures, starting with initial
/// values of offsets and dimensions that are passed in. The initial
/// values will be clipped, if necessary, to make sure the rectangle is
/// within the canvas. "use_argb" must be true for both pictures.
/// Parameters:
///   prev_canvas, curr_canvas - (in) two input pictures to compare.
///   is_lossless, quality - (in) encoding settings.
///   x_offset, y_offset, width, height - (in/out) rectangle between the two
///                                                input pictures.
/// Returns true on success.
#[must_use]
#[unsafe(export_name = prefix!(WebPAnimEncoderRefineRect))]
pub unsafe extern "C" fn webp_anim_encoder_refine_rect(
    prev_canvas: *const WebPPicture,
    curr_canvas: *const WebPPicture,
    is_lossless: c_int,
    quality: f32,
    x_offset: *mut c_int,
    y_offset: *mut c_int,
    width: *mut c_int,
    height: *mut c_int,
) -> c_int {
    unsafe {
        let mut rect = FrameRectangle { x_offset: 0, y_offset: 0, width: 0, height: 0 };
        if validate_allocated_picture(prev_canvas) == 0
            || validate_allocated_picture(curr_canvas) == 0
            || (*prev_canvas).width != (*curr_canvas).width
            || (*prev_canvas).height != (*curr_canvas).height
            || (*prev_canvas).use_argb == 0
            || (*curr_canvas).use_argb == 0
            || x_offset.is_null()
            || y_offset.is_null()
            || width.is_null()
            || height.is_null()
            || *width <= 0
            || *height <= 0
            || !(quality >= 0.0 && quality <= 100.0)
        {
            return 0;
        }
        let right = clip(*x_offset as i64 + *width as i64, 0, (*curr_canvas).width);
        let left = clip(*x_offset as i64, 0, (*curr_canvas).width);
        let bottom = clip(*y_offset as i64 + *height as i64, 0, (*curr_canvas).height);
        let top = clip(*y_offset as i64, 0, (*curr_canvas).height);
        rect.x_offset = left;
        rect.y_offset = top;
        rect.width = clip((right - left) as i64, 0, (*curr_canvas).width - rect.x_offset);
        rect.height = clip((bottom - top) as i64, 0, (*curr_canvas).height - rect.y_offset);
        minimize_change_rectangle(prev_canvas, curr_canvas, &mut rect, is_lossless, quality);
        snap_to_even_offsets(&mut rect);
        *x_offset = rect.x_offset;
        *y_offset = rect.y_offset;
        *width = rect.width;
        *height = rect.height;
        1
    }
}

/// Disposes the previous frame rectangle on `curr_canvas` if `dispose_method`
/// is `WebpMuxDisposeBackground`.
///
/// # Safety
///
/// The caller must ensure that for the duration of this call:
/// - `rect` is either null or properly aligned, initialized, and valid for
///   shared reads of `size_of::<FrameRectangle>()` bytes.
/// - When `dispose_method == WebpMuxDisposeBackground as c_int`, `curr_canvas`
///   and `rect` (if non-null) satisfy the `# Safety` contract of
///   `webp_util_clear_pic` (non-null, aligned, initialized `WebPPicture` valid
///   for reads and writes of `size_of::<WebPPicture>()` bytes, non-overflowing
///   rectangle bounds, and `u32`-aligned `argb` valid for exclusive writes over
///   the cleared region with stride `(*curr_canvas).argb_stride`).
unsafe fn dispose_frame_rectangle(
    dispose_method: c_int,
    rect: *const FrameRectangle,
    curr_canvas: *mut WebPPicture,
) {
    debug_assert!(!rect.is_null());
    if dispose_method == WebPMuxAnimDispose::WebpMuxDisposeBackground as c_int {
        // SAFETY: By `dispose_frame_rectangle`'s `# Safety` contract, `rect`
        // (if non-null) is aligned, initialized, and valid for shared reads of
        // `size_of::<FrameRectangle>()` bytes for the duration of this call.
        let rect_ref = unsafe { rect.as_ref() };
        // SAFETY: By `dispose_frame_rectangle`'s `# Safety` contract,
        // `curr_canvas` and `rect_ref` satisfy `webp_util_clear_pic`'s
        // preconditions for the duration of this call.
        unsafe { webp_util_clear_pic(curr_canvas, rect_ref) };
    }
}

unsafe fn rect_area(rect: *const FrameRectangle) -> size_t {
    unsafe { (*rect).width as size_t * (*rect).height as size_t }
}

#[must_use]
unsafe fn is_lossless_blending_possible(
    src: *const WebPPicture,
    dst: *const WebPPicture,
    rect: *const FrameRectangle,
) -> bool {
    unsafe {
        debug_assert!((*src).width == (*dst).width && (*src).height == (*dst).height);
        debug_assert!((*rect).x_offset + (*rect).width <= (*dst).width);
        debug_assert!((*rect).y_offset + (*rect).height <= (*dst).height);
        for j in (*rect).y_offset..(*rect).y_offset + (*rect).height {
            for i in (*rect).x_offset..(*rect).x_offset + (*rect).width {
                let src_pixel = *(*src)
                    .argb
                    .offset((j as isize) * ((*src).argb_stride as isize) + (i as isize));
                let dst_pixel = *(*dst)
                    .argb
                    .offset((j as isize) * ((*dst).argb_stride as isize) + (i as isize));
                let dst_alpha = dst_pixel >> 24;
                if dst_alpha != 0xff && src_pixel != dst_pixel {
                    // In this case, if we use blending, we can't attain the desired
                    // 'dst_pixel' value for this pixel. So, blending is not possible.
                    return false;
                }
            }
        }
        true
    }
}

#[must_use]
unsafe fn is_lossy_blending_possible(
    src: *const WebPPicture,
    dst: *const WebPPicture,
    rect: *const FrameRectangle,
    quality: f32,
) -> bool {
    unsafe {
        let max_allowed_diff_lossy = quality_to_max_diff(quality);
        debug_assert!((*src).width == (*dst).width && (*src).height == (*dst).height);
        debug_assert!((*rect).x_offset + (*rect).width <= (*dst).width);
        debug_assert!((*rect).y_offset + (*rect).height <= (*dst).height);
        for j in (*rect).y_offset..(*rect).y_offset + (*rect).height {
            for i in (*rect).x_offset..(*rect).x_offset + (*rect).width {
                let src_pixel = *(*src)
                    .argb
                    .offset((j as isize) * ((*src).argb_stride as isize) + (i as isize));
                let dst_pixel = *(*dst)
                    .argb
                    .offset((j as isize) * ((*dst).argb_stride as isize) + (i as isize));
                let dst_alpha = dst_pixel >> 24;
                if dst_alpha != 0xff
                    && !pixels_are_similar(src_pixel, dst_pixel, max_allowed_diff_lossy)
                {
                    // In this case, if we use blending, we can't attain the desired
                    // 'dst_pixel' value for this pixel. So, blending is not possible.
                    return false;
                }
            }
        }
        true
    }
}

/// For pixels in 'rect', replace those pixels in 'dst' that are same as 'src' by
/// transparent pixels.
/// Returns true if at least one pixel gets modified.
/// Remember the modified pixel locations as 1s in carryover_mask.
#[must_use]
unsafe fn increase_transparency(
    src: *const WebPPicture,
    rect: *const FrameRectangle,
    dst: *mut WebPPicture,
    carryover_mask: *mut u8,
) -> c_int {
    unsafe {
        let mut modified = 0;
        // carryover_mask spans over the rect part of the canvas.
        let mut carryover_row = carryover_mask;
        debug_assert!(!src.is_null() && !dst.is_null() && !rect.is_null());
        debug_assert!((*src).width == (*dst).width && (*src).height == (*dst).height);
        for j in (*rect).y_offset..(*rect).y_offset + (*rect).height {
            let psrc = (*src).argb.offset((j as isize) * ((*src).argb_stride as isize));
            let pdst = (*dst).argb.offset((j as isize) * ((*dst).argb_stride as isize));
            for i in (*rect).x_offset..(*rect).x_offset + (*rect).width {
                if *psrc.offset(i as isize) == *pdst.offset(i as isize)
                    && *pdst.offset(i as isize) != TRANSPARENT_COLOR
                {
                    *pdst.offset(i as isize) = TRANSPARENT_COLOR;
                    *carryover_row.offset((i - (*rect).x_offset) as isize) = 1;
                    modified = 1;
                }
            }
            carryover_row = carryover_row.offset((*rect).width as isize);
        }
        modified
    }
}

/// Replace similar blocks of pixels by a 'see-through' transparent block
/// with uniform average color.
/// Assumes lossy compression is being used.
/// Returns true if at least one pixel gets modified.
/// Remember the modified pixel locations as 1s in carryover_mask.
#[must_use]
unsafe fn flatten_similar_blocks(
    src: *const WebPPicture,
    rect: *const FrameRectangle,
    dst: *mut WebPPicture,
    quality: f32,
    carryover_mask: *mut u8,
) -> c_int {
    unsafe {
        let max_allowed_diff_lossy = quality_to_max_diff(quality);
        let mut modified = 0;
        let block_size = 8;
        let y_start = ((*rect).y_offset + block_size) & !(block_size - 1);
        let y_end = ((*rect).y_offset + (*rect).height) & !(block_size - 1);
        let x_start = ((*rect).x_offset + block_size) & !(block_size - 1);
        let x_end = ((*rect).x_offset + (*rect).width) & !(block_size - 1);
        // carryover_mask spans over the rect part of the canvas.
        let mut carryover_mask_row = carryover_mask.offset(
            ((y_start - (*rect).y_offset) as isize) * ((*rect).width as isize)
                + ((x_start - (*rect).x_offset) as isize),
        );

        debug_assert!(!src.is_null() && !dst.is_null() && !rect.is_null());
        debug_assert!((*src).width == (*dst).width && (*src).height == (*dst).height);
        debug_assert!((block_size & (block_size - 1)) == 0); // must be a power of 2

        // Iterate over each block and count similar pixels.
        for j in (y_start..y_end).step_by(block_size as usize) {
            let mut carryover_mask_block = carryover_mask_row;
            for i in (x_start..x_end).step_by(block_size as usize) {
                let mut cnt = 0;
                let mut avg_r = 0;
                let mut avg_g = 0;
                let mut avg_b = 0;
                let psrc =
                    (*src).argb.offset((j as isize) * ((*src).argb_stride as isize) + (i as isize));
                let pdst =
                    (*dst).argb.offset((j as isize) * ((*dst).argb_stride as isize) + (i as isize));
                for y in 0..block_size {
                    for x in 0..block_size {
                        let src_pixel = *psrc
                            .offset((x as isize) + (y as isize) * ((*src).argb_stride as isize));
                        let alpha = src_pixel >> 24;
                        if alpha == 0xff
                            && pixels_are_similar(
                                src_pixel,
                                *pdst.offset(
                                    (x as isize) + (y as isize) * ((*dst).argb_stride as isize),
                                ),
                                max_allowed_diff_lossy,
                            )
                        {
                            cnt += 1;
                            avg_r += (src_pixel >> 16) & 0xff;
                            avg_g += (src_pixel >> 8) & 0xff;
                            avg_b += (src_pixel >> 0) & 0xff;
                        }
                    }
                }
                // If we have a fully similar block, we replace it with an
                // average transparent block. This compresses better in lossy mode.
                if cnt == block_size * block_size {
                    let color = (0x00 << 24)
                        | (((avg_r / cnt as u32) << 16)
                            | ((avg_g / cnt as u32) << 8)
                            | ((avg_b / cnt as u32) << 0));
                    for y in 0..block_size {
                        for x in 0..block_size {
                            *pdst.offset(
                                (x as isize) + (y as isize) * ((*dst).argb_stride as isize),
                            ) = color;
                            *carryover_mask_block
                                .offset((y as isize) * ((*rect).width as isize) + (x as isize)) = 1;
                        }
                    }
                    modified = 1;
                }
                carryover_mask_block = carryover_mask_block.offset(block_size as isize);
            }
            carryover_mask_row =
                carryover_mask_row.offset((block_size as isize) * ((*rect).width as isize));
        }
        modified
    }
}

#[must_use]
unsafe fn encode_frame(
    config: *const WebPConfig,
    pic: *mut WebPPicture,
    memory: *mut WebPMemoryWriter,
) -> c_int {
    unsafe {
        (*pic).use_argb = 1;
        (*pic).writer = Some(WebPMemoryWrite);
        (*pic).custom_ptr = memory as *mut c_void;
        if WebPEncode(config, pic) == 0 {
            return 0;
        }
        1
    }
}

/// Struct representing a candidate encoded frame including its metadata.
#[repr(C)]
#[derive(Default)]
struct Candidate {
    /// Encoded bytes.
    pub mem: WebPMemoryWriter,
    pub info: WebPMuxFrameInfo,
    /// Coordinates and dimensions of this candidate.
    pub rect: FrameRectangle,
    /// True if at least one pixel in rect is carried over from the previous frame,
    /// meaning at least one pixel was set to fully transparent and this frame is blended.
    /// If this is true, such pixels are marked as 1s in
    /// WebPAnimEncoder::candidate_carryover_mask.
    pub carries_over: c_int,
}

/// Generates a candidate encoded frame given a picture and metadata.
unsafe fn encode_candidate(
    sub_frame: *mut WebPPicture,
    rect: *const FrameRectangle,
    encoder_config: *const WebPConfig,
    use_blending: c_int,
    candidate: *mut Candidate,
) -> WebPEncodingError {
    unsafe {
        let mut config = std::ptr::read(encoder_config);
        let mut error_code = WebPEncodingError::Vp8EncOk;
        debug_assert!(!candidate.is_null());
        ptr::write(candidate, Candidate::default());

        // Set frame rect and info.
        (*candidate).rect = *rect;
        (*candidate).info.id = WebPChunkId::WebpChunkAnmf;
        (*candidate).info.x_offset = (*rect).x_offset;
        (*candidate).info.y_offset = (*rect).y_offset;
        (*candidate).info.dispose_method = WebPMuxAnimDispose::WebpMuxDisposeNone; // Set later.
        (*candidate).info.blend_method = if use_blending != 0 {
            WebPMuxAnimBlend::WebpMuxBlend
        } else {
            WebPMuxAnimBlend::WebpMuxNoBlend
        };
        (*candidate).info.duration = 0; // Set in next call to WebPAnimEncoderAdd().

        // Encode picture.
        WebPMemoryWriterInit(&mut (*candidate).mem);

        if config.lossless == 0 && use_blending != 0 {
            // Disable filtering to avoid blockiness in reconstructed frames at the
            // time of decoding.
            config.autofilter = 0;
            config.filter_strength = 0;
        }
        if encode_frame(&config, sub_frame, &mut (*candidate).mem) == 0 {
            error_code = (*sub_frame).error_code;
            WebPMemoryWriterClear(&mut (*candidate).mem);
            return error_code;
        }

        error_code
    }
}

unsafe fn copy_current_canvas(enc: *mut WebPAnimEncoder) {
    unsafe {
        if (*enc).curr_canvas_copy_modified != 0 {
            WebPCopyPixels((*enc).curr_canvas, &mut (*enc).curr_canvas_copy);
            (*enc).curr_canvas_copy.progress_hook = (*(*enc).curr_canvas).progress_hook;
            (*enc).curr_canvas_copy.user_data = (*(*enc).curr_canvas).user_data;
            (*enc).curr_canvas_copy_modified = 0;
        }
    }
}

unsafe fn get_encoded_data(memory: *const WebPMemoryWriter, encoded_data: *mut WebPData) {
    unsafe {
        (*encoded_data).bytes = (*memory).mem;
        (*encoded_data).size = (*memory).size;
    }
}

/// Opposite of SetPreviousDisposeMethod().
///
/// # Safety
/// - `enc` must be non-null, properly aligned, and point to an initialized `WebPAnimEncoder` valid
///   for reads for the duration of this call.
/// - `(*enc).count >= 2` and `(*enc).start + ((*enc).count - 2) < (*enc).size`.
/// - `(*enc).encoded_frames` must be non-null, properly aligned, and point to an allocation of at
///   least `(*enc).size` initialized `EncodedFrame` elements valid for reads.
unsafe fn get_previous_dispose_method(enc: *const WebPAnimEncoder) -> WebPMuxAnimDispose {
    // SAFETY: By the function's `# Safety` contract, `enc` is valid for reads
    // and `(*enc).count >= 2`, so `position = (*enc).count - 2` does not
    // underflow and `(*enc).start + position < (*enc).size` is an in-bounds
    // initialized element of `(*enc).encoded_frames` for `get_frame` and
    // dereferencing `prev_enc_frame`.
    unsafe {
        debug_assert!((*enc).count >= 2); // As current and previous frames are in enc.
        let position = (*enc).count - 2;
        let prev_enc_frame = get_frame(&*enc, position);
        if (*prev_enc_frame).is_key_frame != 0 {
            (*prev_enc_frame).key_frame.dispose_method
        } else {
            (*prev_enc_frame).sub_frame.dispose_method
        }
    }
}

/// Sets dispose method of the previous frame to be 'dispose_method'.
///
/// # Safety
/// - `enc` must be non-null, properly aligned, and point to an initialized `WebPAnimEncoder` valid
///   for reads and writes for the duration of this call.
/// - `(*enc).count >= 2` and `(*enc).start + ((*enc).count - 2) < (*enc).size`.
/// - `(*enc).encoded_frames` must be non-null, properly aligned, and point to an allocation of at
///   least `(*enc).size` initialized `EncodedFrame` elements, with exclusive access to the frame at
///   `(*enc).start + ((*enc).count - 2)`.
unsafe fn set_previous_dispose_method(
    enc: *mut WebPAnimEncoder,
    dispose_method: WebPMuxAnimDispose,
) {
    // SAFETY: By the function's `# Safety` contract, `enc` is valid and
    // `(*enc).count >= 2`, so `position = (*enc).count - 2` does not underflow
    // and `get_frame(enc, position)` returns a valid, uniquely accessed pointer
    // to an initialized `EncodedFrame` in `(*enc).encoded_frames`. Creating
    // `&mut` to `sub_frame` or `key_frame` and writing `(*prev_info)` are
    // therefore valid and unaliased.
    unsafe {
        debug_assert!((*enc).count >= 2); // As current and previous frames are in enc.
        let position = (*enc).count - 2;
        let prev_enc_frame = get_frame(&*enc, position);

        if (*enc).prev_candidate_undecided != 0 {
            debug_assert!(dispose_method == WebPMuxAnimDispose::WebpMuxDisposeNone);
            (*prev_enc_frame).sub_frame.dispose_method = dispose_method;
            (*prev_enc_frame).key_frame.dispose_method = dispose_method;
        } else {
            let prev_info = if (*prev_enc_frame).is_key_frame != 0 {
                &mut (*prev_enc_frame).key_frame as *mut WebPMuxFrameInfo
            } else {
                &mut (*prev_enc_frame).sub_frame as *mut WebPMuxFrameInfo
            };
            (*prev_info).dispose_method = dispose_method;
        }
    }
}

/// Pick the candidate encoded frame with smallest size and release other
/// candidates.
/// TODO(later): Perhaps a rough SSIM/PSNR produced by the encoder should
/// also be a criteria, in addition to sizes.
unsafe fn pick_best_candidate(
    enc: *mut WebPAnimEncoder,
    candidate: *mut Candidate,
    dispose_method: WebPMuxAnimDispose,
    is_key_frame: c_int,
    best_candidate: *mut *mut Candidate,
    encoded_frame: *mut EncodedFrame,
) {
    unsafe {
        if (*best_candidate).is_null() || (*candidate).mem.size < (**best_candidate).mem.size {
            let dst = if is_key_frame != 0 {
                &mut (*encoded_frame).key_frame as *mut WebPMuxFrameInfo
            } else {
                &mut (*encoded_frame).sub_frame as *mut WebPMuxFrameInfo
            };
            *dst = std::ptr::read(&(*candidate).info);
            get_encoded_data(&((*candidate).mem), &mut (*dst).bitstream);
            if is_key_frame == 0 {
                // Note: Previous dispose method only matters for non-keyframes.
                // Also, we don't want to modify previous dispose method that was
                // selected when a non keyframe was assumed.
                set_previous_dispose_method(enc, dispose_method);

                (*enc).best_candidate_carries_over = (*candidate).carries_over;
                if (*candidate).carries_over != 0 {
                    // Save the best_candidate_carryover_mask to be able to generate the
                    // canvas_carryover of the next frame later in case this candidate stays
                    // the best one.
                    // Note: The canvas_carryover could contain the pixel values with loss
                    //       due to quantization as if they were decoded, to even better
                    //       estimate which areas of the canvas should be explicitly encoded
                    //       at each frame. Setting WebPConfig::show_compressed=1 is a way
                    //       to approximate this. That works poorly: in lossy mode most
                    //       areas of the decoded canvas change because of quantization loss
                    //       in a frame, resulting in the encoder trying to explicitly
                    //       encode most of the following frame because most of the areas
                    //       differ significantly between the previous decoded canvas and
                    //       the current original canvas. This repeats for all frames,
                    //       resulting in a very large encoded file for no visible benefit.
                    //       The canvas carryover approach seems to fix
                    //       https://issues.webmproject.org/42340478 while still staying
                    //       close enough to the old behavior (only looking at the previous
                    //       and current original input frames) to not break everything.
                    // Save candidate_carryover_mask as best_candidate_carryover_mask by
                    // swapping the two buffers.
                    let tmp_carryover_mask = (*enc).best_candidate_carryover_mask;
                    (*enc).best_candidate_carryover_mask = (*enc).candidate_carryover_mask;
                    (*enc).candidate_carryover_mask = tmp_carryover_mask;
                }
            }

            // Release the memory of the previous best candidate if any.
            if !(*best_candidate).is_null() {
                WebPMemoryWriterClear(&mut (**best_candidate).mem);
            }
            *best_candidate = candidate;
        } else {
            // Release the memory of the current candidate which is not the best one.
            WebPMemoryWriterClear(&mut (*candidate).mem);
        }
    }
}

const LL_DISP_NONE: usize = 0;
const LL_DISP_BG: usize = 1;
const LOSSY_DISP_NONE: usize = 2;
const LOSSY_DISP_BG: usize = 3;
const CANDIDATE_COUNT: usize = 4;

const MIN_COLORS_LOSSY: c_int = 31; // Don't try lossy below this threshold.
const MAX_COLORS_LOSSLESS: c_int = 194; // Don't try lossless above this threshold.

/// Generates candidates for a given dispose method given pre-filled subframe
/// 'params'.
unsafe fn generate_candidates(
    enc: *mut WebPAnimEncoder,
    candidates: *mut Candidate,
    dispose_method: WebPMuxAnimDispose,
    canvas_carryover_disposed: *const WebPPicture,
    is_lossless: c_int,
    is_key_frame: c_int,
    params: *mut SubFrameParams,
    config_ll: *const WebPConfig,
    config_lossy: *const WebPConfig,
    best_candidate: *mut *mut Candidate,
    encoded_frame: *mut EncodedFrame,
) -> WebPEncodingError {
    unsafe {
        let mut error_code = WebPEncodingError::Vp8EncOk;
        let is_dispose_none =
            if dispose_method == WebPMuxAnimDispose::WebpMuxDisposeNone { 1 } else { 0 };
        let candidate_ll = if is_dispose_none != 0 {
            candidates.offset(LL_DISP_NONE as isize)
        } else {
            candidates.offset(LL_DISP_BG as isize)
        };
        let candidate_lossy = if is_dispose_none != 0 {
            candidates.offset(LOSSY_DISP_NONE as isize)
        } else {
            candidates.offset(LOSSY_DISP_BG as isize)
        };
        let curr_canvas = &mut (*enc).curr_canvas_copy as *mut WebPPicture;
        let canvas_carryover = if is_dispose_none != 0 {
            &(*enc).canvas_carryover as *const WebPPicture
        } else {
            canvas_carryover_disposed
        };

        copy_current_canvas(enc);
        let use_blending_ll = if is_key_frame == 0
            && is_lossless_blending_possible(canvas_carryover, curr_canvas, &(*params).rect_ll)
        {
            1
        } else {
            0
        };
        let use_blending_lossy = if is_key_frame == 0
            && is_lossy_blending_possible(
                canvas_carryover,
                curr_canvas,
                &(*params).rect_lossy,
                (*config_lossy).quality,
            ) {
            1
        } else {
            0
        };

        let evaluate_ll;
        let evaluate_lossy;

        // Pick candidates to be tried.
        if (*enc).options.allow_mixed == 0 {
            evaluate_ll = is_lossless;
            evaluate_lossy = if is_lossless != 0 { 0 } else { 1 };
        } else if (*enc).options.minimize_size != 0 {
            evaluate_ll = 1;
            evaluate_lossy = 1;
        } else {
            // Use a heuristic for trying lossless and/or lossy compression.
            let num_colors = webp_get_color_palette(&mut (*params).sub_frame_ll, ptr::null_mut());
            evaluate_ll = if num_colors < MAX_COLORS_LOSSLESS { 1 } else { 0 };
            evaluate_lossy = if num_colors >= MIN_COLORS_LOSSY { 1 } else { 0 };
        }

        // Generate candidates.
        if evaluate_ll != 0 {
            copy_current_canvas(enc);
            if use_blending_ll != 0 {
                // Reset the whole carryover mask to "all pixels are explicitly encoded in
                // this current frame".
                memset(
                    (*enc).candidate_carryover_mask as *mut c_void,
                    0,
                    rect_area(&(*params).rect_ll),
                );
                (*enc).curr_canvas_copy_modified = increase_transparency(
                    canvas_carryover,
                    &(*params).rect_ll,
                    curr_canvas,
                    (*enc).candidate_carryover_mask,
                );
            }
            error_code = encode_candidate(
                &mut (*params).sub_frame_ll,
                &(*params).rect_ll,
                config_ll,
                use_blending_ll,
                candidate_ll,
            );
            if error_code != WebPEncodingError::Vp8EncOk {
                return error_code;
            }
            (*candidate_ll).carries_over = (*enc).curr_canvas_copy_modified;
            // WebPEncode() clears the RGB bits of fully transparent pixels in
            // lossless mode when exact=0, modifying curr_canvas_copy in-place.
            (*enc).curr_canvas_copy_modified = 1;
            pick_best_candidate(
                enc,
                candidate_ll,
                dispose_method,
                is_key_frame,
                best_candidate,
                encoded_frame,
            );
        }
        if evaluate_lossy != 0 {
            copy_current_canvas(enc);
            if use_blending_lossy != 0 {
                // Reset the whole carryover mask to "all pixels are explicitly encoded in
                // this current frame".
                memset(
                    (*enc).candidate_carryover_mask as *mut c_void,
                    0,
                    rect_area(&(*params).rect_lossy),
                );
                (*enc).curr_canvas_copy_modified = flatten_similar_blocks(
                    canvas_carryover,
                    &(*params).rect_lossy,
                    curr_canvas,
                    (*config_lossy).quality,
                    (*enc).candidate_carryover_mask,
                );
            }
            error_code = encode_candidate(
                &mut (*params).sub_frame_lossy,
                &(*params).rect_lossy,
                config_lossy,
                use_blending_lossy,
                candidate_lossy,
            );
            if error_code != WebPEncodingError::Vp8EncOk {
                return error_code;
            }
            (*candidate_lossy).carries_over = (*enc).curr_canvas_copy_modified;
            (*enc).curr_canvas_copy_modified = 1;
            pick_best_candidate(
                enc,
                candidate_lossy,
                dispose_method,
                is_key_frame,
                best_candidate,
                encoded_frame,
            );
        }
        error_code
    }
}

#[must_use]
unsafe fn increase_previous_duration(enc: *mut WebPAnimEncoder, duration: c_int) -> c_int {
    unsafe {
        let position = (*enc).count - 1;
        let prev_enc_frame = get_frame(&*enc, position);

        debug_assert!((*enc).count >= 1);
        debug_assert!(
            (*prev_enc_frame).is_key_frame == 0
                || (*prev_enc_frame).sub_frame.duration == (*prev_enc_frame).key_frame.duration
        );
        debug_assert!(
            (*prev_enc_frame).sub_frame.duration
                == ((*prev_enc_frame).sub_frame.duration & (MAX_DURATION as c_int - 1))
        );
        assert_eq!(duration, duration & (MAX_DURATION as c_int - 1));

        let new_duration = (*prev_enc_frame).sub_frame.duration + duration;
        if new_duration >= MAX_DURATION as c_int {
            // Special case.
            // Separate out previous frame from earlier merged frames to avoid overflow.
            // We add a 1x1 transparent frame for the previous frame, with blending on.
            let rect = FrameRectangle { x_offset: 0, y_offset: 0, width: 1, height: 1 };
            let lossless_1x1_bytes: [u8; 28] = [
                0x52, 0x49, 0x46, 0x46, 0x14, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
                0x38, 0x4c, 0x08, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00, 0x00, 0x10, 0x88, 0x88, 0x08,
            ];
            let lossless_1x1 = WebPData {
                bytes: lossless_1x1_bytes.as_ptr(),
                size: mem::size_of_val(&lossless_1x1_bytes) as size_t,
            };
            let lossy_1x1_bytes: [u8; 72] = [
                0x52, 0x49, 0x46, 0x46, 0x40, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
                0x38, 0x58, 0x0a, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x41, 0x4c, 0x50, 0x48, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x56, 0x50,
                0x38, 0x20, 0x18, 0x00, 0x00, 0x00, 0x30, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x01, 0x00,
                0x01, 0x00, 0x02, 0x00, 0x34, 0x25, 0xa4, 0x00, 0x03, 0x70, 0x00, 0xfe, 0xfb, 0xfd,
                0x50, 0x00,
            ];
            let lossy_1x1 = WebPData {
                bytes: lossy_1x1_bytes.as_ptr(),
                size: mem::size_of_val(&lossy_1x1_bytes) as size_t,
            };
            let can_use_lossless =
                (*enc).last_config.lossless != 0 || (*enc).options.allow_mixed != 0;
            let curr_enc_frame = get_frame(&*enc, (*enc).count);
            (*curr_enc_frame).is_key_frame = 0;
            (*curr_enc_frame).sub_frame.id = WebPChunkId::WebpChunkAnmf;
            (*curr_enc_frame).sub_frame.x_offset = 0;
            (*curr_enc_frame).sub_frame.y_offset = 0;
            (*curr_enc_frame).sub_frame.dispose_method = WebPMuxAnimDispose::WebpMuxDisposeNone;
            (*curr_enc_frame).sub_frame.blend_method = WebPMuxAnimBlend::WebpMuxBlend;
            (*curr_enc_frame).sub_frame.duration = duration;
            if !webp_data_copy(
                if can_use_lossless { &lossless_1x1 } else { &lossy_1x1 },
                &mut (*curr_enc_frame).sub_frame.bitstream,
            ) {
                return 0;
            }
            (*enc).count += 1;
            (*enc).count_since_key_frame += 1;
            if (*enc).keyframe != KEYFRAME_NONE {
                // Freeze the already chosen keyframe before flushing all previous frames.
                (*enc).count_since_key_frame = (*enc).count as c_int - 1 - (*enc).keyframe;
                (*enc).best_delta = DELTA_INFINITY;
                (*enc).keyframe = KEYFRAME_NONE;
            }
            (*enc).flush_count = (*enc).count - 1;
            (*enc).prev_candidate_undecided = 0;
            (*enc).prev_rect = rect;
        } else {
            // Regular case.
            // Increase duration of the previous frame by 'duration'.
            (*prev_enc_frame).sub_frame.duration = new_duration;
            (*prev_enc_frame).key_frame.duration = new_duration;
        }
        1
    }
}

/// Copies the pixels that are identical in 'a' and 'b' to 'dst'.
unsafe fn copy_identical_pixels(
    a: *const WebPPicture,
    b: *const WebPPicture,
    dst: *mut WebPPicture,
) {
    unsafe {
        let width = (*a).width;
        let height = (*a).height;
        let mut row_a = (*a).argb;
        let mut row_b = (*b).argb;
        let mut row_dst = (*dst).argb;
        debug_assert!((*a).width == (*b).width && (*a).height == (*b).height);
        debug_assert!((*a).width == (*dst).width && (*a).height == (*dst).height);
        debug_assert!((*a).use_argb != 0 && (*b).use_argb != 0 && (*dst).use_argb != 0);

        for _ in 0..height {
            for i in 0..width {
                if *row_a.offset(i as isize) == *row_b.offset(i as isize) {
                    *row_dst.offset(i as isize) = *row_a.offset(i as isize);
                }
            }
            row_a = row_a.offset((*a).argb_stride as isize);
            row_b = row_b.offset((*b).argb_stride as isize);
            row_dst = row_dst.offset((*dst).argb_stride as isize);
        }
    }
}

/// Copies the pixels where 'mask' is 0 from 'src' to 'dst'.
unsafe fn copy_masked_pixels(src: *const WebPPicture, mask: *const u8, dst: *mut WebPPicture) {
    unsafe {
        let width = (*src).width;
        let height = (*src).height;
        let mut row_src = (*src).argb;
        let mut row_mask = mask;
        let mut row_dst = (*dst).argb;
        debug_assert!((*src).width == (*dst).width && (*src).height == (*dst).height);
        debug_assert!((*src).use_argb != 0 && (*dst).use_argb != 0);

        for _ in 0..height {
            for i in 0..width {
                if *row_mask.offset(i as isize) == 0 {
                    *row_dst.offset(i as isize) = *row_src.offset(i as isize);
                }
            }
            row_src = row_src.offset((*src).argb_stride as isize);
            row_mask = row_mask.offset(width as isize);
            row_dst = row_dst.offset((*dst).argb_stride as isize);
        }
    }
}

/// Depending on the configuration, tries different compressions
/// (lossy/lossless), dispose methods, blending methods etc to encode the current
/// frame and outputs the best one in 'encoded_frame'.
/// 'frame_skipped' will be set to true if this frame should actually be skipped.
unsafe fn set_frame(
    enc: *mut WebPAnimEncoder,
    config: *const WebPConfig,
    is_key_frame: c_int,
    best_candidate_rect: *mut FrameRectangle,
    encoded_frame: *mut EncodedFrame,
    frame_skipped: *mut c_int,
) -> WebPEncodingError {
    unsafe {
        let mut error_code = WebPEncodingError::Vp8EncOk;
        let curr_canvas = &(*enc).curr_canvas_copy as *const WebPPicture;
        let canvas_carryover = &(*enc).canvas_carryover as *const WebPPicture;
        // canvas_carryover with the area corresponding to the previous frame disposed
        // to background color.
        let mut canvas_carryover_disposed: WebPPicture = mem::zeroed();
        let mut candidates: [Candidate; CANDIDATE_COUNT] = mem::zeroed();
        let mut best_candidate: *mut Candidate = ptr::null_mut();
        let is_lossless = (*config).lossless;
        let consider_lossless =
            if is_lossless != 0 || (*enc).options.allow_mixed != 0 { 1 } else { 0 };
        let consider_lossy =
            if is_lossless == 0 || (*enc).options.allow_mixed != 0 { 1 } else { 0 };
        let is_first_frame = (*enc).is_first_frame;

        // First frame cannot be skipped as there is no 'previous frame' to merge it
        // to. So, empty rectangle is not allowed for the first frame.
        let empty_rect_allowed_none = if is_first_frame != 0 { 0 } else { 1 };

        // Even if there is exact pixel match between 'disposed previous canvas' and
        // 'current canvas', we can't skip current frame, as there may not be exact
        // pixel match between 'previous canvas' and 'current canvas'. So, we don't
        // allow empty rectangle in this case.
        let empty_rect_allowed_bg = 0;

        // If current frame is a keyframe, dispose method of previous frame doesn't
        // matter, so we don't try dispose to background.
        // Also, if keyframe insertion is on, and previous frame could be picked as
        // either a subframe or a keyframe, then we can't be sure about what frame
        // rectangle would be disposed. In that case too, we don't try dispose to
        // background.
        let dispose_bg_possible =
            if is_key_frame == 0 && (*enc).prev_candidate_undecided == 0 { 1 } else { 0 };

        let mut dispose_none_params: SubFrameParams = mem::zeroed();
        let mut dispose_bg_params: SubFrameParams = mem::zeroed();

        let mut config_ll = std::ptr::read(config);
        let mut config_lossy = std::ptr::read(config);
        config_ll.lossless = 1;
        config_lossy.lossless = 0;
        (*enc).last_config = std::ptr::read(config);
        (*enc).last_config_reversed = if (*config).lossless != 0 {
            std::ptr::read(&config_lossy)
        } else {
            std::ptr::read(&config_ll)
        };
        *frame_skipped = 0;

        if webp_picture_init(&mut canvas_carryover_disposed) == 0 {
            return WebPEncodingError::Vp8EncErrorInvalidConfiguration;
        }
        if !sub_frame_params_init(&mut dispose_none_params, 1, empty_rect_allowed_none)
            || !sub_frame_params_init(&mut dispose_bg_params, 0, empty_rect_allowed_bg)
        {
            return WebPEncodingError::Vp8EncErrorInvalidConfiguration;
        }

        // Change-rectangle assuming previous frame was DISPOSE_NONE.
        if get_sub_rects(
            canvas_carryover,
            curr_canvas,
            is_key_frame,
            is_first_frame,
            config_lossy.quality,
            &mut dispose_none_params,
        ) == 0
        {
            error_code = WebPEncodingError::Vp8EncErrorInvalidConfiguration;
            return goto_err(
                error_code,
                canvas_carryover_disposed,
                dispose_none_params,
                dispose_bg_params,
            );
        }

        if (consider_lossless != 0 && is_empty_rect(&dispose_none_params.rect_ll))
            || (consider_lossy != 0 && is_empty_rect(&dispose_none_params.rect_lossy))
        {
            // Don't encode the frame at all. Instead, the duration of the previous
            // frame will be increased later.
            debug_assert!(empty_rect_allowed_none != 0);
            *frame_skipped = 1;
            return goto_end(
                canvas_carryover_disposed,
                dispose_none_params,
                dispose_bg_params,
                error_code,
            );
        }

        if dispose_bg_possible != 0 {
            // Change-rectangle assuming previous frame was DISPOSE_BACKGROUND.
            if WebPPictureCopy(canvas_carryover, &mut canvas_carryover_disposed) == 0 {
                error_code = WebPEncodingError::Vp8EncErrorOutOfMemory;
                return goto_err(
                    error_code,
                    canvas_carryover_disposed,
                    dispose_none_params,
                    dispose_bg_params,
                );
            }
            dispose_frame_rectangle(
                WebPMuxAnimDispose::WebpMuxDisposeBackground as c_int,
                &(*enc).prev_rect,
                &mut canvas_carryover_disposed,
            );

            if get_sub_rects(
                &canvas_carryover_disposed,
                curr_canvas,
                is_key_frame,
                is_first_frame,
                config_lossy.quality,
                &mut dispose_bg_params,
            ) == 0
            {
                error_code = WebPEncodingError::Vp8EncErrorInvalidConfiguration;
                return goto_err(
                    error_code,
                    canvas_carryover_disposed,
                    dispose_none_params,
                    dispose_bg_params,
                );
            }
            debug_assert!(!is_empty_rect(&dispose_bg_params.rect_ll));
            debug_assert!(!is_empty_rect(&dispose_bg_params.rect_lossy));

            if (*enc).options.minimize_size != 0 {
                // Try both dispose methods.
                dispose_bg_params.should_try = 1;
                dispose_none_params.should_try = 1;
            } else if (is_lossless != 0
                && rect_area(&dispose_bg_params.rect_ll) < rect_area(&dispose_none_params.rect_ll))
                || (is_lossless == 0
                    && rect_area(&dispose_bg_params.rect_lossy)
                        < rect_area(&dispose_none_params.rect_lossy))
            {
                dispose_bg_params.should_try = 1; // Pick DISPOSE_BACKGROUND.
                dispose_none_params.should_try = 0;
            }
        }

        if dispose_none_params.should_try != 0 {
            error_code = generate_candidates(
                enc,
                candidates.as_mut_ptr(),
                WebPMuxAnimDispose::WebpMuxDisposeNone,
                /* canvas_carryover_disposed= */ ptr::null(),
                is_lossless,
                is_key_frame,
                &mut dispose_none_params,
                &config_ll,
                &config_lossy,
                &mut best_candidate,
                encoded_frame,
            );
            if error_code != WebPEncodingError::Vp8EncOk {
                return goto_err(
                    error_code,
                    canvas_carryover_disposed,
                    dispose_none_params,
                    dispose_bg_params,
                );
            }
        }

        if dispose_bg_params.should_try != 0 {
            debug_assert!((*enc).is_first_frame == 0);
            debug_assert!(dispose_bg_possible != 0);
            error_code = generate_candidates(
                enc,
                candidates.as_mut_ptr(),
                WebPMuxAnimDispose::WebpMuxDisposeBackground,
                &canvas_carryover_disposed,
                is_lossless,
                is_key_frame,
                &mut dispose_bg_params,
                &config_ll,
                &config_lossy,
                &mut best_candidate,
                encoded_frame,
            );
            if error_code != WebPEncodingError::Vp8EncOk {
                return goto_err(
                    error_code,
                    canvas_carryover_disposed,
                    dispose_none_params,
                    dispose_bg_params,
                );
            }
        }

        debug_assert!(!best_candidate.is_null());
        *best_candidate_rect = (*best_candidate).rect;

        return goto_end(
            canvas_carryover_disposed,
            dispose_none_params,
            dispose_bg_params,
            error_code,
        );

        unsafe fn goto_err(
            error_code: WebPEncodingError,
            canvas_carryover_disposed: WebPPicture,
            dispose_none_params: SubFrameParams,
            dispose_bg_params: SubFrameParams,
        ) -> WebPEncodingError {
            unsafe {
                goto_end(
                    canvas_carryover_disposed,
                    dispose_none_params,
                    dispose_bg_params,
                    error_code,
                )
            }
        }

        unsafe fn goto_end(
            mut canvas_carryover_disposed: WebPPicture,
            mut dispose_none_params: SubFrameParams,
            mut dispose_bg_params: SubFrameParams,
            error_code: WebPEncodingError,
        ) -> WebPEncodingError {
            unsafe {
                WebPPictureFree(&mut canvas_carryover_disposed);
                sub_frame_params_free(&mut dispose_none_params);
                sub_frame_params_free(&mut dispose_bg_params);
                error_code
            }
        }
    }
}

/// Calculate the penalty incurred if we encode given frame as a keyframe
/// instead of a subframe.
unsafe fn key_frame_penalty(encoded_frame: *const EncodedFrame) -> i64 {
    unsafe {
        (*encoded_frame).key_frame.bitstream.size as i64
            - (*encoded_frame).sub_frame.bitstream.size as i64
    }
}

/// Encodes and caches the current canvas frame in `enc`.
///
/// # Safety
///
/// The caller must ensure that for the duration of this call:
/// - `enc` is non-null, properly aligned, initialized, and valid for reads and
///   writes of `size_of::<WebPAnimEncoder>()` bytes, with valid canvas buffers,
///   carryover masks, `(*enc).curr_canvas` (valid `WebPPicture`), and
///   `(*enc).encoded_frames` of length `(*enc).size` with
///   `(*enc).start + (*enc).count < (*enc).size`.
/// - When `(*enc).is_first_frame == 0`, `(*enc).count >= 1` on entry (so
///   `(*enc).count - 2` after incrementing does not underflow `size_t` in
///   `get_previous_dispose_method`/`set_previous_dispose_method`), and when
///   `(*enc).prev_candidate_undecided == 0`, `(*enc).prev_rect` stays within
///   canvas bounds for `dispose_frame_rectangle`.
/// - When `(*enc).keyframe != KEYFRAME_NONE`, `0 <= (*enc).keyframe` and
///   `(*enc).start + (*enc).keyframe as size_t < (*enc).size`.
/// - `config` is non-null, properly aligned, initialized, and valid for shared
///   reads of `size_of::<WebPConfig>()` bytes.
#[must_use]
unsafe fn cache_frame(enc: *mut WebPAnimEncoder, config: *const WebPConfig) -> c_int {
    let mut ok = 0;
    let mut frame_skipped = 0;
    let mut error_code: WebPEncodingError;
    // SAFETY: Caller guarantees `enc` is a valid `WebPAnimEncoder` pointer.
    let position = unsafe { (*enc).count };
    // SAFETY: Caller guarantees `(*enc).start + position < (*enc).size`.
    let encoded_frame = unsafe { get_frame(&*enc, position) };
    let mut best_key_candidate_rect = FrameRectangle::default();
    let mut best_sub_candidate_rect = FrameRectangle::default();
    let mut candidate_undecided: c_int;
    // SAFETY: Caller guarantees `enc` is valid and initialized.
    let orig_last_config = unsafe { std::ptr::read(&(*enc).last_config) };
    // SAFETY: Caller guarantees `enc` is valid and initialized.
    let orig_last_config_reversed = unsafe { std::ptr::read(&(*enc).last_config_reversed) };

    // SAFETY: Caller guarantees `enc` is valid for writes.
    unsafe { (*enc).count += 1 };
    // SAFETY: Caller guarantees `enc` is valid; when `is_first_frame == 0`,
    // a previous frame exists for `get_previous_dispose_method`.
    let is_first_frame = unsafe { (*enc).is_first_frame };
    let orig_prev_dispose = if is_first_frame == 0 {
        // SAFETY: `enc` is valid and `is_first_frame == 0`.
        unsafe { get_previous_dispose_method(enc) }
    } else {
        WebPMuxAnimDispose::WebpMuxDisposeNone
    };

    'end_block: {
        'skip_block: {
            if is_first_frame != 0 {
                // Add this as a keyframe.
                // SAFETY: Caller guarantees `enc`, `config`, and `encoded_frame` are valid.
                error_code = unsafe {
                    set_frame(
                        enc,
                        config,
                        1,
                        &mut best_key_candidate_rect,
                        encoded_frame,
                        &mut frame_skipped,
                    )
                };
                if error_code != WebPEncodingError::Vp8EncOk {
                    break 'end_block;
                }
                debug_assert!(frame_skipped == 0); // First frame can't be skipped, even if
                                                   // empty.
                                                   // SAFETY: Caller guarantees `enc` is valid for reads.
                debug_assert!(position == 0 && unsafe { (*enc).count } == 1);
                // SAFETY: `encoded_frame` and `enc` are valid for writes.
                unsafe {
                    (*encoded_frame).is_key_frame = 1;
                    (*enc).flush_count = 0;
                    (*enc).count_since_key_frame = 0;
                }
                candidate_undecided = 0;
            } else {
                // SAFETY: Caller guarantees `enc` is valid for reads and writes.
                unsafe { (*enc).count_since_key_frame += 1 };

                // When some parts of the current original input frame (curr_canvas) did not
                // change since the previous original input frame (prev_canvas), consider
                // the encoder already did its best job at encoding these parts, and there
                // is no need to explicitly encode these parts again. To avoid that, copy
                // these pixels from curr_canvas (or prev_canvas) to canvas_carryover so
                // that they are detected as unchanged in the SetFrame() implementation
                // below. If all parts are identical, the whole frame may be skipped.
                // TODO: Only allocate and use canvas_carryover for lossy and near-lossless.
                // SAFETY: Caller guarantees `prev_canvas`, `curr_canvas`, and
                // `canvas_carryover` are valid, disjoint `WebPPicture` buffers.
                unsafe {
                    copy_identical_pixels(
                        &(*enc).prev_canvas,
                        (*enc).curr_canvas,
                        &mut (*enc).canvas_carryover,
                    );
                }

                // SAFETY: Caller guarantees `enc` is valid for reads.
                let force_subframe = unsafe { (*enc).count_since_key_frame <= (*enc).options.kmin };
                if force_subframe {
                    // Add this as a frame rectangle.
                    // SAFETY: Caller guarantees `enc`, `config`, and `encoded_frame` are valid.
                    error_code = unsafe {
                        set_frame(
                            enc,
                            config,
                            0,
                            &mut best_sub_candidate_rect,
                            encoded_frame,
                            &mut frame_skipped,
                        )
                    };
                    if error_code != WebPEncodingError::Vp8EncOk {
                        break 'end_block;
                    }
                    if frame_skipped != 0 {
                        break 'skip_block;
                    }
                    // SAFETY: `encoded_frame` and `enc` are valid for writes.
                    unsafe {
                        (*encoded_frame).is_key_frame = 0;
                        (*enc).flush_count = (*enc).count - 1;
                    }
                    candidate_undecided = 0;
                } else {
                    // Add this as a frame rectangle to enc.
                    // TODO: Only try to encode a subframe when it can be used (for example
                    //       only when enc->count_since_key_frame < enc->options.kmax ||
                    //       enc->best_delta < DELTA_INFINITY).
                    //       frame_skipped should still be tested to keep exact same behavior.
                    // SAFETY: Caller guarantees `enc`, `config`, and `encoded_frame` are valid.
                    error_code = unsafe {
                        set_frame(
                            enc,
                            config,
                            0,
                            &mut best_sub_candidate_rect,
                            encoded_frame,
                            &mut frame_skipped,
                        )
                    };
                    if error_code != WebPEncodingError::Vp8EncOk {
                        break 'end_block;
                    }
                    if frame_skipped != 0 {
                        break 'skip_block;
                    }

                    // Add this as a keyframe to enc, too.
                    // SAFETY: Caller guarantees `enc`, `config`, and `encoded_frame` are valid.
                    error_code = unsafe {
                        set_frame(
                            enc,
                            config,
                            1,
                            &mut best_key_candidate_rect,
                            encoded_frame,
                            &mut frame_skipped,
                        )
                    };
                    if error_code != WebPEncodingError::Vp8EncOk {
                        break 'end_block;
                    }
                    debug_assert!(frame_skipped == 0); // keyframe cannot be an empty rectangle.

                    // Analyze size difference of the two variants.
                    // SAFETY: `encoded_frame` is a valid initialized `EncodedFrame`.
                    let curr_delta = unsafe { key_frame_penalty(encoded_frame) };
                    // SAFETY: Caller guarantees `enc` is valid for reads.
                    if curr_delta <= unsafe { (*enc).best_delta } {
                        // Pick this as the keyframe.
                        // SAFETY: Caller guarantees `enc` is valid; if `keyframe != KEYFRAME_NONE`,
                        // `keyframe` is a valid index in `encoded_frames`.
                        let prev_keyframe = unsafe { (*enc).keyframe };
                        if prev_keyframe != KEYFRAME_NONE {
                            // SAFETY: `prev_keyframe` is a valid cached frame index.
                            let old_keyframe = unsafe { get_frame(&*enc, prev_keyframe as size_t) };
                            // SAFETY: `old_keyframe` is a valid `EncodedFrame`.
                            debug_assert!(unsafe { (*old_keyframe).is_key_frame } != 0);
                            // SAFETY: `old_keyframe` is valid for writes.
                            unsafe { (*old_keyframe).is_key_frame = 0 };
                        }
                        // SAFETY: `encoded_frame` and `enc` are valid for writes.
                        unsafe {
                            (*encoded_frame).is_key_frame = 1;
                            (*enc).keyframe = position as c_int;
                            (*enc).best_delta = curr_delta;
                            (*enc).flush_count = (*enc).count - 1; // We can flush previous frames.
                        }
                        candidate_undecided = 1;
                    } else {
                        // SAFETY: `encoded_frame` is valid for writes.
                        unsafe { (*encoded_frame).is_key_frame = 0 };
                        candidate_undecided = 0;
                    }
                    // Note: We need '>=' below because when kmin and kmax are both zero,
                    // count_since_key_frame will always be > kmax.
                    // SAFETY: Caller guarantees `enc` is valid for reads.
                    if unsafe { (*enc).count_since_key_frame >= (*enc).options.kmax } {
                        // Start a new sequence of kmin subframes, followed by (kmax-kmin)
                        // candidate frames. Exactly one of these candidate frames will end up
                        // as a keyframe in the output encoded animation.
                        // SAFETY: Caller guarantees `enc` is valid for writes.
                        unsafe {
                            (*enc).count_since_key_frame = 0;
                            (*enc).best_delta = DELTA_INFINITY;
                            (*enc).keyframe = KEYFRAME_NONE;
                            // Flush all previous frames.
                            (*enc).flush_count = (*enc).count - 1;
                        }
                        // Freeze the previous candidate, whether it is a keyframe or not.
                        candidate_undecided = 0;
                    }
                }
            }

            // SAFETY: `encoded_frame` is a valid `EncodedFrame`.
            let is_key_frame = unsafe { (*encoded_frame).is_key_frame };
            if is_key_frame != 0 {
                // A keyframe does not carry any pixels over from previous frames.
                // SAFETY: `curr_canvas` and `canvas_carryover` are valid `WebPPicture`s.
                unsafe { WebPCopyPixels((*enc).curr_canvas, &mut (*enc).canvas_carryover) };
            } else {
                let curr_rect = &best_sub_candidate_rect;
                // SAFETY: All-zero bytes form a valid `WebPPicture`.
                let mut curr_canvas_in_curr_rect: WebPPicture = unsafe { mem::zeroed() };
                // SAFETY: All-zero bytes form a valid `WebPPicture`.
                let mut canvas_carryover_in_curr_rect: WebPPicture = unsafe { mem::zeroed() };

                // There is no carried over pixel in the disposed rectangle, if any.
                // Note that this could not have been done earlier because the decision to
                // dispose a frame is taken when encoding a next frame's candidate.
                // SAFETY: `enc` is valid and `is_first_frame == 0` on the subframe path.
                let prev_dispose_method = unsafe { get_previous_dispose_method(enc) };
                debug_assert!(
                    prev_dispose_method == WebPMuxAnimDispose::WebpMuxDisposeNone
                        // SAFETY: Caller guarantees `enc` is valid for reads.
                        || unsafe { (*enc).prev_candidate_undecided } == 0
                );
                // SAFETY: `(*enc).prev_rect` is an initialized `FrameRectangle` within
                // canvas bounds, and `(*enc).canvas_carryover` is a valid, disjoint
                // `WebPPicture` with `u32`-aligned `argb` buffer for exclusive writes.
                unsafe {
                    dispose_frame_rectangle(
                        prev_dispose_method as c_int,
                        &(*enc).prev_rect,
                        &mut (*enc).canvas_carryover,
                    );
                }

                // The pixels outside the current frame rectangle are not carried over.
                // Focus on the current frame rectangle.
                // SAFETY: `curr_canvas` and `canvas_carryover` are valid `WebPPicture`s
                // and the output view structs are fresh stack locals.
                let view_ok = unsafe {
                    WebPPictureView(
                        (*enc).curr_canvas,
                        curr_rect.x_offset,
                        curr_rect.y_offset,
                        curr_rect.width,
                        curr_rect.height,
                        &mut curr_canvas_in_curr_rect,
                    )
                } != 0
                    && unsafe {
                        WebPPictureView(
                            &mut (*enc).canvas_carryover,
                            curr_rect.x_offset,
                            curr_rect.y_offset,
                            curr_rect.width,
                            curr_rect.height,
                            &mut canvas_carryover_in_curr_rect,
                        )
                    } != 0;
                if !view_ok {
                    error_code = WebPEncodingError::Vp8EncErrorInvalidConfiguration;
                    break 'end_block;
                }

                // SAFETY: Caller guarantees `enc` is valid for reads.
                if unsafe { (*enc).best_candidate_carries_over } != 0 {
                    // Carry over the pixels that were set to fully transparent in the current
                    // frame (meaning they are left untouched in canvas_carryover). Copy the
                    // other pixels (the explicitly encoded ones) from the original input
                    // canvas (curr_canvas) to next frame's canvas_carryover.
                    // SAFETY: Both views cover `curr_rect` and `best_candidate_carryover_mask`
                    // has canvas-sized allocation.
                    unsafe {
                        copy_masked_pixels(
                            &curr_canvas_in_curr_rect,
                            (*enc).best_candidate_carryover_mask,
                            &mut canvas_carryover_in_curr_rect,
                        );
                    }
                } else {
                    // No pixel is carried over from previous frames, either because the
                    // current subframe is not blended, or because no pixel was set to
                    // TRANSPARENT_COLOR.
                    // SAFETY: Both views are valid `WebPPicture`s of matching dimensions.
                    unsafe {
                        WebPCopyPixels(
                            &curr_canvas_in_curr_rect,
                            &mut canvas_carryover_in_curr_rect,
                        );
                    }
                }
            }

            // Save the current frame environment as the previous frame environment for
            // the next call to this function.
            // SAFETY: `curr_canvas` and `prev_canvas` are valid `WebPPicture`s.
            unsafe { WebPCopyPixels((*enc).curr_canvas, &mut (*enc).prev_canvas) };
            // SAFETY: Caller guarantees `enc` is valid for writes.
            unsafe { (*enc).prev_candidate_undecided = candidate_undecided };
            if candidate_undecided != 0 {
                // The previous frame rectangle is not known for sure. Do not save it.
            } else {
                let prev_rect = if is_key_frame != 0 {
                    best_key_candidate_rect
                } else {
                    best_sub_candidate_rect
                };
                // SAFETY: Caller guarantees `enc` is valid for writes.
                unsafe { (*enc).prev_rect = prev_rect };
            }
            // SAFETY: Caller guarantees `enc` is valid for writes.
            unsafe { (*enc).is_first_frame = 0 };
        }

        ok = 1;
        // SAFETY: Caller guarantees `enc` is valid for reads and writes.
        unsafe { (*enc).in_frame_count += 1 };
    }

    if ok == 0 || frame_skipped != 0 {
        // SAFETY: `encoded_frame` was obtained from `get_frame(enc, position)`
        // within the live `(*enc).encoded_frames` `webp_safe_calloc` allocation,
        // so it is non-null, aligned, initialized, and exclusively accessible
        // here; its bitstreams are null or owned `WebPMalloc` buffers.
        unsafe { frame_release(&mut *encoded_frame) };
        if ok == 0 {
            // SAFETY: Caller guarantees `enc` is valid for writes.
            unsafe {
                (*enc).last_config = orig_last_config;
                (*enc).last_config_reversed = orig_last_config_reversed;
            }
            // SAFETY: Caller guarantees `enc` is valid for reads.
            if unsafe { (*enc).is_first_frame } == 0 {
                // SAFETY: `enc` is valid and `is_first_frame == 0`.
                unsafe { set_previous_dispose_method(enc, orig_prev_dispose) };
            }
            // SAFETY: Caller guarantees `enc` is valid for exclusive writes.
            mark_error2(
                unsafe { &mut *enc },
                c"ERROR adding frame. WebPEncodingError",
                error_code as c_int,
            );
        }
        // We reset some counters, as the frame addition failed/was skipped.
        // SAFETY: Caller guarantees `enc` is valid for reads and writes.
        unsafe {
            (*enc).count -= 1;
            if (*enc).is_first_frame == 0 {
                (*enc).count_since_key_frame -= 1;
            }
        }
    }
    // SAFETY: Caller guarantees `enc` and `(*enc).curr_canvas` are valid for writes.
    unsafe { (*(*enc).curr_canvas).error_code = error_code }; // report error_code
    debug_assert!(ok != 0 || error_code != WebPEncodingError::Vp8EncOk);
    ok
}

/// Flushes `(*enc).flush_count` ready frames into `(*enc).mux` and compacts the
/// remaining cached frames to the front of `(*enc).encoded_frames`.
///
/// # Safety
///
/// The caller must ensure `enc` is non-null, properly aligned, initialized, and
/// valid for exclusive reads and writes of `size_of::<WebPAnimEncoder>()` bytes
/// for the duration of this call, with `(*enc).mux` non-null and valid, and
/// `(*enc).encoded_frames` a live `webp_safe_calloc` allocation of `(*enc).size`
/// `EncodedFrame`s with `(*enc).start + (*enc).count <= (*enc).size` and
/// `(*enc).flush_count <= (*enc).count`.
#[must_use]
unsafe fn flush_frames(enc: *mut WebPAnimEncoder) -> c_int {
    // SAFETY: Caller guarantees `enc` is valid for reads.
    while unsafe { (*enc).flush_count } > 0 {
        // SAFETY: `flush_count > 0` implies `start < size`.
        let curr = unsafe { get_frame(&*enc, 0) };
        // SAFETY: `curr` points to an initialized `EncodedFrame` within `encoded_frames`.
        let info = unsafe {
            if (*curr).is_key_frame != 0 {
                &(*curr).key_frame as *const WebPMuxFrameInfo
            } else {
                &(*curr).sub_frame as *const WebPMuxFrameInfo
            }
        };
        // SAFETY: Caller guarantees `enc` is valid for reads.
        debug_assert!(unsafe { !(*enc).mux.is_null() });
        // SAFETY: `(*enc).mux` and `info` are valid for `WebPMuxPushFrame`.
        let err = unsafe { WebPMuxPushFrame((*enc).mux, info, 1) };
        if err != WebPMuxError::WebpMuxOk {
            // SAFETY: Caller guarantees `enc` is valid for exclusive writes.
            mark_error2(unsafe { &mut *enc }, c"ERROR adding frame. WebPMuxError", err as c_int);
            return 0;
        }
        // SAFETY: Caller guarantees `enc` is valid for reads.
        if unsafe { (*enc).options.verbose } != 0 {
            // SAFETY: `info` points to an initialized `WebPMuxFrameInfo` inside `*curr`.
            let (x_offset, y_offset, dispose_method, blend_method) = unsafe {
                ((*info).x_offset, (*info).y_offset, (*info).dispose_method, (*info).blend_method)
            };
            eprintln!(
                "INFO: Added frame. offset:{},{} dispose:{:?} blend:{:?}",
                x_offset, y_offset, dispose_method, blend_method
            );
        }
        // SAFETY: Caller guarantees `enc` is valid for writes.
        unsafe { (*enc).out_frame_count += 1 };
        // SAFETY: `curr` was obtained from `get_frame(enc, 0)` within the live
        // `(*enc).encoded_frames` `webp_safe_calloc` allocation, so it is
        // non-null, aligned, initialized, and exclusively accessible now that
        // `info` is no longer used; its bitstreams are null or owned
        // `WebPMalloc` buffers.
        unsafe { frame_release(&mut *curr) };
        // SAFETY: Caller guarantees `enc` is valid for reads and writes.
        unsafe {
            (*enc).start += 1;
            (*enc).flush_count -= 1;
            (*enc).count -= 1;
            if (*enc).keyframe != KEYFRAME_NONE {
                (*enc).keyframe -= 1;
            }
        }
    }

    // SAFETY: Caller guarantees `enc` is valid for reads.
    let (count, start) = unsafe { ((*enc).count, (*enc).start) };
    if count > 0 && start != 0 {
        // Move remaining frames starting at enc->start to index 0.
        for i in 0..count {
            let old_idx = start + i;
            let mut temp = EncodedFrame::default();
            // SAFETY: `i < old_idx < (*enc).size`, so both slots are distinct
            // elements within the live `(*enc).encoded_frames` allocation.
            unsafe {
                std::ptr::copy_nonoverlapping((*enc).encoded_frames.add(i), &mut temp, 1);
                std::ptr::copy_nonoverlapping(
                    (*enc).encoded_frames.add(old_idx),
                    (*enc).encoded_frames.add(i),
                    1,
                );
                std::ptr::copy_nonoverlapping(&temp, (*enc).encoded_frames.add(old_idx), 1);
            }
            // SAFETY: `old_idx < (*enc).size` is within the live
            // `(*enc).encoded_frames` `webp_safe_calloc` allocation, so the
            // slot is non-null, aligned, initialized, and exclusively
            // accessible; its bitstreams are null or owned `WebPMalloc` buffers.
            unsafe { frame_release(&mut *(*enc).encoded_frames.add(old_idx)) };
        }
        // SAFETY: Caller guarantees `enc` is valid for writes.
        unsafe { (*enc).start = 0 };
    } else if count == 0 {
        // SAFETY: Caller guarantees `enc` is valid for writes.
        unsafe { (*enc).start = 0 };
    }
    1
}

/// Optimize the given frame for WebP, encode it and add it to the
/// WebPAnimEncoder object.
/// The last call to 'WebPAnimEncoderAdd' should be with frame = NULL, which
/// indicates that no more frames are to be added. This call is also used to
/// determine the duration of the last frame. Frames can no longer be added once
/// 'WebPAnimEncoderAssemble' has been called.
/// Parameters:
///   enc - (in/out) object to which the frame is to be added.
///   frame - (in/out) frame data in ARGB or YUV(A) format. If it is in YUV(A)
///           format, it will be converted to ARGB, which incurs a small loss.
///   timestamp - (in) timestamp of this frame in milliseconds.
///                    Duration of a frame would be calculated as
///                    "timestamp of next frame - timestamp of this frame".
///                    Hence, timestamps should be in non-decreasing order.
///   encoder_config - (in) encoding options; can be passed NULL to pick
///                    reasonable defaults.
/// Returns:
///   On error, returns false and frame->error_code is set appropriately.
///   Otherwise, returns true.
///
/// # Safety
///
/// The caller must ensure that, if `enc` is non-null, it is a properly aligned, initialized
/// `WebPAnimEncoder` valid for reads and writes of `size_of::<WebPAnimEncoder>()` bytes within
/// a single live allocation and not aliased by any other reference or concurrent access for
/// the duration of the call, and that any non-null `frame` or `encoder_config` pointers are
/// valid for their respective operations.
#[must_use]
#[unsafe(export_name = prefix!(WebPAnimEncoderAdd))]
pub unsafe extern "C" fn WebPAnimEncoderAdd(
    enc: *mut WebPAnimEncoder,
    frame: *mut WebPPicture,
    timestamp: c_int,
    encoder_config: *const WebPConfig,
) -> c_int {
    unsafe {
        let mut config: WebPConfig = mem::zeroed();
        let mut prev_frame_duration: u32 = 0;
        let mut prev_duration: c_int = 0;
        let mut will_split: bool = false;

        if enc.is_null() {
            return 0;
        }
        // SAFETY: `enc` is non-null (checked above), properly aligned, initialized, valid for
        // reads and writes of `size_of::<WebPAnimEncoder>()` bytes within a single live
        // allocation, and unaliased per `# Safety`.
        mark_no_error(&mut *enc);

        if (*enc).is_first_frame == 0 && (*enc).count == 0 {
            // WebPAnimEncoderAssemble() flushed all frames, including the previous one.
            if !frame.is_null() {
                (*frame).error_code = WebPEncodingError::Vp8EncErrorInvalidConfiguration;
            }
            mark_error(&mut *enc, c"ERROR adding frame: animation already assembled");
            return 0;
        }

        if (*enc).is_first_frame == 0 {
            // Make sure timestamps are non-decreasing (integer wrap-around is OK).
            prev_frame_duration = (timestamp as u32).wrapping_sub((*enc).prev_timestamp as u32);
            if prev_frame_duration >= MAX_DURATION as u32 {
                if !frame.is_null() {
                    (*frame).error_code = WebPEncodingError::Vp8EncErrorInvalidConfiguration;
                }
                mark_error(&mut *enc, c"ERROR adding frame: timestamps must be non-decreasing");
                return 0;
            }
        }

        if !frame.is_null() {
            (*frame).error_code = WebPEncodingError::Vp8EncOk;
            if (*frame).width != (*enc).canvas_width || (*frame).height != (*enc).canvas_height {
                (*frame).error_code = WebPEncodingError::Vp8EncErrorInvalidConfiguration;
                mark_error(&mut *enc, c"ERROR adding frame: Invalid frame dimensions");
                return 0;
            }

            if validate_allocated_picture(frame) == 0 {
                mark_error2(
                    &mut *enc,
                    c"ERROR adding frame. WebPEncodingError",
                    (*frame).error_code as c_int,
                );
                return 0;
            }

            if (*frame).use_argb == 0 {
                // Convert frame from YUV(A) to ARGB.
                if (*enc).options.verbose != 0 {
                    eprintln!(
                        "WARNING: Converting frame from YUV(A) to ARGB format; this incurs a small loss."
                    );
                }
                if crate::enc::WebPPictureYUVAToARGB(frame) == 0 {
                    mark_error(&mut *enc, c"ERROR converting frame from YUV(A) to ARGB");
                    return 0;
                }
            }

            if !encoder_config.is_null() {
                if WebPValidateConfig(encoder_config) == 0 {
                    (*frame).error_code = WebPEncodingError::Vp8EncErrorInvalidConfiguration;
                    mark_error(&mut *enc, c"ERROR adding frame: Invalid WebPConfig");
                    return 0;
                }
                config = std::ptr::read(encoder_config);
            } else {
                if webp_config_init(&mut config) == 0 {
                    (*frame).error_code = WebPEncodingError::Vp8EncErrorInvalidConfiguration;
                    mark_error(&mut *enc, c"Cannot Init config");
                    return 0;
                }
                config.lossless = 1;
            }
        }

        if (*enc).is_first_frame == 0 {
            let prev_enc_frame = get_frame(&*enc, (*enc).count - 1);
            prev_duration = (*prev_enc_frame).sub_frame.duration;
            will_split = prev_duration + (prev_frame_duration as c_int) >= MAX_DURATION as c_int;
            if increase_previous_duration(enc, prev_frame_duration as c_int) == 0 {
                if !frame.is_null() {
                    (*frame).error_code = WebPEncodingError::Vp8EncErrorOutOfMemory;
                }
                mark_error(&mut *enc, c"ERROR adding frame: Out of memory");
                return 0;
            }
            // increase_previous_duration() may add a frame to avoid exceeding
            // MAX_DURATION which could cause cache_frame() to over read 'encoded_frames'
            // before the next flush.
            if ((*enc).flush_count > 0 || (*enc).count == (*enc).size) && flush_frames(enc) == 0 {
                if !frame.is_null() {
                    (*frame).error_code = WebPEncodingError::Vp8EncErrorOutOfMemory;
                }
                return 0;
            }
        } else {
            (*enc).first_timestamp = timestamp;
        }

        if frame.is_null() {
            // Special: last call.
            (*enc).got_null_frame = 1;
            (*enc).prev_timestamp = timestamp;
            return 1;
        }

        debug_assert!((*enc).curr_canvas.is_null());
        (*enc).curr_canvas = frame; // Store reference.
        debug_assert!((*enc).curr_canvas_copy_modified == 1);
        copy_current_canvas(enc);

        let ok = if cache_frame(enc, &config) != 0 && flush_frames(enc) != 0 { 1 } else { 0 };
        if ok == 0 && (*frame).error_code == WebPEncodingError::Vp8EncOk {
            (*frame).error_code = WebPEncodingError::Vp8EncErrorOutOfMemory;
        }

        (*enc).curr_canvas = std::ptr::null_mut();
        (*enc).curr_canvas_copy.progress_hook = None;
        (*enc).curr_canvas_copy.user_data = std::ptr::null_mut();
        (*enc).curr_canvas_copy.use_argb = 1;
        (*enc).curr_canvas_copy_modified = 1;
        if ok != 0 {
            (*enc).prev_timestamp = timestamp;
        } else if (*enc).is_first_frame == 0 {
            if will_split {
                (*enc).prev_timestamp = timestamp;
            } else {
                let prev_enc_frame = get_frame(&*enc, (*enc).count - 1);
                (*prev_enc_frame).sub_frame.duration = prev_duration;
                (*prev_enc_frame).key_frame.duration = prev_duration;
            }
        }
        ok
    }
}

// -----------------------------------------------------------------------------
// Bitstream assembly.

/// Decodes `frame`'s bitstream onto `canvas` at `(frame.x_offset, frame.y_offset)`.
///
/// # Safety
///
/// The caller must ensure that for the duration of this call:
/// - `frame` is non-null, properly aligned, initialized, and valid for shared
///   reads of `size_of::<WebPMuxFrameInfo>()` bytes, with
///   `(*frame).bitstream.bytes` valid for reads of `(*frame).bitstream.size`
///   initialized `u8` bytes within a single live allocation.
/// - `canvas` satisfies the `# Safety` contract of `webp_util_clear_pic` with
///   `rect = None` (non-null, aligned, initialized `WebPPicture` valid for
///   exclusive reads and writes of `size_of::<WebPPicture>()` bytes,
///   non-overflowing `width`/`height`, and `u32`-aligned `argb` valid for
///   exclusive writes over `0..(*canvas).width` by `0..(*canvas).height` with
///   stride `(*canvas).argb_stride`), and is disjoint from `frame` and
///   `(*frame).bitstream.bytes`.
#[must_use]
unsafe fn decode_frame_onto_canvas(
    frame: *const WebPMuxFrameInfo,
    canvas: *mut WebPPicture,
) -> c_int {
    // SAFETY: Caller guarantees `frame` is non-null, aligned, and initialized.
    let image = unsafe { &(*frame).bitstream as *const WebPData };
    // SAFETY: All-zero bytes form a valid `WebPPicture`.
    let mut sub_image: WebPPicture = unsafe { mem::zeroed() };
    // SAFETY: All-zero bytes form a valid `WebPDecoderConfig`.
    let mut config: WebPDecoderConfig = unsafe { mem::zeroed() };
    if webp_init_decoder_config(&mut config) == 0 {
        return 0;
    }
    // SAFETY: By `decode_frame_onto_canvas`'s `# Safety` contract, `canvas`
    // satisfies `webp_util_clear_pic`'s preconditions with `rect = None` for
    // the duration of this call.
    unsafe { webp_util_clear_pic(canvas, None) };
    // SAFETY: Caller guarantees `(*image).bytes` is valid for reads of
    // `(*image).size` initialized bytes, and `config.input` is exclusively owned.
    if unsafe { webp_get_features((*image).bytes, (*image).size, &mut config.input) }
        != VP8StatusCode::Vp8StatusOk
    {
        return 0;
    }
    // SAFETY: Caller guarantees `canvas` and `frame` are valid, and `sub_image`
    // is a fresh stack local.
    if unsafe {
        WebPPictureView(
            canvas,
            (*frame).x_offset,
            (*frame).y_offset,
            config.input.width,
            config.input.height,
            &mut sub_image,
        )
    } == 0
    {
        return 0;
    }
    config.output.is_external_memory = 1;
    #[cfg(target_endian = "big")]
    {
        config.output.colorspace = WebpCspMode::MODE_ARGB;
    }
    #[cfg(not(target_endian = "big"))]
    {
        config.output.colorspace = WebpCspMode::MODE_BGRA;
    }
    // SAFETY: `config.output.colorspace` is an RGBA mode, so the `rgba` union
    // variant is active.
    unsafe {
        config.output.u.rgba.rgba = sub_image.argb as *mut u8;
        config.output.u.rgba.stride = sub_image.argb_stride * 4;
        config.output.u.rgba.size =
            config.output.u.rgba.stride as usize * sub_image.height as usize;
    }

    // SAFETY: `(*image).bytes[..(*image).size]` is valid for reads, and
    // `config.output.u.rgba` points to the exclusively writable `sub_image` view
    // inside `canvas`.
    if unsafe { WebPDecode((*image).bytes, (*image).size, &mut config) }
        != VP8StatusCode::Vp8StatusOk
    {
        return 0;
    }
    1
}

#[must_use]
unsafe fn frame_to_full_canvas(
    enc: *mut WebPAnimEncoder,
    frame: *const WebPMuxFrameInfo,
    full_image: *mut WebPData,
) -> c_int {
    unsafe {
        let canvas_buf = &mut (*enc).curr_canvas_copy as *mut WebPPicture;
        let mut mem1: WebPMemoryWriter = mem::zeroed();
        let mut mem2: WebPMemoryWriter = mem::zeroed();
        WebPMemoryWriterInit(&mut mem1);
        WebPMemoryWriterInit(&mut mem2);

        if decode_frame_onto_canvas(frame, canvas_buf) == 0 {
            (*canvas_buf).use_argb = 1;
            webp_data_init(full_image);
            WebPMemoryWriterClear(&mut mem1);
            WebPMemoryWriterClear(&mut mem2);
            return 0;
        }
        if encode_frame(&(*enc).last_config, canvas_buf, &mut mem1) == 0 {
            (*canvas_buf).use_argb = 1;
            webp_data_init(full_image);
            WebPMemoryWriterClear(&mut mem1);
            WebPMemoryWriterClear(&mut mem2);
            return 0;
        }

        if (*enc).options.allow_mixed != 0 {
            if encode_frame(&(*enc).last_config_reversed, canvas_buf, &mut mem2) == 0 {
                (*canvas_buf).use_argb = 1;
                webp_data_init(full_image);
                WebPMemoryWriterClear(&mut mem1);
                WebPMemoryWriterClear(&mut mem2);
                return 0;
            }
            if mem2.size < mem1.size {
                get_encoded_data(&mem2, full_image);
                WebPMemoryWriterClear(&mut mem1);
            } else {
                get_encoded_data(&mem1, full_image);
                WebPMemoryWriterClear(&mut mem2);
            }
        } else {
            get_encoded_data(&mem1, full_image);
        }
        (*canvas_buf).use_argb = 1;
        1
    }
}

/// Convert a single-frame animation to a non-animated image if appropriate.
/// TODO(urvang): Can we pick one of the two heuristically (based on frame
/// rectangle and/or presence of alpha)?
unsafe fn optimize_single_frame(
    enc: *mut WebPAnimEncoder,
    webp_data: *mut WebPData,
) -> WebPMuxError {
    unsafe {
        let mux = webp_mux_create(webp_data, 0);
        if mux.is_null() {
            return WebPMuxError::WebpMuxBadData;
        }
        debug_assert!((*enc).out_frame_count == 1);
        let mut frame: WebPMuxFrameInfo = mem::zeroed();
        let mut full_image: WebPData = mem::zeroed();
        let mut webp_data2: WebPData = mem::zeroed();
        webp_data_init(&mut frame.bitstream);
        webp_data_init(&mut full_image);
        webp_data_init(&mut webp_data2);

        let mut err: WebPMuxError;
        'end: {
            err = WebPMuxGetFrame(mux, 1, &mut frame);
            if err != WebPMuxError::WebpMuxOk {
                break 'end;
            }
            if frame.id != WebPChunkId::WebpChunkAnmf {
                break 'end; // Non-animation: nothing to do.
            }
            let mut canvas_width: c_int = 0;
            let mut canvas_height: c_int = 0;
            err = WebPMuxGetCanvasSize(mux, &mut canvas_width, &mut canvas_height);
            if err != WebPMuxError::WebpMuxOk {
                break 'end;
            }
            if frame_to_full_canvas(enc, &frame, &mut full_image) == 0 {
                err = WebPMuxError::WebpMuxBadData;
                break 'end;
            }
            err = WebPMuxSetImage(mux, &full_image, 1);
            if err != WebPMuxError::WebpMuxOk {
                break 'end;
            }
            err = WebPMuxAssemble(mux, &mut webp_data2);
            if err != WebPMuxError::WebpMuxOk {
                break 'end;
            }

            if webp_data2.size < (*webp_data).size {
                // Pick 'webp_data2' if smaller.
                webp_data_clear(webp_data);
                *webp_data = webp_data2;
                webp_data_init(&mut webp_data2);
            }
        }

        webp_data_clear(&mut frame.bitstream);
        webp_data_clear(&mut full_image);
        WebPMuxDelete(mux);
        webp_data_clear(&mut webp_data2);
        err
    }
}

/// Assemble all frames added so far into a WebP bitstream.
/// This call should be preceded by  a call to 'WebPAnimEncoderAdd' with
/// frame = NULL; if not, the duration of the last frame will be internally
/// estimated.
/// Parameters:
///   enc - (in/out) object from which the frames are to be assembled.
///   webp_data - (out) generated WebP data.
/// Returns:
///   True on success.
///
/// # Safety
///
/// The caller must ensure that, if `enc` is non-null, it is a properly aligned, initialized
/// `WebPAnimEncoder` valid for reads and writes of `size_of::<WebPAnimEncoder>()` bytes within
/// a single live allocation and not aliased by any other reference or concurrent access for
/// the duration of the call, and that if `webp_data` is non-null, it is properly aligned and
/// valid for reads and writes of `size_of::<WebPData>()` bytes without aliasing `enc`.
#[must_use]
#[unsafe(export_name = prefix!(WebPAnimEncoderAssemble))]
pub unsafe extern "C" fn WebPAnimEncoderAssemble(
    enc: *mut WebPAnimEncoder,
    webp_data: *mut WebPData,
) -> c_int {
    unsafe {
        if enc.is_null() {
            return 0;
        }
        // SAFETY: `enc` is non-null (checked above), properly aligned, initialized, valid for
        // reads and writes of `size_of::<WebPAnimEncoder>()` bytes within a single live
        // allocation, and unaliased per `# Safety`.
        mark_no_error(&mut *enc);

        if webp_data.is_null() {
            mark_error(&mut *enc, c"ERROR assembling: NULL input");
            return 0;
        }
        webp_data_init(webp_data);

        if (*enc).in_frame_count == 0 {
            mark_error(&mut *enc, c"ERROR: No frames to assemble");
            return 0;
        }

        if (*enc).got_null_frame == 0 && (*enc).in_frame_count > 1 && (*enc).count > 0 {
            // set duration of the last frame to be avg of durations of previous frames.
            let delta_time =
                ((*enc).prev_timestamp as u32).wrapping_sub((*enc).first_timestamp as u32) as f64;
            let average_duration = (delta_time / ((*enc).in_frame_count - 1) as f64) as c_int;
            if increase_previous_duration(enc, average_duration) == 0 {
                mark_error(&mut *enc, c"ERROR assembling: Out of memory");
                return 0;
            }
        }

        // Flush any remaining frames.
        (*enc).flush_count = (*enc).count;
        if flush_frames(enc) == 0 {
            return 0;
        }

        // Set definitive canvas size.
        let mux = (*enc).mux;
        let mut err = WebPMuxSetCanvasSize(mux, (*enc).canvas_width, (*enc).canvas_height);
        if err != WebPMuxError::WebpMuxOk {
            webp_data_clear(webp_data);
            mark_error2(&mut *enc, c"ERROR assembling WebP", err as c_int);
            return 0;
        }

        err = WebPMuxSetAnimationParams(mux, &(*enc).options.anim_params);
        if err != WebPMuxError::WebpMuxOk {
            webp_data_clear(webp_data);
            mark_error2(&mut *enc, c"ERROR assembling WebP", err as c_int);
            return 0;
        }

        // Assemble into a WebP bitstream.
        err = WebPMuxAssemble(mux, webp_data);
        if err != WebPMuxError::WebpMuxOk {
            webp_data_clear(webp_data);
            mark_error2(&mut *enc, c"ERROR assembling WebP", err as c_int);
            return 0;
        }

        if (*enc).out_frame_count == 1 {
            err = optimize_single_frame(enc, webp_data);
            if err != WebPMuxError::WebpMuxOk {
                webp_data_clear(webp_data);
                mark_error2(&mut *enc, c"ERROR assembling WebP", err as c_int);
                return 0;
            }
        }
        1
    }
}

/// Get error string corresponding to the most recent call using 'enc'. The
/// returned string is owned by 'enc' and is valid only until the next call to
/// WebPAnimEncoderAdd() or WebPAnimEncoderAssemble() or WebPAnimEncoderDelete().
/// Parameters:
///   enc - (in/out) object from which the error string is to be fetched.
/// Returns:
///   NULL if 'enc' is NULL. Otherwise, returns the error string if the last call
///   to 'enc' had an error, or an empty string if the last call was a success.
#[unsafe(export_name = prefix!(WebPAnimEncoderGetError))]
pub unsafe extern "C" fn WebPAnimEncoderGetError(enc: *mut WebPAnimEncoder) -> *const c_char {
    unsafe {
        if enc.is_null() {
            return std::ptr::null();
        }
        (*enc).error_str.as_ptr()
    }
}

/// Adds a chunk with id 'fourcc' and data 'chunk_data' in the enc object.
/// Any existing chunk(s) with the same id will be removed.
/// Parameters:
///   enc - (in/out) object to which the chunk is to be added
///   fourcc - (in) a character array containing the fourcc of the given chunk;
///            e.g., "ICCP", "XMP ", "EXIF", etc.
///   chunk_data - (in) the chunk data to be added
///   copy_data - (in) value 1 indicates given data WILL be copied to the enc
///               object and value 0 indicates data will NOT be copied. If the
///               data is not copied, it must exist until a call to
///               WebPAnimEncoderAssemble() is made.
/// Returns:
///   WebpMuxInvalidArgument - if enc, fourcc or chunk_data is NULL.
///   WebpMuxMemoryError - on memory allocation error.
///   WebpMuxOk - on success.
#[unsafe(export_name = prefix!(WebPAnimEncoderSetChunk))]
pub unsafe extern "C" fn WebPAnimEncoderSetChunk(
    enc: *mut WebPAnimEncoder,
    fourcc: *const c_char,
    chunk_data: *const WebPData,
    copy_data: c_int,
) -> WebPMuxError {
    unsafe {
        if enc.is_null() {
            return WebPMuxError::WebpMuxInvalidArgument;
        }
        WebPMuxSetChunk((*enc).mux, fourcc as *const [c_char; 4], chunk_data, copy_data)
    }
}

/// Gets a reference to the data of the chunk with id 'fourcc' in the enc object.
/// The caller should NOT free the returned data.
/// The returned reference points to storage owned by 'enc' and is only valid
/// until the next call that modifies 'enc' or until WebPAnimEncoderDelete(). In
/// particular, it must not be passed back to WebPAnimEncoderSetChunk() for any
/// value of 'copy_data': that call deletes any existing chunk with the same
/// 'fourcc', releasing the referenced storage, before storing the new data.
/// Parameters:
///   enc - (in) object from which the chunk data is to be fetched
///   fourcc - (in) a character array containing the fourcc of the chunk;
///            e.g., "ICCP", "XMP ", "EXIF", etc.
///   chunk_data - (out) returned chunk data
/// Returns:
///   WebpMuxInvalidArgument - if enc, fourcc or chunk_data is NULL.
///   WebpMuxNotFound - If enc does not contain a chunk with the given id.
///   WebpMuxOk - on success.
#[unsafe(export_name = prefix!(WebPAnimEncoderGetChunk))]
pub unsafe extern "C" fn WebPAnimEncoderGetChunk(
    enc: *const WebPAnimEncoder,
    fourcc: *const c_char,
    chunk_data: *mut WebPData,
) -> WebPMuxError {
    unsafe {
        if enc.is_null() {
            return WebPMuxError::WebpMuxInvalidArgument;
        }
        WebPMuxGetChunk((*enc).mux, fourcc, chunk_data)
    }
}

/// Deletes the chunk with the given 'fourcc' from the enc object.
/// Parameters:
///   enc - (in/out) object from which the chunk is to be deleted
///   fourcc - (in) a character array containing the fourcc of the chunk;
///            e.g., "ICCP", "XMP ", "EXIF", etc.
/// Returns:
///   WebpMuxInvalidArgument - if enc or fourcc is NULL.
///   WebpMuxNotFound - If enc does not contain a chunk with the given fourcc.
///   WebpMuxOk - on success.
#[unsafe(export_name = prefix!(WebPAnimEncoderDeleteChunk))]
pub unsafe extern "C" fn WebPAnimEncoderDeleteChunk(
    enc: *mut WebPAnimEncoder,
    fourcc: *const c_char,
) -> WebPMuxError {
    unsafe {
        if enc.is_null() {
            return WebPMuxError::WebpMuxInvalidArgument;
        }
        WebPMuxDeleteChunk((*enc).mux, fourcc as *const [c_char; 4])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_quality_to_max_diff_matches_f64_division() {
        // Endpoints: val = 0.0 -> (31.0 + 0.5) as c_int = 31;
        // val = 1.0 -> (1.0 + 0.5) as c_int = 1.
        expect_eq!(quality_to_max_diff(0.0), 31);
        expect_eq!(quality_to_max_diff(100.0), 1);

        // Exact rounding boundaries where f32 division (quality / 100.0) diverged
        // from C's (double)quality / 100. before widening to f64.
        expect_eq!(quality_to_max_diff(72.25f32), 6);
        expect_eq!(quality_to_max_diff(42.25f32), 12);
        expect_eq!(quality_to_max_diff(30.25f32), 15);
        expect_eq!(quality_to_max_diff(20.25f32), 18);
        expect_eq!(quality_to_max_diff(12.25f32), 21);

        // Verify parity with C's double-precision formula around all rounding
        // boundaries max_diff = threshold - 0.5 for threshold in 2..=30.
        for threshold in 2..=30 {
            let target_val = (31.5 - f64::from(threshold)) / 30.0;
            let quality_approx = (100.0 * target_val * target_val) as f32;
            let base_bits = quality_approx.to_bits();
            for delta in -16i32..=16i32 {
                let quality = f32::from_bits(base_bits.wrapping_add_signed(delta));
                if (0.0..=100.0).contains(&quality) {
                    let val = ((quality as f64) / 100.0).powf(0.5);
                    let expected = (31.0 * (1.0 - val) + 1.0 * val + 0.5) as c_int;
                    expect_eq!(
                        quality_to_max_diff(quality),
                        expected,
                        "quality={quality} (threshold={threshold}, delta={delta})"
                    );
                }
            }
        }
    }

    #[gtest]
    fn pixels_are_similar_negative_max_diff_returns_false() {
        let high_quality_diff = quality_to_max_diff(150.0);
        expect_lt!(high_quality_diff, 0);

        for max_diff in [-1, -5, high_quality_diff, c_int::MIN] {
            expect_false!(pixels_are_similar(0xff10_2030, 0xff10_2030, max_diff));
            expect_false!(pixels_are_similar(0xff00_0000, 0xffff_ffff, max_diff));
            expect_false!(pixels_are_similar(0x0000_0000, 0x0000_0000, max_diff));
            expect_false!(pixels_are_similar(0x8000_0000, 0xff00_0000, max_diff));
        }
    }

    #[gtest]
    fn pixels_are_similar_zero_and_positive_thresholds() {
        // Zero threshold requires exact RGB equality for non-transparent pixels.
        expect_true!(pixels_are_similar(0xff10_2030, 0xff10_2030, 0));
        expect_false!(pixels_are_similar(0xff10_2030, 0xff11_2030, 0));
        expect_false!(pixels_are_similar(0xff10_2030, 0xff10_2130, 0));
        expect_false!(pixels_are_similar(0xff10_2030, 0xff10_2031, 0));
        // Fully transparent pixels have zero alpha weight, so RGB differences are ignored.
        expect_true!(pixels_are_similar(0x0000_0000, 0x00ff_ffff, 0));

        // Positive threshold at full opacity (alpha = 255).
        expect_true!(pixels_are_similar(0xff10_2030, 0xff15_1b35, 5));
        expect_false!(pixels_are_similar(0xff10_2030, 0xff16_2030, 5));
        expect_false!(pixels_are_similar(0xff10_2030, 0xff10_2630, 5));
        expect_false!(pixels_are_similar(0xff10_2030, 0xff10_2036, 5));

        // Partial opacity scales channel diff by dst alpha (85 * 3 == 255, 85 * 4 > 255).
        expect_true!(pixels_are_similar(0x5510_2030, 0x5513_2030, 1));
        expect_false!(pixels_are_similar(0x5510_2030, 0x5514_2030, 1));

        // Mismatched alpha is always rejected, even for large positive thresholds.
        expect_false!(pixels_are_similar(0xfe10_2030, 0xff10_2030, 255));
        expect_false!(pixels_are_similar(0xfe10_2030, 0xff10_2030, c_int::MAX));

        // Extreme positive threshold saturates without overflow.
        expect_true!(pixels_are_similar(0xff00_0000, 0xffff_ffff, c_int::MAX));
    }

    // `webp_anim_encoder_refine_rect` validates `0.0..=100.0` and rejects out-of-range
    // `quality = 150.0` with `0`, leaving the caller's 4x4 rectangle out-parameters intact.
    #[gtest]
    fn webp_anim_encoder_refine_rect_out_of_range_quality_rejected() {
        let mut prev_pixels = [0xff00_0000_u32; 16];
        let mut curr_pixels = [0xffff_ffff_u32; 16];

        let mut prev = WebPPicture::default();
        let mut curr = WebPPicture::default();
        expect_eq!(webp_picture_init(&mut prev), 1);
        expect_eq!(webp_picture_init(&mut curr), 1);

        prev.use_argb = 1;
        prev.width = 4;
        prev.height = 4;
        prev.argb_stride = 4;
        prev.argb = prev_pixels.as_mut_ptr();

        curr.use_argb = 1;
        curr.width = 4;
        curr.height = 4;
        curr.argb_stride = 4;
        curr.argb = curr_pixels.as_mut_ptr();

        let mut x_offset: c_int = 0;
        let mut y_offset: c_int = 0;
        let mut width: c_int = 4;
        let mut height: c_int = 4;
        // SAFETY: Both `prev` and `curr` are initialized 4x4 ARGB pictures whose `argb` pointers
        // reference valid 16-element buffers matching `argb_stride = 4`, and all rect out-pointers
        // reference valid mutable locals.
        let ok = unsafe {
            webp_anim_encoder_refine_rect(
                &prev,
                &curr,
                /* is_lossless= */ 0,
                /* quality= */ 150.0,
                &mut x_offset,
                &mut y_offset,
                &mut width,
                &mut height,
            )
        };
        expect_eq!(ok, 0);
        expect_eq!(x_offset, 0);
        expect_eq!(y_offset, 0);
        expect_eq!(width, 4);
        expect_eq!(height, 4);
    }
}
