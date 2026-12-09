// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
// Utilities for animated images

use std::mem::{size_of, MaybeUninit};
use std::ptr::{null, null_mut};

#[cfg(target_os = "windows")]
use libc::c_uint;
use libc::{
    c_char, c_double, c_int, c_void, fclose, fprintf, fwrite, memcpy, memset, size_t, FILE,
};

use crate::example_format_decode::imageio_util::ImgIoUtilReadFile;
use webp_rs::webp::decode::{WebPGetDecoderVersion, WebPGetInfo};
use webp_rs::webp::demux::{
    webp_anim_decoder_new, WebPAnimDecoder, WebPAnimDecoderDelete, WebPAnimDecoderGetInfo,
    WebPAnimDecoderGetNext, WebPAnimDecoderHasMoreFrames, WebPAnimInfo, WebPGetDemuxVersion,
};
#[cfg(feature = "webp_have_gif")]
use webp_rs::webp::format_constants::MAX_CANVAS_SIZE;
use webp_rs::webp::mux_types::{webp_data_clear, webp_data_init, WebPData};
use webp_rs::webp::types::{WebPFree, WebPMalloc};

use super::{AnimatedFileFormat, AnimatedImage, DecodedFrame};
#[cfg(feature = "webp_have_gif")]
use crate::gifdec_rs::gif_ffi::*;
#[cfg(feature = "webp_have_gif")]
use crate::gifdec_rs::GIFDisplayError;

const NUM_CHANNELS: u32 = 4;

// -----------------------------------------------------------------------------
// Common utilities.

// Returns true if the frame covers the full canvas.
#[cfg(feature = "webp_have_gif")]
fn is_full_frame(width: c_int, height: c_int, canvas_width: c_int, canvas_height: c_int) -> c_int {
    (width == canvas_width && height == canvas_height) as c_int
}

fn check_size_for_overflow(size: u64) -> c_int {
    (size == (size as size_t) as u64) as c_int
}

fn canvas_byte_size(width: u32, height: u32) -> Option<usize> {
    usize::try_from(width)
        .ok()?
        .checked_mul(NUM_CHANNELS as usize)?
        .checked_mul(usize::try_from(height).ok()?)
}

/// # Safety
/// `image.raw_mem` must be null or a pointer previously allocated by `WebPMalloc`.
unsafe fn allocate_frames(image: &mut AnimatedImage, num_frames: u32) -> c_int {
    let Some(rgba_size) = canvas_byte_size(image.canvas_width, image.canvas_height) else {
        return 0;
    };
    let Ok(num_frames_usize) = usize::try_from(num_frames) else {
        return 0;
    };
    let Some(total_size) = num_frames_usize.checked_mul(rgba_size) else {
        return 0;
    };
    let Some(total_frame_size) = num_frames_usize.checked_mul(size_of::<DecodedFrame>()) else {
        return 0;
    };
    let mem = WebPMalloc(total_size) as *mut u8;
    let frames = WebPMalloc(total_frame_size) as *mut DecodedFrame;

    if mem.is_null() || frames.is_null() {
        WebPFree(mem as *mut c_void);
        WebPFree(frames as *mut c_void);
        return 0;
    }
    WebPFree(image.raw_mem);
    image.num_frames = num_frames;
    image.frames = frames;
    // SAFETY: `frames` was allocated by `WebPMalloc(total_frame_size)`, so it is non-null,
    // aligned to at least `max_align_t` (`>= align_of::<DecodedFrame>()`), and valid for writes
    // of `num_frames_usize` `DecodedFrame` elements (`WebPMalloc` rejects zero sizes and sizes
    // whose aligned layout exceeds `isize::MAX`, verified by `!frames.is_null()` above), with no
    // other aliases.
    let frame_slots = unsafe {
        std::slice::from_raw_parts_mut(frames.cast::<MaybeUninit<DecodedFrame>>(), num_frames_usize)
    };
    for (i, slot) in frame_slots.iter_mut().enumerate() {
        // SAFETY: `i < num_frames_usize` and `num_frames_usize * rgba_size == total_size`, so
        // `i * rgba_size < total_size <= isize::MAX` (enforced by `WebPMalloc` and verified by
        // `!mem.is_null()` above) lies within the single `mem` allocation.
        let rgba = unsafe { mem.add(i * rgba_size) };
        slot.write(DecodedFrame { rgba, duration: 0, is_key_frame: 0 });
    }
    image.raw_mem = mem as *mut c_void;
    1
}

// Deallocate everything in 'image' (but not the object itself).
/// # Safety
/// `image` must be either null or a valid, aligned pointer to an initialized `AnimatedImage`
/// that is valid for reads and writes and has exclusive (non-aliased, non-concurrent) access for
/// the duration of the call, and whose `raw_mem` and `frames` pointers were allocated by
/// `WebPMalloc` (or are null).
// SAFETY: `prefix!(ClearAnimatedImage)` is a globally unique C symbol matching
// `examples/anim_util.h`.
#[unsafe(export_name = prefix!(ClearAnimatedImage))]
pub unsafe extern "C" fn ClearAnimatedImage(image: *mut AnimatedImage) {
    // SAFETY: Caller guarantees `image` is null or a valid, aligned, readable, writable, and
    // exclusive (non-aliased) pointer to an initialized `AnimatedImage`. `as_mut` returns `None`
    // when `image` is null.
    if let Some(image) = unsafe { image.as_mut() } {
        WebPFree(image.raw_mem);
        WebPFree(image.frames as *mut c_void);
        image.num_frames = 0;
        image.frames = null_mut();
        image.raw_mem = null_mut();
    }
}

// Check whether val1 * val2 fits in a size_t. Returns 1 on success.
/// # Safety
/// `product` must be a valid, aligned, writable pointer to a `size_t`.
#[unsafe(export_name = prefix!(CheckMultiplicationOverflow))]
pub unsafe extern "C" fn CheckMultiplicationOverflow(
    val1: u32,
    val2: u32,
    product: *mut size_t,
) -> c_int {
    let size: u64 = (val1 as u64) * (val2 as u64);
    if check_size_for_overflow(size) != 0 {
        // SAFETY: Caller guarantees `product` is a valid writable `size_t` pointer.
        unsafe {
            *product = size as size_t;
        }
        return 1;
    }
    0
}

// Check whether val1 + val2 fits in a size_t. Returns 1 on success.
/// # Safety
/// `addition` must be a valid, aligned, writable pointer to a `size_t`.
#[unsafe(export_name = prefix!(CheckAdditionOverflow))]
pub unsafe extern "C" fn CheckAdditionOverflow(
    val1: size_t,
    val2: u32,
    addition: *mut size_t,
) -> c_int {
    if (val1 as u64) > u64::MAX - (val2 as u64) {
        return 0;
    }
    let size: u64 = (val1 as u64) + (val2 as u64);
    if check_size_for_overflow(size) != 0 {
        // SAFETY: Caller guarantees `addition` is a valid writable `size_t` pointer.
        unsafe {
            *addition = size as size_t;
        }
        return 1;
    }
    0
}

// For the GIF functions below, the width, height, x_offset, y_offset fit on 16
// bits (but can fill the 16 bits) as per the GIF specification.
// Multiplications that can overflow are cast to 64 bits.

#[cfg(feature = "webp_have_gif")]
const GIF_DIM_MAX: u32 = (1 << 16) - 1;

// Clear the canvas to transparent.
/// # Safety
/// `rgba` must point to a writable buffer of at least `canvas_width * 4 * canvas_height` bytes.
#[cfg(feature = "webp_have_gif")]
unsafe fn zero_fill_canvas(rgba: *mut u8, canvas_width: u32, canvas_height: u32) -> c_int {
    let mut size: size_t = 0;
    debug_assert!(canvas_width <= GIF_DIM_MAX && canvas_height <= GIF_DIM_MAX);
    // SAFETY: `size` is a valid writable `size_t` pointer.
    if unsafe {
        CheckMultiplicationOverflow(
            canvas_width.wrapping_mul(NUM_CHANNELS),
            canvas_height,
            &raw mut size,
        )
    } == 0
    {
        return 0;
    }
    // SAFETY: Caller guarantees `rgba` is valid for `size` bytes.
    unsafe {
        memset(rgba as *mut c_void, 0, size);
    }
    1
}

// Clear given frame rectangle to transparent.
/// # Safety
/// `rgba` must point to a writable canvas buffer where the rectangle `(x_offset, y_offset,
/// width, height)` with row stride `rgba_stride` is in bounds.
#[cfg(feature = "webp_have_gif")]
unsafe fn zero_fill_frame_rect(
    mut rgba: *mut u8,
    rgba_stride: u32,
    x_offset: u32,
    y_offset: u32,
    width: u32,
    height: u32,
) -> c_int {
    let mut j: u32;
    let mut size: size_t = 0;
    let mut offset: size_t = 0;
    debug_assert!(width <= GIF_DIM_MAX && x_offset <= GIF_DIM_MAX);
    debug_assert!(width.wrapping_mul(NUM_CHANNELS) <= rgba_stride);
    // SAFETY: `size` and `offset` are valid writable `size_t` pointers.
    if unsafe {
        CheckMultiplicationOverflow(y_offset, rgba_stride, &raw mut size) == 0
            || CheckAdditionOverflow(size, x_offset.wrapping_mul(NUM_CHANNELS), &raw mut offset)
                == 0
    } {
        return 0;
    }
    // SAFETY: Caller guarantees the rectangle is within the canvas buffer bounds.
    unsafe {
        rgba = rgba.add(offset);
    }
    j = 0;
    while j < height {
        // SAFETY: Each row of `width * 4` bytes lies within the canvas allocation.
        unsafe {
            memset(rgba as *mut c_void, 0, width.wrapping_mul(NUM_CHANNELS) as size_t);
            rgba = rgba.add(rgba_stride as usize);
        }
        j += 1;
    }
    1
}

// Copy width * height pixels from 'src' to 'dst'.
/// # Safety
/// `src` and `dst` must point to non-overlapping buffers of at least `width * 4 * height` bytes.
#[cfg(feature = "webp_have_gif")]
unsafe fn copy_canvas(src: *const u8, dst: *mut u8, width: u32, height: u32) -> c_int {
    let mut size: size_t = 0;
    debug_assert!(width <= GIF_DIM_MAX && height <= GIF_DIM_MAX);
    // SAFETY: `size` is a valid writable `size_t` pointer.
    if unsafe {
        CheckMultiplicationOverflow(width.wrapping_mul(NUM_CHANNELS), height, &raw mut size)
    } == 0
    {
        return 0;
    }
    debug_assert!(!src.is_null() && !dst.is_null());
    // SAFETY: Caller guarantees `src` and `dst` are valid non-overlapping buffers of
    // `size` bytes.
    unsafe {
        memcpy(dst as *mut c_void, src as *const c_void, size);
    }
    1
}

// Copy pixels in the given rectangle from 'src' to 'dst' honoring the 'stride'.
/// # Safety
/// `src` and `dst` must point to non-overlapping canvas buffers where the rectangle
/// `(x_offset, y_offset, width, height)` with row `stride` is in bounds.
#[cfg(feature = "webp_have_gif")]
unsafe fn copy_frame_rectangle(
    mut src: *const u8,
    mut dst: *mut u8,
    stride: u32,
    x_offset: u32,
    y_offset: u32,
    width: u32,
    height: u32,
) -> c_int {
    let mut j: u32;
    let width_in_bytes: u32 = width.wrapping_mul(NUM_CHANNELS);
    let mut offset: size_t = 0;
    let mut size: size_t = 0;
    debug_assert!(width <= GIF_DIM_MAX && x_offset <= GIF_DIM_MAX);
    debug_assert!(width_in_bytes <= stride);
    // SAFETY: `size` and `offset` are valid writable `size_t` pointers.
    if unsafe {
        CheckMultiplicationOverflow(y_offset, stride, &raw mut size) == 0
            || CheckAdditionOverflow(size, x_offset.wrapping_mul(NUM_CHANNELS), &raw mut offset)
                == 0
    } {
        return 0;
    }
    // SAFETY: Caller guarantees `offset` and all `height` rows of `width_in_bytes` bytes are
    // within `src` and `dst`.
    unsafe {
        src = src.add(offset);
        dst = dst.add(offset);
    }
    j = 0;
    while j < height {
        // SAFETY: `src` and `dst` are non-overlapping and valid for `width_in_bytes` bytes.
        unsafe {
            memcpy(dst as *mut c_void, src as *const c_void, width_in_bytes as size_t);
            src = src.add(stride as usize);
            dst = dst.add(stride as usize);
        }
        j += 1;
    }
    1
}

// Canonicalize all transparent pixels to transparent black to aid comparison.
fn cleanup_transparent_pixels(rgba: &mut [u8]) {
    for pixel in rgba.chunks_exact_mut(NUM_CHANNELS as usize) {
        let px = u32::from_ne_bytes([pixel[0], pixel[1], pixel[2], pixel[3]]);
        if ((px >> 24) & 0xff) == 0 {
            pixel.fill(0);
        }
    }
}

// Dump frame to a PAM file. Returns true on success.
/// # Safety
/// `filename` must be null or a valid NUL-terminated platform string (`W_CHAR*`). `dump_folder`
/// must be either null or a valid NUL-terminated platform string (`W_CHAR*`). `rgba` must point to
/// at least `canvas_width * 4 * canvas_height` readable bytes.
unsafe fn dump_frame(
    filename: *const c_char,
    mut dump_folder: *const c_char,
    frame_num: u32,
    rgba: *const u8,
    canvas_width: c_int,
    canvas_height: c_int,
) -> c_int {
    let mut ok: c_int = 0;
    let max_len: size_t;
    let mut y: c_int;
    let mut base_name: *const W_CHAR;
    let mut file_name: *mut W_CHAR = null_mut();
    let mut f: *mut FILE = null_mut();
    let mut row: *const c_char;

    if filename.is_null() {
        return 0;
    }
    if dump_folder.is_null() {
        dump_folder = to_w_char_dot();
    }

    'end: {
        // SAFETY: `filename` and `dump_folder` are valid NUL-terminated `W_CHAR` strings.
        base_name = unsafe { wstrrchr_slash(filename) };
        base_name = if base_name.is_null() {
            filename as *const W_CHAR
        } else {
            // SAFETY: `base_name` points to the `'/'` character inside `filename`, so advancing
            // by 1 stays within the NUL-terminated string.
            unsafe { base_name.add(1) }
        };
        // SAFETY: `dump_folder` and `base_name` are valid NUL-terminated `W_CHAR` strings.
        max_len = unsafe { wstrlen(dump_folder) }
            + 1
            + unsafe { wstrlen(base_name as *const c_char) }
            + "_frame_".len()
            + ".pam".len()
            + 8;
        file_name = WebPMalloc(max_len * size_of::<W_CHAR>()) as *mut W_CHAR;
        if file_name.is_null() {
            break 'end;
        }

        // SAFETY: `file_name` is allocated for `max_len` `W_CHAR` elements; `dump_folder` and
        // `base_name` are valid NUL-terminated `W_CHAR` strings.
        if unsafe {
            wsnprintf_frame_pam(
                file_name,
                max_len,
                dump_folder as *const W_CHAR,
                base_name,
                frame_num,
            )
        } < 0
        {
            // SAFETY: `get_stderr()` returns a valid `FILE*`.
            unsafe {
                fprintf(get_stderr(), c"Error while generating file name\n".as_ptr());
            }
            break 'end;
        }

        // SAFETY: `file_name` is a NUL-terminated `W_CHAR` string.
        f = unsafe { wfopen_wb(file_name) };
        if f.is_null() {
            // SAFETY: `file_name` is a valid NUL-terminated `W_CHAR` string.
            unsafe {
                wfprintf_stderr_str(c"Error opening file for writing: %s\n", file_name);
            }
            ok = 0;
            break 'end;
        }
        // SAFETY: `f` is a valid open `FILE*`.
        if unsafe {
            fprintf(
                f,
                c"P7\nWIDTH %d\nHEIGHT %d\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n"
                    .as_ptr(),
                canvas_width,
                canvas_height,
            )
        } < 0
        {
            // SAFETY: `file_name` is a valid NUL-terminated `W_CHAR` string.
            unsafe {
                wfprintf_stderr_str(c"Write error for file %s\n", file_name);
            }
            break 'end;
        }
        row = rgba as *const c_char;
        y = 0;
        while y < canvas_height {
            // SAFETY: `row` points to a valid row of `canvas_width * 4` bytes inside `rgba`,
            // and `f` is a valid open `FILE*`.
            if unsafe {
                fwrite(row as *const c_void, (canvas_width * NUM_CHANNELS as c_int) as size_t, 1, f)
            } != 1
            {
                // SAFETY: `file_name` is a valid NUL-terminated `W_CHAR` string.
                unsafe {
                    wfprintf_stderr_str(c"Error writing to file: %s\n", file_name);
                }
                break 'end;
            }
            // SAFETY: Advancing `row` by one row stride stays within `rgba` (or one past the end).
            unsafe {
                row = row.offset((canvas_width * NUM_CHANNELS as c_int) as isize);
            }
            y += 1;
        }
        ok = 1;
    }
    if !f.is_null() {
        // SAFETY: `f` is a valid open `FILE*`.
        unsafe {
            fclose(f);
        }
    }
    WebPFree(file_name as *mut c_void);
    ok
}

// -----------------------------------------------------------------------------
// WebP Decoding.

// Returns true if this is a valid WebP bitstream.
/// # Safety
/// `webp_data.bytes` must be valid for `webp_data.size` readable bytes (or null when
/// `webp_data.size == 0`).
unsafe fn is_webp(webp_data: &WebPData) -> c_int {
    // SAFETY: Caller guarantees `webp_data.bytes` is valid for `webp_data.size` bytes.
    (unsafe { WebPGetInfo(webp_data.bytes, webp_data.size, null_mut(), null_mut()) } != 0) as c_int
}

// Read animated WebP bitstream 'webp_data' into 'AnimatedImage' struct.
/// # Safety
/// `filename` must be null or a valid NUL-terminated platform string (`W_CHAR*`), `webp_data` and
/// `image` must be valid pointers, and `dump_folder` must be null or a valid NUL-terminated
/// `W_CHAR*`.
unsafe fn read_animated_webp(
    filename: *const c_char,
    webp_data: *const WebPData,
    image: *mut AnimatedImage,
    dump_frames: c_int,
    dump_folder: *const c_char,
) -> c_int {
    let mut ok: c_int = 0;
    let mut dump_ok: c_int = 1;
    let mut frame_index: u32 = 0;
    let mut prev_frame_timestamp: c_int = 0;
    let dec: *mut WebPAnimDecoder;
    // SAFETY: `WebPAnimInfo` is a `#[repr(C)]` POD struct.
    let mut anim_info: WebPAnimInfo = unsafe { std::mem::zeroed() };

    // SAFETY: Caller guarantees `image` is a valid writable `AnimatedImage` pointer.
    unsafe {
        memset(image as *mut c_void, 0, size_of::<AnimatedImage>());
    }

    // SAFETY: `webp_data` is a valid pointer.
    dec = unsafe { webp_anim_decoder_new(webp_data, null()) };
    if dec.is_null() {
        // SAFETY: `filename` is null or a valid NUL-terminated `W_CHAR` string.
        unsafe {
            wfprintf_stderr_str(c"Error parsing image: %s\n", filename as *const W_CHAR);
        }
        WebPAnimDecoderDelete(dec);
        return ok;
    }

    'end: {
        if WebPAnimDecoderGetInfo(dec, &raw mut anim_info) == 0 {
            // SAFETY: `get_stderr()` returns a valid `FILE*`.
            unsafe {
                fprintf(get_stderr(), c"Error getting global info about the animation\n".as_ptr());
            }
            break 'end;
        }

        // Animation properties.
        // SAFETY: Caller guarantees `image` is valid.
        unsafe {
            (*image).canvas_width = anim_info.canvas_width;
            (*image).canvas_height = anim_info.canvas_height;
            (*image).loop_count = anim_info.loop_count;
            (*image).bgcolor = anim_info.bgcolor;
        }

        // Allocate frames.
        // SAFETY: `image` is a valid writable `AnimatedImage` pointer with `raw_mem` null or
        // allocated by `WebPMalloc`.
        if unsafe { allocate_frames(&mut *image, anim_info.frame_count) } == 0 {
            break 'end;
        }

        // Decode frames.
        while WebPAnimDecoderHasMoreFrames(dec) != 0 {
            let curr_frame: *mut DecodedFrame;
            let curr_rgba: *mut u8;
            let mut frame_rgba: *mut u8 = null_mut();
            let mut timestamp: c_int = 0;
            let mut size: size_t = 0;

            // SAFETY: `dec` is a live decoder and `frame_rgba`/`timestamp` are valid
            // non-aliasing locals.
            if unsafe { WebPAnimDecoderGetNext(dec, &raw mut frame_rgba, &raw mut timestamp) } == 0
            {
                // SAFETY: `get_stderr()` returns a valid `FILE*`.
                unsafe {
                    fprintf(get_stderr(), c"Error decoding frame #%u\n".as_ptr(), frame_index);
                }
                break 'end;
            }
            debug_assert!(frame_index < anim_info.frame_count);
            // SAFETY: `image` is valid and `frame_index < anim_info.frame_count` (allocated in
            // `allocate_frames`).
            curr_frame = unsafe { (*image).frames.add(frame_index as usize) };
            // SAFETY: `curr_frame` points to a valid `DecodedFrame` in `(*image).frames`.
            unsafe {
                curr_rgba = (*curr_frame).rgba;
                (*curr_frame).duration = timestamp - prev_frame_timestamp;
                (*curr_frame).is_key_frame = 0; // Unused.
            }
            // SAFETY: `image` is valid and `size` is a valid writable `size_t` pointer.
            if unsafe {
                CheckMultiplicationOverflow(
                    (*image).canvas_width.wrapping_mul(NUM_CHANNELS),
                    (*image).canvas_height,
                    &raw mut size,
                )
            } == 0
            {
                break 'end;
            }
            // SAFETY: `curr_rgba` (allocated by `allocate_frames`) and `frame_rgba` (returned by
            // `WebPAnimDecoderGetNext`) are valid non-overlapping buffers of `size` bytes.
            unsafe {
                memcpy(curr_rgba as *mut c_void, frame_rgba as *const c_void, size);
            }

            // Needed only because we may want to compare with GIF later.
            let curr_slice = if size == 0 {
                &mut []
            } else {
                // SAFETY: `curr_rgba` (allocated in `allocate_frames`) is non-null, valid for
                // reads and writes of `size` bytes within a single live `WebPMalloc` allocation
                // (`size == rgba_size <= total_size <= isize::MAX`), fully initialized by the
                // preceding `memcpy`, and has no active aliases.
                unsafe { std::slice::from_raw_parts_mut(curr_rgba, size) }
            };
            cleanup_transparent_pixels(curr_slice);

            if dump_frames != 0 && dump_ok != 0 {
                // SAFETY: `filename` and `dump_folder` (or null) are valid NUL-terminated
                // `W_CHAR` strings, and `curr_rgba` holds `canvas_width * 4 * canvas_height`
                // bytes.
                dump_ok = unsafe {
                    dump_frame(
                        filename,
                        dump_folder,
                        frame_index,
                        curr_rgba,
                        (*image).canvas_width as c_int,
                        (*image).canvas_height as c_int,
                    )
                };
                if dump_ok == 0 {
                    // Print error once, but continue decode loop.
                    let folder = if dump_folder.is_null() { to_w_char_dot() } else { dump_folder };
                    // SAFETY: `folder` is a non-null NUL-terminated `W_CHAR` string.
                    unsafe {
                        wfprintf_stderr_str(
                            c"Error dumping frames to %s\n",
                            folder as *const W_CHAR,
                        );
                    }
                }
            }

            frame_index += 1;
            prev_frame_timestamp = timestamp;
        }
        ok = dump_ok;
        if ok != 0 {
            // SAFETY: Caller guarantees `image` is valid.
            unsafe {
                (*image).format = AnimatedFileFormat::ANIM_WEBP;
            }
        }
    }

    WebPAnimDecoderDelete(dec);
    ok
}

// -----------------------------------------------------------------------------
// GIF Decoding.

#[cfg(feature = "webp_have_gif")]
#[repr(C)]
struct GifBufferContext {
    data: *const u8,
    size: size_t,
    offset: size_t,
}

/// # Safety
/// `gif` must be a valid `GifFileType` pointer whose `UserData` points to a valid
/// `GifBufferContext`, and `dest` must point to at least `len` writable bytes.
#[cfg(feature = "webp_have_gif")]
unsafe extern "C" fn memory_read_gif(
    gif: *mut GifFileType,
    dest: *mut GifByteType,
    mut len: c_int,
) -> c_int {
    // SAFETY: `gif` is valid and `UserData` was initialized to `&raw mut ctx` in
    // `read_animated_gif`.
    let ctx: *mut GifBufferContext = unsafe { (*gif).UserData as *mut GifBufferContext };
    // SAFETY: `ctx` points to the live `GifBufferContext` in `read_animated_gif`.
    let (ctx_offset, ctx_size) = unsafe { ((*ctx).offset, (*ctx).size) };
    if ctx_offset.wrapping_add(len as size_t) > ctx_size {
        len = (ctx_size - ctx_offset) as c_int;
    }
    if len > 0 {
        // SAFETY: `dest` is valid for `len` writable bytes, and `ctx_offset + len <= ctx_size`
        // is within `(*ctx).data`.
        unsafe {
            memcpy(
                dest as *mut c_void,
                (*ctx).data.add(ctx_offset) as *const c_void,
                len as size_t,
            );
            (*ctx).offset = ctx_offset.wrapping_add(len as size_t);
        }
    }
    len
}

// Returns true if this is a valid GIF bitstream.
/// # Safety
/// When `data.size > GIF_STAMP_LEN`, `data.bytes` must be non-null and valid for at least
/// `GIF_STAMP_LEN` readable bytes.
#[cfg(feature = "webp_have_gif")]
unsafe fn is_gif(data: &WebPData) -> c_int {
    // SAFETY: When `data.size > GIF_STAMP_LEN`, caller guarantees `data.bytes` is valid for at
    // least `GIF_STAMP_LEN` bytes.
    unsafe {
        (data.size > GIF_STAMP_LEN
            && (libc::memcmp(
                GIF_STAMP.as_ptr() as *const c_void,
                data.bytes as *const c_void,
                GIF_STAMP_LEN,
            ) == 0
                || libc::memcmp(
                    GIF87_STAMP.as_ptr() as *const c_void,
                    data.bytes as *const c_void,
                    GIF_STAMP_LEN,
                ) == 0
                || libc::memcmp(
                    GIF89_STAMP.as_ptr() as *const c_void,
                    data.bytes as *const c_void,
                    GIF_STAMP_LEN,
                ) == 0)) as c_int
    }
}

/// # Safety
/// `prev_desc` must be a valid `GifImageDesc` pointer when `prev_frame` is non-null.
#[cfg(feature = "webp_have_gif")]
unsafe fn is_key_frame_gif(
    prev_desc: *const GifImageDesc,
    prev_dispose: c_int,
    prev_frame: *const DecodedFrame,
    canvas_width: c_int,
    canvas_height: c_int,
) -> c_int {
    if prev_frame.is_null() {
        return 1;
    }
    if prev_dispose == DISPOSE_BACKGROUND {
        // SAFETY: `prev_desc` and `prev_frame` are valid non-null pointers.
        if is_full_frame(
            unsafe { (*prev_desc).Width },
            unsafe { (*prev_desc).Height },
            canvas_width,
            canvas_height,
        ) != 0
        {
            return 1;
        }
        // SAFETY: `prev_frame` is non-null and valid.
        if unsafe { (*prev_frame).is_key_frame } != 0 {
            return 1;
        }
    }
    0
}

/// # Safety
/// `gif` must be a valid `GifFileType` pointer.
#[cfg(feature = "webp_have_gif")]
unsafe fn get_transparent_index_gif(gif: *mut GifFileType) -> c_int {
    // SAFETY: `GraphicsControlBlock` is a `#[repr(C)]` POD struct.
    let mut first_gcb: GraphicsControlBlock = unsafe { std::mem::zeroed() };
    // SAFETY: `gif` and `first_gcb` are valid pointers.
    unsafe {
        DGifSavedExtensionToGCB(gif, 0, &raw mut first_gcb);
    }
    first_gcb.TransparentColor
}

/// # Safety
/// `gif` must be a valid `GifFileType` pointer.
#[cfg(feature = "webp_have_gif")]
unsafe fn get_background_color_gif(gif: *mut GifFileType) -> u32 {
    // SAFETY: Caller guarantees `gif` is a valid `GifFileType` pointer.
    let transparent_index: c_int = unsafe { get_transparent_index_gif(gif) };
    // SAFETY: Caller guarantees `gif` is a valid `GifFileType` pointer.
    let color_map: *const ColorMapObject = unsafe { (*gif).SColorMap };
    // SAFETY: Caller guarantees `gif` is a valid `GifFileType` pointer.
    let bg_color: c_int = unsafe { (*gif).SBackGroundColor };
    if transparent_index != NO_TRANSPARENT_COLOR && bg_color == transparent_index {
        0x00000000 // Special case: transparent black.
    } else if color_map.is_null()
        // SAFETY: `color_map` was checked to be non-null and was allocated by libgif.
        || unsafe { (*color_map).Colors }.is_null()
        // SAFETY: `color_map` was checked to be non-null and was allocated by libgif.
        || bg_color >= unsafe { (*color_map).ColorCount }
    {
        0xffffffff // Invalid: assume white.
    } else {
        // SAFETY: `color_map` and `(*color_map).Colors` are non-null, and `bg_color` is in
        // `0..(*color_map).ColorCount` (`SBackGroundColor` is read from a `GifByteType`).
        let color: GifColorType = unsafe { *(*color_map).Colors.offset(bg_color as isize) };
        (0xffu32 << 24)
            | ((color.Red as u32) << 16)
            | ((color.Green as u32) << 8)
            | ((color.Blue as u32) << 0)
    }
}

// Find appropriate app extension and get loop count from the next extension.
// We use Chrome's interpretation of the 'loop_count' semantics:
//   if not present -> loop once
//   if present and loop_count == 0, return 0 ('infinite').
//   if present and loop_count != 0, it's the number of *extra* loops
//     so we need to return loop_count + 1 as total loop number.
/// # Safety
/// `gif` must be a valid `GifFileType` pointer.
#[cfg(feature = "webp_have_gif")]
unsafe fn get_loop_count_gif(gif: *const GifFileType) -> u32 {
    let mut i: c_int = 0;
    // SAFETY: Caller guarantees `gif` is a valid `GifFileType` pointer populated by `DGifSlurp`.
    while i < unsafe { (*gif).ImageCount } {
        // SAFETY: `0 <= i < (*gif).ImageCount`, so `SavedImages.offset(i)` is in bounds.
        let image: *const SavedImage = unsafe { (*gif).SavedImages.offset(i as isize) };
        let mut j: c_int = 0;
        // SAFETY: `image` is a valid `SavedImage` pointer in `(*gif).SavedImages`.
        while (j + 1) < unsafe { (*image).ExtensionBlockCount } {
            // SAFETY: `0 <= j` and `j + 1 < (*image).ExtensionBlockCount`, so both `j` and
            // `j + 1` are in bounds of `(*image).ExtensionBlocks`.
            let (eb1, eb2) = unsafe {
                (
                    (*image).ExtensionBlocks.offset(j as isize),
                    (*image).ExtensionBlocks.offset((j + 1) as isize),
                )
            };
            // SAFETY: `eb1` is a valid `ExtensionBlock` pointer in `(*image).ExtensionBlocks`.
            let (eb1_func, eb1_len, signature) =
                unsafe { ((*eb1).Function, (*eb1).ByteCount, (*eb1).Bytes as *const c_char) };
            let signature_is_ok: bool = eb1_func == APPLICATION_EXT_FUNC_CODE
                && eb1_len == 11
                // SAFETY: `eb1_len == 11`, so `signature` points to 11 readable bytes.
                && (unsafe {
                    libc::memcmp(
                        signature as *const c_void,
                        c"NETSCAPE2.0".as_ptr() as *const c_void,
                        11,
                    )
                } == 0
                    // SAFETY: `eb1_len == 11`, so `signature` points to 11 readable bytes.
                    || unsafe {
                        libc::memcmp(
                            signature as *const c_void,
                            c"ANIMEXTS1.0".as_ptr() as *const c_void,
                            11,
                        )
                    } == 0);
            if signature_is_ok
                // SAFETY: `eb2` is a valid `ExtensionBlock` pointer in `(*image).ExtensionBlocks`.
                && unsafe { (*eb2).Function } == CONTINUE_EXT_FUNC_CODE
                // SAFETY: `eb2` is a valid `ExtensionBlock` pointer.
                && unsafe { (*eb2).ByteCount } >= 3
                // SAFETY: `(*eb2).ByteCount >= 3`, so `(*eb2).Bytes.add(0)` is in bounds.
                && unsafe { *(*eb2).Bytes.add(0) } == 1
            {
                // SAFETY: `(*eb2).ByteCount >= 3`, so `Bytes.add(1)` and `Bytes.add(2)` are in
                // bounds.
                let (b1, b2) =
                    unsafe { (*(*eb2).Bytes.add(1) as u32, *(*eb2).Bytes.add(2) as u32) };
                let extra_loop: u32 = (b2 << 8) + (b1 << 0);
                return if extra_loop > 0 { extra_loop + 1 } else { 0 };
            }
            j += 1;
        }
        i += 1;
    }
    1 // Default.
}

// Get duration of 'n'th frame in milliseconds.
/// # Safety
/// `gif` must be a valid `GifFileType` pointer.
#[cfg(feature = "webp_have_gif")]
unsafe fn get_frame_duration_gif(gif: *mut GifFileType, n: c_int) -> c_int {
    // SAFETY: `GraphicsControlBlock` is a `#[repr(C)]` POD struct.
    let mut gcb: GraphicsControlBlock = unsafe { std::mem::zeroed() };
    // SAFETY: `gif` and `gcb` are valid pointers.
    unsafe {
        DGifSavedExtensionToGCB(gif, n, &raw mut gcb);
    }
    gcb.DelayTime * 10
}

// Returns true if frame 'target' completely covers 'covered'.
#[cfg(feature = "webp_have_gif")]
fn covers_frame_gif(target: &GifImageDesc, covered: &GifImageDesc) -> c_int {
    (target.Left <= covered.Left
        && covered.Left + covered.Width <= target.Left + target.Width
        && target.Top <= covered.Top
        && covered.Top + covered.Height <= target.Top + target.Height) as c_int
}

/// # Safety
/// `src` must be valid for `len` bytes, `cmap` must be a valid `ColorMapObject`, and `dst` must
/// be valid for `4 * len` writable bytes.
#[cfg(feature = "webp_have_gif")]
unsafe fn remap_pixels_gif(
    src: *const u8,
    cmap: *const ColorMapObject,
    transparent_color: c_int,
    len: c_int,
    dst: *mut u8,
) -> c_int {
    let mut i: isize = 0;
    while i < len as isize {
        // SAFETY: `i < len`, so `src.offset(i)` and `dst.offset(4 * i + 0..3)` are within bounds.
        unsafe {
            let idx = *src.offset(i) as c_int;
            if idx != transparent_color {
                // If a pixel in the current frame is transparent, we don't modify it, so
                // that we can see-through the corresponding pixel from an earlier frame.
                if idx >= (*cmap).ColorCount {
                    fprintf(get_stderr(), c"Invalid color index: %d\n".as_ptr(), idx);
                    return 0;
                }
                let c: GifColorType = *(*cmap).Colors.offset(idx as isize);
                *dst.offset(4 * i + 0) = c.Red;
                *dst.offset(4 * i + 1) = c.Green;
                *dst.offset(4 * i + 2) = c.Blue;
                *dst.offset(4 * i + 3) = 0xff;
            }
        }
        i += 1;
    }
    1
}

/// # Safety
/// `gif_image` must be a valid `SavedImage` pointer and `dst` must point to a valid canvas buffer
/// with row stride `out_stride`.
#[cfg(feature = "webp_have_gif")]
unsafe fn read_frame_gif(
    gif_image: *const SavedImage,
    mut cmap: *const ColorMapObject,
    transparent_color: c_int,
    out_stride: u32,
    dst: *mut u8,
) -> c_int {
    // SAFETY: Caller guarantees `gif_image` is valid.
    let image_desc: *const GifImageDesc = unsafe { &raw const (*gif_image).ImageDesc };
    let mut in_ptr: *const u8;
    let mut out: *mut u8;
    let mut j: c_int;
    let mut size: size_t = 0;
    let mut offset: size_t = 0;

    // SAFETY: `image_desc` is valid.
    if unsafe { !(*image_desc).ColorMap.is_null() } {
        cmap = unsafe { (*image_desc).ColorMap };
    }

    // SAFETY: `cmap` is checked for null before dereferencing.
    if cmap.is_null() || unsafe { (*cmap).ColorCount != (1 << (*cmap).BitsPerPixel) } {
        // SAFETY: `get_stderr()` returns a valid `FILE*`.
        unsafe {
            fprintf(get_stderr(), c"Potentially corrupt color map.\n".as_ptr());
        }
        return 0;
    }

    // SAFETY: `gif_image` and `image_desc` are valid pointers, and the frame's `(Left, Top)`
    // offset is within the destination canvas buffer `dst`.
    unsafe {
        in_ptr = (*gif_image).RasterBits as *const u8;
        if CheckMultiplicationOverflow((*image_desc).Top as u32, out_stride, &raw mut size) == 0
            || CheckAdditionOverflow(
                size,
                ((*image_desc).Left as u32).wrapping_mul(NUM_CHANNELS),
                &raw mut offset,
            ) == 0
        {
            fprintf(get_stderr(), c"Invalid image description.\n".as_ptr());
            return 0;
        }
        out = dst.add(offset);
    }

    j = 0;
    // SAFETY: `image_desc` is a valid `GifImageDesc` pointer.
    while j < unsafe { (*image_desc).Height } {
        // SAFETY: `j < Height`, so `in_ptr` is valid for `Width` bytes in `RasterBits`, `cmap` is
        // validated above, and `out` is valid for `4 * Width` bytes in the current canvas row.
        unsafe {
            let width = (*image_desc).Width;
            if remap_pixels_gif(in_ptr, cmap, transparent_color, width, out) == 0 {
                return 0;
            }
            in_ptr = in_ptr.offset(width as isize);
            out = out.add(out_stride as usize);
        }
        j += 1;
    }
    1
}

// Read animated GIF bitstream from 'gif_data' into 'AnimatedImage' struct.
/// # Safety
/// `filename` must be null or a valid NUL-terminated platform string (`W_CHAR*`), `gif_data` and
/// `image` must be valid pointers, and `dump_folder` must be null or a valid NUL-terminated
/// `W_CHAR*`.
#[cfg(feature = "webp_have_gif")]
unsafe fn read_animated_gif(
    filename: *const c_char,
    gif_data: *const WebPData,
    image: *mut AnimatedImage,
    dump_frames: c_int,
    dump_folder: *const c_char,
) -> c_int {
    let frame_count: u32;
    let canvas_width: u32;
    let canvas_height: u32;
    let mut i: u32;
    let mut gif_error: c_int = 0;
    let gif: *mut GifFileType;
    // SAFETY: Caller guarantees `gif_data` is valid.
    let mut ctx = GifBufferContext {
        data: unsafe { (*gif_data).bytes },
        size: unsafe { (*gif_data).size },
        offset: 0,
    };

    // SAFETY: `ctx` and `gif_error` are valid pointers for `DGifOpen`.
    gif =
        unsafe { DGifOpen(&raw mut ctx as *mut c_void, Some(memory_read_gif), &raw mut gif_error) };
    if gif.is_null() {
        // SAFETY: `filename` is null or a valid NUL-terminated `W_CHAR` string.
        unsafe {
            wfprintf_stderr_str(
                c"Could not read GIF from memory: %s.\n",
                filename as *const W_CHAR,
            );
        }
        return 0;
    }

    // SAFETY: `gif` is a non-null `GifFileType*` returned by `DGifOpen`.
    gif_error = unsafe { DGifSlurp(gif) };
    if gif_error != GIF_OK {
        // SAFETY: `filename` (or null) and `gif` are valid.
        unsafe {
            wfprintf_stderr_str(c"Could not parse image: %s.\n", filename as *const W_CHAR);
            GIFDisplayError(gif, gif_error);
            DGifCloseFile(gif, null_mut());
        }
        return 0;
    }
    // Animation properties.
    // SAFETY: `image` is a valid writable `AnimatedImage` pointer and `gif` is a valid
    // `GifFileType` pointer populated by `DGifSlurp`.
    unsafe {
        (*image).canvas_width = (*gif).SWidth as u32;
        (*image).canvas_height = (*gif).SHeight as u32;
    }
    // SAFETY: `image` is a valid `AnimatedImage` pointer.
    if unsafe { (*image).canvas_width } > MAX_CANVAS_SIZE as u32
        || unsafe { (*image).canvas_height } > MAX_CANVAS_SIZE as u32
    {
        // SAFETY: `get_stderr()` returns a valid `FILE*` and `image` is valid.
        unsafe {
            fprintf(
                get_stderr(),
                c"Invalid canvas dimension: %d x %d\n".as_ptr(),
                (*image).canvas_width,
                (*image).canvas_height,
            );
            DGifCloseFile(gif, null_mut());
        }
        return 0;
    }
    // SAFETY: `image` and `gif` are valid pointers.
    unsafe {
        (*image).loop_count = get_loop_count_gif(gif);
        (*image).bgcolor = get_background_color_gif(gif);
    }

    // SAFETY: `gif` is a valid `GifFileType` pointer.
    frame_count = unsafe { (*gif).ImageCount as u32 };
    if frame_count == 0 {
        // SAFETY: `gif` is a valid open `GifFileType` pointer.
        unsafe {
            DGifCloseFile(gif, null_mut());
        }
        return 0;
    }

    // SAFETY: `image` is a valid `AnimatedImage` pointer.
    if unsafe { (*image).canvas_width == 0 || (*image).canvas_height == 0 } {
        // SAFETY: `frame_count > 0`, so `(*gif).SavedImages.add(0)` is in bounds, and `image` is
        // valid.
        unsafe {
            (*image).canvas_width = (*(*gif).SavedImages.add(0)).ImageDesc.Width as u32;
            (*image).canvas_height = (*(*gif).SavedImages.add(0)).ImageDesc.Height as u32;
            (*(*gif).SavedImages.add(0)).ImageDesc.Left = 0;
            (*(*gif).SavedImages.add(0)).ImageDesc.Top = 0;
        }
        // SAFETY: `image` is a valid `AnimatedImage` pointer.
        if unsafe { (*image).canvas_width == 0 || (*image).canvas_height == 0 } {
            // SAFETY: `get_stderr()` returns a valid `FILE*` and `gif` is a valid open
            // `GifFileType` pointer.
            unsafe {
                fprintf(get_stderr(), c"Invalid canvas size in GIF.\n".as_ptr());
                DGifCloseFile(gif, null_mut());
            }
            return 0;
        }
    }
    // Allocate frames.
    // SAFETY: `image` is a valid writable `AnimatedImage` pointer with `raw_mem` null (zeroed by
    // caller `ReadAnimatedImageFromMemory`).
    if unsafe { allocate_frames(&mut *image, frame_count) } == 0 {
        // SAFETY: `gif` is a valid open `GifFileType` pointer.
        unsafe {
            DGifCloseFile(gif, null_mut());
        }
        return 0;
    }

    // SAFETY: `image` is a valid `AnimatedImage` pointer.
    (canvas_width, canvas_height) = unsafe { ((*image).canvas_width, (*image).canvas_height) };

    // Decode and reconstruct frames.
    i = 0;
    while i < frame_count {
        let canvas_width_in_bytes: u32 = canvas_width.wrapping_mul(NUM_CHANNELS);
        // SAFETY: `i < frame_count` (`(*gif).ImageCount`), so `SavedImages.add(i as usize)` is in
        // bounds.
        let curr_gif_image: *const SavedImage = unsafe { (*gif).SavedImages.add(i as usize) };
        // SAFETY: `GraphicsControlBlock` is a `#[repr(C)]` POD struct.
        let mut curr_gcb: GraphicsControlBlock = unsafe { std::mem::zeroed() };
        let curr_frame: *mut DecodedFrame;
        let curr_rgba: *mut u8;
        // SAFETY: `curr_gif_image` is valid.
        let (left, top, width, height) = unsafe {
            (
                (*curr_gif_image).ImageDesc.Left,
                (*curr_gif_image).ImageDesc.Top,
                (*curr_gif_image).ImageDesc.Width,
                (*curr_gif_image).ImageDesc.Height,
            )
        };

        if left < 0
            || top < 0
            || width <= 0
            || height <= 0
            || left.wrapping_add(width) as u32 > canvas_width
            || top.wrapping_add(height) as u32 > canvas_height
        {
            // SAFETY: `gif` is a valid open `GifFileType` pointer.
            unsafe {
                DGifCloseFile(gif, null_mut());
            }
            return 0;
        }
        debug_assert!((width as u32) <= GIF_DIM_MAX && (height as u32) <= GIF_DIM_MAX);

        // SAFETY: `gif` is valid, `i < frame_count`, and `curr_gcb` is a valid out-pointer.
        unsafe {
            DGifSavedExtensionToGCB(gif, i as c_int, &raw mut curr_gcb);
        }

        // SAFETY: `i < frame_count`, so `(*image).frames.add(i as usize)` is within the array
        // allocated by `allocate_frames`.
        unsafe {
            curr_frame = (*image).frames.add(i as usize);
            curr_rgba = (*curr_frame).rgba;
            (*curr_frame).duration = get_frame_duration_gif(gif, i as c_int);
            // Force frames with a small or no duration to 100ms to be consistent
            // with web browsers and other transcoding tools (like gif2webp itself).
            if (*curr_frame).duration <= 10 {
                (*curr_frame).duration = 100;
            }
        }

        if i == 0 {
            // Initialize as transparent.
            // SAFETY: `curr_frame` is valid and `curr_rgba` points to
            // `canvas_width * 4 * canvas_height` writable bytes allocated by `allocate_frames`.
            unsafe {
                (*curr_frame).is_key_frame = 1;
                if zero_fill_canvas(curr_rgba, canvas_width, canvas_height) == 0 {
                    DGifCloseFile(gif, null_mut());
                    return 0;
                }
            }
        } else {
            // SAFETY: `0 < i < frame_count`, so `i - 1` is in bounds of `(*image).frames` and
            // `(*gif).SavedImages`.
            let (prev_frame, prev_desc) = unsafe {
                (
                    (*image).frames.add((i - 1) as usize),
                    &raw const (*(*gif).SavedImages.add((i - 1) as usize)).ImageDesc,
                )
            };
            // SAFETY: `GraphicsControlBlock` is a `#[repr(C)]` POD struct.
            let mut prev_gcb: GraphicsControlBlock = unsafe { std::mem::zeroed() };
            // SAFETY: `gif` is valid, `i - 1 < frame_count`, and `prev_gcb` is a valid out-pointer.
            unsafe {
                DGifSavedExtensionToGCB(gif, (i - 1) as c_int, &raw mut prev_gcb);
            }

            // SAFETY: `curr_frame`, `prev_desc`, and `prev_frame` are valid pointers for frames
            // `i` and `i - 1` (`i < frame_count`).
            let is_key_frame = unsafe {
                let k = is_key_frame_gif(
                    prev_desc,
                    prev_gcb.DisposalMode,
                    prev_frame,
                    canvas_width as c_int,
                    canvas_height as c_int,
                );
                (*curr_frame).is_key_frame = k;
                k
            };

            if is_key_frame != 0 {
                // Initialize as transparent.
                // SAFETY: `curr_rgba` points to `canvas_width * 4 * canvas_height` writable bytes.
                unsafe {
                    if zero_fill_canvas(curr_rgba, canvas_width, canvas_height) == 0 {
                        DGifCloseFile(gif, null_mut());
                        return 0;
                    }
                }
            } else {
                let prev_frame_disposed: bool;
                let curr_frame_opaque: bool;
                let prev_frame_completely_covered: bool;
                // Initialize with previous canvas.
                // SAFETY: `0 < i < frame_count`, so `frames.add((i - 1) as usize)` is in bounds,
                // and `prev_rgba` and `curr_rgba` are distinct non-overlapping frame buffers of
                // `canvas_width * 4 * canvas_height` bytes.
                unsafe {
                    let prev_rgba: *mut u8 = (*(*image).frames.add((i - 1) as usize)).rgba;
                    if copy_canvas(prev_rgba, curr_rgba, canvas_width, canvas_height) == 0 {
                        DGifCloseFile(gif, null_mut());
                        return 0;
                    }
                }

                // Dispose previous frame rectangle.
                prev_frame_disposed = prev_gcb.DisposalMode == DISPOSE_BACKGROUND
                    || prev_gcb.DisposalMode == DISPOSE_PREVIOUS;
                curr_frame_opaque = curr_gcb.TransparentColor == NO_TRANSPARENT_COLOR;
                // SAFETY: `curr_gif_image` and `prev_desc` are valid pointers into
                // `(*gif).SavedImages` for frames `i` and `i - 1`.
                prev_frame_completely_covered = curr_frame_opaque
                    && unsafe { covers_frame_gif(&(*curr_gif_image).ImageDesc, &*prev_desc) } != 0;

                if prev_frame_disposed && !prev_frame_completely_covered {
                    match prev_gcb.DisposalMode {
                        DISPOSE_BACKGROUND => {
                            // SAFETY: `curr_rgba` is a valid canvas buffer and `prev_desc`
                            // describes the previous frame's sub-rectangle within the canvas.
                            unsafe {
                                if zero_fill_frame_rect(
                                    curr_rgba,
                                    canvas_width_in_bytes,
                                    (*prev_desc).Left as u32,
                                    (*prev_desc).Top as u32,
                                    (*prev_desc).Width as u32,
                                    (*prev_desc).Height as u32,
                                ) == 0
                                {
                                    DGifCloseFile(gif, null_mut());
                                    return 0;
                                }
                            }
                        }
                        DISPOSE_PREVIOUS => {
                            let mut src_frame_num: c_int = (i as c_int) - 2;
                            while src_frame_num >= 0 {
                                // SAFETY: `GraphicsControlBlock` is a `#[repr(C)]` POD struct.
                                let mut src_frame_gcb: GraphicsControlBlock =
                                    unsafe { std::mem::zeroed() };
                                // SAFETY: `gif` is valid and `0 <= src_frame_num < i <
                                // frame_count`.
                                unsafe {
                                    DGifSavedExtensionToGCB(
                                        gif,
                                        src_frame_num,
                                        &raw mut src_frame_gcb,
                                    );
                                }
                                if src_frame_gcb.DisposalMode != DISPOSE_PREVIOUS {
                                    break;
                                }
                                src_frame_num -= 1;
                            }
                            if src_frame_num >= 0 {
                                // Restore pixels inside previous frame rectangle to
                                // corresponding pixels in source canvas.
                                // SAFETY: `0 <= src_frame_num < i < frame_count`, so
                                // `frames.add(src_frame_num as usize)` is in bounds and distinct
                                // from `curr_rgba`, and `prev_desc` is within the canvas.
                                unsafe {
                                    let src_frame_rgba: *mut u8 =
                                        (*(*image).frames.add(src_frame_num as usize)).rgba;
                                    if copy_frame_rectangle(
                                        src_frame_rgba,
                                        curr_rgba,
                                        canvas_width_in_bytes,
                                        (*prev_desc).Left as u32,
                                        (*prev_desc).Top as u32,
                                        (*prev_desc).Width as u32,
                                        (*prev_desc).Height as u32,
                                    ) == 0
                                    {
                                        DGifCloseFile(gif, null_mut());
                                        return 0;
                                    }
                                }
                            } else {
                                // Source canvas doesn't exist. So clear previous frame
                                // rectangle to background.
                                // SAFETY: `curr_rgba` is a valid canvas buffer and `prev_desc`
                                // describes the previous frame's sub-rectangle within the canvas.
                                unsafe {
                                    if zero_fill_frame_rect(
                                        curr_rgba,
                                        canvas_width_in_bytes,
                                        (*prev_desc).Left as u32,
                                        (*prev_desc).Top as u32,
                                        (*prev_desc).Width as u32,
                                        (*prev_desc).Height as u32,
                                    ) == 0
                                    {
                                        DGifCloseFile(gif, null_mut());
                                        return 0;
                                    }
                                }
                            }
                        }
                        _ => {} // Nothing to do.
                    }
                }
            }
        }

        // Decode current frame.
        // SAFETY: `curr_gif_image` (`i < frame_count`), `(*gif).SColorMap`, and `curr_rgba` are
        // valid for decoding frame `i`.
        if unsafe {
            read_frame_gif(
                curr_gif_image,
                (*gif).SColorMap,
                curr_gcb.TransparentColor,
                canvas_width_in_bytes,
                curr_rgba,
            )
        } == 0
        {
            // SAFETY: `gif` is a valid open `GifFileType` pointer.
            unsafe {
                DGifCloseFile(gif, null_mut());
            }
            return 0;
        }

        if dump_frames != 0 {
            // SAFETY: `filename` and `dump_folder` (or null) are valid NUL-terminated `W_CHAR`
            // strings, and `curr_rgba` holds `canvas_width * 4 * canvas_height` bytes.
            if unsafe {
                dump_frame(
                    filename,
                    dump_folder,
                    i,
                    curr_rgba,
                    canvas_width as c_int,
                    canvas_height as c_int,
                )
            } == 0
            {
                // SAFETY: `gif` is a valid open `GifFileType` pointer.
                unsafe {
                    DGifCloseFile(gif, null_mut());
                }
                return 0;
            }
        }
        i += 1;
    }
    // SAFETY: `image` and `gif` are valid pointers.
    unsafe {
        (*image).format = AnimatedFileFormat::ANIM_GIF;
        DGifCloseFile(gif, null_mut());
    }
    1
}

#[cfg(not(feature = "webp_have_gif"))]
unsafe fn is_gif(data: &WebPData) -> c_int {
    let _ = data;
    0
}

#[cfg(not(feature = "webp_have_gif"))]
unsafe fn read_animated_gif(
    filename: *const c_char,
    gif_data: *const WebPData,
    image: *mut AnimatedImage,
    dump_frames: c_int,
    dump_folder: *const c_char,
) -> c_int {
    let _ = filename;
    let _ = gif_data;
    let _ = image;
    let _ = dump_frames;
    let _ = dump_folder;
    // SAFETY: `get_stderr()` returns a valid `FILE*`.
    unsafe {
        fprintf(
            get_stderr(),
            c"GIF support not compiled. Please install the libgif-dev package before building.\n"
                .as_ptr(),
        );
    }
    0
}

// -----------------------------------------------------------------------------

// Read animated image file into 'AnimatedImage' struct.
// If 'dump_frames' is true, dump frames to 'dump_folder'.
// Previous content of 'image' is obliterated.
// Upon successful return, content of 'image' must be deleted by
// calling 'ClearAnimatedImage'.
/// # Safety
/// `filename` must be null (to read from `stdin`) or a valid NUL-terminated platform string
/// (`W_CHAR*`). `image` must be a valid writable pointer to an `AnimatedImage`. `dump_folder`
/// must be null or a valid NUL-terminated platform string (`W_CHAR*`).
#[unsafe(export_name = prefix!(ReadAnimatedImage))]
pub unsafe extern "C" fn ReadAnimatedImage(
    filename: *const c_char,
    image: *mut AnimatedImage,
    dump_frames: c_int,
    dump_folder: *const c_char,
) -> c_int {
    let ok: c_int;
    // SAFETY: `WebPData` is a `#[repr(C)]` POD struct.
    let mut webp_data: WebPData = unsafe { std::mem::zeroed() };

    // SAFETY: `webp_data` is a valid writable `WebPData` pointer.
    unsafe {
        webp_data_init(&raw mut webp_data);
    }

    // SAFETY: `webp_data.bytes` and `webp_data.size` are valid out-pointers.
    if unsafe { ImgIoUtilReadFile(filename, &raw mut webp_data.bytes, &raw mut webp_data.size) }
        == 0
    {
        // SAFETY: `filename` is a valid NUL-terminated `W_CHAR` string (or null).
        unsafe {
            wfprintf_stderr_str(c"Error reading file: %s\n", filename as *const W_CHAR);
        }
        return 0;
    }

    // SAFETY: `webp_data` holds the buffer allocated by `ImgIoUtilReadFile`, and `image` is valid.
    ok = unsafe {
        ReadAnimatedImageFromMemory(
            filename,
            webp_data.bytes,
            webp_data.size,
            image,
            dump_frames,
            dump_folder,
        )
    };
    if ok == 0 {
        // SAFETY: `filename` is a valid NUL-terminated `W_CHAR` string (or null).
        unsafe {
            wfprintf_stderr_str(c"Error parsing image: %s\n", filename as *const W_CHAR);
        }
    }

    // SAFETY: `webp_data` was initialized by `webp_data_init` and `ImgIoUtilReadFile`.
    unsafe {
        webp_data_clear(&raw mut webp_data);
    }
    ok
}

// Same as 'ReadAnimatedImage', but from a memory buffer.
// filename is only used for log messages.
/// # Safety
/// `filename` must be null or a valid NUL-terminated platform string (`W_CHAR*`), `data` must be
/// valid for `size` readable bytes, `image` must be a valid writable `AnimatedImage` pointer, and
/// `dump_folder` must be null or a valid NUL-terminated platform string (`W_CHAR*`).
#[unsafe(export_name = prefix!(ReadAnimatedImageFromMemory))]
pub unsafe extern "C" fn ReadAnimatedImageFromMemory(
    filename: *const c_char,
    data: *const u8,
    size: size_t,
    image: *mut AnimatedImage,
    dump_frames: c_int,
    dump_folder: *const c_char,
) -> c_int {
    let ok: c_int;
    let webp_data = WebPData { bytes: data, size };

    // SAFETY: Caller guarantees `image` is a valid writable `AnimatedImage` pointer.
    unsafe {
        memset(image as *mut c_void, 0, size_of::<AnimatedImage>());
    }

    // SAFETY: Caller guarantees `webp_data.bytes` is valid for `webp_data.size` readable bytes.
    if unsafe { is_webp(&webp_data) } != 0 {
        // SAFETY: `filename`, `webp_data`, `image`, and `dump_folder` satisfy
        // `read_animated_webp`'s preconditions.
        ok = unsafe {
            read_animated_webp(filename, &raw const webp_data, image, dump_frames, dump_folder)
        };
    // SAFETY: Caller guarantees `webp_data.bytes` is valid for `webp_data.size` readable bytes.
    } else if unsafe { is_gif(&webp_data) } != 0 {
        // SAFETY: `filename`, `webp_data`, `image`, and `dump_folder` satisfy
        // `read_animated_gif`'s preconditions.
        ok = unsafe {
            read_animated_gif(filename, &raw const webp_data, image, dump_frames, dump_folder)
        };
    } else {
        // SAFETY: `filename` is a valid NUL-terminated `W_CHAR` string (or null).
        unsafe {
            wfprintf_stderr_str(
                c"Unknown file type: %s. Supported file types are WebP and GIF\n",
                filename as *const W_CHAR,
            );
        }
        ok = 0;
    }
    if ok == 0 {
        // SAFETY: `image` was zeroed above and any `raw_mem` / `frames` pointers were allocated
        // by `WebPMalloc` in `allocate_frames`.
        unsafe {
            ClearAnimatedImage(image);
        }
    }
    ok
}

fn accumulate(v1: f64, v2: f64, max_diff: &mut f64, sse: &mut f64) {
    let diff = (v1 - v2).abs();
    if diff > *max_diff {
        *max_diff = diff;
    }
    *sse += diff * diff;
}

// Given two RGBA buffers, calculate max pixel difference and PSNR.
// If 'premultiply' is true, R/G/B values will be pre-multiplied by the
// transparency before comparison.
/// # Safety
/// `rgba1` and `rgba2` must point to readable buffers of at least `width * 4 * height` bytes.
/// `max_diff` and `psnr` must be valid writable pointers.
#[unsafe(export_name = prefix!(GetDiffAndPSNR))]
pub unsafe extern "C" fn GetDiffAndPSNR(
    rgba1: *const u8,
    rgba2: *const u8,
    width: u32,
    height: u32,
    premultiply: c_int,
    max_diff: *mut c_int,
    psnr: *mut c_double,
) {
    let stride: u32 = width.wrapping_mul(NUM_CHANNELS);
    const ALPHA_CHANNEL: usize = (NUM_CHANNELS as usize) - 1;
    let mut f_max_diff: f64 = 0.0;
    let mut sse: f64 = 0.0;
    let mut x: u32;
    let mut y: u32 = 0;
    while y < height {
        x = 0;
        while x < stride {
            let mut k: usize;
            let offset: size_t = (y as size_t) * (stride as size_t) + (x as size_t);
            // SAFETY: `offset + 0..4` is within `width * 4 * height` bytes of `rgba1` and `rgba2`.
            let alpha1: c_int = unsafe { *rgba1.add(offset + ALPHA_CHANNEL) as c_int };
            // SAFETY: Same as above for `rgba2`.
            let alpha2: c_int = unsafe { *rgba2.add(offset + ALPHA_CHANNEL) as c_int };
            accumulate(alpha1 as f64, alpha2 as f64, &mut f_max_diff, &mut sse);
            if premultiply == 0 {
                k = 0;
                while k < ALPHA_CHANNEL {
                    // SAFETY: `offset + k` is in bounds of `rgba1` and `rgba2`.
                    let c1 = unsafe { *rgba1.add(offset + k) as f64 };
                    // SAFETY: `offset + k` is in bounds of `rgba2`.
                    let c2 = unsafe { *rgba2.add(offset + k) as f64 };
                    accumulate(c1, c2, &mut f_max_diff, &mut sse);
                    k += 1;
                }
            } else {
                // premultiply R/G/B channels with alpha value
                k = 0;
                while k < ALPHA_CHANNEL {
                    // SAFETY: `offset + k` is in bounds of `rgba1`.
                    let c1 = unsafe { *rgba1.add(offset + k) as f64 } * (alpha1 as f64) / 255.0;
                    // SAFETY: `offset + k` is in bounds of `rgba2`.
                    let c2 = unsafe { *rgba2.add(offset + k) as f64 } * (alpha2 as f64) / 255.0;
                    accumulate(c1, c2, &mut f_max_diff, &mut sse);
                    k += 1;
                }
            }
            x = x.wrapping_add(NUM_CHANNELS);
        }
        y += 1;
    }
    // SAFETY: Caller guarantees `max_diff` and `psnr` are valid writable pointers.
    unsafe {
        *max_diff = f_max_diff as c_int;
        if *max_diff == 0 {
            *psnr = 99.0; // PSNR when images are identical.
        } else {
            sse /= stride.wrapping_mul(height) as f64;
            debug_assert!(sse != 0.0);
            *psnr = 4.3429448 * (255.0 * 255.0 / sse).ln();
        }
    }
}

// Return library versions used by anim_util.
/// # Safety
/// `decoder_version` and `demux_version` must be null or valid, aligned, writable pointers.
// SAFETY: `prefix!(GetAnimatedImageVersions)` is a globally unique C symbol matching
// `examples/anim_util.h`.
#[unsafe(export_name = prefix!(GetAnimatedImageVersions))]
pub unsafe extern "C" fn GetAnimatedImageVersions(
    decoder_version: *mut c_int,
    demux_version: *mut c_int,
) {
    let dec_ver = WebPGetDecoderVersion();
    let demux_ver = WebPGetDemuxVersion();
    if !decoder_version.is_null() {
        // SAFETY: `decoder_version` is non-null, and caller guarantees it is aligned and valid for
        // a `c_int` write.
        unsafe {
            decoder_version.write(dec_ver);
        }
    }
    if !demux_version.is_null() {
        // SAFETY: `demux_version` is non-null, and caller guarantees it is aligned and valid for a
        // `c_int` write.
        unsafe {
            demux_version.write(demux_ver);
        }
    }
}

// -----------------------------------------------------------------------------
// ==== RUST PORT ====
// -----------------------------------------------------------------------------

#[cfg(not(target_os = "windows"))]
#[allow(non_camel_case_types)]
type W_CHAR = c_char;

#[cfg(target_os = "windows")]
#[allow(non_camel_case_types)]
type W_CHAR = u16;

#[cfg(target_os = "windows")]
const _O_U8TEXT: c_int = 0x40000;

// TODO(b/425837989): Deduplicate stdio and CLI helpers into example_utils_rs.
#[cfg(not(target_os = "windows"))]
// SAFETY: `stderr` and `snprintf` are standard C library symbols on Unix platforms.
unsafe extern "C" {
    static stderr: *mut FILE;
    fn snprintf(s: *mut c_char, maxlen: size_t, format: *const c_char, ...) -> c_int;
}

#[cfg(target_os = "windows")]
// SAFETY: Standard Windows CRT symbols from `ucrt` / `vcruntime`.
unsafe extern "C" {
    fn __acrt_iob_func(index: c_uint) -> *mut FILE;
    fn _fileno(stream: *mut FILE) -> c_int;
    fn _setmode(fd: c_int, mode: c_int) -> c_int;
    fn _wfopen(filename: *const u16, mode: *const u16) -> *mut FILE;
    fn wcslen(s: *const u16) -> size_t;
    fn wcsrchr(s: *const u16, c: u16) -> *const u16;
    fn _snwprintf(buffer: *mut u16, count: size_t, format: *const u16, ...) -> c_int;
    fn fwprintf(stream: *mut FILE, format: *const u16, ...) -> c_int;
}

#[cfg(not(target_os = "windows"))]
#[inline(always)]
fn get_stderr() -> *mut FILE {
    // SAFETY: `stderr` is a valid C standard stream pointer.
    unsafe { stderr }
}

#[cfg(target_os = "windows")]
#[inline(always)]
fn get_stderr() -> *mut FILE {
    // SAFETY: `__acrt_iob_func(2)` returns the standard error `FILE*` on Windows CRT.
    unsafe { __acrt_iob_func(2) }
}

#[cfg(not(target_os = "windows"))]
fn to_w_char_dot() -> *const c_char {
    c".".as_ptr()
}

#[cfg(target_os = "windows")]
fn to_w_char_dot() -> *const c_char {
    static DOT_UTF16: [u16; 2] = [b'.' as u16, 0];
    DOT_UTF16.as_ptr() as *const c_char
}

#[cfg(not(target_os = "windows"))]
fn to_w_char_null() -> *const W_CHAR {
    c"(null)".as_ptr()
}

#[cfg(target_os = "windows")]
fn to_w_char_null() -> *const W_CHAR {
    static NULL_UTF16: [u16; 7] =
        [b'(' as u16, b'n' as u16, b'u' as u16, b'l' as u16, b'l' as u16, b')' as u16, 0];
    NULL_UTF16.as_ptr()
}

#[cfg(not(target_os = "windows"))]
unsafe fn wstrrchr_slash(filename: *const c_char) -> *const W_CHAR {
    // SAFETY: Caller guarantees `filename` is a valid NUL-terminated string.
    unsafe { libc::strrchr(filename, b'/' as c_int) }
}

#[cfg(target_os = "windows")]
unsafe fn wstrrchr_slash(filename: *const c_char) -> *const W_CHAR {
    // SAFETY: Caller guarantees `filename` is a valid NUL-terminated wide string (`u16*`).
    unsafe { wcsrchr(filename as *const u16, b'/' as u16) }
}

#[cfg(not(target_os = "windows"))]
unsafe fn wstrlen(s: *const c_char) -> size_t {
    // SAFETY: Caller guarantees `s` is a valid NUL-terminated string.
    unsafe { libc::strlen(s) }
}

#[cfg(target_os = "windows")]
unsafe fn wstrlen(s: *const c_char) -> size_t {
    // SAFETY: Caller guarantees `s` is a valid NUL-terminated wide string (`u16*`).
    unsafe { wcslen(s as *const u16) }
}

#[cfg(not(target_os = "windows"))]
unsafe fn wsnprintf_frame_pam(
    file_name: *mut W_CHAR,
    max_len: size_t,
    dump_folder: *const W_CHAR,
    base_name: *const W_CHAR,
    frame_num: u32,
) -> c_int {
    // SAFETY: Caller guarantees `file_name` has capacity `max_len` and `dump_folder` / `base_name`
    // are valid NUL-terminated strings.
    unsafe {
        snprintf(
            file_name,
            max_len,
            c"%s/%s_frame_%d.pam".as_ptr(),
            dump_folder,
            base_name,
            frame_num,
        )
    }
}

#[cfg(target_os = "windows")]
unsafe fn wsnprintf_frame_pam(
    file_name: *mut W_CHAR,
    max_len: size_t,
    dump_folder: *const W_CHAR,
    base_name: *const W_CHAR,
    frame_num: u32,
) -> c_int {
    // L"%s/%s_frame_%d.pam\0"
    static FMT_UTF16: [u16; 19] = [
        b'%' as u16,
        b's' as u16,
        b'/' as u16,
        b'%' as u16,
        b's' as u16,
        b'_' as u16,
        b'f' as u16,
        b'r' as u16,
        b'a' as u16,
        b'm' as u16,
        b'e' as u16,
        b'_' as u16,
        b'%' as u16,
        b'd' as u16,
        b'.' as u16,
        b'p' as u16,
        b'a' as u16,
        b'm' as u16,
        0,
    ];
    // SAFETY: Caller guarantees `file_name` has capacity `max_len` `u16` elements and
    // `dump_folder` / `base_name` are valid NUL-terminated wide strings.
    unsafe { _snwprintf(file_name, max_len, FMT_UTF16.as_ptr(), dump_folder, base_name, frame_num) }
}

#[cfg(not(target_os = "windows"))]
unsafe fn wfopen_wb(file_name: *const W_CHAR) -> *mut FILE {
    // SAFETY: Caller guarantees `file_name` is a valid NUL-terminated string.
    unsafe { libc::fopen(file_name, c"wb".as_ptr()) }
}

#[cfg(target_os = "windows")]
unsafe fn wfopen_wb(file_name: *const W_CHAR) -> *mut FILE {
    static WB_UTF16: [u16; 3] = [b'w' as u16, b'b' as u16, 0];
    // SAFETY: Caller guarantees `file_name` is a valid NUL-terminated wide string.
    unsafe { _wfopen(file_name, WB_UTF16.as_ptr()) }
}

/// # Safety
/// `fmt` must be an ASCII format string containing a single `%s` specifier and fewer than 96
/// bytes, and `arg` must be null or a valid NUL-terminated `W_CHAR` string.
#[cfg(not(target_os = "windows"))]
unsafe fn wfprintf_stderr_str(fmt: &core::ffi::CStr, arg: *const W_CHAR) {
    let arg = if arg.is_null() { to_w_char_null() } else { arg };
    // SAFETY: `fmt` is a valid CStr with a single `%s` specifier, `arg` is a non-null
    // NUL-terminated string, and `get_stderr()` returns a valid `FILE*`.
    unsafe {
        fprintf(get_stderr(), fmt.as_ptr(), arg);
    }
}

/// # Safety
/// `fmt` must be an ASCII format string containing a single `%s` specifier and fewer than 96
/// bytes, and `arg` must be null or a valid NUL-terminated UTF-16 `W_CHAR` string.
#[cfg(target_os = "windows")]
unsafe fn wfprintf_stderr_str(fmt: &core::ffi::CStr, arg: *const W_CHAR) {
    let arg = if arg.is_null() { to_w_char_null() } else { arg };
    let mut wide_fmt = [0u16; 96];
    let bytes = fmt.to_bytes();
    debug_assert!(bytes.len() < wide_fmt.len());
    for (i, &b) in bytes.iter().enumerate() {
        wide_fmt[i] = b as u16;
    }
    // SAFETY: Matches `WFPRINTF(stderr, STR, arg)` in `examples/unicode.h:64-72`, with `arg`
    // guaranteed non-null and NUL-terminated above.
    unsafe {
        let stream = get_stderr();
        libc::fflush(stream);
        let prev_mode = _setmode(_fileno(stream), _O_U8TEXT);
        fwprintf(stream, wide_fmt.as_ptr(), arg);
        libc::fflush(stream);
        let _ = _setmode(_fileno(stream), prev_mode);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::path::Path;

    #[gtest]
    fn allocate_frames_rejects_overflow_and_zero_dimensions() {
        let mut img =
            AnimatedImage { canvas_width: 65536, canvas_height: 65536, ..AnimatedImage::default() };
        // SAFETY: `img.raw_mem` is null.
        expect_eq!(unsafe { allocate_frames(&mut img, u32::MAX) }, 0);
        expect_eq!(img.frames, null_mut());
        expect_eq!(img.raw_mem, null_mut());

        img.canvas_width = u32::MAX;
        img.canvas_height = u32::MAX;
        // SAFETY: `img.raw_mem` is null.
        expect_eq!(unsafe { allocate_frames(&mut img, 1) }, 0);
        expect_eq!(img.frames, null_mut());

        img.canvas_width = 0;
        img.canvas_height = 4;
        // SAFETY: `img.raw_mem` is null.
        expect_eq!(unsafe { allocate_frames(&mut img, 1) }, 0);

        img.canvas_width = 2;
        img.canvas_height = 3;
        // SAFETY: `img.raw_mem` is null.
        expect_eq!(unsafe { allocate_frames(&mut img, 0) }, 0);

        const W_LO: u32 = (1 << 31) - (1 << 16) + 1; // 0x7fff_0001
        const W_HI: u32 = (1 << 31) + (1 << 16) + 1; // 0x8001_0001; 4 * W_LO * W_HI == 2^64 + 4
        img.canvas_width = W_LO;
        img.canvas_height = W_HI;
        // SAFETY: `img.raw_mem` is null.
        expect_eq!(unsafe { allocate_frames(&mut img, 1) }, 0);
        expect_eq!(img.frames, null_mut());
        expect_eq!(img.raw_mem, null_mut());

        img.canvas_width = W_HI / 5;
        img.canvas_height = W_LO;
        // SAFETY: `img.raw_mem` is null.
        expect_eq!(unsafe { allocate_frames(&mut img, 5) }, 0);
        expect_eq!(img.frames, null_mut());
        expect_eq!(img.raw_mem, null_mut());
    }

    #[gtest]
    fn allocate_frames_and_clear_animated_image_round_trip() -> Result<()> {
        let mut img =
            AnimatedImage { canvas_width: 2, canvas_height: 3, ..AnimatedImage::default() };
        // SAFETY: `img.raw_mem` is null.
        verify_eq!(unsafe { allocate_frames(&mut img, 2) }, 1)?;
        verify_eq!(img.num_frames, 2)?;
        verify_ne!(img.frames, null_mut())?;
        verify_ne!(img.raw_mem, null_mut())?;

        // SAFETY: `allocate_frames` initialized 2 `DecodedFrame` entries at `img.frames`.
        let frames = unsafe { std::slice::from_raw_parts(img.frames, 2) };
        let expected_stride = 2usize * 4 * 3;
        // SAFETY: Both `frames[0].rgba` and `frames[1].rgba` lie within `img.raw_mem` separated
        // by `expected_stride` bytes.
        let offset = unsafe { frames[1].rgba.offset_from(frames[0].rgba) };
        expect_eq!(offset, expected_stride as isize);
        expect_eq!(frames[0].duration, 0);
        expect_eq!(frames[0].is_key_frame, 0);

        // SAFETY: `ClearAnimatedImage` explicitly accepts null as a no-op.
        unsafe {
            ClearAnimatedImage(null_mut());
        }
        // SAFETY: `img` was populated by `allocate_frames` via `WebPMalloc`.
        unsafe {
            ClearAnimatedImage(&raw mut img);
        }
        expect_eq!(img.num_frames, 0);
        expect_eq!(img.frames, null_mut());
        expect_eq!(img.raw_mem, null_mut());
        Ok(())
    }

    #[gtest]
    fn cleanup_transparent_pixels_zeroes_only_zero_alpha() {
        let mut pixels = [
            10u8, 20, 30, 0, // transparent -> zeroed
            40, 50, 60, 1, // non-zero alpha -> preserved
            70, 80, 90, 255, // opaque -> preserved
            99, 100, // trailing incomplete pixel -> untouched
        ];
        cleanup_transparent_pixels(&mut pixels);
        expect_eq!(pixels, [0, 0, 0, 0, 40, 50, 60, 1, 70, 80, 90, 255, 99, 100]);
    }

    #[gtest]
    fn get_animated_image_versions_handles_null_and_outputs() {
        // SAFETY: Null pointers are explicitly ignored by `GetAnimatedImageVersions`.
        unsafe {
            GetAnimatedImageVersions(null_mut(), null_mut());
        }
        let mut dec_ver = 0;
        let mut demux_ver = 0;
        // SAFETY: `dec_ver` is a valid writable `c_int`, and `demux_version` is null.
        unsafe {
            GetAnimatedImageVersions(&raw mut dec_ver, null_mut());
        }
        expect_gt!(dec_ver, 0);
        // SAFETY: Both `dec_ver` and `demux_ver` are valid writable `c_int` pointers.
        unsafe {
            GetAnimatedImageVersions(&raw mut dec_ver, &raw mut demux_ver);
        }
        expect_gt!(dec_ver, 0);
        expect_gt!(demux_ver, 0);
    }


    #[gtest]
    fn read_animated_image_from_memory_handles_null_filename_on_error() {
        let invalid_bytes = b"not_a_webp_or_gif";
        let mut image = AnimatedImage::default();
        // SAFETY: `filename` is null, `invalid_bytes` is valid for `invalid_bytes.len()` bytes,
        // and `image` is a valid `AnimatedImage`.
        let ok = unsafe {
            ReadAnimatedImageFromMemory(
                null(),
                invalid_bytes.as_ptr(),
                invalid_bytes.len(),
                &raw mut image,
                0,
                null(),
            )
        };
        expect_eq!(ok, 0);
        expect_eq!(image.frames, null_mut());
        expect_eq!(image.raw_mem, null_mut());
    }

}
