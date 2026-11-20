// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Checks if given pair of animated GIF/WebP images are identical:
//! That is: their reconstructed canvases match pixel-by-pixel and their other
//! animation properties (loop count etc) also match.
//!
//! example: anim_diff foo.gif bar.webp

#![deny(rust_2024_compatibility)]
#![allow(dead_code, unused_imports)]

mod r#impl;
pub(crate) use r#impl::*;

use crate::anim_util_rs::{
    AnimatedFileFormat, AnimatedImage, CheckAdditionOverflow, CheckMultiplicationOverflow,
    ClearAnimatedImage, GetAnimatedImageVersions, GetDiffAndPSNR, ReadAnimatedImage,
};
use crate::example_utils_rs::{ExUtilGetFloat, ExUtilGetInt};
use std::ffi::{c_char, c_int, CStr, CString, OsStr};
use std::io::{self, Write};
use std::ptr;
use std::slice;

// Returns true if 'a + b' will overflow.
fn addition_will_overflow(a: c_int, b: c_int) -> bool {
    (b > 0) && (a > c_int::MAX - b)
}

fn frames_are_equal(rgba1: &[u8], rgba2: &[u8], width: u32, height: u32) -> bool {
    // Always * 4 for 'DecodedFrame.rgba'.
    let stride = width.wrapping_mul(4);
    let mut size: usize = 0;
    // SAFETY: `size` is a valid writable `size_t` pointer.
    if unsafe { CheckMultiplicationOverflow(stride, height, &raw mut size) } == 0 {
        return false;
    }
    rgba1[..size] == rgba2[..size]
}

#[inline]
fn pixels_are_similar(src: u32, dst: u32, max_allowed_diff: c_int) -> bool {
    let src_a = ((src >> 24) & 0xff) as c_int;
    let src_r = ((src >> 16) & 0xff) as c_int;
    let src_g = ((src >> 8) & 0xff) as c_int;
    let src_b = (src & 0xff) as c_int;
    let dst_a = ((dst >> 24) & 0xff) as c_int;
    let dst_r = ((dst >> 16) & 0xff) as c_int;
    let dst_g = ((dst >> 8) & 0xff) as c_int;
    let dst_b = (dst & 0xff) as c_int;
    // Channel values are in 0..=255, so `src_c * src_a - dst_c * dst_a` is in -65025..=65025 and
    // never overflows `c_int`. Widen `max_allowed_diff * 255` to `i64` because `max_allowed_diff`
    // comes from `-max_diff <int>` on the CLI and values > `c_int::MAX / 255` would overflow
    // `c_int`.
    let scaled_max_diff = i64::from(max_allowed_diff) * 255;

    (i64::from((src_r * src_a - dst_r * dst_a).abs()) <= scaled_max_diff)
        && (i64::from((src_g * src_a - dst_g * dst_a).abs()) <= scaled_max_diff)
        && (i64::from((src_b * src_a - dst_b * dst_a).abs()) <= scaled_max_diff)
        && ((src_a - dst_a).abs() <= max_allowed_diff)
}

fn frames_are_similar(
    rgba1: &[u8],
    rgba2: &[u8],
    width: usize,
    height: usize,
    max_allowed_diff: c_int,
) -> bool {
    debug_assert!(
        max_allowed_diff > 0,
        "max_allowed_diff must be positive, got {max_allowed_diff}"
    );
    let stride = (width as u32).wrapping_mul(4);
    for j in 0..height {
        for i in 0..width {
            let mut offset_row: usize = 0;
            let mut offset: usize = 0;
            // SAFETY: `offset_row` and `offset` are valid writable `size_t` pointers.
            if unsafe {
                CheckMultiplicationOverflow(j as u32, stride, &raw mut offset_row) == 0
                    || CheckAdditionOverflow(offset_row, i as u32, &raw mut offset) == 0
            } || !pixels_are_similar(
                u32::from(rgba1[offset]),
                u32::from(rgba2[offset]),
                max_allowed_diff,
            ) {
                return false;
            }
        }
    }
    true
}

// Minimize number of frames by combining successive frames that have at max
// 'max_diff' difference per channel between corresponding pixels.
/// # Safety
/// `img` must have been populated by [`ReadAnimatedImage`] (so `img.frames` points to at least
/// `img.num_frames` initialized `DecodedFrame` entries and each `rgba` points to at least
/// `img.canvas_width * 4 * img.canvas_height` initialized bytes) and not modified since.
unsafe fn minimize_animation_frames(img: &mut AnimatedImage, max_diff: c_int) {
    let width = img.canvas_width as usize;
    let height = img.canvas_height as usize;
    let mut frame_bytes: usize = 0;
    // SAFETY: `frame_bytes` is a valid writable `size_t` pointer.
    let _ = unsafe {
        CheckMultiplicationOverflow(
            img.canvas_width.wrapping_mul(4),
            img.canvas_height,
            &raw mut frame_bytes,
        )
    };

    let mut i: usize = 1;
    while i < img.num_frames as usize {
        let num_frames = img.num_frames as usize;
        // SAFETY: `img.frames` points to at least `img.num_frames` initialized `DecodedFrame`s
        // allocated by `AllocateFrames` (or test fixtures).
        let frames = unsafe { slice::from_raw_parts_mut(img.frames, num_frames) };
        let frame1_duration = frames[i - 1].duration;
        let frame2_duration = frames[i].duration;
        // If merging frames will result in integer overflow for 'duration',
        // skip merging.
        if addition_will_overflow(frame1_duration, frame2_duration) {
            i += 1;
            continue;
        }
        let (rgba1, rgba2) = if frame_bytes == 0 {
            (&[][..], &[][..])
        } else {
            // SAFETY: Each `DecodedFrame.rgba` points to `frame_bytes` initialized RGBA bytes
            // within `img.raw_mem`.
            unsafe {
                (
                    slice::from_raw_parts(frames[i - 1].rgba, frame_bytes),
                    slice::from_raw_parts(frames[i].rgba, frame_bytes),
                )
            }
        };
        let should_merge_frames = if max_diff > 0 {
            frames_are_similar(rgba1, rgba2, width, height, max_diff)
        } else {
            frames_are_equal(rgba1, rgba2, img.canvas_width, img.canvas_height)
        };
        if should_merge_frames {
            // Merge 'i+1'th frame into 'i'th frame.
            frames[i - 1].duration = frame1_duration.wrapping_add(frame2_duration);
            if i + 1 < num_frames {
                frames.copy_within((i + 1)..num_frames, i);
            }
            img.num_frames -= 1;
        } else {
            i += 1;
        }
    }
}

fn compare_values(a: u32, b: u32, output_str: &str) -> bool {
    if a != b {
        let _ = writeln!(io::stderr(), "{output_str}: {} vs {}", a as i32, b as i32);
        return false;
    }
    true
}

fn compare_background_color(bg1: u32, bg2: u32, premultiply: c_int) -> bool {
    if premultiply != 0 {
        let alpha1 = (bg1 >> 24) & 0xff;
        let alpha2 = (bg2 >> 24) & 0xff;
        if alpha1 == 0 && alpha2 == 0 {
            return true;
        }
    }
    if bg1 != bg2 {
        let _ = writeln!(
            io::stderr(),
            "Background color mismatch: 0x{bg1:08x} vs 0x{bg2:08x}"
        );
        return false;
    }
    true
}

// Note: As long as frame durations and reconstructed frames are identical, it
// is OK for other aspects like offsets, dispose/blend method to vary.
/// # Safety
/// `img1` and `img2` must have been populated by [`ReadAnimatedImage`] (so each `frames` pointer
/// references at least `num_frames` initialized `DecodedFrame` entries and each `rgba` pointer
/// references at least `canvas_width * 4 * canvas_height` initialized bytes) and not modified
/// since (except by [`minimize_animation_frames`]).
unsafe fn compare_animated_image_pair(
    img1: &AnimatedImage,
    img2: &AnimatedImage,
    premultiply: c_int,
    min_psnr: f64,
) -> bool {
    let mut ok = true;
    let is_multi_frame_image = img1.num_frames > 1;

    ok &= compare_values(
        img1.canvas_width,
        img2.canvas_width,
        "Canvas width mismatch",
    );
    ok &= compare_values(
        img1.canvas_height,
        img2.canvas_height,
        "Canvas height mismatch",
    );
    ok &= compare_values(img1.num_frames, img2.num_frames, "Frame count mismatch");
    if !ok {
        return false; // These are fatal failures, can't proceed.
    }

    if is_multi_frame_image {
        // Checks relevant for multi-frame images only.
        // Transcodes to webp increase the gif loop count by 1 for compatibility.
        // When the gif has the maximum value the webp value will be off by one.
        let max_loop_count_workaround = (img1.format == AnimatedFileFormat::ANIM_GIF
            && img1.loop_count == 65536
            && img2.format == AnimatedFileFormat::ANIM_WEBP
            && img2.loop_count == 65535)
            || (img1.format == AnimatedFileFormat::ANIM_WEBP
                && img1.loop_count == 65535
                && img2.format == AnimatedFileFormat::ANIM_GIF
                && img2.loop_count == 65536);
        ok &= max_loop_count_workaround
            || compare_values(img1.loop_count, img2.loop_count, "Loop count mismatch");
        ok &= compare_background_color(img1.bgcolor, img2.bgcolor, premultiply);
    }

    let num_frames = img1.num_frames as usize;
    let (frames1, frames2) = if num_frames == 0 {
        (&[][..], &[][..])
    } else {
        // SAFETY: `img1.num_frames == img2.num_frames == num_frames > 0`, and both `frames`
        // pointers reference `num_frames` initialized `DecodedFrame` elements.
        unsafe {
            (
                slice::from_raw_parts(img1.frames, num_frames),
                slice::from_raw_parts(img2.frames, num_frames),
            )
        }
    };

    for i in 0..num_frames {
        // Pixel-by-pixel comparison.
        let rgba1 = frames1[i].rgba;
        let rgba2 = frames2[i].rgba;
        let mut max_diff: c_int = 0;
        let mut psnr: f64 = 0.0;
        if is_multi_frame_image {
            // Check relevant for multi-frame images only.
            let msg = format!("Frame #{}, duration mismatch", i as i32);
            ok = ok && compare_values(frames1[i].duration as u32, frames2[i].duration as u32, &msg);
        }
        // SAFETY: `rgba1` and `rgba2` each point to `canvas_width * 4 * canvas_height` initialized
        // RGBA bytes, and `max_diff` / `psnr` are valid out-pointers.
        unsafe {
            GetDiffAndPSNR(
                rgba1,
                rgba2,
                img1.canvas_width,
                img1.canvas_height,
                premultiply,
                &raw mut max_diff,
                &raw mut psnr,
            );
        }
        if min_psnr > 0.0 {
            if psnr < min_psnr {
                let _ = writeln!(
                    io::stderr(),
                    "Frame #{}, psnr = {:.2} (min_psnr = {:.6})",
                    i as i32,
                    psnr,
                    min_psnr
                );
                ok = false;
            }
        } else if max_diff != 0 {
            let _ = writeln!(
                io::stderr(),
                "Frame #{}, max pixel diff: {max_diff}",
                i as i32
            );
            ok = false;
        }
    }
    ok
}

fn help() {
    write_stdout(format_args!(
        "Usage: anim_diff <image1> <image2> [options]\n"
    ));
    write_stdout(format_args!("\nOptions:\n"));
    write_stdout(format_args!(
        "  -dump_frames <folder> dump decoded frames in PAM format\n"
    ));
    write_stdout(format_args!(
        "  -min_psnr <float> ... minimum per-frame PSNR\n"
    ));
    write_stdout(format_args!(
        "  -raw_comparison ..... if this flag is not used, RGB is\n"
    ));
    write_stdout(format_args!(
        "                        premultiplied before comparison\n"
    ));
    write_stdout(format_args!(
        "  -max_diff <int> ..... maximum allowed difference per channel\n"
    ));
    write_stdout(format_args!(
        "                        between corresponding pixels in subsequent\n"
    ));
    write_stdout(format_args!("                        frames\n"));
    write_stdout(format_args!("  -h .................. this help\n"));
    write_stdout(format_args!(
        "  -version ............ print version number and exit\n"
    ));
}

/// Entry point matching C `main(int argc, const char* argv[])`.
/// Returns 0 on success, 1 if animation files differ, and 2 for any error.
///
/// # Safety
/// If `argc > 0`, `argv` must point to at least `argc` valid, non-null, NUL-terminated C string
/// pointers that remain valid for the duration of this call.
pub unsafe fn anim_diff_main(argc: c_int, argv: *mut *const c_char) -> c_int {
    let mut return_code: c_int = 2;
    let mut dump_frames: c_int = 0;
    let mut dump_folder: *const c_char = ptr::null();
    let mut min_psnr: f64 = 0.0;
    let mut got_input1 = false;
    let mut got_input2 = false;
    let mut premultiply: c_int = 1;
    let mut max_diff: c_int = 0;
    let mut files: [*const c_char; 2] = [ptr::null(), ptr::null()];

    let mut c: c_int = 1;
    while c < argc {
        let mut parse_error: c_int = 0;
        // SAFETY: `1 <= c < argc`, and caller guarantees `argv[0..argc]` are valid C strings.
        let arg_ptr = unsafe { *argv.add(c as usize) };
        // SAFETY: `arg_ptr` is a valid NUL-terminated C string.
        let arg_bytes = unsafe { CStr::from_ptr(arg_ptr) }.to_bytes();

        match arg_bytes {
            b"-dump_frames" => {
                if c < argc - 1 {
                    dump_frames = 1;
                    c += 1;
                    // SAFETY: `c < argc`, so `argv[c]` is within bounds.
                    dump_folder = unsafe { *argv.add(c as usize) };
                } else {
                    parse_error = 1;
                }
            }
            b"-min_psnr" => {
                if c < argc - 1 {
                    c += 1;
                    // SAFETY: `c < argc`, so `argv[c]` is a valid C string, and `&raw mut
                    // parse_error` is a valid out-pointer.
                    min_psnr = f64::from(unsafe {
                        let val_ptr = *argv.add(c as usize);
                        ExUtilGetFloat(val_ptr, &raw mut parse_error)
                    });
                } else {
                    parse_error = 1;
                }
            }
            b"-raw_comparison" => {
                premultiply = 0;
            }
            b"-max_diff" => {
                if c < argc - 1 {
                    c += 1;
                    // SAFETY: `c < argc`, so `argv[c]` is a valid C string, and `&raw mut
                    // parse_error` is a valid out-pointer.
                    max_diff = unsafe {
                        let val_ptr = *argv.add(c as usize);
                        ExUtilGetInt(val_ptr, 0, &raw mut parse_error)
                    };
                } else {
                    parse_error = 1;
                }
            }
            b"-h" | b"-help" => {
                help();
                flush_stdio();
                return 0;
            }
            b"-version" => {
                let mut dec_version: c_int = 0;
                let mut demux_version: c_int = 0;
                // SAFETY: Both version pointers are valid out-parameters.
                unsafe {
                    GetAnimatedImageVersions(&raw mut dec_version, &raw mut demux_version);
                }
                write_stdout(format_args!(
                    "WebP Decoder version: {}.{}.{}\nWebP Demux version: {}.{}.{}\n",
                    (dec_version >> 16) & 0xff,
                    (dec_version >> 8) & 0xff,
                    dec_version & 0xff,
                    (demux_version >> 16) & 0xff,
                    (demux_version >> 8) & 0xff,
                    demux_version & 0xff,
                ));
                flush_stdio();
                return 0;
            }
            _ => {
                if !got_input1 {
                    files[0] = arg_ptr;
                    got_input1 = true;
                } else if !got_input2 {
                    files[1] = arg_ptr;
                    got_input2 = true;
                } else {
                    parse_error = 1;
                }
            }
        }

        if parse_error != 0 {
            help();
            flush_stdio();
            return return_code;
        }
        c += 1;
    }

    if argc < 3 || !got_input2 {
        help();
        flush_stdio();
        return return_code;
    }

    if dump_frames != 0 {
        // SAFETY: `dump_frames != 0` only when `dump_folder` was set from a valid `argv` entry.
        let folder_bytes = unsafe { CStr::from_ptr(dump_folder) }.to_bytes();
        write_stdout_bytes(b"Dumping decoded frames in: ");
        write_stdout_bytes(folder_bytes);
        write_stdout_bytes(b"\n");
    }

    #[cfg(target_os = "windows")]
    // SAFETY: When `dump_folder` is non-null (`dump_frames != 0`), it points to a valid
    // NUL-terminated C string from `argv`.
    let dump_folder_wide =
        (!dump_folder.is_null()).then(|| unsafe { cstr_to_wide_nul(dump_folder) });
    #[cfg(target_os = "windows")]
    let dump_folder_platform: *const c_char = dump_folder_wide
        .as_ref()
        .map_or(ptr::null(), |w| w.as_ptr().cast::<c_char>());
    #[cfg(not(target_os = "windows"))]
    let dump_folder_platform: *const c_char = dump_folder;

    let mut images = AnimatedImagesGuard([AnimatedImage::default(), AnimatedImage::default()]);
    for i in 0..2 {
        // SAFETY: `got_input2` is true, so both `files[0]` and `files[1]` are valid C strings.
        let file_bytes = unsafe { CStr::from_ptr(files[i]) }.to_bytes();
        write_stdout_bytes(b"Decoding file: ");
        write_stdout_bytes(file_bytes);
        write_stdout_bytes(b"\n");
        flush_stdio();
        #[cfg(target_os = "windows")]
        // SAFETY: `files[i]` is a valid NUL-terminated C string.
        let file_wide = unsafe { cstr_to_wide_nul(files[i]) };
        #[cfg(target_os = "windows")]
        let file_platform: *const c_char = file_wide.as_ptr().cast::<c_char>();
        #[cfg(not(target_os = "windows"))]
        let file_platform: *const c_char = files[i];
        // SAFETY: `file_platform` is a valid NUL-terminated platform string (`W_CHAR*`),
        // `&raw mut images.0[i]` is valid, and `dump_folder_platform` is either null
        // (`dump_frames == 0`) or a valid NUL-terminated platform string (`W_CHAR*`).
        let ok = unsafe {
            ReadAnimatedImage(
                file_platform,
                &raw mut images.0[i],
                dump_frames,
                dump_folder_platform,
            )
        };
        if ok == 0 {
            let mut err = io::stderr();
            let _ = err.write_all(b"Error decoding file: ");
            let _ = err.write_all(file_bytes);
            let _ = err.write_all(b"\n Aborting.\n");
            flush_stdio();
            return 2;
        }
        // SAFETY: `images.0[i]` was populated by a successful `ReadAnimatedImage` call and has not
        // been modified since.
        unsafe {
            minimize_animation_frames(&mut images.0[i], max_diff);
        }
    }

    // SAFETY: `files[0]` and `files[1]` are valid C strings.
    let (file0_bytes, file1_bytes) = unsafe {
        (
            CStr::from_ptr(files[0]).to_bytes(),
            CStr::from_ptr(files[1]).to_bytes(),
        )
    };
    // SAFETY: `images.0[0]` and `images.0[1]` were populated by `ReadAnimatedImage` and only
    // compacted in-place by `minimize_animation_frames`.
    if !unsafe { compare_animated_image_pair(&images.0[0], &images.0[1], premultiply, min_psnr) } {
        let mut err = io::stderr();
        let _ = err.write_all(b"\nFiles ");
        let _ = err.write_all(file0_bytes);
        let _ = err.write_all(b" and ");
        let _ = err.write_all(file1_bytes);
        let _ = err.write_all(b" differ.\n");
        return_code = 1;
    } else {
        write_stdout_bytes(b"\nFiles ");
        write_stdout_bytes(file0_bytes);
        write_stdout_bytes(b" and ");
        write_stdout_bytes(file1_bytes);
        write_stdout_bytes(b" are identical.\n");
        return_code = 0;
    }
    flush_stdio();
    return_code
}

// Allowed because examples/anim_diff.rs is compiled both as the :anim_diff_rs_no_prefix library
// crate and as the :anim_diff binary crate.
#[allow(dead_code)]
fn main() -> std::process::ExitCode {
    #[cfg(unix)]
    // Rust's runtime sets SIGPIPE to SIG_IGN before main; restore the default so piping to head
    // exits on broken pipe like C.
    // SAFETY: called at the start of main() before any threads exist; SIG_DFL is a valid
    // disposition.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    let c_args: Vec<CString> = std::env::args_os()
        .map(|arg| os_str_to_cstring(&arg))
        .collect();
    let mut c_ptrs: Vec<*const c_char> = c_args.iter().map(|s| s.as_ptr()).collect();
    // SAFETY: `c_ptrs` has length `c_args.len()`, and every element points to a NUL-terminated
    // `CString` kept alive in `c_args` for the duration of `anim_diff_main`.
    let ret = unsafe { anim_diff_main(c_ptrs.len() as c_int, c_ptrs.as_mut_ptr()) };
    std::process::ExitCode::from(ret as u8)
}

// ==== RUST PORT ====

struct AnimatedImagesGuard([AnimatedImage; 2]);

impl Drop for AnimatedImagesGuard {
    fn drop(&mut self) {
        // SAFETY: Both `AnimatedImage` entries are default-initialized (null pointers) or
        // populated by `ReadAnimatedImage`, and are exclusively owned by `self`.
        unsafe {
            ClearAnimatedImage(&raw mut self.0[0]);
            ClearAnimatedImage(&raw mut self.0[1]);
        }
    }
}

#[cfg(test)]
thread_local! {
    static TEST_STDOUT: std::cell::RefCell<Option<Vec<u8>>> = const { std::cell::RefCell::new(None) };
}

fn write_stdout(args: std::fmt::Arguments<'_>) {
    #[cfg(test)]
    {
        let captured = TEST_STDOUT.with(|buf| {
            if let Some(vec) = buf.borrow_mut().as_mut() {
                let _ = vec.write_fmt(args);
                true
            } else {
                false
            }
        });
        if captured {
            return;
        }
    }
    let _ = io::stdout().write_fmt(args);
}

fn write_stdout_bytes(bytes: &[u8]) {
    #[cfg(test)]
    {
        let captured = TEST_STDOUT.with(|buf| {
            if let Some(vec) = buf.borrow_mut().as_mut() {
                vec.extend_from_slice(bytes);
                true
            } else {
                false
            }
        });
        if captured {
            return;
        }
    }
    let _ = io::stdout().write_all(bytes);
}

fn flush_stdio() {
    let _ = io::stdout().flush();
    let _ = io::stderr().flush();
}

/// Converts a NUL-terminated C string pointer to a NUL-terminated UTF-16 buffer (`W_CHAR*`) for
/// Windows wide-character file APIs in `anim_util_rs` and `imageio_util`.
///
/// # Safety
/// `ptr` must be non-null and point to a valid NUL-terminated C string.
#[cfg(target_os = "windows")]
unsafe fn cstr_to_wide_nul(ptr: *const c_char) -> Vec<u16> {
    // SAFETY: Caller guarantees `ptr` points to a valid NUL-terminated C string.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .encode_utf16()
        .chain(Some(0))
        .collect()
}

/// Converts a command-line [`OsStr`] argument into a NUL-terminated [`CString`].
pub fn os_str_to_cstring(s: &OsStr) -> CString {
    #[cfg(unix)]
    let bytes = std::os::unix::ffi::OsStrExt::as_bytes(s).to_vec();
    #[cfg(not(unix))]
    let bytes = s.to_string_lossy().into_owned().into_bytes();
    CString::new(bytes).expect("command-line argument must not contain interior NUL")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anim_util_rs::DecodedFrame;
    use googletest::prelude::*;

    #[gtest]
    fn addition_will_overflow_detects_positive_overflow() {
        expect_eq!(addition_will_overflow(100, 200), false);
        expect_eq!(addition_will_overflow(c_int::MAX, 1), true);
        expect_eq!(addition_will_overflow(c_int::MAX - 5, 5), false);
        expect_eq!(addition_will_overflow(c_int::MAX - 5, 6), true);
        expect_eq!(addition_will_overflow(c_int::MAX, 0), false);
        expect_eq!(addition_will_overflow(10, -5), false);
    }

    #[gtest]
    fn pixels_and_frames_similarity_match_c_semantics() {
        // Opaque pixels (`alpha == 0xff`): channel diff is scaled by 255.
        expect_eq!(pixels_are_similar(0xff_20_30_10, 0xff_20_30_15, 5), true);
        expect_eq!(pixels_are_similar(0xff_20_30_10, 0xff_20_30_16, 5), false);
        // Alpha channel diff check (`|0xff - 0xf9| == 6`).
        expect_eq!(pixels_are_similar(0xff_00_00_00, 0xf9_00_00_00, 5), false);
        expect_eq!(pixels_are_similar(0xff_00_00_00, 0xf9_00_00_00, 6), true);
        // Fully transparent pixels (`alpha == 0`) premultiply RGB to 0, matching C `anim_diff.c`.
        expect_eq!(pixels_are_similar(0x00_00_00_10, 0x00_00_00_ff, 5), true);

        let f1 = [10_u8, 20, 30, 255, 40, 50, 60, 255];
        let f2 = [13_u8, 22, 30, 255, 40, 50, 60, 255];
        expect_eq!(frames_are_equal(&f1, &f1, 2, 1), true);
        expect_eq!(frames_are_equal(&f1, &f2, 2, 1), false);
        expect_eq!(frames_are_similar(&f1, &f2, 2, 1, 3), true);
    }

    #[gtest]
    fn minimize_animation_frames_merges_equal_and_skips_overflow() {
        let mut buf0 = [1_u8, 2, 3, 255];
        let mut buf1 = [1_u8, 2, 3, 255];
        let mut buf2 = [9_u8, 8, 7, 255];
        let mut buf3 = [9_u8, 8, 7, 255];
        let mut frames = [
            DecodedFrame {
                rgba: buf0.as_mut_ptr(),
                duration: 50,
                is_key_frame: 1,
            },
            DecodedFrame {
                rgba: buf1.as_mut_ptr(),
                duration: 70,
                is_key_frame: 0,
            },
            DecodedFrame {
                rgba: buf2.as_mut_ptr(),
                duration: c_int::MAX - 10,
                is_key_frame: 0,
            },
            DecodedFrame {
                rgba: buf3.as_mut_ptr(),
                duration: 20,
                is_key_frame: 0,
            },
        ];
        let mut img = AnimatedImage {
            format: AnimatedFileFormat::ANIM_WEBP,
            canvas_width: 1,
            canvas_height: 1,
            bgcolor: 0,
            loop_count: 0,
            frames: frames.as_mut_ptr(),
            num_frames: 4,
            raw_mem: ptr::null_mut(),
        };

        // SAFETY: `img.frames` points to `frames` (4 valid `DecodedFrame` entries) and each `rgba`
        // points to a 4-byte (`1 * 4 * 1`) initialized buffer.
        unsafe {
            minimize_animation_frames(&mut img, 0);
        }
        // Frames 0 and 1 merge (50 + 70 = 120); frames 2 and 3 would overflow `c_int::MAX`, so
        // they remain separate.
        expect_eq!(img.num_frames, 3);
        expect_eq!(frames[0].duration, 120);
        expect_eq!(frames[1].duration, c_int::MAX - 10);
        expect_eq!(frames[2].duration, 20);
    }

    #[gtest]
    fn compare_background_color_respects_premultiply_flag() {
        // Both alpha == 0: treated as equal when premultiply != 0, unequal when premultiply == 0.
        expect_eq!(compare_background_color(0x00112233, 0x00445566, 1), true);
        expect_eq!(compare_background_color(0x00112233, 0x00445566, 0), false);
        expect_eq!(compare_background_color(0xff112233, 0xff112233, 0), true);
        expect_eq!(compare_background_color(0xff112233, 0xff112234, 1), false);
    }

    #[gtest]
    fn compare_animated_image_pair_handles_gif_max_loop_count_workaround() {
        let mut px1 = [10_u8, 20, 30, 255];
        let mut px2 = [40_u8, 50, 60, 255];
        let mut frames1 = [
            DecodedFrame {
                rgba: px1.as_mut_ptr(),
                duration: 100,
                is_key_frame: 1,
            },
            DecodedFrame {
                rgba: px2.as_mut_ptr(),
                duration: 100,
                is_key_frame: 1,
            },
        ];
        let mut frames2 = [
            DecodedFrame {
                rgba: px1.as_mut_ptr(),
                duration: 100,
                is_key_frame: 1,
            },
            DecodedFrame {
                rgba: px2.as_mut_ptr(),
                duration: 100,
                is_key_frame: 1,
            },
        ];
        let gif_img = AnimatedImage {
            format: AnimatedFileFormat::ANIM_GIF,
            canvas_width: 1,
            canvas_height: 1,
            bgcolor: 0,
            loop_count: 65536,
            frames: frames1.as_mut_ptr(),
            num_frames: 2,
            raw_mem: ptr::null_mut(),
        };
        let webp_img = AnimatedImage {
            format: AnimatedFileFormat::ANIM_WEBP,
            canvas_width: 1,
            canvas_height: 1,
            bgcolor: 0,
            loop_count: 65535,
            frames: frames2.as_mut_ptr(),
            num_frames: 2,
            raw_mem: ptr::null_mut(),
        };
        // SAFETY: `gif_img` and `webp_img` have `num_frames == 2` valid `DecodedFrame` entries,
        // each with a 4-byte (`1 * 4 * 1`) initialized `rgba` buffer.
        expect_eq!(
            unsafe { compare_animated_image_pair(&gif_img, &webp_img, 1, 0.0) },
            true
        );
        // SAFETY: Same as above.
        expect_eq!(
            unsafe { compare_animated_image_pair(&webp_img, &gif_img, 1, 0.0) },
            true
        );
    }

    #[gtest]
    fn help_and_version_flags_return_zero_and_print_expected_stdout() {
        let (code_h, out_h) = run_cli_stdout(&["anim_diff", "-h"]);
        let (code_help, out_help) = run_cli_stdout(&["anim_diff", "-help"]);
        expect_eq!(code_h, 0);
        expect_eq!(code_help, 0);
        expect_eq!(out_h, out_help);
        expect_eq!(
            out_h.contains("Usage: anim_diff <image1> <image2> [options]"),
            true
        );
        for opt in [
            "-dump_frames <folder>",
            "-min_psnr <float>",
            "-raw_comparison",
            "-max_diff <int>",
            "-h",
            "-version",
        ] {
            expect_eq!(out_h.contains(opt), true);
        }

        let (code_ver, out_ver) = run_cli_stdout(&["anim_diff", "-version"]);
        expect_eq!(code_ver, 0);
        let mut dec_version: c_int = 0;
        let mut demux_version: c_int = 0;
        // SAFETY: Both version pointers are valid out-parameters.
        unsafe {
            GetAnimatedImageVersions(&raw mut dec_version, &raw mut demux_version);
        }
        let expected_ver = format!(
            "WebP Decoder version: {}.{}.{}\nWebP Demux version: {}.{}.{}\n",
            (dec_version >> 16) & 0xff,
            (dec_version >> 8) & 0xff,
            dec_version & 0xff,
            (demux_version >> 16) & 0xff,
            (demux_version >> 8) & 0xff,
            demux_version & 0xff,
        );
        expect_eq!(out_ver, expected_ver);
    }

    // Test Utilities

    fn run_cli(args: &[&str]) -> c_int {
        let c_args: Vec<CString> = args
            .iter()
            .map(|s| os_str_to_cstring(OsStr::new(*s)))
            .collect();
        let mut c_ptrs: Vec<*const c_char> = c_args.iter().map(|s| s.as_ptr()).collect();
        // SAFETY: `c_ptrs` has length `c_args.len()`, and every element points to a NUL-terminated
        // `CString` kept alive in `c_args` for the duration of `anim_diff_main`.
        unsafe { anim_diff_main(c_ptrs.len() as c_int, c_ptrs.as_mut_ptr()) }
    }

    fn run_cli_stdout(args: &[&str]) -> (c_int, String) {
        TEST_STDOUT.with(|buf| *buf.borrow_mut() = Some(Vec::new()));
        let code = run_cli(args);
        let bytes = TEST_STDOUT.with(|buf| buf.borrow_mut().take().unwrap_or_default());
        (code, String::from_utf8_lossy(&bytes).into_owned())
    }
}
