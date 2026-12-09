// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Simple command-line to create a WebP container file and to extract or strip
//! relevant data from the container file.

/*  Usage examples:

  Create container WebP file:
    webpmux -frame anim_1.webp +100+10+10   \
            -frame anim_2.webp +100+25+25+1 \
            -frame anim_3.webp +100+50+50+1 \
            -frame anim_4.webp +100         \
            -loop 10 -bgcolor 128,255,255,255 \
            -o out_animation_container.webp

    webpmux -set icc image_profile.icc in.webp -o out_icc_container.webp
    webpmux -set exif image_metadata.exif in.webp -o out_exif_container.webp
    webpmux -set xmp image_metadata.xmp in.webp -o out_xmp_container.webp
    webpmux -set loop 1 in.webp -o out_looped.webp

  Extract relevant data from WebP container file:
    webpmux -get frame n in.webp -o out_frame.webp
    webpmux -get icc in.webp -o image_profile.icc
    webpmux -get exif in.webp -o image_metadata.exif
    webpmux -get xmp in.webp -o image_metadata.xmp

  Strip data from WebP Container file:
    webpmux -strip icc in.webp -o out.webp
    webpmux -strip exif in.webp -o out.webp
    webpmux -strip xmp in.webp -o out.webp

  Change duration of frame intervals:
    webpmux -duration 150 in.webp -o out.webp
    webpmux -duration 33,2 in.webp -o out.webp
    webpmux -duration 200,10,0 -duration 150,6,50 in.webp -o out.webp

  Misc:
    webpmux -info in.webp
    webpmux [ -h | -help ]
    webpmux -version
    webpmux argument_file_name
*/

#![deny(rust_2024_compatibility)]
#![allow(dead_code, unused_imports)]

mod r#impl;
pub(crate) use r#impl::*;

use crate::example_format_decode::imageio_util::ImgIoUtilSetBinaryMode;
use crate::example_utils_rs::{
    CommandLineArguments, ExUtilDeleteCommandLineArguments, ExUtilGetInt, ExUtilGetInts,
    ExUtilInitCommandLineArguments, ExUtilReadFileToWebPData,
};
#[cfg(not(target_os = "windows"))]
use libc::fopen;
use libc::{
    c_char, c_int, c_uint, c_void, calloc, fclose, fflush, fprintf, free, fwrite, size_t, sscanf,
    EXIT_FAILURE, EXIT_SUCCESS, FILE,
};
#[cfg(test)]
use std::cell::RefCell;
use std::ffi::{CStr, CString, OsStr};
use std::io::{self, Write};
use std::mem::{size_of, MaybeUninit};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
use std::ptr::{null, null_mut};
use webp_rs::webp::decode::{webp_get_features, VP8StatusCode, WebPBitstreamFeatures};
use webp_rs::webp::mux::{
    webp_mux_create, webp_mux_new, WebPChunkId, WebPGetMuxVersion, WebPMux, WebPMuxAnimParams,
    WebPMuxAssemble, WebPMuxDelete, WebPMuxDeleteChunk, WebPMuxDeleteFrame, WebPMuxError,
    WebPMuxFrameInfo, WebPMuxGetAnimationParams, WebPMuxGetCanvasSize, WebPMuxGetChunk,
    WebPMuxGetFeatures, WebPMuxGetFrame, WebPMuxNumChunks, WebPMuxPushFrame,
    WebPMuxSetAnimationParams, WebPMuxSetChunk, WebPMuxSetImage,
};
use webp_rs::webp::mux_types::{
    webp_data_clear, webp_data_init, WebPData, WebPFeatureFlags, WebPMuxAnimBlend,
    WebPMuxAnimDispose,
};
use webp_rs::webp::types::{WebPFree, WebPMalloc};

// TODO(b/425837989): Deduplicate stdio and CLI helpers into example_utils_rs.
#[cfg(not(any(target_os = "windows", target_vendor = "apple")))]
// SAFETY: Standard C library `stdout` and `stderr` stream pointers on Linux/ELF targets.
unsafe extern "C" {
    static stdout: *mut FILE;
    static stderr: *mut FILE;
}

#[cfg(target_vendor = "apple")]
// SAFETY: Standard C library `__stdoutp` and `__stderrp` stream pointers on Apple targets.
unsafe extern "C" {
    #[link_name = "__stdoutp"]
    static stdout: *mut FILE;
    #[link_name = "__stderrp"]
    static stderr: *mut FILE;
}

#[cfg(target_os = "windows")]
// SAFETY: Universal CRT `__acrt_iob_func` and `_wfopen` declarations on Windows targets.
unsafe extern "C" {
    fn __acrt_iob_func(index: c_uint) -> *mut FILE;
    fn _wfopen(filename: *const u16, mode: *const u16) -> *mut FILE;
}

/// # Safety
///
/// Accesses the process C `stdout` stream pointer.
#[cfg(not(target_os = "windows"))]
#[inline(always)]
unsafe fn get_stdout() -> *mut FILE {
    // SAFETY: Reading the C `stdout` global pointer initialized by the C runtime.
    unsafe { stdout }
}

/// # Safety
///
/// Accesses the process C `stdout` stream pointer.
#[cfg(target_os = "windows")]
#[inline(always)]
unsafe fn get_stdout() -> *mut FILE {
    // SAFETY: Index 1 is `stdout` in the Windows Universal CRT.
    unsafe { __acrt_iob_func(1) }
}

/// # Safety
///
/// Accesses the process C `stderr` stream pointer.
#[cfg(not(target_os = "windows"))]
#[inline(always)]
unsafe fn get_stderr() -> *mut FILE {
    // SAFETY: Reading the C `stderr` global pointer initialized by the C runtime.
    unsafe { stderr }
}

/// # Safety
///
/// Accesses the process C `stderr` stream pointer.
#[cfg(target_os = "windows")]
#[inline(always)]
unsafe fn get_stderr() -> *mut FILE {
    // SAFETY: Index 2 is `stderr` in the Windows Universal CRT.
    unsafe { __acrt_iob_func(2) }
}

//------------------------------------------------------------------------------
// Config object to parse command-line arguments.

#[repr(C)]
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
#[allow(dead_code)]
enum ActionType {
    #[default]
    NilAction = 0,
    ActionGet,
    ActionSet,
    ActionStrip,
    ActionInfo,
    ActionHelp,
    ActionDuration,
}

#[repr(C)]
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
enum FeatureSubType {
    #[default]
    NilSubtype = 0,
    SubtypeAnmf,
    SubtypeLoop,
    SubtypeBgcolor,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct FeatureArg {
    subtype: FeatureSubType,
    filename: *const c_char,
    params: *const c_char,
}

impl Default for FeatureArg {
    fn default() -> Self {
        Self { subtype: FeatureSubType::NilSubtype, filename: null(), params: null() }
    }
}

#[repr(C)]
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
enum FeatureType {
    #[default]
    NilFeature = 0,
    FeatureExif,
    FeatureXmp,
    FeatureIccp,
    FeatureAnmf,
    FeatureDuration,
    FeatureLoop,
    FeatureBgcolor,
    LastFeature,
}

const FOURCC_LIST: [Option<&[u8; 4]>; FeatureType::LastFeature as usize] =
    [None, Some(b"EXIF"), Some(b"XMP "), Some(b"ICCP"), Some(b"ANMF"), None, None, None];

const DESCRIPTIONS: [Option<&CStr>; FeatureType::LastFeature as usize] = [
    None,
    Some(c"EXIF metadata"),
    Some(c"XMP metadata"),
    Some(c"ICC profile"),
    Some(c"Animation frame"),
    None,
    None,
    None,
];

#[repr(C)]
struct Config {
    cmd_args: CommandLineArguments,

    action_type: ActionType,
    input: *const c_char,
    output: *const c_char,
    feature_type: FeatureType,
    args: *mut FeatureArg,
    arg_count: c_int,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            cmd_args: CommandLineArguments::default(),
            action_type: ActionType::NilAction,
            input: null(),
            output: null(),
            feature_type: FeatureType::NilFeature,
            args: null_mut(),
            arg_count: 0,
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum InitStatus {
    Ok,
    Err,
    ExitSuccess,
}

//------------------------------------------------------------------------------
// Helper functions.

/// # Safety
///
/// `args.argv` must point to at least `args.argc` valid null-terminated C strings.
unsafe fn count_occurrences(args: &CommandLineArguments, arg: &CStr) -> c_int {
    let mut num_occurrences: c_int = 0;
    for i in 0..args.argc {
        // SAFETY: `i < args.argc`, so `args.argv.add(i as usize)` is in bounds and points to a
        // valid C string.
        if unsafe { CStr::from_ptr(*args.argv.add(i as usize)) } == arg {
            num_occurrences += 1;
        }
    }
    num_occurrences
}

const ERROR_MESSAGES: [&CStr; 5] = [
    c"WEBP_MUX_NOT_FOUND",
    c"WEBP_MUX_INVALID_ARGUMENT",
    c"WEBP_MUX_BAD_DATA",
    c"WEBP_MUX_MEMORY_ERROR",
    c"WEBP_MUX_NOT_ENOUGH_DATA",
];

fn error_string(err: WebPMuxError) -> &'static CStr {
    let code = err as c_int;
    debug_assert!(
        code <= WebPMuxError::WebpMuxNotFound as c_int
            && code >= WebPMuxError::WebpMuxNotEnoughData as c_int,
        "Unexpected WebPMuxError code: {code}"
    );
    ERROR_MESSAGES[(-code) as usize]
}

/// # Safety
///
/// `mux` must be a valid non-null `WebPMux` pointer created by `webp_mux_create`.
unsafe fn display_info(mux: *mut WebPMux) -> WebPMuxError {
    let mut width: c_int = 0;
    let mut height: c_int = 0;
    let mut flag: u32 = 0;

    // SAFETY: `mux` is a valid `WebPMux` pointer and `width`/`height` are valid out-pointers.
    let mut err = unsafe { WebPMuxGetCanvasSize(mux, &raw mut width, &raw mut height) };
    debug_assert!(
        err == WebPMuxError::WebpMuxOk,
        "WebPMuxCreate() was successful earlier: {err:?}"
    );
    write_stdout(format_args!("Canvas size: {width} x {height}\n"));

    // SAFETY: `mux` is a valid `WebPMux` pointer and `flag` is a valid out-pointer.
    err = unsafe { WebPMuxGetFeatures(mux, &raw mut flag) };
    if err != WebPMuxError::WebpMuxOk {
        // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
        unsafe {
            fprintf(get_stderr(), c"Failed to retrieve features\n".as_ptr());
        }
        return err;
    }

    if flag == 0 {
        write_stdout(format_args!("No features present.\n"));
        return err;
    }

    // Print the features present.
    write_stdout(format_args!("Features present:"));
    if (flag & WebPFeatureFlags::AnimationFlag as u32) != 0 {
        write_stdout(format_args!(" animation"));
    }
    if (flag & WebPFeatureFlags::IccpFlag as u32) != 0 {
        write_stdout(format_args!(" ICC profile"));
    }
    if (flag & WebPFeatureFlags::ExifFlag as u32) != 0 {
        write_stdout(format_args!(" EXIF metadata"));
    }
    if (flag & WebPFeatureFlags::XmpFlag as u32) != 0 {
        write_stdout(format_args!(" XMP metadata"));
    }
    if (flag & WebPFeatureFlags::AlphaFlag as u32) != 0 {
        write_stdout(format_args!(" transparency"));
    }
    write_stdout(format_args!("\n"));

    if (flag & WebPFeatureFlags::AnimationFlag as u32) != 0 {
        let id = WebPChunkId::WebpChunkAnmf;
        let type_str = c"frame";
        let mut n_frames: c_int = 0;

        let mut params = WebPMuxAnimParams::default();
        // SAFETY: `mux` is a valid `WebPMux` pointer and `params` is a valid out-pointer.
        err = unsafe { WebPMuxGetAnimationParams(mux, &raw mut params) };
        debug_assert!(
            err == WebPMuxError::WebpMuxOk,
            "Failed to get animation parameters: {err:?}"
        );
        write_stdout(format_args!(
            "Background color : 0x{:08X}  Loop Count : {}\n",
            params.bgcolor, params.loop_count
        ));

        // SAFETY: `mux` is a valid `WebPMux` pointer and `n_frames` is a valid out-pointer.
        err = unsafe { WebPMuxNumChunks(mux, id as c_int, &raw mut n_frames) };
        debug_assert!(err == WebPMuxError::WebpMuxOk, "Failed to get frame count: {err:?}");

        write_stdout(format_args!("Number of frames: {n_frames}\n"));
        if n_frames > 0 {
            write_stdout(format_args!(
                "No.: width height alpha x_offset y_offset duration   dispose blend image_size  compression\n"
            ));
            for i in 1..=n_frames {
                let mut frame = WebPMuxFrameInfo::default();
                // SAFETY: `mux` is a valid `WebPMux` pointer and `frame` is a valid out-pointer.
                err = unsafe { WebPMuxGetFrame(mux, i as u32, &raw mut frame) };
                if err == WebPMuxError::WebpMuxOk {
                    let mut features = MaybeUninit::<WebPBitstreamFeatures>::zeroed();
                    let status = webp_get_features(
                        frame.bitstream.bytes,
                        frame.bitstream.size,
                        features.as_mut_ptr(),
                    );
                    debug_assert!(
                        status == VP8StatusCode::Vp8StatusOk,
                        "Checked by WebPMuxCreate(): {status:?}"
                    );
                    let _ = status;
                    // SAFETY: `features` was zero-initialized and populated by `webp_get_features`.
                    let features = unsafe { features.assume_init() };
                    let alpha = if features.has_alpha != 0 { "yes" } else { "no" };
                    write_stdout(format_args!(
                        "{i:3}: {:5} {:5} {alpha:>5} {:8} {:8} ",
                        features.width, features.height, frame.x_offset, frame.y_offset
                    ));
                    let dispose = if frame.dispose_method == WebPMuxAnimDispose::WebpMuxDisposeNone
                    {
                        "none"
                    } else {
                        "background"
                    };
                    let blend = if frame.blend_method == WebPMuxAnimBlend::WebpMuxBlend {
                        "yes"
                    } else {
                        "no"
                    };
                    write_stdout(format_args!("{:8} {dispose:>10} {blend:>5} ", frame.duration));
                    let compression = if features.format == 1 {
                        "lossy"
                    } else if features.format == 2 {
                        "lossless"
                    } else {
                        "undefined"
                    };
                    write_stdout(format_args!(
                        "{:10} {compression:>11}\n",
                        frame.bitstream.size as c_int
                    ));
                }
                // SAFETY: `frame.bitstream` was initialized by `WebPMuxFrameInfo::default()` /
                // `WebPMuxGetFrame`.
                unsafe {
                    webp_data_clear(&raw mut frame.bitstream);
                }
                if err != WebPMuxError::WebpMuxOk {
                    // SAFETY: `get_stderr()` and `type_str` are valid and `i` is `c_int`.
                    unsafe {
                        fprintf(
                            get_stderr(),
                            c"Failed to retrieve %s#%d\n".as_ptr(),
                            type_str.as_ptr(),
                            i,
                        );
                    }
                    return err;
                }
            }
        }
    }

    if (flag & WebPFeatureFlags::IccpFlag as u32) != 0 {
        let mut icc_profile = WebPData::default();
        // SAFETY: `mux` is valid, `"ICCP"` is a 4-byte fourcc, and `icc_profile` is valid.
        err = unsafe {
            WebPMuxGetChunk(mux, b"ICCP".as_ptr() as *const c_char, &raw mut icc_profile)
        };
        debug_assert!(err == WebPMuxError::WebpMuxOk, "Failed to get ICCP chunk: {err:?}");
        write_stdout(format_args!("Size of the ICC profile data: {}\n", icc_profile.size as c_int));
    }

    if (flag & WebPFeatureFlags::ExifFlag as u32) != 0 {
        let mut exif = WebPData::default();
        // SAFETY: `mux` is valid, `"EXIF"` is a 4-byte fourcc, and `exif` is valid.
        err = unsafe { WebPMuxGetChunk(mux, b"EXIF".as_ptr() as *const c_char, &raw mut exif) };
        debug_assert!(err == WebPMuxError::WebpMuxOk, "Failed to get EXIF chunk: {err:?}");
        write_stdout(format_args!("Size of the EXIF metadata: {}\n", exif.size as c_int));
    }

    if (flag & WebPFeatureFlags::XmpFlag as u32) != 0 {
        let mut xmp = WebPData::default();
        // SAFETY: `mux` is valid, `"XMP "` is a 4-byte fourcc, and `xmp` is valid.
        err = unsafe { WebPMuxGetChunk(mux, b"XMP ".as_ptr() as *const c_char, &raw mut xmp) };
        debug_assert!(err == WebPMuxError::WebpMuxOk, "Failed to get XMP chunk: {err:?}");
        write_stdout(format_args!("Size of the XMP metadata: {}\n", xmp.size as c_int));
    }

    if (flag & WebPFeatureFlags::AlphaFlag as u32) != 0
        && (flag & WebPFeatureFlags::AnimationFlag as u32) == 0
    {
        let mut image = WebPMuxFrameInfo::default();
        // SAFETY: `mux` is valid and `image` is a valid out-pointer.
        err = unsafe { WebPMuxGetFrame(mux, 1, &raw mut image) };
        if err == WebPMuxError::WebpMuxOk {
            write_stdout(format_args!(
                "Size of the image (with alpha): {}\n",
                image.bitstream.size as c_int
            ));
        }
        // SAFETY: `image.bitstream` was initialized by `WebPMuxFrameInfo::default()` /
        // `WebPMuxGetFrame`.
        unsafe {
            webp_data_clear(&raw mut image.bitstream);
        }
        if err != WebPMuxError::WebpMuxOk {
            // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
            unsafe {
                fprintf(get_stderr(), c"Failed to retrieve the image\n".as_ptr());
            }
            return err;
        }
    }

    WebPMuxError::WebpMuxOk
}

fn print_help() {
    write_stdout(format_args!(
        "Usage: webpmux -get GET_OPTIONS INPUT -o OUTPUT\n\
         \x20      webpmux -set SET_OPTIONS INPUT -o OUTPUT\n\
         \x20      webpmux -duration DURATION_OPTIONS [-duration ...]\n\
         \x20              INPUT -o OUTPUT\n\
         \x20      webpmux -strip STRIP_OPTIONS INPUT -o OUTPUT\n\
         \x20      webpmux -frame FRAME_OPTIONS [-frame...] [-loop LOOP_COUNT]\n\
         \x20              [-bgcolor BACKGROUND_COLOR] -o OUTPUT\n\
         \x20      webpmux -info INPUT\n\
         \x20      webpmux [-h|-help]\n\
         \x20      webpmux -version\n\
         \x20      webpmux argument_file_name\n\
         \n\
         GET_OPTIONS:\n\
         \x20Extract relevant data:\n\
         \x20  icc       get ICC profile\n\
         \x20  exif      get EXIF metadata\n\
         \x20  xmp       get XMP metadata\n\
         \x20  frame n   get nth frame\n\
         \n\
         SET_OPTIONS:\n\
         \x20Set color profile/metadata/parameters:\n\
         \x20  loop LOOP_COUNT            set the loop count\n\
         \x20  bgcolor BACKGROUND_COLOR   set the animation background color\n\
         \x20  icc  file.icc              set ICC profile\n\
         \x20  exif file.exif             set EXIF metadata\n\
         \x20  xmp  file.xmp              set XMP metadata\n\
         \x20  where:    'file.icc' contains the ICC profile to be set,\n\
         \x20            'file.exif' contains the EXIF metadata to be set\n\
         \x20            'file.xmp' contains the XMP metadata to be set\n\
         \n\
         DURATION_OPTIONS:\n\
         \x20Set duration of selected frames:\n\
         \x20  duration            set duration for all frames\n\
         \x20  duration,frame      set duration of a particular frame\n\
         \x20  duration,start,end  set duration of frames in the\n\
         \x20                       interval [start,end])\n\
         \x20  where: 'duration' is the duration in milliseconds\n\
         \x20         'start' is the start frame index\n\
         \x20         'end' is the inclusive end frame index\n\
         \x20          The special 'end' value '0' means: last frame.\n\
         \n\
         STRIP_OPTIONS:\n\
         \x20Strip color profile/metadata:\n\
         \x20  icc       strip ICC profile\n\
         \x20  exif      strip EXIF metadata\n\
         \x20  xmp       strip XMP metadata\n\
         \n\
         FRAME_OPTIONS(i):\n\
         \x20Create animation:\n\
         \x20  file_i +di[+xi+yi[+mi[bi]]]\n\
         \x20  where:    'file_i' is the i'th animation frame (WebP format),\n\
         \x20            'di' is the pause duration before next frame,\n\
         \x20            'xi','yi' specify the image offset for this frame,\n\
         \x20            'mi' is the dispose method for this frame (0 or 1),\n\
         \x20            'bi' is the blending method for this frame (+b or -b)\n\
         \n\
         LOOP_COUNT:\n\
         \x20Number of times to repeat the animation.\n\
         \x20Valid range is 0 to 65535 [Default: 0 (infinite)].\n\
         \n\
         BACKGROUND_COLOR:\n\
         \x20Background color of the canvas.\n\
         \x20 A,R,G,B\n\
         \x20 where:    'A', 'R', 'G' and 'B' are integers in the range 0 to 255 specifying\n\
         \x20           the Alpha, Red, Green and Blue component values respectively\n\
         \x20           [Default: 255,255,255,255]\n\
         \n\
         INPUT & OUTPUT are in WebP format.\n\
         \n\
         Note: The nature of EXIF, XMP and ICC data is not checked and is assumed to be\n\
         valid.\n\
         \n\
         Note: if a single file name is passed as the argument, the arguments will be\n\
         tokenized from this file. The file name must not start with the character '-'.\n"
    ));
}

/// # Safety
///
/// Writes a warning to C `stderr` if frame offsets are odd.
unsafe fn warn_about_odd_offset(info: &WebPMuxFrameInfo) {
    if ((info.x_offset | info.y_offset) & 1) != 0 {
        // SAFETY: `get_stderr()` returns the valid C `stderr` stream and format arguments are
        // `c_int`.
        unsafe {
            fprintf(
                get_stderr(),
                c"Warning: odd offsets will be snapped to even values (%d, %d) -> (%d, %d)\n"
                    .as_ptr(),
                info.x_offset,
                info.y_offset,
                info.x_offset & !1,
                info.y_offset & !1,
            );
        }
    }
}

/// Converts a NUL-terminated C string pointer to a NUL-terminated UTF-16 buffer (`W_CHAR*`)
/// for Windows wide-character file APIs in `imageio_util` / `example_utils_rs`.
///
/// # Safety
///
/// `ptr` must be non-null and point to a valid NUL-terminated C string.
#[cfg(target_os = "windows")]
unsafe fn cstr_to_wide_nul(ptr: *const c_char) -> Vec<u16> {
    // SAFETY: Caller guarantees `ptr` points to a valid NUL-terminated C string.
    unsafe { CStr::from_ptr(ptr) }.to_string_lossy().encode_utf16().chain(Some(0)).collect()
}

/// Reads `filename` into `bitstream`, converting `filename` to wide characters on Windows
/// where `ExUtilReadFileToWebPData` / `ImgIoUtilReadFile` expect `W_CHAR*`.
///
/// # Safety
///
/// `filename` must be a valid NUL-terminated C string that does not alias `bitstream`.
unsafe fn read_file_to_webp_data(filename: *const c_char, bitstream: &mut WebPData) -> c_int {
    #[cfg(target_os = "windows")]
    // SAFETY: `filename` is a valid NUL-terminated C string.
    let filename_wide = unsafe { cstr_to_wide_nul(filename) };
    #[cfg(target_os = "windows")]
    let filename_platform: *const c_char = filename_wide.as_ptr().cast::<c_char>();
    #[cfg(not(target_os = "windows"))]
    let filename_platform: *const c_char = filename;
    // SAFETY: `filename_platform` is a valid NUL-terminated platform path string and
    // `bitstream: &mut WebPData` coerces to an exclusively writable `*mut WebPData` pointer.
    unsafe { ExUtilReadFileToWebPData(filename_platform, bitstream) }
}

/// # Safety
///
/// `filename` must be a valid null-terminated C string.
unsafe fn create_mux(filename: *const c_char, mux: &mut *mut WebPMux) -> c_int {
    let mut bitstream = WebPData::default();
    // SAFETY: `filename` is a valid C string disjoint from local `bitstream`.
    if unsafe { read_file_to_webp_data(filename, &mut bitstream) } == 0 {
        return 0;
    }
    *mux = webp_mux_create(&raw const bitstream, 1);
    // SAFETY: `bitstream` was initialized by `read_file_to_webp_data`.
    unsafe {
        webp_data_clear(&raw mut bitstream);
    }
    if !(*mux).is_null() {
        return 1;
    }
    // SAFETY: `get_stderr()` and `filename` are valid pointers.
    unsafe {
        fprintf(get_stderr(), c"Failed to create mux object from file %s.\n".as_ptr(), filename);
    }
    0
}

/// # Safety
///
/// `filename` must be a valid null-terminated C string, and `webpdata` must reference a valid byte
/// buffer of length `webpdata.size`.
unsafe fn write_data(filename: *const c_char, webpdata: &WebPData) -> c_int {
    let mut ok: c_int = 0;
    // SAFETY: `filename` is a valid C string.
    let is_stdout = unsafe { CStr::from_ptr(filename) } == c"-";
    #[cfg(test)]
    if is_stdout {
        let captured = TEST_STDOUT.with(|cell| {
            if let Some(buf) = cell.borrow_mut().as_mut() {
                // SAFETY: `webpdata.bytes` is valid for `webpdata.size` bytes.
                let slice = unsafe {
                    if webpdata.size == 0 {
                        &[]
                    } else {
                        std::slice::from_raw_parts(webpdata.bytes, webpdata.size)
                    }
                };
                buf.extend_from_slice(slice);
                true
            } else {
                false
            }
        });
        if captured {
            // SAFETY: `get_stderr()` and `filename` are valid pointers and `webpdata.size as c_int`
            // matches `%d`.
            unsafe {
                fprintf(
                    get_stderr(),
                    c"Saved file %s (%d bytes)\n".as_ptr(),
                    filename,
                    webpdata.size as c_int,
                );
            }
            return 1;
        }
    }
    let fout = if !is_stdout {
        #[cfg(target_os = "windows")]
        {
            // SAFETY: `filename` is a valid NUL-terminated C string.
            let filename_wide = unsafe { cstr_to_wide_nul(filename) };
            let mode_u16: [u16; 3] = [b'w' as u16, b'b' as u16, 0];
            // SAFETY: `filename_wide` and `mode_u16` are valid NUL-terminated UTF-16 strings.
            unsafe { _wfopen(filename_wide.as_ptr(), mode_u16.as_ptr()) }
        }
        #[cfg(not(target_os = "windows"))]
        // SAFETY: `filename` and `c"wb"` are valid NUL-terminated C strings.
        unsafe {
            fopen(filename, c"wb".as_ptr())
        }
    } else {
        // SAFETY: `get_stdout()` returns the valid C `stdout` stream pointer.
        unsafe { ImgIoUtilSetBinaryMode(get_stdout()) }
    };
    if fout.is_null() {
        // SAFETY: `get_stderr()` and `filename` are valid pointers.
        unsafe {
            fprintf(get_stderr(), c"Error opening output WebP file %s!\n".as_ptr(), filename);
        }
        return 0;
    }
    // SAFETY: `webpdata.bytes` is valid for `webpdata.size` bytes and `fout` is a valid open
    // `FILE*`.
    let written = unsafe { fwrite(webpdata.bytes as *const c_void, webpdata.size, 1, fout) };
    if written != 1 {
        // SAFETY: `get_stderr()` and `filename` are valid pointers.
        unsafe {
            fprintf(get_stderr(), c"Error writing file %s!\n".as_ptr(), filename);
        }
    } else {
        // SAFETY: `get_stderr()` and `filename` are valid pointers and `webpdata.size as c_int`
        // matches `%d`.
        unsafe {
            fprintf(
                get_stderr(),
                c"Saved file %s (%d bytes)\n".as_ptr(),
                filename,
                webpdata.size as c_int,
            );
        }
        ok = 1;
    }
    // SAFETY: `get_stdout()` returns the valid C `stdout` stream pointer.
    let stdout_ptr = unsafe { get_stdout() };
    if fout != stdout_ptr {
        // SAFETY: `fout` is a non-null `FILE*` opened by `fopen`/`_wfopen`.
        unsafe {
            fclose(fout);
        }
    }
    ok
}

/// # Safety
///
/// `mux` must be a valid `WebPMux` pointer and `filename` must be a valid null-terminated C string.
unsafe fn write_webp(mux: *mut WebPMux, filename: *const c_char) -> c_int {
    let mut webp_data = WebPData::default();
    // SAFETY: `mux` and `webp_data` are valid pointers.
    let err = unsafe { WebPMuxAssemble(mux, &raw mut webp_data) };
    if err != WebPMuxError::WebpMuxOk {
        // SAFETY: `get_stderr()` and `error_string(err)` are valid pointers.
        unsafe {
            fprintf(
                get_stderr(),
                c"Error (%s) assembling the WebP file.\n".as_ptr(),
                error_string(err).as_ptr(),
            );
        }
        return 0;
    }
    // SAFETY: `filename` is a valid C string and `webp_data` was assembled by `WebPMuxAssemble`.
    let ok = unsafe { write_data(filename, &webp_data) };
    // SAFETY: `webp_data` was assembled by `WebPMuxAssemble`.
    unsafe {
        webp_data_clear(&raw mut webp_data);
    }
    ok
}

/// # Safety
///
/// `mux` must be a valid `WebPMux` pointer.
unsafe fn duplicate_mux_header(mux: *const WebPMux) -> *mut WebPMux {
    let mut new_mux = webp_mux_new();
    let mut p = WebPMuxAnimParams::default();
    let mut ok: c_int = 1;

    if new_mux.is_null() {
        return null_mut();
    }

    'end: {
        // SAFETY: `mux` and `p` are valid pointers.
        let mut err = unsafe { WebPMuxGetAnimationParams(mux, &raw mut p) };
        if err == WebPMuxError::WebpMuxOk {
            // SAFETY: `new_mux` and `p` are valid pointers.
            err = unsafe { WebPMuxSetAnimationParams(new_mux, &raw const p) };
            if err != WebPMuxError::WebpMuxOk {
                // SAFETY: `get_stderr()` and `error_string(err)` are valid pointers.
                unsafe {
                    fprintf(
                        get_stderr(),
                        c"Error (%s) handling animation params.\n".as_ptr(),
                        error_string(err).as_ptr(),
                    );
                }
                ok = 0;
                break 'end;
            }
        } else {
            // it might not be an animation. Just keep moving.
        }

        for i in 1..=3 {
            let fourcc = FOURCC_LIST[i].expect("FOURCC_LIST entry is Some for EXIF/XMP/ICCP");
            let mut metadata = WebPData::default();
            // SAFETY: `mux`, `fourcc`, and `metadata` are valid pointers.
            err = unsafe {
                WebPMuxGetChunk(mux, fourcc.as_ptr() as *const c_char, &raw mut metadata)
            };
            if err == WebPMuxError::WebpMuxOk && metadata.size > 0 {
                // SAFETY: `new_mux`, `fourcc`, and `metadata` are valid pointers.
                err = unsafe {
                    WebPMuxSetChunk(
                        new_mux,
                        fourcc.as_ptr() as *const [c_char; 4],
                        &raw const metadata,
                        1,
                    )
                };
                if err != WebPMuxError::WebpMuxOk {
                    // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
                    unsafe {
                        fprintf(
                            get_stderr(),
                            c"Error transferring metadata in DuplicateMuxHeader().".as_ptr(),
                        );
                    }
                    ok = 0;
                    break 'end;
                }
            }
        }
    }

    if ok == 0 {
        // SAFETY: `new_mux` was allocated by `webp_mux_new`.
        unsafe {
            WebPMuxDelete(new_mux);
        }
        new_mux = null_mut();
    }
    new_mux
}

/// # Safety
///
/// `args` must be a valid null-terminated C string.
unsafe fn parse_frame_args(
    args: *const c_char,
    info: &mut WebPMuxFrameInfo,
    invalid_dispose: &mut bool,
) -> c_int {
    let mut dispose_method: c_int = 0;
    let mut unused: c_int = 0;
    let mut plus_minus: c_char = 0;
    let mut blend_method: c_char = 0;
    *invalid_dispose = false;
    // SAFETY: `args` is a valid C string and all output pointers match the `sscanf` format
    // specifiers.
    let num_args = unsafe {
        sscanf(
            args,
            c"+%d+%d+%d+%d%c%c+%d".as_ptr(),
            &raw mut info.duration,
            &raw mut info.x_offset,
            &raw mut info.y_offset,
            &raw mut dispose_method,
            &raw mut plus_minus,
            &raw mut blend_method,
            &raw mut unused,
        )
    };
    match num_args {
        1 => {
            info.x_offset = 0;
            info.y_offset = 0;
            dispose_method = 0;
            plus_minus = b'+' as c_char;
            blend_method = b'b' as c_char;
        }
        3 => {
            dispose_method = 0;
            plus_minus = b'+' as c_char;
            blend_method = b'b' as c_char;
        }
        4 => {
            plus_minus = b'+' as c_char;
            blend_method = b'b' as c_char;
        }
        6 => {}
        2 | 5 | _ => return 0,
    }

    // SAFETY: `info` is a valid reference.
    unsafe { warn_about_odd_offset(info) };

    // Note: The validity of the following conversion is checked by
    // WebPMuxPushFrame().
    // Rust: map out-of-range values via invalid_dispose to avoid constructing an out-of-range
    // Rust enum discriminant (UB); see process().
    match dispose_method {
        0 => info.dispose_method = WebPMuxAnimDispose::WebpMuxDisposeNone,
        1 => info.dispose_method = WebPMuxAnimDispose::WebpMuxDisposeBackground,
        _ => {
            info.dispose_method = WebPMuxAnimDispose::WebpMuxDisposeNone;
            *invalid_dispose = true;
        }
    }

    if blend_method != b'b' as c_char {
        return 0;
    }
    if plus_minus != b'-' as c_char && plus_minus != b'+' as c_char {
        return 0;
    }
    info.blend_method = if plus_minus == b'+' as c_char {
        WebPMuxAnimBlend::WebpMuxBlend
    } else {
        WebPMuxAnimBlend::WebpMuxNoBlend
    };
    1
}

/// # Safety
///
/// `args` must be a valid null-terminated C string.
unsafe fn parse_bgcolor_args(args: *const c_char, bgcolor: &mut u32) -> c_int {
    let mut a: c_uint = 0;
    let mut r: c_uint = 0;
    let mut g: c_uint = 0;
    let mut b: c_uint = 0;
    // SAFETY: `args` is a valid C string and `&raw mut a`, `&raw mut r`, `&raw mut g`,
    // `&raw mut b` are valid `c_uint` pointers matching `%u,%u,%u,%u`.
    if unsafe {
        sscanf(args, c"%u,%u,%u,%u".as_ptr(), &raw mut a, &raw mut r, &raw mut g, &raw mut b)
    } != 4
    {
        return 0;
    }
    if a >= 256 || r >= 256 || g >= 256 || b >= 256 {
        return 0;
    }
    *bgcolor = (a << 24) | (r << 16) | (g << 8) | b;
    1
}

//------------------------------------------------------------------------------
// Clean-up.

/// # Safety
///
/// `config.args` must be either null or a pointer allocated by `calloc`, and `config.cmd_args`
/// must be initialized by `ExUtilInitCommandLineArguments` or zeroed/defaulted.
unsafe fn delete_config(config: &mut Config) {
    // SAFETY: `config.args` was allocated by `calloc` (or is null).
    unsafe {
        free(config.args as *mut c_void);
    }
    // SAFETY: `config.cmd_args` is valid for `ExUtilDeleteCommandLineArguments`.
    unsafe {
        ExUtilDeleteCommandLineArguments(&raw mut config.cmd_args);
    }
    *config = Config::default();
}

//------------------------------------------------------------------------------
// Parsing.

/// Basic syntactic checks on the command-line arguments.
/// Returns 1 on valid, 0 otherwise.
/// Also fills up num_feature_args to be number of feature arguments given.
/// (e.g. if there are 4 '-frame's and 1 '-loop', then num_feature_args = 5).
///
/// # Safety
///
/// `cmd_args.argv` must point to at least `cmd_args.argc` valid null-terminated C strings.
unsafe fn validate_command_line(
    cmd_args: &CommandLineArguments,
    num_feature_args: &mut c_int,
) -> c_int {
    let mut ok: c_int = 1;
    *num_feature_args = 0;

    'err_validate: {
        // Simple checks.
        // SAFETY: `cmd_args` satisfies `count_occurrences` preconditions.
        if unsafe { count_occurrences(cmd_args, c"-get") } > 1 {
            // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
            unsafe {
                fprintf(get_stderr(), c"ERROR: Multiple '-get' arguments specified.\n".as_ptr());
            }
            ok = 0;
            break 'err_validate;
        }
        // SAFETY: `cmd_args` satisfies `count_occurrences` preconditions.
        if unsafe { count_occurrences(cmd_args, c"-set") } > 1 {
            // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
            unsafe {
                fprintf(get_stderr(), c"ERROR: Multiple '-set' arguments specified.\n".as_ptr());
            }
            ok = 0;
            break 'err_validate;
        }
        // SAFETY: `cmd_args` satisfies `count_occurrences` preconditions.
        if unsafe { count_occurrences(cmd_args, c"-strip") } > 1 {
            // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
            unsafe {
                fprintf(get_stderr(), c"ERROR: Multiple '-strip' arguments specified.\n".as_ptr());
            }
            ok = 0;
            break 'err_validate;
        }
        // SAFETY: `cmd_args` satisfies `count_occurrences` preconditions.
        if unsafe { count_occurrences(cmd_args, c"-info") } > 1 {
            // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
            unsafe {
                fprintf(get_stderr(), c"ERROR: Multiple '-info' arguments specified.\n".as_ptr());
            }
            ok = 0;
            break 'err_validate;
        }
        // SAFETY: `cmd_args` satisfies `count_occurrences` preconditions.
        if unsafe { count_occurrences(cmd_args, c"-o") } > 1 {
            // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
            unsafe {
                fprintf(get_stderr(), c"ERROR: Multiple output files specified.\n".as_ptr());
            }
            ok = 0;
            break 'err_validate;
        }

        // Compound checks.
        // SAFETY: `cmd_args` satisfies `count_occurrences` preconditions.
        let num_frame_args = unsafe { count_occurrences(cmd_args, c"-frame") };
        // SAFETY: `cmd_args` satisfies `count_occurrences` preconditions.
        let num_loop_args = unsafe { count_occurrences(cmd_args, c"-loop") };
        // SAFETY: `cmd_args` satisfies `count_occurrences` preconditions.
        let num_bgcolor_args = unsafe { count_occurrences(cmd_args, c"-bgcolor") };
        // SAFETY: `cmd_args` satisfies `count_occurrences` preconditions.
        let num_durations_args = unsafe { count_occurrences(cmd_args, c"-duration") };

        if num_loop_args > 1 {
            // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
            unsafe {
                fprintf(get_stderr(), c"ERROR: Multiple loop counts specified.\n".as_ptr());
            }
            ok = 0;
            break 'err_validate;
        }
        if num_bgcolor_args > 1 {
            // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
            unsafe {
                fprintf(get_stderr(), c"ERROR: Multiple background colors specified.\n".as_ptr());
            }
            ok = 0;
            break 'err_validate;
        }

        if num_frame_args == 0 && (num_loop_args + num_bgcolor_args > 0) {
            // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
            unsafe {
                fprintf(
                    get_stderr(),
                    c"ERROR: Loop count and background color are relevant only in case of animation.\n"
                        .as_ptr(),
                );
            }
            ok = 0;
            break 'err_validate;
        }
        if num_durations_args > 0 && num_frame_args != 0 {
            // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
            unsafe {
                fprintf(
                    get_stderr(),
                    c"ERROR: Can not combine -duration and -frame commands.\n".as_ptr(),
                );
            }
            ok = 0;
            break 'err_validate;
        }

        debug_assert_eq!(ok, 1);
        if num_durations_args > 0 {
            *num_feature_args = num_durations_args;
        } else if num_frame_args == 0 {
            // Single argument ('set' action for ICCP/EXIF/XMP, OR a 'get' action).
            *num_feature_args = 1;
        } else {
            // Multiple arguments ('set' action for animation)
            *num_feature_args = num_frame_args + num_loop_args + num_bgcolor_args;
        }
    }

    ok
}

/// Parses command-line arguments to fill up config object. Also performs some
/// semantic checks. unicode_argv contains wchar_t arguments or is null.
///
/// # Safety
///
/// `config.cmd_args.argv` must point to at least `config.cmd_args.argc` valid C strings,
/// `config.args` must be allocated for `config.arg_count` elements, and `unicode_argv` must be
/// either null or point to at least `config.cmd_args.argc + 1` valid C strings.
unsafe fn parse_command_line(
    config: &mut Config,
    unicode_argv: *const *const c_char,
) -> InitStatus {
    let mut i: c_int = 0;
    let mut feature_arg_index: usize = 0;
    let mut status = InitStatus::Ok;
    let argc = config.cmd_args.argc;
    let argv: *const *const c_char = config.cmd_args.argv.cast_const();
    // Unicode file paths will be used if available.
    let wargv = if !unicode_argv.is_null() {
        // SAFETY: `unicode_argv` is non-null and has at least `argc + 1` elements.
        unsafe { unicode_argv.add(1) }
    } else {
        argv
    };

    // Equivalent to C's `CHECK_NUM_ARGS_AT_LEAST(n)` macro in `ParseCommandLine`.
    let check_num_args_at_least = |i: c_int, n: c_int, cur_arg: *const c_char| -> bool {
        if argc < i + n {
            // SAFETY: `get_stderr()` and `cur_arg` are valid pointers.
            unsafe {
                fprintf(get_stderr(), c"ERROR: Too few arguments for '%s'.\n".as_ptr(), cur_arg);
            }
            false
        } else {
            true
        }
    };
    // Equivalent to C's `CHECK_NUM_ARGS_LESS(n)` macro in `ParseCommandLine`.
    let check_num_args_less = |i: c_int, n: c_int, cur_arg: *const c_char| -> bool {
        if argc > i + n {
            // SAFETY: `get_stderr()` and `cur_arg` are valid pointers.
            unsafe {
                fprintf(get_stderr(), c"ERROR: Too many arguments for '%s'.\n".as_ptr(), cur_arg);
            }
            false
        } else {
            true
        }
    };

    'err_parse: while i < argc {
        // SAFETY: `i < argc`, so `argv.add(i as usize)` is in bounds and points to a valid C
        // string.
        let cur_arg = unsafe { *argv.add(i as usize) };
        // SAFETY: `cur_arg` is a valid NUL-terminated C string from `argv`.
        let arg = unsafe { CStr::from_ptr(cur_arg).to_bytes() };
        if arg.first() == Some(&b'-') {
            // One of the action types or output.
            match arg {
                b"-set" => {
                    if config.action_type == ActionType::NilAction {
                        config.action_type = ActionType::ActionSet;
                    } else {
                        // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
                        unsafe {
                            fprintf(get_stderr(), c"ERROR: Multiple actions specified.\n".as_ptr());
                        }
                        status = InitStatus::Err;
                        break 'err_parse;
                    }
                    i += 1;
                }
                b"-duration" => {
                    if !check_num_args_at_least(i, 2, cur_arg) {
                        status = InitStatus::Err;
                        break 'err_parse;
                    }
                    if config.action_type == ActionType::NilAction
                        || config.action_type == ActionType::ActionDuration
                    {
                        config.action_type = ActionType::ActionDuration;
                    } else {
                        // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
                        unsafe {
                            fprintf(get_stderr(), c"ERROR: Multiple actions specified.\n".as_ptr());
                        }
                        status = InitStatus::Err;
                        break 'err_parse;
                    }
                    if config.feature_type == FeatureType::NilFeature
                        || config.feature_type == FeatureType::FeatureDuration
                    {
                        config.feature_type = FeatureType::FeatureDuration;
                    } else {
                        // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
                        unsafe {
                            fprintf(
                                get_stderr(),
                                c"ERROR: Multiple features specified.\n".as_ptr(),
                            );
                        }
                        status = InitStatus::Err;
                        break 'err_parse;
                    }
                    // SAFETY: `feature_arg_index < config.arg_count as usize` and `i + 1 < argc`.
                    unsafe {
                        (*config.args.add(feature_arg_index)).params = *argv.add((i + 1) as usize);
                    }
                    feature_arg_index += 1;
                    i += 2;
                }
                b"-get" => {
                    if config.action_type == ActionType::NilAction {
                        config.action_type = ActionType::ActionGet;
                    } else {
                        // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
                        unsafe {
                            fprintf(get_stderr(), c"ERROR: Multiple actions specified.\n".as_ptr());
                        }
                        status = InitStatus::Err;
                        break 'err_parse;
                    }
                    i += 1;
                }
                b"-strip" => {
                    if config.action_type == ActionType::NilAction {
                        config.action_type = ActionType::ActionStrip;
                    } else {
                        // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
                        unsafe {
                            fprintf(get_stderr(), c"ERROR: Multiple actions specified.\n".as_ptr());
                        }
                        status = InitStatus::Err;
                        break 'err_parse;
                    }
                    i += 1;
                }
                b"-frame" => {
                    if !check_num_args_at_least(i, 3, cur_arg) {
                        status = InitStatus::Err;
                        break 'err_parse;
                    }
                    if config.action_type == ActionType::NilAction
                        || config.action_type == ActionType::ActionSet
                    {
                        config.action_type = ActionType::ActionSet;
                    } else {
                        // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
                        unsafe {
                            fprintf(get_stderr(), c"ERROR: Multiple actions specified.\n".as_ptr());
                        }
                        status = InitStatus::Err;
                        break 'err_parse;
                    }
                    if config.feature_type == FeatureType::NilFeature
                        || config.feature_type == FeatureType::FeatureAnmf
                    {
                        config.feature_type = FeatureType::FeatureAnmf;
                    } else {
                        // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
                        unsafe {
                            fprintf(
                                get_stderr(),
                                c"ERROR: Multiple features specified.\n".as_ptr(),
                            );
                        }
                        status = InitStatus::Err;
                        break 'err_parse;
                    }
                    // SAFETY: `feature_arg_index < config.arg_count as usize` and `i + 2 < argc`.
                    unsafe {
                        let arg_entry = &mut *config.args.add(feature_arg_index);
                        arg_entry.subtype = FeatureSubType::SubtypeAnmf;
                        arg_entry.filename = *wargv.add((i + 1) as usize);
                        arg_entry.params = *argv.add((i + 2) as usize);
                    }
                    feature_arg_index += 1;
                    i += 3;
                }
                b"-loop" | b"-bgcolor" => {
                    if !check_num_args_at_least(i, 2, cur_arg) {
                        status = InitStatus::Err;
                        break 'err_parse;
                    }
                    if config.action_type == ActionType::NilAction
                        || config.action_type == ActionType::ActionSet
                    {
                        config.action_type = ActionType::ActionSet;
                    } else {
                        // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
                        unsafe {
                            fprintf(get_stderr(), c"ERROR: Multiple actions specified.\n".as_ptr());
                        }
                        status = InitStatus::Err;
                        break 'err_parse;
                    }
                    if config.feature_type == FeatureType::NilFeature
                        || config.feature_type == FeatureType::FeatureAnmf
                    {
                        config.feature_type = FeatureType::FeatureAnmf;
                    } else {
                        // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
                        unsafe {
                            fprintf(
                                get_stderr(),
                                c"ERROR: Multiple features specified.\n".as_ptr(),
                            );
                        }
                        status = InitStatus::Err;
                        break 'err_parse;
                    }
                    // SAFETY: `feature_arg_index < config.arg_count as usize` and `i + 1 < argc`.
                    unsafe {
                        let arg_entry = &mut *config.args.add(feature_arg_index);
                        arg_entry.subtype = if arg == b"-loop" {
                            FeatureSubType::SubtypeLoop
                        } else {
                            FeatureSubType::SubtypeBgcolor
                        };
                        arg_entry.params = *argv.add((i + 1) as usize);
                    }
                    feature_arg_index += 1;
                    i += 2;
                }
                b"-o" => {
                    if !check_num_args_at_least(i, 2, cur_arg) {
                        status = InitStatus::Err;
                        break 'err_parse;
                    }
                    // SAFETY: `i + 1 < argc`, so `wargv.add((i + 1) as usize)` is in bounds.
                    config.output = unsafe { *wargv.add((i + 1) as usize) };
                    i += 2;
                }
                b"-info" => {
                    if !check_num_args_at_least(i, 2, cur_arg)
                        || !check_num_args_less(i, 2, cur_arg)
                    {
                        status = InitStatus::Err;
                        break 'err_parse;
                    }
                    if config.action_type != ActionType::NilAction {
                        // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
                        unsafe {
                            fprintf(get_stderr(), c"ERROR: Multiple actions specified.\n".as_ptr());
                        }
                        status = InitStatus::Err;
                        break 'err_parse;
                    } else {
                        config.action_type = ActionType::ActionInfo;
                        config.arg_count = 0;
                        // SAFETY: `i + 1 < argc`, so `wargv.add((i + 1) as usize)` is in bounds.
                        config.input = unsafe { *wargv.add((i + 1) as usize) };
                    }
                    i += 2;
                }
                b"-h" | b"-help" => {
                    print_help();
                    // SAFETY: `config` was initialized by `initialize_config`.
                    unsafe { delete_config(config) };
                    return InitStatus::ExitSuccess;
                }
                b"-version" => {
                    let version = WebPGetMuxVersion();
                    write_stdout(format_args!(
                        "{}.{}.{}\n",
                        (version >> 16) & 0xff,
                        (version >> 8) & 0xff,
                        version & 0xff
                    ));
                    // SAFETY: `config` was initialized by `initialize_config`.
                    unsafe { delete_config(config) };
                    return InitStatus::ExitSuccess;
                }
                b"--" => {
                    if i < argc - 1 {
                        i += 1;
                        if config.input.is_null() {
                            // SAFETY: `i < argc`, so `wargv.add(i as usize)` is in bounds.
                            config.input = unsafe { *wargv.add(i as usize) };
                        } else {
                            // SAFETY: `get_stderr()` is valid and `i < argc`.
                            unsafe {
                                fprintf(
                                    get_stderr(),
                                    c"ERROR at '%s': Multiple input files specified.\n".as_ptr(),
                                    *argv.add(i as usize),
                                );
                            }
                            status = InitStatus::Err;
                            break 'err_parse;
                        }
                    }
                    break;
                }
                _ => {
                    // SAFETY: `get_stderr()` and `cur_arg` are valid pointers.
                    unsafe {
                        fprintf(get_stderr(), c"ERROR: Unknown option: '%s'.\n".as_ptr(), cur_arg);
                    }
                    status = InitStatus::Err;
                    break 'err_parse;
                }
            }
        } else {
            // One of the feature types or input.
            // After consuming the arguments to -get/-set/-strip, treat any remaining
            // arguments as input. This allows files that are named the same as the
            // keywords used with these options.
            let mut is_input = feature_arg_index == config.arg_count as usize;
            if config.action_type == ActionType::NilAction {
                // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
                unsafe {
                    fprintf(
                        get_stderr(),
                        c"ERROR: Action must be specified before other arguments.\n".as_ptr(),
                    );
                }
                status = InitStatus::Err;
                break 'err_parse;
            }
            if !is_input {
                match arg {
                    b"icc" | b"exif" | b"xmp" => {
                        if config.feature_type == FeatureType::NilFeature {
                            config.feature_type = if arg == b"icc" {
                                FeatureType::FeatureIccp
                            } else if arg == b"exif" {
                                FeatureType::FeatureExif
                            } else {
                                FeatureType::FeatureXmp
                            };
                        } else {
                            // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
                            unsafe {
                                fprintf(
                                    get_stderr(),
                                    c"ERROR: Multiple features specified.\n".as_ptr(),
                                );
                            }
                            status = InitStatus::Err;
                            break 'err_parse;
                        }
                        if config.action_type == ActionType::ActionSet {
                            if !check_num_args_at_least(i, 2, cur_arg) {
                                status = InitStatus::Err;
                                break 'err_parse;
                            }
                            // SAFETY: `feature_arg_index < config.arg_count as usize` and
                            // `i + 1 < argc`.
                            unsafe {
                                (*config.args.add(feature_arg_index)).filename =
                                    *wargv.add((i + 1) as usize);
                            }
                            feature_arg_index += 1;
                            i += 2;
                        } else {
                            // Note: 'arg->params' is not used in this case. 'arg_count' is
                            // used as a flag to indicate the -get/-strip feature has already
                            // been consumed, allowing input types to be named the same as the
                            // feature type.
                            config.arg_count = 0;
                            i += 1;
                        }
                    }
                    b"frame" if config.action_type == ActionType::ActionGet => {
                        if !check_num_args_at_least(i, 2, cur_arg) {
                            status = InitStatus::Err;
                            break 'err_parse;
                        }
                        config.feature_type = FeatureType::FeatureAnmf;
                        // SAFETY: `feature_arg_index < config.arg_count as usize` and
                        // `i + 1 < argc`.
                        unsafe {
                            (*config.args.add(feature_arg_index)).params =
                                *argv.add((i + 1) as usize);
                        }
                        feature_arg_index += 1;
                        i += 2;
                    }
                    b"loop" if config.action_type == ActionType::ActionSet => {
                        if !check_num_args_at_least(i, 2, cur_arg) {
                            status = InitStatus::Err;
                            break 'err_parse;
                        }
                        config.feature_type = FeatureType::FeatureLoop;
                        // SAFETY: `feature_arg_index < config.arg_count as usize` and
                        // `i + 1 < argc`.
                        unsafe {
                            (*config.args.add(feature_arg_index)).params =
                                *argv.add((i + 1) as usize);
                        }
                        feature_arg_index += 1;
                        i += 2;
                    }
                    b"bgcolor" if config.action_type == ActionType::ActionSet => {
                        if !check_num_args_at_least(i, 2, cur_arg) {
                            status = InitStatus::Err;
                            break 'err_parse;
                        }
                        config.feature_type = FeatureType::FeatureBgcolor;
                        // SAFETY: `feature_arg_index < config.arg_count as usize` and
                        // `i + 1 < argc`.
                        unsafe {
                            (*config.args.add(feature_arg_index)).params =
                                *argv.add((i + 1) as usize);
                        }
                        feature_arg_index += 1;
                        i += 2;
                    }
                    _ => {
                        is_input = true;
                    }
                }
            }

            if is_input {
                if config.input.is_null() {
                    // SAFETY: `i < argc`, so `wargv.add(i as usize)` is in bounds.
                    config.input = unsafe { *wargv.add(i as usize) };
                } else {
                    // SAFETY: `get_stderr()` and `cur_arg` are valid pointers.
                    unsafe {
                        fprintf(
                            get_stderr(),
                            c"ERROR at '%s': Multiple input files specified.\n".as_ptr(),
                            cur_arg,
                        );
                    }
                    status = InitStatus::Err;
                    break 'err_parse;
                }
                i += 1;
            }
        }
    }

    status
}

/// Additional checks after config is filled.
///
/// # Safety
///
/// Writes error messages to C `stderr` via `fprintf`.
unsafe fn validate_config(config: &Config) -> c_int {
    let mut ok: c_int = 1;

    'err_validate2: {
        // Action.
        if config.action_type == ActionType::NilAction {
            // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
            unsafe {
                fprintf(get_stderr(), c"ERROR: No action specified.\n".as_ptr());
            }
            ok = 0;
            break 'err_validate2;
        }

        // Feature type.
        if config.feature_type == FeatureType::NilFeature
            && config.action_type != ActionType::ActionInfo
        {
            // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
            unsafe {
                fprintf(get_stderr(), c"ERROR: No feature specified.\n".as_ptr());
            }
            ok = 0;
            break 'err_validate2;
        }

        // Input file.
        if config.input.is_null() {
            if config.action_type != ActionType::ActionSet {
                // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
                unsafe {
                    fprintf(get_stderr(), c"ERROR: No input file specified.\n".as_ptr());
                }
                ok = 0;
                break 'err_validate2;
            } else if config.feature_type != FeatureType::FeatureAnmf {
                // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
                unsafe {
                    fprintf(get_stderr(), c"ERROR: No input file specified.\n".as_ptr());
                }
                ok = 0;
                break 'err_validate2;
            }
        }

        // Output file.
        if config.output.is_null() && config.action_type != ActionType::ActionInfo {
            // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
            unsafe {
                fprintf(get_stderr(), c"ERROR: No output file specified.\n".as_ptr());
            }
            ok = 0;
            break 'err_validate2;
        }
    }

    ok
}

/// Create config object from command-line arguments.
///
/// # Safety
///
/// `argv` must point to at least `argc` valid null-terminated C strings, and `unicode_argv` must
/// be null or point to at least `argc + 1` valid C strings.
unsafe fn initialize_config(
    argc: c_int,
    argv: *const *const c_char,
    config: &mut Config,
    unicode_argv: *const *const c_char,
) -> InitStatus {
    let mut num_feature_args: c_int = 0;

    *config = Config::default();

    // SAFETY: `argv` is valid for `argc` elements and `config.cmd_args` is a valid out-pointer.
    if unsafe { ExUtilInitCommandLineArguments(argc, argv, &raw mut config.cmd_args) } == 0 {
        return InitStatus::Err;
    }

    // Validate command-line arguments.
    // SAFETY: `config.cmd_args` was initialized by `ExUtilInitCommandLineArguments`.
    if unsafe { validate_command_line(&config.cmd_args, &mut num_feature_args) } == 0 {
        // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
        unsafe {
            fprintf(get_stderr(), c"Exiting due to command-line parsing error.\n".as_ptr());
        }
        return InitStatus::Err;
    }

    config.arg_count = num_feature_args;
    if num_feature_args > 0 {
        // SAFETY: `calloc` is safe to call for any count and element size.
        config.args = unsafe { calloc(num_feature_args as size_t, size_of::<FeatureArg>()) }
            as *mut FeatureArg;
        if config.args.is_null() {
            // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
            unsafe {
                fprintf(get_stderr(), c"ERROR: Memory allocation error.\n".as_ptr());
            }
            return InitStatus::Err;
        }
    } else {
        config.args = null_mut();
    }

    // Parse command-line.
    // SAFETY: `config.args` is allocated for `config.arg_count` elements and `unicode_argv`
    // satisfies `parse_command_line` preconditions.
    match unsafe { parse_command_line(config, unicode_argv) } {
        InitStatus::ExitSuccess => InitStatus::ExitSuccess,
        InitStatus::Err => {
            // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
            unsafe {
                fprintf(get_stderr(), c"Exiting due to command-line parsing error.\n".as_ptr());
            }
            InitStatus::Err
        }
        InitStatus::Ok => {
            // SAFETY: `config` is a valid reference.
            if unsafe { validate_config(config) } == 0 {
                // SAFETY: `get_stderr()` returns the valid C `stderr` stream.
                unsafe {
                    fprintf(get_stderr(), c"Exiting due to command-line parsing error.\n".as_ptr());
                }
                InitStatus::Err
            } else {
                InitStatus::Ok
            }
        }
    }
}

//------------------------------------------------------------------------------
// Processing.

/// # Safety
///
/// `mux` must be a valid `WebPMux` pointer, and `config` must have at least one valid `args` entry
/// and a valid `output` C string.
unsafe fn get_frame(mux: *mut WebPMux, config: &Config) -> c_int {
    let mut err: WebPMuxError;
    let mut mux_single: *mut WebPMux = null_mut();
    let num: c_int;
    let mut ok: c_int = 1;
    let mut parse_error: c_int = 0;
    let id = WebPChunkId::WebpChunkAnmf;
    let mut info = WebPMuxFrameInfo::default();
    // SAFETY: `info.bitstream` is a valid local `WebPData`.
    unsafe {
        webp_data_init(&raw mut info.bitstream);
    }

    'err_get: {
        // SAFETY: `config.args` has at least 1 valid entry for `ActionGet`/`FeatureAnmf`, and
        // `parse_error` is a valid local `c_int`.
        num = unsafe { ExUtilGetInt((*config.args.add(0)).params, 10, &raw mut parse_error) };
        if num < 0 {
            // SAFETY: `get_stderr()` returns a valid `FILE*` and the format string has no
            // conversions.
            unsafe {
                fprintf(
                    get_stderr(),
                    c"ERROR: Frame/Fragment index must be non-negative.\n".as_ptr(),
                );
            }
            ok = 0;
            break 'err_get;
        }
        if parse_error != 0 {
            break 'err_get;
        }

        // SAFETY: `mux` is valid per the caller's contract and `info` is a valid local struct.
        err = unsafe { WebPMuxGetFrame(mux, num as u32, &raw mut info) };
        if err == WebPMuxError::WebpMuxOk && info.id != id {
            err = WebPMuxError::WebpMuxNotFound;
        }
        if err != WebPMuxError::WebpMuxOk {
            // SAFETY: `get_stderr()` returns a valid `FILE*`, `error_string(err)` is a static
            // NUL-terminated string, and `num` matches `%d`.
            unsafe {
                fprintf(
                    get_stderr(),
                    c"ERROR (%s): Could not get frame %d.\n".as_ptr(),
                    error_string(err).as_ptr(),
                    num,
                );
            }
            ok = 0;
            break 'err_get;
        }

        mux_single = webp_mux_new();
        if mux_single.is_null() {
            err = WebPMuxError::WebpMuxMemoryError;
            // SAFETY: `get_stderr()` returns a valid `FILE*` and `error_string(err)` is a static
            // NUL-terminated string matching `%s`.
            unsafe {
                fprintf(
                    get_stderr(),
                    c"ERROR (%s): Could not allocate a mux object.\n".as_ptr(),
                    error_string(err).as_ptr(),
                );
            }
            ok = 0;
            break 'err_get;
        }
        // SAFETY: `mux_single` is a valid non-null `WebPMux` and `info.bitstream` was populated by
        // `WebPMuxGetFrame`.
        err = unsafe { WebPMuxSetImage(mux_single, &raw const info.bitstream, 1) };
        if err != WebPMuxError::WebpMuxOk {
            // SAFETY: `get_stderr()` returns a valid `FILE*` and `error_string(err)` is a static
            // NUL-terminated string matching `%s`.
            unsafe {
                fprintf(
                    get_stderr(),
                    c"ERROR (%s): Could not create single image mux object.\n".as_ptr(),
                    error_string(err).as_ptr(),
                );
            }
            ok = 0;
            break 'err_get;
        }

        // SAFETY: `mux_single` and `config.output` are valid.
        ok = unsafe { write_webp(mux_single, config.output) };
    }

    // SAFETY: `info.bitstream` was initialized above (and `WebPMuxGetFrame` returns a non-owning
    // slice that `webp_data_clear` zeroes); `WebPMuxDelete` accepts null or a valid `WebPMux`.
    unsafe {
        webp_data_clear(&raw mut info.bitstream);
        WebPMuxDelete(mux_single);
    }
    if ok != 0 && parse_error == 0 {
        1
    } else {
        0
    }
}

/// Read and process config.
///
/// # Safety
///
/// `config` must have been initialized and validated by `initialize_config`.
unsafe fn process(config: &Config) -> c_int {
    let mut mux: *mut WebPMux = null_mut();
    let mut chunk = WebPData::default();
    let mut err: WebPMuxError;
    let mut ok: c_int = 1;

    'err2: {
        match config.action_type {
            ActionType::ActionGet => {
                // SAFETY: `config.input` was validated to be non-null for `ActionGet`.
                ok = unsafe { create_mux(config.input, &mut mux) };
                if ok == 0 {
                    break 'err2;
                }
                match config.feature_type {
                    FeatureType::FeatureAnmf => {
                        // SAFETY: `mux` was created by `create_mux` and `config` is valid.
                        ok = unsafe { get_frame(mux, config) };
                    }
                    FeatureType::FeatureIccp
                    | FeatureType::FeatureExif
                    | FeatureType::FeatureXmp => {
                        let idx = config.feature_type as usize;
                        let fourcc =
                            FOURCC_LIST[idx].expect("FOURCC_LIST entry is Some for EXIF/XMP/ICCP");
                        // SAFETY: `mux` is valid, `fourcc` is a 4-byte ASCII tag, and `chunk` is a
                        // valid local `WebPData`.
                        err = unsafe {
                            WebPMuxGetChunk(mux, fourcc.as_ptr() as *const c_char, &raw mut chunk)
                        };
                        if err != WebPMuxError::WebpMuxOk {
                            // SAFETY: `get_stderr()` returns a valid `FILE*`, and
                            // `error_string(err)` and `DESCRIPTIONS[idx]` are static NUL-terminated
                            // strings matching `%s`.
                            unsafe {
                                fprintf(
                                    get_stderr(),
                                    c"ERROR (%s): Could not get the %s.\n".as_ptr(),
                                    error_string(err).as_ptr(),
                                    DESCRIPTIONS[idx]
                                        .expect("DESCRIPTIONS entry is Some for EXIF/XMP/ICCP")
                                        .as_ptr(),
                                );
                            }
                            ok = 0;
                            break 'err2;
                        }
                        // SAFETY: `config.output` is valid and `chunk` was populated by
                        // `WebPMuxGetChunk`.
                        ok = unsafe { write_data(config.output, &chunk) };
                    }
                    _ => {
                        // SAFETY: `get_stderr()` returns a valid `FILE*` and the format string has
                        // no conversions.
                        unsafe {
                            fprintf(
                                get_stderr(),
                                c"ERROR: Invalid feature for action 'get'.\n".as_ptr(),
                            );
                        }
                        ok = 0;
                        break 'err2;
                    }
                }
            }
            ActionType::ActionSet => {
                match config.feature_type {
                    FeatureType::FeatureAnmf => {
                        let mut params = WebPMuxAnimParams { bgcolor: 0xFFFFFFFF, loop_count: 0 };
                        mux = webp_mux_new();
                        if mux.is_null() {
                            // SAFETY: `get_stderr()` returns a valid `FILE*` and `error_string`
                            // returns a static NUL-terminated string matching `%s`.
                            unsafe {
                                fprintf(
                                    get_stderr(),
                                    c"ERROR (%s): Could not allocate a mux object.\n".as_ptr(),
                                    error_string(WebPMuxError::WebpMuxMemoryError).as_ptr(),
                                );
                            }
                            ok = 0;
                            break 'err2;
                        }
                        for i in 0..config.arg_count {
                            // SAFETY: `i < config.arg_count`, which is within the `config.args`
                            // allocation.
                            let cur_arg = unsafe { &*config.args.add(i as usize) };
                            match cur_arg.subtype {
                                FeatureSubType::SubtypeBgcolor => {
                                    let mut bgcolor: u32 = 0;
                                    // SAFETY: `cur_arg.params` is a valid C string from `argv`.
                                    ok =
                                        unsafe { parse_bgcolor_args(cur_arg.params, &mut bgcolor) };
                                    if ok == 0 {
                                        // SAFETY: `get_stderr()` returns a valid `FILE*` and the
                                        // format string has no conversions.
                                        unsafe {
                                            fprintf(
                                                get_stderr(),
                                                c"ERROR: Could not parse the background color \n"
                                                    .as_ptr(),
                                            );
                                        }
                                        break 'err2;
                                    }
                                    params.bgcolor = bgcolor;
                                }
                                FeatureSubType::SubtypeLoop => {
                                    let mut parse_error: c_int = 0;
                                    // SAFETY: `cur_arg.params` is a valid C string and
                                    // `parse_error` is a valid local `c_int`.
                                    let loop_count = unsafe {
                                        ExUtilGetInt(cur_arg.params, 10, &raw mut parse_error)
                                    };
                                    if !(0..=65535).contains(&loop_count) {
                                        // Note: This is only a 'necessary' condition for
                                        // loop_count to be valid. The 'sufficient' conditioned
                                        // in checked in WebPMuxSetAnimationParams() method
                                        // called later.
                                        // SAFETY: `get_stderr()` returns a valid `FILE*` and the
                                        // format string has no conversions.
                                        unsafe {
                                            fprintf(
                                                get_stderr(),
                                                c"ERROR: Loop count must be in the range 0 to 65535.\n"
                                                    .as_ptr(),
                                            );
                                        }
                                        ok = 0;
                                        break 'err2;
                                    }
                                    ok = if parse_error == 0 { 1 } else { 0 };
                                    if ok == 0 {
                                        break 'err2;
                                    }
                                    params.loop_count = loop_count;
                                }
                                FeatureSubType::SubtypeAnmf => {
                                    let mut frame = WebPMuxFrameInfo {
                                        id: WebPChunkId::WebpChunkAnmf,
                                        ..Default::default()
                                    };
                                    // SAFETY: `cur_arg.filename` is a valid C string disjoint from
                                    // local `frame.bitstream`.
                                    ok = unsafe {
                                        read_file_to_webp_data(
                                            cur_arg.filename,
                                            &mut frame.bitstream,
                                        )
                                    };
                                    if ok == 0 {
                                        break 'err2;
                                    }
                                    let mut invalid_dispose = false;
                                    // SAFETY: `cur_arg.params` is a valid C string.
                                    ok = unsafe {
                                        parse_frame_args(
                                            cur_arg.params,
                                            &mut frame,
                                            &mut invalid_dispose,
                                        )
                                    };
                                    if ok == 0 {
                                        // SAFETY: `frame.bitstream` was allocated by
                                        // `read_file_to_webp_data`, and `get_stderr()` is a valid
                                        // `FILE*`.
                                        unsafe {
                                            webp_data_clear(&raw mut frame.bitstream);
                                            fprintf(
                                                get_stderr(),
                                                c"ERROR: Could not parse frame properties.\n"
                                                    .as_ptr(),
                                            );
                                        }
                                        break 'err2;
                                    }
                                    // SAFETY: `mux` is valid, `frame` has a valid `bitstream`
                                    // copied by `WebPMuxPushFrame(..., 1)`, and `webp_data_clear`
                                    // frees the local buffer.
                                    unsafe {
                                        err = WebPMuxPushFrame(mux, &raw const frame, 1);
                                        webp_data_clear(&raw mut frame.bitstream);
                                    }
                                    if err == WebPMuxError::WebpMuxOk && invalid_dispose {
                                        // SAFETY: `mux` is valid and has at least one frame.
                                        let _ = unsafe { WebPMuxDeleteFrame(mux, 0) };
                                        err = WebPMuxError::WebpMuxInvalidArgument;
                                    }
                                    if err != WebPMuxError::WebpMuxOk {
                                        // SAFETY: `get_stderr()` returns a valid `FILE*`,
                                        // `error_string(err)` is a static NUL-terminated string,
                                        // and `i` matches `%d`.
                                        unsafe {
                                            fprintf(
                                                get_stderr(),
                                                c"ERROR (%s): Could not add a frame at index %d.\n"
                                                    .as_ptr(),
                                                error_string(err).as_ptr(),
                                                i,
                                            );
                                        }
                                        ok = 0;
                                        break 'err2;
                                    }
                                }
                                FeatureSubType::NilSubtype => {
                                    // SAFETY: `get_stderr()` returns a valid `FILE*` and the
                                    // format string has no conversions.
                                    unsafe {
                                        fprintf(
                                            get_stderr(),
                                            c"ERROR: Invalid subtype for 'frame'".as_ptr(),
                                        );
                                    }
                                    ok = 0;
                                    break 'err2;
                                }
                            }
                        }
                        // SAFETY: `mux` is a valid `WebPMux` and `params` is a valid local struct.
                        err = unsafe { WebPMuxSetAnimationParams(mux, &raw const params) };
                        if err != WebPMuxError::WebpMuxOk {
                            // SAFETY: `get_stderr()` returns a valid `FILE*` and
                            // `error_string(err)` is a static NUL-terminated string matching `%s`.
                            unsafe {
                                fprintf(
                                    get_stderr(),
                                    c"ERROR (%s): Could not set animation parameters.\n".as_ptr(),
                                    error_string(err).as_ptr(),
                                );
                            }
                            ok = 0;
                            break 'err2;
                        }
                    }
                    FeatureType::FeatureIccp
                    | FeatureType::FeatureExif
                    | FeatureType::FeatureXmp => {
                        // SAFETY: `config.input` was validated to be non-null for this action.
                        ok = unsafe { create_mux(config.input, &mut mux) };
                        if ok == 0 {
                            break 'err2;
                        }
                        // SAFETY: `config.args` has at least 1 valid entry for this action, with a
                        // valid C string filename disjoint from local `chunk`.
                        ok = unsafe {
                            read_file_to_webp_data((*config.args.add(0)).filename, &mut chunk)
                        };
                        if ok == 0 {
                            break 'err2;
                        }
                        let idx = config.feature_type as usize;
                        let fourcc =
                            FOURCC_LIST[idx].expect("FOURCC_LIST entry is Some for EXIF/XMP/ICCP");
                        // SAFETY: `mux` is valid, `fourcc` is a 4-byte ASCII tag, `chunk` is copied
                        // by `WebPMuxSetChunk(..., 1)`, and `webp_data_clear` frees `chunk`.
                        unsafe {
                            err = WebPMuxSetChunk(
                                mux,
                                fourcc.as_ptr() as *const [c_char; 4],
                                &raw const chunk,
                                1,
                            );
                            webp_data_clear(&raw mut chunk);
                        }
                        if err != WebPMuxError::WebpMuxOk {
                            // SAFETY: `get_stderr()` returns a valid `FILE*`, and
                            // `error_string(err)` and `DESCRIPTIONS[idx]` are static NUL-terminated
                            // strings matching `%s`.
                            unsafe {
                                fprintf(
                                    get_stderr(),
                                    c"ERROR (%s): Could not set the %s.\n".as_ptr(),
                                    error_string(err).as_ptr(),
                                    DESCRIPTIONS[idx]
                                        .expect("DESCRIPTIONS entry is Some for EXIF/XMP/ICCP")
                                        .as_ptr(),
                                );
                            }
                            ok = 0;
                            break 'err2;
                        }
                    }
                    FeatureType::FeatureLoop => {
                        let mut params = WebPMuxAnimParams { bgcolor: 0xFFFFFFFF, loop_count: 0 };
                        let mut parse_error: c_int = 0;
                        // SAFETY: `config.args` has 1 valid entry for `FeatureLoop`, and
                        // `parse_error` is a valid local `c_int`.
                        let loop_count = unsafe {
                            ExUtilGetInt((*config.args.add(0)).params, 10, &raw mut parse_error)
                        };
                        if !(0..=65535).contains(&loop_count) || parse_error != 0 {
                            // SAFETY: `get_stderr()` returns a valid `FILE*` and the format string
                            // has no conversions.
                            unsafe {
                                fprintf(
                                    get_stderr(),
                                    c"ERROR: Loop count must be in the range 0 to 65535.\n"
                                        .as_ptr(),
                                );
                            }
                            ok = 0;
                            break 'err2;
                        }
                        // SAFETY: `config.input` was validated to be non-null for `FeatureLoop`.
                        ok = unsafe { create_mux(config.input, &mut mux) };
                        if ok == 0 {
                            break 'err2;
                        }
                        // SAFETY: `mux` is valid and `params` is a valid local struct.
                        ok = if unsafe { WebPMuxGetAnimationParams(mux, &raw mut params) }
                            == WebPMuxError::WebpMuxOk
                        {
                            1
                        } else {
                            0
                        };
                        if ok == 0 {
                            // SAFETY: `get_stderr()` returns a valid `FILE*` and the format string
                            // has no conversions.
                            unsafe {
                                fprintf(
                                    get_stderr(),
                                    c"ERROR: input file does not seem to be an animation.\n"
                                        .as_ptr(),
                                );
                            }
                            break 'err2;
                        }
                        params.loop_count = loop_count;
                        // SAFETY: `mux` is valid and `params` is a valid local struct.
                        err = unsafe { WebPMuxSetAnimationParams(mux, &raw const params) };
                        ok = if err == WebPMuxError::WebpMuxOk { 1 } else { 0 };
                        if ok == 0 {
                            // SAFETY: `get_stderr()` returns a valid `FILE*` and
                            // `error_string(err)` is a static NUL-terminated string matching `%s`.
                            unsafe {
                                fprintf(
                                    get_stderr(),
                                    c"ERROR (%s): Could not set animation parameters.\n".as_ptr(),
                                    error_string(err).as_ptr(),
                                );
                            }
                            break 'err2;
                        }
                    }
                    FeatureType::FeatureBgcolor => {
                        let mut params = WebPMuxAnimParams { bgcolor: 0xFFFFFFFF, loop_count: 0 };
                        let mut bgcolor: u32 = 0;
                        // SAFETY: `config.args` has 1 valid entry for `FeatureBgcolor`.
                        ok = unsafe {
                            parse_bgcolor_args((*config.args.add(0)).params, &mut bgcolor)
                        };
                        if ok == 0 {
                            // SAFETY: `get_stderr()` returns a valid `FILE*` and the format string
                            // has no conversions.
                            unsafe {
                                fprintf(
                                    get_stderr(),
                                    c"ERROR: Could not parse the background color.\n".as_ptr(),
                                );
                            }
                            break 'err2;
                        }
                        // SAFETY: `config.input` was validated to be non-null for `FeatureBgcolor`.
                        ok = unsafe { create_mux(config.input, &mut mux) };
                        if ok == 0 {
                            break 'err2;
                        }
                        // SAFETY: `mux` is valid and `params` is a valid local struct.
                        ok = if unsafe { WebPMuxGetAnimationParams(mux, &raw mut params) }
                            == WebPMuxError::WebpMuxOk
                        {
                            1
                        } else {
                            0
                        };
                        if ok == 0 {
                            // SAFETY: `get_stderr()` returns a valid `FILE*` and the format string
                            // has no conversions.
                            unsafe {
                                fprintf(
                                    get_stderr(),
                                    c"ERROR: input file does not seem to be an animation.\n"
                                        .as_ptr(),
                                );
                            }
                            break 'err2;
                        }
                        params.bgcolor = bgcolor;
                        // SAFETY: `mux` is valid and `params` is a valid local struct.
                        err = unsafe { WebPMuxSetAnimationParams(mux, &raw const params) };
                        ok = if err == WebPMuxError::WebpMuxOk { 1 } else { 0 };
                        if ok == 0 {
                            // SAFETY: `get_stderr()` returns a valid `FILE*` and
                            // `error_string(err)` is a static NUL-terminated string matching `%s`.
                            unsafe {
                                fprintf(
                                    get_stderr(),
                                    c"ERROR (%s): Could not set animation parameters.\n".as_ptr(),
                                    error_string(err).as_ptr(),
                                );
                            }
                            break 'err2;
                        }
                    }
                    _ => {
                        // SAFETY: `get_stderr()` returns a valid `FILE*` and the format string has
                        // no conversions.
                        unsafe {
                            fprintf(
                                get_stderr(),
                                c"ERROR: Invalid feature for action 'set'.\n".as_ptr(),
                            );
                        }
                        ok = 0;
                        break 'err2;
                    }
                }
                // SAFETY: `mux` and `config.output` are valid.
                ok = unsafe { write_webp(mux, config.output) };
            }
            ActionType::ActionDuration => {
                let mut num_frames: c_int = 0;
                // SAFETY: `config.input` was validated to be non-null for `ActionDuration`.
                ok = unsafe { create_mux(config.input, &mut mux) };
                if ok == 0 {
                    break 'err2;
                }
                // SAFETY: `mux` is valid and `num_frames` is a valid local `c_int`.
                err = unsafe {
                    WebPMuxNumChunks(mux, WebPChunkId::WebpChunkAnmf as c_int, &raw mut num_frames)
                };
                ok = if err == WebPMuxError::WebpMuxOk { 1 } else { 0 };
                if ok == 0 {
                    // SAFETY: `get_stderr()` returns a valid `FILE*` and the format string has no
                    // conversions.
                    unsafe {
                        fprintf(
                            get_stderr(),
                            c"ERROR: can not parse the number of frames.\n".as_ptr(),
                        );
                    }
                    break 'err2;
                }
                if num_frames == 0 {
                    // SAFETY: `get_stderr()` returns a valid `FILE*` and the format string has no
                    // conversions.
                    unsafe {
                        fprintf(
                            get_stderr(),
                            c"Doesn't look like the source is animated. Skipping duration setting.\n"
                                .as_ptr(),
                        );
                    }
                    // SAFETY: `mux` and `config.output` are valid.
                    ok = unsafe { write_webp(mux, config.output) };
                    if ok == 0 {
                        break 'err2;
                    }
                } else {
                    // SAFETY: `mux` is a valid animated `WebPMux`.
                    let mut new_mux = unsafe { duplicate_mux_header(mux) };
                    if new_mux.is_null() {
                        break 'err2;
                    }
                    let durations =
                        WebPMalloc((num_frames as size_t) * size_of::<c_int>()) as *mut c_int;
                    if durations.is_null() {
                        // SAFETY: `new_mux` is a valid `WebPMux` allocated by
                        // `duplicate_mux_header`.
                        unsafe {
                            WebPMuxDelete(new_mux);
                        }
                        break 'err2;
                    }
                    for i in 0..num_frames {
                        // SAFETY: `i < num_frames`, which is within the `durations` allocation.
                        unsafe {
                            *durations.add(i as usize) = -1;
                        }
                    }

                    'err3: {
                        // Parse intervals to process.
                        for i in 0..config.arg_count {
                            let mut args: [c_int; 3] = [0; 3];
                            // SAFETY: `i < config.arg_count` is within `config.args`, and `args`
                            // has capacity for 3 `c_int` elements.
                            let nb_args = unsafe {
                                ExUtilGetInts(
                                    (*config.args.add(i as usize)).params,
                                    10,
                                    3,
                                    args.as_mut_ptr(),
                                )
                            };
                            ok = if nb_args >= 1 { 1 } else { 0 };
                            if ok == 0 {
                                break 'err3;
                            }
                            let duration = args[0];
                            if duration < 0 {
                                // SAFETY: `get_stderr()` returns a valid `FILE*` and the format
                                // string has no conversions.
                                unsafe {
                                    fprintf(
                                        get_stderr(),
                                        c"ERROR: duration must be strictly positive.\n".as_ptr(),
                                    );
                                }
                                ok = 0;
                                break 'err3;
                            }

                            let (start, end) = if nb_args == 1 {
                                // only duration is present -> use full interval
                                (1, num_frames)
                            } else {
                                let mut s = args[1];
                                if s <= 0 {
                                    s = 1;
                                } else if s > num_frames {
                                    s = num_frames;
                                }
                                let mut e = if nb_args >= 3 { args[2] } else { s };
                                if e == 0 || e > num_frames {
                                    e = num_frames;
                                }
                                (s, e)
                            };

                            for k in start..=end {
                                debug_assert!(
                                    k >= 1 && k <= num_frames,
                                    "Frame index {k} out of range 1..={num_frames}"
                                );
                                // SAFETY: `1 <= k <= num_frames`, so `k - 1` is in
                                // `0..num_frames`.
                                unsafe {
                                    *durations.add((k - 1) as usize) = duration;
                                }
                            }
                        }

                        // Apply non-negative durations to their destination frames.
                        for i in 1..=num_frames {
                            let mut frame = WebPMuxFrameInfo::default();
                            // SAFETY: `frame.bitstream` is a valid local `WebPData`.
                            unsafe {
                                webp_data_init(&raw mut frame.bitstream);
                            }
                            // SAFETY: `mux` is valid and `frame` is a valid local struct.
                            err = unsafe { WebPMuxGetFrame(mux, i as u32, &raw mut frame) };
                            if err != WebPMuxError::WebpMuxOk
                                || frame.id != WebPChunkId::WebpChunkAnmf
                            {
                                // SAFETY: `frame.bitstream` is a valid `WebPData` and
                                // `get_stderr()` returns a valid `FILE*` with `i` matching `%d`.
                                unsafe {
                                    webp_data_clear(&raw mut frame.bitstream);
                                    fprintf(
                                        get_stderr(),
                                        c"ERROR: can not retrieve frame #%d.\n".as_ptr(),
                                        i,
                                    );
                                }
                                ok = 0;
                                break 'err3;
                            }
                            // SAFETY: `1 <= i <= num_frames`, so `i - 1` is in `0..num_frames`.
                            let d = unsafe { *durations.add((i - 1) as usize) };
                            if d >= 0 {
                                frame.duration = d;
                            }
                            // SAFETY: `new_mux` is valid, `frame` is copied by
                            // `WebPMuxPushFrame(..., 1)`, and `webp_data_clear` zeroes the
                            // non-owning `bitstream` slice.
                            unsafe {
                                err = WebPMuxPushFrame(new_mux, &raw const frame, 1);
                                webp_data_clear(&raw mut frame.bitstream);
                            }
                            if err != WebPMuxError::WebpMuxOk {
                                // SAFETY: `get_stderr()` returns a valid `FILE*` and `i` matches
                                // `%d`.
                                unsafe {
                                    fprintf(
                                        get_stderr(),
                                        c"ERROR: error push frame data #%d\n".as_ptr(),
                                        i,
                                    );
                                }
                                ok = 0;
                                break 'err3;
                            }
                        }
                        // SAFETY: `mux` and `new_mux` are valid `WebPMux` pointers and
                        // `config.output` is valid.
                        unsafe {
                            WebPMuxDelete(mux);
                            ok = write_webp(new_mux, config.output);
                        }
                        mux = new_mux; // transfer for the WebPMuxDelete() call
                        new_mux = null_mut();
                    }

                    WebPFree(durations as *mut c_void);
                    // SAFETY: `new_mux` is either null (after transfer) or a valid `WebPMux`.
                    unsafe {
                        WebPMuxDelete(new_mux);
                    }
                    if ok == 0 {
                        break 'err2;
                    }
                }
            }
            ActionType::ActionStrip => {
                // SAFETY: `config.input` was validated to be non-null for `ActionStrip`.
                ok = unsafe { create_mux(config.input, &mut mux) };
                if ok == 0 {
                    break 'err2;
                }
                if config.feature_type == FeatureType::FeatureIccp
                    || config.feature_type == FeatureType::FeatureExif
                    || config.feature_type == FeatureType::FeatureXmp
                {
                    let idx = config.feature_type as usize;
                    let fourcc =
                        FOURCC_LIST[idx].expect("FOURCC_LIST entry is Some for EXIF/XMP/ICCP");
                    // SAFETY: `mux` is valid and `fourcc` is a 4-byte ASCII tag.
                    err = unsafe { WebPMuxDeleteChunk(mux, fourcc.as_ptr() as *const [c_char; 4]) };
                    if err != WebPMuxError::WebpMuxOk {
                        // SAFETY: `get_stderr()` returns a valid `FILE*`, and `error_string(err)`
                        // and `DESCRIPTIONS[idx]` are static NUL-terminated strings matching `%s`.
                        unsafe {
                            fprintf(
                                get_stderr(),
                                c"ERROR (%s): Could not strip the %s.\n".as_ptr(),
                                error_string(err).as_ptr(),
                                DESCRIPTIONS[idx]
                                    .expect("DESCRIPTIONS entry is Some for EXIF/XMP/ICCP")
                                    .as_ptr(),
                            );
                        }
                        ok = 0;
                        break 'err2;
                    }
                } else {
                    // SAFETY: `get_stderr()` returns a valid `FILE*` and the format string has no
                    // conversions.
                    unsafe {
                        fprintf(
                            get_stderr(),
                            c"ERROR: Invalid feature for action 'strip'.\n".as_ptr(),
                        );
                    }
                    ok = 0;
                    break 'err2;
                }
                // SAFETY: `mux` and `config.output` are valid.
                ok = unsafe { write_webp(mux, config.output) };
            }
            ActionType::ActionInfo => {
                // SAFETY: `config.input` was validated to be non-null for `ActionInfo`.
                ok = unsafe { create_mux(config.input, &mut mux) };
                if ok == 0 {
                    break 'err2;
                }
                // SAFETY: `mux` was created by `create_mux`.
                ok = if unsafe { display_info(mux) } == WebPMuxError::WebpMuxOk { 1 } else { 0 };
            }
            _ => {
                debug_assert!(false, "Invalid action: {:?}", config.action_type);
            }
        }
    }

    // SAFETY: `mux` is either null or a valid `WebPMux` created by `create_mux` or `webp_mux_new`.
    unsafe {
        WebPMuxDelete(mux);
    }
    ok
}

//------------------------------------------------------------------------------
// Main.

/// Entry point matching C `main(int argc, const char* argv[])`.
/// Returns `EXIT_SUCCESS` on success, `EXIT_FAILURE` on failure.
///
/// # Safety
///
/// `argv` must point to at least `argc` valid null-terminated C strings.
pub unsafe fn webpmux_main(argc: c_int, argv: *const *const c_char) -> c_int {
    let mut config = Config::default();
    let (sub_argc, sub_argv) = if argc > 0 && !argv.is_null() {
        // SAFETY: `argc > 0` and `argv` is non-null, so advancing by 1 stays within the `argv`
        // allocation of `argc` elements.
        (argc - 1, unsafe { argv.add(1) })
    } else {
        (0, argv)
    };

    // SAFETY: `sub_argv` points to `sub_argc` valid C strings per the caller's contract.
    let status = unsafe { initialize_config(sub_argc, sub_argv, &mut config, null()) };
    let ret = match status {
        InitStatus::ExitSuccess => EXIT_SUCCESS,
        InitStatus::Ok => {
            // SAFETY: `config` was initialized and validated by `initialize_config`.
            let ok = unsafe { process(&config) };
            if ok != 0 {
                EXIT_SUCCESS
            } else {
                EXIT_FAILURE
            }
        }
        InitStatus::Err => {
            print_help();
            EXIT_FAILURE
        }
    };
    // SAFETY: `config` was initialized by `initialize_config` and has not yet been freed.
    unsafe {
        delete_config(&mut config);
    }
    let _ = io::stdout().flush();
    // SAFETY: `get_stdout()` and `get_stderr()` return valid process-wide `FILE*` streams.
    unsafe {
        fflush(get_stdout());
        fflush(get_stderr());
    }
    ret
}

// ==== RUST PORT ====

#[cfg(test)]
thread_local! {
    static TEST_STDOUT: RefCell<Option<Vec<u8>>> = const { RefCell::new(None) };
}

fn write_stdout(args: std::fmt::Arguments<'_>) {
    #[cfg(test)]
    {
        let captured = TEST_STDOUT.with(|cell| {
            if let Some(buf) = cell.borrow_mut().as_mut() {
                let _ = buf.write_fmt(args);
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

// TODO(b/425837989): Deduplicate stdio and CLI helpers into example_utils_rs.
/// Converts an OS command-line argument into a `CString` for C `argv` interop.
pub fn os_str_to_cstring(arg: &OsStr) -> CString {
    #[cfg(unix)]
    let bytes = arg.as_bytes().to_vec();
    #[cfg(not(unix))]
    let bytes = arg.to_string_lossy().into_owned().into_bytes();
    CString::new(bytes).expect("command-line argument contained interior NUL byte")
}

// Allowed because examples/webpmux.rs is compiled both as the :webpmux_rs_no_prefix library crate
// and as the :webpmux binary crate.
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
    let c_args: Vec<CString> =
        std::env::args_os().map(|arg| os_str_to_cstring(arg.as_os_str())).collect();
    let mut c_ptrs: Vec<*const c_char> = c_args.iter().map(|s| s.as_ptr()).collect();
    c_ptrs.push(null());
    let argc = (c_ptrs.len() - 1) as c_int;
    // SAFETY: `c_ptrs` points to `argc` valid null-terminated C strings backed by `c_args`,
    // followed by a trailing null pointer. `c_args` outlives `webpmux_main`.
    let ret = unsafe { webpmux_main(argc, c_ptrs.as_ptr()) };
    std::process::ExitCode::from(ret as u8)
}

//------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_version_and_help() {
        let (code, version_out) = run_webpmux_stdout(&["webpmux", "-version"]);
        expect_eq!(code, EXIT_SUCCESS);
        let v = WebPGetMuxVersion();
        expect_eq!(
            String::from_utf8_lossy(&version_out),
            format!("{}.{}.{}\n", (v >> 16) & 0xff, (v >> 8) & 0xff, v & 0xff)
        );

        let (code_h, help_h) = run_webpmux_stdout(&["webpmux", "-h"]);
        let (code_help, help_long) = run_webpmux_stdout(&["webpmux", "-help"]);
        expect_eq!(code_h, EXIT_SUCCESS);
        expect_eq!(code_help, EXIT_SUCCESS);
        expect_eq!(help_h, help_long);
        expect_true!(String::from_utf8_lossy(&help_h)
            .contains("Usage: webpmux -get GET_OPTIONS INPUT -o OUTPUT"));
    }

    // Test Utilities

    fn run_webpmux(args: &[&str]) -> c_int {
        let c_args: Vec<CString> = args
            .iter()
            .map(|s| CString::new(*s).expect("test argument contained interior NUL byte"))
            .collect();
        let mut c_ptrs: Vec<*const c_char> = c_args.iter().map(|s| s.as_ptr()).collect();
        c_ptrs.push(null());
        let argc = (c_ptrs.len() - 1) as c_int;
        // SAFETY: `c_ptrs` points to `argc` valid null-terminated C strings backed by `c_args`,
        // followed by a trailing null pointer. `c_args` outlives `webpmux_main`.
        unsafe { webpmux_main(argc, c_ptrs.as_ptr()) }
    }

    fn run_webpmux_stdout(args: &[&str]) -> (c_int, Vec<u8>) {
        TEST_STDOUT.with(|cell| *cell.borrow_mut() = Some(Vec::new()));
        let code = run_webpmux(args);
        let out = TEST_STDOUT.with(|cell| cell.borrow_mut().take().unwrap_or_default());
        (code, out)
    }
}
