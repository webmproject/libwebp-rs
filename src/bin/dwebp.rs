// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Command-line tool for decoding a WebP image.

#![deny(rust_2024_compatibility)]
#![allow(dead_code, unused_imports)]

mod r#impl;
pub(crate) use r#impl::*;

use crate::example_format_decode::image_enc::{WebPOutputFileFormat, WebPSaveImage};
use crate::example_format_decode::webpdec::{DecodeWebP, DecodeWebPIncremental, LoadWebP, PrintWebPError};
#[cfg(target_os = "windows")]
use crate::example_utils_rs::cstr_to_wide_nul;
use crate::example_utils_rs::stopwatch::Stopwatch;
use crate::example_utils_rs::{
    c_argv_to_cstrs, collect_os_args_cstrings, eprint_bytes, ex_util_get_int, flush_stdio,
    os_str_to_cstring as try_os_str_to_cstring, write_stdout_fmt,
};
use libc::{c_char, c_int, c_void, size_t, EXIT_FAILURE, EXIT_SUCCESS};
#[cfg(test)]
use std::cell::RefCell;
use std::ffi::{CStr, CString, OsStr};
use std::io::{self, Write};
use std::mem::MaybeUninit;
use std::ptr;
use webp_rs::dsp::replace_vp8_cpu_info;
#[cfg(test)]
use webp_rs::dsp::{get_vp8_cpu_info, CPUFeature, VP8CPUInfo};
use webp_rs::webp::decode::{
    webp_init_decoder_config, webp_is_alpha_mode, VP8StatusCode, WebPDecBuffer, WebPDecoderConfig,
    WebPFreeDecBuffer, WebPGetDecoderVersion, WebPRGBABuffer, WebPYUVABuffer, WebpCspMode,
};
use webp_rs::webp::types::{WebPFree, WebPMalloc};

const FORMAT_TYPE: [&str; 3] = ["unspecified", "lossy", "lossless"];

/// # Safety
///
/// `buffer` must have been populated by `DecodeWebP` or `DecodeWebPIncremental` and not modified
/// since.
unsafe fn save_output(
    buffer: &WebPDecBuffer,
    format: WebPOutputFileFormat,
    out_file: &CStr,
    verbose: bool,
    quiet: bool,
) -> bool {
    let use_stdout = out_file == c"-";
    let mut stop_watch = Stopwatch::default();

    if verbose {
        stop_watch.reset();
    }

    #[cfg(target_os = "windows")]
    let out_file_wide = cstr_to_wide_nul(out_file);
    #[cfg(target_os = "windows")]
    let out_file_platform: *const c_char = out_file_wide.as_ptr().cast::<c_char>();
    #[cfg(not(target_os = "windows"))]
    let out_file_platform: *const c_char = out_file.as_ptr();

    // SAFETY: Caller guarantees `buffer` is a valid initialized `WebPDecBuffer` populated by
    // `DecodeWebP` / `DecodeWebPIncremental`, and `out_file_platform` points to a valid
    // NUL-terminated platform string (`W_CHAR*`).
    let ok = unsafe { WebPSaveImage(buffer, format, out_file_platform) } != 0;

    if ok {
        if !quiet {
            if use_stdout {
                let _ = writeln!(io::stderr(), "Saved to stdout");
            } else {
                eprint_bytes("Saved file ", out_file.to_bytes(), "\n");
            }
        }
        if verbose {
            let write_time = stop_watch.read_and_reset();
            let _ = writeln!(io::stderr(), "Time to write output: {write_time:.3}s");
        }
    } else if use_stdout {
        let _ = writeln!(io::stderr(), "Error writing to stdout !!");
    } else {
        eprint_bytes("Error writing file ", out_file.to_bytes(), " !!\n");
    }
    ok
}

fn print_help() {
    write_stdout(format_args!(
        "{}",
        concat!(
            "Usage: dwebp in_file [options] [-o out_file]\n\n",
            "Decodes the WebP image file to PNG format [Default].\n",
            "Note: Animated WebP files are not supported.\n\n",
            "Use following options to convert into alternate image formats:\n",
            "  -pam ......... save the raw RGBA samples as a color PAM\n",
            "  -ppm ......... save the raw RGB samples as a color PPM\n",
            "  -bmp ......... save as uncompressed BMP format\n",
            "  -tiff ........ save as uncompressed TIFF format\n",
            "  -pgm ......... save the raw YUV samples as a grayscale PGM\n",
            "                 file with IMC4 layout\n",
            "  -yuv ......... save the raw YUV samples in flat layout\n",
            "\n",
            " Other options are:\n",
            "  -version ..... print version number and exit\n",
            "  -nofancy ..... don't use the fancy YUV420 upscaler\n",
            "  -nofilter .... disable in-loop filtering\n",
            "  -nodither .... disable dithering\n",
            "  -dither <d> .. dithering strength (in 0..100)\n",
            "  -alpha_dither  use alpha-plane dithering if needed\n",
            "  -mt .......... use multi-threading\n",
            "  -crop <x> <y> <w> <h> ... crop output with the given rectangle\n",
            "  -resize <w> <h> ......... resize output (*after* any cropping)\n",
            "  -flip ........ flip the output vertically\n",
            "  -alpha ....... only save the alpha plane\n",
            "  -incremental . use incremental decoding (useful for tests)\n",
            "  -h ........... this help message\n",
            "  -v ........... verbose (e.g. print encoding/decoding times)\n",
            "  -quiet ....... quiet mode, don't print anything\n",
            "  -noasm ....... disable all assembly optimizations\n",
        )
    ));
}

fn allocate_external_buffer(
    config: &mut WebPDecoderConfig,
    format: WebPOutputFileFormat,
    use_external_memory: c_int,
) -> *mut u8 {
    let output_buffer = &mut config.output;
    let (w, h) = if config.options.use_scaling != 0 {
        (config.options.scaled_width, config.options.scaled_height)
    } else if config.options.use_cropping != 0 {
        (config.options.crop_width, config.options.crop_height)
    } else {
        (config.input.width, config.input.height)
    };
    let rgb_bpp = match format {
        WebPOutputFileFormat::RGB | WebPOutputFileFormat::BGR => Some(3u32),
        WebPOutputFileFormat::RGBA_4444
        | WebPOutputFileFormat::rgbA_4444
        | WebPOutputFileFormat::RGB_565 => Some(2u32),
        WebPOutputFileFormat::RGBA
        | WebPOutputFileFormat::BGRA
        | WebPOutputFileFormat::ARGB
        | WebPOutputFileFormat::rgbA
        | WebPOutputFileFormat::bgrA
        | WebPOutputFileFormat::Argb => Some(4u32),
        _ => None,
    };
    let external_buffer: *mut u8;
    if let Some(bpp) = rgb_bpp {
        let stride = bpp.wrapping_mul(w as u32).wrapping_add(7); // <- just for exercising
        let size = stride.wrapping_mul(h as u32) as usize;
        external_buffer = WebPMalloc(size).cast::<u8>();
        if external_buffer.is_null() {
            return ptr::null_mut();
        }
        output_buffer.u.rgba =
            WebPRGBABuffer { rgba: external_buffer, stride: stride as c_int, size };
    } else {
        // YUV and YUVA
        debug_assert!(
            matches!(format, WebPOutputFileFormat::YUV | WebPOutputFileFormat::YUVA),
            "unexpected external buffer format: {format:?}"
        );
        let has_alpha = webp_is_alpha_mode(output_buffer.colorspace);
        let stride = (w as u32).wrapping_add(3);
        let uv_stride = (w.wrapping_add(1) / 2).wrapping_add(13) as u32;
        let y_size = stride.wrapping_mul(h as u32);
        let a_size = if has_alpha { y_size } else { 0 };
        let uv_size = uv_stride.wrapping_mul((h as u32).wrapping_add(1)) / 2;
        let total_size = (stride as usize)
            .wrapping_mul(h as usize)
            .wrapping_mul(if has_alpha { 2 } else { 1 })
            .wrapping_add(
                2usize.wrapping_mul(uv_stride as usize).wrapping_mul(h.wrapping_add(1) as usize)
                    / 2,
            );
        if u64::from(y_size) + u64::from(a_size) + u64::from(uv_size) * 2 > total_size as u64 {
            return ptr::null_mut();
        }
        external_buffer = WebPMalloc(total_size).cast::<u8>();
        if external_buffer.is_null() {
            return ptr::null_mut();
        }
        let y_size_usize = y_size as usize;
        let a_size_usize = a_size as usize;
        let uv_size_usize = uv_size as usize;
        let mut tmp = external_buffer;
        let y_ptr = tmp;
        tmp = tmp.wrapping_add(y_size_usize);
        let (a_ptr, a_stride) = if has_alpha {
            let p = tmp;
            tmp = tmp.wrapping_add(a_size_usize);
            (p, stride as c_int)
        } else {
            (ptr::null_mut(), 0)
        };
        let u_ptr = tmp;
        tmp = tmp.wrapping_add(uv_size_usize);
        let v_ptr = tmp;
        tmp = tmp.wrapping_add(uv_size_usize);
        debug_assert!(tmp <= external_buffer.wrapping_add(total_size));
        output_buffer.u.yuva = WebPYUVABuffer {
            y: y_ptr,
            u: u_ptr,
            v: v_ptr,
            a: a_ptr,
            y_stride: stride as c_int,
            u_stride: uv_stride as c_int,
            v_stride: uv_stride as c_int,
            a_stride,
            y_size: y_size_usize,
            u_size: uv_size_usize,
            v_size: uv_size_usize,
            a_size: a_size_usize,
        };
    }
    output_buffer.is_external_memory = use_external_memory;
    external_buffer
}

fn parse_int_arg(arg: &CStr, parse_error: &mut c_int) -> c_int {
    ex_util_get_int(Some(arg), 0, Some(parse_error))
}

fn log_decode_summary(in_file: &CStr, config: &WebPDecoderConfig, saving: bool) {
    let alpha_suffix = if config.input.has_alpha != 0 { " (with alpha)" } else { "" };
    let fmt_idx = config.input.format as usize;
    debug_assert!(fmt_idx < FORMAT_TYPE.len());
    let fmt_name = FORMAT_TYPE.get(fmt_idx).copied().unwrap_or("unspecified");
    let mut err = io::stderr().lock();
    let _ = err.write_all(if saving { b"Decoded " } else { b"File " });
    let _ = err.write_all(in_file.to_bytes());
    if saving {
        let _ = writeln!(
            err,
            ". Dimensions: {} x {} {alpha_suffix}. Format: {fmt_name}. Now saving...",
            config.output.width, config.output.height,
        );
    } else {
        let _ = writeln!(
            err,
            " can be decoded (dimensions: {} x {} {alpha_suffix}. Format: {fmt_name}).",
            config.output.width, config.output.height,
        );
        let _ = writeln!(err, "Nothing written; use -o flag to save the result as e.g. PNG.");
    }
}

/// Entry point matching `dwebp`'s `main(int argc, const char* argv[])`.
/// Returns `EXIT_SUCCESS` on success, `EXIT_FAILURE` on failure (including when `argc < 0`,
/// `argv` is null or unaligned while `argc > 0`, `argc` exceeds
/// `isize::MAX / size_of::<*const c_char>()`, or any element in `argv[..argc]` is null).
///
/// # Safety
///
/// * When `argc > 0` and `argv` is non-null and aligned for `*const c_char`, `argv` must point
///   to `argc` consecutive initialized pointers within a single live allocation of size
///   `<= isize::MAX` bytes, and each non-null element must point to a NUL-terminated C string
///   within a single live allocation of size `<= isize::MAX` bytes; all must remain valid for reads
///   and unmodified for the duration of this call.
/// * If `-noasm` is passed in `argv`, `dwebp_main` sets `VP8GetCPUInfo` to `None` and leaves it
///   as `None` after returning. Callers must ensure external synchronization such that no other
///   threads call `dwebp_main`, perform non-atomic accesses to `VP8GetCPUInfo`, execute DSP
///   initialization (`*Init()`), or call through global `static mut` DSP function-pointer tables
///   for the duration of this call and until `VP8GetCPUInfo` is restored (if desired) and any
///   subsequent DSP re-initialization completes.
pub unsafe fn dwebp_main(argc: c_int, argv: *mut *const c_char) -> c_int {
    if argc > 0 && !argv.is_null() && !argv.is_aligned() {
        let _ = writeln!(io::stderr(), "Invalid command-line arguments!");
        return EXIT_FAILURE;
    }
    // SAFETY: When `argc > 0` and `argv` is non-null, `argv.is_aligned()` was checked above, so the
    // caller guarantees `argv` and each non-null element up to `argc` satisfy `c_argv_to_cstrs`'s
    // `# Safety` contract for the duration of this call.
    let Some(args) = (unsafe { c_argv_to_cstrs(argc, argv.cast_const()) }) else {
        let _ = writeln!(io::stderr(), "Invalid command-line arguments!");
        return EXIT_FAILURE;
    };
    // SAFETY: Caller upholds the `-noasm` external-synchronization precondition of `dwebp_args`.
    unsafe { dwebp_args(&args) }
}

/// Runs `dwebp` on pre-validated `&CStr` CLI arguments (`args[0]` is the program name).
///
/// # Safety
///
/// If `-noasm` is passed in `args`, `dwebp_args` sets `VP8GetCPUInfo` to `None` and leaves it as
/// `None` after returning. Callers must ensure external synchronization such that no other threads
/// call `dwebp_args` / `dwebp_main`, perform non-atomic accesses to `VP8GetCPUInfo`, execute DSP
/// initialization (`*Init()`), or call through global `static mut` DSP function-pointer tables for
/// the duration of this call and until `VP8GetCPUInfo` is restored (if desired) and any subsequent
/// DSP re-initialization completes.
unsafe fn dwebp_args(args: &[&CStr]) -> c_int {
    let mut in_file: Option<&CStr> = None;
    let mut out_file: Option<&CStr> = None;

    let mut config_uninit = MaybeUninit::<WebPDecoderConfig>::zeroed();
    if webp_init_decoder_config(config_uninit.as_mut_ptr()) == 0 {
        let _ = writeln!(io::stderr(), "Library version mismatch!");
        return EXIT_FAILURE;
    }
    // SAFETY: `webp_init_decoder_config` succeeded and initialized `config_uninit`.
    let mut res = DecodeResources {
        config: unsafe { config_uninit.assume_init() },
        external_buffer: ptr::null_mut(),
        data: ptr::null(),
    };

    let mut format = WebPOutputFileFormat::PNG;
    let mut use_external_memory: c_int = 0;
    let mut incremental = false;
    let mut verbose = false;
    let mut quiet = false;

    let mut c = 1;
    while let Some(&arg) = args.get(c) {
        let mut parse_error: c_int = 0;
        let rest = &args[c + 1..];

        match arg.to_bytes() {
            b"-h" | b"-help" => {
                print_help();
                return EXIT_SUCCESS;
            }
            b"-o" if let Some(&val) = rest.first() => {
                c += 1;
                out_file = Some(val);
            }
            b"-alpha" => {
                format = WebPOutputFileFormat::ALPHA_PLANE_ONLY;
            }
            b"-nofancy" => {
                res.config.options.no_fancy_upsampling = 1;
            }
            b"-nofilter" => {
                res.config.options.bypass_filtering = 1;
            }
            b"-pam" => {
                format = WebPOutputFileFormat::PAM;
            }
            b"-ppm" => {
                format = WebPOutputFileFormat::PPM;
            }
            b"-bmp" => {
                format = WebPOutputFileFormat::BMP;
            }
            b"-tiff" => {
                format = WebPOutputFileFormat::TIFF;
            }
            b"-quiet" => {
                quiet = true;
            }
            b"-version" => {
                // SAFETY: `WebPGetDecoderVersion` takes no parameters and has no preconditions.
                let version = unsafe { WebPGetDecoderVersion() };
                write_stdout(format_args!(
                    "{}.{}.{}\n",
                    (version >> 16) & 0xff,
                    (version >> 8) & 0xff,
                    version & 0xff
                ));
                return EXIT_SUCCESS;
            }
            b"-pgm" => {
                format = WebPOutputFileFormat::PGM;
            }
            b"-yuv" => {
                format = WebPOutputFileFormat::RAW_YUV;
            }
            b"-pixel_format" if let Some(&fmt) = rest.first() => {
                c += 1;
                match fmt.to_bytes() {
                    b"RGB" => format = WebPOutputFileFormat::RGB,
                    b"RGBA" => format = WebPOutputFileFormat::RGBA,
                    b"BGR" => format = WebPOutputFileFormat::BGR,
                    b"BGRA" => format = WebPOutputFileFormat::BGRA,
                    b"ARGB" => format = WebPOutputFileFormat::ARGB,
                    b"RGBA_4444" => format = WebPOutputFileFormat::RGBA_4444,
                    b"RGB_565" => format = WebPOutputFileFormat::RGB_565,
                    b"rgbA" => format = WebPOutputFileFormat::rgbA,
                    b"bgrA" => format = WebPOutputFileFormat::bgrA,
                    b"Argb" => format = WebPOutputFileFormat::Argb,
                    b"rgbA_4444" => format = WebPOutputFileFormat::rgbA_4444,
                    b"YUV" => format = WebPOutputFileFormat::YUV,
                    b"YUVA" => format = WebPOutputFileFormat::YUVA,
                    _ => {
                        eprint_bytes("Can't parse pixel_format ", fmt.to_bytes(), "\n");
                        parse_error = 1;
                    }
                }
            }
            b"-external_memory" if let Some(&val) = rest.first() => {
                c += 1;
                use_external_memory = parse_int_arg(val, &mut parse_error);
                if !(0..=2).contains(&use_external_memory) {
                    parse_error = 1;
                }
                if parse_error != 0 {
                    eprint_bytes("Can't parse 'external_memory' value ", val.to_bytes(), "\n");
                }
            }
            b"-mt" => {
                res.config.options.use_threads = 1;
            }
            b"-alpha_dither" => {
                res.config.options.alpha_dithering_strength = 100;
            }
            b"-nodither" => {
                res.config.options.dithering_strength = 0;
            }
            b"-dither" if let Some(&val) = rest.first() => {
                c += 1;
                res.config.options.dithering_strength = parse_int_arg(val, &mut parse_error);
            }
            b"-crop" if let [x, y, w, h, ..] = rest => {
                res.config.options.use_cropping = 1;
                res.config.options.crop_left = parse_int_arg(x, &mut parse_error);
                res.config.options.crop_top = parse_int_arg(y, &mut parse_error);
                res.config.options.crop_width = parse_int_arg(w, &mut parse_error);
                res.config.options.crop_height = parse_int_arg(h, &mut parse_error);
                c += 4;
            }
            b"-scale" | b"-resize" if let [w, h, ..] = rest => {
                // '-scale' is left for compatibility
                res.config.options.use_scaling = 1;
                res.config.options.scaled_width = parse_int_arg(w, &mut parse_error);
                res.config.options.scaled_height = parse_int_arg(h, &mut parse_error);
                c += 2;
            }
            b"-flip" => {
                res.config.options.flip = 1;
            }
            b"-v" => {
                verbose = true;
            }
            b"-noasm" => {
                // SAFETY: By this function's `# Safety` precondition when `-noasm` is passed, no
                // non-atomic `VP8GetCPUInfo` accesses, DSP initializations (`*Init()`), or calls
                // through global `static mut` DSP tables occur without external synchronization for
                // the duration of this call and after return until `VP8GetCPUInfo` is restored (if
                // desired) and any subsequent DSP re-initialization completes; `None` disables SIMD
                // feature reporting without installing a callback.
                unsafe {
                    replace_vp8_cpu_info(None);
                }
            }
            b"-incremental" => {
                incremental = true;
            }
            b"--" => {
                if let Some(&file) = rest.first() {
                    in_file = Some(file);
                }
                break;
            }
            opt if opt.starts_with(b"-") => {
                eprint_bytes("Unknown option '", opt, "'\n");
                print_help();
                return EXIT_FAILURE;
            }
            _ => {
                in_file = Some(arg);
            }
        }

        if parse_error != 0 {
            print_help();
            return EXIT_FAILURE;
        }
        c += 1;
    }

    let Some(in_file) = in_file else {
        let _ = writeln!(io::stderr(), "missing input file!!");
        print_help();
        return EXIT_FAILURE;
    };

    if quiet {
        verbose = false;
    }

    let mut data_size: size_t = 0;
    #[cfg(target_os = "windows")]
    let in_file_wide = cstr_to_wide_nul(in_file);
    #[cfg(target_os = "windows")]
    let in_file_platform: *const c_char = in_file_wide.as_ptr().cast::<c_char>();
    #[cfg(not(target_os = "windows"))]
    let in_file_platform: *const c_char = in_file.as_ptr();
    // SAFETY: `in_file_platform` is a valid NUL-terminated platform string (`W_CHAR*`), and
    // out-pointers reference valid stack/struct storage.
    if unsafe {
        LoadWebP(in_file_platform, &raw mut res.data, &raw mut data_size, &raw mut res.config.input)
    } == 0
    {
        return EXIT_FAILURE;
    }

    let has_alpha = res.config.input.has_alpha != 0;
    let rgb_default = if has_alpha { WebpCspMode::MODE_RGBA } else { WebpCspMode::MODE_RGB };
    let bgr_default = if has_alpha { WebpCspMode::MODE_BGRA } else { WebpCspMode::MODE_BGR };
    res.config.output.colorspace = match format {
        WebPOutputFileFormat::PNG => {
            if cfg!(feature = "have_wincodec") {
                bgr_default
            } else {
                rgb_default
            }
        }
        WebPOutputFileFormat::PAM => WebpCspMode::MODE_RGBA,
        WebPOutputFileFormat::PPM => WebpCspMode::MODE_RGB, // drops alpha for PPM
        WebPOutputFileFormat::BMP => bgr_default,
        WebPOutputFileFormat::TIFF => rgb_default,
        WebPOutputFileFormat::PGM | WebPOutputFileFormat::RAW_YUV => {
            if has_alpha {
                WebpCspMode::MODE_YUVA
            } else {
                WebpCspMode::MODE_YUV
            }
        }
        WebPOutputFileFormat::ALPHA_PLANE_ONLY | WebPOutputFileFormat::YUVA => {
            WebpCspMode::MODE_YUVA
        }
        // forced modes:
        WebPOutputFileFormat::RGB => WebpCspMode::MODE_RGB,
        WebPOutputFileFormat::RGBA => WebpCspMode::MODE_RGBA,
        WebPOutputFileFormat::BGR => WebpCspMode::MODE_BGR,
        WebPOutputFileFormat::BGRA => WebpCspMode::MODE_BGRA,
        WebPOutputFileFormat::ARGB => WebpCspMode::MODE_ARGB,
        WebPOutputFileFormat::RGBA_4444 => WebpCspMode::MODE_RGBA_4444,
        WebPOutputFileFormat::RGB_565 => WebpCspMode::MODE_RGB_565,
        WebPOutputFileFormat::rgbA => WebpCspMode::MODE_rgbA,
        WebPOutputFileFormat::bgrA => WebpCspMode::MODE_bgrA,
        WebPOutputFileFormat::Argb => WebpCspMode::MODE_Argb,
        WebPOutputFileFormat::rgbA_4444 => WebpCspMode::MODE_rgbA_4444,
        WebPOutputFileFormat::YUV => WebpCspMode::MODE_YUV,
    };

    if use_external_memory > 0 && (format as u32) >= (WebPOutputFileFormat::RGB as u32) {
        res.external_buffer =
            allocate_external_buffer(&mut res.config, format, use_external_memory);
        if res.external_buffer.is_null() {
            return EXIT_FAILURE;
        }
    }

    let mut stop_watch = Stopwatch::default();
    if verbose {
        stop_watch.reset();
    }
    // SAFETY: `res.data` points to `data_size` bytes loaded by `LoadWebP`, and `res.config` is a
    // valid initialized `WebPDecoderConfig`.
    let status = unsafe {
        if incremental {
            DecodeWebPIncremental(res.data, data_size, &raw mut res.config)
        } else {
            DecodeWebP(res.data, data_size, &raw mut res.config)
        }
    };
    if verbose {
        let decode_time = stop_watch.read_and_reset();
        let _ = writeln!(io::stderr(), "Time to decode picture: {decode_time:.3}s");
    }

    if status != VP8StatusCode::Vp8StatusOk {
        // SAFETY: `in_file_platform` is a valid NUL-terminated platform path
        // string (`W_CHAR*`, backed by `in_file_wide` on Windows or `in_file`
        // elsewhere) within a single live allocation of at most `isize::MAX`
        // bytes, valid for reads and unmutated for this call.
        unsafe {
            PrintWebPError(in_file_platform, status as c_int);
        }
        return EXIT_FAILURE;
    }

    if !quiet {
        log_decode_summary(in_file, &res.config, out_file.is_some());
    }
    if let Some(out_cstr) = out_file {
        // SAFETY: `res.config.output` was populated by `DecodeWebP` / `DecodeWebPIncremental` and
        // not modified since.
        if !unsafe { save_output(&res.config.output, format, out_cstr, verbose, quiet) } {
            return EXIT_FAILURE;
        }
    }

    EXIT_SUCCESS
}

// Allowed because examples/dwebp.rs is compiled both as the :dwebp_rs_no_prefix library crate and
// as the :dwebp binary crate.
#[allow(dead_code)]
fn main() {
    #[cfg(unix)]
    // SAFETY: `signal` with `SIG_DFL` installs no signal-handler function pointer and has no
    // memory-safety preconditions; called at the start of `main` before any threads are spawned.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    let ret = {
        let cstrings = collect_os_args_cstrings()
            .expect("command-line argument must not contain interior NUL");
        let args: Vec<&CStr> = cstrings.iter().map(CString::as_c_str).collect();
        // SAFETY: `main` invokes `dwebp_args` on a single thread before any worker threads are
        // spawned, so `-noasm` cannot race with concurrent DSP initialization or `VP8GetCPUInfo`
        // reads.
        unsafe { dwebp_args(&args) }
    };
    flush_stdio();
    std::process::exit(ret);
}

//------------------------------------------------------------------------------

// ==== RUST PORT ====

struct DecodeResources {
    config: WebPDecoderConfig,
    external_buffer: *mut u8,
    data: *const u8,
}

impl Drop for DecodeResources {
    fn drop(&mut self) {
        // SAFETY: `self.config.output` was initialized by `webp_init_decoder_config` (and
        // populated by `DecodeWebP` / `DecodeWebPIncremental` if decoding ran), with any internal
        // `private_memory` owned exclusively by `self.config.output` and unused after drop.
        unsafe {
            WebPFreeDecBuffer(&raw mut self.config.output);
        }
        WebPFree(self.external_buffer.cast::<c_void>());
        WebPFree(self.data.cast_mut().cast::<c_void>());
    }
}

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
    write_stdout_fmt(args);
}

/// Converts a command-line [`OsStr`] argument into a NUL-terminated [`CString`].
pub fn os_str_to_cstring(s: &OsStr) -> CString {
    try_os_str_to_cstring(s).expect("command-line argument must not contain interior NUL")
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::ffi::CString;
    use std::sync::{Mutex, MutexGuard};

    #[gtest]
    fn version_and_help_flags_succeed() {
        let (ver_code, ver_out) = run_dwebp_stdout(&["dwebp", "-version"]);
        expect_eq!(ver_code, EXIT_SUCCESS);
        // SAFETY: `WebPGetDecoderVersion` takes no parameters and has no preconditions.
        let v = unsafe { WebPGetDecoderVersion() };
        expect_eq!(
            String::from_utf8_lossy(&ver_out),
            format!("{}.{}.{}\n", (v >> 16) & 0xff, (v >> 8) & 0xff, v & 0xff)
        );

        let (h_code, h_out) = run_dwebp_stdout(&["dwebp", "-h"]);
        let (help_code, help_out) = run_dwebp_stdout(&["dwebp", "-help"]);
        expect_eq!(h_code, EXIT_SUCCESS);
        expect_eq!(help_code, EXIT_SUCCESS);
        expect_eq!(h_out, help_out);
        expect_true!(String::from_utf8_lossy(&h_out)
            .contains("Usage: dwebp in_file [options] [-o out_file]"));
    }

    #[cfg(panic = "unwind")]
    #[gtest]
    fn restore_vp8_cpu_info_restores_on_unwind() -> Result<()> {
        extern "C" fn dummy_cpu_info(_: CPUFeature) -> c_int {
            0
        }

        // Hold `DWEBP_MAIN_LOCK` across the scoped thread's panic so the lock stays held until
        // after `RestoreVp8CpuInfo` drops and the post-unwind assertion runs.
        let lock = DWEBP_MAIN_LOCK.lock().expect("DWEBP_MAIN_LOCK poisoned");
        let saved = get_vp8_cpu_info();
        let res = std::thread::scope(|s| {
            s.spawn(|| {
                let _restore = RestoreVp8CpuInfo::new(&lock);
                // SAFETY: `DWEBP_MAIN_LOCK` is held across this scoped thread until after
                // `join()`, so no concurrent `VP8GetCPUInfo` accesses or DSP
                // initialization/execution run, and `dummy_cpu_info` always returns 0 without
                // mutating global state.
                unsafe {
                    replace_vp8_cpu_info(Some(dummy_cpu_info));
                }
                if get_vp8_cpu_info().map(|f| f as usize)
                    != Some(dummy_cpu_info as *const () as usize)
                {
                    panic!("VP8GetCPUInfo was not updated to dummy_cpu_info");
                }
                panic!("simulated panic during dwebp");
            })
            .join()
        });
        let panic_err = res.err().or_fail()?;
        expect_eq!(panic_err.downcast_ref::<&str>().copied(), Some("simulated panic during dwebp"));
        expect_eq!(get_vp8_cpu_info().map(|f| f as usize), saved.map(|f| f as usize));
        drop(lock);
        Ok(())
    }

    // Test Utilities

    // A panic in `dwebp_main` poisons the lock, so that later tests fail instead of running with
    // the global left cleared.
    static DWEBP_MAIN_LOCK: Mutex<()> = Mutex::new(());

    struct RestoreVp8CpuInfo<'a> {
        // Safety invariant: `saved` was read via `get_vp8_cpu_info()` while `_lock` was held.
        saved: VP8CPUInfo,
        _lock: &'a MutexGuard<'static, ()>,
    }

    impl<'a> RestoreVp8CpuInfo<'a> {
        fn new(lock: &'a MutexGuard<'static, ()>) -> Self {
            Self { saved: get_vp8_cpu_info(), _lock: lock }
        }
    }

    impl Drop for RestoreVp8CpuInfo<'_> {
        fn drop(&mut self) {
            // SAFETY: `self._lock` (`DWEBP_MAIN_LOCK`) remains held until after `drop` returns,
            // serializing all `dwebp_main`, `VP8GetCPUInfo`, and DSP calls in `mod tests`.
            // `self.saved` was read atomically from `VP8GetCPUInfo` under `self._lock`, so any
            // `Some(f)` accurately reports host CPU features without mutating global state.
            unsafe {
                replace_vp8_cpu_info(self.saved);
            }
        }
    }

    fn run_dwebp(args: &[&str]) -> c_int {
        // `-noasm` makes `dwebp_args` overwrite the global `VP8GetCPUInfo`, which the DSP init of
        // every other call reads. Tests run in parallel, so calls are serialized under
        // `DWEBP_MAIN_LOCK` and `RestoreVp8CpuInfo` restores the saved callback even on unwind.
        let lock = DWEBP_MAIN_LOCK.lock().expect("DWEBP_MAIN_LOCK poisoned");
        let _restore = RestoreVp8CpuInfo::new(&lock);
        let cstrings: Vec<CString> =
            args.iter().map(|s| CString::new(*s).expect("valid CString")).collect();
        let cstrs: Vec<&CStr> = cstrings.iter().map(CString::as_c_str).collect();
        // SAFETY: `lock` holds `DWEBP_MAIN_LOCK` across the call so no other test thread accesses
        // `VP8GetCPUInfo` or runs DSP init concurrently, and `_restore` restores `VP8GetCPUInfo` on
        // return or unwind.
        unsafe { dwebp_args(&cstrs) }
    }

    fn run_dwebp_stdout(args: &[&str]) -> (c_int, Vec<u8>) {
        TEST_STDOUT.with(|cell| *cell.borrow_mut() = Some(Vec::new()));
        let code = run_dwebp(args);
        let out = TEST_STDOUT.with(|cell| cell.borrow_mut().take().unwrap_or_default());
        (code, out)
    }
}
