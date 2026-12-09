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
use crate::example_utils_rs::stopwatch::Stopwatch;
use crate::example_utils_rs::ExUtilGetInt;
use libc::{c_char, c_int, c_void, size_t, EXIT_FAILURE, EXIT_SUCCESS};
#[cfg(test)]
use std::cell::RefCell;
use std::ffi::{CStr, CString, OsStr};
use std::io::{self, Write};
use std::mem::MaybeUninit;
use std::ptr;
use std::slice;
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
/// since, and `out_file` must be a valid NUL-terminated C string.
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
    // SAFETY: `out_file.as_ptr()` is a valid NUL-terminated C string.
    let out_file_wide = unsafe { cstr_to_wide_nul(out_file.as_ptr()) };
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
                let mut err = io::stderr().lock();
                let _ = err.write_all(b"Saved file ");
                let _ = err.write_all(out_file.to_bytes());
                let _ = err.write_all(b"\n");
            }
        }
        if verbose {
            let write_time = stop_watch.read_and_reset();
            let _ = writeln!(io::stderr(), "Time to write output: {write_time:.3}s");
        }
    } else if use_stdout {
        let _ = writeln!(io::stderr(), "Error writing to stdout !!");
    } else {
        let mut err = io::stderr().lock();
        let _ = err.write_all(b"Error writing file ");
        let _ = err.write_all(out_file.to_bytes());
        let _ = err.write_all(b" !!\n");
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
    let mut w = config.input.width;
    let mut h = config.input.height;
    if config.options.use_scaling != 0 {
        w = config.options.scaled_width;
        h = config.options.scaled_height;
    } else if config.options.use_cropping != 0 {
        w = config.options.crop_width;
        h = config.options.crop_height;
    }
    let external_buffer: *mut u8;
    if (format as u32) >= (WebPOutputFileFormat::RGB as u32)
        && (format as u32) <= (WebPOutputFileFormat::rgbA_4444 as u32)
    {
        let bpp: u32 = if matches!(format, WebPOutputFileFormat::RGB | WebPOutputFileFormat::BGR) {
            3
        } else if matches!(
            format,
            WebPOutputFileFormat::RGBA_4444
                | WebPOutputFileFormat::rgbA_4444
                | WebPOutputFileFormat::RGB_565
        ) {
            2
        } else {
            4
        };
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
        // SAFETY: `external_buffer` points to a single allocation of `total_size` bytes, and the
        // guard above ensures `y_size + a_size + 2 * uv_size <= total_size`, so all pointer
        // offsets remain in bounds of that allocation.
        unsafe {
            let mut tmp = external_buffer;
            let y_ptr = tmp;
            tmp = tmp.add(y_size_usize);
            let (a_ptr, a_stride) = if has_alpha {
                let p = tmp;
                tmp = tmp.add(a_size_usize);
                (p, stride as c_int)
            } else {
                (ptr::null_mut(), 0)
            };
            let u_ptr = tmp;
            tmp = tmp.add(uv_size_usize);
            let v_ptr = tmp;
            tmp = tmp.add(uv_size_usize);
            debug_assert!(tmp <= external_buffer.add(total_size));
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
    }
    output_buffer.is_external_memory = use_external_memory;
    external_buffer
}

/// Entry point matching `dwebp`'s `main(int argc, const char* argv[])`.
/// Returns `EXIT_SUCCESS` on success, `EXIT_FAILURE` on failure.
///
/// # Safety
///
/// * If `argc > 0`, `argv` must be non-null and point to `argc` valid pointers to NUL-terminated C
///   strings that remain valid for the duration of this call.
/// * If `-noasm` is passed in `argv`, `dwebp_main` sets `VP8GetCPUInfo` to `None` and leaves it
///   as `None` after returning. Callers must ensure external synchronization such that no other
///   threads call `dwebp_main`, perform non-atomic accesses to `VP8GetCPUInfo`, execute DSP
///   initialization (`*Init()`), or call through global `static mut` DSP function-pointer tables
///   for the duration of this call and until `VP8GetCPUInfo` is restored (if desired) and any
///   subsequent DSP re-initialization completes.
pub unsafe fn dwebp_main(argc: c_int, argv: *mut *const c_char) -> c_int {
    let mut in_file: *const c_char = ptr::null();
    let mut out_file: *const c_char = ptr::null();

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

    let args: &[*const c_char] = if argc > 0 {
        debug_assert!(!argv.is_null());
        // SAFETY: Caller guarantees `argv` is non-null and points to `argc` valid `*const c_char`
        // elements when `argc > 0`.
        unsafe { slice::from_raw_parts(argv.cast_const(), argc as usize) }
    } else {
        &[]
    };

    let mut c = 1;
    while c < args.len() {
        let mut parse_error: c_int = 0;
        let arg_ptr = args[c];
        // SAFETY: Caller guarantees every `args[c]` is a valid NUL-terminated C string.
        let arg = unsafe { CStr::from_ptr(arg_ptr) }.to_bytes();

        match arg {
            b"-h" | b"-help" => {
                print_help();
                return EXIT_SUCCESS;
            }
            b"-o" if c + 1 < args.len() => {
                c += 1;
                out_file = args[c];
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
            b"-pixel_format" if c + 1 < args.len() => {
                c += 1;
                // SAFETY: `args[c]` is a valid NUL-terminated C string.
                let fmt = unsafe { CStr::from_ptr(args[c]) };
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
                        let mut err = io::stderr().lock();
                        let _ = err.write_all(b"Can't parse pixel_format ");
                        let _ = err.write_all(fmt.to_bytes());
                        let _ = err.write_all(b"\n");
                        parse_error = 1;
                    }
                }
            }
            b"-external_memory" if c + 1 < args.len() => {
                c += 1;
                // SAFETY: `args[c]` is a valid NUL-terminated C string.
                use_external_memory = unsafe { ExUtilGetInt(args[c], 0, &raw mut parse_error) };
                if !(0..=2).contains(&use_external_memory) {
                    parse_error = 1;
                }
                if parse_error != 0 {
                    // SAFETY: `args[c]` is a valid NUL-terminated C string.
                    let val_bytes = unsafe { CStr::from_ptr(args[c]) }.to_bytes();
                    let mut err = io::stderr().lock();
                    let _ = err.write_all(b"Can't parse 'external_memory' value ");
                    let _ = err.write_all(val_bytes);
                    let _ = err.write_all(b"\n");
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
            b"-dither" if c + 1 < args.len() => {
                c += 1;
                // SAFETY: `args[c]` is a valid NUL-terminated C string.
                res.config.options.dithering_strength =
                    unsafe { ExUtilGetInt(args[c], 0, &raw mut parse_error) };
            }
            b"-crop" if c + 4 < args.len() => {
                res.config.options.use_cropping = 1;
                // SAFETY: `args[c + 1..=c + 4]` are valid NUL-terminated C strings.
                unsafe {
                    res.config.options.crop_left =
                        ExUtilGetInt(args[c + 1], 0, &raw mut parse_error);
                    res.config.options.crop_top =
                        ExUtilGetInt(args[c + 2], 0, &raw mut parse_error);
                    res.config.options.crop_width =
                        ExUtilGetInt(args[c + 3], 0, &raw mut parse_error);
                    res.config.options.crop_height =
                        ExUtilGetInt(args[c + 4], 0, &raw mut parse_error);
                }
                c += 4;
            }
            b"-scale" | b"-resize" if c + 2 < args.len() => {
                // '-scale' is left for compatibility
                res.config.options.use_scaling = 1;
                // SAFETY: `args[c + 1]` and `args[c + 2]` are valid NUL-terminated C strings.
                unsafe {
                    res.config.options.scaled_width =
                        ExUtilGetInt(args[c + 1], 0, &raw mut parse_error);
                    res.config.options.scaled_height =
                        ExUtilGetInt(args[c + 2], 0, &raw mut parse_error);
                }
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
                if c + 1 < args.len() {
                    in_file = args[c + 1];
                }
                break;
            }
            opt if opt.starts_with(b"-") => {
                let mut err = io::stderr().lock();
                let _ = err.write_all(b"Unknown option '");
                let _ = err.write_all(opt);
                let _ = err.write_all(b"'\n");
                drop(err);
                print_help();
                return EXIT_FAILURE;
            }
            _ => {
                in_file = arg_ptr;
            }
        }

        if parse_error != 0 {
            print_help();
            return EXIT_FAILURE;
        }
        c += 1;
    }

    if in_file.is_null() {
        let _ = writeln!(io::stderr(), "missing input file!!");
        print_help();
        return EXIT_FAILURE;
    }

    if quiet {
        verbose = false;
    }

    let mut data_size: size_t = 0;
    #[cfg(target_os = "windows")]
    // SAFETY: `in_file` is a valid NUL-terminated C string from `argv`.
    let in_file_wide = unsafe { cstr_to_wide_nul(in_file) };
    #[cfg(target_os = "windows")]
    let in_file_platform: *const c_char = in_file_wide.as_ptr().cast::<c_char>();
    #[cfg(not(target_os = "windows"))]
    let in_file_platform: *const c_char = in_file;
    // SAFETY: `in_file_platform` is a valid NUL-terminated platform string (`W_CHAR*`), and
    // out-pointers reference valid stack/struct storage.
    if unsafe {
        LoadWebP(in_file_platform, &raw mut res.data, &raw mut data_size, &raw mut res.config.input)
    } == 0
    {
        return EXIT_FAILURE;
    }

    let has_alpha = res.config.input.has_alpha != 0;
    res.config.output.colorspace = match format {
        WebPOutputFileFormat::PNG => {
            #[cfg(feature = "have_wincodec")]
            {
                if has_alpha {
                    WebpCspMode::MODE_BGRA
                } else {
                    WebpCspMode::MODE_BGR
                }
            }
            #[cfg(not(feature = "have_wincodec"))]
            {
                if has_alpha {
                    WebpCspMode::MODE_RGBA
                } else {
                    WebpCspMode::MODE_RGB
                }
            }
        }
        WebPOutputFileFormat::PAM => WebpCspMode::MODE_RGBA,
        WebPOutputFileFormat::PPM => WebpCspMode::MODE_RGB, // drops alpha for PPM
        WebPOutputFileFormat::BMP => {
            if has_alpha {
                WebpCspMode::MODE_BGRA
            } else {
                WebpCspMode::MODE_BGR
            }
        }
        WebPOutputFileFormat::TIFF => {
            if has_alpha {
                WebpCspMode::MODE_RGBA
            } else {
                WebpCspMode::MODE_RGB
            }
        }
        WebPOutputFileFormat::PGM | WebPOutputFileFormat::RAW_YUV => {
            if has_alpha {
                WebpCspMode::MODE_YUVA
            } else {
                WebpCspMode::MODE_YUV
            }
        }
        WebPOutputFileFormat::ALPHA_PLANE_ONLY => WebpCspMode::MODE_YUVA,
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
        WebPOutputFileFormat::YUVA => WebpCspMode::MODE_YUVA,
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

    let mut ok = status == VP8StatusCode::Vp8StatusOk;
    if !ok {
        // SAFETY: `in_file` is a valid NUL-terminated C string.
        unsafe {
            PrintWebPError(in_file, status as c_int);
        }
        return EXIT_FAILURE;
    }

    if !out_file.is_null() {
        if !quiet {
            // SAFETY: `in_file` is non-null and points to a valid NUL-terminated C string from
            // `argv`.
            let in_bytes = unsafe { CStr::from_ptr(in_file) }.to_bytes();
            let alpha_suffix = if res.config.input.has_alpha != 0 { " (with alpha)" } else { "" };
            let fmt_idx = res.config.input.format as usize;
            debug_assert!(fmt_idx < FORMAT_TYPE.len());
            let fmt_name = FORMAT_TYPE[fmt_idx];
            let mut err = io::stderr().lock();
            let _ = err.write_all(b"Decoded ");
            let _ = err.write_all(in_bytes);
            let _ = writeln!(
                err,
                ". Dimensions: {} x {} {alpha_suffix}. Format: {fmt_name}. Now saving...",
                res.config.output.width, res.config.output.height,
            );
        }
        // SAFETY: `out_file` is non-null and points to a valid NUL-terminated C string from `argv`.
        let out_cstr = unsafe { CStr::from_ptr(out_file) };
        // SAFETY: `res.config.output` was populated by `DecodeWebP` / `DecodeWebPIncremental` and
        // not modified since, and `out_cstr` is a valid NUL-terminated C string.
        ok = unsafe { save_output(&res.config.output, format, out_cstr, verbose, quiet) };
    } else if !quiet {
        // SAFETY: `in_file` is non-null and points to a valid NUL-terminated C string from `argv`.
        let in_bytes = unsafe { CStr::from_ptr(in_file) }.to_bytes();
        let alpha_suffix = if res.config.input.has_alpha != 0 { " (with alpha)" } else { "" };
        let fmt_idx = res.config.input.format as usize;
        debug_assert!(fmt_idx < FORMAT_TYPE.len());
        let fmt_name = FORMAT_TYPE[fmt_idx];
        let mut err = io::stderr().lock();
        let _ = err.write_all(b"File ");
        let _ = err.write_all(in_bytes);
        let _ = writeln!(
            err,
            " can be decoded (dimensions: {} x {} {alpha_suffix}. Format: {fmt_name}).",
            res.config.output.width, res.config.output.height,
        );
        let _ = writeln!(err, "Nothing written; use -o flag to save the result as e.g. PNG.");
    }

    if ok {
        EXIT_SUCCESS
    } else {
        EXIT_FAILURE
    }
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
        let cstrings: Vec<CString> =
            std::env::args_os().map(|arg| os_str_to_cstring(&arg)).collect();
        let mut argv: Vec<*const c_char> = cstrings.iter().map(|s| s.as_ptr()).collect();
        // SAFETY: `argv` contains `cstrings.len()` valid NUL-terminated C string pointers backed
        // by `cstrings`, which outlives `dwebp_main`, and `main` invokes `dwebp_main` on a single
        // thread.
        unsafe { dwebp_main(argv.len() as c_int, argv.as_mut_ptr()) }
    };
    let _ = io::stdout().flush();
    let _ = io::stderr().flush();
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
        // SAFETY: `self.config` was initialized by `webp_init_decoder_config`, and
        // `self.external_buffer` / `self.data` are either null or allocated via `WebPMalloc` /
        // `LoadWebP`.
        unsafe {
            WebPFreeDecBuffer(&raw mut self.config.output);
            WebPFree(self.external_buffer.cast::<c_void>());
            WebPFree(self.data.cast_mut().cast::<c_void>());
        }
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
    let _ = io::stdout().write_fmt(args);
}

/// Converts a NUL-terminated C string pointer to a NUL-terminated UTF-16 buffer (`W_CHAR*`)
/// for Windows wide-character file APIs in `imageio_util` / `image_enc`.
///
/// # Safety
///
/// `ptr` must be non-null and point to a valid NUL-terminated C string.
#[cfg(target_os = "windows")]
unsafe fn cstr_to_wide_nul(ptr: *const c_char) -> Vec<u16> {
    // SAFETY: Caller guarantees `ptr` points to a valid NUL-terminated C string.
    unsafe { CStr::from_ptr(ptr) }.to_string_lossy().encode_utf16().chain(Some(0)).collect()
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
        // `-noasm` makes `dwebp_main` overwrite the global `VP8GetCPUInfo`, which the DSP init of
        // every other call reads. Tests run in parallel, so calls are serialized under
        // `DWEBP_MAIN_LOCK` and `RestoreVp8CpuInfo` restores the saved callback even on unwind.
        let lock = DWEBP_MAIN_LOCK.lock().expect("DWEBP_MAIN_LOCK poisoned");
        let _restore = RestoreVp8CpuInfo::new(&lock);
        let cstrings: Vec<CString> =
            args.iter().map(|s| CString::new(*s).expect("valid CString")).collect();
        let mut ptrs: Vec<*const c_char> = cstrings.iter().map(|s| s.as_ptr()).collect();
        // SAFETY: `ptrs` contains `cstrings.len()` valid NUL-terminated pointers backed by
        // `cstrings`, which outlives `dwebp_main`, and `lock` holds `DWEBP_MAIN_LOCK` across the
        // call so no other test thread accesses `VP8GetCPUInfo` or runs DSP init concurrently.
        unsafe { dwebp_main(ptrs.len() as c_int, ptrs.as_mut_ptr()) }
    }

    fn run_dwebp_stdout(args: &[&str]) -> (c_int, Vec<u8>) {
        TEST_STDOUT.with(|cell| *cell.borrow_mut() = Some(Vec::new()));
        let code = run_dwebp(args);
        let out = TEST_STDOUT.with(|cell| cell.borrow_mut().take().unwrap_or_default());
        (code, out)
    }
}
