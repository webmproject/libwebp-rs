// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//  simple tool to convert animated GIFs to WebP

#![deny(rust_2024_compatibility)]
#![deny(unsafe_code)]
#![allow(dead_code, unused_imports)]

mod r#impl;
pub(crate) use r#impl::*;

use libc::{c_int, EXIT_FAILURE};
use std::ffi::{CStr, CString, OsStr};
use std::process::ExitCode;

#[cfg(feature = "webp_have_gif")]
#[allow(unsafe_code)]
mod gif_impl {
    use super::*;
    use crate::example_format_decode::imageio_util::ImgIoUtilWriteFile;
    #[cfg(target_os = "windows")]
    use crate::example_utils_rs::cstr_to_wide_nul;
    use crate::example_utils_rs::{ex_util_get_float, ex_util_get_int};
    use libc::c_char;
    use std::slice;
    #[cfg(not(target_os = "windows"))]
    use crate::gifdec_rs::gif_ffi::DGifOpenFileName;
    #[cfg(target_os = "windows")]
    use crate::gifdec_rs::gif_ffi::D_GIF_ERR_OPEN_FAILED;
    use crate::gifdec_rs::gif_ffi::{
        DGifCloseFile, DGifGetExtension, DGifGetExtensionNext, DGifGetImageDesc, DGifGetRecordType,
        DGifOpenFileHandle, GifByteType, GifFileType, GifRecordType, APPLICATION_EXT_FUNC_CODE,
        COMMENT_EXT_FUNC_CODE, GIF_ERROR, GIF_OK, GRAPHICS_EXT_FUNC_CODE, PLAINTEXT_EXT_FUNC_CODE,
    };
    use crate::gifdec_rs::{
        GIFBlendFrames, GIFClearPic, GIFCopyPixels, GIFDisplayError, GIFDisposeFrame,
        GIFDisposeMethod, GIFFrameRect, GIFGetBackgroundColor, GIFReadFrame,
        GIFReadGraphicsExtension, GIFReadLoopCount, GIFReadMetadata, GIF_INDEX_INVALID,
    };
    use libc::EXIT_SUCCESS;
    use sharpyuv_rs::SharpYuvGetVersion;
    use std::io::{self, Write as _};
    use std::mem::MaybeUninit;
    use std::ptr;
    use webp_rs::webp::encode::{
        webp_config_init, webp_picture_init, WebPConfig, WebPGetEncoderVersion, WebPPicture,
        WebPPictureAlloc, WebPPictureCopy, WebPPictureFree, WebPValidateConfig,
    };
    use webp_rs::webp::mux::{
        webp_anim_encoder_new, webp_anim_encoder_options_init, webp_mux_create, WebPAnimEncoder,
        WebPAnimEncoderAdd, WebPAnimEncoderAssemble, WebPAnimEncoderDelete,
        WebPAnimEncoderGetError, WebPAnimEncoderOptions, WebPGetMuxVersion, WebPMux,
        WebPMuxAnimParams, WebPMuxAssemble, WebPMuxDelete, WebPMuxError, WebPMuxGetAnimationParams,
        WebPMuxSetAnimationParams, WebPMuxSetChunk,
    };
    use webp_rs::webp::mux_types::{webp_data_clear, webp_data_init, WebPData};

    const STDIN_FILENO: c_int = 0;

    #[cfg(target_os = "windows")]
    const _O_RDONLY: c_int = 0;
    #[cfg(target_os = "windows")]
    const _O_BINARY: c_int = 0x8000;

    #[cfg(target_os = "windows")]
    unsafe extern "C" {
        fn _wopen(filename: *const u16, oflag: c_int, ...) -> c_int;
    }

    //------------------------------------------------------------------------------

    // TODO(b/425837989): Deduplicate stdio FFI helpers into example_utils_rs.
    const ERROR_MESSAGES: [&str; (-(WebPMuxError::WebpMuxNotEnoughData as isize) + 1) as usize] = [
        "WEBP_MUX_NOT_FOUND",
        "WEBP_MUX_INVALID_ARGUMENT",
        "WEBP_MUX_BAD_DATA",
        "WEBP_MUX_MEMORY_ERROR",
        "WEBP_MUX_NOT_ENOUGH_DATA",
    ];

    fn error_string(err: WebPMuxError) -> &'static str {
        let code = err as c_int;
        debug_assert!(
            code <= WebPMuxError::WebpMuxNotFound as c_int
                && code >= WebPMuxError::WebpMuxNotEnoughData as c_int,
            "unexpected WebPMuxError code: {code}"
        );
        ERROR_MESSAGES[(-code) as usize]
    }

    const METADATA_ICC: c_int = 1 << 0;
    const METADATA_XMP: c_int = 1 << 1;
    const METADATA_ALL: c_int = METADATA_ICC | METADATA_XMP;

    //------------------------------------------------------------------------------

    #[cfg(test)]
    thread_local! {
        pub(super) static TEST_STDOUT: std::cell::RefCell<Option<Vec<u8>>> = const { std::cell::RefCell::new(None) };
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

    fn help() {
        write_stdout(format_args!("Usage:\n"));
        write_stdout(format_args!(" gif2webp [options] gif_file -o webp_file\n"));
        write_stdout(format_args!("Options:\n"));
        write_stdout(format_args!("  -h / -help ............. this help\n"));
        write_stdout(format_args!(
            "  -lossy ................. encode image using lossy compression\n"
        ));
        write_stdout(format_args!(
            "  -mixed ................. for each frame in the image, pick lossy\n\
             \x20                          or lossless compression heuristically\n"
        ));
        write_stdout(format_args!(
            "  -near_lossless <int> ... use near-lossless image preprocessing\n\
             \x20                          (0..100=off), default=100\n"
        ));
        write_stdout(format_args!(
            "  -sharp_yuv ............. use sharper (and slower) RGB->YUV conversion\n\
             \x20                          (lossy only)\n"
        ));
        write_stdout(format_args!(
            "  -q <float> ............. quality factor (0:small..100:big)\n"
        ));
        write_stdout(format_args!(
            "  -m <int> ............... compression method (0=fast, 6=slowest), default=4\n"
        ));
        write_stdout(format_args!(
            "  -min_size .............. minimize output size (default:off)\n\
             \x20                          lossless compression by default; can be\n\
             \x20                          combined with -q, -m, -lossy or -mixed\n\
             \x20                          options\n"
        ));
        write_stdout(format_args!("  -kmin <int> ............ min distance between key frames\n"));
        write_stdout(format_args!("  -kmax <int> ............ max distance between key frames\n"));
        write_stdout(format_args!("  -f <int> ............... filter strength (0=off..100)\n"));
        write_stdout(format_args!(
            "  -metadata <string> ..... comma separated list of metadata to\n"
        ));
        write_stdout(format_args!(
            "                           copy from the input to the output if present\n"
        ));
        write_stdout(format_args!(
            "                           Valid values: all, none, icc, xmp (default)\n"
        ));
        write_stdout(format_args!(
            "  -loop_compatibility .... use compatibility mode for Chrome\n"
        ));
        write_stdout(format_args!("                           version prior to M62 (inclusive)\n"));
        write_stdout(format_args!("  -mt .................... use multi-threading if available\n"));
        write_stdout(format_args!("\n"));
        write_stdout(format_args!("  -version ............... print version number and exit\n"));
        write_stdout(format_args!("  -v ..................... verbose\n"));
        write_stdout(format_args!("  -quiet ................. don't print anything\n"));
        write_stdout(format_args!("\n"));
        let _ = io::stdout().flush();
    }

    //------------------------------------------------------------------------------

    /// Opens `file_name` (or stdin when `file_name` is `"-"`) via giflib.
    ///
    /// # Safety
    ///
    /// `error` must be a valid out-pointer (or null if permitted by giflib).
    unsafe fn dgif_open_file_unicode(file_name: &CStr, error: *mut c_int) -> *mut GifFileType {
        if file_name.to_bytes() == b"-" {
            // SAFETY: `STDIN_FILENO` is standard input and `error` is a valid out-pointer.
            return unsafe { DGifOpenFileHandle(STDIN_FILENO, error) };
        }

        #[cfg(target_os = "windows")]
        {
            let wide_name = cstr_to_wide_nul(file_name);
            // SAFETY: `wide_name` is a valid NUL-terminated UTF-16 string and `_O_RDONLY` does not
            // require a third `pmode` argument.
            let file_handle = unsafe { _wopen(wide_name.as_ptr(), _O_RDONLY | _O_BINARY) };
            if file_handle == -1 {
                if !error.is_null() {
                    // SAFETY: `error` was checked to be non-null and is a valid out-pointer.
                    unsafe { *error = D_GIF_ERR_OPEN_FAILED };
                }
                return ptr::null_mut();
            }
            // SAFETY: `file_handle` is a valid open file descriptor and `error` is valid.
            unsafe { DGifOpenFileHandle(file_handle, error) }
        }
        #[cfg(not(target_os = "windows"))]
        {
            // SAFETY: `file_name.as_ptr()` is a valid NUL-terminated C string and `error` is
            // valid per caller's `# Safety` contract.
            unsafe { DGifOpenFileName(file_name.as_ptr(), error) }
        }
    }

    /// Returns the human-readable error message from `enc`, or `c"(null)"` if none is available.
    ///
    /// # Safety
    ///
    /// `enc` must be null or a valid `WebPAnimEncoder` pointer that outlives lifetime `'a`.
    unsafe fn anim_encoder_error_cstr<'a>(enc: *mut WebPAnimEncoder) -> &'a CStr {
        // SAFETY: `enc` is either null or a valid `WebPAnimEncoder` pointer.
        let err_ptr = unsafe { WebPAnimEncoderGetError(enc) };
        if err_ptr.is_null() {
            c"(null)"
        } else {
            // SAFETY: `WebPAnimEncoderGetError` returns a valid NUL-terminated C string tied to
            // `enc`.
            unsafe { CStr::from_ptr(err_ptr) }
        }
    }

    //------------------------------------------------------------------------------

    /// CLI entry point matching `gif2webp.c` logic over validated C-string arguments.
    /// Returns `EXIT_SUCCESS` on success, `EXIT_FAILURE` on failure.
    #[must_use]
    pub fn gif2webp_main_impl(args: &[&CStr]) -> c_int {
        let mut transparent_index: c_int = GIF_INDEX_INVALID; // Opaque by default.
        let mut verbose = false;
        let mut gif_error: c_int = GIF_ERROR;
        let mut ok = false;
        let mut in_file: Option<&CStr> = None;
        let mut out_file: Option<&CStr> = None;
        let mut gif: *mut GifFileType = ptr::null_mut();
        let mut frame_duration: c_int = 0;
        let mut frame_timestamp: c_int = 0;
        let mut orig_dispose = GIFDisposeMethod::GifDisposeNone;

        let mut frame = MaybeUninit::<WebPPicture>::zeroed(); // Frame rectangle only (not
                                                              // disposed).
        let mut curr_canvas = MaybeUninit::<WebPPicture>::zeroed(); // Not disposed.
        let mut prev_canvas = MaybeUninit::<WebPPicture>::zeroed(); // Disposed.

        let mut enc: *mut WebPAnimEncoder = ptr::null_mut();
        let mut enc_options = MaybeUninit::<WebPAnimEncoderOptions>::zeroed();
        let mut config = WebPConfig::default();

        let mut frame_number: c_int = 0; // Whether we are processing the first frame.
        let mut quiet = false;
        let mut webp_data = WebPData::default();

        let mut keep_metadata: c_int = METADATA_XMP; // ICC not output by default.
        let mut icc_data = WebPData::default();
        let mut stored_icc = false; // Whether we have already stored an ICC profile.
        let mut xmp_data = WebPData::default();
        let mut stored_xmp = false; // Whether we have already stored an XMP profile.
        let mut loop_count: c_int = 0; // default: infinite
        let mut stored_loop_count = false; // Whether we have found an explicit loop count.
        let mut loop_compatibility = false;
        let mut mux: *mut WebPMux = ptr::null_mut();

        let mut default_kmin = true; // Whether to use default kmin value.
        let mut default_kmax = true;

        if webp_config_init(&raw mut config) == 0
            || webp_anim_encoder_options_init(enc_options.as_mut_ptr()) == 0
            || webp_picture_init(frame.as_mut_ptr()) == 0
            || webp_picture_init(curr_canvas.as_mut_ptr()) == 0
            || webp_picture_init(prev_canvas.as_mut_ptr()) == 0
        {
            let _ = writeln!(io::stderr(), "Error! Version mismatch!");
            return EXIT_FAILURE;
        }
        // SAFETY: All initialization functions succeeded above on zeroed `MaybeUninit` storage.
        let mut enc_options = unsafe { enc_options.assume_init() };
        // SAFETY: `webp_picture_init` initialized `frame`, `curr_canvas`, and `prev_canvas`.
        let (mut frame, mut curr_canvas, mut prev_canvas) =
            unsafe { (frame.assume_init(), curr_canvas.assume_init(), prev_canvas.assume_init()) };

        config.lossless = 1; // Use lossless compression by default.

        // SAFETY: `webp_data` is a valid stack-allocated `WebPData`.
        unsafe { webp_data_init(&raw mut webp_data) };
        // SAFETY: `icc_data` is a valid stack-allocated `WebPData`.
        unsafe { webp_data_init(&raw mut icc_data) };
        // SAFETY: `xmp_data` is a valid stack-allocated `WebPData`.
        unsafe { webp_data_init(&raw mut xmp_data) };

        if args.len() <= 1 {
            help();
            return EXIT_FAILURE;
        }

        let mut args_iter = args[1..].iter();
        while let Some(&arg_cstr) = args_iter.next() {
            let mut parse_error: c_int = 0;
            let arg_bytes = arg_cstr.to_bytes();

            match arg_bytes {
                b"-h" | b"-help" => {
                    help();
                    return EXIT_SUCCESS;
                }
                b"-o" if !args_iter.as_slice().is_empty() => {
                    out_file = args_iter.next().copied();
                }
                b"-lossy" => {
                    config.lossless = 0;
                }
                b"-mixed" => {
                    enc_options.allow_mixed = 1;
                    config.lossless = 0;
                }
                b"-near_lossless" if !args_iter.as_slice().is_empty() => {
                    if let Some(&val) = args_iter.next() {
                        config.near_lossless =
                            ex_util_get_int(Some(val), 0, Some(&mut parse_error));
                    }
                }
                b"-sharp_yuv" => {
                    config.use_sharp_yuv = 1;
                }
                b"-loop_compatibility" => {
                    loop_compatibility = true;
                }
                b"-q" if !args_iter.as_slice().is_empty() => {
                    if let Some(&val) = args_iter.next() {
                        config.quality = ex_util_get_float(Some(val), Some(&mut parse_error));
                    }
                }
                b"-m" if !args_iter.as_slice().is_empty() => {
                    if let Some(&val) = args_iter.next() {
                        config.method = ex_util_get_int(Some(val), 0, Some(&mut parse_error));
                    }
                }
                b"-min_size" => {
                    enc_options.minimize_size = 1;
                }
                b"-kmax" if !args_iter.as_slice().is_empty() => {
                    if let Some(&val) = args_iter.next() {
                        enc_options.kmax = ex_util_get_int(Some(val), 0, Some(&mut parse_error));
                    }
                    default_kmax = false;
                }
                b"-kmin" if !args_iter.as_slice().is_empty() => {
                    if let Some(&val) = args_iter.next() {
                        enc_options.kmin = ex_util_get_int(Some(val), 0, Some(&mut parse_error));
                    }
                    default_kmin = false;
                }
                b"-f" if !args_iter.as_slice().is_empty() => {
                    if let Some(&val) = args_iter.next() {
                        config.filter_strength =
                            ex_util_get_int(Some(val), 0, Some(&mut parse_error));
                    }
                }
                b"-metadata" if !args_iter.as_slice().is_empty() => {
                    const TOKENS: [(&[u8], c_int); 4] = [
                        (b"all", METADATA_ALL),
                        (b"none", 0),
                        (b"icc", METADATA_ICC),
                        (b"xmp", METADATA_XMP),
                    ];
                    if let Some(&val) = args_iter.next() {
                        let meta_bytes = val.to_bytes();
                        keep_metadata = 0;
                        let mut pos = 0;
                        while pos < meta_bytes.len() {
                            let end_pos = meta_bytes[pos..]
                                .iter()
                                .position(|&b| b == b',')
                                .map_or(meta_bytes.len(), |rel| pos + rel);
                            let token = &meta_bytes[pos..end_pos];
                            if let Some(&(_, flag)) = TOKENS.iter().find(|&&(opt, _)| opt == token)
                            {
                                if flag != 0 {
                                    keep_metadata |= flag;
                                } else {
                                    keep_metadata = 0;
                                }
                            } else {
                                let mut stderr = io::stderr().lock();
                                let _ = stderr.write_all(b"Error! Unknown metadata type '");
                                let _ = stderr.write_all(token);
                                let _ = stderr.write_all(b"'\n");
                                drop(stderr);
                                help();
                                return EXIT_FAILURE;
                            }
                            pos = end_pos + 1;
                        }
                    }
                }
                b"-mt" => {
                    config.thread_level += 1;
                }
                b"-version" => {
                    // SAFETY: `WebPGetEncoderVersion` takes no pointers and has no preconditions.
                    let enc_version = unsafe { WebPGetEncoderVersion() };
                    let mux_version = WebPGetMuxVersion();
                    let sharpyuv_version = SharpYuvGetVersion();
                    write_stdout(format_args!(
                        "WebP Encoder version: {}.{}.{}\nWebP Mux version: {}.{}.{}\n",
                        (enc_version >> 16) & 0xff,
                        (enc_version >> 8) & 0xff,
                        enc_version & 0xff,
                        (mux_version >> 16) & 0xff,
                        (mux_version >> 8) & 0xff,
                        mux_version & 0xff
                    ));
                    write_stdout(format_args!(
                        "libsharpyuv: {}.{}.{}\n",
                        (sharpyuv_version >> 24) & 0xff,
                        (sharpyuv_version >> 16) & 0xff,
                        sharpyuv_version & 0xffff
                    ));
                    let _ = io::stdout().flush();
                    return EXIT_SUCCESS;
                }
                b"-quiet" => {
                    quiet = true;
                    enc_options.verbose = 0;
                }
                b"-v" => {
                    verbose = true;
                    enc_options.verbose = 1;
                }
                b"--" => {
                    if let Some(&file) = args_iter.next() {
                        in_file = Some(file);
                    }
                    break;
                }
                [b'-', ..] => {
                    let mut stderr = io::stderr().lock();
                    let _ = stderr.write_all(b"Error! Unknown option '");
                    let _ = stderr.write_all(arg_bytes);
                    let _ = stderr.write_all(b"'\n");
                    drop(stderr);
                    help();
                    return EXIT_FAILURE;
                }
                _ => {
                    in_file = Some(arg_cstr);
                }
            }

            if parse_error != 0 {
                help();
                return EXIT_FAILURE;
            }
        }

        // Appropriate default kmin, kmax values for lossy and lossless.
        if default_kmin {
            enc_options.kmin = if config.lossless != 0 { 9 } else { 3 };
        }
        if default_kmax {
            enc_options.kmax = if config.lossless != 0 { 17 } else { 5 };
        }

        'end: {
            // SAFETY: `config` was initialized by `webp_config_init`.
            if unsafe { WebPValidateConfig(&raw const config) } == 0 {
                let _ = writeln!(io::stderr(), "Error! Invalid configuration.");
                break 'end;
            }

            let Some(in_file) = in_file else {
                let _ = writeln!(io::stderr(), "No input file specified!");
                help();
                break 'end;
            };

            // Start the decoder object.
            // SAFETY: `gif_error` is a valid out-pointer.
            gif = unsafe { dgif_open_file_unicode(in_file, &raw mut gif_error) };
            if gif.is_null() {
                break 'end;
            }

            // Loop over GIF images.
            let mut done = false;
            while !done {
                let mut record_type = GifRecordType::UNDEFINED_RECORD_TYPE;
                // SAFETY: `gif` is a valid open `GifFileType` pointer.
                if unsafe { DGifGetRecordType(gif, &raw mut record_type) } == GIF_ERROR {
                    break 'end;
                }

                match record_type {
                    GifRecordType::IMAGE_DESC_RECORD_TYPE => {
                        let mut gif_rect = GIFFrameRect::default();
                        // SAFETY: `gif` is a valid non-null `GifFileType` pointer.
                        if unsafe { DGifGetImageDesc(gif) } == 0 {
                            break 'end;
                        }

                        if frame_number == 0 {
                            // SAFETY: `gif` is valid and `DGifGetImageDesc` succeeded.
                            let (mut s_width, mut s_height) =
                                unsafe { ((*gif).SWidth, (*gif).SHeight) };
                            if verbose {
                                write_stdout(format_args!(
                                    "Canvas screen: {s_width} x {s_height}\n"
                                ));
                                let _ = io::stdout().flush();
                            }
                            // Fix some broken GIF global headers that report
                            // 0 x 0 screen dimension.
                            if s_width == 0 || s_height == 0 {
                                // SAFETY: `gif` is a valid mutable `GifFileType` pointer.
                                unsafe {
                                    (*gif).Image.Left = 0;
                                    (*gif).Image.Top = 0;
                                    (*gif).SWidth = (*gif).Image.Width;
                                    (*gif).SHeight = (*gif).Image.Height;
                                    s_width = (*gif).SWidth;
                                    s_height = (*gif).SHeight;
                                }
                                if s_width <= 0 || s_height <= 0 {
                                    break 'end;
                                }
                                if verbose {
                                    write_stdout(format_args!(
                                        "Fixed canvas screen dimension to: {s_width} x {s_height}\n"
                                    ));
                                    let _ = io::stdout().flush();
                                }
                            }
                            // Allocate current buffer.
                            frame.width = s_width;
                            frame.height = s_height;
                            frame.use_argb = 1;
                            // SAFETY: `frame` was initialized via `webp_picture_init`.
                            if unsafe { WebPPictureAlloc(&raw mut frame) } == 0 {
                                break 'end;
                            }
                            // SAFETY: `frame` ARGB buffer is allocated; NULL rect clears full pic.
                            unsafe { GIFClearPic(&raw mut frame, ptr::null()) };
                            // SAFETY: `frame`, `curr_canvas`, and `prev_canvas` are initialized.
                            let copied = unsafe {
                                WebPPictureCopy(&raw const frame, &raw mut curr_canvas) != 0
                                    && WebPPictureCopy(&raw const frame, &raw mut prev_canvas) != 0
                            };
                            if !copied {
                                let _ = writeln!(io::stderr(), "Error allocating canvas.");
                                break 'end;
                            }

                            // Background color.
                            // SAFETY: `gif` and `enc_options.anim_params.bgcolor` are valid.
                            unsafe {
                                GIFGetBackgroundColor(
                                    (*gif).SColorMap,
                                    (*gif).SBackGroundColor,
                                    transparent_index,
                                    &raw mut enc_options.anim_params.bgcolor,
                                );
                            }

                            // Initialize encoder.
                            enc = webp_anim_encoder_new(
                                curr_canvas.width,
                                curr_canvas.height,
                                &raw const enc_options,
                            );
                            if enc.is_null() {
                                let _ = writeln!(
                                    io::stderr(),
                                    "Error! Could not create encoder object. Possibly due to a \
                                     memory error."
                                );
                                break 'end;
                            }
                        }

                        // Some even more broken GIF can have sub-rect with zero width/height.
                        // SAFETY: `gif` is a valid mutable `GifFileType` pointer.
                        unsafe {
                            if (*gif).Image.Width == 0 || (*gif).Image.Height == 0 {
                                (*gif).Image.Width = (*gif).SWidth;
                                (*gif).Image.Height = (*gif).SHeight;
                            }
                        }

                        // SAFETY: `gif`, `gif_rect`, and allocated `frame` are valid.
                        if unsafe {
                            GIFReadFrame(gif, transparent_index, &raw mut gif_rect, &raw mut frame)
                        } == 0
                        {
                            break 'end;
                        }
                        // Blend frame rectangle with previous canvas to compose full canvas.
                        // Note that `curr_canvas` is same as `prev_canvas` at this point.
                        // SAFETY: `frame` and `curr_canvas` are allocated with matching dimensions.
                        unsafe {
                            GIFBlendFrames(
                                &raw const frame,
                                &raw const gif_rect,
                                &raw mut curr_canvas,
                            );
                        }

                        // SAFETY: `enc` is non-null and `curr_canvas` and `config` are valid.
                        if unsafe {
                            WebPAnimEncoderAdd(
                                enc,
                                &raw mut curr_canvas,
                                frame_timestamp,
                                &raw const config,
                            )
                        } == 0
                        {
                            // SAFETY: `enc` is a valid `WebPAnimEncoder`.
                            let err_msg = unsafe { anim_encoder_error_cstr(enc) }.to_bytes();
                            let mut stderr = io::stderr().lock();
                            let _ = write!(stderr, "Error while adding frame #{frame_number}: ");
                            let _ = stderr.write_all(err_msg);
                            let _ = stderr.write_all(b"\n");
                            break 'end;
                        } else {
                            frame_number += 1;
                        }

                        // Update canvases.
                        // SAFETY: `prev_canvas` and `curr_canvas` are allocated with same size.
                        unsafe {
                            GIFDisposeFrame(
                                orig_dispose,
                                &raw const gif_rect,
                                &raw const prev_canvas,
                                &raw mut curr_canvas,
                            );
                            GIFCopyPixels(&raw const curr_canvas, &raw mut prev_canvas);
                        }

                        // Force frames with a small or no duration to 100ms to be consistent
                        // with web browsers and other transcoding tools. This also avoids
                        // incorrect durations between frames when padding frames are
                        // discarded.
                        if frame_duration <= 10 {
                            frame_duration = 100;
                        }

                        // Update timestamp (for next frame). `WebPAnimEncoderAdd`
                        // (`anim_encode.c:1572`) computes `(uint32_t)timestamp -
                        // enc->prev_timestamp` and explicitly allows 32-bit signed integer
                        // wrap-around.
                        frame_timestamp = frame_timestamp.wrapping_add(frame_duration);

                        // In GIF, graphic control extensions are optional for a frame, so we
                        // may not get one before reading the next frame. To handle this case,
                        // we reset frame properties to reasonable defaults for the next frame.
                        orig_dispose = GIFDisposeMethod::GifDisposeNone;
                        frame_duration = 0;
                        transparent_index = GIF_INDEX_INVALID;
                    }
                    GifRecordType::EXTENSION_RECORD_TYPE => {
                        let mut extension: c_int = 0;
                        let mut data: *mut GifByteType = ptr::null_mut();
                        // SAFETY: `gif`, `extension`, and `data` are valid pointers.
                        if unsafe { DGifGetExtension(gif, &raw mut extension, &raw mut data) }
                            == GIF_ERROR
                        {
                            break 'end;
                        }
                        if data.is_null() {
                            continue;
                        }

                        match extension {
                            COMMENT_EXT_FUNC_CODE => {
                                // Do nothing for now.
                            }
                            PLAINTEXT_EXT_FUNC_CODE => {}
                            GRAPHICS_EXT_FUNC_CODE => {
                                // SAFETY: `data` points to a GIF sub-block where `data[0]` is size;
                                // `GIFReadGraphicsExtension` validates `buf[0] == 4` before
                                // reading.
                                if unsafe {
                                    GIFReadGraphicsExtension(
                                        data,
                                        &raw mut frame_duration,
                                        &raw mut orig_dispose,
                                        &raw mut transparent_index,
                                    )
                                } == 0
                                {
                                    break 'end;
                                }
                            }
                            APPLICATION_EXT_FUNC_CODE => {
                                // SAFETY: `DGifGetExtension` returns a length-prefixed sub-block
                                // with `data[0]` payload bytes immediately following `data[0]`.
                                let subblock_len = unsafe { *data } as usize;
                                if subblock_len != 11 {
                                    // Chunk is too short
                                } else {
                                    // SAFETY: `subblock_len == 11` guarantees 11 bytes at `data +
                                    // 1`.
                                    let app_id = unsafe { slice::from_raw_parts(data.add(1), 11) };
                                    if app_id == b"NETSCAPE2.0" || app_id == b"ANIMEXTS1.0" {
                                        // SAFETY: `gif`, `data`, and `loop_count` are valid.
                                        if unsafe {
                                            GIFReadLoopCount(
                                                gif,
                                                &raw mut data,
                                                &raw mut loop_count,
                                            )
                                        } == 0
                                        {
                                            break 'end;
                                        }
                                        if verbose {
                                            let _ =
                                                writeln!(io::stderr(), "Loop count: {loop_count}");
                                        }
                                        stored_loop_count =
                                            if loop_compatibility { loop_count != 0 } else { true };
                                    } else {
                                        // An extension containing metadata.
                                        // We only store the first encountered chunk of each type,
                                        // and only if requested by the user.
                                        let is_xmp = (keep_metadata & METADATA_XMP) != 0
                                            && !stored_xmp
                                            && app_id == b"XMP DataXMP";
                                        let is_icc = (keep_metadata & METADATA_ICC) != 0
                                            && !stored_icc
                                            && app_id == b"ICCRGBG1012";
                                        if is_xmp || is_icc {
                                            let target = if is_xmp {
                                                &raw mut xmp_data
                                            } else {
                                                &raw mut icc_data
                                            };
                                            // SAFETY: `gif`, `data`, and `target` are valid.
                                            if unsafe {
                                                GIFReadMetadata(gif, &raw mut data, target)
                                            } == 0
                                            {
                                                break 'end;
                                            }
                                            if is_icc {
                                                stored_icc = true;
                                            } else if is_xmp {
                                                stored_xmp = true;
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {} // skip
                        }
                        while !data.is_null() {
                            // SAFETY: `gif` and `data` are valid.
                            if unsafe { DGifGetExtensionNext(gif, &raw mut data) } == GIF_ERROR {
                                break 'end;
                            }
                        }
                    }
                    GifRecordType::TERMINATE_RECORD_TYPE => {
                        done = true;
                    }
                    _ => {
                        if verbose {
                            let _ = writeln!(
                                io::stderr(),
                                "Skipping over unknown record type {}",
                                record_type as c_int
                            );
                        }
                    }
                }
            }

            // Last NULL frame.
            // SAFETY: `enc` is either null (handled safely) or a valid `WebPAnimEncoder`.
            if unsafe { WebPAnimEncoderAdd(enc, ptr::null_mut(), frame_timestamp, ptr::null()) }
                == 0
            {
                // SAFETY: `enc` is null or valid.
                let err_msg = unsafe { anim_encoder_error_cstr(enc) }.to_bytes();
                let mut stderr = io::stderr().lock();
                let _ = stderr.write_all(b"Error flushing WebP muxer.\n");
                let _ = stderr.write_all(err_msg);
                let _ = stderr.write_all(b"\n");
                break 'end;
            }

            // SAFETY: `enc` is null or valid; `webp_data` is a valid `WebPData`.
            if unsafe { WebPAnimEncoderAssemble(enc, &raw mut webp_data) } == 0 {
                // SAFETY: `enc` is null or valid.
                let err_msg = unsafe { anim_encoder_error_cstr(enc) }.to_bytes();
                let mut stderr = io::stderr().lock();
                let _ = stderr.write_all(err_msg);
                let _ = stderr.write_all(b"\n");
                break 'end;
            }
            // If there's only one frame, we don't need to handle loop count.
            if frame_number == 1 {
                loop_count = 0;
            } else if !loop_compatibility {
                if !stored_loop_count {
                    // if no loop-count element is seen, the default is '1' (loop-once)
                    // and we need to signal it explicitly in WebP. Note however that
                    // in case there's a single frame, we still don't need to store it.
                    if frame_number > 1 {
                        stored_loop_count = true;
                        loop_count = 1;
                    }
                } else if loop_count > 0 && loop_count < 65535 {
                    // adapt GIF's semantic to WebP's (except in the infinite-loop case)
                    loop_count += 1;
                }
            }
            // loop_count of 0 is the default (infinite), so no need to signal it
            if loop_count == 0 {
                stored_loop_count = false;
            }

            if stored_loop_count || stored_icc || stored_xmp {
                // Re-mux to add loop count and/or metadata as needed.
                mux = webp_mux_create(&raw const webp_data, 1);
                if mux.is_null() {
                    let _ = writeln!(
                        io::stderr(),
                        "ERROR: Could not re-mux to add loop count/metadata."
                    );
                    break 'end;
                }
                // SAFETY: `webp_data` was populated by `WebPAnimEncoderAssemble` via `WebPMalloc`.
                unsafe { webp_data_clear(&raw mut webp_data) };

                if stored_loop_count {
                    // Update loop count.
                    let mut new_params = WebPMuxAnimParams::default();
                    // SAFETY: `mux` is non-null and `new_params` is valid.
                    let mut err = unsafe { WebPMuxGetAnimationParams(mux, &raw mut new_params) };
                    if err != WebPMuxError::WebpMuxOk {
                        let _ = writeln!(
                            io::stderr(),
                            "ERROR ({}): Could not fetch loop count.",
                            error_string(err)
                        );
                        break 'end;
                    }
                    new_params.loop_count = loop_count;
                    // SAFETY: `mux` and `new_params` are valid.
                    err = unsafe { WebPMuxSetAnimationParams(mux, &raw const new_params) };
                    if err != WebPMuxError::WebpMuxOk {
                        let _ = writeln!(
                            io::stderr(),
                            "ERROR ({}): Could not update loop count.",
                            error_string(err)
                        );
                        break 'end;
                    }
                }

                if stored_icc {
                    // Add ICCP chunk.
                    static ICCP_FOURCC: [c_char; 4] =
                        [b'I' as c_char, b'C' as c_char, b'C' as c_char, b'P' as c_char];
                    // SAFETY: `mux`, `ICCP_FOURCC`, and `icc_data` are valid.
                    let err = unsafe {
                        WebPMuxSetChunk(mux, &raw const ICCP_FOURCC, &raw const icc_data, 1)
                    };
                    if verbose {
                        let _ = writeln!(io::stderr(), "ICC size: {}", icc_data.size as c_int);
                    }
                    if err != WebPMuxError::WebpMuxOk {
                        let _ = writeln!(
                            io::stderr(),
                            "ERROR ({}): Could not set ICC chunk.",
                            error_string(err)
                        );
                        break 'end;
                    }
                }

                if stored_xmp {
                    // Add XMP chunk.
                    static XMP_FOURCC: [c_char; 4] =
                        [b'X' as c_char, b'M' as c_char, b'P' as c_char, b' ' as c_char];
                    // SAFETY: `mux`, `XMP_FOURCC`, and `xmp_data` are valid.
                    let err = unsafe {
                        WebPMuxSetChunk(mux, &raw const XMP_FOURCC, &raw const xmp_data, 1)
                    };
                    if verbose {
                        let _ = writeln!(io::stderr(), "XMP size: {}", xmp_data.size as c_int);
                    }
                    if err != WebPMuxError::WebpMuxOk {
                        let _ = writeln!(
                            io::stderr(),
                            "ERROR ({}): Could not set XMP chunk.",
                            error_string(err)
                        );
                        break 'end;
                    }
                }

                // SAFETY: `mux` and `webp_data` are valid.
                let err = unsafe { WebPMuxAssemble(mux, &raw mut webp_data) };
                if err != WebPMuxError::WebpMuxOk {
                    let _ = writeln!(
                        io::stderr(),
                        "ERROR ({}): Could not assemble when re-muxing to add loop count/metadata.",
                        error_string(err)
                    );
                    break 'end;
                }
            }

            if let Some(out_cstr) = out_file {
                let _ = io::stdout().flush();
                #[cfg(target_os = "windows")]
                let out_file_wide = cstr_to_wide_nul(out_cstr);
                #[cfg(target_os = "windows")]
                let out_file_platform: *const c_char = out_file_wide.as_ptr().cast::<c_char>();
                #[cfg(not(target_os = "windows"))]
                let out_file_platform: *const c_char = out_cstr.as_ptr();
                // SAFETY: `out_file_platform` is a valid NUL-terminated platform string (`W_CHAR*`)
                // and `webp_data` buffer is valid.
                let written = unsafe {
                    ImgIoUtilWriteFile(out_file_platform, webp_data.bytes, webp_data.size)
                };
                if written == 0 {
                    let mut stderr = io::stderr().lock();
                    let _ = stderr.write_all(b"Error writing output file: ");
                    let _ = stderr.write_all(out_cstr.to_bytes());
                    let _ = stderr.write_all(b"\n");
                    break 'end;
                }
                if !quiet {
                    if out_cstr.to_bytes() == b"-" {
                        let _ = writeln!(
                            io::stderr(),
                            "Saved {} bytes to STDIO",
                            webp_data.size as c_int
                        );
                    } else {
                        let mut stderr = io::stderr().lock();
                        let _ = write!(
                            stderr,
                            "Saved output file ({} bytes): ",
                            webp_data.size as c_int
                        );
                        let _ = stderr.write_all(out_cstr.to_bytes());
                        let _ = stderr.write_all(b"\n");
                    }
                }
            } else if !quiet {
                let _ = writeln!(
                    io::stderr(),
                    "Nothing written; use -o flag to save the result ({} bytes).",
                    webp_data.size as c_int
                );
            }

            // All OK.
            ok = true;
            gif_error = GIF_OK;
        }

        // End: cleanup all resources.
        // SAFETY: `icc_data` was initialized by `webp_data_init` and populated (if any) via
        // `WebPMalloc`.
        unsafe { webp_data_clear(&raw mut icc_data) };
        // SAFETY: `xmp_data` was initialized by `webp_data_init` and populated (if any) via
        // `WebPMalloc`.
        unsafe { webp_data_clear(&raw mut xmp_data) };
        // SAFETY: `mux` is either null or a valid `WebPMux` returned by `webp_mux_create`.
        unsafe { WebPMuxDelete(mux) };
        // SAFETY: `webp_data` was initialized by `webp_data_init` and populated (if any) via
        // `WebPMalloc`.
        unsafe { webp_data_clear(&raw mut webp_data) };
        // SAFETY: `frame` was initialized by `webp_picture_init`.
        unsafe { WebPPictureFree(&raw mut frame) };
        // SAFETY: `curr_canvas` was initialized by `webp_picture_init`.
        unsafe { WebPPictureFree(&raw mut curr_canvas) };
        // SAFETY: `prev_canvas` was initialized by `webp_picture_init`.
        unsafe { WebPPictureFree(&raw mut prev_canvas) };
        // SAFETY: `enc` is either null or a valid `WebPAnimEncoder` from `webp_anim_encoder_new`.
        unsafe { WebPAnimEncoderDelete(enc) };

        if gif_error != GIF_OK {
            // SAFETY: `gif` is either null or an open `GifFileType` pointer, and `GIFDisplayError`
            // handles both cases.
            unsafe { GIFDisplayError(gif, gif_error) };
        }
        if !gif.is_null() {
            // SAFETY: `gif` is a non-null open `GifFileType` handle and `gif_error` is a valid
            // out-pointer.
            unsafe { DGifCloseFile(gif, &raw mut gif_error) };
        }

        if ok {
            EXIT_SUCCESS
        } else {
            EXIT_FAILURE
        }
    }
}

/// Safe slice-based CLI entry point matching `gif2webp.c` behavior.
/// Returns `EXIT_SUCCESS` on success, `EXIT_FAILURE` on failure.
#[cfg(feature = "webp_have_gif")]
#[must_use]
pub fn gif2webp_run(args: &[&CStr]) -> c_int {
    gif_impl::gif2webp_main_impl(args)
}

#[cfg(all(test, not(feature = "webp_have_gif")))]
thread_local! {
    static TEST_NOGIF_STDERR: std::cell::RefCell<Option<Vec<u8>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(not(feature = "webp_have_gif"))]
fn write_nogif_stderr(prog_name: &[u8]) {
    #[cfg(test)]
    {
        let captured = TEST_NOGIF_STDERR.with(|buf| {
            if let Some(vec) = buf.borrow_mut().as_mut() {
                vec.extend_from_slice(b"GIF support not enabled in ");
                vec.extend_from_slice(prog_name);
                vec.extend_from_slice(b".\n");
                true
            } else {
                false
            }
        });
        if captured {
            return;
        }
    }
    let mut stderr = std::io::stderr().lock();
    let _ = std::io::Write::write_all(&mut stderr, b"GIF support not enabled in ");
    let _ = std::io::Write::write_all(&mut stderr, prog_name);
    let _ = std::io::Write::write_all(&mut stderr, b".\n");
}

/// Fallback safe CLI entry point when built without `webp_have_gif`.
#[cfg(not(feature = "webp_have_gif"))]
#[must_use]
pub fn gif2webp_run(args: &[&CStr]) -> c_int {
    let prog_name = args
        .first()
        .filter(|s| !s.to_bytes().is_empty())
        .map_or(&b"gif2webp"[..], |s| s.to_bytes());
    write_nogif_stderr(prog_name);
    EXIT_FAILURE
}

/// Runs `gif2webp` with an iterator of OS-string arguments.
///
/// # Panics
///
/// Panics if any argument contains an interior NUL byte.
#[must_use]
pub fn gif2webp_run_os_args<I, S>(args: I) -> c_int
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let c_args: Vec<CString> =
        args.into_iter().map(|arg| os_str_to_cstring(arg.as_ref())).collect();
    let c_refs: Vec<&CStr> = c_args.iter().map(CString::as_c_str).collect();
    gif2webp_run(&c_refs)
}

//------------------------------------------------------------------------------

// ==== RUST PORT ====

/// Converts an [`OsStr`] command-line argument to a NUL-terminated [`CString`].
///
/// # Panics
///
/// Panics if `arg` contains an interior NUL byte.
#[must_use]
pub fn os_str_to_cstring(arg: &OsStr) -> CString {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        CString::new(arg.as_bytes()).expect("command-line argument contained interior NUL byte")
    }
    #[cfg(not(unix))]
    {
        CString::new(arg.to_string_lossy().as_bytes())
            .expect("command-line argument contained interior NUL byte")
    }
}

#[cfg(unix)]
#[allow(unsafe_code)]
fn reset_sigpipe() {
    // Rust's runtime sets SIGPIPE to SIG_IGN before main; restore the default so piping to head
    // exits on broken pipe like C.
    // SAFETY: called at the start of main() before any threads exist; SIG_DFL is a valid
    // disposition.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
}

// Allowed because examples/gif2webp.rs is compiled both as the :gif2webp_rs_no_prefix library
// crate and as the :gif2webp binary crate.
#[allow(dead_code)]
fn main() -> ExitCode {
    #[cfg(unix)]
    reset_sigpipe();
    ExitCode::from(gif2webp_run_os_args(std::env::args_os()) as u8)
}

#[cfg(all(test, not(feature = "webp_have_gif")))]
mod nogif_tests {
    use super::*;
    use googletest::prelude::*;

    fn capture_stderr(f: impl FnOnce() -> c_int) -> (c_int, String) {
        TEST_NOGIF_STDERR.with(|buf| *buf.borrow_mut() = Some(Vec::new()));
        let code = f();
        let bytes = TEST_NOGIF_STDERR.with(|buf| buf.borrow_mut().take().unwrap_or_default());
        (code, String::from_utf8_lossy(&bytes).into_owned())
    }

    #[gtest]
    fn nogif_fallback_entries_fail_gracefully() {
        expect_eq!(
            capture_stderr(|| gif2webp_run(&[])),
            (EXIT_FAILURE, "GIF support not enabled in gif2webp.\n".to_string())
        );
        expect_eq!(
            capture_stderr(|| gif2webp_run(&[c"gif2webp"])),
            (EXIT_FAILURE, "GIF support not enabled in gif2webp.\n".to_string())
        );
        expect_eq!(
            capture_stderr(|| gif2webp_run(&[c""])),
            (EXIT_FAILURE, "GIF support not enabled in gif2webp.\n".to_string())
        );
        expect_eq!(
            capture_stderr(|| gif2webp_run(&[c"custom_bin"])),
            (EXIT_FAILURE, "GIF support not enabled in custom_bin.\n".to_string())
        );
        expect_eq!(
            capture_stderr(|| gif2webp_run_os_args(Vec::<&OsStr>::new())),
            (EXIT_FAILURE, "GIF support not enabled in gif2webp.\n".to_string())
        );
        expect_eq!(
            capture_stderr(|| gif2webp_run_os_args(["gif2webp", "-version"])),
            (EXIT_FAILURE, "GIF support not enabled in gif2webp.\n".to_string())
        );
    }
}

#[cfg(all(test, feature = "webp_have_gif"))]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use libc::EXIT_SUCCESS;
    use sharpyuv_rs::SharpYuvGetVersion;
    use webp_rs::webp::encode::WebPGetEncoderVersion;
    use webp_rs::webp::mux::WebPGetMuxVersion;

    #[gtest]
    fn cli_help_and_version_succeed_and_empty_args_fail() {
        expect_eq!(run_gif2webp(&["gif2webp"]), EXIT_FAILURE);
        let (code_h, out_h) = run_gif2webp_stdout(&["gif2webp", "-h"]);
        let (code_help, out_help) = run_gif2webp_stdout(&["gif2webp", "-help"]);
        expect_eq!(code_h, EXIT_SUCCESS);
        expect_eq!(code_help, EXIT_SUCCESS);
        expect_eq!(out_h, out_help);
        expect_eq!(out_h.contains("Usage:"), true);
        for opt in [
            "-h / -help",
            "-lossy",
            "-mixed",
            "-near_lossless <int>",
            "-sharp_yuv",
            "-q <float>",
            "-m <int>",
            "-min_size",
            "-kmin <int>",
            "-kmax <int>",
            "-f <int>",
            "-metadata <string>",
            "-loop_compatibility",
            "-mt",
            "-version",
            "-v",
            "-quiet",
        ] {
            expect_eq!(out_h.contains(opt), true);
        }

        let (code_ver, out_ver) = run_gif2webp_stdout(&["gif2webp", "-version"]);
        expect_eq!(code_ver, EXIT_SUCCESS);
        // SAFETY: `WebPGetEncoderVersion` is stateless and reads no pointers.
        let enc_version = unsafe { WebPGetEncoderVersion() };
        let mux_version = WebPGetMuxVersion();
        let sharpyuv_version = SharpYuvGetVersion();
        let expected_ver = format!(
            "WebP Encoder version: {}.{}.{}\nWebP Mux version: {}.{}.{}\nlibsharpyuv: {}.{}.{}\n",
            (enc_version >> 16) & 0xff,
            (enc_version >> 8) & 0xff,
            enc_version & 0xff,
            (mux_version >> 16) & 0xff,
            (mux_version >> 8) & 0xff,
            mux_version & 0xff,
            (sharpyuv_version >> 24) & 0xff,
            (sharpyuv_version >> 16) & 0xff,
            sharpyuv_version & 0xffff,
        );
        expect_eq!(out_ver, expected_ver);
    }

    // Test Utilities

    fn run_gif2webp(args: &[&str]) -> c_int {
        gif2webp_run_os_args(args)
    }

    fn capture_stdout(f: impl FnOnce() -> c_int) -> (c_int, String) {
        gif_impl::TEST_STDOUT.with(|buf| *buf.borrow_mut() = Some(Vec::new()));
        let code = f();
        let bytes = gif_impl::TEST_STDOUT.with(|buf| buf.borrow_mut().take().unwrap_or_default());
        (code, String::from_utf8_lossy(&bytes).into_owned())
    }

    fn run_gif2webp_stdout(args: &[&str]) -> (c_int, String) {
        capture_stdout(|| run_gif2webp(args))
    }
}

//------------------------------------------------------------------------------
