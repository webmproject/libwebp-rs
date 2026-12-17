// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//  simple command line calling the WebPEncode function.
//  Encodes a raw .YUV into WebP bitstream

#![deny(rust_2024_compatibility)]
#![deny(unused_must_use)]
#![allow(dead_code, unused_imports)]

mod r#impl;
pub(crate) use r#impl::*;

use crate::example_format_decode::image_dec::{enabled_input_file_formats, guess_image_reader};
use crate::example_format_decode::imageio_util::{
    ImgIoUtilCopyPlane, ImgIoUtilReadFile, ImgIoUtilSetBinaryMode,
};
use crate::example_format_decode::metadata::{Metadata, MetadataPayload};
use crate::example_format_decode::webpdec::ReadWebP;
#[cfg(feature = "have_wincodec")]
use crate::example_format_decode::wicdec::ReadPictureWithWIC;
use crate::example_utils_rs::stopwatch::Stopwatch;
use crate::example_utils_rs::{ExUtilGetFloat, ExUtilGetInt};
use libc::{
    c_char, c_int, c_void, fclose, fputc, fwrite, size_t, EXIT_FAILURE, EXIT_SUCCESS, FILE,
};
use sharpyuv_rs::SharpYuvGetVersion;
use std::ffi::{CStr, CString, OsStr};
use std::io::{self, Write};
use std::mem::MaybeUninit;
use std::ptr;
use std::slice;
use webp_rs::dsp::VP8GetCPUInfo;
use webp_rs::enc::WebPPictureYUVAToARGB;
use webp_rs::webp::encode::{
    webp_config_init, webp_config_preset, webp_picture_init, WebPAuxStats, WebPBlendAlpha,
    WebPConfig, WebPConfigLosslessPreset, WebPEncode, WebPGetEncoderVersion, WebPImageHint,
    WebPMemoryWrite, WebPMemoryWriter, WebPMemoryWriterClear, WebPMemoryWriterInit, WebPPicture,
    WebPPictureAlloc, WebPPictureCopy, WebPPictureDistortion, WebPPictureFree,
    WebPPictureHasTransparency, WebPPictureRescale, WebPPictureView, WebPPreset,
    WebPValidateConfig, WEBP_MAX_DIMENSION,
};
use webp_rs::webp::types::{WebPFree, WebPMalloc};

//------------------------------------------------------------------------------

/// Reads raw I420 YUV planes from `data` into `pic`.
///
/// # Safety
///
/// - `pic` must be an initialized `WebPPicture` (via `webp_picture_init`) with valid positive
///   `width` and `height`.
unsafe fn read_yuv(data: &[u8], pic: &mut WebPPicture) -> c_int {
    let use_argb = pic.use_argb;
    let uv_width = (pic.width + 1) / 2;
    let uv_height = (pic.height + 1) / 2;
    let y_plane_size = pic.width * pic.height;
    let uv_plane_size = uv_width * uv_height;
    let expected_data_size = (y_plane_size + 2 * uv_plane_size) as size_t;

    if data.len() != expected_data_size {
        let _ = writeln!(
            io::stderr(),
            "input data doesn't have the expected size ({} instead of {})",
            data.len() as c_int,
            expected_data_size as c_int
        );
        return 0;
    }

    pic.use_argb = 0;
    // SAFETY: `pic` is an initialized `WebPPicture` with validated `width` and `height`.
    if unsafe { WebPPictureAlloc(pic) } == 0 {
        return 0;
    }
    // SAFETY: `data` has `expected_data_size` initialized bytes, and `WebPPictureAlloc`
    // allocated valid `y`, `u`, and `v` planes matching `pic.width`, `pic.height`, and `uv_*`.
    unsafe {
        ImgIoUtilCopyPlane(
            data.as_ptr(),
            pic.width,
            pic.y,
            pic.y_stride,
            pic.width,
            pic.height,
        );
        ImgIoUtilCopyPlane(
            data[y_plane_size as usize..].as_ptr(),
            uv_width,
            pic.u,
            pic.uv_stride,
            uv_width,
            uv_height,
        );
        ImgIoUtilCopyPlane(
            data[(y_plane_size + uv_plane_size) as usize..].as_ptr(),
            uv_width,
            pic.v,
            pic.uv_stride,
            uv_width,
            uv_height,
        );
    }
    if use_argb != 0 {
        // SAFETY: `pic` is an exclusively borrowed, initialized `WebPPicture` with valid YUV planes.
        unsafe { WebPPictureYUVAToARGB(pic) }
    } else {
        1
    }
}

/// Reads an input image from `filename` into `pic`, optionally extracting `metadata`.
///
/// # Safety
///
/// - `pic` must be an initialized `WebPPicture` (via `webp_picture_init`).
/// - If `metadata` is `Some`, it must be initialized (e.g., via `Metadata::default`).
#[cfg(feature = "have_wincodec")]
unsafe fn read_picture(
    filename: &CStr,
    pic: &mut WebPPicture,
    keep_alpha: c_int,
    metadata: Option<&mut Metadata>,
) -> c_int {
    let mut ok: c_int;
    let mut data: *const u8 = ptr::null();
    let mut data_size: size_t = 0;
    let metadata_ptr = metadata.map_or(ptr::null_mut(), ptr::from_mut);
    if pic.width != 0 && pic.height != 0 {
        ok = img_io_read_file(filename, &mut data, &mut data_size);
        if ok != 0 {
            let data_slice = if data.is_null() {
                &[]
            } else {
                // SAFETY: `img_io_read_file` succeeded, so `data` points to `data_size` bytes.
                unsafe { slice::from_raw_parts(data, data_size) }
            };
            // SAFETY: `pic` is an initialized `WebPPicture` with positive `width` and `height`.
            ok = unsafe { read_yuv(data_slice, pic) };
        }
    } else {
        // If no size specified, try to decode it using WIC.
        // SAFETY: `filename.as_ptr()` is a valid C string, `pic` is initialized, and
        // `metadata_ptr` is null or valid.
        ok = unsafe { ReadPictureWithWIC(filename.as_ptr(), pic, keep_alpha, metadata_ptr) };
        if ok == 0 {
            ok = img_io_read_file(filename, &mut data, &mut data_size);
            if ok != 0 {
                // SAFETY: `img_io_read_file` succeeded, so `data` points to `data_size` bytes.
                ok = unsafe { ReadWebP(data, data_size, pic, keep_alpha, metadata_ptr) };
            }
        }
    }
    if ok == 0 {
        eprint_bytes("Error! Could not process file ", filename.to_bytes(), "\n");
    }
    WebPFree(data as *mut c_void);
    ok
}

/// Reads an input image from `filename` into `pic`, optionally extracting `metadata`.
///
/// # Safety
///
/// - `pic` must be an initialized `WebPPicture` (via `webp_picture_init`).
/// - If `metadata` is `Some`, it must be initialized (e.g., via `Metadata::default`).
#[cfg(not(feature = "have_wincodec"))]
unsafe fn read_picture(
    filename: &CStr,
    pic: &mut WebPPicture,
    keep_alpha: c_int,
    metadata: Option<&mut Metadata>,
) -> c_int {
    let mut data: *const u8 = ptr::null();
    let mut data_size: size_t = 0;
    let metadata_ptr = metadata.map_or(ptr::null_mut(), ptr::from_mut);

    let mut ok = img_io_read_file(filename, &mut data, &mut data_size);
    if ok != 0 {
        let data_slice = if data.is_null() {
            &[]
        } else {
            // SAFETY: `img_io_read_file` succeeded, so `data` points to `data_size` bytes.
            unsafe { slice::from_raw_parts(data, data_size) }
        };
        if pic.width == 0 || pic.height == 0 {
            let reader = guess_image_reader(data_slice);
            // SAFETY: `data` points to `data_size` initialized bytes, `pic` is initialized, and
            // `metadata_ptr` is either null or points to an initialized `Metadata`.
            ok = if let Some(reader_fn) = reader {
                unsafe { reader_fn(data, data_size, pic, keep_alpha, metadata_ptr) }
            } else {
                0
            };
        } else {
            // If image size is specified, infer it as YUV format.
            // SAFETY: `pic` is an initialized `WebPPicture` with positive `width` and `height`.
            ok = unsafe { read_yuv(data_slice, pic) };
        }
    }
    if ok == 0 {
        eprint_bytes("Error! Could not process file ", filename.to_bytes(), "\n");
    }
    WebPFree(data as *mut c_void);
    ok
}

fn alloc_extra_info(pic: &mut WebPPicture) -> *mut u8 {
    let mb_w = (pic.width + 15) / 16;
    let mb_h = (pic.height + 15) / 16;
    let size = (mb_w as usize).saturating_mul(mb_h as usize).saturating_mul(size_of::<u8>());
    let buf = WebPMalloc(size).cast::<u8>();
    if !buf.is_null() && size > 0 {
        // SAFETY: `buf` points to `size` writable bytes allocated by `WebPMalloc`. Zeroing avoids
        // creating `&mut u8` references to uninitialized bytes inside encoder extra-info writers.
        unsafe { ptr::write_bytes(buf, 0, size) };
    }
    pic.extra_info = buf;
    buf
}

fn print_byte_count(bytes: &[c_int; 4], total_size: c_int, mut totals: Option<&mut [c_int; 4]>) {
    let mut total: c_int = 0;
    for s in 0..4 {
        let _ = write!(io::stderr(), "| {:7} ", bytes[s]);
        total += bytes[s];
        if let Some(totals_arr) = totals.as_deref_mut() {
            totals_arr[s] += bytes[s];
        }
    }
    let pct = f64::from(100.0_f32 * (total as f32) / (total_size as f32));
    let _ = writeln!(io::stderr(), "| {:7}  ({:.1}%)", total, pct);
}

fn print_percents(counts: &[c_int; 4]) {
    let total = counts[0] + counts[1] + counts[2] + counts[3];
    for &count in counts {
        let pct = (100.0 * f64::from(count) / f64::from(total) + 0.5) as c_int;
        let _ = write!(io::stderr(), "|     {:3}%", pct);
    }
    let _ = writeln!(io::stderr(), "| {:7}", total);
}

fn print_values(values: &[c_int; 4]) {
    for &val in values {
        let _ = write!(io::stderr(), "| {:7} ", val);
    }
    let _ = writeln!(io::stderr(), "|");
}

fn print_full_lossless_info(stats: &WebPAuxStats, description: &str) {
    let _ = writeln!(
        io::stderr(),
        "Lossless-{description} compressed size: {} bytes",
        stats.lossless_size
    );
    let _ = writeln!(
        io::stderr(),
        "  * Header size: {} bytes, image data size: {}",
        stats.lossless_hdr_size,
        stats.lossless_data_size
    );
    if stats.lossless_features != 0 {
        let _ = write!(io::stderr(), "  * Lossless features used:");
        if (stats.lossless_features & 1) != 0 {
            let _ = write!(io::stderr(), " PREDICTION");
        }
        if (stats.lossless_features & 2) != 0 {
            let _ = write!(io::stderr(), " CROSS-COLOR-TRANSFORM");
        }
        if (stats.lossless_features & 4) != 0 {
            let _ = write!(io::stderr(), " SUBTRACT-GREEN");
        }
        if (stats.lossless_features & 8) != 0 {
            let _ = write!(io::stderr(), " PALETTE");
        }
        let _ = writeln!(io::stderr());
    }
    let _ = write!(io::stderr(), "  * Precision Bits: histogram={}", stats.histogram_bits);
    if (stats.lossless_features & 1) != 0 {
        let _ = write!(io::stderr(), " prediction={}", stats.transform_bits);
    }
    if (stats.lossless_features & 2) != 0 {
        let _ = write!(io::stderr(), " cross-color={}", stats.cross_color_transform_bits);
    }
    let _ = writeln!(io::stderr(), " cache={}", stats.cache_bits);
    if stats.palette_size > 0 {
        let _ = writeln!(io::stderr(), "  * Palette size:   {}", stats.palette_size);
    }
}

/// Prints lossless compression statistics for `pic` to `stderr`.
///
/// # Safety
///
/// - `pic.stats` must be a valid non-null pointer to an initialized `WebPAuxStats`.
unsafe fn print_extra_info_lossless(pic: &WebPPicture, short_output: c_int, file_name: &CStr) {
    // SAFETY: Caller guarantees `pic.stats` points to a valid `WebPAuxStats`.
    let stats = unsafe { &*pic.stats };
    if short_output != 0 {
        let _ = writeln!(io::stderr(), "{:7} {:2.2}", stats.coded_size, f64::from(stats.psnr[3]));
    } else {
        let bpp = f64::from(
            8.0_f32 * (stats.coded_size as f32) / (pic.width as f32) / (pic.height as f32),
        );
        eprint_bytes("File:      ", file_name.to_bytes(), "\n");
        let _ = writeln!(io::stderr(), "Dimension: {} x {}", pic.width, pic.height);
        let _ = writeln!(io::stderr(), "Output:    {} bytes ({:.2} bpp)", stats.coded_size, bpp);
        print_full_lossless_info(stats, "ARGB");
    }
}

/// Prints lossy compression statistics for `pic` to `stderr`.
///
/// # Safety
///
/// - `pic.stats` must be a valid non-null pointer to an initialized `WebPAuxStats`.
unsafe fn print_extra_info_lossy(
    pic: &WebPPicture,
    short_output: c_int,
    full_details: c_int,
    file_name: &CStr,
) {
    // SAFETY: Caller guarantees `pic.stats` points to a valid `WebPAuxStats`.
    let stats = unsafe { &*pic.stats };
    if short_output != 0 {
        let _ = writeln!(io::stderr(), "{:7} {:2.2}", stats.coded_size, f64::from(stats.psnr[3]));
    } else {
        let num_i4 = stats.block_count[0];
        let num_i16 = stats.block_count[1];
        let num_skip = stats.block_count[2];
        let total = num_i4 + num_i16;
        let alpha_suffix = if stats.alpha_data_size != 0 { " (with alpha)" } else { "" };
        let bpp = f64::from(
            8.0_f32 * (stats.coded_size as f32) / (pic.width as f32) / (pic.height as f32),
        );
        eprint_bytes("File:      ", file_name.to_bytes(), "\n");
        let _ = writeln!(io::stderr(), "Dimension: {} x {}{alpha_suffix}", pic.width, pic.height);
        let _ = writeln!(
            io::stderr(),
            "Output:    {} bytes Y-U-V-All-PSNR {:2.2} {:2.2} {:2.2}   {:2.2} dB\n           ({:.2} bpp)",
            stats.coded_size,
            f64::from(stats.psnr[0]),
            f64::from(stats.psnr[1]),
            f64::from(stats.psnr[2]),
            f64::from(stats.psnr[3]),
            bpp,
        );
        if total > 0 {
            let mut totals: [c_int; 4] = [0, 0, 0, 0];
            let _ = writeln!(
                io::stderr(),
                "block count:  intra4:     {:6}  ({:.2}%)\n              intra16:    {:6}  ({:.2}%)\n              skipped:    {:6}  ({:.2}%)",
                num_i4,
                f64::from(100.0_f32 * (num_i4 as f32) / (total as f32)),
                num_i16,
                f64::from(100.0_f32 * (num_i16 as f32) / (total as f32)),
                num_skip,
                f64::from(100.0_f32 * (num_skip as f32) / (total as f32)),
            );
            let _ = writeln!(
                io::stderr(),
                "bytes used:  header:         {:6}  ({:.1}%)\n             mode-partition: {:6}  ({:.1}%)",
                stats.header_bytes[0],
                f64::from(100.0_f32 * (stats.header_bytes[0] as f32) / (stats.coded_size as f32)),
                stats.header_bytes[1],
                f64::from(100.0_f32 * (stats.header_bytes[1] as f32) / (stats.coded_size as f32)),
            );
            if stats.alpha_data_size > 0 {
                let _ = writeln!(
                    io::stderr(),
                    "             transparency:   {:6} ({:.1} dB)",
                    stats.alpha_data_size,
                    f64::from(stats.psnr[4]),
                );
            }
            let _ = writeln!(
                io::stderr(),
                " Residuals bytes  |segment 1|segment 2|segment 3|segment 4|  total"
            );
            if full_details != 0 {
                let _ = write!(io::stderr(), "  intra4-coeffs:  ");
                print_byte_count(&stats.residual_bytes[0], stats.coded_size, Some(&mut totals));
                let _ = write!(io::stderr(), " intra16-coeffs:  ");
                print_byte_count(&stats.residual_bytes[1], stats.coded_size, Some(&mut totals));
                let _ = write!(io::stderr(), "  chroma coeffs:  ");
                print_byte_count(&stats.residual_bytes[2], stats.coded_size, Some(&mut totals));
            }
            let _ = write!(io::stderr(), "    macroblocks:  ");
            print_percents(&stats.segment_size);
            let _ = write!(io::stderr(), "      quantizer:  ");
            print_values(&stats.segment_quant);
            let _ = write!(io::stderr(), "   filter level:  ");
            print_values(&stats.segment_level);
            if full_details != 0 {
                let _ = writeln!(
                    io::stderr(),
                    "------------------+---------+---------+---------+---------+-----------------"
                );
                let _ = write!(io::stderr(), " segments total:  ");
                print_byte_count(&totals, stats.coded_size, None);
            }
        }
        if stats.lossless_size > 0 {
            print_full_lossless_info(stats, "alpha");
        }
    }
}

/// Prints the per-macroblock `extra_info` map for `pic` to `stderr`.
///
/// # Safety
///
/// - When `!pic.extra_info.is_null()`, `pic.extra_info` must point to at least `((pic.width + 15) /
///   16) * ((pic.height + 15) / 16)` initialized bytes.
unsafe fn print_map_info(pic: &WebPPicture) {
    if !pic.extra_info.is_null() {
        let mb_w = (pic.width + 15) / 16;
        let mb_h = (pic.height + 15) / 16;
        let info_type = pic.extra_info_type;
        for y in 0..mb_h {
            for x in 0..mb_w {
                // SAFETY: `alloc_extra_info` allocated `mb_w * mb_h` bytes at `pic.extra_info`.
                let c = unsafe { *pic.extra_info.add((x + y * mb_w) as usize) } as usize;
                match info_type {
                    1 => {
                        // intra4/intra16
                        let ch = b"+.".get(c).copied().unwrap_or(0) as char;
                        let _ = write!(io::stderr(), "{ch}");
                    }
                    2 => {
                        // segments
                        let ch = b".-*X".get(c).copied().unwrap_or(0) as char;
                        let _ = write!(io::stderr(), "{ch}");
                    }
                    3 => {
                        // quantizers
                        let _ = write!(io::stderr(), "{c:02} ");
                    }
                    6 | 7 => {
                        let _ = write!(io::stderr(), "{c:3} ");
                    }
                    _ => {
                        let _ = write!(io::stderr(), "0x{c:02x} ");
                    }
                }
            }
            let _ = writeln!(io::stderr());
        }
    }
}

//------------------------------------------------------------------------------

/// `WebPWriterFunction` callback that writes `data_size` bytes from `data` to the `FILE*` in
/// `(*pic).custom_ptr`.
///
/// # Safety
///
/// - `pic` must be a valid pointer to a `WebPPicture` whose `custom_ptr` is a valid, open `FILE*`.
/// - When `data_size != 0`, `data` must point to at least `data_size` initialized bytes.
unsafe extern "C" fn my_writer(
    data: *const u8,
    data_size: size_t,
    pic: *const WebPPicture,
) -> c_int {
    // SAFETY: `pic` is valid during `WebPEncode`, `pic.custom_ptr` is an open `FILE*`, and `data`
    // points to `data_size` bytes when `data_size != 0`.
    unsafe {
        let out = (*pic).custom_ptr.cast::<FILE>();
        if data_size != 0 {
            #[cfg(test)]
            if out == get_stdout() {
                let captured = TEST_STDOUT.with(|buf| {
                    if let Some(vec) = buf.borrow_mut().as_mut() {
                        vec.extend_from_slice(slice::from_raw_parts(data, data_size));
                        true
                    } else {
                        false
                    }
                });
                if captured {
                    return 1;
                }
            }
            c_int::from(fwrite(data.cast::<c_void>(), data_size, 1, out) == 1)
        } else {
            1
        }
    }
}

/// Dumps a picture as a PGM file using the IMC4 layout.
///
/// # Safety
///
/// - `picture` must have valid YUVA plane pointers (`y`, `u`, `v`, and `a` if transparent) matching
///   `picture.width`, `picture.height`, and their respective strides.
unsafe fn dump_picture(picture: &WebPPicture, pgm_name: &CStr) -> c_int {
    let mut ok: c_int = 0;
    let uv_width = (picture.width + 1) / 2;
    let uv_height = (picture.height + 1) / 2;
    let stride = (picture.width + 1) & !1;
    let mut src_y: *const u8 = picture.y;
    let mut src_u: *const u8 = picture.u;
    let mut src_v: *const u8 = picture.v;
    let mut src_a: *const u8 = picture.a;
    let alpha_height = if WebPPictureHasTransparency(picture) != 0 { picture.height } else { 0 };
    let height = picture.height + uv_height + alpha_height;
    let f = fopen_wb(pgm_name);
    if f.is_null() {
        return 0;
    }
    // SAFETY: `f` is a valid open `FILE*` and the format string matches `(c_int, c_int)`.
    unsafe {
        libc::fprintf(f, c"P5\n%d %d\n255\n".as_ptr(), stride, height);
    }
    let mut write_ok = true;
    for _ in 0..picture.height {
        // SAFETY: `src_y` points to at least `picture.width` bytes and `f` is an open `FILE*`.
        if unsafe { fwrite(src_y.cast::<c_void>(), picture.width as size_t, 1, f) } != 1 {
            write_ok = false;
            break;
        }
        if (picture.width & 1) != 0 {
            // SAFETY: `f` is an open `FILE*`.
            unsafe {
                fputc(0, f); // pad
            }
        }
        // SAFETY: Advancing by `y_stride` stays within or one row past the allocated Y plane.
        src_y = unsafe { src_y.offset(picture.y_stride as isize) };
    }
    if write_ok {
        for _ in 0..uv_height {
            // SAFETY: `src_u` and `src_v` each point to at least `uv_width` bytes and `f` is an
            // open `FILE*`.
            if unsafe { fwrite(src_u.cast::<c_void>(), uv_width as size_t, 1, f) } != 1
                || unsafe { fwrite(src_v.cast::<c_void>(), uv_width as size_t, 1, f) } != 1
            {
                write_ok = false;
                break;
            }
            // SAFETY: Advancing by `uv_stride` stays within or one row past the allocated U/V
            // planes.
            src_u = unsafe { src_u.offset(picture.uv_stride as isize) };
            // SAFETY: Same as `src_u` above.
            src_v = unsafe { src_v.offset(picture.uv_stride as isize) };
        }
    }
    if write_ok {
        for _ in 0..alpha_height {
            // SAFETY: `src_a` points to at least `picture.width` bytes and `f` is an open `FILE*`.
            if unsafe { fwrite(src_a.cast::<c_void>(), picture.width as size_t, 1, f) } != 1 {
                write_ok = false;
                break;
            }
            if (picture.width & 1) != 0 {
                // SAFETY: `f` is an open `FILE*`.
                unsafe {
                    fputc(0, f); // pad
                }
            }
            // SAFETY: Advancing by `a_stride` stays within or one row past the allocated alpha
            // plane.
            src_a = unsafe { src_a.offset(picture.a_stride as isize) };
        }
    }
    if write_ok {
        ok = 1;
    }
    // SAFETY: `f` is an open `FILE*` not used after `fclose`.
    unsafe {
        fclose(f);
    }
    ok
}

// -----------------------------------------------------------------------------
// Metadata writing.

const METADATA_EXIF: c_int = 1 << 0;
const METADATA_ICC: c_int = 1 << 1;
const METADATA_XMP: c_int = 1 << 2;
const METADATA_ALL: c_int = METADATA_EXIF | METADATA_ICC | METADATA_XMP;

const CHUNK_HEADER_SIZE: usize = 8;
const TAG_SIZE: usize = 4;

fn print_metadata_info(metadata: &Metadata, metadata_written: c_int) {
    if metadata_written == 0 {
        return;
    }

    let _ = writeln!(io::stderr(), "Metadata:");
    if (metadata_written & METADATA_ICC) != 0 {
        let _ = writeln!(io::stderr(), "  * ICC profile:  {:6} bytes", metadata.iccp.size as c_int);
    }
    if (metadata_written & METADATA_EXIF) != 0 {
        let _ = writeln!(io::stderr(), "  * EXIF data:    {:6} bytes", metadata.exif.size as c_int);
    }
    if (metadata_written & METADATA_XMP) != 0 {
        let _ = writeln!(io::stderr(), "  * XMP data:     {:6} bytes", metadata.xmp.size as c_int);
    }
}

/// Outputs, in little endian, `num` bytes from `val` to `out`.
///
/// # Safety
///
/// - `out` must be a valid open `FILE*` writable for `num` bytes.
unsafe fn write_le(out: *mut FILE, mut val: u32, num: usize) -> bool {
    let mut buf = [0u8; 4];
    assert!(num <= buf.len(), "num must be <= {}, got {num}", buf.len());
    for slot in buf.iter_mut().take(num) {
        *slot = (val & 0xff) as u8;
        val >>= 8;
    }
    // SAFETY: `out` is a valid open `FILE*` and `buf` holds `num <= 4` initialized bytes.
    unsafe { fwrite(buf.as_ptr().cast::<c_void>(), num, 1, out) == 1 }
}

/// Outputs, in little endian, 3 bytes from `val` to `out`.
///
/// # Safety
///
/// - `out` must be a valid open `FILE*` writable for 3 bytes.
unsafe fn write_le24(out: *mut FILE, val: u32) -> bool {
    // SAFETY: Caller guarantees `out` is a valid open `FILE*`.
    unsafe { write_le(out, val, 3) }
}

/// Outputs, in little endian, 4 bytes from `val` to `out`.
///
/// # Safety
///
/// - `out` must be a valid open `FILE*` writable for 4 bytes.
unsafe fn write_le32(out: *mut FILE, val: u32) -> bool {
    // SAFETY: Caller guarantees `out` is a valid open `FILE*`.
    unsafe { write_le(out, val, 4) }
}

/// Writes a RIFF metadata chunk with tag `fourcc` and contents `payload` to `out`.
///
/// # Safety
///
/// - `out` must be a valid open `FILE*`.
/// - `payload.bytes` must point to at least `payload.size` initialized bytes.
unsafe fn write_metadata_chunk(
    out: *mut FILE,
    fourcc: &[u8; 4],
    payload: &MetadataPayload,
) -> bool {
    let zero: u8 = 0;
    let need_padding: size_t = payload.size & 1;
    // SAFETY: `out` is a valid open `FILE*`, `fourcc` is 4 bytes, and `payload.bytes` points to
    // `payload.size` initialized bytes (checked by `update_flags_and_size`).
    unsafe {
        let mut ok = fwrite(fourcc.as_ptr().cast::<c_void>(), TAG_SIZE, 1, out) == 1;
        ok = ok && write_le32(out, payload.size as u32);
        ok = ok && fwrite(payload.bytes.cast::<c_void>(), payload.size, 1, out) == 1;
        ok && fwrite((&raw const zero).cast::<c_void>(), need_padding, need_padding, out)
            == need_padding
    }
}

/// Sets `flag` in `vp8x_flags` and updates `metadata_size` with the size of the
/// chunk if there is metadata and `keep` is true.
fn update_flags_and_size(
    payload: &MetadataPayload,
    keep: bool,
    flag: u32,
    vp8x_flags: &mut u32,
    metadata_size: &mut u64,
) -> bool {
    if keep && !payload.bytes.is_null() && payload.size > 0 {
        *vp8x_flags |= flag;
        *metadata_size = metadata_size.wrapping_add(
            CHUNK_HEADER_SIZE.wrapping_add(payload.size).wrapping_add(payload.size & 1) as u64,
        );
        return true;
    }
    false
}

/// Writes a WebP file using the image contained in `memory_writer` and the
/// metadata from `metadata`. Metadata is controlled by `keep_metadata` and the
/// availability in `metadata`. Returns true on success.
/// For details see doc/webp-container-spec.txt#extended-file-format.
///
/// # Safety
///
/// - `out` must be a valid open `FILE*`.
/// - `memory_writer.mem` must point to at least `memory_writer.size` mutable, initialized bytes.
/// - Any non-null `metadata` payload (`exif`, `iccp`, `xmp`) with `size > 0` must point to at least
///   `size` initialized bytes.
unsafe fn write_webp_with_metadata(
    out: *mut FILE,
    picture: &WebPPicture,
    memory_writer: &WebPMemoryWriter,
    metadata: &Metadata,
    keep_metadata: c_int,
    metadata_written: &mut c_int,
) -> bool {
    const VP8X_HEADER: &[u8; 8] = b"VP8X\x0a\x00\x00\x00";
    const ALPHA_FLAG: u32 = 0x10;
    const EXIF_FLAG: u32 = 0x08;
    const ICCP_FLAG: u32 = 0x20;
    const XMP_FLAG: u32 = 0x04;
    const RIFF_HEADER_SIZE: usize = 12;
    const MAX_CHUNK_PAYLOAD: usize = !0usize - CHUNK_HEADER_SIZE - 1;
    const MIN_SIZE: usize = RIFF_HEADER_SIZE + CHUNK_HEADER_SIZE;

    let mut flags: u32 = 0;
    let mut metadata_size: u64 = 0;
    let write_exif = update_flags_and_size(
        &metadata.exif,
        (keep_metadata & METADATA_EXIF) != 0,
        EXIF_FLAG,
        &mut flags,
        &mut metadata_size,
    );
    let write_iccp = update_flags_and_size(
        &metadata.iccp,
        (keep_metadata & METADATA_ICC) != 0,
        ICCP_FLAG,
        &mut flags,
        &mut metadata_size,
    );
    let write_xmp = update_flags_and_size(
        &metadata.xmp,
        (keep_metadata & METADATA_XMP) != 0,
        XMP_FLAG,
        &mut flags,
        &mut metadata_size,
    );
    let mut webp = memory_writer.mem;
    let mut webp_size = memory_writer.size;

    *metadata_written = 0;

    if webp_size < MIN_SIZE {
        return false;
    }
    if ((webp_size - CHUNK_HEADER_SIZE) as u64).saturating_add(metadata_size)
        > MAX_CHUNK_PAYLOAD as u64
    {
        let _ = writeln!(
            io::stderr(),
            "Error! Addition of metadata would exceed container size limit."
        );
        return false;
    }

    if metadata_size > 0 {
        const VP8X_CHUNK_SIZE: usize = 18;
        // SAFETY: `webp` points to `webp_size >= MIN_SIZE` (20) mutable bytes in `memory_writer`,
        // and `out` is a valid open `FILE*`.
        unsafe {
            let has_vp8x = slice::from_raw_parts(webp.add(RIFF_HEADER_SIZE), TAG_SIZE) == b"VP8X";
            let riff_size = ((webp_size - CHUNK_HEADER_SIZE) as u64
                + if has_vp8x { 0 } else { VP8X_CHUNK_SIZE as u64 }
                + metadata_size) as u32;
            // RIFF
            let mut ok = fwrite(webp.cast::<c_void>(), TAG_SIZE, 1, out) == 1;
            // RIFF size (file header size is not recorded)
            ok = ok && write_le32(out, riff_size);
            webp = webp.add(CHUNK_HEADER_SIZE);
            webp_size -= CHUNK_HEADER_SIZE;
            // WEBP
            ok = ok && fwrite(webp.cast::<c_void>(), TAG_SIZE, 1, out) == 1;
            webp = webp.add(TAG_SIZE);
            webp_size -= TAG_SIZE;
            if has_vp8x {
                // update the existing VP8X flags
                if webp_size < VP8X_CHUNK_SIZE {
                    return false;
                }
                *webp.add(CHUNK_HEADER_SIZE) |= (flags & 0xff) as u8;
                ok = ok && fwrite(webp.cast::<c_void>(), VP8X_CHUNK_SIZE, 1, out) == 1;
                webp = webp.add(VP8X_CHUNK_SIZE);
                webp_size -= VP8X_CHUNK_SIZE;
            } else {
                let is_lossless = slice::from_raw_parts(webp, TAG_SIZE) == b"VP8L";
                if is_lossless && webp_size > CHUNK_HEADER_SIZE + 4 {
                    // Presence of alpha is stored in the 37th bit (29th after the
                    // signature) of VP8L data.
                    if (*webp.add(CHUNK_HEADER_SIZE + 4) & (1 << 4)) != 0 {
                        flags |= ALPHA_FLAG;
                    }
                }
                ok = ok
                    && fwrite(VP8X_HEADER.as_ptr().cast::<c_void>(), CHUNK_HEADER_SIZE, 1, out)
                        == 1;
                ok = ok && write_le32(out, flags);
                ok = ok && write_le24(out, (picture.width - 1) as u32);
                ok = ok && write_le24(out, (picture.height - 1) as u32);
            }
            if write_iccp {
                ok = ok && write_metadata_chunk(out, b"ICCP", &metadata.iccp);
                *metadata_written |= METADATA_ICC;
            }
            // Image
            ok = ok && fwrite(webp.cast::<c_void>(), webp_size, 1, out) == 1;
            if write_exif {
                ok = ok && write_metadata_chunk(out, b"EXIF", &metadata.exif);
                *metadata_written |= METADATA_EXIF;
            }
            if write_xmp {
                ok = ok && write_metadata_chunk(out, b"XMP ", &metadata.xmp);
                *metadata_written |= METADATA_XMP;
            }
            return ok;
        }
    }

    // No metadata, just write the original image file.
    // SAFETY: `webp` points to `webp_size` bytes and `out` is a valid open `FILE*`.
    unsafe { fwrite(webp.cast::<c_void>(), webp_size, 1, out) == 1 }
}

//------------------------------------------------------------------------------
// Resize

#[derive(Copy, Clone, Default, Eq, PartialEq)]
enum ResizeMode {
    DownOnly,
    UpOnly,
    #[default]
    Always,
}

fn apply_resize_mode(
    resize_mode: ResizeMode,
    pic: &WebPPicture,
    resize_w: &mut c_int,
    resize_h: &mut c_int,
) {
    let src_w = pic.width;
    let src_h = pic.height;
    let dst_w = *resize_w;
    let dst_h = *resize_h;

    if resize_mode == ResizeMode::DownOnly {
        if (dst_w == 0 && src_h <= dst_h)
            || (dst_h == 0 && src_w <= dst_w)
            || (src_w <= dst_w && src_h <= dst_h)
        {
            *resize_w = 0;
            *resize_h = 0;
        }
    } else if resize_mode == ResizeMode::UpOnly && src_w >= dst_w && src_h >= dst_h {
        *resize_w = 0;
        *resize_h = 0;
    }
}

//------------------------------------------------------------------------------

/// `WebPProgressHook` callback that prints encoding progress to `stderr`.
///
/// # Safety
///
/// - When `picture` is non-null, it must be properly aligned for `WebPPicture`, point within a
///   single live allocation, and be valid for reads of `(*picture).user_data` with no concurrent
///   writes to `(*picture).user_data` for the duration of this call.
/// - When `picture` is non-null and `(*picture).user_data` is non-null, `(*picture).user_data`
///   must point to a NUL-terminated C string within a single live allocation of at most
///   `isize::MAX` bytes, valid for reads and not mutated by any alias for the duration of this
///   call.
unsafe extern "C" fn progress_report(percent: c_int, picture: *const WebPPicture) -> c_int {
    // Rust-only hardening (not in `cwebp.c`): guard null `picture` and `user_data`.
    if picture.is_null() {
        return 1;
    }
    // SAFETY: `picture` was checked non-null above. By this function's `# Safety` contract,
    // `picture` is properly aligned for `WebPPicture`, valid for reads of `(*picture).user_data`
    // within a single live allocation, and not concurrently written during this call.
    let user_data = unsafe { (*picture).user_data };
    if user_data.is_null() {
        return 1;
    }
    // SAFETY: `user_data` was checked non-null above, and `c_char` has alignment 1. By this
    // function's `# Safety` contract, `user_data` points to a NUL-terminated C string within a
    // single live allocation of at most `isize::MAX` bytes, valid for reads and unmutated for
    // the duration of `name` (used only by `eprint_bytes` before returning).
    let name = unsafe { CStr::from_ptr(user_data.cast::<c_char>()) };
    eprint_bytes("[", name.to_bytes(), &format!("]: {percent:3} %      \r"));
    let _ = io::stderr().flush();
    1 // all ok
}

//------------------------------------------------------------------------------

fn help_short() {
    write_stdout(format_args!("Usage:\n\n"));
    write_stdout(format_args!("   cwebp [options] -q quality input.png -o output.webp\n\n"));
    write_stdout(format_args!("where quality is between 0 (poor) to 100 (very good).\n"));
    write_stdout(format_args!("Typical value is around 80.\n\n"));
    write_stdout(format_args!("Try -longhelp for an exhaustive list of advanced options.\n"));
}

fn help_long() {
    write_stdout(format_args!("Usage:\n"));
    write_stdout(format_args!(" cwebp [-preset <...>] [options] in_file [-o out_file]\n\n"));
    write_stdout(format_args!(
        "If input size (-s) for an image is not specified, it is\n\
         assumed to be a PNG, JPEG, TIFF or WebP file.\n"
    ));
    write_stdout(format_args!("Note: Animated PNG and WebP files are not supported.\n"));
    #[cfg(feature = "have_wincodec")]
    write_stdout(format_args!(
        "Windows builds can take as input any of the files handled by WIC.\n"
    ));
    write_stdout(format_args!("\nOptions:\n"));
    write_stdout(format_args!("  -h / -help ............. short help\n"));
    write_stdout(format_args!("  -H / -longhelp ......... long help\n"));
    write_stdout(format_args!(
        "  -q <float> ............. quality factor (0:small..100:big), default=75\n"
    ));
    write_stdout(format_args!(
        "  -alpha_q <int> ......... transparency-compression quality (0..100),\n\
         \x20                          default=100\n"
    ));
    write_stdout(format_args!("  -preset <string> ....... preset setting, one of:\n"));
    write_stdout(format_args!("                            default, photo, picture,\n"));
    write_stdout(format_args!("                            drawing, icon, text\n"));
    write_stdout(format_args!("     -preset must come first, as it overwrites other parameters\n"));
    write_stdout(format_args!(
        "  -z <int> ............... activates lossless preset with given\n\
         \x20                          level in [0:fast, ..., 9:slowest]\n"
    ));
    write_stdout(format_args!("\n"));
    write_stdout(format_args!(
        "  -m <int> ............... compression method (0=fast, 6=slowest), default=4\n"
    ));
    write_stdout(format_args!(
        "  -segments <int> ........ number of segments to use (1..4), default=4\n"
    ));
    write_stdout(format_args!("  -size <int> ............ target size (in bytes)\n"));
    write_stdout(format_args!("  -psnr <float> .......... target PSNR (in dB. typically: 42)\n"));
    write_stdout(format_args!("\n"));
    write_stdout(format_args!("  -s <int> <int> ......... input size (width x height) for YUV\n"));
    write_stdout(format_args!(
        "  -sns <int> ............. spatial noise shaping (0:off, 100:max), default=50\n"
    ));
    write_stdout(format_args!(
        "  -f <int> ............... filter strength (0=off..100), default=60\n"
    ));
    write_stdout(format_args!(
        "  -sharpness <int> ....... filter sharpness (0:most .. 7:least sharp), default=0\n"
    ));
    write_stdout(format_args!(
        "  -strong ................ use strong filter instead of simple (default)\n"
    ));
    write_stdout(format_args!("  -nostrong .............. use simple filter instead of strong\n"));
    write_stdout(format_args!(
        "  -sharp_yuv ............. use sharper (and slower) RGB->YUV conversion\n"
    ));
    write_stdout(format_args!(
        "  -partition_limit <int> . limit quality to fit the 512k limit on\n"
    ));
    write_stdout(format_args!(
        "                           the first partition (0=no degradation ... 100=full)\n"
    ));
    write_stdout(format_args!("  -pass <int> ............ analysis pass number (1..10)\n"));
    write_stdout(format_args!(
        "  -qrange <min> <max> .... specifies the permissible quality range\n\
         \x20                          (default: 0 100)\n"
    ));
    write_stdout(format_args!(
        "  -crop <x> <y> <w> <h> .. crop picture with the given rectangle\n"
    ));
    write_stdout(format_args!(
        "  -resize <w> <h> ........ resize picture (*after* any cropping)\n"
    ));
    write_stdout(format_args!(
        "  -resize_mode <string> .. one of: up_only, down_only, always (default)\n"
    ));
    write_stdout(format_args!("  -mt .................... use multi-threading if available\n"));
    write_stdout(format_args!(
        "  -low_memory ............ reduce memory usage (slower encoding)\n"
    ));
    write_stdout(format_args!("  -map <int> ............. print map of extra info\n"));
    write_stdout(format_args!("  -print_psnr ............ prints averaged PSNR distortion\n"));
    write_stdout(format_args!("  -print_ssim ............ prints averaged SSIM distortion\n"));
    write_stdout(format_args!("  -print_lsim ............ prints local-similarity distortion\n"));
    write_stdout(format_args!(
        "  -d <file.pgm> .......... dump the compressed output (PGM file)\n"
    ));
    write_stdout(format_args!(
        "  -alpha_method <int> .... transparency-compression method (0..1), default=1\n"
    ));
    write_stdout(format_args!(
        "  -alpha_filter <string> . predictive filtering for alpha plane,\n"
    ));
    write_stdout(format_args!("                           one of: none, fast (default) or best\n"));
    write_stdout(format_args!(
        "  -exact ................. preserve RGB values in transparent area, default=off\n"
    ));
    write_stdout(format_args!(
        "  -blend_alpha <hex> ..... blend colors against background color\n\
         \x20                          expressed as RGB values written in\n\
         \x20                          hexadecimal, e.g. 0xc0e0d0 for red=0xc0\n\
         \x20                          green=0xe0 and blue=0xd0\n"
    ));
    write_stdout(format_args!("  -noalpha ............... discard any transparency information\n"));
    write_stdout(format_args!(
        "  -lossless .............. encode image losslessly, default=off\n\
         \x20                          (see -exact for transparent pixels)\n"
    ));
    write_stdout(format_args!(
        "  -near_lossless <int> ... use near-lossless image preprocessing\n\
         \x20                          (0..100=off), default=100\n"
    ));
    write_stdout(format_args!("  -hint <string> ......... specify image characteristics hint,\n"));
    write_stdout(format_args!("                           one of: photo, picture or graph\n"));
    write_stdout(format_args!("\n"));
    write_stdout(format_args!("  -metadata <string> ..... comma separated list of metadata to\n"));
    write_stdout(format_args!(
        "                           copy from the input to the output if present.\n"
    ));
    write_stdout(format_args!(
        "                           Valid values: all, none (default), exif, icc, xmp\n"
    ));
    write_stdout(format_args!("\n"));
    write_stdout(format_args!("  -short ................. condense printed message\n"));
    write_stdout(format_args!("  -quiet ................. don't print anything\n"));
    write_stdout(format_args!("  -version ............... print version number and exit\n"));
    write_stdout(format_args!("  -noasm ................. disable all assembly optimizations\n"));
    write_stdout(format_args!(
        "  -v ..................... verbose, e.g. print encoding/decoding times\n"
    ));
    write_stdout(format_args!("  -progress .............. report encoding progress\n"));
    write_stdout(format_args!("\n"));
    write_stdout(format_args!("Experimental Options:\n"));
    write_stdout(format_args!("  -jpeg_like ............. roughly match expected JPEG size\n"));
    write_stdout(format_args!("  -af .................... auto-adjust filter strength\n"));
    write_stdout(format_args!("  -pre <int> ............. pre-processing filter\n"));
    write_stdout(format_args!("\n"));
    let formats = enabled_input_file_formats();
    write_stdout(format_args!("Supported input formats:\n  {formats}\n"));
}

//------------------------------------------------------------------------------
// Error messages

const ERROR_MESSAGES: [&str; 11] = [
    "OK",
    "OUT_OF_MEMORY: Out of memory allocating objects",
    "BITSTREAM_OUT_OF_MEMORY: Out of memory re-allocating byte buffer",
    "NULL_PARAMETER: NULL parameter passed to function",
    "INVALID_CONFIGURATION: configuration is invalid",
    "BAD_DIMENSION: Bad picture dimension. Maximum width and height allowed is 16383 pixels.",
    concat!(
        "PARTITION0_OVERFLOW: Partition #0 is too big to fit 512k.\n",
        "To reduce the size of this partition, try using less segments ",
        "with the -segments option, and eventually reduce the number of ",
        "header bits using -partition_limit. More details are available ",
        "in the manual (`man cwebp`)",
    ),
    "PARTITION_OVERFLOW: Partition is too big to fit 16M",
    "BAD_WRITE: Picture writer returned an I/O error",
    "FILE_TOO_BIG: File would be too big to fit in 4G",
    "USER_ABORT: encoding abort requested by user",
];

//------------------------------------------------------------------------------

/// Entry point matching C `main(int argc, const char* argv[])` in `cwebp.c`.
/// Returns EXIT_SUCCESS on success, EXIT_FAILURE on failure.
///
/// # Safety
///
/// - When `argc > 0` and `!argv.is_null()`, `argv` must point to at least `argc` valid, non-null,
///   NUL-terminated C strings.
/// - If `-noasm` is present in `argv`, this function mutates the global `VP8GetCPUInfo` function
///   pointer and must not be called concurrently with other `libwebp` encoding or decoding threads.
pub unsafe fn cwebp_main(argc: c_int, argv: *mut *const c_char) -> c_int {
    let mut metadata = Metadata::default();
    let mut memory_writer =
        WebPMemoryWriter { mem: ptr::null_mut(), size: 0, max_size: 0, pad: [0] };
    // SAFETY: `WebPPicture` is a `#[repr(C)]` struct of primitive integers, pointers, `#[repr(C)]`
    // enums with 0 variants, and `Option<extern "C" fn(...)>`, all valid when zero-initialized.
    let mut picture: WebPPicture = unsafe { MaybeUninit::zeroed().assume_init() };
    // SAFETY: Same as `picture` above.
    let mut original_picture: WebPPicture = unsafe { MaybeUninit::zeroed().assume_init() }; // when PSNR or SSIM is requested
    let mut config = WebPConfig::default();

    // SAFETY: `memory_writer` is a valid mutable local struct.
    unsafe {
        WebPMemoryWriterInit(&raw mut memory_writer);
    }
    if webp_picture_init(&raw mut picture) == 0
        || webp_picture_init(&raw mut original_picture) == 0
        || webp_config_init(&raw mut config) == 0
    {
        let _ = writeln!(io::stderr(), "Error! Version mismatch!");
        return EXIT_FAILURE;
    }

    if argc == 1 {
        help_short();
        return EXIT_FAILURE;
    }

    let mut out: *mut FILE = ptr::null_mut();
    let mut extra_info_alloc: *mut u8 = ptr::null_mut();

    // SAFETY: Caller upholds `cwebp_main`'s `argc`/`argv` and `-noasm` preconditions, and all
    // local structs and pointer outputs were initialized above.
    let return_value = unsafe {
        cwebp_main_inner(
            argc,
            argv,
            &mut config,
            &mut picture,
            &mut original_picture,
            &mut memory_writer,
            &mut metadata,
            &mut out,
            &mut extra_info_alloc,
        )
    };

    // SAFETY: All local structs were initialized above, and `out` is either null, `stdout`, or an
    // open `FILE*` returned by `fopen_wb`.
    unsafe {
        WebPMemoryWriterClear(&raw mut memory_writer);
        WebPFree(extra_info_alloc.cast::<c_void>());
        metadata.free();
        WebPPictureFree(&raw mut picture);
        WebPPictureFree(&raw mut original_picture);
        if !out.is_null() && out != get_stdout() {
            fclose(out);
        }
    }

    return_value
}

/// Inner implementation of `cwebp_main`, separated so early returns run `cwebp_main`'s cleanup
/// block (mirroring `goto Error;` in `cwebp.c`).
///
/// # Safety
///
/// - Same preconditions as [`cwebp_main`], plus `config`, `picture`, `original_picture`,
///   `memory_writer`, and `metadata` must be initialized, and `*out` / `*extra_info_alloc` must be
///   null on entry.
#[allow(clippy::too_many_arguments)]
unsafe fn cwebp_main_inner(
    argc: c_int,
    argv: *mut *const c_char,
    config: &mut WebPConfig,
    picture: &mut WebPPicture,
    original_picture: &mut WebPPicture,
    memory_writer: &mut WebPMemoryWriter,
    metadata: &mut Metadata,
    out: &mut *mut FILE,
    extra_info_alloc: &mut *mut u8,
) -> c_int {
    let mut in_file: *const c_char = ptr::null();
    let mut out_file: *const c_char = ptr::null();
    let mut dump_file: *const c_char = ptr::null();
    let mut short_output: c_int = 0;
    let mut quiet: c_int = 0;
    let mut verbose: c_int = 0;
    let mut keep_alpha: c_int = 1;
    let mut blend_alpha: c_int = 0;
    let mut background_color: u32 = 0x00ff_ffff;
    let mut crop: c_int = 0;
    let mut crop_x: c_int = 0;
    let mut crop_y: c_int = 0;
    let mut crop_w: c_int = 0;
    let mut crop_h: c_int = 0;
    let mut resize_w: c_int = 0;
    let mut resize_h: c_int = 0;
    let mut resize_mode = ResizeMode::default();
    let mut lossless_preset: c_int = 6;
    let mut use_lossless_preset: c_int = -1; // -1=unset, 0=don't use, 1=use it
    let mut show_progress: c_int = 0;
    let mut keep_metadata: c_int = 0;
    let mut metadata_written: c_int = 0;
    let mut print_distortion: c_int = -1; // -1=off, 0=PSNR, 1=SSIM, 2=LSIM

    // SAFETY: `WebPAuxStats` is a `#[repr(C)]` struct of primitive integers and floats, all valid
    // when zero-initialized.
    let mut stats: WebPAuxStats = unsafe { MaybeUninit::zeroed().assume_init() };
    let mut stop_watch = Stopwatch::default();

    let argv_slice: &[*const c_char] = if argc > 0 && !argv.is_null() {
        // SAFETY: Caller guarantees `argv` points to `argc` valid `*const c_char` pointers.
        unsafe { slice::from_raw_parts(argv.cast_const(), argc as usize) }
    } else {
        &[]
    };
    let argc_usize = argv_slice.len();

    let mut c: usize = 1;
    while c < argc_usize {
        let mut parse_error: c_int = 0;
        // SAFETY: Every `argv_slice[c]` is a valid NUL-terminated C string.
        let arg_bytes = unsafe { CStr::from_ptr(argv_slice[c]) }.to_bytes();

        match arg_bytes {
            b"-h" | b"-help" => {
                help_short();
                return EXIT_SUCCESS;
            }
            b"-H" | b"-longhelp" => {
                help_long();
                return EXIT_SUCCESS;
            }
            b"-o" if c + 1 < argc_usize => {
                c += 1;
                out_file = argv_slice[c];
            }
            b"-d" if c + 1 < argc_usize => {
                c += 1;
                dump_file = argv_slice[c];
                config.show_compressed = 1;
            }
            b"-print_psnr" => {
                config.show_compressed = 1;
                print_distortion = 0;
            }
            b"-print_ssim" => {
                config.show_compressed = 1;
                print_distortion = 1;
            }
            b"-print_lsim" => {
                config.show_compressed = 1;
                print_distortion = 2;
            }
            b"-short" => {
                short_output += 1;
            }
            b"-s" if c + 2 < argc_usize => {
                // SAFETY: `argv_slice[c + 1]` and `argv_slice[c + 2]` are valid C strings.
                unsafe {
                    c += 1;
                    picture.width = ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error);
                    c += 1;
                    picture.height = ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error);
                }
                let max_dim = c_int::from(WEBP_MAX_DIMENSION);
                if picture.width > max_dim
                    || picture.width < 0
                    || picture.height > max_dim
                    || picture.height < 0
                {
                    let _ = writeln!(
                        io::stderr(),
                        "Specified dimension ({} x {}) is out of range.",
                        picture.width,
                        picture.height
                    );
                    return EXIT_FAILURE;
                }
            }
            b"-m" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                config.method = unsafe { ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error) };
                use_lossless_preset = 0; // disable -z option
            }
            b"-q" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                config.quality = unsafe { ExUtilGetFloat(argv_slice[c], &raw mut parse_error) };
                use_lossless_preset = 0; // disable -z option
            }
            b"-z" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                lossless_preset = unsafe { ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error) };
                if use_lossless_preset != 0 {
                    use_lossless_preset = 1;
                }
            }
            b"-alpha_q" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                config.alpha_quality =
                    unsafe { ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error) };
            }
            b"-alpha_method" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                config.alpha_compression =
                    unsafe { ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error) };
            }
            b"-alpha_cleanup" => {
                // This flag is obsolete, does opposite of -exact.
                config.exact = 0;
            }
            b"-exact" => {
                config.exact = 1;
            }
            b"-blend_alpha" if c + 1 < argc_usize => {
                blend_alpha = 1;
                c += 1;
                // background color is given in hex with an optional '0x' prefix
                // SAFETY: `argv_slice[c]` is a valid C string.
                let parsed = unsafe { ExUtilGetInt(argv_slice[c], 16, &raw mut parse_error) };
                background_color = (parsed as u32) & 0x00ff_ffff;
            }
            b"-alpha_filter" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                let filter_cstr = unsafe { CStr::from_ptr(argv_slice[c]) };
                match filter_cstr.to_bytes() {
                    b"none" => config.alpha_filtering = 0,
                    b"fast" => config.alpha_filtering = 1,
                    b"best" => config.alpha_filtering = 2,
                    _ => {
                        eprint_bytes(
                            "Error! Unrecognized alpha filter: ",
                            filter_cstr.to_bytes(),
                            "\n",
                        );
                        return EXIT_FAILURE;
                    }
                }
            }
            b"-noalpha" => {
                keep_alpha = 0;
            }
            b"-lossless" => {
                config.lossless = 1;
            }
            b"-near_lossless" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                config.near_lossless =
                    unsafe { ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error) };
                config.lossless = 1; // use near-lossless only with lossless
            }
            b"-hint" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                let hint_cstr = unsafe { CStr::from_ptr(argv_slice[c]) };
                match hint_cstr.to_bytes() {
                    b"photo" => config.image_hint = WebPImageHint::WebPHintPhoto,
                    b"picture" => config.image_hint = WebPImageHint::WebPHintPicture,
                    b"graph" => config.image_hint = WebPImageHint::WebPHintGraph,
                    _ => {
                        eprint_bytes(
                            "Error! Unrecognized image hint: ",
                            hint_cstr.to_bytes(),
                            "\n",
                        );
                        return EXIT_FAILURE;
                    }
                }
            }
            b"-size" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                config.target_size =
                    unsafe { ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error) };
            }
            b"-psnr" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                config.target_psnr = unsafe { ExUtilGetFloat(argv_slice[c], &raw mut parse_error) };
            }
            b"-sns" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                config.sns_strength =
                    unsafe { ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error) };
            }
            b"-f" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                config.filter_strength =
                    unsafe { ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error) };
            }
            b"-af" => {
                config.autofilter = 1;
            }
            b"-jpeg_like" => {
                config.emulate_jpeg_size = 1;
            }
            b"-mt" => {
                config.thread_level += 1; // increase thread level
            }
            b"-low_memory" => {
                config.low_memory = 1;
            }
            b"-strong" => {
                config.filter_type = 1;
            }
            b"-nostrong" => {
                config.filter_type = 0;
            }
            b"-sharpness" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                config.filter_sharpness =
                    unsafe { ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error) };
            }
            b"-sharp_yuv" => {
                config.use_sharp_yuv = 1;
            }
            b"-pass" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                config.pass = unsafe { ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error) };
            }
            b"-qrange" if c + 2 < argc_usize => {
                // SAFETY: `argv_slice[c + 1]` and `argv_slice[c + 2]` are valid C strings.
                unsafe {
                    c += 1;
                    config.qmin = ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error);
                    c += 1;
                    config.qmax = ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error);
                }
                if config.qmin < 0 {
                    config.qmin = 0;
                }
                if config.qmax > 100 {
                    config.qmax = 100;
                }
            }
            b"-pre" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                config.preprocessing =
                    unsafe { ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error) };
            }
            b"-segments" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                config.segments = unsafe { ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error) };
            }
            b"-partition_limit" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                config.partition_limit =
                    unsafe { ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error) };
            }
            b"-map" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                picture.extra_info_type =
                    unsafe { ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error) };
            }
            b"-crop" if c + 4 < argc_usize => {
                crop = 1;
                // SAFETY: `argv_slice[c + 1..=c + 4]` are valid C strings.
                unsafe {
                    c += 1;
                    crop_x = ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error);
                    c += 1;
                    crop_y = ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error);
                    c += 1;
                    crop_w = ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error);
                    c += 1;
                    crop_h = ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error);
                }
            }
            b"-resize" if c + 2 < argc_usize => {
                // SAFETY: `argv_slice[c + 1]` and `argv_slice[c + 2]` are valid C strings.
                unsafe {
                    c += 1;
                    resize_w = ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error);
                    c += 1;
                    resize_h = ExUtilGetInt(argv_slice[c], 0, &raw mut parse_error);
                }
            }
            b"-resize_mode" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                let mode_cstr = unsafe { CStr::from_ptr(argv_slice[c]) };
                match mode_cstr.to_bytes() {
                    b"down_only" => resize_mode = ResizeMode::DownOnly,
                    b"up_only" => resize_mode = ResizeMode::UpOnly,
                    b"always" => resize_mode = ResizeMode::Always,
                    _ => {
                        eprint_bytes(
                            "Error! Unrecognized resize mode: ",
                            mode_cstr.to_bytes(),
                            "\n",
                        );
                        return EXIT_FAILURE;
                    }
                }
            }
            b"-noasm" => {
                // SAFETY: By `cwebp_main`'s safety contract, callers do not pass `-noasm`
                // concurrently with other `libwebp` encoding or decoding threads.
                unsafe {
                    VP8GetCPUInfo = None;
                }
            }
            b"-version" => {
                // SAFETY: `WebPGetEncoderVersion` is stateless and reads no pointers.
                let version = unsafe { WebPGetEncoderVersion() };
                let sharpyuv_version = SharpYuvGetVersion();
                write_stdout(format_args!(
                    "{}.{}.{}\n",
                    (version >> 16) & 0xff,
                    (version >> 8) & 0xff,
                    version & 0xff
                ));
                write_stdout(format_args!(
                    "libsharpyuv: {}.{}.{}\n",
                    (sharpyuv_version >> 24) & 0xff,
                    (sharpyuv_version >> 16) & 0xff,
                    sharpyuv_version & 0xffff
                ));
                return EXIT_SUCCESS;
            }
            b"-progress" => {
                show_progress = 1;
            }
            b"-quiet" => {
                quiet = 1;
            }
            b"-preset" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                let preset_cstr = unsafe { CStr::from_ptr(argv_slice[c]) };
                let preset = match preset_cstr.to_bytes() {
                    b"default" => WebPPreset::WebpPresetDefault,
                    b"photo" => WebPPreset::WebpPresetPhoto,
                    b"picture" => WebPPreset::WebpPresetPicture,
                    b"drawing" => WebPPreset::WebpPresetDrawing,
                    b"icon" => WebPPreset::WebpPresetIcon,
                    b"text" => WebPPreset::WebpPresetText,
                    _ => {
                        eprint_bytes("Error! Unrecognized preset: ", preset_cstr.to_bytes(), "\n");
                        return EXIT_FAILURE;
                    }
                };
                if webp_config_preset(config, preset, config.quality) == 0 {
                    let _ = writeln!(
                        io::stderr(),
                        "Error! Could initialize configuration with preset."
                    );
                    return EXIT_FAILURE;
                }
            }
            b"-metadata" if c + 1 < argc_usize => {
                c += 1;
                // SAFETY: `argv_slice[c]` is a valid C string.
                let meta_bytes = unsafe { CStr::from_ptr(argv_slice[c]) }.to_bytes();
                let mut pos = 0;
                while pos < meta_bytes.len() {
                    let token_end = meta_bytes[pos..]
                        .iter()
                        .position(|&b| b == b',')
                        .map_or(meta_bytes.len(), |rel| pos + rel);
                    let token = &meta_bytes[pos..token_end];
                    match token {
                        b"all" => keep_metadata |= METADATA_ALL,
                        b"none" => keep_metadata = 0,
                        b"exif" => keep_metadata |= METADATA_EXIF,
                        b"icc" => keep_metadata |= METADATA_ICC,
                        b"xmp" => keep_metadata |= METADATA_XMP,
                        _ => {
                            eprint_bytes("Error! Unknown metadata type '", token, "'\n");
                            return EXIT_FAILURE;
                        }
                    }
                    pos = token_end + 1;
                }
                #[cfg(feature = "have_wincodec")]
                if keep_metadata != 0 && keep_metadata != METADATA_ICC {
                    // TODO(jzern): remove when -metadata is supported on all platforms.
                    let _ = writeln!(
                        io::stderr(),
                        "Warning: only ICC profile extraction is currently supported on this platform!"
                    );
                }
            }
            b"-v" => {
                verbose = 1;
            }
            b"--" => {
                if c + 1 < argc_usize {
                    c += 1;
                    in_file = argv_slice[c];
                }
                break;
            }
            [b'-', ..] => {
                // SAFETY: `argv_slice[c]` is a valid C string.
                let unknown = unsafe { CStr::from_ptr(argv_slice[c]) };
                eprint_bytes("Error! Unknown option '", unknown.to_bytes(), "'\n");
                help_long();
                return EXIT_FAILURE;
            }
            _ => {
                in_file = argv_slice[c];
            }
        }

        if parse_error != 0 {
            help_long();
            return EXIT_FAILURE;
        }
        c += 1;
    }

    if in_file.is_null() {
        let _ = writeln!(io::stderr(), "No input file specified!");
        help_short();
        return EXIT_FAILURE;
    }

    // SAFETY: `config` is a valid `WebPConfig`.
    if use_lossless_preset == 1 && unsafe { WebPConfigLosslessPreset(config, lossless_preset) } == 0
    {
        let _ = writeln!(io::stderr(), "Invalid lossless preset (-z {lossless_preset})");
        return EXIT_FAILURE;
    }

    // Check for unsupported command line options for lossless mode and log
    // warning for such options.
    if quiet == 0 && config.lossless == 1 {
        if config.target_size > 0 || config.target_psnr > 0.0 {
            let _ = writeln!(
                io::stderr(),
                "Encoding for specified size or PSNR is not supported for lossless encoding. Ignoring such option(s)!"
            );
        }
        if config.partition_limit > 0 {
            let _ = writeln!(
                io::stderr(),
                "Partition limit option is not required for lossless encoding. Ignoring this option!"
            );
        }
    }
    // If a target size or PSNR was given, but somehow the -pass option was
    // omitted, force a reasonable value.
    if (config.target_size > 0 || config.target_psnr > 0.0) && config.pass == 1 {
        config.pass = 6;
    }

    // SAFETY: `config` is a valid `WebPConfig`.
    if unsafe { WebPValidateConfig(config) } == 0 {
        let _ = writeln!(io::stderr(), "Error! Invalid configuration.");
        return EXIT_FAILURE;
    }

    // Read the input. We need to decide if we prefer ARGB or YUVA
    // samples, depending on the expected compression mode (this saves
    // some conversion steps).
    picture.use_argb = (config.lossless != 0
        || config.use_sharp_yuv != 0
        || config.preprocessing > 0
        || crop != 0
        || (resize_w | resize_h) > 0) as c_int;
    if verbose != 0 {
        stop_watch.reset();
    }
    // SAFETY: `in_file` was checked non-null above and points to a valid C string from `argv`.
    let in_file_cstr = unsafe { CStr::from_ptr(in_file) };
    // SAFETY: `picture` and `metadata` were initialized in `cwebp_main`.
    if unsafe {
        read_picture(
            in_file_cstr,
            picture,
            keep_alpha,
            (keep_metadata != 0).then_some(&mut *metadata),
        )
    } == 0
    {
        eprint_bytes("Error! Cannot read input picture file '", in_file_cstr.to_bytes(), "'\n");
        return EXIT_FAILURE;
    }
    picture.progress_hook =
        if show_progress != 0 && quiet == 0 { Some(progress_report) } else { None };

    if blend_alpha != 0 {
        // SAFETY: `picture` was decoded into a valid `WebPPicture` by `read_picture`.
        unsafe { WebPBlendAlpha(picture, background_color) };
    }

    if verbose != 0 {
        let read_time = stop_watch.read_and_reset();
        let _ = writeln!(io::stderr(), "Time to read input: {read_time:.3}s");
    }
    // The bitstream should be kept in memory when metadata must be appended
    // before writing it to a file/stream, and/or when the near-losslessly encoded
    // bitstream must be decoded for distortion computation (lossy will modify the
    // 'picture' but not the lossless pipeline).
    // Otherwise directly write the bitstream to a file.
    let use_memory_writer = (!out_file.is_null() && keep_metadata != 0)
        || (quiet == 0
            && print_distortion >= 0
            && config.lossless != 0
            && config.near_lossless < 100);

    // Open the output
    if !out_file.is_null() {
        // SAFETY: `out_file` is a valid NUL-terminated C string.
        let out_cstr = unsafe { CStr::from_ptr(out_file) };
        let use_stdout = out_cstr.to_bytes() == b"-";
        *out = if use_stdout {
            // SAFETY: `get_stdout()` returns the C `stdout` stream.
            unsafe { ImgIoUtilSetBinaryMode(get_stdout()) }
        } else {
            fopen_wb(out_cstr)
        };
        if (*out).is_null() {
            eprint_bytes("Error! Cannot open output file '", out_cstr.to_bytes(), "'\n");
            return EXIT_FAILURE;
        } else if short_output == 0 && quiet == 0 {
            eprint_bytes("Saving file '", out_cstr.to_bytes(), "'\n");
        }
        if use_memory_writer {
            picture.writer = Some(WebPMemoryWrite);
            picture.custom_ptr = (&raw mut *memory_writer).cast::<c_void>();
        } else {
            picture.writer = Some(my_writer);
            picture.custom_ptr = (*out).cast::<c_void>();
        }
    } else {
        *out = ptr::null_mut();
        if use_memory_writer {
            picture.writer = Some(WebPMemoryWrite);
            picture.custom_ptr = (&raw mut *memory_writer).cast::<c_void>();
        }
        if quiet == 0 && short_output == 0 {
            let _ = writeln!(io::stderr(), "No output file specified (no -o flag). Encoding will");
            let _ = write!(io::stderr(), "be performed, but its results discarded.\n\n");
        }
    }
    if quiet == 0 {
        picture.stats = &raw mut stats;
        picture.user_data = in_file as *mut c_void;
    }

    // Crop & resize.
    if verbose != 0 {
        stop_watch.reset();
    }
    if crop != 0 {
        // We use self-cropping using a view.
        let pic_ptr: *mut WebPPicture = &raw mut *picture;
        // SAFETY: `pic_ptr` points to an initialized `WebPPicture`; `WebPPictureView` supports
        // self-cropping (`src == dst`).
        if unsafe { WebPPictureView(pic_ptr.cast_const(), crop_x, crop_y, crop_w, crop_h, pic_ptr) }
            == 0
        {
            let _ = writeln!(io::stderr(), "Error! Cannot crop picture");
            return EXIT_FAILURE;
        }
    }
    apply_resize_mode(resize_mode, picture, &mut resize_w, &mut resize_h);
    if (resize_w | resize_h) > 0 {
        // SAFETY: `WebPPicture` is valid when zero-initialized and initialized via
        // `webp_picture_init`.
        let mut picture_no_alpha: WebPPicture = unsafe { MaybeUninit::zeroed().assume_init() };
        let _ = webp_picture_init(&raw mut picture_no_alpha);
        if config.exact != 0 {
            // If -exact, we can't premultiply RGB by A otherwise RGB is lost if A=0.
            // We rescale an opaque copy and assemble scaled A and non-premultiplied
            // RGB channels. This is slower but it's a very uncommon use case. Color
            // leak at sharp alpha edges is possible.
            // SAFETY: Both `picture` and `picture_no_alpha` are valid initialized `WebPPicture`s.
            if unsafe { WebPPictureCopy(picture, &raw mut picture_no_alpha) } == 0 {
                let _ = writeln!(io::stderr(), "Error! Cannot copy temporary picture");
                // SAFETY: `picture_no_alpha` is initialized.
                unsafe { WebPPictureFree(&raw mut picture_no_alpha) };
                return EXIT_FAILURE;
            }

            // We enforced picture.use_argb = 1 above. Now, remove the alpha values.
            let mut argb_no_alpha = picture_no_alpha.argb;
            for _ in 0..picture_no_alpha.height {
                // SAFETY: `WebPPictureCopy` allocated an ARGB buffer of `height` rows with stride
                // `argb_stride >= width`.
                let row = unsafe {
                    slice::from_raw_parts_mut(argb_no_alpha, picture_no_alpha.width as usize)
                };
                for px in row {
                    *px |= 0xff00_0000; // Opaque copy.
                }
                // SAFETY: Advancing by `argb_stride` stays within or one-past the allocated buffer.
                argb_no_alpha =
                    unsafe { argb_no_alpha.offset(picture_no_alpha.argb_stride as isize) };
            }

            // SAFETY: `picture_no_alpha` is a valid ARGB `WebPPicture`.
            if unsafe { WebPPictureRescale(&raw mut picture_no_alpha, resize_w, resize_h) } == 0 {
                let _ = writeln!(io::stderr(), "Error! Cannot resize temporary picture");
                // SAFETY: `picture_no_alpha` is initialized.
                unsafe { WebPPictureFree(&raw mut picture_no_alpha) };
                return EXIT_FAILURE;
            }
        }

        // SAFETY: `picture` is a valid `WebPPicture`.
        if unsafe { WebPPictureRescale(picture, resize_w, resize_h) } == 0 {
            let _ = writeln!(io::stderr(), "Error! Cannot resize picture");
            // SAFETY: `picture_no_alpha` is initialized.
            unsafe { WebPPictureFree(&raw mut picture_no_alpha) };
            return EXIT_FAILURE;
        }

        if config.exact != 0 {
            // Put back the alpha information.
            let mut argb_no_alpha: *const u32 = picture_no_alpha.argb;
            let mut argb: *mut u32 = picture.argb;
            for _ in 0..picture_no_alpha.height {
                // SAFETY: Both `picture_no_alpha` and `picture` were rescaled to the same
                // `(width, height)` in ARGB mode with valid strides.
                unsafe {
                    let row_no_alpha =
                        slice::from_raw_parts(argb_no_alpha, picture_no_alpha.width as usize);
                    let row = slice::from_raw_parts_mut(argb, picture_no_alpha.width as usize);
                    for (dst, &src) in row.iter_mut().zip(row_no_alpha) {
                        *dst = (*dst & 0xff00_0000) | (src & 0x00ff_ffff);
                    }
                    argb_no_alpha = argb_no_alpha.offset(picture_no_alpha.argb_stride as isize);
                    argb = argb.offset(picture.argb_stride as isize);
                }
            }
            // SAFETY: `picture_no_alpha` is initialized.
            unsafe { WebPPictureFree(&raw mut picture_no_alpha) };
        }
    }
    if verbose != 0 && (crop != 0 || (resize_w | resize_h) > 0) {
        let preproc_time = stop_watch.read_and_reset();
        let _ = writeln!(io::stderr(), "Time to crop/resize picture: {preproc_time:.3}s");
    }

    if picture.extra_info_type > 0 {
        *extra_info_alloc = alloc_extra_info(picture);
    }
    // Save original picture for later comparison. Only for lossy as lossless does
    // not modify 'picture' (even near-lossless).
    // SAFETY: Both `picture` and `original_picture` are valid initialized `WebPPicture`s.
    if print_distortion >= 0
        && config.lossless == 0
        && unsafe { WebPPictureCopy(picture, original_picture) } == 0
    {
        let _ = writeln!(io::stderr(), "Error! Cannot copy temporary picture");
        return EXIT_FAILURE;
    }

    // Compress.
    if verbose != 0 {
        stop_watch.reset();
    }
    // SAFETY: `config` is validated, `picture` holds valid input planes, writer, and stats, and
    // when `picture.progress_hook` is `Some(progress_report)` (`quiet == 0`), `picture.user_data`
    // is `in_file` (a valid NUL-terminated C string from `argv` alive for this call).
    if unsafe { WebPEncode(config, picture) } == 0 {
        let err_code = picture.error_code as usize;
        let err_msg = ERROR_MESSAGES.get(err_code).copied().unwrap_or("UNKNOWN_ERROR");
        let _ = writeln!(io::stderr(), "Error! Cannot encode picture as WebP");
        let _ = writeln!(io::stderr(), "Error code: {} ({err_msg})", picture.error_code as c_int);
        return EXIT_FAILURE;
    }
    if verbose != 0 {
        let encode_time = stop_watch.read_and_reset();
        let _ = writeln!(io::stderr(), "Time to encode picture: {encode_time:.3}s");
    }

    // Get the decompressed image for the lossless pipeline.
    if quiet == 0 && print_distortion >= 0 && config.lossless != 0 {
        if config.near_lossless == 100 {
            // Pure lossless: image was not modified, make 'original_picture' a view
            // of 'picture' by copying all members except the freeable pointers.
            // SAFETY: `picture` and `original_picture` are distinct valid `#[repr(C)]` structs;
            // clearing `memory_` and `memory_argb_` prevents double-free on cleanup.
            unsafe {
                ptr::copy_nonoverlapping(&raw const *picture, &raw mut *original_picture, 1);
            }
            original_picture.memory_ = ptr::null_mut();
            original_picture.memory_argb_ = ptr::null_mut();
        } else {
            // Decode the bitstream stored in 'memory_writer' to get the altered image
            // to 'picture'; save the 'original_picture' beforehand.
            debug_assert!(use_memory_writer);
            // SAFETY: Move `picture`'s owned buffers into `original_picture` without freeing them,
            // then re-initialize `picture` in place, matching `cwebp.c`.
            unsafe {
                ptr::copy_nonoverlapping(&raw const *picture, &raw mut *original_picture, 1);
                ptr::write_bytes(&raw mut *picture, 0, 1);
            }
            if webp_picture_init(picture) == 0 {
                // Do not free 'picture'.
                let _ = writeln!(io::stderr(), "Error! Version mismatch!");
                return EXIT_FAILURE;
            }

            picture.use_argb = 1;
            let has_alpha = WebPPictureHasTransparency(original_picture);
            // SAFETY: `memory_writer.mem` points to `memory_writer.size` encoded WebP bytes.
            let decoded_ok = unsafe {
                ReadWebP(
                    memory_writer.mem,
                    memory_writer.size,
                    picture,
                    /* keep_alpha= */ has_alpha,
                    /* metadata= */ ptr::null_mut(),
                )
            };
            if decoded_ok == 0 {
                let err_code = picture.error_code as usize;
                let err_msg = ERROR_MESSAGES.get(err_code).copied().unwrap_or("UNKNOWN_ERROR");
                let _ = writeln!(io::stderr(), "Error! Cannot decode encoded WebP bitstream");
                let _ = writeln!(
                    io::stderr(),
                    "Error code: {} ({err_msg})",
                    picture.error_code as c_int
                );
                return EXIT_FAILURE;
            }
            picture.stats = original_picture.stats;
        }
        original_picture.stats = ptr::null_mut();
    }

    // Write the YUV planes to a PGM file. Only available for lossy.
    if !dump_file.is_null() {
        if picture.use_argb != 0 {
            let _ =
                writeln!(io::stderr(), "Warning: can't dump file (-d option) in lossless mode.");
        } else {
            // SAFETY: `dump_file` is a valid NUL-terminated C string.
            let dump_cstr = unsafe { CStr::from_ptr(dump_file) };
            // SAFETY: `picture` holds valid YUVA planes after lossy encoding.
            if unsafe { dump_picture(picture, dump_cstr) } == 0 {
                eprint_bytes("Warning, couldn't dump picture ", dump_cstr.to_bytes(), "\n");
            }
        }
    }

    // SAFETY: When `use_memory_writer && !(*out).is_null()`, `*out` is an open `FILE*`,
    // `memory_writer` holds the encoded WebP buffer, and `metadata` holds valid payloads.
    if use_memory_writer
        && !(*out).is_null()
        && !unsafe {
            write_webp_with_metadata(
                *out,
                picture,
                memory_writer,
                metadata,
                keep_metadata,
                &mut metadata_written,
            )
        }
    {
        let _ = writeln!(io::stderr(), "Error writing WebP file!");
        return EXIT_FAILURE;
    }

    if (*out).is_null() && keep_metadata != 0 {
        // output is disabled, just display the metadata stats.
        let info = [
            (&metadata.exif, METADATA_EXIF),
            (&metadata.iccp, METADATA_ICC),
            (&metadata.xmp, METADATA_XMP),
        ];
        let mut unused1: u32 = 0;
        let mut unused2: u64 = 0;
        for (payload, flag) in info {
            if update_flags_and_size(
                payload,
                (keep_metadata & flag) != 0,
                /* flag= */ 0,
                &mut unused1,
                &mut unused2,
            ) {
                metadata_written |= flag;
            }
        }
    }

    if quiet == 0 {
        if short_output == 0 || print_distortion < 0 {
            if config.lossless != 0 {
                // SAFETY: `picture.stats` points to `stats` when `quiet == 0`.
                unsafe {
                    print_extra_info_lossless(picture, short_output, in_file_cstr);
                }
            } else {
                // SAFETY: `picture.stats` points to `stats` when `quiet == 0`.
                unsafe {
                    print_extra_info_lossy(picture, short_output, config.low_memory, in_file_cstr);
                }
            }
        }
        if short_output == 0 && picture.extra_info_type > 0 {
            // SAFETY: `picture.extra_info` was allocated by `alloc_extra_info` for `picture`.
            unsafe {
                print_map_info(picture);
            }
        }
        if print_distortion >= 0 {
            // print distortion
            const DISTORTION_NAMES: [&str; 3] = ["PSNR", "SSIM", "LSIM"];
            let mut values = [0.0_f32; 5];
            // `WebPPictureDistortion` is `unsafe` in standard builds and safe under
            // `feature = "webp_reduce_csp"`.
            #[allow(unused_unsafe)]
            // SAFETY: `picture`, `original_picture`, and `values` (len 5) are valid.
            let disto_ok = unsafe {
                WebPPictureDistortion(
                    picture,
                    original_picture,
                    print_distortion,
                    values.as_mut_ptr(),
                )
            };
            if disto_ok == 0 {
                let _ = writeln!(io::stderr(), "Error while computing the distortion.");
                return EXIT_FAILURE;
            }
            if short_output == 0 {
                let _ = write!(io::stderr(), "{}: ", DISTORTION_NAMES[print_distortion as usize]);
                let _ = writeln!(
                    io::stderr(),
                    "B:{:.2} G:{:.2} R:{:.2} A:{:.2}  Total:{:.2}",
                    f64::from(values[0]),
                    f64::from(values[1]),
                    f64::from(values[2]),
                    f64::from(values[3]),
                    f64::from(values[4]),
                );
            } else {
                // SAFETY: `picture.stats` points to `stats` when `quiet == 0`.
                let coded_size = unsafe { (*picture.stats).coded_size };
                let _ = writeln!(io::stderr(), "{:7} {:.4}", coded_size, f64::from(values[4]));
            }
        }
        if short_output == 0 {
            print_metadata_info(metadata, metadata_written);
        }
    }

    EXIT_SUCCESS
}

//------------------------------------------------------------------------------
// ==== RUST PORT ====

// TODO(b/425837989): Deduplicate stdio and CLI helpers into example_utils_rs.
#[cfg(not(target_os = "windows"))]
// SAFETY: `stdout` matches the standard C library stream pointer declaration.
unsafe extern "C" {
    static stdout: *mut FILE;
}

#[cfg(target_os = "windows")]
// SAFETY: `__acrt_iob_func` and `_wfopen` match the Windows UCRT signatures.
unsafe extern "C" {
    fn __acrt_iob_func(index: libc::c_uint) -> *mut FILE;
    fn _wfopen(filename: *const u16, mode: *const u16) -> *mut FILE;
}

#[inline]
fn get_stdout() -> *mut FILE {
    #[cfg(not(target_os = "windows"))]
    {
        // SAFETY: `stdout` is the standard C library stream pointer; obtaining the raw pointer
        // without dereferencing it has no preconditions.
        unsafe { stdout }
    }
    #[cfg(target_os = "windows")]
    {
        // SAFETY: `__acrt_iob_func(1)` returns the UCRT `stdout` stream pointer.
        unsafe { __acrt_iob_func(1) }
    }
}

#[cfg(target_os = "windows")]
#[inline]
fn cstr_to_wide_nul(s: &CStr) -> Vec<u16> {
    s.to_string_lossy().encode_utf16().chain(std::iter::once(0)).collect()
}

/// Opens `filename` in binary write mode (`"wb"`), using UTF-16 `_wfopen` on Windows.
#[inline]
fn fopen_wb(filename: &CStr) -> *mut FILE {
    #[cfg(not(target_os = "windows"))]
    {
        // SAFETY: `filename.as_ptr()` and `"wb"` are valid NUL-terminated C strings.
        unsafe { libc::fopen(filename.as_ptr(), c"wb".as_ptr()) }
    }
    #[cfg(target_os = "windows")]
    {
        const MODE_WB: [u16; 3] = [b'w' as u16, b'b' as u16, 0];
        let wide = cstr_to_wide_nul(filename);
        // SAFETY: `wide` and `MODE_WB` are valid NUL-terminated UTF-16 strings.
        unsafe { _wfopen(wide.as_ptr(), MODE_WB.as_ptr()) }
    }
}

/// Calls `ImgIoUtilReadFile`, converting `filename` to UTF-16 on Windows where
/// `ImgIoUtilReadFile` expects a `wchar_t*` (`*const u16`) cast to `*const c_char`.
#[inline]
fn img_io_read_file(filename: &CStr, data: &mut *const u8, data_size: &mut size_t) -> c_int {
    #[cfg(not(target_os = "windows"))]
    {
        // SAFETY: `filename.as_ptr()`, `data`, and `data_size` are valid pointers.
        unsafe {
            ImgIoUtilReadFile(filename.as_ptr(), ptr::from_mut(data), ptr::from_mut(data_size))
        }
    }
    #[cfg(target_os = "windows")]
    {
        let wide = cstr_to_wide_nul(filename);
        // SAFETY: `wide` is a valid NUL-terminated UTF-16 string and `data`/`data_size` are valid
        // out-pointers.
        unsafe {
            ImgIoUtilReadFile(
                wide.as_ptr().cast::<c_char>(),
                ptr::from_mut(data),
                ptr::from_mut(data_size),
            )
        }
    }
}

/// Writes `prefix`, raw `bytes` (without UTF-8 lossy replacement), and `suffix` to `stderr`.
fn eprint_bytes(prefix: &str, bytes: &[u8], suffix: &str) {
    #[cfg(test)]
    {
        let captured = TEST_STDERR.with(|buf| {
            if let Some(vec) = buf.borrow_mut().as_mut() {
                vec.extend_from_slice(prefix.as_bytes());
                vec.extend_from_slice(bytes);
                vec.extend_from_slice(suffix.as_bytes());
                true
            } else {
                false
            }
        });
        if captured {
            return;
        }
    }
    let mut stderr = io::stderr().lock();
    let _ = stderr.write_all(prefix.as_bytes());
    let _ = stderr.write_all(bytes);
    let _ = stderr.write_all(suffix.as_bytes());
}

#[cfg(test)]
thread_local! {
    static TEST_STDOUT: std::cell::RefCell<Option<Vec<u8>>> = const { std::cell::RefCell::new(None) };
    static TEST_STDERR: std::cell::RefCell<Option<Vec<u8>>> = const { std::cell::RefCell::new(None) };
}

/// Writes formatted help/version text to `stdout`, ignoring `EPIPE` errors so closed-pipe callers
/// under `InitGoogle` (`SIGPIPE` ignored) exit normally instead of panicking.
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

/// Converts a command-line [`OsStr`] argument into a NUL-terminated [`CString`].
// TODO(b/425837989): Deduplicate os_str_to_cstring across CLI crates in example_utils_rs.
pub fn os_str_to_cstring(arg: &OsStr) -> CString {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        CString::new(arg.as_bytes()).expect("CLI argument must not contain interior NUL")
    }
    #[cfg(not(unix))]
    {
        CString::new(arg.to_string_lossy().as_bytes())
            .expect("CLI argument must not contain interior NUL")
    }
}

// Allowed because examples/cwebp.rs is compiled both as the :cwebp_rs_no_prefix library crate and
// as the :cwebp binary crate.
#[allow(dead_code)]
fn main() -> std::process::ExitCode {
    #[cfg(unix)]
    // Rust's runtime sets SIGPIPE to SIG_IGN before main; restore the default
    // so `cwebp ... | head` exits 141 like the C binary instead of panicking on EPIPE.
    // SAFETY: called at the start of main(), before any threads are spawned.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    let cstrings: Vec<CString> = std::env::args_os().map(|arg| os_str_to_cstring(&arg)).collect();
    let mut argv: Vec<*const c_char> = cstrings.iter().map(|s| s.as_ptr()).collect();
    // SAFETY: `argv` holds `argv.len()` valid NUL-terminated C string pointers kept alive by
    // `cstrings` for the entire single-process CLI invocation.
    let ret = unsafe { cwebp_main(argv.len() as c_int, argv.as_mut_ptr()) };
    std::process::ExitCode::from(ret as u8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Mutex;
    use webp_rs::webp::decode::WebPGetInfo;

    #[gtest]
    fn no_arguments_returns_failure() {
        expect_eq!(run_cwebp(&[]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp"]), EXIT_FAILURE);
        // SAFETY: `cwebp_main` guards against `argc <= 1` and null `argv` before dereferencing.
        expect_eq!(unsafe { cwebp_main(0, ptr::null_mut()) }, EXIT_FAILURE);
    }

    #[gtest]
    fn help_and_version_flags_succeed() {
        let (code, h_out) = run_cwebp_stdout(&["cwebp", "-h"]);
        expect_eq!(code, EXIT_SUCCESS);
        expect_true!(h_out.contains("Usage:"));
        expect_true!(h_out.contains("-longhelp"));

        let (code, help_out) = run_cwebp_stdout(&["cwebp", "-help"]);
        expect_eq!(code, EXIT_SUCCESS);
        expect_eq!(help_out, h_out);

        let (code, long_h_out) = run_cwebp_stdout(&["cwebp", "-H"]);
        expect_eq!(code, EXIT_SUCCESS);
        expect_true!(long_h_out.contains("Usage:"));
        expect_true!(long_h_out.contains("Supported input formats:"));

        let (code, longhelp_out) = run_cwebp_stdout(&["cwebp", "-longhelp"]);
        expect_eq!(code, EXIT_SUCCESS);
        expect_eq!(longhelp_out, long_h_out);

        let (code, version_out) = run_cwebp_stdout(&["cwebp", "-version"]);
        expect_eq!(code, EXIT_SUCCESS);
        // SAFETY: `WebPGetEncoderVersion` is stateless and reads no pointers.
        let v = unsafe { WebPGetEncoderVersion() };
        let sv = SharpYuvGetVersion();
        let expected_version = format!(
            "{}.{}.{}\nlibsharpyuv: {}.{}.{}\n",
            (v >> 16) & 0xff,
            (v >> 8) & 0xff,
            v & 0xff,
            (sv >> 24) & 0xff,
            (sv >> 16) & 0xff,
            sv & 0xffff,
        );
        expect_eq!(version_out, expected_version);
    }

    #[gtest]
    fn invalid_options_return_failure() {
        expect_eq!(run_cwebp(&["cwebp", "-unknown_flag"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "--"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-s", "20000", "100"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-s", "-1", "100"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-s", "100", "-1"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-metadata", "invalid"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-metadata", "exif,invalid"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-alpha_filter", "invalid"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-hint", "invalid"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-resize_mode", "invalid"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-preset", "invalid"]), EXIT_FAILURE);

        // Missing option arguments at the end of `argv` fall through to unknown-option error.
        for flag in [
            "-o",
            "-d",
            "-m",
            "-q",
            "-z",
            "-alpha_q",
            "-alpha_method",
            "-blend_alpha",
            "-alpha_filter",
            "-near_lossless",
            "-hint",
            "-size",
            "-psnr",
            "-sns",
            "-f",
            "-sharpness",
            "-pass",
            "-pre",
            "-segments",
            "-partition_limit",
            "-map",
            "-resize_mode",
            "-preset",
            "-metadata",
        ] {
            expect_eq!(run_cwebp(&["cwebp", flag]), EXIT_FAILURE);
        }
        expect_eq!(run_cwebp(&["cwebp", "-s", "4"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-qrange", "10"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-resize", "4"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-crop", "0", "0", "2"]), EXIT_FAILURE);

        // Unparseable numeric option values.
        for flag in [
            "-m",
            "-q",
            "-z",
            "-alpha_q",
            "-alpha_method",
            "-blend_alpha",
            "-near_lossless",
            "-size",
            "-psnr",
            "-sns",
            "-f",
            "-sharpness",
            "-pass",
            "-pre",
            "-segments",
            "-partition_limit",
            "-map",
        ] {
            expect_eq!(run_cwebp(&["cwebp", flag, "abc", "in.yuv"]), EXIT_FAILURE);
        }
        expect_eq!(run_cwebp(&["cwebp", "-s", "abc", "4", "in.yuv"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-s", "4", "abc", "in.yuv"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-qrange", "abc", "80", "in.yuv"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-qrange", "10", "abc", "in.yuv"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-resize", "abc", "4", "in.yuv"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-resize", "4", "abc", "in.yuv"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-crop", "abc", "0", "2", "2", "in.yuv"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-crop", "0", "abc", "2", "2", "in.yuv"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-crop", "0", "0", "abc", "2", "in.yuv"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-crop", "0", "0", "2", "abc", "in.yuv"]), EXIT_FAILURE);

        // Out-of-range lossless preset (`-z`), invalid configuration (`-q -10`), and valid flags
        // with no input file (`cwebp -q 50`).
        expect_eq!(run_cwebp(&["cwebp", "-z", "99", "in.yuv"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-q", "-10", "in.yuv"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "-q", "50"]), EXIT_FAILURE);
        expect_eq!(run_cwebp(&["cwebp", "/nonexistent_dir_12345/missing.yuv"]), EXIT_FAILURE);
    }

    #[gtest]
    fn encodes_raw_yuv_lossy_and_lossless_to_valid_webp() -> Result<()> {
        let tmp_dir = temp_dir();
        let yuv_path = tmp_dir.join("unit_test_4x4.yuv");
        let out_lossy = tmp_dir.join("unit_test_lossy.webp");
        let out_lossless = tmp_dir.join("unit_test_lossless.webp");
        let out_size = tmp_dir.join("unit_test_size.webp");
        let out_psnr = tmp_dir.join("unit_test_psnr.webp");
        let out_resized = tmp_dir.join("unit_test_resized.webp");
        let out_cropped = tmp_dir.join("unit_test_cropped.webp");
        let dump_pgm = tmp_dir.join("unit_test_dump.pgm");

        // 4x4 YUV420: 16 Y bytes + 4 U bytes + 4 V bytes = 24 bytes.
        let mut yuv = Vec::with_capacity(24);
        for i in 0..16u8 {
            yuv.push(i * 15);
        }
        yuv.extend_from_slice(&[128u8; 8]);
        fs::write(&yuv_path, &yuv)?;

        let yuv_str = yuv_path.to_str().unwrap();
        let lossy_str = out_lossy.to_str().unwrap();
        let lossless_str = out_lossless.to_str().unwrap();
        let size_str = out_size.to_str().unwrap();
        let psnr_str = out_psnr.to_str().unwrap();
        let resized_str = out_resized.to_str().unwrap();
        let cropped_str = out_cropped.to_str().unwrap();
        let dump_str = dump_pgm.to_str().unwrap();

        expect_eq!(
            run_cwebp(&[
                "cwebp", "-quiet", "-s", "4", "4", "-q", "80", yuv_str, "-o", lossy_str, "-d",
                dump_str,
            ]),
            EXIT_SUCCESS
        );
        let lossy_bytes = fs::read(&out_lossy)?;
        expect_eq!(&lossy_bytes[0..4], b"RIFF");
        expect_eq!(&lossy_bytes[8..12], b"WEBP");
        expect_eq!(webp_dimensions(&lossy_bytes), (4, 4));
        let pgm_bytes = fs::read(&dump_pgm)?;
        expect_eq!(&pgm_bytes[0..3], b"P5\n");

        expect_eq!(
            run_cwebp(&[
                "cwebp",
                "-quiet",
                "-s",
                "4",
                "4",
                "-lossless",
                "-z",
                "3",
                yuv_str,
                "-o",
                lossless_str,
            ]),
            EXIT_SUCCESS
        );
        let lossless_bytes = fs::read(&out_lossless)?;
        expect_eq!(&lossless_bytes[0..4], b"RIFF");
        expect_eq!(&lossless_bytes[8..16], b"WEBPVP8L");
        expect_eq!(webp_dimensions(&lossless_bytes), (4, 4));

        // `-size 100` and `-psnr 40` produce valid WebP outputs.
        expect_eq!(
            run_cwebp(&[
                "cwebp", "-quiet", "-s", "4", "4", "-size", "100", yuv_str, "-o", size_str
            ]),
            EXIT_SUCCESS
        );
        let size_bytes = fs::read(&out_size)?;
        expect_eq!(&size_bytes[0..4], b"RIFF");
        expect_eq!(&size_bytes[8..12], b"WEBP");

        expect_eq!(
            run_cwebp(&["cwebp", "-quiet", "-s", "4", "4", "-psnr", "40", yuv_str, "-o", psnr_str]),
            EXIT_SUCCESS
        );
        let psnr_bytes = fs::read(&out_psnr)?;
        expect_eq!(&psnr_bytes[0..4], b"RIFF");
        expect_eq!(&psnr_bytes[8..12], b"WEBP");

        // `-o -` writes WebP bitstream bytes to `stdout`.
        let (stdout_code, stdout_webp) =
            run_cwebp_stdout_bytes(&["cwebp", "-quiet", "-s", "4", "4", yuv_str, "-o", "-"]);
        expect_eq!(stdout_code, EXIT_SUCCESS);
        expect_true!(stdout_webp.len() >= 12);
        expect_eq!(&stdout_webp[0..4], b"RIFF");
        expect_eq!(&stdout_webp[8..12], b"WEBP");
        expect_eq!(webp_dimensions(&stdout_webp), (4, 4));

        // `-resize 2 2` (with `-resize_mode always`) and `-crop 0 0 2 2` produce 2x2 WebP outputs.
        expect_eq!(
            run_cwebp(&[
                "cwebp",
                "-quiet",
                "-s",
                "4",
                "4",
                "-resize",
                "2",
                "2",
                "-resize_mode",
                "always",
                yuv_str,
                "-o",
                resized_str,
            ]),
            EXIT_SUCCESS
        );
        let resized_bytes = fs::read(&out_resized)?;
        expect_eq!(webp_dimensions(&resized_bytes), (2, 2));

        expect_eq!(
            run_cwebp(&[
                "cwebp",
                "-quiet",
                "-s",
                "4",
                "4",
                "-crop",
                "0",
                "0",
                "2",
                "2",
                yuv_str,
                "-o",
                cropped_str,
            ]),
            EXIT_SUCCESS
        );
        let cropped_bytes = fs::read(&out_cropped)?;
        expect_eq!(webp_dimensions(&cropped_bytes), (2, 2));

        // Failures after parsing: `-o` in a nonexistent directory and out-of-bounds `-crop 0 0 8
        // 8`.
        expect_eq!(
            run_cwebp(&[
                "cwebp",
                "-quiet",
                "-s",
                "4",
                "4",
                yuv_str,
                "-o",
                "/nonexistent_dir_12345/out.webp",
            ]),
            EXIT_FAILURE
        );
        expect_eq!(
            run_cwebp(&["cwebp", "-quiet", "-s", "4", "4", "-crop", "0", "0", "8", "8", yuv_str,]),
            EXIT_FAILURE
        );

        // Also exercise near-lossless distortion + map info path (`-near_lossless 60 -print_psnr
        // -map 1`).
        expect_eq!(
            run_cwebp(&[
                "cwebp",
                "-s",
                "4",
                "4",
                "-near_lossless",
                "60",
                "-print_psnr",
                "-map",
                "1",
                yuv_str,
            ]),
            EXIT_SUCCESS
        );

        // Exercise remaining CLI option parser branches (presets, hints, alpha filters, filter
        // settings, crop/resize, distortion modes, metadata flags, and `--`).
        expect_eq!(
            run_cwebp(&[
                "cwebp",
                "-preset",
                "photo",
                "-quiet",
                "-s",
                "4",
                "4",
                "-m",
                "2",
                "-q",
                "75",
                "-alpha_q",
                "90",
                "-alpha_method",
                "1",
                "-alpha_cleanup",
                "-exact",
                "-blend_alpha",
                "0xc0e0d0",
                "-alpha_filter",
                "best",
                "-noalpha",
                "-hint",
                "picture",
                "-sns",
                "40",
                "-f",
                "30",
                "-af",
                "-jpeg_like",
                "-mt",
                "-low_memory",
                "-strong",
                "-nostrong",
                "-sharpness",
                "2",
                "-sharp_yuv",
                "-pass",
                "2",
                "-qrange",
                "-5",
                "120",
                "-pre",
                "1",
                "-segments",
                "2",
                "-partition_limit",
                "20",
                "-crop",
                "0",
                "0",
                "4",
                "4",
                "-resize",
                "2",
                "2",
                "-resize_mode",
                "down_only",
                "-print_ssim",
                "-short",
                "-v",
                "-progress",
                "-metadata",
                "all,none,exif,icc,xmp",
                "--",
                yuv_str,
            ]),
            EXIT_SUCCESS
        );

        for preset in ["default", "picture", "drawing", "icon", "text"] {
            expect_eq!(
                run_cwebp(&["cwebp", "-preset", preset, "-quiet", "-s", "4", "4", yuv_str]),
                EXIT_SUCCESS
            );
        }
        for alpha_filter in ["none", "fast"] {
            expect_eq!(
                run_cwebp(&[
                    "cwebp",
                    "-quiet",
                    "-s",
                    "4",
                    "4",
                    "-alpha_filter",
                    alpha_filter,
                    "-hint",
                    "graph",
                    "-resize_mode",
                    "up_only",
                    "-print_lsim",
                    yuv_str,
                ]),
                EXIT_SUCCESS
            );
        }

        let _ = fs::remove_file(&yuv_path);
        let _ = fs::remove_file(&out_lossy);
        let _ = fs::remove_file(&out_lossless);
        let _ = fs::remove_file(&out_size);
        let _ = fs::remove_file(&out_psnr);
        let _ = fs::remove_file(&out_resized);
        let _ = fs::remove_file(&out_cropped);
        let _ = fs::remove_file(&dump_pgm);
        Ok(())
    }

    #[gtest]
    fn noasm_flag_encodes_successfully() -> Result<()> {
        let tmp_dir = temp_dir();
        let yuv_path = tmp_dir.join("unit_test_noasm_4x4.yuv");
        let out_path = tmp_dir.join("unit_test_noasm.webp");
        fs::write(&yuv_path, &[128u8; 24])?;

        let code = run_cwebp(&[
            "cwebp",
            "-quiet",
            "-noasm",
            "-s",
            "4",
            "4",
            yuv_path.to_str().unwrap(),
            "-o",
            out_path.to_str().unwrap(),
        ]);
        expect_eq!(code, EXIT_SUCCESS);
        let webp_bytes = fs::read(&out_path)?;
        expect_eq!(webp_dimensions(&webp_bytes), (4, 4));

        let _ = fs::remove_file(&yuv_path);
        let _ = fs::remove_file(&out_path);
        Ok(())
    }

    #[cfg(feature = "have_png")]
    #[gtest]
    fn encodes_png_without_size_flag_to_valid_webp() -> Result<()> {
        const PNG_1X1_RGBA: &[u8] = &[
            137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8,
            6, 0, 0, 0, 31, 21, 196, 137, 0, 0, 0, 13, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192,
            208, 0, 0, 4, 129, 1, 128, 44, 85, 206, 176, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96,
            130,
        ];

        let tmp_dir = temp_dir();
        let png_path = tmp_dir.join("unit_test_1x1_rgba.png");
        let out_path = tmp_dir.join("unit_test_1x1_rgba.webp");
        fs::write(&png_path, PNG_1X1_RGBA)?;

        let code = run_cwebp(&[
            "cwebp",
            "-quiet",
            "-metadata",
            "all",
            png_path.to_str().unwrap(),
            "-o",
            out_path.to_str().unwrap(),
        ]);
        expect_eq!(code, EXIT_SUCCESS);
        let webp_bytes = fs::read(&out_path)?;
        expect_eq!(webp_dimensions(&webp_bytes), (1, 1));

        let _ = fs::remove_file(&png_path);
        let _ = fs::remove_file(&out_path);
        Ok(())
    }

    #[gtest]
    fn apply_resize_mode_respects_up_and_down_constraints() {
        // SAFETY: Zeroed `WebPPicture` initialized with `webp_picture_init`.
        let mut pic: WebPPicture = unsafe { MaybeUninit::zeroed().assume_init() };
        expect_eq!(webp_picture_init(&raw mut pic), 1);
        pic.width = 240;
        pic.height = 87;

        let (mut w, mut h) = (500, 100);
        apply_resize_mode(ResizeMode::DownOnly, &pic, &mut w, &mut h);
        expect_eq!((w, h), (0, 0));

        let (mut w, mut h) = (100, 0);
        apply_resize_mode(ResizeMode::UpOnly, &pic, &mut w, &mut h);
        expect_eq!((w, h), (0, 0));

        let (mut w, mut h) = (0, 100);
        apply_resize_mode(ResizeMode::UpOnly, &pic, &mut w, &mut h);
        expect_eq!((w, h), (0, 100));
    }

    #[gtest]
    fn progress_report_handles_null_and_valid_pointers() {
        let (ret_null_pic, stderr_null_pic) = capture_stderr_bytes(|| {
            // SAFETY: `progress_report` explicitly checks for null `picture` before dereferencing.
            unsafe { progress_report(25, ptr::null()) }
        });
        expect_eq!(ret_null_pic, 1);
        expect_eq!(stderr_null_pic, b"");

        let mut pic = WebPPicture::default();
        expect_eq!(webp_picture_init(&raw mut pic), 1);
        pic.user_data = ptr::null_mut();
        let (ret_null_data, stderr_null_data) = capture_stderr_bytes(|| {
            // SAFETY: `pic` is an initialized `WebPPicture` with null `user_data`.
            unsafe { progress_report(50, &raw const pic) }
        });
        expect_eq!(ret_null_data, 1);
        expect_eq!(stderr_null_data, b"");

        let name = c"progress_test.yuv";
        pic.user_data = name.as_ptr().cast_mut().cast::<c_void>();
        let (ret_valid, stderr_valid) = capture_stderr_bytes(|| {
            // SAFETY: `pic` is valid for reads and `pic.user_data` points to the live
            // NUL-terminated C string `name` for the duration of the call.
            unsafe { progress_report(100, &raw const pic) }
        });
        expect_eq!(ret_valid, 1);
        expect_eq!(stderr_valid, b"[progress_test.yuv]: 100 %      \r");
    }

    #[gtest]
    fn progress_flag_without_quiet_succeeds() -> Result<()> {
        let tmp_dir = temp_dir();
        let yuv_path = tmp_dir.join("unit_test_progress_4x4.yuv");
        let out_path = tmp_dir.join("unit_test_progress.webp");
        fs::write(&yuv_path, &[128u8; 24])?;

        let (code, stderr_bytes) = capture_stderr_bytes(|| {
            run_cwebp(&[
                "cwebp",
                "-progress",
                "-s",
                "4",
                "4",
                yuv_path.to_str().expect("temp yuv_path should be valid UTF-8"),
                "-o",
                out_path.to_str().expect("temp out_path should be valid UTF-8"),
            ])
        });
        expect_eq!(code, EXIT_SUCCESS);
        let stderr_text = String::from_utf8_lossy(&stderr_bytes);
        expect_that!(stderr_text.as_ref(), contains_substring("unit_test_progress_4x4.yuv"));
        expect_that!(stderr_text.as_ref(), contains_substring("100 %"));
        let webp_bytes = fs::read(&out_path)?;
        expect_eq!(webp_dimensions(&webp_bytes), (4, 4));

        let _ = fs::remove_file(&yuv_path);
        let _ = fs::remove_file(&out_path);
        Ok(())
    }

    // Test Utilities

    fn capture_stderr_bytes<R>(f: impl FnOnce() -> R) -> (R, Vec<u8>) {
        TEST_STDERR.with(|buf| {
            *buf.borrow_mut() = Some(Vec::new());
        });
        let result = f();
        let bytes = TEST_STDERR.with(|buf| buf.borrow_mut().take().unwrap_or_default());
        (result, bytes)
    }

    fn run_cwebp(args: &[&str]) -> c_int {
        // `-noasm` makes `cwebp_main` overwrite the global `VP8GetCPUInfo`, which the DSP init of
        // every other call reads. Tests run in parallel, so the calls are serialized and the
        // global is restored before the lock is released.
        // A panic in `cwebp_main` poisons the lock, so that later tests fail instead of running
        // with the global left cleared.
        static CWEBP_MAIN_LOCK: Mutex<()> = Mutex::new(());
        let _lock = CWEBP_MAIN_LOCK.lock().expect("CWEBP_MAIN_LOCK poisoned");
        let cstrings: Vec<CString> = args.iter().map(|s| CString::new(*s).unwrap()).collect();
        let mut argv: Vec<*const c_char> = cstrings.iter().map(|s| s.as_ptr()).collect();
        // SAFETY: `cstrings` owns all NUL-terminated strings referenced by `argv`, and
        // `CWEBP_MAIN_LOCK` serializes every access to `VP8GetCPUInfo` made by these tests.
        unsafe {
            let saved_cpu_info = VP8GetCPUInfo;
            let code = cwebp_main(argv.len() as c_int, argv.as_mut_ptr());
            VP8GetCPUInfo = saved_cpu_info;
            code
        }
    }

    fn run_cwebp_stdout_bytes(args: &[&str]) -> (c_int, Vec<u8>) {
        TEST_STDOUT.with(|buf| {
            *buf.borrow_mut() = Some(Vec::new());
        });
        let code = run_cwebp(args);
        let bytes = TEST_STDOUT.with(|buf| buf.borrow_mut().take().unwrap_or_default());
        (code, bytes)
    }

    fn run_cwebp_stdout(args: &[&str]) -> (c_int, String) {
        let (code, bytes) = run_cwebp_stdout_bytes(args);
        (code, String::from_utf8(bytes).unwrap())
    }

    fn webp_dimensions(data: &[u8]) -> (c_int, c_int) {
        let mut w: c_int = 0;
        let mut h: c_int = 0;
        // SAFETY: `data` is a valid slice and `w`/`h` are valid output pointers.
        let ok = unsafe { WebPGetInfo(data.as_ptr(), data.len(), &raw mut w, &raw mut h) };
        expect_eq!(ok, 1);
        (w, h)
    }

    fn temp_dir() -> PathBuf {
        std::env::var_os("TEST_TMPDIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir)
    }
}
