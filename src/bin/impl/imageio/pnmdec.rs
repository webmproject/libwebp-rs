// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! partial PNM format decoder (ppm/pgm)

use libc::{c_char, c_int, c_void, free, malloc, memcpy, size_t, strcmp};
use std::ffi::CStr;

use crate::example_format_decode::imageio_util::ImgIoUtilCheckSizeArgumentsOverflow;
use crate::example_format_decode::metadata::Metadata;
use webp_rs::webp::encode::{
    WebPPicture, WebPPictureImportRGB, WebPPictureImportRGBA, WEBP_MAX_DIMENSION,
};

// Rust port only: define snprintf & sscanf adequately for the targeted OS.
// Define our own FFI interface for snprintf and sscanf rather than using libc ones because libc
// doesn't provide them for Windows: https://github.com/rust-lang/libc/issues/4995

// Link against the Microsoft C Runtime on Windows
#[cfg(target_os = "windows")]
#[link(name = "msvcrt")]
unsafe extern "C" {
    pub fn snprintf(s: *mut c_char, maxlen: size_t, format: *const c_char, ...) -> c_int;
    pub fn sscanf(s: *const c_char, format: *const c_char, ...) -> c_int;
}

// Unix-like systems (Linux/macOS) automatically link the C standard library
#[cfg(not(target_os = "windows"))]
unsafe extern "C" {
    pub fn snprintf(s: *mut c_char, maxlen: size_t, format: *const c_char, ...) -> c_int;
    pub fn sscanf(s: *const c_char, format: *const c_char, ...) -> c_int;
}

const WIDTH_FLAG: c_int = 1 << 0;
const HEIGHT_FLAG: c_int = 1 << 1;
const DEPTH_FLAG: c_int = 1 << 2;
const MAXVAL_FLAG: c_int = 1 << 3;
const TUPLE_FLAG: c_int = 1 << 4;
const ALL_NEEDED_FLAGS: c_int = WIDTH_FLAG | HEIGHT_FLAG | DEPTH_FLAG | MAXVAL_FLAG;

#[repr(C)]
struct PNMInfo {
    data: *const u8,
    data_size: size_t,
    width: c_int,
    height: c_int,
    bytes_per_px: c_int,
    depth: c_int, // 1 (grayscale), 2 (grayscale + alpha), 3 (rgb), 4 (rgba)
    max_value: c_int,
    pnm_type: c_int, // 5, 6 or 7
    seen_flags: c_int,
}

// -----------------------------------------------------------------------------
// PNM decoding

const MAX_LINE_SIZE: usize = 1024;
const MIN_PNM_HEADER_SIZE: size_t = 3;

fn read_line(
    data: &[u8],
    mut off: size_t,
    out: &mut [c_char; MAX_LINE_SIZE + 1],
    out_size: &mut size_t,
) -> size_t {
    let mut i: size_t;
    *out_size = 0;
    loop {
        // To allow breaking early out of the loop.
        i = 0;
        while i < MAX_LINE_SIZE && off < data.len() {
            out[i] = data[off] as c_char;
            off += 1;
            if out[i] == '\n' as c_char {
                break;
            }
            i += 1;
        }
        if i > 0 && out[0] == '#' as c_char {
            while off < data.len() && data[off - 1] != b'\n' {
                off += 1;
            }
            if off < data.len() {
                // skip comment
                continue;
            }
            return 0;
        }
        if i == 0 {
            if off < data.len() {
                // empty line
                continue;
            }
            return 0;
        }
        break;
    }
    out[i] = 0; // safety sentinel
    *out_size = i;
    off
}

unsafe fn flag_error(flag: &str) -> size_t {
    eprintln!("PAM header error: flags '{}' already seen.", flag);
    0
}

/// Truncates long unrecognized PAM header lines to 20 bytes with `" ..."` and
/// replaces non-printable bytes with spaces using `u8` range checks to avoid
/// passing negative `c_char` values to `libc::isprint`.
fn sanitize_pam_error_line(out: &mut [c_char; MAX_LINE_SIZE + 1], out_size: size_t) {
    const ELLIPSIS: [u8; 5] = *b" ...\0"; // +1 = trailing \0
    if out_size > 20 {
        let start = 20 - ELLIPSIS.len();
        out[start..20].copy_from_slice(&ELLIPSIS.map(|b| b as c_char));
    }
    for byte in out.iter_mut() {
        if *byte == 0 {
            break;
        }
        let ch = *byte as u8;
        if !ch.is_ascii_graphic() && ch != b' ' {
            *byte = b' ' as c_char;
        }
    }
}

/// inspired from http://netpbm.sourceforge.net/doc/pam.html
///
/// # Safety
/// - `info` must be non-null, aligned for `PNMInfo`, and valid for reads and writes of `PNMInfo`
///   for the duration of the call.
/// - `(*info).data` must be non-null, valid for reads of `(*info).data_size` initialized `u8`
///   bytes within a single live allocation (`(*info).data_size <= isize::MAX as usize`), and not
///   mutated (in particular, disjoint from `info`) for the duration of the call.
unsafe fn read_pam_fields(info: *mut PNMInfo, mut off: size_t) -> size_t {
    let mut out: [c_char; MAX_LINE_SIZE + 1] = [0; MAX_LINE_SIZE + 1];
    let mut out_size: size_t = 0;
    let mut tmp: c_int = 0;
    let mut expected_depth: c_int = -1;
    debug_assert!(!info.is_null());
    // SAFETY: By `# Safety`, `info` is non-null, aligned, and valid for reads/writes of `PNMInfo`,
    // and `(*info).data` is non-null, disjoint from `info`, and valid for reads of
    // `(*info).data_size <= isize::MAX as usize` initialized `u8` bytes for the call duration.
    // `read_line` NUL-terminates `out` (`out_size <= MAX_LINE_SIZE`), and `sanitize_pam_error_line`
    // preserves NUL termination (stopping at NUL or writing `" ...\0"` within `out[..20]`), making
    // `out` valid for `sscanf`, `strcmp`, and `CStr::from_ptr`.
    unsafe {
        let data = std::slice::from_raw_parts((*info).data, (*info).data_size);
        loop {
            off = read_line(data, off, &mut out, &mut out_size);
            if off == 0 {
                return 0;
            }
            if sscanf(out.as_ptr(), "WIDTH %d\0".as_ptr() as *const c_char, &mut tmp) == 1 {
                if ((*info).seen_flags & WIDTH_FLAG) != 0 {
                    return flag_error("WIDTH");
                }
                (*info).seen_flags |= WIDTH_FLAG;
                (*info).width = tmp;
            } else if sscanf(out.as_ptr(), "HEIGHT %d\0".as_ptr() as *const c_char, &mut tmp) == 1 {
                if ((*info).seen_flags & HEIGHT_FLAG) != 0 {
                    return flag_error("HEIGHT");
                }
                (*info).seen_flags |= HEIGHT_FLAG;
                (*info).height = tmp;
            } else if sscanf(out.as_ptr(), "DEPTH %d\0".as_ptr() as *const c_char, &mut tmp) == 1 {
                if ((*info).seen_flags & DEPTH_FLAG) != 0 {
                    return flag_error("DEPTH");
                }
                (*info).seen_flags |= DEPTH_FLAG;
                (*info).depth = tmp;
            } else if sscanf(out.as_ptr(), "MAXVAL %d\0".as_ptr() as *const c_char, &mut tmp) == 1 {
                if ((*info).seen_flags & MAXVAL_FLAG) != 0 {
                    return flag_error("MAXVAL");
                }
                (*info).seen_flags |= MAXVAL_FLAG;
                (*info).max_value = tmp;
            } else if strcmp(out.as_ptr(), "TUPLTYPE RGB_ALPHA\0".as_ptr() as *const c_char) == 0 {
                expected_depth = 4;
                (*info).seen_flags |= TUPLE_FLAG;
            } else if strcmp(out.as_ptr(), "TUPLTYPE RGB\0".as_ptr() as *const c_char) == 0 {
                expected_depth = 3;
                (*info).seen_flags |= TUPLE_FLAG;
            } else if strcmp(out.as_ptr(), "TUPLTYPE GRAYSCALE_ALPHA\0".as_ptr() as *const c_char)
                == 0
            {
                expected_depth = 2;
                (*info).seen_flags |= TUPLE_FLAG;
            } else if strcmp(out.as_ptr(), "TUPLTYPE GRAYSCALE\0".as_ptr() as *const c_char) == 0 {
                expected_depth = 1;
                (*info).seen_flags |= TUPLE_FLAG;
            } else if strcmp(out.as_ptr(), "ENDHDR\0".as_ptr() as *const c_char) == 0 {
                break;
            } else {
                sanitize_pam_error_line(&mut out, out_size);
                let out = CStr::from_ptr(out.as_ptr());
                eprintln!("PAM header error: unrecognized entry [{}]", out.to_string_lossy());
                return 0;
            }
        }
        if ((*info).seen_flags & ALL_NEEDED_FLAGS) != ALL_NEEDED_FLAGS {
            eprintln!(
                "PAM header error: missing tags{}{}{}{}",
                if ((*info).seen_flags & WIDTH_FLAG) != 0 { "" } else { " WIDTH" },
                if ((*info).seen_flags & HEIGHT_FLAG) != 0 { "" } else { " HEIGHT" },
                if ((*info).seen_flags & DEPTH_FLAG) != 0 { "" } else { " DEPTH" },
                if ((*info).seen_flags & MAXVAL_FLAG) != 0 { "" } else { " MAXVAL" },
            );
            return 0;
        }
        if expected_depth != -1 && (*info).depth != expected_depth {
            eprintln!(
                "PAM header error: expected DEPTH {} but got DEPTH {}",
                expected_depth,
                (*info).depth
            );
            return 0;
        }
    }
    off
}

/// # Safety
/// - When `info.data` is non-null and `info.data_size >= MIN_PNM_HEADER_SIZE`, `info.data` must be
///   valid for reads of `info.data_size` initialized `u8` bytes within a single live allocation
///   (`info.data_size <= isize::MAX as usize`), and must not be mutated (in particular, must not
///   alias `info`) for the duration of the call.
unsafe fn read_header(info: &mut PNMInfo) -> size_t {
    let mut off: size_t = 0;
    let mut out: [c_char; MAX_LINE_SIZE + 1] = [0; MAX_LINE_SIZE + 1];
    let mut out_size: size_t = 0;
    if (*info).data.is_null() || (*info).data_size < MIN_PNM_HEADER_SIZE {
        return 0;
    }

    (*info).width = 0;
    (*info).height = 0;
    (*info).pnm_type = -1;
    (*info).seen_flags = 0;
    (*info).bytes_per_px = 0;
    (*info).depth = 0;
    (*info).max_value = 0;

    // SAFETY: The guard above verified `!info.data.is_null()` and
    // `info.data_size >= MIN_PNM_HEADER_SIZE`, so by `# Safety`, `info.data` is valid for reads of
    // `info.data_size <= isize::MAX as usize` initialized `u8` bytes and disjoint from `info` for
    // the call duration. `read_line` NUL-terminates `out` for `sscanf`, and mutating `info` fields
    // (including via `read_pam_fields`, after which `data` is not read again) never aliases `data`.
    unsafe {
        let data = std::slice::from_raw_parts((*info).data, (*info).data_size);
        off = read_line(data, off, &mut out, &mut out_size);
        if off == 0
            || sscanf(out.as_ptr(), "P%d\0".as_ptr() as *const c_char, &mut (*info).pnm_type) != 1
        {
            return 0;
        }
        if (*info).pnm_type == 7 {
            off = read_pam_fields(info, off);
        } else {
            off = read_line(data, off, &mut out, &mut out_size);
            if off == 0
                || sscanf(
                    out.as_ptr(),
                    "%d %d\0".as_ptr() as *const c_char,
                    &mut (*info).width,
                    &mut (*info).height,
                ) != 2
            {
                return 0;
            }
            off = read_line(data, off, &mut out, &mut out_size);
            if off == 0
                || sscanf(out.as_ptr(), "%d\0".as_ptr() as *const c_char, &mut (*info).max_value)
                    != 1
            {
                return 0;
            }

            // finish initializing missing fields
            (*info).depth = if (*info).pnm_type == 5 { 1 } else { 3 };
        }
    }
    // perform some basic numerical validation
    if (*info).width <= 0
        || (*info).height <= 0
        || (*info).pnm_type <= 0
        || (*info).pnm_type >= 9
        || (*info).depth <= 0
        || (*info).depth > 4
        || (*info).max_value <= 0
        || (*info).max_value >= 65536
    {
        return 0;
    }
    (*info).bytes_per_px = (*info).depth * (if (*info).max_value > 255 { 2 } else { 1 });
    off
}

/// Checks that `offset + pixel_bytes` does not overflow `size_t` and fits within `data_size`.
fn has_sufficient_pixel_data(data_size: size_t, offset: size_t, pixel_bytes: u64) -> bool {
    usize::try_from(pixel_bytes)
        .ok()
        .and_then(|bytes| offset.checked_add(bytes))
        .is_some_and(|end| end <= data_size)
}

/// Reads a PNM file from 'data', returning the decoded output in 'pic'.
/// The output is RGB or YUV depending on pic->use_argb value.
/// Returns true on success.
/// 'metadata' has no effect, but is kept for coherence with other signatures
/// for image readers.
// SAFETY: Declared in imageio/pnmdec.h; image_dec_cfi_shims.c calls it by this name.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ReadPNM))]
pub unsafe extern "C" fn ReadPNM(
    data: *const u8,
    data_size: size_t,
    pic: *mut WebPPicture,
    keep_alpha: c_int,
    _metadata: *mut Metadata,
) -> c_int {
    let ok: c_int;
    let stride: u64;
    let pixel_bytes: u64;
    let sample_size: u64;
    let depth: u64;
    let rgb: *mut u8;
    let mut tmp_rgb: *mut u8;
    let mut offset: size_t;
    let mut info = PNMInfo {
        data,
        data_size,
        width: 0,
        height: 0,
        bytes_per_px: 0,
        depth: 0,
        max_value: 0,
        pnm_type: 0,
        seen_flags: 0,
    };

    offset = unsafe { read_header(&mut info) };
    if offset == 0 {
        eprintln!("Error parsing PNM header.");
        return 0;
    }

    if info.pnm_type < 5 || info.pnm_type > 7 {
        eprintln!("Unsupported P{} PNM format.", info.pnm_type);
        return 0;
    }

    // Some basic validations.
    if pic.is_null() {
        return 0;
    }
    if info.width > WEBP_MAX_DIMENSION as c_int || info.height > WEBP_MAX_DIMENSION as c_int {
        eprintln!("Invalid {}x{} dimension for PNM", info.width, info.height);
        return 0;
    }

    pixel_bytes = info.width as u64 * info.height as u64 * info.bytes_per_px as u64;
    if !has_sufficient_pixel_data(data_size, offset, pixel_bytes) {
        eprintln!("Truncated PNM file (P{}).", info.pnm_type);
        return 0;
    }
    sample_size = if info.max_value > 255 { 2 } else { 1 };
    // final depth
    depth = if info.depth == 1 || info.depth == 3 || keep_alpha == 0 { 3 } else { 4 };
    stride = depth * info.width as u64;
    let overflow =
        unsafe { ImgIoUtilCheckSizeArgumentsOverflow(stride, info.height as size_t) == 0 };
    if stride != stride as size_t as u64 || overflow {
        return 0;
    }

    let Some(alloc_size) =
        usize::try_from(stride).ok().and_then(|s| s.checked_mul(info.height as size_t))
    else {
        return 0;
    };
    rgb = unsafe { malloc(alloc_size) as *mut u8 };
    if rgb.is_null() {
        return 0;
    }

    // Convert input.
    // We only optimize for the sample_size=1, max_value=255, depth=1 case.
    unsafe {
        tmp_rgb = rgb;
        for _ in 0..info.height {
            let in_ptr = data.add(offset);
            offset += (info.bytes_per_px * info.width) as size_t;
            debug_assert!(offset <= data_size);
            if info.max_value == 255 && info.depth >= 3 {
                // RGB or RGBA
                if info.depth == 3 || keep_alpha != 0 {
                    memcpy(
                        tmp_rgb as *mut c_void,
                        in_ptr as *const c_void,
                        (info.depth * info.width) as size_t,
                    );
                } else {
                    debug_assert!(info.depth == 4 && keep_alpha == 0);
                    for i in 0..info.width {
                        *tmp_rgb.add((3 * i + 0) as usize) = *in_ptr.add((4 * i + 0) as usize);
                        *tmp_rgb.add((3 * i + 1) as usize) = *in_ptr.add((4 * i + 1) as usize);
                        *tmp_rgb.add((3 * i + 2) as usize) = *in_ptr.add((4 * i + 2) as usize);
                    }
                }
            } else {
                // Unoptimized case, we need to handle non-trivial operations:
                //   * convert 16b to 8b (if max_value > 255)
                //   * rescale to [0..255] range (if max_value != 255)
                //   * drop the alpha channel (if keep_alpha is false)
                let round: u32 = (info.max_value / 2) as u32;
                let mut k: c_int = 0;
                for i in 0..info.width * info.depth {
                    let mut v: u32 = if sample_size == 2 {
                        256u32 * (*in_ptr.add((2 * i + 0) as usize) as u32)
                            + (*in_ptr.add((2 * i + 1) as usize) as u32)
                    } else {
                        *in_ptr.add(i as usize) as u32
                    };
                    if info.max_value != 255 {
                        v = (v * 255u32 + round) / info.max_value as u32;
                    }
                    if v > 255u32 {
                        v = 255u32;
                    }
                    if info.depth > 2 {
                        if keep_alpha == 0 && info.depth == 4 && (i % 4) == 3 {
                            // skip alpha
                        } else {
                            *tmp_rgb.add(k as usize) = v as u8;
                            k += 1;
                        }
                    } else if info.depth == 1 || (i % 2) == 0 {
                        *tmp_rgb.add((k + 0) as usize) = v as u8;
                        *tmp_rgb.add((k + 1) as usize) = v as u8;
                        *tmp_rgb.add((k + 2) as usize) = v as u8;
                        k += 3;
                    } else if keep_alpha != 0 && info.depth == 2 {
                        *tmp_rgb.add(k as usize) = v as u8;
                        k += 1;
                    } else {
                        // skip alpha
                    }
                }
            }
            tmp_rgb = tmp_rgb.add(stride as usize);
        }
    }

    // WebP conversion.
    unsafe {
        (*pic).width = info.width;
        (*pic).height = info.height;
        ok = if depth == 4 {
            WebPPictureImportRGBA(pic, rgb, stride as c_int)
        } else {
            WebPPictureImportRGB(pic, rgb, stride as c_int)
        };
    }

    unsafe { free(rgb as *mut c_void) };
    ok
}

/// Reads a PNM header from 'data', returning the 'width' and 'height'.
/// Returns true on success.
#[unsafe(export_name = prefix!(ReadPnmDimensions))]
pub unsafe extern "C" fn ReadPnmDimensions(
    data: *const u8,
    data_size: size_t,
    width: *mut c_int,
    height: *mut c_int,
) -> c_int {
    if data.is_null() || width.is_null() || height.is_null() {
        return 0;
    }
    let mut info = PNMInfo {
        data,
        data_size,
        width: 0,
        height: 0,
        bytes_per_px: 0,
        depth: 0,
        max_value: 0,
        pnm_type: 0,
        seen_flags: 0,
    };
    if unsafe { read_header(&mut info) } == 0 || info.pnm_type < 5 || info.pnm_type > 7 {
        return 0;
    }
    unsafe {
        *width = info.width;
        *height = info.height;
    }
    1
}

// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use webp_rs::webp::encode::{webp_picture_init, WebPPictureFree};

    #[gtest]
    fn test_read_pnm_basic() {
        let data = b"P6\n1 1\n255\n\xff\x00\x00";
        let mut pic = unsafe { std::mem::zeroed::<WebPPicture>() };
        expect_eq!(webp_picture_init(&mut pic), 1);
        pic.use_argb = 1;

        let mut metadata = unsafe { std::mem::zeroed::<Metadata>() };
        let ok = unsafe { ReadPNM(data.as_ptr(), data.len(), &mut pic, 1, &mut metadata) };
        expect_eq!(ok, 1);
        expect_eq!(pic.width, 1);
        expect_eq!(pic.height, 1);

        unsafe { WebPPictureFree(&mut pic) };
    }

    #[gtest]
    fn test_read_pnm_grayscale() {
        let data = b"P5\n1 1\n255\n\x80";
        let mut pic = unsafe { std::mem::zeroed::<WebPPicture>() };
        expect_eq!(webp_picture_init(&mut pic), 1);

        let mut metadata = unsafe { std::mem::zeroed::<Metadata>() };
        let ok = unsafe { ReadPNM(data.as_ptr(), data.len(), &mut pic, 1, &mut metadata) };
        expect_eq!(ok, 1);
        expect_eq!(pic.width, 1);
        expect_eq!(pic.height, 1);

        unsafe { WebPPictureFree(&mut pic) };
    }

    #[gtest]
    fn test_read_line() {
        let data = b"line1\n# comment\nline2";
        let mut out = ['A' as c_char; MAX_LINE_SIZE + 1];
        let mut out_size: size_t = 0;
        let mut off: size_t = 0;

        // Read line1
        off = read_line(data, off, &mut out, &mut out_size);
        expect_eq!(out_size, 5);
        expect_eq!(out[5], 0);
        expect_eq!(off, 6);
        expect_eq!(unsafe { CStr::from_ptr(out.as_ptr()).to_bytes() }, b"line1");

        // Read line2 (skips comment)
        // Reset out to be sure it's overwritten
        for val in out.iter_mut() {
            *val = 'B' as c_char;
        }
        off = read_line(data, off, &mut out, &mut out_size);
        expect_eq!(out_size, 5);
        expect_eq!(out[5], 0);
        expect_eq!(off, data.len());
        expect_eq!(unsafe { CStr::from_ptr(out.as_ptr()).to_bytes() }, b"line2");
    }

    #[gtest]
    fn test_read_line_max_size() {
        let mut data = vec![b'a'; MAX_LINE_SIZE + 10];
        data[MAX_LINE_SIZE - 1] = b'b';
        data[MAX_LINE_SIZE] = b'\n';

        let mut out = [0 as c_char; MAX_LINE_SIZE + 1];
        let mut out_size: size_t = 0;
        let off = read_line(&data, 0, &mut out, &mut out_size);

        // It should stop at MAX_LINE_SIZE
        expect_eq!(out_size, MAX_LINE_SIZE);
        expect_eq!(out[MAX_LINE_SIZE], 0);
        expect_eq!(off, MAX_LINE_SIZE as size_t);
    }

    #[gtest]
    fn test_read_pam_long_unrecognized() {
        let data = b"P7\nWIDTH 1\nHEIGHT 1\nDEPTH 1\nMAXVAL 255\nTUPLTYPE GRAYSCALE\nTHIS_IS_A_VERY_LONG_UNRECOGNIZED_FIELD_NAME_THAT_SHOULD_BE_TRUNCATED\nENDHDR\n\x80";
        let mut pic = unsafe { std::mem::zeroed::<WebPPicture>() };
        expect_eq!(webp_picture_init(&mut pic), 1);

        let mut metadata = unsafe { std::mem::zeroed::<Metadata>() };
        let ok = unsafe { ReadPNM(data.as_ptr(), data.len(), &mut pic, 1, &mut metadata) };
        // It should fail to parse the header because of the unrecognized field
        expect_eq!(ok, 0);

        unsafe { WebPPictureFree(&mut pic) };
    }

    #[gtest]
    fn test_read_pam_fields_valid() {
        let data = b"WIDTH 123\nHEIGHT 456\nDEPTH 3\nMAXVAL 255\nTUPLTYPE RGB\nENDHDR\n";
        let mut info = PNMInfo {
            data: data.as_ptr(),
            data_size: data.len(),
            width: 0,
            height: 0,
            bytes_per_px: 0,
            depth: 0,
            max_value: 0,
            pnm_type: 7,
            seen_flags: 0,
        };
        let off = unsafe { read_pam_fields(&mut info, 0) };
        expect_ne!(off, 0);
        expect_eq!(info.width, 123);
        expect_eq!(info.height, 456);
        expect_eq!(info.depth, 3);
        expect_eq!(info.max_value, 255);
        expect_eq!(
            info.seen_flags,
            WIDTH_FLAG | HEIGHT_FLAG | DEPTH_FLAG | MAXVAL_FLAG | TUPLE_FLAG
        );
        expect_eq!(off, data.len() as size_t);
    }

    #[gtest]
    fn test_read_pam_fields_missing_width() {
        let data = b"HEIGHT 456\nDEPTH 3\nMAXVAL 255\nENDHDR\n";
        let mut info = PNMInfo {
            data: data.as_ptr(),
            data_size: data.len(),
            width: 0,
            height: 0,
            bytes_per_px: 0,
            depth: 0,
            max_value: 0,
            pnm_type: 7,
            seen_flags: 0,
        };
        let off = unsafe { read_pam_fields(&mut info, 0) };
        expect_eq!(off, 0);
    }

    #[gtest]
    fn test_read_pam_fields_missing_height() {
        let data = b"WIDTH 123\nDEPTH 3\nMAXVAL 255\nENDHDR\n";
        let mut info = PNMInfo {
            data: data.as_ptr(),
            data_size: data.len(),
            width: 0,
            height: 0,
            bytes_per_px: 0,
            depth: 0,
            max_value: 0,
            pnm_type: 7,
            seen_flags: 0,
        };
        let off = unsafe { read_pam_fields(&mut info, 0) };
        expect_eq!(off, 0);
    }

    #[gtest]
    fn test_read_pam_fields_missing_depth() {
        let data = b"WIDTH 123\nHEIGHT 456\nMAXVAL 255\nENDHDR\n";
        let mut info = PNMInfo {
            data: data.as_ptr(),
            data_size: data.len(),
            width: 0,
            height: 0,
            bytes_per_px: 0,
            depth: 0,
            max_value: 0,
            pnm_type: 7,
            seen_flags: 0,
        };
        let off = unsafe { read_pam_fields(&mut info, 0) };
        expect_eq!(off, 0);
    }

    #[gtest]
    fn test_read_pam_fields_missing_maxval() {
        let data = b"WIDTH 123\nHEIGHT 456\nDEPTH 3\nENDHDR\n";
        let mut info = PNMInfo {
            data: data.as_ptr(),
            data_size: data.len(),
            width: 0,
            height: 0,
            bytes_per_px: 0,
            depth: 0,
            max_value: 0,
            pnm_type: 7,
            seen_flags: 0,
        };
        let off = unsafe { read_pam_fields(&mut info, 0) };
        expect_eq!(off, 0);
    }

    #[gtest]
    fn test_read_pam_fields_duplicate_width() {
        let data = b"WIDTH 123\nWIDTH 123\nHEIGHT 456\nDEPTH 3\nMAXVAL 255\nENDHDR\n";
        let mut info = PNMInfo {
            data: data.as_ptr(),
            data_size: data.len(),
            width: 0,
            height: 0,
            bytes_per_px: 0,
            depth: 0,
            max_value: 0,
            pnm_type: 7,
            seen_flags: 0,
        };
        let off = unsafe { read_pam_fields(&mut info, 0) };
        expect_eq!(off, 0);
    }

    #[gtest]
    fn test_read_pam_fields_duplicate_height() {
        let data = b"WIDTH 123\nHEIGHT 456\nHEIGHT 456\nDEPTH 3\nMAXVAL 255\nENDHDR\n";
        let mut info = PNMInfo {
            data: data.as_ptr(),
            data_size: data.len(),
            width: 0,
            height: 0,
            bytes_per_px: 0,
            depth: 0,
            max_value: 0,
            pnm_type: 7,
            seen_flags: 0,
        };
        let off = unsafe { read_pam_fields(&mut info, 0) };
        expect_eq!(off, 0);
    }

    #[gtest]
    fn test_read_pam_fields_duplicate_depth() {
        let data = b"WIDTH 123\nHEIGHT 456\nDEPTH 3\nDEPTH 3\nMAXVAL 255\nENDHDR\n";
        let mut info = PNMInfo {
            data: data.as_ptr(),
            data_size: data.len(),
            width: 0,
            height: 0,
            bytes_per_px: 0,
            depth: 0,
            max_value: 0,
            pnm_type: 7,
            seen_flags: 0,
        };
        let off = unsafe { read_pam_fields(&mut info, 0) };
        expect_eq!(off, 0);
    }

    #[gtest]
    fn test_read_pam_fields_duplicate_maxval() {
        let data = b"WIDTH 123\nHEIGHT 456\nDEPTH 3\nMAXVAL 255\nMAXVAL 255\nENDHDR\n";
        let mut info = PNMInfo {
            data: data.as_ptr(),
            data_size: data.len(),
            width: 0,
            height: 0,
            bytes_per_px: 0,
            depth: 0,
            max_value: 0,
            pnm_type: 7,
            seen_flags: 0,
        };
        let off = unsafe { read_pam_fields(&mut info, 0) };
        expect_eq!(off, 0);
    }

    #[gtest]
    fn test_read_pam_fields_depth_mismatch_rgb() {
        let data = b"WIDTH 123\nHEIGHT 456\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB\nENDHDR\n";
        let mut info = PNMInfo {
            data: data.as_ptr(),
            data_size: data.len(),
            width: 0,
            height: 0,
            bytes_per_px: 0,
            depth: 0,
            max_value: 0,
            pnm_type: 7,
            seen_flags: 0,
        };
        let off = unsafe { read_pam_fields(&mut info, 0) };
        expect_eq!(off, 0);
    }

    #[gtest]
    fn test_read_pam_fields_depth_mismatch_rgba() {
        let data = b"WIDTH 123\nHEIGHT 456\nDEPTH 3\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n";
        let mut info = PNMInfo {
            data: data.as_ptr(),
            data_size: data.len(),
            width: 0,
            height: 0,
            bytes_per_px: 0,
            depth: 0,
            max_value: 0,
            pnm_type: 7,
            seen_flags: 0,
        };
        let off = unsafe { read_pam_fields(&mut info, 0) };
        expect_eq!(off, 0);
    }

    #[gtest]
    fn test_read_pam_fields_depth_mismatch_grayscale() {
        let data = b"WIDTH 123\nHEIGHT 456\nDEPTH 2\nMAXVAL 255\nTUPLTYPE GRAYSCALE\nENDHDR\n";
        let mut info = PNMInfo {
            data: data.as_ptr(),
            data_size: data.len(),
            width: 0,
            height: 0,
            bytes_per_px: 0,
            depth: 0,
            max_value: 0,
            pnm_type: 7,
            seen_flags: 0,
        };
        let off = unsafe { read_pam_fields(&mut info, 0) };
        expect_eq!(off, 0);
    }

    #[gtest]
    fn test_read_pam_fields_depth_mismatch_grayscale_alpha() {
        let data =
            b"WIDTH 123\nHEIGHT 456\nDEPTH 1\nMAXVAL 255\nTUPLTYPE GRAYSCALE_ALPHA\nENDHDR\n";
        let mut info = PNMInfo {
            data: data.as_ptr(),
            data_size: data.len(),
            width: 0,
            height: 0,
            bytes_per_px: 0,
            depth: 0,
            max_value: 0,
            pnm_type: 7,
            seen_flags: 0,
        };
        let off = unsafe { read_pam_fields(&mut info, 0) };
        expect_eq!(off, 0);
    }

    #[gtest]
    fn test_read_pam_fields_tuple_types() {
        let test_cases: [(&[u8], c_int); 4] = [
            (b"WIDTH 1\nHEIGHT 1\nDEPTH 1\nMAXVAL 255\nTUPLTYPE GRAYSCALE\nENDHDR\n", 1),
            (b"WIDTH 1\nHEIGHT 1\nDEPTH 2\nMAXVAL 255\nTUPLTYPE GRAYSCALE_ALPHA\nENDHDR\n", 2),
            (b"WIDTH 1\nHEIGHT 1\nDEPTH 3\nMAXVAL 255\nTUPLTYPE RGB\nENDHDR\n", 3),
            (b"WIDTH 1\nHEIGHT 1\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", 4),
        ];

        for (data, expected_depth) in test_cases {
            let mut info = PNMInfo {
                data: data.as_ptr(),
                data_size: data.len(),
                width: 0,
                height: 0,
                bytes_per_px: 0,
                depth: 0,
                max_value: 0,
                pnm_type: 7,
                seen_flags: 0,
            };
            let off = unsafe { read_pam_fields(&mut info, 0) };
            expect_ne!(off, 0);
            expect_eq!(info.depth, expected_depth);
        }
    }

    #[gtest]
    fn test_read_pam_fields_unrecognized_entry() {
        let data = b"WIDTH 123\nHEIGHT 456\nDEPTH 3\nMAXVAL 255\nUNKNOWN_TAG 1\nENDHDR\n";
        let mut info = PNMInfo {
            data: data.as_ptr(),
            data_size: data.len(),
            width: 0,
            height: 0,
            bytes_per_px: 0,
            depth: 0,
            max_value: 0,
            pnm_type: 7,
            seen_flags: 0,
        };
        let off = unsafe { read_pam_fields(&mut info, 0) };
        expect_eq!(off, 0);
    }

    #[gtest]
    fn test_read_pam_fields_no_endhdr() {
        let data = b"WIDTH 123\nHEIGHT 456\nDEPTH 3\nMAXVAL 255\n";
        let mut info = PNMInfo {
            data: data.as_ptr(),
            data_size: data.len(),
            width: 0,
            height: 0,
            bytes_per_px: 0,
            depth: 0,
            max_value: 0,
            pnm_type: 7,
            seen_flags: 0,
        };
        let off = unsafe { read_pam_fields(&mut info, 0) };
        expect_eq!(off, 0);
    }

    #[gtest]
    fn test_sanitize_pam_error_line_non_ascii_and_truncation() {
        let mut out = [0 as c_char; MAX_LINE_SIZE + 1];
        let input = b"\x01\x7f\x80\xfe\xffBAD_TAG";
        for (dst, &src) in out.iter_mut().zip(input.iter()) {
            *dst = src as c_char;
        }
        sanitize_pam_error_line(&mut out, input.len());
        let sanitized = unsafe { CStr::from_ptr(out.as_ptr()) }.to_bytes();
        expect_eq!(sanitized, b"     BAD_TAG");

        let mut long_out = [0 as c_char; MAX_LINE_SIZE + 1];
        let long_input = b"TAG_\x80\xfe_WITH_MORE_THAN_TWENTY_BYTES";
        for (dst, &src) in long_out.iter_mut().zip(long_input.iter()) {
            *dst = src as c_char;
        }
        sanitize_pam_error_line(&mut long_out, long_input.len());
        let sanitized_long = unsafe { CStr::from_ptr(long_out.as_ptr()) }.to_bytes();
        expect_eq!(sanitized_long, b"TAG_  _WITH_MOR ...");
    }

    #[gtest]
    fn test_read_pam_fields_unrecognized_high_bit_bytes() {
        let data = b"WIDTH 1\nHEIGHT 1\nDEPTH 1\nMAXVAL 255\n\x80\xfe\xff\x01_VERY_LONG_BAD_TAG_NAME\nENDHDR\n";
        let mut info = PNMInfo {
            data: data.as_ptr(),
            data_size: data.len(),
            width: 0,
            height: 0,
            bytes_per_px: 0,
            depth: 0,
            max_value: 0,
            pnm_type: 7,
            seen_flags: 0,
        };
        let off = unsafe { read_pam_fields(&mut info, 0) };
        expect_eq!(off, 0);
    }

    #[gtest]
    fn test_has_sufficient_pixel_data_overflow_and_bounds() {
        expect_false!(has_sufficient_pixel_data(usize::MAX, usize::MAX - 10, 11));
        expect_true!(has_sufficient_pixel_data(usize::MAX, usize::MAX - 10, 10));
        expect_false!(has_sufficient_pixel_data(100, 105, 0));
        expect_false!(has_sufficient_pixel_data(100, 50, u64::MAX));
        expect_true!(has_sufficient_pixel_data(100, 50, 50));
    }

    #[gtest]
    fn test_read_pnm_truncated_large_dimensions() {
        let data = b"P6\n16383 16383\n255\n\x00";
        let mut pic = unsafe { std::mem::zeroed::<WebPPicture>() };
        expect_eq!(webp_picture_init(&mut pic), 1);

        let mut metadata = unsafe { std::mem::zeroed::<Metadata>() };
        let ok = unsafe { ReadPNM(data.as_ptr(), data.len(), &mut pic, 1, &mut metadata) };
        expect_eq!(ok, 0);

        unsafe { WebPPictureFree(&mut pic) };
    }
}
