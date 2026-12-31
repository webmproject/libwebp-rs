// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! PNG decode.

#[cfg(feature = "have_png")]
use libc::{c_char, c_double, c_long, c_void, free, malloc, strcmp, strtol, INT_MAX};
use libc::{c_int, size_t};
#[cfg(feature = "have_png")]
use std::ffi::CStr;
#[cfg(feature = "have_png")]
use std::mem::offset_of;
#[cfg(feature = "have_png")]
use std::ptr::{self, null, null_mut};

#[cfg(feature = "have_png")]
use crate::example_format_decode::imageio_util::ImgIoUtilCheckSizeArgumentsOverflow;
use crate::example_format_decode::metadata::Metadata;
#[cfg(feature = "have_png")]
use crate::example_format_decode::metadata::MetadataPayload;
#[cfg(feature = "have_png")]
use crate::example_format_decode::png_ffi::*;
use webp_rs::webp::encode::WebPPicture;
#[cfg(feature = "have_png")]
use webp_rs::webp::encode::{WebPPictureImportRGB, WebPPictureImportRGBA};

// libpng calls the callbacks in this file through the C forwarders in
// imageio/png_cfi_shims.c, which refer to them by their exported names.

#[cfg(feature = "have_png")]
// SAFETY: Only png_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoPngDecErrorFunction))]
extern "C" fn error_function(png: png_structp, error: png_const_charp) {
    if !error.is_null() {
        let err_str = unsafe { CStr::from_ptr(error).to_string_lossy() };
        eprintln!("libpng error: {err_str}");
    }
    unsafe { png_longjmp(png, 1) };
}

#[cfg(feature = "have_png")]
// SAFETY: Only png_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoPngDecMallocFunc))]
extern "C" fn malloc_func(_png_ptr: png_structp, size: LocalPngAllocSize) -> png_voidp {
    if size != size as size_t {
        return null_mut();
    }
    if unsafe { ImgIoUtilCheckSizeArgumentsOverflow(size as u64, 1) } == 0 {
        return null_mut();
    }
    unsafe { malloc(size as size_t) as png_voidp }
}

#[cfg(feature = "have_png")]
// SAFETY: Only png_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoPngDecFreeFunc))]
extern "C" fn free_func(_png_ptr: png_structp, ptr: png_voidp) {
    unsafe { free(ptr) };
}

/// Converts the NULL terminated 'hexstring' which contains 2-byte character
/// representations of hex values to raw data.
/// 'hexstring' may contain values consisting of [A-F][a-f][0-9] in pairs,
/// e.g., 7af2..., separated by any number of newlines.
/// 'expected_length' is the anticipated processed size.
/// On success the raw buffer is returned with its length equivalent to
/// 'expected_length'. NULL is returned if the processed length is less than
/// 'expected_length' or any character aside from those above is encountered.
/// The returned buffer must be freed by the caller.
#[cfg(feature = "have_png")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn HexStringToBytes(
    hexstring: *const c_char,
    expected_length: size_t,
) -> *mut u8 {
    let mut src = hexstring;
    let mut actual_length: size_t = 0;
    let raw_data = unsafe { malloc(expected_length) as *mut u8 };
    let mut dst = raw_data;

    if raw_data.is_null() {
        return null_mut();
    }

    unsafe {
        while actual_length < expected_length && *src != 0 {
            if *src == b'\n' as c_char {
                src = src.add(1);
                continue;
            }
            let mut end: *mut c_char = null_mut();
            let mut val = [0 as c_char; 3];
            val[0] = *src;
            src = src.add(1);
            val[1] = *src;
            val[2] = 0;
            *dst = strtol(val.as_ptr(), &mut end, 16) as u8;
            dst = dst.add(1);
            if end != val.as_ptr().add(2) as *mut c_char {
                break;
            }
            actual_length = actual_length.wrapping_add(1);
            src = src.add(1);
        }
    }

    if actual_length != expected_length {
        unsafe { free(raw_data as *mut c_void) };
        return null_mut();
    }
    raw_data
}

/// ImageMagick formats 'raw profiles' as
/// '\n<name>\n<length>(%8lu)\n<hex payload>\n'.
///
/// # Safety
/// If `profile` is non-null and `profile_len > 0`, `profile` must point to at
/// least `profile_len` readable bytes followed by a NUL terminator (as libpng
/// guarantees for text chunks), and `payload` must be a valid, writable
/// `MetadataPayload`.
#[cfg(feature = "have_png")]
#[doc(hidden)]
pub unsafe fn process_raw_profile(
    profile: *const c_char,
    profile_len: size_t,
    payload: *mut MetadataPayload,
) -> c_int {
    let mut src = profile;
    let mut end: *mut c_char = null_mut();
    let name_and_length_size: size_t;
    let payload_size: size_t;

    if profile.is_null() || profile_len == 0 {
        return 0;
    }

    unsafe {
        if *src != b'\n' as c_char {
            eprintln!("Malformed raw profile, expected '\\n' got '\\x{:02X}'", *src as u8);
            return 0;
        }
        src = src.add(1);
        // skip the profile name and extract the length.
        while *src != 0 {
            let ch = *src;
            src = src.add(1);
            if ch == b'\n' as c_char {
                break;
            }
        }
        // libpng guarantees 'profile' ends with '\0' so the loop above and strtol()
        // below cannot read outside of the buffer.
        let expected_length: c_long = strtol(src, &mut end, 10);
        if *end != b'\n' as c_char {
            eprintln!("Malformed raw profile, expected '\\n' got '\\x{:02X}'", *end as u8);
            return 0;
        }
        end = end.add(1);
        if expected_length <= 0
            || expected_length > c_long::from(INT_MAX)
            || (expected_length as size_t) > profile_len / 2
        {
            eprintln!("Malformed raw profile, invalid length {expected_length}");
            return 0;
        }

        // 'end' now points to the profile payload.
        name_and_length_size = end.offset_from(profile) as size_t;
        debug_assert!(name_and_length_size <= profile_len);
        payload_size = profile_len - name_and_length_size;
        if (expected_length as size_t) * 2 - 1 > payload_size {
            eprintln!(
                "Truncated raw profile, expected at least {} hex chars, got {}",
                (expected_length as size_t) * 2 - 1,
                payload_size
            );
            return 0;
        }
        (*payload).bytes = HexStringToBytes(end, expected_length as size_t);
        if (*payload).bytes.is_null() {
            return 0;
        }
        (*payload).size = expected_length as size_t;
    }
    1
}

#[cfg(feature = "have_png")]
type ProcessFunc =
    unsafe fn(profile: *const c_char, profile_len: size_t, payload: *mut MetadataPayload) -> c_int;

#[cfg(feature = "have_png")]
struct PngMetadataMapEntry {
    name: *const c_char,
    process: Option<ProcessFunc>,
    storage_offset: size_t,
}

/// Copies raw `profile` bytes of length `profile_len` into `payload`.
///
/// # Safety
///
/// When `profile` is non-null, `profile_len > 0`, `profile_len <= isize::MAX`,
/// and `payload` is non-null:
/// - `profile` must point to at least `profile_len` consecutive initialized
///   bytes within a single live allocation of size `<= isize::MAX`, valid for
///   reads and not mutated concurrently for the duration of this call.
/// - `payload` must be properly aligned, dereferenceable, initialized, valid for
///   exclusive reads and writes of a [`MetadataPayload`] for the duration of
///   this call, and disjoint from `profile[..profile_len]`.
#[cfg(feature = "have_png")]
unsafe fn metadata_copy_adapter(
    profile: *const c_char,
    profile_len: size_t,
    payload: *mut MetadataPayload,
) -> c_int {
    if profile.is_null()
        || profile_len == 0
        || profile_len > isize::MAX as usize
        || payload.is_null()
        || !payload.is_aligned()
    {
        return 0;
    }
    // SAFETY: `profile` is non-null, `c_char`/`u8` has alignment 1,
    // `profile_len <= isize::MAX as usize`, and the caller guarantees `profile`
    // points to `profile_len` consecutive initialized, immutably valid bytes
    // within a single live allocation, disjoint from `payload`.
    let src = unsafe { std::slice::from_raw_parts(profile.cast::<u8>(), profile_len) };
    // SAFETY: `payload` is non-null, aligned, disjoint from `profile`, and the
    // caller guarantees exclusive access to an initialized `MetadataPayload` for
    // the duration of this call.
    let payload_ref = unsafe { &mut *payload };
    c_int::from(payload_ref.copy_from(src))
}

#[cfg(feature = "have_png")]
const PNG_METADATA_MAP: [PngMetadataMapEntry; 6] = [
    // https://exiftool.org/TagNames/PNG.html#TextualData
    // See also: ExifTool on CPAN.
    PngMetadataMapEntry {
        name: c"Raw profile type exif".as_ptr(),
        process: Some(process_raw_profile),
        storage_offset: offset_of!(Metadata, exif),
    },
    PngMetadataMapEntry {
        name: c"Raw profile type xmp".as_ptr(),
        process: Some(process_raw_profile),
        storage_offset: offset_of!(Metadata, xmp),
    },
    // Exiftool puts exif data in APP1 chunk, too.
    PngMetadataMapEntry {
        name: c"Raw profile type APP1".as_ptr(),
        process: Some(process_raw_profile),
        storage_offset: offset_of!(Metadata, exif),
    },
    // ImageMagick uses lowercase app1.
    PngMetadataMapEntry {
        name: c"Raw profile type app1".as_ptr(),
        process: Some(process_raw_profile),
        storage_offset: offset_of!(Metadata, exif),
    },
    // XMP Specification Part 3, Section 3 #PNG
    PngMetadataMapEntry {
        name: c"XML:com.adobe.xmp".as_ptr(),
        process: Some(metadata_copy_adapter),
        storage_offset: offset_of!(Metadata, xmp),
    },
    PngMetadataMapEntry { name: null(), process: None, storage_offset: 0 },
];

/// Looks for metadata at both the beginning and end of the PNG file, giving
/// preference to the head.
/// Returns true on success. The caller must use MetadataFree() on 'metadata' in
/// all cases.
#[cfg(feature = "have_png")]
unsafe fn extract_metadata_from_png(
    png: png_structp,
    head_info: png_infop,
    end_info: png_infop,
    metadata: *mut Metadata,
) -> c_int {
    unsafe {
        for p in 0..2 {
            let info = if p == 0 { head_info } else { end_info };
            let mut text: png_textp = null_mut();
            let num: png_uint_32 = png_get_text(png, info, &mut text, null_mut());

            // Look for an 'eXIf' tag. Preference is given to this tag as it's newer
            // than the TextualData tags.
            {
                let mut exif: png_bytep = null_mut();
                let mut len: png_uint_32 = 0;

                if png_get_eXIf_1(png, info, &mut len, &mut exif) == PNG_INFO_eXIf {
                    if !(*metadata).exif.bytes.is_null() {
                        eprintln!("Ignoring additional eXIf");
                    } else if exif.is_null() || len == 0 || isize::try_from(len).is_err() {
                        return 0;
                    } else {
                        // SAFETY: `exif` is non-null (checked above), `u8` has alignment 1,
                        // `len as size_t <= isize::MAX` (checked via `isize::try_from`), and
                        // `png_get_eXIf_1` guarantees `exif` points to `len` initialized,
                        // non-concurrently-mutated bytes in a live libpng allocation disjoint
                        // from `*metadata`.
                        let exif_slice = std::slice::from_raw_parts(exif, len as size_t);
                        if !(*metadata).exif.copy_from(exif_slice) {
                            return 0;
                        }
                    }
                }
            }

            // Look for EXIF / XMP metadata.
            if !text.is_null() {
                for i in 0..num {
                    let cur_text = &*text.add(i as usize);
                    let mut j = 0;
                    while !PNG_METADATA_MAP[j].name.is_null() {
                        if strcmp(cur_text.key, PNG_METADATA_MAP[j].name) == 0 {
                            let payload = (metadata as *mut u8)
                                .add(PNG_METADATA_MAP[j].storage_offset)
                                as *mut MetadataPayload;
                            let text_length: size_t = match cur_text.compression {
                                PNG_ITXT_COMPRESSION_NONE | PNG_ITXT_COMPRESSION_ZTXT => {
                                    cur_text.itxt_length
                                }
                                PNG_TEXT_COMPRESSION_NONE | PNG_TEXT_COMPRESSION_ZTXT | _ => {
                                    cur_text.text_length
                                }
                            };
                            if !(*payload).bytes.is_null() {
                                let key_str = CStr::from_ptr(cur_text.key).to_string_lossy();
                                eprintln!("Ignoring additional '{key_str}'");
                            } else {
                                let process =
                                    PNG_METADATA_MAP[j].process.expect("process function is set");
                                if process(cur_text.text, text_length, payload) == 0 {
                                    let key_str = CStr::from_ptr(cur_text.key).to_string_lossy();
                                    eprintln!("Failed to process: '{key_str}'");
                                    return 0;
                                }
                            }
                            break;
                        }
                        j += 1;
                    }
                }
            }

            // Look for an ICC profile.
            {
                let mut name: png_charp = null_mut();
                let mut comp_type: c_int = 0;
                let mut profile: png_bytep = null_mut();
                let mut len: png_uint_32 = 0;

                if png_get_iCCP(png, info, &mut name, &mut comp_type, &mut profile, &mut len)
                    == PNG_INFO_iCCP
                {
                    if !(*metadata).iccp.bytes.is_null() {
                        eprintln!("Ignoring additional iCCP");
                    } else if profile.is_null() || len == 0 || isize::try_from(len).is_err() {
                        return 0;
                    } else {
                        // SAFETY: `profile` is non-null (checked above), `u8` has alignment 1,
                        // `len as size_t <= isize::MAX` (checked via `isize::try_from`), and
                        // `png_get_iCCP` guarantees `profile` points to `len` initialized,
                        // non-concurrently-mutated bytes in a live libpng allocation disjoint
                        // from `*metadata`.
                        let profile_slice = std::slice::from_raw_parts(profile, len as size_t);
                        if !(*metadata).iccp.copy_from(profile_slice) {
                            return 0;
                        }
                    }
                }
            }
        }
    }
    1
}

#[cfg(feature = "have_png")]
#[repr(C)]
struct PngReadContext {
    data: *const u8,
    data_size: size_t,
    offset: size_t,
}

#[cfg(feature = "have_png")]
// SAFETY: Only png_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoPngDecReadFunc))]
extern "C" fn read_func(png_ptr: png_structp, data: png_bytep, length: size_t) {
    unsafe {
        let ctx = png_get_io_ptr(png_ptr) as *mut PngReadContext;
        if (*ctx).data_size.wrapping_sub((*ctx).offset) < length {
            png_error(png_ptr, c"ReadFunc: invalid read length (overflow)!".as_ptr());
        }
        ptr::copy_nonoverlapping((*ctx).data.add((*ctx).offset), data, length);
        (*ctx).offset = (*ctx).offset.wrapping_add(length);
    }
}

#[cfg(feature = "have_png")]
#[repr(C)]
struct ReadPngCleanupState {
    png: png_structp,
    info: png_infop,
    end_info: png_infop,
    rgb: *mut u8,
}

#[cfg(feature = "have_png")]
// SAFETY: Only png_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoPngDecErrorFunctionSilent))]
extern "C" fn error_function_silent(png: png_structp, _error: png_const_charp) {
    unsafe { png_longjmp(png, 1) };
}

#[cfg(feature = "have_png")]
// SAFETY: Only png_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoPngDecWarningFunctionSilent))]
extern "C" fn warning_function_silent(_png: png_structp, _warning: png_const_charp) {}

#[cfg(feature = "have_png")]
unsafe fn ReadPNGInternal(
    data: *const u8,
    data_size: size_t,
    pic: *mut WebPPicture,
    keep_alpha: c_int,
    metadata: *mut Metadata,
    width_out: *mut c_int,
    height_out: *mut c_int,
) -> c_int {
    if data.is_null() || data_size < 8 || unsafe { png_sig_cmp(data as png_bytep, 0, 8) } != 0 {
        return 0;
    }
    if pic.is_null() && (width_out.is_null() || height_out.is_null()) {
        return 0;
    }

    let mut context = PngReadContext { data, data_size, offset: 0 };
    let mut state = ReadPngCleanupState {
        png: null_mut(),
        info: null_mut(),
        end_info: null_mut(),
        rgb: null_mut(),
    };
    let state_ptr = &mut state as *mut ReadPngCleanupState;

    let cleanup = |state_ptr: *mut ReadPngCleanupState| unsafe {
        let mut png = ptr::read_volatile(&raw const (*state_ptr).png);
        let mut info = ptr::read_volatile(&raw const (*state_ptr).info);
        let mut end_info = ptr::read_volatile(&raw const (*state_ptr).end_info);
        let rgb = ptr::read_volatile(&raw const (*state_ptr).rgb);
        if !png.is_null() {
            png_destroy_read_struct(&mut png, &mut info, &mut end_info);
            ptr::write_volatile(&raw mut (*state_ptr).png, null_mut());
            ptr::write_volatile(&raw mut (*state_ptr).info, null_mut());
            ptr::write_volatile(&raw mut (*state_ptr).end_info, null_mut());
        }
        if !rgb.is_null() {
            free(rgb as *mut c_void);
            ptr::write_volatile(&raw mut (*state_ptr).rgb, null_mut());
        }
    };

    unsafe {
        let ver = png_get_header_ver(null());
        let png = png_create_read_struct_2(
            ver,
            null_mut(),
            None,
            None,
            null_mut(),
            Some(ImgIoPngDecMallocShim),
            Some(ImgIoPngDecFreeShim),
        );
        if png.is_null() {
            return 0;
        }
        ptr::write_volatile(&raw mut (*state_ptr).png, png);

        if pic.is_null() {
            png_set_error_fn(
                png,
                null_mut(),
                Some(ImgIoPngDecErrorSilentShim),
                Some(ImgIoPngDecWarningSilentShim),
            );
        } else {
            png_set_error_fn(png, null_mut(), Some(ImgIoPngDecErrorShim), None);
        }

        let jmpbuf_ptr = png_jmpbuf(png);
        if _setjmp(jmpbuf_ptr) != 0 {
            if !metadata.is_null() {
                // SAFETY: `metadata` is non-null (checked above) and points to an
                // aligned, initialized, exclusively accessible `Metadata` whose
                // payloads are either null or `malloc`-owned per `ReadPNG`'s caller
                // contract.
                (*metadata).free();
            }
            cleanup(state_ptr);
            return 0;
        }

        if !pic.is_null() && data_size > png_get_chunk_malloc_max(png) && data_size < (1usize << 24)
        {
            png_set_chunk_malloc_max(png, data_size);
        }

        'error_block: {
            let info = png_create_info_struct(png);
            if info.is_null() {
                break 'error_block;
            }
            ptr::write_volatile(&raw mut (*state_ptr).info, info);

            let mut end_info: png_infop = null_mut();
            if !pic.is_null() {
                end_info = png_create_info_struct(png);
                if end_info.is_null() {
                    break 'error_block;
                }
                ptr::write_volatile(&raw mut (*state_ptr).end_info, end_info);
            }

            png_set_read_fn(
                png,
                &mut context as *mut PngReadContext as png_voidp,
                Some(ImgIoPngDecReadShim),
            );
            png_read_info(png, info);

            let mut width: png_uint_32 = 0;
            let mut height: png_uint_32 = 0;
            let mut bit_depth: c_int = 0;
            let mut color_type: c_int = 0;
            let mut interlaced: c_int = 0;
            if png_get_IHDR(
                png,
                info,
                &mut width,
                &mut height,
                &mut bit_depth,
                &mut color_type,
                &mut interlaced,
                null_mut(),
                null_mut(),
            ) == 0
            {
                break 'error_block;
            }

            if !width_out.is_null() {
                *width_out = width as c_int;
            }
            if !height_out.is_null() {
                *height_out = height as c_int;
            }
            if pic.is_null() {
                cleanup(state_ptr);
                return 1;
            }

            png_set_strip_16(png);
            png_set_packing(png);
            if color_type == PNG_COLOR_TYPE_PALETTE {
                png_set_palette_to_rgb(png);
            }
            if color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA {
                if bit_depth < 8 {
                    png_set_expand_gray_1_2_4_to_8(png);
                }
                png_set_gray_to_rgb(png);
            }
            if png_get_valid(png, info, PNG_INFO_tRNS) != 0 {
                png_set_tRNS_to_alpha(png);
            }

            // Apply gamma correction if needed.
            {
                let mut image_gamma: c_double = 1.0 / 2.2;
                let screen_gamma: c_double = 2.2;
                let mut srgb_intent: c_int = 0;
                if png_get_sRGB(png, info, &mut srgb_intent) != 0
                    || png_get_gAMA(png, info, &mut image_gamma) != 0
                {
                    png_set_gamma(png, screen_gamma, image_gamma);
                }
            }

            if keep_alpha == 0 {
                png_set_strip_alpha(png);
            }

            let num_passes = png_set_interlace_handling(png);
            png_read_update_info(png, info);

            let num_channels = png_get_channels(png, info) as c_int;
            if num_channels != 3 && num_channels != 4 {
                break 'error_block;
            }
            let stride: u64 = (num_channels as u64).wrapping_mul(width as u64);
            if stride != stride as c_int as u64
                || ImgIoUtilCheckSizeArgumentsOverflow(stride, height as size_t) == 0
            {
                break 'error_block;
            }

            let rgb = malloc((stride as size_t).wrapping_mul(height as size_t)) as *mut u8;
            if rgb.is_null() {
                break 'error_block;
            }
            ptr::write_volatile(&raw mut (*state_ptr).rgb, rgb);

            for _ in 0..num_passes {
                let mut row = rgb;
                for _ in 0..height {
                    png_read_rows(png, &mut row, null_mut(), 1);
                    row = row.add(stride as usize);
                }
            }
            png_read_end(png, end_info);

            if !metadata.is_null() && extract_metadata_from_png(png, info, end_info, metadata) == 0
            {
                eprintln!("Error extracting PNG metadata!");
                break 'error_block;
            }

            (*pic).width = width as c_int;
            (*pic).height = height as c_int;
            let ok = if num_channels == 4 {
                WebPPictureImportRGBA(pic, rgb, stride as c_int)
            } else {
                WebPPictureImportRGB(pic, rgb, stride as c_int)
            };

            if ok == 0 {
                break 'error_block;
            }

            cleanup(state_ptr);
            return ok;
        }

        // Error path
        if !metadata.is_null() {
            // SAFETY: `metadata` is non-null (checked above) and points to an
            // aligned, initialized, exclusively accessible `Metadata` whose
            // payloads are either null or `malloc`-owned per `ReadPNG`'s caller
            // contract.
            (*metadata).free();
        }
        cleanup(state_ptr);
    }
    0
}

/// Reads a PNG from 'data', returning the decoded output in 'pic'.
/// Output is RGBA or YUVA, depending on pic->use_argb value.
/// If 'keep_alpha' is true and the PNG has an alpha channel, the output is RGBA
/// or YUVA. Otherwise, alpha channel is dropped and output is RGB or YUV.
/// Returns true on success.
///
/// # Safety
///
/// - `data` must be null, or valid for reads of `data_size` bytes, without
///   concurrent mutation, for the duration of the call.
/// - `pic` must be null, or point to an aligned, initialized, exclusively
///   accessible `WebPPicture` that is valid for `WebPPictureImportRGB` and
///   `WebPPictureImportRGBA`, which free and replace the buffers it owns: any
///   buffers it owns must have been allocated by libwebp (e.g. by
///   `WebPPictureAlloc` or an earlier import).
/// - `metadata` must be null, or point to an aligned, initialized (e.g. with
///   `MetadataInit`), exclusively accessible `Metadata` whose payloads are each
///   null or a buffer allocated by `libc::malloc`, since they are freed on
///   failure.
/// - `pic` and `metadata` must not overlap each other or `data`.
#[cfg(feature = "have_png")]
#[unsafe(export_name = prefix!(ReadPNG))]
pub unsafe extern "C" fn ReadPNG(
    data: *const u8,
    data_size: size_t,
    pic: *mut WebPPicture,
    keep_alpha: c_int,
    metadata: *mut Metadata,
) -> c_int {
    if pic.is_null() {
        return 0;
    }
    // SAFETY: `pic` is non-null (checked above), and the caller guarantees the
    // `# Safety` preconditions on `data`, `pic` and `metadata` that
    // `ReadPNGInternal` relies on. `width_out` and `height_out` are null, so
    // they are not written.
    unsafe { ReadPNGInternal(data, data_size, pic, keep_alpha, metadata, null_mut(), null_mut()) }
}

/// Reads a PNG header from 'data', returning the 'width' and 'height'.
/// Returns true on success.
///
/// # Safety
///
/// - `data` must be null, or valid for reads of `data_size` bytes, without
///   concurrent mutation, for the duration of the call.
/// - `width` and `height` must each be null, or point to an aligned `c_int`
///   that is valid for writes and does not overlap `data` or the other output.
#[cfg(feature = "have_png")]
#[unsafe(export_name = prefix!(ReadPngDimensions))]
pub unsafe extern "C" fn ReadPngDimensions(
    data: *const u8,
    data_size: size_t,
    width: *mut c_int,
    height: *mut c_int,
) -> c_int {
    // SAFETY: The caller guarantees the `# Safety` preconditions on `data`,
    // `width` and `height`. With a null `pic` and `metadata`,
    // `ReadPNGInternal` only reads `data` and writes the dimensions, and it
    // returns 0 without writing if `width` or `height` is null.
    unsafe { ReadPNGInternal(data, data_size, null_mut(), 0, null_mut(), width, height) }
}

/// Reads a PNG from 'data', returning the decoded output in 'pic'.
/// Output is RGBA or YUVA, depending on pic->use_argb value.
/// If 'keep_alpha' is true and the PNG has an alpha channel, the output is RGBA
/// or YUVA. Otherwise, alpha channel is dropped and output is RGB or YUV.
/// Returns true on success.
///
/// # Safety
///
/// This variant never accesses its arguments, so it has no preconditions of its
/// own. Callers should still meet the `# Safety` contract of the `have_png`
/// variant, which replaces it when PNG support is compiled in.
#[cfg(not(feature = "have_png"))]
#[unsafe(export_name = prefix!(ReadPNG))]
pub unsafe extern "C" fn ReadPNG(
    _data: *const u8,
    _data_size: size_t,
    _pic: *mut WebPPicture,
    _keep_alpha: c_int,
    _metadata: *mut Metadata,
) -> c_int {
    eprintln!(
        "PNG support not compiled. Please install the libpng development package before building."
    );
    0
}

/// Reads a PNG header from 'data', returning the 'width' and 'height'.
/// Returns true on success.
///
/// # Safety
///
/// This variant never accesses its arguments, so it has no preconditions of its
/// own. Callers should still meet the `# Safety` contract of the `have_png`
/// variant, which replaces it when PNG support is compiled in.
#[cfg(not(feature = "have_png"))]
#[unsafe(export_name = prefix!(ReadPngDimensions))]
pub unsafe extern "C" fn ReadPngDimensions(
    _data: *const u8,
    _data_size: size_t,
    _width: *mut c_int,
    _height: *mut c_int,
) -> c_int {
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::ptr::{null, null_mut};
    use webp_rs::webp::encode::{webp_picture_init, WebPPictureFree};

    #[cfg(feature = "have_png")]
    const PNG_1X1_RGB: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8, 2,
        0, 0, 0, 144, 119, 83, 222, 0, 0, 0, 12, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192, 0, 0,
        3, 1, 1, 0, 201, 254, 146, 239, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ];

    #[cfg(feature = "have_png")]
    const PNG_1X1_RGBA: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8, 6,
        0, 0, 0, 31, 21, 196, 137, 0, 0, 0, 13, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192, 208,
        0, 0, 4, 129, 1, 128, 44, 85, 206, 176, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ];

    #[cfg(feature = "have_png")]
    const PNG_1X1_GRAY: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8, 0,
        0, 0, 0, 58, 126, 155, 85, 0, 0, 0, 10, 73, 68, 65, 84, 120, 156, 99, 104, 0, 0, 0, 130, 0,
        129, 119, 205, 114, 182, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ];

    #[gtest]
    fn test_read_png_null() {
        let ret = unsafe { ReadPNG(null(), 0, null_mut(), 0, null_mut()) };
        expect_eq!(ret, 0);
    }

    #[gtest]
    fn test_read_png_invalid_data() {
        let mut pic = unsafe { std::mem::zeroed::<WebPPicture>() };
        expect_eq!(webp_picture_init(&mut pic), 1);

        let corrupt = b"not a png at all";
        let ok = unsafe { ReadPNG(corrupt.as_ptr(), corrupt.len(), &mut pic, 1, null_mut()) };
        expect_eq!(ok, 0);

        unsafe { WebPPictureFree(&mut pic) };
    }

    #[cfg(feature = "have_png")]
    #[gtest]
    fn test_read_png_1x1_rgb() {
        let mut pic = unsafe { std::mem::zeroed::<WebPPicture>() };
        expect_eq!(webp_picture_init(&mut pic), 1);
        pic.use_argb = 1;

        let mut metadata = unsafe { std::mem::zeroed::<Metadata>() };
        let ok =
            unsafe { ReadPNG(PNG_1X1_RGB.as_ptr(), PNG_1X1_RGB.len(), &mut pic, 1, &mut metadata) };
        expect_eq!(ok, 1);
        expect_eq!(pic.width, 1);
        expect_eq!(pic.height, 1);

        unsafe { WebPPictureFree(&mut pic) };
        unsafe { metadata.free() };
    }

    #[cfg(feature = "have_png")]
    #[gtest]
    fn test_read_png_1x1_rgba() {
        let mut pic = unsafe { std::mem::zeroed::<WebPPicture>() };
        expect_eq!(webp_picture_init(&mut pic), 1);
        pic.use_argb = 1;

        let mut metadata = unsafe { std::mem::zeroed::<Metadata>() };
        let ok = unsafe {
            ReadPNG(PNG_1X1_RGBA.as_ptr(), PNG_1X1_RGBA.len(), &mut pic, 1, &mut metadata)
        };
        expect_eq!(ok, 1);
        expect_eq!(pic.width, 1);
        expect_eq!(pic.height, 1);

        unsafe { WebPPictureFree(&mut pic) };
        unsafe { metadata.free() };
    }

    #[cfg(feature = "have_png")]
    #[gtest]
    fn test_read_png_1x1_gray() {
        let mut pic = unsafe { std::mem::zeroed::<WebPPicture>() };
        expect_eq!(webp_picture_init(&mut pic), 1);
        pic.use_argb = 1;

        let mut metadata = unsafe { std::mem::zeroed::<Metadata>() };
        let ok = unsafe {
            ReadPNG(PNG_1X1_GRAY.as_ptr(), PNG_1X1_GRAY.len(), &mut pic, 0, &mut metadata)
        };
        expect_eq!(ok, 1);
        expect_eq!(pic.width, 1);
        expect_eq!(pic.height, 1);

        unsafe { WebPPictureFree(&mut pic) };
        unsafe { metadata.free() };
    }

    #[cfg(feature = "have_png")]
    #[gtest]
    fn test_hex_string_to_bytes() {
        let hex_str = b"0A0B0c0d\0";
        let raw = unsafe { HexStringToBytes(hex_str.as_ptr() as *const c_char, 4) };
        expect_false!(raw.is_null());
        if !raw.is_null() {
            let slice = unsafe { std::slice::from_raw_parts(raw, 4) };
            expect_eq!(slice, &[0x0a, 0x0b, 0x0c, 0x0d]);
            unsafe { free(raw as *mut c_void) };
        }

        // Test with newlines
        let hex_str_newlines = b"0A\n0B\n0C\n0D\0";
        let raw2 = unsafe { HexStringToBytes(hex_str_newlines.as_ptr() as *const c_char, 4) };
        expect_false!(raw2.is_null());
        if !raw2.is_null() {
            let slice = unsafe { std::slice::from_raw_parts(raw2, 4) };
            expect_eq!(slice, &[0x0a, 0x0b, 0x0c, 0x0d]);
            unsafe { free(raw2 as *mut c_void) };
        }

        // Test invalid length
        let raw_invalid = unsafe { HexStringToBytes(hex_str.as_ptr() as *const c_char, 5) };
        expect_true!(raw_invalid.is_null());
    }

    #[cfg(feature = "have_png")]
    #[gtest]
    fn test_process_raw_profile() {
        let profile = b"\nICC Profile\n2\n0A0B\n\0";
        let mut payload = MetadataPayload { bytes: null_mut(), size: 0 };
        let ok = unsafe {
            process_raw_profile(profile.as_ptr() as *const c_char, profile.len(), &mut payload)
        };
        expect_eq!(ok, 1);
        expect_eq!(payload.size, 2);
        expect_false!(payload.bytes.is_null());
        if !payload.bytes.is_null() {
            let slice = unsafe { std::slice::from_raw_parts(payload.bytes, 2) };
            expect_eq!(slice, &[0x0a, 0x0b]);
            unsafe { free(payload.bytes as *mut c_void) };
        }
    }
}
