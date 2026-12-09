// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! JPEG decode.

use libc::{c_char, c_int, c_long, c_uint, c_void, free, malloc, memcpy, qsort, size_t, uint8_t};
use std::ffi::CStr;
use std::mem;
use std::ptr::{null, null_mut};

use crate::example_format_decode::imageio_util::ImgIoUtilCheckSizeArgumentsOverflow;
#[cfg(feature = "have_jpeg")]
use crate::example_format_decode::jpeg_ffi::*;
use crate::example_format_decode::metadata::{Metadata, MetadataPayload};
use webp_rs::webp::encode::{WebPPicture, WebPPictureImportRGB};

// -----------------------------------------------------------------------------
// Metadata processing

#[cfg(feature = "have_jpeg")]
#[derive(Copy, Clone, Default)]
#[repr(C)]
struct ICCPSegment {
    data: *const uint8_t,
    data_length: size_t,
    /// this segment's sequence number [1, 255] for use in reassembly.
    seq: c_int,
}

#[cfg(feature = "have_jpeg")]
unsafe fn save_metadata_markers(dinfo: j_decompress_ptr) -> c_int {
    let max_marker_length: c_uint = 0xffff;
    // SAFETY: `dinfo` points to an active `jpeg_decompress_struct` with valid `err`.
    unsafe {
        if ImgIoJpegSaveMarkers(dinfo, JPEG_APP1, max_marker_length) == 0 {
            return 0;
        }
        ImgIoJpegSaveMarkers(dinfo, JPEG_APP2, max_marker_length)
    }
}

#[cfg(feature = "have_jpeg")]
unsafe extern "C" fn compare_iccp_segments(a: *const c_void, b: *const c_void) -> c_int {
    unsafe {
        let s1 = a as *const ICCPSegment;
        let s2 = b as *const ICCPSegment;
        (*s1).seq - (*s2).seq
    }
}

/// Extract ICC profile segments from the marker list in 'dinfo', reassembling
/// and storing them in 'iccp'.
/// Returns true on success and false for memory errors and corrupt profiles.
#[cfg(feature = "have_jpeg")]
unsafe fn store_iccp(dinfo: j_decompress_ptr, iccp: *mut MetadataPayload) -> c_int {
    // ICC.1:2010-12 (4.3.0.0) Annex B.4 Embedding ICC Profiles in JPEG files
    const ICCP_SIGNATURE: &[u8] = b"ICC_PROFILE\0";
    const ICCP_SIGNATURE_LENGTH: size_t = 12; // signature includes '\0'
    const ICCP_SKIP_LENGTH: size_t = 14; // signature + seq & count
    let mut expected_count: c_int = 0;
    let mut actual_count: c_int = 0;
    let mut seq_max: c_int = 0;
    let mut total_size: size_t = 0;
    let mut iccp_segments = [ICCPSegment::default(); 255];
    let mut marker: jpeg_saved_marker_ptr;

    unsafe {
        marker = (*dinfo).marker_list;
        while !marker.is_null() {
            if (*marker).marker == JPEG_APP2 as uint8_t
                && (*marker).data_length as size_t > ICCP_SKIP_LENGTH
                && libc::memcmp(
                    (*marker).data as *const c_void,
                    ICCP_SIGNATURE.as_ptr() as *const c_void,
                    ICCP_SIGNATURE_LENGTH,
                ) == 0
            {
                // ICC_PROFILE\0<seq><count>; 'seq' starts at 1.
                let seq: c_int = *(*marker).data.add(ICCP_SIGNATURE_LENGTH) as c_int;
                let count: c_int = *(*marker).data.add(ICCP_SIGNATURE_LENGTH + 1) as c_int;
                let segment_size: size_t = (*marker).data_length as size_t - ICCP_SKIP_LENGTH;
                let segment: *mut ICCPSegment;

                if segment_size == 0 || count == 0 || seq == 0 {
                    eprintln!(
                        "[ICCP] size ({}) / count ({}) / sequence number ({}) cannot be 0!",
                        segment_size as c_int, seq, count
                    );
                    return 0;
                }

                if expected_count == 0 {
                    expected_count = count;
                } else if expected_count != count {
                    eprintln!(
                        "[ICCP] Inconsistent segment count ({} / {})!",
                        expected_count, count
                    );
                    return 0;
                }

                segment = iccp_segments.as_mut_ptr().add((seq - 1) as usize);
                if (*segment).data_length != 0 {
                    eprintln!("[ICCP] Duplicate segment number ({})!", seq);
                    return 0;
                }

                (*segment).data = (*marker).data.add(ICCP_SKIP_LENGTH);
                (*segment).data_length = segment_size;
                (*segment).seq = seq;
                total_size += segment_size;
                if seq > seq_max {
                    seq_max = seq;
                }
                actual_count += 1;
            }
            marker = (*marker).next;
        }

        if actual_count == 0 {
            return 1;
        }
        if seq_max != actual_count {
            eprintln!(
                "[ICCP] Discontinuous segments, expected: {} actual: {}!",
                actual_count, seq_max
            );
            return 0;
        }
        if expected_count != actual_count {
            eprintln!(
                "[ICCP] Segment count: {} does not match expected: {}!",
                actual_count, expected_count
            );
            return 0;
        }

        // The segments may appear out of order in the file, sort them based on
        // sequence number before assembling the payload.
        qsort(
            iccp_segments.as_mut_ptr() as *mut c_void,
            actual_count as size_t,
            mem::size_of::<ICCPSegment>(),
            Some(compare_iccp_segments),
        );

        (*iccp).bytes = malloc(total_size) as *mut uint8_t;
        if (*iccp).bytes.is_null() {
            return 0;
        }
        (*iccp).size = total_size;

        {
            let mut i: c_int;
            let mut offset: size_t = 0;
            i = 0;
            while i < seq_max {
                memcpy(
                    (*iccp).bytes.add(offset) as *mut c_void,
                    iccp_segments[i as usize].data as *const c_void,
                    iccp_segments[i as usize].data_length,
                );
                offset += iccp_segments[i as usize].data_length;
                i += 1;
            }
        }
        1
    }
}

/// Returns true on success and false for memory errors and corrupt profiles.
/// The caller must use MetadataFree() on 'metadata' in all cases.
#[cfg(feature = "have_jpeg")]
unsafe fn extract_metadata_from_jpeg(dinfo: j_decompress_ptr, metadata: *mut Metadata) -> c_int {
    #[derive(Copy, Clone)]
    struct JPEGMetadataMapEntry {
        marker: c_int,
        signature: *const c_char,
        signature_length: size_t,
        storage_offset: size_t,
    }

    const JPEG_METADATA_MAP: [JPEGMetadataMapEntry; 3] = [
        // Exif 2.2 Section 4.7.2 Interoperability Structure of APP1 ...
        JPEGMetadataMapEntry {
            marker: JPEG_APP1,
            signature: b"Exif\0\0".as_ptr() as *const c_char,
            signature_length: 6,
            storage_offset: mem::offset_of!(Metadata, exif) as size_t,
        },
        // XMP Specification Part 3 Section 3 Embedding XMP Metadata ... #JPEG
        // TODO(jzern) Add support for 'ExtendedXMP'
        JPEGMetadataMapEntry {
            marker: JPEG_APP1,
            signature: b"http://ns.adobe.com/xap/1.0/\0".as_ptr() as *const c_char,
            signature_length: 29,
            storage_offset: mem::offset_of!(Metadata, xmp) as size_t,
        },
        JPEGMetadataMapEntry {
            marker: 0,
            signature: null(),
            signature_length: 0,
            storage_offset: 0,
        },
    ];

    unsafe {
        let mut marker: jpeg_saved_marker_ptr;
        // Treat ICC profiles separately as they may be segmented and out of order.
        if store_iccp(dinfo, &mut (*metadata).iccp) == 0 {
            return 0;
        }

        marker = (*dinfo).marker_list;
        while !marker.is_null() {
            let mut i: usize = 0;
            while JPEG_METADATA_MAP[i].marker != 0 {
                if (*marker).marker == JPEG_METADATA_MAP[i].marker as uint8_t
                    && (*marker).data_length as size_t > JPEG_METADATA_MAP[i].signature_length
                    && libc::memcmp(
                        (*marker).data as *const c_void,
                        JPEG_METADATA_MAP[i].signature as *const c_void,
                        JPEG_METADATA_MAP[i].signature_length,
                    ) == 0
                {
                    let payload: *mut MetadataPayload = (metadata as *mut u8)
                        .add(JPEG_METADATA_MAP[i].storage_offset)
                        as *mut MetadataPayload;

                    if (*payload).bytes.is_null() {
                        let marker_data = (*marker).data.add(JPEG_METADATA_MAP[i].signature_length);
                        let marker_data_length: size_t =
                            (*marker).data_length as size_t - JPEG_METADATA_MAP[i].signature_length;
                        if marker_data_length > isize::MAX as usize {
                            return 0;
                        }
                        // SAFETY: `(*marker).data_length as size_t > signature_length` was checked
                        // above and `save_metadata_markers` caps JPEG markers at `0xffff` bytes, so
                        // `marker_data` is non-null and within libjpeg's live marker buffer; `u8`
                        // has alignment 1, `marker_data_length <= isize::MAX` (checked above), and
                        // `marker_data` points to `marker_data_length` initialized, immutably
                        // valid bytes disjoint from `*payload`.
                        let marker_slice =
                            std::slice::from_raw_parts(marker_data, marker_data_length);
                        if !(*payload).copy_from(marker_slice) {
                            return 0;
                        }
                    } else {
                        eprintln!(
                            "Ignoring additional '{}' marker",
                            CStr::from_ptr(JPEG_METADATA_MAP[i].signature).to_str().unwrap_or("")
                        );
                    }
                }
                i += 1;
            }
            marker = (*marker).next;
        }
        1
    }
}

// -----------------------------------------------------------------------------
// JPEG decoding

// libjpeg calls my_error_exit() and the context_*() callbacks below through
// the C forwarders in imageio/jpeg_cfi_shims.c, which refer to them by their
// exported names and manage setjmp()/longjmp() strictly in C frames.

#[cfg(feature = "have_jpeg")]
// SAFETY: Only jpeg_cfi_shims.c refers to this symbol, with this signature,
// and passes a valid `j_common_ptr` with non-null `err`.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoJpegErrorExit))]
unsafe extern "C" fn my_error_exit(dinfo: j_common_ptr) {
    #[cfg(not(fuzzing))]
    unsafe {
        let err = (*dinfo).err;
        let msg_code: c_int = (*err).msg_code;
        eprint!("libjpeg error: ");
        if let Some(output_message) = (*err).output_message {
            output_message(dinfo);
        }
        if msg_code == JERR_INPUT_EOF || msg_code == JERR_FILE_READ {
            eprintln!("`jpegtran -copy all` MAY be able to process this file.");
        }
    }
    #[cfg(fuzzing)]
    let _ = dinfo;
}

#[cfg(feature = "have_jpeg")]
#[derive(Default)]
#[repr(C)]
struct JPEGReadContext {
    pub pub_mgr: jpeg_source_mgr,
    pub data: *const uint8_t,
    pub data_size: size_t,
}

#[cfg(feature = "have_jpeg")]
// SAFETY: Only jpeg_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoJpegContextInit))]
unsafe extern "C" fn context_init(cinfo: j_decompress_ptr) {
    unsafe {
        let ctx: *mut JPEGReadContext = (*cinfo).src as *mut JPEGReadContext;
        (*ctx).pub_mgr.next_input_byte = (*ctx).data;
        (*ctx).pub_mgr.bytes_in_buffer = (*ctx).data_size;
    }
}

#[cfg(feature = "have_jpeg")]
// SAFETY: Only jpeg_cfi_shims.c refers to this symbol, with this signature,
// and triggers `(*cinfo->err->error_exit)(cinfo)` in C when `FALSE` is returned.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoJpegContextFill))]
unsafe extern "C" fn context_fill(cinfo: j_decompress_ptr) -> c_int {
    // we shouldn't get here.
    unsafe {
        (*(*cinfo).err).msg_code = JERR_FILE_READ;
    }
    FALSE
}

#[cfg(feature = "have_jpeg")]
// SAFETY: Only jpeg_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoJpegContextSkip))]
unsafe extern "C" fn context_skip(cinfo: j_decompress_ptr, jump_size: c_long) {
    unsafe {
        let ctx: *mut JPEGReadContext = (*cinfo).src as *mut JPEGReadContext;
        if jump_size <= 0 {
            return;
        }
        let mut jump: size_t = jump_size as size_t;
        if jump > (*ctx).pub_mgr.bytes_in_buffer {
            // Don't overflow the buffer.
            jump = (*ctx).pub_mgr.bytes_in_buffer;
        }
        (*ctx).pub_mgr.bytes_in_buffer -= jump;
        (*ctx).pub_mgr.next_input_byte = (*ctx).pub_mgr.next_input_byte.add(jump);
    }
}

#[cfg(feature = "have_jpeg")]
// SAFETY: Only jpeg_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoJpegContextTerm))]
unsafe extern "C" fn context_term(_cinfo: j_decompress_ptr) {}

#[cfg(feature = "have_jpeg")]
fn context_setup(cinfo: &mut jpeg_decompress_struct, ctx: &mut JPEGReadContext) {
    ctx.pub_mgr.init_source = Some(ImgIoJpegContextInitShim);
    ctx.pub_mgr.fill_input_buffer = Some(ImgIoJpegContextFillShim);
    ctx.pub_mgr.skip_input_data = Some(ImgIoJpegContextSkipShim);
    ctx.pub_mgr.resync_to_restart = Some(jpeg_resync_to_restart);
    ctx.pub_mgr.term_source = Some(ImgIoJpegContextTermShim);
    ctx.pub_mgr.bytes_in_buffer = 0;
    ctx.pub_mgr.next_input_byte = null();
    // Cast the whole-struct pointer so `cinfo.src` retains provenance over
    // `ctx.data` and `ctx.data_size` for `context_*` callbacks.
    cinfo.src = (ctx as *mut JPEGReadContext).cast::<jpeg_source_mgr>();
}

/// Decodes a JPEG image into `pic` or queries dimensions into `width_out`/`height_out`.
///
/// # Safety
///
/// If `data` is non-null, it must be valid for immutable reads of `data_size`
/// bytes for the duration of the call. `pic` must be null or point to an
/// aligned, initialized, exclusively accessible `WebPPicture` valid for
/// `WebPPictureImportRGB`. `metadata` must be null or point to an aligned,
/// initialized (e.g. via `MetadataInit` with null or `malloc`-owned payload
/// pointers), exclusively accessible `Metadata` struct. `width_out` and
/// `height_out` must each be null or point to an aligned, writable,
/// exclusively accessible `c_int`.
#[cfg(feature = "have_jpeg")]
unsafe fn ReadJPEGInternal(
    data: *const uint8_t,
    data_size: size_t,
    pic: *mut WebPPicture,
    keep_alpha: c_int,
    metadata: *mut Metadata,
    width_out: *mut c_int,
    height_out: *mut c_int,
) -> c_int {
    // SAFETY: `metadata` must be null or valid for `Metadata::free`; `dinfo`
    // must point to the local `jpeg_decompress_struct`; `err` must have been
    // allocated by `ImgIoJpegErrorMgrCreate` and not yet freed; `rgb` must be
    // null or an exclusively owned `malloc` allocation.
    unsafe fn goto_error(
        metadata: *mut Metadata,
        dinfo: *mut jpeg_decompress_struct,
        err: *mut jpeg_error_mgr,
        rgb: *mut uint8_t,
    ) -> c_int {
        if !metadata.is_null() {
            // SAFETY: `metadata` is non-null and valid per caller contract.
            unsafe { (*metadata).free() };
        }
        // SAFETY: `dinfo` points to the local `jpeg_decompress_struct`.
        unsafe { jpeg_destroy_decompress(dinfo) };
        // SAFETY: `err` was allocated by `ImgIoJpegErrorMgrCreate` and is no
        // longer referenced after `jpeg_destroy_decompress`.
        unsafe { ImgIoJpegErrorMgrDestroy(err) };
        // SAFETY: `rgb` is either null (a no-op in `free`) or an exclusively
        // owned `malloc` allocation from this function.
        unsafe { free(rgb.cast::<c_void>()) };
        0
    }

    if data.is_null() || data_size < 2 {
        return 0;
    }
    // SAFETY: `data` is non-null and `data_size >= 2` above, and `ReadJPEG` /
    // `ReadJpegDimensions` callers guarantee `data` is readable for `data_size` bytes.
    let header = unsafe { std::slice::from_raw_parts(data, 2) };
    if header[0] != 0xFF || header[1] != 0xD8 {
        return 0;
    }
    if pic.is_null() && (width_out.is_null() || height_out.is_null()) {
        return 0;
    }

    let _ = keep_alpha;
    // SAFETY: `ImgIoJpegErrorMgrCreate` allocates and initializes a C error
    // manager containing `<setjmp.h>` `jmp_buf`.
    let err_ptr = unsafe { ImgIoJpegErrorMgrCreate(if pic.is_null() { 1 } else { 0 }) };
    if err_ptr.is_null() {
        return 0;
    }

    // SAFETY: `jpeg_decompress_struct` is a `#[repr(C)]` struct of C
    // primitives, pointers, and byte arrays for which all-zero bytes is valid.
    let mut dinfo: jpeg_decompress_struct = unsafe { mem::zeroed() };
    let mut rgb: *mut uint8_t = null_mut();
    let mut buffer: [*mut uint8_t; 1] = [null_mut()];
    let mut ctx = JPEGReadContext { pub_mgr: jpeg_source_mgr::default(), data, data_size };

    let dinfo_ptr: *mut jpeg_decompress_struct = &raw mut dinfo;
    // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
    unsafe { (*dinfo_ptr).err = err_ptr };

    // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`
    // with `err` initialized.
    if unsafe { jpeg_create_decompress(dinfo_ptr) } == 0 {
        // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
        return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
    }
    // SAFETY: `dinfo_ptr` points to the initialized `jpeg_decompress_struct`,
    // and no other pointer aliases it while `context_setup` runs.
    context_setup(unsafe { &mut *dinfo_ptr }, &mut ctx);
    if !metadata.is_null() {
        // SAFETY: `dinfo_ptr` points to the initialized `jpeg_decompress_struct`.
        if unsafe { save_metadata_markers(dinfo_ptr) } == 0 {
            // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
            return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
        }
    }
    // SAFETY: `dinfo_ptr` points to the initialized `jpeg_decompress_struct`
    // with `err` and `src` configured.
    if unsafe { ImgIoJpegReadHeader(dinfo_ptr, TRUE) } == 0 {
        // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
        return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
    }

    if !width_out.is_null() {
        // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
        let image_width = unsafe { (*dinfo_ptr).image_width };
        // SAFETY: `width_out` is non-null and valid for writes per
        // `ReadJpegDimensions` caller contract.
        unsafe { *width_out = image_width as c_int };
    }
    if !height_out.is_null() {
        // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
        let image_height = unsafe { (*dinfo_ptr).image_height };
        // SAFETY: `height_out` is non-null and valid for writes per
        // `ReadJpegDimensions` caller contract.
        unsafe { *height_out = image_height as c_int };
    }
    if pic.is_null() {
        // SAFETY: `dinfo_ptr` points to the initialized `jpeg_decompress_struct`.
        unsafe { jpeg_destroy_decompress(dinfo_ptr) };
        // SAFETY: `err_ptr` was allocated by `ImgIoJpegErrorMgrCreate` and is no
        // longer referenced after `jpeg_destroy_decompress`.
        unsafe { ImgIoJpegErrorMgrDestroy(err_ptr) };
        return 1;
    }

    // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
    unsafe { (*dinfo_ptr).out_color_space = JCS_RGB };
    // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
    unsafe { (*dinfo_ptr).do_fancy_upsampling = TRUE };

    // SAFETY: `dinfo_ptr` points to the initialized `jpeg_decompress_struct`.
    if unsafe { ImgIoJpegStartDecompress(dinfo_ptr) } == 0 {
        // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
        return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
    }

    // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
    let output_components = unsafe { (*dinfo_ptr).output_components };
    if output_components != 3 {
        // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
        return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
    }

    // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
    let output_width = unsafe { (*dinfo_ptr).output_width };
    // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
    let output_height = unsafe { (*dinfo_ptr).output_height };
    let width: c_int = output_width as c_int;
    let height: c_int = output_height as c_int;
    let stride: i64 =
        output_width as i64 * output_components as i64 * mem::size_of::<uint8_t>() as i64;

    // SAFETY: `ImgIoUtilCheckSizeArgumentsOverflow` has no pointer preconditions.
    let size_ok = unsafe { ImgIoUtilCheckSizeArgumentsOverflow(stride as u64, height as usize) };
    if stride != stride as c_int as i64 || size_ok == 0 {
        // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
        return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
    }

    // SAFETY: `stride` fits in `c_int`, `libjpeg` bounds `output_width` and
    // `output_height` within `JPEG_MAX_DIMENSION` (65500), and
    // `ImgIoUtilCheckSizeArgumentsOverflow` ensures `(stride as size_t) * (height as size_t)`
    // fits within `size_t` / `isize` without overflow.
    rgb = unsafe { malloc((stride as size_t) * (height as size_t)) }.cast::<uint8_t>();
    if rgb.is_null() {
        // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
        return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
    }
    buffer[0] = rgb;

    loop {
        // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
        let scanline = unsafe { (*dinfo_ptr).output_scanline };
        // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
        let cur_height = unsafe { (*dinfo_ptr).output_height };
        if scanline >= cur_height {
            break;
        }
        let mut lines: c_uint = 0;
        // SAFETY: `dinfo_ptr` points to the decompressing `jpeg_decompress_struct`,
        // `buffer[0]` points to at least `stride` writable bytes for this row,
        // and `lines` is a valid writable `c_uint` local.
        if unsafe { ImgIoJpegReadScanlines(dinfo_ptr, buffer.as_mut_ptr(), 1, &raw mut lines) } == 0
            || lines != 1
        {
            // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
            return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
        }
        // SAFETY: `buffer[0]` advances by one `stride` within the `rgb`
        // allocation of `stride * height` bytes while `scanline < cur_height`.
        buffer[0] = unsafe { buffer[0].add(stride as usize) };
    }

    let mut ok: c_int = 0;
    if !metadata.is_null() {
        // SAFETY: `dinfo_ptr` points to the initialized `jpeg_decompress_struct`
        // and `metadata` is non-null and valid per caller contract.
        ok = unsafe { extract_metadata_from_jpeg(dinfo_ptr, metadata) };
        if ok == 0 {
            eprintln!("Error extracting JPEG metadata!");
            // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
            return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
        }
    }

    // SAFETY: `dinfo_ptr` points to the decompressing `jpeg_decompress_struct`.
    if unsafe { ImgIoJpegFinishDecompress(dinfo_ptr) } == 0 {
        // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
        return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
    }
    // SAFETY: `dinfo_ptr` points to the initialized `jpeg_decompress_struct`.
    unsafe { jpeg_destroy_decompress(dinfo_ptr) };
    // SAFETY: `err_ptr` was allocated by `ImgIoJpegErrorMgrCreate` and is no
    // longer referenced after `jpeg_destroy_decompress`.
    unsafe { ImgIoJpegErrorMgrDestroy(err_ptr) };

    // WebP conversion.
    // SAFETY: `pic` is non-null and valid for writes per `ReadJPEG` caller contract.
    unsafe { (*pic).width = width };
    // SAFETY: `pic` is non-null and valid for writes per `ReadJPEG` caller contract.
    unsafe { (*pic).height = height };
    // SAFETY: `pic` is non-null and valid per `ReadJPEG` caller contract, and
    // `rgb` holds `height` rows of `stride` RGB bytes.
    ok = unsafe { WebPPictureImportRGB(pic, rgb, stride as c_int) };
    if ok == 0 {
        // SAFETY: `pic` is non-null and valid for writes per `ReadJPEG` caller contract.
        unsafe { (*pic).width = 0 }; // WebPPictureImportRGB() barely touches 'pic' on failure.
                                     // SAFETY: `pic` is non-null and valid for writes per `ReadJPEG` caller contract.
        unsafe { (*pic).height = 0 }; // Just reset dimensions but keep any 'custom_ptr' etc.
        if !metadata.is_null() {
            // SAFETY: `metadata` is non-null and valid per caller contract.
            unsafe { (*metadata).free() }; // In case the caller forgets to free it on error.
        }
    }

    // SAFETY: `rgb` is an exclusively owned `malloc` allocation from this function.
    unsafe { free(rgb.cast::<c_void>()) };
    ok
}

/// Reads a JPEG image from `data` into `pic`, optionally extracting `metadata`.
/// Returns 1 on success and 0 on failure.
///
/// # Safety
///
/// If `data` is non-null, it must be valid for immutable reads of `data_size`
/// bytes without concurrent mutation for the duration of the call. `pic` must
/// be null or point to an aligned, initialized, exclusively accessible
/// `WebPPicture` valid for `WebPPictureImportRGB`. `metadata` must be null or
/// point to an aligned, initialized (e.g. via `MetadataInit` with null or
/// `malloc`-owned payload pointers), exclusively accessible `Metadata` struct.
#[cfg(feature = "have_jpeg")]
// SAFETY: Declared in imageio/jpegdec.h; image_dec_cfi_shims.c calls it by this name.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ReadJPEG))]
pub unsafe extern "C" fn ReadJPEG(
    data: *const uint8_t,
    data_size: size_t,
    pic: *mut WebPPicture,
    keep_alpha: c_int,
    metadata: *mut Metadata,
) -> c_int {
    if pic.is_null() {
        return 0;
    }
    // SAFETY: `data`, `pic`, and `metadata` satisfy `ReadJPEGInternal` per caller contract.
    unsafe { ReadJPEGInternal(data, data_size, pic, keep_alpha, metadata, null_mut(), null_mut()) }
}

/// Reads a JPEG header from 'data', returning the 'width' and 'height'.
/// Returns true on success.
///
/// # Safety
///
/// If `data` is non-null, it must be valid for immutable reads of `data_size`
/// bytes without concurrent mutation for the duration of the call. `width` and
/// `height` must each be null or point to an aligned, writable, exclusively
/// accessible `c_int`.
#[cfg(feature = "have_jpeg")]
// SAFETY: Declared in imageio/jpegdec.h; symbol name matches the C header.
#[unsafe(export_name = prefix!(ReadJpegDimensions))]
pub unsafe extern "C" fn ReadJpegDimensions(
    data: *const uint8_t,
    data_size: size_t,
    width: *mut c_int,
    height: *mut c_int,
) -> c_int {
    // SAFETY: `data`, `width`, and `height` satisfy `ReadJPEGInternal` per caller contract.
    unsafe { ReadJPEGInternal(data, data_size, null_mut(), 0, null_mut(), width, height) }
}

/// Reads a JPEG image from `data` into `pic`, optionally extracting `metadata`.
/// Returns 0 because JPEG support is not compiled in.
///
/// # Safety
///
/// Matches the C ABI signature in `imageio/jpegdec.h`.
#[cfg(not(feature = "have_jpeg"))]
// SAFETY: Declared in imageio/jpegdec.h; image_dec_cfi_shims.c calls it by this name.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ReadJPEG))]
pub unsafe extern "C" fn ReadJPEG(
    _data: *const uint8_t,
    _data_size: size_t,
    _pic: *mut WebPPicture,
    _keep_alpha: c_int,
    _metadata: *mut Metadata,
) -> c_int {
    eprintln!(
        "JPEG support not compiled. Please install the libjpeg development package before building."
    );
    0
}

/// Reads a JPEG header from `data`, returning 0 because JPEG support is not compiled in.
///
/// # Safety
///
/// Matches the C ABI signature in `imageio/jpegdec.h`.
#[cfg(not(feature = "have_jpeg"))]
// SAFETY: Declared in imageio/jpegdec.h; symbol name matches the C header.
#[unsafe(export_name = prefix!(ReadJpegDimensions))]
pub unsafe extern "C" fn ReadJpegDimensions(
    _data: *const uint8_t,
    _data_size: size_t,
    _width: *mut c_int,
    _height: *mut c_int,
) -> c_int {
    0
}

#[cfg(all(test, feature = "have_jpeg"))]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use webp_rs::webp::encode::webp_picture_init;

    #[gtest]
    fn context_setup_wires_whole_ctx_and_callbacks() {
        // SAFETY: `jpeg_decompress_struct` is valid when zeroed.
        let mut dinfo: jpeg_decompress_struct = unsafe { mem::zeroed() };
        let mut ctx = JPEGReadContext {
            pub_mgr: jpeg_source_mgr::default(),
            data: [1u8, 2, 3].as_ptr(),
            data_size: 3,
        };
        let expected_src = (&raw mut ctx).cast::<jpeg_source_mgr>();
        context_setup(&mut dinfo, &mut ctx);
        expect_eq!(dinfo.src, expected_src);
        expect_eq!(ctx.pub_mgr.bytes_in_buffer, 0);
        expect_true!(ctx.pub_mgr.next_input_byte.is_null());
        expect_true!(ctx.pub_mgr.init_source.is_some());
        expect_true!(ctx.pub_mgr.fill_input_buffer.is_some());
        expect_true!(ctx.pub_mgr.skip_input_data.is_some());
        expect_true!(ctx.pub_mgr.resync_to_restart.is_some());
        expect_true!(ctx.pub_mgr.term_source.is_some());
    }

    #[gtest]
    fn read_jpeg_rejects_invalid_inputs_and_recovers_from_longjmp() {
        let mut pic = WebPPicture::default();
        expect_eq!(webp_picture_init(&mut pic), 1);

        // SAFETY: Passing null/short buffers or valid stack locals satisfies `ReadJPEG`.
        unsafe {
            expect_eq!(ReadJPEG(null(), 0, &mut pic, 0, null_mut()), 0);
            expect_eq!(ReadJPEG([0xFFu8, 0xD8].as_ptr(), 2, null_mut(), 0, null_mut()), 0);

            let not_jpeg = [0x00u8, 0x01, 0x02, 0x03];
            expect_eq!(ReadJPEG(not_jpeg.as_ptr(), not_jpeg.len(), &mut pic, 0, null_mut()), 0);

            // Starts with JPEG SOI (0xFF 0xD8) so libjpeg enters decompression and
            // triggers my_error_exit -> longjmp -> goto_error.
            let truncated_jpeg = [0xFFu8, 0xD8, 0xFF, 0xDA, 0x00, 0x02];
            expect_eq!(
                ReadJPEG(truncated_jpeg.as_ptr(), truncated_jpeg.len(), &mut pic, 0, null_mut()),
                0
            );
        }
    }

    #[gtest]
    fn read_jpeg_dimensions_rejects_null_outputs_and_recovers_from_longjmp() {
        let mut w: c_int = -1;
        let mut h: c_int = -1;
        let truncated_jpeg = [0xFFu8, 0xD8, 0xFF, 0xD9];

        // SAFETY: Passing valid stack pointers or null outputs satisfies `ReadJpegDimensions`.
        unsafe {
            expect_eq!(
                ReadJpegDimensions(
                    truncated_jpeg.as_ptr(),
                    truncated_jpeg.len(),
                    null_mut(),
                    &mut h
                ),
                0
            );
            expect_eq!(
                ReadJpegDimensions(
                    truncated_jpeg.as_ptr(),
                    truncated_jpeg.len(),
                    &mut w,
                    null_mut()
                ),
                0
            );
            expect_eq!(
                ReadJpegDimensions(truncated_jpeg.as_ptr(), truncated_jpeg.len(), &mut w, &mut h),
                0
            );
        }
    }
}
