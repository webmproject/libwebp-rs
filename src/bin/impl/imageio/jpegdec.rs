// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! JPEG decode.

use libc::{
    c_char, c_int, c_long, c_uint, c_void, free, malloc, memcpy, memset, qsort, size_t, uint8_t,
};
use std::ffi::CStr;
use std::mem;
use std::ptr::{null, null_mut};

use crate::example_format_decode::imageio_util::ImgIoUtilCheckSizeArgumentsOverflow;
#[cfg(feature = "have_jpeg")]
use crate::example_format_decode::jpeg_ffi::*;
use crate::example_format_decode::metadata::{Metadata, MetadataCopy, MetadataFree, MetadataPayload};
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
unsafe fn save_metadata_markers(dinfo: j_decompress_ptr) {
    let max_marker_length: c_uint = 0xffff;
    unsafe {
        jpeg_save_markers(dinfo, JPEG_APP1, max_marker_length); // Exif/XMP
        jpeg_save_markers(dinfo, JPEG_APP2, max_marker_length); // ICC profile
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
                        let marker_data: *const c_char =
                            (*marker).data.add(JPEG_METADATA_MAP[i].signature_length)
                                as *const c_char;
                        let marker_data_length: size_t =
                            (*marker).data_length as size_t - JPEG_METADATA_MAP[i].signature_length;
                        if MetadataCopy(marker_data, marker_data_length, payload) == 0 {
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

#[cfg(feature = "have_jpeg")]
#[repr(C)]
struct my_error_mgr {
    pub pub_mgr: jpeg_error_mgr,
    pub setjmp_buffer: [libc::c_long; 25],
}

#[cfg(feature = "have_jpeg")]
unsafe extern "C" fn my_error_exit(dinfo: j_common_ptr) {
    unsafe {
        let myerr: *mut my_error_mgr = (*dinfo).err as *mut my_error_mgr;
        // The following code is disabled in fuzzing mode because:
        // - the logs can be flooded due to invalid JPEG files
        // - msg_code is wrongfully seen as uninitialized by msan when the libjpeg dependency is not
        //   built with sanitizers enabled
        #[cfg(not(fuzzing))]
        {
            let msg_code: c_int = (*myerr).pub_mgr.msg_code;
            eprint!("libjpeg error: ");
            if let Some(output_message) = (*(*dinfo).err).output_message {
                output_message(dinfo);
            }
            if msg_code == JERR_INPUT_EOF || msg_code == JERR_FILE_READ {
                eprintln!("`jpegtran -copy all` MAY be able to process this file.");
            }
        }
        longjmp((*myerr).setjmp_buffer.as_mut_ptr() as *mut c_void, 1);
    }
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
unsafe extern "C" fn context_init(cinfo: j_decompress_ptr) {
    unsafe {
        let ctx: *mut JPEGReadContext = (*cinfo).src as *mut JPEGReadContext;
        (*ctx).pub_mgr.next_input_byte = (*ctx).data;
        (*ctx).pub_mgr.bytes_in_buffer = (*ctx).data_size;
    }
}

#[cfg(feature = "have_jpeg")]
unsafe extern "C" fn context_fill(cinfo: j_decompress_ptr) -> c_int {
    // we shouldn't get here.
    unsafe {
        (*(*cinfo).err).msg_code = JERR_FILE_READ;
        if let Some(error_exit) = (*(*cinfo).err).error_exit {
            error_exit(cinfo as j_common_ptr);
        }
    }
    FALSE
}

#[cfg(feature = "have_jpeg")]
unsafe extern "C" fn context_skip(cinfo: j_decompress_ptr, jump_size: c_long) {
    unsafe {
        let ctx: *mut JPEGReadContext = (*cinfo).src as *mut JPEGReadContext;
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
unsafe extern "C" fn context_term(_cinfo: j_decompress_ptr) {}

#[cfg(feature = "have_jpeg")]
unsafe fn context_setup(cinfo: j_decompress_ptr, ctx: *mut JPEGReadContext) {
    unsafe {
        (*cinfo).src = ctx as *mut jpeg_source_mgr;
        (*ctx).pub_mgr.init_source = Some(context_init);
        (*ctx).pub_mgr.fill_input_buffer = Some(context_fill);
        (*ctx).pub_mgr.skip_input_data = Some(context_skip);
        (*ctx).pub_mgr.resync_to_restart = Some(jpeg_resync_to_restart);
        (*ctx).pub_mgr.term_source = Some(context_term);
        (*ctx).pub_mgr.bytes_in_buffer = 0;
        (*ctx).pub_mgr.next_input_byte = null();
    }
}

#[cfg(feature = "have_jpeg")]
pub unsafe extern "C" fn ReadJPEG(
    data: *const uint8_t,
    data_size: size_t,
    pic: *mut WebPPicture,
    keep_alpha: c_int,
    metadata: *mut Metadata,
) -> c_int {
    let mut ok: c_int = 0;
    let width: c_int;
    let height: c_int;
    let stride: i64;
    let mut dinfo: jpeg_decompress_struct = unsafe { mem::zeroed() };
    let mut jerr: my_error_mgr = unsafe { mem::zeroed() };
    // 'rgb' is modified after setjmp and accessed in error recovery, so we use
    // volatile pointer reads/writes to emulate C's 'uint8_t* volatile rgb' and
    // ensure it is preserved across longjmp.
    let mut rgb: *mut uint8_t = null_mut();
    let rgb_ptr: *mut *mut uint8_t = &mut rgb;
    let mut buffer: [*mut uint8_t; 1] = [null_mut()];
    let mut ctx = JPEGReadContext::default();

    unsafe fn goto_end(rgb_ptr: *mut *mut uint8_t, ok: c_int) -> c_int {
        unsafe {
            if !rgb_ptr.is_null() {
                let buf = std::ptr::read_volatile(rgb_ptr);
                free(buf as *mut c_void);
                std::ptr::write_volatile(rgb_ptr, null_mut());
            }
            ok
        }
    }

    unsafe fn goto_error(
        metadata: *mut Metadata,
        dinfo: *mut jpeg_decompress_struct,
        rgb_ptr: *mut *mut uint8_t,
    ) -> c_int {
        unsafe {
            MetadataFree(metadata);
            jpeg_destroy_decompress(dinfo);
            goto_end(rgb_ptr, 0)
        }
    }

    if data.is_null() || data_size == 0 || pic.is_null() {
        return 0;
    }

    let _ = keep_alpha;
    unsafe {
        ctx.data = data;
        ctx.data_size = data_size;

        // for setjmp safety
        memset(&mut dinfo as *mut _ as *mut c_void, 0, mem::size_of_val(&dinfo));
        dinfo.err = jpeg_std_error(&mut jerr.pub_mgr);
        jerr.pub_mgr.error_exit = Some(my_error_exit);

        if _setjmp(jerr.setjmp_buffer.as_mut_ptr() as *mut c_void) != 0 {
            return goto_error(metadata, &mut dinfo, rgb_ptr);
        }

        jpeg_create_decompress(&mut dinfo);
        context_setup(&mut dinfo, &mut ctx);
        if !metadata.is_null() {
            save_metadata_markers(&mut dinfo);
        }
        jpeg_read_header(&mut dinfo, TRUE);

        dinfo.out_color_space = JCS_RGB;
        dinfo.do_fancy_upsampling = TRUE;

        jpeg_start_decompress(&mut dinfo);

        if dinfo.output_components != 3 {
            return goto_error(metadata, &mut dinfo, rgb_ptr);
        }

        width = dinfo.output_width as c_int;
        height = dinfo.output_height as c_int;
        stride = dinfo.output_width as i64
            * dinfo.output_components as i64
            * mem::size_of::<uint8_t>() as i64;

        if stride != stride as c_int as i64
            || ImgIoUtilCheckSizeArgumentsOverflow(stride as u64, height as usize) == 0
        {
            return goto_error(metadata, &mut dinfo, rgb_ptr);
        }

        let buf = malloc((stride as size_t) * (height as size_t)) as *mut uint8_t;
        if buf.is_null() {
            return goto_error(metadata, &mut dinfo, rgb_ptr);
        }
        std::ptr::write_volatile(rgb_ptr, buf);
        buffer[0] = buf;

        while dinfo.output_scanline < dinfo.output_height {
            if jpeg_read_scanlines(&mut dinfo, buffer.as_mut_ptr(), 1) != 1 {
                return goto_error(metadata, &mut dinfo, rgb_ptr);
            }
            buffer[0] = buffer[0].add(stride as usize);
        }

        if !metadata.is_null() {
            ok = extract_metadata_from_jpeg(&mut dinfo, metadata);
            if ok == 0 {
                eprintln!("Error extracting JPEG metadata!");
                return goto_error(metadata, &mut dinfo, rgb_ptr);
            }
        }

        jpeg_finish_decompress(&mut dinfo);
        jpeg_destroy_decompress(&mut dinfo);

        // WebP conversion.
        let current_rgb = std::ptr::read_volatile(rgb_ptr);
        (*pic).width = width;
        (*pic).height = height;
        ok = WebPPictureImportRGB(pic, current_rgb, stride as c_int);
        if ok == 0 {
            (*pic).width = 0; // WebPPictureImportRGB() barely touches 'pic' on failure.
            (*pic).height = 0; // Just reset dimensions but keep any 'custom_ptr' etc.
            MetadataFree(metadata); // In case the caller forgets to free it on error.
        }

        goto_end(rgb_ptr, ok)
    }
}

#[cfg(not(feature = "have_jpeg"))]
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
