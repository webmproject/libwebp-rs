// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! main entry for the decoder

use crate::dec::{
    vp8_enter_critical, vp8_exit_critical, vp8_init_frame, vp8_parse_intra_mode_row,
    vp8_parse_proba, vp8_parse_quant, vp8_process_row, vp8_reset_proba,
    webp_deallocate_alpha_memory, QuantT, VP8BandProbas, VP8Decoder, VP8FrameHeader, VP8Io,
    VP8PictureHeader, VP8Proba, VP8SegmentHeader, B_DC_PRED, DEC_MAJ_VERSION, DEC_MIN_VERSION,
    DEC_REV_VERSION, MB_FEATURE_TREE_PROBS, NUM_MB_SEGMENTS, NUM_MODE_LF_DELTAS, NUM_REF_LF_DELTAS,
    VP8MB,
};
use crate::dsp::{get_vp8_cpu_info, vp8_dec_dsp, CPUFeature, VP8WHT};
use crate::utils::{
    vp8_get, vp8_get_bit, vp8_get_bit_alt, vp8_get_signed, vp8_get_signed_value, vp8_get_value,
    vp8_init_bit_reader, VP8BitReader, WebPGetWorkerInterface,
};
use crate::utils::{webp_safe_calloc, webp_safe_free};
use crate::webp::decode::{VP8StatusCode, WEBP_DECODER_ABI_VERSION};
use crate::webp::format_constants::VP8_FRAME_HEADER_SIZE;
use crate::webp::types::webp_abi_is_incompatible;
use crate::webp_dsp_init_func;
use libc::{c_char, c_int, c_void, memset, size_t};
use std::ptr;

//------------------------------------------------------------------------------

/// Return the decoder's version number, packed in hexadecimal using 8bits for
/// each of major/minor/revision. E.g: v2.5.7 is 0x020507.
#[unsafe(export_name = prefix!(WebPGetDecoderVersion))]
pub extern "C" fn WebPGetDecoderVersion() -> c_int {
    (DEC_MAJ_VERSION as c_int) << 16 | (DEC_MIN_VERSION as c_int) << 8 | DEC_REV_VERSION as c_int
}

//------------------------------------------------------------------------------
// Signature and pointer-to-function for GetCoeffs() variants below.

type GetCoeffsFunc = Option<
    unsafe fn(
        /* WEBP_RESTRICT */ br: *mut VP8BitReader,
        prob: *const *const VP8BandProbas,
        ctx: c_int,
        // TODO: b/425837989 - Use the original type `const QuantT dq` after porting C code.
        dq: *const c_int,
        n: c_int,
        /* WEBP_RESTRICT */ out: *mut i16,
    ) -> c_int,
>;

static mut GET_COEFFS: GetCoeffsFunc = None;

webp_dsp_init_func!(init_get_coeffs, {
    let func = if get_vp8_cpu_info()
        .map_or(false, |get_cpu_info| get_cpu_info(CPUFeature::SlowSSSE3) != 0)
    {
        get_coeffs_alt
    } else {
        get_coeffs_fast
    };
    unsafe {
        ptr::write_volatile(&raw mut GET_COEFFS, Some(func));
    }
});

//------------------------------------------------------------------------------
// VP8Decoder

unsafe fn set_ok(dec: *mut VP8Decoder) {
    unsafe {
        (*dec).status = VP8StatusCode::Vp8StatusOk;
        (*dec).error_msg = c"OK".as_ptr();
    }
}

/// Internal, version-checked, entry point
#[must_use]
#[unsafe(export_name = prefix!(VP8InitIoInternal))]
pub unsafe extern "C" fn vp8_init_io_internal(io: *mut VP8Io, version: c_int) -> c_int {
    if (webp_abi_is_incompatible(version, WEBP_DECODER_ABI_VERSION)) {
        return 0; // mismatch error
    }
    if !io.is_null() {
        // SAFETY: `io` was checked non-null above; caller guarantees it is valid for writes and
        // properly aligned for `VP8Io`.
        unsafe {
            ptr::write(io, VP8Io::default());
        }
    }
    1
}

/// Create a new decoder object.
#[must_use]
#[unsafe(export_name = prefix!(VP8New))]
pub unsafe extern "C" fn vp8_new() -> *mut VP8Decoder {
    unsafe {
        let dec = webp_safe_calloc(1, size_of::<VP8Decoder>()) as *mut VP8Decoder;
        if !dec.is_null() {
            set_ok(dec);
            ((*WebPGetWorkerInterface()).init.expect("init hook is not set"))(&mut (*dec).worker);
            (*dec).ready = false;
            (*dec).num_parts_minus_one = 0;
            init_get_coeffs();
        }
        dec
    }
}

/// Return current status of the decoder:
#[unsafe(export_name = prefix!(VP8Status))]
pub unsafe extern "C" fn vp8_status(dec: *mut VP8Decoder) -> VP8StatusCode {
    if dec.is_null() {
        VP8StatusCode::Vp8StatusInvalidParam
    } else {
        unsafe { (*dec).status }
    }
}

/// return readable string corresponding to the last status.
#[unsafe(export_name = prefix!(VP8StatusMessage))]
pub unsafe extern "C" fn vp8_status_message(dec: *mut VP8Decoder) -> *const c_char {
    if dec.is_null() {
        c"no object".as_ptr()
    } else if unsafe { (*dec).error_msg.is_null() } {
        c"OK".as_ptr()
    } else {
        unsafe { (*dec).error_msg }
    }
}

/// Destroy the decoder object.
#[unsafe(export_name = prefix!(VP8Delete))]
pub unsafe extern "C" fn vp8_delete(dec: *mut VP8Decoder) {
    unsafe {
        if !dec.is_null() {
            vp8_clear(dec);
            webp_safe_free(dec as *mut c_void);
        }
    }
}

pub unsafe fn vp8_set_error(
    dec: *mut VP8Decoder,
    error: VP8StatusCode,
    msg: *const c_char,
) -> c_int {
    unsafe {
        // VP8_STATUS_SUSPENDED is only meaningful in incremental decoding.
        debug_assert!((*dec).incremental || error != VP8StatusCode::Vp8StatusSuspended);
        // The oldest error reported takes precedence over the new one.
        if ((*dec).status == VP8StatusCode::Vp8StatusOk) {
            (*dec).status = error;
            (*dec).error_msg = msg;
            (*dec).ready = false;
        }
        0
    }
}

//------------------------------------------------------------------------------
// Miscellaneous VP8/VP8L bitstream probing functions.

/// Returns true if the next 3 bytes in data contain the VP8 signature.
#[must_use]
pub unsafe fn vp8_check_signature(data: *const u8, data_size: size_t) -> c_int {
    unsafe {
        if data_size >= 3 && (*data) == 0x9d && (*data.add(1)) == 0x01 && (*data.add(2)) == 0x2a {
            1
        } else {
            0
        }
    }
}

/// Validates the VP8 data-header and retrieves basic header information viz
/// width and height. Returns 0 in case of formatting error. *width/*height
/// can be passed NULL.
#[must_use]
pub unsafe fn vp8_get_info(
    data: *const u8,
    data_size: size_t,
    chunk_size: size_t,
    width: *mut c_int,
    height: *mut c_int,
) -> c_int {
    unsafe {
        if data.is_null() || data_size < VP8_FRAME_HEADER_SIZE {
            return 0; // not enough data
        }
        // check signature
        if vp8_check_signature(data.add(3), data_size - 3) == 0 {
            return 0; // Wrong signature.
        } else {
            let bits =
                (*data) as u32 | (((*data.add(1)) as u32) << 8) | (((*data.add(2)) as u32) << 16);
            let key_frame = (bits & 1) == 0;
            let w = ((((*data.add(7)) as c_int) << 8) | ((*data.add(6)) as c_int)) & 0x3fff;
            let h = ((((*data.add(9)) as c_int) << 8) | ((*data.add(8)) as c_int)) & 0x3fff;

            if !key_frame {
                // Not a keyframe.
                return 0;
            }

            if ((bits >> 1) & 7) > 3 {
                return 0; // unknown profile
            }
            if ((bits >> 4) & 1) == 0 {
                return 0; // first frame is invisible!
            }
            if (bits >> 5) as usize >= chunk_size {
                // partition_length
                return 0; // inconsistent size information.
            }
            if w == 0 || h == 0 {
                return 0; // We don't support a zero width or height.
            }

            if !width.is_null() {
                *width = w;
            }
            if !height.is_null() {
                *height = h;
            }

            1
        }
    }
}

//------------------------------------------------------------------------------
// Header parsing

fn reset_segment_header(hdr: &mut VP8SegmentHeader) {
    hdr.use_segment = false;
    hdr.update_map = false;
    hdr.absolute_delta = true;
    hdr.quantizer = [0; NUM_MB_SEGMENTS as usize];
    hdr.filter_strength = [0; NUM_MB_SEGMENTS as usize];
}

/// Paragraph 9.3
#[must_use]
unsafe fn parse_segment_header(
    br: *mut VP8BitReader,
    hdr: *mut VP8SegmentHeader,
    proba: *mut VP8Proba,
) -> bool {
    unsafe {
        debug_assert!(!br.is_null());
        debug_assert!(!hdr.is_null());
        (*hdr).use_segment = vp8_get(br, c"global-header".as_ptr()) != 0;
        if (*hdr).use_segment {
            (*hdr).update_map = vp8_get(br, c"global-header".as_ptr()) != 0;
            if vp8_get(br, c"global-header".as_ptr()) != 0 {
                // update data
                (*hdr).absolute_delta = vp8_get(br, c"global-header".as_ptr()) != 0;
                for s in 0..NUM_MB_SEGMENTS {
                    (*hdr).quantizer[s as usize] = if vp8_get(br, c"global-header".as_ptr()) != 0 {
                        vp8_get_signed_value(br, 7, c"global-header".as_ptr()) as i8
                    } else {
                        0
                    };
                }
                for s in 0..NUM_MB_SEGMENTS {
                    (*hdr).filter_strength[s as usize] =
                        if vp8_get(br, c"global-header".as_ptr()) != 0 {
                            vp8_get_signed_value(br, 6, c"global-header".as_ptr()) as i8
                        } else {
                            0
                        };
                }
            }
            if (*hdr).update_map {
                for s in 0..MB_FEATURE_TREE_PROBS {
                    (*proba).segments[s as usize] = if vp8_get(br, c"global-header".as_ptr()) != 0 {
                        vp8_get_value(br, 8, c"global-header".as_ptr()) as u8
                    } else {
                        255u8
                    };
                }
            }
        } else {
            (*hdr).update_map = false;
        }
        (*br).eof == 0
    }
}

/// Paragraph 9.5
/// If we don't have all the necessary data in 'buf', this function returns
/// VP8_STATUS_SUSPENDED in incremental decoding, VP8StatusCode::Vp8StatusNotEnoughData
/// otherwise.
/// In incremental decoding, this case is not necessarily an error. Still, no
/// bitreader is ever initialized to make it possible to read unavailable memory.
/// If we don't even have the partitions' sizes, then VP8StatusCode::Vp8StatusNotEnoughData
/// is returned, and this is an unrecoverable error.
/// If the partitions were positioned ok, VP8StatusCode::Vp8StatusOk is returned.
unsafe fn parse_partitions(dec: *mut VP8Decoder, buf: *const u8, size: size_t) -> VP8StatusCode {
    unsafe {
        let br = &mut (*dec).br;
        let mut sz = buf;
        let buf_end = buf.add(size);

        (*dec).num_parts_minus_one = (1 << vp8_get_value(br, 2, c"global-header".as_ptr())) - 1;
        let last_part = (*dec).num_parts_minus_one as size_t;
        if size < 3 * last_part {
            // we can't even read the sizes with sz[]! That's a failure.
            return VP8StatusCode::Vp8StatusNotEnoughData;
        }
        let mut part_start = buf.add(last_part * 3);
        let mut size_left = size - last_part * 3;
        for p in 0..last_part {
            let mut psize = (*sz) as size_t
                | (((*sz.add(1)) as size_t) << 8)
                | (((*sz.add(2)) as size_t) << 16);
            if (psize > size_left) {
                psize = size_left;
            }
            if vp8_init_bit_reader((*dec).parts.as_mut_ptr().add(p), part_start, psize) == 0 {
                return VP8StatusCode::Vp8StatusBitstreamError;
            }
            part_start = part_start.add(psize);
            size_left -= psize;
            sz = sz.add(3);
        }
        if vp8_init_bit_reader((*dec).parts.as_mut_ptr().add(last_part), part_start, size_left) == 0
        {
            return VP8StatusCode::Vp8StatusBitstreamError;
        }
        if (part_start < buf_end) {
            return VP8StatusCode::Vp8StatusOk;
        }
        if (*dec).incremental {
            // Init is ok, but there's not enough data
            VP8StatusCode::Vp8StatusSuspended
        } else {
            VP8StatusCode::Vp8StatusNotEnoughData
        }
    }
}

/// Paragraph 9.4
#[must_use]
unsafe fn parse_filter_header(br: *mut VP8BitReader, dec: *mut VP8Decoder) -> bool {
    unsafe {
        let hdr = &mut (*dec).filter_hdr;
        (*hdr).simple = vp8_get(br, c"global-header".as_ptr()) != 0;
        (*hdr).level = vp8_get_value(br, 6, c"global-header".as_ptr()) as c_int;
        (*hdr).sharpness = vp8_get_value(br, 3, c"global-header".as_ptr()) as c_int;
        (*hdr).use_lf_delta = vp8_get(br, c"global-header".as_ptr()) != 0;
        if (*hdr).use_lf_delta {
            // update lf-delta?
            if vp8_get(br, c"global-header".as_ptr()) != 0 {
                for i in 0..NUM_REF_LF_DELTAS {
                    if vp8_get(br, c"global-header".as_ptr()) != 0 {
                        (*hdr).ref_lf_delta[i as usize] =
                            vp8_get_signed_value(br, 6, c"global-header".as_ptr());
                    }
                }
                for i in 0..NUM_MODE_LF_DELTAS {
                    if vp8_get(br, c"global-header".as_ptr()) != 0 {
                        (*hdr).mode_lf_delta[i as usize] =
                            vp8_get_signed_value(br, 6, c"global-header".as_ptr());
                    }
                }
            }
        }
        (*dec).filter_type = if ((*hdr).level == 0) {
            0
        } else if (*hdr).simple {
            1
        } else {
            2
        };
        (*br).eof == 0
    }
}

// Topmost call
/// Decode the VP8 frame header. Returns true if ok.
/// Note: 'io->data' must be pointing to the start of the VP8 frame header.
#[unsafe(export_name = prefix!(VP8GetHeaders))]
pub unsafe extern "C" fn vp8_get_headers(dec: *mut VP8Decoder, io: *mut VP8Io) -> c_int {
    unsafe {
        if dec.is_null() {
            return 0;
        }
        set_ok(dec);
        if io.is_null() {
            return vp8_set_error(
                dec,
                VP8StatusCode::Vp8StatusInvalidParam,
                c"null VP8Io passed to VP8GetHeaders()".as_ptr(),
            );
        }
        let mut buf = (*io).data as *mut u8;
        let mut buf_size = (*io).data_size;
        if buf_size < 4 {
            return vp8_set_error(
                dec,
                VP8StatusCode::Vp8StatusNotEnoughData,
                c"Truncated header.".as_ptr(),
            );
        }

        // Paragraph 9.1
        let frm_hdr = &raw mut (*dec).frm_hdr;
        {
            let bits =
                (*buf) as u32 | (((*buf.add(1)) as u32) << 8) | (((*buf.add(2)) as u32) << 16);
            (*frm_hdr).key_frame = if (bits & 1) == 0 { 1 } else { 0 };
            (*frm_hdr).profile = ((bits >> 1) & 7) as u8;
            (*frm_hdr).show = ((bits >> 4) & 1) as u8;
            (*frm_hdr).partition_length = (bits >> 5);
            if (*frm_hdr).profile > 3 {
                return vp8_set_error(
                    dec,
                    VP8StatusCode::Vp8StatusBitstreamError,
                    c"Incorrect keyframe parameters.".as_ptr(),
                );
            }
            if (*frm_hdr).show == 0 {
                return vp8_set_error(
                    dec,
                    VP8StatusCode::Vp8StatusUnsupportedFeature,
                    c"Frame not displayable.".as_ptr(),
                );
            }
            buf = buf.add(3);
            buf_size -= 3;
        }

        let pic_hdr = &raw mut (*dec).pic_hdr;
        if (*frm_hdr).key_frame != 0 {
            // Paragraph 9.2
            if buf_size < 7 {
                return vp8_set_error(
                    dec,
                    VP8StatusCode::Vp8StatusNotEnoughData,
                    c"cannot parse picture header".as_ptr(),
                );
            }
            if vp8_check_signature(buf, buf_size) == 0 {
                return vp8_set_error(
                    dec,
                    VP8StatusCode::Vp8StatusBitstreamError,
                    c"Bad code word".as_ptr(),
                );
            }
            (*pic_hdr).width = (((*buf.add(4) as u16) << 8) | (*buf.add(3) as u16)) & 0x3fff;
            (*pic_hdr).xscale = ((*buf.add(4)) >> 6) as u8; // ratio: 1, 5/4 5/3 or 2
            (*pic_hdr).height = (((*buf.add(6) as u16) << 8) | (*buf.add(5) as u16)) & 0x3fff;
            (*pic_hdr).yscale = ((*buf.add(6)) >> 6) as u8;
            buf = buf.add(7);
            buf_size -= 7;

            (*dec).mb_w = (((*pic_hdr).width as c_int) + 15) >> 4;
            (*dec).mb_h = (((*pic_hdr).height as c_int) + 15) >> 4;

            // Setup default output area (can be later modified during (*io).setup())
            (*io).width = (*pic_hdr).width as c_int;
            (*io).height = (*pic_hdr).height as c_int;
            // IMPORTANT! use some sane dimensions in crop* and scaled* fields.
            // So they can be used interchangeably without always testing for
            // 'use_cropping'.
            (*io).use_cropping = 0;
            (*io).crop_top = 0;
            (*io).crop_left = 0;
            (*io).crop_right = (*io).width;
            (*io).crop_bottom = (*io).height;
            (*io).use_scaling = 0;
            (*io).scaled_width = (*io).width;
            (*io).scaled_height = (*io).height;

            (*io).mb_w = (*io).width; // for soundness
            (*io).mb_h = (*io).height; // ditto

            vp8_reset_proba(&mut (*dec).proba);
            reset_segment_header(&mut (*dec).segment_hdr);
        }

        // Check if we have all the partition #0 available, and initialize (*dec).br
        // to read this partition (and this partition only).
        if (*frm_hdr).partition_length as usize > buf_size {
            return vp8_set_error(
                dec,
                VP8StatusCode::Vp8StatusNotEnoughData,
                c"bad partition length".as_ptr(),
            );
        }

        let br = &raw mut (*dec).br;
        if vp8_init_bit_reader(br, buf, (*frm_hdr).partition_length as usize) == 0 {
            return vp8_set_error(
                dec,
                VP8StatusCode::Vp8StatusBitstreamError,
                c"cannot initialize bitreader".as_ptr(),
            );
        }
        buf = buf.add((*frm_hdr).partition_length as usize);
        buf_size -= (*frm_hdr).partition_length as usize;

        if (*frm_hdr).key_frame != 0 {
            (*pic_hdr).colorspace = vp8_get(br, c"global-header".as_ptr()) as u8;
            (*pic_hdr).clamp_type = vp8_get(br, c"global-header".as_ptr()) as u8;
        }
        if !parse_segment_header(br, &mut (*dec).segment_hdr, &mut (*dec).proba) {
            return vp8_set_error(
                dec,
                VP8StatusCode::Vp8StatusBitstreamError,
                c"cannot parse segment header".as_ptr(),
            );
        }
        // Filter specs
        if !parse_filter_header(br, dec) {
            return vp8_set_error(
                dec,
                VP8StatusCode::Vp8StatusBitstreamError,
                c"cannot parse filter header".as_ptr(),
            );
        }
        let status = parse_partitions(dec, buf, buf_size);
        if status != VP8StatusCode::Vp8StatusOk {
            return vp8_set_error(dec, status, c"cannot parse partitions".as_ptr());
        }

        // quantizer change
        vp8_parse_quant(dec);

        // Frame buffer marking
        if (*frm_hdr).key_frame == 0 {
            return vp8_set_error(
                dec,
                VP8StatusCode::Vp8StatusUnsupportedFeature,
                c"Not a key frame.".as_ptr(),
            );
        }

        vp8_get(br, c"global-header".as_ptr()); // ignore the value of 'update_proba'

        vp8_parse_proba(br, dec);

        // sanitized state
        (*dec).ready = true;
        1
    }
}

//------------------------------------------------------------------------------
// Residual decoding (Paragraph 13.2 / 13.3)

const CAT3: [u8; 4] = [173, 148, 140, 0];
const CAT4: [u8; 5] = [176, 155, 140, 135, 0];
const CAT5: [u8; 6] = [180, 157, 141, 134, 130, 0];
const CAT6: [u8; 12] = [254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129, 0];
const CAT3456: [&'static [u8]; 4] = [&CAT3, &CAT4, &CAT5, &CAT6];
const ZIGZAG: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// See section 13-2: https://datatracker.ietf.org/doc/html/rfc6386#section-13.2
#[inline(always)]
unsafe fn get_large_value(
    /* WEBP_RESTRICT */ br: *mut VP8BitReader,
    /* WEBP_RESTRICT */ p: *const u8,
) -> c_int {
    unsafe {
        let mut v: c_int = 0;
        if vp8_get_bit(br, *p.add(3) as c_int, c"coeffs".as_ptr()) == 0 {
            if vp8_get_bit(br, *p.add(4) as c_int, c"coeffs".as_ptr()) == 0 {
                v = 2;
            } else {
                v = 3 + vp8_get_bit(br, *p.add(5) as c_int, c"coeffs".as_ptr());
            }
        } else {
            if vp8_get_bit(br, *p.add(6) as c_int, c"coeffs".as_ptr()) == 0 {
                if vp8_get_bit(br, *p.add(7) as c_int, c"coeffs".as_ptr()) == 0 {
                    v = 5 + vp8_get_bit(br, 159, c"coeffs".as_ptr());
                } else {
                    v = 7 + 2 * vp8_get_bit(br, 165, c"coeffs".as_ptr());
                    v += vp8_get_bit(br, 145, c"coeffs".as_ptr());
                }
            } else {
                let bit1 = vp8_get_bit(br, *p.add(8) as c_int, c"coeffs".as_ptr());
                let bit0 =
                    vp8_get_bit(br, *p.offset(9 + bit1 as isize) as c_int, c"coeffs".as_ptr());
                let cat = 2 * bit1 + bit0;
                v = 0;
                for &tab in CAT3456[cat as usize] {
                    if tab == 0 {
                        break;
                    }
                    v += v + vp8_get_bit(br, tab as c_int, c"coeffs".as_ptr());
                }
                v += 3 + (8 << cat);
            }
        }
        v
    }
}

/// Returns the position of the last non-zero coeff plus one
unsafe fn get_coeffs_fast(
    /* WEBP_RESTRICT */ br: *mut VP8BitReader,
    prob: *const *const VP8BandProbas,
    ctx: c_int,
    // dq: QuantT, // TODO: b/425837989 - Use QuantT after refactoring
    dq: *const c_int,
    mut n: c_int,
    /* WEBP_RESTRICT */ out: *mut i16,
) -> c_int {
    unsafe {
        let mut p = (**prob.offset(n as isize)).probas[ctx as usize].as_ptr();
        while n < 16 {
            if vp8_get_bit(br, *p.add(0) as c_int, c"coeffs".as_ptr()) == 0 {
                return n; // previous coeff was last non-zero coeff
            }
            while vp8_get_bit(br, *p.add(1) as c_int, c"coeffs".as_ptr()) == 0 {
                // sequence of zero coeffs
                n += 1;
                p = (**prob.offset(n as isize)).probas[0].as_ptr();
                if (n == 16) {
                    return 16;
                }
            }
            {
                // non zero coeff
                let p_ctx = (**prob.offset(n as isize + 1)).probas.as_ptr();
                let mut v: c_int = 0;
                if vp8_get_bit(br, *p.add(2) as c_int, c"coeffs".as_ptr()) == 0 {
                    v = 1;
                    p = (*p_ctx.add(1)).as_ptr();
                } else {
                    v = get_large_value(br, p);
                    p = (*p_ctx.add(2)).as_ptr();
                }
                *out.add(ZIGZAG[n as usize] as usize) = (vp8_get_signed(br, v, c"coeffs".as_ptr())
                    .wrapping_mul(*dq.add(if n > 0 { 1 } else { 0 })))
                    as i16;
            }

            n += 1;
        }

        16
    }
}

/// This version of GetCoeffs() uses VP8GetBitAlt() which is an alternate version
/// of VP8GetBitAlt() targeting specific platforms.
unsafe fn get_coeffs_alt(
    /* WEBP_RESTRICT */ br: *mut VP8BitReader,
    prob: *const *const VP8BandProbas,
    ctx: c_int,
    // dq: QuantT, // TODO: b/425837989 - Use QuantT after refactoring
    dq: *const c_int,
    mut n: c_int,
    /* WEBP_RESTRICT */ out: *mut i16,
) -> c_int {
    unsafe {
        let mut p = (**prob.offset(n as isize)).probas[ctx as usize].as_ptr();
        while n < 16 {
            if vp8_get_bit_alt(br, *p.add(0) as c_int, c"coeffs".as_ptr()) == 0 {
                return n; // previous coeff was last non-zero coeff
            }
            while vp8_get_bit_alt(br, *p.add(1) as c_int, c"coeffs".as_ptr()) == 0 {
                // sequence of zero coeffs
                n += 1;
                p = (**prob.offset(n as isize)).probas[0].as_ptr();
                if (n == 16) {
                    return 16;
                }
            }
            {
                // non zero coeff
                let p_ctx = (**prob.offset(n as isize + 1)).probas.as_ptr();
                let mut v: c_int = 0;
                if vp8_get_bit_alt(br, *p.add(2) as c_int, c"coeffs".as_ptr()) == 0 {
                    v = 1;
                    p = (*p_ctx.add(1)).as_ptr();
                } else {
                    v = get_large_value(br, p);
                    p = (*p_ctx.add(2)).as_ptr();
                }
                *out.add(ZIGZAG[n as usize] as usize) = (vp8_get_signed(br, v, c"coeffs".as_ptr())
                    .wrapping_mul(*dq.add(if n > 0 { 1 } else { 0 })))
                    as i16;
            }

            n += 1;
        }
        16
    }
}

#[inline(always)]
fn nz_code_bits(mut nz_coeffs: u32, nz: c_int, dc_nz: c_int) -> u32 {
    nz_coeffs <<= 2;
    nz_coeffs |= if (nz > 3) {
        3
    } else if (nz > 1) {
        2
    } else {
        dc_nz as u32
    };
    nz_coeffs
}

#[must_use]
unsafe fn parse_residuals(
    dec: *mut VP8Decoder,
    mb: *mut VP8MB,
    token_br: *mut VP8BitReader,
    transform_wht: VP8WHT,
) -> bool {
    unsafe {
        let bands = &(*dec).proba.bands_ptr;
        let block = (*dec).mb_data.add((*dec).mb_x as usize);
        let q = &(*dec).dqm[(*block).segment as usize];
        let mut dst = (*block).coeffs.as_mut_ptr();
        let left_mb = (*dec).mb_info.offset(-1);
        let mut non_zero_y = 0u32;
        let mut non_zero_uv = 0u32;

        memset(dst as *mut c_void, 0, 384 * size_of_val(&(*dst)));
        let (first, ac_proba) = if (*block).is_i4x4 == 0 {
            // parse DC
            let mut dc = [0i16; 16];
            let ctx = (*mb).nz_dc as c_int + (*left_mb).nz_dc as c_int;
            let nz = (ptr::read_volatile(&raw const GET_COEFFS)
                .expect("GetCoeffs is not available"))(
                token_br,
                bands[1].as_ptr(),
                ctx,
                (*q).y2_mat.as_ptr(),
                0,
                dc.as_mut_ptr(),
            );
            (*left_mb).nz_dc = if nz > 0 { 1 } else { 0 };
            (*mb).nz_dc = (*left_mb).nz_dc;
            if nz > 1 {
                // more than just the DC -> perform the full transform
                (transform_wht.expect("VP8TransformWHT is not available"))(dc.as_ptr(), dst);
            } else {
                // only DC is non-zero -> inlined simplified transform
                let dc0 = ((dc[0] as c_int + 3) >> 3) as i16;
                for i in (0..(16 * 16)).step_by(16) {
                    *dst.add(i) = dc0;
                }
            }
            (1, bands[0].as_ptr())
        } else {
            (0, bands[3].as_ptr())
        };

        let mut tnz = (*mb).nz & 0x0f;
        let mut lnz = (*left_mb).nz & 0x0f;
        for y in 0..4 {
            let mut l = (lnz & 1) as c_int;
            let mut nz_coeffs = 0u32;
            for x in 0..4 {
                let ctx = l + (tnz & 1) as c_int;
                let nz = (ptr::read_volatile(&raw const GET_COEFFS)
                    .expect("GetCoeffs is not available"))(
                    token_br,
                    ac_proba,
                    ctx,
                    (*q).y1_mat.as_ptr(),
                    first,
                    dst,
                );
                l = if nz > first { 1 } else { 0 };
                tnz = (tnz >> 1) | ((l as u8) << 7);
                nz_coeffs = nz_code_bits(nz_coeffs, nz, if *dst != 0 { 1 } else { 0 });
                dst = dst.add(16);
            }
            tnz >>= 4;
            lnz = (lnz >> 1) | ((l as u8) << 7);
            non_zero_y = (non_zero_y << 8) | nz_coeffs;
        }
        let mut out_t_nz = tnz as u32;
        let mut out_l_nz = (lnz as u32) >> 4;

        for ch in (0..4).step_by(2) {
            let mut nz_coeffs = 0u32;
            tnz = (*mb).nz >> (4 + ch);
            lnz = (*left_mb).nz >> (4 + ch);
            for y in 0..2 {
                let mut l = (lnz & 1) as c_int;
                for x in 0..2 {
                    let ctx = l + (tnz & 1) as c_int;
                    let nz = (ptr::read_volatile(&raw const GET_COEFFS)
                        .expect("GetCoeffs is not available"))(
                        token_br,
                        bands[2].as_ptr(),
                        ctx,
                        (*q).uv_mat.as_ptr(),
                        0,
                        dst,
                    );
                    l = if (nz > 0) { 1 } else { 0 };
                    tnz = (tnz >> 1) | (l << 3) as u8;
                    nz_coeffs = nz_code_bits(nz_coeffs, nz, if (*dst) != 0 { 1 } else { 0 });
                    dst = dst.add(16);
                }
                tnz >>= 2;
                lnz = (lnz >> 1) | ((l as u8) << 5);
            }
            // Note: we don't really need the per-4x4 details for U/V blocks.
            non_zero_uv |= nz_coeffs << (4 * ch);
            out_t_nz |= ((tnz as u32) << 4) << ch;
            out_l_nz |= ((lnz as u32) & 0xf0) << ch;
        }
        (*mb).nz = out_t_nz as u8;
        (*left_mb).nz = out_l_nz as u8;

        (*block).non_zero_y = non_zero_y;
        (*block).non_zero_uv = non_zero_uv;

        // We look at the mode-code of each block and check if some blocks have less
        // than three non-zero coeffs (code < 2). This is to avoid dithering flat and
        // empty blocks.
        (*block).dither = if (non_zero_uv & 0xaaaa) != 0 { 0 } else { (*q).dither as u8 };

        (non_zero_y | non_zero_uv) == 0 // will be used for further optimization
    }
}

//------------------------------------------------------------------------------
// Main loop

/// Decode one macroblock with an explicit WHT kernel. Returns false if there is not enough data.
///
/// # Safety
///
/// - `dec` must be non-null, aligned, and point to a valid, initialized `VP8Decoder` with
///   exclusive mutable access for the macroblock state accessed by this call and no concurrent
///   mutation of any read fields.
/// - `(*dec).mb_x` must be in bounds such that `(*dec).mb_info.offset(-1)`,
///   `(*dec).mb_info.add((*dec).mb_x as usize)`, and `(*dec).mb_data.add((*dec).mb_x as usize)`
///   point to valid, aligned, initialized `VP8MB` / `VP8MBData` entries (with `(*block).segment`
///   `< NUM_MB_SEGMENTS` and `(*block).is_i4x4` in `0..=1`), and if `(*dec).filter_type > 0`,
///   `(*dec).f_info.add((*dec).mb_x as usize)` points to a valid, aligned, writable `VP8FInfo`.
/// - All decoder tables and coefficient buffers required by `parse_residuals` (`proba.bands_ptr`,
///   `dqm`, and `(*block).coeffs`) must be valid and initialized when `!skip`.
/// - `token_br` must be non-null, aligned, and point to a valid, initialized `VP8BitReader`
///   with exclusive access, not aliasing any `VP8Decoder` field accessed here or in
///   `parse_residuals`.
/// - `transform_wht` must be `Some(f)` where `f` is safe to invoke on a 16-`i16` DC block and
///   the 384-`i16` `(*block).coeffs` buffer.
#[must_use]
pub(crate) unsafe fn decode_mb_with_wht(
    dec: *mut VP8Decoder,
    token_br: *mut VP8BitReader,
    transform_wht: VP8WHT,
) -> c_int {
    unsafe {
        let left = (*dec).mb_info.offset(-1);
        let mb = (*dec).mb_info.add((*dec).mb_x as usize);
        let block = (*dec).mb_data.add((*dec).mb_x as usize);
        let mut skip = (*dec).use_skip_proba && ((*block).skip != 0);

        if !skip {
            skip = parse_residuals(dec, mb, token_br, transform_wht);
        } else {
            (*mb).nz = 0;
            (*left).nz = 0;
            if (*block).is_i4x4 == 0 {
                (*mb).nz_dc = 0;
                (*left).nz_dc = 0;
            }
            (*block).non_zero_y = 0;
            (*block).non_zero_uv = 0;
            (*block).dither = 0;
        }

        if (*dec).filter_type > 0 {
            // store filter info
            let finfo = (*dec).f_info.add((*dec).mb_x as usize);
            *finfo =
                (*dec).fstrengths[(*block).segment as usize][(*block).is_i4x4 as usize].clone();
            (*finfo).f_inner |= if !skip { 1 } else { 0 };
        }

        if (*token_br).eof == 0 {
            1
        } else {
            0
        }
    }
}

/// Decode one macroblock. Returns false if there is not enough data.
///
/// # Safety
///
/// `dec` and `token_br` must satisfy all `VP8Decoder` and `VP8BitReader` preconditions required
/// by `decode_mb_with_wht`.
#[must_use]
pub unsafe fn vp8_decode_mb(dec: *mut VP8Decoder, token_br: *mut VP8BitReader) -> c_int {
    // SAFETY: Caller upholds all `dec` and `token_br` preconditions of `vp8_decode_mb` (which
    // match those of `decode_mb_with_wht`), and `vp8_dec_dsp().transform_wht` is populated with
    // a valid WHT kernel safe for a 16-`i16` DC input and 384-`i16` coefficient output buffer.
    unsafe { decode_mb_with_wht(dec, token_br, vp8_dec_dsp().transform_wht) }
}

/// To be called at the start of a new scanline, to initialize predictors.
pub unsafe fn vp8_init_scanline(dec: *mut VP8Decoder) {
    unsafe {
        let left = (*dec).mb_info.offset(-1);
        (*left).nz = 0;
        (*left).nz_dc = 0;
        memset((*dec).intra_l.as_mut_ptr() as *mut c_void, B_DC_PRED, size_of_val(&(*dec).intra_l));
        (*dec).mb_x = 0;
    }
}

#[must_use]
unsafe fn parse_frame(dec: *mut VP8Decoder, io: *mut VP8Io) -> c_int {
    let transform_wht = vp8_dec_dsp().transform_wht;
    unsafe {
        (*dec).mb_y = 0;
        while (*dec).mb_y < (*dec).br_mb_y {
            // Parse bitstream for this row.
            let token_br =
                &mut (*dec).parts[(*dec).mb_y as usize & (*dec).num_parts_minus_one as usize];
            if vp8_parse_intra_mode_row(&mut (*dec).br, dec) == 0 {
                // Not in C: idle the row worker first, since finish_row() may call vp8_set_error()
                // concurrently (b/577089369).
                // SAFETY: `dec` is valid and aligned (`parse_frame` precondition) and `mt_method`
                // is immutable during frame parsing. `WebPGetWorkerInterface()` returns a non-null,
                // aligned, `'static` pointer immutable during decoding, and `.sync` is copied by
                // value without holding a reference across the call. When `mt_method > 0`,
                // `(*dec).worker` was initialized in `vp8_init_frame`, `&raw mut` avoids creating
                // an aliasing `&mut` while the worker may be running, and `sync` waits on the
                // worker mutex so the worker is idle (giving exclusive access to `dec`'s error
                // fields) before `vp8_set_error` runs on either exit path.
                if (*dec).mt_method > 0
                    && ((*WebPGetWorkerInterface()).sync.expect("sync hook is not available"))(
                        &raw mut (*dec).worker,
                    ) == 0
                {
                    return vp8_set_error(
                        dec,
                        VP8StatusCode::Vp8StatusUserAbort,
                        c"Output aborted.".as_ptr(),
                    );
                }
                return vp8_set_error(
                    dec,
                    VP8StatusCode::Vp8StatusNotEnoughData,
                    c"Premature end-of-partition0 encountered.".as_ptr(),
                );
            }
            while (*dec).mb_x < (*dec).mb_w {
                if decode_mb_with_wht(dec, token_br, transform_wht) == 0 {
                    // Not in C: idle the row worker first, since finish_row() may call
                    // vp8_set_error() concurrently (b/577089369).
                    // SAFETY: Same invariants and worker-idling postcondition as the `sync` +
                    // `vp8_set_error` path in the intra-mode check above.
                    if (*dec).mt_method > 0
                        && ((*WebPGetWorkerInterface()).sync.expect("sync hook is not available"))(
                            &raw mut (*dec).worker,
                        ) == 0
                    {
                        return vp8_set_error(
                            dec,
                            VP8StatusCode::Vp8StatusUserAbort,
                            c"Output aborted.".as_ptr(),
                        );
                    }
                    return vp8_set_error(
                        dec,
                        VP8StatusCode::Vp8StatusNotEnoughData,
                        c"Premature end-of-file encountered.".as_ptr(),
                    );
                }

                (*dec).mb_x += 1;
            }
            vp8_init_scanline(dec); // Prepare for next scanline

            // Reconstruct, filter and emit the row.
            if vp8_process_row(dec, io) == 0 {
                return vp8_set_error(
                    dec,
                    VP8StatusCode::Vp8StatusUserAbort,
                    c"Output aborted.".as_ptr(),
                );
            }

            (*dec).mb_y += 1;
        }
        if ((*dec).mt_method > 0) {
            // Collect the last row's put(), which may have aborted.
            // SAFETY: Same invariants and worker-idling postcondition as the `sync` +
            // `vp8_set_error` path above (`dec` is valid, `WebPGetWorkerInterface().sync` is
            // copied by value, `&raw mut (*dec).worker` avoids aliasing while running, and
            // `sync` idles the worker before `vp8_set_error`).
            if ((*WebPGetWorkerInterface()).sync.expect("sync hook is not available"))(
                &raw mut (*dec).worker,
            ) == 0
            {
                return vp8_set_error(
                    dec,
                    VP8StatusCode::Vp8StatusUserAbort,
                    c"Output aborted.".as_ptr(),
                );
            }
        }

        1
    }
}

// Main entry point
/// Decode a picture. Will call vp8_get_headers() if it wasn't done already.
/// Returns false in case of error.
#[must_use]
#[unsafe(export_name = prefix!(VP8Decode))]
pub unsafe extern "C" fn vp8_decode(dec: *mut VP8Decoder, io: *mut VP8Io) -> c_int {
    unsafe {
        let mut ok = 0;
        if dec.is_null() {
            return 0;
        }
        if io.is_null() {
            return vp8_set_error(
                dec,
                VP8StatusCode::Vp8StatusInvalidParam,
                c"NULL VP8Io parameter in VP8Decode().".as_ptr(),
            );
        }

        if !(*dec).ready {
            if vp8_get_headers(dec, io) == 0 {
                return 0;
            }
        }
        debug_assert!((*dec).ready);

        // Finish setting up the decoding parameter. Will call (*io).setup().
        ok = if (vp8_enter_critical(dec, io) == VP8StatusCode::Vp8StatusOk) { 1 } else { 0 };
        if ok != 0 {
            // good to go.
            // Will allocate memory and prepare everything.
            ok = vp8_init_frame(dec, io);

            // Main decoding loop
            if ok != 0 {
                ok = parse_frame(dec, io)
            };

            // Exit.
            ok &= vp8_exit_critical(dec, io);
        }

        if ok == 0 {
            vp8_clear(dec);
            return 0;
        }

        (*dec).ready = false;
        ok
    }
}

/// Resets the decoder in its initial state, reclaiming memory.
/// Not a mandatory call between calls to vp8_decode().
#[unsafe(export_name = prefix!(VP8Clear))]
pub unsafe extern "C" fn vp8_clear(dec: *mut VP8Decoder) {
    if dec.is_null() {
        return;
    }
    let dec = unsafe { dec.as_mut().expect("dec is null") };
    unsafe {
        ((*WebPGetWorkerInterface()).end.expect("end hook is not available"))(&mut dec.worker);
        webp_deallocate_alpha_memory(dec);
    }
    webp_safe_free(dec.mem);
    dec.mem = ptr::null_mut();
    dec.mem_size = 0;
    dec.br = VP8BitReader::default();
    dec.ready = false;
}

//------------------------------------------------------------------------------

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use crate::dec::{
        vp8_check_signature, vp8_delete, vp8_get_headers, vp8_get_info, vp8_init_io,
        vp8_init_io_internal, vp8_new, vp8_set_error, vp8_status, vp8_status_message,
        vp8l_check_signature, vp8l_get_info, VP8Io, WebPGetDecoderVersion, DEC_MAJ_VERSION,
        DEC_MIN_VERSION, DEC_REV_VERSION,
    };
    use crate::webp::decode::VP8StatusCode;
    use crate::webp::format_constants::VP8L_MAGIC_BYTE;
    use googletest::prelude::*;
    use libc::{c_char, c_int};
    use std::ffi::CStr;
    use std::ptr;

    #[gtest]
    fn test_vp8_check_signature() -> Result<()> {
        let valid_data: [u8; 4] = [0x9d, 0x01, 0x2a, 0x01];
        let invalid_data: [u8; 4] = [0x00, 0x00, 0x00, 0x00];
        unsafe {
            verify_eq!(vp8_check_signature(valid_data.as_ptr(), 4), 1)?;
            verify_eq!(vp8_check_signature(invalid_data.as_ptr(), 4), 0)?;
            verify_eq!(vp8_check_signature(valid_data.as_ptr(), 2), 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8l_check_signature() -> Result<()> {
        let valid_data: [u8; 5] = [VP8L_MAGIC_BYTE, 0x00, 0x00, 0x00, 0x00];
        let invalid_data: [u8; 5] = [0x00, 0x00, 0x00, 0x00, 0x00];
        unsafe {
            verify_eq!(vp8l_check_signature(valid_data.as_ptr(), 5), 1)?;
            verify_eq!(vp8l_check_signature(invalid_data.as_ptr(), 5), 0)?;
            verify_eq!(vp8l_check_signature(valid_data.as_ptr(), 4), 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_get_info() -> Result<()> {
        let mut width: c_int = 0;
        let mut height: c_int = 0;
        // Valid header
        let valid_data: [u8; 10] = [0xb0, 0x00, 0x00, 0x9d, 0x01, 0x2a, 0x01, 0x00, 0x01, 0x00];
        unsafe {
            verify_eq!(vp8_get_info(valid_data.as_ptr(), 10, 10, &mut width, &mut height), 1)?;
            verify_eq!(width, 1)?;
            verify_eq!(height, 1)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8l_get_info() -> Result<()> {
        let mut width: c_int = 0;
        let mut height: c_int = 0;
        let mut has_alpha: c_int = 0;
        // Valid VP8L header
        let valid_data: [u8; 5] = [VP8L_MAGIC_BYTE, 0x00, 0x00, 0x00, 0x00];
        unsafe {
            verify_eq!(
                vp8l_get_info(valid_data.as_ptr(), 5, &mut width, &mut height, &mut has_alpha),
                1
            )?;
            verify_eq!(width, 1)?;
            verify_eq!(height, 1)?;
            verify_eq!(has_alpha, 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_new_delete() -> Result<()> {
        unsafe {
            let dec = vp8_new();
            verify_false!(dec.is_null())?;
            vp8_delete(dec);
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_status() -> Result<()> {
        unsafe {
            let dec = vp8_new();
            verify_eq!(vp8_status(dec), VP8StatusCode::Vp8StatusOk)?;
            vp8_delete(dec);
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_init_io() -> Result<()> {
        unsafe {
            let mut io: VP8Io = std::mem::zeroed();
            // SAFETY: `io` is a valid `VP8Io` struct.
            verify_eq!(vp8_init_io(&mut io), 1)?;
            verify_eq!(vp8_init_io_internal(&mut io, 0x0100), 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_get_headers_insufficient_data() -> Result<()> {
        unsafe {
            let dec = vp8_new();
            verify_false!(dec.is_null())?;

            let mut io: VP8Io = std::mem::zeroed();
            // SAFETY: `io` is a valid `VP8Io` struct.
            verify_eq!(vp8_init_io(&mut io), 1)?;

            let data: [u8; 3] = [0; 3];
            io.data = data.as_ptr();
            io.data_size = data.len();

            let ok = vp8_get_headers(dec, &mut io);
            verify_eq!(ok, 0)?;
            verify_eq!(vp8_status(dec), VP8StatusCode::Vp8StatusNotEnoughData)?;

            vp8_delete(dec);
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_get_headers_bad_signature() -> Result<()> {
        unsafe {
            let dec = vp8_new();
            verify_false!(dec.is_null())?;

            let mut io: VP8Io = std::mem::zeroed();
            // SAFETY: `io` is a valid `VP8Io` struct.
            verify_eq!(vp8_init_io(&mut io), 1)?;

            // 3 bytes tag, 3 bytes signature, 4 bytes width/height
            let data: [u8; 10] = [
                0xb0, 0x00, 0x00, // valid frame tag
                0x00, 0x00, 0x00, // invalid signature
                0x01, 0x00, 0x01, 0x00,
            ];
            io.data = data.as_ptr();
            io.data_size = data.len();

            let ok = vp8_get_headers(dec, &mut io);
            verify_eq!(ok, 0)?;
            verify_eq!(vp8_status(dec), VP8StatusCode::Vp8StatusBitstreamError)?;

            vp8_delete(dec);
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_get_headers_success() -> Result<()> {
        unsafe {
            let dec = vp8_new();
            verify_false!(dec.is_null())?;

            let mut io: VP8Io = std::mem::zeroed();
            // SAFETY: `io` is a valid `VP8Io` struct.
            verify_eq!(vp8_init_io(&mut io), 1)?;

            // A minimal valid WebP header.
            let data: [u8; 30] = [
                0x90, 0x00, 0x00, // VP8 frame tag
                0x9d, 0x01, 0x2a, // VP8 signature
                0x01, 0x00, 0x01, 0x00, // width and height
                // Followed by partition data
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            ];

            io.data = data.as_ptr();
            io.data_size = data.len();

            let ok = vp8_get_headers(dec, &mut io);
            verify_eq!(ok, 1)?;
            verify_eq!(vp8_status(dec), VP8StatusCode::Vp8StatusOk)?;

            vp8_delete(dec);
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_get_headers_invalid_profile() -> Result<()> {
        unsafe {
            let dec = vp8_new();
            verify_false!(dec.is_null())?;

            let mut io: VP8Io = std::mem::zeroed();
            // SAFETY: `io` is a valid `VP8Io` struct.
            verify_eq!(vp8_init_io(&mut io), 1)?;

            let data: [u8; 10] = [
                0x98, 0x00, 0x00, // Invalid profile (>3)
                0x9d, 0x01, 0x2a, 0x01, 0x00, 0x01, 0x00,
            ];
            io.data = data.as_ptr();
            io.data_size = data.len();

            let ok = vp8_get_headers(dec, &mut io);
            verify_eq!(ok, 0)?;
            verify_eq!(vp8_status(dec), VP8StatusCode::Vp8StatusBitstreamError)?;

            vp8_delete(dec);
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_get_headers_frame_not_showable() -> Result<()> {
        unsafe {
            let dec = vp8_new();
            verify_false!(dec.is_null())?;

            let mut io: VP8Io = std::mem::zeroed();
            // SAFETY: `io` is a valid `VP8Io` struct.
            verify_eq!(vp8_init_io(&mut io), 1)?;

            let data: [u8; 10] = [
                0x80, 0x00, 0x00, // Frame not showable (bit 4 is 0)
                0x9d, 0x01, 0x2a, 0x01, 0x00, 0x01, 0x00,
            ];
            io.data = data.as_ptr();
            io.data_size = data.len();

            let ok = vp8_get_headers(dec, &mut io);
            verify_eq!(ok, 0)?;
            verify_eq!(vp8_status(dec), VP8StatusCode::Vp8StatusUnsupportedFeature)?;

            vp8_delete(dec);
        }
        Ok(())
    }

    #[gtest]
    fn test_webp_get_decoder_version() -> Result<()> {
        // DEC_MAJ_VERSION = 1, DEC_MIN_VERSION = 5, DEC_REV_VERSION = 0
        // from src/dec/vp8i_dec.rs
        let expected_version = (DEC_MAJ_VERSION << 16) | (DEC_MIN_VERSION << 8) | DEC_REV_VERSION;
        verify_eq!(WebPGetDecoderVersion() as u32, expected_version)?;
        Ok(())
    }

    #[gtest]
    fn test_vp8_status_message() -> Result<()> {
        unsafe {
            let dec = vp8_new();
            verify_false!(dec.is_null())?;

            let msg = vp8_status_message(dec);
            let s = CStr::from_ptr(msg);
            verify_eq!(s, c"OK")?;

            vp8_set_error(dec, VP8StatusCode::Vp8StatusBitstreamError, c"bitstream error".as_ptr());

            let msg = vp8_status_message(dec);
            let s = CStr::from_ptr(msg);
            verify_eq!(s, c"bitstream error")?;

            vp8_delete(dec);

            let msg = vp8_status_message(ptr::null_mut());
            let s = CStr::from_ptr(msg);
            verify_eq!(s, c"no object")?;
        }
        Ok(())
    }
}
