// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Header syntax writing

use crate::dec::{MAX_NUM_PARTITIONS, NUM_MB_SEGMENTS};
use crate::enc::{
    vp8_code_intra_modes, vp8_write_probas, webp_encoding_set_error, webp_report_progress,
    VP8EncFilterHeader, VP8EncProba, VP8EncSegmentHeader, VP8Encoder, VP8SegmentInfo,
};
use crate::utils::{
    put_le24, put_le32, vp8_bit_writer_buf, vp8_bit_writer_finish, vp8_bit_writer_init,
    vp8_bit_writer_pos, vp8_bit_writer_size, vp8_bit_writer_wipe_out, vp8_put_bit_uniform,
    vp8_put_bits, vp8_put_signed_bits, VP8BitWriter,
};
use crate::webp::encode::{WebPEncodingError, WebPPicture};
use crate::webp::format_constants::{
    CHUNK_HEADER_SIZE, MAX_CANVAS_SIZE, RIFF_HEADER_SIZE, TAG_SIZE, VP8X_CHUNK_SIZE,
    VP8_FRAME_HEADER_SIZE, VP8_MAX_PARTITION0_SIZE, VP8_MAX_PARTITION_SIZE, VP8_SIGNATURE,
};
use crate::webp::mux_types::WebPFeatureFlags;
use libc::{c_int, size_t};

//------------------------------------------------------------------------------
// Helper functions

fn is_vp8x_needed(enc: &VP8Encoder) -> bool {
    enc.has_alpha != 0 // Currently the only case when VP8X is needed.
                       // This could change in the future.
}

#[must_use]
fn put_padding_byte(pic: &WebPPicture) -> bool {
    let pad_byte = [0u8; 1];
    unsafe { (*pic).writer.expect("writer must be set")(pad_byte.as_ptr(), 1, pic) != 0 }
}

//------------------------------------------------------------------------------
// Writers for header's various pieces (in order of appearance)

fn put_riff_header(enc: &VP8Encoder, riff_size: size_t) -> WebPEncodingError {
    let pic = unsafe { &*enc.pic };
    let mut riff = [b'R', b'I', b'F', b'F', 0, 0, 0, 0, b'W', b'E', b'B', b'P'];
    debug_assert!(riff_size == riff_size as u32 as size_t);
    unsafe { put_le32(riff.as_mut_ptr().add(TAG_SIZE), riff_size as u32) };
    if unsafe { pic.writer.expect("writer must be set")(riff.as_ptr(), riff.len(), pic) } == 0 {
        return WebPEncodingError::Vp8EncErrorBadWrite;
    }
    WebPEncodingError::Vp8EncOk
}

fn put_vp8x_header(enc: &VP8Encoder) -> WebPEncodingError {
    let pic = unsafe { &*enc.pic };
    let mut vp8x = [0u8; CHUNK_HEADER_SIZE + VP8X_CHUNK_SIZE];
    vp8x[0] = b'V';
    vp8x[1] = b'P';
    vp8x[2] = b'8';
    vp8x[3] = b'X';
    let mut flags: u32 = 0;

    debug_assert!(is_vp8x_needed(enc));
    debug_assert!(pic.width >= 1 && pic.height >= 1);
    debug_assert!(
        pic.width as size_t <= MAX_CANVAS_SIZE && pic.height as size_t <= MAX_CANVAS_SIZE
    );

    if enc.has_alpha != 0 {
        flags |= WebPFeatureFlags::AlphaFlag as u32;
    }

    unsafe {
        put_le32(vp8x.as_mut_ptr().add(TAG_SIZE), VP8X_CHUNK_SIZE as u32);
        put_le32(vp8x.as_mut_ptr().add(CHUNK_HEADER_SIZE), flags);
        put_le24(vp8x.as_mut_ptr().add(CHUNK_HEADER_SIZE + 4), pic.width - 1);
        put_le24(vp8x.as_mut_ptr().add(CHUNK_HEADER_SIZE + 7), pic.height - 1);
    }
    if unsafe { pic.writer.expect("writer must be set")(vp8x.as_ptr(), vp8x.len(), pic) } == 0 {
        return WebPEncodingError::Vp8EncErrorBadWrite;
    }
    WebPEncodingError::Vp8EncOk
}

fn put_alpha_chunk(enc: &VP8Encoder) -> WebPEncodingError {
    let pic = unsafe { &*enc.pic };
    let mut alpha_chunk_hdr: [u8; CHUNK_HEADER_SIZE] = [b'A', b'L', b'P', b'H', 0, 0, 0, 0];

    debug_assert!(enc.has_alpha != 0);

    // Alpha chunk header.
    unsafe { put_le32(alpha_chunk_hdr.as_mut_ptr().add(TAG_SIZE), enc.alpha_data_size) };
    if unsafe {
        pic.writer.expect("writer must be set")(
            alpha_chunk_hdr.as_ptr(),
            alpha_chunk_hdr.len(),
            pic,
        )
    } == 0
    {
        return WebPEncodingError::Vp8EncErrorBadWrite;
    }

    // Alpha chunk data.
    if unsafe {
        pic.writer.expect("writer must be set")(enc.alpha_data, enc.alpha_data_size as size_t, pic)
    } == 0
    {
        return WebPEncodingError::Vp8EncErrorBadWrite;
    }

    // Padding.
    if (enc.alpha_data_size & 1) != 0 && !put_padding_byte(pic) {
        return WebPEncodingError::Vp8EncErrorBadWrite;
    }
    WebPEncodingError::Vp8EncOk
}

fn put_vp8_header(pic: &WebPPicture, vp8_size: size_t) -> WebPEncodingError {
    let mut vp8_chunk_hdr: [u8; CHUNK_HEADER_SIZE] = [b'V', b'P', b'8', b' ', 0, 0, 0, 0];
    debug_assert!(vp8_size == vp8_size as u32 as size_t);
    unsafe { put_le32(vp8_chunk_hdr.as_mut_ptr().add(TAG_SIZE), vp8_size as u32) };
    if unsafe {
        pic.writer.expect("writer must be set")(vp8_chunk_hdr.as_ptr(), vp8_chunk_hdr.len(), pic)
    } == 0
    {
        return WebPEncodingError::Vp8EncErrorBadWrite;
    }
    WebPEncodingError::Vp8EncOk
}

fn put_vp8_frame_header(pic: &WebPPicture, profile: c_int, size0: size_t) -> WebPEncodingError {
    let mut vp8_frm_hdr = [0u8; VP8_FRAME_HEADER_SIZE];

    if size0 as u64 >= VP8_MAX_PARTITION0_SIZE {
        // partition #0 is too big to fit
        return WebPEncodingError::Vp8EncErrorPartition0Overflow;
    }

    // Paragraph 9.1.
    let bits = 0                         // keyframe (1b)
       | ((profile as u32) << 1)            // profile (3b)
       | (1 << 4)                  // visible (1b)
       | ((size0 as u32) << 5); // partition length (19b)
    vp8_frm_hdr[0] = ((bits >> 0) & 0xff) as u8;
    vp8_frm_hdr[1] = ((bits >> 8) & 0xff) as u8;
    vp8_frm_hdr[2] = ((bits >> 16) & 0xff) as u8;
    // signature
    vp8_frm_hdr[3] = ((VP8_SIGNATURE >> 16) & 0xff) as u8;
    vp8_frm_hdr[4] = ((VP8_SIGNATURE >> 8) & 0xff) as u8;
    vp8_frm_hdr[5] = ((VP8_SIGNATURE >> 0) & 0xff) as u8;
    // dimensions
    vp8_frm_hdr[6] = (pic.width & 0xff) as u8;
    vp8_frm_hdr[7] = (pic.width >> 8) as u8;
    vp8_frm_hdr[8] = (pic.height & 0xff) as u8;
    vp8_frm_hdr[9] = (pic.height >> 8) as u8;

    if unsafe {
        pic.writer.expect("writer must be set")(vp8_frm_hdr.as_ptr(), vp8_frm_hdr.len(), pic)
    } == 0
    {
        return WebPEncodingError::Vp8EncErrorBadWrite;
    }
    WebPEncodingError::Vp8EncOk
}

/// Writes the WebP container headers (RIFF, VP8X, alpha, VP8, and frame headers).
#[must_use]
fn put_webp_headers(enc: &VP8Encoder, size0: size_t, vp8_size: size_t, riff_size: size_t) -> c_int {
    let pic = unsafe { &*enc.pic };
    let mut err = WebPEncodingError::Vp8EncOk;

    // RIFF header.
    err = put_riff_header(enc, riff_size);
    if err != WebPEncodingError::Vp8EncOk {
        return unsafe { webp_encoding_set_error(pic, err) };
    }

    // VP8X.
    if is_vp8x_needed(enc) {
        err = put_vp8x_header(enc);
        if err != WebPEncodingError::Vp8EncOk {
            return unsafe { webp_encoding_set_error(pic, err) };
        }
    }

    // Alpha.
    if enc.has_alpha != 0 {
        err = put_alpha_chunk(enc);
        if err != WebPEncodingError::Vp8EncOk {
            return unsafe { webp_encoding_set_error(pic, err) };
        }
    }

    // VP8 header.
    err = put_vp8_header(pic, vp8_size);
    if err != WebPEncodingError::Vp8EncOk {
        return unsafe { webp_encoding_set_error(pic, err) };
    }

    // VP8 frame header.
    err = put_vp8_frame_header(pic, enc.profile, size0);
    if err != WebPEncodingError::Vp8EncOk {
        return unsafe { webp_encoding_set_error(pic, err) };
    }

    // All OK.
    1
}

/// Writes the segmentation header to the bit writer.
fn put_segment_header(enc: &mut VP8Encoder) {
    let bw = &mut enc.bw;
    let hdr = &enc.segment_hdr;
    let proba = &enc.proba;
    unsafe {
        if vp8_put_bit_uniform(bw, (hdr.num_segments > 1) as c_int) != 0 {
            // We always 'update' the quant and filter strength values
            const UPDATE_DATA: c_int = 1;
            vp8_put_bit_uniform(bw, hdr.update_map);
            if vp8_put_bit_uniform(bw, UPDATE_DATA) != 0 {
                // we always use absolute values, not relative ones
                vp8_put_bit_uniform(bw, 1); // (segment_feature_mode = 1. Paragraph 9.3.)
                for s in 0..NUM_MB_SEGMENTS {
                    vp8_put_signed_bits(bw, enc.dqm[s as usize].quant, 7);
                }
                for s in 0..NUM_MB_SEGMENTS {
                    vp8_put_signed_bits(bw, enc.dqm[s as usize].fstrength, 6);
                }
            }
            if hdr.update_map != 0 {
                for s in 0..3 {
                    if vp8_put_bit_uniform(bw, (proba.segments[s] != 255u8) as c_int) != 0 {
                        vp8_put_bits(bw, proba.segments[s] as u32, 8);
                    }
                }
            }
        }
    }
}

/// Writes the loop-filtering parameters header to the bit writer.
fn put_filter_header(bw: &mut VP8BitWriter, hdr: &VP8EncFilterHeader) {
    let use_lf_delta = (hdr.i4x4_lf_delta != 0) as c_int;
    unsafe {
        vp8_put_bit_uniform(bw, hdr.simple);
        vp8_put_bits(bw, hdr.level as u32, 6);
        vp8_put_bits(bw, hdr.sharpness as u32, 3);
        if vp8_put_bit_uniform(bw, use_lf_delta) != 0 {
            // '0' is the default value for i4x4_lf_delta at frame #0.
            let need_update = (hdr.i4x4_lf_delta != 0) as c_int;
            if vp8_put_bit_uniform(bw, need_update) != 0 {
                // we don't use ref_lf_delta => emit four 0 bits
                vp8_put_bits(bw, 0, 4);
                // we use mode_lf_delta for i4x4
                vp8_put_signed_bits(bw, hdr.i4x4_lf_delta, 6);
                vp8_put_bits(bw, 0, 3); // all others unused
            }
        }
    }
}

/// Writes the nominal quantization parameters to the bit writer.
fn put_quant(enc: &mut VP8Encoder) {
    let bw = &mut enc.bw;
    unsafe {
        vp8_put_bits(bw, enc.base_quant as u32, 7);
        vp8_put_signed_bits(bw, enc.dq_y1_dc, 4);
        vp8_put_signed_bits(bw, enc.dq_y2_dc, 4);
        vp8_put_signed_bits(bw, enc.dq_y2_ac, 4);
        vp8_put_signed_bits(bw, enc.dq_uv_dc, 4);
        vp8_put_signed_bits(bw, enc.dq_uv_ac, 4);
    }
}

/// Writes the byte sizes of all partitions except the last to the picture writer.
#[must_use]
fn emit_partitions_size(enc: &VP8Encoder, pic: &WebPPicture) -> c_int {
    let mut buf = [0u8; 3 * (MAX_NUM_PARTITIONS as usize - 1)];
    let num_parts = (enc.num_parts - 1) as usize;
    for p in 0..num_parts {
        let part_size = unsafe { vp8_bit_writer_size(&enc.parts[p]) };
        if part_size >= VP8_MAX_PARTITION_SIZE {
            return unsafe {
                webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorPartitionOverflow)
            };
        }
        buf[3 * p + 0] = ((part_size >> 0) & 0xff) as u8;
        buf[3 * p + 1] = ((part_size >> 8) & 0xff) as u8;
        buf[3 * p + 2] = ((part_size >> 16) & 0xff) as u8;
    }
    if num_parts != 0
        && unsafe { pic.writer.expect("writer must be set")(buf.as_ptr(), 3 * num_parts, pic) } == 0
    {
        return unsafe { webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorBadWrite) };
    }
    1
}

//------------------------------------------------------------------------------

#[must_use]
fn generate_partition0(enc: &mut VP8Encoder) -> c_int {
    let mb_size = enc.mb_w * enc.mb_h;

    let pos1 = unsafe { vp8_bit_writer_pos(&enc.bw) };
    if unsafe { vp8_bit_writer_init(&mut enc.bw, (mb_size * 7 / 8) as size_t) } == 0 {
        // ~7 bits per macroblock
        return unsafe {
            webp_encoding_set_error(enc.pic, WebPEncodingError::Vp8EncErrorOutOfMemory)
        };
    }
    unsafe {
        vp8_put_bit_uniform(&mut enc.bw, 0); // colorspace
        vp8_put_bit_uniform(&mut enc.bw, 0); // clamp type
    }

    put_segment_header(enc);
    put_filter_header(&mut enc.bw, &enc.filter_hdr);
    unsafe {
        vp8_put_bits(
            &mut enc.bw,
            match enc.num_parts {
                8 => 3,
                4 => 2,
                2 => 1,
                _ => 0,
            },
            2,
        );
    }
    put_quant(enc);
    let pos2;
    let pos3;
    unsafe {
        vp8_put_bit_uniform(&mut enc.bw, 0); // no proba update
        vp8_write_probas(&mut enc.bw, &enc.proba);
        pos2 = vp8_bit_writer_pos(&enc.bw);
        vp8_code_intra_modes(enc);
        vp8_bit_writer_finish(&mut enc.bw);
        pos3 = vp8_bit_writer_pos(&enc.bw);
    }

    #[cfg(not(feature = "webp_disable_stats"))]
    unsafe {
        if !(*enc.pic).stats.is_null() {
            (*(*enc.pic).stats).header_bytes[0] = ((pos2 - pos1 + 7) >> 3) as c_int;
            (*(*enc.pic).stats).header_bytes[1] = ((pos3 - pos2 + 7) >> 3) as c_int;
            (*(*enc.pic).stats).alpha_data_size = enc.alpha_data_size as c_int;
        }
    }

    if enc.bw.error != 0 {
        return unsafe {
            webp_encoding_set_error(enc.pic, WebPEncodingError::Vp8EncErrorOutOfMemory)
        };
    }
    1
}

/// Release memory allocated for bit-writing in vp8_enc_loop & seq.
///
/// # Safety
/// - `bw` and each element of `parts` must have a `buf` pointer that is either null or was
///   allocated via `webp_safe_malloc`/`webp_safe_calloc` and has not yet been freed.
/// - All non-null `buf` pointers across `bw` and `parts` must be distinct (not aliased with
///   each other or with any other owner that will use or free them).
pub unsafe fn vp8_enc_free_bit_writers(bw: &mut VP8BitWriter, parts: &mut [VP8BitWriter]) {
    // SAFETY: `bw` and each element of `parts` have valid, distinct `buf` pointers per `# Safety`.
    unsafe {
        vp8_bit_writer_wipe_out(bw);
        for part in parts {
            vp8_bit_writer_wipe_out(part);
        }
    }
}

/// Generates the final bitstream by coding the partition0 and headers,
/// and appending an assembly of all the pre-coded token partitions.
/// Return true if everything is ok.
#[must_use]
pub unsafe fn vp8_enc_write(enc: *mut VP8Encoder) -> c_int {
    let enc = unsafe { &mut *enc };
    let pic = unsafe { &*enc.pic };
    const TASK_PERCENT: c_int = 19;
    let percent_per_part = TASK_PERCENT / enc.num_parts;
    let final_percent = enc.percent + TASK_PERCENT;
    let mut ok = 0;

    // Partition #0 with header and partition sizes
    ok = generate_partition0(enc);
    if ok == 0 {
        return 0;
    }

    // Compute VP8 size
    let mut vp8_size = VP8_FRAME_HEADER_SIZE
        + unsafe { vp8_bit_writer_size(&enc.bw) }
        + 3 * (enc.num_parts as usize - 1);
    for p in 0..enc.num_parts {
        vp8_size += unsafe { vp8_bit_writer_size(&enc.parts[p as usize]) };
    }
    let pad = vp8_size & 1;
    vp8_size += pad;

    // Compute RIFF size
    // At the minimum it is: "WEBPVP8 nnnn" + VP8 data size.
    let mut riff_size = TAG_SIZE + CHUNK_HEADER_SIZE + vp8_size;
    if is_vp8x_needed(enc) {
        // Add size for: VP8X header + data.
        riff_size += CHUNK_HEADER_SIZE + VP8X_CHUNK_SIZE;
    }
    if enc.has_alpha != 0 {
        // Add size for: ALPH header + data.
        let padded_alpha_size = enc.alpha_data_size + (enc.alpha_data_size & 1);
        riff_size += CHUNK_HEADER_SIZE + padded_alpha_size as size_t;
    }
    // RIFF size should fit in 32-bits.
    if riff_size > 0xfffffffe {
        return unsafe { webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorFileTooBig) };
    }

    // Emit headers and partition #0
    {
        let bw = &enc.bw;
        let part0 = unsafe { vp8_bit_writer_buf(bw) };
        let size0 = unsafe { vp8_bit_writer_size(bw) };
        ok = (ok != 0
            && put_webp_headers(enc, size0, vp8_size, riff_size) != 0
            && unsafe { pic.writer.expect("writer must be set")(part0, size0, pic) } != 0
            && emit_partitions_size(enc, pic) != 0) as c_int;
        unsafe { vp8_bit_writer_wipe_out(&mut enc.bw) }; // will free the internal buffer.
    }

    // Token partitions
    for p in 0..enc.num_parts {
        let buf = unsafe { vp8_bit_writer_buf(&enc.parts[p as usize]) };
        let size = unsafe { vp8_bit_writer_size(&enc.parts[p as usize]) };
        if size > 0 {
            ok = (ok != 0
                && unsafe { pic.writer.expect("writer must be set")(buf, size, pic) } != 0)
                as c_int;
        }
        unsafe { vp8_bit_writer_wipe_out(&mut enc.parts[p as usize]) }; // will free the internal
                                                                        // buffer.
        ok = (ok != 0
            && unsafe {
                webp_report_progress(pic, enc.percent + percent_per_part, &mut enc.percent) != 0
            }) as c_int;
    }

    // Padding byte
    if ok != 0 && pad != 0 {
        ok = put_padding_byte(pic) as c_int;
    }

    // Finalize
    enc.coded_size = (CHUNK_HEADER_SIZE + riff_size) as c_int;
    ok = (ok != 0 && unsafe { webp_report_progress(pic, final_percent, &mut enc.percent) != 0 })
        as c_int;
    if ok == 0 {
        unsafe {
            webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorBadWrite);
        }
    }
    ok
}

//------------------------------------------------------------------------------

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::{
        VP8EncFilterHeader, VP8EncProba, VP8EncSegmentHeader, VP8Encoder, VP8SegmentInfo,
        WebPMemoryWrite, WebPMemoryWriterClear, WebPMemoryWriterInit,
    };
    use crate::utils::{
        vp8_bit_writer_buf, vp8_bit_writer_finish, vp8_bit_writer_init, vp8_bit_writer_pos,
        vp8_bit_writer_size, vp8_bit_writer_wipe_out, VP8BitWriter,
    };
    use crate::webp::encode::{WebPConfig, WebPEncodingError, WebPMemoryWriter, WebPPicture};
    use crate::webp::format_constants::{
        CHUNK_HEADER_SIZE, RIFF_HEADER_SIZE, TAG_SIZE, VP8X_CHUNK_SIZE, VP8_FRAME_HEADER_SIZE,
    };
    use googletest::prelude::*;
    use libc::{c_int, c_void, free, malloc};
    use std::ptr;

    unsafe fn create_writer() -> WebPPicture {
        unsafe {
            let mut pic: WebPPicture = std::mem::zeroed();
            pic.writer = Some(std::mem::transmute(
                WebPMemoryWrite
                    as unsafe extern "C" fn(*const u8, usize, *const WebPPicture) -> i32,
            ));
            let mut writer: *mut WebPMemoryWriter =
                malloc(std::mem::size_of::<WebPMemoryWriter>()) as *mut WebPMemoryWriter;
            WebPMemoryWriterInit(writer);
            pic.custom_ptr = writer as *mut c_void;
            pic
        }
    }

    unsafe fn destroy_writer(pic: &mut WebPPicture) {
        unsafe {
            let writer = pic.custom_ptr as *mut WebPMemoryWriter;
            WebPMemoryWriterClear(writer);
            free(writer as *mut c_void);
        }
    }

    unsafe fn get_writer_data(pic: &WebPPicture) -> Vec<u8> {
        unsafe {
            let writer = pic.custom_ptr as *mut WebPMemoryWriter;
            let size = (*writer).size;
            let mem = (*writer).mem;
            std::slice::from_raw_parts(mem, size).to_vec()
        }
    }

    #[gtest]
    fn test_is_vp8x_needed() -> Result<()> {
        let mut enc: VP8Encoder = unsafe { std::mem::zeroed() };
        enc.has_alpha = 1;
        verify_true!(is_vp8x_needed(&enc))?;
        enc.has_alpha = 0;
        verify_false!(is_vp8x_needed(&enc))?;
        Ok(())
    }

    #[gtest]
    fn test_put_padding_byte() -> Result<()> {
        unsafe {
            let mut pic = create_writer();
            verify_true!(put_padding_byte(&pic))?;
            let data = get_writer_data(&pic);
            verify_eq!(data, vec![0])?;
            destroy_writer(&mut pic);
        }
        Ok(())
    }

    #[gtest]
    fn test_put_riff_header() -> Result<()> {
        unsafe {
            let mut enc: VP8Encoder = std::mem::zeroed();
            let mut pic = create_writer();
            enc.pic = &mut pic;
            let riff_size = 100;
            let err = put_riff_header(&enc, riff_size);
            verify_eq!(err, WebPEncodingError::Vp8EncOk)?;
            let data = get_writer_data(&pic);
            verify_eq!(data.len(), RIFF_HEADER_SIZE)?;
            verify_eq!(&data[0..4], b"RIFF")?;
            verify_eq!(u32::from_le_bytes(data[4..8].try_into().unwrap()), riff_size as u32)?;
            verify_eq!(&data[8..12], b"WEBP")?;
            destroy_writer(&mut pic);
        }
        Ok(())
    }

    #[gtest]
    fn test_put_vp8x_header() -> Result<()> {
        unsafe {
            let mut enc: VP8Encoder = std::mem::zeroed();
            let mut pic = create_writer();
            pic.width = 100;
            pic.height = 200;
            enc.pic = &mut pic;
            enc.has_alpha = 1;

            let err = put_vp8x_header(&enc);
            verify_eq!(err, WebPEncodingError::Vp8EncOk)?;
            let data = get_writer_data(&pic);
            verify_eq!(data.len(), CHUNK_HEADER_SIZE + VP8X_CHUNK_SIZE)?;
            verify_eq!(&data[0..4], b"VP8X")?;
            // Check size
            verify_eq!(u32::from_le_bytes(data[4..8].try_into().unwrap()), VP8X_CHUNK_SIZE as u32)?;
            // Check flags (alpha bit set)
            let flags = u32::from_le_bytes(data[8..12].try_into().unwrap());
            verify_eq!(flags & 0x10, 0x10)?;
            // Check width (width - 1 in 24 bits)
            let w_minus_1 = (pic.width - 1) as u32;
            let w_read = data[12] as u32 | (data[13] as u32) << 8 | (data[14] as u32) << 16;
            verify_eq!(w_read, w_minus_1)?;
            // Check height (height - 1 in 24 bits)
            let h_minus_1 = (pic.height - 1) as u32;
            let h_read = data[15] as u32 | (data[16] as u32) << 8 | (data[17] as u32) << 16;
            verify_eq!(h_read, h_minus_1)?;

            destroy_writer(&mut pic);
        }
        Ok(())
    }

    #[gtest]
    fn test_put_alpha_chunk() -> Result<()> {
        unsafe {
            let mut enc: VP8Encoder = std::mem::zeroed();
            let mut pic = create_writer();
            enc.pic = &mut pic;
            enc.has_alpha = 1;
            let alpha_data = vec![1, 2, 3];
            enc.alpha_data = alpha_data.as_ptr() as *mut u8;
            enc.alpha_data_size = alpha_data.len() as u32;

            let err = put_alpha_chunk(&enc);
            verify_eq!(err, WebPEncodingError::Vp8EncOk)?;
            let data = get_writer_data(&pic);
            // Header + data + padding (since size is odd)
            verify_eq!(data.len(), CHUNK_HEADER_SIZE + alpha_data.len() + 1)?;
            verify_eq!(&data[0..4], b"ALPH")?;
            verify_eq!(u32::from_le_bytes(data[4..8].try_into().unwrap()), enc.alpha_data_size)?;
            verify_eq!(&data[8..11], &alpha_data[..])?;
            verify_eq!(data[11], 0)?; // padding

            destroy_writer(&mut pic);
        }
        Ok(())
    }

    #[gtest]
    fn test_put_vp8_header() -> Result<()> {
        unsafe {
            let mut pic = create_writer();
            let vp8_size = 500;
            let err = put_vp8_header(&pic, vp8_size);
            verify_eq!(err, WebPEncodingError::Vp8EncOk)?;
            let data = get_writer_data(&pic);
            verify_eq!(data.len(), CHUNK_HEADER_SIZE)?;
            verify_eq!(&data[0..4], b"VP8 ")?;
            verify_eq!(u32::from_le_bytes(data[4..8].try_into().unwrap()), vp8_size as u32)?;
            destroy_writer(&mut pic);
        }
        Ok(())
    }

    #[gtest]
    fn test_put_vp8_frame_header() -> Result<()> {
        unsafe {
            let mut pic = create_writer();
            pic.width = 640;
            pic.height = 480;
            let profile = 0;
            let size0 = 100;
            let err = put_vp8_frame_header(&pic, profile, size0);
            verify_eq!(err, WebPEncodingError::Vp8EncOk)?;
            let data = get_writer_data(&pic);
            verify_eq!(data.len(), VP8_FRAME_HEADER_SIZE)?;
            // Check dimensions
            let w = data[6] as u32 | (data[7] as u32) << 8;
            let h = data[8] as u32 | (data[9] as u32) << 8;
            verify_eq!(w, pic.width as u32)?;
            verify_eq!(h, pic.height as u32)?;
            destroy_writer(&mut pic);
        }
        Ok(())
    }

    #[gtest]
    fn test_put_segment_header_simple() -> Result<()> {
        unsafe {
            let mut bw: VP8BitWriter = std::mem::zeroed();
            verify_eq!(vp8_bit_writer_init(&mut bw, 100), 1)?;
            let mut enc: VP8Encoder = std::mem::zeroed();
            enc.segment_hdr.num_segments = 1; // Should skip segment header writing mostly

            put_segment_header(&mut enc);
            vp8_bit_writer_finish(&mut enc.bw);
            verify_true!(vp8_bit_writer_size(&enc.bw) > 0)?;
            vp8_bit_writer_wipe_out(&mut enc.bw);
        }
        Ok(())
    }

    #[gtest]
    fn test_put_filter_header_simple() -> Result<()> {
        unsafe {
            let mut bw: VP8BitWriter = std::mem::zeroed();
            verify_eq!(vp8_bit_writer_init(&mut bw, 100), 1)?;
            let mut hdr: VP8EncFilterHeader = std::mem::zeroed();
            hdr.simple = 1;
            hdr.level = 10;
            hdr.sharpness = 3;
            hdr.i4x4_lf_delta = 0;

            put_filter_header(&mut bw, &hdr);
            vp8_bit_writer_finish(&mut bw);
            verify_true!(vp8_bit_writer_size(&bw) > 0)?;
            vp8_bit_writer_wipe_out(&mut bw);
        }
        Ok(())
    }

    #[gtest]
    fn test_put_quant() -> Result<()> {
        unsafe {
            let mut bw: VP8BitWriter = std::mem::zeroed();
            verify_eq!(vp8_bit_writer_init(&mut bw, 100), 1)?;
            let mut enc: VP8Encoder = std::mem::zeroed();
            enc.bw = bw;
            enc.base_quant = 10;
            enc.dq_y1_dc = 1;
            enc.dq_y2_dc = 2;
            enc.dq_y2_ac = 3;
            enc.dq_uv_dc = 4;
            enc.dq_uv_ac = 5;

            put_quant(&mut enc);
            vp8_bit_writer_finish(&mut enc.bw);
            verify_true!(vp8_bit_writer_size(&enc.bw) > 0)?;
            vp8_bit_writer_wipe_out(&mut enc.bw);
        }
        Ok(())
    }

    #[gtest]
    fn test_emit_partitions_size() -> Result<()> {
        unsafe {
            let mut enc: VP8Encoder = std::mem::zeroed();
            let mut pic = create_writer();
            enc.pic = &mut pic;
            enc.num_parts = 2;
            verify_eq!(vp8_bit_writer_init(&mut enc.parts[0], 100), 1)?;
            // Simulate some content
            verify_eq!(
                crate::utils::vp8_bit_writer_append(&mut enc.parts[0], b"abc".as_ptr(), 3),
                1
            )?;

            let res = emit_partitions_size(&enc, &pic);
            verify_eq!(res, 1)?;
            let data = get_writer_data(&pic);
            // 3 bytes for size of part 0
            verify_eq!(data.len(), 3)?;
            let size = data[0] as u32 | (data[1] as u32) << 8 | (data[2] as u32) << 16;
            verify_eq!(size, 3)?; // "abc" is 3 bytes

            vp8_bit_writer_wipe_out(&mut enc.parts[0]);
            destroy_writer(&mut pic);
        }
        Ok(())
    }
}
