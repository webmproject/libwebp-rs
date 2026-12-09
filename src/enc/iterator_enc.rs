// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! VP8Iterator: block iterator

use crate::dsp::{BPS, WEBP_AARCH64, WEBP_MSAN};
use crate::enc::{
    webp_report_progress, DError, VP8EncIterator, VP8Encoder, VP8MBInfoSize, VP8Scan, U_OFF_ENC,
    V_OFF_ENC, YUV_SIZE_ENC, Y_OFF_ENC,
};
use crate::utils::webp_align;
use libc::{c_int, memcpy, memset, size_t};

//------------------------------------------------------------------------------
// VP8Iterator
//------------------------------------------------------------------------------

unsafe fn init_left(it: &mut VP8EncIterator) {
    unsafe {
        *it.y_left.offset(-1) = if it.y > 0 { 129 } else { 127 };
        *it.u_left.offset(-1) = *it.y_left.offset(-1);
        *it.v_left.offset(-1) = *it.y_left.offset(-1);
        memset(it.y_left.cast(), 129, 16);
        memset(it.u_left.cast(), 129, 8);
        memset(it.v_left.cast(), 129, 8);
        it.left_nz[8] = 0;
        if !it.top_derr.is_null() {
            memset(it.left_derr.as_mut_ptr().cast(), 0, size_of_val(&it.left_derr));
        }
    }
}

unsafe fn init_top(it: &mut VP8EncIterator) {
    unsafe {
        let enc = it.enc;
        let top_size = (*enc).mb_w as size_t * 16;
        memset((*enc).y_top.cast(), 127, 2 * top_size);
        memset((*enc).nz.cast(), 0, (*enc).mb_w as usize * size_of::<u32>());
        if !(*enc).top_derr.is_null() {
            memset((*enc).top_derr.cast(), 0, (*enc).mb_w as usize * size_of::<DError>());
        }
    }
}

/// reset iterator position to row 'y'
pub unsafe fn vp8_iterator_set_row(it: *mut VP8EncIterator, y: c_int) {
    unsafe {
        let enc = (*it).enc;
        (*it).x = 0;
        (*it).y = y;
        (*it).bw = &mut (*enc).parts[(y & ((*enc).num_parts - 1)) as usize];
        (*it).preds = (*enc).preds.offset(y as isize * 4 * (*enc).preds_w as isize);
        (*it).nz = (*enc).nz;
        (*it).mb = (*enc).mb_info.offset(y as isize * (*enc).mb_w as isize);
        (*it).y_top = (*enc).y_top;
        (*it).uv_top = (*enc).uv_top;
        init_left(&mut *it);
    }
}

/// restart a scan
fn vp8_iterator_reset(it: &mut VP8EncIterator) {
    let enc = it.enc;
    unsafe {
        vp8_iterator_set_row(it, 0);
        vp8_iterator_set_count_down(it, (*enc).mb_w * (*enc).mb_h); // default
        init_top(it);
        memset(it.bit_count.as_mut_ptr().cast(), 0, size_of_val(&it.bit_count));
    }
    it.do_trellis = 0;
}

/// set count down (=number of iterations to go)
pub unsafe fn vp8_iterator_set_count_down(it: *mut VP8EncIterator, count_down: c_int) {
    unsafe {
        (*it).count_down = count_down;
        (*it).count_down0 = count_down;
    }
}

/// return true if iteration is finished
pub unsafe fn vp8_iterator_is_done(it: *const VP8EncIterator) -> c_int {
    unsafe { ((*it).count_down <= 0) as c_int }
}

/// must be called first
pub unsafe fn vp8_iterator_init(enc: *mut VP8Encoder, it: *mut VP8EncIterator) {
    unsafe {
        (*it).enc = enc;
        (*it).yuv_in = webp_align::<u8>((*it).yuv_mem.as_mut_ptr());
        (*it).yuv_out = (*it).yuv_in.add(YUV_SIZE_ENC);
        (*it).yuv_out2 = (*it).yuv_out.add(YUV_SIZE_ENC);
        (*it).yuv_p = (*it).yuv_out2.add(YUV_SIZE_ENC);
        (*it).lf_stats = (*enc).lf_stats;
        (*it).percent0 = (*enc).percent;
        (*it).y_left = webp_align::<u8>((*it).yuv_left_mem.as_mut_ptr().add(1));
        (*it).u_left = (*it).y_left.add(16 + 16);
        (*it).v_left = (*it).u_left.add(16);
        (*it).top_derr = (*enc).top_derr;
        vp8_iterator_reset(&mut *it);
    }
}

/// Report progression based on macroblock rows. Return 0 for user-abort request.
pub unsafe fn vp8_iterator_progress(it: *const VP8EncIterator, delta: c_int) -> c_int {
    unsafe {
        let enc = (*it).enc;
        if delta != 0 && (*(*enc).pic).progress_hook.is_some() {
            let done = (*it).count_down0 - (*it).count_down;
            let percent = if (*it).count_down0 <= 0 {
                (*it).percent0
            } else {
                (*it).percent0 + delta * done / (*it).count_down0
            };
            return webp_report_progress((*enc).pic, percent, &mut (*enc).percent);
        }
        1
    }
}

//------------------------------------------------------------------------------
// Import the source samples into the cache. Takes care of replicating
// boundary pixels if necessary.

unsafe fn import_block(
    mut src: *const u8,
    src_stride: c_int,
    mut dst: *mut u8,
    w: c_int,
    h: c_int,
    size: c_int,
) {
    unsafe {
        for i in 0..h {
            memcpy(dst.cast(), src.cast(), w as usize);
            if w < size {
                memset(
                    dst.offset(w as isize).cast(),
                    *dst.offset(w as isize - 1) as c_int,
                    (size - w) as usize,
                );
            }
            dst = dst.offset(BPS as isize);
            src = src.offset(src_stride as isize);
        }
        for i in h..size {
            memcpy(dst.cast(), dst.offset(-(BPS as isize)).cast(), size as usize);
            dst = dst.offset(BPS as isize);
        }
    }
}

unsafe fn import_line(
    mut src: *const u8,
    src_stride: c_int,
    dst: *mut u8,
    len: c_int,
    total_len: c_int,
) {
    unsafe {
        for i in 0..len {
            *dst.offset(i as isize) = *src;
            src = src.offset(src_stride as isize);
        }
        for i in len..total_len {
            *dst.offset(i as isize) = *dst.offset(len as isize - 1);
        }
    }
}

/// Import uncompressed samples from source.
/// If tmp_32 is not NULL, import boundary samples too.
/// tmp_32 is a 32-bytes scratch buffer that must be aligned in memory.
pub unsafe fn vp8_iterator_import(it: *mut VP8EncIterator, tmp_32: *mut u8) {
    unsafe {
        let enc = (*it).enc;
        let x = (*it).x;
        let y = (*it).y;
        let pic = (*enc).pic;
        let ysrc = (*pic).y.offset((y as isize * (*pic).y_stride as isize + x as isize) * 16);
        let usrc = (*pic).u.offset((y as isize * (*pic).uv_stride as isize + x as isize) * 8);
        let vsrc = (*pic).v.offset((y as isize * (*pic).uv_stride as isize + x as isize) * 8);
        let w = ((*pic).width - x * 16).min(16);
        let h = ((*pic).height - y * 16).min(16);
        let uv_w = (w + 1) >> 1;
        let uv_h = (h + 1) >> 1;

        import_block(ysrc, (*pic).y_stride, (*it).yuv_in.add(Y_OFF_ENC), w, h, 16);
        import_block(usrc, (*pic).uv_stride, (*it).yuv_in.add(U_OFF_ENC), uv_w, uv_h, 8);
        import_block(vsrc, (*pic).uv_stride, (*it).yuv_in.add(V_OFF_ENC), uv_w, uv_h, 8);

        if tmp_32.is_null() {
            return;
        }

        // Import source (uncompressed) samples into boundary.
        if x == 0 {
            init_left(&mut *it);
        } else {
            if y == 0 {
                *(*it).y_left.offset(-1) = 127;
                *(*it).u_left.offset(-1) = 127;
                *(*it).v_left.offset(-1) = 127;
            } else {
                *(*it).y_left.offset(-1) = *ysrc.offset(-1 - (*pic).y_stride as isize);
                *(*it).u_left.offset(-1) = *usrc.offset(-1 - (*pic).uv_stride as isize);
                *(*it).v_left.offset(-1) = *vsrc.offset(-1 - (*pic).uv_stride as isize);
            }
            import_line(ysrc.offset(-1), (*pic).y_stride, (*it).y_left, h, 16);
            import_line(usrc.offset(-1), (*pic).uv_stride, (*it).u_left, uv_h, 8);
            import_line(vsrc.offset(-1), (*pic).uv_stride, (*it).v_left, uv_h, 8);
        }

        (*it).y_top = tmp_32.add(0);
        (*it).uv_top = tmp_32.add(16);
        if y == 0 {
            memset(tmp_32.cast(), 127, 32 * size_of::<u8>());
        } else {
            import_line(ysrc.offset(-(*pic).y_stride as isize), 1, tmp_32, w, 16);
            import_line(usrc.offset(-(*pic).uv_stride as isize), 1, tmp_32.add(16), uv_w, 8);
            import_line(vsrc.offset(-(*pic).uv_stride as isize), 1, tmp_32.add(16 + 8), uv_w, 8);
        }
    }
}

//------------------------------------------------------------------------------
// Copy back the compressed samples into user space if requested.

fn export_block(mut src: *const u8, mut dst: *mut u8, dst_stride: c_int, w: c_int, mut h: c_int) {
    while h > 0 {
        h -= 1;
        unsafe {
            memcpy(dst.cast(), src.cast(), w as usize);
            dst = dst.offset(dst_stride as isize);
            src = src.offset(BPS as isize);
        }
    }
}

/// export decimated samples
pub unsafe fn vp8_iterator_export(it: *const VP8EncIterator) {
    unsafe {
        let enc = (*it).enc;
        if (*(*enc).config).show_compressed != 0 {
            let x = (*it).x;
            let y = (*it).y;
            let ysrc = (*it).yuv_out.add(Y_OFF_ENC);
            let usrc = (*it).yuv_out.add(U_OFF_ENC);
            let vsrc = (*it).yuv_out.add(V_OFF_ENC);
            let pic = (*enc).pic;
            let ydst = (*pic).y.offset((y as isize * (*pic).y_stride as isize + x as isize) * 16);
            let udst = (*pic).u.offset((y as isize * (*pic).uv_stride as isize + x as isize) * 8);
            let vdst = (*pic).v.offset((y as isize * (*pic).uv_stride as isize + x as isize) * 8);
            let mut w = ((*pic).width - x * 16);
            let mut h = ((*pic).height - y * 16);

            if w > 16 {
                w = 16;
            }
            if h > 16 {
                h = 16;
            }

            // Luma plane
            export_block(ysrc, ydst, (*pic).y_stride, w, h);

            {
                // U/V planes
                let uv_w = (w + 1) >> 1;
                let uv_h = (h + 1) >> 1;
                export_block(usrc, udst, (*pic).uv_stride, uv_w, uv_h);
                export_block(vsrc, vdst, (*pic).uv_stride, uv_w, uv_h);
            }
        }
    }
}

//------------------------------------------------------------------------------
// Non-zero contexts setup/teardown

// Nz bits:
//  0  1  2  3  Y
//  4  5  6  7
//  8  9 10 11
// 12 13 14 15
// 16 17        U
// 18 19
// 20 21        V
// 22 23
// 24           DC-intra16

/// Convert packed context to byte array
#[inline(always)]
fn bit(nz: u32, n: u32) -> c_int {
    ((nz & (1 << n)) != 0) as c_int
}

/// Non-zero context setup: imports the non-zero context into byte arrays.
pub unsafe fn vp8_iterator_nz_to_bytes(it: *mut VP8EncIterator) {
    let tnz = unsafe { *(*it).nz };
    let lnz = unsafe { *(*it).nz.offset(-1) };
    let top_nz = unsafe { &mut (*it).top_nz };
    let left_nz = unsafe { &mut (*it).left_nz };

    // Top-Y
    top_nz[0] = bit(tnz, 12);
    top_nz[1] = bit(tnz, 13);
    top_nz[2] = bit(tnz, 14);
    top_nz[3] = bit(tnz, 15);
    // Top-U
    top_nz[4] = bit(tnz, 18);
    top_nz[5] = bit(tnz, 19);
    // Top-V
    top_nz[6] = bit(tnz, 22);
    top_nz[7] = bit(tnz, 23);
    // DC
    top_nz[8] = bit(tnz, 24);

    // left-Y
    left_nz[0] = bit(lnz, 3);
    left_nz[1] = bit(lnz, 7);
    left_nz[2] = bit(lnz, 11);
    left_nz[3] = bit(lnz, 15);
    // left-U
    left_nz[4] = bit(lnz, 17);
    left_nz[5] = bit(lnz, 19);
    // left-V
    left_nz[6] = bit(lnz, 21);
    left_nz[7] = bit(lnz, 23);
    // left-DC is special, iterated separately
}

/// Non-zero context teardown: exports byte arrays back to the packed non-zero context.
pub unsafe fn vp8_iterator_bytes_to_nz(it: *mut VP8EncIterator) {
    let mut nz = 0;
    let top_nz = unsafe { &(*it).top_nz };
    let left_nz = unsafe { &(*it).left_nz };
    // top
    nz |= (top_nz[0] << 12) | (top_nz[1] << 13);
    nz |= (top_nz[2] << 14) | (top_nz[3] << 15);
    nz |= (top_nz[4] << 18) | (top_nz[5] << 19);
    nz |= (top_nz[6] << 22) | (top_nz[7] << 23);
    nz |= (top_nz[8] << 24); // we propagate the _top_ bit, esp. for intra4
                             // left. left_nz[3], [5] and [7] are already set, as top_nz[3], [5],
                             // [7].
    nz |= (left_nz[0] << 3) | (left_nz[1] << 7);
    nz |= (left_nz[2] << 11);
    nz |= (left_nz[4] << 17) | (left_nz[6] << 21);

    unsafe {
        *(*it).nz = nz as u32;
    }
}

//------------------------------------------------------------------------------
// Advance to the next position, doing the bookkeeping.

/// save the 'yuv_out' boundary values to 'top'/'left' arrays for next
/// iterations.
pub unsafe fn vp8_iterator_save_boundary(it: *mut VP8EncIterator) {
    unsafe {
        let enc = (*it).enc;
        let x = (*it).x;
        let y = (*it).y;
        let ysrc = (*it).yuv_out.add(Y_OFF_ENC);
        let uvsrc = (*it).yuv_out.add(U_OFF_ENC);
        if x < (*enc).mb_w - 1 {
            // left
            for i in 0..16 {
                *(*it).y_left.add(i) = *ysrc.add(15 + i * BPS as usize);
            }
            for i in 0..8 {
                *(*it).u_left.add(i) = *uvsrc.add(7 + i * BPS as usize);
                *(*it).v_left.add(i) = *uvsrc.add(15 + i * BPS as usize);
            }
            // top-left (before 'top'!)
            *(*it).y_left.offset(-1) = *(*it).y_top.add(15);
            *(*it).u_left.offset(-1) = *(*it).uv_top.add(0 + 7);
            *(*it).v_left.offset(-1) = *(*it).uv_top.add(8 + 7);
        }
        if y < (*enc).mb_h - 1 {
            // top
            memcpy((*it).y_top.cast(), ysrc.add(15 * BPS as usize).cast(), 16);
            memcpy((*it).uv_top.cast(), uvsrc.add(7 * BPS as usize).cast(), 8 + 8);
        }
    }
}

/// go to next macroblock. Returns false if not finished.
pub unsafe fn vp8_iterator_next(it: *mut VP8EncIterator) -> c_int {
    unsafe {
        (*it).x += 1;
        if (*it).x == (*(*it).enc).mb_w {
            (*it).y += 1;
            vp8_iterator_set_row(it, (*it).y);
        } else {
            (*it).preds = (*it).preds.add(4);
            (*it).mb = (*it).mb.add(1);
            (*it).nz = (*it).nz.add(1);
            (*it).y_top = (*it).y_top.add(16);
            (*it).uv_top = (*it).uv_top.add(16);
        }
        (*it).count_down -= 1;
        (0 < (*it).count_down) as c_int
    }
}

//------------------------------------------------------------------------------
// Helper function to set mode properties

/// Helper function to set mode properties
pub unsafe fn vp8_set_intra16_mode(it: *const VP8EncIterator, mode: c_int) {
    unsafe {
        let mut preds = (*it).preds;
        for _ in 0..4 {
            memset(preds.cast(), mode, 4);
            preds = preds.offset((*(*it).enc).preds_w as isize);
        }
        (*(*it).mb).set_type(1);
    }
}

/// Helper function to set mode properties
pub unsafe fn vp8_set_intra4_mode(it: *const VP8EncIterator, mut modes: *const u8) {
    unsafe {
        let mut preds = (*it).preds;
        for _ in (1..=4).rev() {
            memcpy(preds.cast(), modes.cast(), 4 * size_of::<u8>());
            preds = preds.offset((*(*it).enc).preds_w as isize);
            modes = modes.add(4);
        }
        (*(*it).mb).set_type(0);
    }
}

/// Helper function to set mode properties
pub unsafe fn vp8_set_intra_uv_mode(it: *const VP8EncIterator, mode: c_int) {
    unsafe {
        (*(*it).mb).set_uv_mode(mode as VP8MBInfoSize);
    }
}

/// Helper function to set mode properties
pub unsafe fn vp8_set_skip(it: *const VP8EncIterator, skip: c_int) {
    unsafe {
        (*(*it).mb).set_skip(skip as VP8MBInfoSize);
    }
}

/// Helper function to set mode properties
pub unsafe fn vp8_set_segment(it: *const VP8EncIterator, segment: c_int) {
    unsafe {
        (*(*it).mb).set_segment(segment as VP8MBInfoSize);
    }
}

//------------------------------------------------------------------------------
// Intra4x4 sub-blocks iteration
//
//  We store and update the boundary samples into an array of 37 pixels. They
//  are updated as we iterate and reconstructs each intra4x4 blocks in turn.
//  The position of the samples has the following snake pattern:
//
// 16|17 18 19 20|21 22 23 24|25 26 27 28|29 30 31 32|33 34 35 36  <- Top-right
// --+-----------+-----------+-----------+-----------+
// 15|         19|         23|         27|         31|
// 14|         18|         22|         26|         30|
// 13|         17|         21|         25|         29|
// 12|13 14 15 16|17 18 19 20|21 22 23 24|25 26 27 28|
// --+-----------+-----------+-----------+-----------+
// 11|         15|         19|         23|         27|
// 10|         14|         18|         22|         26|
//  9|         13|         17|         21|         25|
//  8| 9 10 11 12|13 14 15 16|17 18 19 20|21 22 23 24|
// --+-----------+-----------+-----------+-----------+
//  7|         11|         15|         19|         23|
//  6|         10|         14|         18|         22|
//  5|          9|         13|         17|         21|
//  4| 5  6  7  8| 9 10 11 12|13 14 15 16|17 18 19 20|
// --+-----------+-----------+-----------+-----------+
//  3|          7|         11|         15|         19|
//  2|          6|         10|         14|         18|
//  1|          5|          9|         13|         17|
//  0| 1  2  3  4| 5  6  7  8| 9 10 11 12|13 14 15 16|
// --+-----------+-----------+-----------+-----------+

/// Array to record the position of the top sample to pass to the prediction
/// functions in dsp.c.
const VP8_TOP_LEFT_I4: [u8; 16] = [
    17, 21, 25, 29, //
    13, 17, 21, 25, //
    9, 13, 17, 21, //
    5, 9, 13, 17, //
];

/// Intra4x4 iterations
pub unsafe fn vp8_iterator_start_i4(it: *mut VP8EncIterator) {
    unsafe {
        let enc = (*it).enc;

        (*it).i4 = 0; // first 4x4 sub-block
        (*it).i4_top = (*it).i4_boundary.as_mut_ptr().add(VP8_TOP_LEFT_I4[0] as usize);

        // Import the boundary samples
        for i in 0..17 {
            // left
            (*it).i4_boundary[i] = *(*it).y_left.offset(15 - i as isize);
        }
        for i in 0..16 {
            // top
            (*it).i4_boundary[17 + i] = *(*it).y_top.add(i);
        }
        // top-right samples have a special case on the far right of the picture
        if (*it).x < (*enc).mb_w - 1 {
            for i in 16..(16 + 4) {
                (*it).i4_boundary[17 + i] = *(*it).y_top.add(i);
            }
        } else {
            // else, replicate the last valid pixel four times
            for i in 16..(16 + 4) {
                (*it).i4_boundary[17 + i] = (*it).i4_boundary[17 + 15];
            }
        }
        if WEBP_AARCH64 && BPS == 32 && WEBP_MSAN {
            // Intra4Preds_NEON() reads 3 uninitialized bytes from 'i4_boundary' when top
            // is positioned at offset 29 (vp8_top_left_i4[3]). The values are not used
            // meaningfully, but due to limitations in MemorySanitizer related to
            // modeling of tbl instructions, a warning will be issued. This can be
            // removed if MSan is updated to support the instructions. See
            // https://issues.webmproject.org/372109644.
            memset(
                (*it).i4_boundary.as_mut_ptr().add(size_of_val(&(*it).i4_boundary) - 3).cast(),
                0xaa,
                3,
            );
        }
        vp8_iterator_nz_to_bytes(it); // import the non-zero context
    }
}

/// returns true if not done.
pub unsafe fn vp8_iterator_rotate_i4(it: *mut VP8EncIterator, yuv_out: *const u8) -> c_int {
    unsafe {
        let blk = yuv_out.add(VP8Scan[(*it).i4 as usize] as usize);
        let top = (*it).i4_top;

        // Update the cache with 7 fresh samples
        for i in 0..=3 {
            *top.offset(-4 + i) = *blk.offset(i + 3 * BPS as isize); // store future top samples
        }
        if ((*it).i4 & 3) != 3 {
            // if not on the right sub-blocks #3, #7, #11, #15
            for i in 0..=2 {
                // store future left samples
                *top.add(i) = *blk.add(3 + (2 - i) * BPS as usize);
            }
        } else {
            // else replicate top-right samples, as says the specs.
            for i in 0..=3 {
                *top.add(i) = *top.add(i + 4);
            }
        }
        // move pointers to next sub-block
        (*it).i4 += 1;
        if (*it).i4 == 16 {
            // we're done
            return 0;
        }

        (*it).i4_top =
            (*it).i4_boundary.as_mut_ptr().add(VP8_TOP_LEFT_I4[(*it).i4 as usize] as usize);
        1
    }
}

//------------------------------------------------------------------------------
