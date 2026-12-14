// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Alpha-plane decompression.

use crate::dec::alphai_dec::{get_alpha_window_row_offset, ALPHDecoder};
use crate::dec::vp8_dec::{vp8_init_io, VP8Io};
use crate::dec::vp8_dec_impl::vp8_set_error;
use crate::dec::vp8i_dec::VP8Decoder;
use crate::dec::vp8l_dec::{
    vp8l_decode_alpha_header, vp8l_decode_alpha_image_stream, vp8l_get_window_rows,
    vp8l_shift_window_buffer, VP8LDelete,
};
use crate::dsp::{VP8FiltersInit, WebPFilterType, WebPUnfilters};
use crate::utils::{webp_dequantize_levels, WebPSafeCalloc, WebPSafeFree};
use crate::webp::decode::VP8StatusCode;
use crate::webp::format_constants::{
    ALPHA_HEADER_LEN, ALPHA_LOSSLESS_COMPRESSION, ALPHA_NO_COMPRESSION, ALPHA_PREPROCESSED_LEVELS,
};
use libc::{c_int, c_void, ptrdiff_t, size_t};
use std::ptr;

//------------------------------------------------------------------------------
// ALPHDecoder object.

/// Allocates a new alpha decoder instance.
///
/// # Safety-usable invariant
///
/// Returns either null (on allocation failure) or a non-null, exclusively owned pointer to a
/// zero-initialized `ALPHDecoder` (with `vp8l_dec` null) allocated via `WebPSafeCalloc`
/// (compatible with `WebPSafeFree`), properly aligned and dereferenceable for reads and writes of
/// `size_of::<ALPHDecoder>()` bytes within a single live allocation.
#[must_use]
fn alph_new() -> *mut ALPHDecoder {
    WebPSafeCalloc(1, std::mem::size_of::<ALPHDecoder>()) as *mut ALPHDecoder
}

/// Clears and deallocates an alpha decoder instance.
///
/// # Safety
///
/// The caller must ensure that `dec` is either null (in which case this is a no-op) or:
/// - Properly aligned for `ALPHDecoder` and dereferenceable for reads and writes of
///   `size_of::<ALPHDecoder>()` bytes within a single live allocation.
/// - Allocated via `WebPSafeMalloc` or `WebPSafeCalloc` (compatible with `WebPSafeFree`), not
///   previously freed, and never accessed or freed again after this call.
/// - Exclusively owned for the duration of this call (no other references or aliases).
/// - Has an initialized `vp8l_dec` field that is either null or a live, exclusively owned
///   `VP8LDecoder` satisfying `VP8LDelete`'s safety preconditions.
unsafe fn alph_delete(dec: *mut ALPHDecoder) {
    if !dec.is_null() {
        // SAFETY: By `# Safety`, non-null `dec` is aligned, dereferenceable for reads of
        // `size_of::<ALPHDecoder>()` bytes, and exclusively owned with `vp8l_dec` initialized.
        let vp8l_dec = unsafe { (*dec).vp8l_dec };
        // SAFETY: By `# Safety`, `vp8l_dec` is either null or a live, exclusively owned
        // `VP8LDecoder` satisfying `VP8LDelete`'s preconditions.
        unsafe { VP8LDelete(vp8l_dec) };
        // SAFETY: By `# Safety`, `dec` is still live, aligned, and valid for exclusive writes
        // of `size_of::<ALPHDecoder>()` bytes before `WebPSafeFree`.
        unsafe { (*dec).vp8l_dec = ptr::null_mut() };
    }
    WebPSafeFree(dec as *mut c_void);
}

//------------------------------------------------------------------------------
// Decoding.

/// Initialize alpha decoding by parsing the alpha header and decoding the image
/// header for alpha data stored using lossless compression.
/// Returns VP8_STATUS_OK on success, the reason for the failure otherwise
/// (data too short, invalid compression method or filter, error in the
/// lossless header data, etc.).
///
/// # Safety-usable invariant
///
/// Preserves the `WebPSafeCalloc` allocation and ownership of `dec`. Assuming `(*dec).vp8l_dec`
/// already satisfies the null-or-valid `VP8LDelete` invariant on entry (for example from
/// `alph_new`), preserves that invariant across all paths (early-return and
/// `ALPHA_NO_COMPRESSION` paths leave `(*dec).vp8l_dec` untouched).
#[must_use]
fn alph_init(
    dec: *mut ALPHDecoder,
    data: *const u8,
    data_size: size_t,
    src_io: *const VP8Io,
    output: *mut u8,
) -> VP8StatusCode {
    debug_assert!(!data.is_null() && !output.is_null() && !src_io.is_null());

    unsafe {
        VP8FiltersInit();
        (*dec).output = output;
        (*dec).width = (*src_io).width;
        (*dec).height = (*src_io).height;
    }
    debug_assert!(unsafe { (*dec).width > 0 && (*dec).height > 0 });
    if data_size <= ALPHA_HEADER_LEN {
        return VP8StatusCode::Vp8StatusBitstreamError;
    }

    let rsrv = unsafe {
        (*dec).method = ((*data.add(0) >> 0) & 0x03) as c_int;
        let filter_val = ((*data.add(0) >> 2) & 0x03) as u32;
        if filter_val >= WebPFilterType::Last as u32 {
            return VP8StatusCode::Vp8StatusBitstreamError;
        }
        (*dec).filter = std::mem::transmute(filter_val);
        (*dec).pre_processing = ((*data.add(0) >> 4) & 0x03) as c_int;
        ((*data.add(0) >> 6) & 0x03) as c_int
    };
    if unsafe {
        (*dec).method < ALPHA_NO_COMPRESSION
            || (*dec).method > ALPHA_LOSSLESS_COMPRESSION
            || (*dec).pre_processing > ALPHA_PREPROCESSED_LEVELS
            || rsrv != 0
    } {
        return VP8StatusCode::Vp8StatusBitstreamError;
    }

    // Copy the necessary parameters from src_io to io
    // SAFETY: dec is non-null and valid for the duration of this call.
    let io = unsafe { &mut (*dec).io };
    if vp8_init_io(io) == 0 {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }
    unsafe {
        // Don't plug the I/O functions: they expect a WebPDecParams* opaque.
        io.opaque = dec as *mut c_void;
        io.width = (*src_io).width;
        io.height = (*src_io).height;

        io.use_cropping = (*src_io).use_cropping;
        io.crop_left = (*src_io).crop_left;
        io.crop_right = (*src_io).crop_right;
        io.crop_top = (*src_io).crop_top;
        io.crop_bottom = (*src_io).crop_bottom;
    }
    // No need to copy the scaling parameters.

    let alpha_data_size = data_size - ALPHA_HEADER_LEN;
    if unsafe { (*dec).method == ALPHA_NO_COMPRESSION } {
        let alpha_decoded_size = unsafe { (*dec).width as size_t * (*dec).height as size_t };
        if alpha_data_size >= alpha_decoded_size {
            VP8StatusCode::Vp8StatusOk
        } else {
            VP8StatusCode::Vp8StatusBitstreamError
        }
    } else {
        let alpha_data = unsafe { data.add(ALPHA_HEADER_LEN as usize) };
        debug_assert!(unsafe { (*dec).method == ALPHA_LOSSLESS_COMPRESSION });
        unsafe { vp8l_decode_alpha_header(dec, alpha_data, alpha_data_size) }
    }
}

/// Returns the number of alpha rows to allocate in dec->alpha_plane (either a
/// sliding window or io->crop_bottom rows if alpha dithering is active).
pub unsafe fn webp_get_alpha_window_rows(dec: *const VP8Decoder, io: *const VP8Io) -> c_int {
    let width = unsafe { (*io).width };
    // Alpha rows are always decoded starting from row 0 (for spatial filtering
    // and lossless stream dependencies) and decoding stops at io->crop_bottom
    // (which equals io->height when cropping is not used).
    let height = unsafe { (*io).crop_bottom };
    if unsafe { (*dec).alpha_data.is_null() } {
        return 0;
    }
    // For each non-last macroblock row (16 pixel rows), FinishRow() in
    // frame_dec.c holds back up to 8 bottom pixel rows (kFilterExtraRows[] for
    // complex filtering) until the next macroblock row is decoded. On the last
    // macroblock row, no bottom rows are held back, so FinishRow() requests the 8
    // pixel rows held back from the previous macroblock row plus all 16 pixel
    // rows of the last macroblock row (24 pixel rows total), while retaining 1
    // preceding row (row - 1) for spatial unfiltering and fancy upsampling.
    if unsafe { (*dec).alpha_dithering > 0 } {
        height
    } else {
        vp8l_get_window_rows(width, height, /* max_history_rows= */ 25)
    }
}

/// Shifts the sliding output window forward if needed to fit rows up to
/// last_row.
pub unsafe fn webp_shift_alpha_window(
    alph_dec: *mut ALPHDecoder,
    current_end_row: c_int,
    last_row: c_int,
) {
    let width = unsafe { (*alph_dec).width };
    let mut min_keep_row = unsafe { (*alph_dec).min_needed_row };
    if unsafe { last_row - (*alph_dec).output_start_row <= (*alph_dec).num_output_rows } {
        return;
    }
    if unsafe { !(*alph_dec).prev_line.is_null() } {
        let prev_row = unsafe {
            (*alph_dec).output_start_row
                + ((*alph_dec).prev_line.offset_from((*alph_dec).output) / width as isize) as c_int
        };
        if prev_row < min_keep_row {
            min_keep_row = prev_row;
        }
    }
    if unsafe { min_keep_row - (*alph_dec).output_start_row >= (*alph_dec).num_output_rows } {
        unsafe { (*alph_dec).output_start_row = min_keep_row };
        return;
    }
    let shift_pixels = unsafe {
        let offset = get_alpha_window_row_offset(&*alph_dec, current_end_row);
        vp8l_shift_window_buffer(
            (*alph_dec).output as *mut c_void,
            width,
            std::mem::size_of::<u8>(),
            min_keep_row,
            offset,
            &mut (*alph_dec).output_start_row,
        )
    };
    if shift_pixels > 0 && unsafe { !(*alph_dec).prev_line.is_null() } {
        unsafe { (*alph_dec).prev_line = (*alph_dec).prev_line.offset(-shift_pixels) };
    }
}

/// Decodes, unfilters and dequantizes *at least* 'num_rows' rows of alpha
/// starting from row number 'row'. It assumes that rows up to (row - 1) have
/// already been decoded.
/// Returns false in case of bitstream error.
#[must_use]
fn alph_decode(dec: *mut VP8Decoder, row: c_int, num_rows: c_int) -> c_int {
    let alph_dec = unsafe { (*dec).alph_dec };
    let width = unsafe { (*alph_dec).width };
    let height = unsafe { (*alph_dec).io.crop_bottom };
    // Fancy chroma upsampling looks 1 row back into alpha (GetAlphaSourceRow).
    unsafe { (*alph_dec).min_needed_row = if row > 0 { row - 1 } else { 0 } };
    if unsafe { (*alph_dec).method == ALPHA_NO_COMPRESSION } {
        let mut prev_line;
        let mut deltas = unsafe {
            (*dec)
                .alpha_data
                .add(ALPHA_HEADER_LEN as usize)
                .offset(row as ptrdiff_t * width as ptrdiff_t)
        };
        let mut dst;
        unsafe {
            webp_shift_alpha_window(alph_dec, row, row + num_rows);
            prev_line = (*alph_dec).prev_line;
            dst = (*dec).alpha_plane.offset(get_alpha_window_row_offset(&*alph_dec, row));
        }
        debug_assert!(unsafe { deltas <= (*dec).alpha_data.add((*dec).alpha_data_size as usize) });
        debug_assert!(unsafe { WebPUnfilters[(*alph_dec).filter as usize].is_some() });
        unsafe {
            let unfilter =
                WebPUnfilters[(*alph_dec).filter as usize].expect("WEBP Unfilter not found");
            for _ in 0..num_rows {
                unfilter(prev_line, deltas, dst, width);
                prev_line = dst;
                dst = dst.add(width as usize);
                deltas = deltas.add(width as usize);
            }
            (*alph_dec).prev_line = prev_line;
        }
    } else {
        // alph_dec->method == ALPHA_LOSSLESS_COMPRESSION
        debug_assert!(unsafe { !(*alph_dec).vp8l_dec.is_null() });
        if unsafe { vp8l_decode_alpha_image_stream(alph_dec, row + num_rows) } == 0 {
            // SUSPENDED means truncated, but the ALPH chunk is whole by now.
            let status = unsafe { (*(*alph_dec).vp8l_dec).status };
            return unsafe {
                vp8_set_error(
                    dec,
                    if status == VP8StatusCode::Vp8StatusSuspended {
                        VP8StatusCode::Vp8StatusBitstreamError
                    } else {
                        status
                    },
                    c"Could not decode alpha data.".as_ptr(),
                )
            };
        }
    }

    if row + num_rows >= height {
        unsafe { (*dec).is_alpha_decoded = true };
    }
    1
}

/// Deallocate memory associated to dec->alpha_plane decoding
///
/// # Safety
///
/// The caller must ensure that:
/// - `dec` is non-null, properly aligned for `VP8Decoder`, dereferenceable for exclusive reads
///   and writes of `size_of::<VP8Decoder>()` bytes within a single live allocation for the
///   duration of this call, and has an initialized `alph_dec` field.
/// - `(*dec).alph_dec` satisfies `alph_delete`'s safety preconditions: it is either null, or a
///   non-null, properly aligned pointer dereferenceable for reads and writes of
///   `size_of::<ALPHDecoder>()` bytes within a single live allocation from `WebPSafeMalloc` or
///   `WebPSafeCalloc` (compatible with `WebPSafeFree`), not previously freed, exclusively owned
///   with no other aliases, and with `vp8l_dec` initialized to either null or a live, exclusively
///   owned `VP8LDecoder` satisfying `VP8LDelete`'s safety preconditions.
pub unsafe fn webp_deallocate_alpha_memory(dec: *mut VP8Decoder) {
    debug_assert!(!dec.is_null());
    // SAFETY: By `# Safety`, `dec` is non-null, aligned, and valid for exclusive reads and writes
    // of `size_of::<VP8Decoder>()` bytes, and `(*dec).alph_dec` satisfies all `alph_delete`
    // preconditions (either null, or aligned and dereferenceable for `size_of::<ALPHDecoder>()`
    // bytes within a single live, unfreed, exclusively owned `WebPSafeMalloc`/`WebPSafeCalloc`
    // allocation whose `vp8l_dec` is null or a live, exclusively owned `VP8LDecoder` valid for
    // `VP8LDelete`). Clearing `(*dec).alph_dec` to null immediately after `alph_delete` preserves
    // the invariant and prevents subsequent double-free or use-after-free.
    unsafe {
        (*dec).alpha_plane = ptr::null_mut();
        alph_delete((*dec).alph_dec);
        (*dec).alph_dec = ptr::null_mut();
    }
}

//------------------------------------------------------------------------------
// Main entry point.

/// Decompresses alpha rows `[row, row + num_rows)` and returns a pointer to row `row` in
/// `(*dec).alpha_plane`, or null on error or invalid range.
///
/// # Safety
///
/// The caller must ensure that:
/// - `dec` is non-null, properly aligned for `VP8Decoder`, and dereferenceable for exclusive
///   reads and writes of `size_of::<VP8Decoder>()` bytes within a single live allocation for the
///   duration of this call, with its alpha fields initialized.
/// - `io` is non-null, properly aligned for `VP8Io`, and valid for reads of `size_of::<VP8Io>()`
///   bytes for the duration of this call.
/// - If `(*dec).is_alpha_decoded` is false, `(*dec).alph_dec` is either null (on the initial
///   call) or a non-null `ALPHDecoder` carried over from an earlier call that satisfies all
///   `alph_delete` preconditions (aligned, dereferenceable for `size_of::<ALPHDecoder>()` bytes
///   within a single live, unfreed, exclusively owned `WebPSafeCalloc` allocation, with
///   `vp8l_dec` either null or a live, exclusively owned `VP8LDecoder` valid for `VP8LDelete`),
///   and `(*dec).alpha_data` / `(*dec).alpha_plane` are valid for the configured dimensions.
#[must_use]
pub unsafe fn vp8_decompress_alpha_rows(
    dec: *mut VP8Decoder,
    io: *const VP8Io,
    row: c_int,
    mut num_rows: c_int,
) -> *const u8 {
    #[inline(always)]
    fn goto_error(dec: *mut VP8Decoder) -> *const u8 {
        unsafe { webp_deallocate_alpha_memory(dec) };
        ptr::null()
    }

    let width = unsafe { (*io).width };
    let height = unsafe { (*io).crop_bottom };
    let mut start_row: c_int = 0;

    debug_assert!(!dec.is_null() && !io.is_null());

    if row < 0 || num_rows <= 0 || row + num_rows > height {
        return ptr::null();
    }

    if !unsafe { (*dec).is_alpha_decoded } {
        if unsafe { (*dec).alph_dec.is_null() } {
            // Initialize decoder.
            debug_assert!(unsafe { !(*dec).alpha_plane.is_null() });
            unsafe { (*dec).alph_dec = alph_new() };
            if unsafe { (*dec).alph_dec.is_null() } {
                unsafe {
                    vp8_set_error(
                        dec,
                        VP8StatusCode::Vp8StatusOutOfMemory,
                        c"Alpha decoder initialization failed.".as_ptr(),
                    )
                };
                return ptr::null();
            }
            unsafe { (*(*dec).alph_dec).num_output_rows = webp_get_alpha_window_rows(dec, io) };
            {
                let status = unsafe {
                    alph_init(
                        (*dec).alph_dec,
                        (*dec).alpha_data,
                        (*dec).alpha_data_size,
                        io,
                        (*dec).alpha_plane,
                    )
                };
                if status != VP8StatusCode::Vp8StatusOk {
                    unsafe {
                        vp8_set_error(dec, status, c"Alpha decoder initialization failed.".as_ptr())
                    };
                    return goto_error(dec);
                }
            }
            if unsafe { (*dec).alpha_dithering > 0 } {
                num_rows = height - row; // decode everything in one pass
            }
        }

        debug_assert!(unsafe { !(*dec).alph_dec.is_null() });
        debug_assert!(row + num_rows <= height);
        if alph_decode(dec, row, num_rows) == 0 {
            return goto_error(dec);
        }
        start_row = unsafe { (*(*dec).alph_dec).output_start_row };

        // finished?
        if unsafe { (*dec).is_alpha_decoded } {
            // SAFETY:
            // - By `# Safety`, `dec` is non-null, aligned, and valid for exclusive reads and
            //   writes of `size_of::<VP8Decoder>()` bytes.
            // - `(*dec).alph_dec` is either freshly allocated by `alph_new` and initialized by
            //   `alph_init` in this call (see their `# Safety-usable invariant`s) or carried over
            //   from an earlier call per `# Safety`, and remains live after `alph_decode`
            //   succeeds.
            // - In both paths, `(*dec).alph_dec` satisfies all `alph_delete` preconditions
            //   (aligned, dereferenceable for `size_of::<ALPHDecoder>()` bytes within a single
            //   live, unfreed, exclusively owned `WebPSafeCalloc` allocation, with `vp8l_dec`
            //   null or a live, exclusively owned `VP8LDecoder` valid for `VP8LDelete`).
            // - Clearing `(*dec).alph_dec` to null immediately after `alph_delete` prevents
            //   double-free or use-after-free.
            unsafe {
                alph_delete((*dec).alph_dec);
                (*dec).alph_dec = ptr::null_mut();
            }
            if unsafe { (*dec).alpha_dithering > 0 } {
                let alpha = unsafe {
                    (*dec)
                        .alpha_plane
                        .offset((*io).crop_top as ptrdiff_t * width as ptrdiff_t)
                        .offset((*io).crop_left as ptrdiff_t)
                };
                if unsafe {
                    webp_dequantize_levels(
                        alpha,
                        (*io).crop_right - (*io).crop_left,
                        (*io).crop_bottom - (*io).crop_top,
                        width,
                        (*dec).alpha_dithering,
                    )
                } == 0
                {
                    // Dimensions and strength are checked upstream: only the scratch
                    // buffer can fail.
                    unsafe {
                        vp8_set_error(
                            dec,
                            VP8StatusCode::Vp8StatusOutOfMemory,
                            c"no memory for alpha dithering.".as_ptr(),
                        )
                    };
                    return goto_error(dec);
                }
            }
        }
    }

    // Return a pointer to the current decoded row.
    unsafe { (*dec).alpha_plane.offset((row - start_row) as ptrdiff_t * width as ptrdiff_t) }
}

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {

    use crate::dec::alphai_dec::ALPHDecoder;
    use crate::dec::vp8_dec::VP8Io;
    use crate::dec::vp8_dec_impl::vp8_init_io_internal;
    use crate::dec::vp8i_dec::VP8Decoder;
    use crate::dec::{vp8_decompress_alpha_rows, webp_deallocate_alpha_memory};
    use crate::utils::{WebPSafeCalloc, WebPSafeFree, WebPSafeMalloc};
    use crate::webp::decode::WEBP_DECODER_ABI_VERSION;
    use crate::webp::format_constants::{ALPHA_HEADER_LEN, ALPHA_PREPROCESSED_LEVELS};
    use googletest::prelude::*;
    use libc::{c_int, c_void, memset};
    use std::ops::{Deref, DerefMut};
    use std::ptr;
    use std::slice;

    struct TestDecoder(*mut VP8Decoder);

    impl TestDecoder {
        fn new() -> Self {
            let dec = WebPSafeMalloc(1, std::mem::size_of::<VP8Decoder>()) as *mut VP8Decoder;
            if dec.is_null() {
                panic!("Failed to allocate VP8Decoder");
            }
            unsafe {
                memset(dec as *mut c_void, 0, std::mem::size_of::<VP8Decoder>());
            }
            TestDecoder(dec)
        }
    }

    impl Drop for TestDecoder {
        fn drop(&mut self) {
            WebPSafeFree(self.0 as *mut c_void);
        }
    }

    impl Deref for TestDecoder {
        type Target = *mut VP8Decoder;
        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }

    impl DerefMut for TestDecoder {
        fn deref_mut(&mut self) -> &mut Self::Target {
            &mut self.0
        }
    }

    #[gtest]
    fn test_deallocate_alpha_memory() -> Result<()> {
        let mut dec = TestDecoder::new();

        unsafe {
            (**dec).alph_dec =
                WebPSafeCalloc(1, std::mem::size_of::<ALPHDecoder>()) as *mut ALPHDecoder;
            verify_false!((**dec).alph_dec.is_null())
                .with_failure_message(|| "alph_dec allocation failed".to_string())?;

            let mut alpha_plane_buf = [0u8; 100];
            (**dec).alpha_plane = alpha_plane_buf.as_mut_ptr();

            webp_deallocate_alpha_memory(*dec);

            verify_true!((**dec).alpha_plane.is_null())?;
            verify_true!((**dec).alph_dec.is_null())?;
        }
        Ok(())
    }

    #[gtest]
    fn test_decompress_alpha_rows_invalid_params() -> Result<()> {
        let mut dec = TestDecoder::new();

        let mut io: VP8Io = unsafe { std::mem::MaybeUninit::zeroed().assume_init() };
        unsafe {
            verify_eq!(vp8_init_io_internal(&mut io, WEBP_DECODER_ABI_VERSION), 1)?;
        }
        io.width = 10;
        io.height = 10;
        io.crop_bottom = 10;

        unsafe {
            // row < 0
            verify_true!(
                vp8_decompress_alpha_rows(*dec, &io, /* row= */ -1, /* num_rows= */ 1).is_null()
            )?;

            // num_rows <= 0
            verify_true!(
                vp8_decompress_alpha_rows(*dec, &io, /* row= */ 0, /* num_rows= */ 0).is_null()
            )?;
            verify_true!(
                vp8_decompress_alpha_rows(*dec, &io, /* row= */ 0, /* num_rows= */ -1).is_null()
            )?;

            // row + num_rows > height
            verify_true!(
                vp8_decompress_alpha_rows(*dec, &io, /* row= */ 0, /* num_rows= */ 11).is_null()
            )?;
            verify_true!(
                vp8_decompress_alpha_rows(*dec, &io, /* row= */ 5, /* num_rows= */ 6).is_null()
            )?;
            verify_true!(
                vp8_decompress_alpha_rows(*dec, &io, /* row= */ 10, /* num_rows= */ 1).is_null()
            )?;
        }
        Ok(())
    }

    #[gtest]
    fn test_decompress_alpha_rows_success_no_compression() -> Result<()> {
        let mut dec = TestDecoder::new();
        let mut io: VP8Io = unsafe { std::mem::MaybeUninit::zeroed().assume_init() };
        unsafe {
            verify_eq!(vp8_init_io_internal(&mut io, WEBP_DECODER_ABI_VERSION), 1)?;
        }

        const WIDTH: c_int = 10;
        const HEIGHT: c_int = 10;
        const ALPHA_VALUE: u8 = 170;

        io.width = WIDTH;
        io.height = HEIGHT;
        io.crop_left = 0;
        io.crop_top = 0;
        io.crop_right = WIDTH;
        io.crop_bottom = HEIGHT;

        let header_size = ALPHA_HEADER_LEN as usize;
        let alpha_data_size = (WIDTH * HEIGHT) as usize;
        let buffer_size = header_size + alpha_data_size;
        let mut alpha_buffer = vec![0u8; buffer_size];

        // Header: Method 0 (NO_COMPRESSION), Filter 0 (WEBP_FILTER_NONE), Preprocessing 0, Rsv 0
        alpha_buffer[0] = 0;
        // Fill alpha data
        for i in 0..alpha_data_size {
            alpha_buffer[header_size + i] = ALPHA_VALUE;
        }

        let mut alpha_plane = vec![0u8; alpha_data_size];
        unsafe {
            (**dec).alpha_data = alpha_buffer.as_ptr();
            (**dec).alpha_data_size = buffer_size;
            (**dec).alpha_plane = alpha_plane.as_mut_ptr();

            let result = vp8_decompress_alpha_rows(*dec, &io, 0, HEIGHT);
            verify_false!(result.is_null())?;
            verify_eq!(result as *mut u8, (**dec).alpha_plane)?;
            verify_true!((**dec).is_alpha_decoded)?;

            // Verify the decoded alpha plane contents
            let alpha_plane_slice = slice::from_raw_parts((**dec).alpha_plane, alpha_data_size);
            for y in 0..HEIGHT {
                for x in 0..WIDTH {
                    verify_eq!(alpha_plane_slice[(y * WIDTH + x) as usize], ALPHA_VALUE)?;
                }
            }
        }
        Ok(())
    }

    #[gtest]
    fn test_decompress_alpha_rows_success_preprocessed() -> Result<()> {
        let mut dec = TestDecoder::new();
        let mut io: VP8Io = unsafe { std::mem::MaybeUninit::zeroed().assume_init() };
        unsafe {
            verify_eq!(vp8_init_io_internal(&mut io, WEBP_DECODER_ABI_VERSION), 1)?;
        }

        const WIDTH: c_int = 10;
        const HEIGHT: c_int = 10;
        const ALPHA_VALUES: [u8; 4] = [120, 130, 125, 135];

        io.width = WIDTH;
        io.height = HEIGHT;
        io.crop_left = 0;
        io.crop_top = 0;
        io.crop_right = WIDTH;
        io.crop_bottom = HEIGHT;

        let header_size = ALPHA_HEADER_LEN as usize;
        let alpha_data_size = (WIDTH * HEIGHT) as usize;
        let buffer_size = header_size + alpha_data_size;
        let mut alpha_buffer = vec![0u8; buffer_size];

        // Header: Method 0 (NO_COMPRESSION), Filter 0 (WEBP_FILTER_NONE),
        // Preprocessing ALPHA_PREPROCESSED_LEVELS, Rsv 0
        alpha_buffer[0] = (ALPHA_PREPROCESSED_LEVELS << 4) as u8;
        // Fill alpha data
        for i in 0..alpha_data_size {
            alpha_buffer[header_size + i] = ALPHA_VALUES[i % 4];
        }

        let mut alpha_plane = vec![0u8; alpha_data_size];
        unsafe {
            (**dec).alpha_data = alpha_buffer.as_ptr();
            (**dec).alpha_data_size = buffer_size;
            (**dec).alpha_plane = alpha_plane.as_mut_ptr();
            (**dec).alpha_dithering = 50;

            let result = vp8_decompress_alpha_rows(*dec, &io, 0, HEIGHT);
            verify_false!(result.is_null())?;
            verify_eq!(result as *mut u8, (**dec).alpha_plane)?;
            verify_true!((**dec).is_alpha_decoded)?;

            // Verify the decoded alpha plane contents
            let alpha_plane_slice = slice::from_raw_parts((**dec).alpha_plane, alpha_data_size);
            let mut different = false;
            'outer: for y in 0..HEIGHT {
                for x in 0..WIDTH {
                    let index = (y * WIDTH + x) as usize;
                    let original_value = ALPHA_VALUES[index % 4];
                    if alpha_plane_slice[index] != original_value {
                        different = true;
                        break 'outer;
                    }
                }
            }
            // With preprocessing, the values should have been altered by webp_dequantize_levels.
            verify_true!(different).with_failure_message(|| {
                "webp_dequantize_levels seems to have had no effect".to_string()
            })?;
        }
        Ok(())
    }
}
