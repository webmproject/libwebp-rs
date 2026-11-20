// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Alpha-plane decompression.

use crate::dec::alphai_dec::ALPHDecoder;
use crate::dec::io_dec::webp_init_custom_io;
use crate::dec::vp8_dec::{vp8_init_io, VP8Io};
use crate::dec::vp8_dec_impl::vp8_set_error;
use crate::dec::vp8i_dec::VP8Decoder;
use crate::dec::vp8l_dec::{vp8l_decode_alpha_header, vp8l_decode_alpha_image_stream, VP8LDelete};
use crate::dsp::{VP8FiltersInit, WebPFilterType, WebPUnfilters};
use crate::utils::{webp_dequantize_levels, WebPSafeCalloc, WebPSafeFree, WebPSafeMalloc};
use crate::webp::decode::VP8StatusCode;
use crate::webp::format_constants::{
    ALPHA_HEADER_LEN, ALPHA_LOSSLESS_COMPRESSION, ALPHA_NO_COMPRESSION, ALPHA_PREPROCESSED_LEVELS,
};
use libc::{c_int, c_void, size_t};
use std::ptr;

//------------------------------------------------------------------------------
// ALPHDecoder object.

/// Allocates a new alpha decoder instance.
#[must_use]
fn alph_new() -> *mut ALPHDecoder {
    WebPSafeCalloc(1, std::mem::size_of::<ALPHDecoder>()) as *mut ALPHDecoder
}

/// Clears and deallocates an alpha decoder instance.
fn alph_delete(dec: *mut ALPHDecoder) {
    if !dec.is_null() {
        unsafe {
            VP8LDelete((*dec).vp8l_dec);
            (*dec).vp8l_dec = ptr::null_mut();
        }
    }
    WebPSafeFree(dec as *mut c_void);
}

//------------------------------------------------------------------------------
// Decoding.

/// Initialize alpha decoding by parsing the alpha header and decoding the image
/// header for alpha data stored using lossless compression.
/// Returns false in case of error in alpha header (data too short, invalid
/// compression method or filter, error in lossless header data etc).
#[must_use]
fn alph_init(
    dec: *mut ALPHDecoder,
    data: *const u8,
    data_size: size_t,
    src_io: *const VP8Io,
    output: *mut u8,
) -> c_int {
    debug_assert!(!data.is_null() && !output.is_null() && !src_io.is_null());

    unsafe {
        VP8FiltersInit();
        (*dec).output = output;
        (*dec).width = (*src_io).width;
        (*dec).height = (*src_io).height;
    }
    debug_assert!(unsafe { (*dec).width > 0 && (*dec).height > 0 });
    if data_size <= ALPHA_HEADER_LEN {
        return 0;
    }

    let rsrv = unsafe {
        (*dec).method = ((*data.add(0) >> 0) & 0x03) as c_int;
        let filter_val = ((*data.add(0) >> 2) & 0x03) as u32;
        if filter_val >= WebPFilterType::Last as u32 {
            return 0;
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
        return 0;
    }

    // Copy the necessary parameters from src_io to io
    // SAFETY: dec is non-null and valid for the duration of this call.
    let io = unsafe { &mut (*dec).io };
    // SAFETY: `io` is a valid mutable reference to `(*dec).io`.
    if unsafe { vp8_init_io(io) } == 0 {
        return 0;
    }
    unsafe {
        webp_init_custom_io(ptr::null_mut(), io);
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
        let alpha_decoded_size = unsafe { ((*dec).width * (*dec).height) as size_t };
        (alpha_data_size >= alpha_decoded_size) as c_int
    } else {
        let alpha_data = unsafe { data.add(ALPHA_HEADER_LEN as usize) };
        debug_assert!(unsafe { (*dec).method == ALPHA_LOSSLESS_COMPRESSION });
        unsafe { vp8l_decode_alpha_header(dec, alpha_data, alpha_data_size) }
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
    if unsafe { (*alph_dec).method == ALPHA_NO_COMPRESSION } {
        let mut prev_line = unsafe { (*dec).alpha_prev_line };
        let mut deltas =
            unsafe { (*dec).alpha_data.add(ALPHA_HEADER_LEN as usize).add((row * width) as usize) };
        let mut dst = unsafe { (*dec).alpha_plane.add((row * width) as usize) };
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
            (*dec).alpha_prev_line = prev_line;
        }
    } else {
        // alph_dec->method == ALPHA_LOSSLESS_COMPRESSION
        debug_assert!(unsafe { !(*alph_dec).vp8l_dec.is_null() });
        if unsafe { vp8l_decode_alpha_image_stream(alph_dec, row + num_rows) } == 0 {
            return 0;
        }
    }

    if row + num_rows >= height {
        unsafe { (*dec).is_alpha_decoded = true };
    }
    1
}

#[must_use]
fn allocate_alpha_plane(dec: *mut VP8Decoder, io: *const VP8Io) -> c_int {
    let stride = unsafe { (*io).width };
    let height = unsafe { (*io).crop_bottom };
    let alpha_size = (stride as u64) * (height as u64);
    debug_assert!(unsafe { (*dec).alpha_plane_mem.is_null() });
    unsafe {
        (*dec).alpha_plane_mem = WebPSafeMalloc(alpha_size, std::mem::size_of::<u8>()) as *mut u8;
    }
    if unsafe { (*dec).alpha_plane_mem.is_null() } {
        return unsafe {
            vp8_set_error(
                dec,
                VP8StatusCode::Vp8StatusOutOfMemory,
                c"Alpha decoder initialization failed.".as_ptr(),
            )
        };
    }
    unsafe {
        (*dec).alpha_plane = (*dec).alpha_plane_mem;
        (*dec).alpha_prev_line = ptr::null();
    }
    1
}

/// Deallocate memory associated to dec->alpha_plane decoding
pub unsafe fn webp_deallocate_alpha_memory(dec: *mut VP8Decoder) {
    debug_assert!(!dec.is_null());
    unsafe {
        WebPSafeFree((*dec).alpha_plane_mem as *mut c_void);
        (*dec).alpha_plane_mem = ptr::null_mut();
        (*dec).alpha_plane = ptr::null_mut();
        alph_delete((*dec).alph_dec);
        (*dec).alph_dec = ptr::null_mut();
    }
}

//------------------------------------------------------------------------------
// Main entry point.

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

    debug_assert!(!dec.is_null() && !io.is_null());

    if row < 0 || num_rows <= 0 || row + num_rows > height {
        return ptr::null();
    }

    if !unsafe { (*dec).is_alpha_decoded } {
        if unsafe { (*dec).alph_dec.is_null() } {
            // Initialize decoder.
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
            if allocate_alpha_plane(dec, io) == 0 {
                return goto_error(dec);
            }
            if unsafe {
                alph_init(
                    (*dec).alph_dec,
                    (*dec).alpha_data,
                    (*dec).alpha_data_size,
                    io,
                    (*dec).alpha_plane,
                )
            } == 0
            {
                let vp8l_dec = unsafe { (*(*dec).alph_dec).vp8l_dec };
                unsafe {
                    vp8_set_error(
                        dec,
                        if vp8l_dec.is_null() {
                            VP8StatusCode::Vp8StatusOutOfMemory
                        } else {
                            (*vp8l_dec).status
                        },
                        c"Alpha decoder initialization failed.".as_ptr(),
                    )
                };
                return goto_error(dec);
            }
            // if we allowed use of alpha dithering, check whether it's needed at all
            if unsafe { (*(*dec).alph_dec).pre_processing != ALPHA_PREPROCESSED_LEVELS } {
                unsafe { (*dec).alpha_dithering = 0 }; // disable dithering
            } else {
                num_rows = height - row; // decode everything in one pass
            }
        }

        debug_assert!(unsafe { !(*dec).alph_dec.is_null() });
        debug_assert!(row + num_rows <= height);
        if alph_decode(dec, row, num_rows) == 0 {
            return goto_error(dec);
        }

        // finished?
        if unsafe { (*dec).is_alpha_decoded } {
            unsafe {
                alph_delete((*dec).alph_dec);
                (*dec).alph_dec = ptr::null_mut();
            }
            if unsafe { (*dec).alpha_dithering > 0 } {
                let alpha = unsafe {
                    (*dec)
                        .alpha_plane
                        .add(((*io).crop_top * width) as usize)
                        .add((*io).crop_left as usize)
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
                    return goto_error(dec);
                }
            }
        }
    }

    // Return a pointer to the current decoded row.
    unsafe { (*dec).alpha_plane.add((row * width) as usize) }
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

            (**dec).alpha_plane_mem = WebPSafeMalloc(100, std::mem::size_of::<u8>()) as *mut u8;
            verify_false!((**dec).alpha_plane_mem.is_null())
                .with_failure_message(|| "alpha_plane_mem allocation failed".to_string())?;
            (**dec).alpha_plane = (**dec).alpha_plane_mem;

            webp_deallocate_alpha_memory(*dec);

            verify_true!((**dec).alpha_plane_mem.is_null())?;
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

        unsafe {
            (**dec).alpha_data = alpha_buffer.as_ptr();
            (**dec).alpha_data_size = buffer_size;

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

        unsafe {
            (**dec).alpha_data = alpha_buffer.as_ptr();
            (**dec).alpha_data_size = buffer_size;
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
