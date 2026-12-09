// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Rescaling functions

use crate::utils::{check_size_overflow, webp_is_aligned, WEBP_ALIGN_CST};
use libc::{c_int, c_uint};

use crate::dsp::{WebPRescalerDspInit, WebPRescalerExportRow, WebPRescalerImportRow};

/// fixed-point precision for multiplies
pub const WEBP_RESCALER_RFIX: u32 = 32;
pub const WEBP_RESCALER_ONE: u64 = 1u64 << WEBP_RESCALER_RFIX;

#[inline(always)]
pub fn webp_rescaler_frac(x: u32, y: u32) -> u32 {
    (((x as u64) << WEBP_RESCALER_RFIX) / (y as u64)) as u32
}

/// Structure used for on-the-fly rescaling
/// type for side-buffer
pub type RescalerT = u32;
/// type for 64-bit accumulator buffer
pub type RescalerAccumT = u64;

#[repr(C)]
pub struct WebPRescaler {
    /// true if we're expanding in the x direction
    pub x_expand: c_int,
    /// true if we're expanding in the y direction
    pub y_expand: c_int,
    /// true if 64-bit accumulator is used
    pub use_64bit: c_int,
    /// bytes to jump between pixels
    pub num_channels: c_int,
    /// fixed-point scaling factors
    pub fx_scale: u32,
    pub fy_scale: u32,
    pub fxy_scale: u32,
    /// vertical accumulator
    pub y_accum: c_int,
    /// vertical increments
    pub y_add: c_int,
    pub y_sub: c_int,
    /// horizontal increments
    pub x_add: c_int,
    pub x_sub: c_int,
    /// source dimensions
    pub src_width: c_int,
    pub src_height: c_int,
    /// destination dimensions
    pub dst_width: c_int,
    pub dst_height: c_int,
    /// row counters for input and output
    pub src_y: c_int,
    pub dst_y: c_int,
    pub dst: *mut u8,
    pub dst_stride: c_int,
    /// work buffer
    pub irow: *mut RescalerT,
    pub frow: *mut RescalerT,
    pub irow64: *mut RescalerAccumT,
}

use std::ptr;

/// Returns 1 if a 64-bit accumulator is needed to avoid integer overflow during
/// scaling, 0 otherwise.
#[unsafe(export_name = prefix!(WebPRescalerNeeds64Bit))]
pub extern "C" fn WebPRescalerNeeds64Bit(
    src_width: c_int,
    src_height: c_int,
    dst_width: c_int,
    dst_height: c_int,
) -> c_int {
    if src_height >= dst_height && dst_height > 0 {
        // In horizontal downscaling (src_width >= dst_width), each input row
        // contributes at most 255 * src_width + dst_width / 2 to frow (due to
        // MULT_FIX rounding). In horizontal upscaling (src_width < dst_width),
        // bilinear expansion scales contributions by x_add = dst_width - 1, giving
        // at most 255 * (dst_width - 1) per row.
        // During vertical downscaling, EXPORT_ROW_SHRINK initializes irow with the
        // fractional carry-over 'frac' (< frow) from the previous export cycle, and
        // WebPRescalerImport then adds up to ceil(src_height / dst_height) full
        // frow rows to irow before the next export subtracts the new frac.
        let max_row_contrib = if src_width >= dst_width {
            255u64.wrapping_mul(src_width as i64 as u64).wrapping_add((dst_width as i64 as u64) / 2)
        } else {
            255u64.wrapping_mul(dst_width.wrapping_sub(1) as i64 as u64)
        };
        let num_rows =
            (((src_height as i64 as u64).wrapping_add(dst_height as u64).wrapping_sub(1))
                / (dst_height as u64))
                .wrapping_add(1);
        let max_accum = max_row_contrib.wrapping_mul(num_rows);
        return (max_accum > c_uint::MAX as u64) as c_int;
    }
    0
}

/// Returns the required scratch work buffer size in bytes for the given
/// scaling dimensions and channel count.
#[unsafe(export_name = prefix!(WebPRescalerWorkSize))]
pub extern "C" fn WebPRescalerWorkSize(
    src_width: c_int,
    src_height: c_int,
    dst_width: c_int,
    dst_height: c_int,
    num_channels: c_int,
) -> u64 {
    let num_elements = (dst_width as i64 as u64).wrapping_mul(num_channels as i64 as u64);
    let element_size = (if WebPRescalerNeeds64Bit(src_width, src_height, dst_width, dst_height) != 0
    {
        std::mem::size_of::<RescalerAccumT>()
    } else {
        std::mem::size_of::<RescalerT>()
    }) + std::mem::size_of::<RescalerT>();
    let work_size = num_elements.wrapping_mul(element_size as u64);
    (work_size.wrapping_add(WEBP_ALIGN_CST as u64)) & !(WEBP_ALIGN_CST as u64)
}

/// Initialize a rescaler given scratch area 'work' and dimensions of src & dst.
/// Returns false in case of error.
///
/// # Safety
///
/// - `rescaler` must be non-null, properly aligned, valid for writes of `size_of::<WebPRescaler>()`
///   bytes, unaliased, and non-overlapping with `work`.
/// - `work` must be valid for writes of `WebPRescalerWorkSize(src_width, src_height, dst_width,
///   dst_height, num_channels)` bytes and aligned to `align_of::<RescalerAccumT>()` (8 bytes) when
///   `WebPRescalerNeeds64Bit(src_width, src_height, dst_width, dst_height) != 0` (since it is
///   reinterpreted as `*mut RescalerAccumT` for `irow64`), or `align_of::<RescalerT>()` (4 bytes)
///   otherwise.
/// - `dst` must be valid for writes of the output rows/stride written by later export calls.
#[must_use]
pub unsafe fn webp_rescaler_init(
    rescaler: *mut WebPRescaler,
    src_width: c_int,
    src_height: c_int,
    dst: *mut u8,
    dst_width: c_int,
    dst_height: c_int,
    dst_stride: c_int,
    num_channels: c_int,
    work: *mut RescalerT,
) -> c_int {
    let total_size_bytes =
        WebPRescalerWorkSize(src_width, src_height, dst_width, dst_height, num_channels);

    if !check_size_overflow(total_size_bytes) {
        return 0;
    }

    // SAFETY: `rescaler` is a valid, aligned, non-null pointer to a `WebPRescaler` that is not
    // aliased and does not overlap `work`.
    let rescaler = unsafe { &mut *rescaler };
    rescaler.x_expand = (src_width < dst_width) as c_int;
    rescaler.y_expand = (src_height < dst_height) as c_int;
    rescaler.use_64bit = WebPRescalerNeeds64Bit(src_width, src_height, dst_width, dst_height);
    rescaler.src_width = src_width;
    rescaler.src_height = src_height;
    rescaler.src_y = 0;
    rescaler.dst_y = 0;
    rescaler.dst = dst;
    rescaler.dst_stride = dst_stride;
    rescaler.dst_height = dst_height;
    if rescaler.use_64bit != 0 {
        debug_assert!(webp_is_aligned::<RescalerAccumT>(work));
        rescaler.dst_width = dst_width;
        rescaler.num_channels = num_channels;
        rescaler.irow = ptr::null_mut();
        rescaler.frow = unsafe {
            (work as *mut u8).add(
                (num_channels as usize)
                    * (dst_width as usize)
                    * std::mem::size_of::<RescalerAccumT>(),
            ) as *mut RescalerT
        };
        rescaler.irow64 = work as *mut RescalerAccumT;
    } else {
        debug_assert!(webp_is_aligned::<RescalerT>(work));
        rescaler.dst_width = dst_width;
        rescaler.num_channels = num_channels;
        rescaler.irow = work;
        rescaler.frow = unsafe { work.add((num_channels as usize) * (dst_width as usize)) };
        rescaler.irow64 = ptr::null_mut();
    }
    unsafe {
        ptr::write_bytes(work as *mut u8, 0, total_size_bytes as usize);
    }

    // for 'x_expand', we use bilinear interpolation
    rescaler.x_add = if rescaler.x_expand != 0 { dst_width - 1 } else { src_width };
    rescaler.x_sub = if rescaler.x_expand != 0 { src_width - 1 } else { dst_width };
    if rescaler.x_expand == 0 {
        // fx_scale is not used otherwise
        rescaler.fx_scale = webp_rescaler_frac(1, rescaler.x_sub as u32);
    }
    // vertical scaling parameters
    rescaler.y_add = if rescaler.y_expand != 0 { src_height - 1 } else { src_height };
    rescaler.y_sub = if rescaler.y_expand != 0 { dst_height - 1 } else { dst_height };
    rescaler.y_accum = if rescaler.y_expand != 0 { rescaler.y_sub } else { rescaler.y_add };

    if rescaler.y_expand == 0 {
        // This is WEBP_RESCALER_FRAC(dst_height, x_add * y_add) without the cast.
        // Its value is <= WEBP_RESCALER_ONE, because dst_height <= rescaler->y_add
        // and rescaler->x_add >= 1;
        let num = (dst_height as u64) * WEBP_RESCALER_ONE;
        let den = (rescaler.x_add as u64) * (rescaler.y_add as u64);
        let ratio = num / den;
        if ratio != (ratio as u32) as u64 {
            // When ratio == WEBP_RESCALER_ONE, we can't represent the ratio with the
            // current fixed-point precision. This happens when src_height ==
            // rescaler->y_add (which == src_height), and rescaler->x_add == 1.
            // => We special-case fxy_scale = 0, in WebPRescalerExportRow().
            rescaler.fxy_scale = 0;
        } else {
            rescaler.fxy_scale = ratio as u32;
        }
        rescaler.fy_scale = webp_rescaler_frac(1, rescaler.y_sub as u32);
    } else {
        rescaler.fy_scale = webp_rescaler_frac(1, rescaler.x_add as u32);
        // rescaler->fxy_scale is unused here.
    }

    unsafe { WebPRescalerDspInit() };
    1
}

/// If either 'scaled_width' or 'scaled_height' (but not both) is 0 the value
/// will be calculated preserving the aspect ratio, otherwise the values are
/// left unmodified. Returns true on success, false if either value is 0 after
/// performing the scaling calculation.
#[unsafe(export_name = prefix!(WebPRescalerGetScaledDimensions))]
#[must_use]
pub unsafe extern "C" fn WebPRescalerGetScaledDimensions(
    src_width: c_int,
    src_height: c_int,
    scaled_width: *mut c_int,
    scaled_height: *mut c_int,
) -> c_int {
    debug_assert!(!scaled_width.is_null());
    debug_assert!(!scaled_height.is_null());

    unsafe {
        if src_width < 0 || src_height < 0 || *scaled_width < 0 || *scaled_height < 0 {
            return 0;
        }

        let mut width = *scaled_width;
        let mut height = *scaled_height;
        let max_size = c_int::MAX / 2;

        // if width is unspecified, scale original proportionally to height ratio.
        if width == 0 && src_height > 0 {
            width = ((((src_width as u64).wrapping_mul(height as u64))
                .wrapping_add(src_height as u64 - 1))
                / (src_height as u64)) as c_int;
        }
        // if height is unspecified, scale original proportionally to width ratio.
        if height == 0 && src_width > 0 {
            height = ((((src_height as u64).wrapping_mul(width as u64))
                .wrapping_add(src_width as u64 - 1))
                / (src_width as u64)) as c_int;
        }
        // Check if the overall dimensions still make sense.
        if width <= 0 || height <= 0 || width > max_size || height > max_size {
            return 0;
        }

        *scaled_width = width;
        *scaled_height = height;
    }
    1
}

//------------------------------------------------------------------------------
// all-in-one calls

/// Returns the number of input lines needed next to produce one output line,
/// considering that the maximum available input lines are 'max_num_lines'.
pub unsafe fn webp_rescale_needed_lines(
    rescaler: *const WebPRescaler,
    max_num_lines: c_int,
) -> c_int {
    unsafe {
        let num_lines = ((*rescaler).y_accum + (*rescaler).y_sub - 1) / (*rescaler).y_sub;
        if num_lines > max_num_lines {
            max_num_lines
        } else {
            num_lines
        }
    }
}

/// Import multiple rows over all channels, until at least one row is ready to
/// be exported. Returns the actual number of lines that were imported.
pub unsafe fn WebPRescalerImport(
    rescaler: *mut WebPRescaler,
    num_lines: c_int,
    mut src: *const u8,
    src_stride: c_int,
) -> c_int {
    let mut total_imported = 0;
    unsafe {
        while total_imported < num_lines && !webp_rescaler_has_pending_output(rescaler) {
            if (*rescaler).y_expand != 0 {
                let tmp = (*rescaler).irow;
                (*rescaler).irow = (*rescaler).frow;
                (*rescaler).frow = tmp;
            }
            WebPRescalerImportRow(rescaler, src);
            if (*rescaler).y_expand == 0 {
                // Accumulate the contribution of the new row.
                if (*rescaler).use_64bit != 0 {
                    for x in 0..((*rescaler).num_channels * (*rescaler).dst_width) {
                        *(*rescaler).irow64.add(x as usize) = (*(*rescaler).irow64.add(x as usize))
                            .wrapping_add(*(*rescaler).frow.add(x as usize) as u64);
                    }
                } else {
                    for x in 0..((*rescaler).num_channels * (*rescaler).dst_width) {
                        *(*rescaler).irow.add(x as usize) = (*(*rescaler).irow.add(x as usize))
                            .wrapping_add(*(*rescaler).frow.add(x as usize));
                    }
                }
            }
            (*rescaler).src_y += 1;
            src = src.add(src_stride as usize);
            total_imported += 1;
            (*rescaler).y_accum -= (*rescaler).y_sub;
        }
    }
    total_imported
}

/// Export as many rows as possible. Return the numbers of rows written.
pub unsafe fn webp_rescaler_export(rescaler: *mut WebPRescaler) -> c_int {
    let mut total_exported = 0;
    unsafe {
        while webp_rescaler_has_pending_output(rescaler) {
            WebPRescalerExportRow(rescaler);
            total_exported += 1;
        }
    }
    total_exported
}

/// Return true if input is finished
///
/// # Safety
///
/// For the duration of this call, the caller must ensure that `rescaler` is
/// non-null, properly aligned, and points to an initialized `WebPRescaler`
/// within a single live allocation, without concurrent mutation.
#[inline(always)]
pub unsafe fn webp_rescaler_input_done(rescaler: *const WebPRescaler) -> bool {
    // SAFETY: By `# Safety`, `rescaler` is non-null, aligned, and points to an
    // initialized `WebPRescaler` without concurrent mutation, so reading
    // `src_y` and `src_height` is in bounds and initialized.
    unsafe { (*rescaler).src_y >= (*rescaler).src_height }
}

/// Return true if output is finished
#[inline(always)]
pub fn webp_rescaler_output_done(rescaler: *const WebPRescaler) -> bool {
    unsafe { (*rescaler).dst_y >= (*rescaler).dst_height }
}

/// Return true if there are pending output rows ready.
#[inline(always)]
pub fn webp_rescaler_has_pending_output(rescaler: *const WebPRescaler) -> bool {
    unsafe { !webp_rescaler_output_done(rescaler) && ((*rescaler).y_accum <= 0) }
}

//------------------------------------------------------------------------------

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::mem::MaybeUninit;

    struct TestRescaler {
        rescaler: WebPRescaler,
        dst: Vec<u8>,
        work: Vec<u64>,
    }

    fn setup_rescaler(
        src_width: c_int,
        src_height: c_int,
        dst_width: c_int,
        dst_height: c_int,
        num_channels: c_int,
    ) -> TestRescaler {
        let dst_stride = dst_width * num_channels;
        let mut dst: Vec<u8> = vec![0; (dst_height * dst_stride) as usize];
        let work_size_bytes =
            WebPRescalerWorkSize(src_width, src_height, dst_width, dst_height, num_channels)
                as usize;
        let mut work: Vec<u64> = vec![0; (work_size_bytes + 7) / 8];
        let mut rescaler_uninit = MaybeUninit::<WebPRescaler>::zeroed();

        let result = unsafe {
            webp_rescaler_init(
                rescaler_uninit.as_mut_ptr(),
                src_width,
                src_height,
                dst.as_mut_ptr(),
                dst_width,
                dst_height,
                dst_stride,
                num_channels,
                work.as_mut_ptr() as *mut RescalerT,
            )
        };
        assert_eq!(result, 1);
        let rescaler = unsafe { rescaler_uninit.assume_init() };
        TestRescaler { rescaler, dst, work }
    }

    #[gtest]
    fn test_web_p_rescaler_init_downscale() -> Result<()> {
        let src_width = 100;
        let src_height = 80;
        let dst_width = 50;
        let dst_height = 40;
        let num_channels = 4;

        let test_rescaler =
            setup_rescaler(src_width, src_height, dst_width, dst_height, num_channels);
        let rescaler = &test_rescaler.rescaler;

        verify_that!(rescaler.src_width, eq(src_width))?;
        verify_that!(rescaler.src_height, eq(src_height))?;
        verify_that!(rescaler.dst_width, eq(dst_width))?;
        verify_that!(rescaler.dst_height, eq(dst_height))?;
        verify_that!(rescaler.num_channels, eq(num_channels))?;
        verify_that!(rescaler.dst_stride, eq(dst_width * num_channels))?;
        verify_that!(rescaler.dst, eq(test_rescaler.dst.as_ptr() as *mut u8))?;

        verify_that!(rescaler.x_expand, eq(0))?;
        verify_that!(rescaler.y_expand, eq(0))?;

        verify_that!(rescaler.x_add, eq(src_width))?;
        verify_that!(rescaler.x_sub, eq(dst_width))?;
        verify_that!(rescaler.y_add, eq(src_height))?;
        verify_that!(rescaler.y_sub, eq(dst_height))?;

        verify_that!(rescaler.fx_scale, eq(webp_rescaler_frac(1, rescaler.x_sub as u32)))?;

        let num = (dst_height as u64) * WEBP_RESCALER_ONE;
        let den = (rescaler.x_add as u64) * (rescaler.y_add as u64);
        let ratio = num / den;
        let expected_fxy_scale = if ratio != (ratio as u32) as u64 { 0 } else { ratio as u32 };
        verify_that!(rescaler.fxy_scale, eq(expected_fxy_scale))?;

        verify_that!(rescaler.fy_scale, eq(webp_rescaler_frac(1, rescaler.y_sub as u32)))?;

        verify_that!(rescaler.y_accum, eq(rescaler.y_add))?;

        verify_that!(rescaler.src_y, eq(0))?;
        verify_that!(rescaler.dst_y, eq(0))?;

        verify_that!(rescaler.irow, eq(test_rescaler.work.as_ptr() as *mut u32))?;
        verify_that!(
            rescaler.frow,
            eq(unsafe {
                (test_rescaler.work.as_ptr() as *mut u32).add((num_channels * dst_width) as usize)
            })
        )?;
        Ok(())
    }

    #[gtest]
    fn test_web_p_rescaler_init_upscale() -> Result<()> {
        let src_width = 50;
        let src_height = 40;
        let dst_width = 100;
        let dst_height = 80;
        let num_channels = 4;

        let test_rescaler =
            setup_rescaler(src_width, src_height, dst_width, dst_height, num_channels);
        let rescaler = &test_rescaler.rescaler;

        verify_that!(rescaler.src_width, eq(src_width))?;
        verify_that!(rescaler.src_height, eq(src_height))?;
        verify_that!(rescaler.dst_width, eq(dst_width))?;
        verify_that!(rescaler.dst_height, eq(dst_height))?;
        verify_that!(rescaler.num_channels, eq(num_channels))?;
        verify_that!(rescaler.dst_stride, eq(dst_width * num_channels))?;
        verify_that!(rescaler.dst, eq(test_rescaler.dst.as_ptr() as *mut u8))?;

        verify_that!(rescaler.x_expand, eq(1))?;
        verify_that!(rescaler.y_expand, eq(1))?;

        verify_that!(rescaler.x_add, eq(dst_width - 1))?;
        verify_that!(rescaler.x_sub, eq(src_width - 1))?;
        verify_that!(rescaler.y_add, eq(src_height - 1))?;
        verify_that!(rescaler.y_sub, eq(dst_height - 1))?;

        verify_that!(rescaler.fy_scale, eq(webp_rescaler_frac(1, rescaler.x_add as u32)))?;
        verify_that!(rescaler.y_accum, eq(rescaler.y_sub))?;
        verify_that!(rescaler.src_y, eq(0))?;
        verify_that!(rescaler.dst_y, eq(0))?;

        verify_that!(rescaler.irow, eq(test_rescaler.work.as_ptr() as *mut u32))?;
        verify_that!(
            rescaler.frow,
            eq(unsafe {
                (test_rescaler.work.as_ptr() as *mut u32).add((num_channels * dst_width) as usize)
            })
        )?;
        Ok(())
    }

    #[gtest]
    fn test_web_p_rescaler_init_fxy_scale_overflow() -> Result<()> {
        let src_width = 1;
        let src_height = 10;
        let dst_width = 1;
        let dst_height = 10;
        let num_channels = 4;

        let test_rescaler =
            setup_rescaler(src_width, src_height, dst_width, dst_height, num_channels);
        let rescaler = &test_rescaler.rescaler;

        verify_that!(rescaler.x_expand, eq(0))?;
        verify_that!(rescaler.y_expand, eq(0))?;
        verify_that!(rescaler.x_add, eq(src_width))?;
        verify_that!(rescaler.y_add, eq(src_height))?;
        verify_that!(rescaler.fxy_scale, eq(0))?;
        Ok(())
    }

    #[gtest]
    fn test_web_p_rescaler_get_scaled_dimensions_no_scaling() -> Result<()> {
        let mut scaled_width = 100;
        let mut scaled_height = 100;
        let result = unsafe {
            WebPRescalerGetScaledDimensions(100, 100, &mut scaled_width, &mut scaled_height)
        };
        verify_that!(result, eq(1))?;
        verify_that!(scaled_width, eq(100))?;
        verify_that!(scaled_height, eq(100))?;
        Ok(())
    }

    #[gtest]
    fn test_web_p_rescaler_get_scaled_dimensions_scale_width() -> Result<()> {
        let mut scaled_width = 0;
        let mut scaled_height = 50;
        let result = unsafe {
            WebPRescalerGetScaledDimensions(200, 100, &mut scaled_width, &mut scaled_height)
        };
        verify_that!(result, eq(1))?;
        verify_that!(scaled_width, eq(100))?;
        verify_that!(scaled_height, eq(50))?;
        Ok(())
    }

    #[gtest]
    fn test_web_p_rescaler_get_scaled_dimensions_scale_height() -> Result<()> {
        let mut scaled_width = 50;
        let mut scaled_height = 0;
        let result = unsafe {
            WebPRescalerGetScaledDimensions(100, 200, &mut scaled_width, &mut scaled_height)
        };
        verify_that!(result, eq(1))?;
        verify_that!(scaled_width, eq(50))?;
        verify_that!(scaled_height, eq(100))?;
        Ok(())
    }

    #[gtest]
    fn test_web_p_rescaler_get_scaled_dimensions_zero_dims() -> Result<()> {
        let mut scaled_width = 0;
        let mut scaled_height = 0;
        let result = unsafe {
            WebPRescalerGetScaledDimensions(100, 100, &mut scaled_width, &mut scaled_height)
        };
        verify_that!(result, eq(0))?;
        Ok(())
    }

    #[gtest]
    fn test_web_p_rescaler_get_scaled_dimensions_negative_dim() -> Result<()> {
        let mut scaled_width = -10;
        let mut scaled_height = 100;
        let result = unsafe {
            WebPRescalerGetScaledDimensions(100, 100, &mut scaled_width, &mut scaled_height)
        };
        verify_that!(result, eq(0))?;
        Ok(())
    }

    #[gtest]
    fn test_web_p_rescaler_get_scaled_dimensions_too_large() -> Result<()> {
        let mut scaled_width = i32::MAX;
        let mut scaled_height = 100;
        let result = unsafe {
            WebPRescalerGetScaledDimensions(100, 100, &mut scaled_width, &mut scaled_height)
        };
        verify_that!(result, eq(0))?;

        let mut scaled_width = 100;
        let mut scaled_height = i32::MAX;
        let result = unsafe {
            WebPRescalerGetScaledDimensions(100, 100, &mut scaled_width, &mut scaled_height)
        };
        verify_that!(result, eq(0))?;
        Ok(())
    }

    #[gtest]
    fn test_web_p_rescaler_get_scaled_dimensions_zero_src_dim() -> Result<()> {
        let mut scaled_width = 0;
        let mut scaled_height = 100;
        let result = unsafe {
            WebPRescalerGetScaledDimensions(100, 0, &mut scaled_width, &mut scaled_height)
        };
        verify_that!(result, eq(0))?;
        Ok(())
    }

    #[gtest]
    fn test_web_p_rescale_needed_lines_downscale() -> Result<()> {
        let test_rescaler = setup_rescaler(100, 80, 50, 40, 4);
        let needed = unsafe { webp_rescale_needed_lines(&test_rescaler.rescaler, 100) };
        verify_that!(needed, eq(2))?;
        let needed_capped = unsafe { webp_rescale_needed_lines(&test_rescaler.rescaler, 1) };
        verify_that!(needed_capped, eq(1))?;
        Ok(())
    }

    #[gtest]
    fn test_web_p_rescale_needed_lines_upscale() -> Result<()> {
        let test_rescaler = setup_rescaler(50, 40, 100, 80, 4);
        let needed = unsafe { webp_rescale_needed_lines(&test_rescaler.rescaler, 100) };
        verify_that!(needed, eq(1))?;
        let needed_capped = unsafe { webp_rescale_needed_lines(&test_rescaler.rescaler, 0) };
        verify_that!(needed_capped, eq(0))?;
        Ok(())
    }

    #[gtest]
    fn test_web_p_rescaler_import_downscale() -> Result<()> {
        let src_width = 10;
        let src_height = 8;
        let num_channels = 1;
        let mut test_rescaler = setup_rescaler(src_width, src_height, 5, 4, num_channels);
        let rescaler = &mut test_rescaler.rescaler;

        let src_stride = src_width * num_channels;
        let src: Vec<u8> = vec![0; (src_height * src_stride) as usize];
        let num_lines_to_import = 10;
        let imported =
            unsafe { WebPRescalerImport(rescaler, num_lines_to_import, src.as_ptr(), src_stride) };

        verify_that!(imported, eq(2))?;
        verify_that!(rescaler.src_y, eq(2))?;
        verify_that!(rescaler.y_accum, eq(0))?;

        let imported2 =
            unsafe { WebPRescalerImport(rescaler, num_lines_to_import, src.as_ptr(), src_stride) };
        verify_that!(imported2, eq(0))?;
        Ok(())
    }

    #[gtest]
    fn test_web_p_rescaler_import_upscale() -> Result<()> {
        let src_width = 5;
        let src_height = 4;
        let num_channels = 1;
        let mut test_rescaler = setup_rescaler(src_width, src_height, 10, 8, num_channels);
        let rescaler = &mut test_rescaler.rescaler;

        let src_stride = src_width * num_channels;
        let src: Vec<u8> = vec![0; (src_height * src_stride) as usize];
        let num_lines_to_import = 10;
        let imported =
            unsafe { WebPRescalerImport(rescaler, num_lines_to_import, src.as_ptr(), src_stride) };

        verify_that!(imported, eq(1))?;
        verify_that!(rescaler.src_y, eq(1))?;
        verify_that!(rescaler.y_accum, eq(0))?;

        let imported2 =
            unsafe { WebPRescalerImport(rescaler, num_lines_to_import, src.as_ptr(), src_stride) };
        verify_that!(imported2, eq(0))?;
        Ok(())
    }

    #[gtest]
    fn test_web_p_rescaler_export_downscale() -> Result<()> {
        let src_width = 10;
        let src_height = 8;
        let num_channels = 1;
        let mut test_rescaler = setup_rescaler(src_width, src_height, 5, 4, num_channels);
        let rescaler = &mut test_rescaler.rescaler;

        let src_stride = src_width * num_channels;
        let src: Vec<u8> = vec![0; (src_height * src_stride) as usize];

        let imported = unsafe { WebPRescalerImport(rescaler, 2, src.as_ptr(), src_stride) };
        verify_that!(imported, eq(2))?;
        verify_that!(webp_rescaler_has_pending_output(rescaler), eq(true))?;

        let exported = unsafe { webp_rescaler_export(rescaler) };
        verify_that!(exported, eq(1))?;
        verify_that!(rescaler.dst_y, eq(1))?;
        verify_that!(webp_rescaler_has_pending_output(rescaler), eq(false))?;
        Ok(())
    }

    #[gtest]
    fn test_web_p_rescaler_export_upscale() -> Result<()> {
        let src_width = 5;
        let src_height = 4;
        let num_channels = 1;
        let mut test_rescaler = setup_rescaler(src_width, src_height, 10, 8, num_channels);
        let rescaler = &mut test_rescaler.rescaler;

        let src_stride = src_width * num_channels;
        let src: Vec<u8> = vec![0; (src_height * src_stride) as usize];

        let imported1 = unsafe { WebPRescalerImport(rescaler, 1, src.as_ptr(), src_stride) };
        verify_that!(imported1, eq(1))?;
        verify_that!(webp_rescaler_has_pending_output(rescaler), eq(true))?;

        let exported1 = unsafe { webp_rescaler_export(rescaler) };
        verify_that!(exported1, eq(1))?;
        verify_that!(rescaler.dst_y, eq(1))?;
        verify_that!(webp_rescaler_has_pending_output(rescaler), eq(false))?;

        let imported2 = unsafe {
            WebPRescalerImport(rescaler, 1, src.as_ptr().add(src_stride as usize), src_stride)
        };
        verify_that!(imported2, eq(1))?;
        verify_that!(webp_rescaler_has_pending_output(rescaler), eq(true))?;

        let exported2 = unsafe { webp_rescaler_export(rescaler) };
        verify_that!(exported2, eq(2))?;
        verify_that!(rescaler.dst_y, eq(3))?;
        verify_that!(webp_rescaler_has_pending_output(rescaler), eq(false))?;
        Ok(())
    }

    #[gtest]
    fn test_web_p_rescaler_64bit_downscale() -> Result<()> {
        let src_width = 8192;
        let src_height = 8192;
        let dst_width = 1;
        let dst_height = 1;
        let num_channels = 1;
        let mut test_rescaler =
            setup_rescaler(src_width, src_height, dst_width, dst_height, num_channels);
        let rescaler = &mut test_rescaler.rescaler;

        verify_that!(rescaler.use_64bit, eq(1))?;
        verify_that!(rescaler.irow.is_null(), eq(true))?;
        verify_that!(rescaler.irow64.is_null(), eq(false))?;

        let src_val: u8 = 200;
        let src_row: Vec<u8> = vec![src_val; (src_width * num_channels) as usize];
        let imported = unsafe { WebPRescalerImport(rescaler, src_height, src_row.as_ptr(), 0) };
        verify_that!(imported, eq(src_height))?;
        verify_that!(webp_rescaler_has_pending_output(rescaler), eq(true))?;

        let exported = unsafe { webp_rescaler_export(rescaler) };
        verify_that!(exported, eq(1))?;
        verify_that!(rescaler.dst_y, eq(1))?;
        verify_that!(test_rescaler.dst, eq(&vec![src_val]))?;
        Ok(())
    }
}
