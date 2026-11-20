// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Everything about WebPDecBuffer

use crate::dec::webp_dec::WebPCheckCropDimensions;
use crate::utils::{WebPCopyPlane, WebPRescalerGetScaledDimensions, WebPSafeFree, WebPSafeMalloc};
use crate::webp::decode::{webp_is_alpha_mode, webp_is_rgb_mode, VP8StatusCode};
use crate::webp::decode::{
    webp_is_premultiplied_mode, WebPBitstreamFeatures, WebPDecBuffer, WebPDecoderOptions,
    WebpCspMode, WEBP_DECODER_ABI_VERSION,
};
use crate::webp::types::webp_abi_is_incompatible;
use libc::{c_int, c_void, size_t};
use std::mem::size_of;
use std::ptr;

//------------------------------------------------------------------------------
// WebPDecBuffer

/// Number of bytes per pixel for the different color-spaces.
const K_MODE_BPP: [u8; WebpCspMode::MODE_LAST as usize] = [
    3, 4, 3, 4, 4, 2, 2, //
    4, 4, 4, 2, // pre-multiplied modes
    1, 1,
];

/// The argument has type c_int instead of WEBP_CSP_MODE because that's how it
/// was declared in C.
///
/// Check that webp_csp_mode is within the bounds of WEBP_CSP_MODE.
pub fn is_valid_colorspace(webp_csp_mode: c_int) -> c_int {
    if webp_csp_mode >= WebpCspMode::MODE_RGB as c_int
        && webp_csp_mode < WebpCspMode::MODE_LAST as c_int
    {
        1
    } else {
        0
    }
}

/// strictly speaking, the very last (or first, if flipped) row
/// doesn't require padding.
#[inline(always)]
fn min_buffer_size(width: u64, height: c_int, stride: c_int) -> u64 {
    (stride as u64) * (height - 1) as u64 + width
}

fn check_dec_buffer(buffer: &WebPDecBuffer) -> VP8StatusCode {
    let mut ok = true;
    let mode = buffer.colorspace;
    let width = buffer.width;
    let height = buffer.height;
    if is_valid_colorspace(mode as c_int) == 0 {
        ok = false;
    } else if !webp_is_rgb_mode(mode) {
        // YUV checks
        let buf = unsafe { &buffer.u.yuva };
        let uv_width = (width + 1) / 2;
        let uv_height = (height + 1) / 2;
        let y_stride = buf.y_stride.abs();
        let u_stride = buf.u_stride.abs();
        let v_stride = buf.v_stride.abs();
        let a_stride = buf.a_stride.abs();
        let y_size = min_buffer_size(width as u64, height, y_stride);
        let u_size = min_buffer_size(uv_width as u64, uv_height, u_stride);
        let v_size = min_buffer_size(uv_width as u64, uv_height, v_stride);
        let a_size = min_buffer_size(width as u64, height, a_stride);
        ok &= y_size <= buf.y_size as u64;
        ok &= u_size <= buf.u_size as u64;
        ok &= v_size <= buf.v_size as u64;
        ok &= y_stride >= width;
        ok &= u_stride >= uv_width;
        ok &= v_stride >= uv_width;
        ok &= !buf.y.is_null();
        ok &= !buf.u.is_null();
        ok &= !buf.v.is_null();
        if mode == WebpCspMode::MODE_YUVA {
            ok &= a_stride >= width;
            ok &= a_size <= buf.a_size as u64;
            ok &= !buf.a.is_null();
        }
    } else {
        // RGB checks
        let buf = unsafe { &buffer.u.rgba };
        let stride = buf.stride.abs();
        let size = min_buffer_size(width as u64 * K_MODE_BPP[mode as usize] as u64, height, stride);
        ok &= size <= buf.size as u64;
        ok &= stride >= width * K_MODE_BPP[mode as usize] as c_int;
        ok &= !buf.rgba.is_null();
    }

    if ok {
        VP8StatusCode::Vp8StatusOk
    } else {
        VP8StatusCode::Vp8StatusInvalidParam
    }
}

fn allocate_buffer(buffer: &mut WebPDecBuffer) -> VP8StatusCode {
    let w = buffer.width;
    let h = buffer.height;
    let mode = buffer.colorspace;

    if w <= 0 || h <= 0 || is_valid_colorspace(mode as c_int) == 0 {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }

    if buffer.is_external_memory <= 0 && buffer.private_memory.is_null() {
        // We need memory and it hasn't been allocated yet.
        // => initialize output buffer, now that dimensions are known.
        if w as u64 * K_MODE_BPP[mode as usize] as u64 >= (1u64 << 31) {
            return VP8StatusCode::Vp8StatusInvalidParam;
        }
        let stride = w * K_MODE_BPP[mode as usize] as c_int;
        let size = stride as u64 * h as u64;

        let (uv_stride, a_stride, uv_size, a_size) = if !webp_is_rgb_mode(mode) {
            let uv_stride = (w + 1) / 2;
            let uv_size = uv_stride as u64 * ((h + 1) / 2) as u64;
            let (a_stride, a_size) =
                if mode == WebpCspMode::MODE_YUVA { (w, w as u64 * h as u64) } else { (0, 0) };
            (uv_stride, a_stride, uv_size, a_size)
        } else {
            (0, 0, 0, 0)
        };
        let total_size = size + 2 * uv_size + a_size;

        let output = WebPSafeMalloc(total_size, size_of::<u8>()) as *mut u8;
        if output.is_null() {
            return VP8StatusCode::Vp8StatusOutOfMemory;
        }
        buffer.private_memory = output as *mut u8;

        unsafe {
            if !webp_is_rgb_mode(mode) {
                // YUVA initialization
                let buf = &mut buffer.u.yuva;
                buf.y = output;
                buf.y_stride = stride;
                buf.y_size = size as size_t;
                buf.u = output.add(size as usize);
                buf.u_stride = uv_stride;
                buf.u_size = uv_size as size_t;
                buf.v = output.add((size + uv_size) as usize);
                buf.v_stride = uv_stride;
                buf.v_size = uv_size as size_t;
                if mode == WebpCspMode::MODE_YUVA {
                    buf.a = output.add((size + 2 * uv_size) as usize);
                }
                buf.a_size = a_size as size_t;
                buf.a_stride = a_stride;
            } else {
                // RGBA initialization
                let buf = &mut buffer.u.rgba;
                buf.rgba = output;
                buf.stride = stride;
                buf.size = size as size_t;
            }
        }
    }
    check_dec_buffer(buffer)
}

/// Flip buffer vertically by negating the various strides.
pub unsafe fn webp_flip_buffer(buffer: *mut WebPDecBuffer) -> VP8StatusCode {
    if buffer.is_null() {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }
    unsafe {
        if webp_is_rgb_mode((*buffer).colorspace) {
            let buf = &mut (*buffer).u.rgba;
            buf.rgba =
                buf.rgba.offset((((*buffer).height as i64 - 1) * buf.stride as i64) as isize);
            buf.stride = -buf.stride;
        } else {
            let buf = &mut (*buffer).u.yuva;
            let h = (*buffer).height as i64;
            buf.y = buf.y.offset(((h - 1) * buf.y_stride as i64) as isize);
            buf.y_stride = -buf.y_stride;
            buf.u = buf.u.offset((((h - 1) >> 1) * buf.u_stride as i64) as isize);
            buf.u_stride = -buf.u_stride;
            buf.v = buf.v.offset((((h - 1) >> 1) * buf.v_stride as i64) as isize);
            buf.v_stride = -buf.v_stride;
            if !buf.a.is_null() {
                buf.a = buf.a.offset(((h - 1) * buf.a_stride as i64) as isize);
                buf.a_stride = -buf.a_stride;
            }
        }
    }
    VP8StatusCode::Vp8StatusOk
}

/// Prepare 'buffer' with the requested initial dimensions width/height.
/// If no external storage is supplied, initializes buffer by allocating output
/// memory and setting up the stride information. Validate the parameters. Return
/// an error code in case of problem (no memory, or invalid stride / size /
/// dimension / etc.). If *options is not NULL, also verify that the options'
/// parameters are valid and apply them to the width/height dimensions of the
/// output buffer. This takes cropping / scaling / rotation into account.
/// Also incorporates the options->flip flag to flip the buffer parameters if
/// needed.
pub unsafe fn webp_allocate_dec_buffer(
    mut width: c_int,
    mut height: c_int,
    options: *const WebPDecoderOptions,
    buffer: *mut WebPDecBuffer,
) -> VP8StatusCode {
    if buffer.is_null() || width <= 0 || height <= 0 {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }
    unsafe {
        if !options.is_null() {
            // First, apply options if there is any.
            if (*options).use_cropping != 0 {
                let cw = (*options).crop_width;
                let ch = (*options).crop_height;
                let x = (*options).crop_left & !1;
                let y = (*options).crop_top & !1;
                if WebPCheckCropDimensions(width, height, x, y, cw, ch) == 0 {
                    return VP8StatusCode::Vp8StatusInvalidParam; // out of frame boundary.
                }
                width = cw;
                height = ch;
            }

            if (*options).use_scaling != 0 {
                #[cfg(not(feature = "webp_reduce_size"))]
                {
                    let mut scaled_width = (*options).scaled_width;
                    let mut scaled_height = (*options).scaled_height;
                    if WebPRescalerGetScaledDimensions(
                        width,
                        height,
                        &mut scaled_width,
                        &mut scaled_height,
                    ) == 0
                    {
                        return VP8StatusCode::Vp8StatusInvalidParam;
                    }
                    width = scaled_width;
                    height = scaled_height;
                }
                #[cfg(feature = "webp_reduce_size")]
                {
                    return VP8StatusCode::Vp8StatusInvalidParam; // rescaling not supported
                }
            }
        }
        (*buffer).width = width;
        (*buffer).height = height;

        // Then, allocate buffer for real.
        let mut status = allocate_buffer(&mut *buffer);
        if status != VP8StatusCode::Vp8StatusOk {
            return status;
        }

        // Use the stride trick if vertical flip is needed.
        if !options.is_null() && (*options).flip != 0 {
            status = webp_flip_buffer(buffer);
        }
        status
    }
}

//------------------------------------------------------------------------------
// constructors / destructors

/// Internal, version-checked, entry point
#[must_use]
#[unsafe(export_name = prefix!(WebPInitDecBufferInternal))]
pub unsafe extern "C" fn WebPInitDecBufferInternal(
    buffer: *mut WebPDecBuffer,
    version: c_int,
) -> c_int {
    if webp_abi_is_incompatible(version, WEBP_DECODER_ABI_VERSION) {
        return 0; // version mismatch
    }
    if buffer.is_null() {
        return 0;
    }
    // SAFETY: `buffer` was checked non-null above; caller guarantees it is valid for writes and
    // properly aligned for `WebPDecBuffer`.
    unsafe { ptr::write(buffer, WebPDecBuffer::default()) };
    1
}

/// Free any memory associated with the buffer. Must always be called last.
/// Note: doesn't free the 'buffer' structure itself.
///
/// # Safety
///
/// If non-null, `buffer` must be initialized and valid for reads and writes, and no other buffer
/// passed to `WebPFreeDecBuffer` may own the same `private_memory`.
#[unsafe(export_name = prefix!(WebPFreeDecBuffer))]
pub unsafe extern "C" fn WebPFreeDecBuffer(buffer: *mut WebPDecBuffer) {
    unsafe {
        if !buffer.is_null() {
            if (*buffer).is_external_memory <= 0 {
                WebPSafeFree((*buffer).private_memory as *mut c_void);
            }
            (*buffer).private_memory = ptr::null_mut();
        }
    }
}

/// Copy 'src' into 'dst' buffer, making sure 'dst' is not marked as owner of the
/// memory (still held by 'src'). No pixels are copied.
pub unsafe fn WebPCopyDecBuffer(src: *const WebPDecBuffer, dst: *mut WebPDecBuffer) {
    unsafe {
        if !src.is_null() && !dst.is_null() {
            // SAFETY: Caller guarantees `src` is valid for reads and `dst` is valid for writes.
            *dst = (*src).borrowed_copy();
        }
    }
}

/// Copy and transfer ownership from src to dst (beware of parameter order!)
pub unsafe fn webp_grab_dec_buffer(src: *mut WebPDecBuffer, dst: *mut WebPDecBuffer) {
    unsafe {
        if !src.is_null() && !dst.is_null() {
            // SAFETY: Caller guarantees `src` and `dst` are valid for reads and writes.
            if ptr::eq(src, dst) {
                // Match C when `src == dst`: `src` relinquishes `private_memory` ownership instead
                // of `*dst = (*src).grab()` overwriting the cleared fields.
                let _ = (*src).grab();
            } else {
                *dst = (*src).grab();
            }
        }
    }
}

/// Copy pixels from 'src_buf' into a *preallocated* 'dst_buf' buffer. Returns
/// VP8_STATUS_INVALID_PARAM if 'dst_buf' is not set up correctly for the copy.
pub unsafe fn webp_copy_dec_buffer_pixels(
    src_buf: *const WebPDecBuffer,
    dst_buf: *mut WebPDecBuffer,
) -> VP8StatusCode {
    unsafe {
        debug_assert!(!src_buf.is_null() && !dst_buf.is_null());
        debug_assert!((*src_buf).colorspace == (*dst_buf).colorspace);

        (*dst_buf).width = (*src_buf).width;
        (*dst_buf).height = (*src_buf).height;
        if check_dec_buffer(&mut *dst_buf) != VP8StatusCode::Vp8StatusOk {
            return VP8StatusCode::Vp8StatusInvalidParam;
        }
        if webp_is_rgb_mode((*src_buf).colorspace) {
            let src = &(*src_buf).u.rgba;
            let dst = &(*dst_buf).u.rgba;
            WebPCopyPlane(
                (*src).rgba,
                (*src).stride,
                (*dst).rgba,
                (*dst).stride,
                (*src_buf).width * K_MODE_BPP[(*src_buf).colorspace as usize] as i32,
                (*src_buf).height,
            );
        } else {
            let src = &(*src_buf).u.yuva;
            let dst = &(*dst_buf).u.yuva;
            WebPCopyPlane(
                (*src).y,
                (*src).y_stride,
                (*dst).y,
                (*dst).y_stride,
                (*src_buf).width,
                (*src_buf).height,
            );
            WebPCopyPlane(
                (*src).u,
                (*src).u_stride,
                (*dst).u,
                (*dst).u_stride,
                ((*src_buf).width + 1) / 2,
                ((*src_buf).height + 1) / 2,
            );
            WebPCopyPlane(
                (*src).v,
                (*src).v_stride,
                (*dst).v,
                (*dst).v_stride,
                ((*src_buf).width + 1) / 2,
                ((*src_buf).height + 1) / 2,
            );
            if webp_is_alpha_mode((*src_buf).colorspace) {
                WebPCopyPlane(
                    (*src).a,
                    (*src).a_stride,
                    (*dst).a,
                    (*dst).a_stride,
                    (*src_buf).width,
                    (*src_buf).height,
                );
            }
        }
        VP8StatusCode::Vp8StatusOk
    }
}

/// Returns true if decoding will be slow with the current configuration
/// and bitstream features.
pub unsafe fn webp_avoid_slow_memory(
    output: *const WebPDecBuffer,
    features: *const WebPBitstreamFeatures,
) -> c_int {
    debug_assert!(!output.is_null());
    if unsafe {
        (*output).is_external_memory >= 2
            && webp_is_premultiplied_mode((*output).colorspace)
            && (!features.is_null() && (*features).has_alpha != 0)
    } {
        1
    } else {
        0
    }
}

//------------------------------------------------------------------------------

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use crate::dec::{
        is_valid_colorspace, webp_allocate_dec_buffer, webp_avoid_slow_memory,
        webp_copy_dec_buffer_pixels, webp_grab_dec_buffer, WebPCopyDecBuffer, WebPFreeDecBuffer,
        WebPInitDecBufferInternal,
    };
    use crate::webp::decode::{
        webp_init_dec_buffer, webp_is_premultiplied_mode, VP8StatusCode, WebPBitstreamFeatures,
        WebPDecBuffer, WebPDecoderOptions, WebpCspMode, WEBP_DECODER_ABI_VERSION,
    };
    use googletest::prelude::*;
    use libc::c_int;
    use std::mem::MaybeUninit;
    use std::ops::{Deref, DerefMut};
    use std::ptr;


    struct BufferGuard(WebPDecBuffer);
    impl BufferGuard {
        fn new() -> Self {
            let mut buf = MaybeUninit::zeroed();
            if webp_init_dec_buffer(buf.as_mut_ptr()) == 0 {
                panic!("WebPInitDecBuffer failed");
            }
            BufferGuard(unsafe { buf.assume_init() })
        }
    }
    impl Drop for BufferGuard {
        fn drop(&mut self) {
            unsafe { WebPFreeDecBuffer(&mut self.0) }
        }
    }
    impl Deref for BufferGuard {
        type Target = WebPDecBuffer;
        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }
    impl DerefMut for BufferGuard {
        fn deref_mut(&mut self) -> &mut Self::Target {
            &mut self.0
        }
    }

    #[gtest]
    fn test_init_dec_buffer() -> Result<()> {
        let mut buffer = MaybeUninit::<WebPDecBuffer>::uninit();
        let ret =
            unsafe { WebPInitDecBufferInternal(buffer.as_mut_ptr(), WEBP_DECODER_ABI_VERSION) };
        verify_that!(ret, eq(1))?;
        let buffer = unsafe { buffer.assume_init() };
        verify_that!(buffer.private_memory, eq(ptr::null_mut()))?;
        Ok(())
    }

    #[gtest]
    fn test_init_dec_buffer_wrong_version() -> Result<()> {
        let mut buffer = MaybeUninit::<WebPDecBuffer>::uninit();
        let ret = unsafe { WebPInitDecBufferInternal(buffer.as_mut_ptr(), 0x0100) };
        verify_that!(ret, eq(0))?;
        Ok(())
    }

    #[gtest]
    fn test_init_dec_buffer_null() -> Result<()> {
        let ret = unsafe { WebPInitDecBufferInternal(ptr::null_mut(), WEBP_DECODER_ABI_VERSION) };
        verify_that!(ret, eq(0))?;
        Ok(())
    }

    /// Returns bytes per pixel for RGB modes.
    fn get_bpp(mode: WebpCspMode) -> usize {
        match mode {
            WebpCspMode::MODE_RGB => 3,
            WebpCspMode::MODE_RGBA => 4,
            WebpCspMode::MODE_BGR => 3,
            WebpCspMode::MODE_BGRA => 4,
            WebpCspMode::MODE_ARGB => 4,
            WebpCspMode::MODE_rgbA => 4,
            WebpCspMode::MODE_bgrA => 4,
            WebpCspMode::MODE_Argb => 4,
            WebpCspMode::MODE_RGBA_4444 => 2,
            WebpCspMode::MODE_RGB_565 => 2,
            WebpCspMode::MODE_rgbA_4444 => 2,
            _ => 0,
        }
    }

    #[gtest]
    fn test_allocate_dec_buffer_rgb() -> Result<()> {
        const WIDTH: c_int = 10;
        const HEIGHT: c_int = 4;
        let modes = [
            WebpCspMode::MODE_RGB,
            WebpCspMode::MODE_RGBA,
            WebpCspMode::MODE_BGR,
            WebpCspMode::MODE_BGRA,
            WebpCspMode::MODE_ARGB,
            WebpCspMode::MODE_rgbA,
            WebpCspMode::MODE_bgrA,
            WebpCspMode::MODE_Argb,
            WebpCspMode::MODE_RGBA_4444,
            WebpCspMode::MODE_RGB_565,
            WebpCspMode::MODE_rgbA_4444,
        ];

        for &mode in &modes {
            let mut buffer = BufferGuard::new();
            buffer.colorspace = mode;
            let status =
                unsafe { webp_allocate_dec_buffer(WIDTH, HEIGHT, ptr::null(), &mut *buffer) };
            verify_that!(status, eq(VP8StatusCode::Vp8StatusOk))?;
            let bpp = get_bpp(mode);
            let expected_stride = WIDTH as usize * bpp;
            let expected_size = expected_stride * HEIGHT as usize;
            verify_that!(buffer.width, eq(WIDTH))?;
            verify_that!(buffer.height, eq(HEIGHT))?;
            verify_that!(!buffer.private_memory.is_null(), eq(true))?;
            verify_that!(buffer.is_external_memory, eq(0))?;
            verify_that!(unsafe { buffer.u.rgba.stride } as usize, eq(expected_stride))?;
            verify_that!(unsafe { buffer.u.rgba.size }, eq(expected_size))?;
            verify_that!(unsafe { buffer.u.rgba.rgba }, eq(buffer.private_memory))?;
        }
        Ok(())
    }

    #[gtest]
    fn test_allocate_dec_buffer_yuv() -> Result<()> {
        const WIDTH: c_int = 11;
        const HEIGHT: c_int = 5;
        let modes = [WebpCspMode::MODE_YUV, WebpCspMode::MODE_YUVA];
        for &mode in &modes {
            let mut buffer = BufferGuard::new();
            buffer.colorspace = mode;
            let status =
                unsafe { webp_allocate_dec_buffer(WIDTH, HEIGHT, ptr::null(), &mut *buffer) };
            verify_that!(status, eq(VP8StatusCode::Vp8StatusOk))?;
            let uv_width = (WIDTH + 1) / 2;
            let uv_height = (HEIGHT + 1) / 2;
            verify_that!(buffer.width, eq(WIDTH))?;
            verify_that!(buffer.height, eq(HEIGHT))?;
            verify_that!(!buffer.private_memory.is_null(), eq(true))?;
            verify_that!(buffer.is_external_memory, eq(0))?;
            verify_that!(unsafe { buffer.u.yuva.y_stride }, eq(WIDTH))?;
            verify_that!(unsafe { buffer.u.yuva.y_size } as c_int, eq(WIDTH * HEIGHT))?;
            verify_that!(unsafe { buffer.u.yuva.u_stride }, eq(uv_width))?;
            verify_that!(unsafe { buffer.u.yuva.u_size } as c_int, eq(uv_width * uv_height))?;
            verify_that!(unsafe { buffer.u.yuva.v_stride }, eq(uv_width))?;
            verify_that!(unsafe { buffer.u.yuva.v_size } as c_int, eq(uv_width * uv_height))?;
            if mode == WebpCspMode::MODE_YUVA {
                verify_that!(unsafe { buffer.u.yuva.a_stride }, eq(WIDTH))?;
                verify_that!(unsafe { buffer.u.yuva.a_size } as c_int, eq(WIDTH * HEIGHT))?;
            } else {
                verify_that!(unsafe { buffer.u.yuva.a }.is_null(), eq(true))?;
            }
        }
        Ok(())
    }

    #[gtest]
    fn test_allocate_invalid_params() -> Result<()> {
        let mut buffer = BufferGuard::new();

        buffer.colorspace = WebpCspMode::MODE_RGBA;
        let status = unsafe { webp_allocate_dec_buffer(0, 10, ptr::null(), &mut *buffer) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusInvalidParam))?;

        let status = unsafe { webp_allocate_dec_buffer(10, 0, ptr::null(), &mut *buffer) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusInvalidParam))?;

        let status = unsafe { webp_allocate_dec_buffer(10, 10, ptr::null(), ptr::null_mut()) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusInvalidParam))?;

        buffer.colorspace = WebpCspMode::MODE_LAST;
        let status = unsafe { webp_allocate_dec_buffer(10, 10, ptr::null(), &mut *buffer) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusInvalidParam))?;

        Ok(())
    }

    #[gtest]
    fn test_cropping() -> Result<()> {
        let mut buffer = BufferGuard::new();
        let mut options = unsafe { MaybeUninit::<WebPDecoderOptions>::zeroed().assume_init() };
        options.use_cropping = 1;
        options.crop_left = 2;
        options.crop_top = 2;
        options.crop_width = 4;
        options.crop_height = 6;
        buffer.colorspace = WebpCspMode::MODE_RGBA;
        let status = unsafe { webp_allocate_dec_buffer(20, 20, &options, &mut *buffer) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusOk))?;
        verify_that!(buffer.width, eq(4))?;
        verify_that!(buffer.height, eq(6))?;
        Ok(())
    }

    #[gtest]
    fn test_scaling() -> Result<()> {
        let mut buffer = BufferGuard::new();
        let mut options = unsafe { MaybeUninit::<WebPDecoderOptions>::zeroed().assume_init() };
        options.use_scaling = 1;
        options.scaled_width = 5;
        options.scaled_height = 8;
        buffer.colorspace = WebpCspMode::MODE_RGBA;
        let status = unsafe { webp_allocate_dec_buffer(20, 20, &options, &mut *buffer) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusOk))?;
        verify_that!(buffer.width, eq(5))?;
        verify_that!(buffer.height, eq(8))?;
        Ok(())
    }

    #[gtest]
    fn test_flip_rgb() -> Result<()> {
        const WIDTH: c_int = 10;
        const HEIGHT: c_int = 4;
        let mut buffer = BufferGuard::new();
        let mut options = unsafe { MaybeUninit::<WebPDecoderOptions>::zeroed().assume_init() };
        options.flip = 1;
        buffer.colorspace = WebpCspMode::MODE_RGBA;
        let status = unsafe { webp_allocate_dec_buffer(WIDTH, HEIGHT, &options, &mut *buffer) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusOk))?;
        let bpp = get_bpp(WebpCspMode::MODE_RGBA);
        let expected_stride = -(WIDTH as isize * bpp as isize) as c_int;
        verify_that!(unsafe { buffer.u.rgba.stride }, eq(expected_stride))?;
        Ok(())
    }

    #[gtest]
    fn test_flip_yuv() -> Result<()> {
        const WIDTH: c_int = 10;
        const HEIGHT: c_int = 4;
        let mut buffer = BufferGuard::new();
        let mut options = unsafe { MaybeUninit::<WebPDecoderOptions>::zeroed().assume_init() };
        options.flip = 1;
        buffer.colorspace = WebpCspMode::MODE_YUVA;
        let status = unsafe { webp_allocate_dec_buffer(WIDTH, HEIGHT, &options, &mut *buffer) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusOk))?;
        verify_that!(unsafe { buffer.u.yuva.y_stride }, eq(-WIDTH))?;
        verify_that!(unsafe { buffer.u.yuva.u_stride }, eq(-((WIDTH + 1) / 2)))?;
        verify_that!(unsafe { buffer.u.yuva.v_stride }, eq(-((WIDTH + 1) / 2)))?;
        verify_that!(unsafe { buffer.u.yuva.a_stride }, eq(-WIDTH))?;
        Ok(())
    }

    #[gtest]
    fn test_copy_dec_buffer() -> Result<()> {
        let mut src = BufferGuard::new();
        src.colorspace = WebpCspMode::MODE_RGBA;
        let status = unsafe { webp_allocate_dec_buffer(10, 4, ptr::null(), &mut *src) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusOk))?;
        verify_that!(!src.private_memory.is_null(), eq(true))?;
        verify_that!(src.is_external_memory, eq(0))?;

        let mut dst = BufferGuard::new();
        unsafe { WebPCopyDecBuffer(&*src, &mut *dst) };

        verify_that!(dst.width, eq(src.width))?;
        verify_that!(dst.height, eq(src.height))?;
        verify_that!(dst.colorspace, eq(src.colorspace))?;
        verify_that!(dst.is_external_memory, eq(1))?;
        verify_that!(dst.private_memory.is_null(), eq(true))?;
        Ok(())
    }

    #[gtest]
    fn test_grab_dec_buffer() -> Result<()> {
        let mut src = BufferGuard::new();
        src.colorspace = WebpCspMode::MODE_RGBA;
        let status = unsafe { webp_allocate_dec_buffer(10, 4, ptr::null(), &mut *src) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusOk))?;
        let private_memory = src.private_memory;
        verify_that!(!private_memory.is_null(), eq(true))?;
        verify_that!(src.is_external_memory, eq(0))?;

        let mut dst = BufferGuard::new();
        unsafe { webp_grab_dec_buffer(&mut *src, &mut *dst) };

        verify_that!(src.is_external_memory, eq(1))?;
        verify_that!(src.private_memory.is_null(), eq(true))?;

        verify_that!(dst.is_external_memory, eq(0))?;
        verify_that!(dst.private_memory, eq(private_memory))?;
        Ok(())
    }

    #[gtest]
    fn test_copy_dec_buffer_pixels_rgba() -> Result<()> {
        const WIDTH: c_int = 10;
        const HEIGHT: c_int = 4;
        let mut src = BufferGuard::new();
        src.colorspace = WebpCspMode::MODE_RGBA;
        let status = unsafe { webp_allocate_dec_buffer(WIDTH, HEIGHT, ptr::null(), &mut *src) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusOk))?;

        let bpp = get_bpp(WebpCspMode::MODE_RGBA);
        let size = WIDTH as usize * HEIGHT as usize * bpp;
        for i in 0..size {
            unsafe { *src.u.rgba.rgba.add(i) = i as u8 };
        }

        let mut dst = BufferGuard::new();
        dst.colorspace = WebpCspMode::MODE_RGBA;
        let status = unsafe { webp_allocate_dec_buffer(WIDTH, HEIGHT, ptr::null(), &mut *dst) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusOk))?;

        let status = unsafe { webp_copy_dec_buffer_pixels(&*src, &mut *dst) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusOk))?;

        for i in 0..size {
            verify_that!(unsafe { *dst.u.rgba.rgba.add(i) }, eq(i as u8))?;
        }
        Ok(())
    }

    #[gtest]
    fn test_copy_dec_buffer_pixels_yuva() -> Result<()> {
        const WIDTH: c_int = 10;
        const HEIGHT: c_int = 4;
        let mut src = BufferGuard::new();
        src.colorspace = WebpCspMode::MODE_YUVA;
        let status = unsafe { webp_allocate_dec_buffer(WIDTH, HEIGHT, ptr::null(), &mut *src) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusOk))?;

        let y_size = unsafe { src.u.yuva.y_size };
        let u_size = unsafe { src.u.yuva.u_size };
        let v_size = unsafe { src.u.yuva.v_size };
        let a_size = unsafe { src.u.yuva.a_size };
        for i in 0..y_size {
            unsafe { *src.u.yuva.y.add(i) = i as u8 };
        }
        for i in 0..u_size {
            unsafe { *src.u.yuva.u.add(i) = (y_size + i) as u8 };
        }
        for i in 0..v_size {
            unsafe { *src.u.yuva.v.add(i) = (y_size + u_size + i) as u8 };
        }
        for i in 0..a_size {
            unsafe { *src.u.yuva.a.add(i) = (y_size + u_size + v_size + i) as u8 };
        }

        let mut dst = BufferGuard::new();
        dst.colorspace = WebpCspMode::MODE_YUVA;
        let status = unsafe { webp_allocate_dec_buffer(WIDTH, HEIGHT, ptr::null(), &mut *dst) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusOk))?;

        let status = unsafe { webp_copy_dec_buffer_pixels(&*src, &mut *dst) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusOk))?;

        for i in 0..y_size {
            verify_that!(unsafe { *dst.u.yuva.y.add(i) }, eq(i as u8))?;
        }
        for i in 0..u_size {
            verify_that!(unsafe { *dst.u.yuva.u.add(i) }, eq((y_size + i) as u8))?;
        }
        for i in 0..v_size {
            verify_that!(unsafe { *dst.u.yuva.v.add(i) }, eq((y_size + u_size + i) as u8))?;
        }
        for i in 0..a_size {
            verify_that!(
                unsafe { *dst.u.yuva.a.add(i) },
                eq((y_size + u_size + v_size + i) as u8)
            )?;
        }
        Ok(())
    }

    #[gtest]
    fn test_avoid_slow_memory() -> Result<()> {
        let mut buffer = BufferGuard::new();
        let mut features = unsafe { MaybeUninit::<WebPBitstreamFeatures>::zeroed().assume_init() };
        features.has_alpha = 1;

        for i in 0..=13 {
            let mode: WebpCspMode = unsafe { std::mem::transmute(i) };
            if mode == WebpCspMode::MODE_LAST {
                break;
            }
            buffer.colorspace = mode;
            buffer.is_external_memory = 0;
            verify_that!(unsafe { webp_avoid_slow_memory(&*buffer, &features) }, eq(0))?;
            buffer.is_external_memory = 1;
            verify_that!(unsafe { webp_avoid_slow_memory(&*buffer, &features) }, eq(0))?;
            buffer.is_external_memory = 2;
            let expected = if webp_is_premultiplied_mode(mode) { 1 } else { 0 };
            verify_that!(unsafe { webp_avoid_slow_memory(&*buffer, &features) }, eq(expected))?;
        }
        Ok(())
    }

    #[gtest]
    fn test_avoid_slow_memory_no_alpha() -> Result<()> {
        let mut buffer = BufferGuard::new();
        let mut features = unsafe { MaybeUninit::<WebPBitstreamFeatures>::zeroed().assume_init() };
        features.has_alpha = 0;
        buffer.is_external_memory = 2;
        for i in 0..=13 {
            let mode: WebpCspMode = unsafe { std::mem::transmute(i) };
            if mode == WebpCspMode::MODE_LAST {
                break;
            }
            buffer.colorspace = mode;
            verify_that!(unsafe { webp_avoid_slow_memory(&*buffer, &features) }, eq(0))?;
        }
        Ok(())
    }

    #[gtest]
    fn test_is_valid_colorspace() -> Result<()> {
        unsafe {
            for i in 0..WebpCspMode::MODE_LAST as c_int {
                verify_that!(is_valid_colorspace(i), eq(1))?;
            }
            verify_that!(is_valid_colorspace(-1), eq(0))?;
            verify_that!(is_valid_colorspace(WebpCspMode::MODE_LAST as c_int), eq(0))?;
        }
        Ok(())
    }
}
