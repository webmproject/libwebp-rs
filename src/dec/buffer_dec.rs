// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Everything about WebPDecBuffer

use crate::dec::webp_dec::WebPCheckCropDimensions;
use crate::utils::{
    check_stride, WebPCopyPlane, WebPRescalerGetScaledDimensions, WebPSafeFree, WebPSafeMalloc,
};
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

/// Returns the minimum byte size required for a plane, or `None` on overflow or invalid `height`.
/// Strictly speaking, the very last (or first, if flipped) row doesn't require padding.
#[inline(always)]
fn min_buffer_size(row_bytes: u64, height: c_int, stride: c_int) -> Option<u64> {
    let rows = u64::try_from(height.checked_sub(1)?).ok()?;
    u64::from(stride.unsigned_abs()).checked_mul(rows)?.checked_add(row_bytes)
}

/// Validates a plane's pointer, stride, dimensions, and byte capacity.
fn check_plane(
    ptr: *const u8,
    stride: c_int,
    size: size_t,
    width: c_int,
    height: c_int,
    bpp: c_int,
) -> bool {
    if ptr.is_null() || !check_stride(stride, bpp, width) {
        return false;
    }
    // `check_stride` guarantees `width > 0`, `bpp > 0`, and `width * bpp <= |stride| <= 2^31`.
    let row_bytes = (width as u64) * (bpp as u64);
    min_buffer_size(row_bytes, height, stride)
        .is_some_and(|min_size| u64::try_from(size).is_ok_and(|buf_size| min_size <= buf_size))
}

fn check_dec_buffer(buffer: &WebPDecBuffer) -> VP8StatusCode {
    let (mode, width, height) = (buffer.colorspace, buffer.width, buffer.height);
    if width <= 0 || height <= 0 || is_valid_colorspace(mode as c_int) == 0 {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }

    let ok = if !webp_is_rgb_mode(mode) {
        // YUV checks
        // SAFETY: Module invariant: the `WebPDecBuffer.u` union variant selected by `colorspace`
        // (`yuva` when `!webp_is_rgb_mode(mode)`) is initialized before calling internal helpers.
        let buf = unsafe { &buffer.u.yuva };
        let uv_width = ((i64::from(width) + 1) / 2) as c_int;
        let uv_height = ((i64::from(height) + 1) / 2) as c_int;
        check_plane(buf.y, buf.y_stride, buf.y_size, width, height, 1)
            && check_plane(buf.u, buf.u_stride, buf.u_size, uv_width, uv_height, 1)
            && check_plane(buf.v, buf.v_stride, buf.v_size, uv_width, uv_height, 1)
            && (mode != WebpCspMode::MODE_YUVA
                || check_plane(buf.a, buf.a_stride, buf.a_size, width, height, 1))
    } else {
        // RGB checks
        // SAFETY: Module invariant: the `WebPDecBuffer.u` union variant selected by `colorspace`
        // (`rgba` when `webp_is_rgb_mode(mode)`) is initialized before calling internal helpers.
        let buf = unsafe { &buffer.u.rgba };
        let bpp = c_int::from(K_MODE_BPP[mode as usize]);
        check_plane(buf.rgba, buf.stride, buf.size, width, height, bpp)
    };
    if ok {
        VP8StatusCode::Vp8StatusOk
    } else {
        VP8StatusCode::Vp8StatusInvalidParam
    }
}

fn allocate_buffer(buffer: &mut WebPDecBuffer) -> VP8StatusCode {
    let (w, h, mode) = (buffer.width, buffer.height, buffer.colorspace);
    if w <= 0 || h <= 0 || is_valid_colorspace(mode as c_int) == 0 {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }

    if buffer.is_external_memory <= 0 && buffer.private_memory.is_null() {
        // We need memory and it hasn't been allocated yet.
        // => initialize output buffer, now that dimensions are known.
        let row_bytes = (w as u64) * u64::from(K_MODE_BPP[mode as usize]);
        if row_bytes >= (1u64 << 31) {
            return VP8StatusCode::Vp8StatusInvalidParam;
        }
        // `w > 0`, `h > 0`, and `stride < 2^31`, so `size < 2^62`, `uv_size <= 2^60`,
        // `a_size < 2^62`, and `total_size < 2^63 + 2^61` cannot overflow `u64`.
        let stride = row_bytes as c_int;
        let size = (stride as u64) * (h as u64);

        let (uv_stride, a_stride, uv_size, a_size) = if !webp_is_rgb_mode(mode) {
            let uv_stride = ((i64::from(w) + 1) / 2) as c_int;
            let uv_size = (uv_stride as u64) * (((i64::from(h) + 1) / 2) as u64);
            let (a_stride, a_size) =
                if mode == WebpCspMode::MODE_YUVA { (w, (w as u64) * (h as u64)) } else { (0, 0) };
            (uv_stride, a_stride, uv_size, a_size)
        } else {
            (0, 0, 0, 0)
        };
        let total_size = size + 2 * uv_size + a_size;
        if isize::try_from(total_size).is_err() {
            return VP8StatusCode::Vp8StatusOutOfMemory;
        }

        let output = WebPSafeMalloc(total_size, size_of::<u8>()) as *mut u8;
        if output.is_null() {
            return VP8StatusCode::Vp8StatusOutOfMemory;
        }
        buffer.private_memory = output;

        if !webp_is_rgb_mode(mode) {
            // YUVA initialization
            // SAFETY: All bytes of `buffer.u` are initialized and every `WebPYUVABuffer` field is
            // an integer or raw pointer, so any bit pattern is valid; `!webp_is_rgb_mode(mode)`
            // selects `yuva` (`a` is only rewritten for `MODE_YUVA`).
            let buf = unsafe { &mut buffer.u.yuva };
            buf.y = output;
            buf.y_stride = stride;
            buf.y_size = size as size_t;
            // SAFETY: `output` has `total_size` bytes and `size <= total_size <= isize::MAX`.
            buf.u = unsafe { output.add(size as usize) };
            buf.u_stride = uv_stride;
            buf.u_size = uv_size as size_t;
            // SAFETY: `output` has `total_size` bytes and `size + uv_size <= total_size <= isize::MAX`.
            buf.v = unsafe { output.add((size + uv_size) as usize) };
            buf.v_stride = uv_stride;
            buf.v_size = uv_size as size_t;
            if mode == WebpCspMode::MODE_YUVA {
                // SAFETY: `output` has `total_size` bytes and `size + 2 * uv_size <= total_size`.
                buf.a = unsafe { output.add((size + 2 * uv_size) as usize) };
            }
            buf.a_size = a_size as size_t;
            buf.a_stride = a_stride;
        } else {
            // RGBA initialization
            // SAFETY: Module invariant: `webp_is_rgb_mode(mode)` selects `rgba`, and all fields
            // are initialized below.
            let buf = unsafe { &mut buffer.u.rgba };
            buf.rgba = output;
            buf.stride = stride;
            buf.size = size as size_t;
        }
    }
    check_dec_buffer(buffer)
}

/// Computes `(rows - 1) * stride` and `-stride` for flipping a plane, returning `None` on
/// invalid `rows`, `c_int::MIN` stride, `isize` overflow, or `|offset| > size`.
///
/// The `rows <= 0` and `|offset| <= size` checks are deliberately defensive repeats of
/// `check_dec_buffer` so `plane_flip_params` remains self-contained.
fn plane_flip_params(stride: c_int, rows: c_int, size: size_t) -> Option<(isize, c_int)> {
    if rows <= 0 {
        return None;
    }
    let neg_stride = stride.checked_neg()?;
    let offset = i64::from(rows - 1)
        .checked_mul(i64::from(stride))
        .and_then(|off| isize::try_from(off).ok())?;
    (offset.unsigned_abs() <= size).then_some((offset, neg_stride))
}

/// Shifts `*ptr` to the opposite end of a plane and sets `*stride` to `neg_stride`.
///
/// # Safety
///
/// The caller must ensure that:
/// - `*ptr` is non-null and points within a single live allocation whose size does not exceed
///   `isize::MAX` bytes.
/// - Both `*ptr` and `(*ptr).offset(offset)` remain within (or one byte past the end of) that
///   same live allocation, covering `offset.unsigned_abs()` bytes forward from `*ptr` when
///   `offset >= 0` or backward when `offset < 0`, without wrapping around the address space.
unsafe fn flip_plane(ptr: &mut *mut u8, stride: &mut c_int, offset: isize, neg_stride: c_int) {
    // SAFETY: By `# Safety`, `*ptr` is non-null and both `*ptr` and `(*ptr).offset(offset)` stay
    // within (or one byte past the end of) the same single live allocation without wrapping the
    // address space.
    *ptr = unsafe { ptr.offset(offset) };
    *stride = neg_stride;
}

/// Flip buffer vertically by negating the various strides.
///
/// # Safety
///
/// The caller must ensure that, if `buffer` is non-null, it is properly aligned, dereferenceable
/// for exclusive reads and writes of `size_of::<WebPDecBuffer>()` bytes within a single live
/// allocation for the duration of this call, and initialized (including the `u` union variant
/// selected by `colorspace`). For each active plane, with `rows` being `height` (`Y`, `A`,
/// `RGBA`) or `(height + 1) / 2` (`U`, `V`), the plane pointer must lie within a single live
/// allocation (of size at most `isize::MAX` bytes) that extends at least `(rows - 1) * |stride|`
/// bytes forward from it when `stride >= 0`, or backward when `stride < 0`, without wrapping
/// around the address space.
pub unsafe fn webp_flip_buffer(buffer: *mut WebPDecBuffer) -> VP8StatusCode {
    // SAFETY: By `# Safety`, non-null `buffer` is aligned, initialized, and valid for exclusive
    // reads and writes for the duration of this call.
    let Some(buffer) = (unsafe { buffer.as_mut() }) else {
        return VP8StatusCode::Vp8StatusInvalidParam;
    };
    if check_dec_buffer(buffer) != VP8StatusCode::Vp8StatusOk {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }

    let (height, mode) = (buffer.height, buffer.colorspace);
    if webp_is_rgb_mode(mode) {
        // SAFETY: `webp_is_rgb_mode(mode)` selects `rgba`, which is initialized per `# Safety`.
        let buf = unsafe { &mut buffer.u.rgba };
        let Some((offset, neg_stride)) = plane_flip_params(buf.stride, height, buf.size) else {
            return VP8StatusCode::Vp8StatusInvalidParam;
        };
        // SAFETY: `check_dec_buffer` verified `buf.rgba` is non-null, and `plane_flip_params`
        // verified `offset == (height - 1) * buf.stride` fits in `isize`. By `# Safety`,
        // `buf.rgba` and `buf.rgba.offset(offset)` stay within the same single live allocation
        // covering `|offset|` bytes in the direction of `offset`.
        unsafe { flip_plane(&mut buf.rgba, &mut buf.stride, offset, neg_stride) };
    } else {
        let uv_height = ((i64::from(height) + 1) / 2) as c_int;
        // SAFETY: `!webp_is_rgb_mode(mode)` selects `yuva`, which is initialized per `# Safety`.
        let buf = unsafe { &mut buffer.u.yuva };
        let Some((y_off, y_neg)) = plane_flip_params(buf.y_stride, height, buf.y_size) else {
            return VP8StatusCode::Vp8StatusInvalidParam;
        };
        let Some((u_off, u_neg)) = plane_flip_params(buf.u_stride, uv_height, buf.u_size) else {
            return VP8StatusCode::Vp8StatusInvalidParam;
        };
        let Some((v_off, v_neg)) = plane_flip_params(buf.v_stride, uv_height, buf.v_size) else {
            return VP8StatusCode::Vp8StatusInvalidParam;
        };
        let alpha_params = if webp_is_alpha_mode(mode) && !buf.a.is_null() {
            let Some(params) = plane_flip_params(buf.a_stride, height, buf.a_size) else {
                return VP8StatusCode::Vp8StatusInvalidParam;
            };
            Some(params)
        } else {
            None
        };
        // SAFETY: `check_dec_buffer` verified `buf.y` is non-null, and `plane_flip_params`
        // verified `y_off == (height - 1) * buf.y_stride` fits in `isize`. By `# Safety`, `buf.y`
        // and `buf.y.offset(y_off)` stay within the same single live allocation covering `|y_off|`
        // bytes in the direction of `y_off`.
        unsafe { flip_plane(&mut buf.y, &mut buf.y_stride, y_off, y_neg) };
        // SAFETY: Same non-null and single-live-allocation `|offset|` guarantee for `buf.u`
        // (`uv_height` rows) as `buf.y` above.
        unsafe { flip_plane(&mut buf.u, &mut buf.u_stride, u_off, u_neg) };
        // SAFETY: Same non-null and single-live-allocation `|offset|` guarantee for `buf.v`
        // (`uv_height` rows) as `buf.y` above.
        unsafe { flip_plane(&mut buf.v, &mut buf.v_stride, v_off, v_neg) };
        if let Some((a_off, a_neg)) = alpha_params {
            // SAFETY: `buf.a` was checked non-null and `plane_flip_params` verified `a_off`; same
            // single-live-allocation `|a_off|` guarantee for `buf.a` (`height` rows) as `buf.y`.
            unsafe { flip_plane(&mut buf.a, &mut buf.a_stride, a_off, a_neg) };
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
/// If non-null, `buffer` must be properly aligned for `WebPDecBuffer` with `is_external_memory`
/// and `private_memory` initialized and valid for exclusive reads and writes for the duration of
/// this call. When `is_external_memory <= 0` and `private_memory` is non-null, `private_memory`
/// must be a live allocation from `WebPSafeMalloc` (compatible with `WebPSafeFree`), not owned by
/// any other buffer passed to `WebPFreeDecBuffer`, and unused after this call.
// SAFETY: `prefix!(WebPFreeDecBuffer)` exports a unique C ABI symbol matching the declaration in
// `src/webp/decode.h`.
#[unsafe(export_name = prefix!(WebPFreeDecBuffer))]
pub unsafe extern "C" fn WebPFreeDecBuffer(buffer: *mut WebPDecBuffer) {
    if buffer.is_null() {
        return;
    }
    // SAFETY: By `# Safety`, `buffer` is non-null and properly aligned with `is_external_memory`
    // and `private_memory` valid for reads and writes (avoiding a whole-struct `&mut` borrow that
    // would assert `colorspace` validity).
    unsafe {
        if (*buffer).is_external_memory <= 0 {
            WebPSafeFree((*buffer).private_memory as *mut c_void);
        }
        (*buffer).private_memory = ptr::null_mut();
    }
}

/// Copy 'src' into 'dst' buffer, making sure 'dst' is not marked as owner of the
/// memory (still held by 'src'). No pixels are copied.
pub unsafe fn webp_copy_dec_buffer(src: *const WebPDecBuffer, dst: *mut WebPDecBuffer) {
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
        webp_copy_dec_buffer, webp_copy_dec_buffer_pixels, webp_grab_dec_buffer, WebPFreeDecBuffer,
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
        unsafe { webp_copy_dec_buffer(&*src, &mut *dst) };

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

    #[gtest]
    fn test_check_dec_buffer_overflow_and_invalid_dims() -> Result<()> {
        let mut dummy = 0u8;
        let ptr = &raw mut dummy;
        for (width, height, stride, size) in [
            (0, 4, 16, 64),
            (4, 0, 16, 64),
            (-1, 4, 16, 64),
            (4, -1, 16, 64),
            (c_int::MAX, 4, c_int::MAX, usize::MAX),
            (4, c_int::MAX, c_int::MIN, 100),
            (1, c_int::MAX, c_int::MAX, 100),
        ] {
            let mut buffer = BufferGuard::new();
            buffer.colorspace = WebpCspMode::MODE_RGBA;
            buffer.is_external_memory = 1;
            (buffer.width, buffer.height) = (width, height);
            // SAFETY: `MODE_RGBA` selects `rgba`.
            let rgba = unsafe { &mut buffer.u.rgba };
            (rgba.rgba, rgba.stride, rgba.size) = (ptr, stride, size);
            verify_that!(
                super::check_dec_buffer(&buffer),
                eq(VP8StatusCode::Vp8StatusInvalidParam)
            )?;
        }

        let mut min_stride_ok = BufferGuard::new();
        min_stride_ok.colorspace = WebpCspMode::MODE_RGBA;
        min_stride_ok.is_external_memory = 1;
        (min_stride_ok.width, min_stride_ok.height) = (4, 2);
        // SAFETY: `MODE_RGBA` selects `rgba`.
        let rgba = unsafe { &mut min_stride_ok.u.rgba };
        (rgba.rgba, rgba.stride, rgba.size) = (ptr, c_int::MIN, (1usize << 31) + 16);
        verify_that!(super::check_dec_buffer(&min_stride_ok), eq(VP8StatusCode::Vp8StatusOk))?;

        let mut yuv = BufferGuard::new();
        yuv.colorspace = WebpCspMode::MODE_YUV;
        yuv.is_external_memory = 1;
        (yuv.width, yuv.height) = (c_int::MAX, c_int::MAX);
        // SAFETY: `MODE_YUV` selects `yuva`.
        let yuva = unsafe { &mut yuv.u.yuva };
        (yuva.y, yuva.u, yuva.v) = (ptr, ptr, ptr);
        (yuva.y_stride, yuva.u_stride, yuva.v_stride) = (c_int::MAX, 1 << 30, 1 << 30);
        (yuva.y_size, yuva.u_size, yuva.v_size) = (100, 100, 100);
        verify_that!(super::check_dec_buffer(&yuv), eq(VP8StatusCode::Vp8StatusInvalidParam))?;
        Ok(())
    }

    // Guards the `(width + 1) / 2` and `(height + 1) / 2` overflow fix in `allocate_buffer`
    // (which previously panicked under overflow checks at `c_int::MAX`).
    #[gtest]
    fn test_allocate_yuv_max_dims_returns_out_of_memory() -> Result<()> {
        for mode in [WebpCspMode::MODE_YUV, WebpCspMode::MODE_YUVA] {
            let mut buffer = BufferGuard::new();
            buffer.colorspace = mode;
            // SAFETY: `buffer` is a valid initialized `WebPDecBuffer`.
            let status = unsafe {
                webp_allocate_dec_buffer(c_int::MAX, c_int::MAX, ptr::null(), &mut *buffer)
            };
            verify_that!(status, eq(VP8StatusCode::Vp8StatusOutOfMemory))?;
        }
        Ok(())
    }

    #[gtest]
    fn test_flip_buffer_validation_and_round_trip() -> Result<()> {
        // SAFETY: Null pointers are rejected by `webp_flip_buffer`.
        let null_status = unsafe { super::webp_flip_buffer(ptr::null_mut()) };
        verify_that!(null_status, eq(VP8StatusCode::Vp8StatusInvalidParam))?;

        let mut invalid = BufferGuard::new();
        invalid.colorspace = WebpCspMode::MODE_RGBA;
        invalid.is_external_memory = 1;
        (invalid.width, invalid.height) = (4, 1);
        let mut row = [0u8; 16];
        // SAFETY: `MODE_RGBA` selects `rgba`.
        let rgba = unsafe { &mut invalid.u.rgba };
        (rgba.rgba, rgba.stride, rgba.size) = (row.as_mut_ptr(), c_int::MIN, row.len());
        // SAFETY: `invalid` is valid, `height == 1` requires 0 bytes of inter-row offset, and
        // `c_int::MIN` stride is rejected by `plane_flip_params::checked_neg`.
        let status = unsafe { super::webp_flip_buffer(&mut *invalid) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusInvalidParam))?;
        // SAFETY: `MODE_RGBA` selects `rgba`.
        verify_that!(unsafe { invalid.u.rgba.stride }, eq(c_int::MIN))?;

        let mut buffer = BufferGuard::new();
        buffer.colorspace = WebpCspMode::MODE_YUVA;
        // SAFETY: `buffer` is a valid initialized `WebPDecBuffer`.
        let status = unsafe { webp_allocate_dec_buffer(10, 5, ptr::null(), &mut *buffer) };
        verify_that!(status, eq(VP8StatusCode::Vp8StatusOk))?;
        // SAFETY: `MODE_YUVA` selects `yuva`.
        let yuva = unsafe { &buffer.u.yuva };
        let orig = (yuva.y, yuva.u, yuva.v, yuva.a);

        // SAFETY: `buffer` holds a valid `MODE_YUVA` allocation.
        verify_that!(
            unsafe { super::webp_flip_buffer(&mut *buffer) },
            eq(VP8StatusCode::Vp8StatusOk)
        )?;
        // SAFETY: `MODE_YUVA` selects `yuva` and `orig` planes have sizes >= `(rows - 1) * stride`.
        unsafe {
            let yuva = &buffer.u.yuva;
            verify_that!(
                (yuva.y_stride, yuva.u_stride, yuva.v_stride, yuva.a_stride),
                eq((-10, -5, -5, -10))
            )?;
            verify_that!(
                (yuva.y, yuva.u, yuva.v, yuva.a),
                eq((orig.0.add(4 * 10), orig.1.add(2 * 5), orig.2.add(2 * 5), orig.3.add(4 * 10)))
            )?;
        }
        // SAFETY: `buffer` holds a valid flipped `MODE_YUVA` allocation.
        verify_that!(
            unsafe { super::webp_flip_buffer(&mut *buffer) },
            eq(VP8StatusCode::Vp8StatusOk)
        )?;
        // SAFETY: `MODE_YUVA` selects `yuva`.
        let yuva = unsafe { &buffer.u.yuva };
        verify_that!((yuva.y_stride, (yuva.y, yuva.u, yuva.v, yuva.a)), eq((10, orig)))?;
        Ok(())
    }

    #[gtest]
    fn test_free_dec_buffer_null_and_external() -> Result<()> {
        // SAFETY: Null pointers are handled as a no-op by `WebPFreeDecBuffer`.
        unsafe { WebPFreeDecBuffer(ptr::null_mut()) };
        let mut buffer = BufferGuard::new();
        let mut external = 0u8;
        buffer.is_external_memory = 1;
        buffer.private_memory = &raw mut external;
        // SAFETY: `buffer` is valid and `is_external_memory > 0`, so `private_memory` is not freed.
        unsafe { WebPFreeDecBuffer(&mut *buffer) };
        verify_that!(buffer.private_memory.is_null(), eq(true))?;
        Ok(())
    }
}
