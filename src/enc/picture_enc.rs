// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! WebPPicture class basis

#![allow(edition_2024_expr_fragment_specifier)]

use crate::enc::{
    webp_encoding_set_error, WebPEncode, WebPPictureImportRGB, WebPPictureImportRGBA,
};
#[cfg(not(feature = "webp_reduce_csp"))]
use crate::enc::{WebPPictureImportBGR, WebPPictureImportBGRA};
use crate::utils::{check_stride, webp_align, webp_safe_free, webp_safe_malloc, WEBP_ALIGN_CST};
use crate::webp::encode::{
    webp_config_preset, webp_picture_init, WebPConfig, WebPEncCSP, WebPEncodingError,
    WebPMemoryWriter, WebPPicture, WebPPreset, WEBP_ENCODER_ABI_VERSION,
};
use crate::webp::types::webp_abi_is_incompatible;
use libc::{c_float, c_int, c_void, memcpy, size_t, INT_MAX};
use std::mem::size_of;
use std::ptr;

//------------------------------------------------------------------------------
// WebPPicture
//------------------------------------------------------------------------------

unsafe extern "C" fn dummy_writer(
    data: *const u8,
    data_size: size_t,
    picture: *const WebPPicture,
) -> c_int {
    1
}

/// Internal, version-checked, entry point
#[must_use]
#[unsafe(export_name = prefix!(WebPPictureInitInternal))]
pub unsafe extern "C" fn WebPPictureInitInternal(
    picture: *mut WebPPicture,
    version: c_int,
) -> c_int {
    if webp_abi_is_incompatible(version, WEBP_ENCODER_ABI_VERSION) {
        return 0; // caller/system version mismatch!
    }
    if !picture.is_null() {
        // SAFETY: `picture` was checked non-null above; caller guarantees it is valid for writes
        // and properly aligned for `WebPPicture`.
        unsafe {
            ptr::write(picture, WebPPicture { writer: Some(dummy_writer), ..Default::default() });
        }
        // SAFETY: `picture` is valid and initialized above.
        unsafe {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncOk);
        }
    }
    1
}

//------------------------------------------------------------------------------

/// Returns true if 'ptr' is NULL, or if its stride and memory bounds are valid for
/// a plane of size width x height with 'step' bytes per pixel, false otherwise.
fn check_memory_bounds(
    ptr: *const c_void,
    mut stride: c_int,
    step: c_int,
    width: c_int,
    height: c_int,
) -> bool {
    if ptr.is_null() {
        return true;
    }
    if width <= 0 || height <= 0 || step <= 0 {
        return false;
    }
    if stride > INT_MAX / step || stride < -INT_MAX / step {
        return false;
    }
    stride *= step;
    if !check_stride(stride, step, width) {
        return false;
    }

    let abs_stride = if stride < 0 { -(stride as i64) as u64 } else { stride as u64 };
    let row_span = (height - 1) as u64 * abs_stride;
    let width_bytes = width as u64 * step as u64;

    // Check that the total plane size fits in addressable limits (PTRDIFF_MAX).
    if row_span > (isize::MAX as u64) - width_bytes {
        return false;
    }

    let total_bytes = row_span + width_bytes;
    let addr = ptr as usize;

    if stride >= 0 {
        if addr > usize::MAX - (total_bytes as usize) {
            return false;
        }
    } else {
        if addr < (row_span as usize) {
            return false;
        }
        if addr > usize::MAX - (width_bytes as usize) {
            return false;
        }
    }
    true
}

/// misc utils for picture_*.c:
/// Returns true if 'picture' is non-NULL and dimensions/colorspace are within
/// their valid ranges. If returning false, the 'error_code' in 'picture' is
/// updated.
#[must_use]
pub unsafe fn webp_validate_picture(picture: *const WebPPicture) -> c_int {
    if picture.is_null() {
        return 0;
    }
    if unsafe {
        (*picture).width <= 0
            || (*picture).width > INT_MAX / 4
            || (*picture).height <= 0
            || (*picture).height > INT_MAX / 4
    } {
        return unsafe {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorBadDimension)
        };
    }
    // TODO: b/425837989 - Direct enum comparison causes UB, because tests are setting enum
    // value to `-1`, which Rust can't interpret as an enum value. This line reads colorspace
    // directly from memory as a c_int.
    let colorspace = unsafe { *(&((*picture).colorspace) as *const _ as *const c_int) };
    let yuv420 = WebPEncCSP::WebpYuv420 as c_int;
    let yuv420a = WebPEncCSP::WebpYuv420aOrWebpCspAlphaBit as c_int;
    if colorspace != yuv420 && colorspace != yuv420a {
        return unsafe {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorInvalidConfiguration)
        };
    }
    // If buffers are provided, validate their strides and memory bounds.
    unsafe {
        if (*picture).use_argb != 0 {
            if !check_memory_bounds(
                (*picture).argb as *const c_void,
                (*picture).argb_stride,
                size_of::<u32>() as c_int,
                (*picture).width,
                (*picture).height,
            ) {
                return webp_encoding_set_error(
                    picture,
                    WebPEncodingError::Vp8EncErrorBadDimension,
                );
            }
        } else {
            // If YUV planes are provided, validate Y, U/V (subsampled by 2 in each
            // dimension for YUV420), and alpha strides and check that each plane fits
            // in memory.
            let uv_width = ((*picture).width + 1) >> 1;
            let uv_height = ((*picture).height + 1) >> 1;
            if !check_memory_bounds(
                (*picture).y as *const c_void,
                (*picture).y_stride,
                /* step= */ 1,
                (*picture).width,
                (*picture).height,
            ) || !check_memory_bounds(
                (*picture).u as *const c_void,
                (*picture).uv_stride,
                /* step= */ 1,
                uv_width,
                uv_height,
            ) || !check_memory_bounds(
                (*picture).v as *const c_void,
                (*picture).uv_stride,
                /* step= */ 1,
                uv_width,
                uv_height,
            ) || !check_memory_bounds(
                (*picture).a as *const c_void,
                (*picture).a_stride,
                /* step= */ 1,
                (*picture).width,
                (*picture).height,
            ) {
                return webp_encoding_set_error(
                    picture,
                    WebPEncodingError::Vp8EncErrorBadDimension,
                );
            }
        }
    }
    1
}

/// Same as WebPValidatePicture, but additionally checks that the required plane
/// buffers (argb if use_argb, or y/u/v if !use_argb, as well as a if
/// colorspace has WEBP_CSP_ALPHA_BIT) are non-NULL.
/// If returning false, the 'error_code' in 'picture' is updated.
/// If use_argb is true, only the argb buffer is checked. If use_argb is false,
/// the y, u, and v buffers are checked, and a is checked if colorspace has
/// WEBP_CSP_ALPHA_BIT.
#[must_use]
pub unsafe fn webp_validate_allocated_picture(picture: *const WebPPicture) -> c_int {
    if unsafe { webp_validate_picture(picture) } == 0 {
        return 0;
    }
    unsafe {
        if (*picture).use_argb != 0 {
            if (*picture).argb.is_null() {
                return webp_encoding_set_error(
                    picture,
                    WebPEncodingError::Vp8EncErrorNullParameter,
                );
            }
        } else {
            if (*picture).y.is_null() || (*picture).u.is_null() || (*picture).v.is_null() {
                return webp_encoding_set_error(
                    picture,
                    WebPEncodingError::Vp8EncErrorNullParameter,
                );
            }
            if ((*picture).colorspace as c_int & WebPEncCSP::WEBP_CSP_ALPHA_BIT as c_int) != 0
                && (*picture).a.is_null()
            {
                return webp_encoding_set_error(
                    picture,
                    WebPEncodingError::Vp8EncErrorNullParameter,
                );
            }
        }
    }
    1
}

fn webp_picture_reset_buffer_argb(picture: &mut WebPPicture) {
    picture.memory_argb_ = ptr::null_mut();
    picture.argb = ptr::null_mut();
    picture.argb_stride = 0;
}

fn webp_picture_reset_buffer_yuva(picture: &mut WebPPicture) {
    picture.memory_ = ptr::null_mut();
    picture.y = ptr::null_mut();
    picture.u = ptr::null_mut();
    picture.v = ptr::null_mut();
    picture.a = ptr::null_mut();
    picture.y_stride = 0;
    picture.uv_stride = 0;
    picture.a_stride = 0;
}

/// Remove reference to the ARGB/YUVA buffer (doesn't free anything).
pub unsafe fn webp_picture_reset_buffers(picture: *mut WebPPicture) {
    unsafe {
        webp_picture_reset_buffer_argb(&mut *picture);
        webp_picture_reset_buffer_yuva(&mut *picture);
    }
}

/// Allocates ARGB buffer according to set width/height (previous one is
/// always free'd). Preserves the YUV(A) buffer. Returns false in case of error
/// (invalid param, out-of-memory).
#[must_use]
pub unsafe fn webp_picture_alloc_argb(picture: *mut WebPPicture) -> c_int {
    debug_assert!(!picture.is_null());

    unsafe {
        webp_safe_free((*picture).memory_argb_);
        webp_picture_reset_buffer_argb(&mut *picture);
    }

    if unsafe { webp_validate_picture(picture) } == 0 {
        return 0;
    }

    let (width, memory) = unsafe {
        let width = (*picture).width;
        let height = (*picture).height;
        let argb_size = width as u64 * height as u64;

        // allocate a new buffer.
        (width, webp_safe_malloc(argb_size + WEBP_ALIGN_CST as u64, size_of::<u32>()))
    };
    if memory.is_null() {
        return unsafe {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorOutOfMemory)
        };
    }
    unsafe {
        (*picture).memory_argb_ = memory;
        (*picture).argb = webp_align(memory) as *mut u32;
        (*picture).argb_stride = width;
    }
    1
}

/// Allocates YUVA buffer according to set width/height (previous one is always
/// free'd). Uses picture->csp to determine whether an alpha buffer is needed.
/// Preserves the ARGB buffer.
/// Returns false in case of error (invalid param, out-of-memory).
#[must_use]
pub unsafe fn webp_picture_alloc_yuva(picture: *mut WebPPicture) -> c_int {
    debug_assert!(!picture.is_null());

    unsafe {
        webp_safe_free((*picture).memory_);
        webp_picture_reset_buffer_yuva(&mut *picture);

        if webp_validate_picture(picture) == 0 {
            return 0;
        }

        let has_alpha =
            (*picture).colorspace as c_int & WebPEncCSP::WebpYuv420aOrWebpCspAlphaBit as c_int;
        let width = (*picture).width;
        let height = (*picture).height;
        let y_stride = width;
        let uv_width = (width + 1) >> 1;
        let uv_height = (height + 1) >> 1;
        let uv_stride = uv_width;

        // alpha
        let a_width = if has_alpha != 0 { width } else { 0 };
        let a_stride = a_width;
        let y_size = y_stride as u64 * height as u64;
        let uv_size = uv_stride as u64 * uv_height as u64;
        let a_size = a_stride as u64 * height as u64;

        let total_size = y_size + a_size + 2 * uv_size;

        // allocate a new buffer.
        let mut mem = webp_safe_malloc(total_size, size_of::<u8>()) as *mut u8;
        if mem.is_null() {
            return webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorOutOfMemory);
        }

        // From now on, we're in the clear, we can no longer fail...
        (*picture).memory_ = mem as *mut c_void;
        (*picture).y_stride = y_stride;
        (*picture).uv_stride = uv_stride;
        (*picture).a_stride = a_stride;

        // TODO(skal): we could align the y/u/v planes and adjust stride.
        (*picture).y = mem;
        mem = mem.add(y_size as usize);

        (*picture).u = mem;
        mem = mem.add(uv_size as usize);
        (*picture).v = mem;
        mem = mem.add(uv_size as usize);

        if a_size > 0 {
            (*picture).a = mem;
            mem = mem.add(a_size as usize);
        }
        1
    }
}

/// Convenience allocation / deallocation based on picture->width/height:
/// Allocate y/u/v buffers as per colorspace/width/height specification.
/// Note! This function will free the previous buffer if needed.
/// Returns false in case of memory error.
#[must_use]
#[unsafe(export_name = prefix!(WebPPictureAlloc))]
pub unsafe extern "C" fn WebPPictureAlloc(picture: *mut WebPPicture) -> c_int {
    if !picture.is_null() {
        unsafe {
            WebPPictureFree(picture); // erase previous buffer

            if (*picture).use_argb == 0 {
                return webp_picture_alloc_yuva(picture);
            } else {
                return webp_picture_alloc_argb(picture);
            }
        }
    }
    1
}

/// Release the memory allocated by WebPPictureAlloc() or WebPPictureImport*().
/// Note that this function does _not_ free the memory used by the 'picture'
/// object itself.
/// Besides memory (which is reclaimed) all other fields of 'picture' are
/// preserved.
#[unsafe(export_name = prefix!(WebPPictureFree))]
pub unsafe extern "C" fn WebPPictureFree(picture: *mut WebPPicture) {
    if !picture.is_null() {
        unsafe {
            webp_safe_free((*picture).memory_);
            webp_safe_free((*picture).memory_argb_);
            webp_picture_reset_buffers(&mut *picture);
        }
    }
}

//------------------------------------------------------------------------------
// WebPMemoryWriter: Write-to-memory

/// The following must be called first before any use.
#[unsafe(export_name = prefix!(WebPMemoryWriterInit))]
pub unsafe extern "C" fn WebPMemoryWriterInit(writer: *mut WebPMemoryWriter) {
    unsafe {
        (*writer).mem = ptr::null_mut();
        (*writer).size = 0;
        (*writer).max_size = 0;
    }
}

/// The custom writer to be used with WebPMemoryWriter as custom_ptr. Upon
/// completion, writer.mem and writer.size will hold the coded data.
/// writer.mem must be freed by calling WebPMemoryWriterClear.
#[must_use]
#[unsafe(export_name = prefix!(WebPMemoryWrite))]
pub unsafe extern "C" fn WebPMemoryWrite(
    data: *const u8,
    data_size: size_t,
    picture: *const WebPPicture,
) -> c_int {
    let w = unsafe { (*picture).custom_ptr as *mut WebPMemoryWriter };
    if w.is_null() {
        return 1;
    }
    let w = unsafe { &mut *w };
    let next_size = w.size as u64 + data_size as u64;
    if next_size > w.max_size as u64 {
        let mut next_max_size = 2u64 * w.max_size as u64;
        if next_max_size < next_size {
            next_max_size = next_size;
        }
        if next_max_size < 8192u64 {
            next_max_size = 8192u64;
        }
        let new_mem = webp_safe_malloc(next_max_size, 1) as *mut u8;
        if new_mem.is_null() {
            return 0;
        }
        if w.size > 0 {
            unsafe {
                memcpy(new_mem as *mut c_void, w.mem as *const c_void, w.size);
            }
        }
        webp_safe_free(w.mem as *mut c_void);
        w.mem = new_mem;
        // down-cast is ok, thanks to WebPSafeMalloc
        w.max_size = next_max_size as size_t;
    }
    if data_size > 0 {
        unsafe {
            memcpy(w.mem.add(w.size) as *mut c_void, data as *const c_void, data_size);
        }
        w.size += data_size;
    }
    1
}

/// The following must be called to deallocate writer->mem memory. The 'writer'
/// object itself is not deallocated.
#[unsafe(export_name = prefix!(WebPMemoryWriterClear))]
pub unsafe extern "C" fn WebPMemoryWriterClear(writer: *mut WebPMemoryWriter) {
    if !writer.is_null() {
        unsafe {
            webp_safe_free((*writer).mem as *mut c_void);
            WebPMemoryWriterInit(writer);
        }
    }
}

//------------------------------------------------------------------------------
// Simplest high-level calls:

type Importer =
    unsafe extern "C" fn(picture: *mut WebPPicture, data: *const u8, stride: c_int) -> c_int;

/// Encodes an image buffer using `import` and writes the output buffer pointer to `output`.
///
/// # Safety
///
/// The caller must ensure that, for the duration of the call:
/// - `output` is either null or properly aligned for `*mut u8`, dereferenceable for writes of
///   `size_of::<*mut u8>()` bytes within a single live allocation, exclusively writable (not
///   aliasing `rgba` or any other live reference), and not concurrently accessed.
/// - Unless `output` is null or `rgba`/`width`/`height`/`stride` are rejected by `import` before
///   reading (e.g., `rgba` is null, `width <= 0`, `height <= 0`, or `stride` is too small for
///   `width`), `rgba` is valid for reads by `import` for `width` x `height` pixels with row
///   stride `stride` bytes within a single live allocation, initialized, and not concurrently
///   mutated.
/// - `import` is a valid `Importer` for the given `rgba` format that leaves `picture` valid for
///   `WebPEncode` and `WebPPictureFree`.
#[must_use]
unsafe fn encode(
    rgba: *const u8,
    width: c_int,
    height: c_int,
    stride: c_int,
    import: Importer,
    quality_factor: c_float,
    lossless: c_int,
    output: *mut *mut u8,
) -> size_t {
    let mut pic = WebPPicture::default();
    let mut config = WebPConfig::default();
    let mut wrt = WebPMemoryWriter::default();

    if output.is_null() {
        return 0;
    }

    if webp_config_preset(&mut config, WebPPreset::WebpPresetDefault, quality_factor) == 0
        || webp_picture_init(&mut pic) == 0
    {
        return 0; // shouldn't happen, except if system installation is broken
    }

    config.lossless = (lossless != 0) as c_int;
    pic.use_argb = (lossless != 0) as c_int;
    pic.width = width;
    pic.height = height;
    pic.writer = Some(WebPMemoryWrite);
    pic.custom_ptr = &mut wrt as *mut WebPMemoryWriter as *mut c_void;

    // SAFETY: `pic` is initialized and exclusively borrowed; by `# Safety`, `import` and `rgba`
    // are valid for `width` x `height` with `stride`.
    let imported = unsafe { import(&mut pic, rgba, stride) != 0 };
    // SAFETY: `config` and `pic` are initialized (`pic.custom_ptr` points to live `wrt` for the
    // duration of `WebPEncode`), and `pic` is exclusively borrowed.
    let ok = imported && unsafe { WebPEncode(&config, &mut pic) != 0 };
    // SAFETY: `pic` is initialized and exclusively borrowed.
    unsafe { WebPPictureFree(&mut pic) };
    if !ok {
        // SAFETY: `wrt` is initialized and exclusively borrowed.
        unsafe { WebPMemoryWriterClear(&mut wrt) };
        // SAFETY: `output` was checked non-null above; by `# Safety`, it is aligned,
        // dereferenceable for writes of `size_of::<*mut u8>()` bytes, and exclusively writable.
        unsafe { *output = ptr::null_mut() };
        return 0;
    }
    // SAFETY: `output` was checked non-null above; by `# Safety`, it is aligned,
    // dereferenceable for writes of `size_of::<*mut u8>()` bytes, and exclusively writable.
    unsafe { *output = wrt.mem };
    wrt.size
}

macro_rules! encode_func {
    ($name:ident, $importer:expr) => {
        /// Returns the size of the compressed data (pointed to by *out), or 0 if
        /// an error occurred. The compressed data must be released by the caller
        /// using the call 'WebPFree(*out)'.
        /// These functions compress using the lossy format, and the quality factor 'q'
        /// can go from 0 (smaller output, lower quality) to 100 (best quality,
        /// larger output).
        ///
        /// # Safety
        ///
        /// The caller must ensure that, for the duration of the call:
        /// - `out` is either null or properly aligned for `*mut u8`, dereferenceable for writes of
        ///   `size_of::<*mut u8>()` bytes within a single live allocation, exclusively writable
        ///   (not aliasing `in_` or any other live reference), and not concurrently accessed.
        /// - Unless `out` is null or `in_`/`w`/`h`/`bps` are rejected by `$importer` before
        ///   reading (e.g., `in_` is null, `w <= 0`, `h <= 0`, or `bps` is smaller than one row),
        ///   `in_` is valid for reads of `w` x `h` pixels in the format expected by `$importer`
        ///   with row stride `bps` bytes within a single live allocation, initialized, and not
        ///   concurrently mutated.
        #[must_use]
        #[unsafe(export_name = prefix!($name))]
        pub unsafe extern "C" fn $name(
            in_: *const u8,
            w: c_int,
            h: c_int,
            bps: c_int,
            q: c_float,
            out: *mut *mut u8,
        ) -> size_t {
            // SAFETY: By `# Safety`, `in_` and `out` satisfy `encode`'s preconditions for
            // `$importer`.
            unsafe { encode(in_, w, h, bps, $importer, q, 0, out) }
        }
    };
}

encode_func!(WebPEncodeRGB, WebPPictureImportRGB);
encode_func!(WebPEncodeRGBA, WebPPictureImportRGBA);
#[cfg(not(feature = "webp_reduce_csp"))]
encode_func!(WebPEncodeBGR, WebPPictureImportBGR);
#[cfg(not(feature = "webp_reduce_csp"))]
encode_func!(WebPEncodeBGRA, WebPPictureImportBGRA);

const LOSSLESS_DEFAULT_QUALITY: c_float = 70.0;
macro_rules! lossless_encode_func {
    ($name:ident, $importer:expr) => {
        /// These functions are the equivalent of the lossy ones above (WebPEncodeRGB,
        /// etc.), but compressing in a lossless manner. Files are usually larger than
        /// lossy format, but will not suffer any compression loss.
        /// Note these functions, like the lossy versions, use the library's default
        /// settings. For lossless this means 'exact' is disabled. RGB values in fully
        /// transparent areas (that is, areas with alpha values equal to 0) will be
        /// modified to improve compression. To avoid this, use WebPEncode() and set
        /// WebPConfig::exact to 1.
        ///
        /// # Safety
        ///
        /// The caller must ensure that, for the duration of the call:
        /// - `out` is either null or properly aligned for `*mut u8`, dereferenceable for writes of
        ///   `size_of::<*mut u8>()` bytes within a single live allocation, exclusively writable
        ///   (not aliasing `in_` or any other live reference), and not concurrently accessed.
        /// - Unless `out` is null or `in_`/`w`/`h`/`bps` are rejected by `$importer` before
        ///   reading (e.g., `in_` is null, `w <= 0`, `h <= 0`, or `bps` is smaller than one row),
        ///   `in_` is valid for reads of `w` x `h` pixels in the format expected by `$importer`
        ///   with row stride `bps` bytes within a single live allocation, initialized, and not
        ///   concurrently mutated.
        #[must_use]
        #[unsafe(export_name = prefix!($name))]
        pub unsafe extern "C" fn $name(
            in_: *const u8,
            w: c_int,
            h: c_int,
            bps: c_int,
            out: *mut *mut u8,
        ) -> size_t {
            // SAFETY: By `# Safety`, `in_` and `out` satisfy `encode`'s preconditions for
            // `$importer`.
            unsafe { encode(in_, w, h, bps, $importer, LOSSLESS_DEFAULT_QUALITY, 1, out) }
        }
    };
}

lossless_encode_func!(WebPEncodeLosslessRGB, WebPPictureImportRGB);
lossless_encode_func!(WebPEncodeLosslessRGBA, WebPPictureImportRGBA);
#[cfg(not(feature = "webp_reduce_csp"))]
lossless_encode_func!(WebPEncodeLosslessBGR, WebPPictureImportBGR);
#[cfg(not(feature = "webp_reduce_csp"))]
lossless_encode_func!(WebPEncodeLosslessBGRA, WebPPictureImportBGRA);

//------------------------------------------------------------------------------
