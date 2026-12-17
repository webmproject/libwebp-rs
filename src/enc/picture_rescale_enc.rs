// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
// WebPPicture tools: copy, crop, rescaling and view.
//
// Author: Skal (pascal.massimino@gmail.com)

use crate::dsp::{WebPInitAlphaProcessing, WebPMultARGBRows, WebPMultRows};
use crate::enc::picture_enc::{webp_picture_reset_buffers, webp_validate_allocated_picture};
use crate::enc::webp_enc::webp_encoding_set_error;
use crate::enc::WebPPictureAlloc;
use crate::utils::{
    webp_align, webp_rescaler_export, webp_rescaler_init, RescalerT, WebPCopyPlane, WebPRescaler,
    WebPRescalerGetScaledDimensions, WebPRescalerImport, WebPRescalerWorkSize, WebPSafeFree,
    WebPSafeMalloc, WEBP_ALIGN_CST, WEBP_RESCALER_ONE,
};
use crate::webp::encode::{WebPEncodingError, WebPPicture};
use libc::{c_int, c_void};
use std::mem::MaybeUninit;
use std::ptr;

#[inline(always)]
fn halve(x: c_int) -> c_int {
    (x + 1) >> 1
}

#[inline(always)]
fn plane_offset(row: c_int, stride: c_int, col: c_int) -> isize {
    row as isize * stride as isize + col as isize
}

/// Grab the 'specs' (writer, *opaque, width, height...) from 'src' and copy them
/// into 'dst'. Mark 'dst' as not owning any memory.
///
/// # Safety
/// For the duration of the call:
/// - `src` must be non-null, properly aligned for `WebPPicture`, and point to a live, initialized
///   `WebPPicture` valid for reads.
/// - `dst` must be non-null, properly aligned for `WebPPicture`, and valid for writes of
///   `size_of::<WebPPicture>()` bytes.
///
/// On return, `*dst` contains a shallow copy of `*src` with `memory_` and `memory_argb_` reset
/// to null.
unsafe fn picture_grab_specs(src: *const WebPPicture, dst: *mut WebPPicture) {
    // SAFETY: Caller guarantees `src` is valid for reads of `WebPPicture` and `dst` is valid for
    // writes of `WebPPicture` (`ptr::copy` permits overlap); after copying, `dst` is initialized
    // and valid for `webp_picture_reset_buffers`.
    unsafe {
        debug_assert!(!src.is_null() && !dst.is_null());
        ptr::copy(src, dst, 1);
        webp_picture_reset_buffers(dst);
    }
}

//------------------------------------------------------------------------------

/// Adjust top-left corner to chroma sample position.
fn snap_top_left_position(pic: &WebPPicture, left: &mut c_int, top: &mut c_int) {
    if pic.use_argb == 0 {
        *left &= !1;
        *top &= !1;
    }
}

/// Adjust top-left corner and verify that the sub-rectangle is valid.
///
/// When returning `true` (after snapping `*left` and `*top` to even values if
/// `pic.use_argb == 0`), `*left >= 0`, `*top >= 0`, `width > 0`, `height > 0`,
/// `*left + width <= pic.width`, and `*top + height <= pic.height` hold without `c_int`
/// overflow.
#[must_use]
fn adjust_and_check_rectangle(
    pic: &WebPPicture,
    left: &mut c_int,
    top: &mut c_int,
    width: c_int,
    height: c_int,
) -> bool {
    snap_top_left_position(pic, left, top);
    if *left < 0 || *top < 0 {
        return false;
    }
    if width <= 0 || height <= 0 {
        return false;
    }
    if left.checked_add(width).is_none_or(|end| end > pic.width) {
        return false;
    }
    if top.checked_add(height).is_none_or(|end| end > pic.height) {
        return false;
    }
    true
}

/// Copy the pixels of *src into *dst, using WebPPictureAlloc. Upon return, *dst
/// will fully own the copied pixels (this is not a view). The 'dst' picture need
/// not be initialized as its content is overwritten.
/// Returns false in case of memory allocation error.
#[unsafe(export_name = prefix!(WebPPictureCopy))]
#[must_use]
#[cfg(not(feature = "webp_reduce_size"))]
pub unsafe extern "C" fn WebPPictureCopy(src: *const WebPPicture, dst: *mut WebPPicture) -> c_int {
    unsafe {
        if src.is_null() || dst.is_null() {
            return 0;
        }
        if src == dst {
            return 1;
        }
        if webp_validate_allocated_picture(src) == 0 {
            return 0;
        }

        picture_grab_specs(src, dst);
        if WebPPictureAlloc(dst) == 0 {
            return 0;
        }

        if (*src).use_argb == 0 {
            WebPCopyPlane(
                (*src).y,
                (*src).y_stride,
                (*dst).y,
                (*dst).y_stride,
                (*dst).width,
                (*dst).height,
            );
            WebPCopyPlane(
                (*src).u,
                (*src).uv_stride,
                (*dst).u,
                (*dst).uv_stride,
                halve((*dst).width),
                halve((*dst).height),
            );
            WebPCopyPlane(
                (*src).v,
                (*src).uv_stride,
                (*dst).v,
                (*dst).uv_stride,
                halve((*dst).width),
                halve((*dst).height),
            );
            if !(*dst).a.is_null() {
                WebPCopyPlane(
                    (*src).a,
                    (*src).a_stride,
                    (*dst).a,
                    (*dst).a_stride,
                    (*dst).width,
                    (*dst).height,
                );
            }
        } else {
            WebPCopyPlane(
                (*src).argb as *const u8,
                4 * (*src).argb_stride,
                (*dst).argb as *mut u8,
                4 * (*dst).argb_stride,
                4 * (*dst).width,
                (*dst).height,
            );
        }
        1
    }
}

/// Returns true if the 'picture' is actually a view and therefore does
/// not own the memory for pixels.
#[unsafe(export_name = prefix!(WebPPictureIsView))]
pub unsafe extern "C" fn WebPPictureIsView(picture: *const WebPPicture) -> c_int {
    unsafe {
        if picture.is_null() {
            return 0;
        }
        if (*picture).use_argb != 0 {
            return ((*picture).memory_argb_.is_null()) as c_int;
        }
        ((*picture).memory_.is_null()) as c_int
    }
}

/// Extracts a view from 'src' picture into 'dst'. The rectangle for the view
/// is defined by the top-left corner pixel coordinates (left, top) as well
/// as its width and height. This rectangle must be fully be comprised inside
/// the 'src' source picture. If the source picture uses the YUV420 colorspace,
/// the top and left coordinates will be snapped to even values.
/// Picture 'src' must out-live 'dst' picture. Self-extraction of view is allowed
/// ('src' equal to 'dst') as a mean of fast-cropping (but note that doing so,
/// the original dimension will be lost). Picture 'dst' need not be initialized
/// with WebPPictureInit() if it is different from 'src', since its content will
/// be overwritten.
/// Returns false in case of invalid parameters.
///
/// # Safety
/// - If `src` or `dst` is null, this function returns `0` without dereferencing either pointer.
/// - Otherwise, for the duration of the call:
///   - When `src != dst`: `src` and `dst` must point to non-overlapping `WebPPicture` allocations;
///     `src` must be properly aligned and point to a live, initialized `WebPPicture` valid for
///     reads (and derived from a pointer with exclusive write provenance when validation can fail
///     while `(*src).error_code == WebPEncodingError::Vp8EncOk`, since
///     `webp_validate_allocated_picture` calls `webp_encoding_set_error` on `src`; otherwise not
///     mutated during the call), and `dst` must be properly aligned and valid for exclusive reads
///     and writes of `size_of::<WebPPicture>()` bytes (`dst` need not be initialized beforehand
///     when the rectangle is valid, as `picture_grab_specs` overwrites `*dst`).
///   - When `src == dst`: `src` and `dst` must refer to the same live, initialized, properly
///     aligned `WebPPicture` valid for exclusive reads and writes.
/// - Whenever `adjust_and_check_rectangle` succeeds (after snapping `left`/`top` to even values
///   when `(*src).use_argb == 0`), the active source plane pointers (`y`, `u`, `v`, and `a` if
///   non-null when `use_argb == 0`; `argb` when `use_argb != 0`) must be non-null and derived from
///   live allocations large enough that the computed sub-rectangle offsets stay within their
///   respective allocations (and `<= isize::MAX` bytes without wraparound).
/// - On returning `1`, `*dst` is configured as a view (`memory_` and `memory_argb_` are reset to
///   null when `src != dst`), and the pixel buffers of `*src` must outlive any access through
///   `*dst`.
#[must_use]
#[unsafe(export_name = prefix!(WebPPictureView))]
pub unsafe extern "C" fn WebPPictureView(
    src: *const WebPPicture,
    mut left: c_int,
    mut top: c_int,
    width: c_int,
    height: c_int,
    dst: *mut WebPPicture,
) -> c_int {
    if dst.is_null() {
        return 0;
    }
    // SAFETY: By `# Safety`, `src` is null (handled by `webp_validate_allocated_picture`) or a
    // properly aligned, live, initialized `WebPPicture` valid for reads and, whenever validation
    // may fail while `error_code == Vp8EncOk`, backed by exclusive write provenance for
    // `webp_encoding_set_error`.
    if unsafe { webp_validate_allocated_picture(src) } == 0 {
        return 0;
    }

    // verify rectangle position.
    // SAFETY: `webp_validate_allocated_picture` verified `src` is non-null; by `# Safety`, `src`
    // is properly aligned, live, initialized, and not mutably aliased before `*dst` writes (this
    // temporary shared borrow ends on return).
    if !adjust_and_check_rectangle(unsafe { &*src }, &mut left, &mut top, width, height) {
        return 0;
    }

    if src != dst {
        // beware of aliasing! We don't want to leak 'memory_'.
        // SAFETY: `src` and `dst` are non-null, aligned, non-overlapping, and valid for reads and
        // writes of `WebPPicture` per `# Safety` and the checks above.
        unsafe { picture_grab_specs(src, dst) };
    }

    // SAFETY: `webp_validate_allocated_picture` verified `src` is non-null; by `# Safety`, `src`
    // is aligned, initialized, and not mutably aliased (`picture_grab_specs` only touched `dst` if
    // `src != dst`). This borrow ends before `dst` is mutably borrowed below.
    let src_ref = unsafe { &*src };
    if src_ref.use_argb == 0 {
        let y_stride = src_ref.y_stride;
        let uv_stride = src_ref.uv_stride;
        let a_stride = src_ref.a_stride;
        let y_offset = plane_offset(top, y_stride, left);
        let uv_offset = plane_offset(top >> 1, uv_stride, left >> 1);
        // SAFETY: By `adjust_and_check_rectangle` and `# Safety`, `y_offset` stays within
        // `src_ref.y`'s live allocation (`<= isize::MAX` bytes without wraparound).
        let y = unsafe { src_ref.y.offset(y_offset) };
        // SAFETY: By `adjust_and_check_rectangle` and `# Safety`, `uv_offset` stays within
        // `src_ref.u`'s live allocation (`<= isize::MAX` bytes without wraparound).
        let u = unsafe { src_ref.u.offset(uv_offset) };
        // SAFETY: By `adjust_and_check_rectangle` and `# Safety`, `uv_offset` stays within
        // `src_ref.v`'s live allocation (`<= isize::MAX` bytes without wraparound).
        let v = unsafe { src_ref.v.offset(uv_offset) };
        let a = if !src_ref.a.is_null() {
            let a_offset = plane_offset(top, a_stride, left);
            // SAFETY: `src_ref.a` is non-null above; by `adjust_and_check_rectangle` and
            // `# Safety`, `a_offset` stays within `src_ref.a`'s live allocation.
            Some(unsafe { src_ref.a.offset(a_offset) })
        } else {
            None
        };
        // SAFETY: `dst` is non-null, aligned, exclusively accessible, and initialized (either via
        // `picture_grab_specs` when `src != dst`, or via `# Safety` when `src == dst`); `src_ref`
        // is not used again after this point.
        let dst = unsafe { &mut *dst };
        dst.width = width;
        dst.height = height;
        dst.y = y;
        dst.u = u;
        dst.v = v;
        dst.y_stride = y_stride;
        dst.uv_stride = uv_stride;
        if let Some(a) = a {
            dst.a = a;
            dst.a_stride = a_stride;
        }
    } else {
        let argb_stride = src_ref.argb_stride;
        let argb_offset = plane_offset(top, argb_stride, left);
        // SAFETY: By `adjust_and_check_rectangle` and `# Safety`, `argb_offset` stays within
        // `src_ref.argb`'s live allocation (`<= isize::MAX` bytes without wraparound).
        let argb = unsafe { src_ref.argb.offset(argb_offset) };
        // SAFETY: `dst` is non-null, aligned, exclusively accessible, and initialized (either via
        // `picture_grab_specs` when `src != dst`, or via `# Safety` when `src == dst`); `src_ref`
        // is not used again after this point.
        let dst = unsafe { &mut *dst };
        dst.width = width;
        dst.height = height;
        dst.argb = argb;
        dst.argb_stride = argb_stride;
    }
    1
}

//------------------------------------------------------------------------------
// Picture cropping

/// self-crops a picture to the rectangle defined by top/left/width/height.
/// Returns false in case of memory allocation error, or if the rectangle is
/// outside of the source picture.
/// The rectangle for the view is defined by the top-left corner pixel
/// coordinates (left, top) as well as its width and height. This rectangle
/// must be fully be comprised inside the 'pic' source picture. If the source
/// picture uses the YUV420 colorspace, the top and left coordinates will be
/// snapped to even values.
///
/// # Safety
/// - Either `pic` is null (returning `0` without dereferencing), or for the duration of the call
///   `pic` is properly aligned for `WebPPicture` and points to a live, initialized `WebPPicture`
///   valid for exclusive reads and writes.
/// - Whenever `adjust_and_check_rectangle` passes and `WebPPictureAlloc` succeeds:
///   - When `(*pic).use_argb == 0`: `(*pic).y`, `(*pic).u`, `(*pic).v` (and `(*pic).a` when
///     `(*pic).colorspace` includes alpha so `tmp.a` is allocated) must be non-null and valid for
///     reads across the cropped sub-rectangle and `WebPCopyPlane` stride stepping within their
///     respective allocations (with computed offsets `<= isize::MAX` bytes without wraparound).
///   - When `(*pic).use_argb != 0`: `4 * (*pic).argb_stride` must not overflow `c_int`, and
///     `(*pic).argb` must be non-null and valid for reads across the cropped sub-rectangle and
///     `WebPCopyPlane` stride stepping within its allocation (with computed offset `<= isize::MAX`
///     bytes without wraparound).
///   - `(*pic).memory_` and `(*pic).memory_argb_` must each either be null or own a live allocation
///     created by `webp_safe_malloc` / `webp_safe_calloc` (not aliased or freed elsewhere), since
///     `WebPPictureFree(pic)` frees `*pic`'s previous owned buffers before replacing `*pic` with
///     the cropped picture.
/// - On returning `1`, `*pic` owns the newly allocated cropped pixel buffers and its previous owned
///   buffers have been freed.
#[must_use]
#[unsafe(export_name = prefix!(WebPPictureCrop))]
#[cfg(not(feature = "webp_reduce_size"))]
pub unsafe extern "C" fn WebPPictureCrop(
    pic: *mut WebPPicture,
    mut left: c_int,
    mut top: c_int,
    width: c_int,
    height: c_int,
) -> c_int {
    // SAFETY: All-zero bytes are a valid initialized representation for `WebPPicture`.
    let mut tmp = unsafe { MaybeUninit::<WebPPicture>::zeroed().assume_init() };

    // SAFETY: By `# Safety`, `pic` is null (handled by `webp_validate_allocated_picture`) or a
    // properly aligned, live, initialized `WebPPicture` valid for exclusive reads and writes (as
    // validation may write `(*pic).error_code` via `webp_encoding_set_error`).
    if unsafe { webp_validate_allocated_picture(pic) } == 0 {
        return 0;
    }
    // SAFETY: `webp_validate_allocated_picture` verified `pic` is non-null; by `# Safety`, `pic`
    // is aligned, initialized, and exclusively accessible. The borrow ends before any write.
    if !adjust_and_check_rectangle(unsafe { &*pic }, &mut left, &mut top, width, height) {
        return 0;
    }

    // SAFETY: `pic` is non-null, aligned, and initialized per `# Safety`, and `&mut tmp` is a
    // distinct, aligned local `WebPPicture` valid for writes.
    unsafe { picture_grab_specs(pic, &mut tmp) };
    tmp.width = width;
    tmp.height = height;
    // SAFETY: `tmp` is a live, exclusively owned local `WebPPicture` initialized by
    // `picture_grab_specs` with null buffer pointers and positive `width`/`height`.
    if unsafe { WebPPictureAlloc(&mut tmp) } == 0 {
        // SAFETY: `pic` is non-null, aligned, and valid for exclusive writes per `# Safety`.
        return unsafe { webp_encoding_set_error(pic, tmp.error_code) };
    }

    // SAFETY: `pic` is non-null, aligned, initialized, and exclusively accessible per `# Safety`;
    // this shared borrow ends before `WebPPictureFree(pic)` and `*pic = tmp`.
    let src = unsafe { &*pic };
    if src.use_argb == 0 {
        let y_offset = plane_offset(top, src.y_stride, left);
        let uv_offset = plane_offset(top / 2, src.uv_stride, left / 2);
        // SAFETY: By `adjust_and_check_rectangle` and `# Safety`, `y_offset` stays within
        // `src.y`'s live allocation (`<= isize::MAX` bytes without wraparound).
        let y_src = unsafe { src.y.offset(y_offset) };
        // SAFETY: `y_src` is valid for reads across `width x height` with `src.y_stride` per
        // `# Safety`, and `tmp.y` is a disjoint newly allocated plane from `WebPPictureAlloc`.
        unsafe { WebPCopyPlane(y_src, src.y_stride, tmp.y, tmp.y_stride, width, height) };
        // SAFETY: By `adjust_and_check_rectangle` and `# Safety`, `uv_offset` stays within
        // `src.u`'s live allocation (`<= isize::MAX` bytes without wraparound).
        let u_src = unsafe { src.u.offset(uv_offset) };
        // SAFETY: `u_src` is valid for reads across `halve(width) x halve(height)` with
        // `src.uv_stride` per `# Safety`, and `tmp.u` is a disjoint newly allocated plane.
        unsafe {
            WebPCopyPlane(u_src, src.uv_stride, tmp.u, tmp.uv_stride, halve(width), halve(height))
        };
        // SAFETY: By `adjust_and_check_rectangle` and `# Safety`, `uv_offset` stays within
        // `src.v`'s live allocation (`<= isize::MAX` bytes without wraparound).
        let v_src = unsafe { src.v.offset(uv_offset) };
        // SAFETY: `v_src` is valid for reads across `halve(width) x halve(height)` with
        // `src.uv_stride` per `# Safety`, and `tmp.v` is a disjoint newly allocated plane.
        unsafe {
            WebPCopyPlane(v_src, src.uv_stride, tmp.v, tmp.uv_stride, halve(width), halve(height))
        };

        if !tmp.a.is_null() {
            let a_offset = plane_offset(top, src.a_stride, left);
            // SAFETY: `tmp.a` is non-null so `src.a` is non-null per `# Safety`, and `a_offset`
            // stays within `src.a`'s live allocation (`<= isize::MAX` bytes without wraparound).
            let a_src = unsafe { src.a.offset(a_offset) };
            // SAFETY: `a_src` is valid for reads across `width x height` with `src.a_stride` per
            // `# Safety`, and `tmp.a` is a disjoint newly allocated plane from `WebPPictureAlloc`.
            unsafe { WebPCopyPlane(a_src, src.a_stride, tmp.a, tmp.a_stride, width, height) };
        }
    } else {
        let argb_offset = plane_offset(top, src.argb_stride, left);
        // SAFETY: By `adjust_and_check_rectangle` and `# Safety`, `argb_offset` stays within
        // `src.argb`'s live allocation (`<= isize::MAX` bytes without wraparound).
        let argb_src = unsafe { src.argb.offset(argb_offset) } as *const u8;
        // SAFETY: `argb_src` is valid for reads across `(width * 4) x height` bytes with stride
        // `src.argb_stride * 4` (no overflow) per `# Safety`, and `tmp.argb` is disjoint.
        unsafe {
            WebPCopyPlane(
                argb_src,
                src.argb_stride * 4,
                tmp.argb as *mut u8,
                tmp.argb_stride * 4,
                width * 4,
                height,
            );
        }
    }
    use crate::enc::WebPPictureFree;
    // SAFETY: `pic` is non-null, aligned, exclusively accessible, and its `memory_`/`memory_argb_`
    // buffers are owned allocations (or null) per `# Safety`; `src` borrow has ended.
    unsafe { WebPPictureFree(pic) };
    // SAFETY: `pic` is non-null, aligned, and valid for exclusive writes per `# Safety`, and
    // `WebPPicture` has no `Drop` impl so moving `tmp` into `*pic` transfers ownership without
    // double-freeing.
    unsafe { *pic = tmp };
    1
}

//------------------------------------------------------------------------------
// Simple picture rescaler

#[cfg(not(feature = "webp_reduce_size"))]
#[must_use]
unsafe fn rescale_plane(
    src: *const u8,
    src_width: c_int,
    src_height: c_int,
    src_stride: c_int,
    dst: *mut u8,
    dst_width: c_int,
    dst_height: c_int,
    dst_stride: c_int,
    work: *mut RescalerT,
    num_channels: c_int,
) -> bool {
    unsafe {
        let mut rescaler = MaybeUninit::<WebPRescaler>::uninit();
        let mut y = 0;
        if webp_rescaler_init(
            rescaler.as_mut_ptr(),
            src_width,
            src_height,
            dst,
            dst_width,
            dst_height,
            dst_stride,
            num_channels,
            work,
        ) == 0
        {
            return false;
        }
        let mut rescaler = rescaler.assume_init();
        while y < src_height {
            y += WebPRescalerImport(
                &mut rescaler,
                src_height - y,
                src.offset(y as isize * src_stride as isize),
                src_stride,
            );
            webp_rescaler_export(&mut rescaler);
        }
        true
    }
}

/// # Safety
/// `pic.argb` must be 4-byte aligned and valid for reads/writes of `pic.width x pic.height`
/// pixels with non-overflowing byte stride `pic.argb_stride * 4`, and
/// `WebPInitAlphaProcessing()` must have been called.
#[cfg(not(feature = "webp_reduce_size"))]
unsafe fn alpha_multiply_argb(pic: &mut WebPPicture, inverse: c_int) {
    debug_assert!(!pic.argb.is_null());
    // SAFETY: Caller guarantees `pic.argb` alignment/bounds, non-overflowing stride,
    // and prior `WebPInitAlphaProcessing()`.
    unsafe {
        WebPMultARGBRows(
            pic.argb as *mut u8,
            pic.argb_stride * std::mem::size_of::<u32>() as c_int,
            pic.width,
            pic.height,
            inverse,
        );
    }
}

/// # Safety
/// When `pic.a` is non-null, `pic.y` and `pic.a` must be non-overlapping (`WEBP_RESTRICT`)
/// and valid for `pic.width x pic.height` bytes with strides `pic.y_stride` and
/// `pic.a_stride`, and `WebPInitAlphaProcessing()` must have been called.
#[cfg(not(feature = "webp_reduce_size"))]
unsafe fn alpha_multiply_y(pic: &mut WebPPicture, inverse: c_int) {
    if !pic.a.is_null() {
        // SAFETY: Caller guarantees `pic.y` and `pic.a` are non-overlapping and valid,
        // and `WebPInitAlphaProcessing()` has been called.
        unsafe {
            WebPMultRows(pic.y, pic.y_stride, pic.a, pic.a_stride, pic.width, pic.height, inverse);
        }
    }
}

/// Rescale a picture to new dimension width x height.
/// If either 'width' or 'height' (but not both) is 0 the corresponding
/// dimension will be calculated preserving the aspect ratio.
/// No gamma correction is applied.
/// Returns false in case of error (invalid parameter or insufficient memory).
#[unsafe(export_name = prefix!(WebPPictureRescale))]
#[must_use]
#[cfg(not(feature = "webp_reduce_size"))]
pub unsafe extern "C" fn WebPPictureRescale(
    picture: *mut WebPPicture,
    mut width: c_int,
    mut height: c_int,
) -> c_int {
    unsafe {
        use crate::enc::WebPPictureFree;

        let mut tmp = MaybeUninit::<WebPPicture>::zeroed().assume_init();
        let work_mem: *mut c_void;
        let mut status = WebPEncodingError::Vp8EncOk;

        if webp_validate_allocated_picture(picture) == 0 {
            return 0;
        }
        let prev_width = (*picture).width;
        let prev_height = (*picture).height;
        if WebPRescalerGetScaledDimensions(prev_width, prev_height, &mut width, &mut height) == 0 {
            return webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorBadDimension);
        }

        picture_grab_specs(picture, &mut tmp);
        tmp.width = width;
        tmp.height = height;
        if WebPPictureAlloc(&mut tmp) == 0 {
            return webp_encoding_set_error(picture, tmp.error_code);
        }

        'cleanup: {
            if (*picture).use_argb == 0 {
                let work_size_bytes =
                    WebPRescalerWorkSize(prev_width, prev_height, width, height, 1);
                work_mem = WebPSafeMalloc(
                    work_size_bytes.wrapping_add(WEBP_ALIGN_CST as u64),
                    std::mem::size_of::<u8>(),
                );
                if work_mem.is_null() {
                    status = WebPEncodingError::Vp8EncErrorOutOfMemory;
                    break 'cleanup;
                }
                let work = webp_align(work_mem as *mut u8) as *mut RescalerT;
                // If present, we need to rescale alpha first (for AlphaMultiplyY).
                if !tmp.a.is_null() {
                    WebPInitAlphaProcessing();
                    if !rescale_plane(
                        (*picture).a,
                        prev_width,
                        prev_height,
                        (*picture).a_stride,
                        tmp.a,
                        width,
                        height,
                        tmp.a_stride,
                        work,
                        1,
                    ) {
                        status = WebPEncodingError::Vp8EncErrorBadDimension;
                        break 'cleanup;
                    }
                }

                // We take transparency into account on the luma plane only. That's not
                // totally exact blending, but still is a good approximation.
                if !tmp.a.is_null() {
                    // SAFETY: `picture` was validated non-null with valid non-overlapping `y`/`a`
                    // planes, and `WebPInitAlphaProcessing()` was called above.
                    alpha_multiply_y(&mut *picture, 0);
                }
                if !rescale_plane(
                    (*picture).y,
                    prev_width,
                    prev_height,
                    (*picture).y_stride,
                    tmp.y,
                    width,
                    height,
                    tmp.y_stride,
                    work,
                    1,
                ) || !rescale_plane(
                    (*picture).u,
                    halve(prev_width),
                    halve(prev_height),
                    (*picture).uv_stride,
                    tmp.u,
                    halve(width),
                    halve(height),
                    tmp.uv_stride,
                    work,
                    1,
                ) || !rescale_plane(
                    (*picture).v,
                    halve(prev_width),
                    halve(prev_height),
                    (*picture).uv_stride,
                    tmp.v,
                    halve(width),
                    halve(height),
                    tmp.uv_stride,
                    work,
                    1,
                ) {
                    status = WebPEncodingError::Vp8EncErrorBadDimension;
                    break 'cleanup;
                }
                alpha_multiply_y(&mut tmp, 1);
            } else {
                let work_size_bytes =
                    WebPRescalerWorkSize(prev_width, prev_height, width, height, 4);
                work_mem = WebPSafeMalloc(
                    work_size_bytes.wrapping_add(WEBP_ALIGN_CST as u64),
                    std::mem::size_of::<u8>(),
                );
                if work_mem.is_null() {
                    status = WebPEncodingError::Vp8EncErrorOutOfMemory;
                    break 'cleanup;
                }
                let work = webp_align(work_mem as *mut u8) as *mut RescalerT;
                // In order to correctly interpolate colors, we need to apply the alpha
                // weighting first (black-matting), scale the RGB values, and remove
                // the premultiplication afterward (while preserving the alpha channel).
                WebPInitAlphaProcessing();
                // SAFETY: `picture` was validated non-null with 4-byte aligned `argb` and valid
                // non-overflowing stride, and `WebPInitAlphaProcessing()` was just called.
                alpha_multiply_argb(&mut *picture, 0);
                if !rescale_plane(
                    (*picture).argb as *const u8,
                    prev_width,
                    prev_height,
                    (*picture).argb_stride * 4,
                    tmp.argb as *mut u8,
                    width,
                    height,
                    tmp.argb_stride * 4,
                    work,
                    4,
                ) {
                    status = WebPEncodingError::Vp8EncErrorBadDimension;
                    break 'cleanup;
                }
                alpha_multiply_argb(&mut tmp, 1);
            }
        }

        WebPSafeFree(work_mem);

        if status != WebPEncodingError::Vp8EncOk {
            WebPPictureFree(&mut tmp);
            return webp_encoding_set_error(picture, status);
        }

        WebPPictureFree(picture);
        *picture = tmp;
        1
    }
}

/// Copy the pixels of *src into *dst, using WebPPictureAlloc. Upon return, *dst
/// will fully own the copied pixels (this is not a view). The 'dst' picture need
/// not be initialized as its content is overwritten.
/// Returns false in case of memory allocation error.
#[unsafe(export_name = prefix!(WebPPictureCopy))]
#[must_use]
#[cfg(feature = "webp_reduce_size")]
pub unsafe extern "C" fn WebPPictureCopy(src: *const WebPPicture, dst: *mut WebPPicture) -> c_int {
    0
}

/// self-crops a picture to the rectangle defined by top/left/width/height.
/// Returns false in case of memory allocation error, or if the rectangle is
/// outside of the source picture.
/// The rectangle for the view is defined by the top-left corner pixel
/// coordinates (left, top) as well as its width and height. This rectangle
/// must be fully be comprised inside the 'pic' source picture. If the source
/// picture uses the YUV420 colorspace, the top and left coordinates will be
/// snapped to even values.
#[must_use]
#[unsafe(export_name = prefix!(WebPPictureCrop))]
#[cfg(feature = "webp_reduce_size")]
pub unsafe extern "C" fn WebPPictureCrop(
    pic: *mut WebPPicture,
    left: c_int,
    top: c_int,
    width: c_int,
    height: c_int,
) -> c_int {
    0
}

// TODO: b/425837989 - Consider regrouping functions. Both implementations of WebPPictureRescale can
// be grouped together.
/// Rescale a picture to new dimension width x height.
/// If either 'width' or 'height' (but not both) is 0 the corresponding
/// dimension will be calculated preserving the aspect ratio.
/// No gamma correction is applied.
/// Returns false in case of error (invalid parameter or insufficient memory).
#[unsafe(export_name = prefix!(WebPPictureRescale))]
#[must_use]
#[cfg(feature = "webp_reduce_size")]
pub unsafe extern "C" fn WebPPictureRescale(
    pic: *mut WebPPicture,
    width: c_int,
    height: c_int,
) -> c_int {
    0
}

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::WebPPictureFree;
    use crate::webp::encode::webp_picture_init;
    use googletest::prelude::*;

    #[gtest]
    fn test_web_p_picture_copy_invalid_args() -> Result<()> {
        unsafe {
            verify_that!(WebPPictureCopy(ptr::null(), ptr::null_mut()), eq(0))?;
            let mut pic = MaybeUninit::<WebPPicture>::zeroed().assume_init();
            verify_that!(webp_picture_init(&mut pic), eq(1))?;
            verify_that!(WebPPictureCopy(&pic, ptr::null_mut()), eq(0))?;
            verify_that!(WebPPictureCopy(ptr::null(), &mut pic), eq(0))?;
        }
        Ok(())
    }

    #[gtest]
    fn test_web_p_picture_copy_self() -> Result<()> {
        unsafe {
            let mut pic = MaybeUninit::<WebPPicture>::zeroed().assume_init();
            verify_that!(webp_picture_init(&mut pic), eq(1))?;
            verify_that!(WebPPictureCopy(&pic, &mut pic), eq(1))?;
        }
        Ok(())
    }

    #[cfg(not(feature = "webp_reduce_size"))]
    #[gtest]
    fn test_web_p_picture_copy_argb() -> Result<()> {
        unsafe {
            let mut src = MaybeUninit::<WebPPicture>::zeroed().assume_init();
            let mut dst = MaybeUninit::<WebPPicture>::zeroed().assume_init();
            verify_that!(webp_picture_init(&mut src), eq(1))?;
            verify_that!(webp_picture_init(&mut dst), eq(1))?;

            src.width = 10;
            src.height = 10;
            src.use_argb = 1;
            verify_that!(WebPPictureAlloc(&mut src), eq(1))?;

            // Fill src with some data
            for i in 0..100 {
                *src.argb.add(i) = i as u32;
            }

            verify_that!(WebPPictureCopy(&src, &mut dst), eq(1))?;

            verify_that!(dst.width, eq(10))?;
            verify_that!(dst.height, eq(10))?;
            verify_that!(dst.use_argb, eq(1))?;
            verify_that!(dst.argb.is_null(), eq(false))?;

            for i in 0..100 {
                verify_that!(*dst.argb.add(i), eq(i as u32))?;
            }

            WebPPictureFree(&mut src);
            WebPPictureFree(&mut dst);
        }
        Ok(())
    }

    #[cfg(not(feature = "webp_reduce_size"))]
    #[gtest]
    fn test_web_p_picture_copy_yuv() -> Result<()> {
        unsafe {
            let mut src = MaybeUninit::<WebPPicture>::zeroed().assume_init();
            let mut dst = MaybeUninit::<WebPPicture>::zeroed().assume_init();
            verify_that!(webp_picture_init(&mut src), eq(1))?;
            verify_that!(webp_picture_init(&mut dst), eq(1))?;

            src.width = 10;
            src.height = 10;
            src.use_argb = 0; // YUV
            verify_that!(WebPPictureAlloc(&mut src), eq(1))?;

            // Fill src with some data (just Y plane for simplicity)
            for i in 0..100 {
                *src.y.add(i) = i as u8;
            }

            verify_that!(WebPPictureCopy(&src, &mut dst), eq(1))?;

            verify_that!(dst.width, eq(10))?;
            verify_that!(dst.height, eq(10))?;
            verify_that!(dst.use_argb, eq(0))?;
            verify_that!(dst.y.is_null(), eq(false))?;

            for i in 0..100 {
                verify_that!(*dst.y.add(i), eq(i as u8))?;
            }

            WebPPictureFree(&mut src);
            WebPPictureFree(&mut dst);
        }
        Ok(())
    }

    #[gtest]
    fn test_web_p_picture_is_view() -> Result<()> {
        unsafe {
            verify_that!(WebPPictureIsView(ptr::null()), eq(0))?;

            let mut pic = MaybeUninit::<WebPPicture>::zeroed().assume_init();
            verify_that!(webp_picture_init(&mut pic), eq(1))?;

            // Initially it's a view (memory is null)
            verify_that!(WebPPictureIsView(&pic), eq(1))?;

            pic.width = 10;
            pic.height = 10;
            pic.use_argb = 1;
            verify_that!(WebPPictureAlloc(&mut pic), eq(1))?;

            // Now it owns memory
            verify_that!(WebPPictureIsView(&pic), eq(0))?;

            WebPPictureFree(&mut pic);
        }
        Ok(())
    }

    #[gtest]
    fn test_web_p_picture_view() -> Result<()> {
        unsafe {
            let mut src = MaybeUninit::<WebPPicture>::zeroed().assume_init();
            let mut dst = MaybeUninit::<WebPPicture>::zeroed().assume_init();
            verify_that!(webp_picture_init(&mut src), eq(1))?;
            verify_that!(webp_picture_init(&mut dst), eq(1))?;

            src.width = 20;
            src.height = 20;
            src.use_argb = 1;
            verify_that!(WebPPictureAlloc(&mut src), eq(1))?;

            // Test invalid args
            verify_that!(WebPPictureView(ptr::null(), 0, 0, 10, 10, &mut dst), eq(0))?;
            verify_that!(WebPPictureView(&src, 0, 0, 10, 10, ptr::null_mut()), eq(0))?;
            // Out of bounds
            verify_that!(WebPPictureView(&src, 15, 15, 10, 10, &mut dst), eq(0))?;

            // Valid view
            verify_that!(WebPPictureView(&src, 5, 5, 10, 10, &mut dst), eq(1))?;
            verify_that!(dst.width, eq(10))?;
            verify_that!(dst.height, eq(10))?;
            verify_that!(WebPPictureIsView(&dst), eq(1))?;

            // Check pointers (dst should point into src)
            let src_ptr = src.argb.offset((5 * src.argb_stride + 5) as isize);
            verify_that!(dst.argb, eq(src_ptr))?;

            WebPPictureFree(&mut src);
            // Don't free dst, it's a view!
        }
        Ok(())
    }

    #[cfg(not(feature = "webp_reduce_size"))]
    #[gtest]
    fn test_web_p_picture_crop() -> Result<()> {
        unsafe {
            let mut pic = MaybeUninit::<WebPPicture>::zeroed().assume_init();
            verify_that!(webp_picture_init(&mut pic), eq(1))?;

            pic.width = 20;
            pic.height = 20;
            pic.use_argb = 1;
            verify_that!(WebPPictureAlloc(&mut pic), eq(1))?;

            // Fill with known pattern
            for y in 0..20 {
                for x in 0..20 {
                    *pic.argb.offset((y * pic.argb_stride + x) as isize) = (y * 100 + x) as u32;
                }
            }

            // Crop center 10x10
            verify_that!(WebPPictureCrop(&mut pic, 5, 5, 10, 10), eq(1))?;

            verify_that!(pic.width, eq(10))?;
            verify_that!(pic.height, eq(10))?;

            // Verify content
            for y in 0..10 {
                for x in 0..10 {
                    let expected = ((y + 5) * 100 + (x + 5)) as u32;
                    let actual = *pic.argb.offset((y * pic.argb_stride + x) as isize);
                    verify_that!(actual, eq(expected))?;
                }
            }

            WebPPictureFree(&mut pic);
        }
        Ok(())
    }

    #[cfg(not(feature = "webp_reduce_size"))]
    #[gtest]
    fn test_web_p_picture_rescale() -> Result<()> {
        let _lock = crate::dsp::ALPHA_PROC_TEST_LOCK.lock().expect("ALPHA_PROC_TEST_LOCK poisoned");
        unsafe {
            let mut pic = MaybeUninit::<WebPPicture>::zeroed().assume_init();
            verify_that!(webp_picture_init(&mut pic), eq(1))?;

            pic.width = 10;
            pic.height = 10;
            pic.use_argb = 1;
            verify_that!(WebPPictureAlloc(&mut pic), eq(1))?;

            // Rescale to 20x20
            verify_that!(WebPPictureRescale(&mut pic, 20, 20), eq(1))?;

            verify_that!(pic.width, eq(20))?;
            verify_that!(pic.height, eq(20))?;

            WebPPictureFree(&mut pic);
        }
        Ok(())
    }

    #[gtest]
    fn test_webp_picture_view_overflow() -> Result<()> {
        let overflow_cases = [
            (2, 0, c_int::MAX, 1),
            (0, 2, 1, c_int::MAX),
            (c_int::MAX, 0, 1, 1),
            (0, c_int::MAX, 1, 1),
            (c_int::MAX, 0, 2, 1),
            (0, c_int::MAX, 1, 2),
        ];
        for use_argb in [0, 1] {
            let mut src = WebPPicture::default();
            let mut dst = WebPPicture::default();
            verify_eq!(webp_picture_init(&mut src), 1)?;
            verify_eq!(webp_picture_init(&mut dst), 1)?;

            src.width = 20;
            src.height = 20;
            src.use_argb = use_argb;
            // SAFETY: `src` is an initialized WebPPicture with valid dimensions.
            verify_eq!(unsafe { WebPPictureAlloc(&mut src) }, 1)?;

            for (left, top, width, height) in overflow_cases {
                // SAFETY: `src` is allocated and `dst` is a valid mutable pointer.
                expect_eq!(unsafe { WebPPictureView(&src, left, top, width, height, &mut dst) }, 0);
            }

            // SAFETY: `src` was allocated with `WebPPictureAlloc` and not yet freed.
            unsafe { WebPPictureFree(&mut src) };
        }
        Ok(())
    }

    #[cfg(not(feature = "webp_reduce_size"))]
    #[gtest]
    fn test_webp_picture_crop_overflow() -> Result<()> {
        let overflow_cases = [
            (2, 0, c_int::MAX, 1),
            (0, 2, 1, c_int::MAX),
            (c_int::MAX, 0, 1, 1),
            (0, c_int::MAX, 1, 1),
            (c_int::MAX, 0, 2, 1),
            (0, c_int::MAX, 1, 2),
        ];
        for use_argb in [0, 1] {
            let mut pic = WebPPicture::default();
            verify_eq!(webp_picture_init(&mut pic), 1)?;

            pic.width = 20;
            pic.height = 20;
            pic.use_argb = use_argb;
            // SAFETY: `pic` is an initialized WebPPicture with valid dimensions.
            verify_eq!(unsafe { WebPPictureAlloc(&mut pic) }, 1)?;

            for (left, top, width, height) in overflow_cases {
                // SAFETY: `pic` is a valid, allocated WebPPicture.
                expect_eq!(unsafe { WebPPictureCrop(&mut pic, left, top, width, height) }, 0);
            }
            expect_eq!(pic.width, 20);
            expect_eq!(pic.height, 20);

            // SAFETY: `pic` was allocated with `WebPPictureAlloc` and not yet freed.
            unsafe { WebPPictureFree(&mut pic) };
        }
        Ok(())
    }

    #[cfg(target_pointer_width = "64")]
    #[gtest]
    fn test_plane_offset_wide_arithmetic() {
        expect_eq!(plane_offset(0, 0, 0), 0);
        expect_eq!(plane_offset(3, 16, 5), 53);
        expect_eq!(plane_offset(46341, 46341, 0), 2_147_488_281);
        expect_eq!(plane_offset(32768, 65536, 0), 2_147_483_648);
        expect_eq!(plane_offset(32768, -65536, 1), -2_147_483_647);
    }
}
