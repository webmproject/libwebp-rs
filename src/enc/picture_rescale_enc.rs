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
use crate::enc::picture_enc::webp_picture_reset_buffers;
use crate::enc::webp_enc::webp_encoding_set_error;
use crate::enc::WebPPictureAlloc;
use crate::utils::{
    try_vec_filled, webp_rescaler_export, webp_rescaler_init, RescalerT, WebPCopyPlane,
    WebPRescaler, WebPRescalerGetScaledDimensions, WebPRescalerImport, WEBP_RESCALER_ONE,
};
use crate::webp::encode::{WebPEncodingError, WebPPicture};
use libc::c_int;
use std::mem::MaybeUninit;
use std::ptr;

#[inline(always)]
fn halve(x: c_int) -> c_int {
    (x + 1) >> 1
}

/// Grab the 'specs' (writer, *opaque, width, height...) from 'src' and copy them
/// into 'dst'. Mark 'dst' as not owning any memory.
unsafe fn picture_grab_specs(src: *const WebPPicture, dst: *mut WebPPicture) {
    unsafe {
        debug_assert!(!src.is_null() && !dst.is_null());
        ptr::copy(src, dst, 1);
        webp_picture_reset_buffers(dst);
    }
}

//------------------------------------------------------------------------------

/// Adjust top-left corner to chroma sample position.
unsafe fn snap_top_left_position(pic: *const WebPPicture, left: *mut c_int, top: *mut c_int) {
    unsafe {
        if (*pic).use_argb == 0 {
            *left &= !1;
            *top &= !1;
        }
    }
}

/// Adjust top-left corner and verify that the sub-rectangle is valid.
unsafe fn adjust_and_check_rectangle(
    pic: *const WebPPicture,
    left: *mut c_int,
    top: *mut c_int,
    width: c_int,
    height: c_int,
) -> bool {
    unsafe {
        snap_top_left_position(pic, left, top);
        if *left < 0 || *top < 0 {
            return false;
        }
        if width <= 0 || height <= 0 {
            return false;
        }
        if *left + width > (*pic).width {
            return false;
        }
        if *top + height > (*pic).height {
            return false;
        }
        true
    }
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
    unsafe {
        if src.is_null() || dst.is_null() {
            return 0;
        }

        // verify rectangle position.
        if !adjust_and_check_rectangle(src, &mut left, &mut top, width, height) {
            return 0;
        }

        if src != dst {
            // beware of aliasing! We don't want to leak 'memory_'.
            picture_grab_specs(src, dst);
        }
        (*dst).width = width;
        (*dst).height = height;
        if (*src).use_argb == 0 {
            (*dst).y = (*src).y.offset((top * (*src).y_stride + left) as isize);
            (*dst).u = (*src).u.offset(((top >> 1) * (*src).uv_stride + (left >> 1)) as isize);
            (*dst).v = (*src).v.offset(((top >> 1) * (*src).uv_stride + (left >> 1)) as isize);
            (*dst).y_stride = (*src).y_stride;
            (*dst).uv_stride = (*src).uv_stride;
            if !(*src).a.is_null() {
                (*dst).a = (*src).a.offset((top * (*src).a_stride + left) as isize);
                (*dst).a_stride = (*src).a_stride;
            }
        } else {
            (*dst).argb = (*src).argb.offset((top * (*src).argb_stride + left) as isize);
            (*dst).argb_stride = (*src).argb_stride;
        }
        1
    }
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
    unsafe {
        let mut tmp = MaybeUninit::<WebPPicture>::zeroed().assume_init();

        if pic.is_null() {
            return 0;
        }
        if !adjust_and_check_rectangle(pic, &mut left, &mut top, width, height) {
            return 0;
        }

        picture_grab_specs(pic, &mut tmp);
        tmp.width = width;
        tmp.height = height;
        if WebPPictureAlloc(&mut tmp) == 0 {
            return webp_encoding_set_error(pic, tmp.error_code);
        }

        if (*pic).use_argb == 0 {
            let y_offset = top * (*pic).y_stride + left;
            let uv_offset = (top / 2) * (*pic).uv_stride + left / 2;
            WebPCopyPlane(
                (*pic).y.offset(y_offset as isize),
                (*pic).y_stride,
                tmp.y,
                tmp.y_stride,
                width,
                height,
            );
            WebPCopyPlane(
                (*pic).u.offset(uv_offset as isize),
                (*pic).uv_stride,
                tmp.u,
                tmp.uv_stride,
                halve(width),
                halve(height),
            );
            WebPCopyPlane(
                (*pic).v.offset(uv_offset as isize),
                (*pic).uv_stride,
                tmp.v,
                tmp.uv_stride,
                halve(width),
                halve(height),
            );

            if !tmp.a.is_null() {
                let a_offset = top * (*pic).a_stride + left;
                WebPCopyPlane(
                    (*pic).a.offset(a_offset as isize),
                    (*pic).a_stride,
                    tmp.a,
                    tmp.a_stride,
                    width,
                    height,
                );
            }
        } else {
            let src = (*pic).argb.offset((top * (*pic).argb_stride + left) as isize) as *const u8;
            WebPCopyPlane(
                src,
                (*pic).argb_stride * 4,
                tmp.argb as *mut u8,
                tmp.argb_stride * 4,
                width * 4,
                height,
            );
        }
        use crate::enc::WebPPictureFree;
        WebPPictureFree(pic);
        *pic = tmp;
        1
    }
}

//------------------------------------------------------------------------------
// Simple picture rescaler

#[cfg(not(feature = "webp_reduce_size"))]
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
                src.offset((y * src_stride) as isize),
                src_stride,
            );
            webp_rescaler_export(&mut rescaler);
        }
        true
    }
}

#[cfg(not(feature = "webp_reduce_size"))]
unsafe fn alpha_multiply_argb(pic: *mut WebPPicture, inverse: c_int) {
    unsafe {
        debug_assert!(!(*pic).argb.is_null());
        WebPMultARGBRows(
            (*pic).argb as *mut u8,
            (*pic).argb_stride * std::mem::size_of::<u32>() as c_int,
            (*pic).width,
            (*pic).height,
            inverse,
        );
    }
}

#[cfg(not(feature = "webp_reduce_size"))]
unsafe fn alpha_multiply_y(pic: *mut WebPPicture, inverse: c_int) {
    unsafe {
        if !(*pic).a.is_null() {
            WebPMultRows(
                (*pic).y,
                (*pic).y_stride,
                (*pic).a,
                (*pic).a_stride,
                (*pic).width,
                (*pic).height,
                inverse,
            );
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
        let mut status = WebPEncodingError::Vp8EncOk;

        if picture.is_null() {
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
                let work_size = 2 * width as usize;
                let Some(mut work) = try_vec_filled(work_size, 0) else {
                    status = WebPEncodingError::Vp8EncErrorOutOfMemory;
                    break 'cleanup;
                };
                // If present, we need to rescale alpha first (for AlphaMultiplyY).
                if !(*picture).a.is_null() {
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
                        work.as_mut_ptr(),
                        1,
                    ) {
                        status = WebPEncodingError::Vp8EncErrorBadDimension;
                        break 'cleanup;
                    }
                }

                // We take transparency into account on the luma plane only. That's not
                // totally exact blending, but still is a good approximation.
                alpha_multiply_y(picture, 0);
                if !rescale_plane(
                    (*picture).y,
                    prev_width,
                    prev_height,
                    (*picture).y_stride,
                    tmp.y,
                    width,
                    height,
                    tmp.y_stride,
                    work.as_mut_ptr(),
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
                    work.as_mut_ptr(),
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
                    work.as_mut_ptr(),
                    1,
                ) {
                    status = WebPEncodingError::Vp8EncErrorBadDimension;
                    break 'cleanup;
                }
                alpha_multiply_y(&mut tmp, 1);
            } else {
                let work_size = 2 * width as usize * 4;
                let Some(mut work) = try_vec_filled(work_size, 0) else {
                    status = WebPEncodingError::Vp8EncErrorOutOfMemory;
                    break 'cleanup;
                };
                // In order to correctly interpolate colors, we need to apply the alpha
                // weighting first (black-matting), scale the RGB values, and remove
                // the premultiplication afterward (while preserving the alpha channel).
                WebPInitAlphaProcessing();
                alpha_multiply_argb(picture, 0);
                if !rescale_plane(
                    (*picture).argb as *const u8,
                    prev_width,
                    prev_height,
                    (*picture).argb_stride * 4,
                    tmp.argb as *mut u8,
                    width,
                    height,
                    tmp.argb_stride * 4,
                    work.as_mut_ptr(),
                    4,
                ) {
                    status = WebPEncodingError::Vp8EncErrorBadDimension;
                    break 'cleanup;
                }
                alpha_multiply_argb(&mut tmp, 1);
            }
        }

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
}
