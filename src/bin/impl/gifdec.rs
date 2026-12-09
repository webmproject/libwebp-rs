// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! GIF decode.

#[cfg(feature = "capi_prefix")]
macro_rules! prefix {
    ($name:expr) => {
        concat!("R_", stringify!($name))
    };
}

#[cfg(not(feature = "capi_prefix"))]
macro_rules! prefix {
    ($name:expr) => {
        stringify!($name)
    };
}

use libc::c_int;

#[path = "gif_ffi.rs"]
pub mod gif_ffi;
#[path = "gifdec_impl.rs"]
pub(crate) mod gifdec_impl;

// GIFLIB_MAJOR is only defined in libgif >= 4.2.0.
pub const LOCAL_GIF_VERSION: c_int = (gif_ffi::GIFLIB_MAJOR << 8) | gif_ffi::GIFLIB_MINOR;

#[inline]
pub const fn local_gif_prereq(maj: c_int, min: c_int) -> bool {
    LOCAL_GIF_VERSION >= ((maj << 8) | min)
}

pub const GIF_INDEX_INVALID: c_int = -1;

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum GIFDisposeMethod {
    GifDisposeNone = 0,
    GifDisposeBackground = 1,
    GifDisposeRestorePrevious = 2,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct GIFFrameRect {
    pub x_offset: c_int,
    pub y_offset: c_int,
    pub width: c_int,
    pub height: c_int,
}

pub use crate::gifdec_rs::gifdec_impl::*;

// ==== RUST PORT ====

#[cfg(all(test, feature = "webp_have_gif"))]
mod tests {
    use super::*;
    use crate::gifdec_rs::gif_ffi::{
        ColorMapObject, GifByteType, GifColorType, GifErrorString, GifImageDesc, GifRecordType,
        D_GIF_ERR_NOT_GIF_FILE,
    };
    use googletest::prelude::*;
    use std::ffi::CStr;
    use std::mem::{align_of, offset_of, size_of};
    use std::{mem, ptr};
    use webp_rs::webp::encode::{
        webp_picture_init, WebPPicture, WebPPictureAlloc, WebPPictureFree,
    };
    use webp_rs::webp::mux_types::WebPData;

    #[gtest]
    fn gif_ffi_layout_and_error_string_sanity() {
        expect_true!(local_gif_prereq(4, 2));
        expect_true!(local_gif_prereq(5, 0));

        expect_eq!(size_of::<GifColorType>(), 3);
        expect_eq!(align_of::<GifColorType>(), 1);
        expect_eq!(offset_of!(GifColorType, Red), 0);
        expect_eq!(offset_of!(GifColorType, Green), 1);
        expect_eq!(offset_of!(GifColorType, Blue), 2);

        expect_eq!(offset_of!(ColorMapObject, ColorCount), 0);
        expect_eq!(offset_of!(ColorMapObject, BitsPerPixel), size_of::<c_int>());
        expect_eq!(offset_of!(ColorMapObject, SortFlag), 2 * size_of::<c_int>());

        expect_eq!(offset_of!(GifImageDesc, Left), 0);
        expect_eq!(offset_of!(GifImageDesc, Top), size_of::<c_int>());
        expect_eq!(offset_of!(GifImageDesc, Width), 2 * size_of::<c_int>());
        expect_eq!(offset_of!(GifImageDesc, Height), 3 * size_of::<c_int>());
        expect_eq!(offset_of!(GifImageDesc, Interlace), 4 * size_of::<c_int>());

        expect_eq!(GifRecordType::UNDEFINED_RECORD_TYPE as c_int, 0);
        expect_eq!(GifRecordType::SCREEN_DESC_RECORD_TYPE as c_int, 1);
        expect_eq!(GifRecordType::IMAGE_DESC_RECORD_TYPE as c_int, 2);
        expect_eq!(GifRecordType::EXTENSION_RECORD_TYPE as c_int, 3);
        expect_eq!(GifRecordType::TERMINATE_RECORD_TYPE as c_int, 4);

        // SAFETY: `GifErrorString` accepts any `c_int` error code and returns either null or a
        // pointer to a static NUL-terminated string literal.
        let err_ptr = unsafe { GifErrorString(D_GIF_ERR_NOT_GIF_FILE) };
        expect_false!(err_ptr.is_null());
        // SAFETY: `err_ptr` was checked to be non-null and points to a static NUL-terminated C
        // string returned by `GifErrorString`.
        let err_msg = unsafe { CStr::from_ptr(err_ptr).to_string_lossy() };
        expect_false!(err_msg.is_empty());

        // SAFETY: `GifErrorString` accepts any `c_int` error code and returns null for unknown
        // codes.
        let unknown_ptr = unsafe { GifErrorString(-999) };
        expect_true!(unknown_ptr.is_null());
        // SAFETY: `GIFDisplayError` accepts a null `gif` pointer and prints `"Unknown error"`.
        unsafe {
            GIFDisplayError(ptr::null(), -999);
        }
    }

    #[gtest]
    fn get_background_color_handles_valid_transparent_and_invalid_inputs() {
        let mut colors = [
            GifColorType { Red: 0x12, Green: 0x34, Blue: 0x56 },
            GifColorType { Red: 0xab, Green: 0xcd, Blue: 0xef },
        ];
        let cmap = ColorMapObject {
            ColorCount: 2,
            BitsPerPixel: 1,
            SortFlag: false,
            Colors: colors.as_mut_ptr(),
        };

        let mut bgcolor: u32 = 0;
        // SAFETY: `cmap` points to a valid `ColorMapObject` backed by `colors` (len 2), and
        // `bgcolor` is a valid mutable `u32`.
        unsafe {
            GIFGetBackgroundColor(&cmap, 1, GIF_INDEX_INVALID, &mut bgcolor);
        }
        expect_eq!(bgcolor, 0xffab_cdef);

        // Transparent index matching background index yields transparent (0x00000000).
        // SAFETY: `cmap` and `bgcolor` are valid pointers.
        unsafe {
            GIFGetBackgroundColor(&cmap, 1, 1, &mut bgcolor);
        }
        expect_eq!(bgcolor, 0x0000_0000);

        // Null colormap defaults to opaque white (0xffffffff).
        bgcolor = 0;
        // SAFETY: `GIFGetBackgroundColor` explicitly handles a null `color_map`, and `bgcolor` is
        // valid for writes.
        unsafe {
            GIFGetBackgroundColor(ptr::null(), 0, GIF_INDEX_INVALID, &mut bgcolor);
        }
        expect_eq!(bgcolor, 0xffff_ffff);

        // Out-of-bounds index defaults to opaque white.
        bgcolor = 0;
        // SAFETY: `cmap` and `bgcolor` are valid pointers; out-of-range `bgcolor_index` is guarded.
        unsafe {
            GIFGetBackgroundColor(&cmap, 5, GIF_INDEX_INVALID, &mut bgcolor);
        }
        expect_eq!(bgcolor, 0xffff_ffff);

        // Negative `bgcolor_index` (when not matching `transparent_index`) defaults to white
        // without out-of-bounds reads.
        bgcolor = 0;
        // SAFETY: `cmap` and `bgcolor` are valid pointers; negative `bgcolor_index` is guarded.
        unsafe {
            GIFGetBackgroundColor(&cmap, GIF_INDEX_INVALID, GIF_INDEX_INVALID, &mut bgcolor);
        }
        expect_eq!(bgcolor, 0xffff_ffff);

        // Negative `ColorCount` also defaults to opaque white (handled via `bgcolor_index >=
        // ColorCount` in C as well).
        let neg_cmap = ColorMapObject {
            ColorCount: -1,
            BitsPerPixel: 1,
            SortFlag: false,
            Colors: colors.as_mut_ptr(),
        };
        bgcolor = 0;
        // SAFETY: `neg_cmap` and `bgcolor` are valid pointers.
        unsafe {
            GIFGetBackgroundColor(&neg_cmap, 0, GIF_INDEX_INVALID, &mut bgcolor);
        }
        expect_eq!(bgcolor, 0xffff_ffff);
    }

    #[gtest]
    fn gif_ffi_functions_reject_null_and_overflowing_frame_dimensions() -> Result<()> {
        let mut rect = GIFFrameRect::default();
        let mut pic = alloc_argb_pic(4, 4, 0)?;
        let mut dur: c_int = 0;
        let mut disp = GIFDisposeMethod::GifDisposeNone;
        let mut trans: c_int = 0;
        let gce_buf: [GifByteType; 5] = [4, 0, 0, 0, 0];
        // SAFETY: `GifFileType` is a `#[repr(C)]` struct of integers, booleans, and raw pointers;
        // zeroed bytes are valid for null-check and dimension-validation tests before giflib
        // reads.
        let mut gif: crate::gifdec_rs::gif_ffi::GifFileType = unsafe { mem::zeroed() };
        let mut null_ext_buf: *mut GifByteType = ptr::null_mut();
        let mut dummy_byte: GifByteType = 0;
        let mut nonnull_ext_buf: *mut GifByteType = &mut dummy_byte;
        let mut loop_count: c_int = 0;
        let mut metadata = WebPData { bytes: ptr::null(), size: 0 };

        // SAFETY: Each entry point safely rejects null operands before dereferencing.
        unsafe {
            GIFGetBackgroundColor(ptr::null(), 0, GIF_INDEX_INVALID, ptr::null_mut());
            expect_eq!(GIFReadGraphicsExtension(ptr::null(), &mut dur, &mut disp, &mut trans), 0);
            expect_eq!(
                GIFReadGraphicsExtension(gce_buf.as_ptr(), ptr::null_mut(), &mut disp, &mut trans),
                0
            );
            expect_eq!(
                GIFReadGraphicsExtension(gce_buf.as_ptr(), &mut dur, ptr::null_mut(), &mut trans),
                0
            );
            expect_eq!(
                GIFReadGraphicsExtension(gce_buf.as_ptr(), &mut dur, &mut disp, ptr::null_mut()),
                0
            );

            expect_eq!(GIFReadFrame(ptr::null_mut(), 0, &mut rect, &mut pic), 0);
            expect_eq!(GIFReadFrame(&mut gif, 0, ptr::null_mut(), &mut pic), 0);

            expect_eq!(
                GIFReadLoopCount(ptr::null_mut(), &mut nonnull_ext_buf, &mut loop_count),
                0
            );
            expect_eq!(GIFReadLoopCount(&mut gif, ptr::null_mut(), &mut loop_count), 0);
            expect_eq!(GIFReadLoopCount(&mut gif, &mut nonnull_ext_buf, ptr::null_mut()), 0);

            expect_eq!(GIFReadMetadata(ptr::null_mut(), &mut nonnull_ext_buf, &mut metadata), 0);
            expect_eq!(GIFReadMetadata(&mut gif, ptr::null_mut(), &mut metadata), 0);
            expect_eq!(GIFReadMetadata(&mut gif, &mut nonnull_ext_buf, ptr::null_mut()), 0);
            expect_eq!(GIFReadMetadata(&mut gif, &mut null_ext_buf, &mut metadata), 0);
        }

        // Null `picture` writes `rect`, passes `frame_memory_valid`, and returns `0` via
        // `WebPPictureView`.
        gif.Image.Width = 4;
        gif.Image.Height = 4;
        // SAFETY: `gif` has valid `Image` dimensions and `WebPPictureView` safely rejects null
        // `picture`.
        expect_eq!(
            unsafe { GIFReadFrame(&mut gif, GIF_INDEX_INVALID, &mut rect, ptr::null_mut()) },
            0
        );
        expect_eq!(rect.width, 4);
        expect_eq!(rect.height, 4);

        // `GIFReadFrame` writes `rect` and rejects negative/overflowing dimensions via
        // `frame_memory_valid` before any giflib calls.
        for (w, h) in [(-1, 4), (4, -1), (0x4000_0000, 5), (0x2000_0000, 9), (65536, 65537)] {
            gif.Image.Width = w;
            gif.Image.Height = h;
            // SAFETY: `gif`, `rect`, and `pic` are valid initialized objects; dimension checks
            // fail before any giflib calls.
            expect_eq!(
                unsafe { GIFReadFrame(&mut gif, GIF_INDEX_INVALID, &mut rect, &mut pic) },
                0
            );
            expect_eq!(rect.width, w);
            expect_eq!(rect.height, h);
        }

        // SAFETY: `pic` was allocated by `alloc_argb_pic`.
        unsafe {
            WebPPictureFree(&mut pic);
        }
        Ok(())
    }

    #[gtest]
    fn read_graphics_extension_parses_fields_and_rejects_bad_length() {
        let mut duration: c_int = -1;
        let mut dispose = GIFDisposeMethod::GifDisposeBackground;
        let mut transparent: c_int = 99;

        // Invalid length != 4 (only 1 byte allocated to ensure no OOB read).
        let short_buf: [GifByteType; 1] = [3];
        // SAFETY: `short_buf` has 1 initialized byte (`short_buf[0] == 3 != 4`), and output
        // pointers are valid.
        let ok = unsafe {
            GIFReadGraphicsExtension(
                short_buf.as_ptr(),
                &mut duration,
                &mut dispose,
                &mut transparent,
            )
        };
        expect_eq!(ok, 0);

        // Dispose = 2 (background), transparent bit set (0x01), delay = 0x0102 (258 * 10 = 2580ms),
        // transparent index = 42.
        let gce_bg: [GifByteType; 5] = [4, (2 << 2) | 0x01, 0x02, 0x01, 42];
        // SAFETY: `gce_bg` has 5 initialized bytes (`gce_bg[0] == 4`), and output pointers are
        // valid.
        let ok = unsafe {
            GIFReadGraphicsExtension(gce_bg.as_ptr(), &mut duration, &mut dispose, &mut transparent)
        };
        expect_eq!(ok, 1);
        expect_eq!(duration, 2580);
        expect_eq!(dispose, GIFDisposeMethod::GifDisposeBackground);
        expect_eq!(transparent, 42);

        // Dispose = 3 (restore previous), transparent bit unset.
        let gce_prev: [GifByteType; 5] = [4, 3 << 2, 5, 0, 99];
        // SAFETY: `gce_prev` has 5 initialized bytes (`gce_prev[0] == 4`), and output pointers are
        // valid.
        let ok = unsafe {
            GIFReadGraphicsExtension(
                gce_prev.as_ptr(),
                &mut duration,
                &mut dispose,
                &mut transparent,
            )
        };
        expect_eq!(ok, 1);
        expect_eq!(duration, 50);
        expect_eq!(dispose, GIFDisposeMethod::GifDisposeRestorePrevious);
        expect_eq!(transparent, GIF_INDEX_INVALID);

        // Dispose = 1 (do not dispose -> GifDisposeNone).
        let gce_none: [GifByteType; 5] = [4, 1 << 2, 0, 0, 0];
        // SAFETY: `gce_none` has 5 initialized bytes (`gce_none[0] == 4`), and output pointers are
        // valid.
        let ok = unsafe {
            GIFReadGraphicsExtension(
                gce_none.as_ptr(),
                &mut duration,
                &mut dispose,
                &mut transparent,
            )
        };
        expect_eq!(ok, 1);
        expect_eq!(duration, 0);
        expect_eq!(dispose, GIFDisposeMethod::GifDisposeNone);
        expect_eq!(transparent, GIF_INDEX_INVALID);
    }

    #[gtest]
    fn clear_copy_dispose_and_blend_canvas_operations() -> Result<()> {
        let mut curr = alloc_argb_pic(4, 4, 0xff11_2233)?;
        let mut prev = alloc_argb_pic(4, 4, 0xffaa_bbcc)?;
        let mut src = alloc_argb_pic(4, 4, 0x0000_0000)?;

        let rect = GIFFrameRect { x_offset: 1, y_offset: 1, width: 2, height: 2 };

        // Clear sub-rectangle only.
        // SAFETY: `curr` is a valid 4x4 ARGB `WebPPicture` and `rect` (1,1 2x2) is within bounds.
        unsafe {
            GIFClearPic(&mut curr, &rect);
        }
        expect_eq!(pixel_at(&curr, 0, 0), 0xff11_2233);
        expect_eq!(pixel_at(&curr, 1, 1), 0x0000_0000);
        expect_eq!(pixel_at(&curr, 2, 2), 0x0000_0000);
        expect_eq!(pixel_at(&curr, 3, 3), 0xff11_2233);

        // Dispose restore-previous copies only `rect` from `prev` into `curr`.
        // SAFETY: `prev` and `curr` are valid 4x4 ARGB pictures and `rect` is within bounds of
        // both.
        unsafe {
            GIFDisposeFrame(GIFDisposeMethod::GifDisposeRestorePrevious, &rect, &prev, &mut curr);
        }
        expect_eq!(pixel_at(&curr, 0, 0), 0xff11_2233);
        expect_eq!(pixel_at(&curr, 1, 1), 0xffaa_bbcc);
        expect_eq!(pixel_at(&curr, 2, 2), 0xffaa_bbcc);

        // Blend: alpha == 0 preserves `curr`, alpha != 0 overwrites `curr` inside `rect`.
        set_pixel(&mut src, 0, 0, 0xffff_0000); // Outside `rect`: ignored.
        set_pixel(&mut src, 1, 1, 0x00ff_0000); // Alpha == 0 inside `rect`: preserves `curr`.
        set_pixel(&mut src, 2, 1, 0x8012_3456); // Non-zero alpha inside `rect`: overwrites `curr`.
                                                // SAFETY: `src` and `curr` are valid 4x4 ARGB
                                                // pictures and `rect` is within bounds of both.
        unsafe {
            GIFBlendFrames(&src, &rect, &mut curr);
        }
        expect_eq!(pixel_at(&curr, 0, 0), 0xff11_2233);
        expect_eq!(pixel_at(&curr, 1, 1), 0xffaa_bbcc);
        expect_eq!(pixel_at(&curr, 2, 1), 0x8012_3456);

        // Copy full canvas from `curr` to `prev`.
        // SAFETY: `curr` and `prev` are valid allocated 4x4 ARGB pictures.
        unsafe {
            GIFCopyPixels(&curr, &mut prev);
        }
        expect_eq!(pixel_at(&prev, 0, 0), 0xff11_2233);
        expect_eq!(pixel_at(&prev, 2, 1), 0x8012_3456);

        // Dispose background clears `rect` to transparent.
        // SAFETY: `curr` is a valid 4x4 ARGB picture, `rect` is in bounds, and `prev_canvas` is
        // unused for `GifDisposeBackground`.
        unsafe {
            GIFDisposeFrame(GIFDisposeMethod::GifDisposeBackground, &rect, ptr::null(), &mut curr);
        }
        expect_eq!(pixel_at(&curr, 2, 1), 0x0000_0000);
        expect_eq!(pixel_at(&curr, 0, 0), 0xff11_2233);

        // Clear full picture when `rect` is null.
        // SAFETY: `curr` is a valid 4x4 ARGB picture and a null `rect` clears the full picture.
        unsafe {
            GIFClearPic(&mut curr, ptr::null());
        }
        expect_eq!(pixel_at(&curr, 0, 0), 0x0000_0000);
        expect_eq!(pixel_at(&curr, 3, 3), 0x0000_0000);

        // SAFETY: `src`, `prev`, and `curr` were initialized and allocated by `alloc_argb_pic`.
        unsafe {
            WebPPictureFree(&mut src);
            WebPPictureFree(&mut prev);
            WebPPictureFree(&mut curr);
        }
        Ok(())
    }

    // Test Utilities

    fn alloc_argb_pic(width: c_int, height: c_int, fill: u32) -> Result<WebPPicture> {
        // SAFETY: `WebPPicture` is a `#[repr(C)]` struct whose fields are primitive numbers,
        // booleans, raw pointers, `Option<extern "C" fn>` (null is `None`), and `#[repr(C)]` enums
        // (`WebPEncCSP::WebpYuv420 = 0`, `WebPEncodingError::Vp8EncOk = 0`) for which all-zero
        // bytes are a valid bit pattern.
        let mut pic: WebPPicture = unsafe { mem::zeroed() };
        verify_eq!(webp_picture_init(&mut pic), 1)?;
        pic.use_argb = 1;
        pic.width = width;
        pic.height = height;
        // SAFETY: `pic` was initialized by `webp_picture_init` with valid dimensions.
        verify_eq!(unsafe { WebPPictureAlloc(&mut pic) }, 1)?;
        for y in 0..height {
            for x in 0..width {
                set_pixel(&mut pic, x, y, fill);
            }
        }
        Ok(pic)
    }

    fn pixel_at(pic: &WebPPicture, x: c_int, y: c_int) -> u32 {
        assert!(
            x >= 0 && x < pic.width && y >= 0 && y < pic.height && pic.argb_stride >= pic.width
        );
        let stride = pic.argb_stride as usize;
        // SAFETY: Bounds were asserted above and `pic.argb` is allocated for `pic.height` rows of
        // `pic.argb_stride` pixels.
        unsafe { *pic.argb.add((y as usize) * stride + (x as usize)) }
    }

    fn set_pixel(pic: &mut WebPPicture, x: c_int, y: c_int, val: u32) {
        assert!(
            x >= 0 && x < pic.width && y >= 0 && y < pic.height && pic.argb_stride >= pic.width
        );
        let stride = pic.argb_stride as usize;
        // SAFETY: Bounds were asserted above and `pic.argb` is allocated for `pic.height` rows of
        // `pic.argb_stride` pixels.
        unsafe {
            *pic.argb.add((y as usize) * stride + (x as usize)) = val;
        }
    }
}
