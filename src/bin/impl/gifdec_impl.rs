// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! GIF decode implementation.

use libc::c_int;
#[cfg(feature = "webp_have_gif")]
use libc::{c_void, realloc, size_t};
#[cfg(feature = "webp_have_gif")]
use std::borrow::Cow;
#[cfg(feature = "webp_have_gif")]
use std::ffi::CStr;
#[cfg(feature = "webp_have_gif")]
use std::{mem, ptr, slice};

use crate::gifdec_rs::gif_ffi::{ColorMapObject, GifByteType, GifFileType};
#[cfg(feature = "webp_have_gif")]
use crate::gifdec_rs::gif_ffi::{DGifGetExtensionNext, DGifGetLine, GifErrorString, GifImageDesc, GIF_ERROR};
#[cfg(feature = "webp_have_gif")]
use crate::gifdec_rs::GIF_INDEX_INVALID;
use crate::gifdec_rs::{GIFDisposeMethod, GIFFrameRect};
#[cfg(feature = "webp_have_gif")]
use webp_rs::utils::{WebPCopyPixels, WebPCopyPlane, WebPFree, WebPMalloc};
use webp_rs::webp::encode::WebPPicture;
#[cfg(feature = "webp_have_gif")]
use webp_rs::webp::encode::{WebPPictureFree, WebPPictureView};
use webp_rs::webp::mux_types::WebPData;

#[cfg(feature = "webp_have_gif")]
const GIF_TRANSPARENT_COLOR: u32 = 0x0000_0000;
#[cfg(feature = "webp_have_gif")]
const GIF_WHITE_COLOR: u32 = 0xffff_ffff;
#[cfg(feature = "webp_have_gif")]
const GIF_TRANSPARENT_MASK: c_int = 0x01;
#[cfg(feature = "webp_have_gif")]
const GIF_DISPOSE_MASK: c_int = 0x07;
#[cfg(feature = "webp_have_gif")]
const GIF_DISPOSE_SHIFT: c_int = 2;

/// Given the index of background color and transparent color, returns the
/// corresponding background color (in BGRA format) in `bgcolor`.
///
/// # Safety
/// - `bgcolor` must be non-null, properly aligned, and valid for writes of a `u32`.
/// - If `color_map` is non-null, it must be properly aligned and point to a valid initialized
///   `ColorMapObject`.
/// - If `color_map` is non-null, `(*color_map).Colors` is non-null, and `bgcolor_index <
///   (*color_map).ColorCount`, then `bgcolor_index >= 0` and `(*color_map).Colors` must be properly
///   aligned and valid for reads of at least `bgcolor_index as usize + 1` initialized
///   `GifColorType` elements.
#[cfg(feature = "webp_have_gif")]
#[unsafe(export_name = prefix!(GIFGetBackgroundColor))]
pub unsafe extern "C" fn GIFGetBackgroundColor(
    color_map: *const ColorMapObject,
    bgcolor_index: c_int,
    transparent_index: c_int,
    bgcolor: *mut u32,
) {
    if transparent_index != GIF_INDEX_INVALID && bgcolor_index == transparent_index {
        // SAFETY: The caller guarantees `bgcolor` is non-null, aligned, and valid for writes.
        unsafe {
            *bgcolor = GIF_TRANSPARENT_COLOR; // Special case.
        }
    } else if color_map.is_null()
        // SAFETY: `color_map` was checked to be non-null above, and the caller guarantees it
        // points to a valid initialized `ColorMapObject`.
        || unsafe { (*color_map).Colors.is_null() }
        // SAFETY: `color_map` is non-null and valid per caller contract.
        || bgcolor_index >= unsafe { (*color_map).ColorCount }
    {
        // SAFETY: The caller guarantees `bgcolor` is non-null, aligned, and valid for writes.
        unsafe {
            *bgcolor = GIF_WHITE_COLOR;
        }
        eprintln!("GIF decode warning: invalid background color index. Assuming white background.");
    } else {
        // SAFETY: The checks above established that `color_map` and `(*color_map).Colors` are
        // non-null and `bgcolor_index < (*color_map).ColorCount`, and the caller guarantees
        // `bgcolor_index >= 0` and `(*color_map).Colors` is valid for reads at `bgcolor_index`.
        let color = unsafe { *(*color_map).Colors.offset(bgcolor_index as isize) };
        // SAFETY: The caller guarantees `bgcolor` is non-null, aligned, and valid for writes.
        unsafe {
            *bgcolor = (0xff_u32 << 24)
                | ((color.Red as u32) << 16)
                | ((color.Green as u32) << 8)
                | (color.Blue as u32);
        }
    }
}

/// Parses the given graphics extension data to get frame duration (in 1ms
/// units), dispose method and transparent color index.
/// Returns true (1) on success.
///
/// # Safety
/// - `buf` must be non-null and point to a GIF sub-block whose first byte (`*buf`) gives the
///   payload byte count, with at least `1 + (*buf as usize)` readable initialized bytes (so at
///   least 5 readable bytes when `*buf == 4`).
/// - `duration`, `dispose`, and `transparent_index` must be non-null, properly aligned, and valid
///   for writes.
#[cfg(feature = "webp_have_gif")]
#[unsafe(export_name = prefix!(GIFReadGraphicsExtension))]
pub unsafe extern "C" fn GIFReadGraphicsExtension(
    buf: *const GifByteType,
    duration: *mut c_int,
    dispose: *mut GIFDisposeMethod,
    transparent_index: *mut c_int,
) -> c_int {
    // SAFETY: The caller guarantees `buf` is non-null and valid for reading the sub-block length
    // byte at `*buf`.
    if unsafe { *buf } != 4 {
        return 0;
    }
    // SAFETY: We verified `*buf == 4` above, so `buf` is valid for reads of `1 + 4 = 5` bytes
    // (`buf[0..=4]`), and the caller guarantees `duration`, `dispose`, and `transparent_index` are
    // non-null, aligned, and valid for writes.
    unsafe {
        let flags = *buf.add(1) as c_int;
        let dispose_raw = (flags >> GIF_DISPOSE_SHIFT) & GIF_DISPOSE_MASK;
        let duration_raw = (*buf.add(2) as c_int) | ((*buf.add(3) as c_int) << 8); // In 10 ms units.
        *duration = duration_raw * 10; // Duration is in 1 ms units.
        *dispose = match dispose_raw {
            3 => GIFDisposeMethod::GifDisposeRestorePrevious,
            2 => GIFDisposeMethod::GifDisposeBackground,
            _ => GIFDisposeMethod::GifDisposeNone,
        };
        *transparent_index = if (flags & GIF_TRANSPARENT_MASK) != 0 {
            *buf.add(4) as c_int
        } else {
            GIF_INDEX_INVALID
        };
    }
    1
}

/// Remaps `len` paletted pixel indices in `src` into 32-bit ARGB pixels in `dst`.
///
/// # Safety
/// - `gif` must be non-null, properly aligned, and point to a valid initialized `GifFileType`.
/// - If `(*gif).Image.ColorMap` is non-null, it must point to a valid initialized `ColorMapObject`;
///   otherwise, if `(*gif).SColorMap` is non-null, it must point to a valid initialized
///   `ColorMapObject`.
/// - If the active `ColorMapObject` has a non-null `Colors` pointer and `ColorCount > 0`, `Colors`
///   must be properly aligned and valid for reads of `ColorCount as usize` initialized
///   `GifColorType` elements.
/// - If `len > 0`, `src` must be non-null and valid for reads of `len as usize` initialized `u8`
///   bytes, and `dst` must be non-null, properly aligned, and valid for writes of `len as usize`
///   `u32` elements without overlapping `src` or `Colors`.
#[cfg(feature = "webp_have_gif")]
unsafe fn remap(
    gif: *const GifFileType,
    src: *const u8,
    len: c_int,
    transparent_index: c_int,
    dst: *mut u32,
) -> c_int {
    // SAFETY: The caller guarantees `gif` is non-null, aligned, and points to a valid initialized
    // `GifFileType`.
    let cmap: *const ColorMapObject = unsafe {
        if !(*gif).Image.ColorMap.is_null() {
            (*gif).Image.ColorMap
        } else {
            (*gif).SColorMap
        }
    };
    if cmap.is_null() {
        return 1;
    }
    // SAFETY: `cmap` was checked to be non-null above, and the caller guarantees it points to a
    // valid initialized `ColorMapObject`.
    let (colors, color_count) = unsafe { ((*cmap).Colors, (*cmap).ColorCount) };
    if colors.is_null() || color_count <= 0 {
        return 0;
    }

    for i in 0..(len.max(0) as usize) {
        // SAFETY: `i < len as usize` (with `len > 0`), and the caller guarantees `src` is valid
        // for reads of `len as usize` bytes.
        let idx = unsafe { *src.add(i) } as c_int;
        if idx == transparent_index {
            // SAFETY: `i < len as usize`, and the caller guarantees `dst` is valid for writes of
            // `len as usize` `u32` elements.
            unsafe {
                *dst.add(i) = GIF_TRANSPARENT_COLOR;
            }
        } else if idx < color_count {
            // SAFETY: `idx` comes from a `u8`, so `0 <= idx < color_count`, and the caller
            // guarantees `colors` is valid for reads of `color_count as usize` elements.
            let c = unsafe { *colors.add(idx as usize) };
            // SAFETY: `i < len as usize`, and the caller guarantees `dst` is valid for writes of
            // `len as usize` `u32` elements.
            unsafe {
                *dst.add(i) = (c.Blue as u32)
                    | ((c.Green as u32) << 8)
                    | ((c.Red as u32) << 16)
                    | (0xff_u32 << 24);
            }
        } else {
            return 0;
        }
    }
    1
}

/// Reads the next GIF frame from `gif` into `picture`. Also, returns the GIF
/// frame dimensions and offsets in `gif_rect`.
/// Returns true (1) on success.
///
/// # Safety
/// - `gif`, `gif_rect`, and `picture` must be non-null, properly aligned, and point to valid
///   initialized objects.
/// - `gif` must be a valid open `GifFileType` positioned at an image record whose active color map
///   (if any) has a valid `Colors` buffer of `ColorCount` elements.
/// - `picture` must use ARGB format (`use_argb == true`) with an allocated `argb` buffer large
///   enough for its canvas (`height` rows of `argb_stride >= width` `u32` pixels).
#[cfg(feature = "webp_have_gif")]
#[unsafe(export_name = prefix!(GIFReadFrame))]
pub unsafe extern "C" fn GIFReadFrame(
    gif: *mut GifFileType,
    transparent_index: c_int,
    gif_rect: *mut GIFFrameRect,
    picture: *mut WebPPicture,
) -> c_int {
    // SAFETY: `WebPPicture` is a `#[repr(C)]` struct whose fields are primitive integers, booleans,
    // raw pointers, `Option<extern "C" fn>` (null is `None`), and `#[repr(C)]` enums
    // (`WebPEncCSP::WebpYuv420 = 0`, `WebPEncodingError::Vp8EncOk = 0`) for which all-zero bytes
    // are a valid bit pattern.
    let mut sub_image: WebPPicture = unsafe { mem::zeroed() };
    // SAFETY: The caller guarantees `gif` and `gif_rect` are non-null, aligned, and point to valid
    // initialized `GifFileType` and `GIFFrameRect` structs.
    let rect = unsafe {
        let image_desc: *const GifImageDesc = &raw const (*gif).Image;
        let rect = GIFFrameRect {
            x_offset: (*image_desc).Left,
            y_offset: (*image_desc).Top,
            width: (*image_desc).Width,
            height: (*image_desc).Height,
        };
        *gif_rect = rect;
        rect
    };

    let memory_needed: u64 = (4 as c_int).wrapping_mul(rect.width) as u64 * (rect.height as u64);
    if memory_needed != (memory_needed as size_t as u64) || memory_needed > (4_u64 << 32) {
        eprint!("Image is too large ({} x {}).", rect.width, rect.height);
        return 0;
    }

    // Use a view for the sub-picture:
    // SAFETY: `picture` is a valid initialized `WebPPicture` per the caller contract, and
    // `sub_image` is a valid mutable `WebPPicture` output struct.
    if unsafe {
        WebPPictureView(
            picture,
            rect.x_offset,
            rect.y_offset,
            rect.width,
            rect.height,
            &mut sub_image,
        )
    } == 0
    {
        eprintln!(
            "Sub-image {}x{} at position {},{} is invalid!",
            rect.width, rect.height, rect.x_offset, rect.y_offset
        );
        return 0;
    }
    let dst = sub_image.argb;

    let tmp = WebPMalloc((rect.width as usize) * mem::size_of::<u8>()) as *mut u8;
    let mut ok: c_int = 0;
    if !tmp.is_null() {
        'decode: {
            let stride = sub_image.argb_stride as usize;
            // SAFETY: The caller guarantees `gif` is non-null and valid.
            let is_interlaced = unsafe { (*gif).Image.Interlace };
            if is_interlaced {
                // Interlaced image.
                // We need 4 passes, with the following offsets and jumps.
                const INTERLACE_OFFSETS: [c_int; 4] = [0, 4, 2, 1];
                const INTERLACE_JUMPS: [c_int; 4] = [8, 8, 4, 2];
                for pass in 0..4 {
                    let mut y = INTERLACE_OFFSETS[pass];
                    while y < rect.height {
                        // SAFETY: `WebPPictureView` verified `rect.width > 0`, `rect.height > 0`,
                        // and `sub_image.argb_stride >= rect.width`, and `0 <= y < rect.height`, so
                        // `(y as usize) * stride` is in bounds of `sub_image.argb` and `row` is
                        // valid for writes of `rect.width as usize` `u32` pixels. `tmp` is
                        // non-null and allocated for `rect.width as usize` bytes.
                        unsafe {
                            let row = dst.add((y as usize) * stride);
                            if DGifGetLine(gif, tmp, rect.width) == GIF_ERROR {
                                break 'decode;
                            }
                            if remap(gif, tmp, rect.width, transparent_index, row) == 0 {
                                break 'decode;
                            }
                        }
                        y += INTERLACE_JUMPS[pass];
                    }
                }
            } else {
                // Non-interlaced image.
                for y in 0..rect.height {
                    // SAFETY: `WebPPictureView` verified `rect.width > 0`, `rect.height > 0`, and
                    // `sub_image.argb_stride >= rect.width`, and `0 <= y < rect.height`, so
                    // `(y as usize) * stride` is in bounds of `sub_image.argb` and `ptr` is valid
                    // for writes of `rect.width as usize` `u32` pixels. `tmp` is non-null and
                    // allocated for `rect.width as usize` bytes.
                    unsafe {
                        let ptr = dst.add((y as usize) * stride);
                        if DGifGetLine(gif, tmp, rect.width) == GIF_ERROR {
                            break 'decode;
                        }
                        if remap(gif, tmp, rect.width, transparent_index, ptr) == 0 {
                            break 'decode;
                        }
                    }
                }
            }
            ok = 1;
        }
    }

    if ok == 0 {
        // SAFETY: The caller guarantees `picture` is non-null, aligned, and valid for writes.
        unsafe {
            (*picture).error_code = sub_image.error_code;
        }
    }
    // SAFETY: `sub_image` was initialized by `WebPPictureView` above.
    unsafe {
        WebPPictureFree(&mut sub_image);
    }
    WebPFree(tmp as *mut c_void);
    ok
}

/// Parses loop count from the given Netscape extension data.
///
/// # Safety
/// - `gif`, `buf`, and `loop_count` must be non-null, properly aligned, and valid.
/// - `gif` must be a valid open `GifFileType` positioned inside an application extension record.
/// - `*buf` must be non-null and point to a GIF application extension header sub-block with at
///   least 12 initialized bytes (`1` length byte followed by 11 signature bytes).
#[cfg(feature = "webp_have_gif")]
#[unsafe(export_name = prefix!(GIFReadLoopCount))]
pub unsafe extern "C" fn GIFReadLoopCount(
    gif: *mut GifFileType,
    buf: *mut *mut GifByteType,
    loop_count: *mut c_int,
) -> c_int {
    // SAFETY: The caller guarantees `buf` and `*buf` are non-null and `*buf` is valid for reads of
    // at least 12 initialized bytes (`1` length byte + `11` signature bytes).
    debug_assert!(unsafe {
        let sig = slice::from_raw_parts((*buf).add(1), 11);
        sig == b"NETSCAPE2.0" || sig == b"ANIMEXTS1.0"
    });
    // SAFETY: `gif` is a valid open `GifFileType` and `buf` is a valid out-pointer.
    if unsafe { DGifGetExtensionNext(gif, buf) } == GIF_ERROR {
        return 0;
    }
    // SAFETY: `buf` is non-null and valid for reads.
    let block = unsafe { *buf };
    if block.is_null() {
        return 0; // Loop count sub-block missing.
    }
    // SAFETY: `DGifGetExtensionNext` succeeded with a non-null sub-block `block` whose first byte
    // `*block` is the payload byte count (`1 + (*block as usize)` valid bytes). Once `*block >= 3`
    // is verified, `block[0..=3]` are in bounds and initialized, and `loop_count` is valid for
    // writes per the caller contract.
    unsafe {
        if *block < 3 || *block.add(1) != 1 {
            return 0; // wrong size/marker
        }
        *loop_count = (*block.add(2) as c_int) | ((*block.add(3) as c_int) << 8);
    }
    1
}

/// Parses the given ICC or XMP extension data and stores it into `metadata`.
/// Returns true (1) on success.
///
/// # Safety
/// - `gif`, `buf`, and `metadata` must be non-null, properly aligned, and valid.
/// - `gif` must be a valid open `GifFileType` positioned inside an application extension record.
/// - `*buf` must be non-null and point to a GIF application extension header sub-block with at
///   least 12 initialized bytes (`1` length byte followed by 11 signature bytes).
/// - `(*metadata).bytes` must be either null (with `(*metadata).size == 0`) or a `malloc`/`realloc`
///   heap buffer of size `(*metadata).size`.
#[cfg(feature = "webp_have_gif")]
#[unsafe(export_name = prefix!(GIFReadMetadata))]
pub unsafe extern "C" fn GIFReadMetadata(
    gif: *mut GifFileType,
    buf: *mut *mut GifByteType,
    metadata: *mut WebPData,
) -> c_int {
    // SAFETY: The caller guarantees `buf` and `*buf` are non-null and `*buf` is valid for reads of
    // at least 12 initialized bytes (`1` length byte + `11` signature bytes).
    let sig = unsafe { slice::from_raw_parts((*buf).add(1), 11) };
    let is_xmp = sig == b"XMP DataXMP";
    let is_icc = sig == b"ICCRGBG1012";
    debug_assert!(is_xmp || is_icc);
    let _ = is_icc; // silence unused warning.

    // Construct metadata from sub-blocks.
    // Usual case (including ICC profile): In each sub-block, the
    // first byte specifies its size in bytes (0 to 255) and the
    // rest of the bytes contain the data.
    // Special case for XMP data: In each sub-block, the first byte
    // is also part of the XMP payload. XMP in GIF also has a 257
    // byte padding data. See the XMP specification for details.
    loop {
        // SAFETY: `gif` is a valid open `GifFileType` and `buf` is a valid out-pointer.
        if unsafe { DGifGetExtensionNext(gif, buf) } == GIF_ERROR {
            return 0;
        }
        // SAFETY: `buf` is non-null and valid for reads.
        let block = unsafe { *buf };
        if block.is_null() {
            break; // Finished.
        }
        // SAFETY: `DGifGetExtensionNext` succeeded and returned a non-null sub-block `block` whose
        // first byte `*block` is the payload length `block_len`, so `block` is valid for reads of
        // `block_len + 1` initialized bytes (`block[0..=block_len]`).
        let (subblock_size, subblock_bytes) = unsafe {
            let block_len = *block as size_t;
            let size: size_t = if is_xmp { block_len + 1 } else { block_len };
            debug_assert!(size > 0);
            let bytes: *const u8 = if is_xmp { block } else { block.add(1) };
            (size, bytes)
        };

        // Note: We store returned value in 'tmp' first, to avoid
        // leaking old memory in metadata->bytes on error.
        // SAFETY: The caller guarantees `metadata` is non-null, aligned, and valid.
        let cur_size = unsafe { (*metadata).size };
        let new_size = cur_size + subblock_size;
        // SAFETY: `(*metadata).bytes` is either null or a `malloc`/`realloc`-managed buffer of
        // `cur_size` bytes per the caller contract.
        let tmp = unsafe { realloc((*metadata).bytes as *mut c_void, new_size) as *mut u8 };
        if tmp.is_null() {
            return 0;
        }
        if subblock_size > 0 {
            // SAFETY: `tmp` was reallocated to `new_size = cur_size + subblock_size` bytes,
            // `subblock_bytes` is valid for `subblock_size` bytes in giflib's internal buffer, and
            // the two buffers do not overlap.
            unsafe {
                ptr::copy_nonoverlapping(subblock_bytes, tmp.add(cur_size), subblock_size);
            }
        }
        // SAFETY: `metadata` is non-null, aligned, and valid for writes.
        unsafe {
            (*metadata).bytes = tmp;
            (*metadata).size = new_size;
        }
    }
    if is_xmp {
        // XMP padding data is 0x01, 0xff, 0xfe ... 0x01, 0x00.
        const XMP_PADDING_SIZE: size_t = 257;
        // SAFETY: `metadata` is non-null, aligned, and valid for reads and writes.
        unsafe {
            if (*metadata).size > XMP_PADDING_SIZE {
                (*metadata).size -= XMP_PADDING_SIZE;
            }
        }
    }
    1
}

/// Clears the sub-rectangle `(left, top, width, height)` of `picture` to transparent black.
///
/// # Safety
/// - `picture` must be non-null, properly aligned, and point to a valid initialized ARGB
///   `WebPPicture`.
/// - When `width > 0 && height > 0`, `left >= 0`, `top >= 0`, `(*picture).argb_stride >= left +
///   width`, and `(*picture).argb` must be non-null, properly aligned, and valid for writes across
///   rows `top .. top + height` with stride `(*picture).argb_stride`.
#[cfg(feature = "webp_have_gif")]
unsafe fn clear_rectangle(
    picture: *mut WebPPicture,
    left: c_int,
    top: c_int,
    width: c_int,
    height: c_int,
) {
    if width <= 0 || height <= 0 {
        return;
    }
    // SAFETY: The caller guarantees `picture` is non-null and valid, `left >= 0`, `top >= 0`,
    // `width > 0`, `height > 0`, `(*picture).argb_stride >= left + width`, and `(*picture).argb`
    // is valid for writes across rows `top .. top + height` of `(*picture).argb_stride` `u32`
    // pixels.
    unsafe {
        let stride = (*picture).argb_stride as usize;
        let base = (*picture).argb.add((top as usize) * stride + (left as usize));
        let w = width as usize;
        for j in 0..(height as usize) {
            let dst = base.add(j * stride);
            for i in 0..w {
                *dst.add(i) = GIF_TRANSPARENT_COLOR;
            }
        }
    }
}

/// In the given `pic`, clear the pixels in `rect` to transparent color.
///
/// # Safety
/// - `pic` must be non-null, properly aligned, and point to a valid ARGB `WebPPicture` with
///   non-negative `width`, `height`, and `argb_stride >= width`, and an `argb` buffer valid for
///   writes of `height` rows of `argb_stride` `u32` pixels.
/// - If `rect` is non-null, it must be properly aligned and point to a valid `GIFFrameRect` within
///   `pic`'s bounds (`x_offset >= 0`, `y_offset >= 0`, `width >= 0`, `height >= 0`, `x_offset +
///   width <= (*pic).width`, `y_offset + height <= (*pic).height`).
#[cfg(feature = "webp_have_gif")]
#[unsafe(export_name = prefix!(GIFClearPic))]
pub unsafe extern "C" fn GIFClearPic(pic: *mut WebPPicture, rect: *const GIFFrameRect) {
    if !rect.is_null() {
        // SAFETY: `rect` was checked to be non-null, and the caller guarantees `pic` and `rect`
        // satisfy `clear_rectangle`'s safety preconditions.
        unsafe {
            let r = *rect;
            clear_rectangle(pic, r.x_offset, r.y_offset, r.width, r.height);
        }
    } else {
        // SAFETY: The caller guarantees `pic` is non-null and valid for clearing its full
        // `0..width` by `0..height` canvas.
        unsafe {
            let (width, height) = ((*pic).width, (*pic).height);
            clear_rectangle(pic, 0, 0, width, height);
        }
    }
}

/// Copy pixels from `src` to `dst` honoring strides. `src` and `dst` are assumed
/// to be already allocated.
///
/// # Safety
/// - `src` and `dst` must satisfy [`WebPCopyPixels`]'s safety preconditions (non-null, aligned,
///   valid initialized `WebPPicture` structs with matching dimensions and allocated buffers).
#[cfg(feature = "webp_have_gif")]
#[unsafe(export_name = prefix!(GIFCopyPixels))]
pub unsafe extern "C" fn GIFCopyPixels(src: *const WebPPicture, dst: *mut WebPPicture) {
    // SAFETY: The caller guarantees `src` and `dst` satisfy `WebPCopyPixels`'s preconditions.
    unsafe {
        WebPCopyPixels(src, dst);
    }
}

/// Dispose the pixels within `rect` of `curr_canvas` based on `dispose` method
/// and `prev_canvas`.
///
/// # Safety
/// - `rect` and `curr_canvas` must be non-null, properly aligned, and valid, with `*rect` within
///   `curr_canvas` bounds (`x_offset >= 0`, `y_offset >= 0`, `width >= 0`, `height >= 0`, `x_offset
///   + width <= (*curr_canvas).width`, `y_offset + height <= (*curr_canvas).height`,
///   `(*curr_canvas).argb_stride >= (*curr_canvas).width`).
/// - When `dispose == GIFDisposeMethod::GifDisposeRestorePrevious`, `prev_canvas` must also be
///   non-null, properly aligned, and valid with `*rect` within `prev_canvas` bounds and its `argb`
///   buffer non-overlapping with `curr_canvas`'s `argb` buffer.
#[cfg(feature = "webp_have_gif")]
#[unsafe(export_name = prefix!(GIFDisposeFrame))]
pub unsafe extern "C" fn GIFDisposeFrame(
    dispose: GIFDisposeMethod,
    rect: *const GIFFrameRect,
    prev_canvas: *const WebPPicture,
    curr_canvas: *mut WebPPicture,
) {
    debug_assert!(!rect.is_null());
    if dispose == GIFDisposeMethod::GifDisposeBackground {
        // SAFETY: The caller guarantees `curr_canvas` and `rect` satisfy `GIFClearPic`'s
        // preconditions.
        unsafe {
            GIFClearPic(curr_canvas, rect);
        }
    } else if dispose == GIFDisposeMethod::GifDisposeRestorePrevious {
        debug_assert!(!prev_canvas.is_null());
        // SAFETY: The caller guarantees `rect`, `prev_canvas`, and `curr_canvas` are non-null,
        // aligned, and valid, and that `*rect` has non-negative offsets/dimensions within both
        // canvases' ARGB buffers.
        let (r, src, src_stride, dst, dst_stride) = unsafe {
            let r = *rect;
            let src_stride = (*prev_canvas).argb_stride as isize;
            let src = (*prev_canvas)
                .argb
                .offset((r.x_offset as isize) + (r.y_offset as isize) * src_stride);
            let dst_stride = (*curr_canvas).argb_stride as isize;
            let dst = (*curr_canvas)
                .argb
                .offset((r.x_offset as isize) + (r.y_offset as isize) * dst_stride);
            (r, src, src_stride, dst, dst_stride)
        };
        WebPCopyPlane(
            src as *const u8,
            (4 * src_stride) as c_int,
            dst as *mut u8,
            (4 * dst_stride) as c_int,
            4 * r.width,
            r.height,
        );
    }
}

/// Given `src` picture and its frame rectangle `rect`, blend it into `dst`.
///
/// # Safety
/// - `src`, `rect`, and `dst` must be non-null, properly aligned, and point to valid initialized
///   ARGB `WebPPicture` and `GIFFrameRect` structs.
/// - `src` and `dst` must have matching dimensions, non-negative strides (`argb_stride >= width`),
///   and non-overlapping allocated `argb` buffers.
/// - `*rect` must have `x_offset >= 0`, `y_offset >= 0`, `width >= 0`, `height >= 0`, `x_offset +
///   width <= (*src).width`, and `y_offset + height <= (*src).height`.
#[cfg(feature = "webp_have_gif")]
#[unsafe(export_name = prefix!(GIFBlendFrames))]
pub unsafe extern "C" fn GIFBlendFrames(
    src: *const WebPPicture,
    rect: *const GIFFrameRect,
    dst: *mut WebPPicture,
) {
    // SAFETY: The caller guarantees `src`, `rect`, and `dst` are non-null, aligned, and valid.
    let (src_stride, dst_stride, r, src_argb, dst_argb) = unsafe {
        debug_assert!((*src).width == (*dst).width && (*src).height == (*dst).height);
        let r = *rect;
        ((*src).argb_stride as usize, (*dst).argb_stride as usize, r, (*src).argb, (*dst).argb)
    };
    for j in r.y_offset..(r.y_offset + r.height) {
        let j_idx = j as usize;
        for i in r.x_offset..(r.x_offset + r.width) {
            let i_idx = i as usize;
            // SAFETY: The caller guarantees `*rect` lies within `src` and `dst` with
            // `r.x_offset >= 0` and `r.y_offset >= 0`, so `j_idx * src_stride + i_idx` and
            // `j_idx * dst_stride + i_idx` are in bounds of `src_argb` and `dst_argb`.
            unsafe {
                let src_pixel = *src_argb.add(j_idx * src_stride + i_idx);
                let src_alpha = src_pixel >> 24;
                if src_alpha != 0 {
                    *dst_argb.add(j_idx * dst_stride + i_idx) = src_pixel;
                }
            }
        }
    }
}

/// Prints an error string based on `gif_error`.
///
/// # Safety
/// - `gif` must either be null or be properly aligned and point to a valid initialized
///   `GifFileType`.
#[cfg(feature = "webp_have_gif")]
#[unsafe(export_name = prefix!(GIFDisplayError))]
pub unsafe extern "C" fn GIFDisplayError(gif: *const GifFileType, gif_error: c_int) {
    // libgif 4.2.0 has retired PrintGifError() and added GifErrorString().
    // SAFETY: `gif` is checked for null, and the caller guarantees a non-null `gif` points to a
    // valid initialized `GifFileType`.
    let code = if gif.is_null() { gif_error } else { unsafe { (*gif).Error } };
    // Static string actually, hence the const char* cast.
    // SAFETY: `GifErrorString` accepts any `c_int` error code and returns either null or a pointer
    // to a static NUL-terminated string literal.
    let error_ptr = unsafe { GifErrorString(code) };
    let error_str: Cow<'_, str> = if error_ptr.is_null() {
        Cow::Borrowed("Unknown error")
    } else {
        // SAFETY: `error_ptr` is non-null and points to a static NUL-terminated C string returned
        // by `GifErrorString`.
        unsafe { CStr::from_ptr(error_ptr).to_string_lossy() }
    };
    eprintln!("GIFLib Error {gif_error}: {error_str}");
}

#[cfg(not(feature = "webp_have_gif"))]
fn error_gif_not_available() {
    eprintln!("GIF support not compiled. Please install the libgif-dev package before building.");
}

/// Stub for `GIFGetBackgroundColor` when `webp_have_gif` is disabled.
///
/// # Safety
/// This stub does not dereference any pointer arguments.
#[cfg(not(feature = "webp_have_gif"))]
#[unsafe(export_name = prefix!(GIFGetBackgroundColor))]
pub unsafe extern "C" fn GIFGetBackgroundColor(
    _color_map: *const ColorMapObject,
    _bgcolor_index: c_int,
    _transparent_index: c_int,
    _bgcolor: *mut u32,
) {
    error_gif_not_available();
}

/// Stub for `GIFReadGraphicsExtension` when `webp_have_gif` is disabled.
///
/// # Safety
/// This stub does not dereference any pointer arguments.
#[cfg(not(feature = "webp_have_gif"))]
#[unsafe(export_name = prefix!(GIFReadGraphicsExtension))]
pub unsafe extern "C" fn GIFReadGraphicsExtension(
    _buf: *const GifByteType,
    _duration: *mut c_int,
    _dispose: *mut GIFDisposeMethod,
    _transparent_index: *mut c_int,
) -> c_int {
    error_gif_not_available();
    0
}

/// Stub for `GIFReadFrame` when `webp_have_gif` is disabled.
///
/// # Safety
/// This stub does not dereference any pointer arguments.
#[cfg(not(feature = "webp_have_gif"))]
#[unsafe(export_name = prefix!(GIFReadFrame))]
pub unsafe extern "C" fn GIFReadFrame(
    _gif: *mut GifFileType,
    _transparent_index: c_int,
    _gif_rect: *mut GIFFrameRect,
    _picture: *mut WebPPicture,
) -> c_int {
    error_gif_not_available();
    0
}

/// Stub for `GIFReadLoopCount` when `webp_have_gif` is disabled.
///
/// # Safety
/// This stub does not dereference any pointer arguments.
#[cfg(not(feature = "webp_have_gif"))]
#[unsafe(export_name = prefix!(GIFReadLoopCount))]
pub unsafe extern "C" fn GIFReadLoopCount(
    _gif: *mut GifFileType,
    _buf: *mut *mut GifByteType,
    _loop_count: *mut c_int,
) -> c_int {
    error_gif_not_available();
    0
}

/// Stub for `GIFReadMetadata` when `webp_have_gif` is disabled.
///
/// # Safety
/// This stub does not dereference any pointer arguments.
#[cfg(not(feature = "webp_have_gif"))]
#[unsafe(export_name = prefix!(GIFReadMetadata))]
pub unsafe extern "C" fn GIFReadMetadata(
    _gif: *mut GifFileType,
    _buf: *mut *mut GifByteType,
    _metadata: *mut WebPData,
) -> c_int {
    error_gif_not_available();
    0
}

/// Stub for `GIFDisposeFrame` when `webp_have_gif` is disabled.
///
/// # Safety
/// This stub does not dereference any pointer arguments.
#[cfg(not(feature = "webp_have_gif"))]
#[unsafe(export_name = prefix!(GIFDisposeFrame))]
pub unsafe extern "C" fn GIFDisposeFrame(
    _dispose: GIFDisposeMethod,
    _rect: *const GIFFrameRect,
    _prev_canvas: *const WebPPicture,
    _curr_canvas: *mut WebPPicture,
) {
    error_gif_not_available();
}

/// Stub for `GIFBlendFrames` when `webp_have_gif` is disabled.
///
/// # Safety
/// This stub does not dereference any pointer arguments.
#[cfg(not(feature = "webp_have_gif"))]
#[unsafe(export_name = prefix!(GIFBlendFrames))]
pub unsafe extern "C" fn GIFBlendFrames(
    _src: *const WebPPicture,
    _rect: *const GIFFrameRect,
    _dst: *mut WebPPicture,
) {
    error_gif_not_available();
}

/// Stub for `GIFDisplayError` when `webp_have_gif` is disabled.
///
/// # Safety
/// This stub does not dereference any pointer arguments.
#[cfg(not(feature = "webp_have_gif"))]
#[unsafe(export_name = prefix!(GIFDisplayError))]
pub unsafe extern "C" fn GIFDisplayError(_gif: *const GifFileType, _gif_error: c_int) {
    error_gif_not_available();
}

/// Stub for `GIFClearPic` when `webp_have_gif` is disabled.
///
/// # Safety
/// This stub does not dereference any pointer arguments.
#[cfg(not(feature = "webp_have_gif"))]
#[unsafe(export_name = prefix!(GIFClearPic))]
pub unsafe extern "C" fn GIFClearPic(_pic: *mut WebPPicture, _rect: *const GIFFrameRect) {
    error_gif_not_available();
}

/// Stub for `GIFCopyPixels` when `webp_have_gif` is disabled.
///
/// # Safety
/// This stub does not dereference any pointer arguments.
#[cfg(not(feature = "webp_have_gif"))]
#[unsafe(export_name = prefix!(GIFCopyPixels))]
pub unsafe extern "C" fn GIFCopyPixels(_src: *const WebPPicture, _dst: *mut WebPPicture) {
    error_gif_not_available();
}
