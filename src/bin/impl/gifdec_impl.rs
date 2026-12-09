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
use libc::{c_void, realloc};
#[cfg(feature = "webp_have_gif")]
use std::borrow::Cow;
#[cfg(feature = "webp_have_gif")]
use std::ffi::CStr;
#[cfg(feature = "webp_have_gif")]
use std::io::{self, Write};
#[cfg(feature = "webp_have_gif")]
use std::mem::MaybeUninit;
#[cfg(feature = "webp_have_gif")]
use std::{mem, ptr, slice};

use crate::gifdec_rs::gif_ffi::{ColorMapObject, GifByteType, GifFileType};
#[cfg(feature = "webp_have_gif")]
use crate::gifdec_rs::gif_ffi::{DGifGetExtensionNext, DGifGetLine, GifColorType, GifErrorString, GIF_ERROR};
#[cfg(feature = "webp_have_gif")]
use crate::gifdec_rs::GIF_INDEX_INVALID;
use crate::gifdec_rs::{GIFDisposeMethod, GIFFrameRect};
#[cfg(feature = "webp_have_gif")]
use webp_rs::utils::{try_vec_filled, WebPCopyPixels};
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

#[cfg(feature = "webp_have_gif")]
#[deny(unsafe_code)]
mod parse {
    use libc::c_int;
    use std::io::{self, Write};
    use std::mem::MaybeUninit;

    use super::{
        GIF_DISPOSE_MASK, GIF_DISPOSE_SHIFT, GIF_TRANSPARENT_COLOR, GIF_TRANSPARENT_MASK,
        GIF_WHITE_COLOR,
    };
    use crate::gifdec_rs::gif_ffi::GifColorType;
    use crate::gifdec_rs::{GIFDisposeMethod, GIF_INDEX_INVALID};

    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(super) struct GraphicsExtension {
        pub(super) duration_ms: c_int,
        pub(super) dispose: GIFDisposeMethod,
        pub(super) transparent_index: c_int,
    }

    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(super) enum GifMetadataKind {
        Xmp,
        Icc,
    }

    #[inline]
    const fn argb_from_gif_color(color: GifColorType) -> u32 {
        (0xff_u32 << 24)
            | ((color.Red as u32) << 16)
            | ((color.Green as u32) << 8)
            | (color.Blue as u32)
    }

    /// Resolves a non-transparent background color from a validated GIF color map slice.
    pub(super) fn background_color_from_slice(
        colors: &[GifColorType],
        bgcolor_index: c_int,
    ) -> u32 {
        if let Some(&color) = usize::try_from(bgcolor_index).ok().and_then(|idx| colors.get(idx)) {
            return argb_from_gif_color(color);
        }
        let _ = writeln!(
            io::stderr(),
            "GIF decode warning: invalid background color index. Assuming white background."
        );
        GIF_WHITE_COLOR
    }

    /// Parses a 5-byte GIF graphics control extension sub-block `[4, flags, d0, d1, trans]`.
    pub(super) fn graphics_extension(subblock: &[u8; 5]) -> GraphicsExtension {
        let &[_, flags_byte, dur_lo, dur_hi, trans_idx] = subblock;
        let flags = flags_byte as c_int;
        let dispose_raw = (flags >> GIF_DISPOSE_SHIFT) & GIF_DISPOSE_MASK;
        let duration_raw = u16::from_le_bytes([dur_lo, dur_hi]) as c_int; // In 10 ms units.
        let dispose = match dispose_raw {
            3 => GIFDisposeMethod::GifDisposeRestorePrevious,
            2 => GIFDisposeMethod::GifDisposeBackground,
            _ => GIFDisposeMethod::GifDisposeNone,
        };
        let transparent_index = if (flags & GIF_TRANSPARENT_MASK) != 0 {
            trans_idx as c_int
        } else {
            GIF_INDEX_INVALID
        };
        GraphicsExtension { duration_ms: duration_raw * 10, dispose, transparent_index }
    }

    /// Validates that a GIF frame's dimensions are non-negative and fit within `usize` and the
    /// 16 GiB ARGB buffer limit without signed 32-bit multiplication overflow, returning
    /// `(width, height)` as `usize`.
    ///
    /// Intentionally differs from C's `4 * rect.width * (uint64_t)rect.height` expression for
    /// negative dimensions and widths `>= 0x2000_0000` (where 32-bit `4 * width` wrapped/UB in C),
    /// relying on `WebPPictureView` for the upper dimension bound.
    pub(super) fn frame_memory_valid(width: c_int, height: c_int) -> Option<(usize, usize)> {
        let (Ok(w), Ok(h)) = (usize::try_from(width), usize::try_from(height)) else {
            return None;
        };
        // `w` and `h` are `<= i32::MAX`, so `4 * w * h < 2^64` never overflows `u64`.
        let memory_needed = 4_u64 * (w as u64) * (h as u64);
        (usize::try_from(memory_needed).is_ok() && memory_needed <= (4_u64 << 32)).then_some((w, h))
    }

    /// Returns `true` when `header_subblock` carries a Netscape or AnimExts 11-byte signature.
    pub(super) fn is_loop_count_app_sig(header_subblock: &[u8]) -> bool {
        matches!(header_subblock.get(1..), Some(b"NETSCAPE2.0" | b"ANIMEXTS1.0"))
    }

    /// Parses the 16-bit loop count from a GIF Netscape/AnimExts extension data sub-block.
    pub(super) fn loop_count(subblock: &[u8]) -> Option<c_int> {
        let &[len, marker, lo, hi, ..] = subblock else {
            return None;
        };
        if len < 3 || marker != 1 {
            return None;
        }
        Some(u16::from_le_bytes([lo, hi]) as c_int)
    }

    /// Identifies an ICC or XMP GIF application extension header sub-block.
    pub(super) fn metadata_kind(header_subblock: &[u8]) -> Option<GifMetadataKind> {
        match header_subblock.get(1..) {
            Some(b"XMP DataXMP") => Some(GifMetadataKind::Xmp),
            Some(b"ICCRGBG1012") => Some(GifMetadataKind::Icc),
            _ => None,
        }
    }

    /// Returns the payload slice for an XMP or ICC metadata sub-block.
    ///
    /// For XMP, the leading sub-block length byte is also part of the XMP packet; for ICC and
    /// other metadata extensions, byte 0 is the payload length prefix and is excluded.
    pub(super) fn metadata_subblock_payload(
        subblock: &[u8],
        kind: Option<GifMetadataKind>,
    ) -> &[u8] {
        match kind {
            Some(GifMetadataKind::Xmp) => subblock,
            _ => subblock.get(1..).unwrap_or(&[]),
        }
    }

    /// Trims the 257-byte GIF XMP magic-trailer padding when `size > 257`.
    pub(super) fn trim_xmp_padding(size: usize) -> usize {
        // XMP padding data is 0x01, 0xff, 0xfe ... 0x01, 0x00.
        const XMP_PADDING_SIZE: usize = 257;
        if size > XMP_PADDING_SIZE {
            size - XMP_PADDING_SIZE
        } else {
            size
        }
    }

    /// Yields row indices `0..height` in GIF decode order (4-pass interlaced or top-to-bottom).
    pub(super) fn decode_row_order(height: usize, interlace: bool) -> impl Iterator<Item = usize> {
        const INTERLACE_PASSES: [(usize, usize); 4] = [(0, 8), (4, 8), (2, 4), (1, 2)];
        const NON_INTERLACE_PASSES: [(usize, usize); 1] = [(0, 1)];
        let passes: &[(usize, usize)] =
            if interlace { &INTERLACE_PASSES } else { &NON_INTERLACE_PASSES };
        // Interlaced GIFs decode non-sequential strides across 4 passes before filling every row.
        passes.iter().flat_map(move |&(offset, jump)| (offset..height).step_by(jump))
    }

    /// Remaps paletted pixel indices in `src` into 32-bit ARGB pixels in `dst`.
    ///
    /// Returns `true` without modifying `dst` when `colors` is `None`. Returns `false` if
    /// `colors` is `Some(&[])`, `src.len() != dst.len()`, or any non-transparent pixel index is
    /// out of range of `colors`.
    pub(super) fn remap(
        colors: Option<&[GifColorType]>,
        src: &[u8],
        transparent_index: c_int,
        dst: &mut [MaybeUninit<u32>],
    ) -> bool {
        let Some(colors) = colors else {
            return true;
        };
        if colors.is_empty() || src.len() != dst.len() {
            return false;
        }
        for (&pixel_idx, dst_pixel) in src.iter().zip(dst.iter_mut()) {
            let idx = c_int::from(pixel_idx);
            if idx == transparent_index {
                dst_pixel.write(GIF_TRANSPARENT_COLOR);
            } else if let Some(&color) = colors.get(usize::from(pixel_idx)) {
                dst_pixel.write(argb_from_gif_color(color));
            } else {
                return false;
            }
        }
        true
    }
}

#[cfg(feature = "webp_have_gif")]
#[deny(unsafe_code)]
mod canvas {
    use libc::c_int;
    use std::mem::{self, MaybeUninit};

    use super::GIF_TRANSPARENT_COLOR;
    use crate::gifdec_rs::GIFFrameRect;

    /// Validated element offset and slice length for a rectangular ARGB region inside a
    /// `WebPPicture`, bounded so the final row never overshoots past the last active pixel.
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(super) struct ValidatedArgbRectLayout {
        pub(super) full_elems: usize,
        pub(super) offset_elems: usize,
        pub(super) slice_len: usize,
        pub(super) stride: usize,
        pub(super) width: usize,
        pub(super) height: usize,
    }

    impl ValidatedArgbRectLayout {
        /// Validates picture dimensions, stride, optional sub-rectangle bounds, and `isize::MAX`
        /// byte-size limits without wrapping or overflowing.
        pub(super) fn new(
            pic_width: c_int,
            pic_height: c_int,
            argb_stride: c_int,
            rect: Option<GIFFrameRect>,
        ) -> Option<Self> {
            let pic_w = usize::try_from(pic_width).ok()?;
            let pic_h = usize::try_from(pic_height).ok()?;
            let stride = usize::try_from(argb_stride).ok()?;
            if pic_w == 0 || pic_h == 0 || stride < pic_w {
                return None;
            }
            let full_elems = (pic_h - 1).checked_mul(stride)?.checked_add(pic_w)?;
            full_elems.checked_mul(mem::size_of::<u32>()).filter(|&b| b <= isize::MAX as usize)?;

            let (left, top, width, height) = match rect {
                Some(r) => (
                    usize::try_from(r.x_offset).ok()?,
                    usize::try_from(r.y_offset).ok()?,
                    usize::try_from(r.width).ok()?,
                    usize::try_from(r.height).ok()?,
                ),
                None => (0, 0, pic_w, pic_h),
            };
            if width == 0 || height == 0 {
                return None;
            }
            let right = left.checked_add(width)?;
            let bottom = top.checked_add(height)?;
            if right > pic_w || bottom > pic_h {
                return None;
            }

            let offset_elems = top.checked_mul(stride)?.checked_add(left)?;
            let slice_len = (height - 1).checked_mul(stride)?.checked_add(width)?;
            Some(Self { full_elems, offset_elems, slice_len, stride, width, height })
        }
    }

    /// Borrowed rectangular view of ARGB pixel rows (`width <= stride`), backed by `MaybeUninit`
    /// so uninitialized inter-row stride padding is never assumed initialized.
    pub(super) struct ArgbRect<'a> {
        rows: &'a [MaybeUninit<u32>],
        stride: usize,
        width: usize,
        height: usize,
    }

    impl<'a> ArgbRect<'a> {
        pub(super) fn new(
            rows: &'a [MaybeUninit<u32>],
            stride: usize,
            width: usize,
            height: usize,
        ) -> Option<Self> {
            let min_len = height.checked_sub(1)?.checked_mul(stride)?.checked_add(width)?;
            if width == 0 || stride < width || rows.len() < min_len {
                return None;
            }
            Some(Self { rows: &rows[..min_len], stride, width, height })
        }

        pub(super) fn width(&self) -> usize {
            self.width
        }

        pub(super) fn height(&self) -> usize {
            self.height
        }

        pub(super) fn rows(&self) -> impl Iterator<Item = &[MaybeUninit<u32>]> {
            let width = self.width;
            self.rows.chunks(self.stride).filter_map(move |row| row.get(..width))
        }
    }

    /// Mutably borrowed rectangular view of ARGB pixel rows (`width <= stride`), backed by
    /// `MaybeUninit` so uninitialized buffers and inter-row stride padding are safe to write.
    pub(super) struct ArgbRectMut<'a> {
        rows: &'a mut [MaybeUninit<u32>],
        stride: usize,
        width: usize,
        height: usize,
    }

    impl<'a> ArgbRectMut<'a> {
        pub(super) fn new(
            rows: &'a mut [MaybeUninit<u32>],
            stride: usize,
            width: usize,
            height: usize,
        ) -> Option<Self> {
            let min_len = height.checked_sub(1)?.checked_mul(stride)?.checked_add(width)?;
            if width == 0 || stride < width || rows.len() < min_len {
                return None;
            }
            Some(Self { rows: &mut rows[..min_len], stride, width, height })
        }

        pub(super) fn width(&self) -> usize {
            self.width
        }

        pub(super) fn height(&self) -> usize {
            self.height
        }

        pub(super) fn row_mut(&mut self, y: usize) -> Option<&mut [MaybeUninit<u32>]> {
            if y >= self.height {
                return None;
            }
            let start = y.checked_mul(self.stride)?;
            let end = start.checked_add(self.width)?;
            self.rows.get_mut(start..end)
        }

        pub(super) fn rows_mut(&mut self) -> impl Iterator<Item = &mut [MaybeUninit<u32>]> {
            let width = self.width;
            self.rows.chunks_mut(self.stride).filter_map(move |row| row.get_mut(..width))
        }
    }

    /// Clears every pixel in `dst` to transparent black (`GIF_TRANSPARENT_COLOR`).
    pub(super) fn clear_rect(dst: &mut ArgbRectMut<'_>) {
        for row in dst.rows_mut() {
            row.fill(MaybeUninit::new(GIF_TRANSPARENT_COLOR));
        }
    }

    /// Copies pixels row-by-row from `src` to `dst`.
    pub(super) fn copy_rect(src: &ArgbRect<'_>, dst: &mut ArgbRectMut<'_>) {
        if src.width != dst.width || src.height != dst.height {
            return;
        }
        for (src_row, dst_row) in src.rows().zip(dst.rows_mut()) {
            dst_row.copy_from_slice(src_row);
        }
    }
}

/// Blends non-transparent pixels (`alpha != 0`) from `src` onto `dst`.
///
/// # Safety
/// - Every active pixel yielded by `src.rows()` (the first `width` elements of each row) must be
///   initialized.
#[cfg(feature = "webp_have_gif")]
unsafe fn blend_rect(src: &canvas::ArgbRect<'_>, dst: &mut canvas::ArgbRectMut<'_>) {
    if src.width() != dst.width() || src.height() != dst.height() {
        return;
    }
    for (src_row, dst_row) in src.rows().zip(dst.rows_mut()) {
        for (src_pixel, dst_pixel) in src_row.iter().zip(dst_row.iter_mut()) {
            // SAFETY: Caller guarantees every active pixel in `src.rows()` is initialized.
            let src_val = unsafe { src_pixel.assume_init_read() };
            if (src_val >> 24) != 0 {
                dst_pixel.write(src_val);
            }
        }
    }
}

/// Converts a `ColorMapObject` pointer into a validated slice of `GifColorType` entries.
/// Returns `&[]` if `color_map` is null, `Colors` is null, `ColorCount <= 0`, or the byte size
/// exceeds `isize::MAX`.
///
/// # Safety
/// - If `color_map` is non-null, it must be properly aligned and point to a `ColorMapObject` whose
///   `Colors` and `ColorCount` fields are initialized.
/// - If `(*color_map).Colors` is non-null and `(*color_map).ColorCount > 0`, `Colors` must be
///   valid for reads of `ColorCount as usize` consecutive initialized `GifColorType` elements in a
///   single live allocation, and must not be mutated through any alias for `'a`.
#[cfg(feature = "webp_have_gif")]
unsafe fn color_map_slice<'a>(color_map: *const ColorMapObject) -> &'a [GifColorType] {
    if color_map.is_null() {
        return &[];
    }
    // SAFETY: `color_map` was checked non-null and has initialized `Colors` and `ColorCount`
    // fields per the caller contract.
    let (colors, color_count) = unsafe { ((*color_map).Colors, (*color_map).ColorCount) };
    if colors.is_null() || color_count <= 0 {
        return &[];
    }
    let count = color_count as usize;
    if count > (isize::MAX as usize) / mem::size_of::<GifColorType>() {
        return &[];
    }
    // SAFETY: `colors` is non-null and 1-byte aligned for `GifColorType`, `count *
    // size_of::<GifColorType>() <= isize::MAX`, and the caller guarantees `count` initialized
    // elements in one live allocation for `'a`.
    unsafe { slice::from_raw_parts(colors, count) }
}

/// Returns the full GIF extension sub-block slice `block[0..=block_len]` (length `1 + *block as
/// usize`), or `None` if `block` is null.
///
/// # Safety
/// - If `block` is non-null, it must point to a valid GIF extension sub-block whose first byte
///   `*block` gives the payload byte count `block_len`, with at least `1 + block_len` consecutive
///   initialized `u8` bytes in a single live allocation valid for reads and not mutated through any
///   alias for `'a`.
#[cfg(feature = "webp_have_gif")]
unsafe fn gif_subblock_slice<'a>(block: *const GifByteType) -> Option<&'a [u8]> {
    if block.is_null() {
        return None;
    }
    // SAFETY: `block` was checked non-null, and the caller guarantees at least 1 initialized byte.
    let payload_len = unsafe { *block } as usize;
    // `1 + payload_len` is in `1..=256`, so it fits in `isize::MAX`, and `u8` has alignment 1.
    // SAFETY: Caller guarantees `block` is valid for reads of `1 + payload_len` initialized `u8`
    // bytes within a single live allocation and is not mutated through any alias for `'a`.
    Some(unsafe { slice::from_raw_parts(block, 1 + payload_len) })
}

/// Returns the 12-byte GIF application extension header slice (`1`-byte length + `11`-byte
/// application signature), or `None` if `header_ptr` is null.
///
/// # Safety
/// - If `header_ptr` is non-null, it must point to at least 12 consecutive initialized `u8` bytes
///   in a single live allocation valid for reads and not mutated through any alias for `'a`.
#[cfg(feature = "webp_have_gif")]
unsafe fn gif_app_header_slice<'a>(header_ptr: *const GifByteType) -> Option<&'a [u8]> {
    if header_ptr.is_null() {
        return None;
    }
    // SAFETY: `header_ptr` was checked non-null, `12 <= isize::MAX`, `u8` has alignment 1, and
    // the caller guarantees at least 12 consecutive initialized `u8` bytes in one live allocation
    // immutable for `'a`.
    Some(unsafe { slice::from_raw_parts(header_ptr, 12) })
}

/// Advances `gif` to the next extension sub-block and returns its validated byte slice, or
/// `Ok(None)` at the end of the extension. Returns `Err(())` on `GIF_ERROR`.
///
/// # Safety
/// - `gif` must be non-null, properly aligned, and point to a valid open `GifFileType` positioned
///   inside an extension record.
/// - `buf` must be non-null, properly aligned, and valid for reads and writes of a
///   `*mut GifByteType`.
/// - Any returned slice lifetime `'a` must not outlive the next `DGifGetExtensionNext` or
///   `DGifCloseFile` call on `gif`.
#[cfg(feature = "webp_have_gif")]
unsafe fn next_extension_subblock<'a>(
    gif: *mut GifFileType,
    buf: *mut *mut GifByteType,
) -> Result<Option<&'a [u8]>, ()> {
    // SAFETY: Caller guarantees `gif` and `buf` satisfy `DGifGetExtensionNext`'s preconditions.
    if unsafe { DGifGetExtensionNext(gif, buf) } == GIF_ERROR {
        return Err(());
    }
    // SAFETY: Caller guarantees `buf` is non-null and holds the sub-block pointer written by
    // `DGifGetExtensionNext`.
    let block = unsafe { *buf };
    // SAFETY: `DGifGetExtensionNext` succeeded; when `block` is non-null, it points to a valid
    // initialized GIF sub-block of `1 + (*block as usize)` bytes valid for `'a`.
    Ok(unsafe { gif_subblock_slice(block) })
}

/// Appends `payload` to `metadata`, reallocating `(*metadata).bytes` via `libc::realloc`.
/// Guarantees that empty payloads return `true` without dereferencing or reallocating, and that
/// `(*metadata).bytes.is_null() && (*metadata).size != 0` or `(*metadata).size + payload.len()`
/// overflowing `usize` / exceeding `isize::MAX` return `false` before `realloc` or dereferencing
/// `bytes`.
///
/// # Safety
/// - `metadata` must be non-null, properly aligned, and point to a valid initialized `WebPData`
///   whose `bytes` buffer does not alias `payload`.
/// - When `(*metadata).bytes` is non-null, it must be a `malloc`/`realloc`-managed heap buffer of
///   `(*metadata).size` bytes (or `(*metadata).size + payload.len()` must overflow `usize` / exceed
///   `isize::MAX`, in which case it is rejected before `realloc`).
#[cfg(feature = "webp_have_gif")]
unsafe fn append_webp_data(metadata: *mut WebPData, payload: &[u8]) -> bool {
    if payload.is_empty() {
        return true;
    }
    // SAFETY: Caller guarantees `metadata` is non-null and valid for reads.
    let cur_bytes = unsafe { (*metadata).bytes };
    // SAFETY: Caller guarantees `metadata` is non-null and valid for reads.
    let cur_size = unsafe { (*metadata).size };
    if cur_bytes.is_null() && cur_size != 0 {
        return false;
    }
    let Some(new_size) = cur_size.checked_add(payload.len()) else {
        return false;
    };
    if new_size > isize::MAX as usize {
        return false;
    }
    // Note: Store returned value in `tmp` first to avoid leaking old memory in `metadata->bytes`
    // on error.
    // SAFETY: `cur_bytes` is either null or a `malloc`/`realloc`-managed buffer of `cur_size`
    // bytes, and `new_size` is non-zero and `<= isize::MAX`.
    let tmp = unsafe { realloc(cur_bytes as *mut c_void, new_size) as *mut u8 };
    if tmp.is_null() {
        return false;
    }
    // SAFETY: `tmp` was reallocated to `new_size = cur_size + payload.len()` bytes
    // (`<= isize::MAX`), so `tmp.add(cur_size)` stays within the allocated object.
    let dst = unsafe { tmp.add(cur_size) };
    // SAFETY: `dst` is valid for writes of `payload.len()` bytes, `payload.as_ptr()` is valid for
    // reads of `payload.len()` bytes, and `tmp` is a distinct heap allocation that cannot overlap
    // `payload`.
    unsafe {
        ptr::copy_nonoverlapping(payload.as_ptr(), dst, payload.len());
    }
    // SAFETY: Caller guarantees `metadata` is non-null and valid for writes.
    unsafe {
        (*metadata).bytes = tmp;
    }
    // SAFETY: Caller guarantees `metadata` is non-null and valid for writes.
    unsafe {
        (*metadata).size = new_size;
    }
    true
}

/// Given the index of background color and transparent color, returns the
/// corresponding background color (in BGRA format) in `bgcolor`.
///
/// # Safety
/// - Null `bgcolor` is safely rejected (returns early without dereferencing). If `bgcolor` is
///   non-null, it must be properly aligned and valid for writes of a `u32`.
/// - If `color_map` is non-null and `bgcolor_index != transparent_index` (or
///   `transparent_index == GIF_INDEX_INVALID`), `color_map` must be properly aligned and point to a
///   valid initialized `ColorMapObject`.
/// - If that `ColorMapObject` has a non-null `Colors` pointer and `ColorCount > 0`, `Colors` must
///   be valid for reads of `ColorCount as usize` initialized `GifColorType` elements.
#[cfg(feature = "webp_have_gif")]
// SAFETY: `prefix!(GIFGetBackgroundColor)` is a globally unique C symbol matching
// `examples/gifdec.h`.
#[unsafe(export_name = prefix!(GIFGetBackgroundColor))]
pub unsafe extern "C" fn GIFGetBackgroundColor(
    color_map: *const ColorMapObject,
    bgcolor_index: c_int,
    transparent_index: c_int,
    bgcolor: *mut u32,
) {
    if bgcolor.is_null() {
        return;
    }
    let result = if transparent_index != GIF_INDEX_INVALID && bgcolor_index == transparent_index {
        GIF_TRANSPARENT_COLOR // Special case.
    } else {
        // SAFETY: `color_map` satisfies `color_map_slice`'s preconditions per the caller contract.
        let colors = unsafe { color_map_slice(color_map) };
        parse::background_color_from_slice(colors, bgcolor_index)
    };
    // SAFETY: `bgcolor` was checked non-null above and is valid and aligned for writes of `u32`.
    unsafe {
        *bgcolor = result;
    }
}

/// Parses the given graphics extension data to get frame duration (in 1ms
/// units), dispose method and transparent color index.
/// Returns true (1) on success.
///
/// # Safety
/// - Null pointers (`buf`, `duration`, `dispose`, `transparent_index`) are safely rejected
///   (returning `0` without dereferencing).
/// - If `buf` is non-null, it must point to at least 1 initialized byte giving the payload byte
///   count, and if `*buf == 4`, at least 5 consecutive initialized bytes (`buf[0..=4]`).
/// - If non-null, `duration`, `dispose`, and `transparent_index` must be properly aligned and valid
///   for writes.
#[cfg(feature = "webp_have_gif")]
// SAFETY: `prefix!(GIFReadGraphicsExtension)` is a globally unique C symbol matching
// `examples/gifdec.h`.
#[unsafe(export_name = prefix!(GIFReadGraphicsExtension))]
pub unsafe extern "C" fn GIFReadGraphicsExtension(
    buf: *const GifByteType,
    duration: *mut c_int,
    dispose: *mut GIFDisposeMethod,
    transparent_index: *mut c_int,
) -> c_int {
    if buf.is_null() || duration.is_null() || dispose.is_null() || transparent_index.is_null() {
        return 0;
    }
    // SAFETY: `buf` was checked non-null and is valid for reading the length byte `*buf`.
    if unsafe { *buf } != 4 {
        return 0;
    }
    // SAFETY: `*buf == 4` was verified above, so `buf` is valid for reads of 5 initialized bytes
    // (`buf[0..=4]`) per the caller contract.
    let subblock: &[u8; 5] = unsafe { &*(buf as *const [u8; 5]) };
    let ext = parse::graphics_extension(subblock);
    // SAFETY: `duration` was checked non-null and is valid and aligned for writes of `c_int`.
    unsafe {
        *duration = ext.duration_ms;
    }
    // SAFETY: `dispose` was checked non-null and is valid and aligned for writes of
    // `GIFDisposeMethod`.
    unsafe {
        *dispose = ext.dispose;
    }
    // SAFETY: `transparent_index` was checked non-null and is valid and aligned for writes of
    // `c_int`.
    unsafe {
        *transparent_index = ext.transparent_index;
    }
    1
}

/// Resolves the active GIF color map (`Image.ColorMap` or fallback `SColorMap`) as a validated
/// slice, returning `Ok(None)` when both pointers are null and `Err(())` when a non-null color map
/// has null `Colors`, non-positive `ColorCount`, or an invalid byte size.
///
/// # Safety
/// - `gif` must be non-null, properly aligned, and point to a valid initialized `GifFileType`.
/// - If the selected `ColorMapObject` is non-null, it must be properly aligned, initialized, and
///   any non-null `Colors` buffer of `ColorCount > 0` elements must remain valid for reads and
///   unmutated for `'a`.
#[cfg(feature = "webp_have_gif")]
unsafe fn active_color_map<'a>(gif: *const GifFileType) -> Result<Option<&'a [GifColorType]>, ()> {
    if gif.is_null() {
        return Err(());
    }
    // SAFETY: `gif` was checked non-null and points to a valid initialized `GifFileType`.
    let gif_ref = unsafe { &*gif };
    let cmap: *const ColorMapObject =
        if !gif_ref.Image.ColorMap.is_null() { gif_ref.Image.ColorMap } else { gif_ref.SColorMap };
    if cmap.is_null() {
        return Ok(None);
    }
    // SAFETY: `cmap` was checked non-null and satisfies `color_map_slice`'s preconditions per the
    // caller contract.
    let colors = unsafe { color_map_slice(cmap) };
    if colors.is_empty() {
        return Err(());
    }
    Ok(Some(colors))
}

/// Unpacks an ARGB `WebPPicture` and optional sub-rectangle into a safe borrowed [`canvas::ArgbRect`].
///
/// # Safety
/// - If `pic` is non-null, it must be properly aligned and point to a valid initialized
///   `WebPPicture`.
/// - When `pic` has positive dimensions and a non-null `argb` pointer with `argb_stride >= width`,
///   `argb` must be valid for reads across `(height - 1) * argb_stride + width` `u32`-sized
///   elements in one live allocation and must not be mutated through any alias for `'a`.
#[cfg(feature = "webp_have_gif")]
unsafe fn picture_argb_rect<'a>(
    pic: *const WebPPicture,
    rect: Option<GIFFrameRect>,
) -> Option<canvas::ArgbRect<'a>> {
    if pic.is_null() {
        return None;
    }
    // SAFETY: `pic` was checked non-null and points to a valid initialized `WebPPicture`.
    let pic_ref = unsafe { &*pic };
    let argb = pic_ref.argb;
    if argb.is_null() || !argb.is_aligned() {
        return None;
    }
    let layout = canvas::ValidatedArgbRectLayout::new(
        pic_ref.width,
        pic_ref.height,
        pic_ref.argb_stride,
        rect,
    )?;
    // SAFETY: `layout.offset_elems <= layout.full_elems` where `full_elems * size_of::<u32>() <=
    // isize::MAX`, and the caller guarantees `argb` is valid for reads across `full_elems`
    // elements in one allocation.
    let base = unsafe { argb.add(layout.offset_elems) };
    // SAFETY: `base` is non-null and `u32`-aligned (matching `MaybeUninit<u32>`),
    // `offset_elems + slice_len <= full_elems`, `slice_len * size_of::<MaybeUninit<u32>>() <=
    // isize::MAX`, and the caller guarantees `argb` is valid for reads and immutable for `'a`.
    let rows = unsafe { slice::from_raw_parts(base.cast::<MaybeUninit<u32>>(), layout.slice_len) };
    canvas::ArgbRect::new(rows, layout.stride, layout.width, layout.height)
}

/// Unpacks an ARGB `WebPPicture` and optional sub-rectangle into a safe mutable
/// [`canvas::ArgbRectMut`].
///
/// # Safety
/// - If `pic` is non-null, it must be properly aligned and point to a valid initialized
///   `WebPPicture`.
/// - When `pic` has positive dimensions and a non-null `argb` pointer with `argb_stride >= width`,
///   `argb` must be valid for reads and writes across `(height - 1) * argb_stride + width`
///   `u32`-sized elements in one live allocation without aliasing for `'a`.
#[cfg(feature = "webp_have_gif")]
unsafe fn picture_argb_rect_mut<'a>(
    pic: *mut WebPPicture,
    rect: Option<GIFFrameRect>,
) -> Option<canvas::ArgbRectMut<'a>> {
    if pic.is_null() {
        return None;
    }
    // SAFETY: `pic` was checked non-null and points to a valid initialized `WebPPicture`.
    let pic_ref = unsafe { &*pic };
    let argb = pic_ref.argb;
    if argb.is_null() || !argb.is_aligned() {
        return None;
    }
    let layout = canvas::ValidatedArgbRectLayout::new(
        pic_ref.width,
        pic_ref.height,
        pic_ref.argb_stride,
        rect,
    )?;
    // SAFETY: `layout.offset_elems <= layout.full_elems` where `full_elems * size_of::<u32>() <=
    // isize::MAX`, and the caller guarantees `argb` is valid for writes across `full_elems`
    // elements in one allocation.
    let base = unsafe { argb.add(layout.offset_elems) };
    // SAFETY: `base` is non-null and `u32`-aligned (matching `MaybeUninit<u32>`),
    // `offset_elems + slice_len <= full_elems`, `slice_len * size_of::<MaybeUninit<u32>>() <=
    // isize::MAX`, and the caller guarantees `argb` is valid for exclusive access for `'a`.
    let rows =
        unsafe { slice::from_raw_parts_mut(base.cast::<MaybeUninit<u32>>(), layout.slice_len) };
    canvas::ArgbRectMut::new(rows, layout.stride, layout.width, layout.height)
}

/// Decodes raster rows from `gif` into `dst_rows` using `tmp` as a single-row scratch buffer.
///
/// # Safety
/// - `gif` must be non-null, aligned, and point to a valid open `GifFileType` positioned at an
///   image's raster data, with active color map `Colors` valid for reads across each row's
///   `remap` call.
#[cfg(feature = "webp_have_gif")]
unsafe fn decode_gif_rows(
    gif: *mut GifFileType,
    transparent_index: c_int,
    interlace: bool,
    tmp: &mut [u8],
    dst_rows: &mut canvas::ArgbRectMut<'_>,
) -> bool {
    let Ok(line_len) = c_int::try_from(tmp.len()) else {
        return false;
    };
    for y in parse::decode_row_order(dst_rows.height(), interlace) {
        let Some(row) = dst_rows.row_mut(y) else {
            return false;
        };
        // SAFETY: `gif` is a valid open `GifFileType` positioned at raster data, and `tmp` has
        // `line_len as usize` writable bytes.
        if unsafe { DGifGetLine(gif, tmp.as_mut_ptr(), line_len) } == GIF_ERROR {
            return false;
        }
        // SAFETY: `gif` is a valid open `GifFileType` whose active color map is valid and
        // unmutated for the duration of `parse::remap`.
        let Ok(colors) = (unsafe { active_color_map(gif) }) else {
            return false;
        };
        if !parse::remap(colors, tmp, transparent_index, row) {
            return false;
        }
    }
    true
}

// TODO: b/425837989 - Unify this WebPPicture RAII guard with other copies in the codebase.
#[cfg(feature = "webp_have_gif")]
struct SubPictureGuard(WebPPicture);

#[cfg(feature = "webp_have_gif")]
impl Drop for SubPictureGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0` was initialized by `WebPPictureView` or `WebPPicture::default()`, for
        // which `WebPPictureFree` is safe (a no-op when unallocated/view).
        unsafe {
            WebPPictureFree(&mut self.0);
        }
    }
}

/// Reads the next GIF frame from `gif` into `picture`. Also, returns the GIF
/// frame dimensions and offsets in `gif_rect`.
/// Returns true (1) on success.
///
/// # Safety
/// - Null `gif` or `gif_rect` are safely rejected (returning `0` without dereferencing); null
///   `picture` is rejected by `WebPPictureView` after `*gif_rect` is written and
///   `frame_memory_valid` passes. When non-null, `gif`, `gif_rect`, and `picture` must be properly
///   aligned and point to valid initialized objects (`gif` only needs `(*gif).Image` integer fields
///   initialized if `frame_memory_valid` rejects the dimensions before any giflib call).
/// - `gif` must be a valid open `GifFileType` positioned at an image record whose active color map
///   (if any) has a valid `Colors` buffer of `ColorCount` elements when dimensions are valid.
/// - `picture` (when non-null) must use ARGB format (`use_argb != 0`) with an allocated `argb`
///   buffer large enough for its canvas (`height` rows of `argb_stride >= width` `u32`-sized
///   elements; pixels do not need to be pre-initialized).
#[cfg(feature = "webp_have_gif")]
// SAFETY: `prefix!(GIFReadFrame)` is a globally unique C symbol matching `examples/gifdec.h`.
#[unsafe(export_name = prefix!(GIFReadFrame))]
pub unsafe extern "C" fn GIFReadFrame(
    gif: *mut GifFileType,
    transparent_index: c_int,
    gif_rect: *mut GIFFrameRect,
    picture: *mut WebPPicture,
) -> c_int {
    if gif.is_null() || gif_rect.is_null() {
        return 0;
    }
    let mut sub_image = SubPictureGuard(WebPPicture::default());
    // SAFETY: `gif` was checked non-null and has initialized `Image` dimension/offset fields per
    // the caller contract.
    let rect = unsafe {
        GIFFrameRect {
            x_offset: (*gif).Image.Left,
            y_offset: (*gif).Image.Top,
            width: (*gif).Image.Width,
            height: (*gif).Image.Height,
        }
    };
    // SAFETY: `gif_rect` was checked non-null and is valid and aligned for writes of
    // `GIFFrameRect`.
    unsafe {
        *gif_rect = rect;
    }

    let Some((line_len, _height)) = parse::frame_memory_valid(rect.width, rect.height) else {
        let _ = write!(io::stderr(), "Image is too large ({} x {}).", rect.width, rect.height);
        return 0;
    };

    // Use a view for the sub-picture:
    // SAFETY: `picture` is either null (safely rejected by `WebPPictureView`) or a valid
    // initialized `WebPPicture`, and `sub_image.0` is a valid mutable `WebPPicture` output struct.
    if unsafe {
        WebPPictureView(
            picture,
            rect.x_offset,
            rect.y_offset,
            rect.width,
            rect.height,
            &mut sub_image.0,
        )
    } == 0
    {
        let _ = writeln!(
            io::stderr(),
            "Sub-image {}x{} at position {},{} is invalid!",
            rect.width,
            rect.height,
            rect.x_offset,
            rect.y_offset
        );
        return 0;
    }

    let mut ok: c_int = 0;
    if sub_image.0.use_argb != 0
        && let Some(mut tmp) = try_vec_filled(line_len, 0_u8)
        // SAFETY: `WebPPictureView` initialized `sub_image.0` as an ARGB view into `picture`,
        // whose `argb` buffer satisfies `GIFReadFrame`'s `# Safety` contract.
        && let Some(mut dst_rows) = (unsafe { picture_argb_rect_mut(&mut sub_image.0, None) })
    {
        // SAFETY: `frame_memory_valid` and `WebPPictureView` passed, so `gif` points to a valid
        // initialized `GifFileType` with initialized `Image.Interlace` per the caller contract.
        let interlace = unsafe { (*gif).Image.Interlace };
        // SAFETY: `gif` is a valid open `GifFileType` positioned at raster data and `dst_rows`
        // matches `rect.width` x `rect.height`.
        if unsafe { decode_gif_rows(gif, transparent_index, interlace, &mut tmp, &mut dst_rows) } {
            ok = 1;
        }
    }

    if ok == 0 {
        // SAFETY: `WebPPictureView` succeeded above, so `picture` is non-null, aligned, and valid
        // for writes.
        unsafe {
            (*picture).error_code = sub_image.0.error_code;
        }
    }
    ok
}

/// Parses loop count from the given Netscape extension data.
///
/// # Safety
/// - Null pointers (`gif`, `buf`, `loop_count`) are safely rejected (returning `0` without
///   dereferencing). When non-null, `gif`, `buf`, and `loop_count` must be properly aligned and
///   valid.
/// - `gif` must be a valid open `GifFileType` positioned inside an application extension record.
/// - In debug builds, when `*buf` is non-null, it must point to a GIF application extension header
///   sub-block with at least 12 initialized bytes (`1` length byte followed by 11 signature bytes).
#[cfg(feature = "webp_have_gif")]
// SAFETY: `prefix!(GIFReadLoopCount)` is a globally unique C symbol matching
// `examples/gifdec.h`.
#[unsafe(export_name = prefix!(GIFReadLoopCount))]
pub unsafe extern "C" fn GIFReadLoopCount(
    gif: *mut GifFileType,
    buf: *mut *mut GifByteType,
    loop_count: *mut c_int,
) -> c_int {
    if gif.is_null() || buf.is_null() || loop_count.is_null() {
        return 0;
    }
    debug_assert!({
        // SAFETY: `buf` was checked non-null above and points to a valid `*mut GifByteType`.
        let header_ptr = unsafe { *buf };
        // SAFETY: When non-null, `header_ptr` points to at least 12 initialized bytes that are
        // not mutated before `is_loop_count_app_sig` finishes (before `next_extension_subblock`
        // below).
        let header = unsafe { gif_app_header_slice(header_ptr) };
        header.is_some_and(parse::is_loop_count_app_sig)
    });

    // SAFETY: `gif` and `buf` satisfy `next_extension_subblock`'s preconditions, and `subblock` is
    // only read before returning.
    let Ok(Some(subblock)) = (unsafe { next_extension_subblock(gif, buf) }) else {
        return 0; // Error or loop count sub-block missing.
    };
    let Some(count) = parse::loop_count(subblock) else {
        return 0; // wrong size/marker
    };
    // SAFETY: `loop_count` was checked non-null and is valid and aligned for writes of `c_int`.
    unsafe {
        *loop_count = count;
    }
    1
}

/// Parses the given ICC or XMP extension data and stores it into `metadata`.
/// Returns true (1) on success.
///
/// # Safety
/// - Null pointers (`gif`, `buf`, `metadata`, or `*buf`) are safely rejected (returning `0` without
///   dereferencing). When non-null, `gif`, `buf`, and `metadata` must be properly aligned and
///   valid, and `metadata` must not alias `gif`, `buf`, or giflib's internal extension buffers.
/// - `gif` must be a valid open `GifFileType` positioned inside an application extension record.
/// - When `*buf` is non-null, it must point to a GIF application extension header sub-block with
///   at least 12 initialized bytes (`1` length byte followed by 11 signature bytes).
/// - `(*metadata).bytes` must be either null (with `(*metadata).size == 0`) or a `malloc`/`realloc`
///   heap buffer of size `(*metadata).size`.
#[cfg(feature = "webp_have_gif")]
// SAFETY: `prefix!(GIFReadMetadata)` is a globally unique C symbol matching `examples/gifdec.h`.
#[unsafe(export_name = prefix!(GIFReadMetadata))]
pub unsafe extern "C" fn GIFReadMetadata(
    gif: *mut GifFileType,
    buf: *mut *mut GifByteType,
    metadata: *mut WebPData,
) -> c_int {
    if gif.is_null() || buf.is_null() || metadata.is_null() {
        return 0;
    }
    // SAFETY: `buf` was checked non-null and points to a valid `*mut GifByteType` header pointer.
    let header_ptr = unsafe { *buf };
    if header_ptr.is_null() {
        return 0;
    }
    // SAFETY: `header_ptr` was checked non-null and points to at least 12 initialized bytes of a
    // GIF application extension header sub-block not mutated before `metadata_kind` finishes
    // (before the first `next_extension_subblock` call).
    let kind = unsafe { gif_app_header_slice(header_ptr) }.and_then(parse::metadata_kind);
    debug_assert!(kind.is_some());

    // Construct metadata from sub-blocks.
    // Usual case (including ICC profile): In each sub-block, the
    // first byte specifies its size in bytes (0 to 255) and the
    // rest of the bytes contain the data.
    // Special case for XMP data: In each sub-block, the first byte
    // is also part of the XMP payload. XMP in GIF also has a 257
    // byte padding data. See the XMP specification for details.
    loop {
        // SAFETY: `gif` and `buf` satisfy `next_extension_subblock`'s preconditions, and `subblock`
        // is dropped before the next `next_extension_subblock` call on `gif`.
        let subblock = match unsafe { next_extension_subblock(gif, buf) } {
            Ok(Some(slice)) => slice,
            Ok(None) => break, // Finished.
            Err(()) => return 0,
        };
        let payload = parse::metadata_subblock_payload(subblock, kind);
        debug_assert!(!payload.is_empty());
        // SAFETY: `metadata` was checked non-null, satisfies the `malloc`/`realloc` contract, and
        // does not alias `payload` in giflib's internal buffer.
        if !unsafe { append_webp_data(metadata, payload) } {
            return 0;
        }
    }
    if kind == Some(parse::GifMetadataKind::Xmp) {
        // SAFETY: `metadata` was checked non-null and is valid for reads of `size`.
        let cur_size = unsafe { (*metadata).size };
        let trimmed_size = parse::trim_xmp_padding(cur_size);
        // SAFETY: `metadata` was checked non-null and is valid for writes of `size`.
        unsafe {
            (*metadata).size = trimmed_size;
        }
    }
    1
}

/// In the given `pic`, clear the pixels in `rect` to transparent color.
///
/// # Safety
/// - Null `pic` or invalid/empty bounds are safely ignored; when non-null, `pic` must be properly
///   aligned and point to a valid ARGB `WebPPicture` with `argb_stride >= width` and an `argb`
///   buffer valid for exclusive reads and writes across `(height - 1) * argb_stride + width`
///   `u32`-sized elements (pixels do not need to be pre-initialized).
/// - If `rect` is non-null, it must be properly aligned and point to a valid `GIFFrameRect`.
#[cfg(feature = "webp_have_gif")]
// SAFETY: `prefix!(GIFClearPic)` is a globally unique C symbol matching `examples/gifdec.h`.
#[unsafe(export_name = prefix!(GIFClearPic))]
pub unsafe extern "C" fn GIFClearPic(pic: *mut WebPPicture, rect: *const GIFFrameRect) {
    if pic.is_null() {
        return;
    }
    // SAFETY: `rect` is either null or guaranteed by the caller to be aligned and point to a valid
    // initialized `GIFFrameRect`.
    let rect_opt = unsafe { rect.as_ref().copied() };
    // SAFETY: `pic` was checked non-null and satisfies `picture_argb_rect_mut`'s preconditions per
    // the caller contract.
    if let Some(mut dst_rows) = unsafe { picture_argb_rect_mut(pic, rect_opt) } {
        canvas::clear_rect(&mut dst_rows);
    }
}

/// Copy pixels from `src` to `dst` honoring strides. `src` and `dst` are assumed
/// to be already allocated.
///
/// # Safety
/// - `src` and `dst` must satisfy [`WebPCopyPixels`]'s safety preconditions (non-null, aligned,
///   valid initialized `WebPPicture` structs with matching dimensions and allocated buffers).
#[cfg(feature = "webp_have_gif")]
// SAFETY: `prefix!(GIFCopyPixels)` is a globally unique C symbol matching `examples/gifdec.h`.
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
///   buffer non-overlapping with `curr_canvas`'s `argb` buffer (inter-row stride padding need not
///   be initialized).
/// - `curr_canvas`'s `argb` buffer does not need to be pre-initialized.
#[cfg(feature = "webp_have_gif")]
// SAFETY: `prefix!(GIFDisposeFrame)` is a globally unique C symbol matching `examples/gifdec.h`.
#[unsafe(export_name = prefix!(GIFDisposeFrame))]
pub unsafe extern "C" fn GIFDisposeFrame(
    dispose: GIFDisposeMethod,
    rect: *const GIFFrameRect,
    prev_canvas: *const WebPPicture,
    curr_canvas: *mut WebPPicture,
) {
    debug_assert!(!rect.is_null());
    if rect.is_null() || curr_canvas.is_null() {
        return;
    }
    // SAFETY: `rect` was checked non-null and points to a valid initialized `GIFFrameRect`.
    let frame_rect = unsafe { *rect };
    if dispose == GIFDisposeMethod::GifDisposeBackground {
        // SAFETY: `curr_canvas` was checked non-null and satisfies `picture_argb_rect_mut`'s
        // preconditions per the caller contract.
        if let Some(mut dst_rows) = unsafe { picture_argb_rect_mut(curr_canvas, Some(frame_rect)) }
        {
            canvas::clear_rect(&mut dst_rows);
        }
    } else if dispose == GIFDisposeMethod::GifDisposeRestorePrevious {
        debug_assert!(!prev_canvas.is_null());
        if prev_canvas.is_null() || ptr::eq(prev_canvas, curr_canvas) {
            return;
        }
        // SAFETY: `prev_canvas` was checked non-null and points to a valid initialized
        // `WebPPicture`.
        let prev_argb = unsafe { (*prev_canvas).argb };
        // SAFETY: `curr_canvas` was checked non-null and points to a valid initialized
        // `WebPPicture`.
        let curr_argb = unsafe { (*curr_canvas).argb };
        if prev_argb == curr_argb {
            return;
        }
        // SAFETY: `prev_canvas` was checked non-null and its `argb` buffer does not alias
        // `curr_canvas`'s `argb` buffer per the caller contract.
        let src_rows = unsafe { picture_argb_rect(prev_canvas, Some(frame_rect)) };
        // SAFETY: `curr_canvas` was checked non-null and its `argb` buffer is exclusively owned
        // and non-overlapping with `prev_canvas` per the caller contract.
        let dst_rows = unsafe { picture_argb_rect_mut(curr_canvas, Some(frame_rect)) };
        if let (Some(src_rows), Some(mut dst_rows)) = (src_rows, dst_rows) {
            canvas::copy_rect(&src_rows, &mut dst_rows);
        }
    }
}

/// Given `src` picture and its frame rectangle `rect`, blend it into `dst`.
///
/// # Safety
/// - `src`, `rect`, and `dst` must be non-null, properly aligned, and point to valid initialized
///   ARGB `WebPPicture` and `GIFFrameRect` structs.
/// - `src` and `dst` must have matching dimensions, non-negative strides (`argb_stride >= width`),
///   and non-overlapping allocated `argb` buffers, with every active pixel of `src` within `*rect`
///   initialized (inter-row stride padding need not be initialized).
/// - `*rect` must have `x_offset >= 0`, `y_offset >= 0`, `width >= 0`, `height >= 0`, `x_offset +
///   width <= (*src).width`, and `y_offset + height <= (*src).height`.
#[cfg(feature = "webp_have_gif")]
// SAFETY: `prefix!(GIFBlendFrames)` is a globally unique C symbol matching `examples/gifdec.h`.
#[unsafe(export_name = prefix!(GIFBlendFrames))]
pub unsafe extern "C" fn GIFBlendFrames(
    src: *const WebPPicture,
    rect: *const GIFFrameRect,
    dst: *mut WebPPicture,
) {
    if src.is_null() || rect.is_null() || dst.is_null() || ptr::eq(src, dst) {
        return;
    }
    // SAFETY: `src` was checked non-null and points to a valid initialized `WebPPicture`.
    let src_ref = unsafe { &*src };
    // SAFETY: `dst` was checked non-null and points to a valid initialized `WebPPicture`.
    let dst_ref = unsafe { &*dst };
    debug_assert!(src_ref.width == dst_ref.width && src_ref.height == dst_ref.height);
    if src_ref.argb == dst_ref.argb {
        return;
    }
    // SAFETY: `rect` was checked non-null and points to a valid initialized `GIFFrameRect`.
    let frame_rect = unsafe { *rect };
    // SAFETY: `src` has a non-overlapping `argb` buffer with `dst` per the caller contract and
    // satisfies `picture_argb_rect`.
    let src_rows = unsafe { picture_argb_rect(src, Some(frame_rect)) };
    // SAFETY: `dst` has an exclusively owned `argb` buffer non-overlapping with `src` per the
    // caller contract and satisfies `picture_argb_rect_mut`.
    let dst_rows = unsafe { picture_argb_rect_mut(dst, Some(frame_rect)) };
    if let (Some(src_rows), Some(mut dst_rows)) = (src_rows, dst_rows) {
        // SAFETY: `src` has initialized active pixels within `*rect` per `GIFBlendFrames`'s
        // `# Safety` contract.
        unsafe {
            blend_rect(&src_rows, &mut dst_rows);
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
// SAFETY: `prefix!(GIFGetBackgroundColor)` is a globally unique C symbol matching
// `examples/gifdec.h`.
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
// SAFETY: `prefix!(GIFReadGraphicsExtension)` is a globally unique C symbol matching
// `examples/gifdec.h`.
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
// SAFETY: `prefix!(GIFReadFrame)` is a globally unique C symbol matching `examples/gifdec.h`.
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
// SAFETY: `prefix!(GIFReadLoopCount)` is a globally unique C symbol matching
// `examples/gifdec.h`.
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
// SAFETY: `prefix!(GIFReadMetadata)` is a globally unique C symbol matching `examples/gifdec.h`.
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

#[cfg(all(test, feature = "webp_have_gif"))]
#[deny(unsafe_code)]
mod tests {
    use super::blend_rect;
    use super::canvas::{clear_rect, copy_rect, ArgbRect, ArgbRectMut, ValidatedArgbRectLayout};
    use super::parse::{
        background_color_from_slice, decode_row_order, frame_memory_valid, graphics_extension,
        is_loop_count_app_sig, loop_count, metadata_kind, metadata_subblock_payload, remap,
        trim_xmp_padding, GifMetadataKind,
    };
    use super::GIF_WHITE_COLOR;
    use crate::gifdec_rs::gif_ffi::GifColorType;
    use crate::gifdec_rs::{GIFDisposeMethod, GIFFrameRect, GIF_INDEX_INVALID};
    use googletest::prelude::*;
    use libc::c_int;
    use std::mem::MaybeUninit;

    #[gtest]
    fn background_color_from_slice_handles_valid_negative_and_oob_indices() {
        let colors = [
            GifColorType { Red: 0x12, Green: 0x34, Blue: 0x56 },
            GifColorType { Red: 0xab, Green: 0xcd, Blue: 0xef },
        ];
        expect_eq!(background_color_from_slice(&colors, 0), 0xff12_3456);
        expect_eq!(background_color_from_slice(&colors, 1), 0xffab_cdef);
        expect_eq!(background_color_from_slice(&colors, -1), GIF_WHITE_COLOR);
        expect_eq!(background_color_from_slice(&colors, c_int::MIN), GIF_WHITE_COLOR);
        expect_eq!(background_color_from_slice(&colors, 2), GIF_WHITE_COLOR);
        expect_eq!(background_color_from_slice(&[], 0), GIF_WHITE_COLOR);
    }

    #[gtest]
    fn graphics_extension_parses_all_dispose_modes() {
        let bg = graphics_extension(&[4, (2 << 2) | 0x01, 0x02, 0x01, 42]);
        expect_eq!(bg.duration_ms, 2580);
        expect_eq!(bg.dispose, GIFDisposeMethod::GifDisposeBackground);
        expect_eq!(bg.transparent_index, 42);

        let prev = graphics_extension(&[4, 3 << 2, 0xff, 0xff, 99]);
        expect_eq!(prev.duration_ms, 655_350);
        expect_eq!(prev.dispose, GIFDisposeMethod::GifDisposeRestorePrevious);
        expect_eq!(prev.transparent_index, GIF_INDEX_INVALID);
    }

    #[gtest]
    fn frame_memory_valid_rejects_negative_wrap_and_overflow_dimensions() {
        expect_eq!(frame_memory_valid(1, 1), Some((1, 1)));
        #[cfg(target_pointer_width = "64")]
        {
            expect_eq!(frame_memory_valid(65536, 16384), Some((65536, 16384)));
            // Exactly 4 << 32 (16 GiB).
            expect_eq!(frame_memory_valid(65536, 65536), Some((65536, 65536)));
        }
        // 2 GiB, no 32-bit sign wrap.
        expect_eq!(frame_memory_valid(0x2000_0000, 1), Some((0x2000_0000, 1)));
        expect_eq!(frame_memory_valid(0, 10), Some((0, 10)));
        expect_eq!(frame_memory_valid(10, 0), Some((10, 0)));

        // Negative dimensions must be rejected without wrapping or u64 sign extension.
        expect_eq!(frame_memory_valid(-1, 1), None);
        expect_eq!(frame_memory_valid(1, -1), None);
        expect_eq!(frame_memory_valid(c_int::MIN, 1), None);

        // Values that wrapped `4 * width` to 0 in 32-bit `c_int` must fail when `4*w*h > 4<<32`.
        expect_eq!(frame_memory_valid(0x4000_0000, 5), None);
        expect_eq!(frame_memory_valid(0x2000_0000, 9), None);

        // Exceeds `(4u64 << 32)` (16 GiB) without panicking.
        expect_eq!(frame_memory_valid(65536, 65537), None);
        expect_eq!(frame_memory_valid(c_int::MAX, c_int::MAX), None);
    }

    #[gtest]
    fn loop_count_parsers_validate_signature_length_and_marker() {
        expect_true!(is_loop_count_app_sig(b"\x0bNETSCAPE2.0"));
        expect_true!(is_loop_count_app_sig(b"\x0bANIMEXTS1.0"));
        expect_false!(is_loop_count_app_sig(b"\x0bXMP DataXMP"));
        expect_false!(is_loop_count_app_sig(b"\x03NET"));

        expect_eq!(loop_count(&[3, 1, 0x34, 0x12]), Some(0x1234));
        expect_eq!(loop_count(&[4, 1, 0x00, 0x00, 0x99]), Some(0));
        expect_eq!(loop_count(&[2, 1, 0x00, 0x00]), None);
        expect_eq!(loop_count(&[3, 2, 0x00, 0x00]), None);
        expect_eq!(loop_count(&[3, 1, 0x00]), None);
    }

    #[gtest]
    fn metadata_parsers_handle_icc_xmp_empty_subblocks_and_padding() {
        expect_eq!(metadata_kind(b"\x0bXMP DataXMP"), Some(GifMetadataKind::Xmp));
        expect_eq!(metadata_kind(b"\x0bICCRGBG1012"), Some(GifMetadataKind::Icc));
        expect_eq!(metadata_kind(b"\x0bNETSCAPE2.0"), None);

        // ICC strips the leading length byte and returns `&[]` for zero-sized sub-blocks.
        expect_eq!(
            metadata_subblock_payload(&[3, b'a', b'b', b'c'], Some(GifMetadataKind::Icc)),
            b"abc"
        );
        expect_eq!(metadata_subblock_payload(&[0], Some(GifMetadataKind::Icc)), b"");

        // XMP keeps the leading byte as part of the payload.
        expect_eq!(metadata_subblock_payload(&[0], Some(GifMetadataKind::Xmp)), &[0]);
        expect_eq!(
            metadata_subblock_payload(&[2, b'<', b'>'], Some(GifMetadataKind::Xmp)),
            &[2, b'<', b'>']
        );

        expect_eq!(trim_xmp_padding(0), 0);
        expect_eq!(trim_xmp_padding(257), 257);
        expect_eq!(trim_xmp_padding(258), 1);
    }

    #[gtest]
    #[allow(unsafe_code)]
    fn decode_row_order_and_remap_preserve_gif_semantics() {
        expect_eq!(decode_row_order(0, false).collect::<Vec<_>>(), vec![]);
        expect_eq!(decode_row_order(5, false).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4]);
        expect_eq!(
            decode_row_order(10, true).collect::<Vec<_>>(),
            vec![0, 8, 4, 2, 6, 1, 3, 5, 7, 9]
        );

        let colors = [
            GifColorType { Red: 0x11, Green: 0x22, Blue: 0x33 },
            GifColorType { Red: 0x44, Green: 0x55, Blue: 0x66 },
        ];
        let mut dst = [MaybeUninit::new(0xaaaa_aaaa_u32); 3];
        let read_dst = |buf: &[MaybeUninit<u32>; 3]| {
            // SAFETY: Every element of `buf` was initialized by `MaybeUninit::new` or `remap`.
            buf.map(|p| unsafe { p.assume_init() })
        };
        // `None` color map leaves `dst` unmodified and succeeds.
        expect_true!(remap(None, &[0, 1, 2], 1, &mut dst));
        expect_eq!(read_dst(&dst), [0xaaaa_aaaa_u32; 3]);

        // Empty color map or mismatched lengths fail.
        expect_false!(remap(Some(&[]), &[0], 1, &mut dst[..1]));
        expect_false!(remap(Some(&colors), &[0, 1], 1, &mut dst));

        // Transparent index maps to 0, valid index to ARGB, out-of-range index aborts.
        expect_true!(remap(Some(&colors), &[0, 1, 0], 1, &mut dst));
        expect_eq!(read_dst(&dst), [0xff11_2233, 0x0000_0000, 0xff11_2233]);
        expect_false!(remap(Some(&colors), &[0, 2, 1], 1, &mut dst));

        // Writing into uninitialized `MaybeUninit` pixels succeeds without reading uninit state.
        let mut uninit_dst = [MaybeUninit::<u32>::uninit(); 3];
        expect_true!(remap(Some(&colors), &[1, 0, 1], 1, &mut uninit_dst));
        expect_eq!(read_dst(&uninit_dst), [0x0000_0000, 0xff11_2233, 0x0000_0000]);
    }

    #[gtest]
    #[allow(unsafe_code)]
    fn canvas_layout_and_rect_ops_respect_stride_and_final_row_bounds() {
        // Exact final-row span without trailing stride padding on the last row:
        // 3x3 canvas with stride=5 => (3 - 1) * 5 + 3 = 13 elements.
        let full = ValidatedArgbRectLayout::new(3, 3, 5, None);
        expect_eq!(
            full,
            Some(ValidatedArgbRectLayout {
                full_elems: 13,
                offset_elems: 0,
                slice_len: 13,
                stride: 5,
                width: 3,
                height: 3,
            })
        );
        // Sub-rect (1, 1, 2x2) ends on row 2 at col 3 -> offset=6, len=(2-1)*5+2=7 (6+7=13).
        let sub = ValidatedArgbRectLayout::new(
            3,
            3,
            5,
            Some(GIFFrameRect { x_offset: 1, y_offset: 1, width: 2, height: 2 }),
        );
        expect_eq!(
            sub,
            Some(ValidatedArgbRectLayout {
                full_elems: 13,
                offset_elems: 6,
                slice_len: 7,
                stride: 5,
                width: 2,
                height: 2,
            })
        );

        // Reject invalid dimensions, strides, overflows, and out-of-bounds rects.
        expect_true!(ValidatedArgbRectLayout::new(0, 3, 3, None).is_none());
        expect_true!(ValidatedArgbRectLayout::new(3, 3, 2, None).is_none());
        expect_true!(ValidatedArgbRectLayout::new(3, 3, -5, None).is_none());
        expect_true!(ValidatedArgbRectLayout::new(
            3,
            3,
            5,
            Some(GIFFrameRect { x_offset: 2, y_offset: 0, width: 2, height: 1 }),
        )
        .is_none());
        expect_true!(ValidatedArgbRectLayout::new(
            3,
            3,
            5,
            Some(GIFFrameRect { x_offset: c_int::MAX, y_offset: 0, width: 1, height: 1 }),
        )
        .is_none());

        // Exercise `clear_rect`, `copy_rect`, and `blend_rect` on exact 13-element buffers with
        // uninitialized inter-row stride gaps (indices 8..11).
        let mut dst_buf = [MaybeUninit::<u32>::uninit(); 13];
        dst_buf[5] = MaybeUninit::new(0x1111_1111); // outside rect
        let mut src_buf = [MaybeUninit::<u32>::uninit(); 13];
        // Set active pixels in sub-rect (1,1 2x2): indices 6, 7 (row 1) and 11, 12 (row 2).
        src_buf[6] = MaybeUninit::new(0x8022_3344); // non-zero alpha -> blended
        src_buf[7] = MaybeUninit::new(0x0022_3344); // zero alpha -> skipped by blend
        src_buf[11] = MaybeUninit::new(0x00ff_00ff); // zero alpha -> skipped by blend
        src_buf[12] = MaybeUninit::new(0xff55_6677); // non-zero alpha on final pixel

        let src_rect = ArgbRect::new(&src_buf[6..], 5, 2, 2).expect("valid src rect");
        {
            let mut dst_rect =
                ArgbRectMut::new(&mut dst_buf[6..], 5, 2, 2).expect("valid dst rect");
            clear_rect(&mut dst_rect);
        }
        // SAFETY: Indices 5, 6, 7, 11, 12 were initialized above or by `clear_rect`.
        unsafe {
            expect_eq!(dst_buf[6].assume_init(), 0);
            expect_eq!(dst_buf[12].assume_init(), 0);
            expect_eq!(dst_buf[5].assume_init(), 0x1111_1111); // outside rect untouched
        }

        {
            let mut dst_rect =
                ArgbRectMut::new(&mut dst_buf[6..], 5, 2, 2).expect("valid dst rect");
            // SAFETY: Active pixels (6, 7, 11, 12) in `src_rect` are initialized above.
            unsafe {
                blend_rect(&src_rect, &mut dst_rect);
            }
        }
        // SAFETY: Indices 6, 7, 11, 12 were initialized by `clear_rect` / `blend_rect`.
        unsafe {
            expect_eq!(dst_buf[6].assume_init(), 0x8022_3344);
            expect_eq!(dst_buf[7].assume_init(), 0);
            expect_eq!(dst_buf[11].assume_init(), 0);
            expect_eq!(dst_buf[12].assume_init(), 0xff55_6677);
        }

        {
            let mut dst_rect =
                ArgbRectMut::new(&mut dst_buf[6..], 5, 2, 2).expect("valid dst rect");
            copy_rect(&src_rect, &mut dst_rect);
        }
        // SAFETY: Indices 7 and 11 were copied from initialized `src_rect` elements.
        unsafe {
            expect_eq!(dst_buf[7].assume_init(), 0x0022_3344);
            expect_eq!(dst_buf[11].assume_init(), 0x00ff_00ff);
        }
    }

    #[allow(unsafe_code)]
    mod ffi {
        use super::super::{
            active_color_map, append_webp_data, color_map_slice, gif_app_header_slice,
            gif_subblock_slice, picture_argb_rect, picture_argb_rect_mut, GIFBlendFrames,
            GIFClearPic, GIFDisposeFrame,
        };
        use crate::gifdec_rs::gif_ffi::{ColorMapObject, GifColorType, GifFileType};
        use crate::gifdec_rs::{GIFDisposeMethod, GIFFrameRect};
        use googletest::prelude::*;
        use libc::{c_void, free};
        use std::{mem, ptr};
        use webp_rs::webp::encode::WebPPicture;
        use webp_rs::webp::mux_types::WebPData;

        #[gtest]
        fn color_map_slice_and_subblock_slice_guard_invalid_inputs() {
            // SAFETY: Passing null is explicitly handled and returns `&[]`.
            expect_true!(unsafe { color_map_slice(ptr::null()) }.is_empty());

            let mut color = GifColorType { Red: 1, Green: 2, Blue: 3 };
            let neg_cmap = ColorMapObject {
                ColorCount: -1,
                BitsPerPixel: 1,
                SortFlag: false,
                Colors: &mut color,
            };
            // SAFETY: `neg_cmap` is a valid `ColorMapObject` with `ColorCount <= 0`.
            expect_true!(unsafe { color_map_slice(&neg_cmap) }.is_empty());

            let null_colors_cmap = ColorMapObject {
                ColorCount: 4,
                BitsPerPixel: 2,
                SortFlag: false,
                Colors: ptr::null_mut(),
            };
            // SAFETY: `null_colors_cmap` has null `Colors`.
            expect_true!(unsafe { color_map_slice(&null_colors_cmap) }.is_empty());

            // SAFETY: Passing null returns `None`.
            expect_true!(unsafe { gif_subblock_slice(ptr::null()) }.is_none());

            let block = [3_u8, 10, 20, 30];
            // SAFETY: `block` has `1 + 3 = 4` initialized bytes.
            let sliced = unsafe { gif_subblock_slice(block.as_ptr()) };
            expect_eq!(sliced, Some(&block[..]));

            // `gif_app_header_slice` reads strictly 12 bytes even when `header[0] > 11`.
            // SAFETY: Passing null returns `None`.
            expect_true!(unsafe { gif_app_header_slice(ptr::null()) }.is_none());
            let header_with_large_len = *b"\xffXMP DataXMP";
            // SAFETY: `header_with_large_len` has 12 initialized bytes.
            let header_slice = unsafe { gif_app_header_slice(header_with_large_len.as_ptr()) };
            expect_eq!(header_slice, Some(&header_with_large_len[..]));
        }

        #[gtest]
        fn append_webp_data_guards_empty_overflow_and_null_nonzero_size() {
            let mut data = WebPData { bytes: ptr::null(), size: 0 };
            // Empty payload is a no-op without calling `realloc`.
            // SAFETY: `data` is a valid initialized `WebPData` with null `bytes` and `size == 0`.
            expect_true!(unsafe { append_webp_data(&mut data, &[]) });
            expect_true!(data.bytes.is_null());
            expect_eq!(data.size, 0);

            // Null bytes with non-zero size must be rejected.
            let mut corrupt = WebPData { bytes: ptr::null(), size: 4 };
            // SAFETY: `corrupt` is a valid `WebPData`; `append_webp_data` guarantees
            // `bytes.is_null() && size != 0` returns `false` before `realloc`.
            expect_false!(unsafe { append_webp_data(&mut corrupt, b"ab") });

            // Overflowing `usize::MAX` or `isize::MAX` must be rejected before `realloc`.
            let mut dummy = 0_u8;
            let mut overflow = WebPData { bytes: &mut dummy, size: usize::MAX - 1 };
            // SAFETY: `overflow` is guaranteed to fail `checked_add` before `realloc`.
            expect_false!(unsafe { append_webp_data(&mut overflow, b"abc") });
            let mut over_isize = WebPData { bytes: &mut dummy, size: isize::MAX as usize };
            // SAFETY: `over_isize` is guaranteed to fail `new_size > isize::MAX` before `realloc`.
            expect_false!(unsafe { append_webp_data(&mut over_isize, b"a") });

            // Normal append allocates and preserves contents.
            // SAFETY: `data` is valid (`null`, `0`) and payload is a stack slice.
            expect_true!(unsafe { append_webp_data(&mut data, b"hello") });
            // SAFETY: `data` now holds a `realloc`-allocated 5-byte buffer.
            expect_true!(unsafe { append_webp_data(&mut data, b" world") });
            expect_eq!(data.size, 11);
            expect_false!(data.bytes.is_null());
            // SAFETY: `data.bytes` was allocated for 11 initialized bytes.
            let actual = unsafe { std::slice::from_raw_parts(data.bytes, data.size) };
            expect_eq!(actual, b"hello world");
            // SAFETY: `data.bytes` was allocated by `libc::realloc`.
            unsafe {
                free(data.bytes as *mut c_void);
            }
        }

        #[gtest]
        fn active_color_map_and_canvas_ffi_guards_handle_null_and_stride_bounds() {
            // SAFETY: Passing null returns `Err(())`.
            expect_true!(unsafe { active_color_map(ptr::null()) }.is_err());

            // SAFETY: `GifFileType` is a `#[repr(C)]` struct of integers, booleans, and pointers;
            // all-zero bytes are valid.
            let mut gif: GifFileType = unsafe { mem::zeroed() };
            // SAFETY: Both `Image.ColorMap` and `SColorMap` are null -> `Ok(None)`.
            expect_eq!(unsafe { active_color_map(&gif) }, Ok(None));

            let mut s_colors = [GifColorType { Red: 1, Green: 2, Blue: 3 }];
            let mut s_cmap = ColorMapObject {
                ColorCount: 1,
                BitsPerPixel: 1,
                SortFlag: false,
                Colors: s_colors.as_mut_ptr(),
            };
            gif.SColorMap = &mut s_cmap;
            // SAFETY: `gif.SColorMap` points to `s_cmap` backed by `s_colors`.
            expect_eq!(unsafe { active_color_map(&gif) }, Ok(Some(&s_colors[..])));

            let mut invalid_local = ColorMapObject {
                ColorCount: 0,
                BitsPerPixel: 1,
                SortFlag: false,
                Colors: s_colors.as_mut_ptr(),
            };
            gif.Image.ColorMap = &mut invalid_local;
            // SAFETY: Non-null `Image.ColorMap` with `ColorCount <= 0` returns `Err(())`.
            expect_true!(unsafe { active_color_map(&gif) }.is_err());

            // Exact `(height - 1) * stride + width` backing buffer: 2x2 with stride=4 => 6 u32s.
            let mut buf = [0xff00_0001_u32; 6];
            let mut pic = WebPPicture {
                use_argb: 1,
                width: 2,
                height: 2,
                argb_stride: 4,
                argb: buf.as_mut_ptr(),
                ..WebPPicture::default()
            };
            let rect = GIFFrameRect { x_offset: 0, y_offset: 0, width: 2, height: 2 };
            // SAFETY: `pic` has 6 initialized `u32` pixels covering `(2 - 1) * 4 + 2`.
            expect_true!(unsafe { picture_argb_rect(&pic, Some(rect)) }.is_some());
            // SAFETY: `pic` has exclusive access to `buf`.
            expect_true!(unsafe { picture_argb_rect_mut(&mut pic, Some(rect)) }.is_some());

            // Null and aliasing FFI guards must return safely without UB.
            // SAFETY: Null `pic`/`src`, `src == dst` aliasing, and null `prev_canvas` under
            // `GifDisposeBackground` are explicitly handled without UB.
            unsafe {
                GIFClearPic(ptr::null_mut(), ptr::null());
                GIFDisposeFrame(GIFDisposeMethod::GifDisposeRestorePrevious, &rect, &pic, &mut pic);
                GIFBlendFrames(&pic, &rect, &mut pic);
                GIFBlendFrames(ptr::null(), &rect, &mut pic);
            }
            expect_eq!(buf[0], 0xff00_0001);
            // SAFETY: `pic` is a valid 2x2 ARGB picture and `prev_canvas` is unused for
            // `GifDisposeBackground`.
            unsafe {
                GIFDisposeFrame(
                    GIFDisposeMethod::GifDisposeBackground,
                    &rect,
                    ptr::null(),
                    &mut pic,
                );
            }
            expect_eq!(buf[0], 0);
            expect_eq!(buf[5], 0);
        }
    }
}
