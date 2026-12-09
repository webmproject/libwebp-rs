// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! TIFF decode.

use libc::{c_char, c_int, c_void, int64_t, memcpy, size_t, uint16_t, uint32_t, uint64_t, uint8_t};
use std::mem::{self, offset_of};
use std::ptr::{null, null_mut};

use crate::example_format_decode::imageio_util::ImgIoUtilCheckSizeArgumentsOverflow;
use crate::example_format_decode::metadata::{Metadata, MetadataPayload};
use webp_rs::webp::encode::{
    WebPPicture, WebPPictureFree, WebPPictureImportRGBA, WebPPictureImportRGBX,
};

#[cfg(feature = "have_tiff")]
#[derive(Debug, Copy, Clone)]
struct TIFFMetadataMapEntry {
    tag: TTag,
    storage_offset: size_t,
}
#[cfg(feature = "have_tiff")]
const TIFF_METADATA_MAP: [TIFFMetadataMapEntry; 3] = [
    TIFFMetadataMapEntry {
        tag: TIFFTAG_ICCPROFILE,
        storage_offset: offset_of!(Metadata, iccp) as size_t,
    },
    TIFFMetadataMapEntry {
        tag: TIFFTAG_XMLPACKET,
        storage_offset: offset_of!(Metadata, xmp) as size_t,
    },
    TIFFMetadataMapEntry { tag: 0, storage_offset: 0 },
];

/// Returns true on success. The caller must use MetadataFree() on 'metadata' in
/// all cases.
#[cfg(feature = "have_tiff")]
unsafe fn extract_metadata_from_tiff(tif: *mut TIFF, metadata: *mut Metadata) -> c_int {
    unsafe {
        let mut exif_ifd_offset: TOff = 0;

        for entry in &TIFF_METADATA_MAP {
            if entry.tag == 0 {
                break;
            }
            let payload =
                (metadata as *mut u8).add(entry.storage_offset as usize) as *mut MetadataPayload;
            let mut tag_data: *mut c_void = null_mut();
            let mut tag_data_len: uint32_t = 0;

            if TIFFGetField(
                tif,
                entry.tag,
                &mut tag_data_len as *mut uint32_t,
                &mut tag_data as *mut *mut c_void,
            ) != 0
            {
                let copied = !tag_data.is_null()
                    && tag_data_len > 0
                    && (tag_data_len as size_t) <= isize::MAX as usize
                    && {
                        // SAFETY: `TIFFGetField` succeeded with non-null `tag_data`,
                        // `0 < tag_data_len as size_t <= isize::MAX as usize`, and `u8` has
                        // alignment 1; `tag_data` points to `tag_data_len` consecutive
                        // initialized, non-concurrently-mutated bytes inside `tif`'s internal
                        // tag buffer, disjoint from `*payload` (part of caller's `metadata`).
                        let bytes = std::slice::from_raw_parts(
                            tag_data.cast::<u8>(),
                            tag_data_len as size_t,
                        );
                        (*payload).copy_from(bytes)
                    };
                if !copied {
                    return 0;
                }
            }
        }

        // TODO(jzern): To extract the raw EXIF directory some parsing of it would be
        // necessary to determine the overall size. In addition, value offsets in
        // individual directory entries may need to be updated as, depending on the
        // type, they are file based.
        // Exif 2.2 Section 4.6.2 Tag Structure
        // TIFF Revision 6.0 Part 1 Section 2 TIFF Structure #Image File Directory
        if TIFFGetField(tif, TIFFTAG_EXIFIFD, &mut exif_ifd_offset as *mut TOff) != 0 {
            eprintln!("Warning: EXIF extraction from TIFF is unsupported.");
        }
        1
    }
}

/// Ad-hoc structure to supply read-from-memory functionalities.
#[cfg(feature = "have_tiff")]
#[derive(Debug, Copy, Clone)]
#[repr(C)]
struct MyData {
    data: *const uint8_t,
    size: TOff,
    pos: TOff,
}

// libtiff calls the six callbacks below through the C forwarders in
// imageio/tiff_cfi_shims.c, which refer to them by their exported names.

#[cfg(feature = "have_tiff")]
// SAFETY: Only tiff_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoTiffClose))]
extern "C" fn MyClose(_opaque: THandle) -> c_int {
    0
}

#[cfg(feature = "have_tiff")]
// SAFETY: Only tiff_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoTiffSize))]
unsafe extern "C" fn MySize(opaque: THandle) -> TOff {
    unsafe {
        let my_data = opaque as *const MyData;
        (*my_data).size
    }
}

#[cfg(feature = "have_tiff")]
// SAFETY: Only tiff_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoTiffSeek))]
unsafe extern "C" fn MySeek(opaque: THandle, mut offset: TOff, whence: c_int) -> TOff {
    unsafe {
        let my_data = opaque as *mut MyData;
        offset = offset.wrapping_add(if whence == SEEK_CUR {
            (*my_data).pos
        } else if whence == SEEK_SET {
            0
        } else {
            (*my_data).size
        });
        if offset > (*my_data).size {
            return (0 as TOff).wrapping_sub(1);
        }
        (*my_data).pos = offset;
        offset
    }
}

#[cfg(feature = "have_tiff")]
// SAFETY: Only tiff_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoTiffMapFile))]
extern "C" fn MyMapFile(_opaque: THandle, _base: *mut *mut c_void, _size: *mut TOff) -> c_int {
    0
}

#[cfg(feature = "have_tiff")]
// SAFETY: Only tiff_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoTiffUnmapFile))]
extern "C" fn MyUnmapFile(_opaque: THandle, _base: *mut c_void, _size: TOff) {}

#[cfg(feature = "have_tiff")]
// SAFETY: Only tiff_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoTiffRead))]
unsafe extern "C" fn MyRead(opaque: THandle, dst: *mut c_void, mut size: TSize) -> TSize {
    unsafe {
        let my_data = opaque as *mut MyData;
        if (*my_data).pos + (size as TOff) > (*my_data).size {
            size = ((*my_data).size - (*my_data).pos) as TSize;
        }
        if size > 0 {
            memcpy(
                dst,
                (*my_data).data.add((*my_data).pos as usize) as *const c_void,
                size as size_t,
            );
            (*my_data).pos += size as TOff;
        }
        size
    }
}

/// Unmultiply Argb data. Taken from dsp/alpha_processing
/// (we don't want to force a dependency to a libdspdec library).
#[cfg(feature = "have_tiff")]
const MFIX: u32 = 24; // 24bit fixed-point arithmetic
#[cfg(feature = "have_tiff")]
const HALF: u32 = (1u32 << MFIX) >> 1;

#[cfg(feature = "have_tiff")]
fn unmult(x: uint8_t, mult: uint32_t) -> uint32_t {
    let v = ((x as uint32_t) * mult + HALF) >> MFIX;
    if v > 255 {
        255
    } else {
        v
    }
}

#[cfg(feature = "have_tiff")]
#[inline(always)]
fn get_scale(a: uint32_t) -> uint32_t {
    (255u32 << MFIX) / a
}

#[cfg(feature = "have_tiff")]
fn mult_argb_row(row: &mut [uint8_t]) {
    for pixel in row.chunks_exact_mut(4) {
        let alpha = pixel[3] as uint32_t;
        if alpha < 255 {
            if alpha == 0 {
                // alpha == 0
                pixel[0] = 0;
                pixel[1] = 0;
                pixel[2] = 0;
            } else {
                let scale = get_scale(alpha);
                pixel[0] = unmult(pixel[0], scale) as uint8_t;
                pixel[1] = unmult(pixel[1], scale) as uint8_t;
                pixel[2] = unmult(pixel[2], scale) as uint8_t;
            }
        }
    }
}

#[cfg(feature = "have_tiff")]
unsafe fn ReadTIFFInternal(
    data: *const uint8_t,
    data_size: size_t,
    pic: *mut WebPPicture,
    keep_alpha: c_int,
    metadata: *mut Metadata,
    width_out: *mut c_int,
    height_out: *mut c_int,
) -> c_int {
    let mut my_data = MyData { data, size: data_size as TOff, pos: 0 };
    let mut samples_per_px: uint16_t = 0;
    let mut extra_samples: uint16_t = 0;
    let mut extra_samples_ptr: *mut uint16_t = null_mut();
    let mut image_width: uint32_t = 0;
    let mut image_height: uint32_t = 0;
    let mut tile_width: uint32_t = 0;
    let mut tile_height: uint32_t = 0;
    let mut ok = 0;
    let mut prev_error_handler: TIFFErrorHandler = null_mut();
    let mut prev_warning_handler: TIFFErrorHandler = null_mut();

    if data.is_null()
        || data_size < 4
        || data_size > (c_int::MAX as usize)
        || unsafe { (*data != b'I' && *data != b'M') || *data != *data.add(1) }
    {
        return 0;
    }
    if pic.is_null() && (width_out.is_null() || height_out.is_null()) {
        return 0;
    }

    unsafe {
        if pic.is_null() {
            prev_error_handler = TIFFSetErrorHandler(null_mut());
            prev_warning_handler = TIFFSetWarningHandler(null_mut());
        }
        let tif = TIFFClientOpen(
            c"Memory".as_ptr(),
            c"r".as_ptr(),
            &mut my_data as *mut _ as THandle,
            ImgIoTiffReadShim,
            ImgIoTiffReadShim,
            ImgIoTiffSeekShim,
            ImgIoTiffCloseShim,
            ImgIoTiffSizeShim,
            ImgIoTiffMapFileShim,
            ImgIoTiffUnmapFileShim,
        );
        if tif.is_null() {
            if !pic.is_null() {
                eprintln!("Error! Cannot parse TIFF file");
            }
            if pic.is_null() {
                TIFFSetErrorHandler(prev_error_handler);
                TIFFSetWarningHandler(prev_warning_handler);
            }
            return 0;
        }

        let pic_is_null = pic.is_null();
        let goto_end = |ok_val: c_int| -> c_int {
            TIFFClose(tif);
            if pic_is_null {
                TIFFSetErrorHandler(prev_error_handler);
                TIFFSetWarningHandler(prev_warning_handler);
            }
            ok_val
        };

        if TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &mut image_width as *mut uint32_t) == 0
            || TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &mut image_height as *mut uint32_t) == 0
            || image_width == 0
            || image_height == 0
            || image_width > (c_int::MAX as uint32_t)
            || image_height > (c_int::MAX as uint32_t)
        {
            if !pic.is_null() {
                eprintln!("Error! Cannot retrieve TIFF image dimensions.");
            }
            return goto_end(0);
        }

        let stride: uint64_t = (image_width as uint64_t) * (mem::size_of::<uint32_t>() as uint64_t);
        if ImgIoUtilCheckSizeArgumentsOverflow(stride, image_height as size_t) == 0 {
            if !pic.is_null() {
                eprintln!(
                    "Error! TIFF image dimension ({} x {}) is too large.",
                    image_width as c_int, image_height as c_int,
                );
            }
            return goto_end(0);
        }

        // According to spec, a tile can be bigger than the image. However it should
        // be a multiple of 16 and not way too large, so check that it's not more
        // than twice the image size, for dimensions above some arbitrary minimum
        // 32. We also check that they respect WebP's dimension and memory limit.
        // Note that a tile can be 6byte/px in some cases. Here we assume
        // 4byte/px with sizeof(*raster), to be conservative.
        if TIFFGetField(tif, TIFFTAG_TILEWIDTH, &mut tile_width as *mut uint32_t) != 0
            && TIFFGetField(tif, TIFFTAG_TILELENGTH, &mut tile_height as *mut uint32_t) != 0
        {
            if (tile_width > 32 && tile_width / 2 > image_width)
                || (tile_height > 32 && tile_height / 2 > image_height)
                || ImgIoUtilCheckSizeArgumentsOverflow(
                    (tile_width as uint64_t) * (mem::size_of::<uint32_t>() as uint64_t),
                    tile_height as size_t,
                ) == 0
            {
                if !pic.is_null() {
                    eprintln!(
                        "Error! TIFF tile dimension ({} x {}) is too large.",
                        tile_width as c_int, tile_height as c_int,
                    );
                }
                return goto_end(0);
            }
        }

        if !width_out.is_null() {
            *width_out = image_width as c_int;
        }
        if !height_out.is_null() {
            *height_out = image_height as c_int;
        }
        if pic.is_null() {
            return goto_end(1);
        }

        let dircount = TIFFNumberOfDirectories(tif);
        if dircount > 1 {
            eprintln!(
                "Warning: multi-directory TIFF files are not supported.\nOnly the first will be used, {} will be ignored.",
                (dircount - 1) as c_int,
            );
        }
        if TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &mut samples_per_px as *mut uint16_t)
            == 0
        {
            eprintln!("Error! Cannot retrieve TIFF samples-per-pixel info.");
            return goto_end(0);
        }
        if !(samples_per_px == 1 || samples_per_px == 3 || samples_per_px == 4) {
            return goto_end(0); // not supported
        }

        if samples_per_px > 3
            && TIFFGetField(
                tif,
                TIFFTAG_EXTRASAMPLES,
                &mut extra_samples as *mut uint16_t,
                &mut extra_samples_ptr as *mut *mut uint16_t,
            ) == 0
        {
            eprintln!("Error! Cannot retrieve TIFF ExtraSamples info.");
            return goto_end(0);
        }

        // _Tiffmalloc uses a signed type for size.
        let alloc_size: int64_t = (stride as int64_t) * (image_height as int64_t);
        if alloc_size < 0 || alloc_size != (alloc_size as TSize) {
            return goto_end(0);
        }

        let raster = _TIFFmalloc(alloc_size as TSize) as *mut uint32_t;
        if !raster.is_null() {
            if TIFFReadRGBAImageOriented(
                tif,
                image_width,
                image_height,
                raster,
                ORIENTATION_TOPLEFT,
                1,
            ) != 0
            {
                (*pic).width = image_width as c_int;
                (*pic).height = image_height as c_int;
                // TIFF data is ABGR
                #[cfg(target_endian = "big")]
                {
                    TIFFSwabArrayOfLong(raster, (image_width * image_height) as size_t);
                }
                // if we have an alpha channel, we must un-multiply from rgbA to RGBA
                if extra_samples == 1
                    && !extra_samples_ptr.is_null()
                    && *extra_samples_ptr == EXTRASAMPLE_ASSOCALPHA
                {
                    let mut tmp = raster as *mut uint8_t;
                    for _ in 0..image_height {
                        // SAFETY: `raster` is non-null (checked above) and exclusively owned by
                        // `ReadTIFFInternal`, `uint8_t` has alignment 1, and
                        // `TIFFReadRGBAImageOriented` succeeded so all `stride * image_height`
                        // bytes are initialized. `ImgIoUtilCheckSizeArgumentsOverflow` and the
                        // `alloc_size` check guarantee `stride <= c_int::MAX <= isize::MAX` and
                        // `stride * image_height` fits in the `_TIFFmalloc` allocation, so each
                        // row slice lies in bounds and the final `tmp.add(stride as usize)` reaches
                        // at most one byte past the end without dereferencing.
                        mult_argb_row(std::slice::from_raw_parts_mut(tmp, stride as usize));
                        tmp = tmp.add(stride as usize);
                    }
                }
                ok = if keep_alpha != 0 {
                    WebPPictureImportRGBA(pic, raster as *const uint8_t, stride as c_int)
                } else {
                    WebPPictureImportRGBX(pic, raster as *const uint8_t, stride as c_int)
                };
            }
            _TIFFfree(raster as *mut c_void);
        } else {
            eprintln!("Error allocating TIFF RGBA memory!");
        }

        if ok != 0 {
            if !metadata.is_null() {
                ok = extract_metadata_from_tiff(tif, metadata);
                if ok == 0 {
                    eprintln!("Error extracting TIFF metadata!");
                    // SAFETY: `metadata` is non-null (checked above) and points to an
                    // aligned, initialized, exclusively accessible `Metadata` whose
                    // payloads are either null or `malloc`-owned per `ReadTIFF`'s caller
                    // contract.
                    (*metadata).free();
                    WebPPictureFree(pic);
                }
            }
        }

        goto_end(ok)
    }
}

#[cfg(feature = "have_tiff")]
// SAFETY: Declared in imageio/tiffdec.h; image_dec_cfi_shims.c calls it by this name.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ReadTIFF))]
pub unsafe extern "C" fn ReadTIFF(
    data: *const uint8_t,
    data_size: size_t,
    pic: *mut WebPPicture,
    keep_alpha: c_int,
    metadata: *mut Metadata,
) -> c_int {
    if pic.is_null() {
        return 0;
    }
    unsafe { ReadTIFFInternal(data, data_size, pic, keep_alpha, metadata, null_mut(), null_mut()) }
}

/// Reads a TIFF header from 'data', returning the 'width' and 'height'.
/// Returns true on success. This function is not thread-safe.
#[cfg(feature = "have_tiff")]
#[unsafe(export_name = prefix!(ReadTiffDimensions))]
pub unsafe extern "C" fn ReadTiffDimensions(
    data: *const uint8_t,
    data_size: size_t,
    width: *mut c_int,
    height: *mut c_int,
) -> c_int {
    unsafe { ReadTIFFInternal(data, data_size, null_mut(), 0, null_mut(), width, height) }
}

#[cfg(not(feature = "have_tiff"))]
// SAFETY: Declared in imageio/tiffdec.h; image_dec_cfi_shims.c calls it by this name.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ReadTIFF))]
pub unsafe extern "C" fn ReadTIFF(
    _data: *const uint8_t,
    _data_size: size_t,
    _pic: *mut WebPPicture,
    _keep_alpha: c_int,
    _metadata: *mut Metadata,
) -> c_int {
    eprintln!(
        "TIFF support not compiled. Please install the libtiff development package before building."
    );
    0
}

#[cfg(not(feature = "have_tiff"))]
#[unsafe(export_name = prefix!(ReadTiffDimensions))]
pub unsafe extern "C" fn ReadTiffDimensions(
    _data: *const uint8_t,
    _data_size: size_t,
    _width: *mut c_int,
    _height: *mut c_int,
) -> c_int {
    0
}

// -----------------------------------------------------------------------------
// === RUST PORT ===
// FFI bindings, types, and constants imported from //third_party/tiff
// (<tiffio.h> and <tiff.h>)
// -----------------------------------------------------------------------------

#[cfg(feature = "have_tiff")]
const TIFFTAG_IMAGEWIDTH: TTag = 256;
#[cfg(feature = "have_tiff")]
const TIFFTAG_IMAGELENGTH: TTag = 257;
#[cfg(feature = "have_tiff")]
const TIFFTAG_SAMPLESPERPIXEL: TTag = 277;
#[cfg(feature = "have_tiff")]
const TIFFTAG_TILEWIDTH: TTag = 322;
#[cfg(feature = "have_tiff")]
const TIFFTAG_TILELENGTH: TTag = 323;
#[cfg(feature = "have_tiff")]
const TIFFTAG_EXTRASAMPLES: TTag = 338;
#[cfg(feature = "have_tiff")]
const TIFFTAG_XMLPACKET: TTag = 700;
#[cfg(feature = "have_tiff")]
const TIFFTAG_EXIFIFD: TTag = 34665;
#[cfg(feature = "have_tiff")]
const TIFFTAG_ICCPROFILE: TTag = 34675;

#[cfg(feature = "have_tiff")]
const EXTRASAMPLE_ASSOCALPHA: uint16_t = 1;
#[cfg(feature = "have_tiff")]
const ORIENTATION_TOPLEFT: uint16_t = 1;

#[cfg(feature = "have_tiff")]
const SEEK_SET: c_int = 0;
#[cfg(feature = "have_tiff")]
const SEEK_CUR: c_int = 1;

#[repr(C)]
pub struct TIFF {
    _private: [u8; 0],
}
type THandle = *mut c_void;
type TOff = uint64_t;
type TSize = int64_t;
type TTag = uint32_t;
type TDir = uint16_t;
type TIFFErrorHandler = *mut c_void;

type TIFFReadWriteProc = unsafe extern "C" fn(THandle, *mut c_void, TSize) -> TSize;
type TIFFSeekProc = unsafe extern "C" fn(THandle, TOff, c_int) -> TOff;
type TIFFCloseProc = extern "C" fn(THandle) -> c_int;
type TIFFSizeProc = unsafe extern "C" fn(THandle) -> TOff;
type TIFFMapFileProc = extern "C" fn(THandle, *mut *mut c_void, *mut TOff) -> c_int;
type TIFFUnmapFileProc = extern "C" fn(THandle, *mut c_void, TOff);

// C forwarders defined in imageio/tiff_cfi_shims.c. Pass these to libtiff
// instead of the Rust callbacks: libtiff's Universal CFI checks trap on a Rust
// callee, because rustc does not emit the type hash they look for.
// TODO(b/586036867): Remove once rustc emits the type hashes.
//
// SAFETY: imageio/tiff_cfi_shims.c defines each of these symbols with C linkage
// and the signature declared here. `THandle`, `TSize` and `TOff` stand for
// libtiff's `thandle_t`, `tmsize_t` and `toff_t`. The close, map and unmap
// forwarders are declared `safe` because they only call `MyClose()`,
// `MyMapFile()` and `MyUnmapFile()` above, which are safe functions that
// ignore their arguments.
#[cfg(feature = "have_tiff")]
unsafe extern "C" {
    fn ImgIoTiffReadShim(opaque: THandle, dst: *mut c_void, size: TSize) -> TSize;
    fn ImgIoTiffSeekShim(opaque: THandle, offset: TOff, whence: c_int) -> TOff;
    safe fn ImgIoTiffCloseShim(opaque: THandle) -> c_int;
    fn ImgIoTiffSizeShim(opaque: THandle) -> TOff;
    safe fn ImgIoTiffMapFileShim(opaque: THandle, base: *mut *mut c_void, size: *mut TOff)
        -> c_int;
    safe fn ImgIoTiffUnmapFileShim(opaque: THandle, base: *mut c_void, size: TOff);
}

#[cfg(feature = "have_tiff")]
#[link(name = "tiff")]
unsafe extern "C" {
    pub fn TIFFSetErrorHandler(handler: TIFFErrorHandler) -> TIFFErrorHandler;
    pub fn TIFFSetWarningHandler(handler: TIFFErrorHandler) -> TIFFErrorHandler;
    pub fn TIFFClientOpen(
        name: *const c_char,
        mode: *const c_char,
        clientdata: THandle,
        readproc: TIFFReadWriteProc,
        writeproc: TIFFReadWriteProc,
        seekproc: TIFFSeekProc,
        closeproc: TIFFCloseProc,
        sizeproc: TIFFSizeProc,
        mapproc: TIFFMapFileProc,
        unmapproc: TIFFUnmapFileProc,
    ) -> *mut TIFF;

    pub fn TIFFNumberOfDirectories(tif: *mut TIFF) -> TDir;
    pub fn TIFFGetFieldDefaulted(tif: *mut TIFF, tag: TTag, ...) -> c_int;
    pub fn TIFFGetField(tif: *mut TIFF, tag: TTag, ...) -> c_int;
    pub fn _TIFFmalloc(size: TSize) -> *mut c_void;
    pub fn _TIFFfree(ptr: *mut c_void);
    pub fn TIFFReadRGBAImageOriented(
        tif: *mut TIFF,
        rwidth: uint32_t,
        rheight: uint32_t,
        raster: *mut uint32_t,
        orientation: uint16_t,
        stop: c_int,
    ) -> c_int;
    pub fn TIFFClose(tif: *mut TIFF);
    #[cfg(target_endian = "big")]
    pub fn TIFFSwabArrayOfLong(lp: *mut uint32_t, n: size_t);
}

#[cfg(all(test, feature = "have_tiff"))]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use webp_rs::webp::encode::{webp_picture_init, WebPPictureFree};

    #[gtest]
    fn test_mult_argb_row() {
        let mut row: [uint8_t; 12] = [100, 50, 25, 0, 100, 50, 25, 255, 64, 128, 0, 128];
        mult_argb_row(&mut row);
        expect_eq!(row, [0, 0, 0, 0, 100, 50, 25, 255, 128, 255, 0, 128]);
    }

    #[gtest]
    fn test_read_tiff_assoc_alpha_unmultiplies() {
        let pixels: [u8; 8] = [64, 128, 0, 128, 100, 50, 25, 0];
        let tiff = build_minimal_assoc_alpha_tiff(2, 1, &pixels);
        // SAFETY: `WebPPicture` is a C POD struct where all-zero bytes are valid before init.
        let mut pic = unsafe { mem::zeroed::<WebPPicture>() };
        expect_eq!(webp_picture_init(&mut pic), 1);
        pic.use_argb = 1;

        // SAFETY: `tiff` is a live byte buffer and `pic` is an initialized `WebPPicture`.
        let ok = unsafe { ReadTIFF(tiff.as_ptr(), tiff.len(), &mut pic, 1, null_mut()) };
        expect_eq!(ok, 1);
        expect_eq!(pic.width, 2);
        expect_eq!(pic.height, 1);
        // SAFETY: `ReadTIFF` succeeded with `use_argb = 1` on a 2x1 image, so `pic.argb` points to
        // at least 2 initialized `u32` pixels.
        let argb = unsafe { std::slice::from_raw_parts(pic.argb, 2) };
        expect_eq!(argb, &[0x8080_FF00, 0x0000_0000]);

        // SAFETY: `pic` was initialized by `webp_picture_init` and populated by `ReadTIFF`.
        unsafe { WebPPictureFree(&mut pic) };
    }

    // Test Utilities

    fn build_minimal_assoc_alpha_tiff(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
        const NUM_ENTRIES: u16 = 11;
        let bps_offset: u32 = 8 + 2 + (NUM_ENTRIES as u32) * 12 + 4;
        let pixel_offset: u32 = bps_offset + 8;
        let mut out = Vec::new();
        // Little-endian TIFF header with IFD at offset 8.
        out.extend_from_slice(b"II");
        out.extend_from_slice(&42u16.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&NUM_ENTRIES.to_le_bytes());

        let mut push_entry = |tag: u16, ty: u16, count: u32, val: u32| {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&val.to_le_bytes());
        };
        const TYPE_SHORT: u16 = 3;
        const TYPE_LONG: u16 = 4;
        push_entry(256, TYPE_LONG, 1, width); // ImageWidth
        push_entry(257, TYPE_LONG, 1, height); // ImageLength
        push_entry(258, TYPE_SHORT, 4, bps_offset); // BitsPerSample
        push_entry(259, TYPE_SHORT, 1, 1); // Compression = None
        push_entry(262, TYPE_SHORT, 1, 2); // PhotometricInterpretation = RGB
        push_entry(273, TYPE_LONG, 1, pixel_offset); // StripOffsets
        push_entry(277, TYPE_SHORT, 1, 4); // SamplesPerPixel = 4
        push_entry(278, TYPE_LONG, 1, height); // RowsPerStrip
        push_entry(279, TYPE_LONG, 1, pixels.len() as u32); // StripByteCounts
        push_entry(284, TYPE_SHORT, 1, 1); // PlanarConfiguration = Chunky
        push_entry(338, TYPE_SHORT, 1, EXTRASAMPLE_ASSOCALPHA as u32); // ExtraSamples
        out.extend_from_slice(&0u32.to_le_bytes()); // Next IFD offset
        for _ in 0..4 {
            out.extend_from_slice(&8u16.to_le_bytes());
        }
        out.extend_from_slice(pixels);
        out
    }
}
