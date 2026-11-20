// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
//
// This file contains Rust FFI bindings and definitions adapted from
// giflib (<gif_lib.h>, SPDX-License-Identifier: MIT).
// -----------------------------------------------------------------------------
//
//! FFI bindings and types for giflib (`//third_party/gif`).

// ==== RUST PORT ====

#![allow(dead_code, non_camel_case_types, non_snake_case, non_upper_case_globals)]

use libc::{c_char, c_int, c_uint, c_void, size_t};

pub const GIFLIB_MAJOR: c_int = 6;
pub const GIFLIB_MINOR: c_int = 1;
pub const GIFLIB_RELEASE: c_int = 3;

pub const GIF_ERROR: c_int = 0;
pub const GIF_OK: c_int = 1;
pub const GIF_STAMP: &[u8] = b"GIFVER";
pub const GIF87_STAMP: &[u8] = b"GIF87a";
pub const GIF89_STAMP: &[u8] = b"GIF89a";
pub const GIF_STAMP_LEN: size_t = 6;

pub const CONTINUE_EXT_FUNC_CODE: c_int = 0x00;
pub const PLAINTEXT_EXT_FUNC_CODE: c_int = 0x01;
pub const GRAPHICS_EXT_FUNC_CODE: c_int = 0xf9;
pub const COMMENT_EXT_FUNC_CODE: c_int = 0xfe;
pub const APPLICATION_EXT_FUNC_CODE: c_int = 0xff;

pub const DISPOSAL_UNSPECIFIED: c_int = 0;
pub const DISPOSE_DO_NOT: c_int = 1;
pub const DISPOSE_BACKGROUND: c_int = 2;
pub const DISPOSE_PREVIOUS: c_int = 3;
pub const NO_TRANSPARENT_COLOR: c_int = -1;

pub const D_GIF_SUCCEEDED: c_int = 0;
pub const D_GIF_ERR_OPEN_FAILED: c_int = 101;
pub const D_GIF_ERR_READ_FAILED: c_int = 102;
pub const D_GIF_ERR_NOT_GIF_FILE: c_int = 103;
pub const D_GIF_ERR_NO_SCRN_DSCR: c_int = 104;
pub const D_GIF_ERR_NO_IMAG_DSCR: c_int = 105;
pub const D_GIF_ERR_NO_COLOR_MAP: c_int = 106;
pub const D_GIF_ERR_WRONG_RECORD: c_int = 107;
pub const D_GIF_ERR_DATA_TOO_BIG: c_int = 108;
pub const D_GIF_ERR_NOT_ENOUGH_MEM: c_int = 109;
pub const D_GIF_ERR_CLOSE_FAILED: c_int = 110;
pub const D_GIF_ERR_NOT_READABLE: c_int = 111;
pub const D_GIF_ERR_IMAGE_DEFECT: c_int = 112;
pub const D_GIF_ERR_EOF_TOO_SOON: c_int = 113;

pub type GifPixelType = u8;
pub type GifRowType = *mut u8;
pub type GifByteType = u8;
pub type GifPrefixType = c_uint;
pub type GifWord = c_int;

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct GifColorType {
    pub Red: GifByteType,
    pub Green: GifByteType,
    pub Blue: GifByteType,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct ColorMapObject {
    pub ColorCount: c_int,
    pub BitsPerPixel: c_int,
    pub SortFlag: bool,
    pub Colors: *mut GifColorType,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct GifImageDesc {
    pub Left: GifWord,
    pub Top: GifWord,
    pub Width: GifWord,
    pub Height: GifWord,
    pub Interlace: bool,
    pub ColorMap: *mut ColorMapObject,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct ExtensionBlock {
    pub ByteCount: c_int,
    pub Bytes: *mut GifByteType,
    pub Function: c_int,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct SavedImage {
    pub ImageDesc: GifImageDesc,
    pub RasterBits: *mut GifByteType,
    pub ExtensionBlockCount: c_int,
    pub ExtensionBlocks: *mut ExtensionBlock,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct GifFileType {
    pub SWidth: GifWord,
    pub SHeight: GifWord,
    pub SColorResolution: GifWord,
    pub SBackGroundColor: GifWord,
    pub AspectByte: GifByteType,
    pub SColorMap: *mut ColorMapObject,
    pub ImageCount: c_int,
    pub Image: GifImageDesc,
    pub SavedImages: *mut SavedImage,
    pub ExtensionBlockCount: c_int,
    pub ExtensionBlocks: *mut ExtensionBlock,
    pub Error: c_int,
    pub UserData: *mut c_void,
    pub Private: *mut c_void,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum GifRecordType {
    UNDEFINED_RECORD_TYPE = 0,
    SCREEN_DESC_RECORD_TYPE = 1,
    IMAGE_DESC_RECORD_TYPE = 2,
    EXTENSION_RECORD_TYPE = 3,
    TERMINATE_RECORD_TYPE = 4,
}

pub type InputFunc =
    Option<unsafe extern "C" fn(*mut GifFileType, *mut GifByteType, c_int) -> c_int>;
pub type OutputFunc =
    Option<unsafe extern "C" fn(*mut GifFileType, *const GifByteType, c_int) -> c_int>;

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct GraphicsControlBlock {
    pub DisposalMode: c_int,
    pub UserInputFlag: bool,
    pub DelayTime: c_int,
    pub TransparentColor: c_int,
}

#[cfg(feature = "webp_have_gif")]
// SAFETY: These declarations match the C ABI and function signatures exported by
// `//third_party/gif` (`<gif_lib.h>`, giflib 6.1.3), which is linked by `:gifdec_rs_no_prefix`
// when `feature = "webp_have_gif"` is enabled.
#[link(name = "gif")]
unsafe extern "C" {
    pub fn DGifOpenFileName(GifFileName: *const c_char, Error: *mut c_int) -> *mut GifFileType;
    pub fn DGifOpenFileHandle(GifFileHandle: c_int, Error: *mut c_int) -> *mut GifFileType;
    pub fn DGifSlurp(GifFile: *mut GifFileType) -> c_int;
    pub fn DGifOpen(
        userPtr: *mut c_void,
        readFunc: InputFunc,
        Error: *mut c_int,
    ) -> *mut GifFileType;
    pub fn DGifCloseFile(GifFile: *mut GifFileType, ErrorCode: *mut c_int) -> c_int;

    pub fn DGifGetScreenDesc(GifFile: *mut GifFileType) -> c_int;
    pub fn DGifGetRecordType(GifFile: *mut GifFileType, GifType: *mut GifRecordType) -> c_int;
    pub fn DGifGetImageHeader(GifFile: *mut GifFileType) -> c_int;
    pub fn DGifGetImageDesc(GifFile: *mut GifFileType) -> c_int;
    pub fn DGifGetLine(
        GifFile: *mut GifFileType,
        GifLine: *mut GifPixelType,
        GifLineLen: c_int,
    ) -> c_int;
    pub fn DGifGetPixel(GifFile: *mut GifFileType, GifPixel: GifPixelType) -> c_int;
    pub fn DGifGetExtension(
        GifFile: *mut GifFileType,
        GifExtCode: *mut c_int,
        GifExtension: *mut *mut GifByteType,
    ) -> c_int;
    pub fn DGifGetExtensionNext(
        GifFile: *mut GifFileType,
        GifExtension: *mut *mut GifByteType,
    ) -> c_int;
    pub fn DGifGetCode(
        GifFile: *mut GifFileType,
        GifCodeSize: *mut c_int,
        GifCodeBlock: *mut *mut GifByteType,
    ) -> c_int;
    pub fn DGifGetCodeNext(GifFile: *mut GifFileType, GifCodeBlock: *mut *mut GifByteType)
        -> c_int;
    pub fn DGifGetLZCodes(GifFile: *mut GifFileType, GifCode: *mut c_int) -> c_int;
    pub fn DGifGetGifVersion(GifFile: *mut GifFileType) -> *const c_char;

    pub fn GifErrorString(ErrorCode: c_int) -> *const c_char;

    pub fn GifMakeMapObject(
        ColorCount: c_int,
        ColorMap: *const GifColorType,
    ) -> *mut ColorMapObject;
    pub fn GifFreeMapObject(Object: *mut ColorMapObject);
    pub fn DGifExtensionToGCB(
        GifExtensionLength: size_t,
        GifExtension: *const GifByteType,
        GCB: *mut GraphicsControlBlock,
    ) -> c_int;
    pub fn DGifSavedExtensionToGCB(
        GifFile: *mut GifFileType,
        ImageIndex: c_int,
        GCB: *mut GraphicsControlBlock,
    ) -> c_int;
}
