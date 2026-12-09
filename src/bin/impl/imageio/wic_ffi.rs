// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! FFI bindings and types for Windows Imaging Component (WIC).

use libc::{c_char, c_int, c_void};
use webp_rs::webp::encode::WebPPicture;

pub type HRESULT = i32;
pub const S_OK: HRESULT = 0;
pub const E_FAIL: HRESULT = 0x8000_4005_u32 as HRESULT;
pub const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as HRESULT;
pub const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as HRESULT;
pub const REGDB_E_CLASSNOTREG: HRESULT = 0x8004_0154_u32 as HRESULT;
pub const WINCODEC_ERR_UNSUPPORTEDOPERATION: HRESULT = 0x8898_2F81_u32 as HRESULT;

pub const CLSCTX_INPROC_SERVER: u32 = 1;
pub const STGM_READ: u32 = 0;
pub const STGM_WRITE: u32 = 1;
pub const STGM_CREATE: u32 = 0x00001000;
pub const GMEM_MOVEABLE: u32 = 0x0002;
pub const WICBitmapEncoderNoCache: u32 = 2;
pub const WICDecodeMetadataCacheOnDemand: u32 = 0;
pub const WICBitmapDitherTypeNone: u32 = 0;
pub const WICBitmapPaletteTypeCustom: u32 = 0;
pub const WICColorContextProfile: u32 = 1;
pub const STD_OUTPUT_HANDLE: u32 = 0xfffffff5; // ((DWORD)-11)
pub type WICColorContextType = u32;
pub type BOOL = i32;
pub const TRUE: BOOL = 1;
pub const FALSE: BOOL = 0;
pub type DWORD = u32;
pub type HANDLE = *mut c_void;

#[repr(C)]
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct GUID {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

pub type WICPixelFormatGUID = GUID;

pub const fn make_guid(
    data1: u32,
    data2: u16,
    data3: u16,
    b1: u8,
    b2: u8,
    b3: u8,
    b4: u8,
    b5: u8,
    b6: u8,
    b7: u8,
    b8: u8,
) -> GUID {
    GUID { data1, data2, data3, data4: [b1, b2, b3, b4, b5, b6, b7, b8] }
}

pub struct WICFormatImporter {
    pub pixel_format: &'static GUID,
    pub bytes_per_pixel: c_int,
    pub import: Option<unsafe extern "C" fn(*mut WebPPicture, *const u8, c_int) -> c_int>,
}

// From Microsoft SDK 7.0a -- wincodec.h
// Create local copies for compatibility when building against earlier versions of the SDK.
pub const GUID_WICPixelFormat24bppBGR_: GUID =
    make_guid(0x6fddc324, 0x4e03, 0x4bfe, 0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x0c);
pub const GUID_WICPixelFormat24bppRGB_: GUID =
    make_guid(0x6fddc324, 0x4e03, 0x4bfe, 0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x0d);
pub const GUID_WICPixelFormat32bppBGRA_: GUID =
    make_guid(0x6fddc324, 0x4e03, 0x4bfe, 0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x0f);
pub const GUID_WICPixelFormat32bppRGBA_: GUID =
    make_guid(0xf5c7ad2d, 0x6a8d, 0x43dd, 0xa7, 0xa8, 0xa2, 0x99, 0x35, 0x26, 0x1a, 0xe9);
pub const GUID_WICPixelFormat64bppBGRA_: GUID =
    make_guid(0x1562ff7c, 0xd352, 0x46f9, 0x97, 0x9e, 0x42, 0x97, 0x6b, 0x79, 0x22, 0x46);
pub const GUID_WICPixelFormat64bppRGBA_: GUID =
    make_guid(0x6fddc324, 0x4e03, 0x4bfe, 0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x16);

pub const GUID_NULL_: GUID = make_guid(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);

// From Windows Kits\10\Include\10.0.19041.0\um\wincodec.h
pub const GUID_ContainerFormatWebp_: GUID =
    make_guid(0xe094b0e2, 0x67f2, 0x45b3, 0xb0, 0xea, 0x11, 0x53, 0x37, 0xca, 0x7c, 0xf3);
pub const GUID_ContainerFormatBmp: GUID =
    make_guid(0x0af1d87e, 0xfcfe, 0x4188, 0xbd, 0xeb, 0xa7, 0x90, 0x64, 0x71, 0xcb, 0xe3);
pub const GUID_ContainerFormatPng: GUID =
    make_guid(0x1b7cfaf4, 0x713f, 0x473c, 0xbb, 0xcd, 0x61, 0x37, 0x42, 0x5f, 0xae, 0xaf);
pub const GUID_ContainerFormatTiff: GUID =
    make_guid(0x163bcc30, 0xe2e9, 0x4f0b, 0x96, 0x1d, 0xa3, 0xe9, 0xfd, 0xb7, 0x88, 0xa3);

pub const GUID_WICPixelFormatUndefined: GUID =
    make_guid(0x6fddc324, 0x4e03, 0x4bfe, 0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x00);
pub const GUID_WICPixelFormat1bppIndexed: GUID =
    make_guid(0x6fddc324, 0x4e03, 0x4bfe, 0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x01);
pub const GUID_WICPixelFormat2bppIndexed: GUID =
    make_guid(0x6fddc324, 0x4e03, 0x4bfe, 0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x02);
pub const GUID_WICPixelFormat4bppIndexed: GUID =
    make_guid(0x6fddc324, 0x4e03, 0x4bfe, 0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x03);
pub const GUID_WICPixelFormat8bppIndexed: GUID =
    make_guid(0x6fddc324, 0x4e03, 0x4bfe, 0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x04);

// Matches CLSID_WICImagingFactory2 under _WIN32_WINNT >= _WIN32_WINNT_WIN8 in wincodec.h.
pub const CLSID_WICImagingFactory: GUID =
    make_guid(0x317d06e8, 0x5f24, 0x433d, 0xbd, 0xf7, 0x79, 0xce, 0x68, 0xd8, 0xab, 0xc2);
pub const IID_IWICImagingFactory: GUID =
    make_guid(0xec5ec8a9, 0xc395, 0x4314, 0x9c, 0x77, 0x54, 0xd7, 0xa9, 0x35, 0xff, 0x70);

#[repr(C)]
pub struct IUnknownVtbl {
    pub QueryInterface: unsafe extern "system" fn(
        this: *mut IUnknown,
        riid: *const GUID,
        ppvObject: *mut *mut c_void,
    ) -> HRESULT,
    pub AddRef: unsafe extern "system" fn(this: *mut IUnknown) -> u32,
    pub Release: unsafe extern "system" fn(this: *mut IUnknown) -> u32,
}

#[repr(C)]
pub struct IUnknown {
    pub lpVtbl: *const IUnknownVtbl,
}

#[repr(C)]
pub struct IStreamVtbl {
    pub parent: IUnknownVtbl,
}

#[repr(C)]
pub struct IStream {
    pub lpVtbl: *const IStreamVtbl,
}

#[repr(C)]
pub struct IWICColorContextVtbl {
    pub parent: IUnknownVtbl,
    pub InitializeFromFilename: *const c_void,
    pub InitializeFromMemory: *const c_void,
    pub InitializeFromExifColorSpace: *const c_void,
    pub GetType: unsafe extern "system" fn(
        this: *mut IWICColorContext,
        pType: *mut WICColorContextType,
    ) -> HRESULT,
    pub GetProfileBytes: unsafe extern "system" fn(
        this: *mut IWICColorContext,
        cbBuffer: u32,
        pbBuffer: *mut u8,
        pcbActual: *mut u32,
    ) -> HRESULT,
}

#[repr(C)]
pub struct IWICColorContext {
    pub lpVtbl: *const IWICColorContextVtbl,
}

#[repr(C)]
pub struct IWICPaletteVtbl {
    pub parent: IUnknownVtbl,
    pub InitializePredefined: *const c_void,
    pub InitializeCustom: *const c_void,
    pub InitializeFromBitmap: *const c_void,
    pub InitializeFromPalette: *const c_void,
    pub GetType: *const c_void,
    pub GetColorCount: *const c_void,
    pub GetColors: *const c_void,
    pub IsBlackWhite: *const c_void,
    pub IsGrayscale: *const c_void,
    pub HasAlpha:
        unsafe extern "system" fn(this: *mut IWICPalette, pfHasAlpha: *mut BOOL) -> HRESULT,
}

#[repr(C)]
pub struct IWICPalette {
    pub lpVtbl: *const IWICPaletteVtbl,
}

#[repr(C)]
pub struct IWICBitmapSourceVtbl {
    pub parent: IUnknownVtbl,
    pub GetSize: unsafe extern "system" fn(
        this: *mut IWICBitmapSource,
        puiWidth: *mut u32,
        puiHeight: *mut u32,
    ) -> HRESULT,
    pub GetPixelFormat: unsafe extern "system" fn(
        this: *mut IWICBitmapSource,
        pPixelFormat: *mut WICPixelFormatGUID,
    ) -> HRESULT,
    pub GetResolution: *const c_void,
    pub CopyPalette: unsafe extern "system" fn(
        this: *mut IWICBitmapSource,
        pIPalette: *mut IWICPalette,
    ) -> HRESULT,
    pub CopyPixels: unsafe extern "system" fn(
        this: *mut IWICBitmapSource,
        prc: *const c_void,
        cbStride: u32,
        cbBufferSize: u32,
        pbBuffer: *mut u8,
    ) -> HRESULT,
}

#[repr(C)]
pub struct IWICBitmapSource {
    pub lpVtbl: *const IWICBitmapSourceVtbl,
}

#[repr(C)]
pub struct IWICBitmapFrameDecodeVtbl {
    pub parent: IWICBitmapSourceVtbl,
    pub GetMetadataQueryReader: *const c_void,
    pub GetColorContexts: unsafe extern "system" fn(
        this: *mut IWICBitmapFrameDecode,
        cCount: u32,
        ppIColorContexts: *mut *mut IWICColorContext,
        pcActualCount: *mut u32,
    ) -> HRESULT,
    pub GetThumbnail: *const c_void,
}

#[repr(C)]
pub struct IWICBitmapFrameDecode {
    pub lpVtbl: *const IWICBitmapFrameDecodeVtbl,
}

#[repr(C)]
pub struct IWICFormatConverterVtbl {
    pub parent: IWICBitmapSourceVtbl,
    pub Initialize: unsafe extern "system" fn(
        this: *mut IWICFormatConverter,
        pISource: *mut IWICBitmapSource,
        dstFormat: *const WICPixelFormatGUID,
        dither: u32,
        pIPalette: *mut IWICPalette,
        alphaThresholdPercent: f64,
        paletteTranslate: u32,
    ) -> HRESULT,
    pub CanConvert: unsafe extern "system" fn(
        this: *mut IWICFormatConverter,
        srcPixelFormat: *const WICPixelFormatGUID,
        dstPixelFormat: *const WICPixelFormatGUID,
        pfCanConvert: *mut BOOL,
    ) -> HRESULT,
}

#[repr(C)]
pub struct IWICFormatConverter {
    pub lpVtbl: *const IWICFormatConverterVtbl,
}

#[repr(C)]
pub struct IWICBitmapDecoderVtbl {
    pub parent: IUnknownVtbl,
    pub QueryCapability: *const c_void,
    pub Initialize: *const c_void,
    pub GetContainerFormat: unsafe extern "system" fn(
        this: *mut IWICBitmapDecoder,
        pguidContainerFormat: *mut GUID,
    ) -> HRESULT,
    pub GetDecoderInfo: *const c_void,
    pub CopyPalette: unsafe extern "system" fn(
        this: *mut IWICBitmapDecoder,
        pIPalette: *mut IWICPalette,
    ) -> HRESULT,
    pub GetMetadataQueryReader: *const c_void,
    pub GetPreview: *const c_void,
    pub GetColorContexts: *const c_void,
    pub GetThumbnail: *const c_void,
    pub GetFrameCount:
        unsafe extern "system" fn(this: *mut IWICBitmapDecoder, pCount: *mut u32) -> HRESULT,
    pub GetFrame: unsafe extern "system" fn(
        this: *mut IWICBitmapDecoder,
        index: u32,
        ppIBitmapFrame: *mut *mut IWICBitmapFrameDecode,
    ) -> HRESULT,
}

#[repr(C)]
pub struct IWICBitmapDecoder {
    pub lpVtbl: *const IWICBitmapDecoderVtbl,
}

#[repr(C)]
pub struct IWICBitmapEncoderVtbl {
    pub parent: IUnknownVtbl,
    pub Initialize: unsafe extern "system" fn(
        this: *mut IWICBitmapEncoder,
        pIStream: *mut IStream,
        cacheOption: u32,
    ) -> HRESULT,
    pub GetContainerFormat: *const c_void,
    pub GetEncoderInfo: *const c_void,
    pub SetColorContexts: *const c_void,
    pub SetPalette: *const c_void,
    pub SetThumbnail: *const c_void,
    pub SetPreview: *const c_void,
    pub CreateNewFrame: unsafe extern "system" fn(
        this: *mut IWICBitmapEncoder,
        ppIFrameEncode: *mut *mut IWICBitmapFrameEncode,
        ppIEncoderOptions: *mut *mut c_void,
    ) -> HRESULT,
    pub Commit: unsafe extern "system" fn(this: *mut IWICBitmapEncoder) -> HRESULT,
    pub GetMetadataQueryWriter: *const c_void,
}

#[repr(C)]
pub struct IWICBitmapEncoder {
    pub lpVtbl: *const IWICBitmapEncoderVtbl,
}

#[repr(C)]
pub struct IWICBitmapFrameEncodeVtbl {
    pub parent: IUnknownVtbl,
    pub Initialize: unsafe extern "system" fn(
        this: *mut IWICBitmapFrameEncode,
        pIEncoderOptions: *mut c_void,
    ) -> HRESULT,
    pub SetSize: unsafe extern "system" fn(
        this: *mut IWICBitmapFrameEncode,
        uiWidth: u32,
        uiHeight: u32,
    ) -> HRESULT,
    pub SetResolution: *const c_void,
    pub SetPixelFormat: unsafe extern "system" fn(
        this: *mut IWICBitmapFrameEncode,
        pPixelFormat: *mut GUID,
    ) -> HRESULT,
    pub SetColorContexts: *const c_void,
    pub SetPalette: *const c_void,
    pub SetThumbnail: *const c_void,
    pub WritePixels: unsafe extern "system" fn(
        this: *mut IWICBitmapFrameEncode,
        lineCount: u32,
        cbStride: u32,
        cbBufferSize: u32,
        pbPixels: *mut u8,
    ) -> HRESULT,
    pub WriteSource: *const c_void,
    pub Commit: unsafe extern "system" fn(this: *mut IWICBitmapFrameEncode) -> HRESULT,
    pub GetMetadataQueryWriter: *const c_void,
}

#[repr(C)]
pub struct IWICBitmapFrameEncode {
    pub lpVtbl: *const IWICBitmapFrameEncodeVtbl,
}

#[repr(C)]
pub struct IWICImagingFactoryVtbl {
    pub parent: IUnknownVtbl,
    pub CreateDecoderFromFilename: *const c_void,
    pub CreateDecoderFromStream: unsafe extern "system" fn(
        this: *mut IWICImagingFactory,
        pIStream: *mut IStream,
        pguidVendor: *const GUID,
        metadataOptions: u32,
        ppIDecoder: *mut *mut IWICBitmapDecoder,
    ) -> HRESULT,
    pub CreateDecoderFromFileHandle: *const c_void,
    pub CreateComponentInfo: *const c_void,
    pub CreateDecoder: *const c_void,
    pub CreateEncoder: unsafe extern "system" fn(
        this: *mut IWICImagingFactory,
        guidContainerFormat: *const GUID,
        pguidVendor: *const GUID,
        ppIEncoder: *mut *mut IWICBitmapEncoder,
    ) -> HRESULT,
    pub CreatePalette: unsafe extern "system" fn(
        this: *mut IWICImagingFactory,
        ppIPalette: *mut *mut IWICPalette,
    ) -> HRESULT,
    pub CreateFormatConverter: unsafe extern "system" fn(
        this: *mut IWICImagingFactory,
        ppIFormatConverter: *mut *mut IWICFormatConverter,
    ) -> HRESULT,
    pub CreateBitmapScaler: *const c_void,
    pub CreateBitmapClipper: *const c_void,
    pub CreateBitmapFlipRotator: *const c_void,
    pub CreateStream: *const c_void,
    pub CreateColorContext: unsafe extern "system" fn(
        this: *mut IWICImagingFactory,
        ppIColorContext: *mut *mut IWICColorContext,
    ) -> HRESULT,
    pub CreateColorTransformer: *const c_void,
    pub CreateBitmap: *const c_void,
    pub CreateBitmapFromSource: *const c_void,
    pub CreateBitmapFromSourceRect: *const c_void,
    pub CreateBitmapFromMemory: *const c_void,
    pub CreateBitmapFromHBITMAP: *const c_void,
    pub CreateBitmapFromHICON: *const c_void,
    pub CreateComponentEnumerator: *const c_void,
    pub CreateFastMetadataEncoderFromDecoder: *const c_void,
    pub CreateFastMetadataEncoderFromFrameDecode: *const c_void,
    pub CreateQueryWriter: *const c_void,
    pub CreateQueryWriterFromReader: *const c_void,
}

#[repr(C)]
pub struct IWICImagingFactory {
    pub lpVtbl: *const IWICImagingFactoryVtbl,
}

// SAFETY: Each declaration matches the ole32 prototype in <objbase.h> / <combaseapi.h>
// (parameter types, return type, and the "system" calling convention).
#[cfg_attr(target_os = "windows", link(name = "ole32"))]
unsafe extern "system" {
    pub fn CoInitialize(pvReserved: *mut c_void) -> HRESULT;
    pub fn CoCreateInstance(
        rclsid: *const GUID,
        pUnkOuter: *mut c_void,
        dwClsContext: u32,
        riid: *const GUID,
        ppv: *mut *mut c_void,
    ) -> HRESULT;
    pub fn CreateStreamOnHGlobal(
        hGlobal: *mut c_void,
        fDeleteOnRelease: BOOL,
        ppstm: *mut *mut IStream,
    ) -> HRESULT;
    pub fn GetHGlobalFromStream(pstm: *mut IStream, phglobal: *mut *mut c_void) -> HRESULT;
}

// SAFETY: Each declaration matches the shlwapi prototype in <shlwapi.h>
// (parameter types, return type, and the "system" calling convention).
#[cfg_attr(target_os = "windows", link(name = "shlwapi"))]
unsafe extern "system" {
    pub fn SHCreateStreamOnFileA(
        pszFile: *const c_char,
        grfMode: u32,
        ppstm: *mut *mut IStream,
    ) -> HRESULT;
}

// SAFETY: Each declaration matches the kernel32 prototype in Windows SDK headers
// (memory, GetStdHandle, console, and WriteFile APIs; parameter types, return type, and
// the "system" calling convention).
#[cfg_attr(target_os = "windows", link(name = "kernel32"))]
unsafe extern "system" {
    pub fn GlobalAlloc(uFlags: u32, dwBytes: usize) -> *mut c_void;
    pub fn GlobalFree(hMem: *mut c_void) -> *mut c_void;
    pub fn GlobalLock(hMem: *mut c_void) -> *mut c_void;
    pub fn GlobalUnlock(hMem: *mut c_void) -> BOOL;
    pub fn GlobalSize(hMem: *mut c_void) -> usize;
    pub fn GetStdHandle(nStdHandle: u32) -> HANDLE;
    pub fn GetConsoleMode(hConsoleHandle: HANDLE, lpMode: *mut DWORD) -> BOOL;
    pub fn SetConsoleMode(hConsoleHandle: HANDLE, dwMode: DWORD) -> BOOL;
    pub fn WriteFile(
        hFile: HANDLE,
        lpBuffer: *const c_void,
        nNumberOfBytesToWrite: DWORD,
        lpNumberOfBytesWritten: *mut DWORD,
        lpOverlapped: *mut c_void,
    ) -> BOOL;
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::mem::{offset_of, size_of};

    // Expected HRESULT and GUID values come from Windows SDK 10.0.26100.0
    // (`um/winerror.h` and `um/wincodec.h` under
    // `//third_party/windows_sdk/windows_sdk_11/files/include/10.0.26100.0/`).
    #[gtest]
    fn test_hresult_constants() {
        expect_eq!(S_OK, 0);
        expect_eq!(E_FAIL as u32, 0x8000_4005);
        expect_eq!(E_OUTOFMEMORY as u32, 0x8007_000E);
        expect_eq!(E_INVALIDARG as u32, 0x8007_0057);
        expect_eq!(REGDB_E_CLASSNOTREG as u32, 0x8004_0154);
        expect_eq!(WINCODEC_ERR_UNSUPPORTEDOPERATION as u32, 0x8898_2F81);
    }

    #[gtest]
    fn test_windows_sdk_guids() {
        expect_ne!(CLSID_WICImagingFactory, IID_IWICImagingFactory);
        expect_eq!(
            GUID_ContainerFormatBmp,
            make_guid(0x0af1_d87e, 0xfcfe, 0x4188, 0xbd, 0xeb, 0xa7, 0x90, 0x64, 0x71, 0xcb, 0xe3)
        );
        expect_eq!(
            GUID_ContainerFormatPng,
            make_guid(0x1b7c_faf4, 0x713f, 0x473c, 0xbb, 0xcd, 0x61, 0x37, 0x42, 0x5f, 0xae, 0xaf)
        );
        expect_eq!(
            GUID_ContainerFormatTiff,
            make_guid(0x163b_cc30, 0xe2e9, 0x4f0b, 0x96, 0x1d, 0xa3, 0xe9, 0xfd, 0xb7, 0x88, 0xa3)
        );
        expect_eq!(
            GUID_WICPixelFormatUndefined,
            make_guid(0x6fdd_c324, 0x4e03, 0x4bfe, 0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x00)
        );
        expect_eq!(
            CLSID_WICImagingFactory,
            make_guid(0x317d_06e8, 0x5f24, 0x433d, 0xbd, 0xf7, 0x79, 0xce, 0x68, 0xd8, 0xab, 0xc2)
        );
        expect_eq!(
            IID_IWICImagingFactory,
            make_guid(0xec5e_c8a9, 0xc395, 0x4314, 0x9c, 0x77, 0x54, 0xd7, 0xa9, 0x35, 0xff, 0x70)
        );
    }

    #[gtest]
    fn test_iwic_imaging_factory_vtbl_slots() {
        let ptr_size = size_of::<*const c_void>();
        expect_eq!(size_of::<IWICImagingFactoryVtbl>(), 28 * ptr_size);
        expect_eq!(offset_of!(IWICImagingFactoryVtbl, CreateDecoderFromFilename), 3 * ptr_size);
        expect_eq!(offset_of!(IWICImagingFactoryVtbl, CreateDecoderFromStream), 4 * ptr_size);
        expect_eq!(offset_of!(IWICImagingFactoryVtbl, CreateEncoder), 8 * ptr_size);
        expect_eq!(offset_of!(IWICImagingFactoryVtbl, CreatePalette), 9 * ptr_size);
        expect_eq!(offset_of!(IWICImagingFactoryVtbl, CreateFormatConverter), 10 * ptr_size);
        expect_eq!(offset_of!(IWICImagingFactoryVtbl, CreateStream), 14 * ptr_size);
        expect_eq!(offset_of!(IWICImagingFactoryVtbl, CreateColorContext), 15 * ptr_size);
        expect_eq!(offset_of!(IWICImagingFactoryVtbl, CreateColorTransformer), 16 * ptr_size);
        expect_eq!(offset_of!(IWICImagingFactoryVtbl, CreateBitmap), 17 * ptr_size);
        expect_eq!(offset_of!(IWICImagingFactoryVtbl, CreateBitmapFromSource), 18 * ptr_size);
        expect_eq!(offset_of!(IWICImagingFactoryVtbl, CreateQueryWriterFromReader), 27 * ptr_size);
    }
}
