// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Windows Imaging Component (WIC) decode.

#![deny(unsafe_code)]

use libc::{c_char, c_int};
use webp_rs::webp::encode::WebPPicture;

use crate::example_format_decode::metadata::Metadata;

#[cfg(feature = "have_wincodec")]
mod wic {
    use std::ffi::CStr;
    use std::io::Read;
    use std::mem;
    use std::ptr::{self, NonNull};

    use libc::{c_int, c_void};
    use webp_rs::enc::{WebPPictureImportBGR, WebPPictureImportBGRA};
    use webp_rs::webp::encode::{
        WebPPicture, WebPPictureFree, WebPPictureImportRGB, WebPPictureImportRGBA,
    };

    use crate::example_format_decode::imageio_util::ImgIoUtilCheckSizeArgumentsOverflow;
    use crate::example_format_decode::metadata::{Metadata, MetadataPayload};
    use crate::example_format_decode::wic_ffi::{
        CLSID_WICImagingFactory, CoCreateInstance, CoInitialize, CreateStreamOnHGlobal,
        GUID_ContainerFormatBmp, GUID_ContainerFormatPng, GUID_ContainerFormatTiff,
        GUID_ContainerFormatWebp_, GUID_WICPixelFormat1bppIndexed, GUID_WICPixelFormat24bppBGR_,
        GUID_WICPixelFormat24bppRGB_, GUID_WICPixelFormat2bppIndexed,
        GUID_WICPixelFormat32bppBGRA_, GUID_WICPixelFormat32bppRGBA_,
        GUID_WICPixelFormat4bppIndexed, GUID_WICPixelFormat64bppBGRA_,
        GUID_WICPixelFormat64bppRGBA_, GUID_WICPixelFormat8bppIndexed,
        GUID_WICPixelFormatUndefined, GlobalAlloc, GlobalFree, GlobalLock, GlobalUnlock,
        IID_IWICImagingFactory, IStream, IUnknown, IUnknownVtbl, IWICBitmapDecoder,
        IWICBitmapFrameDecode, IWICBitmapSource, IWICBitmapSourceVtbl, IWICColorContext,
        IWICFormatConverter, IWICImagingFactory, IWICPalette, SHCreateStreamOnFileA,
        WICBitmapDitherTypeNone, WICBitmapPaletteTypeCustom, WICColorContextProfile,
        WICColorContextType, WICDecodeMetadataCacheOnDemand, WICPixelFormatGUID, BOOL,
        CLSCTX_INPROC_SERVER, E_FAIL, E_OUTOFMEMORY, GMEM_MOVEABLE, GUID, GUID_NULL_, HRESULT,
        REGDB_E_CLASSNOTREG, STGM_READ, TRUE, WINCODEC_ERR_UNSUPPORTEDOPERATION,
    };

    fn check_hr(hr: HRESULT, op: &str) -> Result<(), HRESULT> {
        if hr < 0 {
            eprintln!("{op} failed {:08x}", hr as u32);
            Err(hr)
        } else {
            Ok(())
        }
    }

    // -------------------------------------------------------------------------
    // Quarantined COM & Win32 FFI RAII helpers

    #[allow(unsafe_code)]
    mod com_ffi {
        use super::*;
        use crate::example_format_decode::wic_ffi::{
            IWICBitmapDecoderVtbl, IWICBitmapFrameDecodeVtbl, IWICColorContextVtbl,
            IWICFormatConverterVtbl, IWICImagingFactoryVtbl, IWICPaletteVtbl,
        };

        /// COM interface whose vtable begins with `IUnknownVtbl`.
        ///
        /// # Safety
        ///
        /// Implementors must be `#[repr(C)]` COM interface structs whose first
        /// field is `lpVtbl` pointing to a static `Self::Vtbl` beginning with
        /// `IUnknownVtbl`, and live instances must support `IUnknown::Release`.
        pub(super) unsafe trait ComInterface: Sized {
            type Vtbl;

            /// Returns a pointer to `Self::Vtbl` for `ptr`.
            ///
            /// # Safety
            ///
            /// `ptr` must be non-null, aligned, and point to a live COM object.
            unsafe fn vtbl(ptr: *const Self) -> *const Self::Vtbl;

            /// Returns a pointer to `IUnknownVtbl` for `ptr`.
            ///
            /// # Safety
            ///
            /// `ptr` must be non-null, aligned, and point to a live COM object.
            unsafe fn unknown_vtbl(ptr: *const Self) -> *const IUnknownVtbl;
        }

        /// COM interface inheriting from `IWICBitmapSource`.
        ///
        /// # Safety
        ///
        /// Implementors must be `#[repr(C)]` COM interface structs whose vtable
        /// begins with `IWICBitmapSourceVtbl`.
        pub(super) unsafe trait ComBitmapSource: ComInterface {
            /// Returns a pointer to `IWICBitmapSourceVtbl` for `ptr`.
            ///
            /// # Safety
            ///
            /// `ptr` must be non-null, aligned, and point to a live COM object.
            unsafe fn bitmap_source_vtbl(ptr: *const Self) -> *const IWICBitmapSourceVtbl;
        }

        macro_rules! impl_com_interface {
            ($($ty:ty => $vtbl:ty),+ $(,)?) => {
                $(
                    // SAFETY: `$ty` is `#[repr(C)]` with `lpVtbl: *const $vtbl` as
                    // field 0 and `parent: IUnknownVtbl` at offset 0 of `$vtbl`.
                    unsafe impl ComInterface for $ty {
                        type Vtbl = $vtbl;

                        unsafe fn vtbl(ptr: *const Self) -> *const Self::Vtbl {
                            // SAFETY: Caller guarantees `ptr` points to a live COM object.
                            unsafe { (*ptr).lpVtbl }
                        }

                        unsafe fn unknown_vtbl(ptr: *const Self) -> *const IUnknownVtbl {
                            // SAFETY: Caller guarantees `ptr` points to a live COM object.
                            let vtbl = unsafe { Self::vtbl(ptr) };
                            // SAFETY: `vtbl` is the static vtable for `$ty`.
                            unsafe { &raw const (*vtbl).parent }
                        }
                    }
                )+
            };
        }

        macro_rules! impl_com_bitmap_source {
            ($($ty:ty => $vtbl:ty),+ $(,)?) => {
                $(
                    // SAFETY: `$ty` is `#[repr(C)]` with `lpVtbl: *const $vtbl` whose
                    // `parent: IWICBitmapSourceVtbl` starts with `IUnknownVtbl`.
                    unsafe impl ComInterface for $ty {
                        type Vtbl = $vtbl;

                        unsafe fn vtbl(ptr: *const Self) -> *const Self::Vtbl {
                            // SAFETY: Caller guarantees `ptr` points to a live COM object.
                            unsafe { (*ptr).lpVtbl }
                        }

                        unsafe fn unknown_vtbl(ptr: *const Self) -> *const IUnknownVtbl {
                            // SAFETY: Caller guarantees `ptr` points to a live COM object.
                            let vtbl = unsafe { Self::vtbl(ptr) };
                            // SAFETY: `vtbl` is the static vtable for `$ty`.
                            unsafe { &raw const (*vtbl).parent.parent }
                        }
                    }

                    // SAFETY: `$ty`'s vtable has `parent: IWICBitmapSourceVtbl` at offset 0.
                    unsafe impl ComBitmapSource for $ty {
                        unsafe fn bitmap_source_vtbl(
                            ptr: *const Self,
                        ) -> *const IWICBitmapSourceVtbl {
                            // SAFETY: Caller guarantees `ptr` points to a live COM object.
                            let vtbl = unsafe { Self::vtbl(ptr) };
                            // SAFETY: `vtbl` is the static vtable for `$ty`.
                            unsafe { &raw const (*vtbl).parent }
                        }
                    }
                )+
            };
        }

        impl_com_interface!(
            IStream => crate::example_format_decode::wic_ffi::IStreamVtbl,
            IWICImagingFactory => IWICImagingFactoryVtbl,
            IWICBitmapDecoder => IWICBitmapDecoderVtbl,
            IWICPalette => IWICPaletteVtbl,
            IWICColorContext => IWICColorContextVtbl,
        );
        impl_com_bitmap_source!(
            IWICBitmapFrameDecode => IWICBitmapFrameDecodeVtbl,
            IWICFormatConverter => IWICFormatConverterVtbl,
        );

        macro_rules! vtbl_get {
            ($self:expr, $vtbl_fn:path, $field:ident) => {{
                // SAFETY: `$self.ptr` is a live COM object per `ComPtr` invariant.
                let vtbl = unsafe { $vtbl_fn($self.ptr.as_ptr()) };
                // SAFETY: `vtbl` points to a valid static COM vtable.
                unsafe { (*vtbl).$field }
            }};
        }

        /// RAII guard owning one `IUnknown` reference to a COM interface pointer.
        pub(super) struct ComPtr<T: ComInterface> {
            // Safety invariant: `ptr` is an owned, live COM interface pointer
            // whose reference is released exactly once on drop.
            ptr: NonNull<T>,
        }

        impl<T: ComInterface> ComPtr<T> {
            /// Constructs a `ComPtr` from an owned non-null COM pointer.
            ///
            /// # Safety
            ///
            /// `ptr` must point to a valid, live COM object implementing `T`, with
            /// exclusive ownership of one reference count transferred to this guard.
            pub(super) unsafe fn from_non_null(ptr: NonNull<T>) -> Self {
                Self { ptr }
            }

            /// Wraps a COM `*mut T` out-parameter produced alongside `hr`,
            /// releasing any non-null pointer written on failure (`hr < 0`).
            ///
            /// # Safety
            ///
            /// If `raw` is non-null, it must point to a valid, live COM object
            /// implementing `T`, with exclusive ownership of one reference count
            /// transferred to this call.
            pub(super) unsafe fn from_out_param(hr: HRESULT, raw: *mut T) -> Result<Self, HRESULT> {
                let guard = NonNull::new(raw).map(|ptr| Self { ptr });
                if hr >= 0 {
                    guard.ok_or(E_FAIL)
                } else {
                    Err(hr)
                }
            }

            /// Like [`Self::from_out_param`], logging `op` to `stderr` on failure.
            ///
            /// # Safety
            ///
            /// Same contract as [`Self::from_out_param`].
            pub(super) unsafe fn from_out_param_logged(
                op: &str,
                hr: HRESULT,
                raw: *mut T,
            ) -> Result<Self, HRESULT> {
                // SAFETY: Caller upholds `from_out_param`'s `# Safety` contract.
                let res = unsafe { Self::from_out_param(hr, raw) };
                if let Err(err) = res {
                    eprintln!("{op} failed {:08x}", err as u32);
                }
                res
            }

            pub(super) fn as_ptr(&self) -> *mut T {
                self.ptr.as_ptr()
            }
        }

        impl<T: ComInterface> Drop for ComPtr<T> {
            fn drop(&mut self) {
                let release = vtbl_get!(self, T::unknown_vtbl, Release);
                // SAFETY: `self.ptr` holds one owned COM reference consumed on drop.
                unsafe { release(self.ptr.as_ptr().cast::<IUnknown>()) };
            }
        }

        impl<T: ComBitmapSource> ComPtr<T> {
            pub(super) fn get_pixel_format(&self) -> Result<WICPixelFormatGUID, HRESULT> {
                let get_pixel_format = vtbl_get!(self, T::bitmap_source_vtbl, GetPixelFormat);
                let mut format = GUID_WICPixelFormatUndefined;
                // SAFETY: `self.ptr` is a valid `IWICBitmapSource` and `format` is writable.
                let hr = unsafe {
                    get_pixel_format(self.ptr.as_ptr().cast::<IWICBitmapSource>(), &mut format)
                };
                check_hr(hr, "GetPixelFormat")?;
                Ok(format)
            }

            pub(super) fn copy_palette(
                &self,
                palette: &ComPtr<IWICPalette>,
            ) -> Result<(), HRESULT> {
                let copy_palette = vtbl_get!(self, T::bitmap_source_vtbl, CopyPalette);
                // SAFETY: Both `self.ptr` and `palette.as_ptr()` are valid COM instances.
                let hr = unsafe {
                    copy_palette(self.ptr.as_ptr().cast::<IWICBitmapSource>(), palette.as_ptr())
                };
                if hr < 0 {
                    Err(hr)
                } else {
                    Ok(())
                }
            }

            pub(super) fn get_size(&self) -> Result<(u32, u32), HRESULT> {
                let get_size = vtbl_get!(self, T::bitmap_source_vtbl, GetSize);
                let (mut width, mut height) = (0, 0);
                // SAFETY: `self.ptr` is a valid `IWICBitmapSource` and out-ptrs are writable.
                let hr = unsafe {
                    get_size(self.ptr.as_ptr().cast::<IWICBitmapSource>(), &mut width, &mut height)
                };
                check_hr(hr, "GetSize")?;
                Ok((width, height))
            }

            pub(super) fn copy_pixels(&self, stride: u32, buf: &mut [u8]) -> Result<(), HRESULT> {
                let buf_size = u32::try_from(buf.len()).map_err(|_| E_FAIL)?;
                let copy_pixels = vtbl_get!(self, T::bitmap_source_vtbl, CopyPixels);
                // SAFETY: `self.ptr` is a valid `IWICBitmapSource` and `buf` provides
                // `buf_size` exclusively writable bytes for the duration of the call.
                let hr = unsafe {
                    copy_pixels(
                        self.ptr.as_ptr().cast::<IWICBitmapSource>(),
                        ptr::null(),
                        stride,
                        buf_size,
                        buf.as_mut_ptr(),
                    )
                };
                check_hr(hr, "CopyPixels")
            }
        }

        impl ComPtr<IWICImagingFactory> {
            pub(super) fn co_create() -> Result<Self, HRESULT> {
                let mut raw: *mut IWICImagingFactory = ptr::null_mut();
                // SAFETY: `CLSID_WICImagingFactory` and `IID_IWICImagingFactory` are
                // static GUIDs and `raw` is a valid writable `*mut *mut IWICImagingFactory`.
                let hr = unsafe {
                    CoCreateInstance(
                        &CLSID_WICImagingFactory,
                        ptr::null_mut(),
                        CLSCTX_INPROC_SERVER,
                        &IID_IWICImagingFactory,
                        (&raw mut raw).cast::<*mut c_void>(),
                    )
                };
                // SAFETY: `CoCreateInstance` populates `raw` with an owned factory on success.
                unsafe { Self::from_out_param_logged("CoCreateInstance", hr, raw) }
            }

            pub(super) fn create_decoder_from_stream(
                &self,
                stream: &ComPtr<IStream>,
            ) -> Result<ComPtr<IWICBitmapDecoder>, HRESULT> {
                let create_decoder =
                    vtbl_get!(self, IWICImagingFactory::vtbl, CreateDecoderFromStream);
                let mut raw = ptr::null_mut();
                // SAFETY: `self.ptr` and `stream.as_ptr()` are valid COM instances.
                let hr = unsafe {
                    create_decoder(
                        self.ptr.as_ptr(),
                        stream.as_ptr(),
                        ptr::null(),
                        WICDecodeMetadataCacheOnDemand,
                        &mut raw,
                    )
                };
                // SAFETY: `CreateDecoderFromStream` populates `raw` with an owned decoder.
                unsafe { ComPtr::from_out_param_logged("CreateDecoderFromStream", hr, raw) }
            }

            pub(super) fn create_palette(&self) -> Result<ComPtr<IWICPalette>, HRESULT> {
                let create_palette = vtbl_get!(self, IWICImagingFactory::vtbl, CreatePalette);
                let mut raw = ptr::null_mut();
                // SAFETY: `self.ptr` is a valid `IWICImagingFactory` and `raw` is writable.
                let hr = unsafe { create_palette(self.ptr.as_ptr(), &mut raw) };
                // SAFETY: `CreatePalette` populates `raw` with an owned palette on success.
                unsafe { ComPtr::from_out_param(hr, raw) }
            }

            pub(super) fn create_format_converter(
                &self,
            ) -> Result<ComPtr<IWICFormatConverter>, HRESULT> {
                let create_converter =
                    vtbl_get!(self, IWICImagingFactory::vtbl, CreateFormatConverter);
                let mut raw = ptr::null_mut();
                // SAFETY: `self.ptr` is a valid `IWICImagingFactory` and `raw` is writable.
                let hr = unsafe { create_converter(self.ptr.as_ptr(), &mut raw) };
                // SAFETY: `CreateFormatConverter` populates `raw` with an owned converter.
                unsafe { ComPtr::from_out_param_logged("CreateFormatConverter", hr, raw) }
            }

            pub(super) fn create_color_context(&self) -> Result<ComPtr<IWICColorContext>, HRESULT> {
                let create_ctx = vtbl_get!(self, IWICImagingFactory::vtbl, CreateColorContext);
                let mut raw = ptr::null_mut();
                // SAFETY: `self.ptr` is a valid `IWICImagingFactory` and `raw` is writable.
                let hr = unsafe { create_ctx(self.ptr.as_ptr(), &mut raw) };
                // SAFETY: `CreateColorContext` populates `raw` with an owned color context.
                unsafe { ComPtr::from_out_param_logged("CreateColorContext", hr, raw) }
            }
        }

        impl ComPtr<IWICBitmapDecoder> {
            pub(super) fn get_frame_count(&self) -> Result<u32, HRESULT> {
                let get_frame_count = vtbl_get!(self, IWICBitmapDecoder::vtbl, GetFrameCount);
                let mut count = 0;
                // SAFETY: `self.ptr` is a valid decoder and `count` is writable.
                let hr = unsafe { get_frame_count(self.ptr.as_ptr(), &mut count) };
                check_hr(hr, "GetFrameCount")?;
                Ok(count)
            }

            pub(super) fn get_frame(
                &self,
                index: u32,
            ) -> Result<ComPtr<IWICBitmapFrameDecode>, HRESULT> {
                let get_frame = vtbl_get!(self, IWICBitmapDecoder::vtbl, GetFrame);
                let mut raw = ptr::null_mut();
                // SAFETY: `self.ptr` is a valid decoder and `raw` is writable.
                let hr = unsafe { get_frame(self.ptr.as_ptr(), index, &mut raw) };
                // SAFETY: `GetFrame` populates `raw` with an owned frame on success.
                unsafe { ComPtr::from_out_param_logged("GetFrame", hr, raw) }
            }

            pub(super) fn get_container_format(&self) -> Result<GUID, HRESULT> {
                let get_container_format =
                    vtbl_get!(self, IWICBitmapDecoder::vtbl, GetContainerFormat);
                let mut guid = GUID_NULL_;
                // SAFETY: `self.ptr` is a valid decoder and `guid` is writable.
                let hr = unsafe { get_container_format(self.ptr.as_ptr(), &mut guid) };
                check_hr(hr, "GetContainerFormat")?;
                Ok(guid)
            }

            pub(super) fn copy_palette(
                &self,
                palette: &ComPtr<IWICPalette>,
            ) -> Result<(), HRESULT> {
                let copy_palette = vtbl_get!(self, IWICBitmapDecoder::vtbl, CopyPalette);
                // SAFETY: Both `self.ptr` and `palette.as_ptr()` are valid COM instances.
                let hr = unsafe { copy_palette(self.ptr.as_ptr(), palette.as_ptr()) };
                if hr < 0 {
                    Err(hr)
                } else {
                    Ok(())
                }
            }
        }

        impl ComPtr<IWICPalette> {
            pub(super) fn has_alpha(&self) -> Result<bool, HRESULT> {
                let has_alpha = vtbl_get!(self, IWICPalette::vtbl, HasAlpha);
                let mut flag: BOOL = 0;
                // SAFETY: `self.ptr` is a valid palette and `flag` is writable.
                let hr = unsafe { has_alpha(self.ptr.as_ptr(), &mut flag) };
                if hr < 0 {
                    Err(hr)
                } else {
                    Ok(flag != 0)
                }
            }
        }

        impl ComPtr<IWICColorContext> {
            pub(super) fn get_type(&self) -> Result<WICColorContextType, HRESULT> {
                let get_type = vtbl_get!(self, IWICColorContext::vtbl, GetType);
                let mut ty: WICColorContextType = 0;
                // SAFETY: `self.ptr` is a valid color context and `ty` is writable.
                let hr = unsafe { get_type(self.ptr.as_ptr(), &mut ty) };
                check_hr(hr, "GetType")?;
                Ok(ty)
            }

            pub(super) fn get_profile_byte_count(&self) -> Result<u32, HRESULT> {
                let get_profile_bytes = vtbl_get!(self, IWICColorContext::vtbl, GetProfileBytes);
                let mut size = 0;
                // SAFETY: `self.ptr` is a valid color context; `(0, null, &mut size)`
                // queries the required profile byte count without writing a buffer.
                let hr =
                    unsafe { get_profile_bytes(self.ptr.as_ptr(), 0, ptr::null_mut(), &mut size) };
                check_hr(hr, "GetProfileBytes")?;
                Ok(size)
            }

            pub(super) fn read_profile_bytes(&self, buf: &mut [u8]) -> Result<u32, HRESULT> {
                let cap = u32::try_from(buf.len()).map_err(|_| E_FAIL)?;
                let get_profile_bytes = vtbl_get!(self, IWICColorContext::vtbl, GetProfileBytes);
                let mut actual = 0;
                // SAFETY: `self.ptr` is a valid color context, `buf` provides `cap` writable
                // bytes, and `actual` is writable.
                let hr = unsafe {
                    get_profile_bytes(self.ptr.as_ptr(), cap, buf.as_mut_ptr(), &mut actual)
                };
                check_hr(hr, "GetProfileBytes")?;
                Ok(actual)
            }
        }

        impl ComPtr<IWICBitmapFrameDecode> {
            pub(super) fn get_color_context_count(&self) -> Result<u32, HRESULT> {
                let get_color_contexts =
                    vtbl_get!(self, IWICBitmapFrameDecode::vtbl, GetColorContexts);
                let mut count = 0;
                // SAFETY: `self.ptr` is a valid frame; `(0, null, &mut count)` queries count.
                let hr = unsafe {
                    get_color_contexts(self.ptr.as_ptr(), 0, ptr::null_mut(), &mut count)
                };
                check_hr(hr, "GetColorContexts")?;
                Ok(count)
            }

            pub(super) fn get_color_contexts(
                &self,
                contexts: &[ComPtr<IWICColorContext>],
            ) -> Result<usize, HRESULT> {
                let count = u32::try_from(contexts.len()).map_err(|_| E_FAIL)?;
                let mut raw_ptrs = Vec::new();
                raw_ptrs.try_reserve_exact(contexts.len()).map_err(|_| E_OUTOFMEMORY)?;
                raw_ptrs.extend(contexts.iter().map(ComPtr::as_ptr));

                let get_color_contexts =
                    vtbl_get!(self, IWICBitmapFrameDecode::vtbl, GetColorContexts);
                let mut actual = 0;
                // SAFETY: `self.ptr` is a valid frame and `raw_ptrs` holds `count` pre-created
                // live `IWICColorContext` pointers kept alive by `contexts`.
                let hr = unsafe {
                    get_color_contexts(self.ptr.as_ptr(), count, raw_ptrs.as_mut_ptr(), &mut actual)
                };
                check_hr(hr, "GetColorContexts")?;
                debug_assert!(actual <= count);
                Ok(usize::try_from(actual).unwrap_or(contexts.len()).min(contexts.len()))
            }
        }

        impl ComPtr<IWICFormatConverter> {
            pub(super) fn can_convert(
                &self,
                src_format: &WICPixelFormatGUID,
                dst_format: &WICPixelFormatGUID,
            ) -> Result<bool, HRESULT> {
                let can_convert = vtbl_get!(self, IWICFormatConverter::vtbl, CanConvert);
                let mut supported: BOOL = 0;
                // SAFETY: `self.ptr` is a valid converter and GUID/out pointers are valid.
                let hr = unsafe {
                    can_convert(self.ptr.as_ptr(), src_format, dst_format, &mut supported)
                };
                if hr < 0 {
                    Err(hr)
                } else {
                    Ok(supported != 0)
                }
            }

            pub(super) fn initialize(
                &self,
                source: &ComPtr<IWICBitmapFrameDecode>,
                dst_format: &WICPixelFormatGUID,
            ) -> Result<(), HRESULT> {
                let initialize = vtbl_get!(self, IWICFormatConverter::vtbl, Initialize);
                // SAFETY: `self.ptr`, `source.as_ptr()`, and `dst_format` are valid and live.
                let hr = unsafe {
                    initialize(
                        self.ptr.as_ptr(),
                        source.as_ptr().cast::<IWICBitmapSource>(),
                        dst_format,
                        WICBitmapDitherTypeNone,
                        ptr::null_mut(),
                        0.0,
                        WICBitmapPaletteTypeCustom,
                    )
                };
                check_hr(hr, "Initialize")
            }
        }

        /// RAII guard for a `GMEM_MOVEABLE` Win32 `HGLOBAL` allocation.
        struct HGlobalGuard {
            // Safety invariant: `handle` is a live `GlobalAlloc(GMEM_MOVEABLE, ...)`
            // handle not yet freed or transferred to `CreateStreamOnHGlobal`.
            handle: NonNull<c_void>,
        }

        impl HGlobalGuard {
            fn from_bytes(bytes: &[u8]) -> Result<Self, HRESULT> {
                // SAFETY: `GlobalAlloc(GMEM_MOVEABLE, bytes.len())` returns null or a live handle.
                let handle = unsafe { GlobalAlloc(GMEM_MOVEABLE, bytes.len()) };
                let guard =
                    NonNull::new(handle).map(|handle| Self { handle }).ok_or(E_OUTOFMEMORY)?;
                // SAFETY: `guard.handle` is a live `GMEM_MOVEABLE` handle per invariant.
                let locked = unsafe { GlobalLock(guard.handle.as_ptr()) };
                if locked.is_null() {
                    return Err(E_FAIL);
                }
                if !bytes.is_empty() {
                    // SAFETY: `guard.handle` was allocated with `bytes.len()` bytes above and
                    // locked via `GlobalLock`, so `locked` points to `bytes.len()` exclusively
                    // writable bytes that do not overlap `bytes`.
                    unsafe {
                        ptr::copy_nonoverlapping(bytes.as_ptr(), locked.cast::<u8>(), bytes.len());
                    }
                }
                // SAFETY: `guard.handle` was locked by `GlobalLock` immediately above.
                unsafe { GlobalUnlock(guard.handle.as_ptr()) };
                Ok(guard)
            }

            fn into_stream(self) -> Result<ComPtr<IStream>, HRESULT> {
                let handle = self.handle.as_ptr();
                let mut raw_stream: *mut IStream = ptr::null_mut();
                // SAFETY: `handle` is a valid unlocked `HGLOBAL` and `raw_stream` is writable.
                let hr = unsafe { CreateStreamOnHGlobal(handle, TRUE, &mut raw_stream) };
                let stream = NonNull::new(raw_stream);
                if hr >= 0
                    && let Some(ptr) = stream
                {
                    // `CreateStreamOnHGlobal(..., TRUE, ...)` takes ownership of `handle`.
                    mem::forget(self);
                    // SAFETY: `CreateStreamOnHGlobal` succeeded with non-null `ptr`.
                    return Ok(unsafe { ComPtr::from_non_null(ptr) });
                }
                if let Some(ptr) = stream {
                    // SAFETY: Release any stream unexpectedly populated on failure.
                    drop(unsafe { ComPtr::from_non_null(ptr) });
                }
                Err(if hr < 0 {
                    eprintln!("CreateStreamOnHGlobal failed {:08x}", hr as u32);
                    hr
                } else {
                    E_FAIL
                })
            }
        }

        impl Drop for HGlobalGuard {
            fn drop(&mut self) {
                // SAFETY: `self.handle` was not transferred to `IStream` and remains owned.
                unsafe { GlobalFree(self.handle.as_ptr()) };
            }
        }

        pub(super) fn co_initialize() -> Result<(), HRESULT> {
            // SAFETY: `CoInitialize(null_mut())` initializes COM on the current thread.
            let hr = unsafe { CoInitialize(ptr::null_mut()) };
            check_hr(hr, "CoInitialize")
        }

        pub(super) fn open_file_stream(filename: &CStr) -> Result<ComPtr<IStream>, HRESULT> {
            let mut raw = ptr::null_mut();
            // SAFETY: `filename.as_ptr()` is a valid NUL-terminated C string and
            // `raw` is a valid writable `*mut *mut IStream`.
            let hr = unsafe { SHCreateStreamOnFileA(filename.as_ptr(), STGM_READ, &mut raw) };
            // SAFETY: `SHCreateStreamOnFileA` populates `raw` with an owned `IStream`.
            unsafe { ComPtr::from_out_param_logged("SHCreateStreamOnFileA", hr, raw) }
        }

        pub(super) fn create_stream_from_bytes(bytes: &[u8]) -> Result<ComPtr<IStream>, HRESULT> {
            HGlobalGuard::from_bytes(bytes)?.into_stream()
        }

        pub(super) fn check_size_arguments_overflow(stride: u64, height: usize) -> bool {
            // SAFETY: `ImgIoUtilCheckSizeArgumentsOverflow` is a pure integer-math
            // function with no pointer dereferences or side effects.
            unsafe { ImgIoUtilCheckSizeArgumentsOverflow(stride, height) != 0 }
        }

        /// Frees the sample buffers owned by `pic` and resets their pointers.
        ///
        /// # Safety
        ///
        /// `pic.memory_` and `pic.memory_argb_` must be null or exclusively owned
        /// allocations from `WebPSafeMalloc`.
        pub(super) unsafe fn free_picture(pic: &mut WebPPicture) {
            // SAFETY: `pic` is an exclusively borrowed, initialized `WebPPicture`
            // whose `memory_` and `memory_argb_` satisfy `WebPPictureFree`'s contract.
            unsafe { WebPPictureFree(pic) };
        }

        /// Frees all payload buffers in `metadata` and resets them to empty.
        ///
        /// # Safety
        ///
        /// Every payload in `metadata` must satisfy [`Metadata::free`]'s `# Safety`
        /// contract.
        pub(super) unsafe fn free_metadata(metadata: &mut Metadata) {
            // SAFETY: Caller guarantees `metadata` payloads satisfy `Metadata::free`.
            unsafe { metadata.free() };
        }
    }

    use com_ffi::{
        check_size_arguments_overflow, co_initialize, create_stream_from_bytes, free_metadata,
        free_picture, open_file_stream, ComPtr,
    };

    // -------------------------------------------------------------------------
    // Safe WIC decoding & metadata logic

    #[derive(Copy, Clone)]
    enum PixelFormatImport {
        Bgra,
        Rgba,
        Bgr,
        Rgb,
    }

    struct FormatImporter {
        pixel_format: &'static GUID,
        bytes_per_pixel: u32,
        import: PixelFormatImport,
    }

    impl FormatImporter {
        fn import_into(&self, pic: &mut WebPPicture, pixels: &[u8], stride: c_int) -> bool {
            let ptr = pixels.as_ptr();
            let ok = match self.import {
                PixelFormatImport::Bgra => WebPPictureImportBGRA(pic, ptr, stride),
                PixelFormatImport::Rgba => WebPPictureImportRGBA(pic, ptr, stride),
                PixelFormatImport::Bgr => WebPPictureImportBGR(pic, ptr, stride),
                PixelFormatImport::Rgb => WebPPictureImportRGB(pic, ptr, stride),
            };
            ok != 0
        }
    }

    const ALPHA_FORMAT_IMPORTERS: [FormatImporter; 2] = [
        FormatImporter {
            pixel_format: &GUID_WICPixelFormat32bppBGRA_,
            bytes_per_pixel: 4,
            import: PixelFormatImport::Bgra,
        },
        FormatImporter {
            pixel_format: &GUID_WICPixelFormat32bppRGBA_,
            bytes_per_pixel: 4,
            import: PixelFormatImport::Rgba,
        },
    ];

    const NON_ALPHA_FORMAT_IMPORTERS: [FormatImporter; 2] = [
        FormatImporter {
            pixel_format: &GUID_WICPixelFormat24bppBGR_,
            bytes_per_pixel: 3,
            import: PixelFormatImport::Bgr,
        },
        FormatImporter {
            pixel_format: &GUID_WICPixelFormat24bppRGB_,
            bytes_per_pixel: 3,
            import: PixelFormatImport::Rgb,
        },
    ];

    const ALPHA_CONTAINERS: [GUID; 4] = [
        GUID_ContainerFormatBmp,
        GUID_ContainerFormatPng,
        GUID_ContainerFormatTiff,
        GUID_ContainerFormatWebp_,
    ];

    fn read_stdin_bytes() -> Result<Vec<u8>, HRESULT> {
        let mut data = Vec::new();
        if std::io::stdin().read_to_end(&mut data).is_err() {
            eprintln!("Could not read from stdin");
            return Err(E_FAIL);
        }
        Ok(data)
    }

    fn open_input_stream(filename: &CStr) -> Result<ComPtr<IStream>, HRESULT> {
        let res = if filename == c"-" {
            read_stdin_bytes().and_then(|bytes| create_stream_from_bytes(&bytes))
        } else {
            open_file_stream(filename)
        };
        res.inspect_err(|&hr| {
            eprintln!(
                "Error opening input file {} ({:08x})",
                filename.to_string_lossy(),
                hr as u32
            );
        })
    }

    // -------------------------------------------------------------------------
    // Metadata processing

    /// Stores the first non-zero sized color profile from `frame` in `iccp`.
    fn extract_iccp(
        factory: &ComPtr<IWICImagingFactory>,
        frame: &ComPtr<IWICBitmapFrameDecode>,
        iccp: &mut MetadataPayload,
    ) -> Result<(), HRESULT> {
        let count = match frame.get_color_context_count() {
            Ok(0) | Err(WINCODEC_ERR_UNSUPPORTEDOPERATION) => return Ok(()),
            Ok(count) => count,
            Err(hr) => return Err(hr),
        };

        let count_usize = usize::try_from(count).map_err(|_| E_OUTOFMEMORY)?;
        let mut contexts = Vec::new();
        contexts.try_reserve_exact(count_usize).map_err(|_| E_OUTOFMEMORY)?;
        for _ in 0..count_usize {
            contexts.push(factory.create_color_context()?);
        }

        let actual_count = frame.get_color_contexts(&contexts)?;
        for ctx in contexts.iter().take(actual_count) {
            if ctx.get_type()? != WICColorContextProfile {
                continue;
            }
            let expected_size = ctx.get_profile_byte_count()?;
            if expected_size == 0 {
                continue;
            }
            let expected_usize = usize::try_from(expected_size).map_err(|_| E_OUTOFMEMORY)?;
            let mut buf = Vec::new();
            buf.try_reserve_exact(expected_usize).map_err(|_| E_OUTOFMEMORY)?;
            buf.resize(expected_usize, 0);

            let actual_size = ctx.read_profile_bytes(&mut buf)?;
            if actual_size != expected_size {
                eprintln!(
                    "Warning! ICC profile size ({}) != expected ({})",
                    actual_size, expected_size
                );
                let actual_usize = usize::try_from(actual_size).unwrap_or(buf.len());
                buf.truncate(actual_usize);
            }
            if !buf.is_empty() && !iccp.copy_from(&buf) {
                return Err(E_OUTOFMEMORY);
            }
            break;
        }
        Ok(())
    }

    /// Extracts supported metadata from `frame` into `metadata`.
    ///
    /// # Safety
    ///
    /// `metadata`'s payloads must satisfy [`Metadata::free`]'s `# Safety` contract
    /// in case extraction fails and clears `metadata`.
    #[allow(unsafe_code)]
    unsafe fn extract_metadata(
        factory: &ComPtr<IWICImagingFactory>,
        frame: &ComPtr<IWICBitmapFrameDecode>,
        metadata: &mut Metadata,
    ) -> Result<(), HRESULT> {
        // TODO(jzern): add XMP/EXIF extraction.
        let res = extract_iccp(factory, frame, &mut metadata.iccp);
        if res.is_err() {
            // SAFETY: Caller guarantees `metadata` payloads satisfy `Metadata::free`.
            unsafe { free_metadata(metadata) };
        }
        res
    }

    // -------------------------------------------------------------------------

    #[allow(non_upper_case_globals)]
    fn has_palette(pixel_format: GUID) -> bool {
        matches!(
            pixel_format,
            GUID_WICPixelFormat1bppIndexed
                | GUID_WICPixelFormat2bppIndexed
                | GUID_WICPixelFormat4bppIndexed
                | GUID_WICPixelFormat8bppIndexed
        )
    }

    fn palette_has_alpha(
        factory: &ComPtr<IWICImagingFactory>,
        copy_palette: impl FnOnce(&ComPtr<IWICPalette>) -> Result<(), HRESULT>,
    ) -> bool {
        let Ok(palette) = factory.create_palette() else {
            return false;
        };
        if copy_palette(&palette).is_err() {
            return false;
        }
        palette.has_alpha().unwrap_or(false)
    }

    #[allow(non_upper_case_globals)]
    fn has_alpha(
        factory: &ComPtr<IWICImagingFactory>,
        decoder: &ComPtr<IWICBitmapDecoder>,
        frame: &ComPtr<IWICBitmapFrameDecode>,
        pixel_format: GUID,
    ) -> bool {
        if has_palette(pixel_format) {
            // A palette may exist at the frame or container level,
            // check IWICPalette::HasAlpha() for both if present.
            palette_has_alpha(factory, |p| frame.copy_palette(p))
                || palette_has_alpha(factory, |p| decoder.copy_palette(p))
        } else {
            matches!(
                pixel_format,
                GUID_WICPixelFormat32bppRGBA_
                    | GUID_WICPixelFormat32bppBGRA_
                    | GUID_WICPixelFormat64bppRGBA_
                    | GUID_WICPixelFormat64bppBGRA_
            )
        }
    }

    /// Reads an image from `filename` into `pic` using WIC.
    ///
    /// # Safety
    ///
    /// - `pic.memory_` and `pic.memory_argb_` must be null or exclusively owned
    ///   allocations from `WebPSafeMalloc`.
    /// - If `metadata` is `Some`, its payloads must satisfy [`Metadata::free`]'s
    ///   `# Safety` contract.
    #[allow(unsafe_code)]
    pub(super) unsafe fn read_picture_with_wic(
        filename: &CStr,
        pic: &mut WebPPicture,
        keep_alpha: bool,
        metadata: Option<&mut Metadata>,
    ) -> Result<(), HRESULT> {
        let stream: ComPtr<IStream>;
        co_initialize()?;
        let factory = ComPtr::<IWICImagingFactory>::co_create().inspect_err(|&hr| {
            if hr == REGDB_E_CLASSNOTREG {
                eprintln!(
                    "Couldn't access Windows Imaging Component (are you running \
                     Windows XP SP3 or newer?). Most formats not available. \
                     Use -s for the available YUV input."
                );
            }
        })?;

        // Prepare for image decoding.
        stream = open_input_stream(filename)?;
        let decoder = factory.create_decoder_from_stream(&stream)?;
        let frame_count = decoder.get_frame_count()?;
        if frame_count == 0 {
            eprintln!("No frame found in input file.");
            return Err(E_FAIL);
        }
        if frame_count > 1 {
            // WIC will be tried before native WebP decoding so avoid duplicating the
            // error message.
            return Err(E_FAIL);
        }

        let frame = decoder.get_frame(0)?;
        let src_pixel_format = frame.get_pixel_format()?;
        let src_container_format = decoder.get_container_format()?;
        let has_alpha = keep_alpha
            && ALPHA_CONTAINERS.contains(&src_container_format)
            && has_alpha(&factory, &decoder, &frame, src_pixel_format);

        // Prepare for pixel format conversion (if necessary).
        let converter = factory.create_format_converter()?;
        let importers =
            if has_alpha { &ALPHA_FORMAT_IMPORTERS } else { &NON_ALPHA_FORMAT_IMPORTERS };
        let importer = importers
            .iter()
            .find(|imp| converter.can_convert(&src_pixel_format, imp.pixel_format).unwrap_or(false))
            .ok_or(E_FAIL)?;

        converter.initialize(&frame, importer.pixel_format)?;

        // Decode.
        let (width, height) = converter.get_size()?;
        let stride = i64::from(importer.bytes_per_pixel) * i64::from(width);
        let stride_cint = c_int::try_from(stride).map_err(|_| E_FAIL)?;
        let stride_u32 = u32::try_from(stride_cint).map_err(|_| E_FAIL)?;
        let stride_u64 = u64::try_from(stride_cint).map_err(|_| E_FAIL)?;
        let height_usize = usize::try_from(height).map_err(|_| E_FAIL)?;
        if !check_size_arguments_overflow(stride_u64, height_usize) {
            return Err(E_FAIL);
        }
        let buf_size_u32 = stride_u32.checked_mul(height).ok_or(E_FAIL)?;
        let buf_size = usize::try_from(buf_size_u32).map_err(|_| E_FAIL)?;
        let mut rgb = Vec::new();
        rgb.try_reserve_exact(buf_size).map_err(|_| E_OUTOFMEMORY)?;
        rgb.resize(buf_size, 0);
        converter.copy_pixels(stride_u32, &mut rgb)?;

        // WebP conversion.
        pic.width = c_int::try_from(width).map_err(|_| E_FAIL)?;
        pic.height = c_int::try_from(height).map_err(|_| E_FAIL)?;
        pic.use_argb = 1; // For WIC, we always force to argb
        if !importer.import_into(pic, &rgb, stride_cint) {
            return Err(E_FAIL);
        }

        if let Some(meta) = metadata {
            // SAFETY: Caller guarantees `meta` payloads satisfy `Metadata::free`.
            if let Err(hr) = unsafe { extract_metadata(&factory, &frame, meta) } {
                eprintln!("Error extracting image metadata using WIC!");
                // SAFETY: `pic` satisfies `read_picture_with_wic`'s `# Safety` contract
                // and `importer.import_into` populated buffers via `WebPPictureImport*`.
                unsafe { free_picture(pic) };
                return Err(hr);
            }
        }
        Ok(())
    }
}

/// Reads an image from `filename`, returning the decoded output in `pic`.
/// If `keep_alpha` is non-zero and the image has an alpha channel, the output is
/// RGBA; otherwise it is RGB. `pic->use_argb` is always forced to `1`.
/// Returns `1` on success and `0` on failure.
///
/// # Safety
///
/// - If `filename` is non-null, it must point to a valid NUL-terminated C string
///   within a single live allocation of size at most `isize::MAX` bytes, remain
///   immutable for the duration of this call, and must not overlap `pic` or
///   `metadata`.
/// - If `pic` is non-null, it must be properly aligned, initialized, valid for
///   exclusive reads and writes for the duration of this call, and have
///   `pic.memory_` and `pic.memory_argb_` set to null or exclusively owned
///   allocations from `WebPSafeMalloc`.
/// - If `metadata` is non-null, it must be properly aligned, initialized, valid
///   for exclusive reads and writes for the duration of this call, must not
///   alias `pic`, and must have every payload (`exif`, `iccp`, `xmp`) satisfy
///   [`Metadata::free`]'s `# Safety` contract.
#[cfg(feature = "have_wincodec")]
#[allow(non_snake_case, unsafe_code)]
// SAFETY: Declared in imageio/wicdec.h; `prefix!` ensures the exported symbol
// name is globally unique under `capi_prefix` and matches the C ABI signature.
#[unsafe(export_name = prefix!(ReadPictureWithWIC))]
pub unsafe extern "C" fn ReadPictureWithWIC(
    filename: *const c_char,
    pic: *mut WebPPicture,
    keep_alpha: c_int,
    metadata: *mut Metadata,
) -> c_int {
    if filename.is_null() || pic.is_null() || !pic.is_aligned() {
        return 0;
    }
    if !metadata.is_null() && !metadata.is_aligned() {
        return 0;
    }
    // SAFETY: `filename` is non-null (checked above), and by this function's
    // `# Safety` contract points to a valid NUL-terminated C string immutable
    // for the duration of this call.
    let filename_cstr = unsafe { std::ffi::CStr::from_ptr(filename) };
    // SAFETY: `pic` is non-null and aligned (checked above), and by `# Safety`
    // contract is initialized and exclusively accessible for this call.
    let pic_ref = unsafe { &mut *pic };
    let metadata_opt = if metadata.is_null() {
        None
    } else {
        // SAFETY: `metadata` is non-null, aligned (checked above), disjoint from
        // `pic`, and by `# Safety` contract is initialized and exclusively
        // accessible for this call.
        Some(unsafe { &mut *metadata })
    };
    // SAFETY: Any `Some(meta)` originates from an initialized `Metadata` satisfying
    // `Metadata::free`'s `# Safety` contract per `ReadPictureWithWIC`'s contract.
    let res = unsafe {
        wic::read_picture_with_wic(filename_cstr, pic_ref, keep_alpha != 0, metadata_opt)
    };
    c_int::from(res.is_ok())
}

/// Reads an image from `filename`, returning the decoded output in `pic`.
/// If `keep_alpha` is non-zero and the image has an alpha channel, the output is
/// RGBA; otherwise it is RGB. `pic->use_argb` is always forced to `1`.
/// Returns `0` when WIC support is not compiled in.
///
/// # Safety
///
/// Matches the C ABI signature in `imageio/wicdec.h`; all arguments are ignored.
#[cfg(not(feature = "have_wincodec"))]
#[allow(non_snake_case, unsafe_code)]
// SAFETY: Declared in imageio/wicdec.h; `prefix!` ensures the exported symbol
// name is globally unique under `capi_prefix` and matches the C ABI signature.
#[unsafe(export_name = prefix!(ReadPictureWithWIC))]
pub unsafe extern "C" fn ReadPictureWithWIC(
    _filename: *const c_char,
    _pic: *mut WebPPicture,
    _keep_alpha: c_int,
    _metadata: *mut Metadata,
) -> c_int {
    eprintln!(
        "Windows Imaging Component (WIC) support not compiled. Visual Studio and mingw-w64 \
         builds support WIC. Make sure wincodec.h detection is working correctly if using \
         autoconf and HAVE_WINCODEC_H is defined before building."
    );
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::ptr::{null, null_mut};
    use webp_rs::webp::encode::{webp_picture_init, WebPPictureFree};

    #[gtest]
    #[allow(unsafe_code)]
    fn test_read_picture_with_wic_null() {
        // SAFETY: Null pointers are rejected safely by `ReadPictureWithWIC`.
        expect_eq!(unsafe { ReadPictureWithWIC(null(), null_mut(), 0, null_mut()) }, 0);

        let mut pic = WebPPicture::default();
        expect_eq!(webp_picture_init(&mut pic), 1);
        // SAFETY: Null `filename` is rejected safely without reading `pic`.
        expect_eq!(unsafe { ReadPictureWithWIC(null(), &mut pic, 1, null_mut()) }, 0);

        let filename = c"nonexistent.png";
        // SAFETY: Null `pic` is rejected safely; `filename` is a static C string.
        expect_eq!(unsafe { ReadPictureWithWIC(filename.as_ptr(), null_mut(), 1, null_mut()) }, 0);
        // SAFETY: `pic` was initialized by `webp_picture_init`.
        unsafe { WebPPictureFree(&mut pic) };
    }

    #[gtest]
    #[allow(unsafe_code)]
    fn test_read_picture_with_wic_dummy_file() {
        let mut pic = WebPPicture::default();
        expect_eq!(webp_picture_init(&mut pic), 1);
        let filename = c"nonexistent.png";
        // SAFETY: `filename` is a static NUL-terminated string and `pic` is initialized.
        let ret = unsafe { ReadPictureWithWIC(filename.as_ptr(), &mut pic, 1, null_mut()) };
        // On non-Windows or missing file, ReadPictureWithWIC returns 0.
        expect_eq!(ret, 0);
        // SAFETY: `pic` was initialized by `webp_picture_init`.
        unsafe { WebPPictureFree(&mut pic) };
    }
}
