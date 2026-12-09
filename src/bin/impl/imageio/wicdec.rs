// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Windows Imaging Component (WIC) decode.

use libc::{c_char, c_int, c_void};

use crate::example_format_decode::imageio_util::{ImgIoUtilCheckSizeArgumentsOverflow, ImgIoUtilReadFile};
use crate::example_format_decode::metadata::{Metadata, MetadataPayload};
#[cfg(feature = "have_wincodec")]
use webp_rs::enc::{WebPPictureImportBGR, WebPPictureImportBGRA};
#[cfg(not(feature = "have_wincodec"))]
use webp_rs::webp::encode::WebPPicture;
#[cfg(feature = "have_wincodec")]
use webp_rs::webp::encode::{
    WebPPicture, WebPPictureFree, WebPPictureImportRGB, WebPPictureImportRGBA,
};

#[cfg(feature = "have_wincodec")]
use crate::example_format_decode::wic_ffi::*;
#[cfg(feature = "have_wincodec")]
use std::mem;
#[cfg(feature = "have_wincodec")]
use std::ptr;

#[cfg(feature = "have_wincodec")]
macro_rules! ifs {
    ($hr:expr, $func:expr) => {
        if $hr >= 0 {
            $hr = $func;
            if $hr < 0 {
                eprintln!("{} failed {:08x}", stringify!($func), $hr as u32);
            }
        }
    };
}

#[cfg(feature = "have_wincodec")]
unsafe fn OpenInputStream(filename: *const c_char, stream: *mut *mut IStream) -> HRESULT {
    let mut hr = S_OK;
    if unsafe { libc::strcmp(filename, c"-".as_ptr()) } == 0 {
        let mut data: *const u8 = ptr::null();
        let mut data_size: usize = 0;
        let ok = unsafe { ImgIoUtilReadFile(filename, &mut data, &mut data_size) };
        if ok != 0 {
            let image = unsafe { GlobalAlloc(GMEM_MOVEABLE, data_size) };
            if !image.is_null() {
                let image_mem = unsafe { GlobalLock(image) };
                if !image_mem.is_null() {
                    unsafe {
                        ptr::copy_nonoverlapping(data, image_mem as *mut u8, data_size);
                        GlobalUnlock(image);
                    }
                    ifs!(hr, unsafe { CreateStreamOnHGlobal(image, TRUE, stream) });
                    if hr < 0 {
                        unsafe { GlobalFree(image) };
                    }
                } else {
                    unsafe { GlobalFree(image) };
                    hr = E_FAIL;
                }
            } else {
                hr = E_OUTOFMEMORY;
            }
            unsafe { libc::free(data as *mut c_void) };
        } else {
            hr = E_FAIL;
        }
    } else {
        ifs!(hr, unsafe { SHCreateStreamOnFileA(filename, STGM_READ, stream) });
    }

    if hr < 0 {
        let filename_str = unsafe { std::ffi::CStr::from_ptr(filename).to_string_lossy() };
        eprintln!("Error opening input file {} ({:08x})", filename_str, hr as u32);
    }
    hr
}

// -----------------------------------------------------------------------------
// Metadata processing

/// Stores the first non-zero sized color profile from 'frame' to 'iccp'.
/// Returns an HRESULT to indicate success or failure. The caller is responsible
/// for freeing 'iccp->bytes' in either case.
#[cfg(feature = "have_wincodec")]
unsafe fn ExtractICCP(
    factory: *mut IWICImagingFactory,
    frame: *mut IWICBitmapFrameDecode,
    iccp: *mut MetadataPayload,
) -> HRESULT {
    let mut hr = S_OK;
    let mut count: u32 = 0;

    ifs!(hr, unsafe {
        ((*(*frame).lpVtbl).GetColorContexts)(frame, 0, ptr::null_mut(), &mut count)
    });
    if hr < 0 || count == 0 {
        // Treat unsupported operation as a non-fatal error. See crbug.com/webp/506.
        return if hr == WINCODEC_ERR_UNSUPPORTEDOPERATION { S_OK } else { hr };
    }

    let color_contexts = unsafe {
        libc::calloc(count as usize, mem::size_of::<*mut IWICColorContext>())
            as *mut *mut IWICColorContext
    };
    if color_contexts.is_null() {
        return E_OUTOFMEMORY;
    }

    let mut i: u32 = 0;
    while hr >= 0 && i < count {
        ifs!(hr, unsafe {
            ((*(*factory).lpVtbl).CreateColorContext)(factory, color_contexts.add(i as usize))
        });
        i += 1;
    }

    if hr >= 0 {
        let mut num_color_contexts: u32 = 0;
        ifs!(hr, unsafe {
            ((*(*frame).lpVtbl).GetColorContexts)(
                frame,
                count,
                color_contexts,
                &mut num_color_contexts,
            )
        });
        debug_assert!(hr < 0 || num_color_contexts <= count);
        let mut i: u32 = 0;
        while hr >= 0 && i < num_color_contexts {
            let ctx = unsafe { *color_contexts.add(i as usize) };
            let mut type_: WICColorContextType = 0;
            ifs!(hr, unsafe { ((*(*ctx).lpVtbl).GetType)(ctx, &mut type_) });
            if hr >= 0 && type_ == WICColorContextProfile {
                let mut size: u32 = 0;
                ifs!(hr, unsafe {
                    ((*(*ctx).lpVtbl).GetProfileBytes)(ctx, 0, ptr::null_mut(), &mut size)
                });
                if hr >= 0 && size > 0 {
                    unsafe {
                        (*iccp).bytes = libc::malloc(size as usize) as *mut u8;
                        if (*iccp).bytes.is_null() {
                            hr = E_OUTOFMEMORY;
                            break;
                        }
                        (*iccp).size = size as usize;
                    }
                    ifs!(hr, unsafe {
                        ((*(*ctx).lpVtbl).GetProfileBytes)(
                            ctx,
                            (*iccp).size as u32,
                            (*iccp).bytes,
                            &mut size,
                        )
                    });
                    if hr >= 0 && size as usize != unsafe { (*iccp).size } {
                        eprintln!(
                            "Warning! ICC profile size ({}) != expected ({})",
                            size,
                            unsafe { (*iccp).size } as u32
                        );
                        unsafe { (*iccp).size = size as usize };
                    }
                    break;
                }
            }
            i += 1;
        }
    }

    for i in 0..count {
        let ctx = unsafe { *color_contexts.add(i as usize) };
        if !ctx.is_null() {
            unsafe { ((*(*ctx).lpVtbl.cast::<IUnknownVtbl>()).Release)(ctx.cast()) };
        }
    }
    unsafe { libc::free(color_contexts.cast()) };
    hr
}

#[cfg(feature = "have_wincodec")]
unsafe fn ExtractMetadata(
    factory: *mut IWICImagingFactory,
    frame: *mut IWICBitmapFrameDecode,
    metadata: *mut Metadata,
) -> HRESULT {
    // TODO(jzern): add XMP/EXIF extraction.
    let hr = unsafe { ExtractICCP(factory, frame, &mut (*metadata).iccp) };
    if hr < 0 {
        // SAFETY: `metadata` is non-null (checked in `ReadPictureWithWIC`) and by
        // `ExtractMetadata` / `ReadPictureWithWIC`'s caller contract is properly
        // aligned, initialized, and exclusively accessible, with every payload
        // (`iccp` from `ExtractICCP` or entry, and untouched `exif`/`xmp`)
        // satisfying `Metadata::free`'s `# Safety` contract.
        unsafe { (*metadata).free() };
    }
    hr
}

// -----------------------------------------------------------------------------

#[cfg(feature = "have_wincodec")]
fn HasPalette(pixel_format: GUID) -> bool {
    pixel_format == GUID_WICPixelFormat1bppIndexed
        || pixel_format == GUID_WICPixelFormat2bppIndexed
        || pixel_format == GUID_WICPixelFormat4bppIndexed
        || pixel_format == GUID_WICPixelFormat8bppIndexed
}

#[cfg(feature = "have_wincodec")]
unsafe fn HasAlpha(
    factory: *mut IWICImagingFactory,
    decoder: *mut IWICBitmapDecoder,
    frame: *mut IWICBitmapFrameDecode,
    pixel_format: GUID,
) -> bool {
    if HasPalette(pixel_format) {
        let mut frame_palette: *mut IWICPalette = ptr::null_mut();
        let mut global_palette: *mut IWICPalette = ptr::null_mut();
        let mut frame_palette_has_alpha: BOOL = FALSE;
        let mut global_palette_has_alpha: BOOL = FALSE;

        // A palette may exist at the frame or container level,
        // check IWICPalette::HasAlpha() for both if present.
        if unsafe { ((*(*factory).lpVtbl).CreatePalette)(factory, &mut frame_palette) } >= 0
            && unsafe {
                ((*(*frame).lpVtbl.cast::<IWICBitmapSourceVtbl>()).CopyPalette)(
                    frame.cast(),
                    frame_palette,
                )
            } >= 0
        {
            unsafe {
                ((*(*frame_palette).lpVtbl).HasAlpha)(frame_palette, &mut frame_palette_has_alpha)
            };
        }
        if unsafe { ((*(*factory).lpVtbl).CreatePalette)(factory, &mut global_palette) } >= 0
            && unsafe { ((*(*decoder).lpVtbl).CopyPalette)(decoder, global_palette) } >= 0
        {
            unsafe {
                ((*(*global_palette).lpVtbl).HasAlpha)(
                    global_palette,
                    &mut global_palette_has_alpha,
                )
            };
        }
        let has_alpha = frame_palette_has_alpha != 0 || global_palette_has_alpha != 0;

        if !frame_palette.is_null() {
            unsafe {
                ((*(*frame_palette).lpVtbl.cast::<IUnknownVtbl>()).Release)(frame_palette.cast())
            };
        }
        if !global_palette.is_null() {
            unsafe {
                ((*(*global_palette).lpVtbl.cast::<IUnknownVtbl>()).Release)(global_palette.cast())
            };
        }
        has_alpha
    } else {
        pixel_format == GUID_WICPixelFormat32bppRGBA_
            || pixel_format == GUID_WICPixelFormat32bppBGRA_
            || pixel_format == GUID_WICPixelFormat64bppRGBA_
            || pixel_format == GUID_WICPixelFormat64bppBGRA_
    }
}

/// Reads an image from 'filename', returning the decoded output in 'pic'.
/// If 'keep_alpha' is true and the image has an alpha channel, the output is
/// RGBA otherwise it will be RGB. pic->use_argb is always forced to true.
/// Returns true on success.
#[cfg(feature = "have_wincodec")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ReadPictureWithWIC(
    filename: *const c_char,
    pic: *mut WebPPicture,
    keep_alpha: c_int,
    metadata: *mut Metadata,
) -> c_int {
    // From Microsoft SDK 6.0a -- ks.h
    // Define a local copy to avoid link errors under mingw.
    const ALPHA_FORMAT_IMPORTERS: [WICFormatImporter; 2] = [
        WICFormatImporter {
            pixel_format: &GUID_WICPixelFormat32bppBGRA_,
            bytes_per_pixel: 4,
            import: Some(WebPPictureImportBGRA),
        },
        WICFormatImporter {
            pixel_format: &GUID_WICPixelFormat32bppRGBA_,
            bytes_per_pixel: 4,
            import: Some(WebPPictureImportRGBA),
        },
    ];
    const NON_ALPHA_FORMAT_IMPORTERS: [WICFormatImporter; 2] = [
        WICFormatImporter {
            pixel_format: &GUID_WICPixelFormat24bppBGR_,
            bytes_per_pixel: 3,
            import: Some(WebPPictureImportBGR),
        },
        WICFormatImporter {
            pixel_format: &GUID_WICPixelFormat24bppRGB_,
            bytes_per_pixel: 3,
            import: Some(WebPPictureImportRGB),
        },
    ];
    let mut hr = S_OK;
    let mut frame: *mut IWICBitmapFrameDecode = ptr::null_mut();
    let mut converter: *mut IWICFormatConverter = ptr::null_mut();
    let mut factory: *mut IWICImagingFactory = ptr::null_mut();
    let mut decoder: *mut IWICBitmapDecoder = ptr::null_mut();
    let mut stream: *mut IStream = ptr::null_mut();
    let mut frame_count: u32 = 0;
    let mut width: u32 = 0;
    let mut height: u32 = 0;
    let mut rgb: *mut u8 = ptr::null_mut();
    let mut src_pixel_format: WICPixelFormatGUID = GUID_WICPixelFormatUndefined;
    let mut src_container_format: GUID = GUID_NULL_;
    const ALPHA_CONTAINERS: [&GUID; 4] = [
        &GUID_ContainerFormatBmp,
        &GUID_ContainerFormatPng,
        &GUID_ContainerFormatTiff,
        &GUID_ContainerFormatWebp_,
    ];
    let mut has_alpha = false;

    if filename.is_null() || pic.is_null() {
        return 0;
    }

    ifs!(hr, unsafe { CoInitialize(ptr::null_mut()) });
    ifs!(hr, unsafe {
        CoCreateInstance(
            &CLSID_WICImagingFactory,
            ptr::null_mut(),
            CLSCTX_INPROC_SERVER,
            &IID_IWICImagingFactory,
            &mut factory as *mut *mut IWICImagingFactory as *mut *mut c_void,
        )
    });
    if hr == REGDB_E_CLASSNOTREG {
        eprintln!(
            "Couldn't access Windows Imaging Component (are you running \
             Windows XP SP3 or newer?). Most formats not available. \
             Use -s for the available YUV input."
        );
    }
    // Prepare for image decoding.
    ifs!(hr, unsafe { OpenInputStream(filename, &mut stream) });
    ifs!(hr, unsafe {
        ((*(*factory).lpVtbl).CreateDecoderFromStream)(
            factory,
            stream,
            ptr::null(),
            WICDecodeMetadataCacheOnDemand,
            &mut decoder,
        )
    });
    ifs!(hr, unsafe { ((*(*decoder).lpVtbl).GetFrameCount)(decoder, &mut frame_count) });
    if hr >= 0 {
        if frame_count == 0 {
            eprintln!("No frame found in input file.");
            hr = E_FAIL;
        } else if frame_count > 1 {
            // WIC will be tried before native WebP decoding so avoid duplicating the
            // error message.
            hr = E_FAIL;
        }
    }
    ifs!(hr, unsafe { ((*(*decoder).lpVtbl).GetFrame)(decoder, 0, &mut frame) });
    ifs!(hr, unsafe {
        ((*(*frame).lpVtbl.cast::<IWICBitmapSourceVtbl>()).GetPixelFormat)(
            frame.cast(),
            &mut src_pixel_format,
        )
    });
    ifs!(hr, unsafe {
        ((*(*decoder).lpVtbl).GetContainerFormat)(decoder, &mut src_container_format)
    });

    if hr >= 0 && keep_alpha != 0 {
        for guid in &ALPHA_CONTAINERS {
            if src_container_format == **guid {
                has_alpha = unsafe { HasAlpha(factory, decoder, frame, src_pixel_format) };
                break;
            }
        }
    }

    // Prepare for pixel format conversion (if necessary).
    ifs!(hr, unsafe { ((*(*factory).lpVtbl).CreateFormatConverter)(factory, &mut converter) });

    let importers =
        if has_alpha { &ALPHA_FORMAT_IMPORTERS[..] } else { &NON_ALPHA_FORMAT_IMPORTERS[..] };

    let mut selected_importer: Option<&WICFormatImporter> = None;
    for imp in importers {
        if imp.import.is_none() {
            break;
        }
        if hr == S_OK {
            let mut can_convert: BOOL = FALSE;
            let cchr = unsafe {
                ((*(*converter).lpVtbl).CanConvert)(
                    converter,
                    &src_pixel_format,
                    imp.pixel_format,
                    &mut can_convert,
                )
            };
            if cchr >= 0 && can_convert != 0 {
                selected_importer = Some(imp);
                break;
            }
        }
    }
    if selected_importer.is_none() {
        hr = E_FAIL;
    }

    let stride: i64;
    if let Some(imp) = selected_importer {
        ifs!(hr, unsafe {
            ((*(*converter).lpVtbl).Initialize)(
                converter,
                frame.cast(),
                imp.pixel_format,
                WICBitmapDitherTypeNone,
                ptr::null_mut(),
                0.0,
                WICBitmapPaletteTypeCustom,
            )
        });

        // Decode.
        ifs!(hr, unsafe {
            ((*(*converter).lpVtbl.cast::<IWICBitmapSourceVtbl>()).GetSize)(
                converter.cast(),
                &mut width,
                &mut height,
            )
        });
        stride = imp.bytes_per_pixel as i64 * width as i64 * mem::size_of::<u8>() as i64;
        if stride != stride as c_int as i64
            || unsafe { ImgIoUtilCheckSizeArgumentsOverflow(stride as u64, height as usize) } == 0
        {
            hr = E_FAIL;
        }

        if hr >= 0 {
            rgb = unsafe { libc::malloc(stride as usize * height as usize) as *mut u8 };
            if rgb.is_null() {
                hr = E_OUTOFMEMORY;
            }
        }
        ifs!(hr, unsafe {
            ((*(*converter).lpVtbl.cast::<IWICBitmapSourceVtbl>()).CopyPixels)(
                converter.cast(),
                ptr::null(),
                stride as u32,
                stride as u32 * height,
                rgb,
            )
        });

        // WebP conversion.
        if hr >= 0 {
            unsafe {
                (*pic).width = width as c_int;
                (*pic).height = height as c_int;
                (*pic).use_argb = 1; // For WIC, we always force to argb
            }
            let import_fn = imp.import.unwrap();
            let ok = unsafe { import_fn(pic, rgb, stride as c_int) };
            if ok == 0 {
                hr = E_FAIL;
            }
        }
        if hr >= 0 && !metadata.is_null() {
            hr = unsafe { ExtractMetadata(factory, frame, metadata) };
            if hr < 0 {
                eprintln!("Error extracting image metadata using WIC!");
                unsafe { WebPPictureFree(pic) };
            }
        }
    }

    // Cleanup.
    if !converter.is_null() {
        unsafe { ((*(*converter).lpVtbl.cast::<IUnknownVtbl>()).Release)(converter.cast()) };
    }
    if !frame.is_null() {
        unsafe { ((*(*frame).lpVtbl.cast::<IUnknownVtbl>()).Release)(frame.cast()) };
    }
    if !decoder.is_null() {
        unsafe { ((*(*decoder).lpVtbl.cast::<IUnknownVtbl>()).Release)(decoder.cast()) };
    }
    if !factory.is_null() {
        unsafe { ((*(*factory).lpVtbl.cast::<IUnknownVtbl>()).Release)(factory.cast()) };
    }
    if !stream.is_null() {
        unsafe { ((*(*stream).lpVtbl.cast::<IUnknownVtbl>()).Release)(stream.cast()) };
    }
    if !rgb.is_null() {
        unsafe { libc::free(rgb.cast()) };
    }

    if hr >= 0 {
        1
    } else {
        0
    }
}

/// Reads an image from 'filename', returning the decoded output in 'pic'.
/// If 'keep_alpha' is true and the image has an alpha channel, the output is
/// RGBA otherwise it will be RGB. pic->use_argb is always forced to true.
/// Returns true on success.
#[cfg(not(feature = "have_wincodec"))]
#[unsafe(no_mangle)]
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
    fn test_read_picture_with_wic_null() {
        let ret = unsafe { ReadPictureWithWIC(null(), null_mut(), 0, null_mut()) };
        expect_eq!(ret, 0);
    }

    #[gtest]
    fn test_read_picture_with_wic_dummy_file() {
        let mut pic = unsafe { std::mem::zeroed::<WebPPicture>() };
        expect_eq!(webp_picture_init(&mut pic), 1);
        let filename = b"nonexistent.png\0";
        let ret = unsafe {
            ReadPictureWithWIC(filename.as_ptr() as *const c_char, &mut pic, 1, null_mut())
        };
        // On non-Windows, ReadPictureWithWIC returns 0.
        expect_eq!(ret, 0);
        unsafe { WebPPictureFree(&mut pic) };
    }
}
