// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Save image

use libc::{c_char, c_int, c_uint, c_void, fclose, fputc, fwrite, size_t, FILE};
use std::ptr::{null, null_mut};

#[cfg(all(not(feature = "have_wincodec"), feature = "have_png"))]
use crate::example_format_decode::png_ffi::*;
#[cfg(feature = "have_wincodec")]
use crate::example_format_decode::wic_ffi::*;

use crate::example_format_decode::image_enc::WebPOutputFileFormat;
use crate::example_format_decode::imageio_util::ImgIoUtilSetBinaryMode;
use webp_rs::webp::decode::{webp_is_alpha_mode, webp_is_premultiplied_mode, WebPDecBuffer};

//------------------------------------------------------------------------------
// PNG

#[cfg(feature = "have_wincodec")]
macro_rules! IFS {
    ($hr:expr, $func:expr) => {
        if $hr >= 0 {
            $hr = $func;
            if $hr < 0 {
                unsafe {
                    libc::fprintf(
                        get_stderr(),
                        c"%s failed %08lx\n".as_ptr(),
                        concat!(stringify!($func), "\0").as_ptr(),
                        $hr as libc::c_ulong,
                    );
                }
            }
        }
    };
}

#[cfg(feature = "have_wincodec")]
unsafe fn create_output_stream(
    out_file_name: *const c_char,
    write_to_mem: c_int,
    stream: *mut *mut IStream,
) -> HRESULT {
    let mut hr = S_OK;
    if write_to_mem != 0 {
        // Output to a memory buffer. This is freed when 'stream' is released.
        IFS!(hr, unsafe { CreateStreamOnHGlobal(null_mut(), TRUE, stream) });
    } else {
        IFS!(hr, unsafe { SHCreateStreamOnFileA(out_file_name, STGM_WRITE | STGM_CREATE, stream) });
    }
    if hr < 0 {
        unsafe {
            libc::fprintf(
                get_stderr(),
                c"Error opening output file %s (%08lx)\n".as_ptr(),
                out_file_name,
                hr as libc::c_ulong,
            );
        }
    }
    hr
}

#[cfg(feature = "have_wincodec")]
unsafe fn write_using_wic(
    out_file_name: *const c_char,
    use_stdout: c_int,
    container_guid: *const GUID,
    rgb: *mut u8,
    stride: c_int,
    width: u32,
    height: u32,
    has_alpha: c_int,
) -> HRESULT {
    let mut hr = S_OK;
    let mut factory: *mut IWICImagingFactory = null_mut();
    let mut frame: *mut IWICBitmapFrameEncode = null_mut();
    let mut encoder: *mut IWICBitmapEncoder = null_mut();
    let mut stream: *mut IStream = null_mut();
    let mut pixel_format =
        if has_alpha != 0 { GUID_WICPixelFormat32bppBGRA_ } else { GUID_WICPixelFormat24bppBGR_ };

    if out_file_name.is_null() || rgb.is_null() {
        return E_INVALIDARG;
    }

    IFS!(hr, unsafe { CoInitialize(null_mut()) });
    IFS!(hr, unsafe {
        CoCreateInstance(
            &CLSID_WICImagingFactory,
            null_mut(),
            CLSCTX_INPROC_SERVER,
            &IID_IWICImagingFactory,
            &mut factory as *mut *mut IWICImagingFactory as *mut *mut c_void,
        )
    });
    if hr == REGDB_E_CLASSNOTREG {
        unsafe {
            libc::fprintf(
                get_stderr(),
                c"Couldn't access Windows Imaging Component (are you running Windows XP SP3 or newer?). PNG support not available. Use -ppm or -pgm for available PPM and PGM formats.\n".as_ptr(),
            );
        }
    }
    IFS!(hr, unsafe { create_output_stream(out_file_name, use_stdout, &mut stream) });
    IFS!(hr, unsafe {
        ((*(*factory).lpVtbl).CreateEncoder)(factory, container_guid, null(), &mut encoder)
    });
    IFS!(hr, unsafe {
        ((*(*encoder).lpVtbl).Initialize)(encoder, stream, WICBitmapEncoderNoCache)
    });
    IFS!(hr, unsafe { ((*(*encoder).lpVtbl).CreateNewFrame)(encoder, &mut frame, null_mut()) });
    IFS!(hr, unsafe { ((*(*frame).lpVtbl).Initialize)(frame, null_mut()) });
    IFS!(hr, unsafe { ((*(*frame).lpVtbl).SetSize)(frame, width, height) });
    IFS!(hr, unsafe { ((*(*frame).lpVtbl).SetPixelFormat)(frame, &mut pixel_format) });
    IFS!(hr, unsafe {
        ((*(*frame).lpVtbl).WritePixels)(
            frame,
            height,
            stride as u32,
            (height as usize * stride as usize) as u32,
            rgb,
        )
    });
    IFS!(hr, unsafe { ((*(*frame).lpVtbl).Commit)(frame) });
    IFS!(hr, unsafe { ((*(*encoder).lpVtbl).Commit)(encoder) });

    if hr >= 0 && use_stdout != 0 {
        let mut image: *mut c_void = null_mut();
        IFS!(hr, unsafe { GetHGlobalFromStream(stream, &mut image) });
        if hr >= 0 {
            let std_output: HANDLE = unsafe { GetStdHandle(STD_OUTPUT_HANDLE) };
            let mut mode: DWORD = 0;
            let update_mode: BOOL = unsafe { GetConsoleMode(std_output, &mut mode) };
            let image_mem: *const c_void = unsafe { GlobalLock(image) };
            let mut bytes_written: DWORD = 0;

            // Clear output processing if necessary, then output the image.
            if update_mode != 0 {
                unsafe { SetConsoleMode(std_output, 0) };
            }
            if unsafe {
                WriteFile(
                    std_output,
                    image_mem,
                    GlobalSize(image) as DWORD,
                    &mut bytes_written,
                    null_mut(),
                )
            } == 0
                || bytes_written as usize != unsafe { GlobalSize(image) }
            {
                hr = E_FAIL;
            }
            if update_mode != 0 {
                unsafe { SetConsoleMode(std_output, mode) };
            }
            unsafe { GlobalUnlock(image) };
        }
    }

    if !frame.is_null() {
        unsafe { ((*(*frame).lpVtbl).parent.Release)(frame as *mut IUnknown) };
    }
    if !encoder.is_null() {
        unsafe { ((*(*encoder).lpVtbl).parent.Release)(encoder as *mut IUnknown) };
    }
    if !factory.is_null() {
        unsafe { ((*(*factory).lpVtbl).parent.Release)(factory as *mut IUnknown) };
    }
    if !stream.is_null() {
        unsafe { ((*(*stream).lpVtbl).parent.Release)(stream as *mut IUnknown) };
    }
    hr
}

#[cfg(feature = "have_wincodec")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn WebPWritePNG(
    out_file_name: *const c_char,
    use_stdout: c_int,
    buffer: *const WebPDecBuffer,
) -> c_int {
    unsafe {
        let width = (*buffer).width as u32;
        let height = (*buffer).height as u32;
        let rgb = (*buffer).u.rgba.rgba;
        let stride = (*buffer).u.rgba.stride;
        let has_alpha = webp_is_alpha_mode((*buffer).colorspace) as c_int;

        (write_using_wic(
            out_file_name,
            use_stdout,
            &GUID_ContainerFormatPng,
            rgb,
            stride,
            width,
            height,
            has_alpha,
        ) >= 0) as c_int
    }
}

#[cfg(all(not(feature = "have_wincodec"), feature = "have_png"))]
extern "C" fn png_error_function(png: png_structp, _unused: png_const_charp) {
    unsafe { longjmp(png_jmpbuf(png), 1) };
}

#[cfg(all(not(feature = "have_wincodec"), feature = "have_png"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn WebPWritePNG(out_file: *mut FILE, buffer: *const WebPDecBuffer) -> c_int {
    let mut png: png_structp;
    let mut info: png_infop;

    if out_file.is_null() || buffer.is_null() {
        return 0;
    }

    unsafe {
        png = png_create_write_struct(
            PNG_LIBPNG_VER_STRING,
            null_mut(),
            Some(png_error_function),
            None,
        );
        if png.is_null() {
            return 0;
        }
        info = png_create_info_struct(png);
        if info.is_null() {
            png_destroy_write_struct(&mut png, null_mut());
            return 0;
        }
        if _setjmp(png_jmpbuf(png)) != 0 {
            png_destroy_write_struct(&mut png, &mut info);
            return 0;
        }
        png_init_io(png, out_file);
        {
            let width = (*buffer).width as png_uint_32;
            let height = (*buffer).height as png_uint_32;
            let mut row = (*buffer).u.rgba.rgba;
            let stride = (*buffer).u.rgba.stride;
            let has_alpha = webp_is_alpha_mode((*buffer).colorspace);
            let mut y: png_uint_32;

            png_set_IHDR(
                png,
                info,
                width,
                height,
                8,
                if has_alpha { PNG_COLOR_TYPE_RGB_ALPHA } else { PNG_COLOR_TYPE_RGB },
                PNG_INTERLACE_NONE,
                PNG_COMPRESSION_TYPE_DEFAULT,
                PNG_FILTER_TYPE_DEFAULT,
            );
            png_write_info(png, info);
            y = 0;
            while y < height {
                png_write_rows(png, &mut row, 1);
                row = row.offset(stride as isize);
                y += 1;
            }
        }
        png_write_end(png, info);
        png_destroy_write_struct(&mut png, &mut info);
        1
    }
}

#[cfg(all(not(feature = "have_wincodec"), not(feature = "have_png")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn WebPWritePNG(fout: *mut FILE, buffer: *const WebPDecBuffer) -> c_int {
    if fout.is_null() || buffer.is_null() {
        return 0;
    }

    unsafe {
        libc::fprintf(
            get_stderr(),
            c"PNG support not compiled. Please install the libpng development package before building.\n".as_ptr(),
        );
        libc::fprintf(
            get_stderr(),
            c"You can run with -ppm flag to decode in PPM format.\n".as_ptr(),
        );
    }
    0
}

//------------------------------------------------------------------------------
// PPM / PAM

unsafe fn write_ppm_pam(fout: *mut FILE, buffer: *const WebPDecBuffer, alpha: c_int) -> c_int {
    if fout.is_null() || buffer.is_null() {
        0
    } else {
        unsafe {
            let width = (*buffer).width as u32;
            let height = (*buffer).height as u32;
            let mut row = (*buffer).u.rgba.rgba;
            let stride = (*buffer).u.rgba.stride;
            let bytes_per_px: size_t = if alpha != 0 { 4 } else { 3 };
            let mut y: u32;

            if row.is_null() {
                return 0;
            }

            if alpha != 0 {
                libc::fprintf(
                    fout,
                    c"P7\nWIDTH %u\nHEIGHT %u\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n"
                        .as_ptr(),
                    width,
                    height,
                );
            } else {
                libc::fprintf(fout, c"P6\n%u %u\n255\n".as_ptr(), width, height);
            }
            y = 0;
            while y < height {
                if fwrite(row as *const c_void, width as usize, bytes_per_px, fout) != bytes_per_px
                {
                    return 0;
                }
                row = row.offset(stride as isize);
                y += 1;
            }
            1
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn WebPWritePPM(fout: *mut FILE, buffer: *const WebPDecBuffer) -> c_int {
    unsafe { write_ppm_pam(fout, buffer, 0) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn WebPWritePAM(fout: *mut FILE, buffer: *const WebPDecBuffer) -> c_int {
    unsafe { write_ppm_pam(fout, buffer, 1) }
}

//------------------------------------------------------------------------------
// Raw PGM

/// Save 16b mode (RGBA4444, RGB565, ...) for debugging purpose.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn WebPWrite16bAsPGM(fout: *mut FILE, buffer: *const WebPDecBuffer) -> c_int {
    let width: u32;
    let height: u32;
    let mut rgba: *mut u8;
    let stride: c_int;
    let bytes_per_px: u32 = 2;
    let mut y: u32;

    if fout.is_null() || buffer.is_null() {
        return 0;
    }

    unsafe {
        width = (*buffer).width as u32;
        height = (*buffer).height as u32;
        rgba = (*buffer).u.rgba.rgba;
        stride = (*buffer).u.rgba.stride;

        if rgba.is_null() {
            return 0;
        }

        libc::fprintf(fout, c"P5\n%u %u\n255\n".as_ptr(), width * bytes_per_px, height);
        y = 0;
        while y < height {
            if fwrite(rgba as *const c_void, width as usize, bytes_per_px as usize, fout)
                != bytes_per_px as usize
            {
                return 0;
            }
            rgba = rgba.offset(stride as isize);
            y += 1;
        }
    }
    1
}

//------------------------------------------------------------------------------
// BMP (see https://en.wikipedia.org/wiki/BMP_file_format#Pixel_storage)

unsafe fn put_le16(dst: *mut u8, value: u32) {
    unsafe {
        *dst.add(0) = ((value >> 0) & 0xff) as u8;
        *dst.add(1) = ((value >> 8) & 0xff) as u8;
    }
}

unsafe fn put_le32(dst: *mut u8, value: u32) {
    unsafe {
        put_le16(dst.add(0), (value >> 0) & 0xffff);
        put_le16(dst.add(2), (value >> 16) & 0xffff);
    }
}

const BMP_HEADER_SIZE: usize = 54;
const BMP_HEADER_ALPHA_EXTRA_SIZE: usize = 16; // for alpha info

#[unsafe(no_mangle)]
pub unsafe extern "C" fn WebPWriteBMP(fout: *mut FILE, buffer: *const WebPDecBuffer) -> c_int {
    let has_alpha: bool;
    let header_size: usize;
    let width: u32;
    let height: u32;
    let rgba: *mut u8;
    let stride: c_int;
    let mut y: u32;
    let bytes_per_px: u32;
    let line_size: usize;
    let image_size: usize;
    let bmp_stride: usize;
    let total_size: usize;
    let mut bmp_header = [0u8; BMP_HEADER_SIZE + BMP_HEADER_ALPHA_EXTRA_SIZE];

    if fout.is_null() || buffer.is_null() {
        return 0;
    }

    unsafe {
        has_alpha = webp_is_alpha_mode((*buffer).colorspace);
        header_size = BMP_HEADER_SIZE + if has_alpha { BMP_HEADER_ALPHA_EXTRA_SIZE } else { 0 };
        width = (*buffer).width as u32;
        height = (*buffer).height as u32;
        rgba = (*buffer).u.rgba.rgba;
        stride = (*buffer).u.rgba.stride;
        bytes_per_px = if has_alpha { 4 } else { 3 };
        line_size = bytes_per_px as usize * width as usize;
        bmp_stride = (line_size + 3) & !3; // pad to 4
        image_size = bmp_stride * height as usize;
        total_size = image_size + header_size;

        if rgba.is_null() {
            return 0;
        }

        // bitmap file header
        put_le16(bmp_header.as_mut_ptr().add(0), 0x4d42); // signature 'BM'
        put_le32(bmp_header.as_mut_ptr().add(2), total_size as u32); // size including header
        put_le32(bmp_header.as_mut_ptr().add(6), 0); // reserved
        put_le32(bmp_header.as_mut_ptr().add(10), header_size as u32); // offset to pixel array
                                                                       // bitmap info header
        put_le32(bmp_header.as_mut_ptr().add(14), (header_size - 14) as u32); // DIB header size
        put_le32(bmp_header.as_mut_ptr().add(18), width); // dimensions
        put_le32(bmp_header.as_mut_ptr().add(22), height); // no vertical flip
        put_le16(bmp_header.as_mut_ptr().add(26), 1); // number of planes
        put_le16(bmp_header.as_mut_ptr().add(28), bytes_per_px * 8); // bits per pixel
        put_le32(bmp_header.as_mut_ptr().add(30), if has_alpha { 3 } else { 0 }); // BI_BITFIELDS or
                                                                                  // BI_RGB
        put_le32(bmp_header.as_mut_ptr().add(34), image_size as u32);
        put_le32(bmp_header.as_mut_ptr().add(38), 2400); // x pixels/meter
        put_le32(bmp_header.as_mut_ptr().add(42), 2400); // y pixels/meter
        put_le32(bmp_header.as_mut_ptr().add(46), 0); // number of palette colors
        put_le32(bmp_header.as_mut_ptr().add(50), 0); // important color count
        if has_alpha {
            // BITMAPV3INFOHEADER complement
            put_le32(bmp_header.as_mut_ptr().add(54), 0x00ff0000); // red mask
            put_le32(bmp_header.as_mut_ptr().add(58), 0x0000ff00); // green mask
            put_le32(bmp_header.as_mut_ptr().add(62), 0x000000ff); // blue mask
            put_le32(bmp_header.as_mut_ptr().add(66), 0xff000000); // alpha mask
        }

        // TODO(skal): color profile

        // write header
        if fwrite(bmp_header.as_ptr() as *const c_void, header_size, 1, fout) != 1 {
            return 0;
        }

        // write pixel array, bottom to top
        y = 0;
        while y < height {
            let src = rgba.offset((height - 1 - y) as isize * stride as isize);
            if fwrite(src as *const c_void, line_size, 1, fout) != 1 {
                return 0;
            }
            // write padding zeroes
            if bmp_stride != line_size {
                let zeroes = [0u8; 3];
                if fwrite(zeroes.as_ptr() as *const c_void, bmp_stride - line_size, 1, fout) != 1 {
                    return 0;
                }
            }
            y += 1;
        }
    }
    1
}

//------------------------------------------------------------------------------
// TIFF

const NUM_IFD_ENTRIES: u8 = 15;
const EXTRA_DATA_SIZE: usize = 16;
// 10b for signature/header + n * 12b entries + 4b for IFD terminator:
const EXTRA_DATA_OFFSET: u8 = 10 + 12 * NUM_IFD_ENTRIES + 4;
const TIFF_HEADER_SIZE: usize = EXTRA_DATA_OFFSET as usize + EXTRA_DATA_SIZE;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn WebPWriteTIFF(fout: *mut FILE, buffer: *const WebPDecBuffer) -> c_int {
    let has_alpha: bool;
    let width: u32;
    let height: u32;
    let mut rgba: *mut u8;
    let stride: c_int;
    let mut bytes_per_px: u8 = 0;
    let assoc_alpha: u8 = 0;
    // For non-alpha case, we omit tag 0x152 (ExtraSamples).
    let num_ifd_entries: u8 = 0;
    #[rustfmt::skip]
    let mut tiff_header = [
        0x49, 0x49, 0x2a, 0x00,  // little endian signature
        8, 0, 0, 0,              // offset to the unique IFD that follows
        // IFD (offset = 8). Entries must be written in increasing tag order.
        num_ifd_entries, 0,  // Number of entries in the IFD (12 bytes each).
        0x00, 0x01, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0,  //  10: Width  (TBD)
        0x01, 0x01, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0,  //  22: Height (TBD)
        0x02, 0x01, 3, 0, bytes_per_px, 0, 0, 0,   //  34: BitsPerSample: 8888
        EXTRA_DATA_OFFSET + 0, 0, 0, 0, 0x03, 0x01, 3, 0, 1, 0, 0, 0, 1, 0, 0,
        0,                                         //  46: Compression: none
        0x06, 0x01, 3, 0, 1, 0, 0, 0, 2, 0, 0, 0,  //  58: Photometric: RGB
        0x11, 0x01, 4, 0, 1, 0, 0, 0,              //  70: Strips offset:
        TIFF_HEADER_SIZE as u8, 0, 0, 0,           //      data follows header
        0x12, 0x01, 3, 0, 1, 0, 0, 0, 1, 0, 0, 0,  //  82: Orientation: topleft
        0x15, 0x01, 3, 0, 1, 0, 0, 0,              //  94: SamplesPerPixels
        bytes_per_px, 0, 0, 0, 0x16, 0x01, 3, 0, 1, 0, 0, 0, 0, 0, 0,
        0,                                         // 106: Rows per strip (TBD)
        0x17, 0x01, 4, 0, 1, 0, 0, 0, 0, 0, 0, 0,  // 118: StripByteCount (TBD)
        0x1a, 0x01, 5, 0, 1, 0, 0, 0,              // 130: X-resolution
        EXTRA_DATA_OFFSET + 8, 0, 0, 0, 0x1b, 0x01, 5, 0, 1, 0, 0,
        0,  // 142: Y-resolution
        EXTRA_DATA_OFFSET + 8, 0, 0, 0, 0x1c, 0x01, 3, 0, 1, 0, 0, 0, 1, 0, 0,
        0,                                         // 154: PlanarConfiguration
        0x28, 0x01, 3, 0, 1, 0, 0, 0, 2, 0, 0, 0,  // 166: ResolutionUnit (inch)
        0x52, 0x01, 3, 0, 1, 0, 0, 0, assoc_alpha, 0, 0,
        0,           // 178: ExtraSamples: rgbA/RGBA
        0, 0, 0, 0,  // 190: IFD terminator
        // EXTRA_DATA_OFFSET:
        8, 0, 8, 0, 8, 0, 8, 0,  // BitsPerSample
        72, 0, 0, 0, 1, 0, 0, 0,  // 72 pixels/inch, for X/Y-resolution
    ];
    let mut y: u32;

    if fout.is_null() || buffer.is_null() {
        return 0;
    }

    unsafe {
        has_alpha = webp_is_alpha_mode((*buffer).colorspace);
        width = (*buffer).width as u32;
        height = (*buffer).height as u32;
        rgba = (*buffer).u.rgba.rgba;
        stride = (*buffer).u.rgba.stride;

        if rgba.is_null() {
            return 0;
        }

        // Update bytes_per_px, num_ifd_entries and assoc_alpha.
        bytes_per_px = if has_alpha { 4 } else { 3 };
        tiff_header[38] = bytes_per_px;
        tiff_header[102] = bytes_per_px;
        tiff_header[8] = if has_alpha { NUM_IFD_ENTRIES } else { NUM_IFD_ENTRIES - 1 };
        tiff_header[186] = if webp_is_premultiplied_mode((*buffer).colorspace) { 1 } else { 2 };

        // Fill placeholders in IFD:
        put_le32(tiff_header.as_mut_ptr().add(10 + 8), width);
        put_le32(tiff_header.as_mut_ptr().add(22 + 8), height);
        put_le32(tiff_header.as_mut_ptr().add(106 + 8), height);
        put_le32(tiff_header.as_mut_ptr().add(118 + 8), width * bytes_per_px as u32 * height);
        if !has_alpha {
            put_le32(tiff_header.as_mut_ptr().add(178), 0); // IFD terminator
        }

        // write header
        if fwrite(tiff_header.as_ptr() as *const c_void, TIFF_HEADER_SIZE, 1, fout) != 1 {
            return 0;
        }
        // write pixel values
        y = 0;
        while y < height {
            if fwrite(rgba as *const c_void, bytes_per_px as usize, width as usize, fout)
                != width as usize
            {
                return 0;
            }
            rgba = rgba.offset(stride as isize);
            y += 1;
        }
    }

    1
}

//------------------------------------------------------------------------------
// Raw Alpha

#[unsafe(no_mangle)]
pub unsafe extern "C" fn WebPWriteAlphaPlane(
    fout: *mut FILE,
    buffer: *const WebPDecBuffer,
) -> c_int {
    if fout.is_null() || buffer.is_null() {
        0
    } else {
        unsafe {
            let width = (*buffer).width as u32;
            let height = (*buffer).height as u32;
            let mut a = (*buffer).u.yuva.a;
            let a_stride = (*buffer).u.yuva.a_stride;
            let mut y: u32;

            if a.is_null() {
                return 0;
            }

            libc::fprintf(fout, c"P5\n%u %u\n255\n".as_ptr(), width, height);
            y = 0;
            while y < height {
                if fwrite(a as *const c_void, width as usize, 1, fout) != 1 {
                    return 0;
                }
                a = a.offset(a_stride as isize);
                y += 1;
            }
            1
        }
    }
}

//------------------------------------------------------------------------------
// PGM with IMC4 layout

#[unsafe(no_mangle)]
pub unsafe extern "C" fn WebPWritePGM(fout: *mut FILE, buffer: *const WebPDecBuffer) -> c_int {
    if fout.is_null() || buffer.is_null() {
        0
    } else {
        unsafe {
            let width = (*buffer).width;
            let height = (*buffer).height;
            let yuv = &(*buffer).u.yuva;
            let mut src_y = yuv.y;
            let mut src_u = yuv.u;
            let mut src_v = yuv.v;
            let mut src_a = yuv.a;
            let uv_width = (width + 1) / 2;
            let uv_height = (height + 1) / 2;
            let a_height = if !src_a.is_null() { height } else { 0 };
            let mut ok: c_int = 1;
            let mut y: c_int;

            if src_y.is_null() || src_u.is_null() || src_v.is_null() {
                return 0;
            }

            libc::fprintf(
                fout,
                c"P5\n%d %d\n255\n".as_ptr(),
                (width + 1) & !1,
                height + uv_height + a_height,
            );
            y = 0;
            while ok != 0 && y < height {
                ok &= (fwrite(src_y as *const c_void, width as usize, 1, fout) == 1) as c_int;
                if (width & 1) != 0 {
                    fputc(0, fout); // padding byte
                }
                src_y = src_y.offset(yuv.y_stride as isize);
                y += 1;
            }
            y = 0;
            while ok != 0 && y < uv_height {
                ok &= (fwrite(src_u as *const c_void, uv_width as usize, 1, fout) == 1) as c_int;
                ok &= (fwrite(src_v as *const c_void, uv_width as usize, 1, fout) == 1) as c_int;
                src_u = src_u.offset(yuv.u_stride as isize);
                src_v = src_v.offset(yuv.v_stride as isize);
                y += 1;
            }
            y = 0;
            while ok != 0 && y < a_height {
                ok &= (fwrite(src_a as *const c_void, width as usize, 1, fout) == 1) as c_int;
                if (width & 1) != 0 {
                    fputc(0, fout); // padding byte
                }
                src_a = src_a.offset(yuv.a_stride as isize);
                y += 1;
            }
            ok
        }
    }
}

//------------------------------------------------------------------------------
// Raw YUV(A) planes

#[unsafe(no_mangle)]
pub unsafe extern "C" fn WebPWriteYUV(fout: *mut FILE, buffer: *const WebPDecBuffer) -> c_int {
    if fout.is_null() || buffer.is_null() {
        0
    } else {
        unsafe {
            let width = (*buffer).width;
            let height = (*buffer).height;
            let yuv = &(*buffer).u.yuva;
            let mut src_y = yuv.y;
            let mut src_u = yuv.u;
            let mut src_v = yuv.v;
            let mut src_a = yuv.a;
            let uv_width = (width + 1) / 2;
            let uv_height = (height + 1) / 2;
            let a_height = if !src_a.is_null() { height } else { 0 };
            let mut ok: c_int = 1;
            let mut y: c_int;

            if src_y.is_null() || src_u.is_null() || src_v.is_null() {
                return 0;
            }

            y = 0;
            while ok != 0 && y < height {
                ok &= (fwrite(src_y as *const c_void, width as usize, 1, fout) == 1) as c_int;
                src_y = src_y.offset(yuv.y_stride as isize);
                y += 1;
            }
            y = 0;
            while ok != 0 && y < uv_height {
                ok &= (fwrite(src_u as *const c_void, uv_width as usize, 1, fout) == 1) as c_int;
                src_u = src_u.offset(yuv.u_stride as isize);
                y += 1;
            }
            y = 0;
            while ok != 0 && y < uv_height {
                ok &= (fwrite(src_v as *const c_void, uv_width as usize, 1, fout) == 1) as c_int;
                src_v = src_v.offset(yuv.v_stride as isize);
                y += 1;
            }
            y = 0;
            while ok != 0 && y < a_height {
                ok &= (fwrite(src_a as *const c_void, width as usize, 1, fout) == 1) as c_int;
                src_a = src_a.offset(yuv.a_stride as isize);
                y += 1;
            }
            ok
        }
    }
}

//------------------------------------------------------------------------------
// Generic top-level call

#[unsafe(no_mangle)]
pub unsafe extern "C" fn WebPSaveImage(
    buffer: *const WebPDecBuffer,
    format: WebPOutputFileFormat,
    out_file_name: *const c_char,
) -> c_int {
    let mut fout: *mut FILE = null_mut();
    #[allow(unused_mut, unused_assignments)]
    let mut needs_open_file: c_int = 1;
    let use_stdout: c_int =
        if !out_file_name.is_null() && unsafe { wstrcmp(out_file_name, c"-") } == 0 {
            1
        } else {
            0
        };
    let mut ok: c_int = 1;

    if buffer.is_null() || out_file_name.is_null() {
        return 0;
    }

    #[cfg(feature = "have_wincodec")]
    {
        needs_open_file = if format != WebPOutputFileFormat::PNG { 1 } else { 0 };
    }

    if needs_open_file != 0 {
        fout = if use_stdout != 0 {
            unsafe { ImgIoUtilSetBinaryMode(get_stdout()) }
        } else {
            unsafe { wfopen(out_file_name, c"wb") }
        };
        if fout.is_null() {
            unsafe {
                libc::fprintf(
                    get_stderr(),
                    c"Error opening output file %s\n".as_ptr(),
                    out_file_name,
                );
            }
            return 0;
        }
    }

    if format == WebPOutputFileFormat::PNG
        || format == WebPOutputFileFormat::RGBA
        || format == WebPOutputFileFormat::BGRA
        || format == WebPOutputFileFormat::ARGB
        || format == WebPOutputFileFormat::rgbA
        || format == WebPOutputFileFormat::bgrA
        || format == WebPOutputFileFormat::Argb
    {
        #[cfg(feature = "have_wincodec")]
        {
            ok &= unsafe { WebPWritePNG(out_file_name, use_stdout, buffer) };
        }
        #[cfg(not(feature = "have_wincodec"))]
        {
            ok &= unsafe { WebPWritePNG(fout, buffer) };
        }
    } else if format == WebPOutputFileFormat::PAM {
        ok &= unsafe { WebPWritePAM(fout, buffer) };
    } else if format == WebPOutputFileFormat::PPM
        || format == WebPOutputFileFormat::RGB
        || format == WebPOutputFileFormat::BGR
    {
        ok &= unsafe { WebPWritePPM(fout, buffer) };
    } else if format == WebPOutputFileFormat::RGBA_4444
        || format == WebPOutputFileFormat::RGB_565
        || format == WebPOutputFileFormat::rgbA_4444
    {
        ok &= unsafe { WebPWrite16bAsPGM(fout, buffer) };
    } else if format == WebPOutputFileFormat::BMP {
        ok &= unsafe { WebPWriteBMP(fout, buffer) };
    } else if format == WebPOutputFileFormat::TIFF {
        ok &= unsafe { WebPWriteTIFF(fout, buffer) };
    } else if format == WebPOutputFileFormat::RAW_YUV {
        ok &= unsafe { WebPWriteYUV(fout, buffer) };
    } else if format == WebPOutputFileFormat::PGM
        || format == WebPOutputFileFormat::YUV
        || format == WebPOutputFileFormat::YUVA
    {
        ok &= unsafe { WebPWritePGM(fout, buffer) };
    } else if format == WebPOutputFileFormat::ALPHA_PLANE_ONLY {
        ok &= unsafe { WebPWriteAlphaPlane(fout, buffer) };
    }

    if !fout.is_null() && fout != unsafe { get_stdout() } {
        unsafe { fclose(fout) };
    }
    ok
}

//------------------------------------------------------------------------------
// === RUST PORT ===
//------------------------------------------------------------------------------

#[cfg(not(target_os = "windows"))]
unsafe extern "C" {
    static stdout: *mut FILE;
    static stderr: *mut FILE;
}

#[cfg(target_os = "windows")]
unsafe extern "C" {
    fn __acrt_iob_func(index: c_uint) -> *mut FILE;
    fn _wfopen(filename: *const u16, mode: *const u16) -> *mut FILE;
    fn wcscmp(s1: *const u16, s2: *const u16) -> c_int;
}

#[cfg(not(target_os = "windows"))]
#[inline(always)]
unsafe fn wstrcmp(filename: *const c_char, str: &core::ffi::CStr) -> c_int {
    unsafe { libc::strcmp(filename, str.as_ptr()) }
}

#[cfg(target_os = "windows")]
#[inline(always)]
unsafe fn wstrcmp(filename: *const c_char, _str: &core::ffi::CStr) -> c_int {
    unsafe { wcscmp(filename as *const u16, [b'-' as u16, 0].as_ptr()) }
}

#[cfg(not(target_os = "windows"))]
#[inline(always)]
unsafe fn wfopen(filename: *const c_char, mode: &core::ffi::CStr) -> *mut FILE {
    unsafe { libc::fopen(filename, mode.as_ptr()) }
}

#[cfg(target_os = "windows")]
#[inline(always)]
unsafe fn wfopen(filename: *const c_char, _mode: &core::ffi::CStr) -> *mut FILE {
    unsafe { _wfopen(filename as *const u16, [b'w' as u16, b'b' as u16, 0].as_ptr()) }
}

#[cfg(not(target_os = "windows"))]
#[inline(always)]
unsafe fn get_stdout() -> *mut FILE {
    unsafe { stdout }
}

#[cfg(target_os = "windows")]
#[inline(always)]
unsafe fn get_stdout() -> *mut FILE {
    unsafe { __acrt_iob_func(1) }
}

#[cfg(not(target_os = "windows"))]
#[inline(always)]
unsafe fn get_stderr() -> *mut FILE {
    unsafe { stderr }
}

#[cfg(target_os = "windows")]
#[inline(always)]
unsafe fn get_stderr() -> *mut FILE {
    unsafe { __acrt_iob_func(2) }
}

//------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::ffi::CString;
    use std::ptr;
    use webp_rs::webp::decode::{WebPRGBABuffer, WebPYUVABuffer, WebpCspMode};

    fn make_test_rgba_buffer(
        width: c_int,
        height: c_int,
        colorspace: WebpCspMode,
        data: &mut [u8],
        stride: c_int,
    ) -> WebPDecBuffer {
        let mut buffer: WebPDecBuffer = unsafe { std::mem::zeroed() };
        assert_ne!(webp_rs::webp::decode::webp_init_dec_buffer(&mut buffer), 0);
        buffer.colorspace = colorspace;
        buffer.width = width;
        buffer.height = height;
        buffer.is_external_memory = 1;
        buffer.u.rgba = WebPRGBABuffer { rgba: data.as_mut_ptr(), stride, size: data.len() };
        buffer
    }

    fn make_test_yuva_buffer(
        width: c_int,
        height: c_int,
        colorspace: WebpCspMode,
        y: &mut [u8],
        y_stride: c_int,
        u: &mut [u8],
        u_stride: c_int,
        v: &mut [u8],
        v_stride: c_int,
        a: Option<&mut [u8]>,
        a_stride: c_int,
    ) -> WebPDecBuffer {
        let (a_ptr, a_size) = match a {
            Some(slice) => (slice.as_mut_ptr(), slice.len()),
            None => (ptr::null_mut(), 0),
        };
        let mut buffer: WebPDecBuffer = unsafe { std::mem::zeroed() };
        assert_ne!(webp_rs::webp::decode::webp_init_dec_buffer(&mut buffer), 0);
        buffer.colorspace = colorspace;
        buffer.width = width;
        buffer.height = height;
        buffer.is_external_memory = 1;
        buffer.u.yuva = WebPYUVABuffer {
            y: y.as_mut_ptr(),
            u: u.as_mut_ptr(),
            v: v.as_mut_ptr(),
            a: a_ptr,
            y_stride,
            u_stride,
            v_stride,
            a_stride,
            y_size: y.len(),
            u_size: u.len(),
            v_size: v.len(),
            a_size,
        };
        buffer
    }

    #[gtest]
    fn test_null_args() {
        expect_eq!(unsafe { WebPWritePPM(null_mut(), null()) }, 0);
        expect_eq!(unsafe { WebPWritePAM(null_mut(), null()) }, 0);
        expect_eq!(unsafe { WebPWrite16bAsPGM(null_mut(), null()) }, 0);
        expect_eq!(unsafe { WebPWriteBMP(null_mut(), null()) }, 0);
        expect_eq!(unsafe { WebPWriteTIFF(null_mut(), null()) }, 0);
        expect_eq!(unsafe { WebPWriteAlphaPlane(null_mut(), null()) }, 0);
        expect_eq!(unsafe { WebPWritePGM(null_mut(), null()) }, 0);
        expect_eq!(unsafe { WebPWriteYUV(null_mut(), null()) }, 0);
        expect_eq!(unsafe { WebPSaveImage(null(), WebPOutputFileFormat::PNG, null()) }, 0);
    }

    #[gtest]
    fn test_write_ppm() {
        let path = format!("/tmp/test_ppm_{}.ppm", std::process::id());
        let c_path = CString::new(path.clone()).unwrap();
        let fout = unsafe { wfopen(c_path.as_ptr(), c"wb") };
        assert_ne!(fout, null_mut());

        let mut pixels = [255u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        let buffer = make_test_rgba_buffer(2, 2, WebpCspMode::MODE_RGB, &mut pixels, 6);
        let ok = unsafe { WebPWritePPM(fout, &buffer) };
        unsafe { fclose(fout) };
        expect_eq!(ok, 1);

        let data = std::fs::read(&path).unwrap();
        let expected_header = b"P6\n2 2\n255\n";
        expect_true!(data.starts_with(expected_header));
        expect_eq!(data[expected_header.len()..], pixels[..]);
        let _ = std::fs::remove_file(&path);
    }

    #[gtest]
    fn test_write_pam() {
        let path = format!("/tmp/test_pam_{}.pam", std::process::id());
        let c_path = CString::new(path.clone()).unwrap();
        let fout = unsafe { wfopen(c_path.as_ptr(), c"wb") };
        assert_ne!(fout, null_mut());

        let mut pixels = [255u8, 0, 0, 128, 0, 255, 0, 255];
        let buffer = make_test_rgba_buffer(2, 1, WebpCspMode::MODE_RGBA, &mut pixels, 8);
        let ok = unsafe { WebPWritePAM(fout, &buffer) };
        unsafe { fclose(fout) };
        expect_eq!(ok, 1);

        let data = std::fs::read(&path).unwrap();
        let expected_header =
            b"P7\nWIDTH 2\nHEIGHT 1\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n";
        expect_true!(data.starts_with(expected_header));
        expect_eq!(data[expected_header.len()..], pixels[..]);
        let _ = std::fs::remove_file(&path);
    }

    #[gtest]
    fn test_write_16b_as_pgm() {
        let path = format!("/tmp/test_16b_{}.pgm", std::process::id());
        let c_path = CString::new(path.clone()).unwrap();
        let fout = unsafe { wfopen(c_path.as_ptr(), c"wb") };
        assert_ne!(fout, null_mut());

        let mut pixels = [0x12u8, 0x34, 0x56, 0x78];
        let buffer = make_test_rgba_buffer(2, 1, WebpCspMode::MODE_rgbA_4444, &mut pixels, 4);
        let ok = unsafe { WebPWrite16bAsPGM(fout, &buffer) };
        unsafe { fclose(fout) };
        expect_eq!(ok, 1);

        let data = std::fs::read(&path).unwrap();
        let expected_header = b"P5\n4 1\n255\n";
        expect_true!(data.starts_with(expected_header));
        expect_eq!(data[expected_header.len()..], pixels[..]);
        let _ = std::fs::remove_file(&path);
    }

    #[gtest]
    fn test_write_bmp_rgb() {
        let path = format!("/tmp/test_bmp_rgb_{}.bmp", std::process::id());
        let c_path = CString::new(path.clone()).unwrap();
        let fout = unsafe { wfopen(c_path.as_ptr(), c"wb") };
        assert_ne!(fout, null_mut());

        let mut pixels = [10u8, 20, 30, 40, 50, 60];
        let buffer = make_test_rgba_buffer(2, 1, WebpCspMode::MODE_RGB, &mut pixels, 6);
        let ok = unsafe { WebPWriteBMP(fout, &buffer) };
        unsafe { fclose(fout) };
        expect_eq!(ok, 1);

        let data = std::fs::read(&path).unwrap();
        expect_eq!(&data[0..2], b"BM");
        expect_eq!(data.len(), 54 + 8);
        let _ = std::fs::remove_file(&path);
    }

    #[gtest]
    fn test_write_bmp_rgba() {
        let path = format!("/tmp/test_bmp_rgba_{}.bmp", std::process::id());
        let c_path = CString::new(path.clone()).unwrap();
        let fout = unsafe { wfopen(c_path.as_ptr(), c"wb") };
        assert_ne!(fout, null_mut());

        let mut pixels = [10u8, 20, 30, 255, 40, 50, 60, 128];
        let buffer = make_test_rgba_buffer(2, 1, WebpCspMode::MODE_RGBA, &mut pixels, 8);
        let ok = unsafe { WebPWriteBMP(fout, &buffer) };
        unsafe { fclose(fout) };
        expect_eq!(ok, 1);

        let data = std::fs::read(&path).unwrap();
        expect_eq!(&data[0..2], b"BM");
        expect_eq!(data.len(), 54 + 16 + 8);
        let _ = std::fs::remove_file(&path);
    }

    #[gtest]
    fn test_write_tiff() {
        let path = format!("/tmp/test_tiff_{}.tiff", std::process::id());
        let c_path = CString::new(path.clone()).unwrap();
        let fout = unsafe { wfopen(c_path.as_ptr(), c"wb") };
        assert_ne!(fout, null_mut());

        let mut pixels = [1u8, 2, 3, 4, 5, 6];
        let buffer = make_test_rgba_buffer(2, 1, WebpCspMode::MODE_RGB, &mut pixels, 6);
        let ok = unsafe { WebPWriteTIFF(fout, &buffer) };
        unsafe { fclose(fout) };
        expect_eq!(ok, 1);

        let data = std::fs::read(&path).unwrap();
        expect_eq!(&data[0..4], &[0x49, 0x49, 0x2a, 0x00]);
        let _ = std::fs::remove_file(&path);
    }

    #[gtest]
    fn test_write_alpha_plane() {
        let path = format!("/tmp/test_alpha_{}.pgm", std::process::id());
        let c_path = CString::new(path.clone()).unwrap();
        let fout = unsafe { wfopen(c_path.as_ptr(), c"wb") };
        assert_ne!(fout, null_mut());

        let mut y = [0u8; 4];
        let mut u = [0u8; 1];
        let mut v = [0u8; 1];
        let mut a = [200u8, 210, 220, 230];
        let buffer = make_test_yuva_buffer(
            2,
            2,
            WebpCspMode::MODE_YUVA,
            &mut y,
            2,
            &mut u,
            1,
            &mut v,
            1,
            Some(&mut a),
            2,
        );
        let ok = unsafe { WebPWriteAlphaPlane(fout, &buffer) };
        unsafe { fclose(fout) };
        expect_eq!(ok, 1);

        let data = std::fs::read(&path).unwrap();
        expect_true!(data.starts_with(b"P5\n2 2\n255\n"));
        let _ = std::fs::remove_file(&path);
    }

    #[gtest]
    fn test_write_pgm_imc4() {
        let path = format!("/tmp/test_imc4_{}.pgm", std::process::id());
        let c_path = CString::new(path.clone()).unwrap();
        let fout = unsafe { wfopen(c_path.as_ptr(), c"wb") };
        assert_ne!(fout, null_mut());

        let mut y = [10u8, 20, 30, 40];
        let mut u = [50u8];
        let mut v = [60u8];
        let buffer = make_test_yuva_buffer(
            2,
            2,
            WebpCspMode::MODE_YUV,
            &mut y,
            2,
            &mut u,
            1,
            &mut v,
            1,
            None,
            0,
        );
        let ok = unsafe { WebPWritePGM(fout, &buffer) };
        unsafe { fclose(fout) };
        expect_eq!(ok, 1);

        let data = std::fs::read(&path).unwrap();
        expect_true!(data.starts_with(b"P5\n2 3\n255\n"));
        let _ = std::fs::remove_file(&path);
    }

    #[gtest]
    fn test_write_yuv() {
        let path = format!("/tmp/test_raw_yuv_{}.yuv", std::process::id());
        let c_path = CString::new(path.clone()).unwrap();
        let fout = unsafe { wfopen(c_path.as_ptr(), c"wb") };
        assert_ne!(fout, null_mut());

        let mut y = [10u8, 20, 30, 40];
        let mut u = [50u8];
        let mut v = [60u8];
        let buffer = make_test_yuva_buffer(
            2,
            2,
            WebpCspMode::MODE_YUV,
            &mut y,
            2,
            &mut u,
            1,
            &mut v,
            1,
            None,
            0,
        );
        let ok = unsafe { WebPWriteYUV(fout, &buffer) };
        unsafe { fclose(fout) };
        expect_eq!(ok, 1);

        let data = std::fs::read(&path).unwrap();
        expect_eq!(data.len(), 4 + 1 + 1);
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(feature = "have_png")]
    #[gtest]
    fn test_write_png() {
        let path = format!("/tmp/test_png_{}.png", std::process::id());
        let c_path = CString::new(path.clone()).unwrap();

        let mut pixels = [255u8, 0, 0, 255];
        let buffer = make_test_rgba_buffer(1, 1, WebpCspMode::MODE_RGBA, &mut pixels, 4);
        let ok = unsafe { WebPSaveImage(&buffer, WebPOutputFileFormat::PNG, c_path.as_ptr()) };
        expect_eq!(ok, 1);

        let data = std::fs::read(&path).unwrap();
        expect_true!(data.starts_with(b"\x89PNG\r\n\x1a\n"));
        let _ = std::fs::remove_file(&path);
    }
}
