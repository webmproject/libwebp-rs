// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Save image

use libc::{c_char, c_int, c_uint, c_void, fclose, fwrite, FILE};
use std::io::{self, Write};
use std::marker::PhantomData;
use std::ptr::{null, null_mut, NonNull};

#[cfg(all(not(feature = "have_wincodec"), feature = "have_png"))]
use crate::example_format_decode::png_ffi::*;
#[cfg(feature = "have_wincodec")]
use crate::example_format_decode::wic_ffi::*;

use crate::example_format_decode::image_enc::WebPOutputFileFormat;
use crate::example_format_decode::imageio_util::ImgIoUtilSetBinaryMode;
use webp_rs::webp::decode::{
    webp_is_alpha_mode, webp_is_premultiplied_mode, webp_is_rgb_mode, WebPDecBuffer, WebpCspMode,
};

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

/// Save to PNG.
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

// libpng calls this through the C forwarder in imageio/png_cfi_shims.c, which
// refers to it by its exported name.
#[cfg(all(not(feature = "have_wincodec"), feature = "have_png"))]
// SAFETY: Only png_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[unsafe(export_name = prefix!(ImgIoPngEncErrorFunction))]
extern "C" fn png_error_function(png: png_structp, _unused: png_const_charp) {
    unsafe { longjmp(png_jmpbuf(png), 1) };
}

/// Save to PNG.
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
            Some(ImgIoPngEncErrorShim),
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

/// Save to PNG.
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
// Safe plane views and writers

/// Borrowed C `FILE*` adapter implementing [`std::io::Write`].
struct FileStream<'a> {
    // Safety invariant: `file` is a valid, open, non-null C `FILE*` for `'a`, is not closed by
    // `FileStream`, and has no concurrent access for `'a`.
    file: NonNull<FILE>,
    _marker: PhantomData<&'a mut FILE>,
}

impl<'a> FileStream<'a> {
    /// Wraps a C `FILE*` in a borrowed [`FileStream`] if non-null.
    ///
    /// # Safety
    ///
    /// If non-null, `file` must be a valid, open C `FILE*` with no concurrent access and must
    /// remain open and unclosed for `'a`.
    unsafe fn new(file: *mut FILE) -> Option<Self> {
        NonNull::new(file).map(|file| Self { file, _marker: PhantomData })
    }
}

impl Write for FileStream<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        // SAFETY: `self.file` is a valid open `FILE*` per `FileStream` invariant, and `buf` is a
        // valid slice readable for `buf.len()` bytes.
        let written =
            unsafe { fwrite(buf.as_ptr().cast::<c_void>(), 1, buf.len(), self.file.as_ptr()) };
        if written != buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "fwrite wrote fewer bytes than requested",
            ));
        }
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        // SAFETY: `self.file` is a valid open `FILE*` per `FileStream` invariant.
        if unsafe { libc::fflush(self.file.as_ptr()) } == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
}

mod plane_view {
    use libc::{c_int, size_t};
    use std::mem::MaybeUninit;

    /// Validated view over a potentially strided and vertically flipped 2D byte plane.
    pub(super) struct PlaneView<'a> {
        // Safety invariant: `data.len() >= (rows - 1) * abs_stride + row_bytes` (with
        // `(rows - 1) * abs_stride + row_bytes <= isize::MAX as usize`), and for every row `r` in
        // `0..rows`, `data[r * abs_stride .. r * abs_stride + row_bytes]` consists of initialized
        // `u8` values readable for `'a` with no concurrent mutation.
        data: &'a [MaybeUninit<u8>],
        // Safety invariant: `row_bytes > 0` and `row_bytes <= abs_stride`.
        row_bytes: usize,
        // Safety invariant: `rows > 0`.
        rows: usize,
        // Safety invariant: `abs_stride >= row_bytes`.
        abs_stride: usize,
        flipped: bool,
    }

    enum RowIter<A, B> {
        Forward(A),
        Flipped(B),
    }

    impl<'a, A, B> Iterator for RowIter<A, B>
    where
        A: Iterator<Item = &'a [u8]>,
        B: Iterator<Item = &'a [u8]>,
    {
        type Item = &'a [u8];

        fn next(&mut self) -> Option<Self::Item> {
            match self {
                Self::Forward(iter) => iter.next(),
                Self::Flipped(iter) => iter.next(),
            }
        }
    }

    impl<'a> PlaneView<'a> {
        /// Validates plane geometry and capacity, returning a [`PlaneView`] bounded to `'a`.
        ///
        /// Intentional safety divergence from C `imageio/image_enc.c`: callers via `extract_*`
        /// reject non-positive dimensions, mismatched `colorspace` union tags, `|stride| <
        /// row_bytes`, and undersized `size` fields (returning `None` -> `0`) instead of computing
        /// out-of-bounds pointers, and `safe_writers` propagates header/padding write errors
        /// rather than ignoring `fprintf`/`fputc` returns.
        ///
        /// # Safety
        ///
        /// If `ptr` is non-null, `rows > 0`, `row_bytes > 0`, `|stride| >= row_bytes`, and
        /// `size >= (rows - 1) * |stride| + row_bytes`:
        /// - when `stride >= 0`, `ptr` must lie within a single live allocation covering
        ///   `(rows - 1) * stride + row_bytes` readable bytes forward for `'a`;
        /// - when `stride < 0`, `ptr` must lie within a single live allocation covering
        ///   `(rows - 1) * |stride|` readable bytes backward and `row_bytes` bytes forward for `'a`;
        /// - for every row `r` in `0..rows`, the active `row_bytes` bytes at byte offsets
        ///   `r * |stride| .. r * |stride| + row_bytes` from the start of that span must be
        ///   initialized (inter-row stride padding may be uninitialized);
        /// - no concurrent writer may mutate that byte range during `'a`.
        pub(super) unsafe fn from_raw(
            ptr: *const u8,
            stride: c_int,
            size: size_t,
            row_bytes: usize,
            rows: usize,
        ) -> Option<Self> {
            if ptr.is_null() || rows == 0 || row_bytes == 0 {
                return None;
            }
            let abs_stride = usize::try_from(stride.unsigned_abs()).ok()?;
            if abs_stride < row_bytes {
                return None;
            }
            let row_span = (rows - 1).checked_mul(abs_stride)?;
            let min_size = row_span.checked_add(row_bytes)?;
            if min_size > size || min_size > isize::MAX as usize {
                return None;
            }
            let flipped = stride < 0;
            let start_ptr = if flipped {
                // SAFETY: `row_span <= isize::MAX`; by `# Safety`, `ptr` covers `row_span` bytes
                // backward within the same live allocation.
                unsafe { ptr.sub(row_span) }
            } else {
                ptr
            };
            // SAFETY: `start_ptr` is non-null, 1-byte aligned for `MaybeUninit<u8>`, and by
            // `# Safety` and the `min_size <= size` / `min_size <= isize::MAX` checks covers
            // `min_size` contiguous readable bytes within a single live allocation for `'a` with no
            // concurrent mutation.
            let data =
                unsafe { std::slice::from_raw_parts(start_ptr.cast::<MaybeUninit<u8>>(), min_size) };
            Some(Self { data, row_bytes, rows, abs_stride, flipped })
        }

        /// Constructs a [`PlaneView`] from a [`MaybeUninit<u8>`] slice in unit tests.
        ///
        /// # Safety
        ///
        /// The caller must ensure that `rows > 0`, `row_bytes > 0`, `abs_stride >= row_bytes`,
        /// `(rows - 1) * abs_stride + row_bytes <= isize::MAX as usize`,
        /// `data.len() >= (rows - 1) * abs_stride + row_bytes`, and for every row `r` in
        /// `0..rows`, `data[r * abs_stride .. r * abs_stride + row_bytes]` consists of initialized
        /// `u8` values with no concurrent mutation for `'a`.
        #[cfg(test)]
        pub(super) unsafe fn from_maybe_uninit_for_test(
            data: &'a [MaybeUninit<u8>],
            row_bytes: usize,
            rows: usize,
            abs_stride: usize,
            flipped: bool,
        ) -> Self {
            debug_assert!(rows > 0 && row_bytes > 0 && abs_stride >= row_bytes);
            debug_assert!(data.len() >= (rows - 1) * abs_stride + row_bytes);
            Self { data, row_bytes, rows, abs_stride, flipped }
        }

        pub(super) fn row_bytes(&self) -> usize {
            self.row_bytes
        }

        pub(super) fn row_count(&self) -> usize {
            self.rows
        }

        pub(super) fn rows(&self) -> impl Iterator<Item = &'a [u8]> {
            let split_idx = (self.rows - 1) * self.abs_stride;
            let (body, tail) = self.data.split_at(split_idx);
            let row_bytes = self.row_bytes;
            let assume_init_row = |row: &'a [MaybeUninit<u8>]| {
                // SAFETY: `PlaneView`'s private fields are only constructed by `PlaneView::from_raw`
                // (or `#[cfg(test)]` `from_maybe_uninit_for_test`). By `PlaneView`'s field
                // invariants, `row` (`&c[..row_bytes]` or `&tail[..row_bytes]`) is a subslice of
                // `self.data` whose bytes are all initialized and readable for `'a` with no
                // concurrent mutation, and `row.len() == row_bytes <= isize::MAX`.
                unsafe { std::slice::from_raw_parts(row.as_ptr().cast::<u8>(), row.len()) }
            };
            let last_row = assume_init_row(&tail[..row_bytes]);
            let body_iter = body.chunks_exact(self.abs_stride);
            if self.flipped {
                RowIter::Flipped(
                    std::iter::once(last_row)
                        .chain(body_iter.rev().map(move |c| assume_init_row(&c[..row_bytes]))),
                )
            } else {
                RowIter::Forward(
                    body_iter
                        .map(move |c| assume_init_row(&c[..row_bytes]))
                        .chain(std::iter::once(last_row)),
                )
            }
        }
    }
}

use plane_view::PlaneView;

struct YuvaPlanes<'a> {
    y: PlaneView<'a>,
    u: PlaneView<'a>,
    v: PlaneView<'a>,
    a: Option<PlaneView<'a>>,
}

#[inline(always)]
fn is_yuv_mode(mode: WebpCspMode) -> bool {
    !webp_is_rgb_mode(mode) && mode != WebpCspMode::MODE_LAST
}

/// Extracts and validates an RGB-family plane from `buffer`.
///
/// # Safety
///
/// When `webp_is_rgb_mode(buffer.colorspace)` holds, `buffer.u.rgba` must be the active,
/// initialized union field and its `rgba` pointer must satisfy [`PlaneView::from_raw`]'s
/// `# Safety` preconditions for `row_bytes = width * bytes_per_px` and `rows = height` over `'a`.
unsafe fn extract_rgba_plane<'a>(
    buffer: &'a WebPDecBuffer,
    bytes_per_px: usize,
) -> Option<(usize, usize, PlaneView<'a>)> {
    if !webp_is_rgb_mode(buffer.colorspace) {
        return None;
    }
    let width = usize::try_from(buffer.width).ok().filter(|&w| w > 0)?;
    let height = usize::try_from(buffer.height).ok().filter(|&h| h > 0)?;
    let row_bytes = width.checked_mul(bytes_per_px)?;
    // SAFETY: Caller guarantees `rgba` is the active initialized union field for RGB modes.
    let rgba = unsafe { &buffer.u.rgba };
    // SAFETY: Caller guarantees `rgba.rgba` satisfies `PlaneView::from_raw` for `'a`.
    let plane =
        unsafe { PlaneView::from_raw(rgba.rgba, rgba.stride, rgba.size, row_bytes, height) }?;
    Some((width, height, plane))
}

/// Extracts and validates the YUVA planes from `buffer`.
///
/// # Safety
///
/// When `is_yuv_mode(buffer.colorspace)` holds, `buffer.u.yuva` must be the active, initialized
/// union field and its `y`, `u`, and `v` pointers (plus `a` when
/// `webp_is_alpha_mode(buffer.colorspace)` and `a` is non-null) must satisfy
/// [`PlaneView::from_raw`]'s `# Safety` preconditions for their respective dimensions and strides
/// over `'a`.
unsafe fn extract_yuva_planes<'a>(buffer: &'a WebPDecBuffer) -> Option<YuvaPlanes<'a>> {
    if !is_yuv_mode(buffer.colorspace) {
        return None;
    }
    let width = usize::try_from(buffer.width).ok().filter(|&w| w > 0)?;
    let height = usize::try_from(buffer.height).ok().filter(|&h| h > 0)?;
    let uv_width = width.div_ceil(2);
    let uv_height = height.div_ceil(2);
    // SAFETY: Caller guarantees `yuva` is the active initialized union field for YUV modes.
    let yuv = unsafe { &buffer.u.yuva };
    // SAFETY: Caller guarantees `yuv.y` satisfies `PlaneView::from_raw` for `'a`.
    let y = unsafe { PlaneView::from_raw(yuv.y, yuv.y_stride, yuv.y_size, width, height) }?;
    // SAFETY: Caller guarantees `yuv.u` satisfies `PlaneView::from_raw` for `'a`.
    let u = unsafe { PlaneView::from_raw(yuv.u, yuv.u_stride, yuv.u_size, uv_width, uv_height) }?;
    // SAFETY: Caller guarantees `yuv.v` satisfies `PlaneView::from_raw` for `'a`.
    let v = unsafe { PlaneView::from_raw(yuv.v, yuv.v_stride, yuv.v_size, uv_width, uv_height) }?;
    let a = if webp_is_alpha_mode(buffer.colorspace) && !yuv.a.is_null() {
        // SAFETY: Caller guarantees non-null `yuv.a` satisfies `PlaneView::from_raw` for `'a`.
        Some(unsafe { PlaneView::from_raw(yuv.a, yuv.a_stride, yuv.a_size, width, height) }?)
    } else {
        None
    };
    Some(YuvaPlanes { y, u, v, a })
}

/// Extracts and validates the YUVA alpha plane from `buffer`.
///
/// # Safety
///
/// When `buffer.colorspace == WebpCspMode::MODE_YUVA`, `buffer.u.yuva` must be the active,
/// initialized union field and its `a` pointer (if non-null) must satisfy
/// [`PlaneView::from_raw`]'s `# Safety` preconditions for `row_bytes = width` and `rows = height`
/// over `'a`.
unsafe fn extract_alpha_plane<'a>(
    buffer: &'a WebPDecBuffer,
) -> Option<(usize, usize, PlaneView<'a>)> {
    if buffer.colorspace != WebpCspMode::MODE_YUVA {
        return None;
    }
    let width = usize::try_from(buffer.width).ok().filter(|&w| w > 0)?;
    let height = usize::try_from(buffer.height).ok().filter(|&h| h > 0)?;
    // SAFETY: Caller guarantees `yuva` is the active initialized union field for `MODE_YUVA`.
    let yuv = unsafe { &buffer.u.yuva };
    // SAFETY: Caller guarantees `yuv.a` satisfies `PlaneView::from_raw` for `'a`.
    let plane = unsafe { PlaneView::from_raw(yuv.a, yuv.a_stride, yuv.a_size, width, height) }?;
    Some((width, height, plane))
}

/// Validates `fout` and `buffer`, runs `f` with a borrowed `FileStream` and `&WebPDecBuffer`,
/// and maps `Some(Ok(()))` to `1` and all validation or I/O failures to `0`.
///
/// # Safety
///
/// - If non-null, `fout` must be a valid, open C `FILE*` with no concurrent access and must remain
///   open and unclosed for the duration of this call.
/// - If non-null, `buffer` must be properly aligned, initialized (with a valid `WebpCspMode`
///   discriminant `0..=13` in `colorspace`), and valid for shared reads with no concurrent
///   mutation of `*buffer` for the duration of this call.
unsafe fn with_file_and_buffer(
    fout: *mut FILE,
    buffer: *const WebPDecBuffer,
    f: impl FnOnce(&mut FileStream<'_>, &WebPDecBuffer) -> Option<io::Result<()>>,
) -> c_int {
    // SAFETY: Caller guarantees any non-null `fout` is a valid, open C `FILE*` with no concurrent
    // access and remains open for the duration of this call.
    let Some(mut out) = (unsafe { FileStream::new(fout) }) else {
        return 0;
    };
    if buffer.is_null() {
        return 0;
    }
    // SAFETY: Null was checked above; caller guarantees `buffer` is aligned, initialized (with a
    // valid `WebpCspMode` discriminant in `colorspace`), and valid for shared reads with no
    // concurrent mutation for the duration of this call.
    let buffer_ref = unsafe { &*buffer };
    c_int::from(matches!(f(&mut out, buffer_ref), Some(Ok(()))))
}

mod safe_writers {
    #![forbid(unsafe_code)]

    use super::{PlaneView, YuvaPlanes};
    use std::io::{self, Write};

    pub(super) fn write_plane_rows(
        out: &mut impl Write,
        plane: &PlaneView<'_>,
        pad_odd_width: bool,
    ) -> io::Result<()> {
        let append_zero = pad_odd_width && (plane.row_bytes() & 1) != 0;
        for row in plane.rows() {
            out.write_all(row)?;
            if append_zero {
                out.write_all(&[0])?;
            }
        }
        Ok(())
    }

    pub(super) fn write_ppm_pam(
        out: &mut impl Write,
        width: usize,
        height: usize,
        alpha: bool,
        plane: &PlaneView<'_>,
    ) -> io::Result<()> {
        if alpha {
            write!(
                out,
                "P7\nWIDTH {width}\nHEIGHT {height}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n"
            )?;
        } else {
            write!(out, "P6\n{width} {height}\n255\n")?;
        }
        write_plane_rows(out, plane, false)
    }

    pub(super) fn write_p5_plane(
        out: &mut impl Write,
        header_width: usize,
        height: usize,
        plane: &PlaneView<'_>,
    ) -> io::Result<()> {
        write!(out, "P5\n{header_width} {height}\n255\n")?;
        write_plane_rows(out, plane, false)
    }

    pub(super) fn write_pgm(out: &mut impl Write, yuva: &YuvaPlanes<'_>) -> io::Result<()> {
        let width = yuva.y.row_bytes();
        let pgm_width = width.checked_next_multiple_of(2).ok_or(io::ErrorKind::InvalidInput)?;
        let a_height = yuva.a.as_ref().map_or(0, |a| a.row_count());
        let pgm_height = yuva
            .y
            .row_count()
            .checked_add(yuva.u.row_count())
            .and_then(|h| h.checked_add(a_height))
            .ok_or(io::ErrorKind::InvalidInput)?;

        write!(out, "P5\n{pgm_width} {pgm_height}\n255\n")?;
        write_plane_rows(out, &yuva.y, /* pad_odd_width= */ true)?;
        for (u_row, v_row) in yuva.u.rows().zip(yuva.v.rows()) {
            out.write_all(u_row)?;
            out.write_all(v_row)?;
        }
        if let Some(a) = &yuva.a {
            write_plane_rows(out, a, /* pad_odd_width= */ true)?;
        }
        Ok(())
    }

    pub(super) fn write_yuv(out: &mut impl Write, yuva: &YuvaPlanes<'_>) -> io::Result<()> {
        write_plane_rows(out, &yuva.y, false)?;
        write_plane_rows(out, &yuva.u, false)?;
        write_plane_rows(out, &yuva.v, false)?;
        if let Some(a) = &yuva.a {
            write_plane_rows(out, a, false)?;
        }
        Ok(())
    }
}

//------------------------------------------------------------------------------
// PPM / PAM

/// # Safety
///
/// `fout` and `buffer` must satisfy [`WebPWritePPM`] when `alpha` is `false`, or [`WebPWritePAM`]
/// when `alpha` is `true`.
unsafe fn write_ppm_pam(fout: *mut FILE, buffer: *const WebPDecBuffer, alpha: bool) -> c_int {
    let bytes_per_px = if alpha { 4 } else { 3 };
    let validate_and_write = |out: &mut FileStream<'_>, buffer_ref: &WebPDecBuffer| {
        // SAFETY: Caller guarantees `buffer` satisfies `WebPWritePPM`/`WebPWritePAM` union and
        // plane-memory preconditions.
        let (width, height, plane) = unsafe { extract_rgba_plane(buffer_ref, bytes_per_px) }?;
        Some(safe_writers::write_ppm_pam(out, width, height, alpha, &plane))
    };
    // SAFETY: Caller guarantees `fout` and `buffer` satisfy `WebPWritePPM`/`WebPWritePAM` `FILE*`
    // and `WebPDecBuffer` header preconditions.
    unsafe { with_file_and_buffer(fout, buffer, validate_and_write) }
}

/// Save to PPM format (RGB, no alpha).
///
/// # Safety
///
/// For the duration of this call:
/// - if non-null, `fout` must be a valid, open C `FILE*` with no concurrent access and must remain
///   open and unclosed;
/// - if non-null, `buffer` must be properly aligned, initialized (with `colorspace` holding a
///   valid `WEBP_CSP_MODE` value `0..=13`), and valid for shared reads with no concurrent mutation
///   of `*buffer` or its active pixel plane, and `buffer.u.rgba` must be the active initialized
///   union field whenever `webp_is_rgb_mode(buffer.colorspace)` holds;
/// - when `width > 0`, `height > 0`, `|stride| >= width * 3`, and `size >= (height - 1) * |stride|
///   + width * 3`, `u.rgba.rgba` (if non-null) must lie within a single live allocation covering
///   `(height - 1) * stride + width * 3` readable bytes forward when `stride >= 0`, or
///   `(height - 1) * |stride|` backward and `width * 3` forward when `stride < 0`, with the
///   active `width * 3` bytes of every row initialized (inter-row padding may be uninitialized).
// SAFETY: Symbol name (`WebPWritePPM` or `R_WebPWritePPM` under `capi_prefix`) is globally unique
// in the final linked artifact and matches `imageio/image_enc.h`'s unprefixed declaration.
#[unsafe(export_name = prefix!(WebPWritePPM))]
pub unsafe extern "C" fn WebPWritePPM(fout: *mut FILE, buffer: *const WebPDecBuffer) -> c_int {
    // SAFETY: Caller guarantees `fout` and `buffer` satisfy `WebPWritePPM`'s `# Safety` contract.
    unsafe { write_ppm_pam(fout, buffer, false) }
}

/// Save to PAM format (PPM + alpha).
///
/// # Safety
///
/// For the duration of this call:
/// - if non-null, `fout` must be a valid, open C `FILE*` with no concurrent access and must remain
///   open and unclosed;
/// - if non-null, `buffer` must be properly aligned, initialized (with `colorspace` holding a
///   valid `WEBP_CSP_MODE` value `0..=13`), and valid for shared reads with no concurrent mutation
///   of `*buffer` or its active pixel plane, and `buffer.u.rgba` must be the active initialized
///   union field whenever `webp_is_rgb_mode(buffer.colorspace)` holds;
/// - when `width > 0`, `height > 0`, `|stride| >= width * 4`, and `size >= (height - 1) * |stride|
///   + width * 4`, `u.rgba.rgba` (if non-null) must lie within a single live allocation covering
///   `(height - 1) * stride + width * 4` readable bytes forward when `stride >= 0`, or
///   `(height - 1) * |stride|` backward and `width * 4` forward when `stride < 0`, with the
///   active `width * 4` bytes of every row initialized (inter-row padding may be uninitialized).
// SAFETY: Symbol name (`WebPWritePAM` or `R_WebPWritePAM` under `capi_prefix`) is globally unique
// in the final linked artifact and matches `imageio/image_enc.h`'s unprefixed declaration.
#[unsafe(export_name = prefix!(WebPWritePAM))]
pub unsafe extern "C" fn WebPWritePAM(fout: *mut FILE, buffer: *const WebPDecBuffer) -> c_int {
    // SAFETY: Caller guarantees `fout` and `buffer` satisfy `WebPWritePAM`'s `# Safety` contract.
    unsafe { write_ppm_pam(fout, buffer, true) }
}

//------------------------------------------------------------------------------
// Raw PGM

/// Save 16b mode (RGBA4444, RGB565, ...) for debugging purpose.
///
/// # Safety
///
/// For the duration of this call:
/// - if non-null, `fout` must be a valid, open C `FILE*` with no concurrent access and must remain
///   open and unclosed;
/// - if non-null, `buffer` must be properly aligned, initialized (with `colorspace` holding a
///   valid `WEBP_CSP_MODE` value `0..=13`), and valid for shared reads with no concurrent mutation
///   of `*buffer` or its active pixel plane, and `buffer.u.rgba` must be the active initialized
///   union field whenever `webp_is_rgb_mode(buffer.colorspace)` holds;
/// - when `width > 0`, `height > 0`, `|stride| >= width * 2`, and `size >= (height - 1) * |stride|
///   + width * 2`, `u.rgba.rgba` (if non-null) must lie within a single live allocation covering
///   `(height - 1) * stride + width * 2` readable bytes forward when `stride >= 0`, or
///   `(height - 1) * |stride|` backward and `width * 2` forward when `stride < 0`, with the
///   active `width * 2` bytes of every row initialized (inter-row padding may be uninitialized).
// SAFETY: Symbol name (`WebPWrite16bAsPGM` or `R_WebPWrite16bAsPGM` under `capi_prefix`) is
// globally unique in the final linked artifact and matches `imageio/image_enc.h`'s unprefixed
// declaration.
#[unsafe(export_name = prefix!(WebPWrite16bAsPGM))]
pub unsafe extern "C" fn WebPWrite16bAsPGM(fout: *mut FILE, buffer: *const WebPDecBuffer) -> c_int {
    let validate_and_write = |out: &mut FileStream<'_>, buffer_ref: &WebPDecBuffer| {
        // SAFETY: Caller guarantees `buffer` satisfies `WebPWrite16bAsPGM`'s union and
        // plane-memory preconditions.
        let (_, height, plane) = unsafe { extract_rgba_plane(buffer_ref, 2) }?;
        Some(safe_writers::write_p5_plane(out, plane.row_bytes(), height, &plane))
    };
    // SAFETY: Caller guarantees `fout` and `buffer` satisfy `WebPWrite16bAsPGM`'s `FILE*` and
    // `WebPDecBuffer` header preconditions.
    unsafe { with_file_and_buffer(fout, buffer, validate_and_write) }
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

/// Save as BMP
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

/// Save as TIFF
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

/// Save the alpha plane (only) as a PGM.
///
/// Returns `0` unless `buffer.colorspace == WebpCspMode::MODE_YUVA` and `u.yuva.a` is non-null.
///
/// # Safety
///
/// For the duration of this call:
/// - if non-null, `fout` must be a valid, open C `FILE*` with no concurrent access and must remain
///   open and unclosed;
/// - if non-null, `buffer` must be properly aligned, initialized (with `colorspace` holding a
///   valid `WEBP_CSP_MODE` value `0..=13`), and valid for shared reads with no concurrent mutation
///   of `*buffer` or its alpha plane, and `buffer.u.yuva` must be the active initialized union
///   field whenever `buffer.colorspace == WebpCspMode::MODE_YUVA`;
/// - when `width > 0`, `height > 0`, `|a_stride| >= width`, and `a_size >= (height - 1) *
///   |a_stride| + width`, `u.yuva.a` (if non-null) must lie within a single live allocation covering
///   `(height - 1) * a_stride + width` readable bytes forward when `a_stride >= 0`, or
///   `(height - 1) * |a_stride|` backward and `width` forward when `a_stride < 0`, with the active
///   `width` bytes of every row initialized (inter-row padding may be uninitialized).
// SAFETY: Symbol name (`WebPWriteAlphaPlane` or `R_WebPWriteAlphaPlane` under `capi_prefix`) is
// globally unique in the final linked artifact and matches `imageio/image_enc.h`'s unprefixed
// declaration.
#[unsafe(export_name = prefix!(WebPWriteAlphaPlane))]
pub unsafe extern "C" fn WebPWriteAlphaPlane(
    fout: *mut FILE,
    buffer: *const WebPDecBuffer,
) -> c_int {
    let validate_and_write = |out: &mut FileStream<'_>, buffer_ref: &WebPDecBuffer| {
        // SAFETY: Caller guarantees `buffer` satisfies `WebPWriteAlphaPlane`'s union and
        // plane-memory preconditions.
        let (width, height, plane) = unsafe { extract_alpha_plane(buffer_ref) }?;
        Some(safe_writers::write_p5_plane(out, width, height, &plane))
    };
    // SAFETY: Caller guarantees `fout` and `buffer` satisfy `WebPWriteAlphaPlane`'s `FILE*` and
    // `WebPDecBuffer` header preconditions.
    unsafe { with_file_and_buffer(fout, buffer, validate_and_write) }
}

//------------------------------------------------------------------------------
// PGM with IMC4 layout

/// Save YUV samples as PGM format (using IMC4 layout).
/// See: <https://www.fourcc.org/yuv.php#IMC4>.
/// (very convenient format for viewing the samples, esp. for odd dimensions).
///
/// # Safety
///
/// For the duration of this call:
/// - if non-null, `fout` must be a valid, open C `FILE*` with no concurrent access and must remain
///   open and unclosed;
/// - if non-null, `buffer` must be properly aligned, initialized (with `colorspace` holding a
///   valid `WEBP_CSP_MODE` value `0..=13`), and valid for shared reads with no concurrent mutation
///   of `*buffer` or its active pixel planes, and `buffer.u.yuva` must be the active initialized
///   union field whenever `colorspace` is `MODE_YUV` or `MODE_YUVA`;
/// - each active `u.yuva` plane (`y` and `a` when `colorspace == MODE_YUVA` and non-null, of width
///   `width` and height `height`; `u` and `v` of width `width.div_ceil(2)` and height
///   `height.div_ceil(2)`) whose geometry and size pass validation must lie within a single live
///   allocation covering `(rows - 1) * stride + row_bytes` readable bytes forward when `stride >=
///   0`, or `(rows - 1) * |stride|` backward and `row_bytes` forward when `stride < 0`, with the
///   active `row_bytes` bytes of every row initialized (inter-row padding may be uninitialized).
// SAFETY: Symbol name (`WebPWritePGM` or `R_WebPWritePGM` under `capi_prefix`) is globally unique
// in the final linked artifact and matches `imageio/image_enc.h`'s unprefixed declaration.
#[unsafe(export_name = prefix!(WebPWritePGM))]
pub unsafe extern "C" fn WebPWritePGM(fout: *mut FILE, buffer: *const WebPDecBuffer) -> c_int {
    let validate_and_write = |out: &mut FileStream<'_>, buffer_ref: &WebPDecBuffer| {
        // SAFETY: Caller guarantees `buffer` satisfies `WebPWritePGM`'s union and plane-memory
        // preconditions.
        let yuva = unsafe { extract_yuva_planes(buffer_ref) }?;
        Some(safe_writers::write_pgm(out, &yuva))
    };
    // SAFETY: Caller guarantees `fout` and `buffer` satisfy `WebPWritePGM`'s `FILE*` and
    // `WebPDecBuffer` header preconditions.
    unsafe { with_file_and_buffer(fout, buffer, validate_and_write) }
}

//------------------------------------------------------------------------------
// Raw YUV(A) planes

/// Save YUV(A) planes sequentially (raw dump).
///
/// # Safety
///
/// For the duration of this call:
/// - if non-null, `fout` must be a valid, open C `FILE*` with no concurrent access and must remain
///   open and unclosed;
/// - if non-null, `buffer` must be properly aligned, initialized (with `colorspace` holding a
///   valid `WEBP_CSP_MODE` value `0..=13`), and valid for shared reads with no concurrent mutation
///   of `*buffer` or its active pixel planes, and `buffer.u.yuva` must be the active initialized
///   union field whenever `colorspace` is `MODE_YUV` or `MODE_YUVA`;
/// - each active `u.yuva` plane (`y` and `a` when `colorspace == MODE_YUVA` and non-null, of width
///   `width` and height `height`; `u` and `v` of width `width.div_ceil(2)` and height
///   `height.div_ceil(2)`) whose geometry and size pass validation must lie within a single live
///   allocation covering `(rows - 1) * stride + row_bytes` readable bytes forward when `stride >=
///   0`, or `(rows - 1) * |stride|` backward and `row_bytes` forward when `stride < 0`, with the
///   active `row_bytes` bytes of every row initialized (inter-row padding may be uninitialized).
// SAFETY: Symbol name (`WebPWriteYUV` or `R_WebPWriteYUV` under `capi_prefix`) is globally unique
// in the final linked artifact and matches `imageio/image_enc.h`'s unprefixed declaration.
#[unsafe(export_name = prefix!(WebPWriteYUV))]
pub unsafe extern "C" fn WebPWriteYUV(fout: *mut FILE, buffer: *const WebPDecBuffer) -> c_int {
    let validate_and_write = |out: &mut FileStream<'_>, buffer_ref: &WebPDecBuffer| {
        // SAFETY: Caller guarantees `buffer` satisfies `WebPWriteYUV`'s union and plane-memory
        // preconditions.
        let yuva = unsafe { extract_yuva_planes(buffer_ref) }?;
        Some(safe_writers::write_yuv(out, &yuva))
    };
    // SAFETY: Caller guarantees `fout` and `buffer` satisfy `WebPWriteYUV`'s `FILE*` and
    // `WebPDecBuffer` header preconditions.
    unsafe { with_file_and_buffer(fout, buffer, validate_and_write) }
}

//------------------------------------------------------------------------------
// Generic top-level call

/// General all-purpose call.
/// Most formats expect a 'buffer' containing RGBA-like samples, except
/// RAW_YUV, YUV and YUVA formats.
/// If 'out_file_name' is "-", data is saved to stdout.
/// Returns false if an error occurred, true otherwise.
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
        needs_open_file = if format != WebPOutputFileFormat::PNG
            && format != WebPOutputFileFormat::RGBA
            && format != WebPOutputFileFormat::BGRA
            && format != WebPOutputFileFormat::ARGB
            && format != WebPOutputFileFormat::rgbA
            && format != WebPOutputFileFormat::bgrA
            && format != WebPOutputFileFormat::Argb
        {
            1
        } else {
            0
        };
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
    use std::mem::MaybeUninit;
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
        let expected_header = b"P5\n2 2\n255\n";
        expect_true!(data.starts_with(expected_header));
        expect_eq!(&data[expected_header.len()..], &a[..]);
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

    #[gtest]
    fn test_write_pgm_and_yuv_mode_yuv_ignores_alpha_pointer() -> Result<()> {
        let mut y = [10u8, 20, 30, 40];
        let mut u = [50u8];
        let mut v = [60u8];
        let mut dummy_a = [0xcdu8];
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
            Some(&mut dummy_a),
            0,
        );

        let pgm_path = format!("/tmp/test_imc4_mode_yuv_alpha_{}.pgm", std::process::id());
        let c_pgm_path = CString::new(pgm_path.clone()).unwrap();
        let fout_pgm = unsafe { wfopen(c_pgm_path.as_ptr(), c"wb") };
        verify_ne!(fout_pgm, null_mut())?;
        let ok_pgm = unsafe { WebPWritePGM(fout_pgm, &buffer) };
        unsafe { fclose(fout_pgm) };
        expect_eq!(ok_pgm, 1);
        let pgm_data = std::fs::read(&pgm_path).unwrap();
        expect_true!(pgm_data.starts_with(b"P5\n2 3\n255\n"));
        expect_eq!(pgm_data.len(), b"P5\n2 3\n255\n".len() + 4 + 2);
        let _ = std::fs::remove_file(&pgm_path);

        let yuv_path = format!("/tmp/test_raw_yuv_mode_yuv_alpha_{}.yuv", std::process::id());
        let c_yuv_path = CString::new(yuv_path.clone()).unwrap();
        let fout_yuv = unsafe { wfopen(c_yuv_path.as_ptr(), c"wb") };
        verify_ne!(fout_yuv, null_mut())?;
        let ok_yuv = unsafe { WebPWriteYUV(fout_yuv, &buffer) };
        unsafe { fclose(fout_yuv) };
        expect_eq!(ok_yuv, 1);
        let yuv_data = std::fs::read(&yuv_path).unwrap();
        expect_eq!(yuv_data.len(), 4 + 1 + 1);
        let _ = std::fs::remove_file(&yuv_path);
        Ok(())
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

    #[gtest]
    fn test_safe_writers_padded_flipped_and_odd_yuva() -> Result<()> {
        // Padded positive stride PPM (2x2 RGB, stride 8, last row tight at offset 8 + 6 = 14) with
        // uninitialized inter-row padding bytes.
        let rgb = [
            MaybeUninit::new(1),
            MaybeUninit::new(2),
            MaybeUninit::new(3),
            MaybeUninit::new(4),
            MaybeUninit::new(5),
            MaybeUninit::new(6),
            MaybeUninit::uninit(),
            MaybeUninit::uninit(),
            MaybeUninit::new(7),
            MaybeUninit::new(8),
            MaybeUninit::new(9),
            MaybeUninit::new(10),
            MaybeUninit::new(11),
            MaybeUninit::new(12),
        ];
        // SAFETY: Both active 6-byte rows at offsets 0..6 and 8..14 are initialized.
        let ppm_plane = unsafe { PlaneView::from_maybe_uninit_for_test(&rgb, 6, 2, 8, false) };
        let mut ppm_out = Vec::new();
        safe_writers::write_ppm_pam(&mut ppm_out, 2, 2, false, &ppm_plane).or_fail()?;
        expect_eq!(ppm_out, b"P6\n2 2\n255\n\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c");

        // Flipped negative stride + odd-width 3x3 YUVA -> IMC4 PGM + raw YUV.
        let y_buf = [7u8, 8, 9, 0xee, 4, 5, 6, 0xee, 1, 2, 3].map(MaybeUninit::new);
        let u_buf = [20u8, 21, 0xcc, 10, 11].map(MaybeUninit::new);
        let v_buf = [40u8, 41, 0xdd, 30, 31].map(MaybeUninit::new);
        let a_buf = [87u8, 88, 89, 0xff, 84, 85, 86, 0xff, 81, 82, 83].map(MaybeUninit::new);
        // SAFETY: All four test arrays have every byte initialized and satisfy the plane strides.
        let yuva = unsafe {
            YuvaPlanes {
                y: PlaneView::from_maybe_uninit_for_test(&y_buf, 3, 3, 4, true),
                u: PlaneView::from_maybe_uninit_for_test(&u_buf, 2, 2, 3, true),
                v: PlaneView::from_maybe_uninit_for_test(&v_buf, 2, 2, 3, true),
                a: Some(PlaneView::from_maybe_uninit_for_test(&a_buf, 3, 3, 4, true)),
            }
        };

        let mut pgm_out = Vec::new();
        safe_writers::write_pgm(&mut pgm_out, &yuva).or_fail()?;
        let mut expected_pgm = b"P5\n4 8\n255\n".to_vec();
        expected_pgm.extend_from_slice(&[
            1, 2, 3, 0, // Y row 0 + odd-width pad
            4, 5, 6, 0, // Y row 1 + odd-width pad
            7, 8, 9, 0, // Y row 2 + odd-width pad
            10, 11, 30, 31, // UV row 0
            20, 21, 40, 41, // UV row 1
            81, 82, 83, 0, // A row 0 + odd-width pad
            84, 85, 86, 0, // A row 1 + odd-width pad
            87, 88, 89, 0, // A row 2 + odd-width pad
        ]);
        expect_eq!(pgm_out, expected_pgm);

        let mut yuv_out = Vec::new();
        safe_writers::write_yuv(&mut yuv_out, &yuva).or_fail()?;
        expect_eq!(
            yuv_out,
            [
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 30, 31, 40, 41, 81, 82, 83, 84, 85, 86,
                87, 88, 89
            ]
        );
        Ok(())
    }

    #[gtest]
    fn test_ffi_validation_rejects_invalid_buffers_and_supports_negative_stride() -> Result<()> {
        let path = format!("/tmp/test_ffi_bounds_{}.bin", std::process::id());
        let c_path = CString::new(path.clone()).unwrap();
        // SAFETY: `c_path` and `c"wb"` are valid NUL-terminated C strings.
        let fout = unsafe { wfopen(c_path.as_ptr(), c"wb") };
        verify_ne!(fout, null_mut())?;

        // Invalid dimensions (width <= 0, height <= 0), |stride| < row_bytes, and mismatched union
        // variants must return 0.
        let mut rgba = [1u8; 16];
        let zero_w = make_test_rgba_buffer(0, 2, WebpCspMode::MODE_RGB, &mut rgba, 6);
        let neg_w = make_test_rgba_buffer(-2, 2, WebpCspMode::MODE_RGB, &mut rgba, 6);
        let zero_h = make_test_rgba_buffer(2, 0, WebpCspMode::MODE_RGB, &mut rgba, 6);
        let neg_h = make_test_rgba_buffer(2, -2, WebpCspMode::MODE_RGB, &mut rgba, 6);
        let zero_stride = make_test_rgba_buffer(2, 1, WebpCspMode::MODE_RGB, &mut rgba, 0);
        let short_stride = make_test_rgba_buffer(2, 2, WebpCspMode::MODE_RGB, &mut rgba, 5);
        let mut small_rgba = [1u8; 11];
        let small_rgb_buf =
            make_test_rgba_buffer(2, 2, WebpCspMode::MODE_RGB, &mut small_rgba, 6);
        let wrong_yuv = make_test_rgba_buffer(2, 2, WebpCspMode::MODE_RGB, &mut rgba, 6);
        // SAFETY: `fout` is open and each `WebPDecBuffer` is initialized with valid union tag.
        unsafe {
            expect_eq!(WebPWritePPM(fout, &zero_w), 0);
            expect_eq!(WebPWrite16bAsPGM(fout, &neg_w), 0);
            expect_eq!(WebPWritePPM(fout, &zero_h), 0);
            expect_eq!(WebPWritePAM(fout, &neg_h), 0);
            expect_eq!(WebPWritePPM(fout, &zero_stride), 0);
            expect_eq!(WebPWritePPM(fout, &short_stride), 0);
            expect_eq!(WebPWritePPM(fout, &small_rgb_buf), 0);
            expect_eq!(WebPWritePGM(fout, &wrong_yuv), 0);
            expect_eq!(WebPWriteYUV(fout, &wrong_yuv), 0);
            expect_eq!(WebPWriteAlphaPlane(fout, &wrong_yuv), 0);
        }

        let mut y = [1u8; 4];
        let mut u = [2u8; 1];
        let mut v = [3u8; 1];
        let mut yuv_dummy_a = [9u8; 4];
        let wrong_rgb = make_test_yuva_buffer(
            2,
            2,
            WebpCspMode::MODE_YUV,
            &mut y,
            2,
            &mut u,
            1,
            &mut v,
            1,
            Some(&mut yuv_dummy_a),
            2,
        );
        // SAFETY: `fout` is open and `wrong_rgb` is an initialized `MODE_YUV` buffer.
        unsafe {
            expect_eq!(WebPWritePPM(fout, &wrong_rgb), 0);
            expect_eq!(WebPWriteAlphaPlane(fout, &wrong_rgb), 0);
        }

        // Truncated plane size and invalid stride (including c_int::MIN) across Y, U, V, A must
        // return 0.
        let mut yuv_zero_h = make_test_yuva_buffer(
            2,
            0,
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
        let mut valid_yuv_bad_stride = make_test_yuva_buffer(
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
        let mut small_y = [1u8; 3];
        let small_y_buf = make_test_yuva_buffer(
            2,
            2,
            WebpCspMode::MODE_YUV,
            &mut small_y,
            2,
            &mut u,
            1,
            &mut v,
            1,
            None,
            0,
        );
        let mut y3 = [1u8; 9];
        let mut u3_short = [2u8; 3];
        let mut v3 = [3u8; 4];
        let small_u_buf = make_test_yuva_buffer(
            3,
            3,
            WebpCspMode::MODE_YUV,
            &mut y3,
            3,
            &mut u3_short,
            2,
            &mut v3,
            2,
            None,
            0,
        );
        let mut u3 = [2u8; 4];
        let mut v3_short = [3u8; 3];
        let small_v_buf = make_test_yuva_buffer(
            3,
            3,
            WebpCspMode::MODE_YUV,
            &mut y3,
            3,
            &mut u3,
            2,
            &mut v3_short,
            2,
            None,
            0,
        );
        let mut small_a = [4u8; 3];
        let mut small_yuva = make_test_yuva_buffer(
            2,
            2,
            WebpCspMode::MODE_YUVA,
            &mut y,
            2,
            &mut u,
            1,
            &mut v,
            1,
            Some(&mut small_a),
            2,
        );
        // SAFETY: `fout` is open and each buffer has initialized fields matching its `colorspace`.
        unsafe {
            expect_eq!(WebPWritePGM(fout, &yuv_zero_h), 0);
            yuv_zero_h.height = -1;
            expect_eq!(WebPWriteYUV(fout, &yuv_zero_h), 0);
            expect_eq!(WebPWriteYUV(fout, &small_y_buf), 0);
            expect_eq!(WebPWriteYUV(fout, &small_u_buf), 0);
            expect_eq!(WebPWritePGM(fout, &small_v_buf), 0);
            expect_eq!(WebPWritePGM(fout, &small_yuva), 0);
            expect_eq!(WebPWriteYUV(fout, &small_yuva), 0);
            expect_eq!(WebPWriteAlphaPlane(fout, &small_yuva), 0);

            valid_yuv_bad_stride.u.yuva.y_stride = c_int::MIN;
            expect_eq!(WebPWriteYUV(fout, &valid_yuv_bad_stride), 0);
            valid_yuv_bad_stride.u.yuva.y_stride = 1;
            expect_eq!(WebPWriteYUV(fout, &valid_yuv_bad_stride), 0);
            valid_yuv_bad_stride.u.yuva.y_stride = 2;
            valid_yuv_bad_stride.u.yuva.u_stride = 0;
            expect_eq!(WebPWritePGM(fout, &valid_yuv_bad_stride), 0);
            valid_yuv_bad_stride.u.yuva.u_stride = 1;
            valid_yuv_bad_stride.u.yuva.v_stride = 0;
            expect_eq!(WebPWritePGM(fout, &valid_yuv_bad_stride), 0);

            small_yuva.u.yuva.a_size = 4;
            small_yuva.u.yuva.a_stride = 1;
            expect_eq!(WebPWriteAlphaPlane(fout, &small_yuva), 0);
        }

        // Padded positive stride whose last row is tight (`size = (rows - 1) * stride + row_bytes
        // < rows * stride`) succeeds through FFI.
        let mut tight_rgb = [1u8, 2, 3, 4, 5, 6, 0xaa, 0xbb, 7, 8, 9, 10, 11, 12];
        let tight_rgb_buf =
            make_test_rgba_buffer(2, 2, WebpCspMode::MODE_RGB, &mut tight_rgb, 8);
        expect_eq!(unsafe { WebPWritePPM(fout, &tight_rgb_buf) }, 1);
        // SAFETY: `fout` was opened by `wfopen` and has not been closed yet.
        unsafe { fclose(fout) };
        let tight_written = std::fs::read(&path).unwrap();
        expect_eq!(
            tight_written,
            b"P6\n2 2\n255\n\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c"
        );

        // Read-only FILE* stream fails writes and returns 0 across all writers.
        // SAFETY: `c_path` was just written and `c"rb"` is valid.
        let ro_fout = unsafe { wfopen(c_path.as_ptr(), c"rb") };
        verify_ne!(ro_fout, null_mut())?;
        let valid_yuv_buf = make_test_yuva_buffer(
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
        let mut full_a = [4u8; 4];
        let valid_yuva_buf = make_test_yuva_buffer(
            2,
            2,
            WebpCspMode::MODE_YUVA,
            &mut y,
            2,
            &mut u,
            1,
            &mut v,
            1,
            Some(&mut full_a),
            2,
        );
        // SAFETY: `ro_fout` is an open read-only stream and all buffers are valid.
        unsafe {
            expect_eq!(WebPWritePPM(ro_fout, &tight_rgb_buf), 0);
            expect_eq!(WebPWritePGM(ro_fout, &valid_yuv_buf), 0);
            expect_eq!(WebPWriteYUV(ro_fout, &valid_yuv_buf), 0);
            expect_eq!(WebPWriteAlphaPlane(ro_fout, &valid_yuva_buf), 0);
            fclose(ro_fout);
        }

        // Accepted negative strides through FFI for RGB, PAM, 16b, AlphaPlane, PGM, and YUV
        // (including multi-row U/V/A planes and 3x3 odd-width YUVA padding).
        let write_and_read = |f: unsafe extern "C" fn(*mut FILE, *const WebPDecBuffer) -> c_int,
                              buf: &WebPDecBuffer|
         -> Result<Vec<u8>> {
            // SAFETY: `c_path` and `c"wb"` are valid.
            let out = unsafe { wfopen(c_path.as_ptr(), c"wb") };
            verify_ne!(out, null_mut())?;
            // SAFETY: `out` is open and `buf` satisfies `f`'s `# Safety` contract.
            let ok = unsafe { f(out, buf) };
            // SAFETY: `out` is open.
            unsafe { fclose(out) };
            verify_eq!(ok, 1)?;
            Ok(std::fs::read(&path).unwrap())
        };

        // Flipped 2x2 RGB (stride -8, top row at offset 8).
        let mut flipped_rgb = [7u8, 8, 9, 10, 11, 12, 0xaa, 0xbb, 1, 2, 3, 4, 5, 6];
        let mut flipped_rgb_buf =
            make_test_rgba_buffer(2, 2, WebpCspMode::MODE_RGB, &mut flipped_rgb, -8);
        // SAFETY: offset 8 points to row 0 with 6 bytes forward and 8 bytes backward.
        unsafe { flipped_rgb_buf.u.rgba.rgba = flipped_rgb.as_mut_ptr().add(8) };
        expect_eq!(
            write_and_read(WebPWritePPM, &flipped_rgb_buf)?,
            b"P6\n2 2\n255\n\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c"
        );

        // Flipped 1x2 PAM (stride -5, top row at offset 5).
        let mut flipped_pam = [5u8, 6, 7, 8, 0xcc, 1, 2, 3, 4];
        let mut flipped_pam_buf =
            make_test_rgba_buffer(1, 2, WebpCspMode::MODE_RGBA, &mut flipped_pam, -5);
        // SAFETY: offset 5 points to row 0 with 4 bytes forward and 5 bytes backward.
        unsafe { flipped_pam_buf.u.rgba.rgba = flipped_pam.as_mut_ptr().add(5) };
        expect_eq!(
            write_and_read(WebPWritePAM, &flipped_pam_buf)?,
            b"P7\nWIDTH 1\nHEIGHT 2\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n\x01\x02\x03\x04\x05\x06\x07\x08"
        );

        // Flipped 1x2 16b PGM (stride -3, top row at offset 3).
        let mut flipped_16b = [0x33u8, 0x44, 0xee, 0x11, 0x22];
        let mut flipped_16b_buf =
            make_test_rgba_buffer(1, 2, WebpCspMode::MODE_RGB_565, &mut flipped_16b, -3);
        // SAFETY: offset 3 points to row 0 with 2 bytes forward and 3 bytes backward.
        unsafe { flipped_16b_buf.u.rgba.rgba = flipped_16b.as_mut_ptr().add(3) };
        expect_eq!(
            write_and_read(WebPWrite16bAsPGM, &flipped_16b_buf)?,
            b"P5\n2 2\n255\n\x11\x22\x33\x44"
        );

        // Flipped 3x3 MODE_YUVA with padded strides across all 4 planes -> PGM, YUV, AlphaPlane.
        let mut fy = [7u8, 8, 9, 0xee, 4, 5, 6, 0xee, 1, 2, 3];
        let mut fu = [20u8, 21, 0xcc, 10, 11];
        let mut fv = [40u8, 41, 0xdd, 30, 31];
        let mut fa = [87u8, 88, 89, 0xff, 84, 85, 86, 0xff, 81, 82, 83];
        let mut flipped_yuva = make_test_yuva_buffer(
            3,
            3,
            WebpCspMode::MODE_YUVA,
            &mut fy,
            -4,
            &mut fu,
            -3,
            &mut fv,
            -3,
            Some(&mut fa),
            -4,
        );
        // SAFETY: Each top-row offset lies within its backing array with full backward span.
        unsafe {
            flipped_yuva.u.yuva.y = fy.as_mut_ptr().add(8);
            flipped_yuva.u.yuva.u = fu.as_mut_ptr().add(3);
            flipped_yuva.u.yuva.v = fv.as_mut_ptr().add(3);
            flipped_yuva.u.yuva.a = fa.as_mut_ptr().add(8);
        }
        let mut expected_pgm = b"P5\n4 8\n255\n".to_vec();
        expected_pgm.extend_from_slice(&[
            1, 2, 3, 0, 4, 5, 6, 0, 7, 8, 9, 0, // Y + odd-width pad
            10, 11, 30, 31, 20, 21, 40, 41, // interleaved UV
            81, 82, 83, 0, 84, 85, 86, 0, 87, 88, 89, 0, // A + odd-width pad
        ]);
        expect_eq!(write_and_read(WebPWritePGM, &flipped_yuva)?, expected_pgm);
        expect_eq!(
            write_and_read(WebPWriteYUV, &flipped_yuva)?,
            [
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 30, 31, 40, 41, 81, 82, 83, 84, 85, 86,
                87, 88, 89
            ]
        );
        expect_eq!(
            write_and_read(WebPWriteAlphaPlane, &flipped_yuva)?,
            b"P5\n3 3\n255\n\x51\x52\x53\x54\x55\x56\x57\x58\x59"
        );

        let _ = std::fs::remove_file(&path);
        Ok(())
    }
}
