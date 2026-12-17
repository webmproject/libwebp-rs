// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Utility functions used by the image decoders.

#[cfg(target_os = "windows")]
use libc::c_uint;
use libc::{
    c_char, c_int, c_void, fclose, feof, ferror, fread, free, fseek, ftell, fwrite, realloc,
    size_t, FILE, SEEK_END, SEEK_SET,
};
use std::ptr::{null, null_mut};
use webp_rs::webp::types::{WebPFree, WebPMalloc};

// -----------------------------------------------------------------------------
// File I/O

/// Reopen file in binary (O_BINARY) mode.
/// Returns 'file' on success, NULL otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ImgIoUtilSetBinaryMode(file: *mut FILE) -> *mut FILE {
    #[cfg(target_os = "windows")]
    unsafe {
        if _setmode(_fileno(file), _O_BINARY) == -1 {
            libc::fprintf(get_stderr(), c"Failed to reopen file in O_BINARY mode.\n".as_ptr());
            return null_mut();
        }
    }
    file
}

/// Same as ImgIoUtilReadFile(), but reads until EOF from stdin instead.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ImgIoUtilReadFromStdin(
    data: *mut *const u8,
    data_size: *mut size_t,
) -> c_int {
    const K_BLOCK_SIZE: size_t = 16384; // default initial size
    let mut max_size: size_t = 0;
    let mut size: size_t = 0;
    let mut input: *mut u8 = null_mut();

    if data.is_null() || data_size.is_null() {
        return 0;
    }
    unsafe {
        *data = null_mut();
        *data_size = 0;
    }

    if unsafe { ImgIoUtilSetBinaryMode(get_stdin()) }.is_null() {
        return 0;
    }

    let mut error = false;
    while unsafe { feof(get_stdin()) } == 0 {
        // We double the buffer size each time and read as much as possible.
        let extra_size: size_t = if max_size == 0 { K_BLOCK_SIZE } else { max_size };
        // Leave room for the terminating '\0' without wrapping the allocation size.
        if max_size >= (!0usize) - extra_size {
            error = true;
            break;
        }
        // we allocate one extra byte for the \0 terminator
        let new_data: *mut c_void =
            unsafe { realloc(input as *mut c_void, max_size + extra_size + 1) };
        if new_data.is_null() {
            error = true;
            break;
        }
        input = new_data as *mut u8;
        max_size += extra_size;
        size += unsafe { fread(input.add(size) as *mut c_void, 1, extra_size, get_stdin()) };
        if size < max_size {
            break;
        }
    }
    if !error && unsafe { ferror(get_stdin()) } != 0 {
        error = true;
    }
    if error {
        unsafe {
            free(input as *mut c_void);
            libc::fprintf(get_stderr(), c"Could not read from stdin\n".as_ptr());
        }
        return 0;
    }
    if !input.is_null() {
        unsafe { *input.add(size) = 0 }; // convenient 0-terminator
    }
    unsafe {
        *data = input;
        *data_size = size;
    }
    1
}

/// Allocates storage for entire file 'file_name' and returns contents and
/// size in 'data' and 'data_size'. Returns 1 on success, 0 otherwise.
/// '*data' should be deleted using WebPFree().
/// Note: for convenience, the data will be null-terminated with an extra
/// byte (not accounted for in *data_size), in case the file is text and
/// intended to be used as a C-string.
/// If 'file_name' is NULL or equal to "-", input is read from stdin by
/// calling the function ImgIoUtilReadFromStdin().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ImgIoUtilReadFile(
    file_name: *const c_char,
    data: *mut *const u8,
    data_size: *mut size_t,
) -> c_int {
    let ok: c_int;
    let file_data: *mut u8;
    let file_size: size_t;
    let in_file: *mut FILE;
    let from_stdin: c_int =
        if file_name.is_null() || unsafe { wstrcmp(file_name, c"-") } == 0 { 1 } else { 0 };

    if from_stdin != 0 {
        return unsafe { ImgIoUtilReadFromStdin(data, data_size) };
    }

    if data.is_null() || data_size.is_null() {
        return 0;
    }
    unsafe {
        *data = null_mut();
        *data_size = 0;
    }

    in_file = unsafe { wfopen(file_name, c"rb") };
    if in_file.is_null() {
        unsafe {
            libc::fprintf(get_stderr(), c"cannot open input file '%s'\n".as_ptr(), file_name);
        }
        return 0;
    }
    unsafe { fseek(in_file, 0, SEEK_END) };
    file_size = unsafe { ftell(in_file) as size_t };
    if file_size == !0usize {
        unsafe {
            fclose(in_file);
            libc::fprintf(get_stderr(), c"error getting size of '%s'\n".as_ptr(), file_name);
        }
        return 0;
    }
    unsafe { fseek(in_file, 0, SEEK_SET) };
    // we allocate one extra byte for the \0 terminator
    file_data = unsafe { WebPMalloc(file_size + 1) } as *mut u8;
    if file_data.is_null() {
        unsafe {
            fclose(in_file);
            libc::fprintf(
                get_stderr(),
                c"memory allocation failure when reading file %s\n".as_ptr(),
                file_name,
            );
        }
        return 0;
    }
    ok = if unsafe { fread(file_data as *mut c_void, file_size, 1, in_file) } == 1 { 1 } else { 0 };
    unsafe { fclose(in_file) };

    if ok == 0 {
        unsafe {
            libc::fprintf(
                get_stderr(),
                c"Could not read %d bytes of data from file %s\n".as_ptr(),
                file_size as c_int,
                file_name,
            );
            WebPFree(file_data as *mut c_void);
        }
        return 0;
    }
    unsafe {
        *file_data.add(file_size) = 0; // convenient 0-terminator
        *data = file_data;
        *data_size = file_size;
    }
    1
}

// -----------------------------------------------------------------------------

/// Write a data segment into a file named 'file_name'. Returns true if ok.
/// If 'file_name' is NULL or equal to "-", output is written to stdout.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ImgIoUtilWriteFile(
    file_name: *const c_char,
    data: *const u8,
    data_size: size_t,
) -> c_int {
    let ok: c_int;
    let out: *mut FILE;
    let to_stdout: c_int =
        if file_name.is_null() || unsafe { wstrcmp(file_name, c"-") } == 0 { 1 } else { 0 };

    if data.is_null() {
        return 0;
    }
    out = if to_stdout != 0 {
        unsafe { ImgIoUtilSetBinaryMode(get_stdout()) }
    } else {
        unsafe { wfopen(file_name, c"wb") }
    };
    if out.is_null() {
        unsafe {
            libc::fprintf(
                get_stderr(),
                c"Error! Cannot open output file '%s'\n".as_ptr(),
                file_name,
            );
        }
        return 0;
    }
    ok = if unsafe { fwrite(data as *const c_void, data_size, 1, out) } == 1 { 1 } else { 0 };
    if out != unsafe { get_stdout() } {
        unsafe { fclose(out) };
    }
    ok
}

// -----------------------------------------------------------------------------

/// Copy width x height pixels from 'src' to 'dst' honoring the strides.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ImgIoUtilCopyPlane(
    mut src: *const u8,
    src_stride: c_int,
    mut dst: *mut u8,
    dst_stride: c_int,
    width: c_int,
    mut height: c_int,
) {
    while {
        let prev = height;
        height -= 1;
        prev > 0
    } {
        unsafe {
            libc::memcpy(
                dst as *mut c_void,
                src as *const c_void,
                width as size_t * size_of::<u8>(),
            );
            src = src.offset(src_stride as isize);
            dst = dst.offset(dst_stride as isize);
        }
    }
}

// -----------------------------------------------------------------------------

/// Returns 0 in case of overflow, memory over-allocation or excessive
/// dimension.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ImgIoUtilCheckSizeArgumentsOverflow(stride: u64, height: size_t) -> c_int {
    let total_size: u64 = stride.wrapping_mul(height as u64);
    let mut ok: c_int = if total_size == total_size as size_t as u64 { 1 } else { 0 };
    // check that 'stride' is representable as int:
    ok = if ok != 0 && (stride as c_int as i64 as u64 == stride) { 1 } else { 0 };
    #[cfg(feature = "webp_max_image_size")]
    {
        ok = if ok != 0 && (total_size <= WEBP_MAX_IMAGE_SIZE) { 1 } else { 0 };
    }
    ok
}

// -----------------------------------------------------------------------------
// === RUST PORT ===
// -----------------------------------------------------------------------------

#[cfg(feature = "webp_max_image_size")]
const WEBP_MAX_IMAGE_SIZE: u64 = 268435456;

#[cfg(not(target_os = "windows"))]
unsafe extern "C" {
    static stdin: *mut FILE;
    static stdout: *mut FILE;
    static stderr: *mut FILE;
}

#[cfg(target_os = "windows")]
const _O_BINARY: c_int = 0x8000;

#[cfg(target_os = "windows")]
unsafe extern "C" {
    fn __acrt_iob_func(index: c_uint) -> *mut FILE;
    fn _fileno(stream: *mut FILE) -> c_int;
    fn _setmode(fd: c_int, mode: c_int) -> c_int;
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
unsafe fn wfopen(filename: *const c_char, mode: &core::ffi::CStr) -> *mut FILE {
    let mode_u16: [u16; 3] = match mode.to_bytes() {
        b"rb" => [b'r' as u16, b'b' as u16, 0],
        b"wb" => [b'w' as u16, b'b' as u16, 0],
        _ => [b'r' as u16, b'b' as u16, 0],
    };
    unsafe { _wfopen(filename as *const u16, mode_u16.as_ptr()) }
}

#[cfg(not(target_os = "windows"))]
#[inline(always)]
unsafe fn get_stdin() -> *mut FILE {
    unsafe { stdin }
}

#[cfg(target_os = "windows")]
#[inline(always)]
unsafe fn get_stdin() -> *mut FILE {
    unsafe { __acrt_iob_func(0) }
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

// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::ffi::CString;

    #[gtest]
    fn test_check_size_arguments_overflow() {
        expect_eq!(unsafe { ImgIoUtilCheckSizeArgumentsOverflow(100, 200) }, 1);
        expect_eq!(unsafe { ImgIoUtilCheckSizeArgumentsOverflow(0, 100) }, 1);
        expect_eq!(unsafe { ImgIoUtilCheckSizeArgumentsOverflow(100, 0) }, 1);
        expect_eq!(unsafe { ImgIoUtilCheckSizeArgumentsOverflow(c_int::MAX as u64, 1) }, 1);
        // Exceeds positive signed int:
        expect_eq!(unsafe { ImgIoUtilCheckSizeArgumentsOverflow((c_int::MAX as u64) + 1, 1) }, 0);
        expect_eq!(unsafe { ImgIoUtilCheckSizeArgumentsOverflow(1u64 << 32, 1) }, 0);
        expect_eq!(unsafe { ImgIoUtilCheckSizeArgumentsOverflow(1u64 << 31, 1) }, 0);
    }

    #[gtest]
    fn test_copy_plane() {
        #[rustfmt::skip]
        let src = [
            1u8, 2, 3, 4, 0, 0, 0, 0,
            5, 6, 7, 8, 0, 0, 0, 0,
            9, 10, 11, 12, 0, 0, 0, 0,
        ];
        let mut dst = [0u8; 18];
        unsafe {
            ImgIoUtilCopyPlane(src.as_ptr(), 8, dst.as_mut_ptr(), 6, 4, 3);
        }
        let expected = [1u8, 2, 3, 4, 0, 0, 5, 6, 7, 8, 0, 0, 9, 10, 11, 12, 0, 0];
        expect_eq!(dst, expected);
    }

    #[gtest]
    fn test_null_args() {
        expect_eq!(unsafe { ImgIoUtilReadFile(null_mut(), null_mut(), null_mut()) }, 0);
        expect_eq!(unsafe { ImgIoUtilWriteFile(null_mut(), null_mut(), 0) }, 0);
        expect_eq!(unsafe { ImgIoUtilReadFromStdin(null_mut(), null_mut()) }, 0);
    }

    #[cfg(not(target_os = "windows"))]
    fn to_platform_path(path: &std::path::Path) -> (CString, *const c_char) {
        let c_str = CString::new(path.to_str().unwrap()).unwrap();
        let ptr = c_str.as_ptr();
        (c_str, ptr)
    }

    #[cfg(target_os = "windows")]
    fn to_platform_path(path: &std::path::Path) -> (Vec<u16>, *const c_char) {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        let ptr = wide.as_ptr() as *const c_char;
        (wide, ptr)
    }

    #[gtest]
    fn test_write_and_read_file() {
        let path =
            std::env::temp_dir().join(format!("test_imageio_util_{}.bin", std::process::id()));
        let (_holder, ptr) = to_platform_path(&path);
        let test_data = b"Hello, libwebp imageio_util Rust port!";

        let write_ok = unsafe { ImgIoUtilWriteFile(ptr, test_data.as_ptr(), test_data.len()) };
        expect_eq!(write_ok, 1);

        let mut read_data: *const u8 = null_mut();
        let mut read_size: size_t = 0;
        let read_ok = unsafe { ImgIoUtilReadFile(ptr, &mut read_data, &mut read_size) };
        expect_eq!(read_ok, 1);
        expect_eq!(read_size, test_data.len());
        assert_ne!(read_data, null_mut());

        let slice = unsafe { std::slice::from_raw_parts(read_data, read_size) };
        expect_eq!(slice, test_data);
        // Verify null terminator
        expect_eq!(unsafe { *read_data.add(read_size) }, 0);

        unsafe { WebPFree(read_data as *mut c_void) };
        let _ = std::fs::remove_file(&path);
    }

    #[gtest]
    fn test_read_nonexistent_file() {
        let path = std::env::temp_dir().join("nonexistent_file_123456789.xyz");
        let (_holder, ptr) = to_platform_path(&path);
        let mut data: *const u8 = null();
        let mut data_size: size_t = 0;
        let ok = unsafe { ImgIoUtilReadFile(ptr, &mut data, &mut data_size) };
        expect_eq!(ok, 0);
        expect_eq!(data, null());
        expect_eq!(data_size, 0);
    }
}
