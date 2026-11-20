// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Utility functions used by the example programs.

use crate::example_utils_rs::CommandLineArguments;
use crate::example_format_decode::imageio_util::ImgIoUtilReadFile;
use libc::{c_char, c_int, c_void, size_t, FILE};
use std::ptr::{null, null_mut};
use webp_rs::webp::mux_types::{webp_data_clear, webp_data_init, WebPData};
use webp_rs::webp::types::{WebPFree, WebPMalloc};

// -----------------------------------------------------------------------------
// String parsing

/// Parses 'v' using strto(ul|l|d)(). If error is non-NULL, '*error' is set to
/// true on failure while on success it is left unmodified to allow chaining of
/// calls. An error is only printed on the first occurrence.
///
/// # Safety
///
/// - If `v` is non-null, it must point to a valid NUL-terminated C string.
/// - `base` must be `0` or in `2..=36`.
/// - If `error` is non-null, it must be properly aligned, dereferenceable, initialized, and valid
///   for reads and writes of a `c_int`, and must not alias `v`.
#[unsafe(export_name = prefix!(ExUtilGetUInt))]
pub unsafe extern "C" fn ExUtilGetUInt(v: *const c_char, base: c_int, error: *mut c_int) -> u32 {
    let mut end: *mut c_char = null_mut();
    let n: u32 = if !v.is_null() {
        // SAFETY: Caller guarantees `v` points to a valid NUL-terminated C string,
        // `base` is valid for `strtoul`, and `&mut end` is a valid out-pointer.
        unsafe { libc::strtoul(v, &mut end, base) as u32 }
    } else {
        0
    };
    // SAFETY: Caller guarantees `error` points to a valid initialized `c_int` when non-null.
    if end.cast_const() == v && !error.is_null() && unsafe { *error } == 0 {
        // SAFETY: `error` is non-null and valid for writes; `get_stderr()` returns a
        // valid `FILE*`; `v` (when non-null) or `"(null)"` is a valid NUL-terminated
        // C string matching `%s`.
        unsafe {
            *error = 1;
            libc::fprintf(
                get_stderr(),
                c"Error! '%s' is not an integer.\n".as_ptr(),
                if !v.is_null() { v } else { c"(null)".as_ptr() },
            );
        }
    }
    n
}

/// Parses 'v' using strto(ul|l|d)(). If error is non-NULL, '*error' is set to
/// true on failure while on success it is left unmodified to allow chaining of
/// calls. An error is only printed on the first occurrence.
///
/// # Safety
///
/// - If `v` is non-null, it must point to a valid NUL-terminated C string.
/// - `base` must be `0` or in `2..=36`.
/// - If `error` is non-null, it must be properly aligned, dereferenceable, initialized, and valid
///   for reads and writes of a `c_int`, and must not alias `v`.
#[unsafe(export_name = prefix!(ExUtilGetInt))]
pub unsafe extern "C" fn ExUtilGetInt(v: *const c_char, base: c_int, error: *mut c_int) -> c_int {
    // SAFETY: Caller upholds all preconditions required by `ExUtilGetUInt`.
    unsafe { ExUtilGetUInt(v, base, error) as c_int }
}

/// This variant of ExUtilGetInt() will parse multiple integers from a
/// comma-separated list. Up to 'max_output' integers are parsed.
/// The result is placed in the output[] array, and the number of integers
/// actually parsed is returned, or -1 if an error occurred.
///
/// # Safety
///
/// - If `v` is non-null, it must point to a valid NUL-terminated C string.
/// - `base` must be `0` or in `2..=36`.
/// - If `v` is non-null and `max_output > 0`, `output` must be non-null, properly aligned, and
///   valid for writes of at least `max_output as usize` elements of `c_int` within a single
///   allocation, and must not alias `v`.
#[unsafe(export_name = prefix!(ExUtilGetInts))]
pub unsafe extern "C" fn ExUtilGetInts(
    mut v: *const c_char,
    base: c_int,
    max_output: c_int,
    output: *mut c_int,
) -> c_int {
    let mut n: c_int = 0;
    let mut error: c_int = 0;
    while !v.is_null() && n < max_output {
        // SAFETY: `v` is non-null and points to a valid NUL-terminated C string,
        // `base` is valid, and `&mut error` is a valid initialized `c_int`.
        let value = unsafe { ExUtilGetInt(v, base, &mut error) };
        if error != 0 {
            return -1;
        }
        // SAFETY: `0 <= n < max_output`, so `n as usize` does not wrap; caller
        // guarantees `output` is non-null, aligned, and valid for `max_output as usize`
        // writes of `c_int`.
        unsafe {
            *output.add(n as usize) = value;
        }
        // SAFETY: `v` is non-null and points to a valid NUL-terminated C string.
        v = unsafe { libc::strchr(v, c_int::from(b',')) };
        if !v.is_null() {
            // SAFETY: `strchr` returned a non-null pointer to `','` within the
            // NUL-terminated string, so `v.add(1)` points within the same allocation
            // (to the byte after `','`, which is at most the NUL terminator).
            v = unsafe { v.add(1) }; // skip over the trailing ','
        }
        n += 1;
    }
    n
}

/// Parses 'v' using strto(ul|l|d)(). If error is non-NULL, '*error' is set to
/// true on failure while on success it is left unmodified to allow chaining of
/// calls. An error is only printed on the first occurrence.
///
/// # Safety
///
/// - If `v` is non-null, it must point to a valid NUL-terminated C string.
/// - If `error` is non-null, it must be properly aligned, dereferenceable, initialized, and valid
///   for reads and writes of a `c_int`, and must not alias `v`.
#[unsafe(export_name = prefix!(ExUtilGetFloat))]
pub unsafe extern "C" fn ExUtilGetFloat(v: *const c_char, error: *mut c_int) -> f32 {
    let mut end: *mut c_char = null_mut();
    let f: f32 = if !v.is_null() {
        // SAFETY: Caller guarantees `v` points to a valid NUL-terminated C string
        // and `&mut end` is a valid out-pointer.
        unsafe { libc::strtod(v, &mut end) as f32 }
    } else {
        0.0
    };
    // SAFETY: Caller guarantees `error` points to a valid initialized `c_int` when non-null.
    if end.cast_const() == v && !error.is_null() && unsafe { *error } == 0 {
        // SAFETY: `error` is non-null and valid for writes; `get_stderr()` returns a
        // valid `FILE*`; `v` (when non-null) or `"(null)"` is a valid NUL-terminated
        // C string matching `%s`.
        unsafe {
            *error = 1;
            libc::fprintf(
                get_stderr(),
                c"Error! '%s' is not a floating point number.\n".as_ptr(),
                if !v.is_null() { v } else { c"(null)".as_ptr() },
            );
        }
    }
    f
}

// -----------------------------------------------------------------------------

/// Resets `args` fields and initializes `args.argv_data`.
fn reset_command_line_arguments(
    argc: c_int,
    argv: *mut *const c_char,
    args: &mut CommandLineArguments,
) {
    args.argc = argc;
    args.argv = argv;
    args.own_argv = 0;
    // SAFETY: `&raw mut args.argv_data` is a non-null, aligned `WebPData` pointer.
    unsafe {
        webp_data_init(&raw mut args.argv_data);
    }
}

/// Deallocate all memory and reset 'args'.
///
/// # Safety
///
/// If `args` is non-null, it must be properly aligned, dereferenceable, and
/// point to a valid, initialized [`CommandLineArguments`] whose `argv` and
/// `argv_data.bytes` (when `own_argv != 0`) were allocated by `WebPMalloc`
/// (or are null).
#[unsafe(export_name = prefix!(ExUtilDeleteCommandLineArguments))]
pub unsafe extern "C" fn ExUtilDeleteCommandLineArguments(args: *mut CommandLineArguments) {
    if !args.is_null() {
        // SAFETY: Caller guarantees `args` is non-null, aligned, and points to
        // an initialized `CommandLineArguments`.
        if unsafe { (*args).own_argv } != 0 {
            // SAFETY: `args` is valid for reads and writes; when `own_argv != 0`,
            // `(*args).argv` and `(*args).argv_data.bytes` were allocated by
            // `WebPMalloc` (or are null).
            unsafe {
                WebPFree((*args).argv.cast::<c_void>());
                webp_data_clear(&raw mut (*args).argv_data);
            }
        }
        // SAFETY: `args` is non-null, aligned, and valid for exclusive access.
        reset_command_line_arguments(0, null_mut(), unsafe { &mut *args });
    }
}

const MAX_ARGC: c_int = 16384;

/// Initializes the structure from the command-line parameters. If there is
/// only one parameter and it does not start with a '-', then it is assumed to
/// be a file name. This file will be read and tokenized into command-line
/// arguments. The content of 'args' is overwritten.
/// Returns false in case of error (memory allocation failure, non
/// existing file, too many arguments, ...).
///
/// # Safety
///
/// - If `args` and `argv` are non-null:
///   - `args` must be properly aligned and valid for reads and writes of a
///     [`CommandLineArguments`], and must not alias `argv`.
///   - When `argc == 1`, `argv` must be properly aligned and valid for reading one `*const c_char`
///     (`*argv`), and `*argv` must be non-null and point to a valid NUL-terminated C string.
#[unsafe(export_name = prefix!(ExUtilInitCommandLineArguments))]
pub unsafe extern "C" fn ExUtilInitCommandLineArguments(
    mut argc: c_int,
    argv: *const *const c_char,
    args: *mut CommandLineArguments,
) -> c_int {
    if args.is_null() || argv.is_null() {
        return 0;
    }
    // SAFETY: `args` is non-null, aligned, and valid for exclusive access.
    reset_command_line_arguments(argc, argv.cast_mut(), unsafe { &mut *args });
    // SAFETY: When `argc == 1`, caller guarantees `argv` points to a non-null
    // `*const c_char` (`argv[0]`) that points to a valid NUL-terminated C string.
    #[cfg_attr(
        target_os = "windows",
        allow(unreachable_code, unused_variables, unused_assignments)
    )]
    if argc == 1 && unsafe { *(*argv) } != b'-' as c_char {
        #[cfg(target_os = "windows")]
        {
            // SAFETY: `get_stderr()` returns a valid `FILE*` stream and the format
            // string is a valid NUL-terminated C string literal.
            unsafe {
                libc::fprintf(
                    get_stderr(),
                    c"Error: Reading arguments from a file is a feature unavailable with Unicode binaries.\n"
                        .as_ptr(),
                );
            }
            return 0;
        }
        // SAFETY: `argc == 1`, so `*argv` is a valid NUL-terminated path string
        // and `&raw mut (*args).argv_data` is a valid aligned `WebPData` pointer.
        if unsafe { ExUtilReadFileToWebPData(*argv, &raw mut (*args).argv_data) } == 0 {
            return 0;
        }
        // SAFETY: `args` is non-null, aligned, and valid for writes.
        unsafe {
            (*args).own_argv = 1;
            (*args).argv = WebPMalloc((MAX_ARGC as size_t) * size_of::<*const c_char>())
                .cast::<*const c_char>();
        }
        // SAFETY: `args` is valid for reads.
        if unsafe { (*args).argv }.is_null() {
            // SAFETY: `args` is valid and `own_argv == 1` with `argv == null` and
            // `argv_data` initialized by `ExUtilReadFileToWebPData`.
            unsafe {
                ExUtilDeleteCommandLineArguments(args);
            }
            return 0;
        }

        // Tokenize `args.argv_data.bytes` in-place on ASCII whitespace separators
        // (" \t\r\n\f\v"), matching C `strtok` without global mutable state.
        // Because `*(*argv) != '-'` and `*argv` is non-null, `ImgIoUtilReadFile`
        // opened a regular file and allocated `size + 1` bytes with a trailing NUL
        // byte at `bytes[size]`, so `base_ptr` is non-null and scanning until
        // `*base_ptr.add(pos) == 0` stays within `0..=size`.
        // SAFETY: `args` is valid for reads.
        let base_ptr: *mut u8 = unsafe { (*args).argv_data.bytes.cast_mut() };
        let mut pos: usize = 0;
        argc = 0;
        loop {
            while {
                // SAFETY: `base_ptr` is valid for `0..=size` with `*base_ptr.add(size) == 0`,
                // and `pos` only advances when `*base_ptr.add(pos) != 0`, so `pos <= size`.
                let b = unsafe { *base_ptr.add(pos) };
                b != 0 && is_arg_sep(b)
            } {
                pos += 1;
            }
            // SAFETY: `pos <= size` and `base_ptr` is valid for reads at `pos`.
            if unsafe { *base_ptr.add(pos) } == 0 {
                break;
            }
            // SAFETY: `pos < size`, so `base_ptr.add(pos)` points within the
            // `argv_data.bytes` allocation to a non-NUL, non-separator byte.
            let cur: *mut c_char = unsafe { base_ptr.add(pos) }.cast::<c_char>();
            while {
                // SAFETY: `pos <= size` because `*base_ptr.add(size) == 0` ends the loop.
                let b = unsafe { *base_ptr.add(pos) };
                b != 0 && !is_arg_sep(b)
            } {
                pos += 1;
            }
            // SAFETY: `pos <= size` and `base_ptr` is valid for reads and writes at `pos`.
            if unsafe { *base_ptr.add(pos) } != 0 {
                unsafe {
                    *base_ptr.add(pos) = 0;
                }
                pos += 1;
            }
            if argc == MAX_ARGC {
                // SAFETY: `get_stderr()` returns a valid `FILE*`, the format string is
                // a valid NUL-terminated C string matching `%d`, and `args` is valid.
                unsafe {
                    libc::fprintf(
                        get_stderr(),
                        c"ERROR: Arguments limit %d reached\n".as_ptr(),
                        MAX_ARGC,
                    );
                    ExUtilDeleteCommandLineArguments(args);
                }
                return 0;
            }
            // SAFETY: `cur` points to a NUL-terminated token within `argv_data.bytes`.
            debug_assert!(unsafe { libc::strlen(cur) } != 0);
            // SAFETY: `0 <= argc < MAX_ARGC`, so `argc as usize` is in `0..MAX_ARGC`,
            // and `(*args).argv` points to a `WebPMalloc` buffer of `MAX_ARGC` pointers.
            unsafe {
                *(*args).argv.add(argc as usize) = cur;
            }
            argc += 1;
        }
        // SAFETY: `args` is non-null, aligned, and valid for writes.
        unsafe {
            (*args).argc = argc;
        }
    }
    1
}

// -----------------------------------------------------------------------------

/// Reads a file named 'filename' into a WebPData structure. The content of
/// webp_data is overwritten. Returns false in case of error.
///
/// # Safety
///
/// - If `filename` is non-null, it must point to a valid NUL-terminated string.
/// - If `webp_data` is non-null, it must be properly aligned and valid for writes of a
///   [`WebPData`], and must not alias `filename`.
#[unsafe(export_name = prefix!(ExUtilReadFileToWebPData))]
pub unsafe extern "C" fn ExUtilReadFileToWebPData(
    filename: *const c_char,
    webp_data: *mut WebPData,
) -> c_int {
    let mut data: *const u8 = null();
    let mut size: size_t = 0;
    if webp_data.is_null() {
        return 0;
    }
    // SAFETY: `&raw mut data` and `&raw mut size` are valid aligned out-pointers,
    // and caller guarantees `filename` is null or a valid NUL-terminated string.
    if unsafe { ImgIoUtilReadFile(filename, &raw mut data, &raw mut size) } == 0 {
        return 0;
    }
    // SAFETY: `webp_data` is non-null, aligned, and valid for writes.
    unsafe {
        (*webp_data).bytes = data;
        (*webp_data).size = size;
    }
    1
}

// -----------------------------------------------------------------------------
// ==== RUST PORT ====
// -----------------------------------------------------------------------------

#[inline]
const fn is_arg_sep(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b'\x0c' | b'\x0b')
}

// TODO(b/425837989): Deduplicate get_stderr() across crates in a shared module.
#[cfg(not(target_os = "windows"))]
// SAFETY: `stderr` is the standard POSIX libc `FILE*` symbol with C linkage.
unsafe extern "C" {
    static stderr: *mut FILE;
}

#[cfg(target_os = "windows")]
// SAFETY: `__acrt_iob_func` is exported by the Windows Universal CRT with C linkage
// and signature `FILE* __cdecl __acrt_iob_func(unsigned)`.
unsafe extern "C" {
    fn __acrt_iob_func(index: libc::c_uint) -> *mut FILE;
}

#[cfg(not(target_os = "windows"))]
#[inline(always)]
fn get_stderr() -> *mut FILE {
    // SAFETY: Reading the C `stderr` stream pointer is safe.
    unsafe { stderr }
}

#[cfg(target_os = "windows")]
#[inline(always)]
fn get_stderr() -> *mut FILE {
    // SAFETY: Index 2 returns the CRT `stderr` stream pointer on Windows.
    unsafe { __acrt_iob_func(2) }
}
