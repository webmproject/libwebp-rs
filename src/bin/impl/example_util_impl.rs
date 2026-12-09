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
use libc::{c_char, c_int, c_void, size_t};
use std::ffi::CStr;
use std::io::{self, Read, Write};
use std::mem::MaybeUninit;
use std::ptr::{null, null_mut};
use std::slice;
use webp_rs::webp::mux_types::{webp_data_clear, WebPData};
use webp_rs::webp::types::{WebPFree, WebPMalloc};

pub use safe::*;

#[deny(unsafe_code)]
mod safe {
    use crate::example_utils_rs::CommandLineArguments;
    use libc::{c_char, c_int};
    use std::ffi::{CStr, CString, NulError, OsStr};
    use std::io::{self, Write};
    use std::mem::MaybeUninit;
    use std::ptr::null_mut;
    use webp_rs::webp::mux_types::WebPData;
    use webp_rs::webp::types::WebPMalloc;

    // -------------------------------------------------------------------------
    // String parsing

    /// Parses `v` as a `u32` integer using C `strtoul` rules with `base` (`0` or `2..=36`).
    ///
    /// If parsing fails (including out-of-range `base`) and `error` is `Some` with `*error == 0`,
    /// sets `*error = 1` and logs an error message to `stderr`. On success, `error` is left
    /// unmodified to allow chaining calls.
    pub fn ex_util_get_uint(v: Option<&CStr>, base: c_int, error: Option<&mut c_int>) -> u32 {
        if let Some(cstr) = v
            && let Some(n) = super::parse_c_uint(cstr, base)
        {
            return n;
        }
        report_parse_error(v, error, "an integer");
        0
    }

    /// Parses `v` as a `c_int` using C `strtoul` rules with `base` (`0` or `2..=36`).
    ///
    /// Mirrors [`ex_util_get_uint`] and casts the resulting bits to `c_int`.
    pub fn ex_util_get_int(v: Option<&CStr>, base: c_int, error: Option<&mut c_int>) -> c_int {
        ex_util_get_uint(v, base, error) as c_int
    }

    /// Parses `v` as an `f32` using C `strtod` rules.
    ///
    /// If parsing fails and `error` is `Some` with `*error == 0`, sets `*error = 1` and logs an
    /// error message to `stderr`. On success, `error` is left unmodified to allow chaining calls.
    pub fn ex_util_get_float(v: Option<&CStr>, error: Option<&mut c_int>) -> f32 {
        if let Some(cstr) = v
            && let Some(f) = super::parse_c_float(cstr)
        {
            return f;
        }
        report_parse_error(v, error, "a floating point number");
        0.0
    }

    /// Parses up to `output.len()` comma-separated `c_int` values from `v` into `output` using
    /// `base` (`0` or `2..=36`).
    ///
    /// Returns `Some(count)` with the number of integers written to `output[..count]`, or `None`
    /// if any element fails to parse or `base` is out of range.
    #[must_use]
    pub fn ex_util_get_ints(v: Option<&CStr>, base: c_int, output: &mut [c_int]) -> Option<usize> {
        parse_comma_ints(v, base, output, |slot, value| *slot = value)
    }

    /// Resets `args` fields and initializes `args.argv_data`.
    pub(super) fn reset_command_line_arguments(
        argc: c_int,
        argv: *mut *const c_char,
        args: &mut CommandLineArguments,
    ) {
        args.argc = argc;
        args.argv = argv;
        args.own_argv = 0;
        args.argv_data = WebPData::default();
    }

    /// Reads `filename` (or `stdin` when `filename` is `None` or `c"-"`) into `webp_data`.
    ///
    /// Overwrites `webp_data` without freeing any prior contents. Returns `true` on success.
    ///
    /// # Safety-usable invariant
    ///
    /// Whenever this returns `true`, `webp_data.bytes` is non-null, allocated by
    /// `WebPMalloc(webp_data.size + 1)`, valid for reads and exclusive writes of
    /// `webp_data.size + 1` initialized bytes (with a trailing NUL byte at index
    /// `webp_data.size`), and disjoint from any other live allocation.
    #[must_use]
    pub fn ex_util_read_file_to_webp_data(
        filename: Option<&CStr>,
        webp_data: &mut WebPData,
    ) -> bool {
        let Some((bytes, size)) = super::read_file_bytes_with_img_io(filename) else {
            return false;
        };
        *webp_data = WebPData { bytes, size };
        true
    }

    #[cfg(not(target_os = "windows"))]
    #[inline]
    const fn is_arg_sep(b: u8) -> bool {
        matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b'\x0c' | b'\x0b')
    }

    /// Converts a command-line [`OsStr`] argument into a NUL-terminated [`CString`].
    pub fn os_str_to_cstring(arg: &OsStr) -> Result<CString, NulError> {
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            CString::new(arg.as_bytes())
        }
        #[cfg(not(unix))]
        {
            CString::new(arg.to_string_lossy().as_bytes())
        }
    }

    /// Collects process command-line arguments (`std::env::args_os()`) as [`CString`]s.
    pub fn collect_os_args_cstrings() -> Result<Vec<CString>, NulError> {
        std::env::args_os().map(|arg| os_str_to_cstring(&arg)).collect()
    }

    /// Converts `s` into a NUL-terminated UTF-16 buffer for Windows wide-character file APIs.
    pub fn cstr_to_wide_nul(s: &CStr) -> Vec<u16> {
        s.to_string_lossy().encode_utf16().chain(Some(0)).collect()
    }

    /// Writes `prefix`, raw `bytes` (without lossy UTF-8 replacement), and `suffix` to `stderr`.
    pub fn eprint_bytes(prefix: &str, bytes: &[u8], suffix: &str) {
        let mut stderr = io::stderr().lock();
        let _ = stderr.write_all(prefix.as_bytes());
        let _ = stderr.write_all(bytes);
        let _ = stderr.write_all(suffix.as_bytes());
    }

    /// Writes raw `bytes` to `stdout`, ignoring any I/O errors.
    pub fn write_stdout_bytes(bytes: &[u8]) {
        let _ = io::stdout().write_all(bytes);
    }

    /// Writes formatted text to `stdout`, ignoring any I/O errors.
    pub fn write_stdout_fmt(args: std::fmt::Arguments<'_>) {
        let _ = io::stdout().write_fmt(args);
    }

    /// Flushes `stdout` and `stderr`, ignoring any I/O errors.
    pub fn flush_stdio() {
        let _ = io::stdout().flush();
        let _ = io::stderr().flush();
    }

    fn report_parse_error(v: Option<&CStr>, error: Option<&mut c_int>, expected: &str) {
        if let Some(err) = error
            && *err == 0
        {
            *err = 1;
            let bytes = v.map_or(&b"(null)"[..], CStr::to_bytes);
            eprint_bytes("Error! '", bytes, &format!("' is not {expected}.\n"));
        }
    }

    pub(super) fn parse_comma_ints<T>(
        v: Option<&CStr>,
        base: c_int,
        output: &mut [T],
        mut write_slot: impl FnMut(&mut T, c_int),
    ) -> Option<usize> {
        let Some(mut rest) = v else {
            return Some(0);
        };
        let mut count = 0usize;
        for slot in output.iter_mut() {
            let mut error: c_int = 0;
            let value = ex_util_get_int(Some(rest), base, Some(&mut error));
            if error != 0 {
                return None;
            }
            write_slot(slot, value);
            count += 1;
            let bytes = rest.to_bytes_with_nul();
            let Some(comma_idx) = bytes.iter().position(|&b| b == b',') else {
                break;
            };
            let Some(tail) = bytes.get(comma_idx + 1..) else {
                break;
            };
            let Ok(next) = CStr::from_bytes_with_nul(tail) else {
                break;
            };
            rest = next;
        }
        Some(count)
    }

    /// # Safety-usable invariant
    ///
    /// - When this returns `true`, `args.argv` is non-null, properly aligned for `*const c_char`,
    ///   allocated by `WebPMalloc` with `MAX_ARGC_USIZE * size_of::<*const c_char>()` writable
    ///   bytes in a single live allocation, and distinct from `args.argv_data.bytes`.
    /// - When this returns `false`, `args.argv` is null.
    #[cfg(not(target_os = "windows"))]
    pub(super) fn alloc_owned_argv_array(args: &mut CommandLineArguments) -> bool {
        args.argv = null_mut();
        let Some(byte_size) = super::MAX_ARGC_USIZE.checked_mul(size_of::<*const c_char>()) else {
            return false;
        };
        args.argv = WebPMalloc(byte_size).cast::<*const c_char>();
        !args.argv.is_null()
    }

    #[cfg(not(target_os = "windows"))]
    pub(super) fn tokenize_args_into(
        buf: &mut [u8],
        argv_out: &mut [MaybeUninit<*const c_char>],
    ) -> Option<usize> {
        let Some(nul_pos) = buf.iter().position(|&b| b == 0) else {
            return Some(0);
        };
        let Some(mut rest) = buf.get_mut(..=nul_pos) else {
            return Some(0);
        };
        let mut out_iter = argv_out.iter_mut();
        let mut argc = 0usize;
        while let Some(start) = rest.iter().position(|&b| !is_arg_sep(b)) {
            let Some(trimmed) = rest.get_mut(start..) else {
                break;
            };
            rest = trimmed;
            let Some((&first, _)) = rest.split_first() else {
                break;
            };
            if first == 0 {
                break;
            }
            let Some(end) = rest.iter().position(|&b| b == 0 || is_arg_sep(b)) else {
                break;
            };
            let (token_with_nul, after) = rest.split_at_mut(end + 1);
            let Some(nul_slot) = token_with_nul.last_mut() else {
                break;
            };
            let is_nul_end = *nul_slot == 0;
            *nul_slot = 0;
            let Ok(token_cstr) = CStr::from_bytes_with_nul(token_with_nul) else {
                break;
            };
            debug_assert!(!token_cstr.is_empty());
            let slot = out_iter.next()?;
            slot.write(token_cstr.as_ptr());
            argc += 1;
            if is_nul_end {
                break;
            }
            rest = after;
        }
        Some(argc)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use googletest::prelude::*;

        #[gtest]
        fn safe_number_parsers_match_c_semantics() {
            let mut err: c_int = 0;
            expect_eq!(ex_util_get_uint(Some(c"0"), 10, Some(&mut err)), 0);
            expect_eq!(ex_util_get_uint(Some(c"4294967295"), 10, Some(&mut err)), u32::MAX);
            expect_eq!(ex_util_get_int(Some(c"-42"), 10, Some(&mut err)), -42);
            expect_eq!(ex_util_get_int(Some(c"0x2a"), 0, Some(&mut err)), 42);
            expect_eq!(ex_util_get_float(Some(c"3.5"), Some(&mut err)), 3.5);
            expect_eq!(err, 0);

            expect_eq!(ex_util_get_uint(Some(c"bad"), 10, Some(&mut err)), 0);
            expect_eq!(err, 1);
            expect_eq!(ex_util_get_uint(Some(c"12"), 10, Some(&mut err)), 12);
            expect_eq!(err, 1);

            let mut invalid_base_err: c_int = 0;
            expect_eq!(ex_util_get_uint(Some(c"12"), 1, Some(&mut invalid_base_err)), 0);
            expect_eq!(invalid_base_err, 1);

            let mut float_err: c_int = 0;
            expect_eq!(ex_util_get_float(None, Some(&mut float_err)), 0.0);
            expect_eq!(float_err, 1);
        }

        #[gtest]
        fn safe_get_ints_parses_lists_and_rejects_errors() {
            let mut out = [0 as c_int; 4];
            expect_eq!(ex_util_get_ints(Some(c"10,-20,0x10"), 0, &mut out), Some(3));
            expect_eq!(out[..3], [10, -20, 16]);
            expect_eq!(ex_util_get_ints(Some(c"1,2,3,4,5"), 10, &mut out), Some(4));
            expect_eq!(out, [1, 2, 3, 4]);
            expect_eq!(ex_util_get_ints(Some(c"10,bad,30"), 10, &mut out), None);
            expect_eq!(ex_util_get_ints(Some(c"10,"), 10, &mut out), None);
            expect_eq!(ex_util_get_ints(Some(c"10,20"), 1, &mut out), None);
            expect_eq!(ex_util_get_ints(None, 10, &mut out), Some(0));
            expect_eq!(ex_util_get_ints(Some(c"10"), 10, &mut []), Some(0));
        }

        #[gtest]
        fn safe_cli_and_wide_path_helpers_work() {
            expect_eq!(os_str_to_cstring(OsStr::new("-q")).unwrap(), c"-q".to_owned());
            expect_true!(os_str_to_cstring(OsStr::new("a\0b")).is_err());
            expect_eq!(cstr_to_wide_nul(c"abc"), vec![b'a' as u16, b'b' as u16, b'c' as u16, 0]);
        }
    }
}

/// Parses 'v' using strto(ul|l|d)() with `base` (`0` or `2..=36`). If error is non-NULL,
/// '*error' is set to true on failure (including out-of-range `base`) while on success it is left
/// unmodified to allow chaining of calls. An error is only printed on the first occurrence.
///
/// # Safety
///
/// - If `v` is non-null, it must point to a NUL-terminated C string within a single live
///   allocation of size `<= isize::MAX` bytes that remains valid for reads and is not mutated for
///   the duration of this call.
/// - If `error` is non-null, it must be properly aligned, dereferenceable, initialized, and valid
///   for exclusive reads and writes of a `c_int` for the duration of this call, and must not
///   alias `v`.
// SAFETY: `prefix!(ExUtilGetUInt)` is a globally unique C symbol matching `examples/example_util.h`.
#[unsafe(export_name = prefix!(ExUtilGetUInt))]
pub unsafe extern "C" fn ExUtilGetUInt(v: *const c_char, base: c_int, error: *mut c_int) -> u32 {
    // SAFETY: Caller guarantees `v` and `error` are null or valid, non-aliasing, non-mutated
    // pointers meeting `opt_cstr` and `opt_cint_mut` preconditions for the duration of this call.
    let (v_cstr, error_ref) = unsafe { (opt_cstr(v), opt_cint_mut(error)) };
    ex_util_get_uint(v_cstr, base, error_ref)
}

/// Parses 'v' using strto(ul|l|d)() with `base` (`0` or `2..=36`). If error is non-NULL,
/// '*error' is set to true on failure (including out-of-range `base`) while on success it is left
/// unmodified to allow chaining of calls. An error is only printed on the first occurrence.
///
/// # Safety
///
/// - If `v` is non-null, it must point to a NUL-terminated C string within a single live
///   allocation of size `<= isize::MAX` bytes that remains valid for reads and is not mutated for
///   the duration of this call.
/// - If `error` is non-null, it must be properly aligned, dereferenceable, initialized, and valid
///   for exclusive reads and writes of a `c_int` for the duration of this call, and must not
///   alias `v`.
// SAFETY: `prefix!(ExUtilGetInt)` is a globally unique C symbol matching `examples/example_util.h`.
#[unsafe(export_name = prefix!(ExUtilGetInt))]
pub unsafe extern "C" fn ExUtilGetInt(v: *const c_char, base: c_int, error: *mut c_int) -> c_int {
    // SAFETY: Caller upholds all preconditions required by `ExUtilGetUInt`.
    unsafe { ExUtilGetUInt(v, base, error) as c_int }
}

/// This variant of ExUtilGetInt() will parse multiple integers from a
/// comma-separated list using `base` (`0` or `2..=36`). Up to 'max_output' integers are parsed.
/// The result is placed in the output[] array, and the number of integers
/// actually parsed is returned, or -1 if an error occurred (including out-of-range `base`).
///
/// # Safety
///
/// - If `v` is non-null, it must point to a NUL-terminated C string within a single live
///   allocation of size `<= isize::MAX` bytes that remains valid for reads and is not mutated for
///   the duration of this call.
/// - If `v` is non-null and `max_output > 0`, `output` must be non-null, properly aligned, and
///   valid for exclusive reads and writes of at least `max_output as usize` elements of `c_int`
///   within a single live allocation (with byte size `<= isize::MAX`) for the duration of this
///   call, and must not alias `v`.
// SAFETY: `prefix!(ExUtilGetInts)` is a globally unique C symbol matching `examples/example_util.h`.
#[unsafe(export_name = prefix!(ExUtilGetInts))]
pub unsafe extern "C" fn ExUtilGetInts(
    v: *const c_char,
    base: c_int,
    max_output: c_int,
    output: *mut c_int,
) -> c_int {
    if v.is_null() {
        return 0;
    }
    let Ok(max_len) = usize::try_from(max_output) else {
        return 0;
    };
    if max_len == 0 {
        return 0;
    }
    let Some(byte_len) = max_len.checked_mul(size_of::<c_int>()) else {
        return -1;
    };
    if output.is_null() || !output.is_aligned() || byte_len > isize::MAX as usize {
        return -1;
    }
    // SAFETY: `v` was verified non-null and caller guarantees it points to a NUL-terminated C
    // string within a single live allocation of size `<= isize::MAX`, unmodified and disjoint
    // from `output` for the duration of this call.
    let v_cstr = unsafe { CStr::from_ptr(v) };
    // SAFETY: `max_len > 0`, `output` is non-null and aligned, `byte_len <= isize::MAX`, and the
    // caller guarantees `output` is exclusively accessible for reads and writes of `max_len`
    // `MaybeUninit<c_int>` slots within one live allocation for the duration of this call.
    let out_uninit =
        unsafe { slice::from_raw_parts_mut(output.cast::<MaybeUninit<c_int>>(), max_len) };
    let Some(parsed) = parse_comma_ints(Some(v_cstr), base, out_uninit, |slot, value| {
        slot.write(value);
    }) else {
        return -1;
    };
    c_int::try_from(parsed).unwrap_or(-1)
}

/// Parses 'v' using strto(ul|l|d)(). If error is non-NULL, '*error' is set to
/// true on failure while on success it is left unmodified to allow chaining of
/// calls. An error is only printed on the first occurrence.
///
/// # Safety
///
/// - If `v` is non-null, it must point to a NUL-terminated C string within a single live
///   allocation of size `<= isize::MAX` bytes that remains valid for reads and is not mutated for
///   the duration of this call.
/// - If `error` is non-null, it must be properly aligned, dereferenceable, initialized, and valid
///   for exclusive reads and writes of a `c_int` for the duration of this call, and must not
///   alias `v`.
// SAFETY: `prefix!(ExUtilGetFloat)` is a globally unique C symbol matching
// `examples/example_util.h`.
#[unsafe(export_name = prefix!(ExUtilGetFloat))]
pub unsafe extern "C" fn ExUtilGetFloat(v: *const c_char, error: *mut c_int) -> f32 {
    // SAFETY: Caller guarantees `v` and `error` are null or valid, non-aliasing, non-mutated
    // pointers meeting `opt_cstr` and `opt_cint_mut` preconditions for the duration of this call.
    let (v_cstr, error_ref) = unsafe { (opt_cstr(v), opt_cint_mut(error)) };
    ex_util_get_float(v_cstr, error_ref)
}

// -----------------------------------------------------------------------------

/// Frees any file-backed argument memory owned by `args` and resets all fields.
///
/// # Safety
///
/// When `args.own_argv != 0`:
/// - `args.argv` must be null or an exclusively owned, live pointer allocated by `WebPMalloc` that
///   will not be accessed or freed again.
/// - `args.argv_data.bytes` must be null or an exclusively owned, live pointer allocated by
///   `WebPMalloc` with `args.argv_data.size` bytes that will not be accessed or freed again.
pub unsafe fn ex_util_delete_command_line_arguments(args: &mut CommandLineArguments) {
    if args.own_argv != 0 {
        // SAFETY: Caller guarantees `args.argv` and `args.argv_data` satisfy
        // `free_owned_argv_storage`'s preconditions whenever `args.own_argv != 0`.
        unsafe { free_owned_argv_storage(args) };
    }
    reset_command_line_arguments(0, null_mut(), args);
}

/// Deallocate all memory and reset 'args'.
///
/// # Safety
///
/// If `args` is non-null:
/// - It must be properly aligned, dereferenceable, initialized, and valid for exclusive reads and
///   writes of a [`CommandLineArguments`] for the duration of this call.
/// - When `(*args).own_argv != 0`, `(*args).argv` and `(*args).argv_data.bytes` must each be null
///   or an exclusively owned, live pointer allocated by `WebPMalloc` (`(*args).argv_data.bytes`
///   with `(*args).argv_data.size` bytes) that will not be accessed or freed again.
// SAFETY: `prefix!(ExUtilDeleteCommandLineArguments)` is a globally unique C symbol matching
// `examples/example_util.h`.
#[unsafe(export_name = prefix!(ExUtilDeleteCommandLineArguments))]
pub unsafe extern "C" fn ExUtilDeleteCommandLineArguments(args: *mut CommandLineArguments) {
    if args.is_null() || !args.is_aligned() {
        return;
    }
    // SAFETY: `args` is non-null, aligned, and caller guarantees valid initialized exclusive
    // access to `CommandLineArguments` for the duration of this call.
    let args_ref = unsafe { &mut *args };
    // SAFETY: Caller guarantees any owned `argv` and `argv_data` pointers in `*args` satisfy
    // `ex_util_delete_command_line_arguments`'s `# Safety` contract.
    unsafe { ex_util_delete_command_line_arguments(args_ref) };
}

#[cfg(not(target_os = "windows"))]
const MAX_ARGC: c_int = 16384;
#[cfg(not(target_os = "windows"))]
const MAX_ARGC_USIZE: usize = MAX_ARGC as usize;

/// Reads `filename` and tokenizes its whitespace-separated arguments into `args`.
///
/// Frees any existing owned storage when `args.own_argv != 0` up front (after copying `filename`),
/// rejects `c"-"` (stdin), sets `args.own_argv = 1` on allocation, and clears `args` on error
/// after `WebPMalloc` succeeds. Returns `false` on `c"-"`, Windows Unicode builds, I/O errors,
/// allocation failure, or when more than `MAX_ARGC` tokens are present.
///
/// # Safety
///
/// If `args.own_argv != 0`, `args.argv` and `args.argv_data.bytes` must each be null or an
/// exclusively owned, live pointer allocated by `WebPMalloc` (`args.argv_data.bytes` with
/// `args.argv_data.size` bytes) that will not be accessed or freed again (and must not alias
/// `filename` if the caller continues to read `filename` after this call).
#[must_use]
pub unsafe fn ex_util_init_command_line_arguments_from_file(
    filename: &CStr,
    args: &mut CommandLineArguments,
) -> bool {
    // Copy `filename` before freeing `args` so a caller passing a `filename` borrowed from
    // `args.argv[i]` or `args.argv_data.bytes` does not trigger a use-after-free.
    let filename = filename.to_owned();
    if args.own_argv != 0 {
        // SAFETY: Caller guarantees any existing owned storage when `args.own_argv != 0` satisfies
        // `ex_util_delete_command_line_arguments`'s `# Safety` contract.
        unsafe { ex_util_delete_command_line_arguments(args) };
    }
    if filename.to_bytes() == b"-" {
        return false;
    }
    #[cfg(target_os = "windows")]
    {
        let _ = filename;
        let _ = io::stderr().write_all(
            b"Error: Reading arguments from a file is a feature unavailable with Unicode binaries.\n",
        );
        false
    }
    #[cfg(not(target_os = "windows"))]
    {
        if !ex_util_read_file_to_webp_data(Some(&filename), &mut args.argv_data) {
            return false;
        }
        args.argv = null_mut();
        args.own_argv = 1;
        if !alloc_owned_argv_array(args) {
            // SAFETY: `args.own_argv == 1`, `args.argv` is null per `alloc_owned_argv_array`'s
            // `# Safety-usable invariant`, and `args.argv_data` holds a `WebPMalloc` allocation per
            // `ex_util_read_file_to_webp_data`'s `# Safety-usable invariant`.
            unsafe { ex_util_delete_command_line_arguments(args) };
            return false;
        }
        // SAFETY: `alloc_owned_argv_array` established `args.argv` as an exclusively owned
        // `WebPMalloc` buffer of `MAX_ARGC_USIZE` `*const c_char` slots, and
        // `ex_util_read_file_to_webp_data` established `args.argv_data.bytes` as a distinct,
        // exclusively owned, `WebPMalloc`-allocated, NUL-terminated mutable buffer of
        // `args.argv_data.size + 1` initialized bytes.
        let Some(parsed_argc) = (unsafe { tokenize_owned_argv_data(args) }) else {
            let _ = writeln!(io::stderr(), "ERROR: Arguments limit {MAX_ARGC} reached");
            // SAFETY: `args.own_argv == 1`, and both `args.argv` and `args.argv_data` hold
            // exclusively owned `WebPMalloc` allocations from `alloc_owned_argv_array` and
            // `ex_util_read_file_to_webp_data`.
            unsafe { ex_util_delete_command_line_arguments(args) };
            return false;
        };
        args.argc = c_int::try_from(parsed_argc).unwrap_or(0);
        true
    }
}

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
///   - `args` must be properly aligned and valid for exclusive reads and writes of a
///     [`CommandLineArguments`] (which may be uninitialized on entry; any prior owned storage in
///     `*args` is not freed), and must not alias `argv` or (when `argc == 1`) `*argv`.
///   - When `argc == 1`, `argv` must be properly aligned and valid for reading one `*const c_char`
///     (`*argv`), and if `*argv` is non-null, `*argv` must point to a NUL-terminated C string
///     within a single live allocation of size `<= isize::MAX` bytes that remains valid for reads
///     and is not mutated for the duration of this call.
// SAFETY: `prefix!(ExUtilInitCommandLineArguments)` is a globally unique C symbol matching
// `examples/example_util.h`.
#[unsafe(export_name = prefix!(ExUtilInitCommandLineArguments))]
pub unsafe extern "C" fn ExUtilInitCommandLineArguments(
    argc: c_int,
    argv: *const *const c_char,
    args: *mut CommandLineArguments,
) -> c_int {
    if args.is_null() || argv.is_null() || !args.is_aligned() {
        return 0;
    }
    // SAFETY: `args` is non-null, properly aligned, and caller guarantees exclusive write validity
    // for a `CommandLineArguments` slot (which may be uninitialized; `ptr::write` does not drop
    // old contents). Postcondition: `*args` is fully initialized with `own_argv = 0`.
    unsafe {
        args.write(CommandLineArguments {
            argc,
            argv: argv.cast_mut(),
            argv_data: WebPData::default(),
            own_argv: 0,
        });
    }
    // SAFETY: `args` is non-null, properly aligned, exclusively accessible for the duration of
    // this call, and `*args` was just initialized by `args.write(...)` above.
    let args_ref = unsafe { &mut *args };
    if argc == 1 {
        if !argv.is_aligned() {
            return 0;
        }
        // SAFETY: `argc == 1`, `argv` is non-null and aligned, and caller guarantees `argv` is
        // valid for reading one `*const c_char`.
        let arg0_ptr = unsafe { *argv };
        if arg0_ptr.is_null() {
            return 0;
        }
        // SAFETY: `arg0_ptr` was verified non-null and caller guarantees it points to a
        // NUL-terminated C string within a single live allocation of size `<= isize::MAX`,
        // unmodified and disjoint from `args_ref` for the duration of this call.
        let arg0 = unsafe { CStr::from_ptr(arg0_ptr) };
        if arg0.to_bytes().first().copied() != Some(b'-') {
            // SAFETY: `args_ref.own_argv` was initialized to `0` above.
            return c_int::from(unsafe {
                ex_util_init_command_line_arguments_from_file(arg0, args_ref)
            });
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
/// - If `filename` is non-null, it must remain valid for reads and unmodified for the duration of
///   this call, and point to a NUL-terminated path string matching the platform convention:
///   - On Windows, a 2-byte-aligned NUL-terminated UTF-16 (`u16` / `W_CHAR`) string.
///   - Elsewhere, a NUL-terminated C string (`c_char`).
/// - If `webp_data` is non-null, it must be properly aligned and valid for exclusive writes of a
///   [`WebPData`] (which may be uninitialized on entry), and must not alias `filename`.
// SAFETY: `prefix!(ExUtilReadFileToWebPData)` is a globally unique C symbol matching
// `examples/example_util.h`.
#[unsafe(export_name = prefix!(ExUtilReadFileToWebPData))]
pub unsafe extern "C" fn ExUtilReadFileToWebPData(
    filename: *const c_char,
    webp_data: *mut WebPData,
) -> c_int {
    let mut data: *const u8 = null();
    let mut size: size_t = 0;
    if webp_data.is_null() || !webp_data.is_aligned() {
        return 0;
    }
    // SAFETY: `&raw mut data` and `&raw mut size` are valid aligned out-pointers, and caller
    // guarantees `filename` is null or a valid, unmodified NUL-terminated platform path string
    // (2-byte-aligned UTF-16 on Windows, C string elsewhere) disjoint from `webp_data`.
    if unsafe { ImgIoUtilReadFile(filename, &raw mut data, &raw mut size) } == 0 {
        return 0;
    }
    // SAFETY: `webp_data` is non-null, aligned, and caller guarantees exclusive write validity for
    // a `WebPData` slot (using `ptr::write` to avoid reading uninitialized contents).
    unsafe {
        webp_data.write(WebPData { bytes: data, size });
    }
    1
}

// -----------------------------------------------------------------------------
// ==== RUST PORT ====
// -----------------------------------------------------------------------------

/// Converts a C `(argc, argv)` pair into a vector of borrowed [`CStr`] slices.
///
/// Returns `None` if `argc < 0`, `argc > 0` and `argv` is null or unaligned, `argc` exceeds
/// `isize::MAX / size_of::<*const c_char>()`, or any element in `argv[..argc]` is null.
///
/// # Safety
///
/// When `argc > 0` and `argv` is non-null:
/// - `argv` must be valid for reads of `argc as usize` consecutive initialized `*const c_char`
///   elements within a single live allocation of size `<= isize::MAX` bytes, and must not be
///   mutated for `'a`.
/// - For each non-null pointer in `argv[..argc as usize]`, the memory range from that pointer up
///   to and including its first NUL (`0`) byte must lie within a single live allocation of size
///   `<= isize::MAX` bytes, be initialized and valid for reads of `u8` for `'a`, and must not be
///   mutated through any access path for `'a`.
pub unsafe fn c_argv_to_cstrs<'a>(
    argc: c_int,
    argv: *const *const c_char,
) -> Option<Vec<&'a CStr>> {
    let count = usize::try_from(argc).ok()?;
    if count == 0 {
        return Some(Vec::new());
    }
    let byte_len = count.checked_mul(size_of::<*const c_char>())?;
    if byte_len > isize::MAX as usize || argv.is_null() || !argv.is_aligned() {
        return None;
    }
    // SAFETY: `count > 0`, `argv` is non-null and aligned, `byte_len <= isize::MAX`, and the
    // caller guarantees `argv` is valid for reads of `count` consecutive initialized
    // `*const c_char` pointers within a single live allocation unmodified for `'a`.
    let ptrs = unsafe { slice::from_raw_parts(argv, count) };
    ptrs.iter()
        .map(|&ptr| {
            if ptr.is_null() {
                None
            } else {
                // SAFETY: `ptr` was verified non-null above, and the caller guarantees every
                // non-null pointer in `argv[..count]` points to a NUL-terminated C string within a
                // single live allocation of size `<= isize::MAX`, initialized and valid for reads
                // without mutation for `'a`.
                Some(unsafe { CStr::from_ptr(ptr) })
            }
        })
        .collect()
}

/// # Safety
///
/// If `ptr` is non-null, the memory range from `ptr` up to and including the first NUL (`0`) byte
/// must lie within a single live allocation of size `<= isize::MAX` bytes, be initialized and
/// valid for reads of `u8` for the entire lifetime `'a`, and must not be mutated through any access
/// path for `'a`.
unsafe fn opt_cstr<'a>(ptr: *const c_char) -> Option<&'a CStr> {
    if ptr.is_null() {
        None
    } else {
        // SAFETY: `ptr` was verified non-null above, and caller guarantees the bytes up to and
        // including the NUL terminator lie within one live allocation of size `<= isize::MAX`,
        // initialized and valid for reads without mutation for `'a`.
        Some(unsafe { CStr::from_ptr(ptr) })
    }
}

/// # Safety
///
/// If `ptr` is non-null, it must be properly aligned, dereferenceable, initialized, and valid for
/// exclusive reads and writes of a `c_int` for `'a`.
unsafe fn opt_cint_mut<'a>(ptr: *mut c_int) -> Option<&'a mut c_int> {
    if ptr.is_null() || !ptr.is_aligned() {
        None
    } else {
        // SAFETY: `ptr` was verified non-null and aligned above, and caller guarantees
        // initialization and exclusive read/write validity for `'a`.
        Some(unsafe { &mut *ptr })
    }
}

fn parse_c_uint(v: &CStr, base: c_int) -> Option<u32> {
    if base != 0 && !(2..=36).contains(&base) {
        return None;
    }
    let mut end: *mut c_char = null_mut();
    // SAFETY: `v.as_ptr()` is non-null and NUL-terminated via `&CStr`, `base` is validated to be
    // `0` or in `2..=36`, and `&raw mut end` is a valid aligned out-pointer.
    let val = unsafe { libc::strtoul(v.as_ptr(), &raw mut end, base) };
    if end.cast_const() == v.as_ptr() {
        None
    } else {
        Some(val as u32)
    }
}

fn parse_c_float(v: &CStr) -> Option<f32> {
    let mut end: *mut c_char = null_mut();
    // SAFETY: `v.as_ptr()` is non-null and NUL-terminated via `&CStr`, and `&raw mut end` is a
    // valid aligned out-pointer.
    let val = unsafe { libc::strtod(v.as_ptr(), &raw mut end) };
    if end.cast_const() == v.as_ptr() {
        None
    } else {
        Some(val as f32)
    }
}

/// Allocates a `WebPMalloc(bytes.len() + 1)` buffer containing `bytes` and a trailing NUL byte.
///
/// # Safety-usable invariant
///
/// When this returns `Some((ptr, len))`, `ptr` is non-null, allocated by `WebPMalloc(len + 1)`,
/// valid for reads and exclusive writes of `len + 1` initialized bytes (with a trailing NUL byte
/// at index `len`), and disjoint from any other live allocation.
fn alloc_webp_buffer_with_nul(bytes: &[u8]) -> Option<(*const u8, usize)> {
    let alloc_size = bytes.len().checked_add(1)?;
    if alloc_size > isize::MAX as usize {
        return None;
    }
    let ptr = WebPMalloc(alloc_size).cast::<u8>();
    if ptr.is_null() {
        return None;
    }
    // SAFETY: `ptr` is non-null, properly aligned for `u8`, and points to a fresh
    // `WebPMalloc(bytes.len() + 1)` allocation of `alloc_size <= isize::MAX` writable bytes.
    let dst = unsafe { slice::from_raw_parts_mut(ptr, alloc_size) };
    dst[..bytes.len()].copy_from_slice(bytes);
    dst[bytes.len()] = 0;
    Some((ptr.cast_const(), bytes.len()))
}

/// # Safety-usable invariant
///
/// Whenever this returns `Some((bytes, size))`, `bytes` is non-null, allocated by
/// `WebPMalloc(size + 1)`, valid for reads and exclusive writes of `size + 1` initialized bytes
/// (with a trailing NUL byte at index `size`), and disjoint from any other live allocation.
fn read_file_bytes_with_img_io(filename: Option<&CStr>) -> Option<(*const u8, usize)> {
    if filename.is_none_or(|name| name.to_bytes() == b"-") {
        let mut input = Vec::new();
        if io::stdin().read_to_end(&mut input).is_err() {
            let _ = io::stderr().write_all(b"Could not read from stdin\n");
            return None;
        }
        return alloc_webp_buffer_with_nul(&input);
    }

    let mut data: *const u8 = null();
    let mut size: size_t = 0;
    #[cfg(target_os = "windows")]
    let wide = filename.map(cstr_to_wide_nul);
    #[cfg(target_os = "windows")]
    let path_ptr = wide.as_ref().map_or(null(), |w| w.as_ptr().cast::<c_char>());
    #[cfg(not(target_os = "windows"))]
    let path_ptr = filename.map_or(null(), CStr::as_ptr);

    // SAFETY: `path_ptr` points to a non-`-` NUL-terminated platform path kept alive across the
    // call (`wide` on Windows or `CStr` elsewhere), so `ImgIoUtilReadFile` reads the named file into
    // a `WebPMalloc(size + 1)` buffer, and `&raw mut data` / `&raw mut size` are valid aligned
    // out-pointers.
    if unsafe { ImgIoUtilReadFile(path_ptr, &raw mut data, &raw mut size) } == 0 {
        None
    } else {
        Some((data, size))
    }
}

/// # Safety
///
/// - `args.argv` must be null or an exclusively owned, live pointer allocated by `WebPMalloc` that
///   will not be accessed or freed again.
/// - `args.argv_data.bytes` must be null or an exclusively owned, live pointer allocated by
///   `WebPMalloc` with `args.argv_data.size` bytes that will not be accessed or freed again.
unsafe fn free_owned_argv_storage(args: &mut CommandLineArguments) {
    WebPFree(args.argv.cast::<c_void>());
    // SAFETY: Caller guarantees `args.argv_data.bytes` is null or an exclusively owned, live
    // `WebPMalloc` allocation of `args.argv_data.size` bytes, and `&raw mut args.argv_data` is a
    // valid aligned pointer to an initialized `WebPData`.
    unsafe { webp_data_clear(&raw mut args.argv_data) };
}

/// # Safety
///
/// - `args.argv` must be non-null, properly aligned for `*const c_char`, and point to a single
///   live allocation valid for reads and exclusive writes of
///   `MAX_ARGC_USIZE * size_of::<*const c_char>()` bytes for the duration of this call.
/// - If `args.argv_data.bytes` is non-null, it must point to a single live allocation valid for
///   reads and exclusive writes of `args.argv_data.size + 1` initialized `u8` bytes (with a
///   trailing NUL byte at offset `args.argv_data.size`) for the duration of this call, and must
///   not alias `args.argv`.
#[cfg(not(target_os = "windows"))]
unsafe fn tokenize_owned_argv_data(args: &mut CommandLineArguments) -> Option<usize> {
    if args.argv.is_null() || !args.argv.is_aligned() {
        return None;
    }
    let argv_bytes = MAX_ARGC_USIZE.checked_mul(size_of::<*const c_char>())?;
    if argv_bytes > isize::MAX as usize {
        return None;
    }
    // SAFETY: Caller guarantees `args.argv` points to a single live, exclusively accessible
    // allocation valid for reads and writes of `MAX_ARGC_USIZE` `*const c_char` elements, and
    // local checks verified non-nullness, alignment, and `argv_bytes <= isize::MAX`.
    let argv_out = unsafe {
        slice::from_raw_parts_mut(args.argv.cast::<MaybeUninit<*const c_char>>(), MAX_ARGC_USIZE)
    };

    if args.argv_data.bytes.is_null() {
        return Some(0);
    }
    let buf_len = args.argv_data.size.checked_add(1)?;
    if buf_len > isize::MAX as usize {
        return None;
    }
    // SAFETY: Caller guarantees `args.argv_data.bytes` points to a single live, exclusively
    // accessible allocation (disjoint from `args.argv`) valid for reads and writes of
    // `args.argv_data.size + 1` initialized `u8` bytes, and local checks verified non-nullness and
    // `buf_len <= isize::MAX`.
    let buf = unsafe { slice::from_raw_parts_mut(args.argv_data.bytes.cast_mut(), buf_len) };
    tokenize_args_into(buf, argv_out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::ffi::CString;

    #[gtest]
    fn get_ints_edge_cases() {
        let mut out = [0 as c_int; 2];
        // SAFETY: `out` has capacity 2; invalid base, non-positive `max_output`, and null `output`
        // are exercised directly.
        unsafe {
            expect_eq!(ExUtilGetInts(c"1,2".as_ptr(), 1, 2, out.as_mut_ptr()), -1);
            expect_eq!(ExUtilGetInts(c"1,2".as_ptr(), 37, 2, out.as_mut_ptr()), -1);
            expect_eq!(ExUtilGetInts(c"1,2".as_ptr(), 10, 0, out.as_mut_ptr()), 0);
            expect_eq!(ExUtilGetInts(c"1,2".as_ptr(), 10, -1, out.as_mut_ptr()), 0);
            expect_eq!(ExUtilGetInts(c"1,2".as_ptr(), 10, 2, null_mut()), -1);
        }
    }

    #[gtest]
    fn c_argv_to_cstrs_validates_bounds_and_nulls() {
        let raw = [c"prog".as_ptr(), c"-q".as_ptr()];
        // SAFETY: `raw` holds 2 valid NUL-terminated C string pointers.
        let parsed = unsafe { c_argv_to_cstrs(2, raw.as_ptr()) };
        expect_eq!(parsed, Some(vec![c"prog", c"-q"]));
        // SAFETY: `argc == 0` with null `argv` is explicitly handled.
        expect_eq!(unsafe { c_argv_to_cstrs(0, null()) }, Some(Vec::new()));
        // SAFETY: Negative `argc` and null `argv` are rejected without dereferencing.
        expect_eq!(unsafe { c_argv_to_cstrs(-1, raw.as_ptr()) }, None);
        // SAFETY: Positive `argc` with null `argv` is rejected without dereferencing.
        expect_eq!(unsafe { c_argv_to_cstrs(1, null()) }, None);
        let with_null = [c"prog".as_ptr(), null()];
        // SAFETY: `with_null` holds 2 pointers, the second null.
        expect_eq!(unsafe { c_argv_to_cstrs(2, with_null.as_ptr()) }, None);
    }

    #[cfg(not(target_os = "windows"))]
    #[gtest]
    fn tokenize_args_into_handles_whitespace_and_limit() {
        let mut buf = b"  -q 75\t-m\r\n4\x0c-o\x0bout.webp  \0".to_vec();
        let mut out = [MaybeUninit::<*const c_char>::uninit(); 8];
        let count = tokenize_args_into(&mut buf, &mut out);
        expect_eq!(count, Some(6));
        let tokens: Vec<&CStr> = out[..6]
            .iter()
            // SAFETY: `tokenize_args_into` initialized `out[..6]` with NUL-terminated pointers
            // into `buf`.
            .map(|slot| unsafe { CStr::from_ptr(slot.assume_init()) })
            .collect();
        expect_eq!(tokens, vec![c"-q", c"75", c"-m", c"4", c"-o", c"out.webp"]);

        let mut exact_buf = b"a b\0".to_vec();
        let mut exact_out = [MaybeUninit::<*const c_char>::uninit(); 2];
        expect_eq!(tokenize_args_into(&mut exact_buf, &mut exact_out), Some(2));

        let mut embedded_nul = b"a b\0c d\0".to_vec();
        let mut nul_out = [MaybeUninit::<*const c_char>::uninit(); 4];
        expect_eq!(tokenize_args_into(&mut embedded_nul, &mut nul_out), Some(2));
        let nul_tokens: Vec<&CStr> = nul_out[..2]
            .iter()
            // SAFETY: `tokenize_args_into` initialized `nul_out[..2]` with NUL-terminated pointers
            // into `embedded_nul`.
            .map(|slot| unsafe { CStr::from_ptr(slot.assume_init()) })
            .collect();
        expect_eq!(nul_tokens, vec![c"a", c"b"]);

        let mut over_buf = b"a b c\0".to_vec();
        let mut small_out = [MaybeUninit::<*const c_char>::uninit(); 2];
        expect_eq!(tokenize_args_into(&mut over_buf, &mut small_out), None);

        let mut empty_ws = b" \t\n\0".to_vec();
        let mut empty_out = [MaybeUninit::<*const c_char>::uninit(); 2];
        expect_eq!(tokenize_args_into(&mut empty_ws, &mut empty_out), Some(0));
    }

    #[gtest]
    fn read_file_to_webp_data_reads_file_and_handles_missing() {
        let dir = std::env::temp_dir();
        let file_path =
            dir.join(format!("libwebp_example_util_safe_data_{}.bin", std::process::id()));
        let payload = b"RIFF\x00\x00\x00\x00WEBP";
        std::fs::write(&file_path, payload).unwrap();
        let path_cstr = CString::new(file_path.to_str().unwrap()).unwrap();

        let mut webp_data = WebPData::default();
        expect_true!(ex_util_read_file_to_webp_data(Some(&path_cstr), &mut webp_data));
        expect_eq!(webp_data.size, payload.len());
        expect_false!(webp_data.bytes.is_null());
        // SAFETY: `ex_util_read_file_to_webp_data` returned `true`, so `webp_data.bytes` is valid
        // for `webp_data.size + 1` initialized bytes with a trailing NUL byte.
        let read_with_nul = unsafe { slice::from_raw_parts(webp_data.bytes, webp_data.size + 1) };
        expect_eq!(&read_with_nul[..payload.len()], payload);
        expect_eq!(read_with_nul[payload.len()], 0);
        // SAFETY: `webp_data` holds a `WebPMalloc` buffer from `ex_util_read_file_to_webp_data`.
        unsafe { webp_data_clear(&mut webp_data) };
        let _ = std::fs::remove_file(&file_path);

        let missing_cstr =
            CString::new(dir.join("libwebp_nonexistent_safe_data_987654321.bin").to_str().unwrap())
                .unwrap();
        expect_false!(ex_util_read_file_to_webp_data(Some(&missing_cstr), &mut webp_data));

        // Empty stdin EOF buffer still allocates a valid NUL-terminated `WebPMalloc` buffer.
        let (empty_ptr, empty_len) = alloc_webp_buffer_with_nul(b"").unwrap();
        expect_eq!(empty_len, 0);
        expect_false!(empty_ptr.is_null());
        // SAFETY: `empty_ptr` is a `WebPMalloc(1)` allocation with a trailing NUL byte.
        expect_eq!(unsafe { *empty_ptr }, 0);
        WebPFree(empty_ptr.cast_mut().cast::<c_void>());
    }

    #[gtest]
    fn init_command_line_arguments_handles_uninit_out_param_and_reinit() {
        let mut uninit_args = MaybeUninit::<CommandLineArguments>::uninit();
        let raw = [c"-q".as_ptr(), c"80".as_ptr()];
        // SAFETY: `uninit_args.as_mut_ptr()` is aligned and exclusively writable, and `raw` holds
        // 2 valid NUL-terminated C string pointers.
        let ok =
            unsafe { ExUtilInitCommandLineArguments(2, raw.as_ptr(), uninit_args.as_mut_ptr()) };
        expect_eq!(ok, 1);
        // SAFETY: `ExUtilInitCommandLineArguments` initialized `uninit_args` before returning `1`.
        let mut args = unsafe { uninit_args.assume_init() };
        expect_eq!(args.argc, 2);
        expect_eq!(args.own_argv, 0);
        // SAFETY: `args.argc == 2` and `args.argv` points to `raw`.
        expect_eq!(unsafe { c_argv_to_cstrs(args.argc, args.argv) }, Some(vec![c"-q", c"80"]));

        // Reject `c"-"` (stdin) in `ex_util_init_command_line_arguments_from_file`.
        // SAFETY: `args.own_argv == 0`.
        expect_false!(unsafe { ex_util_init_command_line_arguments_from_file(c"-", &mut args) });

        #[cfg(not(target_os = "windows"))]
        {
            let dir = std::env::temp_dir();
            let file_path =
                dir.join(format!("libwebp_example_util_reinit_{}.txt", std::process::id()));
            std::fs::write(&file_path, b"-q 75").unwrap();
            let path_cstr = CString::new(file_path.to_str().unwrap()).unwrap();

            // SAFETY: `args.own_argv == 0`.
            expect_true!(unsafe {
                ex_util_init_command_line_arguments_from_file(&path_cstr, &mut args)
            });
            expect_eq!(args.own_argv, 1);
            expect_eq!(args.argc, 2);
            // SAFETY: `args.argv` holds `args.argc` valid NUL-terminated C strings.
            expect_eq!(unsafe { c_argv_to_cstrs(args.argc, args.argv) }, Some(vec![c"-q", c"75"]));

            // Re-initializing from a second file frees prior owned buffers cleanly.
            std::fs::write(&file_path, b"-m 6 -lossless").unwrap();
            // SAFETY: `args` owns `WebPMalloc` buffers from the previous call above.
            expect_true!(unsafe {
                ex_util_init_command_line_arguments_from_file(&path_cstr, &mut args)
            });
            expect_eq!(args.own_argv, 1);
            expect_eq!(args.argc, 3);
            // SAFETY: `args.argv` holds `args.argc` valid NUL-terminated C strings.
            expect_eq!(
                unsafe { c_argv_to_cstrs(args.argc, args.argv) },
                Some(vec![c"-m", c"6", c"-lossless"])
            );

            // Re-initializing using a filename borrowed from `args.argv[0]` does not UAF.
            let next_path =
                dir.join(format!("libwebp_example_util_alias_{}.txt", std::process::id()));
            std::fs::write(&next_path, b"-q 90").unwrap();
            std::fs::write(&file_path, next_path.to_str().unwrap().as_bytes()).unwrap();
            // SAFETY: `args` owns `WebPMalloc` buffers from the previous call above.
            expect_true!(unsafe {
                ex_util_init_command_line_arguments_from_file(&path_cstr, &mut args)
            });
            expect_eq!(args.argc, 1);
            // SAFETY: `args.argv[0]` holds a valid NUL-terminated C string inside `args.argv_data`.
            let borrowed_path = unsafe { CStr::from_ptr(*args.argv) };
            // SAFETY: `args` owns `WebPMalloc` buffers and `ex_util_init_command_line_arguments_from_file`
            // copies `borrowed_path` before freeing prior storage.
            expect_true!(unsafe {
                ex_util_init_command_line_arguments_from_file(borrowed_path, &mut args)
            });
            expect_eq!(args.argc, 2);
            // SAFETY: `args.argv` holds `args.argc` valid NUL-terminated C strings.
            expect_eq!(unsafe { c_argv_to_cstrs(args.argc, args.argv) }, Some(vec![c"-q", c"90"]));

            // Rejecting `c"-"` clears prior owned storage without leaking.
            // SAFETY: `args` owns `WebPMalloc` buffers from the previous call above.
            expect_false!(unsafe {
                ex_util_init_command_line_arguments_from_file(c"-", &mut args)
            });
            expect_eq!(args.own_argv, 0);
            expect_eq!(args.argc, 0);

            // SAFETY: `args.own_argv == 0`.
            unsafe { ex_util_delete_command_line_arguments(&mut args) };
            let _ = std::fs::remove_file(&file_path);
            let _ = std::fs::remove_file(&next_path);
        }
    }
}
