// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Utility functions used by the example programs.

#[cfg(feature = "capi_prefix")]
macro_rules! prefix {
    ($name:expr) => {
        concat!("R_", stringify!($name))
    };
}

#[cfg(not(feature = "capi_prefix"))]
macro_rules! prefix {
    ($name:expr) => {
        stringify!($name)
    };
}

#[path = "example_util_impl.rs"]
pub(crate) mod example_util_impl;
#[path = "stopwatch.rs"]
pub mod stopwatch;

use libc::{c_char, c_int};
use webp_rs::webp::mux_types::WebPData;

pub use crate::example_utils_rs::example_util_impl::*;

// -----------------------------------------------------------------------------
// Command-line arguments

/// Command-line arguments container, optionally owning a file-backed buffer.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CommandLineArguments {
    /// Number of command-line arguments in `argv`.
    pub argc: c_int,
    /// Pointer to an array of `argc` NUL-terminated argument strings.
    pub argv: *mut *const c_char,
    /// File-backed buffer holding tokenized argument strings when `own_argv != 0`.
    pub argv_data: WebPData,
    /// Non-zero when `argv` and `argv_data` are owned and must be freed by
    /// [`ExUtilDeleteCommandLineArguments`].
    pub own_argv: c_int,
}

// -----------------------------------------------------------------------------
// ==== RUST PORT ====
// -----------------------------------------------------------------------------

impl Default for CommandLineArguments {
    fn default() -> Self {
        Self { argc: 0, argv: std::ptr::null_mut(), argv_data: WebPData::default(), own_argv: 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::example_utils_rs::stopwatch::{Stopwatch, StopwatchReadAndReset, StopwatchReset};
    use googletest::prelude::*;
    use std::ffi::{CStr, CString};
    use std::ptr::{null, null_mut};
    use std::time::Duration;
    use webp_rs::webp::mux_types::webp_data_clear;

    #[gtest]
    fn test_get_uint_and_int_valid_bases() {
        let mut error: c_int = 0;

        // Base 10
        // SAFETY: Valid NUL-terminated C string literals and aligned mutable `error` pointer.
        unsafe {
            expect_eq!(ExUtilGetUInt(c"0".as_ptr(), 10, &mut error), 0);
            expect_eq!(ExUtilGetUInt(c"4294967295".as_ptr(), 10, &mut error), u32::MAX);
            expect_eq!(ExUtilGetInt(c"12345".as_ptr(), 10, &mut error), 12345);
            expect_eq!(ExUtilGetInt(c"-42".as_ptr(), 10, &mut error), -42);
        }
        expect_eq!(error, 0);

        // Base 16
        // SAFETY: Valid NUL-terminated C string literals and aligned mutable `error` pointer.
        unsafe {
            expect_eq!(ExUtilGetUInt(c"ff".as_ptr(), 16, &mut error), 0xff);
            expect_eq!(ExUtilGetUInt(c"0xdeadbeef".as_ptr(), 16, &mut error), 0xdead_beef);
        }
        expect_eq!(error, 0);

        // Base 0 (auto-detect decimal, hex, octal)
        // SAFETY: Valid NUL-terminated C string literals and aligned mutable `error` pointer.
        unsafe {
            expect_eq!(ExUtilGetInt(c"100".as_ptr(), 0, &mut error), 100);
            expect_eq!(ExUtilGetInt(c"0x2a".as_ptr(), 0, &mut error), 42);
            expect_eq!(ExUtilGetInt(c"077".as_ptr(), 0, &mut error), 63);
        }
        expect_eq!(error, 0);
    }

    #[gtest]
    fn test_get_uint_and_int_errors_and_chaining() {
        // Invalid string sets *error = 1 and returns 0.
        let mut error: c_int = 0;
        // SAFETY: Valid C string literals or null pointers and aligned `error` pointers.
        unsafe {
            expect_eq!(ExUtilGetUInt(c"not_an_int".as_ptr(), 10, &mut error), 0);
            expect_eq!(error, 1);

            // Subsequent valid call preserves prior *error == 1.
            expect_eq!(ExUtilGetInt(c"99".as_ptr(), 10, &mut error), 99);
            expect_eq!(error, 1);

            // Subsequent invalid call keeps *error == 1.
            expect_eq!(ExUtilGetInt(c"bad".as_ptr(), 10, &mut error), 0);
            expect_eq!(error, 1);

            // Empty string fails.
            let mut empty_err: c_int = 0;
            expect_eq!(ExUtilGetInt(c"".as_ptr(), 10, &mut empty_err), 0);
            expect_eq!(empty_err, 1);

            // NULL input sets *error = 1 and returns 0.
            let mut null_err: c_int = 0;
            expect_eq!(ExUtilGetUInt(null(), 10, &mut null_err), 0);
            expect_eq!(null_err, 1);

            // NULL error pointer is tolerated on both valid and invalid inputs.
            expect_eq!(ExUtilGetUInt(c"77".as_ptr(), 10, null_mut()), 77);
            expect_eq!(ExUtilGetUInt(c"bad".as_ptr(), 10, null_mut()), 0);
            expect_eq!(ExUtilGetUInt(null(), 10, null_mut()), 0);
        }
    }

    #[gtest]
    fn test_get_float() {
        let mut error: c_int = 0;
        // SAFETY: Valid C string literals or null pointers and aligned `error` pointers.
        unsafe {
            expect_eq!(ExUtilGetFloat(c"3.5".as_ptr(), &mut error), 3.5_f32);
            expect_eq!(ExUtilGetFloat(c"-0.25".as_ptr(), &mut error), -0.25_f32);
            expect_eq!(ExUtilGetFloat(c"1e2".as_ptr(), &mut error), 100.0_f32);
            expect_eq!(error, 0);

            // Invalid string sets *error = 1.
            expect_eq!(ExUtilGetFloat(c"xyz".as_ptr(), &mut error), 0.0_f32);
            expect_eq!(error, 1);

            // Subsequent valid parse preserves prior *error == 1.
            expect_eq!(ExUtilGetFloat(c"2.0".as_ptr(), &mut error), 2.0_f32);
            expect_eq!(error, 1);

            // NULL input sets *error = 1 and returns 0.0.
            let mut null_err: c_int = 0;
            expect_eq!(ExUtilGetFloat(null(), &mut null_err), 0.0_f32);
            expect_eq!(null_err, 1);

            // NULL error pointer is tolerated.
            expect_eq!(ExUtilGetFloat(c"bad".as_ptr(), null_mut()), 0.0_f32);
            expect_eq!(ExUtilGetFloat(null(), null_mut()), 0.0_f32);
        }
    }

    #[gtest]
    fn test_get_ints() {
        let mut out = [0 as c_int; 5];
        // SAFETY: `out` has capacity 5 matching `max_output = 5`, and inputs are valid C strings.
        let count = unsafe { ExUtilGetInts(c"10,-20,30".as_ptr(), 10, 5, out.as_mut_ptr()) };
        expect_eq!(count, 3);
        expect_eq!(out[..3], [10, -20, 30]);

        // Cap at max_output.
        let mut capped = [0 as c_int; 2];
        // SAFETY: `capped` has capacity 2 matching `max_output = 2`.
        let capped_count =
            unsafe { ExUtilGetInts(c"1,2,3,4".as_ptr(), 10, 2, capped.as_mut_ptr()) };
        expect_eq!(capped_count, 2);
        expect_eq!(capped, [1, 2]);

        // Base 0 hex list.
        let mut hex_out = [0 as c_int; 3];
        // SAFETY: `hex_out` has capacity 3 matching `max_output = 3`.
        let hex_count =
            unsafe { ExUtilGetInts(c"0x10,20,0xff".as_ptr(), 0, 3, hex_out.as_mut_ptr()) };
        expect_eq!(hex_count, 3);
        expect_eq!(hex_out, [16, 20, 255]);

        // Error in middle or trailing comma returns -1.
        // SAFETY: `out` has capacity 5 matching `max_output = 5`.
        unsafe {
            expect_eq!(ExUtilGetInts(c"10,abc,30".as_ptr(), 10, 5, out.as_mut_ptr()), -1);
            expect_eq!(ExUtilGetInts(c"10,".as_ptr(), 10, 5, out.as_mut_ptr()), -1);
            // NULL input returns 0.
            expect_eq!(ExUtilGetInts(null(), 10, 5, out.as_mut_ptr()), 0);
        }
    }

    #[gtest]
    fn test_command_line_arguments_direct_and_flag() {
        // NULL args / argv returns 0.
        let mut cmd_args = CommandLineArguments::default();
        // SAFETY: Null pointers are explicitly handled by `ExUtilInitCommandLineArguments`
        // and `ExUtilDeleteCommandLineArguments`.
        unsafe {
            expect_eq!(ExUtilInitCommandLineArguments(1, null(), &mut cmd_args), 0);
            expect_eq!(ExUtilInitCommandLineArguments(1, null(), null_mut()), 0);
            ExUtilDeleteCommandLineArguments(null_mut());
        }

        // Multiple arguments: stored directly without owning allocation.
        let raw_args = [c"-q".as_ptr(), c"80".as_ptr(), c"input.png".as_ptr()];
        // SAFETY: `raw_args` has 3 valid C string pointers and `cmd_args` is valid.
        expect_eq!(
            unsafe { ExUtilInitCommandLineArguments(3, raw_args.as_ptr(), &mut cmd_args) },
            1
        );
        expect_eq!(cmd_args.argc, 3);
        expect_eq!(cmd_args.own_argv, 0);
        expect_eq!(cmd_args.argv.cast_const(), raw_args.as_ptr());
        // SAFETY: `cmd_args` was initialized by `ExUtilInitCommandLineArguments`.
        unsafe { ExUtilDeleteCommandLineArguments(&mut cmd_args) };
        expect_eq!(cmd_args.argc, 0);
        expect_eq!(cmd_args.argv, null_mut());
        expect_eq!(cmd_args.own_argv, 0);

        // Single `-flag` argument: NOT treated as a file path.
        let single_flag = [c"-version".as_ptr()];
        // SAFETY: `single_flag` has 1 valid C string pointer and `cmd_args` is valid.
        expect_eq!(
            unsafe { ExUtilInitCommandLineArguments(1, single_flag.as_ptr(), &mut cmd_args) },
            1
        );
        expect_eq!(cmd_args.argc, 1);
        expect_eq!(cmd_args.own_argv, 0);
        // SAFETY: `cmd_args.argv` points to `single_flag[0]`, a valid C string literal.
        let arg0 = unsafe { CStr::from_ptr(*cmd_args.argv) };
        expect_eq!(arg0, c"-version");
        // SAFETY: `cmd_args` was initialized by `ExUtilInitCommandLineArguments`.
        unsafe { ExUtilDeleteCommandLineArguments(&mut cmd_args) };
    }

    #[gtest]
    fn test_command_line_arguments_from_file_and_missing_file() {
        #[cfg(target_os = "windows")]
        {
            let file_argv = [c"args.txt".as_ptr()];
            let mut cmd_args = CommandLineArguments::default();
            // SAFETY: `file_argv` has 1 valid NUL-terminated C string pointer and `cmd_args` is
            // valid.
            expect_eq!(
                unsafe { ExUtilInitCommandLineArguments(1, file_argv.as_ptr(), &mut cmd_args) },
                0
            );
            expect_eq!(cmd_args.argc, 1);
            expect_eq!(cmd_args.own_argv, 0);
        }
        #[cfg(not(target_os = "windows"))]
        {
            let dir = std::env::temp_dir();
            let file_path =
                dir.join(format!("libwebp_example_util_args_{}.txt", std::process::id()));
            std::fs::write(&file_path, b"  -q 75\t-m\r\n4\x0c-o\x0bout.webp  ").unwrap();

            let (_holder, file_ptr) = to_platform_path(&file_path);
            let file_argv = [file_ptr];
            let mut cmd_args = CommandLineArguments::default();

            // SAFETY: `file_argv` has 1 valid NUL-terminated path pointer and `cmd_args` is valid.
            expect_eq!(
                unsafe { ExUtilInitCommandLineArguments(1, file_argv.as_ptr(), &mut cmd_args) },
                1
            );
            expect_eq!(cmd_args.own_argv, 1);
            expect_eq!(cmd_args.argc, 6);

            let parsed: Vec<&CStr> = (0..cmd_args.argc as usize)
                // SAFETY: `cmd_args.argv` holds `cmd_args.argc` valid NUL-terminated C strings.
                .map(|i| unsafe { CStr::from_ptr(*cmd_args.argv.add(i)) })
                .collect();
            expect_eq!(parsed, vec![c"-q", c"75", c"-m", c"4", c"-o", c"out.webp"]);

            // SAFETY: `cmd_args` was initialized by `ExUtilInitCommandLineArguments`.
            unsafe { ExUtilDeleteCommandLineArguments(&mut cmd_args) };
            expect_eq!(cmd_args.argc, 0);
            expect_eq!(cmd_args.argv, null_mut());
            expect_eq!(cmd_args.own_argv, 0);
            expect_eq!(cmd_args.argv_data.bytes, null());
            expect_eq!(cmd_args.argv_data.size, 0);

            // File exceeding MAX_ARGC (16384) fails and cleans up `cmd_args`.
            std::fs::write(&file_path, "a ".repeat(16385)).unwrap();
            // SAFETY: `file_argv` has 1 valid NUL-terminated path pointer and `cmd_args` is valid.
            expect_eq!(
                unsafe { ExUtilInitCommandLineArguments(1, file_argv.as_ptr(), &mut cmd_args) },
                0
            );
            expect_eq!(cmd_args.argc, 0);
            expect_eq!(cmd_args.argv, null_mut());
            expect_eq!(cmd_args.own_argv, 0);
            expect_eq!(cmd_args.argv_data.bytes, null());

            let _ = std::fs::remove_file(&file_path);

            // Non-existent file returns 0.
            let missing_path = dir.join("libwebp_nonexistent_args_file_987654321.txt");
            let (_missing_holder, missing_ptr) = to_platform_path(&missing_path);
            let missing_argv = [missing_ptr];
            // SAFETY: `missing_argv` has 1 valid NUL-terminated path pointer and `cmd_args` is
            // valid.
            expect_eq!(
                unsafe { ExUtilInitCommandLineArguments(1, missing_argv.as_ptr(), &mut cmd_args) },
                0
            );
            expect_eq!(cmd_args.own_argv, 0);
        }
    }

    #[gtest]
    fn test_read_file_to_webp_data() {
        let dir = std::env::temp_dir();
        let file_path = dir.join(format!("libwebp_example_util_data_{}.bin", std::process::id()));
        let payload = b"RIFF\x00\x00\x00\x00WEBP";
        std::fs::write(&file_path, payload).unwrap();

        let (_holder, file_ptr) = to_platform_path(&file_path);

        // NULL webp_data returns 0.
        // SAFETY: Null `webp_data` is handled by `ExUtilReadFileToWebPData`.
        expect_eq!(unsafe { ExUtilReadFileToWebPData(file_ptr, null_mut()) }, 0);

        let mut webp_data = WebPData::default();
        // SAFETY: `file_ptr` is a valid NUL-terminated path and `webp_data` is valid.
        expect_eq!(unsafe { ExUtilReadFileToWebPData(file_ptr, &mut webp_data) }, 1);
        expect_eq!(webp_data.size, payload.len());
        // SAFETY: `ExUtilReadFileToWebPData` succeeded, so `webp_data.bytes` is valid
        // for `webp_data.size` initialized bytes.
        let read_slice = unsafe { std::slice::from_raw_parts(webp_data.bytes, webp_data.size) };
        expect_eq!(read_slice, payload);

        // SAFETY: `webp_data` holds a buffer allocated by `WebPMalloc`.
        unsafe { webp_data_clear(&mut webp_data) };
        let _ = std::fs::remove_file(&file_path);

        // Missing file returns 0 and leaves webp_data empty.
        let missing_path = dir.join("libwebp_nonexistent_webp_data_987654321.bin");
        let (_missing_holder, missing_ptr) = to_platform_path(&missing_path);
        // SAFETY: `missing_ptr` is a valid NUL-terminated path and `webp_data` is valid.
        expect_eq!(unsafe { ExUtilReadFileToWebPData(missing_ptr, &mut webp_data) }, 0);
    }

    #[gtest]
    fn test_stopwatch() {
        let mut watch = Stopwatch::new();
        // Before first reset, StopwatchReadAndReset returns 0.0 and starts timing.
        expect_eq!(StopwatchReadAndReset(&mut watch), 0.0);

        StopwatchReset(&mut watch);
        std::thread::sleep(Duration::from_millis(10));
        let elapsed = StopwatchReadAndReset(&mut watch);
        expect_pred!(elapsed >= 0.005);

        // Immediate second read after reset should be non-negative and small.
        let elapsed_after_reset = watch.read_and_reset();
        expect_pred!(elapsed_after_reset >= 0.0);
        watch.reset();
        expect_pred!(watch.read_and_reset() >= 0.0);
    }

    // Test Utilities
    // -------------------------------------------------------------------------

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
        let ptr = wide.as_ptr().cast::<c_char>();
        (wide, ptr)
    }
}
