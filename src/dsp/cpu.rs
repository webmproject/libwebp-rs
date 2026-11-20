// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//!   CPU detection functions and macros.

use libc::c_int;

//------------------------------------------------------------------------------
// x86 defines.

// WEBP_HAVE_* are used to indicate the presence of the instruction set in dsp
// files without intrinsics, allowing the corresponding Init() to be called.
// Files containing intrinsics will need to be built targeting the instruction
// set so should succeed on one of the earlier tests.

pub const WEBP_USE_SSE2: bool = cfg!(target_feature = "sse2")
    && (!cfg!(feature = "have_config_h") || cfg!(feature = "webp_have_sse2"));
pub const WEBP_HAVE_SSE2: bool = WEBP_USE_SSE2 || cfg!(feature = "webp_have_sse2");

pub const WEBP_USE_SSE41: bool = cfg!(target_feature = "sse4.1")
    && (!cfg!(feature = "have_config_h") || cfg!(feature = "webp_have_sse41"));
pub const WEBP_HAVE_SSE41: bool = WEBP_USE_SSE41 || cfg!(feature = "webp_have_sse41");

pub const WEBP_USE_AVX2: bool = cfg!(any(target_arch = "x86", target_arch = "x86_64"))
    && (!cfg!(feature = "have_config_h") || cfg!(feature = "webp_have_avx2"));
pub const WEBP_HAVE_AVX2: bool = WEBP_USE_AVX2 || cfg!(feature = "webp_have_avx2");

//------------------------------------------------------------------------------
// Arm defines.

/// The intrinsics currently cause compiler errors with arm-nacl-gcc and the
/// inline assembly would need to be modified for use with Native Client.
const COMPILE_TIME_NEON: bool = cfg!(target_feature = "neon")
    && (!cfg!(feature = "have_config_h") || cfg!(feature = "webp_have_neon"))
    && !cfg!(target_os = "nacl");

pub const WEBP_USE_NEON: bool = COMPILE_TIME_NEON || WEBP_ANDROID_NEON;

/// Android targets that may have NEON
pub const WEBP_ANDROID_NEON: bool = !COMPILE_TIME_NEON
    && cfg!(all(
        target_os = "android",
        target_arch = "arm",
        target_feature = "v7",
        target_feature = "aclass",
        feature = "have_cpu_features_h",
    ));

// Note: ARM64 is supported in Visual Studio 2017, but requires the direct
// inclusion of arm64_neon.h; Visual Studio 2019 includes this file in
// arm_neon.h. Compile errors were seen with Visual Studio 2019 16.4 with
// vtbl4_u8(); a fix was made in 16.6.

pub const WEBP_AARCH64: bool = cfg!(target_arch = "aarch64") || cfg!(target_arch = "arm64ec");

pub const WEBP_HAVE_NEON: bool = WEBP_USE_NEON || cfg!(feature = "webp_have_neon");

//------------------------------------------------------------------------------

pub const WEBP_DSP_OMIT_C_CODE: bool = true;

pub const WEBP_NEON_OMIT_C_CODE: bool = WEBP_USE_NEON && WEBP_DSP_OMIT_C_CODE;

//------------------------------------------------------------------------------

pub const WEBP_MSAN: bool = cfg!(feature = "webp_msan");

// Defines an Init + helper function that control multiple initialization of
// function pointers / tables.
/* Usage:
   webp_dsp_init_func!(init_func, {
       ...function body
   });
*/
#[macro_export]
macro_rules! webp_dsp_init_func {
    ($name:ident, $body:block) => {
        fn $name() {
            static LAST_CPU_INFO_USED: ::std::sync::Mutex<Option<$crate::VP8CPUInfo>> =
                ::std::sync::Mutex::new(None);

            let mut last_cpu_info_used =
                LAST_CPU_INFO_USED.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Matches C: callers must not modify `VP8GetCPUInfo` concurrently
            // with DSP init.
            let vp8_get_cpu_info = unsafe { ::std::ptr::read(&raw const $crate::VP8GetCPUInfo) };
            #[allow(unpredictable_function_pointer_comparisons)]
            let should_init = *last_cpu_info_used != Some(vp8_get_cpu_info);
            if should_init {
                *last_cpu_info_used = None;
                fn body() $body
                body();
                *last_cpu_info_used = Some(vp8_get_cpu_info);
            }
        }
    };
}

// TODO: b/425837989 - Consider removing this function in phase 2.
/// If 'ptr' is NULL, returns NULL. Otherwise returns 'ptr + off'.
/// Prevents undefined behavior sanitizer nullptr-with-nonzero-offset warning.
#[inline(always)]
pub unsafe fn webp_offset_ptr<T>(ptr: *const T, off: isize) -> *const T {
    unsafe {
        if ptr.is_null() {
            ptr
        } else {
            ptr.offset(off)
        }
    }
}

/// Regularize the definition of WEBP_SWAP_16BIT_CSP (backward compatibility)
pub const WEBP_SWAP_16BIT_CSP: bool = cfg!(feature = "webp_swap_16bit_csp");

/// some endian fix
pub const WORDS_BIGENDIAN: bool = cfg!(target_endian = "big");

#[repr(C)]
#[derive(PartialEq)]
pub enum CPUFeature {
    Sse2,
    Sse3,
    /// special feature for slow SSSE3 architectures
    SlowSSSE3,
    Sse4_1,
    Avx,
    Avx2,
    Neon,
}

/// returns true if the CPU supports the feature.
pub type VP8CPUInfo = Option<extern "C" fn(feature: CPUFeature) -> c_int>;

#[cfg(test)]
pub(crate) static CPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;

    extern "C" fn dummy_cpu_info_1(_: CPUFeature) -> c_int {
        1
    }

    extern "C" fn dummy_cpu_info_2(_: CPUFeature) -> c_int {
        0
    }

    struct RestoreVp8CpuInfo(VP8CPUInfo);

    impl Drop for RestoreVp8CpuInfo {
        fn drop(&mut self) {
            // SAFETY: Caller holds `CPU_TEST_LOCK`, serializing test access to `VP8GetCPUInfo`.
            unsafe {
                ptr::write(&raw mut crate::VP8GetCPUInfo, self.0);
            }
        }
    }

    #[gtest]
    fn test_webp_dsp_init_func() -> Result<()> {
        let _lock = crate::CPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `CPU_TEST_LOCK` serializes test reads and writes of `VP8GetCPUInfo`.
        let _restore = RestoreVp8CpuInfo(unsafe { ptr::read(&raw const crate::VP8GetCPUInfo) });

        static INIT_CALLS: AtomicUsize = AtomicUsize::new(0);
        webp_dsp_init_func!(test_init, {
            INIT_CALLS.fetch_add(1, Ordering::SeqCst);
        });
        INIT_CALLS.store(0, Ordering::SeqCst);

        // First call runs initialization; repeated call with same callback hits cache.
        // SAFETY: `CPU_TEST_LOCK` serializes test writes to `VP8GetCPUInfo`.
        unsafe {
            ptr::write(&raw mut crate::VP8GetCPUInfo, Some(dummy_cpu_info_1));
        }
        test_init();
        verify_eq!(INIT_CALLS.load(Ordering::SeqCst), 1)?;
        test_init();
        verify_eq!(INIT_CALLS.load(Ordering::SeqCst), 1)?;

        // Changing `VP8GetCPUInfo` to a different callback re-runs initialization once.
        // SAFETY: `CPU_TEST_LOCK` serializes test writes to `VP8GetCPUInfo`.
        unsafe {
            ptr::write(&raw mut crate::VP8GetCPUInfo, Some(dummy_cpu_info_2));
        }
        test_init();
        test_init();
        verify_eq!(INIT_CALLS.load(Ordering::SeqCst), 2)?;

        // Changing `VP8GetCPUInfo` to `None` re-runs initialization once, then caches `None`.
        // SAFETY: `CPU_TEST_LOCK` serializes test writes to `VP8GetCPUInfo`.
        unsafe {
            ptr::write(&raw mut crate::VP8GetCPUInfo, None);
        }
        test_init();
        test_init();
        verify_eq!(INIT_CALLS.load(Ordering::SeqCst), 3)?;

        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[gtest]
    fn test_webp_dsp_init_func_concurrent() -> Result<()> {
        let _lock = crate::CPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `CPU_TEST_LOCK` serializes test reads and writes of `VP8GetCPUInfo`.
        let _restore = RestoreVp8CpuInfo(unsafe { ptr::read(&raw const crate::VP8GetCPUInfo) });
        // SAFETY: `CPU_TEST_LOCK` is held and worker threads have not been spawned yet.
        unsafe {
            ptr::write(&raw mut crate::VP8GetCPUInfo, Some(dummy_cpu_info_1));
        }

        static CONCURRENT_INIT_CALLS: AtomicUsize = AtomicUsize::new(0);
        webp_dsp_init_func!(concurrent_test_init, {
            CONCURRENT_INIT_CALLS.fetch_add(1, Ordering::SeqCst);
        });
        CONCURRENT_INIT_CALLS.store(0, Ordering::SeqCst);

        const NUM_THREADS: usize = 4;
        let barrier = Barrier::new(NUM_THREADS);
        std::thread::scope(|s| {
            for _ in 0..NUM_THREADS {
                s.spawn(|| {
                    barrier.wait();
                    for _ in 0..50 {
                        concurrent_test_init();
                    }
                });
            }
        });

        verify_eq!(CONCURRENT_INIT_CALLS.load(Ordering::SeqCst), 1)?;
        Ok(())
    }

    // Expected values on the default configurations (no `have_config_h`).

    #[cfg(all(target_arch = "x86_64", not(feature = "have_config_h")))]
    #[gtest]
    fn test_cpu_feature_constants_x86_64() {
        expect_true!(WEBP_USE_SSE2);
        expect_true!(WEBP_HAVE_SSE2);
        expect_eq!(WEBP_USE_SSE41, cfg!(target_feature = "sse4.1"));
        expect_true!(WEBP_USE_AVX2);
        expect_true!(WEBP_HAVE_AVX2);
        expect_false!(WEBP_USE_NEON);
        expect_false!(WEBP_ANDROID_NEON);
    }

    #[cfg(all(target_arch = "aarch64", not(feature = "have_config_h")))]
    #[gtest]
    fn test_cpu_feature_constants_aarch64() {
        expect_true!(WEBP_USE_NEON);
        expect_true!(WEBP_HAVE_NEON);
        expect_false!(WEBP_ANDROID_NEON);
        expect_false!(WEBP_USE_SSE2);
    }

    // Android ARMv7 without baseline NEON only gets NEON through cpu-features.h.
    #[cfg(all(target_os = "android", target_arch = "arm", not(target_feature = "neon")))]
    #[gtest]
    fn test_cpu_feature_constants_android_armv7() {
        expect_eq!(WEBP_ANDROID_NEON, cfg!(feature = "have_cpu_features_h"));
        expect_eq!(WEBP_USE_NEON, WEBP_ANDROID_NEON);
    }
}
