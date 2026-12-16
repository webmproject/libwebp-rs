// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//!   CPU detection functions and macros.

use libc::c_int;
use std::mem::{align_of, size_of, transmute};
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};

//------------------------------------------------------------------------------
// x86 defines.

// WEBP_HAVE_* are used to indicate the presence of the instruction set in dsp
// files without intrinsics, allowing the corresponding Init() to be called.
// Files containing intrinsics will need to be built targeting the instruction
// set so should succeed on one of the earlier tests.

pub const WEBP_USE_SSE2: bool = cfg!(target_feature = "sse2")
    && (!cfg!(feature = "have_config_h") || cfg!(feature = "webp_have_sse2"));
pub const WEBP_HAVE_SSE2: bool = WEBP_USE_SSE2 || cfg!(feature = "webp_have_sse2");

pub const WEBP_USE_SSE41: bool = cfg!(target_arch = "x86_64")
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
// PowerPC defines.

pub const WEBP_USE_VSX: bool = cfg!(all(target_feature = "vsx", target_arch = "powerpc64"))
    && (!cfg!(feature = "have_config_h") || cfg!(feature = "webp_have_vsx"));
pub const WEBP_HAVE_VSX: bool = WEBP_USE_VSX || cfg!(feature = "webp_have_vsx");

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
            let vp8_get_cpu_info = $crate::get_vp8_cpu_info();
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

/// Regularize the definition of WEBP_SWAP_16BIT_CSP (backward compatibility)
pub const WEBP_SWAP_16BIT_CSP: bool = cfg!(feature = "webp_swap_16bit_csp");

/// some endian fix
pub const WORDS_BIGENDIAN: bool = cfg!(target_endian = "big");

/// CPU features queried via [`VP8CPUInfo`], matching C `CPUFeature` in `src/dsp/cpu.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CPUFeature {
    Sse2 = 0,
    Sse3 = 1,
    /// special feature for slow SSSE3 architectures
    SlowSSSE3 = 2,
    Sse4_1 = 3,
    Avx = 4,
    Avx2 = 5,
    Neon = 6,
    Mips32 = 7,
    MIPSdspR2 = 8,
    Msa = 9,
    Vsx = 10,
}

/// returns true if the CPU supports the feature.
pub type VP8CPUInfo = Option<extern "C" fn(feature: CPUFeature) -> c_int>;

const _: () = {
    assert!(size_of::<VP8CPUInfo>() == size_of::<AtomicPtr<()>>());
    assert!(align_of::<VP8CPUInfo>() == align_of::<AtomicPtr<()>>());
};

/// Converts a raw slot pointer back into a [`VP8CPUInfo`] callback.
///
/// # Safety
///
/// `ptr` must either be null or be a valid function pointer obtained by casting an
/// `extern "C" fn(CPUFeature) -> c_int` to `*mut ()`.
#[inline(always)]
unsafe fn ptr_to_cpu_info(ptr: *mut ()) -> VP8CPUInfo {
    if ptr.is_null() {
        None
    } else {
        // SAFETY:
        // Operation: `transmute::<*mut (), extern "C" fn(CPUFeature) -> c_int>(ptr)`.
        // Required contract: `ptr` must be non-null and a valid function pointer with ABI
        // `extern "C" fn(CPUFeature) -> c_int`.
        // Evidence:
        // - `ptr.is_null()` was checked false immediately above.
        // - By this function's `# Safety` precondition, any non-null `ptr` was originally cast
        //   from a valid `extern "C" fn(CPUFeature) -> c_int`.
        Some(unsafe { transmute::<*mut (), extern "C" fn(CPUFeature) -> c_int>(ptr) })
    }
}

/// Atomically loads and returns the current global `VP8GetCPUInfo` callback.
#[inline(always)]
pub fn get_vp8_cpu_info() -> VP8CPUInfo {
    let raw_slot = (&raw mut crate::VP8GetCPUInfo).cast::<*mut ()>();
    // SAFETY:
    // Operation: `AtomicPtr::from_ptr(raw_slot)` (borrow scoped strictly to this `.load` call).
    // Required contract (`AtomicPtr::from_ptr`): `raw_slot` must be non-null, aligned to
    // `align_of::<AtomicPtr<()>>()`, point to a single allocation of size
    // `size_of::<AtomicPtr<()>>()` valid for reads and writes for the duration of the returned
    // reference, and undergo no concurrent non-atomic accesses during that lifetime.
    // Evidence:
    // - The compile-time assertions above prove `VP8CPUInfo` and `AtomicPtr<()>` have identical
    //   size and alignment, and `&raw mut crate::VP8GetCPUInfo` points to the `'static` global
    //   `VP8GetCPUInfo` slot valid for reads and writes for the entire program lifetime.
    // - All safe Rust `VP8GetCPUInfo` reads in `webp_cpu_rs` and `webp_rs` route through
    //   `get_vp8_cpu_info()`, and external C / `unsafe` Rust callers (including
    //   `unsafe fn replace_vp8_cpu_info`) uphold the invariant against concurrent non-atomic
    //   accesses to `VP8GetCPUInfo`.
    let ptr = unsafe { AtomicPtr::from_ptr(raw_slot) }.load(Ordering::Acquire);
    // SAFETY:
    // Operation: `ptr_to_cpu_info(ptr)`.
    // Required contract: `ptr` must be null or a valid `extern "C" fn(CPUFeature) -> c_int`
    // cast to `*mut ()`.
    // Evidence:
    // - `VP8GetCPUInfo` is initialized to `default_cpu_info()` and every value written via
    //   `replace_vp8_cpu_info` or valid C / `unsafe` writes preserving `VP8CPUInfo` is either
    //   null (`None`) or an `extern "C" fn(CPUFeature) -> c_int` pointer.
    unsafe { ptr_to_cpu_info(ptr) }
}

/// Atomically replaces the global `VP8GetCPUInfo` callback and returns the previous callback.
///
/// # Safety
///
/// Callers must guarantee all of the following for the duration of this call and until any
/// subsequent DSP re-initialization completes:
/// - No C or `unsafe` Rust code reads or writes `VP8GetCPUInfo` non-atomically concurrently
///   with this call or any concurrent `get_vp8_cpu_info()` call.
/// - No thread is concurrently executing DSP initialization (`webp_dsp_init_func!` / `*Init()`)
///   or calling through global `static mut` DSP function-pointer tables while `VP8GetCPUInfo`
///   changes or DSP tables are re-initialized.
/// - If `cpu_info` is `Some(f)`, `f` must only return non-zero for [`CPUFeature`] variants whose
///   instructions are supported by the host CPU at runtime, and must not reentrantly mutate
///   `VP8GetCPUInfo` or invoke DSP initialization.
#[inline(always)]
pub unsafe fn replace_vp8_cpu_info(cpu_info: VP8CPUInfo) -> VP8CPUInfo {
    let new_ptr = match cpu_info {
        Some(f) => f as *mut (),
        None => ptr::null_mut(),
    };
    let raw_slot = (&raw mut crate::VP8GetCPUInfo).cast::<*mut ()>();
    // SAFETY:
    // Operation: `AtomicPtr::from_ptr(raw_slot)` (borrow scoped strictly to this `.swap` call).
    // Required contract (`AtomicPtr::from_ptr`): `raw_slot` must be non-null, aligned to
    // `align_of::<AtomicPtr<()>>()`, point to a single allocation of size
    // `size_of::<AtomicPtr<()>>()` valid for reads and writes for the duration of the returned
    // reference, and undergo no concurrent non-atomic accesses during that lifetime.
    // Evidence:
    // - The compile-time assertions above prove `VP8CPUInfo` and `AtomicPtr<()>` have identical
    //   size and alignment, and `&raw mut crate::VP8GetCPUInfo` points to the `'static` global
    //   `VP8GetCPUInfo` slot valid for reads and writes for the entire program lifetime.
    // - By this function's `# Safety` precondition and crate-wide routing of safe `VP8GetCPUInfo`
    //   reads through `get_vp8_cpu_info()`, no non-atomic accesses occur concurrently.
    let prev_ptr = unsafe { AtomicPtr::from_ptr(raw_slot) }.swap(new_ptr, Ordering::AcqRel);
    // SAFETY:
    // Operation: `ptr_to_cpu_info(prev_ptr)`.
    // Required contract: `prev_ptr` must be null or a valid `extern "C" fn(CPUFeature) -> c_int`
    // cast to `*mut ()`.
    // Evidence:
    // - `VP8GetCPUInfo` is initialized to `default_cpu_info()` and every value written via
    //   `replace_vp8_cpu_info` or valid C / `unsafe` writes preserving `VP8CPUInfo` is either
    //   null (`None`) or an `extern "C" fn(CPUFeature) -> c_int` pointer.
    unsafe { ptr_to_cpu_info(prev_ptr) }
}

#[cfg(test)]
pub(crate) static CPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;

    static DUMMY_1_CALLS: AtomicUsize = AtomicUsize::new(0);
    static DUMMY_2_CALLS: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn dummy_cpu_info_1(_: CPUFeature) -> c_int {
        DUMMY_1_CALLS.fetch_add(1, Ordering::Relaxed);
        0
    }

    extern "C" fn dummy_cpu_info_2(_: CPUFeature) -> c_int {
        DUMMY_2_CALLS.fetch_add(1, Ordering::Relaxed);
        0
    }

    struct RestoreVp8CpuInfo(VP8CPUInfo);

    impl Drop for RestoreVp8CpuInfo {
        fn drop(&mut self) {
            // SAFETY: `CPU_TEST_LOCK` remains held until after `_restore` drops, no non-atomic
            // `VP8GetCPUInfo` accesses or DSP init/execution run concurrently, and `self.0` was
            // saved from `VP8GetCPUInfo` so any `Some(f)` accurately reflects host CPU features.
            unsafe {
                replace_vp8_cpu_info(self.0);
            }
        }
    }

    #[gtest]
    fn test_cpu_feature_discriminants_match_c() {
        expect_eq!(CPUFeature::Sse2 as c_int, 0);
        expect_eq!(CPUFeature::Sse3 as c_int, 1);
        expect_eq!(CPUFeature::SlowSSSE3 as c_int, 2);
        expect_eq!(CPUFeature::Sse4_1 as c_int, 3);
        expect_eq!(CPUFeature::Avx as c_int, 4);
        expect_eq!(CPUFeature::Avx2 as c_int, 5);
        expect_eq!(CPUFeature::Neon as c_int, 6);
        expect_eq!(CPUFeature::Mips32 as c_int, 7);
        expect_eq!(CPUFeature::MIPSdspR2 as c_int, 8);
        expect_eq!(CPUFeature::Msa as c_int, 9);
        expect_eq!(CPUFeature::Vsx as c_int, 10);
    }

    #[gtest]
    fn test_webp_dsp_init_func() -> Result<()> {
        let _lock = crate::CPU_TEST_LOCK.lock().expect("CPU_TEST_LOCK poisoned");
        let _restore = RestoreVp8CpuInfo(get_vp8_cpu_info());

        static INIT_CALLS: AtomicUsize = AtomicUsize::new(0);
        webp_dsp_init_func!(test_init, {
            INIT_CALLS.fetch_add(1, Ordering::SeqCst);
        });
        INIT_CALLS.store(0, Ordering::SeqCst);

        // First call runs initialization; repeated call with same callback hits cache.
        // SAFETY: `CPU_TEST_LOCK` prevents concurrent `VP8GetCPUInfo` accesses or DSP init,
        // and `dummy_cpu_info_1` always returns `0` without mutating global state.
        unsafe {
            replace_vp8_cpu_info(Some(dummy_cpu_info_1));
        }
        test_init();
        verify_eq!(INIT_CALLS.load(Ordering::SeqCst), 1)?;
        test_init();
        verify_eq!(INIT_CALLS.load(Ordering::SeqCst), 1)?;

        // Changing `VP8GetCPUInfo` to a different callback re-runs initialization once.
        // SAFETY: `CPU_TEST_LOCK` prevents concurrent `VP8GetCPUInfo` accesses or DSP init,
        // and `dummy_cpu_info_2` always returns `0` without mutating global state.
        let prev = unsafe { replace_vp8_cpu_info(Some(dummy_cpu_info_2)) };
        verify_eq!(prev.map(|f| f as usize), Some(dummy_cpu_info_1 as usize))?;
        test_init();
        test_init();
        verify_eq!(INIT_CALLS.load(Ordering::SeqCst), 2)?;

        // Changing `VP8GetCPUInfo` to `None` re-runs initialization once, then caches `None`.
        // SAFETY: `CPU_TEST_LOCK` prevents concurrent `VP8GetCPUInfo` accesses or DSP init,
        // and `None` disables SIMD feature reporting.
        let prev = unsafe { replace_vp8_cpu_info(None) };
        verify_eq!(prev.map(|f| f as usize), Some(dummy_cpu_info_2 as usize))?;
        verify_true!(get_vp8_cpu_info().is_none())?;
        test_init();
        test_init();
        verify_eq!(INIT_CALLS.load(Ordering::SeqCst), 3)?;

        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[gtest]
    fn test_webp_dsp_init_func_concurrent() -> Result<()> {
        let _lock = crate::CPU_TEST_LOCK.lock().expect("CPU_TEST_LOCK poisoned");
        let _restore = RestoreVp8CpuInfo(get_vp8_cpu_info());
        // SAFETY: `CPU_TEST_LOCK` is held, worker threads are not spawned yet, no DSP init is
        // running, and `dummy_cpu_info_1` always returns `0` without mutating global state.
        unsafe {
            replace_vp8_cpu_info(Some(dummy_cpu_info_1));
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

    #[cfg(not(target_family = "wasm"))]
    #[gtest]
    fn test_get_replace_vp8_cpu_info_concurrent() -> Result<()> {
        let _lock = crate::CPU_TEST_LOCK.lock().expect("CPU_TEST_LOCK poisoned");
        let _restore = RestoreVp8CpuInfo(get_vp8_cpu_info());

        const NUM_THREADS: usize = 4;
        let barrier = Barrier::new(NUM_THREADS);
        let barrier_ref = &barrier;
        std::thread::scope(|s| {
            for tid in 0..NUM_THREADS {
                s.spawn(move || {
                    barrier_ref.wait();
                    for iter in 0..50 {
                        if tid == 0 {
                            let next: VP8CPUInfo = match iter % 3 {
                                0 => Some(dummy_cpu_info_1),
                                1 => Some(dummy_cpu_info_2),
                                _ => None,
                            };
                            // SAFETY: `CPU_TEST_LOCK` is held so no non-atomic `VP8GetCPUInfo`
                            // accesses or DSP init/execution occur; worker threads only perform
                            // atomic `get_vp8_cpu_info()` loads and call the pure `0`-returning
                            // dummy callbacks.
                            unsafe {
                                replace_vp8_cpu_info(next);
                            }
                        } else {
                            let info = get_vp8_cpu_info();
                            if let Some(f) = info {
                                let _ = f(CPUFeature::Sse2);
                            }
                        }
                    }
                });
            }
        });

        Ok(())
    }

    // Expected values on the default configurations (no `have_config_h`).

    #[cfg(all(target_arch = "x86_64", not(feature = "have_config_h")))]
    #[gtest]
    fn test_cpu_feature_constants_x86_64() {
        expect_true!(WEBP_USE_SSE2);
        expect_true!(WEBP_HAVE_SSE2);
        expect_true!(WEBP_USE_SSE41);
        expect_true!(WEBP_HAVE_SSE41);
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
