// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! CPU detection

use crate::{CPUFeature, VP8CPUInfo};
#[cfg(target_os = "emscripten")]
use crate::{WEBP_HAVE_NEON, WEBP_HAVE_SSE2, WEBP_HAVE_SSE41};
use libc::c_int;

//------------------------------------------------------------------------------
// SSE2 detection.
//

/*
// apple/darwin gcc-4.0.1 defines __PIC__, but not __pic__ with -fPIC.
#if (defined(__pic__) || defined(__PIC__)) && defined(__i386__)
static WEBP_INLINE void GetCPUInfo(int cpu_info[4], int info_type) {
  __asm__ volatile (
    "mov %%ebx, %%edi\n"
    "cpuid\n"
    "xchg %%edi, %%ebx\n"
    : "=a"(cpu_info[0]), "=D"(cpu_info[1]), "=c"(cpu_info[2]), "=d"(cpu_info[3])
    : "a"(info_type), "c"(0));
}
#elif defined(__i386__) || defined(__x86_64__)
static WEBP_INLINE void GetCPUInfo(int cpu_info[4], int info_type) {
  __asm__ volatile (
    "cpuid\n"
    : "=a"(cpu_info[0]), "=b"(cpu_info[1]), "=c"(cpu_info[2]), "=d"(cpu_info[3])
    : "a"(info_type), "c"(0));
}
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))

#if defined(_MSC_FULL_VER) && _MSC_FULL_VER >= 150030729  // >= VS2008 SP1
#include <intrin.h>
#define GetCPUInfo(info, type) __cpuidex(info, type, 0)  // set ecx=0
#define WEBP_HAVE_MSC_CPUID
#elif _MSC_VER > 1310
#include <intrin.h>
#define GetCPUInfo __cpuid
#define WEBP_HAVE_MSC_CPUID
#endif

#endif

// NaCl has no support for xgetbv or the raw opcode.
#if !defined(__native_client__) && (defined(__i386__) || defined(__x86_64__))
static WEBP_INLINE uint64_t xgetbv(void) {
  const uint32_t ecx = 0;
  uint32_t eax, edx;
  // Use the raw opcode for xgetbv for compatibility with older toolchains.
  __asm__ volatile (
    ".byte 0x0f, 0x01, 0xd0\n"
    : "=a"(eax), "=d"(edx) : "c" (ecx));
  return ((uint64_t)edx << 32) | eax;
}
#elif (defined(_M_X64) || defined(_M_IX86)) && \
      defined(_MSC_FULL_VER) && _MSC_FULL_VER >= 160040219  // >= VS2010 SP1
#include <immintrin.h>
#define xgetbv() _xgetbv(0)
#elif defined(_MSC_VER) && defined(_M_IX86)
static WEBP_INLINE uint64_t xgetbv(void) {
  uint32_t eax_, edx_;
  __asm {
    xor ecx, ecx  // ecx = 0
    // Use the raw opcode for xgetbv for compatibility with older toolchains.
    __asm _emit 0x0f __asm _emit 0x01 __asm _emit 0xd0
    mov eax_, eax
    mov edx_, edx
  }
  return ((uint64_t)edx_ << 32) | eax_;
}
#else
#define xgetbv() 0U  // no AVX for older x64 or unrecognized toolchains.
#endif
*/

#[inline(always)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn get_cpu_info(cpu_info: &mut [c_int; 4], info_type: c_int) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::__cpuid_count;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::__cpuid_count;

    #[allow(unused_unsafe)]
    let result = unsafe { __cpuid_count(info_type as u32, 0) };
    cpu_info[0] = result.eax as c_int;
    cpu_info[1] = result.ebx as c_int;
    cpu_info[2] = result.ecx as c_int;
    cpu_info[3] = result.edx as c_int;
}

#[inline(always)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn xgetbv() -> u64 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::_xgetbv;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::_xgetbv;
    unsafe { _xgetbv(0) }
}

/// helper function for run-time detection of slow SSSE3 platforms
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn check_slow_model(info: c_int) -> bool {
    // Table listing display models with longer latencies for the bsr instruction
    // (ie 2 cycles vs 10/16 cycles) and some SSSE3 instructions like pshufb.
    // Refer to Intel 64 and IA-32 Architectures Optimization Reference Manual.
    const SLOW_MODELS: [c_int; 6] = [
        0x37, 0x4a, 0x4d, // Silvermont Microarchitecture
        0x1c, 0x26, 0x27, // Atom Microarchitecture
    ];
    let model = ((info & 0xf0000) >> 12) | ((info >> 4) & 0xf);
    let family = (info >> 8) & 0xf;
    if family == 0x06 {
        SLOW_MODELS.contains(&model)
    } else {
        false
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub extern "C" fn x86_cpu_info(feature: CPUFeature) -> c_int {
    let max_cpuid_value;
    let mut cpu_info: [c_int; 4] = [0, 0, 0, 0];
    // get the highest feature value cpuid supports
    get_cpu_info(&mut cpu_info, 0);
    max_cpuid_value = cpu_info[0];
    if max_cpuid_value < 1 {
        return 0;
    }

    const VENDOR_ID_INTEL_EBX: c_int = 0x756e6547; // uneG
    const VENDOR_ID_INTEL_EDX: c_int = 0x49656e69; // Ieni
    const VENDOR_ID_INTEL_ECX: c_int = 0x6c65746e; // letn
    let is_intel = cpu_info[1] == VENDOR_ID_INTEL_EBX
        && cpu_info[2] == VENDOR_ID_INTEL_ECX
        && cpu_info[3] == VENDOR_ID_INTEL_EDX; // genuine Intel?

    get_cpu_info(&mut cpu_info, 1);
    match feature {
        CPUFeature::Sse2 => ((cpu_info[3] & (1 << 26)) != 0) as c_int,
        CPUFeature::Sse3 => ((cpu_info[2] & (1 << 0)) != 0) as c_int,
        CPUFeature::SlowSSSE3 => {
            if is_intel && (cpu_info[2] & (1 << 9)) != 0 {
                // SSSE3?
                check_slow_model(cpu_info[0]) as c_int
            } else {
                0
            }
        }
        CPUFeature::Sse4_1 => ((cpu_info[2] & (1 << 19)) != 0) as c_int,
        CPUFeature::Avx => {
            // bits 27 (OSXSAVE) & 28 (256-bit AVX)
            if (cpu_info[2] & 0x18000000) == 0x18000000 {
                // XMM state and YMM state enabled by the OS.
                ((xgetbv() & 0x6) == 0x6) as c_int
            } else {
                0
            }
        }
        CPUFeature::Avx2 => {
            if x86_cpu_info(CPUFeature::Avx) != 0 && max_cpuid_value >= 7 {
                get_cpu_info(&mut cpu_info, 7);
                ((cpu_info[1] & (1 << 5)) != 0) as c_int
            } else {
                0
            }
        }
        _ => 0,
    }
}

#[cfg(all(
    target_os = "android",
    target_arch = "arm",
    target_feature = "v7",
    target_feature = "aclass",
    feature = "have_cpu_features_h",
    not(all(
        target_feature = "neon",
        any(not(feature = "have_config_h"), feature = "webp_have_neon"),
    )),
))]
/// NB: needs to be before generic NEON test.
pub extern "C" fn android_cpu_info(feature: CPUFeature) -> c_int {
    unsafe extern "C" {
        fn android_getCpuFamily() -> c_int;
        fn android_getCpuFeatures() -> u64;
    }
    // Constants defined by the Android NDK header:
    // google3/third_party/cpu_features/ndk_compat/cpu-features.h
    const ANDROID_CPU_FAMILY_ARM: c_int = 1;
    const ANDROID_CPU_ARM_FEATURE_NEON: u64 = 1 << 2;

    // SAFETY: `android_getCpuFamily` and `android_getCpuFeatures` are thread-safe
    // parameterless queries from the Android NDK `cpufeatures` library.
    let (cpu_family, cpu_features) = unsafe { (android_getCpuFamily(), android_getCpuFeatures()) };
    if feature == CPUFeature::Neon {
        c_int::from(
            cpu_family == ANDROID_CPU_FAMILY_ARM
                && (cpu_features & ANDROID_CPU_ARM_FEATURE_NEON) != 0,
        )
    } else {
        0
    }
}

/// also needs to be before generic NEON test
/// Use compile flags as an indicator of SIMD support instead of a runtime check.
#[cfg(target_os = "emscripten")]
pub extern "C" fn wasm_cpu_info(feature: CPUFeature) -> c_int {
    match feature {
        CPUFeature::Sse2 if WEBP_HAVE_SSE2 => 1,
        CPUFeature::Sse3 | CPUFeature::SlowSSSE3 | CPUFeature::Sse4_1 if WEBP_HAVE_SSE41 => 1,
        CPUFeature::Neon if WEBP_HAVE_NEON => 1,
        _ => 0,
    }
}

/// In most cases this function doesn't check for NEON support (it's assumed by
/// the configuration), but enables turning off NEON at runtime, for testing
/// purposes, by setting VP8GetCPUInfo = NULL.
#[cfg(any(
    feature = "webp_have_neon",
    all(target_feature = "neon", not(feature = "have_config_h"), not(target_os = "nacl")),
))]
pub extern "C" fn arm_cpu_info(feature: CPUFeature) -> c_int {
    if feature != CPUFeature::Neon {
        return 0;
    }
    if cfg!(all(target_os = "linux", feature = "webp_have_neon_rtcd")) {
        use libc::{c_char, fclose, fgets, fopen, strncmp, strstr};
        use std::mem;

        let mut has_neon = 0;
        let mut line = [0 as c_char; 200];
        unsafe {
            let cpuinfo = fopen(c"/proc/cpuinfo".as_ptr(), c"r".as_ptr());
            if cpuinfo.is_null() {
                return 0;
            }
            while !fgets(line.as_mut_ptr(), mem::size_of_val(&line) as c_int, cpuinfo).is_null() {
                if strncmp(line.as_ptr(), c"Features".as_ptr(), 8) == 0 {
                    if !strstr(line.as_ptr(), c" neon ".as_ptr()).is_null() {
                        has_neon = 1;
                        break;
                    }
                }
            }
            fclose(cpuinfo);
        }
        has_neon
    } else {
        1
    }
}

pub const fn default_cpu_info() -> VP8CPUInfo {
    cfg_select! {
        any(target_arch = "x86", target_arch = "x86_64") => Some(x86_cpu_info),
        all(
            target_os = "android",
            target_arch = "arm",
            target_feature = "v7",
            target_feature = "aclass",
            feature = "have_cpu_features_h",
            not(all(
                target_feature = "neon",
                any(not(feature = "have_config_h"), feature = "webp_have_neon"),
            )),
        ) => Some(android_cpu_info),
        target_os = "emscripten" => Some(wasm_cpu_info),
        any(
            feature = "webp_have_neon",
            all(target_feature = "neon", not(feature = "have_config_h"), not(target_os = "nacl")),
        ) => Some(arm_cpu_info),
        _ => None,
    }
}

#[unsafe(export_name = prefix!(VP8GetCPUInfo))]
pub static mut VP8GetCPUInfo: VP8CPUInfo = default_cpu_info();

#[inline(always)]
fn has_feature_with(info: VP8CPUInfo, feature: CPUFeature) -> bool {
    info.is_some_and(|f| f(feature) != 0)
}

/// Returns true if the CPU supports the feature.
// TODO(b/425837989): Migrate remaining DSP *_init call sites using raw VP8GetCPUInfo to
// cpu_has_feature.
#[must_use]
pub fn cpu_has_feature(feature: CPUFeature) -> bool {
    // SAFETY: Accessing `VP8GetCPUInfo` relies on the crate-wide invariant that
    // `VP8GetCPUInfo` is only written during single-threaded setup / tests (see
    // `webp_dsp_init_func!` in cpu.rs) and is not concurrently mutated during
    // feature queries. `VP8CPUInfo` is a Copy type (`Option<extern "C" fn(...) -> c_int>`).
    has_feature_with(unsafe { VP8GetCPUInfo }, feature)
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    extern "C" fn test_only_sse2(feature: CPUFeature) -> c_int {
        (feature == CPUFeature::Sse2) as c_int
    }

    extern "C" fn test_non_one_truthy(feature: CPUFeature) -> c_int {
        if feature == CPUFeature::Neon {
            2
        } else {
            0
        }
    }

    #[gtest]
    fn test_cpu_has_feature() {
        expect_false!(has_feature_with(None, CPUFeature::Sse2));
        expect_false!(has_feature_with(None, CPUFeature::Neon));

        let sse2_info = Some(test_only_sse2 as extern "C" fn(CPUFeature) -> c_int);
        expect_true!(has_feature_with(sse2_info, CPUFeature::Sse2));
        expect_false!(has_feature_with(sse2_info, CPUFeature::Avx2));
        expect_false!(has_feature_with(sse2_info, CPUFeature::Neon));

        let neon_truthy = Some(test_non_one_truthy as extern "C" fn(CPUFeature) -> c_int);
        expect_true!(has_feature_with(neon_truthy, CPUFeature::Neon));
        expect_false!(has_feature_with(neon_truthy, CPUFeature::Sse2));

        // Also verify `cpu_has_feature` executes without panic using current CPU info.
        let _lock = crate::CPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ = cpu_has_feature(CPUFeature::Sse2);
    }
}
