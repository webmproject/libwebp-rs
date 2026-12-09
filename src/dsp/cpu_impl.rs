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
use crate::{WEBP_HAVE_AVX2, WEBP_HAVE_NEON, WEBP_HAVE_SSE2, WEBP_HAVE_SSE41};
use libc::c_int;

//------------------------------------------------------------------------------
// SSE2 detection.
//

#[cfg(any(test, target_arch = "x86", target_arch = "x86_64"))]
#[derive(Clone, Copy, Default)]
struct CpuInfo {
    eax: c_int,
    ebx: c_int,
    ecx: c_int,
    edx: c_int,
}

/// Queries hardware CPUID leaf `info_type` with subleaf `0`.
///
/// # Safety-usable invariant
///
/// Returns the raw register values from `__cpuid_count(info_type, 0)` cast
/// bit-for-bit to `c_int`.
#[inline(always)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn get_cpu_info(info_type: u32) -> CpuInfo {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::__cpuid_count;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::__cpuid_count;

    let result = __cpuid_count(info_type, 0);
    CpuInfo {
        eax: result.eax as c_int,
        ebx: result.ebx as c_int,
        ecx: result.ecx as c_int,
        edx: result.edx as c_int,
    }
}

/// Helper function for run-time detection of slow SSSE3 platforms.
#[cfg(any(test, target_arch = "x86", target_arch = "x86_64"))]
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
    family == 0x06 && SLOW_MODELS.contains(&model)
}

/// Evaluates whether `feature` is supported using the supplied `cpuid` and
/// `xgetbv0` callbacks.
///
/// # Safety-usable invariant
///
/// Invokes `xgetbv0` only after calling `cpuid(0)` with returned `eax >= 1`
/// and calling `cpuid(1)` with bit 27 (`OSXSAVE`, `1 << 27`) set in `ecx`.
#[cfg(any(test, target_arch = "x86", target_arch = "x86_64"))]
fn x86_cpu_info_with(
    feature: CPUFeature,
    mut cpuid: impl FnMut(u32) -> CpuInfo,
    mut xgetbv0: impl FnMut() -> u64,
) -> c_int {
    // get the highest feature value cpuid supports
    let leaf0 = cpuid(0);
    let max_cpuid_value = leaf0.eax;
    if max_cpuid_value < 1 {
        return 0;
    }

    const VENDOR_ID_INTEL_EBX: c_int = 0x756e6547; // uneG
    const VENDOR_ID_INTEL_EDX: c_int = 0x49656e69; // Ieni
    const VENDOR_ID_INTEL_ECX: c_int = 0x6c65746e; // letn
    let is_intel = leaf0.ebx == VENDOR_ID_INTEL_EBX
        && leaf0.ecx == VENDOR_ID_INTEL_ECX
        && leaf0.edx == VENDOR_ID_INTEL_EDX; // genuine Intel?

    let leaf1 = cpuid(1);
    let mut has_avx = || {
        // bits 27 (OSXSAVE) & 28 (256-bit AVX)
        if (leaf1.ecx & 0x18000000) != 0x18000000 {
            return false;
        }
        // XMM state and YMM state enabled by the OS.
        (xgetbv0() & 0x6) == 0x6
    };

    let supported = match feature {
        CPUFeature::Sse2 => (leaf1.edx & (1 << 26)) != 0,
        CPUFeature::Sse3 => (leaf1.ecx & (1 << 0)) != 0,
        // SSSE3?
        CPUFeature::SlowSSSE3 => {
            is_intel && (leaf1.ecx & (1 << 9)) != 0 && check_slow_model(leaf1.eax)
        }
        CPUFeature::Sse4_1 => (leaf1.ecx & (1 << 19)) != 0,
        CPUFeature::Avx => has_avx(),
        CPUFeature::Avx2 => has_avx() && max_cpuid_value >= 7 && (cpuid(7).ebx & (1 << 5)) != 0,
        _ => false,
    };
    c_int::from(supported)
}

/// Detects x86 CPU SIMD features via CPUID and XGETBV.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub extern "C" fn x86_cpu_info(feature: CPUFeature) -> c_int {
    x86_cpu_info_with(feature, get_cpu_info, || {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::_xgetbv;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::_xgetbv;
        // SAFETY: By `x86_cpu_info_with`'s `# Safety-usable invariant`, this
        // closure is invoked only after `get_cpu_info(0)` returns `eax >= 1` and
        // `get_cpu_info(1)` returns bit 27 (`OSXSAVE`, `1 << 27`) set in `ecx`.
        // By `get_cpu_info`'s `# Safety-usable invariant`, those values come
        // directly from `__cpuid_count(0, 0)` and `__cpuid_count(1, 0)`, so the
        // CPU and OS support `XGETBV` for `XCR0` (`xcr_no = 0`).
        unsafe { _xgetbv(0) }
    })
}

/// NB: needs to be before generic NEON test.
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
        CPUFeature::Avx2 if WEBP_HAVE_AVX2 => 1,
        CPUFeature::Neon if WEBP_HAVE_NEON => 1,
        _ => 0,
    }
}

#[cfg(any(
    test,
    feature = "webp_have_neon",
    all(target_feature = "neon", not(feature = "have_config_h"), not(target_os = "nacl")),
))]
fn proc_cpuinfo_has_neon(contents: &[u8]) -> bool {
    // Match C's `fgets(line, 200, ...)` loop, which reads up to 199 bytes per
    // line chunk before checking `strncmp(line, "Features", 8)` and `strstr`.
    contents
        .split_inclusive(|&b| b == b'\n')
        .flat_map(|line| line.chunks(199))
        .any(|chunk| chunk.starts_with(b"Features") && chunk.windows(6).any(|w| w == b" neon "))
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
        let Ok(contents) = std::fs::read("/proc/cpuinfo") else {
            return 0;
        };
        c_int::from(proc_cpuinfo_has_neon(&contents))
    } else {
        1
    }
}

/// VSX is the POWER8 (ISA 2.07) baseline, so compile-time presence implies
/// runtime availability.
#[cfg(all(
    target_feature = "vsx",
    target_arch = "powerpc64",
    any(not(feature = "have_config_h"), feature = "webp_have_vsx"),
))]
pub extern "C" fn ppc_cpu_info(feature: CPUFeature) -> c_int {
    c_int::from(feature == CPUFeature::Vsx)
}

/// Returns the default CPU feature-detection callback for the target platform.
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
        all(
            target_feature = "vsx",
            target_arch = "powerpc64",
            any(not(feature = "have_config_h"), feature = "webp_have_vsx"),
        ) => Some(ppc_cpu_info),
        _ => None,
    }
}

/// Global CPU feature-detection callback exported to C callers.
///
/// Rust callers must use [`crate::get_vp8_cpu_info`] and
/// [`crate::replace_vp8_cpu_info`] instead of reading or writing this slot
/// directly, and no non-atomic C or `unsafe` Rust access may overlap atomic
/// operations on it.
#[unsafe(export_name = prefix!(VP8GetCPUInfo))]
pub static mut VP8GetCPUInfo: VP8CPUInfo = default_cpu_info();

#[inline(always)]
fn has_feature_with(info: VP8CPUInfo, feature: CPUFeature) -> bool {
    info.is_some_and(|f| f(feature) != 0)
}

/// Returns true if the CPU supports the feature.
#[must_use]
pub fn cpu_has_feature(feature: CPUFeature) -> bool {
    has_feature_with(crate::get_vp8_cpu_info(), feature)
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
        let _lock = crate::CPU_TEST_LOCK.lock().expect("CPU_TEST_LOCK poisoned");
        let _ = cpu_has_feature(CPUFeature::Sse2);
    }

    #[gtest]
    fn test_proc_cpuinfo_has_neon() {
        expect_true!(proc_cpuinfo_has_neon(
            b"Processor\t: ARMv7\nFeatures\t: half thumb fastmult vfp edsp neon vfpv3 \n",
        ));
        expect_true!(proc_cpuinfo_has_neon(b"Features\t: neon \n"));
        expect_true!(proc_cpuinfo_has_neon(b"Features\t: fp\xff neon \n"));
        expect_false!(proc_cpuinfo_has_neon(b"Features\t: fp asimd evtstrm \n"));
        expect_false!(proc_cpuinfo_has_neon(b"Other\t: neon \n"));
        expect_false!(proc_cpuinfo_has_neon(b"Features\t: nonneon \n"));
        expect_false!(proc_cpuinfo_has_neon(b""));

        // Lines exceeding C's 199-byte `fgets` buffer do not match `" neon "` past byte 199.
        let mut long_line = b"Features\t: ".to_vec();
        long_line.resize(200, b'x');
        long_line.extend_from_slice(b" neon \n");
        expect_false!(proc_cpuinfo_has_neon(&long_line));

        // `" neon "` straddling the 199-byte `fgets` boundary does not match either.
        let mut straddling_line = b"Features\t: ".to_vec();
        straddling_line.resize(196, b'x');
        straddling_line.extend_from_slice(b" neon \n");
        expect_false!(proc_cpuinfo_has_neon(&straddling_line));
    }

    #[gtest]
    fn test_check_slow_model() {
        let cpuid_eax = |family: c_int, model: c_int| -> c_int {
            ((family & 0xf) << 8) | ((model & 0xf0) << 12) | ((model & 0xf) << 4)
        };
        for model in [0x37, 0x4a, 0x4d, 0x1c, 0x26, 0x27] {
            expect_true!(check_slow_model(cpuid_eax(0x06, model)));
            expect_false!(check_slow_model(cpuid_eax(0x0f, model)));
        }
        expect_false!(check_slow_model(cpuid_eax(0x06, 0x5e)));
    }

    #[gtest]
    fn test_x86_cpu_info_with() {
        let intel_leaf0 = |max_leaf: c_int| CpuInfo {
            eax: max_leaf,
            ebx: 0x756e6547,
            edx: 0x49656e69,
            ecx: 0x6c65746e,
        };
        let panic_xgetbv = || -> u64 { panic!("xgetbv must not be called") };

        // `max_cpuid_value < 1` must return 0 without querying leaf 1 or xgetbv.
        for feature in [
            CPUFeature::Sse2,
            CPUFeature::Sse3,
            CPUFeature::SlowSSSE3,
            CPUFeature::Sse4_1,
            CPUFeature::Avx,
            CPUFeature::Avx2,
        ] {
            expect_eq!(
                x86_cpu_info_with(
                    feature,
                    |leaf| {
                        expect_eq!(leaf, 0);
                        intel_leaf0(0)
                    },
                    panic_xgetbv,
                ),
                0
            );
        }

        // `OSXSAVE` (bit 27) and `AVX` (bit 28) guard: missing either skips `xgetbv`.
        for ecx_bits in [0, 1 << 27, 1 << 28] {
            let cpuid = |leaf| match leaf {
                0 => intel_leaf0(7),
                1 => CpuInfo { ecx: ecx_bits, ..Default::default() },
                _ => panic!("unexpected leaf {leaf}"),
            };
            expect_eq!(x86_cpu_info_with(CPUFeature::Avx, cpuid, panic_xgetbv), 0);
            expect_eq!(x86_cpu_info_with(CPUFeature::Avx2, cpuid, panic_xgetbv), 0);
        }

        // `XCR0` mask requires both XMM (bit 1) and YMM (bit 2) enabled by the OS.
        let avx_leaf1 = CpuInfo { ecx: 0x18000000, ..Default::default() };
        for xcr0 in [0x0, 0x2, 0x4] {
            let cpuid = |leaf| match leaf {
                0 => intel_leaf0(7),
                1 => avx_leaf1,
                _ => panic!("unexpected leaf {leaf}"),
            };
            expect_eq!(x86_cpu_info_with(CPUFeature::Avx, cpuid, || xcr0), 0);
            expect_eq!(x86_cpu_info_with(CPUFeature::Avx2, cpuid, || xcr0), 0);
        }
        expect_eq!(
            x86_cpu_info_with(
                CPUFeature::Avx,
                |leaf| match leaf {
                    0 => intel_leaf0(1),
                    1 => avx_leaf1,
                    _ => panic!("unexpected leaf {leaf}"),
                },
                || 0x6,
            ),
            1
        );

        // `max_cpuid_value < 7` returns 0 for AVX2 without querying leaf 7.
        expect_eq!(
            x86_cpu_info_with(
                CPUFeature::Avx2,
                |leaf| match leaf {
                    0 => intel_leaf0(6),
                    1 => avx_leaf1,
                    _ => panic!("unexpected leaf {leaf}"),
                },
                || 0x6,
            ),
            0
        );

        // `max_cpuid_value >= 7` checks leaf 7 EBX bit 5 for AVX2.
        expect_eq!(
            x86_cpu_info_with(
                CPUFeature::Avx2,
                |leaf| match leaf {
                    0 => intel_leaf0(7),
                    1 => avx_leaf1,
                    7 => CpuInfo { ebx: 0, ..Default::default() },
                    _ => panic!("unexpected leaf {leaf}"),
                },
                || 0x6,
            ),
            0
        );
        expect_eq!(
            x86_cpu_info_with(
                CPUFeature::Avx2,
                |leaf| match leaf {
                    0 => intel_leaf0(7),
                    1 => avx_leaf1,
                    7 => CpuInfo { ebx: 1 << 5, ..Default::default() },
                    _ => panic!("unexpected leaf {leaf}"),
                },
                || 0x6,
            ),
            1
        );

        // SSE2, SSE3, SSE4.1, SlowSSSE3, and non-x86 features.
        let slow_atom_eax = (0x06 << 8) | (0x37 & 0xf0) << 12 | (0x37 & 0x0f) << 4;
        let full_leaf1 = CpuInfo {
            eax: slow_atom_eax,
            ecx: (1 << 0) | (1 << 9) | (1 << 19),
            edx: 1 << 26,
            ..Default::default()
        };
        let intel_cpuid = |leaf| match leaf {
            0 => intel_leaf0(1),
            1 => full_leaf1,
            _ => panic!("unexpected leaf {leaf}"),
        };
        expect_eq!(x86_cpu_info_with(CPUFeature::Sse2, intel_cpuid, panic_xgetbv), 1);
        expect_eq!(x86_cpu_info_with(CPUFeature::Sse3, intel_cpuid, panic_xgetbv), 1);
        expect_eq!(x86_cpu_info_with(CPUFeature::Sse4_1, intel_cpuid, panic_xgetbv), 1);
        expect_eq!(x86_cpu_info_with(CPUFeature::SlowSSSE3, intel_cpuid, panic_xgetbv), 1);
        expect_eq!(x86_cpu_info_with(CPUFeature::Neon, intel_cpuid, panic_xgetbv), 0);

        // Non-Intel vendor disables SlowSSSE3 even on matching family/model and SSSE3 bit.
        let amd_cpuid = |leaf| match leaf {
            0 => CpuInfo { eax: 1, ebx: 0x68747541, edx: 0x69746e65, ecx: 0x444d4163 },
            1 => full_leaf1,
            _ => panic!("unexpected leaf {leaf}"),
        };
        expect_eq!(x86_cpu_info_with(CPUFeature::SlowSSSE3, amd_cpuid, panic_xgetbv), 0);
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[gtest]
    fn test_x86_cpu_info() {
        for feature in [
            CPUFeature::Sse2,
            CPUFeature::Sse3,
            CPUFeature::SlowSSSE3,
            CPUFeature::Sse4_1,
            CPUFeature::Avx,
            CPUFeature::Avx2,
        ] {
            let v = x86_cpu_info(feature);
            expect_true!(v == 0 || v == 1);
        }
        if x86_cpu_info(CPUFeature::Avx2) == 1 {
            expect_eq!(x86_cpu_info(CPUFeature::Avx), 1);
        }
        expect_eq!(x86_cpu_info(CPUFeature::Neon), 0);
        expect_eq!(x86_cpu_info(CPUFeature::Vsx), 0);
    }

    #[cfg(any(
        feature = "webp_have_neon",
        all(target_feature = "neon", not(feature = "have_config_h"), not(target_os = "nacl")),
    ))]
    #[gtest]
    fn test_arm_cpu_info() {
        expect_eq!(arm_cpu_info(CPUFeature::Sse2), 0);
        if cfg!(all(target_os = "linux", feature = "webp_have_neon_rtcd")) {
            let v = arm_cpu_info(CPUFeature::Neon);
            expect_true!(v == 0 || v == 1);
        } else {
            expect_eq!(arm_cpu_info(CPUFeature::Neon), 1);
        }
    }
}
