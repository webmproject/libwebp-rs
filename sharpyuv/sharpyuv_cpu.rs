// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
#![deny(unsafe_code)]
//! CPU feature-detection state for `sharpyuv`.

use std::sync::Mutex;

macro_rules! prefix {
    ($name:expr) => {
        concat!("sharpyuv_", stringify!($name))
    };
}

#[allow(dead_code, unsafe_code)]
#[path = "../src/dsp/cpu.rs"]
mod cpu;
#[allow(dead_code, unsafe_code)]
#[path = "../src/dsp/cpu_impl.rs"]
mod cpu_impl;

#[allow(unused_imports)]
pub use cpu::*;
#[allow(unused_imports)]
pub use cpu_impl::*;

static SHARP_YUV_CPU_INFO: Mutex<VP8CPUInfo> = Mutex::new(default_cpu_info());

/// Returns the active CPU feature-detection callback used by `sharpyuv`.
pub(crate) fn sharp_yuv_cpu_info() -> VP8CPUInfo {
    *SHARP_YUV_CPU_INFO.lock().unwrap()
}

/// Replaces the active CPU feature-detection callback used by `sharpyuv`.
pub(crate) fn set_sharp_yuv_cpu_info(cpu_info: VP8CPUInfo) {
    *SHARP_YUV_CPU_INFO.lock().unwrap() = cpu_info;
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use libc::c_int;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Barrier;

    extern "C" fn dummy_cpu_info_1(_feature: CPUFeature) -> c_int {
        1
    }

    extern "C" fn dummy_cpu_info_2(_feature: CPUFeature) -> c_int {
        2
    }

    struct RestoreSharpYuvCpuInfo(VP8CPUInfo);

    impl Drop for RestoreSharpYuvCpuInfo {
        fn drop(&mut self) {
            set_sharp_yuv_cpu_info(self.0);
        }
    }

    #[gtest]
    fn test_get_and_set_sharp_yuv_cpu_info() -> Result<()> {
        let _lock = crate::SHARPYUV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = sharp_yuv_cpu_info();
        let _restore = RestoreSharpYuvCpuInfo(prev);

        set_sharp_yuv_cpu_info(None);
        verify_true!(sharp_yuv_cpu_info().is_none())?;

        set_sharp_yuv_cpu_info(Some(dummy_cpu_info_1));
        let loaded = sharp_yuv_cpu_info();
        verify_true!(loaded.is_some())?;
        verify_eq!(loaded.map(|f| f(CPUFeature::Sse2)), Some(1))?;

        set_sharp_yuv_cpu_info(default_cpu_info());
        #[allow(unpredictable_function_pointer_comparisons)]
        let matches_default = sharp_yuv_cpu_info() == default_cpu_info();
        verify_true!(matches_default)?;

        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[gtest]
    fn test_get_set_sharp_yuv_cpu_info_concurrent() -> Result<()> {
        let _lock = crate::SHARPYUV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = RestoreSharpYuvCpuInfo(sharp_yuv_cpu_info());

        const NUM_THREADS: usize = 4;
        let barrier = Barrier::new(NUM_THREADS);
        let barrier_ref = &barrier;
        let bad_value = AtomicBool::new(false);
        let bad_value_ref = &bad_value;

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
                            set_sharp_yuv_cpu_info(next);
                        } else if let Some(f) = sharp_yuv_cpu_info() {
                            let res = f(CPUFeature::Sse2);
                            if res != 0 && res != 1 && res != 2 {
                                bad_value_ref.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                });
            }
        });

        verify_false!(bad_value.load(Ordering::Relaxed))?;
        Ok(())
    }
}
