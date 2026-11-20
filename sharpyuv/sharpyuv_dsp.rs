// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Speed-critical functions for Sharp YUV.

use crate::{
    CPUFeature, InitSharpYuvNEON, InitSharpYuvSSE2, SharpYuvGetCPUInfo, WEBP_NEON_OMIT_C_CODE,
    WEBP_USE_NEON,
};
use libc::c_int;

//-----------------------------------------------------------------------------

// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
fn clip(v: c_int, max: c_int) -> u16 {
    if v < 0 {
        0
    } else if v > max {
        max as u16
    } else {
        v as u16
    }
}

// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
fn sharp_yuv_update_y_rust(
    ref_: *const u16,
    src: *const u16,
    dst: *mut u16,
    len: c_int,
    bit_depth: c_int,
) -> u64 {
    let mut diff = 0;
    let max_y = (1 << bit_depth) - 1;
    for i in 0..len {
        unsafe {
            let diff_y = *ref_.add(i as usize) as c_int - *src.add(i as usize) as c_int;
            let new_y = *dst.add(i as usize) as c_int + diff_y;
            *dst.add(i as usize) = clip(new_y, max_y);
            diff += diff_y.abs() as u64;
        }
    }
    diff
}

// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
fn sharp_yuv_update_rgb_rust(ref_: *const i16, src: *const i16, dst: *mut i16, len: c_int) {
    for i in 0..len {
        unsafe {
            let diff_uv = *ref_.add(i as usize) as c_int - *src.add(i as usize) as c_int;
            *dst.add(i as usize) = (*dst.add(i as usize)).wrapping_add(diff_uv as i16);
        }
    }
}

// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
fn sharp_yuv_filter_row_rust(
    mut a: *const i16,
    mut b: *const i16,
    len: c_int,
    best_y: *const u16,
    out: *mut u16,
    bit_depth: c_int,
) {
    let max_y = (1 << bit_depth) - 1;
    for i in 0..len {
        unsafe {
            let v0 = (*a.add(0) as c_int * 9
                + *a.add(1) as c_int * 3
                + *b.add(0) as c_int * 3
                + *b.add(1) as c_int
                + 8)
                >> 4;
            let v1 = (*a.add(1) as c_int * 9
                + *a.add(0) as c_int * 3
                + *b.add(1) as c_int * 3
                + *b.add(0) as c_int
                + 8)
                >> 4;
            *out.add(2 * i as usize + 0) =
                clip(*best_y.add(2 * i as usize + 0) as c_int + v0, max_y);
            *out.add(2 * i as usize + 1) =
                clip(*best_y.add(2 * i as usize + 1) as c_int + v1, max_y);
            a = a.add(1);
            b = b.add(1);
        }
    }
}

//-----------------------------------------------------------------------------

pub static mut SharpYuvUpdateY: Option<
    unsafe fn(
        src: *const u16,
        ref_: *const u16,
        dst: *mut u16,
        len: c_int,
        bit_depth: c_int,
    ) -> u64,
> = None;
pub static mut SharpYuvUpdateRGB: Option<
    unsafe fn(src: *const i16, ref_: *const i16, dst: *mut i16, len: c_int),
> = None;

pub static mut SharpYuvFilterRow: Option<
    unsafe fn(
        a: *const i16,
        b: *const i16,
        len: c_int,
        best_y: *const u16,
        out: *mut u16,
        bit_depth: c_int,
    ),
> = None;

pub unsafe fn SharpYuvInitDsp() {
    unsafe {
        if !WEBP_NEON_OMIT_C_CODE {
            SharpYuvUpdateY = Some(sharp_yuv_update_y_rust);
            SharpYuvUpdateRGB = Some(sharp_yuv_update_rgb_rust);
            SharpYuvFilterRow = Some(sharp_yuv_filter_row_rust);
        }

        if let Some(get_cpu_info) = SharpYuvGetCPUInfo {
            if cfg!(target_feature = "sse2") {
                if get_cpu_info(CPUFeature::Sse2) != 0 {
                    InitSharpYuvSSE2();
                }
            }
        }

        if WEBP_USE_NEON {
            if WEBP_NEON_OMIT_C_CODE
                || SharpYuvGetCPUInfo.map_or(false, |f| f(CPUFeature::Neon) != 0)
            {
                InitSharpYuvNEON();
            }
        }

        debug_assert!((*&raw const SharpYuvUpdateY).is_some());
        debug_assert!((*&raw const SharpYuvUpdateRGB).is_some());
        debug_assert!((*&raw const SharpYuvFilterRow).is_some());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_sharp_yuv_init_dsp() -> Result<()> {
        let _lock = crate::SHARPYUV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            SharpYuvInitDsp();
            verify_true!((*&raw const SharpYuvUpdateY).is_some())?;
            verify_true!((*&raw const SharpYuvUpdateRGB).is_some())?;
            verify_true!((*&raw const SharpYuvFilterRow).is_some())?;
        }
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_update_rgb_rust_values_and_wrapping() -> Result<()> {
        let ref_arr: [i16; 3] = [250, 16383, 0];
        let src_arr: [i16; 3] = [50, 0, 16383];
        let mut dst_arr: [i16; 3] = [100, 30000, -30000];

        sharp_yuv_update_rgb_rust(
            ref_arr.as_ptr(),
            src_arr.as_ptr(),
            dst_arr.as_mut_ptr(),
            dst_arr.len() as c_int,
        );

        verify_eq!(dst_arr[0], 300)?;
        verify_eq!(dst_arr[1], 30000i16.wrapping_add(16383))?;
        verify_eq!(dst_arr[2], (-30000i16).wrapping_add(-16383))?;
        Ok(())
    }
}
