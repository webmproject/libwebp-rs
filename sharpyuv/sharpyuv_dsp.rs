// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Speed-critical functions for Sharp YUV.

use crate::{
    sharp_yuv_cpu_info, CPUFeature, InitSharpYuvAVX2, InitSharpYuvNEON, InitSharpYuvSSE2,
    SharpYuvGammaToLinear, SharpYuvLinearToGamma, SharpYuvTransferFunctionType, WEBP_HAVE_AVX2,
    WEBP_NEON_OMIT_C_CODE, WEBP_USE_NEON,
};
use libc::{c_int, c_void};

//-----------------------------------------------------------------------------

/// Shared fixed-point building blocks, reused by the C fallback and SIMD tails
pub const SHARPYUV_YUV_FIX: c_int = 16; // fixed-point precision for RGB->YUV

/// Clamps v to [0, max].
#[inline(always)]
pub fn sharp_yuv_clip16(v: c_int, max: c_int) -> u16 {
    if v < 0 {
        0
    } else if v > max {
        max as u16
    } else {
        v as u16
    }
}

/// (13933*r + 46871*g + 4732*b + 32768) >> 16, in exact int64 precision:
/// r/g/b are usually <= 65536 (the sRGB-linear range), but some transfer
/// functions' EOTF (e.g. Smpte428) can push them to ~71501, and even the
/// bounded sRGB case comes within 1 of overflowing 32 bits at full white.
#[inline(always)]
pub fn sharp_yuv_rgb_to_gray(r: i64, g: i64, b: i64) -> c_int {
    let luma = 13933 * r + 46871 * g + 4732 * b + (1i64 << (SHARPYUV_YUV_FIX - 1));
    (luma >> SHARPYUV_YUV_FIX) as c_int
}

/// round((coeffs[0]*r + coeffs[1]*g + coeffs[2]*b + coeffs[3]) >>
/// (SHARPYUV_YUV_FIX + sfix)), fit in int64's
#[inline(always)]
pub unsafe fn sharp_yuv_convert_component(
    r: c_int,
    g: c_int,
    b: c_int,
    coeffs: *const c_int,
    sfix: c_int,
) -> c_int {
    let srounder = 1i64 << (SHARPYUV_YUV_FIX + sfix - 1);
    unsafe {
        let luma = (*coeffs.add(0) as i64) * (r as i64)
            + (*coeffs.add(1) as i64) * (g as i64)
            + (*coeffs.add(2) as i64) * (b as i64)
            + (*coeffs.add(3) as i64)
            + srounder;
        (luma >> (SHARPYUV_YUV_FIX + sfix)) as c_int
    }
}

/// # Safety
///
/// If `len > 0`, the caller must ensure that, for the duration of the call:
/// - `ref_` and `src` are properly aligned, each valid for reads of `len as usize` initialized
///   `u16` elements within a single live allocation, with no concurrent writes to those ranges.
/// - `dst` is properly aligned, valid for reads and writes of `len as usize` initialized `u16`
///   elements within a single live allocation, with no concurrent reads or writes to that range.
// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
pub(crate) unsafe fn sharp_yuv_update_y_rust(
    ref_: *const u16,
    src: *const u16,
    dst: *mut u16,
    len: c_int,
    bit_depth: c_int,
) -> u64 {
    let mut diff = 0;
    let max_y = (1 << bit_depth) - 1;
    for i in 0..len {
        // SAFETY: For `0 <= i < len`, `i as usize` is within the
        // caller-guaranteed `len as usize` `u16` elements for `ref_`, `src`,
        // and `dst`.
        unsafe {
            let diff_y = *ref_.add(i as usize) as c_int - *src.add(i as usize) as c_int;
            let new_y = *dst.add(i as usize) as c_int + diff_y;
            *dst.add(i as usize) = sharp_yuv_clip16(new_y, max_y);
            diff += diff_y.abs() as u64;
        }
    }
    diff
}

/// # Safety
///
/// If `len > 0`, the caller must ensure that, for the duration of the call:
/// - `ref_` and `src` are properly aligned, each valid for reads of `len as usize` initialized
///   `i16` elements within a single live allocation, with no concurrent writes to those ranges.
/// - `dst` is properly aligned, valid for reads and writes of `len as usize` initialized `i16`
///   elements within a single live allocation, with no concurrent reads or writes to that range.
// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
pub(crate) unsafe fn sharp_yuv_update_rgb_rust(
    ref_: *const i16,
    src: *const i16,
    dst: *mut i16,
    len: c_int,
) {
    for i in 0..len {
        // SAFETY: For `0 <= i < len`, `i as usize` is within the
        // caller-guaranteed `len as usize` `i16` elements for `ref_`, `src`,
        // and `dst`.
        unsafe {
            let diff_uv = *ref_.add(i as usize) as c_int - *src.add(i as usize) as c_int;
            *dst.add(i as usize) = (*dst.add(i as usize)).wrapping_add(diff_uv as i16);
        }
    }
}

/// # Safety
///
/// If `len > 0`, the caller must ensure that, for the duration of the call:
/// - `a` and `b` are properly aligned, each valid for reads of `len as usize + 1` initialized
///   `i16` elements within a single live allocation, with no concurrent writes to those ranges
///   (`a` and `b` may alias each other).
/// - `best_y` is properly aligned, valid for reads of `2 * len as usize` initialized `u16`
///   elements within a single live allocation, with no concurrent writes to that range.
/// - `out` is properly aligned, valid for writes of `2 * len as usize` `u16` elements within a
///   single live allocation, with no concurrent reads or writes to that range.
// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
pub(crate) unsafe fn sharp_yuv_filter_row_rust(
    mut a: *const i16,
    mut b: *const i16,
    len: c_int,
    best_y: *const u16,
    out: *mut u16,
    bit_depth: c_int,
) {
    let max_y = (1 << bit_depth) - 1;
    for i in 0..len {
        // SAFETY: Across `i` in `0..len`, `a` and `b` start at offset `i`, so
        // `a.add(1)`/`b.add(1)` reaches at most offset `len`, staying within
        // the caller-guaranteed `len as usize + 1` `i16` elements.
        let (v0, v1) = unsafe {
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
            a = a.add(1);
            b = b.add(1);
            (v0, v1)
        };

        // SAFETY: Across `i` in `0..len`, `best_y` and `out` access indices
        // `0..=(2 * (len - 1) + 1)`, staying within the caller-guaranteed
        // `2 * len as usize` `u16` elements.
        unsafe {
            *out.add(2 * i as usize + 0) =
                sharp_yuv_clip16(*best_y.add(2 * i as usize + 0) as c_int + v0, max_y);
            *out.add(2 * i as usize + 1) =
                sharp_yuv_clip16(*best_y.add(2 * i as usize + 1) as c_int + v1, max_y);
        }
    }
}

// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
pub(crate) unsafe fn sharp_yuv_convert_row_y_rust(
    best_y: *const u16,
    best_uv: *const i16,
    width: c_int,
    uv_w: c_int,
    coeffs: *const c_int,
    sfix: c_int,
    yuv_bit_depth: c_int,
    y_out: *mut c_void,
) {
    let yuv_max = (1 << yuv_bit_depth) - 1;
    unsafe {
        for i in 0..width {
            let off = i >> 1;
            let w = *best_y.add(i as usize) as c_int;
            let r = *best_uv.add((off + 0 * uv_w) as usize) as c_int + w;
            let g = *best_uv.add((off + 1 * uv_w) as usize) as c_int + w;
            let b = *best_uv.add((off + 2 * uv_w) as usize) as c_int + w;
            let y = sharp_yuv_convert_component(r, g, b, coeffs, sfix);
            if yuv_bit_depth <= 8 {
                *(y_out as *mut u8).add(i as usize) = sharp_yuv_clip16(y, 255) as u8;
            } else {
                *(y_out as *mut u16).add(i as usize) = sharp_yuv_clip16(y, yuv_max);
            }
        }
    }
}

// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
pub(crate) unsafe fn sharp_yuv_convert_row_uv_rust(
    best_uv: *const i16,
    uv_w: c_int,
    coeffs_u: *const c_int,
    coeffs_v: *const c_int,
    sfix: c_int,
    yuv_bit_depth: c_int,
    u_out: *mut c_void,
    v_out: *mut c_void,
) {
    let yuv_max = (1 << yuv_bit_depth) - 1;
    unsafe {
        for i in 0..uv_w {
            let r = *best_uv.add((i + 0 * uv_w) as usize) as c_int;
            let g = *best_uv.add((i + 1 * uv_w) as usize) as c_int;
            let b = *best_uv.add((i + 2 * uv_w) as usize) as c_int;
            let u = sharp_yuv_convert_component(r, g, b, coeffs_u, sfix);
            let v = sharp_yuv_convert_component(r, g, b, coeffs_v, sfix);
            if yuv_bit_depth <= 8 {
                *(u_out as *mut u8).add(i as usize) = sharp_yuv_clip16(u, 255) as u8;
                *(v_out as *mut u8).add(i as usize) = sharp_yuv_clip16(v, 255) as u8;
            } else {
                *(u_out as *mut u16).add(i as usize) = sharp_yuv_clip16(u, yuv_max);
                *(v_out as *mut u16).add(i as usize) = sharp_yuv_clip16(v, yuv_max);
            }
        }
    }
}

// Fast paths for the BT.709 and sRGB transfer functions, used by
// UpdateW/UpdateChroma in sharpyuv.c.
// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
unsafe fn update_w_rust(
    src: *const u16,
    dst: *mut u16,
    w: c_int,
    bit_depth: c_int,
    transfer_type: SharpYuvTransferFunctionType,
) {
    unsafe {
        for i in 0..w {
            let r = SharpYuvGammaToLinear(*src.add((0 * w + i) as usize), bit_depth, transfer_type);
            let g = SharpYuvGammaToLinear(*src.add((1 * w + i) as usize), bit_depth, transfer_type);
            let b = SharpYuvGammaToLinear(*src.add((2 * w + i) as usize), bit_depth, transfer_type);
            let y = sharp_yuv_rgb_to_gray(r as i64, g as i64, b as i64);
            *dst.add(i as usize) = SharpYuvLinearToGamma(y as u32, bit_depth, transfer_type);
        }
    }
}

// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
fn scale_down_rust(
    a: u16,
    b: u16,
    c: u16,
    d: u16,
    bit_depth: c_int,
    transfer_type: SharpYuvTransferFunctionType,
) -> u32 {
    let a = SharpYuvGammaToLinear(a, bit_depth, transfer_type);
    let b = SharpYuvGammaToLinear(b, bit_depth, transfer_type);
    let c = SharpYuvGammaToLinear(c, bit_depth, transfer_type);
    let d = SharpYuvGammaToLinear(d, bit_depth, transfer_type);
    SharpYuvLinearToGamma((a + b + c + d + 2) >> 2, bit_depth, transfer_type) as u32
}

// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
unsafe fn update_chroma_rust(
    mut src1: *const u16,
    mut src2: *const u16,
    mut dst: *mut i16,
    uv_w: c_int,
    bit_depth: c_int,
    transfer_type: SharpYuvTransferFunctionType,
) {
    unsafe {
        for _ in 0..uv_w {
            let r = scale_down_rust(
                *src1.add((0 * uv_w + 0) as usize),
                *src1.add((0 * uv_w + 1) as usize),
                *src2.add((0 * uv_w + 0) as usize),
                *src2.add((0 * uv_w + 1) as usize),
                bit_depth,
                transfer_type,
            ) as c_int;
            let g = scale_down_rust(
                *src1.add((2 * uv_w + 0) as usize),
                *src1.add((2 * uv_w + 1) as usize),
                *src2.add((2 * uv_w + 0) as usize),
                *src2.add((2 * uv_w + 1) as usize),
                bit_depth,
                transfer_type,
            ) as c_int;
            let b = scale_down_rust(
                *src1.add((4 * uv_w + 0) as usize),
                *src1.add((4 * uv_w + 1) as usize),
                *src2.add((4 * uv_w + 0) as usize),
                *src2.add((4 * uv_w + 1) as usize),
                bit_depth,
                transfer_type,
            ) as c_int;
            let w = sharp_yuv_rgb_to_gray(r as i64, g as i64, b as i64);
            *dst.add((0 * uv_w) as usize) = (r - w) as i16;
            *dst.add((1 * uv_w) as usize) = (g - w) as i16;
            *dst.add((2 * uv_w) as usize) = (b - w) as i16;
            dst = dst.add(1);
            src1 = src1.add(2);
            src2 = src2.add(2);
        }
    }
}

// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
pub(crate) unsafe fn sharp_yuv_update_w_709_rust(
    src: *const u16,
    dst: *mut u16,
    w: c_int,
    bit_depth: c_int,
) {
    unsafe {
        update_w_rust(
            src,
            dst,
            w,
            bit_depth,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt709,
        );
    }
}

// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
pub(crate) unsafe fn sharp_yuv_update_chroma_709_rust(
    src1: *const u16,
    src2: *const u16,
    dst: *mut i16,
    uv_w: c_int,
    bit_depth: c_int,
) {
    unsafe {
        update_chroma_rust(
            src1,
            src2,
            dst,
            uv_w,
            bit_depth,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt709,
        );
    }
}

// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
unsafe fn sharp_yuv_update_w_srgb_rust(src: *const u16, dst: *mut u16, w: c_int, bit_depth: c_int) {
    unsafe {
        update_w_rust(
            src,
            dst,
            w,
            bit_depth,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb,
        );
    }
}

// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
unsafe fn sharp_yuv_update_chroma_srgb_rust(
    src1: *const u16,
    src2: *const u16,
    dst: *mut i16,
    uv_w: c_int,
    bit_depth: c_int,
) {
    unsafe {
        update_chroma_rust(
            src1,
            src2,
            dst,
            uv_w,
            bit_depth,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb,
        );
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

/// Reconstructs one row of the final Y plane from the W (luma proxy) row and
/// the corresponding (2x subsampled) RGB-offset row. 'width' is the number of
/// output samples, 'uv_w' the stride between the r/g/b planes of best_uv.
/// coeffs is a yuv_matrix->rgb_to_y-style {kr, kg, kb, add} row (see
/// RGBToYUVComponent in sharpyuv.c, which this must stay in sync with).
/// y_out points to a uint8_t buffer if yuv_bit_depth <= 8, uint16_t otherwise.
pub static mut SharpYuvConvertRowY: Option<
    unsafe fn(
        best_y: *const u16,
        best_uv: *const i16,
        width: c_int,
        uv_w: c_int,
        coeffs: *const c_int,
        sfix: c_int,
        yuv_bit_depth: c_int,
        y_out: *mut c_void,
    ),
> = None;

/// Same, for one row of the U/V planes (no upsampling involved).
pub static mut SharpYuvConvertRowUV: Option<
    unsafe fn(
        best_uv: *const i16,
        uv_w: c_int,
        coeffs_u: *const c_int,
        coeffs_v: *const c_int,
        sfix: c_int,
        yuv_bit_depth: c_int,
        u_out: *mut c_void,
        v_out: *mut c_void,
    ),
> = None;

/// Fast paths for transfer functions using gamma<->linear tables
/// (BT.709, BT.601, BT.2020-10, BT.2020-12, and sRGB), used by
/// UpdateW/UpdateChroma in sharpyuv.c. The caller is responsible for checking
/// transfer_type and falling back to the generic per-pixel path for any other
/// transfer function.
pub static mut SharpYuvUpdateW709: Option<
    unsafe fn(src: *const u16, dst: *mut u16, w: c_int, bit_depth: c_int),
> = None;

pub static mut SharpYuvUpdateChroma709: Option<
    unsafe fn(src1: *const u16, src2: *const u16, dst: *mut i16, uv_w: c_int, bit_depth: c_int),
> = None;

pub static mut SharpYuvUpdateWSrgb: Option<
    unsafe fn(src: *const u16, dst: *mut u16, w: c_int, bit_depth: c_int),
> = None;

pub static mut SharpYuvUpdateChromaSrgb: Option<
    unsafe fn(src1: *const u16, src2: *const u16, dst: *mut i16, uv_w: c_int, bit_depth: c_int),
> = None;

/// Initializes the Sharp YUV DSP function pointers for the active CPU features.
///
/// # Safety
///
/// Callers must serialize DSP initialization against concurrent `SharpYuvInitDsp`
/// calls and conversions reading the DSP function pointers, and ensure any
/// callback returned by [`sharp_yuv_cpu_info`] is valid and only reports
/// CPU features supported by the host CPU.
pub unsafe fn SharpYuvInitDsp() {
    // SAFETY:
    // - Writing the `static mut` DSP function pointers (`SharpYuvUpdateY` ..
    //   `SharpYuvUpdateChromaSrgb`) and reading them via `&raw const` in
    //   `debug_assert!` is sound because the `# Safety` contract requires
    //   callers to serialize `SharpYuvInitDsp` against concurrent init calls
    //   and conversions reading those pointers.
    // - Calling `InitSharpYuvSSE2()`, `InitSharpYuvAVX2()`, and
    //   `InitSharpYuvNEON()` is sound because of that serialization precondition,
    //   the `# Safety` precondition that any callback returned by
    //   `sharp_yuv_cpu_info()` is valid and only reports host-supported CPU
    //   features, and the compile-time/runtime feature checks
    //   (`cfg!(target_feature = "sse2")`, `WEBP_HAVE_AVX2`, `WEBP_USE_NEON`,
    //   `WEBP_NEON_OMIT_C_CODE`, and `get_cpu_info(...) != 0` /
    //   `cpu_info.is_some_and(...)`).
    unsafe {
        if !WEBP_NEON_OMIT_C_CODE {
            SharpYuvUpdateY = Some(sharp_yuv_update_y_rust);
            SharpYuvUpdateRGB = Some(sharp_yuv_update_rgb_rust);
            SharpYuvFilterRow = Some(sharp_yuv_filter_row_rust);
            SharpYuvConvertRowY = Some(sharp_yuv_convert_row_y_rust);
            SharpYuvConvertRowUV = Some(sharp_yuv_convert_row_uv_rust);
            SharpYuvUpdateW709 = Some(sharp_yuv_update_w_709_rust);
            SharpYuvUpdateChroma709 = Some(sharp_yuv_update_chroma_709_rust);
            SharpYuvUpdateWSrgb = Some(sharp_yuv_update_w_srgb_rust);
            SharpYuvUpdateChromaSrgb = Some(sharp_yuv_update_chroma_srgb_rust);
        }

        let cpu_info = sharp_yuv_cpu_info();
        if let Some(get_cpu_info) = cpu_info {
            if cfg!(target_feature = "sse2") {
                if get_cpu_info(CPUFeature::Sse2) != 0 {
                    InitSharpYuvSSE2();
                }
            }
            if WEBP_HAVE_AVX2 {
                if get_cpu_info(CPUFeature::Avx2) != 0 {
                    InitSharpYuvAVX2();
                }
            }
        }

        if WEBP_USE_NEON {
            if WEBP_NEON_OMIT_C_CODE || cpu_info.is_some_and(|f| f(CPUFeature::Neon) != 0) {
                InitSharpYuvNEON();
            }
        }

        debug_assert!((*&raw const SharpYuvUpdateY).is_some());
        debug_assert!((*&raw const SharpYuvUpdateRGB).is_some());
        debug_assert!((*&raw const SharpYuvFilterRow).is_some());
        debug_assert!((*&raw const SharpYuvConvertRowY).is_some());
        debug_assert!((*&raw const SharpYuvConvertRowUV).is_some());
        debug_assert!((*&raw const SharpYuvUpdateW709).is_some());
        debug_assert!((*&raw const SharpYuvUpdateChroma709).is_some());
        debug_assert!((*&raw const SharpYuvUpdateWSrgb).is_some());
        debug_assert!((*&raw const SharpYuvUpdateChromaSrgb).is_some());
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
            verify_true!((*&raw const SharpYuvConvertRowY).is_some())?;
            verify_true!((*&raw const SharpYuvConvertRowUV).is_some())?;
            verify_true!((*&raw const SharpYuvUpdateW709).is_some())?;
            verify_true!((*&raw const SharpYuvUpdateChroma709).is_some())?;
            verify_true!((*&raw const SharpYuvUpdateWSrgb).is_some())?;
            verify_true!((*&raw const SharpYuvUpdateChromaSrgb).is_some())?;
        }
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_update_rgb_rust_values_and_wrapping() -> Result<()> {
        let ref_arr: [i16; 3] = [250, 16383, 0];
        let src_arr: [i16; 3] = [50, 0, 16383];
        let mut dst_arr: [i16; 3] = [100, 30000, -30000];

        // SAFETY: `ref_arr`, `src_arr`, and `dst_arr` are distinct local
        // `[i16; 3]` arrays (aligned, initialized, live with no concurrent
        // accesses for the call) of length `dst_arr.len() == 3`, and `dst_arr`
        // is writable.
        unsafe {
            sharp_yuv_update_rgb_rust(
                ref_arr.as_ptr(),
                src_arr.as_ptr(),
                dst_arr.as_mut_ptr(),
                dst_arr.len() as c_int,
            );
        }

        verify_eq!(dst_arr[0], 300)?;
        verify_eq!(dst_arr[1], 30000i16.wrapping_add(16383))?;
        verify_eq!(dst_arr[2], (-30000i16).wrapping_add(-16383))?;
        Ok(())
    }
}
