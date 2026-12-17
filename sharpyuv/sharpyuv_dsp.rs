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
use core::mem::{size_of, MaybeUninit};
use core::ptr;
use core::slice;
use libc::{c_int, c_void};
use std::sync::RwLock;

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

/// Converts a raw pointer and element count into a shared slice after checking null, alignment,
/// and `isize::MAX` byte bounds.
///
/// # Safety
///
/// When `len > 0` and `ptr` is non-null and aligned for `T`, `ptr` must point to `len` initialized
/// `T` elements within a single live allocation and must not be mutated for `'a`.
#[inline(always)]
unsafe fn slice_from_raw<'a, T>(ptr: *const T, len: usize) -> Option<&'a [T]> {
    if len == 0
        || ptr.is_null()
        || !ptr.is_aligned()
        || len.checked_mul(size_of::<T>()).is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return None;
    }
    // SAFETY: `len > 0`, `ptr` is non-null, aligned, and `len * size_of::<T>() <= isize::MAX`;
    // `# Safety` guarantees initialized elements in a single live allocation and no mutable alias.
    Some(unsafe { slice::from_raw_parts(ptr, len) })
}

/// Converts a raw mutable pointer and element count into a mutable slice after checking null,
/// alignment, and `isize::MAX` byte bounds.
///
/// # Safety
///
/// When `len > 0` and `ptr` is non-null and aligned for `T`, `ptr` must point to `len` initialized
/// `T` elements within a single live allocation, with no other live references or pointers aliasing
/// the range for `'a`.
#[inline(always)]
unsafe fn slice_from_raw_mut<'a, T>(ptr: *mut T, len: usize) -> Option<&'a mut [T]> {
    if len == 0
        || ptr.is_null()
        || !ptr.is_aligned()
        || len.checked_mul(size_of::<T>()).is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return None;
    }
    // SAFETY: `len > 0`, `ptr` is non-null, aligned, and `len * size_of::<T>() <= isize::MAX`;
    // `# Safety` guarantees initialized elements in one allocation and exclusive access for `'a`.
    Some(unsafe { slice::from_raw_parts_mut(ptr, len) })
}

/// Converts a raw mutable pointer to possibly-uninitialized storage and an element count into a
/// mutable `MaybeUninit<T>` slice after checking null, alignment, and `isize::MAX` byte bounds.
///
/// # Safety
///
/// When `len > 0` and `ptr` is non-null and aligned for `T`, `ptr` must point to `len` writable
/// (possibly uninitialized) `T` elements within a single live allocation, with no other live
/// references or pointers aliasing the range for `'a`.
#[inline(always)]
unsafe fn slice_from_raw_uninit_mut<'a, T>(
    ptr: *mut T,
    len: usize,
) -> Option<&'a mut [MaybeUninit<T>]> {
    if len == 0
        || ptr.is_null()
        || !ptr.is_aligned()
        || len.checked_mul(size_of::<T>()).is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return None;
    }
    // SAFETY: `len > 0`, `ptr` is non-null, aligned (`align_of::<MaybeUninit<T>>() == align_of::<T>()`),
    // and `len * size_of::<MaybeUninit<T>>() <= isize::MAX`; `MaybeUninit<T>` requires no element
    // initialization, and `# Safety` guarantees a single live allocation and exclusive access for `'a`.
    Some(unsafe { slice::from_raw_parts_mut(ptr.cast::<MaybeUninit<T>>(), len) })
}

/// Returns `true` when `ptr` is non-null, `len > 0`, and `len * size_of::<T>() <= isize::MAX`.
#[inline(always)]
fn raw_out_in_bounds<T>(ptr: *mut T, len: usize) -> bool {
    len > 0
        && !ptr.is_null()
        && len.checked_mul(size_of::<T>()).is_some_and(|bytes| bytes <= isize::MAX as usize)
}

/// Safe slice implementation of [`sharp_yuv_convert_component`].
#[inline(always)]
pub(crate) fn sharp_yuv_convert_component_slice(
    r: c_int,
    g: c_int,
    b: c_int,
    coeffs: &[c_int; 4],
    sfix: c_int,
) -> c_int {
    let srounder = 1i64 << (SHARPYUV_YUV_FIX + sfix - 1);
    let luma = (coeffs[0] as i64) * (r as i64)
        + (coeffs[1] as i64) * (g as i64)
        + (coeffs[2] as i64) * (b as i64)
        + (coeffs[3] as i64)
        + srounder;
    (luma >> (SHARPYUV_YUV_FIX + sfix)) as c_int
}

/// round((coeffs[0]*r + coeffs[1]*g + coeffs[2]*b + coeffs[3]) >>
/// (SHARPYUV_YUV_FIX + sfix)), fit in int64's
///
/// # Safety
///
/// `coeffs` must be non-null, aligned for `c_int`, and point to 4 initialized `c_int` elements
/// within a single live allocation with no concurrent mutation for the duration of the call.
#[inline(always)]
pub unsafe fn sharp_yuv_convert_component(
    r: c_int,
    g: c_int,
    b: c_int,
    coeffs: *const c_int,
    sfix: c_int,
) -> c_int {
    // SAFETY: `# Safety` guarantees `coeffs` points to 4 initialized `c_int` values in one allocation.
    let Some(coeffs_slice) = (unsafe { slice_from_raw(coeffs, 4) }) else {
        return 0;
    };
    let Ok(coeffs_arr): Result<&[c_int; 4], _> = coeffs_slice.try_into() else {
        return 0;
    };
    sharp_yuv_convert_component_slice(r, g, b, coeffs_arr, sfix)
}

/// Safe slice implementation of [`sharp_yuv_update_y_rust`].
pub(crate) fn sharp_yuv_update_y_slice(
    ref_: &[u16],
    src: &[u16],
    dst: &mut [u16],
    bit_depth: c_int,
) -> u64 {
    let len = dst.len();
    let ref_ = &ref_[..len];
    let src = &src[..len];
    let max_y = (1 << bit_depth) - 1;
    let mut diff = 0u64;
    for ((&r, &s), d) in ref_.iter().zip(src.iter()).zip(dst.iter_mut()) {
        let diff_y = r as c_int - s as c_int;
        let new_y = *d as c_int + diff_y;
        *d = sharp_yuv_clip16(new_y, max_y);
        diff += diff_y.abs() as u64;
    }
    diff
}

/// Updates `dst` toward `ref_` given `src` and returns the sum of absolute Y differences.
///
/// # Safety
///
/// When `len > 0`, `ref_`, `src`, and `dst` must be non-null, 2-byte aligned, and valid for reads
/// (and writes for `dst`) of `len` initialized `u16` elements within single live allocations for the
/// duration of the call, with `dst` disjoint from `ref_` and `src` and no concurrent access to any
/// of the three buffers.
// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
pub(crate) unsafe fn sharp_yuv_update_y_rust(
    ref_: *const u16,
    src: *const u16,
    dst: *mut u16,
    len: c_int,
    bit_depth: c_int,
) -> u64 {
    let Ok(n) = usize::try_from(len) else {
        return 0;
    };
    // SAFETY: `# Safety` guarantees `ref_` points to `n` initialized `u16` elements.
    let Some(ref_s) = (unsafe { slice_from_raw(ref_, n) }) else {
        return 0;
    };
    // SAFETY: `# Safety` guarantees `src` points to `n` initialized `u16` elements.
    let Some(src_s) = (unsafe { slice_from_raw(src, n) }) else {
        return 0;
    };
    // SAFETY: `# Safety` guarantees `dst` is disjoint and valid for `n` `u16` reads/writes.
    let Some(dst_s) = (unsafe { slice_from_raw_mut(dst, n) }) else {
        return 0;
    };
    sharp_yuv_update_y_slice(ref_s, src_s, dst_s, bit_depth)
}

/// Safe slice implementation of [`sharp_yuv_update_rgb_rust`].
pub(crate) fn sharp_yuv_update_rgb_slice(ref_: &[i16], src: &[i16], dst: &mut [i16]) {
    let len = dst.len();
    let ref_ = &ref_[..len];
    let src = &src[..len];
    for ((&r, &s), d) in ref_.iter().zip(src.iter()).zip(dst.iter_mut()) {
        let diff_uv = r as c_int - s as c_int;
        *d = d.wrapping_add(diff_uv as i16);
    }
}

/// Updates `dst` by adding `(ref_[i] - src[i])` with wrapping 16-bit arithmetic.
///
/// # Safety
///
/// When `len > 0`, `ref_`, `src`, and `dst` must be non-null, 2-byte aligned, and valid for reads
/// (and writes for `dst`) of `len` initialized `i16` elements within single live allocations for the
/// duration of the call, with `dst` disjoint from `ref_` and `src` and no concurrent access to any
/// of the three buffers.
// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
pub(crate) unsafe fn sharp_yuv_update_rgb_rust(
    ref_: *const i16,
    src: *const i16,
    dst: *mut i16,
    len: c_int,
) {
    let Ok(n) = usize::try_from(len) else {
        return;
    };
    // SAFETY: `# Safety` guarantees `ref_` points to `n` initialized `i16` elements.
    let Some(ref_s) = (unsafe { slice_from_raw(ref_, n) }) else {
        return;
    };
    // SAFETY: `# Safety` guarantees `src` points to `n` initialized `i16` elements.
    let Some(src_s) = (unsafe { slice_from_raw(src, n) }) else {
        return;
    };
    // SAFETY: `# Safety` guarantees `dst` is disjoint and valid for `n` `i16` reads/writes.
    let Some(dst_s) = (unsafe { slice_from_raw_mut(dst, n) }) else {
        return;
    };
    sharp_yuv_update_rgb_slice(ref_s, src_s, dst_s);
}

/// Safe slice implementation of [`sharp_yuv_filter_row_rust`].
pub(crate) fn sharp_yuv_filter_row_slice(
    a: &[i16],
    b: &[i16],
    best_y: &[u16],
    out: &mut [u16],
    bit_depth: c_int,
) {
    let n = out.len() / 2;
    if n == 0 {
        return;
    }
    let a = &a[..=n];
    let b = &b[..=n];
    let best_y = &best_y[..2 * n];
    let out = &mut out[..2 * n];
    let max_y = (1 << bit_depth) - 1;
    for (((a_win, b_win), y_pair), out_pair) in
        a.windows(2).zip(b.windows(2)).zip(best_y.chunks_exact(2)).zip(out.chunks_exact_mut(2))
    {
        let v0 = (a_win[0] as c_int * 9
            + a_win[1] as c_int * 3
            + b_win[0] as c_int * 3
            + b_win[1] as c_int
            + 8)
            >> 4;
        let v1 = (a_win[1] as c_int * 9
            + a_win[0] as c_int * 3
            + b_win[1] as c_int * 3
            + b_win[0] as c_int
            + 8)
            >> 4;
        out_pair[0] = sharp_yuv_clip16(y_pair[0] as c_int + v0, max_y);
        out_pair[1] = sharp_yuv_clip16(y_pair[1] as c_int + v1, max_y);
    }
}

/// Filters `len` chroma pairs from `a` and `b`, adds `best_y`, and writes clamped results to `out`.
///
/// # Safety
///
/// When `len > 0`, `a` and `b` must be non-null, 2-byte aligned, and valid for reads of `len + 1`
/// initialized `i16` elements; `best_y` and `out` must be non-null, 2-byte aligned, and valid for
/// reads/writes of `2 * len` initialized `u16` elements within single live allocations for the
/// duration of the call, with `out` disjoint from `a`, `b`, and `best_y` and no concurrent access
/// to any of the buffers.
// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
pub(crate) unsafe fn sharp_yuv_filter_row_rust(
    a: *const i16,
    b: *const i16,
    len: c_int,
    best_y: *const u16,
    out: *mut u16,
    bit_depth: c_int,
) {
    let Ok(n) = usize::try_from(len) else {
        return;
    };
    let (Some(ab_len), Some(y_len)) = (n.checked_add(1), n.checked_mul(2)) else {
        return;
    };
    if n == 0 {
        return;
    }
    // SAFETY: `# Safety` guarantees `a` points to `len + 1` initialized `i16` elements.
    let Some(a_s) = (unsafe { slice_from_raw(a, ab_len) }) else {
        return;
    };
    // SAFETY: `# Safety` guarantees `b` points to `len + 1` initialized `i16` elements.
    let Some(b_s) = (unsafe { slice_from_raw(b, ab_len) }) else {
        return;
    };
    // SAFETY: `# Safety` guarantees `best_y` points to `2 * len` initialized `u16` elements.
    let Some(best_y_s) = (unsafe { slice_from_raw(best_y, y_len) }) else {
        return;
    };
    // SAFETY: `# Safety` guarantees `out` is disjoint and valid for `2 * len` `u16` reads/writes.
    let Some(out_s) = (unsafe { slice_from_raw_mut(out, y_len) }) else {
        return;
    };
    sharp_yuv_filter_row_slice(a_s, b_s, best_y_s, out_s, bit_depth);
}

/// # Safety
///
/// `out` must be non-null and writable for `best_y.len()` `T` elements (unaligned writes allowed)
/// within a single live allocation for the duration of the call, with
/// `best_y.len() * size_of::<T>() <= isize::MAX`, `best_uv.len() >= 3 * uv_w`,
/// `uv_w >= best_y.len().div_ceil(2)`, and no concurrent access or overlap with `best_y`, `best_uv`,
/// or `coeffs`.
#[inline(always)]
unsafe fn write_converted_y_row<T: Copy>(
    best_y: &[u16],
    best_uv: &[i16],
    uv_w: usize,
    coeffs: &[c_int; 4],
    sfix: c_int,
    out: *mut T,
    convert_sample: impl Fn(c_int) -> T,
) {
    let best_uv = &best_uv[..3 * uv_w];
    let (r_plane, rest) = best_uv.split_at(uv_w);
    let (g_plane, b_plane) = rest.split_at(uv_w);
    let pairs = best_y.len() / 2;
    let r_plane = &r_plane[..pairs];
    let g_plane = &g_plane[..pairs];
    let b_plane = &b_plane[..pairs];
    let best_y_even = &best_y[..pairs * 2];
    for i in 0..pairs {
        let r_off = r_plane[i] as c_int;
        let g_off = g_plane[i] as c_int;
        let b_off = b_plane[i] as c_int;
        let base = i * 2;
        let w0 = best_y_even[base] as c_int;
        let w1 = best_y_even[base + 1] as c_int;
        let y0 = sharp_yuv_convert_component_slice(r_off + w0, g_off + w0, b_off + w0, coeffs, sfix);
        let y1 = sharp_yuv_convert_component_slice(r_off + w1, g_off + w1, b_off + w1, coeffs, sfix);
        // SAFETY: `base + 1 < best_y.len()`, and `# Safety` guarantees `out` is writable for
        // `best_y.len()` `T` elements with `best_y.len() * size_of::<T>() <= isize::MAX`.
        unsafe {
            out.add(base).write_unaligned(convert_sample(y0));
            out.add(base + 1).write_unaligned(convert_sample(y1));
        }
    }
    if best_y.len() & 1 != 0 {
        let base = pairs * 2;
        let w = best_y[base] as c_int;
        let y = sharp_yuv_convert_component_slice(
            best_uv[pairs] as c_int + w,
            best_uv[uv_w + pairs] as c_int + w,
            best_uv[2 * uv_w + pairs] as c_int + w,
            coeffs,
            sfix,
        );
        // SAFETY: `base == best_y.len() - 1` is within the `out` allocation guaranteed by `# Safety`.
        unsafe {
            out.add(base).write_unaligned(convert_sample(y));
        }
    }
}

/// Reconstructs one row of the final Y plane from `best_y` and `best_uv`.
///
/// # Safety
///
/// When `width > 0` and `uv_w > 0`: `uv_w >= (width + 1) / 2`; within single live allocations
/// for the duration of the call, `best_y` must point to `width` initialized `u16`s, `best_uv` to
/// `3 * uv_w` initialized `i16`s, and `coeffs` to 4 initialized `c_int`s with no concurrent
/// mutation; `y_out` must lie within a single live allocation disjoint from inputs with no
/// concurrent access and be writable for `width` `u8`s (when `yuv_bit_depth <= 8`) or `u16`s
/// (when `yuv_bit_depth > 8`, unaligned addresses allowed).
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
    let (Ok(w_len), Ok(uv_w_len)) = (usize::try_from(width), usize::try_from(uv_w)) else {
        return;
    };
    let Some(uv_len) = uv_w_len.checked_mul(3) else {
        return;
    };
    if w_len == 0 || uv_w_len < w_len.div_ceil(2) {
        return;
    }
    // SAFETY: `# Safety` guarantees `best_y` points to `width` initialized `u16` elements.
    let Some(best_y_s) = (unsafe { slice_from_raw(best_y, w_len) }) else {
        return;
    };
    // SAFETY: `# Safety` guarantees `best_uv` points to `3 * uv_w` initialized `i16` elements.
    let Some(best_uv_s) = (unsafe { slice_from_raw(best_uv, uv_len) }) else {
        return;
    };
    // SAFETY: `# Safety` guarantees `coeffs` points to 4 initialized `c_int` elements.
    let Some(coeffs_s) = (unsafe { slice_from_raw(coeffs, 4) }) else {
        return;
    };
    let Ok(coeffs_arr): Result<&[c_int; 4], _> = coeffs_s.try_into() else {
        return;
    };
    if yuv_bit_depth <= 8 {
        let out_ptr = y_out.cast::<u8>();
        if !raw_out_in_bounds(out_ptr, w_len) {
            return;
        }
        // SAFETY: `out_ptr` is non-null with `w_len <= isize::MAX`; `best_uv_s.len() == 3 * uv_w_len`
        // and `uv_w_len >= w_len.div_ceil(2)`; `# Safety` guarantees `y_out` is disjoint and writable.
        unsafe {
            write_converted_y_row(best_y_s, best_uv_s, uv_w_len, coeffs_arr, sfix, out_ptr, |y| {
                sharp_yuv_clip16(y, 255) as u8
            });
        }
    } else {
        let yuv_max = (1 << yuv_bit_depth) - 1;
        let out_ptr = y_out.cast::<u16>();
        if !raw_out_in_bounds(out_ptr, w_len) {
            return;
        }
        // SAFETY: `out_ptr` is non-null with `w_len * 2 <= isize::MAX`;
        // `best_uv_s.len() == 3 * uv_w_len` and `uv_w_len >= w_len.div_ceil(2)`; `# Safety`
        // guarantees `y_out` is disjoint and writable for `w_len` `u16`s (unaligned writes ok).
        unsafe {
            write_converted_y_row(best_y_s, best_uv_s, uv_w_len, coeffs_arr, sfix, out_ptr, |y| {
                sharp_yuv_clip16(y, yuv_max)
            });
        }
    }
}

/// # Safety
///
/// `u_out` and `v_out` must be non-null and writable for `uv_w` `T` elements (unaligned writes
/// allowed) within single live allocations for the duration of the call, with
/// `uv_w * size_of::<T>() <= isize::MAX`, `best_uv.len() >= 3 * uv_w`, and no concurrent external
/// access or overlap with `best_uv`, `coeffs_u`, or `coeffs_v`.
#[inline(always)]
unsafe fn write_converted_uv_row<T: Copy>(
    best_uv: &[i16],
    coeffs_u: &[c_int; 4],
    coeffs_v: &[c_int; 4],
    sfix: c_int,
    uv_w: usize,
    u_out: *mut T,
    v_out: *mut T,
    convert_sample: impl Fn(c_int) -> T,
) {
    let best_uv = &best_uv[..3 * uv_w];
    let (r_plane, rest) = best_uv.split_at(uv_w);
    let (g_plane, b_plane) = rest.split_at(uv_w);
    let r_plane = &r_plane[..uv_w];
    let g_plane = &g_plane[..uv_w];
    let b_plane = &b_plane[..uv_w];
    for i in 0..uv_w {
        let r = r_plane[i] as c_int;
        let g = g_plane[i] as c_int;
        let b = b_plane[i] as c_int;
        let u = sharp_yuv_convert_component_slice(r, g, b, coeffs_u, sfix);
        let v = sharp_yuv_convert_component_slice(r, g, b, coeffs_v, sfix);
        // SAFETY:
        // 1. `u_out.add(i)` and `v_out.add(i)`: `i < uv_w`, and `# Safety` guarantees each pointer
        //    lies within a single live allocation of at least `uv_w` `T` elements with
        //    `uv_w * size_of::<T>() <= isize::MAX`.
        // 2. `.write_unaligned(...)`: `# Safety` guarantees both slots are writable without
        //    concurrent external access or input overlap; raw writes avoid `&mut` aliasing so odd
        //    addresses and `u_out == v_out` remain sound.
        unsafe {
            u_out.add(i).write_unaligned(convert_sample(u));
            v_out.add(i).write_unaligned(convert_sample(v));
        }
    }
}

/// Reconstructs one row of the final U and V planes from `best_uv`.
///
/// # Safety
///
/// When `uv_w > 0`: within single live allocations for the duration of the call, `best_uv` must
/// point to `3 * uv_w` initialized `i16`s and `coeffs_u`/`coeffs_v` to 4 initialized `c_int`s with
/// no concurrent mutation; `u_out` and `v_out` must lie within single live allocations disjoint
/// from inputs with no concurrent external access, and be writable for `uv_w` `u8`s (when
/// `yuv_bit_depth <= 8`) or `u16`s (when `yuv_bit_depth > 8`, unaligned addresses allowed).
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
    let Ok(uv_w_len) = usize::try_from(uv_w) else {
        return;
    };
    let Some(uv_len) = uv_w_len.checked_mul(3) else {
        return;
    };
    // SAFETY: `# Safety` guarantees `best_uv` points to `3 * uv_w` initialized `i16` elements.
    let Some(best_uv_s) = (unsafe { slice_from_raw(best_uv, uv_len) }) else {
        return;
    };
    // SAFETY: `# Safety` guarantees `coeffs_u` points to 4 initialized `c_int` elements.
    let Some(cu_s) = (unsafe { slice_from_raw(coeffs_u, 4) }) else {
        return;
    };
    // SAFETY: `# Safety` guarantees `coeffs_v` points to 4 initialized `c_int` elements.
    let Some(cv_s) = (unsafe { slice_from_raw(coeffs_v, 4) }) else {
        return;
    };
    let (Ok(cu_arr), Ok(cv_arr)): (Result<&[c_int; 4], _>, Result<&[c_int; 4], _>) =
        (cu_s.try_into(), cv_s.try_into())
    else {
        return;
    };
    if yuv_bit_depth <= 8 {
        let u_ptr = u_out.cast::<u8>();
        let v_ptr = v_out.cast::<u8>();
        if !raw_out_in_bounds(u_ptr, uv_w_len) || !raw_out_in_bounds(v_ptr, uv_w_len) {
            return;
        }
        // SAFETY: `u_ptr` and `v_ptr` are non-null with `uv_w_len <= isize::MAX`;
        // `best_uv_s.len() == 3 * uv_w_len`; `# Safety` guarantees writable output buffers.
        unsafe {
            write_converted_uv_row(best_uv_s, cu_arr, cv_arr, sfix, uv_w_len, u_ptr, v_ptr, |v| {
                sharp_yuv_clip16(v, 255) as u8
            });
        }
    } else {
        let yuv_max = (1 << yuv_bit_depth) - 1;
        let u_ptr = u_out.cast::<u16>();
        let v_ptr = v_out.cast::<u16>();
        if !raw_out_in_bounds(u_ptr, uv_w_len) || !raw_out_in_bounds(v_ptr, uv_w_len) {
            return;
        }
        // SAFETY: `u_ptr` and `v_ptr` are non-null with `uv_w_len * 2 <= isize::MAX`;
        // `best_uv_s.len() == 3 * uv_w_len`; `# Safety` guarantees writable output buffers for
        // `uv_w_len` `u16`s (unaligned writes and `u_out == v_out` supported).
        unsafe {
            write_converted_uv_row(best_uv_s, cu_arr, cv_arr, sfix, uv_w_len, u_ptr, v_ptr, |v| {
                sharp_yuv_clip16(v, yuv_max)
            });
        }
    }
}

// Fast paths for the BT.709 and sRGB transfer functions, used by
// UpdateW/UpdateChroma in sharpyuv.c.
// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
/// # Safety
///
/// When `w > 0`: within single live allocations for the duration of the call, `src` must point to
/// `3 * w` initialized `u16`s with no concurrent mutation, and `dst` must be disjoint and writable
/// (possibly uninitialized) for `w` `u16`s with no concurrent access, both 2-byte aligned.
#[inline(always)]
unsafe fn update_w_rust(
    src: *const u16,
    dst: *mut u16,
    w: c_int,
    bit_depth: c_int,
    transfer_type: SharpYuvTransferFunctionType,
) {
    let Ok(w_len) = usize::try_from(w) else {
        return;
    };
    let Some(src_len) = w_len.checked_mul(3) else {
        return;
    };
    // SAFETY: `# Safety` guarantees `src` points to `3 * w` initialized `u16` elements.
    let Some(src_s) = (unsafe { slice_from_raw(src, src_len) }) else {
        return;
    };
    // SAFETY: `# Safety` guarantees `dst` is disjoint and writable for `w` `u16` elements.
    let Some(dst_s) = (unsafe { slice_from_raw_uninit_mut(dst, w_len) }) else {
        return;
    };
    let (r_plane, rest) = src_s.split_at(w_len);
    let (g_plane, b_plane) = rest.split_at(w_len);
    let r_plane = &r_plane[..w_len];
    let g_plane = &g_plane[..w_len];
    let b_plane = &b_plane[..w_len];
    let dst_s = &mut dst_s[..w_len];
    for i in 0..w_len {
        let r_lin = SharpYuvGammaToLinear(r_plane[i], bit_depth, transfer_type);
        let g_lin = SharpYuvGammaToLinear(g_plane[i], bit_depth, transfer_type);
        let b_lin = SharpYuvGammaToLinear(b_plane[i], bit_depth, transfer_type);
        let y = sharp_yuv_rgb_to_gray(r_lin as i64, g_lin as i64, b_lin as i64);
        dst_s[i].write(SharpYuvLinearToGamma(y as u32, bit_depth, transfer_type));
    }
}

// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
#[inline(always)]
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
/// # Safety
///
/// When `uv_w > 0`: within single live allocations for the duration of the call, `src1` and
/// `src2` must each point to `6 * uv_w` initialized `u16`s with no concurrent mutation, and `dst`
/// must be disjoint and writable (possibly uninitialized) for `3 * uv_w` `i16`s with no
/// concurrent access, all 2-byte aligned.
#[inline(always)]
unsafe fn update_chroma_rust(
    src1: *const u16,
    src2: *const u16,
    dst: *mut i16,
    uv_w: c_int,
    bit_depth: c_int,
    transfer_type: SharpYuvTransferFunctionType,
) {
    let Ok(uv_w_len) = usize::try_from(uv_w) else {
        return;
    };
    let (Some(src_len), Some(dst_len)) = (uv_w_len.checked_mul(6), uv_w_len.checked_mul(3)) else {
        return;
    };
    // SAFETY: `# Safety` guarantees `src1` points to `6 * uv_w` initialized `u16` elements.
    let Some(src1_s) = (unsafe { slice_from_raw(src1, src_len) }) else {
        return;
    };
    // SAFETY: `# Safety` guarantees `src2` points to `6 * uv_w` initialized `u16` elements.
    let Some(src2_s) = (unsafe { slice_from_raw(src2, src_len) }) else {
        return;
    };
    // SAFETY: `# Safety` guarantees `dst` is disjoint and writable for `3 * uv_w` `i16` elements.
    let Some(dst_s) = (unsafe { slice_from_raw_uninit_mut(dst, dst_len) }) else {
        return;
    };
    let plane_len = 2 * uv_w_len;
    let (s1_r, s1_rest) = src1_s.split_at(plane_len);
    let (s1_g, s1_b) = s1_rest.split_at(plane_len);
    let (s2_r, s2_rest) = src2_s.split_at(plane_len);
    let (s2_g, s2_b) = s2_rest.split_at(plane_len);
    let (d_r, d_rest) = dst_s.split_at_mut(uv_w_len);
    let (d_g, d_b) = d_rest.split_at_mut(uv_w_len);
    let s1_r = &s1_r[..plane_len];
    let s1_g = &s1_g[..plane_len];
    let s1_b = &s1_b[..plane_len];
    let s2_r = &s2_r[..plane_len];
    let s2_g = &s2_g[..plane_len];
    let s2_b = &s2_b[..plane_len];
    let d_r = &mut d_r[..uv_w_len];
    let d_g = &mut d_g[..uv_w_len];
    let d_b = &mut d_b[..uv_w_len];
    for i in 0..uv_w_len {
        let idx = i * 2;
        let r = scale_down_rust(
            s1_r[idx],
            s1_r[idx + 1],
            s2_r[idx],
            s2_r[idx + 1],
            bit_depth,
            transfer_type,
        ) as c_int;
        let g = scale_down_rust(
            s1_g[idx],
            s1_g[idx + 1],
            s2_g[idx],
            s2_g[idx + 1],
            bit_depth,
            transfer_type,
        ) as c_int;
        let b = scale_down_rust(
            s1_b[idx],
            s1_b[idx + 1],
            s2_b[idx],
            s2_b[idx + 1],
            bit_depth,
            transfer_type,
        ) as c_int;
        let w = sharp_yuv_rgb_to_gray(r as i64, g as i64, b as i64);
        d_r[i].write((r - w) as i16);
        d_g[i].write((g - w) as i16);
        d_b[i].write((b - w) as i16);
    }
}

/// # Safety
///
/// Same safety requirements as `update_w_rust`, with gamma tables initialized via
/// [`crate::SharpYuvInitGammaTables`].
// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
pub(crate) unsafe fn sharp_yuv_update_w_709_rust(
    src: *const u16,
    dst: *mut u16,
    w: c_int,
    bit_depth: c_int,
) {
    // SAFETY: Caller upholds all `update_w_rust` preconditions.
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

/// # Safety
///
/// Same safety requirements as `update_chroma_rust`, with gamma tables initialized via
/// [`crate::SharpYuvInitGammaTables`].
// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
pub(crate) unsafe fn sharp_yuv_update_chroma_709_rust(
    src1: *const u16,
    src2: *const u16,
    dst: *mut i16,
    uv_w: c_int,
    bit_depth: c_int,
) {
    // SAFETY: Caller upholds all `update_chroma_rust` preconditions.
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

/// # Safety
///
/// Same safety requirements as `update_w_rust`, with gamma tables initialized via
/// [`crate::SharpYuvInitGammaTables`].
// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
unsafe fn sharp_yuv_update_w_srgb_rust(src: *const u16, dst: *mut u16, w: c_int, bit_depth: c_int) {
    // SAFETY: Caller upholds all `update_w_rust` preconditions.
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

/// # Safety
///
/// Same safety requirements as `update_chroma_rust`, with gamma tables initialized via
/// [`crate::SharpYuvInitGammaTables`].
// TODO: b/425837989 - Consider conditionally compiling this function with !WEBP_NEON_OMIT_C_CODE.
unsafe fn sharp_yuv_update_chroma_srgb_rust(
    src1: *const u16,
    src2: *const u16,
    dst: *mut i16,
    uv_w: c_int,
    bit_depth: c_int,
) {
    // SAFETY: Caller upholds all `update_chroma_rust` preconditions.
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

/// Function-pointer dispatch table for Sharp YUV DSP kernels.
#[derive(Clone, Copy)]
pub(crate) struct SharpYuvDsp {
    pub(crate) update_y: Option<
        unsafe fn(
            src: *const u16,
            ref_: *const u16,
            dst: *mut u16,
            len: c_int,
            bit_depth: c_int,
        ) -> u64,
    >,
    pub(crate) update_rgb:
        Option<unsafe fn(src: *const i16, ref_: *const i16, dst: *mut i16, len: c_int)>,
    pub(crate) filter_row: Option<
        unsafe fn(
            a: *const i16,
            b: *const i16,
            len: c_int,
            best_y: *const u16,
            out: *mut u16,
            bit_depth: c_int,
        ),
    >,
    /// Reconstructs one row of the final Y plane from the W (luma proxy) row and
    /// the corresponding (2x subsampled) RGB-offset row. 'width' is the number of
    /// output samples, 'uv_w' the stride between the r/g/b planes of best_uv.
    /// coeffs is a yuv_matrix->rgb_to_y-style {kr, kg, kb, add} row (see
    /// RGBToYUVComponent in sharpyuv.c, which this must stay in sync with).
    /// y_out points to a uint8_t buffer if yuv_bit_depth <= 8, uint16_t otherwise.
    pub(crate) convert_row_y: Option<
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
    >,
    /// Same, for one row of the U/V planes (no upsampling involved).
    pub(crate) convert_row_uv: Option<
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
    >,
    /// Fast paths for transfer functions using gamma<->linear tables
    /// (BT.709, BT.601, BT.2020-10, BT.2020-12, and sRGB), used by
    /// UpdateW/UpdateChroma in sharpyuv.c. The caller is responsible for checking
    /// transfer_type and falling back to the generic per-pixel path for any other
    /// transfer function.
    pub(crate) update_w_709:
        Option<unsafe fn(src: *const u16, dst: *mut u16, w: c_int, bit_depth: c_int)>,
    pub(crate) update_chroma_709: Option<
        unsafe fn(src1: *const u16, src2: *const u16, dst: *mut i16, uv_w: c_int, bit_depth: c_int),
    >,
    pub(crate) update_w_srgb:
        Option<unsafe fn(src: *const u16, dst: *mut u16, w: c_int, bit_depth: c_int)>,
    pub(crate) update_chroma_srgb: Option<
        unsafe fn(src1: *const u16, src2: *const u16, dst: *mut i16, uv_w: c_int, bit_depth: c_int),
    >,
}

impl SharpYuvDsp {
    const fn new() -> Self {
        Self {
            update_y: None,
            update_rgb: None,
            filter_row: None,
            convert_row_y: None,
            convert_row_uv: None,
            update_w_709: None,
            update_chroma_709: None,
            update_w_srgb: None,
            update_chroma_srgb: None,
        }
    }
}

static SHARP_YUV_DSP: RwLock<SharpYuvDsp> = RwLock::new(SharpYuvDsp::new());

/// Returns a snapshot of the active Sharp YUV DSP dispatch table.
#[inline]
pub(crate) fn sharp_yuv_dsp() -> SharpYuvDsp {
    *SHARP_YUV_DSP.read().expect("SHARP_YUV_DSP RwLock should not be poisoned")
}

/// Initializes the Sharp YUV DSP dispatch table from [`sharp_yuv_cpu_info`].
///
/// # Safety
///
/// - Any non-`None` callback returned by [`sharp_yuv_cpu_info`] must be a valid `extern "C"`
///   function pointer that returns non-zero for a [`CPUFeature`] only when the current CPU
///   supports that feature at runtime, and must not re-enter `SharpYuvInitDsp` or invoke
///   [`SharpYuvInit`](crate::SharpYuvInit).
pub unsafe fn SharpYuvInitDsp() {
    let mut dsp = SharpYuvDsp::new();
    if !WEBP_NEON_OMIT_C_CODE {
        dsp.update_y = Some(sharp_yuv_update_y_rust);
        dsp.update_rgb = Some(sharp_yuv_update_rgb_rust);
        dsp.filter_row = Some(sharp_yuv_filter_row_rust);
        dsp.convert_row_y = Some(sharp_yuv_convert_row_y_rust);
        dsp.convert_row_uv = Some(sharp_yuv_convert_row_uv_rust);
        dsp.update_w_709 = Some(sharp_yuv_update_w_709_rust);
        dsp.update_chroma_709 = Some(sharp_yuv_update_chroma_709_rust);
        dsp.update_w_srgb = Some(sharp_yuv_update_w_srgb_rust);
        dsp.update_chroma_srgb = Some(sharp_yuv_update_chroma_srgb_rust);
    }

    let cpu_info = sharp_yuv_cpu_info();
    if let Some(get_cpu_info) = cpu_info {
        if cfg!(target_feature = "sse2") && get_cpu_info(CPUFeature::Sse2) != 0 {
            // SAFETY: `cfg!(target_feature = "sse2")` and `get_cpu_info(Sse2) != 0` establish
            // compile-time and runtime SSE2 support.
            unsafe {
                InitSharpYuvSSE2(&mut dsp);
            }
        }
        if WEBP_HAVE_AVX2 && get_cpu_info(CPUFeature::Avx2) != 0 {
            // SAFETY: `WEBP_HAVE_AVX2` and `get_cpu_info(Avx2) != 0` establish compile-time and
            // runtime AVX2 support.
            unsafe {
                InitSharpYuvAVX2(&mut dsp);
            }
        }
    }

    if WEBP_USE_NEON
        && (WEBP_NEON_OMIT_C_CODE || cpu_info.is_some_and(|f| f(CPUFeature::Neon) != 0))
    {
        // SAFETY: `WEBP_USE_NEON` and either `WEBP_NEON_OMIT_C_CODE` or `cpu_info(Neon) != 0`
        // establish NEON support.
        unsafe {
            InitSharpYuvNEON(&mut dsp);
        }
    }

    debug_assert!(dsp.update_y.is_some());
    debug_assert!(dsp.update_rgb.is_some());
    debug_assert!(dsp.filter_row.is_some());
    debug_assert!(dsp.convert_row_y.is_some());
    debug_assert!(dsp.convert_row_uv.is_some());
    debug_assert!(dsp.update_w_709.is_some());
    debug_assert!(dsp.update_chroma_709.is_some());
    debug_assert!(dsp.update_w_srgb.is_some());
    debug_assert!(dsp.update_chroma_srgb.is_some());

    *SHARP_YUV_DSP.write().expect("SHARP_YUV_DSP RwLock should not be poisoned") = dsp;
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_sharp_yuv_init_dsp() -> Result<()> {
        let _lock = crate::SHARPYUV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `SHARPYUV_TEST_LOCK` serializes `sharp_yuv_cpu_info()` access across tests.
        unsafe {
            SharpYuvInitDsp();
        }
        let dsp = sharp_yuv_dsp();
        verify_true!(dsp.update_y.is_some())?;
        verify_true!(dsp.update_rgb.is_some())?;
        verify_true!(dsp.filter_row.is_some())?;
        verify_true!(dsp.convert_row_y.is_some())?;
        verify_true!(dsp.convert_row_uv.is_some())?;
        verify_true!(dsp.update_w_709.is_some())?;
        verify_true!(dsp.update_chroma_709.is_some())?;
        verify_true!(dsp.update_w_srgb.is_some())?;
        verify_true!(dsp.update_chroma_srgb.is_some())?;
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_update_rgb_rust_values_and_wrapping() -> Result<()> {
        let ref_arr: [i16; 3] = [250, 16383, 0];
        let src_arr: [i16; 3] = [50, 0, 16383];
        let mut dst_arr: [i16; 3] = [100, 30000, -30000];

        sharp_yuv_update_rgb_slice(&ref_arr, &src_arr, &mut dst_arr);

        verify_eq!(dst_arr[0], 300)?;
        verify_eq!(dst_arr[1], 30000i16.wrapping_add(16383))?;
        verify_eq!(dst_arr[2], (-30000i16).wrapping_add(-16383))?;
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_slice_kernels_and_null_or_empty_guards() -> Result<()> {
        // Safe slice test for update_y and filter_row.
        let ref_y = [1023u16, 0, 500];
        let src_y = [0u16, 1023, 200];
        let mut dst_y = [100u16, 500, 300];
        let diff = sharp_yuv_update_y_slice(&ref_y, &src_y, &mut dst_y, 10);
        verify_eq!(diff, 1023 + 1023 + 300)?;
        verify_eq!(dst_y, [1023, 0, 600])?;

        let a = [10i16, 20, -10];
        let b = [4i16, -8, 12];
        let best_y = [100u16, 200, 300, 400];
        let mut out = [0u16; 4];
        sharp_yuv_filter_row_slice(&a, &b, &best_y, &mut out, 10);
        verify_eq!(
            out,
            [
                (100 + ((10i32 * 9 + 20 * 3 + 4 * 3 - 8 + 8) >> 4)) as u16,
                (200 + ((20i32 * 9 + 10 * 3 - 8 * 3 + 4 + 8) >> 4)) as u16,
                (300 + ((20i32 * 9 - 10 * 3 - 8 * 3 + 12 + 8) >> 4)) as u16,
                (400 + ((-10i32 * 9 + 20 * 3 + 12 * 3 - 8 + 8) >> 4)) as u16,
            ]
        )?;

        // Boundary contract checks: null pointers and len <= 0 are safely ignored without UB.
        // SAFETY: Passing null pointers and zero/negative lengths exercises defensive early returns.
        unsafe {
            verify_eq!(
                sharp_yuv_update_y_rust(ptr::null(), ptr::null(), ptr::null_mut(), 0, 8),
                0
            )?;
            verify_eq!(
                sharp_yuv_update_y_rust(ptr::null(), ptr::null(), ptr::null_mut(), -1, 8),
                0
            )?;
            sharp_yuv_update_rgb_rust(ptr::null(), ptr::null(), ptr::null_mut(), 0);
            sharp_yuv_filter_row_rust(ptr::null(), ptr::null(), 0, ptr::null(), ptr::null_mut(), 8);
            sharp_yuv_convert_row_y_rust(
                ptr::null(),
                ptr::null(),
                0,
                0,
                ptr::null(),
                0,
                8,
                ptr::null_mut(),
            );
            sharp_yuv_convert_row_uv_rust(
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                0,
                8,
                ptr::null_mut(),
                ptr::null_mut(),
            );
            sharp_yuv_update_w_709_rust(ptr::null(), ptr::null_mut(), 0, 8);
            sharp_yuv_update_chroma_709_rust(ptr::null(), ptr::null(), ptr::null_mut(), 0, 8);
        }
        Ok(())
    }

    #[gtest]
    fn test_sharp_yuv_convert_rows_unaligned_16bit_and_aliased_uv() -> Result<()> {
        let best_y = [100u16, 200, 300];
        let best_uv = [10i16, -20, 5, 15, -5, 25];
        let coeffs_y = [16835, 33039, 6416, 16 << 16];
        let coeffs_u = [-9719, -19081, 28800, 128 << 16];
        let coeffs_v = [28800, -24116, -4684, 128 << 16];

        let mut aligned_y = [0u16; 3];
        let mut raw_y_backing = [0xaaaau16; 4];
        // SAFETY: `raw_y_backing` is a 2-byte aligned 8-byte buffer, so `+ 1` yields an odd address
        // with 7 remaining writable bytes (>= 3 `u16`s).
        let raw_y_ptr = unsafe { raw_y_backing.as_mut_ptr().cast::<u8>().add(1) };
        verify_eq!(raw_y_ptr as usize % 2, 1)?;
        // SAFETY: `uv_w = 2 >= (3 + 1) / 2`; `best_y` (3 `u16`s), `best_uv` (6 `i16`s), and
        // `coeffs_y` (4 `c_int`s) are live stack arrays; `aligned_y` is a disjoint live allocation
        // writable for 3 `u16`s (6 bytes).
        unsafe {
            sharp_yuv_convert_row_y_rust(
                best_y.as_ptr(),
                best_uv.as_ptr(),
                3,
                2,
                coeffs_y.as_ptr(),
                0,
                10,
                aligned_y.as_mut_ptr().cast(),
            );
        }
        // SAFETY: Same valid inputs as above; `raw_y_ptr` points to 7 writable bytes in
        // `raw_y_backing` (sufficient for 3 unaligned `u16`s).
        unsafe {
            sharp_yuv_convert_row_y_rust(
                best_y.as_ptr(),
                best_uv.as_ptr(),
                3,
                2,
                coeffs_y.as_ptr(),
                0,
                10,
                raw_y_ptr.cast(),
            );
        }
        // SAFETY: `raw_y_ptr` points to 6 initialized bytes written by `sharp_yuv_convert_row_y_rust`.
        let raw_y_bytes = unsafe { slice::from_raw_parts(raw_y_ptr, 3 * 2) };
        for (idx, &expected) in aligned_y.iter().enumerate() {
            let actual = u16::from_ne_bytes([raw_y_bytes[idx * 2], raw_y_bytes[idx * 2 + 1]]);
            verify_eq!(actual, expected)?;
        }

        let mut aligned_u = [0u16; 2];
        let mut aligned_v = [0u16; 2];
        let mut raw_u_backing = [0xbbbbu16; 3];
        let mut raw_v_backing = [0xccccu16; 3];
        let mut aliased_uv_backing = [0xddddu16; 3];
        // SAFETY: Each `*_backing` is a 2-byte aligned 6-byte buffer, so `+ 1` yields an odd address
        // with 5 remaining writable bytes (>= 2 `u16`s).
        let raw_u_ptr = unsafe { raw_u_backing.as_mut_ptr().cast::<u8>().add(1) };
        let raw_v_ptr = unsafe { raw_v_backing.as_mut_ptr().cast::<u8>().add(1) };
        let aliased_ptr: *mut c_void =
            unsafe { aliased_uv_backing.as_mut_ptr().cast::<u8>().add(1) }.cast();
        verify_eq!(raw_u_ptr as usize % 2, 1)?;
        verify_eq!(raw_v_ptr as usize % 2, 1)?;
        verify_eq!(aliased_ptr as usize % 2, 1)?;
        // SAFETY: `best_uv` (6 `i16`s) and `coeffs_u`/`coeffs_v` (4 `c_int`s each) are live stack
        // arrays; `aligned_u` and `aligned_v` are disjoint live allocations writable for 2 `u16`s.
        unsafe {
            sharp_yuv_convert_row_uv_rust(
                best_uv.as_ptr(),
                2,
                coeffs_u.as_ptr(),
                coeffs_v.as_ptr(),
                0,
                10,
                aligned_u.as_mut_ptr().cast(),
                aligned_v.as_mut_ptr().cast(),
            );
        }
        // SAFETY: Same valid inputs as above; `raw_u_ptr` and `raw_v_ptr` point to disjoint 5-byte
        // tails within separate live arrays (writable for 2 unaligned `u16`s each).
        unsafe {
            sharp_yuv_convert_row_uv_rust(
                best_uv.as_ptr(),
                2,
                coeffs_u.as_ptr(),
                coeffs_v.as_ptr(),
                0,
                10,
                raw_u_ptr.cast(),
                raw_v_ptr.cast(),
            );
        }
        // SAFETY: Same valid inputs as above; `aliased_ptr` comes from a single `as_mut_ptr()`
        // borrow of `aliased_uv_backing` (writable for 2 unaligned `u16`s; `u_out == v_out` is
        // supported via raw `write_unaligned` without `&mut` aliasing).
        unsafe {
            sharp_yuv_convert_row_uv_rust(
                best_uv.as_ptr(),
                2,
                coeffs_u.as_ptr(),
                coeffs_v.as_ptr(),
                0,
                10,
                aliased_ptr,
                aliased_ptr,
            );
        }
        // SAFETY: Each pointer covers 4 initialized bytes written by `sharp_yuv_convert_row_uv_rust`.
        let raw_u_bytes = unsafe { slice::from_raw_parts(raw_u_ptr, 2 * 2) };
        let raw_v_bytes = unsafe { slice::from_raw_parts(raw_v_ptr, 2 * 2) };
        let aliased_bytes = unsafe { slice::from_raw_parts(aliased_ptr.cast::<u8>(), 2 * 2) };
        for idx in 0..2 {
            let actual_u = u16::from_ne_bytes([raw_u_bytes[idx * 2], raw_u_bytes[idx * 2 + 1]]);
            let actual_v = u16::from_ne_bytes([raw_v_bytes[idx * 2], raw_v_bytes[idx * 2 + 1]]);
            let actual_aliased =
                u16::from_ne_bytes([aliased_bytes[idx * 2], aliased_bytes[idx * 2 + 1]]);
            verify_eq!(actual_u, aligned_u[idx])?;
            verify_eq!(actual_v, aligned_v[idx])?;
            verify_eq!(actual_aliased, aligned_v[idx])?;
        }
        Ok(())
    }
}
