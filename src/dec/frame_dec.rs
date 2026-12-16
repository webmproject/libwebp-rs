// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Frame-reconstruction function. Memory allocation.

use crate::dec::{
    vp8_decompress_alpha_rows, vp8_init_scanline, vp8_set_error, webp_get_alpha_window_rows,
    VP8Decoder, VP8FInfo, VP8Io, VP8MBData, VP8ThreadContext, VP8TopSamples, WebPHeaderStructure,
    B_DC_PRED, B_DC_PRED_NOLEFT, B_DC_PRED_NOTOP, B_DC_PRED_NOTOPLEFT, MIN_WIDTH_FOR_THREADS,
    NUM_MB_SEGMENTS, U_OFF, VP8MB, V_OFF, YUV_SIZE, Y_OFF,
};
use crate::dsp::{vp8_dec_dsp, VP8DspInit, Vp8DecDsp, BPS, VP8_DITHER_AMP_BITS};
use crate::utils::{
    check_size_overflow, webp_align, VP8Random, WebPGetWorkerInterface, WebPSafeFree,
    WebPSafeMalloc, WebPWorkerStatus, VP8_RANDOM_DITHER_FIX, WEBP_ALIGN_CST,
};
use crate::webp::decode::{VP8StatusCode, WebPDecoderOptions};
use crate::webp::format_constants::{ALPHA_HEADER_LEN, ALPHA_PREPROCESSED_LEVELS};
use libc::{c_float, c_int, c_void, memcpy, memset, size_t};
use std::mem::size_of;
use std::ptr;

//------------------------------------------------------------------------------
// Main reconstruction function.

const K_SCAN: [usize; 16] = [
    0 + 0 * BPS as usize,
    4 + 0 * BPS as usize,
    8 + 0 * BPS as usize,
    12 + 0 * BPS as usize,
    0 + 4 * BPS as usize,
    4 + 4 * BPS as usize,
    8 + 4 * BPS as usize,
    12 + 4 * BPS as usize,
    0 + 8 * BPS as usize,
    4 + 8 * BPS as usize,
    8 + 8 * BPS as usize,
    12 + 8 * BPS as usize,
    0 + 12 * BPS as usize,
    4 + 12 * BPS as usize,
    8 + 12 * BPS as usize,
    12 + 12 * BPS as usize,
];

fn check_mode(mb_x: c_int, mb_y: c_int, mode: c_int) -> c_int {
    if mode == B_DC_PRED {
        if mb_x == 0 {
            if mb_y == 0 {
                B_DC_PRED_NOTOPLEFT
            } else {
                B_DC_PRED_NOLEFT
            }
        } else if mb_y == 0 {
            B_DC_PRED_NOTOP
        } else {
            B_DC_PRED
        }
    } else {
        mode
    }
}

fn copy_32b(dst: *mut u8, src: *const u8) {
    unsafe {
        memcpy(dst as *mut c_void, src as *const c_void, 4);
    }
}

/// Applies inverse luma 4x4 transform matching `bits >> 30` to `dst`.
///
/// # Safety
///
/// - If `(bits >> 30)` is `1`, `2`, or `3`:
///   - `src` must be non-null, aligned to `align_of::<i16>()`, and valid for reads of 16
///     initialized `i16` elements (`0..16`).
///   - `dst` must be non-null and valid for reads and writes of a 4x4 `u8` pixel block with
///     row stride `BPS`, disjoint from `src` and not accessed concurrently during the call.
///   - The `Some(...)` kernel in `dsp.transform` (`3`), `dsp.transform_ac3` (`2`), or
///     `dsp.transform_dc` (`1`) must be safe to invoke under these buffer preconditions.
#[inline(always)]
unsafe fn do_transform(dsp: &Vp8DecDsp, bits: u32, src: *const i16, dst: *mut u8) {
    // SAFETY: Caller `# Safety` guarantees `src` (16 `i16`s), `dst` (4x4 `u8`s at stride `BPS`),
    // non-aliasing, and that the selected `dsp` kernel is safe to call on them.
    unsafe {
        match bits >> 30 {
            3 => (dsp.transform.expect("VP8Transform function is null"))(src, dst, 0),
            2 => (dsp.transform_ac3.expect("VP8TransformAC3 function is null"))(src, dst),
            1 => (dsp.transform_dc.expect("VP8TransformDC function is null"))(src, dst),
            _ => (),
        }
    }
}

/// Applies inverse chroma transforms for a macroblock's 8x8 U or V plane.
///
/// # Safety
///
/// - If `bits & 0xff != 0`:
///   - `src` must be non-null, aligned to `align_of::<i16>()`, and valid for reads of
///     `4 * 16` initialized `i16` elements (`0..4 * 16`), matching four contiguous 4x4
///     chroma residual blocks.
///   - `dst` must be non-null and valid for reads and writes of an 8x8 `u8` pixel block
///     with row stride `BPS` (specifically the four 4x4 sub-blocks at offsets `0`, `4`,
///     `4 * BPS`, and `4 * BPS + 4`).
///   - `src` (`0..4 * 16` `i16`s) and the `dst` 8x8 pixel region must not alias each other
///     or be accessed concurrently for the duration of the call.
///   - Any `Some(...)` kernel in `dsp.transform` (when `bits & 0xaa != 0`) or
///     `dsp.transform_dc` (when `bits & 0xaa == 0`) must be safe to invoke under these
///     buffer preconditions.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
unsafe fn do_transform_inline(bits: u32, src: *const i16, dst: *mut u8) {
    if bits & 0xc000_0000 != 0 {
        unsafe {
            if bits & 0x8000_0000 != 0 {
                if bits & 0x4000_0000 != 0 {
                    crate::dsp::transform_one_inline_sse2(src, dst);
                } else {
                    crate::dsp::transform_ac3_inline_sse2(src, dst);
                }
            } else {
                crate::dsp::transform_dc_inline_sse2(src, dst);
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
unsafe fn do_transform_inline_neon(bits: u32, src: *const i16, dst: *mut u8) {
    if bits & 0xc000_0000 != 0 {
        unsafe {
            if bits & 0x8000_0000 != 0 {
                if bits & 0x4000_0000 != 0 {
                    crate::dsp::transform_one_inline_neon(src, dst);
                } else {
                    crate::dsp::transform_ac3_inline_neon(src, dst);
                }
            } else {
                crate::dsp::transform_dc_inline_neon(src, dst);
            }
        }
    }
}

#[inline(always)]
unsafe fn do_uv_transform(dsp: &Vp8DecDsp, bits: u32, src: *const i16, dst: *mut u8) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        let _ = dsp;
        if bits & 0xff != 0 {
            unsafe {
                if bits & 0xaa != 0 {
                    crate::dsp::transform_two_inline_sse2(src, dst);
                    crate::dsp::transform_two_inline_sse2(src.add(2 * 16), dst.add(4 * (BPS as usize)));
                } else {
                    if *src != 0 {
                        crate::dsp::transform_dc_inline_sse2(src, dst);
                    }
                    if *src.add(16) != 0 {
                        crate::dsp::transform_dc_inline_sse2(src.add(16), dst.add(4));
                    }
                    if *src.add(2 * 16) != 0 {
                        crate::dsp::transform_dc_inline_sse2(src.add(2 * 16), dst.add(4 * (BPS as usize)));
                    }
                    if *src.add(3 * 16) != 0 {
                        crate::dsp::transform_dc_inline_sse2(src.add(3 * 16), dst.add(4 * (BPS as usize) + 4));
                    }
                }
            }
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        let _ = dsp;
        if bits & 0xff != 0 {
            unsafe {
                if bits & 0xaa != 0 {
                    crate::dsp::transform_one_inline_neon(src, dst);
                    crate::dsp::transform_one_inline_neon(src.add(16), dst.add(4));
                    crate::dsp::transform_one_inline_neon(src.add(2 * 16), dst.add(4 * (BPS as usize)));
                    crate::dsp::transform_one_inline_neon(src.add(3 * 16), dst.add(4 * (BPS as usize) + 4));
                } else {
                    if *src != 0 {
                        crate::dsp::transform_dc_inline_neon(src, dst);
                    }
                    if *src.add(16) != 0 {
                        crate::dsp::transform_dc_inline_neon(src.add(16), dst.add(4));
                    }
                    if *src.add(2 * 16) != 0 {
                        crate::dsp::transform_dc_inline_neon(src.add(2 * 16), dst.add(4 * (BPS as usize)));
                    }
                    if *src.add(3 * 16) != 0 {
                        crate::dsp::transform_dc_inline_neon(src.add(3 * 16), dst.add(4 * (BPS as usize) + 4));
                    }
                }
            }
        }
        return;
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    // any non-zero coeff at all?
    if bits & 0xff != 0 {
        // any non-zero AC coefficient?
        if bits & 0xaa != 0 {
            let transform = dsp.transform.expect("VP8Transform function is null");
            // SAFETY: By `do_uv_transform`'s `# Safety` contract, `src` is valid for reads
            // of `4 * 16` initialized `i16`s, so `src` (blocks `0..2`) and `src.add(2 * 16)`
            // (blocks `2..4`) each supply two contiguous 16-`i16` blocks; `dst` and
            // `dst.add(4 * BPS)` address the upper and lower 4x8 `u8` halves with stride
            // `BPS`, disjoint from `src` and each other; and `transform` (`do_two = 1`) is
            // safe to invoke under those preconditions.
            unsafe {
                transform(src, dst, 1);
                transform(src.add(2 * 16), dst.add(4 * (BPS as usize)), 1);
            }
        // note we don't use the AC3 variant for U/V
        } else {
            let transform_dc = dsp.transform_dc.expect("VP8TransformDC function is null");
            // SAFETY: By `do_uv_transform`'s `# Safety` contract, `src` is non-null,
            // aligned to `align_of::<i16>()`, and valid for reads of `4 * 16` initialized
            // `i16`s, so `*src`, `*src.add(16)`, `*src.add(2 * 16)`, and `*src.add(3 * 16)`
            // are in-bounds aligned reads; `dst` and its offsets `+4`, `+4 * BPS`, and
            // `+4 * BPS + 4` address the four disjoint 4x4 `u8` chroma sub-blocks with
            // stride `BPS`, disjoint from `src`; and `transform_dc` is safe to invoke on
            // each sub-block.
            unsafe {
                if *src != 0 {
                    transform_dc(src, dst);
                }
                if *src.add(16) != 0 {
                    transform_dc(src.add(16), dst.add(4));
                }
                if *src.add(2 * 16) != 0 {
                    transform_dc(src.add(2 * 16), dst.add(4 * (BPS as usize)));
                }
                if *src.add(3 * 16) != 0 {
                    transform_dc(src.add(3 * 16), dst.add(4 * (BPS as usize) + 4));
                }
            }
        }
    }
}

/// Reconstructs one macroblock row into the worker's cache window.
///
/// # Safety
///
/// - `dec` must be non-null, aligned, and point to a live `VP8Decoder` whose geometry and buffer
///   fields (`yuv_b`, `yuv_t`, `mb_w`, `mb_h`, `cache_y_stride`, `cache_uv_stride`, `cache_y`,
///   `cache_u`, `cache_v`) are initialized, remain immutable during row reconstruction, and refer
///   to valid allocations sized for `mb_w`, `mb_h`, and `ctx.id`.
/// - `ctx` must reference this row's `VP8ThreadContext` with `ctx.mb_data` and the cache slice
///   for `ctx.id` exclusively accessible to the calling thread.
unsafe fn reconstruct_row(dec: *const VP8Decoder, ctx: &VP8ThreadContext) {
    let dsp = vp8_dec_dsp();
    let mb_y = ctx.mb_y;
    let cache_id = ctx.id;
    // SAFETY: `dec` is valid per `# Safety` and these fields are immutable during row decoding.
    let (yuv_b, mb_w, mb_h, yuv_t, cache_y_stride, cache_uv_stride, cache_y, cache_u, cache_v) = unsafe {
        (
            (*dec).yuv_b,
            (*dec).mb_w,
            (*dec).mb_h,
            (*dec).yuv_t,
            (*dec).cache_y_stride,
            (*dec).cache_uv_stride,
            (*dec).cache_y,
            (*dec).cache_u,
            (*dec).cache_v,
        )
    };
    let y_dst = unsafe { yuv_b.offset(Y_OFF as isize) };
    let u_dst = unsafe { yuv_b.offset(U_OFF as isize) };
    let v_dst = unsafe { yuv_b.offset(V_OFF as isize) };

    // Initialize left-most block.
    for j in 0..16 {
        unsafe {
            *y_dst.offset(j * BPS as isize - 1) = 129;
        }
    }
    for j in 0..8 {
        unsafe {
            *u_dst.offset(j * BPS as isize - 1) = 129;
            *v_dst.offset(j * BPS as isize - 1) = 129;
        }
    }

    // Init top-left sample on left column too.
    if mb_y > 0 {
        unsafe {
            *y_dst.offset(-1 - BPS as isize) = 129;
            *u_dst.offset(-1 - BPS as isize) = 129;
            *v_dst.offset(-1 - BPS as isize) = 129;
        }
    } else {
        // we only need to do this init once at block (0,0).
        // Afterward, it remains valid for the whole topmost row.
        unsafe {
            memset(y_dst.offset(-1 - BPS as isize) as *mut c_void, 127, (16 + 4 + 1) as size_t);
            memset(u_dst.offset(-1 - BPS as isize) as *mut c_void, 127, (8 + 1) as size_t);
            memset(v_dst.offset(-1 - BPS as isize) as *mut c_void, 127, (8 + 1) as size_t);
        }
    }

    // Reconstruct one row.
    for mb_x in 0..mb_w {
        let block = unsafe { &*ctx.mb_data.add(mb_x as usize) };

        // Rotate in the left samples from previously decoded block. We move four
        // pixels at a time for alignment reason, and because of in-loop filter.
        if mb_x > 0 {
            unsafe {
                for j in -1..16 {
                    copy_32b(
                        y_dst.offset(j * BPS as isize - 4),
                        y_dst.offset(j * BPS as isize + 12),
                    );
                }
                for j in -1..8 {
                    copy_32b(
                        u_dst.offset(j * BPS as isize - 4),
                        u_dst.offset(j * BPS as isize + 4),
                    );
                    copy_32b(
                        v_dst.offset(j * BPS as isize - 4),
                        v_dst.offset(j * BPS as isize + 4),
                    );
                }
            }
        }

        {
            // bring top samples into the cache
            let top_yuv = unsafe { yuv_t.add(mb_x as usize) };
            let coeffs = block.coeffs.as_ptr();
            let mut bits = block.non_zero_y;

            if mb_y > 0 {
                unsafe {
                    ptr::write_unaligned(
                        y_dst.offset(-(BPS as isize)).cast::<u128>(),
                        ptr::read_unaligned((*top_yuv).y.as_ptr().cast::<u128>()),
                    );
                    ptr::write_unaligned(
                        u_dst.offset(-(BPS as isize)).cast::<u64>(),
                        ptr::read_unaligned((*top_yuv).u.as_ptr().cast::<u64>()),
                    );
                    ptr::write_unaligned(
                        v_dst.offset(-(BPS as isize)).cast::<u64>(),
                        ptr::read_unaligned((*top_yuv).v.as_ptr().cast::<u64>()),
                    );
                }
            }

            // predict and add residuals
            if block.is_i4x4 != 0 {
                // 4x4
                let top_right = unsafe { y_dst.offset(-(BPS as isize) + 16) as *mut u32 };

                if mb_y > 0 {
                    unsafe {
                        if mb_x >= mb_w - 1 {
                            // on rightmost border
                            *top_right = ((*top_yuv).y[15] as u32).wrapping_mul(0x0101_0101u32);
                        } else {
                            *top_right = ptr::read_unaligned((*top_yuv.offset(1)).y.as_ptr().cast::<u32>());
                        }
                    }
                }
                // replicate the top-right pixels below
                unsafe {
                    let tr = *top_right;
                    (*top_right.add(BPS as usize)) = tr;
                    (*top_right.add(2 * BPS as usize)) = tr;
                    (*top_right.add(3 * BPS as usize)) = tr;
                }

                // predict and add residuals for all 4x4 blocks in turn.
                for n in 0..16 {
                    unsafe {
                        let dst = y_dst.add(*K_SCAN.get_unchecked(n));
                        let mode = *block.imodes.get_unchecked(n) as usize;
                        if mode == 0 {
                            // Inline DC4 (most frequent Intra4 mode) without indirect call.
                            let top = dst.offset(-(BPS as isize));
                            let dc = (4
                                + *top.add(0) as u32
                                + *top.add(1) as u32
                                + *top.add(2) as u32
                                + *top.add(3) as u32
                                + *dst.offset(-1 + 0 * BPS as isize) as u32
                                + *dst.offset(-1 + 1 * BPS as isize) as u32
                                + *dst.offset(-1 + 2 * BPS as isize) as u32
                                + *dst.offset(-1 + 3 * BPS as isize) as u32)
                                >> 3;
                            let word = dc.wrapping_mul(0x0101_0101u32);
                            ptr::write_unaligned(dst.add(0 * BPS as usize).cast::<u32>(), word);
                            ptr::write_unaligned(dst.add(1 * BPS as usize).cast::<u32>(), word);
                            ptr::write_unaligned(dst.add(2 * BPS as usize).cast::<u32>(), word);
                            ptr::write_unaligned(dst.add(3 * BPS as usize).cast::<u32>(), word);
                        } else {
                            (*dsp.pred_luma4.get_unchecked(mode)).unwrap_unchecked()(dst);
                        }
                        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                        do_transform_inline(bits, coeffs.add(n * 16), dst);
                        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                        do_transform_inline_neon(bits, coeffs.add(n * 16), dst);
                        #[cfg(not(any(
                            all(target_arch = "x86_64", target_feature = "sse2"),
                            all(target_arch = "aarch64", target_feature = "neon")
                        )))]
                        do_transform(dsp, bits, coeffs.add(n * 16), dst);
                    }
                    bits <<= 2;
                }
            } else {
                // 16x16
                let pred_func = check_mode(mb_x, mb_y, block.imodes[0] as c_int);
                unsafe {
                    (*dsp.pred_luma16.get_unchecked(pred_func as usize)).unwrap_unchecked()(y_dst)
                };
                if bits != 0 {
                    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                    {
                        for n in (0..16).step_by(2) {
                            let pair_bits = bits >> 28;
                            if pair_bits != 0 {
                                unsafe {
                                    let dst = y_dst.add(*K_SCAN.get_unchecked(n));
                                    if pair_bits == 0xf {
                                        crate::dsp::transform_two_inline_sse2(
                                            coeffs.add(n * 16),
                                            dst,
                                        );
                                    } else {
                                        do_transform_inline(bits, coeffs.add(n * 16), dst);
                                        do_transform_inline(
                                            bits << 2,
                                            coeffs.add((n + 1) * 16),
                                            dst.add(4),
                                        );
                                    }
                                }
                            }
                            bits <<= 4;
                        }
                    }
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    for n in 0..16 {
                        unsafe {
                            do_transform_inline_neon(
                                bits,
                                coeffs.add(n * 16),
                                y_dst.add(*K_SCAN.get_unchecked(n)),
                            );
                        }
                        bits <<= 2;
                    }
                    #[cfg(not(any(
                        all(target_arch = "x86_64", target_feature = "sse2"),
                        all(target_arch = "aarch64", target_feature = "neon")
                    )))]
                    for n in 0..16 {
                        unsafe {
                            do_transform(dsp, bits, coeffs.add(n * 16), y_dst.add(K_SCAN[n]));
                        }
                        bits <<= 2;
                    }
                }
            }

            {
                // Chroma
                let bits_uv = block.non_zero_uv;
                let pred_func = check_mode(mb_x, mb_y, block.uvmode as c_int);
                unsafe {
                    let pred = (*dsp.pred_chroma8.get_unchecked(pred_func as usize)).unwrap_unchecked();
                    pred(u_dst);
                    pred(v_dst);
                    do_uv_transform(dsp, bits_uv >> 0, coeffs.add(16 * 16), u_dst);
                    do_uv_transform(dsp, bits_uv >> 8, coeffs.add(20 * 16), v_dst);
                }
            }

            // stash away top samples for next block
            if mb_y < mb_h - 1 {
                unsafe {
                    ptr::write_unaligned(
                        (*top_yuv).y.as_mut_ptr().cast::<u128>(),
                        ptr::read_unaligned(y_dst.offset(15 * BPS as isize).cast::<u128>()),
                    );
                    ptr::write_unaligned(
                        (*top_yuv).u.as_mut_ptr().cast::<u64>(),
                        ptr::read_unaligned(u_dst.offset(7 * BPS as isize).cast::<u64>()),
                    );
                    ptr::write_unaligned(
                        (*top_yuv).v.as_mut_ptr().cast::<u64>(),
                        ptr::read_unaligned(v_dst.offset(7 * BPS as isize).cast::<u64>()),
                    );
                }
            }
        }
        // Transfer reconstructed samples from yuv_b cache to final destination.
        let y_offset = cache_id * 16 * cache_y_stride;
        let uv_offset = cache_id * 8 * cache_uv_stride;
        unsafe {
            let y_out = cache_y.offset((mb_x * 16 + y_offset) as isize);
            let u_out = cache_u.offset((mb_x * 8 + uv_offset) as isize);
            let v_out = cache_v.offset((mb_x * 8 + uv_offset) as isize);
            for j in 0..16 {
                ptr::write_unaligned(
                    y_out.offset((j * cache_y_stride) as isize).cast::<u128>(),
                    ptr::read_unaligned(y_dst.offset((j * BPS as c_int) as isize).cast::<u128>()),
                );
            }
            for j in 0..8 {
                ptr::write_unaligned(
                    u_out.offset((j * cache_uv_stride) as isize).cast::<u64>(),
                    ptr::read_unaligned(u_dst.offset((j * BPS as c_int) as isize).cast::<u64>()),
                );
                ptr::write_unaligned(
                    v_out.offset((j * cache_uv_stride) as isize).cast::<u64>(),
                    ptr::read_unaligned(v_dst.offset((j * BPS as c_int) as isize).cast::<u64>()),
                );
            }
        }
    }
}

//------------------------------------------------------------------------------
// Filtering

/// K_FILTER_EXTRA_ROWS[] = How many extra lines are needed on the MB boundary
/// for caching, given a filtering level.
/// Simple filter:  up to 2 luma samples are read and 1 is written.
/// Complex filter: up to 4 luma samples are read and 3 are written. Same for
///                 U/V, so it's 8 samples total (because of the 2x upsampling).
const K_FILTER_EXTRA_ROWS: [u8; 3] = [0, 2, 8];

/// Applies the loop filter to macroblock `(mb_x, mb_y)` in the worker's cache window.
///
/// # Safety
///
/// - `dec` must satisfy `filter_row`'s preconditions.
/// - `ctx` must reference this row's `VP8ThreadContext` with `ctx.f_info` valid for `mb_x` and
///   the cache slice for `ctx.id` exclusively accessible to this worker.
/// - The selected loop-filter kernels in `dsp` (`simple_*` when `(*dec).filter_type == 1`,
///   otherwise `hfilter*`/`vfilter*`) must be safe to invoke under those buffer preconditions.
unsafe fn do_filter(
    dec: *const VP8Decoder,
    ctx: &VP8ThreadContext,
    dsp: &Vp8DecDsp,
    mb_x: c_int,
    mb_y: c_int,
) {
    unsafe {
        let cache_id = ctx.id;
        let y_bps = (*dec).cache_y_stride;
        let f_info = &*ctx.f_info.add(mb_x as usize);
        let y_dst = (*dec).cache_y.offset((cache_id * 16 * y_bps + mb_x * 16) as isize);
        let ilevel = f_info.f_ilevel as c_int;
        let limit = f_info.f_limit as c_int;
        if limit == 0 {
            return;
        }
        debug_assert!(limit >= 3);
        if (*dec).filter_type == 1 {
            // simple
            if mb_x > 0 {
                (dsp.simple_hfilter16.expect("VP8SimpleHFilter16 function not set"))(
                    y_dst,
                    y_bps,
                    limit + 4,
                );
            }
            if f_info.f_inner != 0 {
                (dsp.simple_hfilter16i.expect("VP8SimpleHFilter16i function not set"))(
                    y_dst, y_bps, limit,
                );
            }
            if mb_y > 0 {
                (dsp.simple_vfilter16.expect("VP8SimpleVFilter16 function not set"))(
                    y_dst,
                    y_bps,
                    limit + 4,
                );
            }
            if f_info.f_inner != 0 {
                (dsp.simple_vfilter16i.expect("VP8SimpleVFilter16i function not set"))(
                    y_dst, y_bps, limit,
                );
            }
        } else {
            // complex
            let uv_bps = (*dec).cache_uv_stride;
            let u_dst = (*dec).cache_u.offset((cache_id * 8 * uv_bps + mb_x * 8) as isize);
            let v_dst = (*dec).cache_v.offset((cache_id * 8 * uv_bps + mb_x * 8) as isize);
            let hev_thresh = f_info.hev_thresh as c_int;
            if mb_x > 0 {
                (dsp.hfilter16.expect("VP8HFilter16 function not set"))(
                    y_dst,
                    y_bps,
                    limit + 4,
                    ilevel,
                    hev_thresh,
                );
                (dsp.hfilter8.expect("VP8HFilter8 function not set"))(
                    u_dst,
                    v_dst,
                    uv_bps,
                    limit + 4,
                    ilevel,
                    hev_thresh,
                );
            }
            if f_info.f_inner != 0 {
                (dsp.hfilter16i.expect("VP8HFilter16i function not set"))(
                    y_dst, y_bps, limit, ilevel, hev_thresh,
                );
                (dsp.hfilter8i.expect("VP8HFilter8i function not set"))(
                    u_dst, v_dst, uv_bps, limit, ilevel, hev_thresh,
                );
            }
            if mb_y > 0 {
                (dsp.vfilter16.expect("VP8VFilter16 function not set"))(
                    y_dst,
                    y_bps,
                    limit + 4,
                    ilevel,
                    hev_thresh,
                );
                (dsp.vfilter8.expect("VP8VFilter8 function not set"))(
                    u_dst,
                    v_dst,
                    uv_bps,
                    limit + 4,
                    ilevel,
                    hev_thresh,
                );
            }
            if f_info.f_inner != 0 {
                (dsp.vfilter16i.expect("VP8VFilter16i function not set"))(
                    y_dst, y_bps, limit, ilevel, hev_thresh,
                );
                (dsp.vfilter8i.expect("VP8VFilter8i function not set"))(
                    u_dst, v_dst, uv_bps, limit, ilevel, hev_thresh,
                );
            }
        }
    }
}

/// Filters the decoded macroblock row (if needed).
///
/// # Safety
///
/// - `dec` must be non-null, aligned, and point to a live `VP8Decoder` whose filter configuration,
///   crop bounds (`tl_mb_x`, `br_mb_x`, `filter_type`), and cache buffers/strides remain valid
///   and immutable for the duration of the call.
/// - `ctx` must reference this row's `VP8ThreadContext` with `ctx.f_info` and the cache slice for
///   `ctx.id` exclusively accessible to this worker.
unsafe fn filter_row(dec: *const VP8Decoder, ctx: &VP8ThreadContext) {
    let mb_y = ctx.mb_y;
    let dsp = vp8_dec_dsp();
    debug_assert!(ctx.filter_row);
    // SAFETY: `dec` is valid per `# Safety` and `tl_mb_x`/`br_mb_x` are immutable during filtering.
    let (tl_mb_x, br_mb_x) = unsafe { ((*dec).tl_mb_x, (*dec).br_mb_x) };
    for mb_x in tl_mb_x..br_mb_x {
        // SAFETY: `dec`, `ctx`, and `dsp` (from `vp8_dec_dsp()`) satisfy `do_filter` preconditions
        // for `mb_x` in `tl_mb_x..br_mb_x`.
        unsafe { do_filter(dec, ctx, dsp, mb_x, mb_y) };
    }
}

//------------------------------------------------------------------------------
// Precompute the filtering strength for each segment and each i4x4/i16x16 mode.

fn precompute_filter_strengths(dec: &mut VP8Decoder) {
    if dec.filter_type > 0 {
        let hdr = &dec.filter_hdr;
        for s in 0..NUM_MB_SEGMENTS {
            // First, compute the initial level
            let base_level = if dec.segment_hdr.use_segment {
                dec.segment_hdr.filter_strength[s as usize] as c_int
                    + if !dec.segment_hdr.absolute_delta { hdr.level } else { 0 }
            } else {
                hdr.level
            };
            for i4x4 in 0..=1 {
                let info = &mut dec.fstrengths[s as usize][i4x4];
                let mut level = base_level;
                if hdr.use_lf_delta {
                    level += hdr.ref_lf_delta[0];
                    if i4x4 != 0 {
                        level += hdr.mode_lf_delta[0];
                    }
                }
                level = level.clamp(0, 63);
                if level > 0 {
                    let mut ilevel = level;
                    if hdr.sharpness > 0 {
                        if hdr.sharpness > 4 {
                            ilevel >>= 2;
                        } else {
                            ilevel >>= 1;
                        }
                        if ilevel > 9 - hdr.sharpness {
                            ilevel = 9 - hdr.sharpness;
                        }
                    }
                    if ilevel < 1 {
                        ilevel = 1;
                    }
                    info.f_ilevel = ilevel as u8;
                    info.f_limit = (2 * level + ilevel) as u8;
                    info.hev_thresh = if level >= 40 {
                        2
                    } else if level >= 15 {
                        1
                    } else {
                        0
                    };
                } else {
                    info.f_limit = 0; // no filtering
                }
                info.f_inner = i4x4 as u8;
            }
        }
    }
}

//------------------------------------------------------------------------------
// Dithering

/// minimal amp that will provide a non-zero dithering effect
const MIN_DITHER_AMP: c_int = 4;
const DITHER_AMP_TAB_SIZE: usize = 12;
const K_QUANT_TO_DITHER_AMP: [u8; DITHER_AMP_TAB_SIZE] = [
    // roughly, it's dqm->uv_mat[1]
    8, 7, 6, 4, 4, 2, 2, 2, 1, 1, 1, 1,
];

/// Initialize dithering post-process if needed.
pub unsafe fn vp8_init_dithering(options: *const WebPDecoderOptions, dec: *mut VP8Decoder) {
    unsafe {
        debug_assert!(!dec.is_null());
        if !options.is_null() {
            let d = (*options).dithering_strength;
            let max_amp = (1 << VP8_RANDOM_DITHER_FIX) - 1;
            let f = if d < 0 {
                0
            } else if d > 100 {
                max_amp
            } else {
                d * max_amp / 100
            };
            if f > 0 {
                let mut all_amp = 0;
                for s in 0..NUM_MB_SEGMENTS {
                    let dqm = &raw mut (*dec).dqm[s as usize];
                    if (*dqm).uv_quant < DITHER_AMP_TAB_SIZE as c_int {
                        let idx = if (*dqm).uv_quant < 0 { 0 } else { (*dqm).uv_quant };
                        (*dqm).dither = (f * K_QUANT_TO_DITHER_AMP[idx as usize] as c_int) >> 3;
                    }
                    all_amp |= (*dqm).dither;
                }
                if all_amp != 0 {
                    // SAFETY: `dec` is non-null, aligned, valid for writes, initialized (zeroed in
                    // `vp8_new`; `VP8Random` is `Copy`), and exclusively accessed before worker
                    // execution. Initializes `dithering_rg` before setting `dither = 1`.
                    (*dec).dithering_rg = VP8Random::new(1.0 as c_float);
                    (*dec).dither = 1;
                }
            }
            // potentially allow alpha dithering
            if !(*dec).alpha_data.is_null()
                && (*dec).alpha_data_size > ALPHA_HEADER_LEN
                && (((*(*dec).alpha_data) >> 4) & 0x03) as c_int == ALPHA_PREPROCESSED_LEVELS
            {
                (*dec).alpha_dithering = (*options).alpha_dithering_strength.clamp(0, 100);
            } else {
                (*dec).alpha_dithering = 0;
            }
        }
    }
}

/// Convert to range: [-2,2] for dither=50, [-4,4] for dither=100
///
/// # Safety
///
/// - `dst` must be non-null and valid for reads and writes of an 8x8 `u8` block with row stride
///   `bps`, disjoint from `rg` and the local `dither` buffer.
/// - `dither_combine` must be safe to invoke with `(dither.as_ptr(), dst, bps)` where `dither` is
///   an initialized 64-byte `[u8; 64]` buffer.
unsafe fn dither_8x8(
    dither_combine: unsafe fn(*const u8, *mut u8, c_int),
    rg: &mut VP8Random,
    dst: *mut u8,
    bps: c_int,
    amp: c_int,
) {
    let mut dither: [u8; 64] = [0; 64];
    for i in 0..8 * 8 {
        dither[i] = rg.bits2(VP8_DITHER_AMP_BITS + 1, amp) as u8;
    }
    // SAFETY: Caller `# Safety` guarantees `dst` (8x8 `u8`s at stride `bps`) and `dither_combine`
    // are safe for the initialized 64-byte `dither` buffer.
    unsafe { dither_combine(dither.as_ptr(), dst, bps) };
}

/// # Safety
/// - `dec` must be a valid, aligned, non-null pointer to an initialized `VP8Decoder`.
/// - `(*dec).thread_ctx`, `(*dec).dithering_rg`, and the cache slice for `(*dec).thread_ctx.id`
///   must be exclusively owned by the calling worker (not concurrently accessed by the main
///   thread).
/// - `(*dec).dithering_rg` must be initialized.
unsafe fn dither_row(dec: *mut VP8Decoder) {
    let dither_combine =
        vp8_dec_dsp().dither_combine8x8.expect("VP8DitherCombine8x8 function not set");
    unsafe {
        debug_assert!((*dec).dither != 0);
        for mb_x in (*dec).tl_mb_x..(*dec).br_mb_x {
            let ctx = &(*dec).thread_ctx;
            let data = &*ctx.mb_data.add(mb_x as usize);
            let cache_id = ctx.id;
            let uv_bps = (*dec).cache_uv_stride;
            if data.dither >= MIN_DITHER_AMP as u8 {
                let u_dst = (*dec).cache_u.offset((cache_id * 8 * uv_bps + mb_x * 8) as isize);
                let v_dst = (*dec).cache_v.offset((cache_id * 8 * uv_bps + mb_x * 8) as isize);
                // SAFETY: `dithering_rg` is initialized and exclusively accessed by this worker.
                let rg = &mut *(&raw mut (*dec).dithering_rg);
                // SAFETY: `dither_combine` comes from `vp8_dec_dsp().dither_combine8x8`, and
                // `u_dst`/`v_dst` point to valid 8x8 `u8` chroma blocks in this worker's cache
                // slice with stride `uv_bps` (disjoint from `rg`).
                dither_8x8(dither_combine, rg, u_dst, uv_bps, data.dither as c_int);
                dither_8x8(dither_combine, rg, v_dst, uv_bps, data.dither as c_int);
            }
        }
    }
}

//------------------------------------------------------------------------------
// This function is called after a row of macroblocks is finished decoding.
// It also takes into account the following restrictions:
//  * In case of in-loop filtering, we must hold off sending some of the bottom pixels as they are
//    yet unfiltered. They will be when the next macroblock row is decoded. Meanwhile, we must
//    preserve them by rotating them in the cache area. This doesn't hold for the very bottom row of
//    the uncropped picture of course.
//  * we must clip the remaining pixels against the cropping area. The VP8Io struct must have the
//    following fields set correctly before calling put():

/// vertical position of a MB
#[inline(always)]
fn macroblock_vpos(mb_y: c_int) -> c_int {
    mb_y * 16
}

/// Finalize and transmit a complete row. Return false in case of user-abort.
///
/// # Safety
/// - `arg1` must be a valid, aligned, non-null pointer to a `VP8Decoder`.
/// - `arg2` must be a valid, aligned, non-null pointer to a `VP8Io` (which may alias
///   `(*dec).thread_ctx.io` in multithreaded mode).
/// - When invoked from a worker thread (`mt_method > 0`), the caller must ensure that
///   `(*dec).thread_ctx`, the cache slice for `thread_ctx.id`, and (when `(*dec).dither != 0`)
///   `(*dec).dithering_rg` are not concurrently accessed by the main thread.
/// - When `(*dec).dither != 0`, `(*dec).dithering_rg` must be initialized.
#[must_use]
unsafe extern "C" fn finish_row(arg1: *mut c_void, arg2: *mut c_void) -> c_int {
    let dec = arg1 as *mut VP8Decoder;
    let io = arg2 as *mut VP8Io;
    let mut ok = 1;
    // SAFETY: `dec` is valid, and `thread_ctx` is exclusively owned by this row's worker.
    let ctx = unsafe { &(*dec).thread_ctx };
    let cache_id = ctx.id;
    let mb_y = ctx.mb_y;
    // SAFETY: `dec` is valid, and `filter_type` is immutable during row processing.
    let extra_y_rows = unsafe { K_FILTER_EXTRA_ROWS[(*dec).filter_type as usize] as c_int };
    // SAFETY: `dec` is valid and `cache_y_stride` is immutable during row processing.
    let ysize = extra_y_rows * unsafe { (*dec).cache_y_stride };
    // SAFETY: `dec` is valid and `cache_uv_stride` is immutable during row processing.
    let uvsize = (extra_y_rows / 2) * unsafe { (*dec).cache_uv_stride };
    // SAFETY: `dec` is valid and `cache_y_stride` is immutable during row processing.
    let y_offset = cache_id * 16 * unsafe { (*dec).cache_y_stride };
    // SAFETY: `dec` is valid and `cache_uv_stride` is immutable during row processing.
    let uv_offset = cache_id * 8 * unsafe { (*dec).cache_uv_stride };
    let is_first_row = mb_y == 0;
    // SAFETY: `dec` is valid and `br_mb_y` is immutable during row processing.
    let is_last_row = mb_y >= unsafe { (*dec).br_mb_y } - 1;
    // SAFETY: `allocate_memory()` pre-pads `cache_y`, `cache_u`, and `cache_v`
    // by `extra_y_rows` rows before index 0, so offsetting by `-ysize`/`-uvsize`
    // and `+y_offset`/`+uv_offset` stays within the allocated cache buffers.
    let (ydst, udst, vdst) = unsafe {
        (
            (*dec).cache_y.offset(-ysize as isize).offset(y_offset as isize),
            (*dec).cache_u.offset(-uvsize as isize).offset(uv_offset as isize),
            (*dec).cache_v.offset(-uvsize as isize).offset(uv_offset as isize),
        )
    };

    // SAFETY: `dec` is valid and `mt_method` is immutable during decoding.
    if unsafe { (*dec).mt_method } == 2 {
        // SAFETY: `dec` is valid, immutable geometry/cache fields are unchanged during row
        // decoding, and `ctx` and its cache slice are exclusively owned by this worker. Passing
        // `dec` as `*const VP8Decoder` avoids creating a whole-struct `&VP8Decoder` while the main
        // thread may concurrently mutate parser fields in MT mode.
        unsafe { reconstruct_row(dec, ctx) };
    }

    if ctx.filter_row {
        // SAFETY: `dec` is valid, immutable filter/cache fields are unchanged during row decoding,
        // and `ctx` and its cache slice are exclusively owned by this worker.
        unsafe { filter_row(dec, ctx) };
    }

    // SAFETY: `dec` is valid and `dither` is immutable during decoding.
    if unsafe { (*dec).dither } != 0 {
        // SAFETY: `dec` is valid, `dithering_rg` is initialized, and `thread_ctx`, `dithering_rg`,
        // and this worker's cache slice are exclusively owned by the calling worker.
        unsafe { dither_row(dec) };
    }

    // SAFETY: `io` is a valid `VP8Io` pointer exclusively used by this row's output.
    if unsafe { (*io).put.is_some() } {
        let mut y_start = macroblock_vpos(mb_y);
        let mut y_end = macroblock_vpos(mb_y + 1);
        if !is_first_row {
            y_start -= extra_y_rows;
            // SAFETY: `io` is valid and `ydst`/`udst`/`vdst` point into the cache buffers.
            unsafe {
                (*io).y = ydst;
                (*io).u = udst;
                (*io).v = vdst;
            }
        } else {
            // SAFETY: `dec` and `io` are valid; `y_offset`/`uv_offset` are within cache bounds.
            unsafe {
                (*io).y = (*dec).cache_y.offset(y_offset as isize);
                (*io).u = (*dec).cache_u.offset(uv_offset as isize);
                (*io).v = (*dec).cache_v.offset(uv_offset as isize);
            }
        }

        if !is_last_row {
            y_end -= extra_y_rows;
        }
        // SAFETY: `io` is a valid `VP8Io` pointer.
        unsafe {
            if y_end > (*io).crop_bottom {
                y_end = (*io).crop_bottom; // make sure we don't overflow on last row.
            }
            // If dec->alpha_data is not NULL, we have some alpha plane present.
            (*io).a = ptr::null();
        }
        // SAFETY: `dec` is valid and `alpha_data` is immutable during row processing.
        if !unsafe { (*dec).alpha_data }.is_null() && y_start < y_end {
            // SAFETY: `dec` and `io` are valid; `alpha_data` is non-null (checked above),
            // `y_start >= 0`, and `y_start + (y_end - y_start) <= (*io).crop_bottom` (clamped
            // above), satisfying `vp8_decompress_alpha_rows` and `vp8_set_error` preconditions.
            unsafe {
                (*io).a = vp8_decompress_alpha_rows(dec, io, y_start, y_end - y_start);
                if (*io).a.is_null() {
                    return vp8_set_error(
                        dec,
                        VP8StatusCode::Vp8StatusBitstreamError,
                        c"Could not decode alpha data.".as_ptr(),
                    );
                }
            }
        }

        // SAFETY: `dec` and `io` are valid and exclusively accessed by this row's output.
        // When `y_start < y_end` after advancing `y_start` to `crop_top`, `delta_y` is strictly
        // less than the original `y_end - y_start`, keeping `io.y/u/v/a` within cache and alpha
        // window bounds.
        unsafe {
            if y_start < (*io).crop_top {
                let delta_y = (*io).crop_top - y_start;
                y_start = (*io).crop_top;
                debug_assert!((delta_y & 1) == 0);
                if y_start < y_end {
                    (*io).y = (*io).y.offset(((*dec).cache_y_stride * delta_y) as isize);
                    (*io).u = (*io).u.offset(((*dec).cache_uv_stride * (delta_y >> 1)) as isize);
                    (*io).v = (*io).v.offset(((*dec).cache_uv_stride * (delta_y >> 1)) as isize);
                    if !(*io).a.is_null() {
                        (*io).a = (*io).a.offset(((*io).width as isize) * (delta_y as isize));
                    }
                }
            }
        }

        if y_start < y_end {
            // SAFETY: `io` is valid and `y_start < y_end` guarantees `io.y/u/v/a` point within
            // the current row's valid buffer; `0 <= crop_left <= width` keeps the horizontal
            // `offset`s in bounds, and all `VP8Io` fields are initialized for the `put` hook.
            unsafe {
                (*io).y = (*io).y.offset((*io).crop_left as isize);
                (*io).u = (*io).u.offset(((*io).crop_left >> 1) as isize);
                (*io).v = (*io).v.offset(((*io).crop_left >> 1) as isize);
                if !(*io).a.is_null() {
                    (*io).a = (*io).a.offset((*io).crop_left as isize);
                }
                (*io).mb_y = y_start - (*io).crop_top;
                (*io).mb_w = (*io).crop_right - (*io).crop_left;
                (*io).mb_h = y_end - y_start;
                ok = ((*io).put.expect("Put hook is not set"))(io);
            }
        }
    }

    // rotate top samples if needed
    // SAFETY: `dec` is valid and `num_caches` is immutable during decoding.
    if cache_id + 1 == unsafe { (*dec).num_caches } {
        if !is_last_row {
            // SAFETY: `dec` is valid, and when `cache_id + 1 == num_caches`, `allocate_memory()`
            // guarantees non-overlapping `ysize`/`uvsize` regions at `-ysize` and `ydst + 16 *
            // stride`.
            unsafe {
                memcpy(
                    (*dec).cache_y.offset(-ysize as isize) as *mut c_void,
                    ydst.offset((16 * (*dec).cache_y_stride) as isize) as *const c_void,
                    ysize as usize,
                );
                memcpy(
                    (*dec).cache_u.offset(-uvsize as isize) as *mut c_void,
                    udst.offset((8 * (*dec).cache_uv_stride) as isize) as *const c_void,
                    uvsize as usize,
                );
                memcpy(
                    (*dec).cache_v.offset(-uvsize as isize) as *mut c_void,
                    vdst.offset((8 * (*dec).cache_uv_stride) as isize) as *const c_void,
                    uvsize as usize,
                );
            }
        }
    }

    ok
}

//------------------------------------------------------------------------------

/// Process the last decoded row (filtering + output).
pub unsafe fn vp8_process_row(dec: *mut VP8Decoder, io: *mut VP8Io) -> c_int {
    unsafe {
        let mut ok = 1;
        let ctx = &raw mut (*dec).thread_ctx;
        let filter_row = (*dec).filter_type > 0
            && (*dec).mb_y >= (*dec).tl_mb_y
            && (*dec).mb_y <= (*dec).br_mb_y;
        if (*dec).mt_method == 0 {
            // ctx->id and ctx->f_info are already set
            (*ctx).mb_y = (*dec).mb_y;
            (*ctx).filter_row = filter_row;
            reconstruct_row(dec, &*ctx);
            ok = finish_row(dec as *mut c_void, io as *mut c_void);
        } else {
            let worker = &raw mut (*dec).worker;
            // Finish previous job *before* updating context
            // TODO: b/425837989 - This can be a bug. Sync can return any number, not just 0 or 1.
            ok &= ((*WebPGetWorkerInterface()).sync.expect("sync hook is not set"))(worker);
            debug_assert!((*worker).status == WebPWorkerStatus::Ok);
            if ok != 0 {
                // spawn a new deblocking/output job
                (*ctx).io = (*io).clone();
                (*ctx).id = (*dec).cache_id;
                (*ctx).mb_y = (*dec).mb_y;
                (*ctx).filter_row = filter_row;
                if (*dec).mt_method == 2 {
                    // swap macroblock data
                    let tmp = (*ctx).mb_data;
                    (*ctx).mb_data = (*dec).mb_data;
                    (*dec).mb_data = tmp;
                } else {
                    // perform reconstruction directly in main thread
                    reconstruct_row(dec, &*ctx);
                }
                if filter_row {
                    // swap filter info
                    let tmp = (*ctx).f_info;
                    (*ctx).f_info = (*dec).f_info;
                    (*dec).f_info = tmp;
                }
                // (reconstruct)+filter in parallel
                ((*WebPGetWorkerInterface()).launch.expect("launch hook is not set"))(worker);
                (*dec).cache_id += 1;
                if (*dec).cache_id == (*dec).num_caches {
                    (*dec).cache_id = 0;
                }
            }
        }
        ok
    }
}

//------------------------------------------------------------------------------
// Finish setting up the decoding parameter once user's setup() is called.

/// Call io->setup() and finish setting up scan parameters.
/// After this call returns, one must always call vp8_exit_critical() with the
/// same parameters. Both functions should be used in pair. Returns VP8_STATUS_OK
/// if ok, otherwise sets and returns the error status on *dec.
pub unsafe fn vp8_enter_critical(dec: *mut VP8Decoder, io: *mut VP8Io) -> VP8StatusCode {
    unsafe {
        // Call setup() first. This may trigger additional decoding features on 'io'.
        // Note: Afterward, we must call teardown() no matter what.
        // A more precise reason is reported in WebPDecParams::status.
        if (*io).setup.is_some_and(|f| f(io) == 0) {
            vp8_set_error(
                dec,
                VP8StatusCode::Vp8StatusInvalidParam,
                c"Frame setup failed".as_ptr(),
            );
            return (*dec).status;
        }

        // Disable filtering per user request
        if (*io).bypass_filtering != 0 {
            (*dec).filter_type = 0;
        }

        // Define the area where we can skip in-loop filtering, in case of cropping.
        //
        // 'Simple' filter reads two luma samples outside of the macroblock
        // and filters one. It doesn't filter the chroma samples. Hence, we can
        // avoid doing the in-loop filtering before crop_top/crop_left position.
        // For the 'Complex' filter, 3 samples are read and up to 3 are filtered.
        // Means: there's a dependency chain that goes all the way up to the
        // top-left corner of the picture (MB #0). We must filter all the previous
        // macroblocks.
        {
            let extra_pixels = K_FILTER_EXTRA_ROWS[(*dec).filter_type as usize] as c_int;
            if (*dec).filter_type == 2 {
                // For complex filter, we need to preserve the dependency chain.
                (*dec).tl_mb_x = 0;
                (*dec).tl_mb_y = 0;
            } else {
                // For simple filter, we can filter only the cropped region.
                // We include 'extra_pixels' on the other side of the boundary, since
                // vertical or horizontal filtering of the previous macroblock can
                // modify some abutting pixels.
                (*dec).tl_mb_x = ((*io).crop_left - extra_pixels) >> 4;
                (*dec).tl_mb_y = ((*io).crop_top - extra_pixels) >> 4;
                if (*dec).tl_mb_x < 0 {
                    (*dec).tl_mb_x = 0;
                }
                if (*dec).tl_mb_y < 0 {
                    (*dec).tl_mb_y = 0;
                }
            }
            // We need some 'extra' pixels on the right/bottom.
            (*dec).br_mb_y = ((*io).crop_bottom + 15 + extra_pixels) >> 4;
            (*dec).br_mb_x = ((*io).crop_right + 15 + extra_pixels) >> 4;
            if (*dec).br_mb_x > (*dec).mb_w {
                (*dec).br_mb_x = (*dec).mb_w;
            }
            if (*dec).br_mb_y > (*dec).mb_h {
                (*dec).br_mb_y = (*dec).mb_h;
            }
        }
        precompute_filter_strengths(&mut (*dec));
        return VP8StatusCode::Vp8StatusOk;
    }
}

/// Must always be called in pair with vp8_enter_critical().
/// Returns false in case of error.
#[must_use]
pub unsafe fn vp8_exit_critical(dec: *mut VP8Decoder, io: *mut VP8Io) -> c_int {
    unsafe {
        let ok = if unsafe { (*dec).mt_method } > 0 {
            let ok = unsafe {
                ((*WebPGetWorkerInterface()).sync.expect("sync hook is not set"))(
                    &raw mut (*dec).worker,
                )
            };
            if ok == 0 {
                vp8_set_error(dec, VP8StatusCode::Vp8StatusUserAbort, c"Output aborted.".as_ptr());
            }
            ok
        } else {
            1
        };

        if unsafe { (*io).teardown }.is_some() {
            (unsafe { (*io).teardown }.expect("Teardown hook is not set"))(io);
        }

        ok
    }
}

//------------------------------------------------------------------------------
// For multi-threaded decoding we need to use 3 rows of 16 pixels as delay line.
//
// Reason is: the deblocking filter cannot deblock the bottom horizontal edges
// immediately, and needs to wait for first few rows of the next macroblock to
// be decoded. Hence, deblocking is lagging behind by 4 or 8 pixels (depending
// on strength).
// With two threads, the vertical positions of the rows being decoded are:
// Decode:  [ 0..15][16..31][32..47][48..63][64..79][...
// Deblock:         [ 0..11][12..27][28..43][44..59][...
// If we use two threads and two caches of 16 pixels, the sequence would be:
// Decode:  [ 0..15][16..31][ 0..15!!][16..31][ 0..15][...
// Deblock:         [ 0..11][12..27!!][-4..11][12..27][...
// The problem occurs during row [12..15!!] that both the decoding and
// deblocking threads are writing simultaneously.
// With 3 cache lines, one get a safe write pattern:
// Decode:  [ 0..15][16..31][32..47][ 0..15][16..31][32..47][0..
// Deblock:         [ 0..11][12..27][28..43][-4..11][12..27][28...
// Note that multi-threaded output _without_ deblocking can make use of two
// cache lines of 16 pixels only, since there's no lagging behind. The decoding
// and output process have non-concurrent writing:
// Decode:  [ 0..15][16..31][ 0..15][16..31][...
// io->put:         [ 0..15][16..31][ 0..15][...

const MT_CACHE_LINES: c_int = 3;
const ST_CACHE_LINES: c_int = 1; // 1 cache row only for single-threaded case

/// Initialize multi/single-thread worker
#[must_use]
fn init_thread_context(dec: &mut VP8Decoder) -> c_int {
    dec.cache_id = 0;
    if dec.mt_method > 0 {
        if unsafe {
            ((*WebPGetWorkerInterface()).reset.expect("reset hook is not set"))(&mut dec.worker)
        } == 0
        {
            return unsafe {
                vp8_set_error(
                    dec,
                    VP8StatusCode::Vp8StatusOutOfMemory,
                    c"thread initialization failed.".as_ptr(),
                )
            };
        }
        dec.worker.data1 = dec as *const _ as *mut c_void;
        dec.worker.data2 = (&dec.thread_ctx.io) as *const _ as *mut c_void;
        dec.worker.hook = Some(finish_row);
        dec.num_caches = if dec.filter_type > 0 { MT_CACHE_LINES } else { MT_CACHE_LINES - 1 };
    } else {
        dec.num_caches = ST_CACHE_LINES;
    }
    1
}

/// Return the multi-threading method to use (0=off), depending
/// on options and bitstream size. Only for lossy decoding.
///
/// # Safety
///
/// For the duration of the call:
/// - If `options` is non-null, it must be aligned, point to an initialized
///   `WebPDecoderOptions` valid for reads, and undergo no concurrent mutation.
/// - If `headers` is non-null, it must be aligned, point to an initialized
///   `WebPHeaderStructure` valid for reads, and undergo no concurrent mutation.
pub unsafe fn vp8_get_thread_method(
    options: *const WebPDecoderOptions,
    headers: *const WebPHeaderStructure<'_>,
    width: c_int,
    _height: c_int,
) -> c_int {
    // SAFETY: Short-circuit evaluation ensures `options` is non-null; by `# Safety`,
    // it is aligned, initialized, readable, and not concurrently mutated.
    if options.is_null() || unsafe { (*options).use_threads } == 0 {
        return 0;
    }
    // SAFETY: Short-circuit evaluation ensures `headers` is non-null; by `# Safety`,
    // it is aligned, initialized, readable, and not concurrently mutated.
    debug_assert!(headers.is_null() || !unsafe { (*headers).is_lossless });
    #[cfg(feature = "webp_use_thread")]
    if width >= MIN_WIDTH_FOR_THREADS as c_int {
        return 2;
    }
    return 0;
}

//------------------------------------------------------------------------------
// Memory setup

#[must_use]
fn allocate_memory(dec: &mut VP8Decoder, io: &VP8Io) -> c_int {
    let num_caches = dec.num_caches;
    let mb_w = dec.mb_w;
    // Note: we use 'size_t' when there's no overflow risk, uint64_t otherwise.
    let intra_pred_mode_size = (4 * mb_w) as usize;
    let top_size = size_of::<VP8TopSamples>() * mb_w as usize;
    let mb_info_size = (mb_w + 1) as usize * size_of::<VP8MB>();
    let f_info_size = if dec.filter_type > 0 {
        mb_w as usize * (if dec.mt_method > 0 { 2 } else { 1 }) * size_of::<VP8FInfo>()
    } else {
        0
    };
    let yuv_size = YUV_SIZE as usize;
    let mb_data_size =
        (if dec.mt_method == 2 { 2 } else { 1 }) * mb_w as usize * size_of::<VP8MBData>();
    let cache_y_stride = 16 * mb_w;
    let cache_height =
        (16 * num_caches + K_FILTER_EXTRA_ROWS[dec.filter_type as usize] as c_int) * 3 / 2;
    let cache_size = cache_y_stride as usize * cache_height as usize;
    // alpha_size is the only one that may scale with height.
    let alpha_size =
        dec.pic_hdr.width as u64 * unsafe { webp_get_alpha_window_rows(dec, io) } as u64;
    let needed = intra_pred_mode_size as u64
        + top_size as u64
        + mb_info_size as u64
        + f_info_size as u64
        + yuv_size as u64
        + mb_data_size as u64
        + cache_size as u64
        + alpha_size
        + WEBP_ALIGN_CST as u64;

    if !check_size_overflow(needed) {
        return unsafe {
            vp8_set_error(
                dec,
                VP8StatusCode::Vp8StatusOutOfMemory,
                c"frame memory size overflow.".as_ptr(),
            )
        };
    }
    if needed > dec.mem_size as u64 {
        WebPSafeFree(dec.mem);
        dec.mem_size = 0;
        dec.mem = WebPSafeMalloc(needed, size_of::<u8>());
        if dec.mem.is_null() {
            return unsafe {
                vp8_set_error(
                    dec,
                    VP8StatusCode::Vp8StatusOutOfMemory,
                    c"no memory during frame initialization.".as_ptr(),
                )
            };
        }
        // down-cast is ok, thanks to WebPSafeMalloc() above.
        dec.mem_size = needed as size_t;
    }

    let mut mem = dec.mem as *mut u8;
    unsafe {
        dec.intra_t = mem;
        mem = mem.add(intra_pred_mode_size);

        dec.yuv_t = mem as *mut VP8TopSamples;
        mem = mem.add(top_size);

        dec.mb_info = (mem as *mut VP8MB).add(1);
        mem = mem.add(mb_info_size);

        dec.f_info = if f_info_size > 0 { mem as *mut VP8FInfo } else { ptr::null_mut() };
        mem = mem.add(f_info_size);
        dec.thread_ctx.id = 0;
        dec.thread_ctx.f_info = dec.f_info;
        if dec.filter_type > 0 && dec.mt_method > 0 {
            // secondary cache line. The deblocking process need to make use of the
            // filtering strength from previous macroblock row, while the new ones
            // are being decoded in parallel. We'll just swap the pointers.
            dec.thread_ctx.f_info = dec.thread_ctx.f_info.add(mb_w as usize);
        }

        mem = webp_align(mem);
        debug_assert!((yuv_size & WEBP_ALIGN_CST) == 0);
        dec.yuv_b = mem;
        mem = mem.add(yuv_size);

        dec.mb_data = mem as *mut VP8MBData;
        dec.thread_ctx.mb_data = mem as *mut VP8MBData;
        if dec.mt_method == 2 {
            dec.thread_ctx.mb_data = dec.thread_ctx.mb_data.add(mb_w as usize);
        }
        mem = mem.add(mb_data_size);

        dec.cache_y_stride = cache_y_stride;
        dec.cache_uv_stride = 8 * mb_w;
        {
            let extra_rows = K_FILTER_EXTRA_ROWS[dec.filter_type as usize] as c_int;
            let extra_y = extra_rows * dec.cache_y_stride;
            let extra_uv = (extra_rows / 2) * dec.cache_uv_stride;
            dec.cache_y = mem.add(extra_y as usize);
            dec.cache_u =
                dec.cache_y.add((16 * num_caches * dec.cache_y_stride + extra_uv) as usize);
            dec.cache_v =
                dec.cache_u.add((8 * num_caches * dec.cache_uv_stride + extra_uv) as usize);
            dec.cache_id = 0;
        }
        mem = mem.add(cache_size);

        // alpha plane
        dec.alpha_plane = if alpha_size > 0 { mem } else { ptr::null_mut() };
        mem = mem.add(alpha_size as usize);
        debug_assert!(mem <= (dec.mem as *mut u8).add(dec.mem_size));

        // note: left/top-info is initialized once for all.
        memset(dec.mb_info.offset(-1) as *mut c_void, 0, mb_info_size);
        vp8_init_scanline(dec); // initialize left too.

        // initialize top
        memset(dec.intra_t as *mut c_void, B_DC_PRED as c_int, intra_pred_mode_size);
    }

    1
}

fn init_io(dec: &mut VP8Decoder, io: &mut VP8Io) {
    // prepare 'io'
    io.mb_y = 0;
    io.y = dec.cache_y;
    io.u = dec.cache_u;
    io.v = dec.cache_v;
    io.y_stride = dec.cache_y_stride;
    io.uv_stride = dec.cache_uv_stride;
    io.a = ptr::null_mut();
}

pub unsafe fn vp8_init_frame(dec: *mut VP8Decoder, io: *mut VP8Io) -> c_int {
    unsafe {
        // call first. Sets dec->num_caches.
        if init_thread_context(&mut *dec) == 0 {
            return 0;
        }
        if allocate_memory(&mut *dec, &*io) == 0 {
            return 0;
        }
        init_io(&mut *dec, &mut *io);
        VP8DspInit(); // Init critical function pointers and look-up tables.
        1
    }
}

//------------------------------------------------------------------------------

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use crate::dec::common_dec::B_DC_PRED;
    use crate::dec::common_dec::NUM_MB_SEGMENTS;
    use crate::dec::vp8_dec::VP8Io;
    use crate::dec::vp8i_dec::{VP8Decoder, VP8MBData};
    use crate::dec::webpi_dec::WebPHeaderStructure;
    use crate::dec::{
        vp8_delete, vp8_enter_critical, vp8_exit_critical, vp8_get_thread_method,
        vp8_init_dithering, vp8_init_frame, vp8_new, vp8_process_row,
    };
    use crate::webp::decode::{VP8StatusCode, WebPDecoderOptions};
    use crate::webp::format_constants::{ALPHA_HEADER_LEN, ALPHA_PREPROCESSED_LEVELS};
    use googletest::prelude::*;
    use libc::{c_int, c_void};
    use std::mem::MaybeUninit;
    use std::ptr;


    extern "C" fn return_zero(_: *mut VP8Io) -> c_int {
        0
    }
    extern "C" fn return_one(_: *mut VP8Io) -> c_int {
        1
    }

    #[gtest]
    fn test_vp8_get_thread_method() -> Result<()> {
        let mut options = MaybeUninit::<WebPDecoderOptions>::zeroed();
        let mut options = unsafe { options.assume_init() };
        let headers = WebPHeaderStructure::default();

        // options is NULL
        verify_eq!(unsafe { vp8_get_thread_method(ptr::null(), &headers, 0, 0) }, 0)?;

        // options->use_threads = 0
        options.use_threads = 0;
        verify_eq!(unsafe { vp8_get_thread_method(&options, &headers, 0, 0) }, 0)?;
        verify_eq!(unsafe { vp8_get_thread_method(&options, &headers, 1024, 1024) }, 0)?;

        // options->use_threads = 1
        options.use_threads = 1;
        verify_eq!(unsafe { vp8_get_thread_method(&options, &headers, 0, 0) }, 0)?;
        verify_eq!(unsafe { vp8_get_thread_method(&options, &headers, 511, 511) }, 0)?;
        if cfg!(feature = "webp_use_thread") {
            verify_eq!(unsafe { vp8_get_thread_method(&options, &headers, 512, 512) }, 2)?;
            verify_eq!(unsafe { vp8_get_thread_method(&options, &headers, 1024, 1024) }, 2)?;
        } else {
            verify_eq!(unsafe { vp8_get_thread_method(&options, &headers, 512, 512) }, 0)?;
            verify_eq!(unsafe { vp8_get_thread_method(&options, &headers, 1024, 1024) }, 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_init_dithering() -> Result<()> {
        let mut dec_opt = MaybeUninit::<VP8Decoder>::zeroed();
        let mut dec = unsafe { dec_opt.assume_init() };
        let mut options_opt = MaybeUninit::<WebPDecoderOptions>::zeroed();
        let mut options = unsafe { options_opt.assume_init() };

        // options = NULL
        dec.dither = 0;
        dec.alpha_dithering = 0;
        unsafe { vp8_init_dithering(ptr::null(), &mut dec) };
        verify_eq!(dec.dither, 0)?;
        verify_eq!(dec.alpha_dithering, 0)?;

        // options != NULL, alpha_data is NULL -> alpha_dithering = 0
        options.dithering_strength = 0;
        options.alpha_dithering_strength = 50;
        dec.dither = 0;
        dec.alpha_dithering = 0;
        unsafe { vp8_init_dithering(&options, &mut dec) };
        verify_eq!(dec.dither, 0)?;
        verify_eq!(dec.alpha_dithering, 0)?;

        // With valid alpha_data and ALPHA_PREPROCESSED_LEVELS
        let alpha_buf: [u8; 2] = [(ALPHA_PREPROCESSED_LEVELS as u8) << 4, 0];
        dec.alpha_data = alpha_buf.as_ptr();
        dec.alpha_data_size = ALPHA_HEADER_LEN + 1;
        unsafe { vp8_init_dithering(&options, &mut dec) };
        verify_eq!(dec.dither, 0)?;
        verify_eq!(dec.alpha_dithering, 50)?;

        options.dithering_strength = 100;
        options.alpha_dithering_strength = -10;
        dec.dither = 0;
        dec.alpha_dithering = 0;
        for i in 0..NUM_MB_SEGMENTS as usize {
            dec.dqm[i].uv_quant = 0;
        }
        unsafe { vp8_init_dithering(&options, &mut dec) };
        verify_eq!(dec.dither, 1)?;
        verify_eq!(dec.alpha_dithering, 0)?;

        options.dithering_strength = 100;
        options.alpha_dithering_strength = 110;
        dec.dither = 0;
        dec.alpha_dithering = 0;
        for i in 0..NUM_MB_SEGMENTS as usize {
            dec.dqm[i].uv_quant = 0;
        }
        unsafe { vp8_init_dithering(&options, &mut dec) };
        verify_eq!(dec.dither, 1)?;
        verify_eq!(dec.alpha_dithering, 100)?;

        // dithering_strength=100, check dqm[i].dither values
        options.dithering_strength = 100;
        options.alpha_dithering_strength = 50;
        dec.dither = 0;
        dec.alpha_dithering = 0;
        let k_quant_to_dither_amp = [8, 7, 6, 4, 4, 2, 2, 2, 1, 1, 1, 1];
        for i in 0..NUM_MB_SEGMENTS as usize {
            dec.dqm[i].uv_quant = i as c_int;
            dec.dqm[i].dither = 0;
        }
        unsafe { vp8_init_dithering(&options, &mut dec) };
        verify_eq!(dec.dither, 1)?;
        verify_eq!(dec.alpha_dithering, 50)?;
        let f = 255;
        for i in 0..NUM_MB_SEGMENTS as usize {
            let expected_dither = (f * k_quant_to_dither_amp[i]) >> 3;
            verify_eq!(dec.dqm[i].dither, expected_dither)?;
        }

        Ok(())
    }

    #[gtest]
    fn test_vp8_enter_critical() -> Result<()> {
        let mut dec_opt = MaybeUninit::<VP8Decoder>::zeroed();
        let mut dec = unsafe { dec_opt.assume_init() };
        let mut io_opt = MaybeUninit::<VP8Io>::zeroed();
        let mut io = unsafe { io_opt.assume_init() };

        // test io->setup() failure
        io.setup = Some(return_zero);
        dec.status = VP8StatusCode::Vp8StatusOk;
        let status = unsafe { vp8_enter_critical(&mut dec, &mut io) };
        verify_eq!(status, VP8StatusCode::Vp8StatusInvalidParam)?;
        verify_eq!(dec.status, VP8StatusCode::Vp8StatusInvalidParam)?;

        // test io->setup() success
        io.setup = Some(return_one);
        dec.status = VP8StatusCode::Vp8StatusOk;
        let status = unsafe { vp8_enter_critical(&mut dec, &mut io) };
        verify_eq!(status, VP8StatusCode::Vp8StatusOk)?;

        // test bypass_filtering
        io.setup = Some(return_one);
        io.bypass_filtering = 1;
        dec.filter_type = 1;
        dec.status = VP8StatusCode::Vp8StatusOk;
        let status = unsafe { vp8_enter_critical(&mut dec, &mut io) };
        verify_eq!(status, VP8StatusCode::Vp8StatusOk)?;
        verify_eq!(dec.filter_type, 0)?;

        // test filter_type=2
        io.setup = Some(return_one);
        io.bypass_filtering = 0;
        dec.filter_type = 2;
        dec.mb_w = 100;
        dec.mb_h = 100;
        io.crop_left = 0;
        io.crop_top = 0;
        io.crop_right = 1600;
        io.crop_bottom = 1600;
        dec.status = VP8StatusCode::Vp8StatusOk;
        let status = unsafe { vp8_enter_critical(&mut dec, &mut io) };
        verify_eq!(status, VP8StatusCode::Vp8StatusOk)?;
        verify_eq!(dec.tl_mb_x, 0)?;
        verify_eq!(dec.tl_mb_y, 0)?;
        verify_eq!(dec.br_mb_x, 100)?;
        verify_eq!(dec.br_mb_y, 100)?;

        // test filter_type=1
        io.setup = Some(return_one);
        io.bypass_filtering = 0;
        dec.filter_type = 1;
        dec.mb_w = 100;
        dec.mb_h = 100;
        io.crop_left = 16;
        io.crop_top = 32;
        io.crop_right = 160;
        io.crop_bottom = 320;
        dec.status = VP8StatusCode::Vp8StatusOk;
        let status = unsafe { vp8_enter_critical(&mut dec, &mut io) };
        verify_eq!(status, VP8StatusCode::Vp8StatusOk)?;
        verify_eq!(dec.tl_mb_x, (16 - 2) >> 4)?;
        verify_eq!(dec.tl_mb_y, (32 - 2) >> 4)?;
        verify_eq!(dec.br_mb_x, (160 + 15 + 2) >> 4)?;
        verify_eq!(dec.br_mb_y, (320 + 15 + 2) >> 4)?;

        Ok(())
    }

    #[gtest]
    fn test_vp8_enter_critical_precompute_filter_strengths() -> Result<()> {
        let mut dec_opt = MaybeUninit::<VP8Decoder>::zeroed();
        let mut dec = unsafe { dec_opt.assume_init() };
        let mut io_opt = MaybeUninit::<VP8Io>::zeroed();
        let mut io = unsafe { io_opt.assume_init() };

        io.setup = Some(return_one);
        dec.filter_type = 1;
        dec.mb_w = 1;
        dec.mb_h = 1;
        io.crop_right = 1;
        io.crop_bottom = 1;

        dec.segment_hdr.use_segment = true;
        dec.segment_hdr.absolute_delta = true;
        dec.segment_hdr.filter_strength[0] = 20;

        dec.filter_hdr.use_lf_delta = true;
        dec.filter_hdr.ref_lf_delta[0] = 1;
        dec.filter_hdr.mode_lf_delta[0] = 1;

        dec.filter_hdr.sharpness = 5;

        dec.status = VP8StatusCode::Vp8StatusOk;
        let status = unsafe { vp8_enter_critical(&mut dec, &mut io) };
        verify_eq!(status, VP8StatusCode::Vp8StatusOk)?;

        // level for i4x4=0:
        // base_level = 20
        // level = base_level + hdr->ref_lf_delta[0] = 20 + 1 = 21
        // sharpness=5 -> ilevel=4
        verify_eq!(dec.fstrengths[0][0].f_limit, 46)?;
        verify_eq!(dec.fstrengths[0][0].f_ilevel, 4)?;
        verify_eq!(dec.fstrengths[0][0].hev_thresh, 1)?;
        verify_eq!(dec.fstrengths[0][0].f_inner, 0)?;

        // level for i4x4=1:
        // base_level = 20
        // level = base_level + hdr->ref_lf_delta[0] + hdr->mode_lf_delta[0] = 20 + 1 + 1 = 22
        // sharpness=5 -> ilevel=4
        verify_eq!(dec.fstrengths[0][1].f_limit, 48)?;
        verify_eq!(dec.fstrengths[0][1].f_ilevel, 4)?;
        verify_eq!(dec.fstrengths[0][1].hev_thresh, 1)?;
        verify_eq!(dec.fstrengths[0][1].f_inner, 1)?;

        Ok(())
    }

    #[gtest]
    fn test_vp8_enter_critical_precompute_filter_strengths_more() -> Result<()> {
        let mut dec_opt = MaybeUninit::<VP8Decoder>::zeroed();
        let mut dec = unsafe { dec_opt.assume_init() };
        let mut io_opt = MaybeUninit::<VP8Io>::zeroed();
        let mut io = unsafe { io_opt.assume_init() };

        io.setup = Some(return_one);
        dec.filter_type = 1;
        dec.mb_w = 1;
        dec.mb_h = 1;
        io.crop_right = 1;
        io.crop_bottom = 1;

        dec.segment_hdr.use_segment = true;
        dec.segment_hdr.absolute_delta = false;
        dec.segment_hdr.filter_strength[0] = 20;
        dec.filter_hdr.level = 5;

        dec.filter_hdr.use_lf_delta = true;
        dec.filter_hdr.ref_lf_delta[0] = 1;
        dec.filter_hdr.mode_lf_delta[0] = 1;

        dec.filter_hdr.sharpness = 3;

        dec.status = VP8StatusCode::Vp8StatusOk;
        let status = unsafe { vp8_enter_critical(&mut dec, &mut io) };
        verify_eq!(status, VP8StatusCode::Vp8StatusOk)?;

        // for i4x4=0:
        // base_level = 20 + 5 = 25
        // level = 25 + 1 = 26
        // sharpness=3 -> ilevel >>= 1 -> 26>>1=13. 9-3=6. ilevel > 6, so ilevel=6.
        // f_limit = 2 * 26 + 6 = 58
        // f_ilevel = 6
        // hev_thresh = 1
        verify_eq!(dec.fstrengths[0][0].f_limit, 58)?;
        verify_eq!(dec.fstrengths[0][0].f_ilevel, 6)?;
        verify_eq!(dec.fstrengths[0][0].hev_thresh, 1)?;
        verify_eq!(dec.fstrengths[0][0].f_inner, 0)?;

        // for i4x4=1:
        // base_level = 25
        // level = 25 + 1 + 1 = 27
        // sharpness=3 -> ilevel >>= 1 -> 27>>1=13. 9-3=6. ilevel > 6, so ilevel=6.
        // f_limit = 2 * 27 + 6 = 60
        // f_ilevel = 6
        // hev_thresh = 1
        verify_eq!(dec.fstrengths[0][1].f_limit, 60)?;
        verify_eq!(dec.fstrengths[0][1].f_ilevel, 6)?;
        verify_eq!(dec.fstrengths[0][1].hev_thresh, 1)?;
        verify_eq!(dec.fstrengths[0][1].f_inner, 1)?;

        Ok(())
    }

    #[gtest]
    fn test_vp8_exit_critical() -> Result<()> {
        unsafe extern "C" fn teardown_hook_check(io: *const VP8Io) {
            let called = unsafe { (*io).opaque as *mut bool };
            unsafe {
                *called = true;
            }
        }

        let mut dec_opt = MaybeUninit::<VP8Decoder>::zeroed();
        let mut dec = unsafe { dec_opt.assume_init() };
        let mut called = false;

        // mt_method = 0, teardown = NULL
        let mut io_opt = MaybeUninit::<VP8Io>::zeroed();
        let mut io = unsafe { io_opt.assume_init() };
        io.opaque = &mut called as *mut bool as *mut c_void;
        dec.mt_method = 0;
        called = false;
        verify_eq!(unsafe { vp8_exit_critical(&mut dec, &mut io) }, 1)?;
        verify_false!(called)?;

        // mt_method = 0, teardown != NULL
        let mut io_opt = MaybeUninit::<VP8Io>::zeroed();
        let mut io = unsafe { io_opt.assume_init() };
        io.opaque = &mut called as *mut bool as *mut c_void;
        io.teardown = Some(teardown_hook_check);
        dec.mt_method = 0;
        called = false;
        verify_eq!(unsafe { vp8_exit_critical(&mut dec, &mut io) }, 1)?;
        verify_true!(called)?;

        // mt_method = 1, teardown = NULL
        let mut io_opt = MaybeUninit::<VP8Io>::zeroed();
        let mut io = unsafe { io_opt.assume_init() };
        io.opaque = &mut called as *mut bool as *mut c_void;
        dec.mt_method = 1;
        called = false;
        verify_eq!(unsafe { vp8_exit_critical(&mut dec, &mut io) }, 1)?;
        verify_false!(called)?;

        // mt_method = 1, teardown != NULL
        let mut io_opt = MaybeUninit::<VP8Io>::zeroed();
        let mut io = unsafe { io_opt.assume_init() };
        io.opaque = &mut called as *mut bool as *mut c_void;
        io.teardown = Some(teardown_hook_check);
        dec.mt_method = 1;
        called = false;
        verify_eq!(unsafe { vp8_exit_critical(&mut dec, &mut io) }, 1)?;
        verify_true!(called)?;

        Ok(())
    }

    #[gtest]
    fn test_vp8_init_frame() -> Result<()> {
        let mut dec_opt = MaybeUninit::<VP8Decoder>::zeroed();
        let mut dec = unsafe { dec_opt.assume_init() };
        let mut io_opt = MaybeUninit::<VP8Io>::zeroed();
        let mut io = unsafe { io_opt.assume_init() };
        dec.mb_w = 1;
        dec.mb_h = 1;
        let ok = unsafe { vp8_init_frame(&mut dec, &mut io) };
        verify_eq!(ok, 1)?;
        verify_eq!(dec.num_caches, 1)?;
        Ok(())
    }

    #[gtest]
    fn test_vp8_init_frame_extended() -> Result<()> {
        let dec_ptr = unsafe { vp8_new() };
        let dec = unsafe { &mut *dec_ptr };
        let mut io_opt = MaybeUninit::<VP8Io>::zeroed();
        let mut io = unsafe { io_opt.assume_init() };
        dec.mb_w = 1;
        dec.mb_h = 1;
        dec.mt_method = 2;
        dec.filter_type = 1;
        dec.pic_hdr.width = 1;
        dec.pic_hdr.height = 1;
        io.width = 1;
        io.height = 1;
        io.crop_bottom = 1;
        let dummy: u8 = 0;
        dec.alpha_data = &dummy;

        let ok = unsafe { vp8_init_frame(dec_ptr, &mut io) };
        verify_eq!(ok, 1)?;
        verify_eq!(dec.num_caches, 3)?;
        verify_true!(!dec.f_info.is_null())?;
        verify_true!(!dec.alpha_plane.is_null())?;

        unsafe { vp8_delete(dec_ptr) };
        Ok(())
    }

    #[gtest]
    fn test_vp8_process_row_mt_method_0() -> Result<()> {
        static mut PUT_HOOK_CALLED: bool = false;
        extern "C" fn put_hook_check(_io: *const VP8Io) -> c_int {
            unsafe {
                PUT_HOOK_CALLED = true;
            }
            1
        }

        let mut dec_opt = MaybeUninit::<VP8Decoder>::zeroed();
        let mut dec = unsafe { dec_opt.assume_init() };
        let mut io_opt = MaybeUninit::<VP8Io>::zeroed();
        let mut io = unsafe { io_opt.assume_init() };
        let mut options_opt = MaybeUninit::<WebPDecoderOptions>::zeroed();
        let mut options = unsafe { options_opt.assume_init() };
        options.dithering_strength = 100;

        dec.mb_w = 2;
        dec.mb_h = 2;
        dec.mt_method = 0;
        dec.filter_type = 0;
        let ok = unsafe { vp8_init_frame(&mut dec, &mut io) };
        verify_eq!(ok, 1)?;
        unsafe {
            *dec.mb_data.add(0) = MaybeUninit::<VP8MBData>::zeroed().assume_init();
            (*dec.mb_data.add(0)).is_i4x4 = 1;
            *dec.mb_data.add(1) = MaybeUninit::<VP8MBData>::zeroed().assume_init();
            (*dec.mb_data.add(1)).imodes[0] = B_DC_PRED as u8;
        };
        io.setup = Some(return_one);
        io.put = Some(put_hook_check);
        unsafe {
            PUT_HOOK_CALLED = false;
        };
        io.crop_right = 32;
        io.crop_bottom = 32;
        let status = unsafe { vp8_enter_critical(&mut dec, &mut io) };
        verify_eq!(status, VP8StatusCode::Vp8StatusOk)?;

        for i in 0..NUM_MB_SEGMENTS as usize {
            dec.dqm[i].uv_quant = 0;
        }
        unsafe { vp8_init_dithering(&options, &mut dec) };
        verify_eq!(dec.dither, 1)?;

        let ok = unsafe { vp8_process_row(&mut dec, &mut io) };
        verify_eq!(ok, 1)?;
        verify_true!(unsafe { PUT_HOOK_CALLED })?;
        Ok(())
    }

    #[gtest]
    fn test_vp8_process_row_filter_limit_0() -> Result<()> {
        let mut dec_opt = MaybeUninit::<VP8Decoder>::zeroed();
        let mut dec = unsafe { dec_opt.assume_init() };
        let mut io_opt = MaybeUninit::<VP8Io>::zeroed();
        let mut io = unsafe { io_opt.assume_init() };
        dec.mb_w = 1;
        dec.mb_h = 1;
        dec.mt_method = 0;
        dec.filter_type = 1;
        dec.segment_hdr.use_segment = false;
        dec.filter_hdr.level = 0;
        let ok = unsafe { vp8_init_frame(&mut dec, &mut io) };
        verify_eq!(ok, 1)?;
        unsafe { *dec.mb_data = MaybeUninit::<VP8MBData>::zeroed().assume_init() };
        io.setup = Some(return_one);
        io.crop_right = 16;
        io.crop_bottom = 16;
        let status = unsafe { vp8_enter_critical(&mut dec, &mut io) };
        verify_eq!(status, VP8StatusCode::Vp8StatusOk)?;
        verify_eq!(dec.fstrengths[0][0].f_limit, 0)?;
        verify_eq!(dec.fstrengths[0][1].f_limit, 0)?;

        unsafe {
            *dec.f_info = dec.fstrengths[0][0].clone();
        };

        dec.dither = 0;
        let ok = unsafe { vp8_process_row(&mut dec, &mut io) };
        verify_eq!(ok, 1)?;
        let ok = unsafe { vp8_exit_critical(&mut dec, &mut io) };
        verify_eq!(ok, 1)?;
        Ok(())
    }
}
