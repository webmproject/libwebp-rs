// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Utilities for processing transparent channel.

use crate::dsp::{
    cpu_has_feature, CPUFeature, WebPInitAlphaProcessingNEON, WebPInitAlphaProcessingSSE2,
    WebPInitAlphaProcessingSSE41, WEBP_NEON_OMIT_C_CODE, WEBP_USE_NEON, WEBP_USE_SSE2,
    WEBP_USE_SSE41,
};
use crate::utils::webp_is_aligned;
use crate::webp_dsp_init_func;
use libc::c_int;

// -----------------------------------------------------------------------------

/// 24bit fixed-point arithmetic
const MFIX: u32 = 24;
const HALF: u32 = (1 << MFIX) >> 1;
const KINV_255: u32 = (1 << MFIX) / 255;

fn mult(x: u8, mult: u32) -> u32 {
    let v = (x as u32).wrapping_mul(mult).wrapping_add(HALF) >> MFIX;
    debug_assert!(v <= 255); // <- 24bit precision is enough to ensure that.
    v
}

/// Tables can be faster on some platform but incur some extra binary size (~2k).
#[cfg(feature = "use_tables_for_alpha_mult")]
const MULT_TABLES: [[u32; 256]; 2] = [
    [
        // (255u << MFIX) / alpha
        0x00000000, 0xff000000, 0x7f800000, 0x55000000, 0x3fc00000, 0x33000000, 0x2a800000,
        0x246db6db, 0x1fe00000, 0x1c555555, 0x19800000, 0x172e8ba2, 0x15400000, 0x139d89d8,
        0x1236db6d, 0x11000000, 0x0ff00000, 0x0f000000, 0x0e2aaaaa, 0x0d6bca1a, 0x0cc00000,
        0x0c249249, 0x0b9745d1, 0x0b1642c8, 0x0aa00000, 0x0a333333, 0x09cec4ec, 0x0971c71c,
        0x091b6db6, 0x08cb08d3, 0x08800000, 0x0839ce73, 0x07f80000, 0x07ba2e8b, 0x07800000,
        0x07492492, 0x07155555, 0x06e45306, 0x06b5e50d, 0x0689d89d, 0x06600000, 0x063831f3,
        0x06124924, 0x05ee23b8, 0x05cba2e8, 0x05aaaaaa, 0x058b2164, 0x056cefa8, 0x05500000,
        0x05343eb1, 0x05199999, 0x05000000, 0x04e76276, 0x04cfb2b7, 0x04b8e38e, 0x04a2e8ba,
        0x048db6db, 0x0479435e, 0x04658469, 0x045270d0, 0x04400000, 0x042e29f7, 0x041ce739,
        0x040c30c3, 0x03fc0000, 0x03ec4ec4, 0x03dd1745, 0x03ce540f, 0x03c00000, 0x03b21642,
        0x03a49249, 0x03976fc6, 0x038aaaaa, 0x037e3f1f, 0x03722983, 0x03666666, 0x035af286,
        0x034fcace, 0x0344ec4e, 0x033a5440, 0x03300000, 0x0325ed09, 0x031c18f9, 0x0312818a,
        0x03092492, 0x03000000, 0x02f711dc, 0x02ee5846, 0x02e5d174, 0x02dd7baf, 0x02d55555,
        0x02cd5cd5, 0x02c590b2, 0x02bdef7b, 0x02b677d4, 0x02af286b, 0x02a80000, 0x02a0fd5c,
        0x029a1f58, 0x029364d9, 0x028ccccc, 0x0286562d, 0x02800000, 0x0279c952, 0x0273b13b,
        0x026db6db, 0x0267d95b, 0x026217ec, 0x025c71c7, 0x0256e62a, 0x0251745d, 0x024c1bac,
        0x0246db6d, 0x0241b2f9, 0x023ca1af, 0x0237a6f4, 0x0232c234, 0x022df2df, 0x02293868,
        0x02249249, 0x02200000, 0x021b810e, 0x021714fb, 0x0212bb51, 0x020e739c, 0x020a3d70,
        0x02061861, 0x02020408, 0x01fe0000, 0x01fa0be8, 0x01f62762, 0x01f25213, 0x01ee8ba2,
        0x01ead3ba, 0x01e72a07, 0x01e38e38, 0x01e00000, 0x01dc7f10, 0x01d90b21, 0x01d5a3e9,
        0x01d24924, 0x01cefa8d, 0x01cbb7e3, 0x01c880e5, 0x01c55555, 0x01c234f7, 0x01bf1f8f,
        0x01bc14e5, 0x01b914c1, 0x01b61eed, 0x01b33333, 0x01b05160, 0x01ad7943, 0x01aaaaaa,
        0x01a7e567, 0x01a5294a, 0x01a27627, 0x019fcbd2, 0x019d2a20, 0x019a90e7, 0x01980000,
        0x01957741, 0x0192f684, 0x01907da4, 0x018e0c7c, 0x018ba2e8, 0x018940c5, 0x0186e5f0,
        0x01849249, 0x018245ae, 0x01800000, 0x017dc11f, 0x017b88ee, 0x0179574e, 0x01772c23,
        0x01750750, 0x0172e8ba, 0x0170d045, 0x016ebdd7, 0x016cb157, 0x016aaaaa, 0x0168a9b9,
        0x0166ae6a, 0x0164b8a7, 0x0162c859, 0x0160dd67, 0x015ef7bd, 0x015d1745, 0x015b3bea,
        0x01596596, 0x01579435, 0x0155c7b4, 0x01540000, 0x01523d03, 0x01507eae, 0x014ec4ec,
        0x014d0fac, 0x014b5edc, 0x0149b26c, 0x01480a4a, 0x01466666, 0x0144c6af, 0x01432b16,
        0x0141938b, 0x01400000, 0x013e7063, 0x013ce4a9, 0x013b5cc0, 0x0139d89d, 0x01385830,
        0x0136db6d, 0x01356246, 0x0133ecad, 0x01327a97, 0x01310bf6, 0x012fa0be, 0x012e38e3,
        0x012cd459, 0x012b7315, 0x012a150a, 0x0128ba2e, 0x01276276, 0x01260dd6, 0x0124bc44,
        0x01236db6, 0x01222222, 0x0120d97c, 0x011f93bc, 0x011e50d7, 0x011d10c4, 0x011bd37a,
        0x011a98ef, 0x0119611a, 0x01182bf2, 0x0116f96f, 0x0115c988, 0x01149c34, 0x0113716a,
        0x01124924, 0x01112358, 0x01100000, 0x010edf12, 0x010dc087, 0x010ca458, 0x010b8a7d,
        0x010a72f0, 0x01095da8, 0x01084a9f, 0x010739ce, 0x01062b2e, 0x01051eb8, 0x01041465,
        0x01030c30, 0x01020612, 0x01010204, 0x01000000,
    ],
    [
        // alpha * KINV_255
        0x00000000, 0x00010101, 0x00020202, 0x00030303, 0x00040404, 0x00050505, 0x00060606,
        0x00070707, 0x00080808, 0x00090909, 0x000a0a0a, 0x000b0b0b, 0x000c0c0c, 0x000d0d0d,
        0x000e0e0e, 0x000f0f0f, 0x00101010, 0x00111111, 0x00121212, 0x00131313, 0x00141414,
        0x00151515, 0x00161616, 0x00171717, 0x00181818, 0x00191919, 0x001a1a1a, 0x001b1b1b,
        0x001c1c1c, 0x001d1d1d, 0x001e1e1e, 0x001f1f1f, 0x00202020, 0x00212121, 0x00222222,
        0x00232323, 0x00242424, 0x00252525, 0x00262626, 0x00272727, 0x00282828, 0x00292929,
        0x002a2a2a, 0x002b2b2b, 0x002c2c2c, 0x002d2d2d, 0x002e2e2e, 0x002f2f2f, 0x00303030,
        0x00313131, 0x00323232, 0x00333333, 0x00343434, 0x00353535, 0x00363636, 0x00373737,
        0x00383838, 0x00393939, 0x003a3a3a, 0x003b3b3b, 0x003c3c3c, 0x003d3d3d, 0x003e3e3e,
        0x003f3f3f, 0x00404040, 0x00414141, 0x00424242, 0x00434343, 0x00444444, 0x00454545,
        0x00464646, 0x00474747, 0x00484848, 0x00494949, 0x004a4a4a, 0x004b4b4b, 0x004c4c4c,
        0x004d4d4d, 0x004e4e4e, 0x004f4f4f, 0x00505050, 0x00515151, 0x00525252, 0x00535353,
        0x00545454, 0x00555555, 0x00565656, 0x00575757, 0x00585858, 0x00595959, 0x005a5a5a,
        0x005b5b5b, 0x005c5c5c, 0x005d5d5d, 0x005e5e5e, 0x005f5f5f, 0x00606060, 0x00616161,
        0x00626262, 0x00636363, 0x00646464, 0x00656565, 0x00666666, 0x00676767, 0x00686868,
        0x00696969, 0x006a6a6a, 0x006b6b6b, 0x006c6c6c, 0x006d6d6d, 0x006e6e6e, 0x006f6f6f,
        0x00707070, 0x00717171, 0x00727272, 0x00737373, 0x00747474, 0x00757575, 0x00767676,
        0x00777777, 0x00787878, 0x00797979, 0x007a7a7a, 0x007b7b7b, 0x007c7c7c, 0x007d7d7d,
        0x007e7e7e, 0x007f7f7f, 0x00808080, 0x00818181, 0x00828282, 0x00838383, 0x00848484,
        0x00858585, 0x00868686, 0x00878787, 0x00888888, 0x00898989, 0x008a8a8a, 0x008b8b8b,
        0x008c8c8c, 0x008d8d8d, 0x008e8e8e, 0x008f8f8f, 0x00909090, 0x00919191, 0x00929292,
        0x00939393, 0x00949494, 0x00959595, 0x00969696, 0x00979797, 0x00989898, 0x00999999,
        0x009a9a9a, 0x009b9b9b, 0x009c9c9c, 0x009d9d9d, 0x009e9e9e, 0x009f9f9f, 0x00a0a0a0,
        0x00a1a1a1, 0x00a2a2a2, 0x00a3a3a3, 0x00a4a4a4, 0x00a5a5a5, 0x00a6a6a6, 0x00a7a7a7,
        0x00a8a8a8, 0x00a9a9a9, 0x00aaaaaa, 0x00ababab, 0x00acacac, 0x00adadad, 0x00aeaeae,
        0x00afafaf, 0x00b0b0b0, 0x00b1b1b1, 0x00b2b2b2, 0x00b3b3b3, 0x00b4b4b4, 0x00b5b5b5,
        0x00b6b6b6, 0x00b7b7b7, 0x00b8b8b8, 0x00b9b9b9, 0x00bababa, 0x00bbbbbb, 0x00bcbcbc,
        0x00bdbdbd, 0x00bebebe, 0x00bfbfbf, 0x00c0c0c0, 0x00c1c1c1, 0x00c2c2c2, 0x00c3c3c3,
        0x00c4c4c4, 0x00c5c5c5, 0x00c6c6c6, 0x00c7c7c7, 0x00c8c8c8, 0x00c9c9c9, 0x00cacaca,
        0x00cbcbcb, 0x00cccccc, 0x00cdcdcd, 0x00cecece, 0x00cfcfcf, 0x00d0d0d0, 0x00d1d1d1,
        0x00d2d2d2, 0x00d3d3d3, 0x00d4d4d4, 0x00d5d5d5, 0x00d6d6d6, 0x00d7d7d7, 0x00d8d8d8,
        0x00d9d9d9, 0x00dadada, 0x00dbdbdb, 0x00dcdcdc, 0x00dddddd, 0x00dedede, 0x00dfdfdf,
        0x00e0e0e0, 0x00e1e1e1, 0x00e2e2e2, 0x00e3e3e3, 0x00e4e4e4, 0x00e5e5e5, 0x00e6e6e6,
        0x00e7e7e7, 0x00e8e8e8, 0x00e9e9e9, 0x00eaeaea, 0x00ebebeb, 0x00ececec, 0x00ededed,
        0x00eeeeee, 0x00efefef, 0x00f0f0f0, 0x00f1f1f1, 0x00f2f2f2, 0x00f3f3f3, 0x00f4f4f4,
        0x00f5f5f5, 0x00f6f6f6, 0x00f7f7f7, 0x00f8f8f8, 0x00f9f9f9, 0x00fafafa, 0x00fbfbfb,
        0x00fcfcfc, 0x00fdfdfd, 0x00fefefe, 0x00ffffff,
    ],
];

#[inline(always)]
fn get_scale(a: u32, inverse: c_int) -> u32 {
    #[cfg(feature = "use_tables_for_alpha_mult")]
    {
        MULT_TABLES[if inverse == 0 { 1 } else { 0 }][a]
    }

    #[cfg(not(feature = "use_tables_for_alpha_mult"))]
    {
        if inverse != 0 {
            (255 << MFIX) / a
        } else {
            a * KINV_255
        }
    }
}

/// Plain-C versions, used as fallback by some implementations.
pub unsafe fn WebPMultARGBRow_C(ptr: *mut u32, width: c_int, inverse: c_int) {
    unsafe {
        for x in 0..width {
            let argb = *ptr.add(x as usize);
            if argb < 0xff000000 {
                // alpha < 255
                if argb <= 0x00ffffff {
                    // alpha == 0
                    *ptr.add(x as usize) = 0;
                } else {
                    let alpha = (argb >> 24) & 0xff;
                    let scale = get_scale(alpha, inverse);
                    let mut out = argb & 0xff000000;
                    out |= mult((argb >> 0) as u8, scale) << 0;
                    out |= mult((argb >> 8) as u8, scale) << 8;
                    out |= mult((argb >> 16) as u8, scale) << 16;
                    *ptr.add(x as usize) = out;
                }
            }
        }
    }
}

/// Plain-Rust versions, used as fallback by some implementations.
pub unsafe fn WebPMultRow_C(
    ptr: *mut u8,     // WEBP_RESTRICT
    alpha: *const u8, // WEBP_RESTRICT
    width: c_int,
    inverse: c_int,
) {
    unsafe {
        for x in 0..width {
            let a = *alpha.add(x as usize);
            if a != 255 {
                if a == 0 {
                    *ptr.add(x as usize) = 0;
                } else {
                    let scale = get_scale(a as u32, inverse);
                    *ptr.add(x as usize) = mult(*ptr.add(x as usize), scale) as u8;
                }
            }
        }
    }
}

// Pre-Multiply operation transforms x into x * A / 255  (where x=Y,R,G or B).
// Un-Multiply operation transforms x into x * 255 / A.

/// Pre-Multiply or Un-Multiply (if 'inverse' is true) argb values in a row.
pub static mut WebPMultARGBRow: Option<unsafe fn(ptr: *mut u32, width: c_int, inverse: c_int)> =
    None;

/// Same for a row of single values, with side alpha values.
pub static mut WebPMultRow: Option<
    unsafe fn(
        ptr: *mut u8,     // WEBP_RESTRICT
        alpha: *const u8, // WEBP_RESTRICT
        width: c_int,
        inverse: c_int,
    ),
> = None;

//------------------------------------------------------------------------------
// Generic per-plane calls

/// Same as `WebPMultARGBRow()`, but for several rows.
///
/// # Safety
///
/// When `ptr` is non-null, `width > 0`, and `num_rows > 0`, the caller must ensure:
/// - `WebPMultARGBRow` is `Some(...)` (for example via `WebPInitAlphaProcessing()`), its
///   initialization happens-before this call, no thread concurrently mutates `WebPMultARGBRow`,
///   and the installed function pointer is safe to call under the row preconditions below.
/// - Each row `r` in `0..num_rows` at `ptr.offset(r as isize * stride as isize)` is `u32`-aligned,
///   valid for reads and writes of `width` initialized `u32` values within one allocation
///   (all offsets within `isize::MAX`), and unaliased for the call.
pub unsafe fn WebPMultARGBRows(
    mut ptr: *mut u8,
    stride: c_int,
    width: c_int,
    num_rows: c_int,
    inverse: c_int,
) {
    if ptr.is_null() || width <= 0 || num_rows <= 0 {
        return;
    }
    // SAFETY: `# Safety` guarantees `WebPMultARGBRow` initialization happened-before this call and
    // no thread concurrently mutates `WebPMultARGBRow`.
    let mult_argb_row =
        unsafe { *&raw const WebPMultARGBRow }.expect("WebPMultARGBRow is not set!");
    for n in 0..num_rows {
        debug_assert!(webp_is_aligned::<u32>(ptr));
        // SAFETY: `# Safety` guarantees `mult_argb_row` is safe to call and row `n` is
        // `u32`-aligned, valid for reads/writes of `width` initialized `u32`s, and unaliased.
        unsafe { mult_argb_row(ptr.cast(), width, inverse) };
        if n + 1 < num_rows {
            // SAFETY: `n + 1 < num_rows` ensures row `n + 1` lies within the same allocation.
            ptr = unsafe { ptr.offset(stride as isize) };
        }
    }
}

/// Same as `WebPMultRow()`, but for several `num_rows` rows.
///
/// # Safety
///
/// When `ptr` and `alpha` are non-null, `width > 0`, and `num_rows > 0`, the caller must ensure:
/// - `WebPMultRow` is `Some(...)` (for example via `WebPInitAlphaProcessing()`), its
///   initialization happens-before this call, no thread concurrently mutates `WebPMultRow`, and
///   the installed function pointer is safe to call under the row preconditions below.
/// - Each row `r` in `0..num_rows` of `ptr` (`stride`) and `alpha` (`alpha_stride`) is valid for
///   reads/writes (`ptr`) and reads (`alpha`) of `width` initialized `u8` bytes within one
///   allocation per buffer (all offsets within `isize::MAX`), disjoint (`WEBP_RESTRICT`), and
///   unaliased for the call.
pub unsafe fn WebPMultRows(
    mut ptr: *mut u8, // WEBP_RESTRICT
    stride: c_int,
    mut alpha: *const u8, // WEBP_RESTRICT
    alpha_stride: c_int,
    width: c_int,
    num_rows: c_int,
    inverse: c_int,
) {
    if ptr.is_null() || alpha.is_null() || width <= 0 || num_rows <= 0 {
        return;
    }
    // SAFETY: `# Safety` guarantees `WebPMultRow` initialization happened-before this call and no
    // thread concurrently mutates `WebPMultRow`.
    let mult_row = unsafe { *&raw const WebPMultRow }.expect("WebPMultRow is not set!");
    for n in 0..num_rows {
        // SAFETY: `# Safety` guarantees `mult_row` is safe to call and row `n` of `ptr`/`alpha` is
        // valid for `width` initialized `u8` bytes, disjoint, and unaliased.
        unsafe { mult_row(ptr, alpha, width, inverse) };
        if n + 1 < num_rows {
            // SAFETY: `n + 1 < num_rows` ensures row `n + 1` of `ptr` lies in the same allocation.
            ptr = unsafe { ptr.offset(stride as isize) };
            // SAFETY: `n + 1 < num_rows` ensures row `n + 1` of `alpha` lies in the same allocation.
            alpha = unsafe { alpha.offset(alpha_stride as isize) };
        }
    }
}

//------------------------------------------------------------------------------
// Premultiplied modes

// non dithered-modes
mod premultiply_non_dithered {
    use crate::dsp::WEBP_NEON_OMIT_C_CODE;
    use libc::c_int;

    /// (x * a * 32897) >> 23 is bit-wise equivalent to (int)(x * a / 255.)
    /// for all 8bit x or a. For bit-wise equivalence to (int)(x * a / 255. + .5),
    /// one can use instead: (x * a * 65793 + (1 << 23)) >> 24
    #[inline(always)]
    fn multiplier(a: u32) -> u32 {
        if true {
            // (int)(x * a / 255.)
            a * 32897
        } else {
            // (int)(x * a / 255. + .5)
            a * 65793
        }
    }

    #[inline(always)]
    fn premultiply(x: u8, m: u32) -> u8 {
        (if true {
            // (int)(x * a / 255.)
            (x as u32 * m) >> 23
        } else {
            // (int)(x * a / 255. + .5)
            (x as u32 * m + (1 << 23)) >> 24
        }) as u8
    }

    /// Premultiplies RGBA/BGRA/ARGB pixels in place across `h` strided rows.
    ///
    /// # Safety
    ///
    /// When `!WEBP_NEON_OMIT_C_CODE`, `rgba` is non-null, `w > 0`, and `h > 0`, every row `r` in
    /// `0..h` at `rgba.offset(r as isize * stride as isize)` must be valid for reads/writes of
    /// `4 * w` initialized `u8` bytes within one allocation and unaliased for the call.
    pub(crate) unsafe fn apply_alpha_multiply_rust(
        mut rgba: *mut u8,
        alpha_first: c_int,
        w: c_int,
        mut h: c_int,
        stride: c_int,
    ) {
        if WEBP_NEON_OMIT_C_CODE || rgba.is_null() || w <= 0 || h <= 0 {
            return;
        }
        while h > 0 {
            h -= 1;
            // SAFETY: `w > 0` ensures at least 4 bytes in the row, so `0`/`1` stays in bounds.
            let rgb = unsafe { rgba.add(if alpha_first != 0 { 1 } else { 0 }) };
            // SAFETY: `w > 0` ensures at least 4 bytes in the row, so `0`/`3` stays in bounds.
            let alpha = unsafe { rgba.add(if alpha_first != 0 { 0 } else { 3 }) };
            for i in 0..w {
                let off = 4 * i as usize;
                // SAFETY: `i < w` keeps `off` within the row's `4 * w` bytes.
                let alpha_ptr = unsafe { alpha.add(off) };
                // SAFETY: `alpha_ptr` points to an initialized `u8` in the row.
                let a = unsafe { *alpha_ptr };
                if a != 0xff {
                    let mult = multiplier(a as u32);
                    for ch in 0..3 {
                        // SAFETY: `i < w` and `ch < 3` keep `off + ch` within the row.
                        let p = unsafe { rgb.add(off + ch) };
                        // SAFETY: `p` points to an initialized channel byte in the row.
                        let val = unsafe { *p };
                        // SAFETY: `p` is valid for writes and unaliased per `# Safety`.
                        unsafe { *p = premultiply(val, mult) };
                    }
                }
            }
            if h > 0 {
                // SAFETY: `h > 0` ensures another row exists within the same allocation.
                rgba = unsafe { rgba.offset(stride as isize) };
            }
        }
    }
}

// rgbA4444

#[inline(always)]
fn multiplier(a: u8) -> u32 {
    a as u32 * 0x1111 // 0x1111 ~= (1 << 16) / 15
}

#[inline(always)]
fn dither_hi(x: u8) -> u8 {
    (x & 0xf0) | (x >> 4)
}

#[inline(always)]
fn dither_lo(x: u8) -> u8 {
    (x & 0x0f) | (x << 4)
}

#[inline(always)]
fn multiply(x: u8, m: u32) -> u8 {
    ((x as u32 * m) >> 16) as u8
}

/// Premultiplies RGBA4444 pixels in place across `h` strided rows.
///
/// # Safety
///
/// `rg_byte_pos` must be `0` or `1`. When `rgba4444` is non-null, `w > 0`, and `h > 0`, every row
/// `r` in `0..h` at `rgba4444.offset(r as isize * stride as isize)` must be valid for reads/writes
/// of `2 * w` initialized `u8` bytes within one allocation and unaliased for the call.
#[inline(always)]
unsafe fn apply_alpha_multiply4444_rust(
    mut rgba4444: *mut u8,
    w: c_int,
    mut h: c_int,
    stride: c_int,
    rg_byte_pos: c_int, /* 0 or 1 */
) {
    debug_assert!(rg_byte_pos == 0 || rg_byte_pos == 1);
    if rgba4444.is_null() || w <= 0 || h <= 0 {
        return;
    }
    let rg_pos = rg_byte_pos as usize;
    let ba_pos = (rg_byte_pos ^ 1) as usize;
    while h > 0 {
        h -= 1;
        for i in 0..w {
            let off = 2 * i as usize;
            // SAFETY: `i < w` and `rg_pos <= 1` keep `off + rg_pos < 2 * w`.
            let rg_ptr = unsafe { rgba4444.add(off + rg_pos) };
            // SAFETY: `i < w` and `ba_pos <= 1` keep `off + ba_pos < 2 * w`.
            let ba_ptr = unsafe { rgba4444.add(off + ba_pos) };
            // SAFETY: `rg_ptr` points to an initialized `u8` in the row.
            let rg = unsafe { *rg_ptr };
            // SAFETY: `ba_ptr` points to an initialized `u8` in the row.
            let ba = unsafe { *ba_ptr };
            let a = ba & 0x0f;
            let mult = multiplier(a);
            let r = multiply(dither_hi(rg), mult);
            let g = multiply(dither_lo(rg), mult);
            let b = multiply(dither_hi(ba), mult);
            // SAFETY: `rg_ptr` is valid for writes and unaliased per `# Safety`.
            unsafe { *rg_ptr = (r & 0xf0) | ((g >> 4) & 0x0f) };
            // SAFETY: `ba_ptr` is valid for writes and unaliased per `# Safety`.
            unsafe { *ba_ptr = (b & 0xf0) | a };
        }
        if h > 0 {
            // SAFETY: `h > 0` ensures another row exists within the same allocation.
            rgba4444 = unsafe { rgba4444.offset(stride as isize) };
        }
    }
}

/// Premultiplies 16-bit RGBA4444 pixels in place across `h` strided rows.
///
/// # Safety
///
/// When `rgba4444` is non-null, `w > 0`, and `h > 0`, every row `r` in `0..h` at
/// `rgba4444.offset(r as isize * stride as isize)` must be valid for reads/writes of `2 * w`
/// initialized `u8` bytes within one allocation and unaliased for the call.
unsafe fn apply_alpha_multiply_16b_rust(rgba4444: *mut u8, w: c_int, h: c_int, stride: c_int) {
    let rg_byte_pos = if cfg!(feature = "webp_swap_16bit_csp") { 1 } else { 0 };
    // SAFETY: `rg_byte_pos` is `0` or `1`, and `rgba4444` satisfies `# Safety`.
    unsafe { apply_alpha_multiply4444_rust(rgba4444, w, h, stride, rg_byte_pos) };
}

/// Dispatches `alpha` bytes into every 4th byte of `dst`; returns `1` if any alpha != `0xff`.
///
/// # Safety
///
/// When `!WEBP_NEON_OMIT_C_CODE`, `alpha` and `dst` are non-null, `width > 0`, and `height > 0`,
/// the caller must ensure each row `r` in `0..height` of `alpha` (`alpha_stride`) is valid for
/// reads of `width` initialized `u8` bytes, each row `r` of `dst` (`dst_stride`) is valid for `u8`
/// writes at `4 * i` (`i < width`), each buffer stays within one allocation, and the two ranges
/// are disjoint (`WEBP_RESTRICT`) and unaliased.
unsafe fn dispatch_alpha_rust(
    mut alpha: *const u8, // WEBP_RESTRICT
    alpha_stride: c_int,
    width: c_int,
    height: c_int,
    mut dst: *mut u8, // WEBP_RESTRICT
    dst_stride: c_int,
) -> c_int {
    if WEBP_NEON_OMIT_C_CODE || alpha.is_null() || dst.is_null() || width <= 0 || height <= 0 {
        return 0;
    }
    let mut alpha_mask = 0xff;
    for j in 0..height {
        for i in 0..width {
            // SAFETY: `i < width` stays within row `j` of `alpha`.
            let alpha_ptr = unsafe { alpha.add(i as usize) };
            // SAFETY: `alpha_ptr` points to an initialized `u8` within the row.
            let alpha_value = unsafe { *alpha_ptr };
            // SAFETY: `i < width` stays within row `j` of `dst`.
            let dst_ptr = unsafe { dst.add(4 * i as usize) };
            // SAFETY: `dst_ptr` is valid for writes and disjoint from `alpha` per `# Safety`.
            unsafe { *dst_ptr = alpha_value };
            alpha_mask &= alpha_value;
        }
        if j + 1 < height {
            // SAFETY: `j + 1 < height` ensures row `j + 1` of `alpha` lies in the same allocation.
            alpha = unsafe { alpha.offset(alpha_stride as isize) };
            // SAFETY: `j + 1 < height` ensures row `j + 1` of `dst` lies in the same allocation.
            dst = unsafe { dst.offset(dst_stride as isize) };
        }
    }
    (alpha_mask != 0xff) as c_int
}

/// Writes `alpha` bytes into the green channel of `dst` (`u32`), zeroing A/R/B.
/// `dst_stride` is in `u32` units.
///
/// # Safety
///
/// When `!WEBP_NEON_OMIT_C_CODE`, `alpha` and `dst` are non-null, `width > 0`, and `height > 0`,
/// the caller must ensure each row `r` in `0..height` of `alpha` (`alpha_stride`) is valid for
/// reads of `width` initialized `u8` bytes, each row `r` of `dst` (`dst_stride` `u32`s) is
/// `u32`-aligned and valid for `width` `u32` writes within one allocation, and the two ranges are
/// disjoint (`WEBP_RESTRICT`) and unaliased.
unsafe fn dispatch_alpha_to_green_rust(
    mut alpha: *const u8, // WEBP_RESTRICT
    alpha_stride: c_int,
    width: c_int,
    height: c_int,
    mut dst: *mut u32, // WEBP_RESTRICT
    dst_stride: c_int,
) {
    if WEBP_NEON_OMIT_C_CODE || alpha.is_null() || dst.is_null() || width <= 0 || height <= 0 {
        return;
    }
    for j in 0..height {
        for i in 0..width {
            // SAFETY: `i < width` stays within row `j` of `alpha`.
            let alpha_ptr = unsafe { alpha.add(i as usize) };
            // SAFETY: `alpha_ptr` points to an initialized `u8` within the row.
            let alpha_value = unsafe { *alpha_ptr };
            // SAFETY: `i < width` stays within row `j` of `dst`.
            let dst_ptr = unsafe { dst.add(i as usize) };
            // SAFETY: `dst_ptr` is `u32`-aligned, writable, and disjoint from `alpha` per `# Safety`.
            unsafe { *dst_ptr = (alpha_value as u32) << 8 };
        }
        if j + 1 < height {
            // SAFETY: `j + 1 < height` ensures row `j + 1` of `alpha` lies in the same allocation.
            alpha = unsafe { alpha.offset(alpha_stride as isize) };
            // SAFETY: `j + 1 < height` ensures row `j + 1` of `dst` lies in the same allocation.
            dst = unsafe { dst.offset(dst_stride as isize) };
        }
    }
}

/// Extracts alpha bytes from every 4th byte of `argb` into `alpha`; returns `1` if all are `0xff`.
///
/// # Safety
///
/// When `!WEBP_NEON_OMIT_C_CODE`, `argb` and `alpha` are non-null, `width > 0`, and `height > 0`,
/// each row `r` in `0..height` of `argb` (`argb_stride`) must be valid for initialized `u8` reads
/// at `4 * i` (`i < width`), each row `r` of `alpha` (`alpha_stride`) must be valid for `width`
/// `u8` writes within one allocation, and the two ranges must be disjoint (`WEBP_RESTRICT`) and
/// unaliased.
unsafe fn extract_alpha_rust(
    mut argb: *const u8, // WEBP_RESTRICT
    argb_stride: c_int,
    width: c_int,
    height: c_int,
    mut alpha: *mut u8, // WEBP_RESTRICT
    alpha_stride: c_int,
) -> c_int {
    if WEBP_NEON_OMIT_C_CODE {
        return 0;
    }
    if argb.is_null() || alpha.is_null() || width <= 0 || height <= 0 {
        return 1;
    }
    let mut alpha_mask = 0xff;
    for j in 0..height {
        for i in 0..width {
            // SAFETY: `i < width` stays within row `j` of `argb`.
            let argb_ptr = unsafe { argb.add(4 * i as usize) };
            // SAFETY: `argb_ptr` points to an initialized `u8` within the row.
            let alpha_value = unsafe { *argb_ptr };
            // SAFETY: `i < width` stays within row `j` of `alpha`.
            let alpha_ptr = unsafe { alpha.add(i as usize) };
            // SAFETY: `alpha_ptr` is valid for writes and disjoint from `argb` per `# Safety`.
            unsafe { *alpha_ptr = alpha_value };
            alpha_mask &= alpha_value;
        }
        if j + 1 < height {
            // SAFETY: `j + 1 < height` ensures row `j + 1` of `argb` lies in the same allocation.
            argb = unsafe { argb.offset(argb_stride as isize) };
            // SAFETY: `j + 1 < height` ensures row `j + 1` of `alpha` lies in the same allocation.
            alpha = unsafe { alpha.offset(alpha_stride as isize) };
        }
    }
    (alpha_mask == 0xff) as c_int
}

unsafe fn extract_green_rust(
    argb: *const u32, // WEBP_RESTRICT
    alpha: *mut u8,   // WEBP_RESTRICT
    size: c_int,
) {
    unsafe {
        if !WEBP_NEON_OMIT_C_CODE {
            for i in 0..size {
                *alpha.add(i as usize) = (*argb.add(i as usize) >> 8) as u8;
            }
        }
    }
}

//------------------------------------------------------------------------------

unsafe fn has_alpha_8b_rust(mut src: *const u8, mut length: c_int) -> bool {
    while length > 0 {
        length -= 1;
        if unsafe { *src } != 0xff {
            return true;
        }
        src = unsafe { src.add(1) };
    }
    false
}

unsafe fn has_alpha_32b_rust(src: *const u8, mut length: c_int) -> bool {
    let mut x = 0;
    while length > 0 {
        length -= 1;
        if unsafe { *src.add(x) } != 0xff {
            return true;
        }
        x += 4;
    }
    false
}

unsafe fn alpha_replace_rust(src: *mut u32, length: c_int, color: u32) {
    unsafe {
        for x in 0..length {
            if (*src.add(x as usize) >> 24) == 0 {
                *src.add(x as usize) = color;
            }
        }
    }
}

//------------------------------------------------------------------------------
// Simple channel manipulations.

#[inline(always)]
fn make_argb32(a: u8, r: u8, g: u8, b: u8) -> u32 {
    (((a as u32) << 24) | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32))
}

/// Packs `len` pixels from 4-byte-strided `a`, `r`, `g`, and `b` channel
/// pointers into `out` as 32-bit ARGB values.
///
/// # Safety
///
/// - If `len > 0`:
///   - `4 * (len - 1) <= isize::MAX as usize`.
///   - `a`, `r`, `g`, and `b` must each be non-null and valid for reads at byte offsets `4 * i` for
///     all `i` in `0..len` within a single allocated object.
///   - `out` must be non-null, properly aligned for `u32`, and valid for writes of `len` `u32`
///     elements (`len * size_of::<u32>()` bytes) within a single allocated object.
///   - The memory range written through `out` must not overlap with the bytes read through `a`,
///     `r`, `g`, or `b`.
#[cfg(target_endian = "big")]
unsafe fn pack_argb_rust(
    a: *const u8, // WEBP_RESTRICT
    r: *const u8, // WEBP_RESTRICT
    g: *const u8, // WEBP_RESTRICT
    b: *const u8, // WEBP_RESTRICT
    len: usize,
    out: *mut u32, // WEBP_RESTRICT
) {
    for i in 0..len {
        // SAFETY: By the function's safety contract, for every `i < len`,
        // `4 * i <= isize::MAX as usize` and `a`, `r`, `g`, and `b` are valid
        // for 1-byte reads at byte offset `4 * i` within their allocation, and
        // `out` is aligned and valid for `u32` writes at element offset `i`
        // without overlapping the input channels.
        unsafe {
            *out.add(i) = make_argb32(*a.add(4 * i), *r.add(4 * i), *g.add(4 * i), *b.add(4 * i));
        }
    }
}

unsafe fn pack_rgb_rust(
    r: *const u8, // WEBP_RESTRICT
    g: *const u8, // WEBP_RESTRICT
    b: *const u8, // WEBP_RESTRICT
    len: c_int,
    step: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    let mut offset = 0;
    for i in 0..len {
        unsafe {
            *out.add(i as usize) = make_argb32(
                0xff,
                *r.offset(offset as isize),
                *g.offset(offset as isize),
                *b.offset(offset as isize),
            );
        }
        offset += step;
    }
}

/// Apply alpha pre-multiply on an rgba, bgra or argb plane of size w * h.
/// alpha_first should be 0 for argb, 1 for rgba or bgra (where alpha is last).
pub static mut WebPApplyAlphaMultiply: Option<
    unsafe fn(rgba: *mut u8, alpha_first: c_int, w: c_int, h: c_int, stride: c_int),
> = None;
/// Same, buf specifically for RGBA4444 format
pub static mut WebPApplyAlphaMultiply4444: Option<
    unsafe fn(rgba4444: *mut u8, w: c_int, h: c_int, stride: c_int),
> = None;
/// Dispatch the values from alpha[] plane to the ARGB destination 'dst'.
/// Returns true if alpha[] plane has non-trivial values different from 0xff.
pub static mut WebPDispatchAlpha: Option<
    unsafe fn(
        alpha: *const u8, // WEBP_RESTRICT
        alpha_stride: c_int,
        width: c_int,
        height: c_int,
        dst: *mut u8, // WEBP_RESTRICT
        dst_stride: c_int,
    ) -> c_int,
> = None;
/// Transfer packed 8b alpha[] values to green channel in dst[], zero'ing the
/// A/R/B values. 'dst_stride' is the stride for dst[] in u32 units.
pub static mut WebPDispatchAlphaToGreen: Option<
    unsafe fn(
        alpha: *const u8, // WEBP_RESTRICT
        alpha_stride: c_int,
        width: c_int,
        height: c_int,
        dst: *mut u32, // WEBP_RESTRICT
        dst_stride: c_int,
    ),
> = None;
/// Extract the alpha values from 32b values in argb[] and pack them into alpha[]
/// (this is the opposite of WebPDispatchAlpha).
/// Returns true if there's only trivial 0xff alpha values.
pub static mut WebPExtractAlpha: Option<
    unsafe fn(
        argb: *const u8, // WEBP_RESTRICT
        argb_stride: c_int,
        width: c_int,
        height: c_int,
        alpha: *mut u8, // WEBP_RESTRICT
        alpha_stride: c_int,
    ) -> c_int,
> = None;
/// Extract the green values from 32b values in argb[] and pack them into alpha[]
/// (this is the opposite of WebPDispatchAlphaToGreen).
pub static mut WebPExtractGreen: Option<
    unsafe fn(
        argb: *const u32, // WEBP_RESTRICT
        alpha: *mut u8,   // WEBP_RESTRICT
        size: c_int,
    ),
> = None;
/// ARGB packing function: a/r/g/b input is rgba or bgra order.
#[cfg(target_endian = "big")]
pub static mut WebPPackARGB: Option<
    unsafe fn(a: *const u8, r: *const u8, g: *const u8, b: *const u8, len: usize, out: *mut u32),
> = None;
/// RGB packing function. 'step' can be 3 or 4. r/g/b input is rgb or bgr order.
pub static mut WebPPackRGB: Option<
    unsafe fn(
        r: *const u8, // WEBP_RESTRICT
        g: *const u8, // WEBP_RESTRICT
        b: *const u8, // WEBP_RESTRICT
        len: c_int,
        step: c_int,
        out: *mut u32, // WEBP_RESTRICT
    ),
> = None;

/// This function returns true if src[i] contains a value different from 0xff.
pub static mut WebPHasAlpha8b: Option<unsafe fn(src: *const u8, length: c_int) -> bool> = None;
/// This function returns true if src[4*i] contains a value different from 0xff.
pub static mut WebPHasAlpha32b: Option<unsafe fn(src: *const u8, length: c_int) -> bool> = None;
/// replaces transparent values in src[] by 'color'.
pub static mut WebPAlphaReplace: Option<unsafe fn(src: *mut u32, length: c_int, color: u32)> = None;

//------------------------------------------------------------------------------
// Init function

/// To be called first before using the above.
pub unsafe fn WebPInitAlphaProcessing() {
    webp_init_alpha_processing();
}

webp_dsp_init_func!(webp_init_alpha_processing, {
    unsafe {
        WebPMultARGBRow = Some(WebPMultARGBRow_C);
        WebPMultRow = Some(WebPMultRow_C);
        WebPApplyAlphaMultiply4444 = Some(apply_alpha_multiply_16b_rust);

        #[cfg(target_endian = "big")]
        {
            WebPPackARGB = Some(pack_argb_rust);
        }
        WebPPackRGB = Some(pack_rgb_rust);
        if !WEBP_NEON_OMIT_C_CODE {
            WebPApplyAlphaMultiply = Some(premultiply_non_dithered::apply_alpha_multiply_rust);
            WebPDispatchAlpha = Some(dispatch_alpha_rust);
            WebPDispatchAlphaToGreen = Some(dispatch_alpha_to_green_rust);
            WebPExtractAlpha = Some(extract_alpha_rust);
            WebPExtractGreen = Some(extract_green_rust);
        }

        WebPHasAlpha8b = Some(has_alpha_8b_rust);
        WebPHasAlpha32b = Some(has_alpha_32b_rust);
        WebPAlphaReplace = Some(alpha_replace_rust);

        // If defined, use CPUInfo() to overwrite some pointers with faster versions.
        if WEBP_USE_SSE2 && cpu_has_feature(CPUFeature::Sse2) {
            WebPInitAlphaProcessingSSE2();
            if WEBP_USE_SSE41 && cpu_has_feature(CPUFeature::Sse4_1) {
                WebPInitAlphaProcessingSSE41();
            }
        }

        if WEBP_USE_NEON && (WEBP_NEON_OMIT_C_CODE || cpu_has_feature(CPUFeature::Neon)) {
            WebPInitAlphaProcessingNEON();
        }

        debug_assert!((*&raw const WebPMultARGBRow).is_some());
        debug_assert!((*&raw const WebPMultRow).is_some());
        debug_assert!((*&raw const WebPApplyAlphaMultiply).is_some());
        debug_assert!((*&raw const WebPApplyAlphaMultiply4444).is_some());
        debug_assert!((*&raw const WebPDispatchAlpha).is_some());
        debug_assert!((*&raw const WebPDispatchAlphaToGreen).is_some());
        debug_assert!((*&raw const WebPExtractAlpha).is_some());
        debug_assert!((*&raw const WebPExtractGreen).is_some());
        #[cfg(target_endian = "big")]
        debug_assert!((*&raw const WebPPackARGB).is_some());
        debug_assert!((*&raw const WebPPackRGB).is_some());
        debug_assert!((*&raw const WebPHasAlpha8b).is_some());
        debug_assert!((*&raw const WebPHasAlpha32b).is_some());
        debug_assert!((*&raw const WebPAlphaReplace).is_some());
    }
});

#[cfg(test)]
pub(crate) static ALPHA_PROC_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::ptr;

    #[gtest]
    fn test_mult_argb_rows_and_mult_rows_tight_strides() -> Result<()> {
        let _lock = ALPHA_PROC_TEST_LOCK.lock().expect("ALPHA_PROC_TEST_LOCK poisoned");
        // SAFETY: `ALPHA_PROC_TEST_LOCK` serializes all `webp_rs_test` DSP init/access cases.
        unsafe { WebPInitAlphaProcessing() };
        let mut pos = [0xffffffffu32, 0x80202020, 0, 0, 0x00ffffff, 0x80202020];
        let mut neg = [0x80202020u32, 0x00ffffff, 0, 0, 0x80202020, 0xffffffff];
        let mut one = [0x80101010u32, 0xffffffff];
        // SAFETY: Lock held; `pos`/`neg` hold 2 rows (+-16B), `one` 1 row; guards return early.
        unsafe {
            WebPMultARGBRows(pos.as_mut_ptr().cast(), 16, 2, 2, 0);
            WebPMultARGBRows(neg.as_mut_ptr().add(4).cast(), -16, 2, 2, 0);
            WebPMultARGBRows(one.as_mut_ptr().cast(), 4096, 2, 1, 1);
            WebPMultARGBRows(ptr::null_mut(), 16, 2, 2, 0);
            WebPMultARGBRows(one.as_mut_ptr().cast(), 4096, 0, 2, 0);
            WebPMultARGBRows(one.as_mut_ptr().cast(), 4096, 2, 0, 0);
        }
        verify_eq!(pos, [0xffffffff, 0x80101010, 0, 0, 0, 0x80101010])?;
        verify_eq!(neg, [0x80101010, 0, 0, 0, 0x80101010, 0xffffffff])?;
        verify_eq!(one, [0x80202020, 0xffffffff])?;

        let mut px = [0x20u8, 0x33, 0x44, 0, 0, 0x20, 0x55, 0x66];
        let alpha = [128u8, 255, 0, 0, 128, 0, 255];
        let mut neg_px = [0x10u8, 0x55, 0x66, 0, 0, 0x10, 0x33, 0];
        let neg_a = [128u8, 255, 128, 0, 128, 255, 128];
        let mut row1 = [0x20u8, 0x77, 0x88];
        let row1_a = [128u8, 255, 0];
        // SAFETY: Lock held; disjoint initialized rows (+-5/+-4) or 1 row (`row1`); guards return.
        unsafe {
            WebPMultRows(px.as_mut_ptr(), 5, alpha.as_ptr(), 4, 3, 2, 0);
            WebPMultRows(neg_px.as_mut_ptr().add(5), -5, neg_a.as_ptr().add(4), -4, 3, 2, 1);
            WebPMultRows(row1.as_mut_ptr(), 4096, row1_a.as_ptr(), 4096, 3, 1, 0);
            WebPMultRows(ptr::null_mut(), 4, row1_a.as_ptr(), 4, 3, 2, 0);
            WebPMultRows(row1.as_mut_ptr(), 4, ptr::null(), 4, 3, 2, 0);
            WebPMultRows(row1.as_mut_ptr(), 4096, row1_a.as_ptr(), 4096, 0, 2, 0);
            WebPMultRows(row1.as_mut_ptr(), 4096, row1_a.as_ptr(), 4096, 3, 0, 0);
        }
        verify_eq!(px, [0x10, 0x33, 0, 0, 0, 0x10, 0, 0x66])?;
        verify_eq!(neg_px, [0x20, 0x55, 0xcb, 0, 0, 0x20, 0x33, 0])?;
        verify_eq!(row1, [0x10, 0x77, 0])?;
        Ok(())
    }

    #[gtest]
    fn test_apply_alpha_multiply_tight_strides_and_guards() -> Result<()> {
        if !WEBP_NEON_OMIT_C_CODE {
            use premultiply_non_dithered::apply_alpha_multiply_rust as mult_rust;
            let mut rgba = [
                0x40, 0x80, 0xff, 0x80, 0x40, 0x80, 0xff, 0xff, 0, 0, 0, 0, 0x40, 0x80, 0xff, 0,
                0x20, 0x40, 0x60, 0x80,
            ];
            // SAFETY: `rgba` holds 2 rows of 8 bytes at stride 12.
            unsafe { mult_rust(rgba.as_mut_ptr(), 0, 2, 2, 12) };
            verify_eq!(
                rgba,
                [
                    0x20, 0x40, 0x80, 0x80, 0x40, 0x80, 0xff, 0xff, 0, 0, 0, 0, 0, 0, 0, 0, 0x10,
                    0x20, 0x30, 0x80
                ]
            )?;

            let mut neg = [0x80u8, 0x40, 0x80, 0xff, 0, 0, 0, 0, 0xff, 0x11, 0x22, 0x33];
            // SAFETY: Base at offset 8 holds 1 pixel (4B) at offset 0 and 1 pixel at offset -8.
            unsafe {
                let b = neg.as_mut_ptr().add(8);
                mult_rust(b, 1, 1, 2, -8);
                mult_rust(ptr::null_mut(), 0, 1, 1, 4);
                mult_rust(b, 0, 0, 2, 99);
                mult_rust(b, 0, 1, 0, 99);
            }
            verify_eq!(neg, [0x80, 0x20, 0x40, 0x80, 0, 0, 0, 0, 0xff, 0x11, 0x22, 0x33])?;
        }

        let (a, b, hi) = if cfg!(feature = "webp_swap_16bit_csp") {
            ([0x88u8, 0x84], [0x48u8, 0x42], [0, 0x12, 0, 0x34])
        } else {
            ([0x84u8, 0x88], [0x42u8, 0x48], [0x12, 0, 0x34, 0])
        };
        let mut buf16 = [a[0], a[1], hi[0], hi[1], 0, 0, a[0], a[1], hi[2], hi[3]];
        let mult16 = apply_alpha_multiply_16b_rust;
        // SAFETY: `buf16` holds 2 rows of 2 RGBA4444 pixels (4B/row) at stride 6.
        unsafe { mult16(buf16.as_mut_ptr(), 2, 2, 6) };
        verify_eq!(buf16, [b[0], b[1], 0, 0, 0, 0, b[0], b[1], 0, 0])?;

        let mut neg16 = [a[0], a[1], 0, 0, hi[0], hi[1]];
        // SAFETY: Base at offset 4 holds 2 rows of 1 pixel at stride -4; null/zero args are no-ops.
        unsafe {
            mult16(neg16.as_mut_ptr().add(4), 1, 2, -4);
            mult16(ptr::null_mut(), 1, 1, 2);
            mult16(neg16.as_mut_ptr(), 0, 2, 64);
            mult16(neg16.as_mut_ptr(), 1, 0, 64);
        }
        verify_eq!(neg16, [b[0], b[1], 0, 0, 0, 0])?;
        Ok(())
    }

    #[gtest]
    fn test_dispatch_and_extract_alpha_tight_strides_and_guards() -> Result<()> {
        if WEBP_NEON_OMIT_C_CODE {
            return Ok(());
        }
        let (da, ex, dg) = (dispatch_alpha_rust, extract_alpha_rust, dispatch_alpha_to_green_rust);
        let alpha_in = [0xffu8, 0x80, 0, 0, 0xff, 0xff];
        let mut rgba = [0x11u8; 20];
        // SAFETY: `rgba.add(3)` reaches exact end `rgba[19]` for 2 rows of 2 pixels at stride 12.
        verify_eq!(unsafe { da(alpha_in.as_ptr(), 4, 2, 2, rgba.as_mut_ptr().add(3), 12) }, 1)?;
        let got = [rgba[3], rgba[7], rgba[15], rgba[19], rgba[0], rgba[18]];
        verify_eq!(got, [0xff, 0x80, 0xff, 0xff, 0x11, 0x11])?;

        let mut alpha_out = [0u8; 6];
        // SAFETY: `rgba.add(3)` and `alpha_out` are disjoint and hold 2 rows at strides 12 and 4.
        verify_eq!(unsafe { ex(rgba.as_ptr().add(3), 12, 2, 2, alpha_out.as_mut_ptr(), 4) }, 0)?;
        verify_eq!(alpha_out, [0xff, 0x80, 0, 0, 0xff, 0xff])?;

        let opaque_in = [0xffu8, 0, 0, 0xff];
        let mut neg_rgba = [0x22u8; 16];
        let mut neg_out = [0u8; 4];
        // SAFETY: Negative-stride round-trip stays within `opaque_in`, `neg_rgba`, and `neg_out`.
        unsafe {
            let r_p = neg_rgba.as_mut_ptr().add(12);
            verify_eq!(da(opaque_in.as_ptr().add(3), -3, 1, 2, r_p, -12), 0)?;
            verify_eq!(ex(r_p, -12, 1, 2, neg_out.as_mut_ptr().add(3), -3), 1)?;
            verify_eq!(da(ptr::null(), 4, 1, 1, rgba.as_mut_ptr(), 4), 0)?;
            verify_eq!(da(alpha_in.as_ptr(), 4, 1, 0, ptr::null_mut(), 4), 0)?;
            verify_eq!(ex(ptr::null(), 4, 1, 1, alpha_out.as_mut_ptr(), 4), 1)?;
            verify_eq!(ex(rgba.as_ptr(), 4, 0, 1, ptr::null_mut(), 4), 1)?;
        }
        verify_eq!(neg_out, [0xff, 0, 0, 0xff])?;

        let mut dst_g = [0xffffffffu32; 6];
        // SAFETY: `alpha_in` (6B) and `dst_g` (6 u32s) hold 2 rows at strides 4B and 4 u32s.
        unsafe { dg(alpha_in.as_ptr(), 4, 2, 2, dst_g.as_mut_ptr(), 4) };
        verify_eq!(dst_g, [0xff00, 0x8000, 0xffffffff, 0xffffffff, 0xff00, 0xff00])?;

        let mut neg_g = [0xffffffffu32; 6];
        // SAFETY: Bases at offsets 4 and 4 stay in bounds for 2 rows at strides -4B and -4 u32s.
        unsafe {
            dg(alpha_in.as_ptr().add(4), -4, 2, 2, neg_g.as_mut_ptr().add(4), -4);
            dg(ptr::null(), 4, 2, 2, dst_g.as_mut_ptr(), 4);
            dg(alpha_in.as_ptr(), 4, 2, 2, ptr::null_mut(), 4);
            dg(alpha_in.as_ptr(), 4, 0, 2, dst_g.as_mut_ptr(), 99);
            dg(alpha_in.as_ptr(), 4, 2, 0, dst_g.as_mut_ptr(), 99);
        }
        verify_eq!(neg_g, [0xff00, 0x8000, 0xffffffff, 0xffffffff, 0xff00, 0xff00])?;
        Ok(())
    }
}
