// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! distortion calculation

use crate::dsp::{
    get_vp8_cpu_info, CPUFeature, VP8AccumulateSSEFunc, VP8DistoStats, VP8SSIMDspInitSSE2,
    VP8SSIMGetClippedFunc, VP8SSIMGetFunc, VP8_SSIM_KERNEL,
};
use crate::webp_dsp_init_func;
use libc::{c_double, c_int, c_void, ptrdiff_t};

//------------------------------------------------------------------------------

// SSIM / PSNR

/// hat-shaped filter. Sum of coefficients is equal to 16.
#[cfg(not(feature = "webp_reduce_size"))]
const WEIGHT: [u32; (2 * VP8_SSIM_KERNEL + 1) as usize] = [1, 2, 3, 4, 3, 2, 1];
#[cfg(not(feature = "webp_reduce_size"))]
const WEIGHT_SUM: u32 = 16 * 16; // sum{WEIGHT}^2

#[inline(always)]
#[cfg(not(feature = "webp_reduce_size"))]
fn ssim_calculation(stats: &VP8DistoStats, n: u32 /* num samples */) -> c_double {
    let w2 = n * n;
    let c1 = 20 * w2;
    let c2 = 60 * w2;
    let c3 = 8 * 8 * w2; // 'dark' limit ~= 6
    let xmxm = (stats.xm as u64) * (stats.xm as u64);
    let ymym = (stats.ym as u64) * (stats.ym as u64);
    if xmxm + ymym >= (c3 as u64) {
        let xmym = (stats.xm as i64) * (stats.ym as i64);
        let sxy = (stats.xym as i64) * (n as i64) - xmym; // can be negative
        let sxx = (stats.xxm as u64) * (n as u64) - xmxm;
        let syy = (stats.yym as u64) * (n as u64) - ymym;
        // we descale by 8 to prevent overflow during the fnum/fden multiply.
        let num_s = (2 * (if sxy < 0 { 0 } else { sxy }) as u64 + c2 as u64) >> 8;
        let den_s = (sxx + syy + c2 as u64) >> 8;
        let fnum = (2 * xmym as u64 + c1 as u64) * num_s;
        let fden = (xmxm + ymym + c1 as u64) * den_s;
        let r = (fnum as f64) / (fden as f64);
        debug_assert!(r >= 0.0 && r <= 1.0);
        return r;
    }
    1.0 // area is too dark to contribute meaningfully
}

/// Compute the final SSIM value
/// The non-clipped version assumes stats->w = (2 * VP8_SSIM_KERNEL + 1)^2.
#[cfg(not(feature = "webp_reduce_size"))]
pub fn VP8SSIMFromStats(stats: &VP8DistoStats) -> c_double {
    ssim_calculation(stats, WEIGHT_SUM)
}

/// Compute the final SSIM value
#[cfg(not(feature = "webp_reduce_size"))]
pub fn VP8SSIMFromStatsClipped(stats: &VP8DistoStats) -> c_double {
    ssim_calculation(stats, stats.w)
}

#[cfg(not(feature = "webp_reduce_size"))]
unsafe fn ssim_get_clipped_rust(
    mut src1: *const u8,
    stride1: ptrdiff_t,
    mut src2: *const u8,
    stride2: ptrdiff_t,
    xo: c_int,
    yo: c_int,
    w: c_int,
    h: c_int,
) -> c_double {
    unsafe {
        let mut stats = VP8DistoStats { w: 0, xm: 0, ym: 0, xxm: 0, xym: 0, yym: 0 };
        let ymin = (yo - VP8_SSIM_KERNEL).max(0);
        let ymax = (yo + VP8_SSIM_KERNEL).min(h - 1);
        let xmin = (xo - VP8_SSIM_KERNEL).max(0);
        let xmax = (xo + VP8_SSIM_KERNEL).min(w - 1);
        src1 = src1.offset(ymin as isize * stride1);
        src2 = src2.offset(ymin as isize * stride2);
        for y in ymin..=ymax {
            for x in xmin..=xmax {
                let w = WEIGHT[(VP8_SSIM_KERNEL + x - xo) as usize]
                    * WEIGHT[(VP8_SSIM_KERNEL + y - yo) as usize];
                let s1 = *src1.offset(x as isize) as u32;
                let s2 = *src2.offset(x as isize) as u32;
                stats.w += w;
                stats.xm += w * s1;
                stats.ym += w * s2;
                stats.xxm += w * s1 * s1;
                stats.xym += w * s1 * s2;
                stats.yym += w * s2 * s2;
            }
            src1 = src1.wrapping_offset(stride1);
            src2 = src2.wrapping_offset(stride2);
        }
        VP8SSIMFromStatsClipped(&stats)
    }
}

#[cfg(not(feature = "webp_reduce_size"))]
unsafe fn ssim_get_rust(
    mut src1: *const u8,
    stride1: ptrdiff_t,
    mut src2: *const u8,
    stride2: ptrdiff_t,
) -> c_double {
    unsafe {
        let mut stats = VP8DistoStats { w: 0, xm: 0, ym: 0, xxm: 0, xym: 0, yym: 0 };
        for y in 0..=(2 * VP8_SSIM_KERNEL) {
            for x in 0..=(2 * VP8_SSIM_KERNEL) {
                let w = WEIGHT[x as usize] * WEIGHT[y as usize];
                let s1 = *src1.offset(x as isize) as u32;
                let s2 = *src2.offset(x as isize) as u32;
                stats.xm += w * s1;
                stats.ym += w * s2;
                stats.xxm += w * s1 * s1;
                stats.xym += w * s1 * s2;
                stats.yym += w * s2 * s2;
            }
            src1 = src1.wrapping_offset(stride1);
            src2 = src2.wrapping_offset(stride2);
        }
        VP8SSIMFromStats(&stats)
    }
}

//------------------------------------------------------------------------------

#[cfg(not(feature = "webp_disable_stats"))]
unsafe fn accumulate_sse_rust(src1: *const u8, src2: *const u8, len: c_int) -> u32 {
    unsafe {
        let mut sse2: u32 = 0;
        debug_assert!(len <= 65535); // to ensure that accumulation fits within uint32_t
        for i in 0..len {
            let diff = *src1.offset(i as isize) as i32 - *src2.offset(i as isize) as i32;
            sse2 = sse2.wrapping_add((diff * diff) as u32);
        }
        sse2
    }
}

//------------------------------------------------------------------------------

/// unclipped / unchecked
#[cfg(not(feature = "webp_reduce_size"))]
pub static mut VP8SSIMGet: VP8SSIMGetFunc = None;

/// with clipping
#[cfg(not(feature = "webp_reduce_size"))]
pub static mut VP8SSIMGetClipped: VP8SSIMGetClippedFunc = None;

#[cfg(not(feature = "webp_disable_stats"))]
pub static mut VP8AccumulateSSE: VP8AccumulateSSEFunc = None;

/// must be called before using any of the above directly
pub unsafe fn VP8SSIMDspInit() {
    vp8_ssim_dsp_init();
}

webp_dsp_init_func!(vp8_ssim_dsp_init, {
    unsafe {
        #[cfg(not(feature = "webp_reduce_size"))]
        {
            std::ptr::write(&raw mut VP8SSIMGetClipped, Some(ssim_get_clipped_rust));
            std::ptr::write(&raw mut VP8SSIMGet, Some(ssim_get_rust));
        }

        #[cfg(not(feature = "webp_disable_stats"))]
        {
            std::ptr::write(&raw mut VP8AccumulateSSE, Some(accumulate_sse_rust));
        }

        if let Some(get_cpu_info) = get_vp8_cpu_info() {
            if get_cpu_info(CPUFeature::Sse2) != 0 {
                VP8SSIMDspInitSSE2();
            }
        }
    }
});

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    #[cfg(not(feature = "webp_reduce_size"))]
    fn test_ssim_calculation() -> Result<()> {
        // Test with empty stats
        let stats = VP8DistoStats { w: 0, xm: 0, ym: 0, xxm: 0, xym: 0, yym: 0 };
        // Should return 1.0 for dark/empty
        verify_eq!(ssim_calculation(&stats, 100), 1.0)?;

        // Test with some values
        let stats =
            VP8DistoStats { w: 16 * 16, xm: 1000, ym: 1000, xxm: 200000, xym: 100000, yym: 200000 };
        let ssim = ssim_calculation(&stats, 16 * 16);
        verify_eq!(ssim, 1.0)?;
        Ok(())
    }

    #[gtest]
    #[cfg(not(feature = "webp_disable_stats"))]
    fn test_accumulate_sse() -> Result<()> {
        let data1 = [10u8, 20, 30, 40];
        let data2 = [12u8, 18, 30, 45];
        // Diffs: -2, 2, 0, -5
        // Squared: 4, 4, 0, 25
        // Sum: 33
        unsafe {
            let sse = accumulate_sse_rust(data1.as_ptr(), data2.as_ptr(), 4);
            verify_eq!(sse, 33)?;
        }

        Ok(())
    }

    #[gtest]
    #[cfg(not(feature = "webp_reduce_size"))]
    fn test_ssim_from_stats() -> Result<()> {
        let stats = VP8DistoStats { w: 256, xm: 100, ym: 100, xxm: 1000, xym: 500, yym: 1000 };
        let ssim = VP8SSIMFromStats(&stats);
        verify_eq!(ssim, 1.0)?;
        Ok(())
    }

    #[gtest]
    #[cfg(not(feature = "webp_reduce_size"))]
    fn test_ssim_from_stats_clipped() -> Result<()> {
        let stats = VP8DistoStats { w: 100, xm: 50, ym: 50, xxm: 500, xym: 250, yym: 500 };
        let ssim = VP8SSIMFromStatsClipped(&stats);
        verify_eq!(ssim, 1.0)?;
        Ok(())
    }

    #[gtest]
    #[cfg(not(feature = "webp_reduce_size"))]
    fn test_ssim_get_clipped_c() -> Result<()> {
        let width = 8;
        let height = 8;
        let stride: ptrdiff_t = 8;
        let src1 = vec![128u8; (stride as usize) * (height as usize)];
        let src2 = vec![128u8; (stride as usize) * (height as usize)];

        unsafe {
            // Test center
            let ssim = ssim_get_clipped_rust(
                src1.as_ptr(),
                stride,
                src2.as_ptr(),
                stride,
                4,
                4,
                width,
                height,
            );
            verify_eq!(ssim, 1.0)?;

            // Test boundary
            let ssim_boundary = ssim_get_clipped_rust(
                src1.as_ptr(),
                stride,
                src2.as_ptr(),
                stride,
                0,
                0,
                width,
                height,
            );
            verify_eq!(ssim_boundary, 1.0)?;
        }
        Ok(())
    }

    #[gtest]
    #[cfg(not(feature = "webp_reduce_size"))]
    fn test_ssim_get_c() -> Result<()> {
        // Kernel size is 2 * VP8_SSIM_KERNEL + 1 = 7.
        // We need at least 7x7 buffer.
        let width = 8;
        let height = 8;
        let stride: ptrdiff_t = 8;
        let src1 = vec![10u8; (stride as usize) * (height as usize)];
        let mut src2 = vec![10u8; (stride as usize) * (height as usize)];
        // Introduce some difference
        src2[0] = 20;

        unsafe {
            let ssim = ssim_get_rust(src1.as_ptr(), stride, src2.as_ptr(), stride);
            verify_that!(ssim, approx_eq(0.9935890965535383))?;
        }
        Ok(())
    }
}
