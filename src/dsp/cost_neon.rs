// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! ARM NEON version of cost functions

use crate::dsp::{VP8GetResidualCost, VP8SetResidualCoeffs, VP8_ENC_BANDS, VP8_LEVEL_FIXED_COSTS};
use crate::enc::{vp8_bit_cost, VP8Residual, MAX_VARIABLE_LEVEL};
use libc::c_int;
#[cfg(target_feature = "neon")]
use std::arch::aarch64::{
    vabsq_s16, vandq_u8, vcombine_u8, vdupq_n_s16, vdupq_n_u8, vget_high_u16, vget_high_u32,
    vget_high_u8, vget_low_u16, vget_low_u32, vget_low_u8, vld1q_s16, vld1q_u8, vmax_u16, vmax_u32,
    vmax_u8, vmaxvq_u8, vminq_u8, vmovl_u16, vmovl_u8, vpmax_u32, vqmovn_u16, vreinterpret_s32_u32,
    vreinterpretq_u16_s16, vst1_lane_s32, vst1q_u16, vst1q_u8, vtstq_s16,
};

#[cfg(target_feature = "neon")]
const POSITION: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];

#[cfg(target_feature = "neon")]
unsafe fn set_residual_coeffs_neon(
    coeffs: *const i16,    /* WEBP_RESTRICT */
    res: *mut VP8Residual, /* WEBP_RESTRICT */
) {
    unsafe {
        let minus_one = vdupq_n_s16(-1);
        let coeffs_0 = vld1q_s16(coeffs);
        let coeffs_1 = vld1q_s16(coeffs.add(8));
        let eob_0 = vtstq_s16(coeffs_0, minus_one);
        let eob_1 = vtstq_s16(coeffs_1, minus_one);
        let eob = vcombine_u8(vqmovn_u16(eob_0), vqmovn_u16(eob_1));
        let masked = vandq_u8(eob, vld1q_u8(POSITION.as_ptr()));

        #[cfg(target_arch = "aarch64")]
        {
            (*res).last = vmaxvq_u8(masked) as c_int - 1;
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let eob_8x8 = vmax_u8(vget_low_u8(masked), vget_high_u8(masked));
            let eob_16x8 = vmovl_u8(eob_8x8);
            let eob_16x4 = vmax_u16(vget_low_u16(eob_16x8), vget_high_u16(eob_16x8));
            let eob_32x4 = vmovl_u16(eob_16x4);
            let mut eob_32x2 = vmax_u32(vget_low_u32(eob_32x4), vget_high_u32(eob_32x4));
            eob_32x2 = vpmax_u32(eob_32x2, eob_32x2);

            vst1_lane_s32(&mut (*res).last, vreinterpret_s32_u32(eob_32x2), 0);
            (*res).last -= 1;
        }

        (*res).coeffs = coeffs;
    }
}

#[cfg(target_feature = "neon")]
unsafe fn get_residual_cost_neon(ctx0: c_int, res: *const VP8Residual) -> c_int {
    unsafe {
        let mut levels = [0u8; 16];
        let mut ctxs = [0u8; 16];
        let mut abs_levels = [0u16; 16];
        let mut n = (*res).first;
        // should be prob[VP8_ENC_BANDS[n]], but it's equivalent for n=0 or 1
        let p0 = (*(*res).prob.add(n as usize))[ctx0 as usize][0];
        let costs = (*res).costs;
        let mut t = (*costs.add(n as usize))[ctx0 as usize];
        // bit_cost(1, p0) is already incorporated in t[] tables, but only if ctx != 0
        // (as required by the syntax). For ctx0 == 0, we need to add it here or it'll
        // be missing during the loop.
        let mut cost = if ctx0 == 0 { vp8_bit_cost(1, p0) } else { 0 };

        if (*res).last < 0 {
            return vp8_bit_cost(0, p0);
        }

        {
            // precompute clamped levels and contexts, packed to 8b.
            let cst2 = vdupq_n_u8(2);
            let cst67 = vdupq_n_u8(MAX_VARIABLE_LEVEL as u8);
            let c0 = vld1q_s16((*res).coeffs);
            let c1 = vld1q_s16((*res).coeffs.add(8));
            let e0 = vreinterpretq_u16_s16(vabsq_s16(c0));
            let e1 = vreinterpretq_u16_s16(vabsq_s16(c1));
            let f = vcombine_u8(vqmovn_u16(e0), vqmovn_u16(e1));
            let g = vminq_u8(f, cst2); // context = 0,1,2
            let h = vminq_u8(f, cst67); // clamp_level in [0..67]

            vst1q_u8(ctxs.as_mut_ptr(), g);
            vst1q_u8(levels.as_mut_ptr(), h);

            vst1q_u16(abs_levels.as_mut_ptr(), e0);
            vst1q_u16(abs_levels.as_mut_ptr().add(8), e1);
        }
        while n < (*res).last {
            let ctx = ctxs[n as usize];
            let level = levels[n as usize];
            let flevel = abs_levels[n as usize]; // full level
            cost +=
                VP8_LEVEL_FIXED_COSTS[flevel as usize] as c_int + *t.add(level as usize) as c_int; // simplified VP8LevelCost()
            t = (*costs.add(n as usize + 1))[ctx as usize];
            n += 1
        }
        // Last coefficient is always non-zero
        {
            let level = levels[n as usize];
            let flevel = abs_levels[n as usize];
            debug_assert!(flevel != 0);
            cost +=
                VP8_LEVEL_FIXED_COSTS[flevel as usize] as c_int + *t.add(level as usize) as c_int;
            if n < 15 {
                let b = VP8_ENC_BANDS[n as usize + 1];
                let ctx = ctxs[n as usize];
                let last_p0 = (*(*res).prob.add(b as usize))[ctx as usize][0];
                cost += vp8_bit_cost(0, last_p0);
            }
        }
        cost
    }
}

//------------------------------------------------------------------------------
// Entry point

#[cfg(target_feature = "neon")]
pub unsafe fn VP8EncDspCostInitNEON() {
    unsafe {
        VP8SetResidualCoeffs = Some(set_residual_coeffs_neon);
        VP8GetResidualCost = Some(get_residual_cost_neon);
    }
}

#[cfg(not(target_feature = "neon"))]
pub unsafe fn VP8EncDspCostInitNEON() {}

// This test module is added as a part of the Rust port.
#[cfg(test)]
#[cfg(target_feature = "neon")]
mod tests {
    use super::{get_residual_cost_neon, set_residual_coeffs_neon, VP8EncDspCostInitNEON};
    use crate::dsp::{
        VP8GetResidualCost, VP8SetResidualCoeffs, VP8_ENC_BANDS, VP8_LEVEL_FIXED_COSTS,
    };
    use crate::enc::{vp8_bit_cost, ProbaArray, VP8Residual, MAX_VARIABLE_LEVEL};
    use googletest::prelude::*;
    use libc::c_int;
    use std::ptr;

    #[gtest]
    fn test_vp8_enc_dsp_cost_init_neon() {
        unsafe {
            VP8SetResidualCoeffs = None;
            VP8GetResidualCost = None;

            VP8EncDspCostInitNEON();

            expect_true!((*&raw const VP8SetResidualCoeffs).is_some());
            expect_true!((*&raw const VP8GetResidualCost).is_some());
        }
    }

    #[gtest]
    fn test_set_residual_coeffs_all_zero() {
        let coeffs = [0i16; 16];
        let mut res = VP8Residual {
            coeffs: ptr::null(),
            prob: ptr::null_mut(),
            costs: ptr::null_mut(),
            first: 0,
            last: 0,
            coeff_type: 0,
            stats: ptr::null_mut(),
        };
        unsafe {
            set_residual_coeffs_neon(coeffs.as_ptr(), &mut res);
        }
        expect_eq!(res.last, -1);
        expect_eq!(res.coeffs, coeffs.as_ptr());
    }

    #[gtest]
    fn test_set_residual_coeffs_last_nonzero() {
        let mut coeffs = [0i16; 16];
        coeffs[5] = 10;
        coeffs[14] = -1;
        let mut res = VP8Residual {
            coeffs: ptr::null(),
            prob: ptr::null_mut(),
            costs: ptr::null_mut(),
            first: 0,
            last: 0,
            coeff_type: 0,
            stats: ptr::null_mut(),
        };
        unsafe {
            set_residual_coeffs_neon(coeffs.as_ptr(), &mut res);
        }
        expect_eq!(res.last, 14);
        expect_eq!(res.coeffs, coeffs.as_ptr());
    }

    #[gtest]
    fn test_get_residual_cost_no_coeffs() {
        let mut prob_arr: [ProbaArray; 16] = [[[0; 11]; 3]; 16];
        prob_arr[0][0][0] = 128;
        let mut costs_arr: [[*mut u16; 3]; 16] = [[ptr::null_mut(); 3]; 16];
        let res = VP8Residual {
            coeffs: ptr::null(),
            prob: prob_arr.as_mut_ptr(),
            costs: costs_arr.as_mut_ptr(),
            first: 0,
            last: -1,
            coeff_type: 0,
            stats: ptr::null_mut(),
        };
        let cost = unsafe { get_residual_cost_neon(0, &res) };
        expect_eq!(cost, vp8_bit_cost(0, 128));
    }

    #[gtest]
    fn test_get_residual_cost_simple() {
        let coeffs: [i16; 16] = [1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut prob_arr: [ProbaArray; 16] = [[[0; 11]; 3]; 16];
        prob_arr[0][0][0] = 100;
        let band2 = VP8_ENC_BANDS[1 + 1] as usize;
        prob_arr[band2][1][0] = 50;

        let mut cost_table: [u16; MAX_VARIABLE_LEVEL + 1] = [0; MAX_VARIABLE_LEVEL + 1];
        let mut costs_arr: [[*mut u16; 3]; 16] = [[ptr::null_mut(); 3]; 16];
        for i in 0..16 {
            for j in 0..3 {
                costs_arr[i][j] = cost_table.as_mut_ptr();
            }
        }

        let res = VP8Residual {
            coeffs: coeffs.as_ptr(),
            prob: prob_arr.as_mut_ptr(),
            costs: costs_arr.as_mut_ptr(),
            first: 0,
            last: 1,
            coeff_type: 0,
            stats: ptr::null_mut(),
        };

        let cost = unsafe { get_residual_cost_neon(0, &res) };
        let expected_cost = unsafe {
            vp8_bit_cost(1, 100) + 2 * VP8_LEVEL_FIXED_COSTS[1] as c_int + vp8_bit_cost(0, 50)
        };
        expect_eq!(cost, expected_cost);
    }
}
