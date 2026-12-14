// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! ARM NEON version of cost functions

#[cfg(target_feature = "neon")]
use super::cost::{get_residual_cost_with_simd, set_residual_coeffs_with, ResidualLevels};
#[cfg(target_feature = "neon")]
use crate::dsp::{replace_vp8_residual_cost, replace_vp8_set_residual_coeffs};
#[cfg(target_feature = "neon")]
use crate::enc::{VP8Residual, MAX_VARIABLE_LEVEL};
#[cfg(target_feature = "neon")]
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
#[inline(always)]
fn find_last_nonzero_neon(coeffs: &[i16; 16]) -> c_int {
    // SAFETY: `#[cfg(target_feature = "neon")]` enables NEON instructions; `coeffs` is `&[i16; 16]`
    // and `POSITION` is `[u8; 16]`, so all vector loads and lane reductions are within bounds.
    unsafe {
        let minus_one = vdupq_n_s16(-1);
        let coeffs_0 = vld1q_s16(coeffs.as_ptr());
        let coeffs_1 = vld1q_s16(coeffs.as_ptr().add(8));
        let eob_0 = vtstq_s16(coeffs_0, minus_one);
        let eob_1 = vtstq_s16(coeffs_1, minus_one);
        let eob = vcombine_u8(vqmovn_u16(eob_0), vqmovn_u16(eob_1));
        let masked = vandq_u8(eob, vld1q_u8(POSITION.as_ptr()));

        #[cfg(target_arch = "aarch64")]
        {
            vmaxvq_u8(masked) as c_int - 1
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let eob_8x8 = vmax_u8(vget_low_u8(masked), vget_high_u8(masked));
            let eob_16x8 = vmovl_u8(eob_8x8);
            let eob_16x4 = vmax_u16(vget_low_u16(eob_16x8), vget_high_u16(eob_16x8));
            let eob_32x4 = vmovl_u16(eob_16x4);
            let mut eob_32x2 = vmax_u32(vget_low_u32(eob_32x4), vget_high_u32(eob_32x4));
            eob_32x2 = vpmax_u32(eob_32x2, eob_32x2);

            let mut last: c_int = 0;
            vst1_lane_s32(&mut last, vreinterpret_s32_u32(eob_32x2), 0);
            last - 1
        }
    }
}

/// Finds the last non-zero coefficient in `coeffs[0..16]` and updates `res.last` and `res.coeffs`.
///
/// # Safety
///
/// Same preconditions as `cost::set_residual_coeffs_rust`, plus host NEON support.
#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn set_residual_coeffs_neon(
    coeffs: *const i16,    /* WEBP_RESTRICT */
    res: *mut VP8Residual, /* WEBP_RESTRICT */
) {
    // SAFETY: Caller upholds `set_residual_coeffs_with` preconditions and NEON support.
    unsafe { set_residual_coeffs_with(coeffs, res, find_last_nonzero_neon) };
}

#[cfg(target_feature = "neon")]
#[inline(always)]
fn precompute_residual_levels_neon(coeffs: &[i16; 16]) -> ResidualLevels {
    let mut levels = [0u8; 16];
    let mut ctxs = [0u8; 16];
    let mut abs_levels = [0u16; 16];
    // SAFETY: `#[cfg(target_feature = "neon")]` enables NEON instructions; `coeffs` is `&[i16; 16]`
    // and `ctxs`, `levels`, `abs_levels` are local 16-element arrays with valid vector stores.
    unsafe {
        // precompute clamped levels and contexts, packed to 8b.
        let cst2 = vdupq_n_u8(2);
        let cst67 = vdupq_n_u8(MAX_VARIABLE_LEVEL as u8);
        let c0 = vld1q_s16(coeffs.as_ptr());
        let c1 = vld1q_s16(coeffs.as_ptr().add(8));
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
    ResidualLevels { ctxs, levels, abs_levels }
}

/// Computes the residual bit cost using NEON level precomputation.
///
/// # Safety
///
/// Same preconditions as `cost::get_residual_cost_rust`, plus host NEON support.
#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn get_residual_cost_neon(ctx0: c_int, res: *const VP8Residual) -> c_int {
    // SAFETY: Caller upholds `get_residual_cost_with_simd` preconditions and NEON support.
    unsafe { get_residual_cost_with_simd(ctx0, res, precompute_residual_levels_neon) }
}

//------------------------------------------------------------------------------
// Entry point

/// Installs the NEON implementations of `VP8SetResidualCoeffs` and `VP8GetResidualCost`.
///
/// # Safety
///
/// Callers must ensure this is only invoked on a host CPU supporting NEON.
#[cfg(target_feature = "neon")]
pub unsafe fn VP8EncDspCostInitNEON() {
    // SAFETY: `#[cfg(target_feature = "neon")]` and `# Safety` ensure host NEON support.
    unsafe { replace_vp8_set_residual_coeffs(Some(set_residual_coeffs_neon)) };
    // SAFETY: `#[cfg(target_feature = "neon")]` and `# Safety` ensure host NEON support.
    unsafe { replace_vp8_residual_cost(Some(get_residual_cost_neon)) };
}

/// No-op fallback when compiled without NEON target features.
///
/// # Safety
///
/// Matches the `VP8EncDspCostInitNEON` signature; performs no operations.
#[cfg(not(target_feature = "neon"))]
pub unsafe fn VP8EncDspCostInitNEON() {}

// This test module is added as a part of the Rust port.
#[cfg(test)]
#[cfg(target_feature = "neon")]
mod tests {
    use super::super::cost::{get_residual_cost_rust, set_residual_coeffs_rust};
    use super::{get_residual_cost_neon, set_residual_coeffs_neon, VP8EncDspCostInitNEON};
    use crate::dec::{NUM_BANDS, NUM_CTX};
    use crate::dsp::{
        get_vp8_residual_cost, get_vp8_set_residual_coeffs, replace_vp8_residual_cost,
        replace_vp8_set_residual_coeffs, VP8GetResidualCostFunc, VP8SetResidualCoeffsFunc,
        COST_TEST_LOCK, VP8_ENC_BANDS, VP8_LEVEL_FIXED_COSTS,
    };
    use crate::enc::{vp8_bit_cost, ProbaArray, VP8Residual, MAX_LEVEL, MAX_VARIABLE_LEVEL};
    use googletest::prelude::*;
    use libc::c_int;
    use std::array;
    use std::ptr;

    #[gtest]
    fn test_vp8_enc_dsp_cost_init_neon() {
        let _lock = COST_TEST_LOCK.lock().expect("COST_TEST_LOCK poisoned");
        struct RestoreCostFuncs(VP8SetResidualCoeffsFunc, VP8GetResidualCostFunc);
        impl Drop for RestoreCostFuncs {
            fn drop(&mut self) {
                // SAFETY: `COST_TEST_LOCK` remains held until drop completes.
                unsafe {
                    replace_vp8_set_residual_coeffs(self.0);
                    replace_vp8_residual_cost(self.1);
                }
            }
        }
        let _restore = RestoreCostFuncs(get_vp8_set_residual_coeffs(), get_vp8_residual_cost());
        unsafe {
            replace_vp8_set_residual_coeffs(None);
            replace_vp8_residual_cost(None);

            VP8EncDspCostInitNEON();

            expect_true!(get_vp8_set_residual_coeffs().is_some());
            expect_true!(get_vp8_residual_cost().is_some());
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
        let cost_table_ptr = cost_table.as_mut_ptr();
        let mut costs_arr: [[*mut u16; 3]; 16] = [[cost_table_ptr; 3]; 16];

        let res = VP8Residual {
            coeffs: coeffs.as_ptr(),
            prob: prob_arr.as_mut_ptr(),
            costs: costs_arr.as_mut_ptr(),
            first: 0,
            last: 1,
            coeff_type: 0,
            stats: ptr::null_mut(),
        };

        // SAFETY: `mod tests` is compiled under `#[cfg(target_feature = "neon")]` for execution on
        // a NEON-capable target. `res` is a non-null, aligned, initialized local unmutated during
        // the call; `prob_arr` (`16 >= NUM_BANDS` `ProbaArray`s), `coeffs` (16 `i16`s), and
        // `costs_arr` (16 rows of `3 == NUM_CTX` pointers) are each aligned, initialized, single
        // live stack allocations (`<= isize::MAX` bytes) unmutated during the call. Every slot of
        // `costs_arr` copies `cost_table_ptr`, derived once from the aligned, initialized
        // `MAX_VARIABLE_LEVEL + 1` (68) element `cost_table` (136 bytes `<= isize::MAX`) with no
        // subsequent borrow, write, or concurrent access.
        let cost = unsafe { get_residual_cost_neon(0, &res) };
        let expected_cost =
            vp8_bit_cost(1, 100) + 2 * VP8_LEVEL_FIXED_COSTS[1] as c_int + vp8_bit_cost(0, 50);
        expect_eq!(cost, expected_cost);
    }

    #[gtest]
    fn test_residual_cost_neon_i16_min_and_above_max_level_parity() {
        let coeffs: [i16; 16] =
            [i16::MIN, i16::MAX, 3000, -(MAX_LEVEL as i16 + 1), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut prob_arr: [ProbaArray; NUM_BANDS as usize] = [[[96; 11]; 3]; NUM_BANDS as usize];
        prob_arr[0][0][0] = 100;
        prob_arr[usize::from(VP8_ENC_BANDS[4])][2][0] = 50;

        let mut cost_table: [u16; MAX_VARIABLE_LEVEL + 1] = array::from_fn(|i| (i * 3) as u16);
        let mut costs_arr: [[*mut u16; NUM_CTX as usize]; 16] =
            [[cost_table.as_mut_ptr(); NUM_CTX as usize]; 16];

        let prob_ptr = prob_arr.as_mut_ptr();
        let costs_ptr = costs_arr.as_mut_ptr();
        let mut res_neon =
            VP8Residual { prob: prob_ptr, costs: costs_ptr, ..VP8Residual::default() };
        let mut res_rust =
            VP8Residual { prob: prob_ptr, costs: costs_ptr, ..VP8Residual::default() };

        // SAFETY: `coeffs` has 16 elements and `res_neon`/`res_rust` are initialized and disjoint.
        unsafe {
            set_residual_coeffs_neon(coeffs.as_ptr(), &mut res_neon);
            set_residual_coeffs_rust(coeffs.as_ptr(), &mut res_rust);
        }
        expect_eq!(res_neon.last, 3);
        expect_eq!(res_neon.last, res_rust.last);

        // SAFETY: `res_neon` and `res_rust` point to live `prob` (`NUM_BANDS`), `coeffs`, `costs`.
        let neon_cost = unsafe { get_residual_cost_neon(0, &res_neon) };
        // SAFETY: Same preconditions as above.
        let rust_cost = unsafe { get_residual_cost_rust(0, &res_rust) };
        expect_eq!(neon_cost, rust_cost);
    }

    #[gtest]
    fn test_residual_cost_and_set_coeffs_neon_boundary_guards() {
        let mut prob_arr: [ProbaArray; NUM_BANDS as usize] = [[[0; 11]; 3]; NUM_BANDS as usize];
        prob_arr[0][0][0] = 128;
        prob_arr[usize::from(VP8_ENC_BANDS[10])][1][0] = 77;
        let coeffs: [i16; 16] = [i16::MIN, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut table: [u16; MAX_VARIABLE_LEVEL + 1] = [5; MAX_VARIABLE_LEVEL + 1];
        let mut costs_arr: [[*mut u16; NUM_CTX as usize]; 16] =
            [[table.as_mut_ptr(); NUM_CTX as usize]; 16];

        // SAFETY: Null/invalid boundary paths return early without dereferencing out of bounds.
        unsafe {
            expect_eq!(get_residual_cost_neon(0, ptr::null()), 0);
            expect_eq!(get_residual_cost_neon(-1, &VP8Residual::default()), 0);
            expect_eq!(get_residual_cost_neon(3, &VP8Residual::default()), 0);
            expect_eq!(
                get_residual_cost_neon(0, &VP8Residual { last: -1, ..VP8Residual::default() }),
                0
            );

            let empty_res = VP8Residual {
                first: 10,
                last: -1,
                prob: prob_arr.as_mut_ptr(),
                ..VP8Residual::default()
            };
            expect_eq!(get_residual_cost_neon(1, &empty_res), vp8_bit_cost(0, 77));

            let bad_first = VP8Residual {
                first: 16,
                last: -1,
                prob: prob_arr.as_mut_ptr(),
                ..VP8Residual::default()
            };
            expect_eq!(get_residual_cost_neon(0, &bad_first), 0);

            let bad_last = VP8Residual {
                first: 2,
                last: 1,
                prob: prob_arr.as_mut_ptr(),
                coeffs: coeffs.as_ptr(),
                costs: costs_arr.as_mut_ptr(),
                ..VP8Residual::default()
            };
            expect_eq!(get_residual_cost_neon(0, &bad_last), 0);

            let null_coeffs = VP8Residual {
                last: 0,
                prob: prob_arr.as_mut_ptr(),
                costs: costs_arr.as_mut_ptr(),
                ..VP8Residual::default()
            };
            expect_eq!(get_residual_cost_neon(0, &null_coeffs), 0);

            let mut res = VP8Residual::default();
            set_residual_coeffs_neon(ptr::null(), &mut res);
            set_residual_coeffs_neon(coeffs.as_ptr(), ptr::null_mut());
        }
    }
}
