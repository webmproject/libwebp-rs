// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE2 version of cost functions

use crate::dsp::{VP8GetResidualCost, VP8SetResidualCoeffs, VP8_ENC_BANDS, VP8_LEVEL_FIXED_COSTS};
use crate::enc::{vp8_bit_cost, VP8Residual, MAX_VARIABLE_LEVEL};
use crate::utils::BitsLog2Floor;
use libc::c_int;
#[cfg(target_feature = "sse2")]
use std::arch::x86_64::{
    __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_max_epi16, _mm_min_epu8, _mm_movemask_epi8,
    _mm_packs_epi16, _mm_set1_epi8, _mm_setzero_si128, _mm_storeu_si128, _mm_sub_epi16,
};

//------------------------------------------------------------------------------

#[cfg(target_feature = "sse2")]
unsafe fn set_residual_coeffs_sse2(
    coeffs: *const i16,    /* WEBP_RESTRICT */
    res: *mut VP8Residual, /* WEBP_RESTRICT */
) {
    unsafe {
        let c0 = _mm_loadu_si128(coeffs.add(0) as *const __m128i);
        let c1 = _mm_loadu_si128(coeffs.add(8) as *const __m128i);
        // Use SSE2 to compare 16 values with a single instruction.
        let zero = _mm_setzero_si128();
        let m0 = _mm_packs_epi16(c0, c1);
        let m1 = _mm_cmpeq_epi8(m0, zero);
        // Get the comparison results as a bitmask into 16bits. Negate the mask to get
        // the position of entries that are not equal to zero. We don't need to mask
        // out least significant bits according to res->first, since coeffs[0] is 0
        // if res->first > 0.
        let mask = 0x0000ffff ^ _mm_movemask_epi8(m1) as u32;
        // The position of the most significant non-zero bit indicates the position of
        // the last non-zero value.
        debug_assert!((*res).first == 0 || *coeffs == 0);
        (*res).last = if mask != 0 { BitsLog2Floor(mask) } else { -1 };
        (*res).coeffs = coeffs;
    }
}

#[cfg(target_feature = "sse2")]
unsafe fn get_residual_cost_sse2(ctx0: c_int, res: *const VP8Residual) -> c_int {
    unsafe {
        let mut levels: [u8; 16] = [0; 16];
        let mut ctxs: [u8; 16] = [0; 16];
        let mut abs_levels: [u16; 16] = [0; 16];
        let mut n = (*res).first;
        // should be prob[VP8_ENC_BANDS[n]], but it's equivalent for n=0 or 1
        let p0 = (*(*res).prob.add(n as usize))[ctx0 as usize][0];
        let costs = (*res).costs;
        let mut t = (*costs.add(n as usize))[ctx0 as usize];
        // bit_cost(1, p0) is already incorporated in t[] tables, but only if ctx != 0
        // (as required by the syntax). For ctx0 == 0, we need to add it here or it'll
        // be missing during the loop.
        let mut cost = if (ctx0 == 0) { vp8_bit_cost(1, p0) } else { 0 };

        if (*res).last < 0 {
            return vp8_bit_cost(0, p0);
        }

        {
            // precompute clamped levels and contexts, packed to 8b.
            let zero = _mm_setzero_si128();
            let k_cst2 = _mm_set1_epi8(2);
            let k_cst67 = _mm_set1_epi8(MAX_VARIABLE_LEVEL as i8);
            let c0 = _mm_loadu_si128((*res).coeffs as *const __m128i);
            let c1 = _mm_loadu_si128((*res).coeffs.add(8) as *const __m128i);
            let d0 = _mm_sub_epi16(zero, c0);
            let d1 = _mm_sub_epi16(zero, c1);
            let e0 = _mm_max_epi16(c0, d0); // abs(v), 16b
            let e1 = _mm_max_epi16(c1, d1);
            let f = _mm_packs_epi16(e0, e1);
            let g = _mm_min_epu8(f, k_cst2); // context = 0,1,2
            let h = _mm_min_epu8(f, k_cst67); // clamp_level in [0..67]

            _mm_storeu_si128(ctxs.as_mut_ptr() as *mut __m128i, g);
            _mm_storeu_si128(levels.as_mut_ptr() as *mut __m128i, h);

            _mm_storeu_si128(abs_levels.as_mut_ptr() as *mut __m128i, e0);
            _mm_storeu_si128(abs_levels.as_mut_ptr().add(8) as *mut __m128i, e1);
        }
        while n < (*res).last {
            let ctx = ctxs[n as usize];
            let level = levels[n as usize];
            let flevel = abs_levels[n as usize]; // full level
            cost +=
                VP8_LEVEL_FIXED_COSTS[flevel as usize] as c_int + (*t.add(level as usize)) as c_int; // simplified VP8LevelCost()
            t = (*costs.add(n as usize + 1))[ctx as usize];
            n += 1;
        }
        // Last coefficient is always non-zero
        {
            let level = levels[n as usize];
            let flevel = abs_levels[n as usize];
            debug_assert!(flevel != 0);
            cost +=
                VP8_LEVEL_FIXED_COSTS[flevel as usize] as c_int + (*t.add(level as usize)) as c_int;
            if (n < 15) {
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

#[cfg(target_feature = "sse2")]
pub unsafe fn VP8EncDspCostInitSSE2() {
    unsafe {
        VP8SetResidualCoeffs = Some(set_residual_coeffs_sse2);
        VP8GetResidualCost = Some(get_residual_cost_sse2);
    }
}

#[cfg(not(target_feature = "sse2"))]
pub unsafe fn VP8EncDspCostInitSSE2() {}

// This test module is added as a part of the Rust port.
#[cfg(test)]
#[cfg(target_feature = "sse2")]
mod tests {
    use super::{get_residual_cost_sse2, set_residual_coeffs_sse2, VP8EncDspCostInitSSE2};
    use crate::dsp::{
        VP8GetResidualCost, VP8SetResidualCoeffs, VP8_ENC_BANDS, VP8_LEVEL_FIXED_COSTS,
    };
    use crate::enc::{vp8_bit_cost, ProbaArray, VP8Residual, MAX_VARIABLE_LEVEL};
    use googletest::prelude::*;
    use libc::c_int;
    use std::ptr;

    #[gtest]
    fn test_vp8_enc_dsp_cost_init_sse2() {
        unsafe {
            expect_true!((*&raw const VP8SetResidualCoeffs).is_none());
            expect_true!((*&raw const VP8GetResidualCost).is_none());

            VP8EncDspCostInitSSE2();

            expect_true!((*&raw const VP8SetResidualCoeffs).is_some());
            expect_true!((*&raw const VP8GetResidualCost).is_some());
        }
    }

    #[gtest]
    fn test_set_residual_coeffs_all_zero() {
        let coeffs: [i16; 16] = [0; 16];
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
            set_residual_coeffs_sse2(coeffs.as_ptr(), &mut res);
        }
        expect_eq!(res.last, -1);
        expect_eq!(res.coeffs, coeffs.as_ptr());
    }

    #[gtest]
    fn test_set_residual_coeffs_last_nonzero() {
        let mut coeffs: [i16; 16] = [0; 16];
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
            set_residual_coeffs_sse2(coeffs.as_ptr(), &mut res);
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
        let cost = unsafe { get_residual_cost_sse2(0, &res) };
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

        let cost = unsafe { get_residual_cost_sse2(0, &res) };
        let expected_cost =
            vp8_bit_cost(1, 100) + 2 * VP8_LEVEL_FIXED_COSTS[1] as c_int + vp8_bit_cost(0, 50);
        expect_eq!(cost, expected_cost);
    }
}
