// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! SSE2 version of cost functions

#[cfg(target_feature = "sse2")]
use super::cost::set_residual_coeffs_with;
#[cfg(target_feature = "sse2")]
use crate::dec::NUM_CTX;
#[cfg(target_feature = "sse2")]
use crate::dsp::{
    replace_vp8_residual_cost, replace_vp8_set_residual_coeffs, VP8_ENC_BANDS,
    VP8_LEVEL_FIXED_COSTS,
};
#[cfg(target_feature = "sse2")]
use crate::enc::{vp8_bit_cost, VP8Residual, MAX_LEVEL, MAX_VARIABLE_LEVEL};
#[cfg(target_feature = "sse2")]
use crate::utils::BitsLog2Floor;
#[cfg(target_feature = "sse2")]
use libc::c_int;
#[cfg(target_feature = "sse2")]
use std::arch::x86_64::{
    __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_packs_epi16, _mm_setzero_si128,
};

//------------------------------------------------------------------------------

#[cfg(target_feature = "sse2")]
#[inline(always)]
fn find_last_nonzero_sse2(coeffs: &[i16; 16]) -> c_int {
    // SAFETY: `#[cfg(target_feature = "sse2")]` enables SSE2 instructions, and `coeffs` is a
    // live `&[i16; 16]` so `_mm_loadu_si128` reads 8 `i16`s at offsets 0 and 8 within bounds.
    let mask = unsafe {
        let c0 = _mm_loadu_si128(coeffs.as_ptr().cast::<__m128i>());
        let c1 = _mm_loadu_si128(coeffs.as_ptr().add(8).cast::<__m128i>());
        // Use SSE2 to compare 16 values with a single instruction.
        let zero = _mm_setzero_si128();
        let m0 = _mm_packs_epi16(c0, c1);
        let m1 = _mm_cmpeq_epi8(m0, zero);
        // Get the comparison results as a bitmask into 16bits. Negate the mask to get
        // the position of entries that are not equal to zero. We don't need to mask
        // out least significant bits according to res->first, since coeffs[0] is 0
        // if res->first > 0.
        0x0000ffff ^ _mm_movemask_epi8(m1) as u32
    };
    // The position of the most significant non-zero bit indicates the position of
    // the last non-zero value.
    if mask != 0 {
        BitsLog2Floor(mask)
    } else {
        -1
    }
}

/// Finds the last non-zero coefficient in `coeffs[0..16]` and updates `res.last` and `res.coeffs`.
///
/// # Safety
///
/// Same preconditions as `cost::set_residual_coeffs_rust`, plus host SSE2 support.
#[cfg(target_feature = "sse2")]
#[inline(always)]
unsafe fn set_residual_coeffs_sse2(
    coeffs: *const i16,    /* WEBP_RESTRICT */
    res: *mut VP8Residual, /* WEBP_RESTRICT */
) {
    // SAFETY: Caller upholds `set_residual_coeffs_with` preconditions and SSE2 support.
    unsafe { set_residual_coeffs_with(coeffs, res, find_last_nonzero_sse2) };
}

/// Computes the residual bit cost without stack-spill STLF stalls or per-coeff bounds checks.
///
/// # Safety
///
/// Same preconditions as `cost::get_residual_cost_rust`, plus host SSE2 support.
#[cfg(target_feature = "sse2")]
#[inline(always)]
unsafe fn get_residual_cost_sse2(ctx0: c_int, res: *const VP8Residual) -> c_int {
    if res.is_null() {
        return 0;
    }
    let Ok(ctx0_u) = usize::try_from(ctx0) else {
        return 0;
    };
    if ctx0_u >= NUM_CTX as usize {
        return 0;
    }
    // SAFETY: Caller upholds all `# Safety` preconditions of `get_residual_cost_rust`.
    unsafe {
        let res_ref = &*res;
        let Ok(first_u) = usize::try_from(res_ref.first) else {
            return 0;
        };
        if first_u >= 16 || res_ref.prob.is_null() {
            return 0;
        }
        let band0 =
            if first_u <= 1 { first_u } else { usize::from(*VP8_ENC_BANDS.get_unchecked(first_u)) };
        let prob = res_ref.prob;
        let p0 = *(*prob.add(band0)).get_unchecked(ctx0_u).get_unchecked(0);
        if res_ref.last < 0 {
            return vp8_bit_cost(0, p0);
        }
        let Ok(last_u) = usize::try_from(res_ref.last) else {
            return 0;
        };
        if last_u >= 16
            || last_u < first_u
            || res_ref.coeffs.is_null()
            || res_ref.costs.is_null()
        {
            return 0;
        }
        let coeffs = res_ref.coeffs;
        let costs = res_ref.costs;
        let mut t = *(*costs.add(first_u)).get_unchecked(ctx0_u);
        let mut cost = if ctx0_u == 0 { vp8_bit_cost(1, p0) } else { 0 };
        let mut n = first_u;
        while n < last_u {
            let v = (*coeffs.add(n)).unsigned_abs() as usize;
            let clamped = v.min(MAX_VARIABLE_LEVEL);
            let flevel = v.min(MAX_LEVEL);
            cost += *VP8_LEVEL_FIXED_COSTS.get_unchecked(flevel) as c_int
                + *t.add(clamped) as c_int;
            let ctx = v.min(2);
            n += 1;
            t = *(*costs.add(n)).get_unchecked(ctx);
        }
        let v = (*coeffs.add(last_u)).unsigned_abs() as usize;
        let clamped = v.min(MAX_VARIABLE_LEVEL);
        let flevel = v.min(MAX_LEVEL);
        cost += *VP8_LEVEL_FIXED_COSTS.get_unchecked(flevel) as c_int + *t.add(clamped) as c_int;
        if last_u < 15 {
            let b = usize::from(*VP8_ENC_BANDS.get_unchecked(last_u + 1));
            let ctx = if v == 1 { 1 } else { 2 };
            let last_p0 = *(*prob.add(b)).get_unchecked(ctx).get_unchecked(0);
            cost += vp8_bit_cost(0, last_p0);
        }
        cost
    }
}

//------------------------------------------------------------------------------
// Entry point

/// Installs the SSE2 implementations of `VP8SetResidualCoeffs` and `VP8GetResidualCost`.
///
/// # Safety
///
/// Callers must ensure this is only invoked on a host CPU supporting SSE2.
#[cfg(target_feature = "sse2")]
pub unsafe fn VP8EncDspCostInitSSE2() {
    // SAFETY: `#[cfg(target_feature = "sse2")]` and `# Safety` ensure host SSE2 support.
    unsafe { replace_vp8_set_residual_coeffs(Some(set_residual_coeffs_sse2)) };
    // SAFETY: `#[cfg(target_feature = "sse2")]` and `# Safety` ensure host SSE2 support.
    unsafe { replace_vp8_residual_cost(Some(get_residual_cost_sse2)) };
}

/// No-op fallback when compiled without SSE2 target features.
///
/// # Safety
///
/// Matches the `VP8EncDspCostInitSSE2` signature; performs no operations.
#[cfg(not(target_feature = "sse2"))]
pub unsafe fn VP8EncDspCostInitSSE2() {}

// This test module is added as a part of the Rust port.
#[cfg(test)]
#[cfg(target_feature = "sse2")]
mod tests {
    use super::super::cost::{get_residual_cost_rust, set_residual_coeffs_rust};
    use super::{get_residual_cost_sse2, set_residual_coeffs_sse2, VP8EncDspCostInitSSE2};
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
    fn test_vp8_enc_dsp_cost_init_sse2() {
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
            expect_true!(get_vp8_set_residual_coeffs().is_none());
            expect_true!(get_vp8_residual_cost().is_none());

            VP8EncDspCostInitSSE2();

            expect_true!(get_vp8_set_residual_coeffs().is_some());
            expect_true!(get_vp8_residual_cost().is_some());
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

    #[gtest]
    fn test_residual_cost_sse2_i16_min_and_above_max_level_parity() {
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
        let mut res_sse2 =
            VP8Residual { prob: prob_ptr, costs: costs_ptr, ..VP8Residual::default() };
        let mut res_rust =
            VP8Residual { prob: prob_ptr, costs: costs_ptr, ..VP8Residual::default() };

        // SAFETY: `coeffs` has 16 elements and `res_sse2`/`res_rust` are initialized and disjoint.
        unsafe {
            set_residual_coeffs_sse2(coeffs.as_ptr(), &mut res_sse2);
            set_residual_coeffs_rust(coeffs.as_ptr(), &mut res_rust);
        }
        expect_eq!(res_sse2.last, 3);
        expect_eq!(res_sse2.last, res_rust.last);

        // SAFETY: `res_sse2` and `res_rust` point to live `prob` (`NUM_BANDS`), `coeffs`, `costs`.
        let sse2_cost = unsafe { get_residual_cost_sse2(0, &res_sse2) };
        // SAFETY: Same preconditions as above.
        let rust_cost = unsafe { get_residual_cost_rust(0, &res_rust) };
        expect_eq!(sse2_cost, rust_cost);
    }

    #[gtest]
    fn test_residual_cost_and_set_coeffs_sse2_boundary_guards() {
        let mut prob_arr: [ProbaArray; NUM_BANDS as usize] = [[[0; 11]; 3]; NUM_BANDS as usize];
        prob_arr[0][0][0] = 128;
        prob_arr[usize::from(VP8_ENC_BANDS[10])][1][0] = 77;
        let coeffs: [i16; 16] = [i16::MIN, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut table: [u16; MAX_VARIABLE_LEVEL + 1] = [5; MAX_VARIABLE_LEVEL + 1];
        let mut costs_arr: [[*mut u16; NUM_CTX as usize]; 16] =
            [[table.as_mut_ptr(); NUM_CTX as usize]; 16];

        // SAFETY: Null/invalid boundary paths return early without dereferencing out of bounds.
        unsafe {
            expect_eq!(get_residual_cost_sse2(0, ptr::null()), 0);
            expect_eq!(get_residual_cost_sse2(-1, &VP8Residual::default()), 0);
            expect_eq!(get_residual_cost_sse2(3, &VP8Residual::default()), 0);
            expect_eq!(
                get_residual_cost_sse2(0, &VP8Residual { last: -1, ..VP8Residual::default() }),
                0
            );

            let empty_res = VP8Residual {
                first: 10,
                last: -1,
                prob: prob_arr.as_mut_ptr(),
                ..VP8Residual::default()
            };
            expect_eq!(get_residual_cost_sse2(1, &empty_res), vp8_bit_cost(0, 77));

            let bad_first = VP8Residual {
                first: 16,
                last: -1,
                prob: prob_arr.as_mut_ptr(),
                ..VP8Residual::default()
            };
            expect_eq!(get_residual_cost_sse2(0, &bad_first), 0);

            let bad_last = VP8Residual {
                first: 2,
                last: 1,
                prob: prob_arr.as_mut_ptr(),
                coeffs: coeffs.as_ptr(),
                costs: costs_arr.as_mut_ptr(),
                ..VP8Residual::default()
            };
            expect_eq!(get_residual_cost_sse2(0, &bad_last), 0);

            let null_coeffs = VP8Residual {
                last: 0,
                prob: prob_arr.as_mut_ptr(),
                costs: costs_arr.as_mut_ptr(),
                ..VP8Residual::default()
            };
            expect_eq!(get_residual_cost_sse2(0, &null_coeffs), 0);

            let mut res = VP8Residual::default();
            set_residual_coeffs_sse2(ptr::null(), &mut res);
            set_residual_coeffs_sse2(coeffs.as_ptr(), ptr::null_mut());
        }
    }
}
