// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Cost tables for level and modes.

use crate::dec::NUM_BMODES;
use crate::dsp::{VP8_ENTROPY_COST, VP8_LEVEL_FIXED_COSTS};
use crate::enc::{
    CostArrayPtr, ProbaArray, ProbaT, StatsArray, VP8EncProba, VP8Encoder, MAX_VARIABLE_LEVEL,
};
use libc::c_int;

/// On-the-fly info about the current set of residuals. Handy to avoid
/// passing zillions of params.
#[repr(C)]
#[derive(Default)]
pub struct VP8Residual {
    pub first: c_int,
    pub last: c_int,
    pub coeffs: *const i16,

    pub coeff_type: c_int,
    pub prob: *mut ProbaArray,
    pub stats: *mut StatsArray,
    pub costs: CostArrayPtr,
}

//// Record proba context used.
#[inline(always)]
pub fn vp8_record_stats(bit: c_int, stats: *mut ProbaT) -> c_int {
    let mut p = unsafe { *stats };
    // An overflow is inbound. Note we handle this at 0xfffe0000u instead of
    // 0xffff0000u to make sure p + 1u does not overflow.
    if p >= 0xfffe0000 {
        p = ((p + 1) >> 1) & 0x7fff7fff; // -> divide the stats by 2.
    }
    // record bit count (lower 16 bits) and increment total count (upper 16 bits).
    p += (0x00010000 + bit) as ProbaT;
    unsafe {
        *stats = p;
    }
    bit
}

/// Cost of coding one event with probability 'proba'.
#[inline(always)]
pub fn vp8_bit_cost(bit: c_int, proba: u8) -> c_int {
    unsafe {
        let p = if bit == 0 { proba } else { !proba };
        *VP8_ENTROPY_COST.get_unchecked(p as usize) as c_int
    }
}

#[inline(always)]
pub fn vp8_level_cost(table: *const u16, level: c_int) -> c_int {
    unsafe {
        let idx = if level > MAX_VARIABLE_LEVEL as c_int {
            MAX_VARIABLE_LEVEL as usize
        } else {
            level as usize
        };
        let fixed_cost = *VP8_LEVEL_FIXED_COSTS.get_unchecked(level as usize) as c_int;
        let variable_cost = *table.add(idx) as c_int;
        fixed_cost.unchecked_add(variable_cost)
    }
}

//------------------------------------------------------------------------------
