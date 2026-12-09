// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
#![deny(unsafe_code)]
//! Clipping tables for filtering

use libc::c_int;

const ABS0_MAX: c_int = 255;
const ABS0_LEN: usize = 255 + 255 + 1;

const SCLIP1_OFFSET: c_int = 893;
const SCLIP1_MAX: c_int = 892;
const SCLIP1_LEN: usize = 893 + 892 + 1;

const SCLIP2_MAX: c_int = 112;
const SCLIP2_LEN: usize = 112 + 112 + 1;

const CLIP1_OFFSET: c_int = 255;
const CLIP1_MAX: c_int = 511;
const CLIP1_LEN: usize = 255 + 511 + 1;

const fn make_sclip_table<const N: usize>(offset: isize, min_val: i8, max_val: i8) -> [i8; N] {
    let mut table = [0i8; N];
    let mut idx = 0;
    while idx < N {
        let v = idx as isize - offset;
        table[idx] = if v < min_val as isize {
            min_val
        } else if v > max_val as isize {
            max_val
        } else {
            v as i8
        };
        idx += 1;
    }
    table
}

static ABS0: [u8; ABS0_LEN] = {
    let mut table = [0u8; ABS0_LEN];
    let mut idx = 0;
    while idx < ABS0_LEN {
        let v = idx as isize - ABS0_MAX as isize;
        table[idx] = v.unsigned_abs() as u8;
        idx += 1;
    }
    table
};

static SCLIP1: [i8; SCLIP1_LEN] = make_sclip_table(SCLIP1_OFFSET as isize, -128, 127);
static SCLIP2: [i8; SCLIP2_LEN] = make_sclip_table(SCLIP2_MAX as isize, -16, 15);

static CLIP1: [u8; CLIP1_LEN] = {
    let mut table = [0u8; CLIP1_LEN];
    let mut idx = 0;
    while idx < CLIP1_LEN {
        let v = idx as isize - CLIP1_OFFSET as isize;
        table[idx] = if v < 0 {
            0
        } else if v > 255 {
            255
        } else {
            v as u8
        };
        idx += 1;
    }
    table
};

/// Clips `v` in `[-893, 892]` (clamping out-of-range inputs) to `[-128, 127]`.
#[must_use]
#[inline(always)]
pub fn vp8_ksclip1(v: c_int) -> i8 {
    let clamped = v.clamp(-SCLIP1_OFFSET, SCLIP1_MAX);
    // `clamped + SCLIP1_OFFSET` is in `0..=1785`, within `SCLIP1` (`len == 1786`).
    SCLIP1[(clamped + SCLIP1_OFFSET) as usize]
}

/// Clips `v` in `[-112, 112]` (clamping out-of-range inputs) to `[-16, 15]`.
#[must_use]
#[inline(always)]
pub fn vp8_ksclip2(v: c_int) -> i8 {
    let clamped = v.clamp(-SCLIP2_MAX, SCLIP2_MAX);
    // `clamped + SCLIP2_MAX` is in `0..=224`, within `SCLIP2` (`len == 225`).
    SCLIP2[(clamped + SCLIP2_MAX) as usize]
}

/// Clips `v` in `[-255, 511]` (clamping out-of-range inputs) to `[0, 255]`.
#[must_use]
#[inline(always)]
pub fn vp8_kclip1(v: c_int) -> u8 {
    let clamped = v.clamp(-CLIP1_OFFSET, CLIP1_MAX);
    // `clamped + CLIP1_OFFSET` is in `0..=766`, within `CLIP1` (`len == 767`).
    CLIP1[(clamped + CLIP1_OFFSET) as usize]
}

/// Returns `abs(v)` for `v` in `[-255, 255]`, clamping out-of-range inputs to `[-255, 255]`.
#[must_use]
#[inline(always)]
pub fn vp8_kabs0(v: c_int) -> u8 {
    let clamped = v.clamp(-ABS0_MAX, ABS0_MAX);
    // `clamped + ABS0_MAX` is in `0..=510`, within `ABS0` (`len == 511`).
    ABS0[(clamped + ABS0_MAX) as usize]
}

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_clip_tables() {
        for i in -255..=255 {
            expect_eq!(vp8_kabs0(i), i.unsigned_abs() as u8);
        }
        expect_eq!(vp8_kabs0(-256), 255);
        expect_eq!(vp8_kabs0(256), 255);
        expect_eq!(vp8_kabs0(c_int::MIN), 255);
        expect_eq!(vp8_kabs0(c_int::MAX), 255);

        for i in -893..=892 {
            expect_eq!(vp8_ksclip1(i), i.clamp(-128, 127) as i8);
        }
        expect_eq!(vp8_ksclip1(-894), -128);
        expect_eq!(vp8_ksclip1(893), 127);
        expect_eq!(vp8_ksclip1(c_int::MIN), -128);
        expect_eq!(vp8_ksclip1(c_int::MAX), 127);

        for i in -112..=112 {
            expect_eq!(vp8_ksclip2(i), i.clamp(-16, 15) as i8);
        }
        expect_eq!(vp8_ksclip2(-113), -16);
        expect_eq!(vp8_ksclip2(113), 15);
        expect_eq!(vp8_ksclip2(c_int::MIN), -16);
        expect_eq!(vp8_ksclip2(c_int::MAX), 15);

        for i in -255..=511 {
            expect_eq!(vp8_kclip1(i), i.clamp(0, 255) as u8);
        }
        expect_eq!(vp8_kclip1(-256), 0);
        expect_eq!(vp8_kclip1(512), 255);
        expect_eq!(vp8_kclip1(c_int::MIN), 0);
        expect_eq!(vp8_kclip1(c_int::MAX), 255);
    }
}
