// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! filter estimation
//
// Author: Urvang (urvang@google.com)

use libc::c_int;

use crate::dsp::WebPFilterType;

// -----------------------------------------------------------------------------
// Quick estimate of a potentially interesting filter mode to try.

const SMAX: usize = 16;

/// Scoring diff, in [0..SMAX)
#[inline(always)]
fn sdiff(a: u8, b: u8) -> c_int {
    let a: c_int = a.into();
    let b: c_int = b.into();
    let diff = a - b;
    diff.abs() >> 4
}

#[inline(always)]
fn gradient_predictor(a: u8, b: u8, c: u8) -> c_int {
    let a: c_int = a.into();
    let b: c_int = b.into();
    let c: c_int = c.into();
    let g = a + b - c;
    // clip to 8bit
    if g < 0 {
        return 0;
    }
    if g > 255 {
        return 255;
    }
    g
}

/// Fast estimate of a potentially good filter.
///
/// # Safety
///
/// `data` must point to a buffer of at least `width * height` bytes.
pub unsafe fn webp_estimate_best_filter(
    data: *const u8,
    width: c_int,
    height: c_int,
) -> WebPFilterType {
    let mut bins = [[0 as c_int; SMAX]; WebPFilterType::Last as usize];

    // We only sample every other pixels. That's enough.
    for j in (2..height - 1).step_by(2) {
        let j_stride = (j * width).try_into().expect("j * width does not fit in isize");
        let p = unsafe { data.offset(j_stride) };
        let mut mean: c_int = unsafe { *p }.try_into().expect("p does not fit in c_int");
        for i in (2..width - 1).step_by(2) {
            let i = i.try_into().expect("i does not fit in isize");
            let width: isize = width.try_into().expect("width does not fit in isize");
            let p_i = unsafe { *p.offset(i) };
            let p_i_1 = unsafe { *p.offset(i - 1) };
            let p_i_width = unsafe { *p.offset(i - width) };
            let p_i_width_1 = unsafe { *p.offset(i - width - 1) };

            let diff0 = sdiff(p_i, mean.try_into().expect("mean does not fit in u8"));
            let diff1 = sdiff(p_i, p_i_1);
            let diff2 = sdiff(p_i, p_i_width);
            let grad_pred = gradient_predictor(p_i_1, p_i_width, p_i_width_1);
            let diff3 = sdiff(p_i, grad_pred.try_into().expect("grad_pred does not fit in u8"));

            let diff0: usize = diff0.try_into().expect("diff0 does not fit in usize");
            let diff1: usize = diff1.try_into().expect("diff1 does not fit in usize");
            let diff2: usize = diff2.try_into().expect("diff2 does not fit in usize");
            let diff3: usize = diff3.try_into().expect("diff3 does not fit in usize");
            bins[WebPFilterType::None as usize][diff0] = 1;
            bins[WebPFilterType::Horizontal as usize][diff1] = 1;
            bins[WebPFilterType::Vertical as usize][diff2] = 1;
            bins[WebPFilterType::Gradient as usize][diff3] = 1;

            let p_i: c_int = p_i.into();
            mean = (3 * mean + p_i + 2) >> 2;
        }
    }

    let mut best_filter = WebPFilterType::None;
    let mut best_score = 0x7fffffff;
    for filter in [
        WebPFilterType::None,
        WebPFilterType::Horizontal,
        WebPFilterType::Vertical,
        WebPFilterType::Gradient,
    ] {
        let mut score = 0;
        for i in 0..SMAX {
            if bins[filter as usize][i] > 0 {
                score += i;
            }
        }
        if score < best_score {
            best_score = score;
            best_filter = filter;
        }
    }
    return best_filter;
}

//------------------------------------------------------------------------------
