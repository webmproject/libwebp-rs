// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Gamma correction utilities.

use crate::SharpYuvTransferFunctionType;
use libc::{c_double, c_float, c_int};
use std::ptr;

/// Gamma correction compensates loss of resolution during chroma subsampling.
/// Size of pre-computed table for converting from gamma to linear.
const GAMMA_TO_LINEAR_TAB_BITS: c_int = 10;
const GAMMA_TO_LINEAR_TAB_SIZE: usize = 1 << GAMMA_TO_LINEAR_TAB_BITS as usize;
static mut GAMMA_TO_LINEAR_TABS: [u32; GAMMA_TO_LINEAR_TAB_SIZE + 2] =
    [0; GAMMA_TO_LINEAR_TAB_SIZE + 2];
const LINEAR_TO_GAMMA_TAB_BITS: c_int = 9;
const LINEAR_TO_GAMMA_TAB_SIZE: usize = 1 << LINEAR_TO_GAMMA_TAB_BITS as usize;
static mut LINEAR_TO_GAMMA_TABS: [u32; LINEAR_TO_GAMMA_TAB_SIZE + 2] =
    [0; LINEAR_TO_GAMMA_TAB_SIZE + 2];

const GAMMA_F: c_double = 1. / 0.45;
const GAMMA_TO_LINEAR_BITS: c_int = 16;

static mut GAMMA_TABLES_OK: bool = false;

/// Initializes precomputed tables. Must be called once before calling
/// SharpYuvGammaToLinear or SharpYuvLinearToGamma.
#[unsafe(export_name = prefix!(SharpYuvInitGammaTables))]
pub extern "C" fn SharpYuvInitGammaTables() {
    debug_assert!(GAMMA_TO_LINEAR_BITS <= 16);
    if unsafe { !ptr::read_volatile(&raw const GAMMA_TABLES_OK) } {
        let a: c_double = 0.09929682680944;
        let thresh: c_double = 0.018053968510807;
        let final_scale = (1 << GAMMA_TO_LINEAR_BITS) as c_double;
        // Precompute gamma to linear table.
        {
            let norm = 1. / GAMMA_TO_LINEAR_TAB_SIZE as c_double;
            let a_rec: c_double = 1. / (1. + a);
            for v in 0..=GAMMA_TO_LINEAR_TAB_SIZE {
                let g = norm * v as c_double;
                let value =
                    if g <= thresh * 4.5 { g / 4.5 } else { (a_rec * (g + a)).powf(GAMMA_F) };
                unsafe {
                    GAMMA_TO_LINEAR_TABS[v] = (value * final_scale + 0.5) as u32;
                }
            }
            // to prevent small rounding errors to cause read-overflow:
            unsafe {
                GAMMA_TO_LINEAR_TABS[GAMMA_TO_LINEAR_TAB_SIZE + 1] =
                    GAMMA_TO_LINEAR_TABS[GAMMA_TO_LINEAR_TAB_SIZE];
            }
        }
        // Precompute linear to gamma table.
        {
            let scale = 1. / LINEAR_TO_GAMMA_TAB_SIZE as c_double;
            for v in 0..=LINEAR_TO_GAMMA_TAB_SIZE {
                let g = scale * v as c_double;
                let value = if g <= thresh { 4.5 * g } else { (1. + a) * g.powf(1. / GAMMA_F) - a };
                unsafe {
                    LINEAR_TO_GAMMA_TABS[v] = (final_scale * value + 0.5) as u32;
                }
            }
            // to prevent small rounding errors to cause read-overflow:
            unsafe {
                LINEAR_TO_GAMMA_TABS[LINEAR_TO_GAMMA_TAB_SIZE + 1] =
                    LINEAR_TO_GAMMA_TABS[LINEAR_TO_GAMMA_TAB_SIZE];
            }
        }
        unsafe { ptr::write_volatile(&raw mut GAMMA_TABLES_OK, true) };
    }
}

#[inline(always)]
fn shift(v: c_int, shift: c_int) -> c_int {
    if shift >= 0 {
        v << shift
    } else {
        v >> -shift
    }
}

#[inline(always)]
fn fixed_point_interpolation(
    v: c_int,
    tab: &[u32],
    tab_pos_shift_right: c_int,
    tab_value_shift: c_int,
) -> u32 {
    let tab_pos = shift(v, -tab_pos_shift_right);
    // fractional part, in 'tab_pos_shift' fixed-point precision
    let x = (v - (tab_pos << tab_pos_shift_right)) as u32; // fractional part
                                                           // v0 / v1 are in kGammaToLinearBits
                                                           // fixed-point precision (range [0..1])
    let v0 = shift(tab[tab_pos as usize + 0] as c_int, tab_value_shift) as u32;
    let v1 = shift(tab[tab_pos as usize + 1] as c_int, tab_value_shift) as u32;
    // Final interpolation.
    let v2 = (v1 - v0) * x; // note: v1 >= v0.
    let half = if tab_pos_shift_right > 0 { 1 << (tab_pos_shift_right - 1) } else { 0 };
    let result = v0 + ((v2 + half) >> tab_pos_shift_right);
    result
}

fn to_linear_srgb(v: u16, bit_depth: c_int) -> u32 {
    let shift = GAMMA_TO_LINEAR_TAB_BITS - bit_depth;
    if shift > 0 {
        unsafe { GAMMA_TO_LINEAR_TABS[(v as usize) << (shift as usize)] }
    } else {
        fixed_point_interpolation(
            v as c_int,
            unsafe { &*(&raw const GAMMA_TO_LINEAR_TABS) },
            -shift,
            0,
        )
    }
}

fn from_linear_srgb(value: u32, bit_depth: c_int) -> u16 {
    fixed_point_interpolation(
        value as c_int,
        unsafe { &*(&raw const LINEAR_TO_GAMMA_TABS) },
        GAMMA_TO_LINEAR_BITS - LINEAR_TO_GAMMA_TAB_BITS,
        bit_depth - GAMMA_TO_LINEAR_BITS,
    ) as u16
}

////////////////////////////////////////////////////////////////////////////////

#[inline(always)]
fn roundf(x: c_float) -> c_float {
    if x < 0. {
        ((x - 0.5) as c_double).ceil() as c_float
    } else {
        ((x + 0.5) as c_double).floor() as c_float
    }
}

#[inline(always)]
fn powf(base: c_float, exp: c_float) -> c_float {
    (base as c_double).powf(exp as c_double) as c_float
}

#[inline(always)]
fn log10f(x: c_float) -> c_float {
    (x as c_double).log10() as c_float
}

fn to_linear_709(gamma: c_float) -> c_float {
    if gamma < 0. {
        0.
    } else if gamma < 4.5 * 0.018053968510807 {
        gamma / 4.5
    } else if gamma < 1. {
        powf((gamma + 0.09929682680944) / 1.09929682680944, 1. / 0.45)
    } else {
        1.
    }
}

fn from_linear_709(linear: c_float) -> c_float {
    if linear < 0. {
        0.
    } else if linear < 0.018053968510807 {
        linear * 4.5
    } else if linear < 1. {
        1.09929682680944 * powf(linear, 0.45) - 0.09929682680944
    } else {
        1.
    }
}

fn to_linear_470m(gamma: c_float) -> c_float {
    powf(gamma.clamp(0., 1.), 2.2)
}

fn from_linear_470m(linear: c_float) -> c_float {
    powf(linear.clamp(0., 1.), 1. / 2.2)
}

fn to_linear_470bg(gamma: c_float) -> c_float {
    powf(gamma.clamp(0., 1.), 2.8)
}

fn from_linear_470bg(linear: c_float) -> c_float {
    powf(linear.clamp(0., 1.), 1. / 2.8)
}

fn to_linear_smpte240(gamma: c_float) -> c_float {
    if gamma < 0. {
        0.
    } else if gamma < 4. * 0.022821585529445 {
        gamma / 4.
    } else if gamma < 1. {
        powf((gamma + 0.111572195921731) / 1.111572195921731, 1. / 0.45)
    } else {
        1.
    }
}

fn from_linear_smpte240(linear: c_float) -> c_float {
    if linear < 0. {
        0.
    } else if linear < 0.022821585529445 {
        linear * 4.
    } else if linear < 1. {
        1.111572195921731 * powf(linear, 0.45) - 0.111572195921731
    } else {
        1.
    }
}

fn to_linear_log100(gamma: c_float) -> c_float {
    // The function is non-bijective so choose the middle of [0, 0.01].
    let mid_interval = 0.01 / 2.;
    if gamma <= 0.0 {
        mid_interval
    } else {
        powf(10.0, 2. * (gamma.min(1.0) - 1.0))
    }
}

fn from_linear_log100(linear: c_float) -> c_float {
    if linear < 0.01 {
        0.0
    } else {
        1.0 + log10f(linear.min(1.)) / 2.0
    }
}

fn to_linear_log100_sqrt10(gamma: c_float) -> c_float {
    // The function is non-bijective so choose the middle of [0, 0.00316227766f[.
    let mid_interval = 0.00316227766 / 2.;
    if gamma <= 0.0 {
        mid_interval
    } else {
        powf(10.0, 2.5 * (gamma.min(1.0) - 1.0))
    }
}

fn from_linear_log100_sqrt10(linear: c_float) -> c_float {
    if linear < 0.00316227766 {
        0.0
    } else {
        1.0 + log10f(linear.min(1.)) / 2.5
    }
}

fn to_linear_iec61966(gamma: c_float) -> c_float {
    if gamma <= -4.5 * 0.018053968510807 {
        powf((-gamma + 0.09929682680944) / -1.09929682680944, 1. / 0.45)
    } else if gamma < 4.5 * 0.018053968510807 {
        gamma / 4.5
    } else {
        powf((gamma + 0.09929682680944) / 1.09929682680944, 1. / 0.45)
    }
}

fn from_linear_iec61966(linear: c_float) -> c_float {
    if linear <= -0.018053968510807 {
        -1.09929682680944 * powf(-linear, 0.45) + 0.09929682680944
    } else if linear < 0.018053968510807 {
        linear * 4.5
    } else {
        1.09929682680944 * powf(linear, 0.45) - 0.09929682680944
    }
}

fn to_linear_bt1361(gamma: c_float) -> c_float {
    if gamma < -0.25 {
        -0.25
    } else if gamma < 0. {
        powf((gamma - 0.02482420670236) / -0.27482420670236, 1. / 0.45) / -4.
    } else if gamma < 4.5 * 0.018053968510807 {
        gamma / 4.5
    } else if gamma < 1. {
        powf((gamma + 0.09929682680944) / 1.09929682680944, 1. / 0.45)
    } else {
        1.
    }
}

fn from_linear_bt1361(linear: c_float) -> c_float {
    if linear < -0.25 {
        -0.25
    } else if linear < 0. {
        -0.27482420670236 * powf(-4. * linear, 0.45) + 0.02482420670236
    } else if linear < 0.018053968510807 {
        linear * 4.5
    } else if linear < 1. {
        1.09929682680944 * powf(linear, 0.45) - 0.09929682680944
    } else {
        1.
    }
}

fn to_linear_pq(gamma: c_float) -> c_float {
    if gamma > 0. {
        let pow_gamma = powf(gamma, 32. / 2523.);
        let num = (pow_gamma - 107. / 128.).max(0.0);
        let den = (2413. / 128. - 2392. / 128. * pow_gamma).max(c_float::MIN_POSITIVE);
        powf(num / den, 4096. / 653.)
    } else {
        0.
    }
}

fn from_linear_pq(linear: c_float) -> c_float {
    if linear > 0. {
        let pow_linear = powf(linear, 653. / 4096.);
        let num = 107. / 128. + 2413. / 128. * pow_linear;
        let den = 1.0 + 2392. / 128. * pow_linear;
        powf(num / den, 2523. / 32.)
    } else {
        0.
    }
}

fn to_linear_smpte428(gamma: c_float) -> c_float {
    powf(gamma.max(0.), 2.6) / 0.91655527974030934
}

fn from_linear_smpte428(linear: c_float) -> c_float {
    powf(0.91655527974030934 * linear.max(0.), 1. / 2.6)
}

/// Conversion in BT.2100 requires RGB info. Simplify to gamma correction here.
fn to_linear_hlg(gamma: c_float) -> c_float {
    if gamma < 0. {
        0.
    } else if gamma <= 0.5 {
        powf((gamma * gamma) * (1. / 3.), 1.2)
    } else {
        powf((((gamma - 0.55991073) / 0.17883277).exp() + 0.28466892) / 12.0, 1.2)
    }
}

fn from_linear_hlg(linear: c_float) -> c_float {
    let linear = powf(linear, 1. / 1.2);
    if linear < 0. {
        0.
    } else if linear <= 1. / 12. {
        (3. * linear).sqrt()
    } else {
        0.17883277 * (12. * linear - 0.28466892).ln() + 0.55991073
    }
}

/// Converts a 'bit_depth'-bit gamma color value to a 16-bit linear value.
#[unsafe(export_name = prefix!(SharpYuvGammaToLinear))]
pub extern "C" fn SharpYuvGammaToLinear(
    v: u16,
    bit_depth: c_int,
    transfer_type: SharpYuvTransferFunctionType,
) -> u32 {
    if transfer_type == SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb {
        return to_linear_srgb(v, bit_depth);
    }
    let v_float = v as c_float / ((1 << bit_depth) - 1) as c_float;
    let linear = match transfer_type {
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt709
        | SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt601
        | SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt2020_10Bit
        | SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt2020_12Bit => {
            to_linear_709(v_float)
        }
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt470M => to_linear_470m(v_float),
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt470Bg => to_linear_470bg(v_float),
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionSmpte240 => {
            to_linear_smpte240(v_float)
        }
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionLinear => return v as u32,
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionLog100 => to_linear_log100(v_float),
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionLog100Sqrt10 => {
            to_linear_log100_sqrt10(v_float)
        }
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionIec61966 => {
            to_linear_iec61966(v_float)
        }
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt1361 => to_linear_bt1361(v_float),
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionSmpte2084 => to_linear_pq(v_float),
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionSmpte428 => {
            to_linear_smpte428(v_float)
        }
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionHlg => to_linear_hlg(v_float),
        _ => {
            debug_assert!(false);
            0.
        }
    };
    roundf(linear * ((1 << 16) - 1) as c_float) as u32
}

/// Converts a 16-bit linear color value to a 'bit_depth'-bit gamma value.
#[unsafe(export_name = prefix!(SharpYuvLinearToGamma))]
pub extern "C" fn SharpYuvLinearToGamma(
    v: u32,
    bit_depth: c_int,
    transfer_type: SharpYuvTransferFunctionType,
) -> u16 {
    if transfer_type == SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb {
        return from_linear_srgb(v, bit_depth);
    }
    let v_float = v as c_float / ((1 << 16) - 1) as c_float;
    let linear = match transfer_type {
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt709
        | SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt601
        | SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt2020_10Bit
        | SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt2020_12Bit => {
            from_linear_709(v_float)
        }
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt470M => from_linear_470m(v_float),
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt470Bg => from_linear_470bg(v_float),
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionSmpte240 => {
            from_linear_smpte240(v_float)
        }
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionLinear => return v as u16,
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionLog100 => from_linear_log100(v_float),
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionLog100Sqrt10 => {
            from_linear_log100_sqrt10(v_float)
        }
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionIec61966 => {
            from_linear_iec61966(v_float)
        }
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionBt1361 => from_linear_bt1361(v_float),
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionSmpte2084 => from_linear_pq(v_float),
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionSmpte428 => {
            from_linear_smpte428(v_float)
        }
        SharpYuvTransferFunctionType::SharpYuvTransferFunctionHlg => from_linear_hlg(v_float),
        _ => {
            debug_assert!(false);
            0.
        }
    };
    roundf(linear * ((1 << bit_depth) - 1) as c_float) as u16
}
