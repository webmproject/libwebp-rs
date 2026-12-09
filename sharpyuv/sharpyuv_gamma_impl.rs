// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
#![deny(unsafe_code)]
//! Gamma correction utilities.

use crate::SharpYuvTransferFunctionType;
use std::sync::OnceLock;

/// Gamma correction compensates loss of resolution during chroma subsampling.
/// Size of pre-computed table for converting from gamma to linear.
///
/// Exposed for SIMD fast paths of the BT.709 and sRGB transfer functions.
/// Must stay in sync with to_linear()/from_linear(): table entries are 16.16
/// fixed-point values.
pub const SHARPYUV_GAMMA_TO_LINEAR_TAB_BITS: i32 = 10;

/// Number of fractional bits in precomputed 16.16 fixed-point linear entries.
pub const SHARPYUV_GAMMA_TO_LINEAR_BITS: i32 = 16;

const GAMMA_TO_LINEAR_TAB_BITS: i32 = SHARPYUV_GAMMA_TO_LINEAR_TAB_BITS;
const GAMMA_TO_LINEAR_TAB_SIZE: usize = 1 << GAMMA_TO_LINEAR_TAB_BITS as usize;
const LINEAR_TO_GAMMA_TAB_BITS: i32 = 9;
const LINEAR_TO_GAMMA_TAB_SIZE: usize = 1 << LINEAR_TO_GAMMA_TAB_BITS as usize;

const GAMMA_F: f64 = 1. / 0.45;
const GAMMA_TO_LINEAR_BITS: i32 = SHARPYUV_GAMMA_TO_LINEAR_BITS;

/// Precomputed BT.709 and sRGB gamma lookup tables.
pub(crate) struct GammaTables {
    pub(crate) gamma_to_linear_s: [u32; GAMMA_TO_LINEAR_TAB_SIZE + 2],
    pub(crate) gamma_to_linear_srgb: [u32; GAMMA_TO_LINEAR_TAB_SIZE + 2],
    pub(crate) linear_to_gamma_s: [u32; LINEAR_TO_GAMMA_TAB_SIZE + 2],
    pub(crate) linear_to_gamma_srgb: [u32; LINEAR_TO_GAMMA_TAB_SIZE + 2],
}

static GAMMA_TABLES: OnceLock<GammaTables> = OnceLock::new();

fn fill_gamma_table(tab: &mut [u32], f: impl Fn(f64) -> f64) {
    debug_assert!(tab.len() >= 2);
    let tab_size = tab.len() - 2;
    let step = 1. / tab_size as f64;
    let final_scale = (1 << GAMMA_TO_LINEAR_BITS) as f64;
    for (v, slot) in tab[..=tab_size].iter_mut().enumerate() {
        let g = step * v as f64;
        *slot = (f(g) * final_scale + 0.5) as u32;
    }
    // Prevent small rounding errors from causing read-overflow.
    tab[tab_size + 1] = tab[tab_size];
}

fn init_gamma_tables() -> GammaTables {
    const { assert!(GAMMA_TO_LINEAR_BITS <= 16) };
    let a: f64 = 0.09929682680944;
    let thresh: f64 = 0.018053968510807;
    let a_rec: f64 = 1. / (1. + a);

    let mut tables = GammaTables {
        gamma_to_linear_s: [0; GAMMA_TO_LINEAR_TAB_SIZE + 2],
        gamma_to_linear_srgb: [0; GAMMA_TO_LINEAR_TAB_SIZE + 2],
        linear_to_gamma_s: [0; LINEAR_TO_GAMMA_TAB_SIZE + 2],
        linear_to_gamma_srgb: [0; LINEAR_TO_GAMMA_TAB_SIZE + 2],
    };

    // Precompute BT.709 gamma to linear table.
    fill_gamma_table(&mut tables.gamma_to_linear_s, |g| {
        if g <= thresh * 4.5 {
            g / 4.5
        } else {
            (a_rec * (g + a)).powf(GAMMA_F)
        }
    });
    // Precompute BT.709 linear to gamma table.
    fill_gamma_table(&mut tables.linear_to_gamma_s, |g| {
        if g <= thresh {
            4.5 * g
        } else {
            (1. + a) * g.powf(1. / GAMMA_F) - a
        }
    });
    // Precompute sRGB gamma to linear table (IEC 61966-2-1).
    fill_gamma_table(&mut tables.gamma_to_linear_srgb, |g| {
        if g <= 0.04045 {
            g / 12.92
        } else {
            ((g + 0.055) / 1.055).powf(2.4)
        }
    });
    // Precompute sRGB linear to gamma table (IEC 61966-2-1).
    fill_gamma_table(&mut tables.linear_to_gamma_srgb, |g| {
        if g <= 0.0031308 {
            12.92 * g
        } else {
            1.055 * g.powf(1. / 2.4) - 0.055
        }
    });

    tables
}

/// Returns the lazily initialized BT.709 and sRGB gamma lookup tables.
pub(crate) fn gamma_tables() -> &'static GammaTables {
    GAMMA_TABLES.get_or_init(init_gamma_tables)
}

#[inline(always)]
fn shift_u32(v: u32, shift: i32) -> u32 {
    if shift >= 0 {
        v << shift
    } else {
        v >> -shift
    }
}

#[inline(always)]
fn fixed_point_interpolation(
    v: u32,
    tab: &[u32],
    tab_pos_shift_right: u32,
    tab_value_shift: i32,
) -> u32 {
    let tab_pos = (v >> tab_pos_shift_right) as usize;
    // Fractional part, in `tab_pos_shift_right` fixed-point precision.
    let x = v & ((1u32 << tab_pos_shift_right) - 1);
    // `v0` / `v1` are in `GAMMA_TO_LINEAR_BITS` fixed-point precision (range [0..1]).
    let v0 = shift_u32(tab[tab_pos], tab_value_shift);
    let v1 = shift_u32(tab[tab_pos + 1], tab_value_shift);
    // Final interpolation (note: `v1 >= v0`).
    let v2 = (v1 - v0) * x;
    let half = if tab_pos_shift_right > 0 { 1u32 << (tab_pos_shift_right - 1) } else { 0 };
    v0 + ((v2 + half) >> tab_pos_shift_right)
}

fn to_linear(v: u16, bit_depth: i32, tab: &[u32]) -> u32 {
    let shift = GAMMA_TO_LINEAR_TAB_BITS - bit_depth;
    debug_assert!((v as u32) <= ((1u32 << bit_depth) - 1));
    if shift >= 0 {
        // `shift == 0` (10-bit) is a direct lookup, no need for interpolation.
        tab[(v as usize) << (shift as usize)]
    } else {
        fixed_point_interpolation(v as u32, tab, (-shift) as u32, 0)
    }
}

fn from_linear(value: u32, bit_depth: i32, tab: &[u32]) -> u16 {
    let max: u32 = (1u32 << bit_depth) - 1;
    debug_assert!(value <= (1 << GAMMA_TO_LINEAR_BITS));
    let v = fixed_point_interpolation(
        value,
        tab,
        (GAMMA_TO_LINEAR_BITS - LINEAR_TO_GAMMA_TAB_BITS) as u32,
        bit_depth - GAMMA_TO_LINEAR_BITS,
    );
    v.min(max) as u16
}

////////////////////////////////////////////////////////////////////////////////

#[inline(always)]
fn roundf(x: f32) -> f32 {
    if x < 0. {
        ((x - 0.5) as f64).ceil() as f32
    } else {
        ((x + 0.5) as f64).floor() as f32
    }
}

#[inline(always)]
fn powf(base: f32, exp: f32) -> f32 {
    (base as f64).powf(exp as f64) as f32
}

#[inline(always)]
fn log10f(x: f32) -> f32 {
    (x as f64).log10() as f32
}

fn to_linear_709(gamma: f32) -> f32 {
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

fn from_linear_709(linear: f32) -> f32 {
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

fn to_linear_470m(gamma: f32) -> f32 {
    powf(gamma.clamp(0., 1.), 2.2)
}

fn from_linear_470m(linear: f32) -> f32 {
    powf(linear.clamp(0., 1.), 1. / 2.2)
}

fn to_linear_470bg(gamma: f32) -> f32 {
    powf(gamma.clamp(0., 1.), 2.8)
}

fn from_linear_470bg(linear: f32) -> f32 {
    powf(linear.clamp(0., 1.), 1. / 2.8)
}

fn to_linear_smpte240(gamma: f32) -> f32 {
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

fn from_linear_smpte240(linear: f32) -> f32 {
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

fn to_linear_log100(gamma: f32) -> f32 {
    // The function is non-bijective so choose the middle of [0, 0.01].
    let mid_interval = 0.01 / 2.;
    if gamma <= 0.0 {
        mid_interval
    } else {
        powf(10.0, 2. * (gamma.min(1.0) - 1.0))
    }
}

fn from_linear_log100(linear: f32) -> f32 {
    if linear < 0.01 {
        0.0
    } else {
        1.0 + log10f(linear.min(1.)) / 2.0
    }
}

fn to_linear_log100_sqrt10(gamma: f32) -> f32 {
    // The function is non-bijective so choose the middle of [0, 0.00316227766f[.
    let mid_interval = 0.00316227766 / 2.;
    if gamma <= 0.0 {
        mid_interval
    } else {
        powf(10.0, 2.5 * (gamma.min(1.0) - 1.0))
    }
}

fn from_linear_log100_sqrt10(linear: f32) -> f32 {
    if linear < 0.00316227766 {
        0.0
    } else {
        1.0 + log10f(linear.min(1.)) / 2.5
    }
}

fn to_linear_iec61966(gamma: f32) -> f32 {
    if gamma <= -4.5 * 0.018053968510807 {
        powf((-gamma + 0.09929682680944) / -1.09929682680944, 1. / 0.45)
    } else if gamma < 4.5 * 0.018053968510807 {
        gamma / 4.5
    } else {
        powf((gamma + 0.09929682680944) / 1.09929682680944, 1. / 0.45)
    }
}

fn from_linear_iec61966(linear: f32) -> f32 {
    if linear <= -0.018053968510807 {
        -1.09929682680944 * powf(-linear, 0.45) + 0.09929682680944
    } else if linear < 0.018053968510807 {
        linear * 4.5
    } else {
        1.09929682680944 * powf(linear, 0.45) - 0.09929682680944
    }
}

fn to_linear_bt1361(gamma: f32) -> f32 {
    if gamma < -0.25 {
        -0.25
    } else if gamma < 0. {
        powf((gamma - 0.02482420670236) / -0.27482420670236, 1. / 0.45) / -4.
    } else {
        to_linear_709(gamma)
    }
}

fn from_linear_bt1361(linear: f32) -> f32 {
    if linear < -0.25 {
        -0.25
    } else if linear < 0. {
        -0.27482420670236 * powf(-4. * linear, 0.45) + 0.02482420670236
    } else {
        from_linear_709(linear)
    }
}

fn to_linear_pq(gamma: f32) -> f32 {
    if gamma > 0. {
        let pow_gamma = powf(gamma, 32. / 2523.);
        let num = (pow_gamma - 107. / 128.).max(0.0);
        let den = (2413. / 128. - 2392. / 128. * pow_gamma).max(f32::MIN_POSITIVE);
        powf(num / den, 4096. / 653.)
    } else {
        0.
    }
}

fn from_linear_pq(linear: f32) -> f32 {
    if linear > 0. {
        let pow_linear = powf(linear, 653. / 4096.);
        let num = 107. / 128. + 2413. / 128. * pow_linear;
        let den = 1.0 + 2392. / 128. * pow_linear;
        powf(num / den, 2523. / 32.)
    } else {
        0.
    }
}

fn to_linear_smpte428(gamma: f32) -> f32 {
    powf(gamma.max(0.), 2.6) / 0.91655527974030934
}

fn from_linear_smpte428(linear: f32) -> f32 {
    powf(0.91655527974030934 * linear.max(0.), 1. / 2.6)
}

/// Conversion in BT.2100 requires RGB info. Simplify to gamma correction here.
fn to_linear_hlg(gamma: f32) -> f32 {
    if gamma < 0. {
        0.
    } else if gamma <= 0.5 {
        powf((gamma * gamma) * (1. / 3.), 1.2)
    } else {
        powf((((gamma - 0.55991073) / 0.17883277).exp() + 0.28466892) / 12.0, 1.2)
    }
}

fn from_linear_hlg(linear: f32) -> f32 {
    let linear = powf(linear, 1. / 1.2);
    if linear < 0. {
        0.
    } else if linear <= 1. / 12. {
        (3. * linear).sqrt()
    } else {
        0.17883277 * (12. * linear - 0.28466892).ln() + 0.55991073
    }
}

enum TransferMode {
    TableBt709,
    TableSrgb,
    Linear,
    Float { to_linear: fn(f32) -> f32, from_linear: fn(f32) -> f32 },
    Invalid,
}

fn transfer_mode(transfer_type: SharpYuvTransferFunctionType) -> TransferMode {
    use SharpYuvTransferFunctionType::*;
    match transfer_type {
        SharpYuvTransferFunctionBt709
        | SharpYuvTransferFunctionBt601
        | SharpYuvTransferFunctionBt2020_10Bit
        | SharpYuvTransferFunctionBt2020_12Bit => TransferMode::TableBt709,
        SharpYuvTransferFunctionSrgb => TransferMode::TableSrgb,
        SharpYuvTransferFunctionLinear => TransferMode::Linear,
        SharpYuvTransferFunctionBt470M => {
            TransferMode::Float { to_linear: to_linear_470m, from_linear: from_linear_470m }
        }
        SharpYuvTransferFunctionBt470Bg => {
            TransferMode::Float { to_linear: to_linear_470bg, from_linear: from_linear_470bg }
        }
        SharpYuvTransferFunctionSmpte240 => {
            TransferMode::Float { to_linear: to_linear_smpte240, from_linear: from_linear_smpte240 }
        }
        SharpYuvTransferFunctionLog100 => {
            TransferMode::Float { to_linear: to_linear_log100, from_linear: from_linear_log100 }
        }
        SharpYuvTransferFunctionLog100Sqrt10 => TransferMode::Float {
            to_linear: to_linear_log100_sqrt10,
            from_linear: from_linear_log100_sqrt10,
        },
        SharpYuvTransferFunctionIec61966 => {
            TransferMode::Float { to_linear: to_linear_iec61966, from_linear: from_linear_iec61966 }
        }
        SharpYuvTransferFunctionBt1361 => {
            TransferMode::Float { to_linear: to_linear_bt1361, from_linear: from_linear_bt1361 }
        }
        SharpYuvTransferFunctionSmpte2084 => {
            TransferMode::Float { to_linear: to_linear_pq, from_linear: from_linear_pq }
        }
        SharpYuvTransferFunctionSmpte428 => {
            TransferMode::Float { to_linear: to_linear_smpte428, from_linear: from_linear_smpte428 }
        }
        SharpYuvTransferFunctionHlg => {
            TransferMode::Float { to_linear: to_linear_hlg, from_linear: from_linear_hlg }
        }
        SharpYuvTransferFunctionNum => TransferMode::Invalid,
    }
}

/// Initializes precomputed BT.709 and sRGB gamma lookup tables.
pub(crate) fn sharp_yuv_init_gamma_tables() {
    let _ = gamma_tables();
}

/// Converts a `bit_depth`-bit gamma color value to a 16-bit linear value.
pub(crate) fn sharp_yuv_gamma_to_linear(
    v: u16,
    bit_depth: i32,
    transfer_type: SharpYuvTransferFunctionType,
) -> u32 {
    match transfer_mode(transfer_type) {
        TransferMode::TableBt709 => to_linear(v, bit_depth, &gamma_tables().gamma_to_linear_s),
        TransferMode::TableSrgb => to_linear(v, bit_depth, &gamma_tables().gamma_to_linear_srgb),
        TransferMode::Linear => v as u32,
        TransferMode::Float { to_linear: convert, .. } => {
            let v_float = v as f32 / ((1u32 << bit_depth) - 1) as f32;
            roundf(convert(v_float) * ((1 << 16) - 1) as f32) as u32
        }
        TransferMode::Invalid => {
            debug_assert!(false);
            0
        }
    }
}

/// Converts a 16-bit linear color value to a `bit_depth`-bit gamma value.
pub(crate) fn sharp_yuv_linear_to_gamma(
    v: u32,
    bit_depth: i32,
    transfer_type: SharpYuvTransferFunctionType,
) -> u16 {
    match transfer_mode(transfer_type) {
        TransferMode::TableBt709 => from_linear(v, bit_depth, &gamma_tables().linear_to_gamma_s),
        TransferMode::TableSrgb => from_linear(v, bit_depth, &gamma_tables().linear_to_gamma_srgb),
        TransferMode::Linear => v as u16,
        TransferMode::Float { from_linear: convert, .. } => {
            let v_float = v as f32 / ((1 << 16) - 1) as f32;
            let gamma = convert(v_float);
            roundf(gamma * ((1u32 << bit_depth) - 1) as f32) as u16
        }
        TransferMode::Invalid => {
            debug_assert!(false);
            0
        }
    }
}

/// Initializes precomputed tables. Must be called once before calling
/// SharpYuvGammaToLinear or SharpYuvLinearToGamma.
#[allow(non_snake_case, unsafe_code)]
// SAFETY: `prefix!(SharpYuvInitGammaTables)` is globally unique in the final
// linked artifact and matches the C declaration in `sharpyuv/sharpyuv_gamma.h`.
#[unsafe(export_name = prefix!(SharpYuvInitGammaTables))]
pub extern "C" fn SharpYuvInitGammaTables() {
    sharp_yuv_init_gamma_tables();
}

/// Converts a 'bit_depth'-bit gamma color value to a 16-bit linear value.
#[allow(non_snake_case, unsafe_code)]
// SAFETY: `prefix!(SharpYuvGammaToLinear)` is globally unique in the final
// linked artifact and matches the C declaration in `sharpyuv/sharpyuv_gamma.h`.
#[unsafe(export_name = prefix!(SharpYuvGammaToLinear))]
pub extern "C" fn SharpYuvGammaToLinear(
    v: u16,
    bit_depth: libc::c_int,
    transfer_type: SharpYuvTransferFunctionType,
) -> u32 {
    sharp_yuv_gamma_to_linear(v, bit_depth, transfer_type)
}

/// Converts a 16-bit linear color value to a 'bit_depth'-bit gamma value.
#[allow(non_snake_case, unsafe_code)]
// SAFETY: `prefix!(SharpYuvLinearToGamma)` is globally unique in the final
// linked artifact and matches the C declaration in `sharpyuv/sharpyuv_gamma.h`.
#[unsafe(export_name = prefix!(SharpYuvLinearToGamma))]
pub extern "C" fn SharpYuvLinearToGamma(
    v: u32,
    bit_depth: libc::c_int,
    transfer_type: SharpYuvTransferFunctionType,
) -> u16 {
    sharp_yuv_linear_to_gamma(v, bit_depth, transfer_type)
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn gamma_tables_concurrent_init_is_monotonic_with_sentinels() -> Result<()> {
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    sharp_yuv_init_gamma_tables();
                    let _ = gamma_tables();
                });
            }
        });
        let tables = gamma_tables();
        for tab in [
            tables.gamma_to_linear_s.as_slice(),
            tables.gamma_to_linear_srgb.as_slice(),
            tables.linear_to_gamma_s.as_slice(),
            tables.linear_to_gamma_srgb.as_slice(),
        ] {
            verify_eq!(tab[tab.len() - 1], tab[tab.len() - 2])?;
            for pair in tab.windows(2) {
                verify_le!(pair[0], pair[1])?;
            }
        }
        Ok(())
    }

    #[gtest]
    fn to_linear_direct_and_interpolated_srgb_lookup() -> Result<()> {
        let tables = gamma_tables();
        // 10-bit uses direct lookup without interpolation.
        verify_eq!(
            sharp_yuv_gamma_to_linear(
                512,
                10,
                SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb,
            ),
            tables.gamma_to_linear_srgb[512]
        )?;
        // 8-bit shifts index left by 2.
        verify_eq!(
            sharp_yuv_gamma_to_linear(
                128,
                8,
                SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb,
            ),
            tables.gamma_to_linear_srgb[128 << 2]
        )?;
        // 12-bit interpolates between adjacent 10-bit entries.
        let v12 = sharp_yuv_gamma_to_linear(
            513,
            12,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb,
        );
        verify_ge!(v12, tables.gamma_to_linear_srgb[513 >> 2])?;
        verify_le!(v12, tables.gamma_to_linear_srgb[(513 >> 2) + 1])?;
        Ok(())
    }

    #[gtest]
    fn bt1361_negative_and_bt709_branches() -> Result<()> {
        verify_eq!(to_linear_bt1361(-0.5), -0.25)?;
        verify_eq!(from_linear_bt1361(-0.5), -0.25)?;
        verify_lt!(to_linear_bt1361(-0.1), 0.0)?;
        verify_gt!(to_linear_bt1361(-0.1), -0.25)?;
        verify_lt!(from_linear_bt1361(-0.1), 0.0)?;
        verify_gt!(from_linear_bt1361(-0.1), -0.25)?;

        for sample in [0.0f32, 0.01, 0.05, 0.5, 1.0, 1.25] {
            verify_eq!(to_linear_bt1361(sample), to_linear_709(sample))?;
            verify_eq!(from_linear_bt1361(sample), from_linear_709(sample))?;
        }
        Ok(())
    }

    #[gtest]
    fn safe_gamma_helpers_match_c_abi_shims() -> Result<()> {
        use SharpYuvTransferFunctionType::*;
        let transfer_types = [
            SharpYuvTransferFunctionBt709,
            SharpYuvTransferFunctionBt470M,
            SharpYuvTransferFunctionBt470Bg,
            SharpYuvTransferFunctionBt601,
            SharpYuvTransferFunctionSmpte240,
            SharpYuvTransferFunctionLinear,
            SharpYuvTransferFunctionLog100,
            SharpYuvTransferFunctionLog100Sqrt10,
            SharpYuvTransferFunctionIec61966,
            SharpYuvTransferFunctionBt1361,
            SharpYuvTransferFunctionSrgb,
            SharpYuvTransferFunctionBt2020_10Bit,
            SharpYuvTransferFunctionBt2020_12Bit,
            SharpYuvTransferFunctionSmpte2084,
            SharpYuvTransferFunctionSmpte428,
            SharpYuvTransferFunctionHlg,
        ];
        for transfer_type in transfer_types {
            for bit_depth in [8, 10, 12, 16] {
                let max_gamma = ((1u32 << bit_depth) - 1) as u16;
                for v in [0u16, 1, max_gamma / 2, max_gamma] {
                    let safe_lin = sharp_yuv_gamma_to_linear(v, bit_depth, transfer_type);
                    let abi_lin = SharpYuvGammaToLinear(v, bit_depth, transfer_type);
                    verify_eq!(safe_lin, abi_lin)?;
                }
                for v in [0u32, 1, 32768, 65535] {
                    let safe_gam = sharp_yuv_linear_to_gamma(v, bit_depth, transfer_type);
                    let abi_gam = SharpYuvLinearToGamma(v, bit_depth, transfer_type);
                    verify_eq!(safe_gam, abi_gam)?;
                }
            }
        }
        Ok(())
    }

    #[gtest]
    fn from_linear_clamps_to_max_bit_depth() -> Result<()> {
        let tables = gamma_tables();
        verify_eq!(from_linear(1 << 16, 8, &tables.linear_to_gamma_s), 255)?;
        verify_eq!(from_linear(1 << 16, 10, &tables.linear_to_gamma_srgb), 1023)?;
        verify_eq!(from_linear(1 << 16, 16, &tables.linear_to_gamma_s), 65535)?;
        Ok(())
    }
}
