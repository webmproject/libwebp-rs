// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#![deny(rust_2024_compatibility)]
#![warn(clippy::needless_late_init)]
#![warn(clippy::useless_let_if_seq)]

#[cfg(feature = "capi_prefix")]
macro_rules! prefix {
    ($name:expr) => {
        concat!("R_", stringify!($name))
    };
}

#[cfg(not(feature = "capi_prefix"))]
macro_rules! prefix {
    ($name:expr) => {
        stringify!($name)
    };
}

pub use sharpyuv::{
    sharp_yuv_options_init, sharpyuv_make_version, SharpYuvConversionMatrix, SharpYuvOptions,
    SharpYuvTransferFunctionType, SHARPYUV_VERSION, SHARPYUV_VERSION_MAJOR, SHARPYUV_VERSION_MINOR,
    SHARPYUV_VERSION_PATCH,
};
pub use sharpyuv_cpu::VP8CPUInfo;
pub use sharpyuv_csp::{
    SharpYuvColorSpace, SharpYuvMatrixType, SharpYuvRange, PREDEFINED_MATRIX_TYPES,
};
pub use sharpyuv_csp_impl::{
    sharp_yuv_compute_conversion_matrix, sharp_yuv_get_conversion_matrix,
    SharpYuvComputeConversionMatrix, SharpYuvGetConversionMatrix,
};
pub(crate) use sharpyuv_gamma_impl::{
    gamma_tables, SHARPYUV_GAMMA_TO_LINEAR_BITS, SHARPYUV_GAMMA_TO_LINEAR_TAB_BITS,
};
pub use sharpyuv_gamma_impl::{
    SharpYuvGammaToLinear, SharpYuvInitGammaTables, SharpYuvLinearToGamma,
};
pub use sharpyuv_impl::{
    SharpYuvConvert, SharpYuvConvertWithOptions, SharpYuvGetVersion, SharpYuvInit,
    SharpYuvOptionsInitInternal,
};

pub(crate) use sharpyuv_avx2::*;
pub(crate) use sharpyuv_cpu::*;
pub(crate) use sharpyuv_dsp::*;
pub(crate) use sharpyuv_neon::*;
pub(crate) use sharpyuv_sse2::*;

mod sharpyuv;
mod sharpyuv_avx2;
mod sharpyuv_cpu;
mod sharpyuv_csp;
mod sharpyuv_csp_impl;
mod sharpyuv_dsp;
mod sharpyuv_gamma;
mod sharpyuv_gamma_impl;
mod sharpyuv_impl;
mod sharpyuv_neon;
mod sharpyuv_sse2;

#[cfg(test)]
pub(crate) static SHARPYUV_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
