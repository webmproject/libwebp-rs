// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#![allow(unused)]

mod alpha_processing;
pub use alpha_processing::*;

mod alpha_processing_neon;
pub use alpha_processing_neon::*;

mod alpha_processing_sse2;
pub use alpha_processing_sse2::*;

mod alpha_processing_sse41;
pub use alpha_processing_sse41::*;

mod common_sse2;
pub use common_sse2::*;

mod common_sse41;
pub use common_sse41::*;

#[macro_use]
mod cpu;
pub use cpu::*;
mod cpu_impl;
pub use cpu_impl::*;

mod cost;
pub use cost::*;

mod cost_neon;
pub use cost_neon::*;

mod cost_sse2;
pub use cost_sse2::*;

mod dec;
pub use dec::*;

mod dec_sse2;
pub use dec_sse2::*;

mod dec_clip_tables;
pub use dec_clip_tables::*;

mod dec_neon;
pub use dec_neon::*;

mod dec_sse41;
pub use dec_sse41::*;

mod filters_sse2;
pub use filters_sse2::*;

mod dsp;
pub use dsp::*;

mod enc;
pub use enc::*;

mod enc_neon;
pub use enc_neon::*;

mod enc_sse2;
pub use enc_sse2::*;

mod enc_sse41;
pub use enc_sse41::*;

mod filters;
pub use filters::*;

mod filters_neon;
pub use filters_neon::*;

mod lossless_enc_avx2;
pub use lossless_enc_avx2::*;

mod lossless_enc_neon;
pub use lossless_enc_neon::*;

mod lossless_enc_sse41;
pub use lossless_enc_sse41::*;

mod lossless;
pub use lossless::*;

mod lossless_impl;
pub use lossless_impl::*;

mod lossless_common;
pub use lossless_common::*;

mod lossless_enc;
pub use lossless_enc::*;

mod lossless_enc_sse2;
pub use lossless_enc_sse2::*;

mod lossless_neon;
pub use lossless_neon::*;

mod lossless_sse2;
pub use lossless_sse2::*;

mod lossless_sse41;
pub use lossless_sse41::*;

mod lossless_avx2;
pub use lossless_avx2::*;

mod neon;
pub use neon::*;

mod quant;
pub use quant::*;

mod rescaler;
pub use rescaler::*;

mod rescaler_neon;
pub use rescaler_neon::*;

mod rescaler_sse2;
pub use rescaler_sse2::*;

mod ssim;
pub use ssim::*;

mod ssim_sse2;
pub use ssim_sse2::*;

mod upsampling;
pub use upsampling::*;

mod upsampling_sse2;
pub use upsampling_sse2::*;

mod upsampling_sse41;
pub use upsampling_sse41::*;

mod upsampling_neon;
pub use upsampling_neon::*;

mod yuv;
pub use yuv::*;

mod yuv_impl;
pub use yuv_impl::*;

mod yuv_neon;
pub use yuv_neon::*;

mod yuv_sse2;
pub use yuv_sse2::*;

mod yuv_sse41;
pub use yuv_sse41::*;

// Defined locally because `core::arch::x86::_MM_SHUFFLE` and
// `core::arch::x86_64::_MM_SHUFFLE` are unstable and require
// `#![feature(stdarch_x86_mm_shuffle)]`.
#[allow(non_snake_case)]
pub const fn _MM_SHUFFLE(z: u32, y: u32, x: u32, w: u32) -> i32 {
    ((z << 6) | (y << 4) | (x << 2) | w) as i32
}
