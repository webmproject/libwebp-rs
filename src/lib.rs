// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

//! Rust port of the libwebp image library.

#![deny(rust_2024_compatibility)]
#![deny(unused_must_use)]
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

pub mod dec;
pub mod demux;
#[macro_use]
pub mod dsp;
pub(crate) use dsp::{CPUFeature, VP8CPUInfo, VP8GetCPUInfo, get_vp8_cpu_info};
#[cfg(test)]
pub(crate) use dsp::CPU_TEST_LOCK;
pub mod enc;
pub mod mux;
pub mod utils;

pub mod webp;

