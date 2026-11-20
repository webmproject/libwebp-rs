// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//

#![allow(dead_code)]

macro_rules! prefix {
    ($name:expr) => {
        concat!("sharpyuv_", stringify!($name))
    };
}

#[path = "../src/dsp/cpu.rs"]
mod cpu;
#[path = "../src/dsp/cpu_impl.rs"]
mod cpu_impl;

pub use cpu::*;
pub use cpu_impl::*;

pub static mut SharpYuvGetCPUInfo: VP8CPUInfo = default_cpu_info();
