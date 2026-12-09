// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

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

pub mod image_dec;
pub mod image_enc;
pub mod imageio_util;
pub mod jpegdec;
pub mod metadata;
pub mod pngdec;
pub mod pnmdec;
pub mod tiffdec;
pub mod webpdec;
pub mod wicdec;

pub(crate) mod image_enc_impl;
pub(crate) mod imageio_util_impl;
pub(crate) mod jpeg_ffi;
pub(crate) mod metadata_impl;
pub(crate) mod png_ffi;
pub(crate) mod pngdec_impl;
pub(crate) mod wic_ffi;
