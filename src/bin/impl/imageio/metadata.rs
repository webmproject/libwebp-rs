// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Metadata types and functions.
use libc::{c_char, c_int, size_t};

pub use crate::example_format_decode::metadata_impl::*;

#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct MetadataPayload {
    pub bytes: *mut u8,
    pub size: size_t,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct Metadata {
    pub exif: MetadataPayload,
    pub iccp: MetadataPayload,
    pub xmp: MetadataPayload,
}

#[macro_export]
macro_rules! METADATA_OFFSET {
    ($field:ident) => {
        ::core::mem::offset_of!($crate::example_format_decode::metadata::Metadata, $field)
    };
}
