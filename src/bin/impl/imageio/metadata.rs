// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Metadata types and functions.

#![deny(unsafe_code)]

use libc::size_t;

pub use crate::example_format_decode::metadata_impl::*;

/// Raw byte buffer for a single metadata block (EXIF, ICCP, or XMP).
#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct MetadataPayload {
    /// Pointer to a `libc::malloc`-allocated buffer of `size` bytes, or null.
    pub bytes: *mut u8,
    /// Size of the `bytes` buffer in bytes.
    pub size: size_t,
}

/// Container for EXIF, ICCP, and XMP metadata payloads extracted from an image.
#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct Metadata {
    /// EXIF metadata payload.
    pub exif: MetadataPayload,
    /// ICC color profile payload.
    pub iccp: MetadataPayload,
    /// XMP metadata payload.
    pub xmp: MetadataPayload,
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};
    use googletest::prelude::*;

    #[gtest]
    fn default_metadata_is_empty() {
        let metadata = Metadata::default();
        expect_true!(metadata.exif.bytes.is_null());
        expect_eq!(metadata.exif.size, 0);
        expect_true!(metadata.iccp.bytes.is_null());
        expect_eq!(metadata.iccp.size, 0);
        expect_true!(metadata.xmp.bytes.is_null());
        expect_eq!(metadata.xmp.size, 0);
    }

    #[gtest]
    fn metadata_c_abi_layout() {
        expect_eq!(size_of::<MetadataPayload>(), 2 * size_of::<usize>());
        expect_eq!(align_of::<MetadataPayload>(), align_of::<*mut u8>());
        expect_eq!(offset_of!(MetadataPayload, bytes), 0);
        expect_eq!(offset_of!(MetadataPayload, size), size_of::<*mut u8>());

        expect_eq!(size_of::<Metadata>(), 3 * size_of::<MetadataPayload>());
        expect_eq!(align_of::<Metadata>(), align_of::<MetadataPayload>());
        expect_eq!(offset_of!(Metadata, exif), 0);
        expect_eq!(offset_of!(Metadata, iccp), size_of::<MetadataPayload>());
        expect_eq!(offset_of!(Metadata, xmp), 2 * size_of::<MetadataPayload>());
    }
}
