// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Metadata types and functions.

#![deny(unsafe_code)]

use crate::example_format_decode::metadata::{Metadata, MetadataPayload};
use libc::{c_char, c_int, c_void, free, malloc, size_t};
use std::{ptr, slice};

impl MetadataPayload {
    /// Frees `self.bytes` if non-null and resets `self` to empty.
    ///
    /// # Safety
    ///
    /// `self.bytes` must be null or an exclusively owned, live pointer allocated
    /// by `libc::malloc`, `libc::calloc`, or `libc::realloc` that will not be
    /// accessed or freed again after this call.
    #[allow(unsafe_code)]
    pub unsafe fn delete(&mut self) {
        if !self.bytes.is_null() {
            // SAFETY: `self.bytes` is non-null (checked above), and by `# Safety`
            // precondition it is an exclusively owned, live `libc` heap allocation
            // that is not accessed or freed again after this call.
            unsafe { free(self.bytes.cast::<c_void>()) };
        }
        *self = Self::default();
    }

    /// Allocates a `libc::malloc` buffer for `data` and stores it in `self`.
    ///
    /// Returns `false` if `data` is empty or allocation fails, leaving `self`
    /// unchanged. Uses `libc::malloc` so `MetadataPayload::delete` and C callers
    /// can free `self.bytes` with `libc::free` alongside JPEG/PNG/WIC decoders.
    #[must_use]
    #[allow(unsafe_code)]
    pub fn copy_from(&mut self, data: &[u8]) -> bool {
        if data.is_empty() {
            return false;
        }
        // SAFETY: `data.len() > 0` (checked above).
        let bytes = unsafe { malloc(data.len()) }.cast::<u8>();
        if bytes.is_null() {
            return false;
        }
        // SAFETY: `data.as_ptr()` is valid for reading `data.len()` initialized
        // bytes from a live Rust slice, `bytes` is a non-null, freshly
        // `malloc`-allocated buffer of `data.len()` writable bytes (with
        // alignment 1 for `u8`), and the fresh allocation cannot overlap `data`.
        unsafe { ptr::copy_nonoverlapping(data.as_ptr(), bytes, data.len()) };
        self.bytes = bytes;
        self.size = data.len();
        true
    }
}

impl Metadata {
    /// Resets all metadata payloads to empty without freeing prior buffers.
    pub fn init(&mut self) {
        *self = Self::default();
    }

    /// Frees all metadata payloads in `self` and resets them to empty.
    ///
    /// # Safety
    ///
    /// Each payload (`exif`, `iccp`, `xmp`) must satisfy
    /// [`MetadataPayload::delete`]'s `# Safety` contract.
    #[allow(unsafe_code)]
    pub unsafe fn free(&mut self) {
        for payload in [&mut self.exif, &mut self.iccp, &mut self.xmp] {
            // SAFETY: Each field of `self` is disjoint, and the caller guarantees
            // each payload satisfies `MetadataPayload::delete`'s `# Safety` contract.
            unsafe { payload.delete() };
        }
    }
}

/// Initializes `metadata` to empty payloads.
///
/// # Safety
///
/// If `metadata` is non-null, the caller must ensure it is properly aligned and
/// valid for exclusive writes of a [`Metadata`] (which may be uninitialized on
/// entry; any prior owned storage in `*metadata` is not freed).
// SAFETY: Declared in imageio/metadata.h; `prefix!` ensures the exported
// symbol name is globally unique under `capi_prefix` and matches the C ABI.
#[allow(unsafe_code)]
#[unsafe(export_name = prefix!(MetadataInit))]
pub unsafe extern "C" fn MetadataInit(metadata: *mut Metadata) {
    if metadata.is_null() || !metadata.is_aligned() {
        return;
    }
    // SAFETY: `metadata` is non-null, properly aligned, and the caller guarantees
    // exclusive write validity for a `Metadata` slot (which may be uninitialized;
    // `ptr::write` does not drop old contents).
    unsafe { metadata.write(Metadata::default()) };
}

/// Frees `payload`'s buffer and resets it to empty.
///
/// # Safety
///
/// If `payload` is non-null:
/// - It must be properly aligned, dereferenceable, initialized, and valid for
///   exclusive reads and writes of a [`MetadataPayload`] for this call.
/// - `(*payload).bytes` must satisfy [`MetadataPayload::delete`]'s `# Safety`
///   contract.
// SAFETY: Declared in imageio/metadata.h; `prefix!` ensures the exported
// symbol name is globally unique under `capi_prefix` and matches the C ABI.
#[allow(unsafe_code)]
#[unsafe(export_name = prefix!(MetadataPayloadDelete))]
pub unsafe extern "C" fn MetadataPayloadDelete(payload: *mut MetadataPayload) {
    if payload.is_null() || !payload.is_aligned() {
        return;
    }
    // SAFETY: `payload` is non-null, aligned, and the caller guarantees exclusive
    // access to an initialized `MetadataPayload` for the duration of this call.
    let payload_ref = unsafe { &mut *payload };
    // SAFETY: Caller guarantees `(*payload).bytes` satisfies
    // `MetadataPayload::delete`'s `# Safety` contract.
    unsafe { payload_ref.delete() };
}

/// Frees all payload buffers in `metadata` and resets them to empty.
///
/// # Safety
///
/// If `metadata` is non-null:
/// - It must be properly aligned, dereferenceable, initialized, and valid for
///   exclusive reads and writes of a [`Metadata`] for the duration of this call.
/// - Every payload (`exif`, `iccp`, `xmp`) must satisfy
///   [`MetadataPayload::delete`]'s `# Safety` contract.
// SAFETY: Declared in imageio/metadata.h; `prefix!` ensures the exported
// symbol name is globally unique under `capi_prefix` and matches the C ABI.
#[allow(unsafe_code)]
#[unsafe(export_name = prefix!(MetadataFree))]
pub unsafe extern "C" fn MetadataFree(metadata: *mut Metadata) {
    if metadata.is_null() || !metadata.is_aligned() {
        return;
    }
    // SAFETY: `metadata` is non-null, aligned, and the caller guarantees exclusive
    // access to an initialized `Metadata` for the duration of this call.
    let metadata_ref = unsafe { &mut *metadata };
    // SAFETY: Caller guarantees every payload in `*metadata` satisfies
    // `Metadata::free`'s `# Safety` contract.
    unsafe { metadata_ref.free() };
}

/// Stores `metadata` to `payload->bytes`, returning `0` on error and `1` on success.
///
/// # Safety
///
/// When `metadata` is non-null, `metadata_len > 0`, and `payload` is non-null:
/// - `metadata` must point to at least `metadata_len` consecutive initialized
///   bytes within a single live allocation of size `<= isize::MAX` bytes, valid
///   for reads and not mutated concurrently for the duration of this call.
/// - `payload` must be properly aligned, dereferenceable, initialized, and valid
///   for exclusive reads and writes of a [`MetadataPayload`] for this call, and
///   must not overlap `metadata[..metadata_len]`.
#[must_use]
// SAFETY: Declared in imageio/metadata.h; `prefix!` ensures the exported
// symbol name is globally unique under `capi_prefix` and matches the C ABI.
#[allow(unsafe_code)]
#[unsafe(export_name = prefix!(MetadataCopy))]
pub unsafe extern "C" fn MetadataCopy(
    metadata: *const c_char,
    metadata_len: size_t,
    payload: *mut MetadataPayload,
) -> c_int {
    if metadata.is_null()
        || metadata_len == 0
        || metadata_len > isize::MAX as usize
        || payload.is_null()
        || !payload.is_aligned()
    {
        return 0;
    }
    // SAFETY: `metadata` is non-null, `c_char`/`u8` has alignment 1,
    // `metadata_len <= isize::MAX as usize`, and the caller guarantees `metadata`
    // points to `metadata_len` consecutive initialized, immutably valid bytes
    // within a single live allocation, disjoint from `payload`.
    let src = unsafe { slice::from_raw_parts(metadata.cast::<u8>(), metadata_len) };
    // SAFETY: `payload` is non-null, aligned, disjoint from `metadata`, and the
    // caller guarantees exclusive access to an initialized `MetadataPayload` for
    // the duration of this call.
    let payload_ref = unsafe { &mut *payload };
    c_int::from(payload_ref.copy_from(src))
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use std::mem::MaybeUninit;

    #[gtest]
    fn test_metadata_init_and_default() {
        let mut metadata = Metadata::default();
        metadata.exif.size = 42;
        metadata.init();
        expect_true!(metadata.exif.bytes.is_null());
        expect_eq!(metadata.exif.size, 0);
        expect_true!(metadata.iccp.bytes.is_null());
        expect_eq!(metadata.iccp.size, 0);
        expect_true!(metadata.xmp.bytes.is_null());
        expect_eq!(metadata.xmp.size, 0);
    }

    #[gtest]
    #[allow(unsafe_code)]
    fn test_payload_copy_from_and_delete() {
        let mut payload = MetadataPayload::default();
        expect_false!(payload.copy_from(&[]));
        expect_true!(payload.bytes.is_null());
        expect_eq!(payload.size, 0);

        let src = b"exif-payload";
        expect_true!(payload.copy_from(src));
        expect_false!(payload.bytes.is_null());
        expect_eq!(payload.size, src.len());
        // SAFETY: `copy_from` succeeded, so `payload.bytes` points to `src.len()`
        // initialized bytes in a live `libc::malloc` allocation.
        let copied = unsafe { slice::from_raw_parts(payload.bytes, payload.size) };
        expect_eq!(copied, src);

        // SAFETY: `payload.bytes` was allocated by `copy_from` via `libc::malloc`.
        unsafe { payload.delete() };
        expect_true!(payload.bytes.is_null());
        expect_eq!(payload.size, 0);

        // SAFETY: `payload.bytes` is null, so a second `delete` is a safe no-op.
        unsafe { payload.delete() };
        expect_true!(payload.bytes.is_null());
        expect_eq!(payload.size, 0);
    }

    #[gtest]
    #[allow(unsafe_code)]
    fn test_metadata_free_clears_all_payloads() {
        let mut metadata = Metadata::default();
        expect_true!(metadata.exif.copy_from(b"exif"));
        expect_true!(metadata.iccp.copy_from(b"iccp"));
        expect_true!(metadata.xmp.copy_from(b"xmp"));

        // SAFETY: All three payloads were allocated by `copy_from` via `libc::malloc`.
        unsafe { metadata.free() };
        expect_true!(metadata.exif.bytes.is_null());
        expect_eq!(metadata.exif.size, 0);
        expect_true!(metadata.iccp.bytes.is_null());
        expect_eq!(metadata.iccp.size, 0);
        expect_true!(metadata.xmp.bytes.is_null());
        expect_eq!(metadata.xmp.size, 0);
    }

    #[gtest]
    #[allow(unsafe_code)]
    fn test_c_abi_null_and_roundtrip() {
        let mut uninit = MaybeUninit::<Metadata>::uninit();
        // SAFETY: Null pointer is rejected safely without dereferencing.
        unsafe { MetadataInit(ptr::null_mut()) };
        // SAFETY: `uninit.as_mut_ptr()` is aligned and writable for `Metadata`.
        unsafe { MetadataInit(uninit.as_mut_ptr()) };
        // SAFETY: `MetadataInit` initialized all fields of `uninit`.
        let mut metadata = unsafe { uninit.assume_init() };
        expect_true!(metadata.exif.bytes.is_null());
        expect_eq!(metadata.exif.size, 0);

        let data = b"icc-data";
        // SAFETY: Null source pointer returns 0 without dereferencing.
        expect_eq!(unsafe { MetadataCopy(ptr::null(), data.len(), &mut metadata.iccp) }, 0);
        // SAFETY: Zero length returns 0 without reading `data`.
        expect_eq!(
            unsafe { MetadataCopy(data.as_ptr().cast::<c_char>(), 0, &mut metadata.iccp) },
            0
        );
        // SAFETY: Length exceeding `isize::MAX` returns 0 without reading `data`.
        expect_eq!(
            unsafe {
                MetadataCopy(
                    data.as_ptr().cast::<c_char>(),
                    (isize::MAX as usize) + 1,
                    &mut metadata.iccp,
                )
            },
            0
        );
        // SAFETY: Null destination payload returns 0 without dereferencing.
        expect_eq!(
            unsafe { MetadataCopy(data.as_ptr().cast::<c_char>(), data.len(), ptr::null_mut()) },
            0
        );
        // SAFETY: `data` holds `data.len()` initialized bytes, disjoint from `&mut metadata.iccp`.
        expect_eq!(
            unsafe { MetadataCopy(data.as_ptr().cast::<c_char>(), data.len(), &mut metadata.iccp) },
            1
        );
        expect_eq!(metadata.iccp.size, data.len());
        // SAFETY: `MetadataCopy` succeeded for `data.len()` bytes.
        let iccp_slice = unsafe { slice::from_raw_parts(metadata.iccp.bytes, metadata.iccp.size) };
        expect_eq!(iccp_slice, data);

        // SAFETY: Null payload pointer is a no-op.
        unsafe { MetadataPayloadDelete(ptr::null_mut()) };
        // SAFETY: Null metadata pointer is a no-op.
        unsafe { MetadataFree(ptr::null_mut()) };
        // SAFETY: `&mut metadata` holds a valid `MetadataCopy` payload.
        unsafe { MetadataFree(&mut metadata) };
        expect_true!(metadata.iccp.bytes.is_null());
        expect_eq!(metadata.iccp.size, 0);
    }
}

// -----------------------------------------------------------------------------
