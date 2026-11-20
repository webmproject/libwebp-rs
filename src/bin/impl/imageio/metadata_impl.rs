// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Metadata types and functions.

use crate::example_format_decode::metadata::{Metadata, MetadataPayload};
use libc::{c_char, c_int, c_void, free, malloc, memcpy, size_t};
use std::ptr;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn MetadataInit(metadata: *mut Metadata) {
    if metadata.is_null() {
        return;
    }
    unsafe {
        ptr::write(metadata, Metadata::default());
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn MetadataPayloadDelete(payload: *mut MetadataPayload) {
    if payload.is_null() {
        return;
    }
    unsafe {
        free((*payload).bytes as *mut c_void);
        (*payload).bytes = ptr::null_mut();
        (*payload).size = 0;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn MetadataFree(metadata: *mut Metadata) {
    if metadata.is_null() {
        return;
    }
    unsafe {
        MetadataPayloadDelete(ptr::addr_of_mut!((*metadata).exif));
        MetadataPayloadDelete(ptr::addr_of_mut!((*metadata).iccp));
        MetadataPayloadDelete(ptr::addr_of_mut!((*metadata).xmp));
    }
}

/// Stores 'metadata' to 'payload->bytes', returns false on allocation error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn MetadataCopy(
    metadata: *const c_char,
    metadata_len: size_t,
    payload: *mut MetadataPayload,
) -> c_int {
    if metadata.is_null() || metadata_len == 0 || payload.is_null() {
        return 0;
    }
    unsafe {
        (*payload).bytes = malloc(metadata_len) as *mut u8;
        if (*payload).bytes.is_null() {
            return 0;
        }
        (*payload).size = metadata_len;
        memcpy((*payload).bytes as *mut c_void, metadata as *const c_void, metadata_len);
    }
    1
}

// -----------------------------------------------------------------------------
