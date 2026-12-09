// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Common types + memory wrappers.

pub use crate::utils::{WebPFree, WebPMalloc};

// Mapping of attributes/defines:
//
//  WEBP_INLINE        -->  `#[inline(always)]` (it's not always inlined, just a hint!)
//  WEBP_ALWAYS_INLINE -->  `#[inline(always)]`
//  WEBP_NODISCARD     -->  `#[must_use]`
//  WEBP_FALLTHROUGH   -->  N/A: Rust match arms do not fall through
//  WEBP_EXTERN        -->  `extern` (usually, since it can mean many things in C++)

/// Const function to check ABI compatibility (same major revision number).
#[must_use]
pub const fn webp_abi_is_incompatible(a: i32, b: i32) -> bool {
    (a >> 8) != (b >> 8)
}

// TODO(felipeamp): consider doing the following conversions in a second pass, if possible.
// Mapping of malloc/free functions (use `.into_raw()` to get raw ptrs):
//
//  WebPMalloc(size_t size_of_type_t)
//     --> `Box::new(MaybeUninit::uninit())`
//  WebPSafeMalloc(uint64_t nmemb, size_t size_of_type_t)
//     --> `Box<[MaybeUninit::<T>; nmemb]>`
//  WebPSafeCalloc(uint64_t nmemb, size_t size_of_type_t)
//     --> `Box<[T::default(); nmemb]>` (assuming `T::default()` returns the zero value of type T)
//  WebPFree(void* ptr)           -->  (not needed in Rust, Box deallocates at drop time)
//  WebPSafeFree(void* ptr)       -->  (not needed in Rust, Vec deallocates at drop time)
