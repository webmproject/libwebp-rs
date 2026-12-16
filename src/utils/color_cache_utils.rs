// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Color Cache for WebP Lossless

use crate::utils::{WebPSafeCalloc, WebPSafeFree};
use libc::{c_int, c_void, memcpy};
use std::{mem, ptr};

//------------------------------------------------------------------------------
// VP8LColorCache.

const HASH_MUL: u32 = 0x1e35a7bd;

#[inline(always)]
pub fn vp8l_hash_pix(argb: u32, shift: c_int) -> c_int {
    argb.wrapping_mul(HASH_MUL).wrapping_shr(shift as u32) as c_int
}

/// Main color cache struct.
#[repr(C)]
#[derive(Default)]
pub struct VP8LColorCache {
    /// color entries
    pub colors: *mut u32,
    /// Hash shift: 32 - 'hash_bits'.
    pub hash_shift: c_int,
    pub hash_bits: c_int,
}

/// Initializes the color cache with 'hash_bits' bits for the keys.
///
/// Returns false in case of memory error.
#[must_use]
pub unsafe fn vp8l_color_cache_init(color_cache: *mut VP8LColorCache, hash_bits: c_int) -> c_int {
    unsafe {
        let hash_size = 1 << hash_bits;
        let colors = WebPSafeCalloc(hash_size as u64, mem::size_of::<u32>()) as *mut u32;
        debug_assert!(!color_cache.is_null());
        debug_assert!(hash_bits > 0);
        if colors.is_null() {
            (*color_cache).colors = ptr::null_mut();
            return 0;
        }
        (*color_cache).hash_shift = 32 - hash_bits;
        (*color_cache).hash_bits = hash_bits;
        (*color_cache).colors = colors;
        1
    }
}

/// Delete the memory associated to color cache.
pub unsafe fn vp8l_color_cache_clear(color_cache: *mut VP8LColorCache) {
    unsafe {
        if !color_cache.is_null() {
            WebPSafeFree((*color_cache).colors as *mut c_void);
            (*color_cache).colors = ptr::null_mut();
        }
    }
}

pub unsafe fn vp8l_color_cache_copy(src: *const VP8LColorCache, dst: *mut VP8LColorCache) {
    unsafe {
        debug_assert!(!src.is_null());
        debug_assert!(!dst.is_null());
        debug_assert!((*src).hash_bits == (*dst).hash_bits);
        memcpy(
            (*dst).colors as *mut c_void,
            (*src).colors as *mut c_void,
            (1usize << (*dst).hash_bits) * mem::size_of::<u32>(),
        );
    }
}

#[inline(always)]
pub fn vp8l_color_cache_lookup(cc: &VP8LColorCache, key: u32) -> u32 {
    debug_assert!((key >> cc.hash_bits) == 0u32);
    unsafe { *cc.colors.add(key as usize) }
}

#[inline(always)]
pub fn vp8l_color_cache_set(cc: &VP8LColorCache, key: u32, argb: u32) {
    debug_assert!((key >> cc.hash_bits) == 0);
    unsafe {
        *cc.colors.add(key as usize) = argb;
    }
}

#[inline(always)]
pub fn vp8l_color_cache_insert(cc: &VP8LColorCache, argb: u32) {
    let key = argb.wrapping_mul(HASH_MUL).wrapping_shr(cc.hash_shift as u32) as usize;
    unsafe {
        *cc.colors.add(key) = argb;
    }
}

#[inline(always)]
pub fn vp8l_color_cache_get_index(cc: &VP8LColorCache, argb: u32) -> c_int {
    vp8l_hash_pix(argb, cc.hash_shift)
}

/// Return the key if cc contains argb, and -1 otherwise.
#[inline(always)]
pub fn vp8l_color_cache_contains(cc: &VP8LColorCache, argb: u32) -> c_int {
    let key = argb.wrapping_mul(HASH_MUL).wrapping_shr(cc.hash_shift as u32);
    if unsafe { *cc.colors.add(key as usize) } == argb {
        key as c_int
    } else {
        -1
    }
}

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::{
        vp8l_color_cache_clear, vp8l_color_cache_copy, vp8l_color_cache_init, vp8l_hash_pix,
        VP8LColorCache,
    };
    use googletest::prelude::*;
    use std::ptr;

    #[gtest]
    fn test_color_cache_init_clear() -> Result<()> {
        let mut color_cache =
            VP8LColorCache { colors: ptr::null_mut(), hash_shift: 0, hash_bits: 0 };
        let hash_bits = 8;
        let result = unsafe { vp8l_color_cache_init(&mut color_cache, hash_bits) };
        verify_that!(result, eq(1))?;
        verify_that!(color_cache.colors.is_null(), eq(false))?;
        verify_that!(color_cache.hash_bits, eq(hash_bits))?;
        verify_that!(color_cache.hash_shift, eq(32 - hash_bits))?;

        unsafe { vp8l_color_cache_clear(&mut color_cache) };
        verify_that!(color_cache.colors.is_null(), eq(true))?;
        Ok(())
    }

    #[gtest]
    fn test_color_cache_copy() -> Result<()> {
        let mut src_cache = VP8LColorCache { colors: ptr::null_mut(), hash_shift: 0, hash_bits: 0 };
        let mut dst_cache = VP8LColorCache { colors: ptr::null_mut(), hash_shift: 0, hash_bits: 0 };
        let hash_bits = 8;

        let result = unsafe { vp8l_color_cache_init(&mut src_cache, hash_bits) };
        verify_that!(result, eq(1))?;
        let result = unsafe { vp8l_color_cache_init(&mut dst_cache, hash_bits) };
        verify_that!(result, eq(1))?;

        let hash_size = 1 << hash_bits;
        for i in 0..hash_size {
            unsafe {
                *src_cache.colors.add(i) = i as u32;
            }
        }

        unsafe { vp8l_color_cache_copy(&src_cache, &mut dst_cache) };

        verify_that!(dst_cache.hash_bits, eq(src_cache.hash_bits))?;
        verify_that!(dst_cache.hash_shift, eq(src_cache.hash_shift))?;
        for i in 0..hash_size {
            verify_that!(
                unsafe { *dst_cache.colors.add(i) },
                eq(unsafe { *src_cache.colors.add(i) })
            )?;
        }

        unsafe { vp8l_color_cache_clear(&mut src_cache) };
        unsafe { vp8l_color_cache_clear(&mut dst_cache) };
        Ok(())
    }

    #[gtest]
    fn test_color_cache_clear_null() -> Result<()> {
        let mut color_cache =
            VP8LColorCache { colors: ptr::null_mut(), hash_shift: 0, hash_bits: 0 };
        // Clearing a non-initialized cache should be safe.
        unsafe { vp8l_color_cache_clear(&mut color_cache) };
        verify_that!(color_cache.colors.is_null(), eq(true))?;
        Ok(())
    }

    #[gtest]
    fn test_color_cache_clear_twice() -> Result<()> {
        let mut color_cache =
            VP8LColorCache { colors: ptr::null_mut(), hash_shift: 0, hash_bits: 0 };
        let hash_bits = 8;
        let result = unsafe { vp8l_color_cache_init(&mut color_cache, hash_bits) };
        verify_that!(result, eq(1))?;
        verify_that!(color_cache.colors.is_null(), eq(false))?;

        unsafe { vp8l_color_cache_clear(&mut color_cache) };
        verify_that!(color_cache.colors.is_null(), eq(true))?;

        // Clearing again should be safe.
        unsafe { vp8l_color_cache_clear(&mut color_cache) };
        verify_that!(color_cache.colors.is_null(), eq(true))?;
        Ok(())
    }

    #[gtest]
    fn test_vp8l_hash_pix() -> Result<()> {
        verify_that!(vp8l_hash_pix(0x12345678, 20), eq(2238))?;
        verify_that!(vp8l_hash_pix(0xabcdef01, 10), eq(3262982))?;
        verify_that!(vp8l_hash_pix(0xffffffff, 31), eq(1))?;
        verify_that!(vp8l_hash_pix(0x00000000, 16), eq(0))?;
        Ok(())
    }
}
