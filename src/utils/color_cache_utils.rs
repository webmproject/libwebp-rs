// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Color Cache for WebP Lossless

#![deny(unsafe_code)]

use crate::utils::try_vec_filled;
use crate::webp::format_constants::MAX_CACHE_BITS;
use libc::c_int;

//------------------------------------------------------------------------------
// VP8LColorCache.

const HASH_MUL: u32 = 0x1e35a7bd;

#[inline(always)]
pub fn vp8l_hash_pix(argb: u32, shift: c_int) -> c_int {
    ((argb.wrapping_mul(HASH_MUL)) >> shift) as c_int
}

/// Computes the color-cache index for `$argb` in `0..$colors.len()`.
///
/// Kept as a macro rather than a helper function so `% len` stays in the same
/// function as slice indexing; otherwise LLVM lowers `% len` to `& (len - 1)`
/// before inlining and loses the bounds-check elimination proof.
macro_rules! hash_index {
    ($colors:expr, $argb:expr) => {{
        let len = ($colors).len();
        assert!(len.is_power_of_two());
        let shift = VP8LColorCache::hash_shift(len);
        (($argb).wrapping_mul(HASH_MUL).wrapping_shr(shift) as usize) % len
    }};
}

/// Main color cache struct.
#[derive(Debug)]
pub struct VP8LColorCache {
    /// Color entries (`1 << hash_bits` elements, where `1 <= hash_bits <= MAX_CACHE_BITS`).
    colors: Box<[u32]>,
}

impl VP8LColorCache {
    #[inline(always)]
    fn hash_shift(len: usize) -> u32 {
        32u32.wrapping_sub(len.trailing_zeros())
    }

    /// Creates a color cache with `1 << hash_bits` zeroed entries.
    ///
    /// Returns `None` if `hash_bits` is outside `1..=MAX_CACHE_BITS` or on allocation failure.
    #[must_use]
    pub fn new(hash_bits: c_int) -> Option<Self> {
        if !(1..=MAX_CACHE_BITS).contains(&hash_bits) {
            return None;
        }
        let colors = try_vec_filled(1usize << (hash_bits as u32), 0)?.into_boxed_slice();
        Some(Self { colors })
    }

    /// Returns the number of hash bits (`1..=MAX_CACHE_BITS`).
    #[inline(always)]
    #[must_use]
    pub fn hash_bits(&self) -> c_int {
        self.colors.len().trailing_zeros() as c_int
    }

    /// Copies all color entries from `src` into `self`.
    ///
    /// # Panics
    ///
    /// Panics if `self.hash_bits() != src.hash_bits()`.
    pub fn copy_from(&mut self, src: &Self) {
        self.colors.copy_from_slice(&src.colors);
    }

    /// Returns the ARGB color stored at `key`.
    ///
    /// # Panics
    ///
    /// Panics if `key >= (1 << self.hash_bits())`.
    #[inline(always)]
    #[must_use]
    pub fn lookup(&self, key: u32) -> u32 {
        self.colors[key as usize]
    }

    /// Stores `argb` at `key`.
    ///
    /// # Panics
    ///
    /// Panics if `key >= (1 << self.hash_bits())`.
    #[inline(always)]
    pub fn set(&mut self, key: u32, argb: u32) {
        self.colors[key as usize] = argb;
    }

    #[inline(always)]
    pub fn insert(&mut self, argb: u32) {
        let key = hash_index!(self.colors, argb);
        self.colors[key] = argb;
    }

    /// Inserts all ARGB pixels from `pixels` into the color cache.
    ///
    /// Kept out-of-line so hot decoder callers do not inline multiple unrolled
    /// copies of this loop and spill registers on non-cache paths.
    #[inline(never)]
    pub fn insert_slice(&mut self, pixels: &[u32]) {
        for &argb in pixels {
            self.insert(argb);
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn get_index(&self, argb: u32) -> u32 {
        argb.wrapping_mul(HASH_MUL).wrapping_shr(Self::hash_shift(self.colors.len()))
    }

    /// Returns the key if the cache contains `argb`, and `None` otherwise.
    #[inline(always)]
    #[must_use]
    pub fn contains(&self, argb: u32) -> Option<u32> {
        let key = hash_index!(self.colors, argb);
        (self.colors[key] == argb).then_some(key as u32)
    }
}

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::{vp8l_hash_pix, VP8LColorCache};
    use crate::webp::format_constants::MAX_CACHE_BITS;
    use googletest::prelude::*;

    #[gtest]
    fn test_color_cache_new_and_lookup() -> Result<()> {
        let hash_bits = 8;
        let mut cache = VP8LColorCache::new(hash_bits).expect("allocation should succeed");
        verify_that!(cache.hash_bits(), eq(hash_bits))?;
        verify_that!(VP8LColorCache::hash_shift(cache.colors.len()), eq(32 - hash_bits as u32))?;
        verify_that!(cache.colors.len(), eq(1usize << hash_bits))?;

        let argb = 0x1234_5678;
        verify_that!(cache.contains(argb), none())?;
        cache.insert(argb);
        let key = cache.get_index(argb);
        verify_that!(key, eq(vp8l_hash_pix(argb, 32 - hash_bits) as u32))?;
        verify_that!(cache.contains(argb), some(eq(key)))?;
        verify_that!(cache.lookup(key), eq(argb))?;
        Ok(())
    }

    #[gtest]
    fn test_color_cache_invalid_bits() -> Result<()> {
        verify_that!(VP8LColorCache::new(0), none())?;
        verify_that!(VP8LColorCache::new(-1), none())?;
        verify_that!(VP8LColorCache::new(MAX_CACHE_BITS + 1), none())?;
        Ok(())
    }

    #[gtest]
    fn test_color_cache_copy_from() -> Result<()> {
        let hash_bits = 8;
        let mut src_cache = VP8LColorCache::new(hash_bits).expect("allocation should succeed");
        let mut dst_cache = VP8LColorCache::new(hash_bits).expect("allocation should succeed");

        let hash_size = 1u32 << hash_bits;
        for i in 0..hash_size {
            src_cache.set(i, i);
        }

        dst_cache.copy_from(&src_cache);

        verify_that!(dst_cache.hash_bits(), eq(src_cache.hash_bits()))?;
        for i in 0..hash_size {
            verify_that!(dst_cache.lookup(i), eq(src_cache.lookup(i)))?;
        }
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
