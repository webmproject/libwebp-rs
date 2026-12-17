// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Models the histograms of literal and distance codes.

use crate::enc::VP8LBackwardRefs;
use crate::webp::encode::WebPPicture;
use crate::webp::format_constants::{NUM_DISTANCE_CODES, NUM_LENGTH_CODES, NUM_LITERAL_CODES};
use libc::c_int;
use std::ptr;

/// Not a trivial literal symbol.
pub const VP8L_NON_TRIVIAL_SYM: u16 = 0xffff;

/// A simple container for histograms of data.
#[repr(C)]
pub struct VP8LHistogram {
    /// 'literal' contains green literal, palette-code and
    /// copy-length-prefix histogram
    /// Pointer to the allocated buffer for literal.
    pub literal: *mut u32,
    pub red: [u32; NUM_LITERAL_CODES as usize],
    pub blue: [u32; NUM_LITERAL_CODES as usize],
    pub alpha: [u32; NUM_LITERAL_CODES as usize],
    /// Backward reference prefix-code histogram.
    pub distance: [u32; NUM_DISTANCE_CODES],
    pub palette_code_bits: c_int,
    // The following members are only used within vp8l_get_histo_image_symbols.
    /// Index of the unique value of a histogram if any, VP8L_NON_TRIVIAL_SYM
    /// otherwise.
    pub trivial_symbol: [u16; 5],
    /// Cached value of total bit cost.
    pub bit_cost: u64,
    /// Cached values of entropy costs: literal, red, blue, alpha, distance
    pub costs: [u64; 5],
    /// 5 for literal, red, blue, alpha, distance
    pub is_used: [u8; 5],
    /// entropy bin index.
    pub bin_id: u16,
}

impl Default for VP8LHistogram {
    fn default() -> Self {
        Self {
            literal: ptr::null_mut(),
            red: [0; NUM_LITERAL_CODES as usize],
            blue: [0; NUM_LITERAL_CODES as usize],
            alpha: [0; NUM_LITERAL_CODES as usize],
            distance: [0; NUM_DISTANCE_CODES],
            palette_code_bits: 0,
            trivial_symbol: [0; 5],
            bit_cost: 0,
            costs: [0; 5],
            is_used: [0; 5],
            bin_id: 0,
        }
    }
}

/// Collection of histograms with fixed capacity, allocated as one
/// big memory chunk. Can be destroyed by calling WebPSafeFree().
#[repr(C)]
pub struct VP8LHistogramSet {
    /// number of slots currently in use
    pub size: c_int,
    /// maximum capacity
    pub max_size: c_int,
    pub histograms: *mut *mut VP8LHistogram,
}

#[inline(always)]
pub fn vp8l_histogram_num_codes(palette_code_bits: c_int) -> c_int {
    NUM_LITERAL_CODES as c_int
        + NUM_LENGTH_CODES
        + if palette_code_bits > 0 { 1 << palette_code_bits } else { 0 }
}

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::backward_references_enc::{
        pix_or_copy_create_copy, pix_or_copy_create_literal, PixOrCopy, VP8LBackwardRefs,
    };
    use crate::enc::backward_references_enc_impl::{
        vp8l_backward_refs_clear, vp8l_backward_refs_cursor_add, vp8l_backward_refs_init,
    };
    use crate::enc::histogram_enc_impl::*;
    use googletest::prelude::*;
    use libc::c_int;
    use std::mem::MaybeUninit;

    #[gtest]
    fn test_histogram_lifecycle() -> Result<()> {
        unsafe {
            let h = vp8l_allocate_histogram(8);
            verify_false!(h.is_null())?;

            // Initialize with palette_code_bits=8 and init_arrays=1
            vp8l_histogram_init(h, 8, 1);

            verify_eq!((*h).palette_code_bits, 8)?;

            vp8l_free_histogram(h);
        }
        Ok(())
    }

    #[gtest]
    fn test_histogram_create_and_store_refs() -> Result<()> {
        unsafe {
            let mut refs = MaybeUninit::<VP8LBackwardRefs>::zeroed().assume_init();
            vp8l_backward_refs_init(&mut refs, 16);

            // Add some literals and copies
            // Literal: ARGB = 0xFF0000FF (Red + Blue) -> Red=0, Green=0, Blue=255, Alpha=255
            vp8l_backward_refs_cursor_add(&mut refs, pix_or_copy_create_literal(0xFF0000FF));
            // Copy: Dist=1, Len=4
            vp8l_backward_refs_cursor_add(&mut refs, pix_or_copy_create_copy(1, 4));

            let h = vp8l_allocate_histogram(8);
            verify_false!(h.is_null())?;
            // Ensure initialization
            vp8l_histogram_init(h, 8, 1);

            vp8l_histogram_create(h, &refs, 8);

            // Verify some content
            // Literal 0xFF0000FF adds to Red[0], Blue[255], Alpha[255], Literal[0] (Green)
            // (255 >> (2*8)) & 0xff = 0.
            verify_eq!((*h).red[0], 1)?;
            verify_eq!((*h).blue[255], 1)?;
            verify_eq!((*h).alpha[255], 1)?;
            // Copy adds to distance and literal (length prefix).
            // Distance is 1. VP8LPrefixEncodeBits(1) -> code 0 (for dist 1)
            verify_eq!((*h).distance[0], 1)?;

            // vp8l_histogram_store_refs adds to existing
            vp8l_histogram_store_refs(&refs, None, 0, h);
            // Counts should double
            verify_eq!((*h).red[0], 2)?;
            verify_eq!((*h).blue[255], 2)?;
            verify_eq!((*h).distance[0], 2)?;

            vp8l_free_histogram(h);
            vp8l_backward_refs_clear(&mut refs);
        }
        Ok(())
    }

    #[gtest]
    fn test_histogram_set_lifecycle() -> Result<()> {
        unsafe {
            let size = 4;
            let cache_bits = 8;
            let h_set = vp8l_allocate_histogram_set(size, cache_bits);
            verify_false!(h_set.is_null())?;

            verify_eq!((*h_set).max_size, size)?;
            verify_eq!((*h_set).size, size)?;
            verify_eq!((*h_set).histograms.is_null(), false)?;

            vp8l_histogram_set_clear(h_set);
            verify_eq!((*h_set).size, size)?;

            vp8l_free_histogram_set(h_set);
        }
        Ok(())
    }

    #[gtest]
    fn test_bits_entropy() -> Result<()> {
        let data: [u32; 5] = [10, 20, 30, 40, 50];
        let entropy = vp8l_bits_entropy(&data);
        verify_eq!(entropy, 2704389153)?;

        let data_zeros: [u32; 3] = [0, 0, 0];
        let entropy_zeros = vp8l_bits_entropy(&data_zeros);
        verify_eq!(entropy_zeros, 0)?;

        // Safe callers can pass huge counts whose u32 sum wraps; match C uint32_t wrapping
        // without panicking in debug builds.
        verify_eq!(vp8l_bits_entropy(&[u32::MAX, 2, 1]), 18_444_438_230_754_210_690)?;
        verify_eq!(
            vp8l_bits_entropy(&[0x4000_0000, 0x4000_0000, 0x4000_0000]),
            18_438_995_579_886_139_204
        )?;
        Ok(())
    }
}
