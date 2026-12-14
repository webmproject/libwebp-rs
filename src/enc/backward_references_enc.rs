// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------

use crate::enc::backward_references_enc_impl::vp8l_refs_cursor_next_block;
use crate::enc::PixOrCopyBlock;
use crate::webp::encode::WebPPicture;
pub use crate::webp::format_constants::{
    LZ77_WINDOW_SIZE, LZ77_WINDOW_SIZE_BITS, MAX_LENGTH, MAX_LENGTH_BITS,
};
use libc::{c_int, c_uint, c_void};

/// The maximum allowed limit is 11.
pub const MAX_COLOR_CACHE_BITS: c_int = 10;

// -----------------------------------------------------------------------------
// PixOrCopy

#[repr(C)]
pub enum Mode {
    Literal = 0,
    CacheIdx = 1,
    Copy = 2,
}

#[repr(C)]
pub struct PixOrCopy {
    /// mode as uint8_t to make the memory layout to be exactly 8 bytes.
    pub mode: u8,
    pub len: u16,
    pub argb_or_distance: u32,
}

#[inline(always)]
pub fn pix_or_copy_create_copy(distance: u32, len: u16) -> PixOrCopy {
    PixOrCopy { mode: Mode::Copy as u8, argb_or_distance: distance, len }
}

#[inline(always)]
pub fn pix_or_copy_create_cache_idx(idx: c_int) -> PixOrCopy {
    debug_assert!(idx >= 0);
    debug_assert!(idx < (1 << MAX_COLOR_CACHE_BITS));
    PixOrCopy { mode: Mode::CacheIdx as u8, argb_or_distance: idx as u32, len: 1 }
}

#[inline(always)]
pub fn pix_or_copy_create_literal(argb: u32) -> PixOrCopy {
    PixOrCopy { mode: Mode::Literal as u8, argb_or_distance: argb, len: 1 }
}

#[inline(always)]
pub fn pix_or_copy_is_literal(p: *const PixOrCopy) -> bool {
    unsafe { (*p).mode == Mode::Literal as u8 }
}

#[inline(always)]
pub fn pix_or_copy_is_cache_idx(p: *const PixOrCopy) -> c_int {
    (unsafe { (*p).mode == Mode::CacheIdx as u8 }) as c_int
}

/// # Safety
///
/// For the duration of this call, the caller must ensure that `p` is non-null, properly aligned,
/// and points to an initialized `PixOrCopy` within a single live allocation, without concurrent
/// mutation.
#[inline(always)]
pub unsafe fn pix_or_copy_is_copy(p: *const PixOrCopy) -> bool {
    // SAFETY: By `# Safety`, `p` is non-null, aligned, and points to an
    // initialized `PixOrCopy` without concurrent mutation, so reading `mode` is
    // in bounds and initialized.
    unsafe { (*p).mode == Mode::Copy as u8 }
}

/// # Safety
///
/// For the duration of this call, the caller must ensure that `p` is non-null, properly aligned,
/// and points to an initialized `PixOrCopy` within a single live allocation, without concurrent
/// mutation.
#[inline(always)]
pub unsafe fn pix_or_copy_literal(p: *const PixOrCopy, component: c_int) -> u32 {
    // SAFETY: By `# Safety`, `p` is non-null, aligned, and points to an
    // initialized `PixOrCopy` without concurrent mutation, so reading `mode`
    // and `argb_or_distance` is in bounds and initialized.
    unsafe {
        debug_assert!((*p).mode == Mode::Literal as u8);
        ((*p).argb_or_distance >> (component * 8)) & 0xff
    }
}

#[inline(always)]
pub fn pix_or_copy_length(p: *const PixOrCopy) -> u32 {
    unsafe { (*p).len as u32 }
}

#[inline(always)]
pub fn pix_or_copy_cache_idx(p: *const PixOrCopy) -> u32 {
    unsafe {
        debug_assert!((*p).mode == Mode::CacheIdx as u8);
        debug_assert!((*p).argb_or_distance < (1u32 << MAX_COLOR_CACHE_BITS));
        (*p).argb_or_distance
    }
}

/// # Safety
///
/// For the duration of this call, the caller must ensure that `p` is non-null, properly aligned,
/// and points to an initialized `PixOrCopy` within a single live allocation, without concurrent
/// mutation.
#[inline(always)]
pub unsafe fn pix_or_copy_distance(p: *const PixOrCopy) -> u32 {
    // SAFETY: By `# Safety`, `p` is non-null, aligned, and points to an
    // initialized `PixOrCopy` without concurrent mutation, so reading `mode`
    // and `argb_or_distance` is in bounds and initialized.
    unsafe {
        debug_assert!((*p).mode == Mode::Copy as u8);
        (*p).argb_or_distance
    }
}

// -----------------------------------------------------------------------------
// VP8LHashChain

pub const HASH_BITS: c_int = 18;
pub const HASH_SIZE: usize = 1 << HASH_BITS;

// If you change this, you need MAX_LENGTH_BITS + LZ77_WINDOW_SIZE_BITS <= 32 as
// it is used in VP8LHashChain.
const _: () = assert!(
    MAX_LENGTH_BITS + LZ77_WINDOW_SIZE_BITS <= 32,
    "MAX_LENGTH_BITS + LZ77_WINDOW_SIZE_BITS <= 32"
);

#[repr(C)]
#[derive(Debug, Default)]
pub struct VP8LHashChain {
    /// The 20 most significant bits contain the offset at which the best match
    /// is found. These 20 bits are the limit defined by GetWindowSizeForHashChain
    /// (through LZ77_WINDOW_SIZE = 1<<20).
    /// The lower 12 bits contain the length of the match. The 12 bit limit is
    /// defined in MaxFindCopyLength with MAX_LENGTH=4096.
    pub offset_length: *mut u32,
    /// This is the maximum size of the hash_chain that can be constructed.
    /// Typically this is the pixel count (width x height) for a given image.
    pub size: c_int,
}

#[inline(always)]
pub fn vp8l_hash_chain_find_offset(p: *const VP8LHashChain, base_position: c_int) -> c_int {
    unsafe { (*(*p).offset_length.offset(base_position as isize) >> MAX_LENGTH_BITS) as c_int }
}

#[inline(always)]
pub fn vp8l_hash_chain_find_length(p: *const VP8LHashChain, base_position: c_int) -> c_int {
    unsafe {
        (*(*p).offset_length.offset(base_position as isize) & ((1u32 << MAX_LENGTH_BITS) - 1))
            as c_int
    }
}

#[inline(always)]
pub fn vp8l_hash_chain_find_copy(
    p: *const VP8LHashChain,
    base_position: c_int,
    offset_ptr: *mut c_int,
    length_ptr: *mut c_int,
) {
    unsafe {
        *offset_ptr = vp8l_hash_chain_find_offset(p, base_position);
        *length_ptr = vp8l_hash_chain_find_length(p, base_position);
    }
}

// -----------------------------------------------------------------------------
// VP8LBackwardRefs (block-based backward-references storage)

/// maximum number of reference blocks the image will be segmented into
pub const MAX_REFS_BLOCK_PER_IMAGE: c_int = 16;

/// Container for blocks chain
#[repr(C)]
#[derive(Debug, Default)]
pub struct VP8LBackwardRefs {
    /// common block-size
    pub block_size: c_int,
    /// set to true if some memory error occurred
    pub error: c_int,
    /// list of currently used blocks
    pub refs: *mut PixOrCopyBlock,
    /// for list recycling
    pub tail: *mut *mut PixOrCopyBlock,
    /// free-list
    pub free_blocks: *mut PixOrCopyBlock,
    /// used for adding new refs (internal)
    pub last_block: *mut PixOrCopyBlock,
}

/// Cursor for iterating on references content
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VP8LRefsCursor {
    /// current position
    pub cur_pos: *mut PixOrCopy,
    /// current block in the refs list
    pub cur_block: *mut PixOrCopyBlock,
    /// sentinel for switching to next block
    pub last_pos: *const PixOrCopy,
}

/// Returns true if cursor is pointing at a valid position.
#[inline(always)]
pub fn vp8l_refs_cursor_ok(c: &VP8LRefsCursor) -> bool {
    !c.cur_pos.is_null()
}

/// Move to next position, or NULL. Should not be called if !VP8LRefsCursorOk().
///
/// # Safety
///
/// For the duration of this call, the caller must ensure that:
/// - `vp8l_refs_cursor_ok(c)` is true, with `c.cur_pos` pointing strictly before `c.last_pos`
///   within a single live `PixOrCopy` block allocation (so `c.cur_pos.add(1)` stays within or one
///   element past that allocation without overflowing `isize::MAX`).
/// - If `c.cur_pos.add(1) as *const PixOrCopy == c.last_pos`, `c.cur_block` is non-null, properly
///   aligned, disjoint from `*c`, and points to an initialized `PixOrCopyBlock` without concurrent
///   mutation; if its `next` pointer is non-null, it satisfies the same requirements with `start`
///   valid for `offset(size as isize)`.
#[inline(always)]
pub unsafe fn vp8l_refs_cursor_next(c: &mut VP8LRefsCursor) {
    debug_assert!(vp8l_refs_cursor_ok(c));
    // SAFETY: By `# Safety`, `c.cur_pos.add(1)` stays within or one element past the current block
    // allocation, and if it reaches `c.last_pos`, `c.cur_block` (and its `next`, if non-null) is
    // valid, aligned, initialized, disjoint from `*c`, and not concurrently mutated.
    unsafe {
        c.cur_pos = c.cur_pos.add(1);
        if c.cur_pos as *const PixOrCopy == c.last_pos {
            vp8l_refs_cursor_next_block(c);
        }
    }
}

// -----------------------------------------------------------------------------
// Main entry points

#[repr(C)]
pub enum VP8LLZ77Type {
    LZ77Standard = 1,
    LZ77RLE = 2,
    LZ77Box = 4,
}
