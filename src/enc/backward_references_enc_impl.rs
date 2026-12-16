// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//

use crate::dsp::vp8l_prefix_encode_bits;
use crate::enc::backward_references_cost_enc::vp8l_backward_references_trace_backwards;
use crate::enc::{
    pix_or_copy_create_cache_idx, pix_or_copy_create_copy, pix_or_copy_create_literal,
    pix_or_copy_is_copy, pix_or_copy_is_literal, vp8l_allocate_histogram, vp8l_free_histogram,
    vp8l_hash_chain_find_copy, vp8l_hash_chain_find_length, vp8l_hash_chain_find_offset,
    vp8l_histogram_create, vp8l_histogram_estimate_bits, vp8l_refs_cursor_next,
    vp8l_refs_cursor_ok, webp_encoding_set_error, webp_report_progress, PixOrCopy,
    VP8LBackwardRefs, VP8LHashChain, VP8LHistogram, VP8LLZ77Type, VP8LRefsCursor, HASH_BITS,
    HASH_SIZE, LZ77_WINDOW_SIZE, MAX_COLOR_CACHE_BITS, MAX_LENGTH, MAX_LENGTH_BITS,
    MAX_REFS_BLOCK_PER_IMAGE,
};
use crate::utils::{
    try_vec_filled, vp8l_color_cache_clear, vp8l_color_cache_get_index, vp8l_color_cache_init,
    vp8l_color_cache_insert, vp8l_color_cache_lookup, vp8l_color_cache_set, vp8l_hash_pix,
    webp_safe_free, webp_safe_malloc, VP8LColorCache,
};
use crate::webp::encode::{WebPEncodingError, WebPPicture};
use crate::webp::format_constants::{NUM_LENGTH_CODES, NUM_LITERAL_CODES};
use libc::{c_int, c_void, memcpy, size_t};
use std::cell::RefCell;
use std::{mem, ptr};

/// minimum block size for backward references
const MIN_BLOCK_SIZE: c_int = 256;

/// Minimum number of pixels for which it is cheaper to encode a
/// distance + length instead of each pixel as a literal.
const MIN_LENGTH: c_int = 4;

// -----------------------------------------------------------------------------

static PLANE_TO_CODE_LUT: [u8; 128] = [
    96, 73, 55, 39, 23, 13, 5, 1, 255, 255, 255, 255, 255, 255, 255, 255, 101, 78, 58, 42, 26, 16,
    8, 2, 0, 3, 9, 17, 27, 43, 59, 79, 102, 86, 62, 46, 32, 20, 10, 6, 4, 7, 11, 21, 33, 47, 63,
    87, 105, 90, 70, 52, 37, 28, 18, 14, 12, 15, 19, 29, 38, 53, 71, 91, 110, 99, 82, 66, 48, 35,
    30, 24, 22, 25, 31, 36, 49, 67, 83, 100, 115, 108, 94, 76, 64, 50, 44, 40, 34, 41, 45, 51, 65,
    77, 95, 109, 118, 113, 103, 92, 80, 68, 60, 56, 54, 57, 61, 69, 81, 93, 104, 114, 119, 116,
    111, 106, 97, 88, 84, 74, 72, 75, 85, 89, 98, 107, 112, 117,
];

#[inline]
pub fn vp8l_distance_to_plane_code(xsize: c_int, dist: c_int) -> c_int {
    if dist > 7 * xsize + 8 {
        return dist + 120;
    }
    let yoffset = dist / xsize;
    let xoffset = dist - yoffset * xsize;
    if xoffset <= 8 && yoffset < 8 {
        return (PLANE_TO_CODE_LUT[(yoffset * 16 + 8 - xoffset) as usize] as c_int) + 1;
    } else if xoffset > xsize - 8 && yoffset < 7 {
        return (PLANE_TO_CODE_LUT[((yoffset + 1) * 16 + 8 + (xsize - xoffset)) as usize] as c_int)
            + 1;
    }
    dist + 120
}

/// Returns the exact index where array1 and array2 are different. For an index
/// inferior or equal to best_len_match, the return value just has to be strictly
/// inferior to best_len_match. The current behavior is to return 0 if this index
/// is best_len_match, and the index itself otherwise.
/// If no two elements are the same, it returns max_limit.
#[inline(always)]
unsafe fn find_match_length<const CHECK_BEST: bool, const USE_AVX2: bool>(
    array1: *const u32,
    array2: *const u32,
    best_len_match: c_int,
    max_limit: c_int,
) -> c_int {
    unsafe {
        if CHECK_BEST {
            // Before 'expensive' linear match, check if the two arrays match at the
            // current best length index.
            if *array1.offset(best_len_match as isize) != *array2.offset(best_len_match as isize) {
                return 0;
            }
        }
        let len = max_limit as usize;
        let mut match_len = 0usize;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use std::arch::aarch64::{
                vdupq_n_u32, veorq_u32, vget_lane_u64, vld1q_u32, vmaxvq_u32,
                vreinterpret_u64_u16, vshrn_n_u32, vtstq_u32,
            };
            let all_ones = vdupq_n_u32(u32::MAX);
            while match_len + 4 <= len {
                let a = vld1q_u32(array1.add(match_len));
                let b = vld1q_u32(array2.add(match_len));
                let diff = veorq_u32(a, b);
                if vmaxvq_u32(diff) != 0 {
                    let nz = vtstq_u32(diff, all_ones);
                    let mask64 = vget_lane_u64::<0>(vreinterpret_u64_u16(vshrn_n_u32::<16>(nz)));
                    return (match_len + (mask64.trailing_zeros() >> 4) as usize) as c_int;
                }
                match_len += 4;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if USE_AVX2 {
            // Check 4 pixels first (most matches are short), then widen to 8-pixel AVX2 chunks.
            if match_len + 4 <= len {
                let a = std::arch::x86_64::_mm_loadu_si128(array1.add(match_len).cast());
                let b = std::arch::x86_64::_mm_loadu_si128(array2.add(match_len).cast());
                let cmp = std::arch::x86_64::_mm_cmpeq_epi32(a, b);
                let diff_mask = (std::arch::x86_64::_mm_movemask_epi8(cmp) ^ 0xffff) as u32;
                if diff_mask != 0 {
                    return (match_len + (diff_mask.trailing_zeros() >> 2) as usize) as c_int;
                }
                match_len += 4;
            }
            while match_len + 8 <= len {
                let a = std::arch::x86_64::_mm256_loadu_si256(array1.add(match_len).cast());
                let b = std::arch::x86_64::_mm256_loadu_si256(array2.add(match_len).cast());
                let cmp = std::arch::x86_64::_mm256_cmpeq_epi32(a, b);
                let diff_mask = !(std::arch::x86_64::_mm256_movemask_epi8(cmp) as u32);
                if diff_mask != 0 {
                    return (match_len + (diff_mask.trailing_zeros() >> 2) as usize) as c_int;
                }
                match_len += 8;
            }
            if match_len + 4 <= len {
                let a = std::arch::x86_64::_mm_loadu_si128(array1.add(match_len).cast());
                let b = std::arch::x86_64::_mm_loadu_si128(array2.add(match_len).cast());
                let cmp = std::arch::x86_64::_mm_cmpeq_epi32(a, b);
                let diff_mask = (std::arch::x86_64::_mm_movemask_epi8(cmp) ^ 0xffff) as u32;
                if diff_mask != 0 {
                    return (match_len + (diff_mask.trailing_zeros() >> 2) as usize) as c_int;
                }
                match_len += 4;
            }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if !USE_AVX2 {
            while match_len + 4 <= len {
                let a = std::arch::x86_64::_mm_loadu_si128(array1.add(match_len).cast());
                let b = std::arch::x86_64::_mm_loadu_si128(array2.add(match_len).cast());
                let cmp = std::arch::x86_64::_mm_cmpeq_epi32(a, b);
                let diff_mask = (std::arch::x86_64::_mm_movemask_epi8(cmp) ^ 0xffff) as u32;
                if diff_mask != 0 {
                    return (match_len + (diff_mask.trailing_zeros() >> 2) as usize) as c_int;
                }
                match_len += 4;
            }
        }
        #[cfg(all(not(all(target_arch = "x86_64", target_feature = "sse2")), target_endian = "little"))]
        {
            while match_len + 2 <= len {
                let a = ptr::read_unaligned(array1.add(match_len) as *const u64);
                let b = ptr::read_unaligned(array2.add(match_len) as *const u64);
                let diff = a ^ b;
                if diff != 0 {
                    return (match_len + (diff.trailing_zeros() >> 5) as usize) as c_int;
                }
                match_len += 2;
            }
        }
        while match_len < len && *array1.add(match_len) == *array2.add(match_len) {
            match_len += 1;
        }
        match_len as c_int
    }
}

// -----------------------------------------------------------------------------
//  VP8LBackwardRefs

#[repr(C)]
pub struct PixOrCopyBlock {
    /// next block (or NULL)
    next: *mut PixOrCopyBlock,
    /// data start
    start: *mut PixOrCopy,
    /// currently used size
    size: c_int,
}

pub fn vp8l_clear_backward_refs(refs: *mut VP8LBackwardRefs) {
    debug_assert!(!refs.is_null());
    let refs = unsafe { &mut *refs };
    if !refs.tail.is_null() {
        // recycle all blocks at once
        unsafe {
            *refs.tail = refs.free_blocks;
        }
    }
    refs.free_blocks = refs.refs;
    refs.tail = &mut refs.refs;
    refs.last_block = ptr::null_mut();
    refs.refs = ptr::null_mut();
}

/// Release memory for backward references.
pub unsafe fn vp8l_backward_refs_clear(refs: *mut VP8LBackwardRefs) {
    debug_assert!(!refs.is_null());
    let refs = unsafe { &mut *refs };
    vp8l_clear_backward_refs(refs);
    while !refs.free_blocks.is_null() {
        let next = unsafe { (*refs.free_blocks).next };
        webp_safe_free(refs.free_blocks.cast());
        refs.free_blocks = next;
    }
}

/// Swaps the content of two VP8LBackwardRefs.
unsafe fn backward_refs_swap(refs1: *mut VP8LBackwardRefs, refs2: *mut VP8LBackwardRefs) {
    unsafe {
        let point_to_refs1 = !(*refs1).tail.is_null() && (*refs1).tail == &mut (*refs1).refs;
        let point_to_refs2 = !(*refs2).tail.is_null() && (*refs2).tail == &mut (*refs2).refs;
        let tmp = ptr::read(refs1);
        ptr::write(refs1, ptr::read(refs2));
        ptr::write(refs2, tmp);
        if point_to_refs2 {
            (*refs1).tail = &mut (*refs1).refs;
        }
        if point_to_refs1 {
            (*refs2).tail = &mut (*refs2).refs;
        }
    }
}

/// Initialize the object. 'block_size' is the common block size to store
/// references (typically, width * height / MAX_REFS_BLOCK_PER_IMAGE).
pub unsafe fn vp8l_backward_refs_init(refs: *mut VP8LBackwardRefs, block_size: c_int) {
    debug_assert!(!refs.is_null());
    let block_size = block_size.max(MIN_BLOCK_SIZE);
    // SAFETY: Caller of `unsafe fn vp8l_backward_refs_init` guarantees `refs` is non-null, valid
    // for writes, and aligned to `align_of::<VP8LBackwardRefs>()`.
    unsafe {
        ptr::write(refs, VP8LBackwardRefs { block_size, ..Default::default() });
    }
    // SAFETY: `refs` was just initialized in place and is not aliased during this call.
    let refs = unsafe { &mut *refs };
    refs.tail = &mut refs.refs;
}

/// Returns a cursor positioned at the beginning of the references list.
pub unsafe fn vp8l_refs_cursor_init(refs: *const VP8LBackwardRefs) -> VP8LRefsCursor {
    unsafe {
        let mut c = VP8LRefsCursor { cur_block: (*refs).refs, ..Default::default() };
        if !(*refs).refs.is_null() {
            c.cur_pos = (*c.cur_block).start;
            c.last_pos = c.cur_pos.offset((*c.cur_block).size as isize);
        } else {
            c.cur_pos = ptr::null_mut();
            c.last_pos = ptr::null();
        }
        c
    }
}

/// Move to next block of references. Internal, not to be called directly.
pub unsafe fn vp8l_refs_cursor_next_block(c: *mut VP8LRefsCursor) {
    unsafe {
        let b = (*(*c).cur_block).next;
        (*c).cur_pos = if b.is_null() { ptr::null_mut() } else { (*b).start };
        (*c).last_pos =
            if b.is_null() { ptr::null() } else { (*b).start.offset((*b).size as isize) };
        (*c).cur_block = b;
    }
}

/// Create a new block, either from the free list or allocated
#[cold]
#[inline(never)]
#[must_use]
unsafe fn backward_refs_new_block(refs: *mut VP8LBackwardRefs) -> *mut PixOrCopyBlock {
    unsafe {
        let mut b = (*refs).free_blocks;
        if b.is_null() {
            // allocate new memory chunk
            let total_size =
                size_of::<PixOrCopyBlock>() + (*refs).block_size as usize * size_of::<PixOrCopy>();
            b = webp_safe_malloc(1, total_size as size_t).cast();
            if b.is_null() {
                (*refs).error |= 1;
                return ptr::null_mut();
            }
            (*b).start = b.cast::<u8>().add(size_of::<PixOrCopyBlock>()).cast();
        // not always aligned
        } else {
            // recycle from free-list
            (*refs).free_blocks = (*b).next;
        }
        *(*refs).tail = b;
        (*refs).tail = &mut (*b).next;
        (*refs).last_block = b;
        (*b).next = ptr::null_mut();
        (*b).size = 0;
        b
    }
}

/// Return true on success, false on error.
#[must_use]
unsafe fn backward_refs_clone(from: *const VP8LBackwardRefs, to: *mut VP8LBackwardRefs) -> bool {
    unsafe {
        let mut block_from = (*from).refs;
        vp8l_clear_backward_refs(to);
        while !block_from.is_null() {
            let block_to = backward_refs_new_block(to);
            if block_to.is_null() {
                return false;
            }
            memcpy(
                (*block_to).start.cast(),
                (*block_from).start.cast(),
                (*block_from).size as usize * size_of::<PixOrCopy>(),
            );
            (*block_to).size = (*block_from).size;
            block_from = (*block_from).next;
        }
        true
    }
}

#[inline(always)]
pub unsafe fn vp8l_backward_refs_cursor_add(refs: *mut VP8LBackwardRefs, v: PixOrCopy) {
    unsafe {
        let mut b = (*refs).last_block;
        if b.is_null() || (*b).size == (*refs).block_size {
            b = backward_refs_new_block(refs);
            if b.is_null() {
                // refs->error is set
                return;
            }
        }
        let size = (*b).size;
        *(*b).start.add(size as usize) = v;
        (*b).size = size + 1;
    }
}

// -----------------------------------------------------------------------------
// Hash chains

/// Must be called before using other `VP8LHashChain*` functions (such as `vp8l_hash_chain_fill` and
/// `vp8l_hash_chain_clear`).
#[must_use]
pub unsafe fn vp8l_hash_chain_init(p: *mut VP8LHashChain, size: c_int) -> c_int {
    unsafe {
        debug_assert!((*p).size == 0);
        debug_assert!((*p).offset_length.is_null());
        debug_assert!(size > 0);
        (*p).offset_length = webp_safe_malloc(size as u64, size_of::<u32>() as size_t).cast();
        if (*p).offset_length.is_null() {
            return 0;
        }
        (*p).size = size;
        1
    }
}

/// release memory
pub unsafe fn vp8l_hash_chain_clear(p: *mut VP8LHashChain) {
    debug_assert!(!p.is_null());
    let p = unsafe { &mut *p };
    webp_safe_free(p.offset_length.cast());

    *p = VP8LHashChain::default();
}

// -----------------------------------------------------------------------------

const HASH_MULTIPLIER_HI: u32 = 0xc6a4a793;
const HASH_MULTIPLIER_LO: u32 = 0x5bd1e996;

/// Returns the maximum number of hash chain lookups to do for a
/// given compression quality. Return value in range [8, 86].
fn get_max_iters_for_quality(quality: c_int) -> c_int {
    8 + (quality * quality) / 128
}

fn get_window_size_for_hash_chain(quality: c_int, xsize: c_int) -> c_int {
    let max_window_size = if quality > 75 {
        LZ77_WINDOW_SIZE
    } else if quality > 50 {
        xsize << 8
    } else if quality > 25 {
        xsize << 6
    } else {
        xsize << 4
    };
    debug_assert!(xsize > 0);
    max_window_size.min(LZ77_WINDOW_SIZE)
}

#[inline(always)]
fn max_find_copy_length(len: c_int) -> c_int {
    len.min(MAX_LENGTH as c_int)
}

struct HashChainScratch {
    counts: Vec<u32>,
    sorted_pos: Vec<i32>,
}

thread_local! {
    static HASH_CHAIN_SCRATCH: RefCell<HashChainScratch> =
        const { RefCell::new(HashChainScratch { counts: Vec::new(), sorted_pos: Vec::new() }) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline(never)]
unsafe fn vp8l_hash_chain_fill_avx2_bmi2(
    p: *mut VP8LHashChain,
    quality: c_int,
    argb: *const u32,
    xsize: c_int,
    ysize: c_int,
    low_effort: c_int,
    pic: *const WebPPicture,
    percent_range: c_int,
    percent: *mut c_int,
    scratch: &mut HashChainScratch,
) -> c_int {
    // SAFETY: Caller upholds all `vp8l_hash_chain_fill` preconditions and verified AVX2+BMI1+BMI2+LZCNT.
    unsafe {
        vp8l_hash_chain_fill_impl::<true>(
            p,
            quality,
            argb,
            xsize,
            ysize,
            low_effort,
            pic,
            percent_range,
            percent,
            scratch,
        )
    }
}

/// Pre-compute the best matches for argb. pic and percent are for progress.
#[must_use]
pub unsafe fn vp8l_hash_chain_fill(
    p: *mut VP8LHashChain,
    quality: c_int,
    argb: *const u32,
    xsize: c_int,
    ysize: c_int,
    low_effort: c_int,
    pic: *const WebPPicture,
    percent_range: c_int,
    percent: *mut c_int,
) -> c_int {
    HASH_CHAIN_SCRATCH.with(|cell| {
        let mut guard = cell.try_borrow_mut().ok();
        let mut fallback = HashChainScratch { counts: Vec::new(), sorted_pos: Vec::new() };
        let scratch = match guard.as_deref_mut() {
            Some(s) => s,
            None => &mut fallback,
        };
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("lzcnt")
        {
            // SAFETY: Runtime feature detection above confirmed AVX2+BMI1+BMI2+LZCNT support.
            return unsafe {
                vp8l_hash_chain_fill_avx2_bmi2(
                    p,
                    quality,
                    argb,
                    xsize,
                    ysize,
                    low_effort,
                    pic,
                    percent_range,
                    percent,
                    scratch,
                )
            };
        }
        unsafe {
            vp8l_hash_chain_fill_impl::<false>(
                p,
                quality,
                argb,
                xsize,
                ysize,
                low_effort,
                pic,
                percent_range,
                percent,
                scratch,
            )
        }
    })
}

#[inline(always)]
unsafe fn vp8l_hash_chain_fill_impl<const USE_AVX2: bool>(
    p: *mut VP8LHashChain,
    quality: c_int,
    argb: *const u32,
    xsize: c_int,
    ysize: c_int,
    low_effort: c_int,
    pic: *const WebPPicture,
    mut percent_range: c_int,
    percent: *mut c_int,
    scratch: &mut HashChainScratch,
) -> c_int {
    unsafe {
            let size = xsize * ysize;
            let iter_max = get_max_iters_for_quality(quality);
            let window_size = get_window_size_for_hash_chain(quality, xsize);
            let mut remaining_percent = percent_range;
            let mut percent_start = *percent;
            // Temporarily use p->offset_length to hold hash codes (Pass 1a) and then
            // indices into the contiguous bucket-sorted position array (Pass 1c/2).
            let chain = (*p).offset_length as *mut i32;
            debug_assert!(size > 0);
            debug_assert!((*p).size != 0);
            debug_assert!(!(*p).offset_length.is_null());

            if size <= 2 {
                *(*p).offset_length.offset(0) = 0;
                *(*p).offset_length.offset((size - 1) as isize) = 0;
                return 1;
            }

            // Reuse per-thread bucket count buffer (extra slot at HASH_SIZE stays 0 for skipped pixels).
            if scratch.counts.len() < HASH_SIZE + 1 {
                if scratch.counts.try_reserve(HASH_SIZE + 1 - scratch.counts.len()).is_err() {
                    return webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory);
                }
                scratch.counts.resize(HASH_SIZE + 1, 0);
            } else {
                scratch.counts[..HASH_SIZE + 1].fill(0);
            }

            let has_progress_hook =
                !pic.is_null() && (*pic).progress_hook.is_some() && !percent.is_null();

            percent_range = remaining_percent / 2;
            remaining_percent -= percent_range;

            // Pass 1a: Compute hash codes into `chain` and count occurrences per bucket.
            let counts_ptr = scratch.counts.as_mut_ptr();
            let mut pix_cur = *argb.offset(0);
            let mut pix_next = *argb.offset(1);
            let mut argb_comp = pix_cur == pix_next;
            let mut pos = 0;
            while pos < size - 2 {
                let pix_next2 = *argb.add((pos + 2) as usize);
                let argb_comp_next = pix_next == pix_next2;
                if argb_comp && argb_comp_next {
                    // Consecutive pixels with the same color will share the same hash.
                    // We therefore use a different hash: the color and its repetition
                    // length.
                    let mut len: u32 = 1;
                    let color = pix_cur;
                    // Figure out how far the pixels are the same.
                    // The last pixel has a different 64 bit hash, as its next pixel does
                    // not have the same color, so we just need to get to the last pixel equal
                    // to its follower.
                    while pos + len as c_int + 2 < size
                        && *argb.add((pos + len as c_int + 2) as usize) == color
                    {
                        len += 1;
                    }
                    if len > MAX_LENGTH as u32 {
                        // Skip the pixels that match for distance=1 and length>MAX_LENGTH
                        // because they are linked to their predecessor and we automatically
                        // check that in the main loop below. Mark with HASH_SIZE so Pass 1c
                        // maps them to 0 (no predecessor).
                        let skip = (len - MAX_LENGTH as u32) as usize;
                        for s in 0..skip {
                            *chain.add(pos as usize + s) = HASH_SIZE as i32;
                        }
                        pos += skip as c_int;
                        len = MAX_LENGTH as u32;
                    }
                    // Process the rest of the hash chain.
                    let base_key = color.wrapping_mul(HASH_MULTIPLIER_LO);
                    while len > 0 {
                        let hash_code = (len
                            .wrapping_mul(HASH_MULTIPLIER_HI)
                            .wrapping_add(base_key))
                            >> (32 - HASH_BITS);
                        len -= 1;
                        *chain.add(pos as usize) = hash_code as i32;
                        *counts_ptr.add(hash_code as usize) += 1;
                        pos += 1;
                    }
                    argb_comp = false;
                    pix_cur = *argb.add(pos as usize);
                    pix_next = *argb.add((pos + 1) as usize);
                } else {
                    // Just move one pixel forward.
                    let hash_code = (pix_next
                        .wrapping_mul(HASH_MULTIPLIER_HI)
                        .wrapping_add(pix_cur.wrapping_mul(HASH_MULTIPLIER_LO)))
                        >> (32 - HASH_BITS);
                    *chain.add(pos as usize) = hash_code as i32;
                    *counts_ptr.add(hash_code as usize) += 1;
                    pos += 1;
                    argb_comp = argb_comp_next;
                    pix_cur = pix_next;
                    pix_next = pix_next2;
                }

                if has_progress_hook
                    && webp_report_progress(
                        pic,
                        percent_start + percent_range * pos / (size - 2),
                        percent,
                    ) == 0
                {
                    return 0;
                }
            }
            // Process the penultimate pixel.
            let last_hash = (pix_next
                .wrapping_mul(HASH_MULTIPLIER_HI)
                .wrapping_add(pix_cur.wrapping_mul(HASH_MULTIPLIER_LO)))
                >> (32 - HASH_BITS);
            *chain.add(pos as usize) = last_hash as i32;
            *counts_ptr.add(last_hash as usize) += 1;

            // Pass 1b: Prefix sum over buckets with >= 2 entries (filtering out singletons).
            // Indices 0..4 hold -1 sentinels so 4-wide backward reads never underflow.
            // High bit 0x8000_0000 marks the first element of each bucket so Pass 1c writes
            // its leading -1 sentinel and sets chain[p] = 0 (no predecessor).
            let mut offset: u32 = 4;
            for c in &mut scratch.counts[..HASH_SIZE] {
                let cnt = *c;
                if cnt >= 2 {
                    *c = (offset + 1) | 0x8000_0000;
                    offset += cnt + 1;
                } else if cnt != 0 {
                    *c = 0;
                }
            }

            let total_len = offset as usize;
            if scratch.sorted_pos.len() < total_len {
                if scratch.sorted_pos.try_reserve(total_len - scratch.sorted_pos.len()).is_err() {
                    return webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory);
                }
                scratch.sorted_pos.resize(total_len, -1);
            }
            let sorted_ptr = scratch.sorted_pos.as_mut_ptr();
            *sorted_ptr.add(0) = -1;
            *sorted_ptr.add(1) = -1;
            *sorted_ptr.add(2) = -1;
            *sorted_ptr.add(3) = -1;

            // Pass 1c: Scatter positions into contiguous per-bucket slices and store each
            // position's sorted index in `chain`.
            let counts_ptr = scratch.counts.as_mut_ptr();
            let last_pos = (size - 1) as usize;
            for p_idx in 0..last_pos {
                let h = *chain.add(p_idx) as usize;
                let slot = counts_ptr.add(h);
                let idx = *slot;
                if idx != 0 {
                    let pos_idx = (idx & 0x7fff_ffff) as usize;
                    if (idx as i32) < 0 {
                        *sorted_ptr.add(pos_idx - 1) = -1;
                        *chain.add(p_idx) = 0;
                    } else {
                        *chain.add(p_idx) = pos_idx as i32;
                    }
                    *sorted_ptr.add(pos_idx) = p_idx as i32;
                    *slot = (pos_idx + 1) as u32;
                } else {
                    *chain.add(p_idx) = 0;
                }
            }

            percent_start += percent_range;
            if webp_report_progress(pic, percent_start, percent) == 0 {
                return 0;
            }
            percent_range = remaining_percent;

            // Find the best match interval at each pixel, defined by an offset to the
            // pixel and a length. The right-most pixel cannot match anything to the right
            // (hence a best length of 0) and the left-most pixel nothing to the left
            // (hence an offset of 0).
            debug_assert!(size > 2);
            *(*p).offset_length.offset(0) = 0;
            *(*p).offset_length.offset((size - 1) as isize) = 0;
            let mut base_position = size - 2;
            while base_position > 0 {
                let max_len = max_find_copy_length(size - 1 - base_position);
                let argb_start = argb.add(base_position as usize);
                let mut iter = iter_max;
                let mut best_length = 0;
                let mut best_distance = 0;
                let min_pos =
                    if base_position > window_size { base_position - window_size } else { 0 };
                let length_max = max_len.min(256);

                let mut k = *chain.add(base_position as usize) as usize;
                if low_effort == 0 {
                    // Heuristic: use the comparison with the above line as an initialization.
                    if base_position >= xsize {
                        let curr_length = find_match_length::<true, USE_AVX2>(
                            argb_start.offset(-(xsize as isize)),
                            argb_start,
                            best_length,
                            max_len,
                        );
                        if curr_length > best_length {
                            best_length = curr_length;
                            best_distance = xsize;
                        }
                        iter -= 1;
                    }
                    // Heuristic: compare to the previous pixel.
                    let curr_length = find_match_length::<true, USE_AVX2>(
                        argb_start.offset(-1),
                        argb_start,
                        best_length,
                        max_len,
                    );
                    if curr_length > best_length {
                        best_length = curr_length;
                        best_distance = 1;
                    }
                    iter -= 1;
                    // Skip the hash chain loop if we already have the maximum.
                    if best_length == MAX_LENGTH as c_int {
                        k = 0;
                    }
                }

                if k != 0 {
                    let mut best_argb = *argb_start.add(best_length as usize);
                    let mut argb_best = argb.add(best_length as usize);
                    iter -= 1;
                    while iter >= 4 {
                        let p0 = *sorted_ptr.add(k - 1);
                        let p1 = *sorted_ptr.add(k - 2);
                        let p2 = *sorted_ptr.add(k - 3);
                        let p3 = *sorted_ptr.add(k - 4);
                        if ((p0 - min_pos) | (p1 - min_pos) | (p2 - min_pos) | (p3 - min_pos)) < 0 {
                            break;
                        }
                        let hit = ((*argb_best.add(p0 as usize) == best_argb) as u32)
                            | (((*argb_best.add(p1 as usize) == best_argb) as u32) << 1)
                            | (((*argb_best.add(p2 as usize) == best_argb) as u32) << 2)
                            | (((*argb_best.add(p3 as usize) == best_argb) as u32) << 3);
                        if hit == 0 {
                            k -= 4;
                            iter -= 4;
                            continue;
                        }
                        let skip = hit.trailing_zeros() as usize;
                        let cand = *sorted_ptr.add(k - 1 - skip);
                        k -= skip + 1;
                        iter -= (skip + 1) as c_int;
                        debug_assert!(base_position > cand);
                        let curr_length = find_match_length::<false, USE_AVX2>(
                            argb.add(cand as usize),
                            argb_start,
                            0,
                            max_len,
                        );
                        if best_length < curr_length {
                            best_length = curr_length;
                            best_distance = base_position - cand;
                            best_argb = *argb_start.add(best_length as usize);
                            argb_best = argb.add(best_length as usize);
                            // Stop if we have reached a good enough length.
                            if best_length >= length_max {
                                iter = 0;
                                break;
                            }
                        }
                    }
                    while iter > 0 {
                        let cand = *sorted_ptr.add(k - 1);
                        if cand < min_pos {
                            break;
                        }
                        k -= 1;
                        iter -= 1;
                        debug_assert!(base_position > cand);
                        if *argb_best.add(cand as usize) == best_argb {
                            let curr_length = find_match_length::<false, USE_AVX2>(
                                argb.add(cand as usize),
                                argb_start,
                                0,
                                max_len,
                            );
                            if best_length < curr_length {
                                best_length = curr_length;
                                best_distance = base_position - cand;
                                best_argb = *argb_start.add(best_length as usize);
                                argb_best = argb.add(best_length as usize);
                                // Stop if we have reached a good enough length.
                                if best_length >= length_max {
                                    break;
                                }
                            }
                        }
                    }
                }
                // We have the best match but in case the two intervals continue matching
                // to the left, we have the best matches for the left-extended pixels.
                let mut max_base_position = base_position;
                loop {
                    debug_assert!(best_length <= MAX_LENGTH as c_int);
                    debug_assert!(best_distance <= LZ77_WINDOW_SIZE);
                    *(*p).offset_length.add(base_position as usize) =
                        ((best_distance as u32) << MAX_LENGTH_BITS) | (best_length as u32);
                    base_position -= 1;
                    // Stop if we don't have a match or if we are out of bounds.
                    if best_distance == 0 || base_position == 0 {
                        break;
                    }
                    // Stop if we cannot extend the matching intervals to the left.
                    if base_position < best_distance
                        || *argb.add((base_position - best_distance) as usize)
                            != *argb.add(base_position as usize)
                    {
                        break;
                    }
                    // Stop if we are matching at its limit because there could be a closer
                    // matching interval with the same maximum length. Then again, if the
                    // matching interval is as close as possible (best_distance == 1), we will
                    // never find anything better so let's continue.
                    if best_length == MAX_LENGTH as c_int
                        && best_distance != 1
                        && base_position + (MAX_LENGTH as c_int) < max_base_position
                    {
                        break;
                    }
                    if best_length < MAX_LENGTH as c_int {
                        best_length += 1;
                        max_base_position = base_position;
                    }
                }

                if has_progress_hook
                    && webp_report_progress(
                        pic,
                        percent_start + percent_range * (size - 2 - base_position) / (size - 2),
                        percent,
                    ) == 0
                {
                    return 0;
                }
            }

            webp_report_progress(pic, percent_start + percent_range, percent)
        }
}

#[inline(always)]
unsafe fn add_single_literal(
    pixel: u32,
    use_color_cache: bool,
    hashers: *mut VP8LColorCache,
    refs: *mut VP8LBackwardRefs,
) {
    unsafe {
        let v = if use_color_cache {
            let key = vp8l_color_cache_get_index(&*hashers, pixel) as u32;
            if vp8l_color_cache_lookup(&*hashers, key) == pixel {
                pix_or_copy_create_cache_idx(key as c_int)
            } else {
                vp8l_color_cache_set(&mut *hashers, key, pixel);
                pix_or_copy_create_literal(pixel)
            }
        } else {
            pix_or_copy_create_literal(pixel)
        };
        vp8l_backward_refs_cursor_add(refs, v);
    }
}

#[must_use]
unsafe fn backward_references_rle(
    xsize: c_int,
    ysize: c_int,
    argb: *const u32,
    cache_bits: c_int,
    refs: *mut VP8LBackwardRefs,
) -> c_int {
    unsafe {
        let pix_count = xsize * ysize;
        let use_color_cache = cache_bits > 0;
        let mut hashers: VP8LColorCache = std::mem::zeroed();

        if use_color_cache && vp8l_color_cache_init(&mut hashers, cache_bits) == 0 {
            return 0;
        }
        vp8l_clear_backward_refs(refs);
        // Add first pixel as literal.
        add_single_literal(*argb.offset(0), use_color_cache, &mut hashers, refs);
        let mut i = 1;
        while i < pix_count {
            let max_len = max_find_copy_length(pix_count - i);
            let rle_len = find_match_length::<true, false>(
                argb.offset(i as isize),
                argb.offset((i - 1) as isize),
                0,
                max_len,
            );
            let prev_row_len = if i < xsize {
                0
            } else {
                find_match_length::<true, false>(
                    argb.offset(i as isize),
                    argb.offset((i - xsize) as isize),
                    0,
                    max_len,
                )
            };
            if rle_len >= prev_row_len && rle_len >= MIN_LENGTH {
                vp8l_backward_refs_cursor_add(refs, pix_or_copy_create_copy(1, rle_len as u16));
                // We don't need to update the color cache here since it is always the
                // same pixel being copied, and that does not change the color cache
                // state.
                i += rle_len;
            } else if prev_row_len >= MIN_LENGTH {
                vp8l_backward_refs_cursor_add(
                    refs,
                    pix_or_copy_create_copy(xsize as u32, prev_row_len as u16),
                );
                if use_color_cache {
                    for k in 0..prev_row_len {
                        vp8l_color_cache_insert(&mut hashers, *argb.offset((i + k) as isize));
                    }
                }
                i += prev_row_len;
            } else {
                add_single_literal(*argb.offset(i as isize), use_color_cache, &mut hashers, refs);
                i += 1;
            }
        }
        if use_color_cache {
            vp8l_color_cache_clear(&mut hashers);
        }
        ((*refs).error == 0) as c_int
    }
}

#[must_use]
unsafe fn backward_references_lz77(
    xsize: c_int,
    ysize: c_int,
    argb: *const u32,
    cache_bits: c_int,
    hash_chain: *const VP8LHashChain,
    refs: *mut VP8LBackwardRefs,
) -> c_int {
    unsafe {
        let mut i_last_check = -1;
        let mut ok = 0;
        let mut cc_init = 0;
        let use_color_cache = cache_bits > 0;
        let pix_count = xsize * ysize;
        let mut hashers: VP8LColorCache = std::mem::zeroed();

        if use_color_cache {
            cc_init = vp8l_color_cache_init(&mut hashers, cache_bits);
            if cc_init == 0 {
                return goto_error(cc_init, &mut hashers, ok);
            }
        }
        vp8l_clear_backward_refs(refs);
        let mut i = 0;
        while i < pix_count {
            // Alternative#1: Code the pixels starting at 'i' using backward reference.
            let mut offset = 0;
            let mut len = 0;
            vp8l_hash_chain_find_copy(hash_chain, i, &mut offset, &mut len);
            if len >= MIN_LENGTH {
                let len_ini = len;
                let mut max_reach = 0;
                let j_max = if i + len_ini >= pix_count { pix_count - 1 } else { i + len_ini };
                // Only start from what we have not checked already.
                i_last_check = if i > i_last_check { i } else { i_last_check };
                // We know the best match for the current pixel but we try to find the
                // best matches for the current pixel AND the next one combined.
                // The naive method would use the intervals:
                // [i,i+len) + [i+len, length of best match at i+len)
                // while we check if we can use:
                // [i,j) (where j<=i+len) + [j, length of best match at j)
                for j in (i_last_check + 1)..=j_max {
                    let len_j = vp8l_hash_chain_find_length(hash_chain, j);
                    // 1 for single literal.
                    let reach = j + if len_j >= MIN_LENGTH { len_j } else { 1 };
                    if reach > max_reach {
                        len = j - i;
                        max_reach = reach;
                        if max_reach >= pix_count {
                            break;
                        }
                    }
                }
            } else {
                len = 1;
            }
            // Go with literal or backward reference.
            debug_assert!(len > 0);
            if len == 1 {
                add_single_literal(*argb.offset(i as isize), use_color_cache, &mut hashers, refs);
            } else {
                vp8l_backward_refs_cursor_add(
                    refs,
                    pix_or_copy_create_copy(offset as u32, len as u16),
                );
                if use_color_cache {
                    for j in i..(i + len) {
                        vp8l_color_cache_insert(&mut hashers, *argb.offset(j as isize));
                    }
                }
            }
            i += len;
        }
        ok = ((*refs).error == 0) as c_int;

        fn goto_error(cc_init: c_int, hashers: &mut VP8LColorCache, ok: c_int) -> c_int {
            if cc_init != 0 {
                unsafe {
                    vp8l_color_cache_clear(hashers);
                }
            }
            ok
        }

        goto_error(cc_init, &mut hashers, ok)
    }
}

/// Compute an LZ77 by forcing matches to happen within a given distance cost.
/// We therefore limit the algorithm to the lowest 32 values in the PlaneCode
/// definition.
const WINDOW_OFFSETS_SIZE_MAX: usize = 32;

#[must_use]
unsafe fn backward_references_lz77_box(
    xsize: c_int,
    ysize: c_int,
    argb: *const u32,
    cache_bits: c_int,
    hash_chain_best: *const VP8LHashChain,
    hash_chain: *mut VP8LHashChain,
    refs: *mut VP8LBackwardRefs,
) -> c_int {
    unsafe {
        if xsize <= 0 || ysize <= 0 {
            return 0;
        }
        let Some(pix_count) = xsize.checked_mul(ysize) else {
            return 0;
        };
        let mut window_offsets = [0; WINDOW_OFFSETS_SIZE_MAX];
        let mut window_offsets_new = [0; WINDOW_OFFSETS_SIZE_MAX];
        let mut window_offsets_size = 0;
        let mut window_offsets_new_size = 0;
        let mut best_offset_prev = -1;
        let mut best_length_prev = -1;
        let Some(mut counts) = try_vec_filled(pix_count as usize, 1) else {
            return 0;
        };

        // counts[i] counts how many times a pixel is repeated starting at
        // position i.
        for i in (0..=(pix_count - 2)).rev() {
            if *argb.offset(i as isize) == *argb.offset((i + 1) as isize) {
                // Max out the counts to MAX_LENGTH.
                let next_count = counts[(i + 1) as usize];
                counts[i as usize] = next_count + (next_count as usize != MAX_LENGTH) as u16;
            }
        }

        // Figure out the window offsets around a pixel. They are stored in a
        // spiraling order around the pixel as defined by vp8l_distance_to_plane_code.
        {
            for y in 0..=6 {
                for x in -6..=6 {
                    let offset = y * xsize + x;
                    // Ignore offsets that bring us after the pixel.
                    if offset <= 0 {
                        continue;
                    }
                    let plane_code = vp8l_distance_to_plane_code(xsize, offset) - 1;
                    if plane_code >= WINDOW_OFFSETS_SIZE_MAX as c_int {
                        continue;
                    }
                    window_offsets[plane_code as usize] = offset;
                }
            }
            // For narrow images, not all plane codes are reached, so remove those.
            for i in 0..WINDOW_OFFSETS_SIZE_MAX {
                if window_offsets[i] == 0 {
                    continue;
                }
                window_offsets[window_offsets_size] = window_offsets[i];
                window_offsets_size += 1;
            }
            // Given a pixel P, find the offsets that reach pixels unreachable from P-1
            // with any of the offsets in window_offsets[].
            for i in 0..window_offsets_size {
                let mut is_reachable = false;
                for j in 0..window_offsets_size {
                    is_reachable |= window_offsets[i] == window_offsets[j] + 1;
                    if is_reachable {
                        break;
                    }
                }
                if !is_reachable {
                    window_offsets_new[window_offsets_new_size] = window_offsets[i];
                    window_offsets_new_size += 1;
                }
            }
        }

        *(*hash_chain).offset_length.offset(0) = 0;
        for i in 1..pix_count {
            let mut best_length = vp8l_hash_chain_find_length(hash_chain_best, i);
            let mut best_offset = 0;
            let mut do_compute = true;

            if best_length >= MAX_LENGTH as c_int {
                // Do not recompute the best match if we already have a maximal one in the
                // window.
                best_offset = vp8l_hash_chain_find_offset(hash_chain_best, i);
                for ind in 0..window_offsets_size {
                    if best_offset == window_offsets[ind] {
                        do_compute = false;
                        break;
                    }
                }
            }
            if do_compute {
                // Figure out if we should use the offset/length from the previous pixel
                // as an initial guess and therefore only inspect the offsets in
                // window_offsets_new[].
                let use_prev = (best_length_prev > 1) && (best_length_prev < MAX_LENGTH as c_int);
                let num_ind = if use_prev { window_offsets_new_size } else { window_offsets_size };
                best_length = if use_prev { best_length_prev - 1 } else { 0 };
                best_offset = if use_prev { best_offset_prev } else { 0 };
                // Find the longest match in a window around the pixel.
                for ind in 0..num_ind {
                    let mut curr_length = 0;
                    let mut j = i;
                    let mut j_offset = if use_prev {
                        i - window_offsets_new[ind]
                    } else {
                        i - window_offsets[ind]
                    };
                    if j_offset < 0 || *argb.offset(j_offset as isize) != *argb.offset(i as isize) {
                        continue;
                    }
                    // The longest match is the sum of how many times each pixel is
                    // repeated.
                    loop {
                        let counts_j_offset = counts[j_offset as usize] as c_int;
                        let counts_j = counts[j as usize] as c_int;
                        if counts_j_offset != counts_j {
                            curr_length +=
                                if counts_j_offset < counts_j { counts_j_offset } else { counts_j };
                            break;
                        }
                        // The same color is repeated counts_pos times at j_offset and j.
                        curr_length += counts_j_offset;
                        j_offset += counts_j_offset;
                        j += counts_j_offset;
                        if !(curr_length <= MAX_LENGTH as c_int
                            && j < pix_count
                            && *argb.offset(j_offset as isize) == *argb.offset(j as isize))
                        {
                            break;
                        }
                    }
                    if best_length < curr_length {
                        best_offset =
                            if use_prev { window_offsets_new[ind] } else { window_offsets[ind] };
                        if curr_length >= MAX_LENGTH as c_int {
                            best_length = MAX_LENGTH as c_int;
                            break;
                        } else {
                            best_length = curr_length;
                        }
                    }
                }
            }

            debug_assert!(i + best_length <= pix_count);
            debug_assert!(best_length <= MAX_LENGTH as c_int);
            if best_length <= MIN_LENGTH {
                *(*hash_chain).offset_length.offset(i as isize) = 0;
                best_offset_prev = 0;
                best_length_prev = 0;
            } else {
                *(*hash_chain).offset_length.offset(i as isize) =
                    ((best_offset as u32) << MAX_LENGTH_BITS) | (best_length as u32);
                best_offset_prev = best_offset;
                best_length_prev = best_length;
            }
        }
        *(*hash_chain).offset_length.offset(0) = 0;
        drop(counts);

        backward_references_lz77(xsize, ysize, argb, cache_bits, hash_chain, refs)
    }
}

unsafe fn backward_references_2d_locality(xsize: c_int, refs: *mut VP8LBackwardRefs) {
    unsafe {
        let mut c = vp8l_refs_cursor_init(refs);
        while vp8l_refs_cursor_ok(&c) {
            if pix_or_copy_is_copy(c.cur_pos) {
                let dist = (*c.cur_pos).argb_or_distance;
                let transformed_dist = vp8l_distance_to_plane_code(xsize, dist as c_int);
                (*c.cur_pos).argb_or_distance = transformed_dist as u32;
            }
            vp8l_refs_cursor_next(&mut c);
        }
    }
}

/// Evaluate optimal cache bits for the local color cache.
/// The input *best_cache_bits sets the maximum cache bits to use (passing 0
/// implies disabling the local color cache). The local color cache is also
/// disabled for the lower (<= 25) quality.
/// Returns 0 in case of memory error.
#[must_use]
unsafe fn calculate_best_cache_size(
    mut argb: *const u32,
    quality: c_int,
    refs: *const VP8LBackwardRefs,
    best_cache_bits: *mut c_int,
) -> bool {
    unsafe {
        let cache_bits_max = if quality <= 25 { 0 } else { *best_cache_bits };
        debug_assert!(cache_bits_max >= 0 && cache_bits_max <= MAX_COLOR_CACHE_BITS);

        if cache_bits_max == 0 {
            *best_cache_bits = 0;
            // Local color cache is disabled.
            return true;
        }

        let cache_bits_max_usize = (cache_bits_max as usize).min(MAX_COLOR_CACHE_BITS as usize);
        let base = 1usize << cache_bits_max_usize;
        let hash_shift = 32 - cache_bits_max_usize as c_int;
        let cache_offset = NUM_LITERAL_CODES as usize + NUM_LENGTH_CODES as usize;

        // Binary-heap layout for all color caches 1..=cache_bits_max:
        // level m occupies indices [(1 << m)..(2 << m)], so shifting `idx >>= 1`
        // moves directly from level m to level m - 1. Indices 0 and 1 are unused
        // sentinels so unrolled writes for `idx >> k` stay safely in bounds.
        let mut colors = [0u32; 1 << (MAX_COLOR_CACHE_BITS + 1)];
        let mut cache_counts = [0u32; 1 << (MAX_COLOR_CACHE_BITS + 1)];
        // Per-level literal channel histograms: [G: 256, R: 256, B: 256, A: 256].
        let mut lit_histos = [0u32; (MAX_COLOR_CACHE_BITS as usize + 1) * 1024];
        let mut len_counts = [0u32; NUM_LENGTH_CODES as usize];

        let colors_ptr = colors.as_mut_ptr();
        let cache_counts_ptr = cache_counts.as_mut_ptr();
        let lit_histos_ptr = lit_histos.as_mut_ptr();

        // Find the cache_bits giving the lowest entropy. Walk each block's contiguous
        // buffer directly to avoid per-element cursor boundary checks.
        let mut block = (*refs).refs;
        while !block.is_null() {
            let mut cur = (*block).start;
            let end = cur.add((*block).size as usize);
            while cur != end {
                let v = cur;
                cur = cur.add(1);
                if pix_or_copy_is_literal(v) {
                    let pix = *argb;
                    argb = argb.add(1);
                    // Walk from largest cache down while hitting. By key prefix
                    // monotonicity, once a pixel misses at `miss_level`, it is
                    // guaranteed to miss at all smaller levels 1..=miss_level.
                    let mut idx = base + vp8l_hash_pix(pix, hash_shift) as usize;
                    let mut miss_level = cache_bits_max_usize;
                    if *colors_ptr.add(idx) == pix {
                        loop {
                            *cache_counts_ptr.add(idx) += 1;
                            idx >>= 1;
                            miss_level -= 1;
                            if idx <= 1 || *colors_ptr.add(idx) != pix {
                                break;
                            }
                        }
                    }
                    if idx > 1 {
                        *colors_ptr.add(idx) = pix;
                        *colors_ptr.add(idx >> 1) = pix;
                        *colors_ptr.add(idx >> 2) = pix;
                        *colors_ptr.add(idx >> 3) = pix;
                        if idx >= 32 {
                            *colors_ptr.add(idx >> 4) = pix;
                            *colors_ptr.add(idx >> 5) = pix;
                            *colors_ptr.add(idx >> 6) = pix;
                            *colors_ptr.add(idx >> 7) = pix;
                            *colors_ptr.add(idx >> 8) = pix;
                            *colors_ptr.add(idx >> 9) = pix;
                        }
                    }
                    // Accumulate literal counts only at `miss_level`; a single
                    // suffix-sum pass below propagates them to 0..=miss_level.
                    let base_h = lit_histos_ptr.add(miss_level << 10);
                    *base_h.add(((pix >> 8) & 0xff) as usize) += 1;
                    *base_h.add(256 + ((pix >> 16) & 0xff) as usize) += 1;
                    *base_h.add(512 + (pix & 0xff) as usize) += 1;
                    *base_h.add(768 + (pix >> 24) as usize) += 1;
                } else {
                    // Constant (distance, length) contributions are shared across
                    // cache sizes except for the length prefix in the literal table.
                    let mut len = (*v).len as usize;
                    let code = vp8l_prefix_encode_bits(len as c_int).code as usize;
                    len_counts[code] += 1;
                    if len > 0 {
                        let mut argb_prev = *argb ^ 0xffffffff;
                        while len > 0 {
                            let pix = *argb;
                            argb = argb.add(1);
                            if pix != argb_prev {
                                // Efficiency: insert only if the color changes.
                                let idx = base + vp8l_hash_pix(pix, hash_shift) as usize;
                                *colors_ptr.add(idx) = pix;
                                *colors_ptr.add(idx >> 1) = pix;
                                *colors_ptr.add(idx >> 2) = pix;
                                *colors_ptr.add(idx >> 3) = pix;
                                if base >= 32 {
                                    *colors_ptr.add(idx >> 4) = pix;
                                    *colors_ptr.add(idx >> 5) = pix;
                                    *colors_ptr.add(idx >> 6) = pix;
                                    *colors_ptr.add(idx >> 7) = pix;
                                    *colors_ptr.add(idx >> 8) = pix;
                                    *colors_ptr.add(idx >> 9) = pix;
                                }
                                argb_prev = pix;
                            }
                            len -= 1;
                        }
                    }
                }
            }
            block = (*block).next;
        }

        // Reuse a single stack VP8LHistogram, accumulating the suffix sum of
        // literal channel counts from cache_bits_max down to 0.
        let mut literal_buf = [0u32; NUM_LITERAL_CODES as usize
            + NUM_LENGTH_CODES as usize
            + (1 << MAX_COLOR_CACHE_BITS)];
        literal_buf[NUM_LITERAL_CODES as usize..cache_offset].copy_from_slice(&len_counts);
        let mut histo = VP8LHistogram::default();
        let mut entropy_min = u64::MAX;

        for i in (0..=cache_bits_max_usize).rev() {
            let base_off = i << 10;
            let src_g = &lit_histos[base_off..base_off + 256];
            let src_r = &lit_histos[base_off + 256..base_off + 512];
            let src_b = &lit_histos[base_off + 512..base_off + 768];
            let src_a = &lit_histos[base_off + 768..base_off + 1024];
            for k in 0..(NUM_LITERAL_CODES as usize) {
                literal_buf[k] += src_g[k];
                histo.red[k] += src_r[k];
                histo.blue[k] += src_b[k];
                histo.alpha[k] += src_a[k];
            }
            if i > 0 {
                let cache_len = 1usize << i;
                literal_buf[cache_offset..cache_offset + cache_len]
                    .copy_from_slice(&cache_counts[cache_len..cache_len * 2]);
            }
            histo.palette_code_bits = i as c_int;
            histo.literal = literal_buf.as_mut_ptr();
            let entropy = vp8l_histogram_estimate_bits(&histo);
            // Use `<=` in reverse order so ties prefer the smaller cache_bits.
            if entropy <= entropy_min {
                entropy_min = entropy;
                *best_cache_bits = i as c_int;
            }
        }
        true
    }
}

/// Update (in-place) backward references for specified cache_bits.
#[must_use]
unsafe fn backward_refs_with_local_cache(
    mut argb: *const u32,
    cache_bits: c_int,
    refs: *mut VP8LBackwardRefs,
) -> bool {
    unsafe {
        debug_assert!(cache_bits > 0 && cache_bits <= MAX_COLOR_CACHE_BITS);
        let mut colors = [0u32; 1 << MAX_COLOR_CACHE_BITS];
        let colors_ptr = colors.as_mut_ptr();
        let hash_shift = 32 - cache_bits;

        let mut block = (*refs).refs;
        while !block.is_null() {
            let mut cur = (*block).start;
            let end = cur.add((*block).size as usize);
            while cur != end {
                let v = cur;
                cur = cur.add(1);
                if pix_or_copy_is_literal(v) {
                    let pix = (*v).argb_or_distance;
                    let key = vp8l_hash_pix(pix, hash_shift) as usize;
                    let slot = colors_ptr.add(key);
                    if *slot == pix {
                        *v = pix_or_copy_create_cache_idx(key as c_int);
                    } else {
                        *slot = pix;
                    }
                    argb = argb.add(1);
                } else {
                    // refs was created without local cache, so it can not have cache indexes.
                    debug_assert!(pix_or_copy_is_copy(v));
                    let mut len = (*v).len as usize;
                    if len > 0 {
                        let mut argb_prev = *argb ^ 0xffffffff;
                        while len > 0 {
                            let pix = *argb;
                            argb = argb.add(1);
                            if pix != argb_prev {
                                let key = vp8l_hash_pix(pix, hash_shift) as usize;
                                *colors_ptr.add(key) = pix;
                                argb_prev = pix;
                            }
                            len -= 1;
                        }
                    }
                }
            }
            block = (*block).next;
        }
        true
    }
}

#[must_use]
unsafe fn get_backward_references_low_effort(
    width: c_int,
    height: c_int,
    argb: *const u32,
    cache_bits: *mut c_int,
    hash_chain: *const VP8LHashChain,
    refs_lz77: *mut VP8LBackwardRefs,
) -> *mut VP8LBackwardRefs {
    unsafe {
        *cache_bits = 0;
        if backward_references_lz77(width, height, argb, 0, hash_chain, refs_lz77) == 0 {
            return ptr::null_mut();
        }
        backward_references_2d_locality(width, refs_lz77);
        refs_lz77
    }
}

#[must_use]
unsafe fn get_backward_references(
    width: c_int,
    height: c_int,
    argb: *const u32,
    quality: c_int,
    mut lz77_types_to_try: c_int,
    cache_bits_max: c_int,
    do_no_cache: c_int,
    hash_chain: *const VP8LHashChain,
    refs: *mut VP8LBackwardRefs,
    cache_bits_best: *mut c_int,
) -> bool {
    unsafe {
        // Index 0 is for a color cache, index 1 for no cache (if needed).
        let mut lz77_types_best = [0, 0];
        let mut bit_costs_best = [u64::MAX, u64::MAX];
        let mut hash_chain_box = VP8LHashChain::default();
        let refs_tmp = refs.offset(if do_no_cache != 0 { 2 } else { 1 });
        let mut status = false;

        let histo = vp8l_allocate_histogram(MAX_COLOR_CACHE_BITS);
        if histo.is_null() {
            return goto_error(&mut hash_chain_box, histo, status);
        }

        let mut lz77_type = 1;
        while lz77_types_to_try != 0 {
            let mut res = 0;
            let mut bit_cost = 0;
            if (lz77_types_to_try & lz77_type) == 0 {
                lz77_types_to_try &= !lz77_type;
                lz77_type <<= 1;
                continue;
            }
            match mem::transmute(lz77_type) {
                VP8LLZ77Type::LZ77RLE => {
                    res = backward_references_rle(width, height, argb, 0, refs_tmp);
                }
                VP8LLZ77Type::LZ77Standard => {
                    // Compute LZ77 with no cache (0 bits), as the ideal LZ77 with a color
                    // cache is not that different in practice.
                    res = backward_references_lz77(width, height, argb, 0, hash_chain, refs_tmp);
                }
                VP8LLZ77Type::LZ77Box => {
                    if vp8l_hash_chain_init(&mut hash_chain_box, width * height) == 0 {
                        return goto_error(&mut hash_chain_box, histo, status);
                    }
                    res = backward_references_lz77_box(
                        width,
                        height,
                        argb,
                        0,
                        hash_chain,
                        &mut hash_chain_box,
                        refs_tmp,
                    );
                }
                _ => {
                    debug_assert!(false);
                }
            }
            if res == 0 {
                return goto_error(&mut hash_chain_box, histo, status);
            }

            // Start with the no color cache case.
            for i in (0..=1).rev() {
                let mut cache_bits = if i == 1 { 0 } else { cache_bits_max };

                if i == 1 && do_no_cache == 0 {
                    continue;
                }

                if i == 0 {
                    // Try with a color cache.
                    if !calculate_best_cache_size(argb, quality, refs_tmp, &mut cache_bits) {
                        return goto_error(&mut hash_chain_box, histo, status);
                    }
                    if cache_bits > 0 {
                        if !backward_refs_with_local_cache(argb, cache_bits, refs_tmp) {
                            return goto_error(&mut hash_chain_box, histo, status);
                        }
                    }
                }

                if i == 0 && do_no_cache != 0 && cache_bits == 0 {
                    // No need to re-compute bit_cost as it was computed at i == 1.
                } else {
                    vp8l_histogram_create(histo, refs_tmp, cache_bits);
                    bit_cost = vp8l_histogram_estimate_bits(histo);
                }

                if bit_cost < bit_costs_best[i as usize] {
                    if i == 1 {
                        // Do not swap as the full cache analysis would have the wrong
                        // VP8LBackwardRefs to start with.
                        if !backward_refs_clone(refs_tmp, &mut *refs.offset(1)) {
                            return goto_error(&mut hash_chain_box, histo, status);
                        }
                    } else {
                        backward_refs_swap(refs_tmp, &mut *refs.offset(0));
                    }
                    bit_costs_best[i as usize] = bit_cost;
                    lz77_types_best[i as usize] = lz77_type;
                    if i == 0 {
                        *cache_bits_best = cache_bits;
                    }
                }
            }
            lz77_types_to_try &= !lz77_type;
            lz77_type <<= 1;
        }
        debug_assert!(lz77_types_best[0] > 0);
        debug_assert!(do_no_cache == 0 || lz77_types_best[1] > 0);

        // Improve on simple LZ77 but only for high quality (TraceBackwards is
        // costly).
        for i in (0..=1).rev() {
            if i == 1 && do_no_cache == 0 {
                continue;
            }
            if (lz77_types_best[i as usize] == VP8LLZ77Type::LZ77Standard as c_int
                || lz77_types_best[i as usize] == VP8LLZ77Type::LZ77Box as c_int)
                && quality >= 25
            {
                let hash_chain_tmp =
                    if lz77_types_best[i as usize] == VP8LLZ77Type::LZ77Standard as c_int {
                        hash_chain
                    } else {
                        &hash_chain_box
                    };
                let cache_bits = if i == 1 { 0 } else { *cache_bits_best };
                if vp8l_backward_references_trace_backwards(
                    width,
                    height,
                    argb,
                    cache_bits,
                    hash_chain_tmp,
                    &mut *refs.offset(i as isize),
                    refs_tmp,
                ) == 0
                {
                    return goto_error(&mut hash_chain_box, histo, status);
                }
                vp8l_histogram_create(histo, refs_tmp, cache_bits);
                let bit_cost_trace = vp8l_histogram_estimate_bits(histo);
                if bit_cost_trace < bit_costs_best[i as usize] {
                    backward_refs_swap(refs_tmp, &mut *refs.offset(i as isize));
                }
            }

            backward_references_2d_locality(width, &mut *refs.offset(i as isize));

            if i == 1 && lz77_types_best[0] == lz77_types_best[1] && *cache_bits_best == 0 {
                // If the best cache size is 0 and we have the same best LZ77, just copy
                // the data over and stop here.
                if !backward_refs_clone(&*refs.offset(1), &mut *refs.offset(0)) {
                    return goto_error(&mut hash_chain_box, histo, status);
                }
                break;
            }
        }
        status = true;

        fn goto_error(
            hash_chain_box: &mut VP8LHashChain,
            histo: *mut VP8LHistogram,
            status: bool,
        ) -> bool {
            unsafe {
                vp8l_hash_chain_clear(hash_chain_box);
                vp8l_free_histogram(histo);
            }
            status
        }

        goto_error(&mut hash_chain_box, histo, status)
    }
}

/// Evaluates best possible backward references for specified quality.
/// The input cache_bits to 'vp8l_get_backward_references' sets the maximum cache
/// bits to use (passing 0 implies disabling the local color cache).
/// The optimal cache bits is evaluated and set for the *cache_bits_best
/// parameter with the matching refs_best.
/// If do_no_cache == 0, refs is an array of 2 values and the best
/// VP8LBackwardRefs is put in the first element.
/// If do_no_cache != 0, refs is an array of 3 values and the best
/// VP8LBackwardRefs is put in the first element, the best value with no-cache in
/// the second element.
/// In both cases, the last element is used as temporary internally.
/// pic and percent are for progress.
/// Returns false in case of error (stored in pic->error_code).
#[must_use]
pub unsafe fn vp8l_get_backward_references(
    width: c_int,
    height: c_int,
    argb: *const u32,
    quality: c_int,
    low_effort: c_int,
    lz77_types_to_try: c_int,
    cache_bits_max: c_int,
    do_no_cache: c_int,
    hash_chain: *const VP8LHashChain,
    refs: *mut VP8LBackwardRefs,
    cache_bits_best: *mut c_int,
    pic: *const WebPPicture,
    percent_range: c_int,
    percent: *mut c_int,
) -> c_int {
    unsafe {
        if low_effort != 0 {
            *cache_bits_best = cache_bits_max;
            if get_backward_references_low_effort(
                width,
                height,
                argb,
                cache_bits_best,
                hash_chain,
                refs.offset(0),
            )
            .is_null()
            {
                return webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory);
            }
        } else {
            if !get_backward_references(
                width,
                height,
                argb,
                quality,
                lz77_types_to_try,
                cache_bits_max,
                do_no_cache,
                hash_chain,
                refs,
                cache_bits_best,
            ) {
                return webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory);
            }
        }

        webp_report_progress(pic, *percent + percent_range, percent)
    }
}
