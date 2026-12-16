// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------

use crate::dsp::{
    div_round, vp8l_prefix_encode_bits, vp8l_sub_sample_size, VP8LAddVector, VP8LAddVectorEq,
    VP8LBitEntropy, VP8LBitsEntropyUnrefined, VP8LExtraCost, VP8LGetCombinedEntropyUnrefined,
    VP8LGetEntropyUnrefined, VP8LStreaks, LOG_2_PRECISION_BITS,
};
use crate::enc::{
    pix_or_copy_cache_idx, pix_or_copy_distance, pix_or_copy_is_cache_idx, pix_or_copy_is_literal,
    pix_or_copy_length, vp8l_histogram_num_codes, vp8l_refs_cursor_init,
    vp8l_refs_cursor_next, vp8l_refs_cursor_ok, webp_encoding_set_error, webp_report_progress,
    PixOrCopy, VP8LBackwardRefs, VP8LHistogram, VP8LHistogramSet, VP8LRefsCursor,
    VP8L_NON_TRIVIAL_SYM,
};
use crate::utils::{
    webp_align, webp_safe_calloc, webp_safe_free, webp_safe_malloc, WEBP_ALIGN_CST,
};
use crate::webp::encode::{WebPEncodingError, WebPPicture};
use crate::webp::format_constants::{
    CODE_LENGTH_CODES, NUM_DISTANCE_CODES, NUM_LENGTH_CODES, NUM_LITERAL_CODES,
};
use libc::{c_int, size_t};
use std::mem;
use std::mem::size_of;
use std::ptr;

/// Number of partitions for the three dominant (literal, red and blue) symbol
/// costs.
const NUM_PARTITIONS: usize = 4;
/// The size of the bin-hash corresponding to the three dominant costs.
const BIN_SIZE: usize = NUM_PARTITIONS * NUM_PARTITIONS * NUM_PARTITIONS;
/// Maximum number of histograms allowed in greedy combining algorithm.
const MAX_HISTO_GREEDY: i64 = 100;

/// Enum to meaningfully access the elements of the Histogram arrays.
#[repr(C)]
#[derive(Copy, Clone)]
enum HistogramIndex {
    Literal = 0,
    Red,
    Blue,
    Alpha,
    Distance,
}

/// Return the size of the histogram for a given cache_bits.
fn get_histogram_size(cache_bits: c_int) -> c_int {
    let literal_size = vp8l_histogram_num_codes(cache_bits);
    let total_size = size_of::<VP8LHistogram>() + size_of::<u32>() * literal_size as usize;
    debug_assert!(total_size <= 0x7fffffff);
    total_size as c_int
}

fn histogram_stats_clear(h: &mut VP8LHistogram) {
    for i in 0..5 {
        h.trivial_symbol[i] = VP8L_NON_TRIVIAL_SYM;
        // By default, the histogram is assumed to be used.
        h.is_used[i] = 1;
    }
    h.bit_cost = 0;
    h.costs.fill(0);
}

fn histogram_clear(h: &mut VP8LHistogram) {
    let literal = h.literal;
    let cache_bits = h.palette_code_bits;
    let literal_size = vp8l_histogram_num_codes(cache_bits);
    *h = VP8LHistogram { literal, palette_code_bits: cache_bits, ..Default::default() };
    if !literal.is_null() && literal_size > 0 {
        // SAFETY: `literal` is non-null and points to an allocation of at least
        // `literal_size * size_of::<u32>()` bytes established when `h` was initialized.
        // `write_bytes` operates on raw bytes and does not require `u32` slice alignment.
        unsafe {
            ptr::write_bytes(literal as *mut u8, 0, (literal_size as usize) * size_of::<u32>());
        }
    }
    histogram_stats_clear(h);
}

/// Swap two histogram pointers.
fn histogram_swap(h1: &mut *mut VP8LHistogram, h2: &mut *mut VP8LHistogram) {
    mem::swap(h1, h2);
}

fn histogram_copy(src: &VP8LHistogram, dst: &mut VP8LHistogram) {
    let dst_literal = dst.literal;
    let dst_cache_bits = dst.palette_code_bits;
    let literal_size = vp8l_histogram_num_codes(dst_cache_bits);
    debug_assert!(src.palette_code_bits == dst_cache_bits);
    unsafe {
        ptr::copy_nonoverlapping(src as *const VP8LHistogram, dst as *mut VP8LHistogram, 1);
        dst.literal = dst_literal;
        ptr::copy_nonoverlapping(
            src.literal as *const u8,
            dst.literal as *mut u8,
            (literal_size as usize) * size_of::<u32>(),
        );
    }
}

/// Free the memory allocated for the histogram.
pub unsafe fn vp8l_free_histogram(h: *mut VP8LHistogram) {
    webp_safe_free(h.cast());
}

/// Free the memory allocated for the histogram set.
pub unsafe fn vp8l_free_histogram_set(histograms: *mut VP8LHistogramSet) {
    webp_safe_free(histograms.cast());
}

/// Create the histogram.
///
/// The input data is the PixOrCopy data, which models the literals, stop
/// codes and backward references (both distances and lengths).  Also: if
/// palette_code_bits is >= 0, initialize the histogram with this value.
pub unsafe fn vp8l_histogram_create(
    h: *mut VP8LHistogram,
    refs: *const VP8LBackwardRefs,
    palette_code_bits: c_int,
) {
    if palette_code_bits >= 0 {
        unsafe { (*h).palette_code_bits = palette_code_bits };
    }
    unsafe {
        histogram_clear(&mut *h);
        vp8l_histogram_store_refs(
            refs, /* distance_modifier= */ None, /* distance_modifier_arg0= */ 0, h,
        );
    }
}

/// Set the palette_code_bits and reset the stats.
/// If init_arrays is true, the arrays are also filled with 0's.
pub unsafe fn vp8l_histogram_init(
    h: *mut VP8LHistogram,
    palette_code_bits: c_int,
    init_arrays: c_int,
) {
    unsafe {
        (*h).palette_code_bits = palette_code_bits;
        if init_arrays != 0 {
            histogram_clear(&mut *h);
        } else {
            histogram_stats_clear(&mut *h);
        }
    }
}

/// Allocate and initialize histogram object with specified 'cache_bits'.
/// Returns NULL in case of memory error.
/// Special case of vp8l_allocate_histogram_set, with size equals 1.
#[must_use]
pub unsafe fn vp8l_allocate_histogram(cache_bits: c_int) -> *mut VP8LHistogram {
    let mut histo: *mut VP8LHistogram = ptr::null_mut();
    let total_size = get_histogram_size(cache_bits);
    let memory = webp_safe_malloc(total_size as u64, size_of::<u8>()) as *mut u8;
    if memory.is_null() {
        return ptr::null_mut();
    }
    histo = memory as *mut VP8LHistogram;
    unsafe {
        // 'literal' won't necessary be aligned.
        (*histo).literal = (memory.add(size_of::<VP8LHistogram>())) as *mut u32;
        vp8l_histogram_init(histo, cache_bits, /* init_arrays= */ 0);
    }
    histo
}

/// Returns the total size of the VP8LHistogramSet.
fn histogram_set_total_size(size: c_int, cache_bits: c_int) -> size_t {
    let histo_size = get_histogram_size(cache_bits);
    size_of::<VP8LHistogramSet>()
        + size as usize * (size_of::<*mut VP8LHistogram>() + histo_size as usize + WEBP_ALIGN_CST)
}

/// Allocate an array of pointer to histograms, allocated and initialized
/// using 'cache_bits'. Return NULL in case of memory error.
#[must_use]
pub unsafe fn vp8l_allocate_histogram_set(size: c_int, cache_bits: c_int) -> *mut VP8LHistogramSet {
    let total_size = histogram_set_total_size(size, cache_bits);
    let mut memory = webp_safe_malloc(total_size as u64, size_of::<u8>()) as *mut u8;
    if memory.is_null() {
        return ptr::null_mut();
    }

    let set = memory as *mut VP8LHistogramSet;
    let histo_size = get_histogram_size(cache_bits) as usize;
    unsafe {
        memory = memory.add(size_of::<VP8LHistogramSet>());
        let histograms = memory as *mut *mut VP8LHistogram;
        (*set).histograms = histograms;
        (*set).max_size = size;
        (*set).size = size;
        memory = memory.add(size as usize * size_of::<*mut VP8LHistogram>());
        for i in 0..size as usize {
            memory = webp_align(memory) as *mut u8;
            let h = memory as *mut VP8LHistogram;
            *histograms.add(i) = h;
            // 'literal' won't necessary be aligned.
            (*h).literal = memory.add(size_of::<VP8LHistogram>()) as *mut u32;
            (*h).palette_code_bits = cache_bits;
            histogram_stats_clear(&mut *h);
            memory = memory.add(histo_size);
        }
    }
    set
}

/// Allocate a zero-initialized `VP8LHistogramSet` with pointers and `palette_code_bits`
/// initialized in a single pass (matching `vp8l_allocate_histogram_set` +
/// `vp8l_histogram_set_clear`).
#[must_use]
unsafe fn allocate_zeroed_histogram_set(size: c_int, cache_bits: c_int) -> *mut VP8LHistogramSet {
    let total_size = histogram_set_total_size(size, cache_bits);
    let mut memory = webp_safe_calloc(total_size as u64, size_of::<u8>()) as *mut u8;
    if memory.is_null() {
        return ptr::null_mut();
    }

    let set = memory as *mut VP8LHistogramSet;
    let histo_size = get_histogram_size(cache_bits) as usize;
    unsafe {
        memory = memory.add(size_of::<VP8LHistogramSet>());
        let histograms = memory as *mut *mut VP8LHistogram;
        (*set).histograms = histograms;
        (*set).max_size = size;
        (*set).size = size;
        memory = memory.add(size as usize * size_of::<*mut VP8LHistogram>());
        for i in 0..size as usize {
            memory = webp_align(memory) as *mut u8;
            let h = memory as *mut VP8LHistogram;
            *histograms.add(i) = h;
            // 'literal' won't necessary be aligned.
            (*h).literal = memory.add(size_of::<VP8LHistogram>()) as *mut u32;
            (*h).palette_code_bits = cache_bits;
            memory = memory.add(histo_size);
        }
    }
    set
}

/// Set the histograms in set to 0.
pub unsafe fn vp8l_histogram_set_clear(set: *mut VP8LHistogramSet) {
    unsafe {
        let cache_bits = (*(*(*set).histograms)).palette_code_bits;
        let size = (*set).max_size;
        let histo_size = get_histogram_size(cache_bits) as usize;
        let total_size = histogram_set_total_size(size, cache_bits);
        let mut memory = set as *mut u8;

        ptr::write_bytes(memory, 0, total_size);
        memory = memory.add(size_of::<VP8LHistogramSet>());
        let histograms = memory as *mut *mut VP8LHistogram;
        (*set).histograms = histograms;
        (*set).max_size = size;
        (*set).size = size;
        memory = memory.add(size as usize * size_of::<*mut VP8LHistogram>());
        for i in 0..size as usize {
            memory = webp_align(memory) as *mut u8;
            let h = memory as *mut VP8LHistogram;
            *histograms.add(i) = h;
            (*h).literal = memory.add(size_of::<VP8LHistogram>()) as *mut u32;
            (*h).palette_code_bits = cache_bits;
            memory = memory.add(histo_size);
        }
    }
}

/// Removes the histogram 'i' from 'set'.
fn histogram_set_remove_histogram(set: &mut VP8LHistogramSet, i: c_int) {
    unsafe {
        let last_histo = *set.histograms.add((set.size - 1) as usize);
        *set.histograms.add(i as usize) = last_histo;
    }
    set.size -= 1;
    debug_assert!(set.size > 0);
}

// -----------------------------------------------------------------------------

/// # Safety
/// - `histo.literal` must be non-null, aligned for `u32`, point to a live allocation of at least
///   `vp8l_histogram_num_codes(histo.palette_code_bits)` initialized `u32` elements, and be
///   exclusively accessible (disjoint from `histo`, `v`, and any state accessed by
///   `distance_modifier`) for the duration of the call.
/// - `v` must be non-null, aligned for `PixOrCopy`, and point to an initialized `PixOrCopy` valid
///   for reads for the duration of the call.
/// - If `pix_or_copy_is_cache_idx(v) != 0`, then `histo.palette_code_bits > 0` and
///   `(pix_or_copy_cache_idx(v) as usize) < (1usize << histo.palette_code_bits)`.
/// - If `!pix_or_copy_is_literal(v)` and `pix_or_copy_is_cache_idx(v) == 0`,
///   `pix_or_copy_length(v)` must encode to a prefix code `0 <= code < NUM_LENGTH_CODES`, and if
///   `distance_modifier` is `Some(f)`, calling
///   `f(distance_modifier_arg0, pix_or_copy_distance(v) as c_int)` must satisfy `f`'s safety
///   preconditions.
#[inline(always)]
unsafe fn histogram_add_single_pix_or_copy(
    histo: &mut VP8LHistogram,
    v: *const PixOrCopy,
    distance_modifier: Option<unsafe fn(c_int, c_int) -> c_int>,
    distance_modifier_arg0: c_int,
) {
    // SAFETY: By `# Safety`, `v` is valid for reads of an initialized `PixOrCopy`, `histo.literal`
    // is valid for `vp8l_histogram_num_codes(histo.palette_code_bits)` `u32` elements, and any
    // `distance_modifier` satisfies its safety preconditions without aliasing `histo`.
    unsafe {
        if pix_or_copy_is_literal(v) {
            let argb = (*v).argb_or_distance;
            histo.alpha[(argb >> 24) as usize] += 1;
            histo.red[((argb >> 16) & 0xff) as usize] += 1;
            *histo.literal.add(((argb >> 8) & 0xff) as usize) += 1;
            histo.blue[(argb & 0xff) as usize] += 1;
        } else if pix_or_copy_is_cache_idx(v) != 0 {
            let literal_ix = (NUM_LITERAL_CODES as usize)
                + (NUM_LENGTH_CODES as usize)
                + (pix_or_copy_cache_idx(v) as usize);
            debug_assert!(histo.palette_code_bits != 0);
            *histo.literal.add(literal_ix) += 1;
        } else {
            let code = vp8l_prefix_encode_bits(pix_or_copy_length(v) as c_int).code;
            *histo.literal.add((NUM_LITERAL_CODES as c_int + code) as usize) += 1;
            let dist = match distance_modifier {
                None => pix_or_copy_distance(v) as c_int,
                Some(distance_modifier) => {
                    distance_modifier(distance_modifier_arg0, pix_or_copy_distance(v) as c_int)
                }
            };
            let code = vp8l_prefix_encode_bits(dist).code;
            histo.distance[code as usize] += 1;
        }
    }
}

/// Collect all the references into a histogram (without reset)
/// The distance modifier function is applied to the distance before
/// the histogram is updated. It can be NULL.
///
/// # Safety
/// - `refs` must be a valid pointer to an initialized `VP8LBackwardRefs` satisfying
///   `vp8l_refs_cursor_init`'s preconditions, whose cursor elements are valid initialized
///   `PixOrCopy` values for the duration of the call.
/// - When `refs` is non-empty, `histo` must be non-null, aligned for `VP8LHistogram`, point to an
///   initialized `VP8LHistogram`, and be exclusively accessible for the duration of the call
///   (disjoint from `refs`, `(*histo).literal`, and any state accessed by `distance_modifier`).
/// - When `refs` is non-empty, `(*histo).literal`, each cursor element in `refs`, and
///   `distance_modifier` must satisfy `histogram_add_single_pix_or_copy`'s `# Safety` preconditions.
pub unsafe fn vp8l_histogram_store_refs(
    refs: *const VP8LBackwardRefs,
    distance_modifier: Option<unsafe fn(c_int, c_int) -> c_int>,
    distance_modifier_arg0: c_int,
    histo: *mut VP8LHistogram,
) {
    // SAFETY: By `# Safety`, `refs` satisfies `vp8l_refs_cursor_init`'s preconditions.
    let mut c = unsafe { vp8l_refs_cursor_init(refs) };
    if !vp8l_refs_cursor_ok(&c) {
        return;
    }
    // SAFETY: `refs` is non-empty, so by `# Safety`, `histo` is non-null, aligned for
    // `VP8LHistogram`, initialized, and exclusively accessible for the loop duration (disjoint
    // from `refs`, `(*histo).literal`, and any state accessed by `distance_modifier`).
    let histo = unsafe { &mut *histo };
    while vp8l_refs_cursor_ok(&c) {
        // SAFETY: By `# Safety`, `histo.literal`, `c.cur_pos`, and `distance_modifier` satisfy
        // `histogram_add_single_pix_or_copy`'s preconditions.
        unsafe {
            histogram_add_single_pix_or_copy(
                histo,
                c.cur_pos,
                distance_modifier,
                distance_modifier_arg0,
            );
        }
        // SAFETY: `c` was returned by `vp8l_refs_cursor_init(refs)` on valid `refs` (per
        // `# Safety`) and is disjoint from the referenced blocks. Every block linked into a
        // `VP8LBackwardRefs` list has `size >= 1` (`vp8l_refs_cursor_init` and
        // `vp8l_refs_cursor_next_block` set `cur_pos = start`, `last_pos = start + size`), so
        // `vp8l_refs_cursor_ok(&c)` ensures `c.cur_pos` is strictly before `c.last_pos`.
        unsafe { vp8l_refs_cursor_next(&mut c) };
    }
}

// -----------------------------------------------------------------------------
// Entropy-related functions.

#[inline(always)]
fn bits_entropy_refine(entropy: &VP8LBitEntropy) -> u64 {
    if entropy.nonzeros <= 1 {
        return 0;
    }
    // Two symbols, they will be 0 and 1 in a Huffman code.
    // Let's mix in a bit of entropy to favor good clustering when
    // distributions of these are combined.
    if entropy.nonzeros == 2 {
        return ((99u64 * ((entropy.sum as u64) << LOG_2_PRECISION_BITS))
            .wrapping_add(entropy.entropy)
            + 50)
            / 100;
    }
    // No matter what the entropy says, we cannot be better than min_limit
    // with Huffman coding. I am mixing a bit of entropy into the
    // min_limit since it produces much better (~0.5 %) compression results
    // perhaps because of better entropy clustering.
    let raw_min_limit = (2 * entropy.sum as u64 - entropy.max_val as u64) << LOG_2_PRECISION_BITS;
    if entropy.entropy >= raw_min_limit {
        return entropy.entropy;
    }
    let mix: u64 = if entropy.nonzeros < 5 {
        if entropy.nonzeros == 3 {
            950
        } else {
            700 // nonzeros == 4.
        }
    } else {
        627
    };

    let min_limit = (mix * raw_min_limit + (1000 - mix) * entropy.entropy + 500) / 1000;
    if entropy.entropy < min_limit {
        min_limit
    } else {
        entropy.entropy
    }
}

/// Returns the entropy for the symbols in the input array.
pub unsafe fn vp8l_bits_entropy(array: *const u32, n: c_int) -> u64 {
    let mut entropy: VP8LBitEntropy = unsafe { mem::zeroed() };
    VP8LBitsEntropyUnrefined(array, n, &mut entropy);
    bits_entropy_refine(&entropy)
}

/// Small bias because Huffman code length is typically not stored in full length.
/// `CODE_LENGTH_CODES * 3 - 9.1` in `LOG_2_PRECISION_BITS` fixed-point.
const INITIAL_HUFFMAN_COST: u64 = ((CODE_LENGTH_CODES as u64 * 3) << LOG_2_PRECISION_BITS)
    - (((91u64 << LOG_2_PRECISION_BITS) + 5) / 10);

/// Finalize the Huffman cost based on streak numbers and length type (<3 or >=3)
#[inline(always)]
fn final_huffman_cost(stats: &VP8LStreaks) -> u64 {
    // The constants in this function are empirical and got rounded from
    // their original values in 1/8 when switched to 1/1024.
    // Second coefficient: Many zeros in the histogram are covered efficiently
    // by a run-length encode. Originally 2/8.
    let mut retval_extra: u32 = stats.counts[0] as u32 * 1600 + 240 * stats.streaks[0][1] as u32;
    // Second coefficient: Constant values are encoded less efficiently, but still
    // RLE'ed. Originally 6/8.
    retval_extra += stats.counts[1] as u32 * 2640 + 720 * stats.streaks[1][1] as u32;
    // 0s are usually encoded more efficiently than non-0s.
    // Originally 15/8.
    retval_extra += 1840 * stats.streaks[0][0] as u32;
    // Originally 26/8.
    retval_extra += 3360 * stats.streaks[1][0] as u32;
    INITIAL_HUFFMAN_COST + ((retval_extra as u64) << (LOG_2_PRECISION_BITS - 10))
}

/// Get the symbol entropy for the distribution 'population'.
/// Set 'trivial_sym', if there's only one symbol present in the distribution.
///
/// # Safety
/// - `VP8LEncDspInit()` must have completed before this call, and no thread may concurrently
///   execute DSP initialization (`VP8LEncDspInit()` / `replace_vp8_cpu_info()`) or mutate
///   `VP8LGetEntropyUnrefined` for the duration of this call.
unsafe fn population_cost(
    population: &[u32],
    trivial_sym: Option<&mut u16>,
    is_used: Option<&mut u8>,
) -> u64 {
    let mut bit_entropy = VP8LBitEntropy::default();
    let mut stats = VP8LStreaks::default();
    // SAFETY: By `# Safety`, `VP8LEncDspInit()` has already initialized `VP8LGetEntropyUnrefined`
    // and no thread concurrently mutates or re-initializes DSP pointers; copying the
    // `Option<fn(...)>` by value avoids creating a shared reference to `static mut`.
    let get_entropy_unrefined =
        unsafe { VP8LGetEntropyUnrefined }.expect("VP8LGetEntropyUnrefined must be set");
    get_entropy_unrefined(population, &mut bit_entropy, &mut stats);
    if let Some(trivial_sym) = trivial_sym {
        *trivial_sym = if bit_entropy.nonzeros == 1 {
            bit_entropy.nonzero_code as u16
        } else {
            VP8L_NON_TRIVIAL_SYM
        };
    }
    if let Some(is_used) = is_used {
        // The histogram is used if there is at least one non-zero streak.
        *is_used = (stats.streaks[1][0] != 0 || stats.streaks[1][1] != 0) as u8;
    }

    bits_entropy_refine(&bit_entropy) + final_huffman_cost(&stats)
}

const HISTOGRAM_INDICES: [HistogramIndex; 5] = [
    HistogramIndex::Literal,
    HistogramIndex::Red,
    HistogramIndex::Blue,
    HistogramIndex::Alpha,
    HistogramIndex::Distance,
];

/// Returns the population slice for `index` in `histo`.
///
/// # Safety
/// - When `index == HistogramIndex::Literal`, `histo.palette_code_bits` must satisfy
///   `0 <= histo.palette_code_bits < 31`, and `histo.literal` must be non-null, properly aligned
///   for `u32`, point to `vp8l_histogram_num_codes(histo.palette_code_bits)` consecutive
///   initialized `u32` elements within a single live allocation whose byte size is at most
///   `isize::MAX`, and not be mutated through any alias for the lifetime of the returned slice.
#[inline(always)]
unsafe fn get_population_slice(histo: &VP8LHistogram, index: HistogramIndex) -> &[u32] {
    match index {
        HistogramIndex::Literal => {
            let len =
                usize::try_from(vp8l_histogram_num_codes(histo.palette_code_bits)).unwrap_or(0);
            if len == 0 {
                &[]
            } else {
                // SAFETY: By `# Safety`, `histo.literal` is non-null, aligned for `u32`, points
                // to `len` consecutive initialized `u32` values within one live allocation
                // (`<= isize::MAX` bytes), and is not mutated through any alias for the returned
                // slice's lifetime.
                unsafe { std::slice::from_raw_parts(histo.literal, len) }
            }
        }
        HistogramIndex::Red => &histo.red,
        HistogramIndex::Blue => &histo.blue,
        HistogramIndex::Alpha => &histo.alpha,
        HistogramIndex::Distance => &histo.distance,
    }
}

#[inline(always)]
fn get_population_info(
    histo: &VP8LHistogram,
    index: HistogramIndex,
    population: &mut *const u32,
    length: &mut c_int,
) {
    match index {
        HistogramIndex::Literal => {
            *population = (*histo).literal;
            *length = vp8l_histogram_num_codes((*histo).palette_code_bits);
        }
        HistogramIndex::Red => {
            *population = (*histo).red.as_ptr();
            *length = NUM_LITERAL_CODES as c_int;
        }
        HistogramIndex::Blue => {
            *population = (*histo).blue.as_ptr();
            *length = NUM_LITERAL_CODES as c_int;
        }
        HistogramIndex::Alpha => {
            *population = (*histo).alpha.as_ptr();
            *length = NUM_LITERAL_CODES as c_int;
        }
        HistogramIndex::Distance => {
            *population = (*histo).distance.as_ptr();
            *length = NUM_DISTANCE_CODES as c_int;
        }
    }
}

/// Estimates the Entropy + Huffman + other block overhead size cost.
///
/// Estimate how many bits the combined entropy of literals and distance
/// approximately maps to.
///
/// # Safety
/// - `h` must be non-null, properly aligned for `VP8LHistogram`, point to a single live allocation
///   containing an initialized valid `VP8LHistogram`, and not be mutated through any alias for
///   the duration of this call.
/// - `(*h).palette_code_bits` must satisfy `0 <= (*h).palette_code_bits < 31`, and
///   `(*h).literal` must be non-null, properly aligned for `u32`, point to
///   `vp8l_histogram_num_codes((*h).palette_code_bits)` consecutive initialized `u32` elements
///   within a single live allocation whose byte size is at most `isize::MAX`, and not be mutated
///   through any alias for the duration of this call.
/// - `VP8LEncDspInit()` must have completed before this call, and no thread may concurrently
///   execute DSP initialization (`VP8LEncDspInit()` / `replace_vp8_cpu_info()`) or mutate
///   `VP8LGetEntropyUnrefined` or `VP8LExtraCost` for the duration of this call.
pub unsafe fn vp8l_histogram_estimate_bits(h: *const VP8LHistogram) -> u64 {
    // SAFETY: By `# Safety`, `h` is non-null, aligned for `VP8LHistogram`, points to an
    // initialized `VP8LHistogram` in a live allocation, and is not mutated during this call.
    let hist = unsafe { &*h };
    let mut cost: u64 = 0;
    for index in HISTOGRAM_INDICES {
        // SAFETY: By `# Safety`, `hist` satisfies `get_population_slice`'s preconditions for
        // `index`, and `VP8LEncDspInit()` has completed without concurrent DSP mutation.
        cost += unsafe { population_cost(get_population_slice(hist, index), None, None) };
    }
    // SAFETY: By `# Safety`, `hist` satisfies `get_population_slice`'s preconditions for
    // `HistogramIndex::Literal` with `0 <= hist.palette_code_bits < 31`, so the slice has at
    // least `NUM_LITERAL_CODES + NUM_LENGTH_CODES` elements.
    let literal_slice = unsafe { get_population_slice(hist, HistogramIndex::Literal) };
    let literal_tail = &literal_slice
        [NUM_LITERAL_CODES as usize..NUM_LITERAL_CODES as usize + NUM_LENGTH_CODES as usize];
    // SAFETY: By `# Safety`, `VP8LEncDspInit()` has already initialized `VP8LExtraCost` and no
    // thread concurrently mutates or re-initializes DSP pointers; copying the `Option<fn(...)>`
    // by value avoids creating a shared reference to `static mut`.
    let extra_cost = unsafe { VP8LExtraCost }.expect("VP8LExtraCost must be set");
    cost += ((extra_cost(literal_tail) as u64) + (extra_cost(&hist.distance) as u64))
        << LOG_2_PRECISION_BITS;
    cost
}

// -----------------------------------------------------------------------------
// Various histogram combine/cost-eval functions

/// Set a + b in b, saturating at i64::MAX.
#[inline(always)]
fn saturate_add(a: u64, b: &mut i64) {
    if *b < 0 || a as i64 <= i64::MAX - *b {
        *b += a as i64;
    } else {
        *b = i64::MAX;
    }
}

/// Returns true if the cost of the combined histogram is less than the threshold.
/// Otherwise returns false and the cost is invalid due to early bail-out.
///
/// # Safety
/// - `a` and `b` must satisfy `get_population_slice`'s `# Safety` preconditions for every
///   `HistogramIndex` variant, and `VP8LEncDspInit()` must have completed without concurrent DSP
///   re-initialization.
#[must_use]
unsafe fn get_combined_histogram_entropy(
    a: &VP8LHistogram,
    b: &VP8LHistogram,
    cost_threshold_in: i64,
    cost: &mut u64,
    costs: &mut [u64; 5],
) -> bool {
    let cost_threshold = cost_threshold_in as u64;
    debug_assert!(a.palette_code_bits == b.palette_code_bits);
    if cost_threshold_in <= 0 {
        return false;
    }

    // Pre-add all O(1) channels (unused or matching trivial symbol) first so
    // `total_cost` starts as high as possible for early bail-out before scanning arrays.
    let mut total_cost: u64 = 0;
    let mut active_mask: u8 = 0;
    for i in 0..5 {
        let is_h1_used = a.is_used[i];
        let is_h2_used = b.is_used[i];
        let is_trivial =
            a.trivial_symbol[i] != VP8L_NON_TRIVIAL_SYM && a.trivial_symbol[i] == b.trivial_symbol[i];
        if is_trivial || is_h1_used == 0 || is_h2_used == 0 {
            let c = if is_h1_used != 0 { a.costs[i] } else { b.costs[i] };
            costs[i] = c;
            total_cost += c;
        } else {
            active_mask |= 1u8 << i;
        }
    }
    if total_cost >= cost_threshold {
        *cost = total_cost;
        return false;
    }
    if active_mask == 0 {
        *cost = total_cost;
        return true;
    }

    // SAFETY: By `# Safety`, `a` and `b` satisfy `get_population_slice`'s preconditions for all
    // channels, and `VP8LEncDspInit()` has already initialized `VP8LGetCombinedEntropyUnrefined`
    // without concurrent mutation.
    unsafe {
        let get_combined_entropy_unrefined = VP8LGetCombinedEntropyUnrefined
            .expect("VP8LGetCombinedEntropyUnrefined must be set");
        let mut stats = VP8LStreaks::default();
        let mut bit_entropy = VP8LBitEntropy::default();

        // No need to add the extra cost for length and distance as it is a constant
        // that does not influence the histograms.
        for (i, &index) in HISTOGRAM_INDICES.iter().enumerate() {
            if (active_mask & (1u8 << i)) == 0 {
                continue;
            }
            let x_slice = get_population_slice(a, index);
            let y_slice = get_population_slice(b, index);
            get_combined_entropy_unrefined(x_slice, y_slice, &mut bit_entropy, &mut stats);
            let c = bits_entropy_refine(&bit_entropy) + final_huffman_cost(&stats);
            costs[i] = c;
            total_cost += c;
            if total_cost >= cost_threshold {
                *cost = total_cost;
                return false;
            }
        }
    }

    *cost = total_cost;
    true
}

#[inline(always)]
fn histogram_add(h1: &VP8LHistogram, h2: &VP8LHistogram, hout: &mut VP8LHistogram) {
    debug_assert!(h1.palette_code_bits == h2.palette_code_bits);

    let in_place = ptr::from_ref(h2) == ptr::from_mut(hout);
    unsafe {
        if in_place {
            let add_vector_eq = VP8LAddVectorEq.expect("VP8LAddVectorEq must be set");
            for (i, &histogram_index) in HISTOGRAM_INDICES.iter().enumerate() {
                if h1.is_used[i] != 0 {
                    let mut length: c_int = 0;
                    let mut p1: *const u32 = ptr::null();
                    let mut pout_const: *const u32 = ptr::null();
                    get_population_info(h1, histogram_index, &mut p1, &mut length);
                    get_population_info(hout, histogram_index, &mut pout_const, &mut length);
                    let pout = pout_const as *mut u32;
                    if hout.is_used[i] != 0 {
                        add_vector_eq(p1, pout, length);
                    } else {
                        ptr::copy_nonoverlapping(
                            p1 as *const u8,
                            pout as *mut u8,
                            length as usize * size_of::<u32>(),
                        );
                    }
                }
            }
        } else {
            let add_vector = VP8LAddVector.expect("VP8LAddVector must be set");
            for (i, &histogram_index) in HISTOGRAM_INDICES.iter().enumerate() {
                let mut length: c_int = 0;
                let mut p1: *const u32 = ptr::null();
                let mut p2: *const u32 = ptr::null();
                let mut pout_const: *const u32 = ptr::null();
                get_population_info(h1, histogram_index, &mut p1, &mut length);
                get_population_info(h2, histogram_index, &mut p2, &mut length);
                get_population_info(hout, histogram_index, &mut pout_const, &mut length);
                let pout = pout_const as *mut u32;
                if h1.is_used[i] != 0 {
                    if h2.is_used[i] != 0 {
                        add_vector(p1, p2, pout, length);
                    } else {
                        ptr::copy_nonoverlapping(
                            p1 as *const u8,
                            pout as *mut u8,
                            length as usize * size_of::<u32>(),
                        );
                    }
                } else if h2.is_used[i] != 0 {
                    ptr::copy_nonoverlapping(
                        p2 as *const u8,
                        pout as *mut u8,
                        length as usize * size_of::<u32>(),
                    );
                } else {
                    ptr::write_bytes(pout as *mut u8, 0, length as usize * size_of::<u32>());
                }
            }
        }
    }

    for i in 0..5 {
        hout.trivial_symbol[i] = if h1.trivial_symbol[i] == h2.trivial_symbol[i] {
            h1.trivial_symbol[i]
        } else {
            VP8L_NON_TRIVIAL_SYM
        };
        hout.is_used[i] = (h1.is_used[i] != 0 || h2.is_used[i] != 0) as u8;
    }
}

fn update_histogram_cost(bit_cost: u64, costs: &[u64; 5], h: &mut VP8LHistogram) {
    h.bit_cost = bit_cost;
    for i in 0..5 {
        h.costs[i] = costs[i];
    }
}

/// Performs out = a + b, computing the cost C(a+b) - C(a) - C(b) while comparing
/// to the threshold value 'cost_threshold'. The score returned is
///  Score = C(a+b) - C(a) - C(b), where C(a) + C(b) is known and fixed.
/// Since the previous score passed is 'cost_threshold', we only need to compare
/// the partial cost against 'cost_threshold + C(a) + C(b)' to possibly bail-out
/// early.
/// Returns true if the cost is less than the threshold.
/// Otherwise returns false and the cost is invalid due to early bail-out.
/// # Safety
/// - `a`, `b`, and `out` must satisfy `get_combined_histogram_entropy`'s and `histogram_add`'s
///   `# Safety` preconditions, and `VP8LEncDspInit()` must have completed without concurrent DSP
///   re-initialization.
#[must_use]
unsafe fn histogram_add_eval(
    a: &VP8LHistogram,
    b: &VP8LHistogram,
    out: &mut VP8LHistogram,
    mut cost_threshold: i64,
) -> bool {
    let sum_cost = a.bit_cost + b.bit_cost;
    let mut bit_cost: u64 = 0;
    let mut costs: [u64; 5] = [0; 5];
    saturate_add(sum_cost, &mut cost_threshold);
    // SAFETY: By `# Safety`, `a` and `b` satisfy `get_combined_histogram_entropy`'s preconditions.
    if !unsafe { get_combined_histogram_entropy(a, b, cost_threshold, &mut bit_cost, &mut costs) } {
        return false;
    }

    histogram_add(a, b, out);
    update_histogram_cost(bit_cost, &costs, out);
    true
}

/// Same as histogram_add_eval(), except that the resulting histogram
/// is not stored. Only the cost C(a+b) - C(a) is evaluated. We omit
/// the term C(b) which is constant over all the evaluations.
/// Returns true if the cost is less than the threshold.
/// Otherwise returns false and the cost is invalid due to early bail-out.
///
/// # Safety
/// - `a` and `b` must satisfy `get_combined_histogram_entropy`'s `# Safety` preconditions, and
///   `VP8LEncDspInit()` must have completed without concurrent DSP re-initialization.
#[must_use]
unsafe fn histogram_add_thresh(
    a: &VP8LHistogram,
    b: &VP8LHistogram,
    mut cost_threshold: i64,
    cost_out: &mut i64,
) -> bool {
    let mut cost: u64 = 0;
    let mut costs: [u64; 5] = [0; 5];
    saturate_add((*a).bit_cost, &mut cost_threshold);
    // SAFETY: By `# Safety`, `a` and `b` satisfy `get_combined_histogram_entropy`'s preconditions.
    if !unsafe { get_combined_histogram_entropy(a, b, cost_threshold, &mut cost, &mut costs) } {
        return false;
    }

    *cost_out = (cost as i64) - (a.bit_cost as i64);
    true
}

// -----------------------------------------------------------------------------

/// The structure to keep track of cost range for the three dominant entropy
/// symbols.
struct DominantCostRange {
    literal_max: u64,
    literal_min: u64,
    red_max: u64,
    red_min: u64,
    blue_max: u64,
    blue_min: u64,
}

fn dominant_cost_range_init(c: &mut DominantCostRange) {
    c.literal_max = 0;
    c.literal_min = u64::MAX;
    c.red_max = 0;
    c.red_min = u64::MAX;
    c.blue_max = 0;
    c.blue_min = u64::MAX;
}

fn update_dominant_cost_range(h: &VP8LHistogram, c: &mut DominantCostRange) {
    if c.literal_max < h.costs[HistogramIndex::Literal as usize] {
        c.literal_max = h.costs[HistogramIndex::Literal as usize];
    }
    if c.literal_min > h.costs[HistogramIndex::Literal as usize] {
        c.literal_min = h.costs[HistogramIndex::Literal as usize];
    }
    if c.red_max < h.costs[HistogramIndex::Red as usize] {
        c.red_max = h.costs[HistogramIndex::Red as usize];
    }
    if c.red_min > h.costs[HistogramIndex::Red as usize] {
        c.red_min = h.costs[HistogramIndex::Red as usize];
    }
    if c.blue_max < h.costs[HistogramIndex::Blue as usize] {
        c.blue_max = h.costs[HistogramIndex::Blue as usize];
    }
    if c.blue_min > h.costs[HistogramIndex::Blue as usize] {
        c.blue_min = h.costs[HistogramIndex::Blue as usize];
    }
}

/// # Safety
/// - `h` must satisfy `get_population_slice`'s `# Safety` preconditions for
///   `HistogramIndex::Literal`, and `VP8LEncDspInit()` must have completed without concurrent DSP
///   re-initialization.
unsafe fn compute_histogram_cost(h: &mut VP8LHistogram) {
    // No need to add the extra cost for length and distance as it is a constant
    // that does not influence the histograms.
    for (i, &index) in HISTOGRAM_INDICES.iter().enumerate() {
        // SAFETY: `h` satisfies `get_population_slice`'s preconditions for `index`, and splitting
        // the fields out after computing `cost` avoids aliasing `h.literal` with `trivial_symbol`
        // or `is_used`.
        let mut trivial_sym = 0u16;
        let mut is_used = 0u8;
        let cost = unsafe {
            let pop = get_population_slice(h, index);
            population_cost(pop, Some(&mut trivial_sym), Some(&mut is_used))
        };
        h.costs[i] = cost;
        h.trivial_symbol[i] = trivial_sym;
        h.is_used[i] = is_used;
    }
    h.bit_cost = h.costs[HistogramIndex::Literal as usize]
        + h.costs[HistogramIndex::Red as usize]
        + h.costs[HistogramIndex::Blue as usize]
        + h.costs[HistogramIndex::Alpha as usize]
        + h.costs[HistogramIndex::Distance as usize];
}

fn get_bin_id_for_entropy(min: u64, max: u64, val: u64) -> c_int {
    let range = max - min;
    if range > 0 {
        let delta = val - min;
        ((NUM_PARTITIONS as f64 - 1e-6) * delta as f64 / range as f64) as c_int
    } else {
        0
    }
}

fn get_histo_bin_index(h: &VP8LHistogram, c: &DominantCostRange, low_effort: c_int) -> c_int {
    let mut bin_id = get_bin_id_for_entropy(
        c.literal_min,
        c.literal_max,
        h.costs[HistogramIndex::Literal as usize],
    );
    debug_assert!(bin_id < NUM_PARTITIONS as c_int);
    if low_effort == 0 {
        bin_id = bin_id * NUM_PARTITIONS as c_int
            + get_bin_id_for_entropy(c.red_min, c.red_max, h.costs[HistogramIndex::Red as usize]);
        bin_id = bin_id * NUM_PARTITIONS as c_int
            + get_bin_id_for_entropy(
                c.blue_min,
                c.blue_max,
                h.costs[HistogramIndex::Blue as usize],
            );
        debug_assert!(bin_id < BIN_SIZE as c_int);
    }
    bin_id
}

/// Construct the histograms from backward references.
///
/// # Safety
/// - `backward_refs` must satisfy `vp8l_refs_cursor_init`'s preconditions, and its cursor elements
///   must be valid initialized `PixOrCopy` values whose coordinates stay within `image_histo` so
///   every tile index `ix` satisfies `0 <= ix < image_histo.max_size`.
/// - `image_histo` must be a zero-initialized `VP8LHistogramSet` allocated by
///   `allocate_zeroed_histogram_set` whose `histograms` array holds `image_histo.max_size`
///   non-null, aligned, initialized, disjoint `*mut VP8LHistogram` entries (disjoint from
///   `image_histo`, `backward_refs`, and their own trailing `literal` buffers), each satisfying
///   `histogram_add_single_pix_or_copy`'s `# Safety` preconditions for every element in
///   `backward_refs`.
unsafe fn histogram_build(
    xsize: c_int,
    histo_bits: c_int,
    backward_refs: *const VP8LBackwardRefs,
    image_histo: &mut VP8LHistogramSet,
) {
    let mut x: c_int = 0;
    let mut y: c_int = 0;
    let tile_size: c_int = 1 << histo_bits;
    let histo_xsize = vp8l_sub_sample_size(xsize as u32, histo_bits as u32) as c_int;
    let histograms = image_histo.histograms;
    debug_assert!(histo_bits > 0);
    // SAFETY: By `# Safety`, `backward_refs` and `image_histo` satisfy the cursor and
    // histogram-entry preconditions, and every visited tile coordinate maps to
    // `0 <= ix < image_histo.max_size`.
    unsafe {
        let mut c = vp8l_refs_cursor_init(backward_refs);
        if !vp8l_refs_cursor_ok(&c) {
            return;
        }
        let mut tile_row_offset: c_int = 0;
        let mut tile_x_end: c_int = tile_size.min(xsize);
        let mut cur_histo = *histograms;
        (*cur_histo).is_used[0] = 1;
        loop {
            let v = c.cur_pos;
            histogram_add_single_pix_or_copy(&mut *cur_histo, v, None, 0);
            let len = pix_or_copy_length(v) as c_int;
            vp8l_refs_cursor_next(&mut c);
            if !vp8l_refs_cursor_ok(&c) {
                break;
            }
            x += len;
            if x >= tile_x_end {
                if x >= xsize {
                    while x >= xsize {
                        x -= xsize;
                        y += 1;
                    }
                    tile_row_offset = (y >> histo_bits) * histo_xsize;
                }
                let tile_x = x >> histo_bits;
                tile_x_end = ((tile_x + 1) << histo_bits).min(xsize);
                cur_histo = *histograms.offset((tile_row_offset + tile_x) as isize);
                (*cur_histo).is_used[0] = 1;
            }
        }
    }
}

/// Copies the histograms and computes its bit_cost.
///
/// # Safety
/// - `orig_histo` and `image_histo` must be valid `VP8LHistogramSet` values with matching
///   `max_size` and `palette_code_bits` (`0 <= palette_code_bits < 31`) whose `histograms` arrays
///   hold `max_size` non-null, aligned, mutually disjoint `*mut VP8LHistogram` entries (disjoint
///   from `orig_histo`, `image_histo`, and their trailing `literal` buffers).
/// - Each `orig_histo` entry must be initialized and satisfy `compute_histogram_cost`'s
///   `# Safety` preconditions; each `image_histo` entry is an output buffer whose `VP8LHistogram`
///   struct and trailing `literal` buffer (`vp8l_histogram_num_codes(palette_code_bits)` `u32`
///   elements) are valid for writes via `histogram_copy`.
/// - `VP8LEncDspInit()` must have completed before this call without concurrent DSP
///   re-initialization.
unsafe fn histogram_copy_and_analyze(
    orig_histo: &mut VP8LHistogramSet,
    image_histo: &mut VP8LHistogramSet,
) {
    let orig_histograms = orig_histo.histograms;
    let histograms = image_histo.histograms;
    debug_assert!(image_histo.max_size == orig_histo.max_size);
    image_histo.size = 0;
    // SAFETY: By `# Safety`, each `orig_histograms[i]` and `histograms[image_histo.size]` entry
    // is valid, initialized, aligned, and disjoint, and `VP8LEncDspInit()` has completed.
    unsafe {
        for i in 0..orig_histo.max_size {
            let histo = &mut **orig_histograms.offset(i as isize);
            // Skip tiles never touched by `histogram_build` (all 5 channels are zero).
            if histo.is_used[0] == 0 {
                debug_assert!(i > 0);
                *orig_histograms.offset(i as isize) = ptr::null_mut();
                continue;
            }
            compute_histogram_cost(histo);

            // Skip the histogram if it is completely empty, which can happen for tiles
            // with no information (when they are skipped because of LZ77).
            if histo.is_used[HistogramIndex::Literal as usize] == 0
                && histo.is_used[HistogramIndex::Red as usize] == 0
                && histo.is_used[HistogramIndex::Blue as usize] == 0
                && histo.is_used[HistogramIndex::Alpha as usize] == 0
                && histo.is_used[HistogramIndex::Distance as usize] == 0
            {
                // The first histogram is always used.
                debug_assert!(i > 0);
                *orig_histograms.offset(i as isize) = ptr::null_mut();
            } else {
                // Copy histograms from orig_histo[] to image_histo[].
                histogram_copy(histo, &mut **histograms.offset(image_histo.size as isize));
                image_histo.size += 1;
            }
        }
    }
}

/// Partition histograms to different entropy bins for three dominant (literal,
/// red and blue) symbol costs and compute the histogram aggregate bit_cost.
fn histogram_analyze_entropy_bin(image_histo: &mut VP8LHistogramSet, low_effort: c_int) {
    let histograms = image_histo.histograms;
    let histo_size = image_histo.size;
    let mut cost_range = unsafe { mem::zeroed() };
    dominant_cost_range_init(&mut cost_range);

    // Analyze the dominant (literal, red and blue) entropy costs.
    for i in 0..histo_size {
        unsafe {
            update_dominant_cost_range(&**histograms.offset(i as isize), &mut cost_range);
        }
    }

    // bin-hash histograms on three of the dominant (literal, red and blue)
    // symbol costs and store the resulting bin_id for each histogram.
    for i in 0..histo_size {
        unsafe {
            (*(*histograms.offset(i as isize))).bin_id =
                get_histo_bin_index(&**histograms.offset(i as isize), &cost_range, low_effort)
                    as u16;
        }
    }
}

/// Merges some histograms with same bin_id together if it's advantageous.
/// Sets the remaining histograms to NULL.
/// 'combine_cost_factor' has to be divided by 100.
///
/// # Safety
/// - Active entries `0..image_histo.size` in `image_histo` must be valid initialized
///   `VP8LHistogram` structures with matching `palette_code_bits`, mutually disjoint and disjoint
///   from `cur_combo` and their trailing `literal` buffers, satisfying `histogram_add_eval`'s and
///   `compute_histogram_cost`'s `# Safety` preconditions.
/// - `cur_combo` must be a valid non-null, aligned `VP8LHistogram` output buffer with matching
///   `palette_code_bits` and a writable `literal` buffer of
///   `vp8l_histogram_num_codes(palette_code_bits)` `u32` elements (disjoint from `image_histo`).
/// - `VP8LEncDspInit()` must have completed before this call without concurrent DSP
///   re-initialization.
unsafe fn histogram_combine_entropy_bin(
    image_histo: &mut VP8LHistogramSet,
    mut cur_combo: *mut VP8LHistogram,
    num_bins: c_int,
    combine_cost_factor: i32,
    low_effort: c_int,
) {
    let histograms = image_histo.histograms;
    struct BinInfo {
        /// position of the histogram that accumulates all
        /// histograms with the same bin_id. At most 32x32 of
        /// them, cf. ClampBits().
        first: i16,
        /// number of combine failures per bin_id
        num_combine_failures: u16,
    }
    let mut bin_info: [BinInfo; BIN_SIZE] = std::array::from_fn(|idx| {
        if (idx as c_int) < num_bins {
            BinInfo { first: -1, num_combine_failures: 0 }
        } else {
            BinInfo { first: 0, num_combine_failures: 0 }
        }
    });

    debug_assert!(num_bins <= BIN_SIZE as c_int);

    let mut idx = 0;
    while idx < (*image_histo).size {
        let bin_id = unsafe { (*(*histograms.offset(idx as isize))).bin_id as usize };
        let first = bin_info[bin_id].first as c_int;
        if first == -1 {
            bin_info[bin_id].first = idx as i16;
            idx += 1;
        } else if low_effort != 0 {
            unsafe {
                histogram_add(
                    &**histograms.offset(idx as isize),
                    &**histograms.offset(first as isize),
                    &mut **histograms.offset(first as isize),
                );
            }
            histogram_set_remove_histogram(image_histo, idx);
        } else {
            // try to merge #idx into #first (both share the same bin_id)
            let bit_cost = unsafe { (*(*histograms.offset(idx as isize))).bit_cost };
            let bit_cost_thresh = -div_round((bit_cost as i64) * (combine_cost_factor as i64), 100);
            // SAFETY: By `# Safety`, `image_histo` entries and `cur_combo` satisfy
            // `histogram_add_eval`'s preconditions and `VP8LEncDspInit()` has completed. `first`
            // was recorded at an earlier iteration (`0 <= first < idx < image_histo.size`) and
            // `histogram_set_remove_histogram` only overwrites index `idx`, so `first` and `idx`
            // denote valid, mutually disjoint entries distinct from `cur_combo`.
            if unsafe {
                histogram_add_eval(
                    &**histograms.offset(first as isize),
                    &**histograms.offset(idx as isize),
                    &mut *cur_combo,
                    bit_cost_thresh,
                )
            } {
                let max_combine_failures = 32;
                // Try to merge two histograms only if the combo is a trivial one or
                // the two candidate histograms are already non-trivial.
                // For some images, 'try_combine' turns out to be false for a lot of
                // histogram pairs. In that case, we fallback to combining
                // histograms as usual to avoid increasing the header size.
                let mut try_combine = unsafe {
                    (*cur_combo).trivial_symbol[HistogramIndex::Red as usize]
                        != VP8L_NON_TRIVIAL_SYM
                        && (*cur_combo).trivial_symbol[HistogramIndex::Blue as usize]
                            != VP8L_NON_TRIVIAL_SYM
                        && (*cur_combo).trivial_symbol[HistogramIndex::Alpha as usize]
                            != VP8L_NON_TRIVIAL_SYM
                };
                if !try_combine {
                    try_combine = unsafe {
                        (*(*histograms.offset(idx as isize))).trivial_symbol
                            [HistogramIndex::Red as usize]
                            == VP8L_NON_TRIVIAL_SYM
                            || (*(*histograms.offset(idx as isize))).trivial_symbol
                                [HistogramIndex::Blue as usize]
                                == VP8L_NON_TRIVIAL_SYM
                            || (*(*histograms.offset(idx as isize))).trivial_symbol
                                [HistogramIndex::Alpha as usize]
                                == VP8L_NON_TRIVIAL_SYM
                    };
                    try_combine &= unsafe {
                        (*(*histograms.offset(first as isize))).trivial_symbol
                            [HistogramIndex::Red as usize]
                            == VP8L_NON_TRIVIAL_SYM
                            || (*(*histograms.offset(first as isize))).trivial_symbol
                                [HistogramIndex::Blue as usize]
                                == VP8L_NON_TRIVIAL_SYM
                            || (*(*histograms.offset(first as isize))).trivial_symbol
                                [HistogramIndex::Alpha as usize]
                                == VP8L_NON_TRIVIAL_SYM
                    };
                }
                if try_combine || bin_info[bin_id].num_combine_failures >= max_combine_failures {
                    // move the (better) merged histogram to its final slot
                    unsafe {
                        histogram_swap(&mut cur_combo, &mut *histograms.offset(first as isize));
                    }
                    histogram_set_remove_histogram(image_histo, idx);
                } else {
                    bin_info[bin_id].num_combine_failures += 1;
                    idx += 1;
                }
            } else {
                idx += 1;
            }
        }
    }
    if low_effort != 0 {
        // for low_effort case, update the final cost when everything is merged
        for idx in 0..(*image_histo).size {
            // SAFETY: By `# Safety`, each active `histograms[idx]` (`0 <= idx < image_histo.size`)
            // satisfies `compute_histogram_cost`'s preconditions and `VP8LEncDspInit()` has
            // completed without concurrent DSP re-initialization.
            unsafe {
                compute_histogram_cost(&mut **histograms.offset(idx as isize));
            }
        }
    }
}

/// Implement a Lehmer random number generator with a multiplicative constant of
/// 48271 and a modulo constant of 2^31 - 1.
fn my_rand(seed: &mut u32) -> u32 {
    *seed = (((*seed as u64) * 48271) % 2147483647) as u32;
    debug_assert!(*seed > 0);
    *seed
}

// -----------------------------------------------------------------------------
// Histogram pairs priority queue

/// Pair of histograms. Negative idx1 value means that pair is out-of-date.
#[derive(Clone)]
struct HistogramPair {
    idx1: c_int,
    idx2: c_int,
    cost_diff: i64,
    cost_combo: u64,
    costs: [u64; 5],
}

struct HistoQueue {
    queue: *mut HistogramPair,
    size: c_int,
    max_size: c_int,
}

#[must_use]
fn histo_queue_init(histo_queue: &mut HistoQueue, max_size: c_int) -> bool {
    histo_queue.size = 0;
    histo_queue.max_size = max_size;
    // We allocate max_size + 1 because the last element at index "size" is
    // used as temporary data (and it could be up to max_size).
    histo_queue.queue =
        webp_safe_malloc((max_size + 1) as u64, size_of::<HistogramPair>()) as *mut HistogramPair;
    !histo_queue.queue.is_null()
}

fn histo_queue_clear(histo_queue: &mut HistoQueue) {
    webp_safe_free(histo_queue.queue.cast());
    histo_queue.size = 0;
    histo_queue.max_size = 0;
}

/// Pop a specific pair in the queue by replacing it with the last one
/// and shrinking the queue.
fn histo_queue_pop_pair(histo_queue: &mut HistoQueue, pair: &mut HistogramPair) {
    debug_assert!(
        ptr::from_mut(pair) >= histo_queue.queue
            && ptr::from_mut(pair) < unsafe { histo_queue.queue.offset(histo_queue.size as isize) }
    );
    debug_assert!(histo_queue.size > 0);
    *pair = unsafe { (*histo_queue.queue.offset(((*histo_queue).size - 1) as isize)).clone() };
    histo_queue.size -= 1;
}

/// Check whether a pair in the queue should be updated as head or not.
fn histo_queue_update_head(histo_queue: &mut HistoQueue, pair: &mut HistogramPair) {
    debug_assert!(pair.cost_diff < 0);
    debug_assert!(
        ptr::from_mut(pair) >= histo_queue.queue
            && ptr::from_mut(pair) < unsafe { histo_queue.queue.offset(histo_queue.size as isize) }
    );
    debug_assert!(histo_queue.size > 0);
    if (*pair).cost_diff < unsafe { (*histo_queue.queue.offset(0)).cost_diff } {
        // Replace the best pair.
        mem::swap(pair, unsafe { &mut *histo_queue.queue.offset(0) });
    }
}

/// Replaces the bad_id with good_id in the pair.
fn histo_queue_fix_pair(bad_id: c_int, good_id: c_int, pair: &mut HistogramPair) {
    if pair.idx1 == bad_id {
        pair.idx1 = good_id;
    }
    if pair.idx2 == bad_id {
        pair.idx2 = good_id;
    }
    if pair.idx1 > pair.idx2 {
        let tmp = pair.idx1;
        pair.idx1 = pair.idx2;
        pair.idx2 = tmp;
    }
}

/// Update the cost diff and combo of a pair of histograms. This needs to be
/// called when the histograms have been merged with a third one.
/// Returns true if the cost diff is less than the threshold.
/// Otherwise returns false and the cost is invalid due to early bail-out.
///
/// # Safety
/// - `h1` and `h2` must satisfy `get_combined_histogram_entropy`'s `# Safety` preconditions, and
///   `VP8LEncDspInit()` must have completed without concurrent DSP re-initialization.
#[must_use]
unsafe fn histo_queue_update_pair(
    h1: &VP8LHistogram,
    h2: &VP8LHistogram,
    mut cost_threshold: i64,
    pair: &mut HistogramPair,
) -> bool {
    let sum_cost = h1.bit_cost + h2.bit_cost;
    saturate_add(sum_cost, &mut cost_threshold);
    // SAFETY: By `# Safety`, `h1` and `h2` satisfy `get_combined_histogram_entropy`'s preconditions.
    if !unsafe {
        get_combined_histogram_entropy(
            h1,
            h2,
            cost_threshold,
            &mut pair.cost_combo,
            &mut pair.costs,
        )
    } {
        return false;
    }
    pair.cost_diff = (pair.cost_combo as i64) - (sum_cost as i64);
    true
}

/// Create a pair from indices "idx1" and "idx2" provided its cost
/// is inferior to "threshold", a negative entropy.
/// It returns the cost of the pair, or 0 if it superior to threshold.
///
/// # Safety
/// - `histograms` must point to valid disjoint `*mut VP8LHistogram` entries at `idx1` and `idx2`
///   satisfying `histo_queue_update_pair`'s `# Safety` preconditions, `histo_queue.queue` must
///   have capacity `histo_queue.max_size + 1`, and `VP8LEncDspInit()` must have completed without
///   concurrent DSP re-initialization.
unsafe fn histo_queue_push(
    histo_queue: &mut HistoQueue,
    histograms: *mut *mut VP8LHistogram,
    mut idx1: c_int,
    mut idx2: c_int,
    threshold: i64,
) -> i64 {
    // Stop here if the queue is full.
    if histo_queue.size == histo_queue.max_size {
        return 0;
    }
    debug_assert!(threshold <= 0);
    if idx1 > idx2 {
        let tmp = idx2;
        idx2 = idx1;
        idx1 = tmp;
    }
    let mut pair = HistogramPair { idx1, idx2, cost_diff: 0, cost_combo: 0, costs: [0; 5] };
    let h1 = unsafe { *histograms.offset(idx1 as isize) };
    let h2 = unsafe { *histograms.offset(idx2 as isize) };

    // Do not even consider the pair if it does not improve the entropy.
    // SAFETY: By `# Safety`, `h1` and `h2` point to valid, initialized, disjoint
    // `VP8LHistogram` entries at `idx1` and `idx2` satisfying `histo_queue_update_pair`'s
    // preconditions, and `VP8LEncDspInit()` has completed without concurrent DSP
    // re-initialization.
    if unsafe { !histo_queue_update_pair(&*h1, &*h2, threshold, &mut pair) } {
        return 0;
    }

    unsafe {
        *histo_queue.queue.offset(histo_queue.size as isize) = pair.clone();
    }
    histo_queue.size += 1;
    histo_queue_update_head(histo_queue, unsafe {
        &mut *(*histo_queue).queue.offset((histo_queue.size - 1) as isize)
    });

    pair.cost_diff
}

// -----------------------------------------------------------------------------

/// Combines histograms by continuously choosing the one with the highest cost
/// reduction.
///
/// # Safety
/// - `image_histo` must be a valid `VP8LHistogramSet` whose active entries satisfy
///   `histo_queue_push`'s `# Safety` preconditions, and `VP8LEncDspInit()` must have completed
///   without concurrent DSP re-initialization.
#[must_use]
unsafe fn histogram_combine_greedy(image_histo: &mut VP8LHistogramSet) -> c_int {
    let mut ok: c_int = 0;
    let image_histo_size = image_histo.size;
    let histograms = image_histo.histograms;
    // Priority queue of histogram pairs.
    let mut histo_queue = unsafe { mem::zeroed() };

    // image_histo_size^2 for the queue size is safe. If you look at
    // histogram_combine_greedy, and imagine that UpdateQueueFront always pushes
    // data to the queue, you insert at most:
    // - image_histo_size*(image_histo_size-1)/2 (the first two for loops)
    // - image_histo_size - 1 in the last for loop at the first iteration of the while loop,
    //   image_histo_size - 2 at the second iteration ... therefore
    //   image_histo_size*(image_histo_size-1)/2 overall too
    debug_assert!(image_histo_size as i64 <= MAX_HISTO_GREEDY);
    if !histo_queue_init(&mut histo_queue, image_histo_size * image_histo_size) {
        return goto_end(histo_queue, ok);
    }

    // Initialize the queue.
    for i in 0..image_histo_size {
        for j in (i + 1)..image_histo_size {
            // SAFETY: By `# Safety`, `histograms` entries satisfy `histo_queue_push`.
            unsafe { histo_queue_push(&mut histo_queue, histograms, i, j, 0) };
        }
    }

    while histo_queue.size > 0 {
        let idx1 = unsafe { (*histo_queue.queue).idx1 };
        let idx2 = unsafe { (*histo_queue.queue).idx2 };
        unsafe {
            histogram_add(
                &**histograms.offset(idx2 as isize),
                &**histograms.offset(idx1 as isize),
                &mut **histograms.offset(idx1 as isize),
            );
            update_histogram_cost(
                (*histo_queue.queue).cost_combo,
                &(*histo_queue.queue).costs,
                &mut **histograms.offset(idx1 as isize),
            );
        }

        // Remove merged histogram.
        histogram_set_remove_histogram(image_histo, idx2);

        // Remove pairs intersecting the just combined best pair.
        let mut i = 0;
        while i < histo_queue.size {
            let p = unsafe { &mut *histo_queue.queue.offset(i as isize) };
            if p.idx1 == idx1 || p.idx2 == idx1 || p.idx1 == idx2 || p.idx2 == idx2 {
                histo_queue_pop_pair(&mut histo_queue, p);
            } else {
                histo_queue_fix_pair(image_histo.size, idx2, p);
                histo_queue_update_head(&mut histo_queue, p);
                i += 1;
            }
        }

        // Push new pairs formed with combined histogram to the queue.
        for i in 0..(*image_histo).size {
            if i == idx1 {
                continue;
            }
            // SAFETY: By `# Safety`, `image_histo.histograms` entries satisfy `histo_queue_push`.
            unsafe { histo_queue_push(&mut histo_queue, image_histo.histograms, idx1, i, 0) };
        }
    }

    ok = 1;

    fn goto_end(mut histo_queue: HistoQueue, ok: c_int) -> c_int {
        histo_queue_clear(&mut histo_queue);
        ok
    }
    goto_end(histo_queue, ok)
}

/// Perform histogram aggregation using a stochastic approach.
/// 'do_greedy' is set to 1 if a greedy approach needs to be performed
/// afterwards, 0 otherwise.
///
/// # Safety
/// - `image_histo` must be a valid `VP8LHistogramSet` whose active entries satisfy
///   `histo_queue_push`'s and `histo_queue_update_pair`'s `# Safety` preconditions, and
///   `VP8LEncDspInit()` must have completed without concurrent DSP re-initialization.
#[must_use]
unsafe fn histogram_combine_stochastic(
    image_histo: &mut VP8LHistogramSet,
    min_cluster_size: c_int,
    do_greedy: &mut bool,
) -> bool {
    let mut seed: u32 = 1;
    let mut tries_with_no_success: c_int = 0;
    let outer_iters = image_histo.size;
    let num_tries_no_success = outer_iters / 2;
    let histograms = image_histo.histograms;
    // Priority queue of histogram pairs. Its size of 'histo_queue_size'
    // impacts the quality of the compression and the speed: the smaller the
    // faster but the worse for the compression.
    let mut histo_queue = unsafe { mem::zeroed() };
    let histo_queue_size: c_int = 9;
    let mut ok = false;

    if image_histo.size < min_cluster_size {
        *do_greedy = true;
        return true;
    }

    if !histo_queue_init(&mut histo_queue, histo_queue_size) {
        return goto_end(histo_queue, ok);
    }

    // Collapse similar histograms in 'image_histo'.
    let mut iter = 0;
    while iter < outer_iters && image_histo.size >= min_cluster_size && {
        tries_with_no_success += 1;
        tries_with_no_success < num_tries_no_success
    } {
        let mut best_cost =
            if histo_queue.size == 0 { 0 } else { unsafe { (*histo_queue.queue).cost_diff } };
        let best_idx1;
        let best_idx2;
        let rand_range = (image_histo.size - 1) as u32 * (image_histo.size as u32);
        // (image_histo->size) / 2 was chosen empirically. Less means faster but
        // worse compression.
        let num_tries = (image_histo.size) / 2;

        // Pick random samples.
        for j in 0..num_tries {
            if !(image_histo.size >= 2) {
                break;
            }
            // Choose two different histograms at random and try to combine them.
            let tmp = my_rand(&mut seed) % rand_range;
            let mut idx1 = (tmp / (image_histo.size as u32 - 1)) as c_int;
            let mut idx2 = (tmp % (image_histo.size as u32 - 1)) as c_int;
            if idx2 >= idx1 {
                idx2 += 1;
            }

            // Calculate cost reduction on combination.
            // SAFETY: By `# Safety`, `histograms` entries satisfy `histo_queue_push`.
            let curr_cost =
                unsafe { histo_queue_push(&mut histo_queue, histograms, idx1, idx2, best_cost) };
            if curr_cost < 0 {
                // found a better pair?
                best_cost = curr_cost;
                // Empty the queue if we reached full capacity.
                if histo_queue.size == histo_queue.max_size {
                    break;
                }
            }
        }
        if histo_queue.size == 0 {
            iter += 1;
            continue;
        }

        // Get the best histograms.
        best_idx1 = unsafe { (*histo_queue.queue).idx1 };
        best_idx2 = unsafe { (*histo_queue.queue).idx2 };
        debug_assert!(best_idx1 < best_idx2);
        // Merge the histograms and remove best_idx2 from the queue.
        unsafe {
            histogram_add(
                &**histograms.offset(best_idx2 as isize),
                &**histograms.offset(best_idx1 as isize),
                &mut **histograms.offset(best_idx1 as isize),
            );
            update_histogram_cost(
                (*histo_queue.queue).cost_combo,
                &(*histo_queue.queue).costs,
                &mut **histograms.offset(best_idx1 as isize),
            );
        }
        histogram_set_remove_histogram(&mut *image_histo, best_idx2);
        // Parse the queue and update each pair that deals with best_idx1,
        // best_idx2 or image_histo_size.
        let mut j = 0;
        while j < histo_queue.size {
            let p = unsafe { &mut *histo_queue.queue.offset(j as isize) };
            let is_idx1_best = p.idx1 == best_idx1 || p.idx1 == best_idx2;
            let is_idx2_best = p.idx2 == best_idx1 || p.idx2 == best_idx2;
            // The front pair could have been duplicated by a random pick so
            // check for it all the time nevertheless.
            if is_idx1_best && is_idx2_best {
                histo_queue_pop_pair(&mut histo_queue, p);
                continue;
            }
            // Any pair containing one of the two best indices should only refer to
            // best_idx1. Its cost should also be updated.
            if is_idx1_best || is_idx2_best {
                histo_queue_fix_pair(best_idx2, best_idx1, p);
                // Re-evaluate the cost of an updated pair.
                // SAFETY: Duplicate `best_idx1`/`best_idx2` pairs were popped above, so `p.idx1`
                // and `p.idx2` are distinct valid indices with `p.idx1 < p.idx2 <= image_histo.size`
                // (`< image_histo.max_size`); slot `image_histo.size` still holds the moved
                // histogram pointer distinct from `best_idx1`. By `# Safety`, the corresponding
                // `histograms` entries are valid, disjoint, and satisfy
                // `histo_queue_update_pair`'s preconditions, and `VP8LEncDspInit()` has completed.
                if unsafe {
                    !histo_queue_update_pair(
                        &**histograms.offset((*p).idx1 as isize),
                        &**histograms.offset((*p).idx2 as isize),
                        0,
                        p,
                    )
                } {
                    histo_queue_pop_pair(&mut histo_queue, p);
                    continue;
                }
            }
            histo_queue_fix_pair(image_histo.size, best_idx2, p);
            histo_queue_update_head(&mut histo_queue, p);
            j += 1;
        }
        tries_with_no_success = 0;
        iter += 1;
    }
    *do_greedy = image_histo.size <= min_cluster_size;
    ok = true;

    fn goto_end(mut histo_queue: HistoQueue, ok: bool) -> bool {
        histo_queue_clear(&mut histo_queue);
        ok
    }
    goto_end(histo_queue, ok)
}

// -----------------------------------------------------------------------------
// Histogram refinement

/// Find the best 'out' histogram for each of the 'in' histograms.
/// At call-time, 'out' contains the histograms of the clusters.
/// Note: we assume that out[]->bit_cost is already up-to-date.
///
/// # Safety
/// - `in_` and `out` must be valid `VP8LHistogramSet` values whose non-null entries satisfy
///   `histogram_add_thresh`'s `# Safety` preconditions, `symbols` must be writable for
///   `out.max_size` `u32` elements, and `VP8LEncDspInit()` must have completed without concurrent
///   DSP re-initialization.
unsafe fn histogram_remap(in_: &VP8LHistogramSet, out: &mut VP8LHistogramSet, symbols: *mut u32) {
    let in_histo = in_.histograms;
    let out_histo = out.histograms;
    let in_size = out.max_size;
    let out_size = out.size;
    // SAFETY: By `# Safety`, `in_` and `out` entries satisfy `histogram_add_thresh` and
    // `histogram_add` preconditions, `symbols` is writable for `in_size` elements, and `out`
    // owns a contiguous buffer for `out.max_size` histograms.
    unsafe {
        if out_size > 1 {
            for i in 0..in_size {
                let mut best_out = 0;
                let mut best_bits = i64::MAX;
                let in_i = *in_histo.offset(i as isize);
                if in_i.is_null() {
                    // Arbitrarily set to the previous value if unused to help future LZ77.
                    // in_histo[0] is always used, cf. histogram_copy_and_analyze()
                    debug_assert!(i > 0);
                    *symbols.offset(i as isize) = *symbols.offset((i - 1) as isize);
                    continue;
                }
                let in_ref = &*in_i;
                for k in 0..out_size {
                    let mut cur_bits: i64 = 0;
                    if histogram_add_thresh(
                        &**out_histo.offset(k as isize),
                        in_ref,
                        best_bits,
                        &mut cur_bits,
                    ) {
                        best_bits = cur_bits;
                        best_out = k;
                    }
                }
                *symbols.offset(i as isize) = best_out as u32;
            }
        } else {
            debug_assert!(out_size == 1);
            ptr::write_bytes(symbols, 0, in_size as usize);
        }

        // Recompute each out based on raw and symbols.
        // Only reset and zero the `0..out_size` active slots inside `out`'s own buffer
        // (restoring any slot that was swapped with `tmp_histo` during bin combining).
        let cache_bits = (**out_histo).palette_code_bits;
        let histo_size = get_histogram_size(cache_bits) as usize;
        let mut memory =
            (out_histo as *mut u8).add(out.max_size as usize * size_of::<*mut VP8LHistogram>());
        for k in 0..out_size as usize {
            memory = webp_align(memory) as *mut u8;
            ptr::write_bytes(memory, 0, histo_size);
            let h = memory as *mut VP8LHistogram;
            *out_histo.add(k) = h;
            (*h).literal = memory.add(size_of::<VP8LHistogram>()) as *mut u32;
            (*h).palette_code_bits = cache_bits;
            memory = memory.add(histo_size);
        }
        out.size = out_size;

        for i in 0..in_size {
            let in_i = *in_histo.offset(i as isize);
            if in_i.is_null() {
                continue;
            }
            let idx = *symbols.offset(i as isize) as isize;
            let dst = *out_histo.offset(idx);
            histogram_add(&*in_i, &*dst, &mut *dst);
        }
    }
}

fn get_combine_cost_factor(histo_size: c_int, quality: c_int) -> i32 {
    let mut combine_cost_factor = 16;
    if quality < 90 {
        if histo_size > 256 {
            combine_cost_factor /= 2;
        }
        if histo_size > 512 {
            combine_cost_factor /= 2;
        }
        if histo_size > 1024 {
            combine_cost_factor /= 2;
        }
        if quality <= 50 {
            combine_cost_factor /= 2;
        }
    }
    combine_cost_factor
}

/// Builds the histogram image. pic and percent are for progress.
/// Returns false in case of error (stored in pic->error_code).
///
/// # Safety
/// - `refs` must be a valid pointer to an initialized `VP8LBackwardRefs` for the `xsize x ysize`
///   image.
/// - `image_histo` must be a valid `VP8LHistogramSet` allocated by `vp8l_allocate_histogram_set`
///   with `cache_bits` (`0 <= cache_bits < 31`), `tmp_histo` must be a valid `VP8LHistogram`
///   allocated by `vp8l_allocate_histogram(cache_bits)`, `histogram_symbols` must be valid for
///   writes of the histogram tile count, and `pic`/`percent` must be valid for progress/error
///   reporting.
/// - `VP8LEncDspInit()` must have completed before this call without concurrent DSP
///   re-initialization.
#[must_use]
pub unsafe fn vp8l_get_histo_image_symbols(
    xsize: c_int,
    ysize: c_int,
    refs: *const VP8LBackwardRefs,
    quality: c_int,
    low_effort: c_int,
    histogram_bits: c_int,
    cache_bits: c_int,
    image_histo: *mut VP8LHistogramSet,
    tmp_histo: *mut VP8LHistogram,
    histogram_symbols: *mut u32,
    pic: *const WebPPicture,
    percent_range: c_int,
    percent: *mut c_int,
) -> c_int {
    let histo_xsize = if histogram_bits != 0 {
        vp8l_sub_sample_size(xsize as u32, histogram_bits as u32) as c_int
    } else {
        1
    };
    let histo_ysize = if histogram_bits != 0 {
        vp8l_sub_sample_size(ysize as u32, histogram_bits as u32) as c_int
    } else {
        1
    };
    let image_histo_raw_size = histo_xsize * histo_ysize;
    let orig_histo = unsafe { allocate_zeroed_histogram_set(image_histo_raw_size, cache_bits) };
    // Don't attempt linear bin-partition heuristic for
    // histograms of small sizes (as bin_map will be very sparse) and
    // maximum quality q==100 (to preserve the compression gains at that level).
    let entropy_combine_num_bins =
        if low_effort != 0 { NUM_PARTITIONS as c_int } else { BIN_SIZE as c_int };

    if orig_histo.is_null() {
        unsafe {
            webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory);
        }
        return goto_error(orig_histo, pic);
    }
    let orig_histo = unsafe { &mut *orig_histo };
    let image_histo = unsafe { &mut *image_histo };

    // Construct the histograms from backward references.
    // SAFETY: `orig_histo` was just allocated by `vp8l_allocate_histogram_set` for
    // `histo_xsize * histo_ysize` tiles with `cache_bits`, and `refs` contains valid backward
    // references for the `xsize x ysize` image under `vp8l_get_histo_image_symbols`'s contract.
    unsafe {
        histogram_build(xsize, histogram_bits, refs, orig_histo);
    }
    // SAFETY: `orig_histo` was populated by `histogram_build`, and `image_histo` is a valid
    // `VP8LHistogramSet` output allocation with matching `max_size` and `cache_bits`;
    // `VP8LEncDspInit()` has completed by `# Safety`.
    unsafe {
        histogram_copy_and_analyze(orig_histo, image_histo);
    }
    let entropy_combine =
        ((image_histo.size > entropy_combine_num_bins * 2) && (quality < 100)) as c_int;

    if entropy_combine != 0 {
        let combine_cost_factor = get_combine_cost_factor(image_histo_raw_size, quality);

        histogram_analyze_entropy_bin(&mut *image_histo, low_effort);
        // Collapse histograms with similar entropy.
        // SAFETY: Active `image_histo` entries (`0..image_histo.size`) were populated by
        // `histogram_copy_and_analyze`, `tmp_histo` is a valid `VP8LHistogram` output buffer with
        // `cache_bits` (disjoint from `image_histo`), and `VP8LEncDspInit()` has completed by
        // `# Safety`.
        unsafe {
            histogram_combine_entropy_bin(
                image_histo,
                tmp_histo,
                entropy_combine_num_bins,
                combine_cost_factor,
                low_effort,
            );
        }
    }

    // Don't combine the histograms using stochastic and greedy heuristics for
    // low-effort compression mode.
    if low_effort == 0 || entropy_combine == 0 {
        // cubic ramp between 1 and MAX_HISTO_GREEDY:
        let threshold_size = (1 + div_round(
            (quality as i64)
                * (quality as i64)
                * (quality as i64)
                * ((MAX_HISTO_GREEDY - 1) as i64),
            100 * 100 * 100,
        )) as c_int;
        let mut do_greedy = false;
        // SAFETY: `image_histo` entries are valid and `VP8LEncDspInit()` has completed.
        if !unsafe { histogram_combine_stochastic(&mut *image_histo, threshold_size, &mut do_greedy) }
        {
            unsafe {
                webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory);
            }
            return goto_error(orig_histo, pic);
        }
        if do_greedy {
            // SAFETY: `image_histo` entries are valid and `VP8LEncDspInit()` has completed.
            if unsafe { histogram_combine_greedy(&mut *image_histo) } == 0 {
                unsafe {
                    webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory);
                }
                return goto_error(orig_histo, pic);
            }
        }
    }

    // Find the optimal map from original histograms to the final ones.
    // SAFETY: `orig_histo`, `image_histo`, and `histogram_symbols` are valid per `# Safety`, and
    // `VP8LEncDspInit()` has completed.
    unsafe {
        histogram_remap(orig_histo, &mut *image_histo, histogram_symbols);
    }

    if unsafe { webp_report_progress(pic, *percent + percent_range, percent) } == 0 {
        return goto_error(orig_histo, pic);
    }

    fn goto_error(orig_histo: *mut VP8LHistogramSet, pic: *const WebPPicture) -> c_int {
        unsafe {
            vp8l_free_histogram_set(orig_histo);
            ((*pic).error_code == WebPEncodingError::Vp8EncOk) as c_int
        }
    }
    goto_error(orig_histo, pic)
}
