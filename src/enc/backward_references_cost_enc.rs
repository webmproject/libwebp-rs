// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Improves a given set of backward references by analyzing its bit cost.
//! The algorithm is similar to the Zopfli compression algorithm but tailored to
//! images.

use crate::dsp::{
    div_round, vp8l_fast_log2, vp8l_prefix_encode_bits, PrefixEncodingBits, LOG_2_PRECISION_BITS,
};
use crate::enc::{
    pix_or_copy_create_cache_idx, pix_or_copy_create_copy, pix_or_copy_create_literal,
    vp8l_allocate_histogram, vp8l_backward_refs_cursor_add, vp8l_clear_backward_refs,
    vp8l_distance_to_plane_code, vp8l_free_histogram, vp8l_hash_chain_find_copy,
    vp8l_hash_chain_find_offset, vp8l_histogram_init, vp8l_histogram_num_codes,
    vp8l_histogram_store_refs, PixOrCopy, VP8LBackwardRefs, VP8LHashChain, MAX_LENGTH,
};
use crate::utils::{
    try_vec_filled, webp_safe_calloc, webp_safe_free, webp_safe_malloc, VP8LColorCache,
};
use crate::webp::format_constants::{NUM_DISTANCE_CODES, NUM_LENGTH_CODES};
use libc::{c_int, c_void, size_t};
use std::ops::{Deref, DerefMut, Range};
use std::ptr;
use std::slice;

/// Wraps a value and runs a cleanup closure when dropped unless dismissed.
///
/// Defined locally because `std::mem::DropGuard` requires Rust 1.100.0
/// (<https://github.com/rust-lang/rust/issues/144426>), and external builds
/// still compile with older stable toolchains.
struct DropGuard<T, F: FnOnce(T)> {
    inner: Option<(T, F)>,
}

impl<T, F: FnOnce(T)> DropGuard<T, F> {
    #[must_use]
    fn new(value: T, f: F) -> Self {
        Self { inner: Some((value, f)) }
    }

    fn dismiss(mut guard: Self) -> T {
        guard.inner.take().expect("DropGuard already dismissed").0
    }
}

impl<T, F: FnOnce(T)> Deref for DropGuard<T, F> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.inner.as_ref().expect("DropGuard already dismissed").0
    }
}

impl<T, F: FnOnce(T)> DerefMut for DropGuard<T, F> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.inner.as_mut().expect("DropGuard already dismissed").0
    }
}

impl<T, F: FnOnce(T)> Drop for DropGuard<T, F> {
    fn drop(&mut self) {
        if let Some((value, f)) = self.inner.take() {
            f(value);
        }
    }
}

const VALUES_IN_BYTE: usize = 256;

const fn span(start: usize, len: usize) -> Range<usize> {
    start..(start + len)
}

/// Single contiguous table of bit-cost estimates:
/// `[alpha | red | blue | distance | green | length | cache...]`.
/// `green`, `length`, and `cache` are laid out contiguously so `VP8LHistogram::literal`
/// can be converted in a single pass.
struct CostModel {
    data: Box<[u32]>,
}

impl CostModel {
    const ALPHA: Range<usize> = span(0, VALUES_IN_BYTE);
    const RED: Range<usize> = span(Self::ALPHA.end, VALUES_IN_BYTE);
    const BLUE: Range<usize> = span(Self::RED.end, VALUES_IN_BYTE);
    const DISTANCE: Range<usize> = span(Self::BLUE.end, NUM_DISTANCE_CODES);
    const GREEN: Range<usize> = span(Self::DISTANCE.end, VALUES_IN_BYTE);
    const LENGTH: Range<usize> = span(Self::GREEN.end, NUM_LENGTH_CODES as usize);
    const CACHE_OFFSET: usize = Self::LENGTH.end;

    /// Builds a `CostModel` from `refs` using plane-code distances.
    ///
    /// # Safety
    ///
    /// - `refs` must be a valid, aligned, non-null pointer to an initialized `VP8LBackwardRefs`
    ///   whose internal block chain (`refs.refs` and every `PixOrCopyBlock`/`PixOrCopy` element)
    ///   is valid and initialized, with no concurrent mutation for the duration of the call.
    /// - Every `CacheIdx` entry in `refs` must satisfy `cache_bits > 0` and
    ///   `idx < (1 << cache_bits)`, and every `Copy` entry must encode to `0..NUM_LENGTH_CODES`.
    /// - `xsize` must be `> 0` and `cache_bits` must be in `0..=MAX_COLOR_CACHE_BITS`.
    #[must_use]
    unsafe fn new(xsize: c_int, cache_bits: c_int, refs: *const VP8LBackwardRefs) -> Option<Self> {
        let cache_size = if cache_bits > 0 { 1usize << cache_bits } else { 0 };
        let len = Self::CACHE_OFFSET.checked_add(cache_size)?;
        let mut data = try_vec_filled(len, 0)?.into_boxed_slice();
        // SAFETY: `cache_bits` is in `0..=MAX_COLOR_CACHE_BITS` per the caller contract.
        let histo = unsafe { vp8l_allocate_histogram(cache_bits) };
        if histo.is_null() {
            return None;
        }

        // The following code is similar to vp8l_histogram_create but converts the
        // distance to plane code.
        // SAFETY:
        // - `histo` is non-null, uniquely owned, freshly allocated for `cache_bits`, and disjoint
        //   from `refs`; `refs` and `xsize` satisfy `vp8l_histogram_init` and
        //   `vp8l_histogram_store_refs` per the caller contract.
        // - `(*histo).literal` is non-null and `u32`-aligned (`webp_safe_malloc` returns
        //   `MaxAlign`-aligned memory and `size_of::<VP8LHistogram>()` is a multiple of
        //   `align_of::<VP8LHistogram>() >= align_of::<u32>()`), initialized by
        //   `vp8l_histogram_init` for `num_codes` `u32` elements within the histogram allocation
        //   with `num_codes * size_of::<u32>() <= isize::MAX` (since
        //   `cache_bits <= MAX_COLOR_CACHE_BITS`), and all borrows end before
        //   `vp8l_free_histogram(histo)`.
        unsafe {
            vp8l_histogram_init(histo, cache_bits, /* init_arrays= */ 1);
            vp8l_histogram_store_refs(refs, Some(vp8l_distance_to_plane_code), xsize, histo);

            let num_codes = vp8l_histogram_num_codes((*histo).palette_code_bits) as usize;
            let histo_literal = slice::from_raw_parts((*histo).literal, num_codes);
            convert_population_count_table_to_bit_estimates(
                histo_literal,
                &mut data[Self::GREEN.start..],
            );
            convert_population_count_table_to_bit_estimates(&(*histo).red, &mut data[Self::RED]);
            convert_population_count_table_to_bit_estimates(&(*histo).blue, &mut data[Self::BLUE]);
            convert_population_count_table_to_bit_estimates(
                &(*histo).alpha,
                &mut data[Self::ALPHA],
            );
            convert_population_count_table_to_bit_estimates(
                &(*histo).distance,
                &mut data[Self::DISTANCE],
            );
            vp8l_free_histogram(histo);
        }
        Some(Self { data })
    }

    #[inline(always)]
    fn literal_cost(&self, v: u32) -> i64 {
        let data = &self.data[..Self::CACHE_OFFSET];
        data[Self::ALPHA][(v >> 24) as usize] as i64
            + data[Self::RED][((v >> 16) & 0xff) as usize] as i64
            + data[Self::GREEN][((v >> 8) & 0xff) as usize] as i64
            + data[Self::BLUE][(v & 0xff) as usize] as i64
    }

    #[inline(always)]
    fn cache_cost(&self, idx: u32) -> i64 {
        self.data[Self::CACHE_OFFSET..][idx as usize] as i64
    }

    #[inline(always)]
    fn length_cost(&self, length: u32) -> i64 {
        let PrefixEncodingBits { code, extra_bits } = vp8l_prefix_encode_bits(length as c_int);
        self.data[Self::LENGTH][code as usize] as i64
            + ((extra_bits as i64) << LOG_2_PRECISION_BITS)
    }

    #[inline(always)]
    fn distance_cost(&self, distance: u32) -> i64 {
        let PrefixEncodingBits { code, extra_bits } = vp8l_prefix_encode_bits(distance as c_int);
        self.data[Self::DISTANCE][code as usize] as i64
            + ((extra_bits as i64) << LOG_2_PRECISION_BITS)
    }
}

fn convert_population_count_table_to_bit_estimates(population_counts: &[u32], output: &mut [u32]) {
    assert_eq!(population_counts.len(), output.len());
    let mut sum = 0u32;
    let mut nonzeros = 0u32;
    for &count in population_counts {
        sum += count;
        if count > 0 {
            nonzeros += 1;
        }
    }
    if nonzeros <= 1 {
        output.fill(0);
    } else {
        let logsum = vp8l_fast_log2(sum);
        for (out, &count) in output.iter_mut().zip(population_counts) {
            *out = logsum - vp8l_fast_log2(count);
        }
    }
}

#[inline(always)]
unsafe fn add_single_literal_with_cost_model(
    color: u32,
    hashers: Option<&mut VP8LColorCache>,
    cost_model: &CostModel,
    idx: c_int,
    prev_cost: i64,
    cost: *mut i64,
    dist_array: *mut u16,
) {
    unsafe {
        let mut cost_val = prev_cost;
        match hashers {
            Some(cc) => {
                if let Some(ix) = cc.contains(color) {
                    // hashers contains color
                    cost_val += div_round(cost_model.cache_cost(ix) * 68, 100);
                } else {
                    cc.insert(color);
                    cost_val += div_round(cost_model.literal_cost(color) * 82, 100);
                }
            }
            None => {
                cost_val += div_round(cost_model.literal_cost(color) * 82, 100);
            }
        }
        if *cost.offset(idx as isize) > cost_val {
            *cost.offset(idx as isize) = cost_val;
            *dist_array.offset(idx as isize) = 1; // only one is inserted.
        }
    }
}

// -----------------------------------------------------------------------------
// CostManager and interval handling

/// Empirical value to avoid high memory consumption but good for performance.
const COST_CACHE_INTERVAL_SIZE_MAX: usize = 500;

/// Sentinel index representing the absence of a `CostInterval` node.
/// Because `insert_interval` caps live nodes at `COST_CACHE_INTERVAL_SIZE_MAX`
/// and popped slots are always recycled via `free_intervals`, every valid index
/// is strictly less than `NO_INTERVAL`.
const NO_INTERVAL: u16 = COST_CACHE_INTERVAL_SIZE_MAX as u16;
const _: () = assert!(COST_CACHE_INTERVAL_SIZE_MAX < u16::MAX as usize);

/// To perform backward reference every pixel at index 'index' is considered and
/// the cost for the MAX_LENGTH following pixels computed. Those following pixels
/// at index 'index' + k (k from 0 to MAX_LENGTH) have a cost of:
///     cost = distance cost at index + GetLengthCost(cost_model, k)
/// and the minimum value is kept. GetLengthCost(cost_model, k) is cached in an
/// array of size MAX_LENGTH.
/// Instead of performing MAX_LENGTH comparisons per pixel, we keep track of the
/// minimal values using intervals of constant cost.
/// An interval is defined by the 'index' of the pixel that generated it and
/// is only useful in a range of indices from 'start' to 'end' (exclusive), i.e.
/// it contains the minimum value for pixels between start and end.
/// Intervals are stored in a linked list and ordered by 'start'. When a new
/// interval has a better value, old intervals are split or removed. There are
/// therefore no overlapping intervals.
#[derive(Clone, Copy)]
struct CostInterval {
    cost: i64,
    start: c_int,
    end: c_int,
    index: c_int,
    previous: u16,
    next: u16,
}

/// The GetLengthCost(cost_model, k) are cached in a CostCacheInterval.
#[repr(C)]
pub struct CostCacheInterval {
    pub cost: i64,
    pub start: c_int,
    /// Exclusive.
    pub end: c_int,
}

/// This structure is in charge of managing intervals and costs.
/// It caches the different CostCacheInterval, caches the different
/// GetLengthCost(cost_model, k) in cost_cache and the CostInterval's (whose
/// 'count' is limited by COST_CACHE_INTERVAL_SIZE_MAX).
///
/// Construct via `cost_manager_new`.
struct CostManager {
    head: u16,
    /// The number of stored intervals.
    count: c_int,
    cache_intervals: *mut CostCacheInterval,
    cache_intervals_size: size_t,
    /// Contains the GetLengthCost(cost_model, k).
    cost_cache: [i64; MAX_LENGTH],
    costs: *mut i64,
    dist_array: *mut u16,
    /// Fixed pool of interval nodes indexed by `u16` (`< NO_INTERVAL`).
    intervals: [CostInterval; COST_CACHE_INTERVAL_SIZE_MAX],
    /// High-water mark of slots handed out from `intervals`.
    intervals_len: u16,
    /// Head of the recycled slot free-list (`NO_INTERVAL` when empty).
    free_intervals: u16,
}

/// Frees a `CostManager` returned by `cost_manager_new` (no-op if null).
///
/// # Safety
///
/// If `manager` is non-null:
/// - It must be a properly aligned, uniquely owned allocation from
///   `webp_safe_calloc` (typically returned by `cost_manager_new`), with no
///   other active references for the duration of the call, and not already
///   freed.
/// - Its `costs` and `cache_intervals` fields must each be null or uniquely
///   owned allocations from `webp_safe_malloc`.
unsafe fn cost_manager_free(manager: *mut CostManager) {
    if manager.is_null() {
        return;
    }
    // SAFETY: Caller guarantees non-null `manager` is properly aligned,
    // uniquely owned with no aliasing references, and points to a valid
    // `CostManager` whose `costs`/`cache_intervals` are null or uniquely owned.
    unsafe {
        webp_safe_free((*manager).costs.cast());
        webp_safe_free((*manager).cache_intervals.cast());
    }
    webp_safe_free(manager.cast());
}

/// Allocates and initializes a `CostManager` on the heap, returning null on
/// allocation failure. When non-null, the returned pointer is a uniquely owned
/// `webp_safe_calloc` `CostManager` whose `costs` and `cache_intervals` fields
/// are uniquely owned `webp_safe_malloc` allocations (free with
/// `cost_manager_free`).
///
/// # Safety
///
/// - `pix_count` must be positive (`pix_count > 0`).
/// - `dist_array` is stored in the returned `CostManager` and must remain
///   valid for any later operations that write through it.
#[must_use]
unsafe fn cost_manager_new(
    dist_array: *mut u16,
    pix_count: c_int,
    cost_model: &CostModel,
) -> *mut CostManager {
    unsafe {
        let costs = {
            let ptr = webp_safe_malloc(pix_count as u64, size_of::<i64>()) as *mut i64;

            if ptr.is_null() {
                return ptr::null_mut();
            }

            DropGuard::new(ptr, |p| webp_safe_free(p.cast()))
        };

        let mut manager_ptr = {
            let ptr = webp_safe_calloc(1, size_of::<CostManager>()) as *mut CostManager;

            if ptr.is_null() {
                return ptr::null_mut();
            }

            DropGuard::new(ptr, |p| webp_safe_free(p.cast()))
        };

        // SAFETY: `*manager_ptr` was just allocated via `webp_safe_calloc` (aligned to
        // `ALLOC_ALIGN >= align_of::<CostManager>()`, all-zero valid for all
        // fields) and is uniquely owned here.
        let manager = &mut **manager_ptr;
        let cost_cache_size = (pix_count as usize).min(MAX_LENGTH);

        manager.costs = ptr::null_mut();
        manager.cache_intervals = ptr::null_mut();
        manager.head = NO_INTERVAL;
        manager.intervals_len = 0;
        manager.free_intervals = NO_INTERVAL;
        manager.count = 0;
        manager.dist_array = dist_array;

        // Fill in the 'cost_cache'.
        // Has to be done in two passes due to a GCC bug on i686
        // related to https://gcc.gnu.org/bugzilla/show_bug.cgi?id=323
        for i in 0..cost_cache_size {
            manager.cost_cache[i] = cost_model.length_cost(i as u32);
        }
        manager.cache_intervals_size = 1;
        for i in 1..cost_cache_size {
            // Get the number of bound intervals.
            if manager.cost_cache[i] != manager.cost_cache[i - 1] {
                manager.cache_intervals_size += 1;
            }
        }

        // With the current cost model, we usually have below 20 intervals.
        // The worst case scenario with a cost model would be if every length has a
        // different cost, hence MAX_LENGTH but that is impossible with the current
        // implementation that spirals around a pixel.
        debug_assert!(manager.cache_intervals_size <= MAX_LENGTH);
        let cache_intervals = {
            let ptr = webp_safe_malloc(
                manager.cache_intervals_size as u64,
                size_of::<CostCacheInterval>(),
            ) as *mut CostCacheInterval;

            if ptr.is_null() {
                return ptr::null_mut();
            }

            DropGuard::new(ptr, |p| webp_safe_free(p.cast()))
        };

        // Fill in the 'cache_intervals'.
        // SAFETY: `*cache_intervals` is a uniquely owned `webp_safe_malloc` buffer
        // of `cache_intervals_size >= 1` `CostCacheInterval` elements (`repr(C)`
        // of `i64`/`c_int`, no drop glue, `ALLOC_ALIGN >= align_of::<CostCacheInterval>()`).
        // `cur` starts at element 0 and advances once per value change in
        // `cost_cache[1..cost_cache_size]` (exactly `cache_intervals_size - 1`
        // times), so every write and `cur.offset_from(*cache_intervals)` stay
        // within the same aligned allocation.
        {
            let mut cur = *cache_intervals;

            // Consecutive values in 'cost_cache' are compared and if a big enough
            // difference is found, a new interval is created and bounded.
            (*cur).start = 0;
            (*cur).end = 1;
            (*cur).cost = manager.cost_cache[0];
            for i in 1..cost_cache_size {
                let cost_val = manager.cost_cache[i];
                if cost_val != (*cur).cost {
                    cur = cur.add(1);
                    // Initialize an interval.
                    (*cur).start = i as c_int;
                    (*cur).cost = cost_val;
                }
                (*cur).end = (i + 1) as c_int;
            }
            debug_assert!(
                cur.offset_from(*cache_intervals) as usize + 1 == manager.cache_intervals_size
            );
        }

        // Set the initial 'costs' to INT64_MAX for every pixel as we will keep the
        // minimum.
        // SAFETY: `*costs` is a uniquely owned `webp_safe_malloc` buffer of
        // `pix_count` `i64` elements (`ALLOC_ALIGN >= align_of::<i64>()`, no drop
        // glue), so every index in `0..pix_count` is valid for writes.
        for i in 0..pix_count {
            *costs.offset(i as isize) = i64::MAX;
        }

        manager.cache_intervals = DropGuard::dismiss(cache_intervals);
        manager.costs = DropGuard::dismiss(costs);
        DropGuard::dismiss(manager_ptr)
    }
}

/// Given the cost and the position that define an interval, update the cost at
/// pixel 'i' if it is smaller than the previously computed value.
#[inline(always)]
fn update_cost(manager: &mut CostManager, i: c_int, position: c_int, cost: i64) {
    let k = i - position;
    debug_assert!(k >= 0 && k < MAX_LENGTH as c_int);

    unsafe {
        if *manager.costs.offset(i as isize) > cost {
            *manager.costs.offset(i as isize) = cost;
            *manager.dist_array.offset(i as isize) = (k + 1) as u16;
        }
    }
}

/// Given the cost and the position that define an interval, update the cost for
/// all the pixels between 'start' and 'end' excluded.
#[inline(always)]
fn update_cost_per_interval(
    manager: &mut CostManager,
    start: c_int,
    end: c_int,
    position: c_int,
    cost: i64,
) {
    for i in start..end {
        update_cost(manager, i, position, cost);
    }
}

/// Given two intervals, make 'prev' be the previous one of 'next' in 'manager'.
#[inline(always)]
fn connect_intervals(manager: &mut CostManager, prev: u16, next: u16) {
    if let Some(prev_iv) = manager.intervals.get_mut(prev as usize) {
        prev_iv.next = next;
    } else {
        manager.head = next;
    }

    if let Some(next_iv) = manager.intervals.get_mut(next as usize) {
        next_iv.previous = prev;
    }
}

/// Pop an interval in the manager.
#[inline(always)]
fn pop_interval(manager: &mut CostManager, interval: u16) {
    let iv = manager.intervals[interval as usize];

    connect_intervals(manager, iv.previous, iv.next);

    // Push the popped slot onto the free list.
    manager.intervals[interval as usize].next = manager.free_intervals;
    manager.free_intervals = interval;

    debug_assert!(manager.count > 0);
    manager.count -= 1;
}

/// Update the cost at index i by going over all the stored intervals that
/// overlap with i.
/// If 'do_clean_intervals' is set to something different than 0, intervals that
/// end before 'i' will be popped.
#[inline(always)]
fn update_cost_at_index(manager: &mut CostManager, i: c_int, do_clean_intervals: bool) {
    let mut current = manager.head;

    while let Some(&iv) = manager.intervals.get(current as usize)
        && iv.start <= i
    {
        let next = iv.next;
        if iv.end <= i {
            if do_clean_intervals {
                // We have an outdated interval, remove it.
                pop_interval(manager, current);
            }
        } else {
            update_cost(manager, i, iv.index, iv.cost);
        }
        current = next;
    }
}

/// Given a current orphan interval and its previous interval, before
/// it was orphaned (which can be `NO_INTERVAL`), set it at the right place in
/// the list of intervals using the 'start' ordering and the previous interval
/// as a hint.
#[inline(always)]
fn position_orphan_interval(manager: &mut CostManager, current: u16, mut previous: u16) {
    let cur_start = manager.intervals[current as usize].start;

    if previous >= NO_INTERVAL {
        previous = manager.head;
    }
    while let Some(prev_iv) = manager.intervals.get(previous as usize)
        && cur_start < prev_iv.start
    {
        previous = prev_iv.previous;
    }
    while let Some(prev_iv) = manager.intervals.get(previous as usize)
        && let Some(next_iv) = manager.intervals.get(prev_iv.next as usize)
        && next_iv.start < cur_start
    {
        previous = prev_iv.next;
    }

    let next =
        manager.intervals.get(previous as usize).map_or(manager.head, |prev_iv| prev_iv.next);
    connect_intervals(manager, current, next);
    connect_intervals(manager, previous, current);
}

/// Insert an interval in the list contained in the manager by starting at
/// 'interval_in' as a hint. The intervals are sorted by 'start' value.
///
/// # Safety
///
/// If `start < end`:
/// - `start` must be non-negative.
/// - `manager.costs` and `manager.dist_array` must be non-null, properly
///   aligned, non-overlapping pointers valid for reads and writes of
///   initialized `i64` and `u16` elements across `start..end`, with no
///   aliasing references for the duration of the call or while the stored
///   interval remains live in `manager`.
///
/// This is required both because the count-cap fallback writes through those
/// raw pointers immediately via `update_cost_per_interval` and because stored
/// `start`/`end` bounds may be passed back into `insert_interval` when later
/// intervals split this node.
#[inline(always)]
unsafe fn insert_interval(
    manager: &mut CostManager,
    interval_in: u16,
    cost: i64,
    position: c_int,
    start: c_int,
    end: c_int,
) {
    if start >= end {
        return;
    }
    if manager.count >= COST_CACHE_INTERVAL_SIZE_MAX as c_int {
        // Serialize the interval if we cannot store it.
        update_cost_per_interval(manager, start, end, position, cost);
        return;
    }

    let (interval_new, iv) = if manager.free_intervals < NO_INTERVAL {
        let slot = manager.free_intervals;
        let iv = &mut manager.intervals[slot as usize];
        manager.free_intervals = iv.next;
        (slot, iv)
    } else {
        let slot = manager.intervals_len;
        let iv = &mut manager.intervals[slot as usize];
        manager.intervals_len = slot + 1;
        (slot, iv)
    };

    iv.cost = cost;
    iv.index = position;
    iv.start = start;
    iv.end = end;

    position_orphan_interval(manager, interval_new, interval_in);
    manager.count += 1;
}

/// Given a new cost interval defined by its start at position, its length value
/// and distance_cost, add its contributions to the previous intervals and costs.
/// If handling the interval or one of its subintervals becomes to heavy, its
/// contribution is added to the costs right away.
#[inline(always)]
unsafe fn push_interval(
    manager: &mut CostManager,
    distance_cost: i64,
    position: c_int,
    len: c_int,
) {
    unsafe {
        let mut interval = manager.head;
        let cost_cache_intervals = manager.cache_intervals;
        // If the interval is small enough, no need to deal with the heavy
        // interval logic, just serialize it right away. This constant is empirical.
        const SKIP_DISTANCE: c_int = 10;

        if len < SKIP_DISTANCE {
            for j in position..(position + len) {
                let k = j - position;
                debug_assert!(k >= 0 && k < MAX_LENGTH as c_int);
                let cost_tmp = distance_cost + manager.cost_cache[k as usize];

                if *manager.costs.offset(j as isize) > cost_tmp {
                    *manager.costs.offset(j as isize) = cost_tmp;
                    *manager.dist_array.offset(j as isize) = (k + 1) as u16;
                }
            }
            return;
        }

        for i in 0..manager.cache_intervals_size as isize {
            if !((*cost_cache_intervals.offset(i)).start < len) {
                break;
            }
            // Define the intersection of the ith interval with the new one.
            let mut start = position + (*cost_cache_intervals.offset(i)).start;
            let end = position
                + if (*cost_cache_intervals.offset(i)).end > len {
                    len
                } else {
                    (*cost_cache_intervals.offset(i)).end
                };
            let cost = distance_cost + (*cost_cache_intervals.offset(i)).cost;

            while let Some(&interval_node) = manager.intervals.get(interval as usize)
                && interval_node.start < end
            {
                let interval_next = interval_node.next;

                // Make sure we have some overlap
                if start >= interval_node.end {
                    interval = interval_next;
                    continue;
                }

                if cost >= interval_node.cost {
                    // When intervals are represented, the lower, the better.
                    // [**********************************************************[
                    // start                                                    end
                    //                   [----------------------------------[
                    //                   interval->start        interval->end
                    // If we are worse than what we already have, add whatever we have so
                    // far up to interval.
                    let start_new = interval_node.end;
                    insert_interval(manager, interval, cost, position, start, interval_node.start);
                    start = start_new;
                    if start >= end {
                        interval = interval_next;
                        break;
                    }
                    interval = interval_next;
                    continue;
                }

                if start <= interval_node.start {
                    if interval_node.end <= end {
                        //                   [----------------------------------[
                        //                   interval->start        interval->end
                        // [**************************************************************[
                        // start                                                        end
                        // We can safely remove the old interval as it is fully included.
                        pop_interval(manager, interval);
                        interval = interval_next;
                    } else {
                        //              [------------------------------------[
                        //              interval->start          interval->end
                        // [*****************************[
                        // start                       end
                        manager.intervals[interval as usize].start = end;
                        interval = interval_next;
                        break;
                    }
                } else {
                    if end < interval_node.end {
                        // [--------------------------------------------------------------[
                        // interval->start                                    interval->end
                        //                     [*****************************[
                        //                     start                       end
                        // We have to split the old interval as it fully contains the new one.
                        let end_original = interval_node.end;
                        manager.intervals[interval as usize].end = start;
                        insert_interval(
                            manager,
                            interval,
                            interval_node.cost,
                            interval_node.index,
                            end,
                            end_original,
                        );
                        interval = manager.intervals[interval as usize].next;
                        break;
                    } else {
                        // [------------------------------------[
                        // interval->start          interval->end
                        //                     [*****************************[
                        //                     start                       end
                        manager.intervals[interval as usize].end = start;
                        interval = interval_next;
                    }
                }
            }
            // Insert the remaining interval from start to end.
            insert_interval(manager, interval, cost, position, start, end);
        }
    }
}

#[must_use]
unsafe fn backward_references_hash_chain_distance_only(
    xsize: c_int,
    ysize: c_int,
    argb: &[u32],
    cache_bits: c_int,
    hash_chain: *const VP8LHashChain,
    refs: *const VP8LBackwardRefs,
    dist_array: *mut u16,
) -> bool {
    let pix_count = xsize * ysize;
    // Hoist the slice length check out of the per-pixel loop so LLVM eliminates per-pixel
    // bounds checks even if this function is not inlined.
    assert!(pix_count > 0 && argb.len() == pix_count as usize);
    unsafe {
        let mut ok = false;
        let mut offset_prev = -1;
        let mut len_prev = -1;
        let mut offset_cost = -1;
        let mut first_offset_is_constant = -1; // initialized with 'impossible' value
        let mut reach = 0;

        let mut hashers = if cache_bits > 0 {
            let Some(cc) = VP8LColorCache::new(cache_bits) else {
                return goto_error(ptr::null_mut(), ok);
            };
            Some(cc)
        } else {
            None
        };

        // SAFETY: `xsize`, `cache_bits`, and `refs` satisfy `CostModel::new` per our caller.
        let Some(cost_model) = CostModel::new(xsize, cache_bits, refs) else {
            return goto_error(ptr::null_mut(), ok);
        };

        let cost_manager = cost_manager_new(dist_array, pix_count, &cost_model);
        if cost_manager.is_null() {
            return goto_error(ptr::null_mut(), ok);
        }

        // We loop one pixel at a time, but store all currently best points to
        // non-processed locations from this point.
        *dist_array.offset(0) = 0;
        // Add first pixel as literal.
        add_single_literal_with_cost_model(
            argb[0],
            hashers.as_mut(),
            &cost_model,
            0,
            0,
            (*cost_manager).costs,
            dist_array,
        );

        for i in 1..pix_count {
            let prev_cost = *(*cost_manager).costs.offset((i - 1) as isize);
            let mut offset = 0;
            let mut len = 0;
            vp8l_hash_chain_find_copy(hash_chain, i, &mut offset, &mut len);

            // Try adding the pixel as a literal.
            add_single_literal_with_cost_model(
                argb[i as usize],
                hashers.as_mut(),
                &cost_model,
                i,
                prev_cost,
                (*cost_manager).costs,
                dist_array,
            );

            // If we are dealing with a non-literal.
            if len >= 2 {
                if offset != offset_prev {
                    let code = vp8l_distance_to_plane_code(xsize, offset);
                    offset_cost = cost_model.distance_cost(code as u32);
                    first_offset_is_constant = 1;
                    push_interval(&mut *cost_manager, prev_cost + offset_cost, i, len);
                } else {
                    debug_assert!(offset_cost >= 0);
                    debug_assert!(len_prev >= 0);
                    debug_assert!(first_offset_is_constant == 0 || first_offset_is_constant == 1);
                    // Instead of considering all contributions from a pixel i by calling:
                    //         PushInterval(cost_manager, prev_cost + offset_cost, i, len);
                    // we optimize these contributions in case offset_cost stays the same
                    // for consecutive pixels. This describes a set of pixels similar to a
                    // previous set (e.g. constant color regions).
                    if first_offset_is_constant != 0 {
                        reach = i - 1 + len_prev - 1;
                        first_offset_is_constant = 0;
                    }

                    if i + len - 1 > reach {
                        // We can only be go further with the same offset if the previous
                        // length was maxed, hence len_prev == len == MAX_LENGTH.
                        // TODO(vrabaud), bump i to the end right away (insert cache and
                        // update cost).
                        // TODO(vrabaud), check if one of the points in between does not have
                        // a lower cost.
                        // Already consider the pixel at "reach" to add intervals that are
                        // better than whatever we add.
                        let mut offset_j = 0;
                        let mut len_j = 0;
                        debug_assert!(len == MAX_LENGTH as c_int || len == pix_count - i);
                        // Figure out the last consecutive pixel within [i, reach + 1] with
                        // the same offset.
                        let mut j = i;
                        while j <= reach {
                            vp8l_hash_chain_find_copy(hash_chain, j + 1, &mut offset_j, &mut len_j);
                            if offset_j != offset {
                                vp8l_hash_chain_find_copy(hash_chain, j, &mut offset_j, &mut len_j);
                                break;
                            }
                            j += 1;
                        }
                        // Update the cost at j - 1 and j.
                        update_cost_at_index(&mut *cost_manager, j - 1, false);
                        update_cost_at_index(&mut *cost_manager, j, false);

                        let prev_cost_j = *(*cost_manager).costs.offset((j - 1) as isize);
                        push_interval(&mut *cost_manager, prev_cost_j + offset_cost, j, len_j);
                        reach = j + len_j - 1;
                    }
                }
            }

            update_cost_at_index(&mut *cost_manager, i, true);
            offset_prev = offset;
            len_prev = len;
        }

        ok = (*refs).error == 0;
        /// # Safety
        ///
        /// - If `cost_manager` is non-null, it must have been returned by `cost_manager_new`,
        ///   be uniquely owned (with no other active references for the duration of the call),
        ///   and have `costs` and `cache_intervals` fields each null or uniquely owned
        ///   allocations from `webp_safe_malloc`.
        unsafe fn goto_error(cost_manager: *mut CostManager, ok: bool) -> bool {
            // SAFETY: Caller guarantees `cost_manager` is null or a uniquely owned
            // allocation returned by `cost_manager_new`.
            unsafe { cost_manager_free(cost_manager) };
            ok
        }

        goto_error(cost_manager, ok)
    }
}

/// We pack the path at the end of `dist_array` and return
/// the start index of this part of the slice. Example:
/// dist_array = [1x2xx3x2] => packed [1x2x1232], chosen_path = [1232]
fn trace_backwards(dist_array: &mut [u16]) -> usize {
    let mut path_idx = dist_array.len();
    let Some(mut cur_idx) = dist_array.len().checked_sub(1) else {
        return path_idx;
    };
    loop {
        let k = dist_array[cur_idx];
        path_idx -= 1;
        dist_array[path_idx] = k;
        let Some(next_idx) = cur_idx.checked_sub(k as usize) else {
            break;
        };
        cur_idx = next_idx;
    }
    path_idx
}

#[must_use]
unsafe fn backward_references_hash_chain_follow_chosen_path(
    argb: &[u32],
    cache_bits: c_int,
    chosen_path: &[u16],
    hash_chain: *const VP8LHashChain,
    refs: *mut VP8LBackwardRefs,
) -> bool {
    unsafe {
        let mut i = 0usize;
        let mut hashers = if cache_bits > 0 {
            let Some(cc) = VP8LColorCache::new(cache_bits) else {
                return false;
            };
            Some(cc)
        } else {
            None
        };

        vp8l_clear_backward_refs(refs);
        for &len_u16 in chosen_path {
            let len = len_u16 as usize;
            if len != 1 {
                let offset = vp8l_hash_chain_find_offset(hash_chain, i as c_int);
                vp8l_backward_refs_cursor_add(
                    refs,
                    pix_or_copy_create_copy(offset as u32, len_u16),
                );
                if let Some(cc) = hashers.as_mut() {
                    for &color in &argb[i..i + len] {
                        cc.insert(color);
                    }
                }
                i += len;
            } else {
                let color = argb[i];
                let v = match hashers.as_mut() {
                    Some(cc) => {
                        if let Some(idx) = cc.contains(color) {
                            // hashers contains argb[i]
                            // push pixel as a color cache index
                            pix_or_copy_create_cache_idx(idx as c_int)
                        } else {
                            cc.insert(color);
                            pix_or_copy_create_literal(color)
                        }
                    }
                    None => pix_or_copy_create_literal(color),
                };
                vp8l_backward_refs_cursor_add(refs, v);
                i += 1;
            }
        }
        (*refs).error == 0
    }
}

/// Returns 1 on success.
///
/// # Safety
///
/// - `argb` must be non-null, `u32`-aligned, and point to at least `xsize * ysize` initialized
///   `u32` pixels in a single live allocation (total byte size `<= isize::MAX`) that is not
///   mutated for the duration of this call.
/// - `hash_chain`, `refs_src`, and `refs_dst` must be valid, properly aligned, non-null pointers to
///   initialized structures (with `refs_dst` writable and not aliasing `refs_src`).
/// - `cache_bits` must be a valid color cache bit count (`0..=MAX_COLOR_CACHE_BITS`).
#[must_use]
pub unsafe fn vp8l_backward_references_trace_backwards(
    xsize: c_int,
    ysize: c_int,
    argb: *const u32,
    cache_bits: c_int,
    hash_chain: *const VP8LHashChain,
    refs_src: *const VP8LBackwardRefs,
    refs_dst: *mut VP8LBackwardRefs,
) -> c_int {
    if xsize <= 0 || ysize <= 0 {
        return 0;
    }
    let Some(pix_count) = xsize.checked_mul(ysize) else {
        return 0;
    };
    let dist_array_size = pix_count as usize;
    let Some(mut dist_array) = try_vec_filled(dist_array_size, 0) else {
        return 0;
    };
    // SAFETY: Caller guarantees `argb` is non-null, `u32`-aligned, and valid for reads of
    // `dist_array_size` initialized `u32` pixels in a single live allocation (total byte size
    // `<= isize::MAX`) that is not mutated for the duration of this call.
    let argb = unsafe { slice::from_raw_parts(argb, dist_array_size) };

    // SAFETY: Caller guarantees `argb`, `hash_chain`, and `refs_src` are valid for
    // `xsize * ysize` pixels; `dist_array` has length `xsize * ysize`.
    let ok = unsafe {
        backward_references_hash_chain_distance_only(
            xsize,
            ysize,
            argb,
            cache_bits,
            hash_chain,
            refs_src,
            dist_array.as_mut_ptr(),
        )
    };
    if !ok {
        return 0;
    }

    let path_idx = trace_backwards(&mut dist_array);
    let chosen_path = &dist_array[path_idx..];
    // SAFETY: Caller guarantees `argb`, `hash_chain`, and `refs_dst` are valid;
    // `chosen_path` is a valid subslice of `dist_array`, which outlives this call.
    let ok = unsafe {
        backward_references_hash_chain_follow_chosen_path(
            argb,
            cache_bits,
            chosen_path,
            hash_chain,
            refs_dst,
        )
    };
    if !ok {
        return 0;
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::MAX_COLOR_CACHE_BITS;
    use googletest::prelude::*;
    use std::cell::Cell;

    #[gtest]
    fn test_drop_guard_runs_on_drop() {
        let dropped = Cell::new(None);
        {
            let mut guard = DropGuard::new(10, |v| dropped.set(Some(v)));
            expect_eq!(*guard, 10);
            *guard = 42;
        }
        expect_eq!(dropped.get(), Some(42));
    }

    #[gtest]
    fn test_drop_guard_dismiss_skips_drop() {
        let dropped = Cell::new(false);
        let guard = DropGuard::new(7, |_| dropped.set(true));
        expect_eq!(DropGuard::dismiss(guard), 7);
        expect_false!(dropped.get());
    }

    #[gtest]
    fn test_cost_model_cost_lookups() {
        let cache_size = 1usize << MAX_COLOR_CACHE_BITS;
        let mut model =
            CostModel { data: vec![0; CostModel::CACHE_OFFSET + cache_size].into_boxed_slice() };
        model.data[CostModel::ALPHA][0x12] = 10;
        model.data[CostModel::RED][0x34] = 20;
        model.data[CostModel::GREEN][0x56] = 30;
        model.data[CostModel::BLUE][0x78] = 40;
        model.data[CostModel::CACHE_OFFSET..][cache_size - 1] = 777;

        expect_eq!(model.literal_cost(0x1234_5678), 100);
        expect_eq!(model.cache_cost((cache_size - 1) as u32), 777);

        let PrefixEncodingBits { code, extra_bits } = vp8l_prefix_encode_bits(MAX_LENGTH as c_int);
        model.data[CostModel::LENGTH][code as usize] = 55;
        expect_eq!(
            model.length_cost(MAX_LENGTH as u32),
            55 + ((extra_bits as i64) << LOG_2_PRECISION_BITS)
        );

        let PrefixEncodingBits { code, extra_bits } = vp8l_prefix_encode_bits(123);
        model.data[CostModel::DISTANCE][code as usize] = 88;
        expect_eq!(model.distance_cost(123), 88 + ((extra_bits as i64) << LOG_2_PRECISION_BITS));
    }
}
