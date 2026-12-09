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

use crate::dsp::{div_round, vp8l_fast_log2, vp8l_prefix_encode_bits, LOG_2_PRECISION_BITS};
use crate::enc::{
    pix_or_copy_create_cache_idx, pix_or_copy_create_copy, pix_or_copy_create_literal,
    vp8l_allocate_histogram, vp8l_backward_refs_cursor_add, vp8l_clear_backward_refs,
    vp8l_distance_to_plane_code, vp8l_free_histogram, vp8l_hash_chain_find_copy,
    vp8l_hash_chain_find_offset, vp8l_histogram_init, vp8l_histogram_num_codes,
    vp8l_histogram_store_refs, PixOrCopy, VP8LBackwardRefs, VP8LHashChain, VP8LHistogram,
    MAX_LENGTH,
};
use crate::utils::{
    try_vec_filled, vp8l_color_cache_clear, vp8l_color_cache_contains, vp8l_color_cache_init,
    vp8l_color_cache_insert, webp_safe_calloc, webp_safe_free, webp_safe_malloc, VP8LColorCache,
};
use crate::webp::format_constants::{NUM_DISTANCE_CODES, NUM_LENGTH_CODES};
use libc::{c_int, c_void, memset, size_t};
use std::mem;
use std::ptr;

const VALUES_IN_BYTE: usize = 256;

#[repr(C)]
pub struct CostModel {
    pub alpha: [u32; VALUES_IN_BYTE],
    pub red: [u32; VALUES_IN_BYTE],
    pub blue: [u32; VALUES_IN_BYTE],
    pub distance: [u32; NUM_DISTANCE_CODES],
    pub literal: *mut u32,
}

fn convert_population_count_table_to_bit_estimates(
    num_symbols: c_int,
    population_counts: *const u32,
    output: *mut u32,
) {
    let mut sum = 0;
    let mut nonzeros = 0;
    for i in 0..num_symbols {
        let count = unsafe { *population_counts.offset(i as isize) };
        sum += count;
        if count > 0 {
            nonzeros += 1;
        }
    }
    if nonzeros <= 1 {
        unsafe {
            memset(output.cast(), 0, num_symbols as usize * size_of::<u32>());
        }
    } else {
        let logsum = vp8l_fast_log2(sum);
        for i in 0..num_symbols {
            unsafe {
                *output.offset(i as isize) =
                    logsum - vp8l_fast_log2(*population_counts.offset(i as isize));
            }
        }
    }
}

#[must_use]
fn cost_model_build(
    m: *mut CostModel,
    xsize: c_int,
    cache_bits: c_int,
    refs: *const VP8LBackwardRefs,
) -> bool {
    let mut ok = false;
    let histo = unsafe { vp8l_allocate_histogram(cache_bits) };
    if histo.is_null() {
        return goto_error(histo, ok);
    }

    // The following code is similar to vp8l_histogram_create but converts the
    // distance to plane code.
    unsafe {
        vp8l_histogram_init(histo, cache_bits, /* init_arrays= */ 1);
        vp8l_histogram_store_refs(refs, Some(vp8l_distance_to_plane_code), xsize, histo);

        convert_population_count_table_to_bit_estimates(
            vp8l_histogram_num_codes((*histo).palette_code_bits),
            (*histo).literal,
            (*m).literal,
        );
        convert_population_count_table_to_bit_estimates(
            VALUES_IN_BYTE as c_int,
            (*histo).red.as_ptr(),
            (*m).red.as_mut_ptr(),
        );
        convert_population_count_table_to_bit_estimates(
            VALUES_IN_BYTE as c_int,
            (*histo).blue.as_ptr(),
            (*m).blue.as_mut_ptr(),
        );
        convert_population_count_table_to_bit_estimates(
            VALUES_IN_BYTE as c_int,
            (*histo).alpha.as_ptr(),
            (*m).alpha.as_mut_ptr(),
        );
        convert_population_count_table_to_bit_estimates(
            NUM_DISTANCE_CODES as c_int,
            (*histo).distance.as_ptr(),
            (*m).distance.as_mut_ptr(),
        );
    }
    ok = true;

    fn goto_error(histo: *mut VP8LHistogram, ok: bool) -> bool {
        unsafe {
            vp8l_free_histogram(histo);
        }
        ok
    }
    goto_error(histo, ok)
}

#[inline(always)]
fn get_literal_cost(m: &CostModel, v: u32) -> i64 {
    m.alpha[(v >> 24) as usize] as i64
        + m.red[((v >> 16) & 0xff) as usize] as i64
        + unsafe { *m.literal.offset(((v >> 8) & 0xff) as isize) as i64 }
        + m.blue[(v & 0xff) as usize] as i64
}

#[inline(always)]
fn get_cache_cost(m: &CostModel, idx: u32) -> i64 {
    let literal_idx = VALUES_IN_BYTE + NUM_LENGTH_CODES as usize + idx as usize;
    unsafe { *m.literal.add(literal_idx) as i64 }
}

#[inline(always)]
fn get_length_cost(m: &CostModel, length: u32) -> i64 {
    let mut code = 0;
    let mut extra_bits = 0;
    vp8l_prefix_encode_bits(length as c_int, &mut code, &mut extra_bits);
    unsafe {
        *m.literal.offset((VALUES_IN_BYTE as c_int + code) as isize) as i64
            + ((extra_bits as i64) << LOG_2_PRECISION_BITS)
    }
}

#[inline(always)]
fn get_distance_cost(m: &CostModel, distance: u32) -> i64 {
    let mut code = 0;
    let mut extra_bits = 0;
    vp8l_prefix_encode_bits(distance as c_int, &mut code, &mut extra_bits);
    m.distance[code as usize] as i64 + ((extra_bits as i64) << LOG_2_PRECISION_BITS)
}

#[inline(always)]
unsafe fn add_single_literal_with_cost_model(
    argb: *const u32,
    hashers: *mut VP8LColorCache,
    cost_model: *const CostModel,
    idx: c_int,
    use_color_cache: bool,
    prev_cost: i64,
    cost: *mut i64,
    dist_array: *mut u16,
) {
    unsafe {
        let mut cost_val = prev_cost;
        let color = *argb.offset(idx as isize);
        let ix = if use_color_cache { vp8l_color_cache_contains(&*hashers, color) } else { -1 };
        if ix >= 0 {
            // use_color_cache is true and hashers contains color
            cost_val += div_round(get_cache_cost(&*cost_model, ix as u32) * 68, 100);
        } else {
            if use_color_cache {
                vp8l_color_cache_insert(&mut *hashers, color);
            }
            cost_val += div_round(get_literal_cost(&*cost_model, color) * 82, 100);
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
#[repr(C)]
#[derive(Default)]
pub struct CostInterval {
    pub cost: i64,
    pub start: c_int,
    pub end: c_int,
    pub index: c_int,
    pub previous: *mut CostInterval,
    pub next: *mut CostInterval,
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
const COST_MANAGER_MAX_FREE_LIST: usize = 10;

#[repr(C)]
pub struct CostManager {
    pub head: *mut CostInterval,
    /// The number of stored intervals.
    pub count: c_int,
    pub cache_intervals: *mut CostCacheInterval,
    pub cache_intervals_size: size_t,
    /// Contains the GetLengthCost(cost_model, k).
    pub cost_cache: [i64; MAX_LENGTH],
    pub costs: *mut i64,
    pub dist_array: *mut u16,
    /// Most of the time, we only need few intervals -> use a free-list, to avoid
    /// fragmentation with small allocs in most common cases.
    pub intervals: [CostInterval; COST_MANAGER_MAX_FREE_LIST],
    pub free_intervals: *mut CostInterval,
    /// These are regularly malloc'd remains. This list can't grow larger than than
    /// size COST_CACHE_INTERVAL_SIZE_MAX - COST_MANAGER_MAX_FREE_LIST, note.
    pub recycled_intervals: *mut CostInterval,
}

impl Default for CostManager {
    fn default() -> Self {
        Self {
            head: ptr::null_mut(),
            count: 0,
            cache_intervals: ptr::null_mut(),
            cache_intervals_size: 0,
            cost_cache: [0; MAX_LENGTH],
            costs: ptr::null_mut(),
            dist_array: ptr::null_mut(),
            intervals: Default::default(),
            free_intervals: ptr::null_mut(),
            recycled_intervals: ptr::null_mut(),
        }
    }
}

fn cost_interval_add_to_free_list(manager: &mut CostManager, interval: &mut CostInterval) {
    interval.next = manager.free_intervals;
    manager.free_intervals = interval;
}

fn cost_interval_is_in_free_list(manager: &CostManager, interval: *const CostInterval) -> bool {
    interval >= manager.intervals.as_ptr()
        && interval <= unsafe { manager.intervals.as_ptr().add(COST_MANAGER_MAX_FREE_LIST - 1) }
}

fn cost_manager_init_free_list(manager: &mut CostManager) {
    manager.free_intervals = ptr::null_mut();
    for i in 0..COST_MANAGER_MAX_FREE_LIST {
        let interval = unsafe { &mut *manager.intervals.as_mut_ptr().add(i) };
        cost_interval_add_to_free_list(manager, interval);
    }
}

fn delete_interval_list(manager: &mut CostManager, mut interval: *mut CostInterval) {
    while !interval.is_null() {
        let next = unsafe { (*interval).next };
        if !cost_interval_is_in_free_list(manager, interval) {
            webp_safe_free(interval.cast());
        } // else: do nothing
        interval = next;
    }
}

fn cost_manager_clear(manager: *mut CostManager) {
    if manager.is_null() {
        return;
    }
    let manager = unsafe { &mut *manager };

    webp_safe_free(manager.costs.cast());
    webp_safe_free(manager.cache_intervals.cast());

    // Clear the interval lists.
    delete_interval_list(manager, manager.head);
    manager.head = ptr::null_mut();
    delete_interval_list(manager, manager.recycled_intervals);
    manager.recycled_intervals = ptr::null_mut();

    // Reset pointers, 'count' and 'cache_intervals_size'.
    *manager = CostManager::default();
    cost_manager_init_free_list(manager);
}

#[must_use]
unsafe fn cost_manager_init(
    manager: &mut CostManager,
    dist_array: *mut u16,
    pix_count: c_int,
    cost_model: &CostModel,
) -> bool {
    unsafe {
        let cost_cache_size = (pix_count as usize).min(MAX_LENGTH);

        manager.costs = ptr::null_mut();
        manager.cache_intervals = ptr::null_mut();
        manager.head = ptr::null_mut();
        manager.recycled_intervals = ptr::null_mut();
        manager.count = 0;
        manager.dist_array = dist_array;
        cost_manager_init_free_list(manager);

        // Fill in the 'cost_cache'.
        // Has to be done in two passes due to a GCC bug on i686
        // related to https://gcc.gnu.org/bugzilla/show_bug.cgi?id=323
        for i in 0..cost_cache_size {
            manager.cost_cache[i] = get_length_cost(&*cost_model, i as u32);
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
        manager.cache_intervals =
            webp_safe_malloc(manager.cache_intervals_size as u64, size_of::<CostCacheInterval>())
                as *mut CostCacheInterval;
        if manager.cache_intervals.is_null() {
            cost_manager_clear(manager);
            return false;
        }

        // Fill in the 'cache_intervals'.
        {
            let mut cur = manager.cache_intervals;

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
                cur.offset_from(manager.cache_intervals) as usize + 1
                    == manager.cache_intervals_size
            );
        }

        manager.costs = webp_safe_malloc(pix_count as u64, size_of::<i64>()) as *mut i64;
        if manager.costs.is_null() {
            cost_manager_clear(manager);
            return false;
        }
        // Set the initial 'costs' to INT64_MAX for every pixel as we will keep the
        // minimum.
        for i in 0..pix_count {
            *manager.costs.offset(i as isize) = i64::MAX;
        }

        true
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
fn connect_intervals(manager: &mut CostManager, prev: *mut CostInterval, next: *mut CostInterval) {
    if !prev.is_null() {
        unsafe {
            (*prev).next = next;
        }
    } else {
        manager.head = next;
    }

    if !next.is_null() {
        unsafe {
            (*next).previous = prev;
        }
    }
}

/// Pop an interval in the manager.
#[inline(always)]
fn pop_interval(manager: &mut CostManager, interval: *mut CostInterval) {
    if interval.is_null() {
        return;
    }
    let interval = unsafe { &mut *interval };

    connect_intervals(manager, interval.previous, interval.next);
    if cost_interval_is_in_free_list(manager, interval) {
        cost_interval_add_to_free_list(manager, interval);
    } else {
        // recycle regularly malloc'd intervals too
        interval.next = manager.recycled_intervals;
        manager.recycled_intervals = interval;
    }
    manager.count -= 1;
    debug_assert!(manager.count >= 0);
}

/// Update the cost at index i by going over all the stored intervals that
/// overlap with i.
/// If 'do_clean_intervals' is set to something different than 0, intervals that
/// end before 'i' will be popped.
#[inline(always)]
fn update_cost_at_index(manager: &mut CostManager, i: c_int, do_clean_intervals: bool) {
    let mut current = manager.head;

    while !current.is_null() && unsafe { (*current).start } <= i {
        let next = unsafe { (*current).next };
        if unsafe { (*current).end } <= i {
            if do_clean_intervals {
                // We have an outdated interval, remove it.
                pop_interval(manager, current);
            }
        } else {
            update_cost(manager, i, unsafe { (*current).index }, unsafe { (*current).cost });
        }
        current = next;
    }
}

/// Given a current orphan interval and its previous interval, before
/// it was orphaned (which can be NULL), set it at the right place in the list
/// of intervals using the 'start' ordering and the previous interval as a hint.
#[inline(always)]
unsafe fn position_orphan_interval(
    manager: &mut CostManager,
    current: *mut CostInterval,
    mut previous: *mut CostInterval,
) {
    unsafe {
        debug_assert!(!current.is_null());

        if previous.is_null() {
            previous = manager.head;
        }
        while !previous.is_null() && (*current).start < (*previous).start {
            previous = (*previous).previous;
        }
        while !previous.is_null()
            && !(*previous).next.is_null()
            && (*(*previous).next).start < (*current).start
        {
            previous = (*previous).next;
        }

        if !previous.is_null() {
            connect_intervals(manager, current, (*previous).next);
        } else {
            connect_intervals(manager, current, manager.head);
        }
        connect_intervals(manager, previous, current);
    }
}

/// Insert an interval in the list contained in the manager by starting at
/// 'interval_in' as a hint. The intervals are sorted by 'start' value.
#[inline(always)]
unsafe fn insert_interval(
    manager: &mut CostManager,
    interval_in: *mut CostInterval,
    cost: i64,
    position: c_int,
    start: c_int,
    end: c_int,
) {
    unsafe {
        if start >= end {
            return;
        }
        if manager.count >= COST_CACHE_INTERVAL_SIZE_MAX as c_int {
            // Serialize the interval if we cannot store it.
            update_cost_per_interval(manager, start, end, position, cost);
            return;
        }
        let interval_new = if !manager.free_intervals.is_null() {
            let iv = manager.free_intervals;
            manager.free_intervals = (*iv).next;
            iv
        } else if !manager.recycled_intervals.is_null() {
            let iv = manager.recycled_intervals;
            manager.recycled_intervals = (*iv).next;
            iv
        } else {
            // malloc for good
            let iv = webp_safe_malloc(1, size_of::<CostInterval>() as size_t) as *mut CostInterval;
            if iv.is_null() {
                // Write down the interval if we cannot create it.
                update_cost_per_interval(&mut *manager, start, end, position, cost);
                return;
            }
            iv
        };

        (*interval_new).cost = cost;
        (*interval_new).index = position;
        (*interval_new).start = start;
        (*interval_new).end = end;
        position_orphan_interval(manager, interval_new, interval_in);

        manager.count += 1;
    }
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

            while !interval.is_null() && (*interval).start < end {
                let mut interval_next = (*interval).next;

                // Make sure we have some overlap
                if start >= (*interval).end {
                    interval = interval_next;
                    continue;
                }

                if cost >= (*interval).cost {
                    // When intervals are represented, the lower, the better.
                    // [**********************************************************[
                    // start                                                    end
                    //                   [----------------------------------[
                    //                   interval->start        interval->end
                    // If we are worse than what we already have, add whatever we have so
                    // far up to interval.
                    let start_new = (*interval).end;
                    insert_interval(manager, interval, cost, position, start, (*interval).start);
                    start = start_new;
                    if start >= end {
                        interval = interval_next;
                        break;
                    }
                    interval = interval_next;
                    continue;
                }

                if start <= (*interval).start {
                    if (*interval).end <= end {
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
                        (*interval).start = end;
                        interval = interval_next;
                        break;
                    }
                } else {
                    if end < (*interval).end {
                        // [--------------------------------------------------------------[
                        // interval->start                                    interval->end
                        //                     [*****************************[
                        //                     start                       end
                        // We have to split the old interval as it fully contains the new one.
                        let end_original = (*interval).end;
                        (*interval).end = start;
                        insert_interval(
                            &mut *manager,
                            interval,
                            (*interval).cost,
                            (*interval).index,
                            end,
                            end_original,
                        );
                        interval = (*interval).next;
                        break;
                    } else {
                        // [------------------------------------[
                        // interval->start          interval->end
                        //                     [*****************************[
                        //                     start                       end
                        (*interval).end = start;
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
    argb: *const u32,
    cache_bits: c_int,
    hash_chain: *const VP8LHashChain,
    refs: *const VP8LBackwardRefs,
    dist_array: *mut u16,
) -> bool {
    unsafe {
        let mut ok = false;
        let mut cc_init = 0;
        let pix_count = xsize * ysize;
        let use_color_cache = cache_bits > 0;
        let literal_array_size = size_of::<u32>() * vp8l_histogram_num_codes(cache_bits) as usize;
        let cost_model_size = size_of::<CostModel>() + literal_array_size;
        let cost_model = webp_safe_calloc(1, cost_model_size) as *mut CostModel;
        let mut hashers: VP8LColorCache = mem::zeroed();
        let cost_manager = webp_safe_calloc(1, size_of::<CostManager>()) as *mut CostManager;
        let mut offset_prev = -1;
        let mut len_prev = -1;
        let mut offset_cost = -1;
        let mut first_offset_is_constant = -1; // initialized with 'impossible' value
        let mut reach = 0;

        if cost_model.is_null() || cost_manager.is_null() {
            return goto_error(cost_model, cost_manager, hashers, cc_init, ok);
        }

        (*cost_model).literal = (cost_model.add(1)) as *mut u32;
        if use_color_cache {
            cc_init = vp8l_color_cache_init(&mut hashers, cache_bits);
            if cc_init == 0 {
                return goto_error(cost_model, cost_manager, hashers, cc_init, ok);
            }
        }

        if !cost_model_build(cost_model, xsize, cache_bits, refs) {
            return goto_error(cost_model, cost_manager, hashers, cc_init, ok);
        }

        if !cost_manager_init(&mut *cost_manager, dist_array, pix_count, &mut *cost_model) {
            return goto_error(cost_model, cost_manager, hashers, cc_init, ok);
        }

        // We loop one pixel at a time, but store all currently best points to
        // non-processed locations from this point.
        *dist_array.offset(0) = 0;
        // Add first pixel as literal.
        add_single_literal_with_cost_model(
            argb,
            &mut hashers,
            cost_model,
            0,
            use_color_cache,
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
                argb,
                &mut hashers,
                cost_model,
                i,
                use_color_cache,
                prev_cost,
                (*cost_manager).costs,
                dist_array,
            );

            // If we are dealing with a non-literal.
            if len >= 2 {
                if offset != offset_prev {
                    let code = vp8l_distance_to_plane_code(xsize, offset);
                    offset_cost = get_distance_cost(&*cost_model, code as u32);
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

                        push_interval(
                            &mut *cost_manager,
                            *(*cost_manager).costs.offset((j - 1) as isize) + offset_cost,
                            j,
                            len_j,
                        );
                        reach = j + len_j - 1;
                    }
                }
            }

            update_cost_at_index(&mut *cost_manager, i, true);
            offset_prev = offset;
            len_prev = len;
        }

        ok = (*refs).error == 0;
        fn goto_error(
            cost_model: *mut CostModel,
            cost_manager: *mut CostManager,
            mut hashers: VP8LColorCache,
            cc_init: c_int,
            ok: bool,
        ) -> bool {
            if cc_init != 0 {
                unsafe {
                    vp8l_color_cache_clear(&mut hashers);
                }
            }
            cost_manager_clear(cost_manager);
            webp_safe_free(cost_model.cast());
            webp_safe_free(cost_manager.cast());
            ok
        }

        goto_error(cost_model, cost_manager, hashers, cc_init, ok)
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
    argb: *const u32,
    cache_bits: c_int,
    chosen_path: *const u16,
    chosen_path_size: c_int,
    hash_chain: *const VP8LHashChain,
    refs: *mut VP8LBackwardRefs,
) -> bool {
    unsafe {
        let use_color_cache = cache_bits > 0;
        let mut i = 0;
        let mut ok = false;
        let mut cc_init = 0;
        let mut hashers: VP8LColorCache = mem::zeroed();

        if use_color_cache {
            cc_init = vp8l_color_cache_init(&mut hashers, cache_bits);
            if cc_init == 0 {
                return goto_error(cc_init, ok, hashers);
            }
        }

        vp8l_clear_backward_refs(refs);
        for ix in 0..chosen_path_size {
            let len = *chosen_path.offset(ix as isize) as c_int;
            if len != 1 {
                let offset = vp8l_hash_chain_find_offset(hash_chain, i);
                vp8l_backward_refs_cursor_add(
                    refs,
                    pix_or_copy_create_copy(offset as u32, len as u16),
                );
                if use_color_cache {
                    for k in 0..len {
                        vp8l_color_cache_insert(&mut hashers, *argb.offset((i + k) as isize));
                    }
                }
                i += len;
            } else {
                let idx = if use_color_cache {
                    vp8l_color_cache_contains(&hashers, *argb.offset(i as isize))
                } else {
                    -1
                };
                let v = if idx >= 0 {
                    // use_color_cache is true and hashers contains argb[i]
                    // push pixel as a color cache index
                    pix_or_copy_create_cache_idx(idx)
                } else {
                    if use_color_cache {
                        vp8l_color_cache_insert(&mut hashers, *argb.offset(i as isize));
                    }
                    pix_or_copy_create_literal(*argb.offset(i as isize))
                };
                vp8l_backward_refs_cursor_add(refs, v);
                i += 1;
            }
        }
        ok = (*refs).error == 0;
        fn goto_error(cc_init: c_int, ok: bool, mut hashers: VP8LColorCache) -> bool {
            if cc_init != 0 {
                unsafe {
                    vp8l_color_cache_clear(&mut hashers);
                }
            }
            ok
        }
        goto_error(cc_init, ok, hashers)
    }
}

/// Returns 1 on success.
///
/// # Safety
///
/// - `argb` must point to at least `xsize * ysize` readable `u32` pixels.
/// - `hash_chain`, `refs_src`, and `refs_dst` must be valid, properly aligned, non-null pointers to
///   initialized structures (with `refs_dst` writable and not aliasing `refs_src`).
/// - `cache_bits` must be a valid color cache bit count (`0..=MAX_CACHE_BITS`).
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
            chosen_path.as_ptr(),
            chosen_path.len() as c_int,
            hash_chain,
            refs_dst,
        )
    };
    if !ok {
        return 0;
    }
    1
}
