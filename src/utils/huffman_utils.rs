// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------

//! Utilities for building and looking up Huffman trees.

use crate::utils::{try_vec_filled, WebPSafeFree, WebPSafeMalloc};
use crate::webp::format_constants::{
    HUFFMAN_CODES_PER_META_CODE, MAX_ALLOWED_CODE_LENGTH, MAX_CACHE_BITS, NUM_LENGTH_CODES,
    NUM_LITERAL_CODES,
};
use libc::{c_int, c_void};
use std::mem::{self, MaybeUninit};
use std::ptr;
use std::slice;

/// Huffman data read via DecodeImageStream is represented in two (red and green)
/// bytes.
const MAX_HTREE_GROUPS: c_int = 0x10000;

pub const HUFFMAN_TABLE_BITS: u32 = 8;
pub const HUFFMAN_TABLE_MASK: u32 = (1 << HUFFMAN_TABLE_BITS) - 1;

pub const LENGTHS_TABLE_BITS: u32 = 7;
pub const LENGTHS_TABLE_MASK: u32 = (1 << LENGTHS_TABLE_BITS) - 1;

pub const HUFFMAN_PACKED_BITS: usize = 6;
pub const HUFFMAN_PACKED_TABLE_SIZE: usize = 1 << HUFFMAN_PACKED_BITS;

/// Huffman lookup table entry
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HuffmanCode {
    /// number of bits used for this symbol
    pub bits: u8,
    /// symbol value or table offset
    pub value: u16,
}

/// long version for holding 32b values
#[repr(C)]
#[derive(Debug, Clone)]
pub struct HuffmanCode32 {
    /// number of bits used for this symbol,
    /// or an impossible value if not a literal code.
    pub bits: c_int,
    /// 32b packed ARGB value if literal,
    /// or non-literal symbol otherwise
    pub value: u32,
}

/// Contiguous memory segment of HuffmanCodes.
#[repr(C)]
#[derive(Debug, Clone, Default)]
pub struct HuffmanTableSegment {
    pub start: *mut HuffmanCode,
    /// Pointer to where we are writing into the segment. Starts at 'start' and
    /// cannot go beyond 'start' + 'size'.
    pub curr_table: *mut HuffmanCode,
    /// Pointer to the next segment in the chain.
    pub next: *mut HuffmanTableSegment,
    pub size: c_int,
}

/// Chained memory segments of HuffmanCodes.
#[repr(C)]
#[derive(Debug, Clone, Default)]
pub struct HuffmanTables {
    pub root: HuffmanTableSegment,
    /// Currently processed segment. At first, this is 'root'.
    pub curr_segment: *mut HuffmanTableSegment,
}

/// Huffman table group.
/// Includes special handling for the following cases:
///  - is_trivial_literal: one common literal base for RED/BLUE/ALPHA (not GREEN)
///  - is_trivial_code: only 1 code (no bit is read from bitstream)
///  - packed_table != NULL: few enough literal symbols, so all the bit codes can fit into a small
///    look-up table packed_table[]
/// The common literal base, if applicable, is stored in 'literal_arb'.
#[repr(C)]
#[derive(Debug, Clone)]
pub struct HTreeGroup {
    pub htrees: [*mut HuffmanCode; HUFFMAN_CODES_PER_META_CODE],
    /// True, if huffman trees for Red, Blue & Alpha
    /// Symbols are trivial (have a single code).
    pub is_trivial_literal: c_int,
    /// If is_trivial_literal is true, this is the
    /// ARGB value of the pixel, with Green channel
    /// being set to zero. Otherwise, if is_trivial_alpha
    /// is true, holds only the Alpha value.
    pub literal_arb: u32,
    /// true if is_trivial_literal with only one code
    pub is_trivial_code: c_int,
    /// true if huffman tree for Alpha is trivial
    pub is_trivial_alpha: c_int,
    /// table mapping input bits to a packed values, or escape case to literal code
    pub packed_table: *mut HuffmanCode32,
}

/// Creates the instance of HTreeGroup with specified number of tree-groups.
#[must_use]
pub fn vp8l_htree_groups_new(num_htree_groups: c_int) -> *mut HTreeGroup {
    debug_assert!(num_htree_groups <= MAX_HTREE_GROUPS);
    let htree_groups =
        WebPSafeMalloc(num_htree_groups as u64, mem::size_of::<HTreeGroup>()) as *mut HTreeGroup;

    htree_groups
}

/// Releases the memory allocated for HTreeGroup.
#[unsafe(export_name = prefix!(VP8LHtreeGroupsFree))]
pub extern "C" fn vp8l_htree_groups_free(htree_groups: *mut HTreeGroup) {
    if !htree_groups.is_null() {
        WebPSafeFree(htree_groups as _);
    }
}

/// Returns reverse(reverse(key, len) + 1, len), where reverse(key, len) is the
/// bit-wise reversal of the len least significant bits of key.
#[inline(always)]
fn get_next_key(key: u32, len: c_int) -> u32 {
    let mut step: u32 = 1 << (len - 1);
    while (step & key) != 0 {
        step >>= 1;
    }
    if step > 0 {
        (key & (step - 1)) + step
    } else {
        key
    }
}

/// Stores code in table[0], table[step], table[2*step], ..., table[end-step].
/// Assumes that end is an integer multiple of step.
#[inline(always)]
fn replicate_value(
    table: &mut [MaybeUninit<HuffmanCode>],
    step: c_int,
    mut end: c_int,
    code: HuffmanCode,
) {
    debug_assert!(end % step == 0);
    loop {
        end -= step;
        table[end as usize].write(code);
        if end <= 0 {
            break;
        }
    }
}

/// Returns the table width of the next 2nd level table. count is the histogram
/// of bit lengths for the remaining symbols, len is the code length of the next
/// processed symbol
#[inline(always)]
fn next_table_bit_size(
    count: &[c_int; MAX_ALLOWED_CODE_LENGTH + 1],
    mut len: c_int,
    root_bits: c_int,
) -> c_int {
    let mut left = 1 << (len - root_bits);
    while len < MAX_ALLOWED_CODE_LENGTH as c_int {
        left -= count[len as usize];
        if left <= 0 {
            break;
        }
        len += 1;
        left <<= 1;
    }
    len - root_bits
}

/// sorted[code_lengths_size] is a pre-allocated array for sorting symbols
/// by code length.
///
/// # Safety
/// - `1 <= root_bits <= MAX_ALLOWED_CODE_LENGTH as c_int` and `code_lengths_size > 0`.
/// - `code_lengths` is non-null, aligned, and valid for reads of `code_lengths_size` initialized
///   `c_int` values within a single live allocation.
/// - `root_table` and `sorted` are either both null or both non-null and aligned; when non-null,
///   `sorted` is valid for reads and writes of `code_lengths_size` `u16` elements and `root_table`
///   is exclusively accessible and valid for reads and writes of the full table size (at most
///   `isize::MAX` bytes) within a single live allocation.
pub unsafe fn build_huffman_table(
    root_table: *mut HuffmanCode,
    root_bits: c_int,
    code_lengths: *const c_int,
    code_lengths_size: c_int,
    sorted: *mut u16,
) -> c_int {
    let mut table = root_table; // next available space in table
    let mut total_size: c_int = 1 << root_bits; // total size root table + 2nd level table

    // number of codes of each length:
    let mut count: [c_int; MAX_ALLOWED_CODE_LENGTH + 1] = [0; MAX_ALLOWED_CODE_LENGTH + 1];
    // offsets in sorted table for each length:
    let mut offset: [c_int; MAX_ALLOWED_CODE_LENGTH + 1] = [0; MAX_ALLOWED_CODE_LENGTH + 1];

    debug_assert!(code_lengths_size > 0);
    debug_assert!(!code_lengths.is_null());
    debug_assert!(
        (!root_table.is_null() && !sorted.is_null()) || (root_table.is_null() && sorted.is_null())
    );
    debug_assert!(root_bits > 0);
    debug_assert!(root_bits <= MAX_ALLOWED_CODE_LENGTH as c_int);

    // Build histogram of code lengths.
    for symbol in 0..(code_lengths_size as usize) {
        let length = unsafe { *code_lengths.add(symbol) };
        if length > MAX_ALLOWED_CODE_LENGTH as c_int {
            return 0;
        }
        count[length as usize] += 1;
    }

    // Error, all code lengths are zeros.
    if count[0] == code_lengths_size {
        return 0;
    }

    // Generate offsets into sorted symbol table by code length.
    offset[1] = 0;
    for len in 1..(MAX_ALLOWED_CODE_LENGTH as usize) {
        // len: current code length
        if count[len] > (1 << len) {
            return 0;
        }
        offset[len + 1] = offset[len] + count[len];
    }

    // Sort symbols by length, by symbol order within each length.
    for symbol in 0..(code_lengths_size as usize) {
        let symbol_code_length = unsafe { *code_lengths.add(symbol) };
        if symbol_code_length > 0 {
            let offset_idx = symbol_code_length as usize;
            if !sorted.is_null() {
                debug_assert!(offset[offset_idx] < code_lengths_size);
                // The following check is not redundant with the assert. It prevents a
                // potential buffer overflow that the optimizer might not be able to
                // rule out on its own.
                if offset[offset_idx] >= code_lengths_size {
                    return 0;
                }
                unsafe {
                    *sorted.add(offset[offset_idx] as usize) =
                        u16::try_from(symbol).unwrap_or_else(|_| panic!("Impossible: {symbol} exceeds u16::MAX. code_lengths_size should be <= MAX_CODE_LENGTHS_SIZE (2328)."));
                }
            }
            offset[offset_idx] += 1;
        }
    }

    // Special case code with only one value.
    if offset[MAX_ALLOWED_CODE_LENGTH] == 1 {
        if !sorted.is_null() {
            let code = HuffmanCode { bits: 0, value: unsafe { *sorted } };
            // SAFETY: `!sorted.is_null()` implies `table` (`root_table`) is non-null and aligned
            // per `# Safety`, exclusively valid for reads/writes of `total_size` slots (<=
            // `isize::MAX` bytes) in one live allocation; `MaybeUninit` needs no initialization.
            let dst = unsafe {
                slice::from_raw_parts_mut(
                    table.cast::<MaybeUninit<HuffmanCode>>(),
                    total_size as usize,
                )
            };
            replicate_value(dst, /* step= */ 1, total_size, code);
        }
        return total_size;
    }

    {
        let mut low: u32 = 0xffffffff; // low bits for current root entry
        let mask: u32 = total_size as u32 - 1; // mask for low bits
        let mut key: u32 = 0; // reversed prefix code
        let mut num_nodes: c_int = 1; // number of Huffman tree nodes
        let mut num_open: c_int = 1; // number of open branches in current tree level
        let mut table_bits: c_int = root_bits; // key length of current table
        let mut table_size: c_int = 1 << table_bits; // size of current table
        let mut symbol: c_int = 0;

        // Fill in root table.
        let mut step: c_int = 1;
        for len in 1..=(root_bits) {
            step <<= 1;
            num_open <<= 1;
            num_nodes += num_open;
            num_open -= count[len as usize];
            if num_open < 0 {
                return 0;
            }
            if root_table.is_null() {
                continue;
            }
            let current_len_count = &mut count[len as usize];
            while *current_len_count > 0 {
                let code = HuffmanCode {
                    bits: u8::try_from(len).expect("Impossible: len should be <= MAX_ALLOWED_CODE_LENGTH (15), so it must fit in u8."),
                    value: unsafe { *sorted.add(symbol as usize) },
                };
                symbol += 1;
                // SAFETY: `table` (`root_table`) is non-null and aligned per `# Safety`, with
                // `key < step <= table_size`, so `table.add(key)` and the remaining
                // `table_size - key` slots stay in one live exclusively-owned read/write
                // allocation (<= `isize::MAX` bytes); `MaybeUninit` needs no initialization.
                let dst = unsafe {
                    slice::from_raw_parts_mut(
                        table.add(key as usize).cast::<MaybeUninit<HuffmanCode>>(),
                        (table_size as usize) - (key as usize),
                    )
                };
                replicate_value(dst, step, table_size, code);
                key = get_next_key(key, len);
                *current_len_count -= 1;
            }
        }

        // Fill in 2nd level tables and add pointers to root table.
        step = 1;
        for len in (root_bits + 1)..=(MAX_ALLOWED_CODE_LENGTH as c_int) {
            step <<= 1;
            num_open <<= 1;
            num_nodes += num_open;
            num_open -= count[len as usize];
            if num_open < 0 {
                return 0;
            }
            while count[len as usize] > 0 {
                if (key & mask) != low {
                    if !root_table.is_null() {
                        table = unsafe { table.add(table_size as usize) }
                    }
                    table_bits = next_table_bit_size(&count, len, root_bits);
                    table_size = 1 << table_bits;
                    total_size += table_size;
                    low = key & mask;
                    if !root_table.is_null() {
                        unsafe {
                            let root_entry = root_table.add(low as usize);
                            (*root_entry).bits = (table_bits + root_bits) as u8;
                            let offset = table.offset_from(root_table) as isize - low as isize;
                            (*root_entry).value = u16::try_from(offset).unwrap_or_else(|_| {
                                panic!(
                                    "Huffman table offset calculation overflowed: offset: ({offset}) does not fit in u16. \
                                    This offset represents the distance from a root table entry to a sub-table. \
                                    It must be positive because sub-tables are allocated after the root table. \
                                    Components: table.offset_from(root_table): {}, low: {low}. \
                                    Table structure: table_bits: {table_bits} (current sub-table), root_bits: {root_bits} (root table)",
                                    table.offset_from(root_table)
                                )
                            });
                        }
                    }
                }
                if !root_table.is_null() {
                    let code = HuffmanCode {
                        bits: (len - root_bits) as u8,
                        value: unsafe { *sorted.add(symbol as usize) },
                    };
                    symbol += 1;
                    let sub_key = (key >> root_bits) as usize;
                    // SAFETY: `table` points to a non-null, aligned `table_size`-slot subtable
                    // within `root_table`'s single live exclusive read/write allocation (<=
                    // `isize::MAX` bytes), and `sub_key < step <= table_size`, so `table.add` and
                    // the slice stay in bounds; `MaybeUninit` needs no initialization.
                    let dst = unsafe {
                        slice::from_raw_parts_mut(
                            table.add(sub_key).cast::<MaybeUninit<HuffmanCode>>(),
                            (table_size as usize) - sub_key,
                        )
                    };
                    replicate_value(dst, step, table_size, code);
                }
                key = get_next_key(key, len);
                count[len as usize] -= 1;
            }
        }

        // Check if tree is full.
        if num_nodes != 2 * offset[MAX_ALLOWED_CODE_LENGTH] - 1 {
            return 0;
        }
    }
    total_size
}

/// Maximum code_lengths_size is 2328 (reached for 11-bit color_cache_bits).
/// More commonly, the value is around ~280.
const MAX_CODE_LENGTHS_SIZE: c_int =
    (1 << MAX_CACHE_BITS) + NUM_LITERAL_CODES as c_int + NUM_LENGTH_CODES;
/// Cut-off value for switching between heap and stack allocation.
const SORTED_SIZE_CUTOFF: usize = 512;

/// Ensures 'huffman_tables->curr_segment' has at least 'size' contiguous
/// HuffmanCodes available, allocating a new segment if needed. Returns 0 on
/// memory allocation error, 1 otherwise.
///
/// # Safety
/// `huffman_tables` must be a valid, non-null pointer to a `HuffmanTables` initialized
/// by `vp8l_huffman_tables_allocate` (so `curr_segment` is non-null and its
/// `start`/`size`/`curr_table` describe a live allocation), and `size` must be
/// non-negative.
#[must_use]
pub unsafe fn vp8l_huffman_tables_ensure_capacity(
    size: c_int,
    huffman_tables: *mut HuffmanTables,
) -> c_int {
    unsafe {
        let current_segment = (*huffman_tables).curr_segment;
        if (*current_segment).curr_table.wrapping_add(size as usize)
            > (*current_segment).start.wrapping_add((*current_segment).size as usize)
        {
            // If 'huffman_tables' does not have enough memory, allocate a new segment.
            // The available part of huffman_tables->curr_segment is left unused because
            // we need a contiguous buffer.
            let segment_size = (*current_segment).size;
            let next = WebPSafeMalloc(1, mem::size_of::<HuffmanTableSegment>())
                as *mut HuffmanTableSegment;
            if next.is_null() {
                return 0;
            }
            // Fill the new segment.
            // We need at least 'size' but if that value is small, it is better to
            // allocate a big chunk to prevent more allocations later. 'segment_size' is
            // therefore chosen (any other arbitrary value could be chosen).
            (*next).size = if size > segment_size { size } else { segment_size };
            (*next).start = WebPSafeMalloc((*next).size as u64, mem::size_of::<HuffmanCode>())
                as *mut HuffmanCode;
            if (*next).start.is_null() {
                WebPSafeFree(next as *mut c_void);
                return 0;
            }
            (*next).curr_table = (*next).start;
            (*next).next = ptr::null_mut();
            // Point to the new segment.
            (*current_segment).next = next;
            (*huffman_tables).curr_segment = next;
        }
    }
    1
}

/// Builds Huffman lookup table assuming code lengths are in symbol order.
/// The 'code_lengths' is pre-allocated temporary memory buffer used for creating
/// the huffman table.
/// Returns the built table size, 0 for an invalid tree, or a negative value
/// in case of memory error.
///
/// # Safety
/// - `1 <= root_bits <= MAX_ALLOWED_CODE_LENGTH as c_int` and
///   `0 < code_lengths_size <= MAX_CODE_LENGTHS_SIZE`.
/// - `code_lengths` is non-null, aligned, and valid for reads of `code_lengths_size` initialized
///   `c_int` values within a single live allocation.
/// - `root_table` is either null or a valid, exclusively accessible pointer to a
///   `HuffmanTables` initialized by `vp8l_huffman_tables_allocate` (so `curr_segment` is
///   non-null and its `start`/`size`/`curr_table` describe a live allocation).
#[must_use]
pub unsafe fn vp8l_build_huffman_table(
    root_table: *mut HuffmanTables,
    root_bits: c_int,
    code_lengths: *const c_int,
    code_lengths_size: c_int,
) -> c_int {
    // SAFETY: By `# Safety`, `code_lengths`, `code_lengths_size`, and `root_bits` are valid;
    // both `root_table` and `sorted` are null for this size-computation pass.
    let total_size = unsafe {
        build_huffman_table(
            /* root_table= */ ptr::null_mut(),
            root_bits,
            code_lengths,
            code_lengths_size,
            /* sorted= */ ptr::null_mut(),
        )
    };

    debug_assert!(code_lengths_size <= MAX_CODE_LENGTHS_SIZE);
    if total_size == 0 || root_table.is_null() {
        return total_size;
    }

    if unsafe { vp8l_huffman_tables_ensure_capacity(total_size, root_table) } == 0 {
        return -1;
    }

    if code_lengths_size as usize <= SORTED_SIZE_CUTOFF {
        // use local stack-allocated array.
        let mut sorted: [u16; SORTED_SIZE_CUTOFF] = [0; SORTED_SIZE_CUTOFF];
        // SAFETY: `vp8l_huffman_tables_ensure_capacity` ensured `total_size` contiguous slots at
        // `curr_table`, `sorted` has at least `code_lengths_size` elements, and `code_lengths` is
        // valid per caller contract.
        unsafe {
            build_huffman_table(
                /* root_table= */ (*(*root_table).curr_segment).curr_table,
                root_bits,
                code_lengths,
                code_lengths_size,
                sorted.as_mut_ptr(),
            );
        }
    } else {
        // rare case. Use heap allocation.
        let Some(mut sorted) = try_vec_filled(code_lengths_size as usize, 0) else {
            return -1;
        };
        // SAFETY: `vp8l_huffman_tables_ensure_capacity` ensured `total_size` contiguous slots at
        // `curr_table`, `sorted` has `code_lengths_size` elements, and `code_lengths` is valid.
        unsafe {
            build_huffman_table(
                /* root_table= */ (*(*root_table).curr_segment).curr_table,
                root_bits,
                code_lengths,
                code_lengths_size,
                sorted.as_mut_ptr(),
            );
        }
    }
    total_size
}

/// Allocates a HuffmanTables with 'size' contiguous HuffmanCodes. Returns 0 on
/// memory allocation error, 1 otherwise.
#[must_use]
pub fn vp8l_huffman_tables_allocate(size: c_int, huffman_tables: *mut HuffmanTables) -> c_int {
    unsafe {
        // Have 'segment' point to the first segment for now, 'root'.
        let root: *mut HuffmanTableSegment = &raw mut (*huffman_tables).root;
        (*huffman_tables).curr_segment = root;
        (*root).next = ptr::null_mut();
        // Allocate root.
        (*root).start = WebPSafeMalloc(size as u64, mem::size_of::<HuffmanCode>() as usize) as _;
        if (*root).start.is_null() {
            (*root).size = 0;
            return 0;
        }
        (*root).curr_table = (*root).start;
        (*root).size = size;
    }
    1
}

#[unsafe(export_name = prefix!(VP8LHuffmanTablesDeallocate))]
pub extern "C" fn vp8l_huffman_tables_deallocate(huffman_tables: *mut HuffmanTables) {
    if huffman_tables.is_null() {
        return;
    }
    // Free the root node.
    let mut current: *mut HuffmanTableSegment = unsafe { &raw mut (*huffman_tables).root };
    let next = unsafe { (*current).next };
    unsafe {
        WebPSafeFree((*current).start as _);
        (*current).start = ptr::null_mut();
        (*current).curr_table = ptr::null_mut();
        (*current).size = 0;
        (*current).next = ptr::null_mut();
        (*huffman_tables).curr_segment = ptr::null_mut();
    }
    current = next;
    // Free the following nodes.
    while !current.is_null() {
        let next = unsafe { (*current).next };
        unsafe {
            WebPSafeFree((*current).start as _);
        }
        WebPSafeFree(current as _);
        current = next;
    }
}

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::{
        build_huffman_table, vp8l_build_huffman_table, vp8l_htree_groups_free,
        vp8l_htree_groups_new, vp8l_huffman_tables_allocate, vp8l_huffman_tables_deallocate,
        vp8l_huffman_tables_ensure_capacity, HuffmanCode, HuffmanTables,
    };
    use googletest::prelude::*;
    use libc::c_int;
    use std::mem;

    #[gtest]
    fn test_htree_groups_new_free() -> Result<()> {
        let htree_groups = vp8l_htree_groups_new(/* num_htree_groups= */ 1);
        verify_false!(htree_groups.is_null())?;
        vp8l_htree_groups_free(htree_groups);
        Ok(())
    }

    #[gtest]
    fn test_huffman_tables_allocate_deallocate() -> Result<()> {
        let mut tables: HuffmanTables = unsafe { mem::zeroed() };
        let result = vp8l_huffman_tables_allocate(/* max_table_size= */ 1024, &mut tables);
        verify_that!(result, eq(1))?;
        verify_that!(tables.root.size, eq(1024))?;
        verify_that!(!tables.root.start.is_null(), eq(true))?;
        vp8l_huffman_tables_deallocate(&mut tables);
        verify_that!(tables.root.start.is_null(), eq(true))?;
        Ok(())
    }

    #[gtest]
    fn test_build_huffman_table_all_zeros() -> Result<()> {
        const LEN: usize = 10;
        let code_lengths: [c_int; LEN] = [0; LEN];
        let mut table: [HuffmanCode; 1 << 8] = unsafe { mem::zeroed() };
        let mut sorted: [u16; LEN] = [0; LEN];
        // SAFETY: Local stack arrays satisfy all `build_huffman_table` pointer and size contracts.
        let total_size = unsafe {
            build_huffman_table(
                table.as_mut_ptr(),
                /* root_table_bits= */ 8,
                code_lengths.as_ptr(),
                /* num_symbols= */ LEN as c_int,
                sorted.as_mut_ptr(),
            )
        };
        verify_that!(total_size, eq(0))?;
        Ok(())
    }

    #[gtest]
    fn test_build_huffman_table_simple() -> Result<()> {
        const LEN: usize = 2;
        const ROOT_BITS: c_int = 1;
        let code_lengths: [c_int; LEN] = [1, 1];
        let mut table: [HuffmanCode; 1 << ROOT_BITS] = unsafe { mem::zeroed() };
        let mut sorted: [u16; LEN] = [0; LEN];
        // SAFETY: Local stack arrays satisfy all `build_huffman_table` pointer and size contracts.
        let total_size = unsafe {
            build_huffman_table(
                table.as_mut_ptr(),
                ROOT_BITS,
                code_lengths.as_ptr(),
                /* num_symbols= */ LEN as c_int,
                sorted.as_mut_ptr(),
            )
        };
        verify_that!(total_size, eq(1 << ROOT_BITS))?;
        verify_that!(table[0].bits, eq(1))?;
        verify_that!(table[0].value, eq(0))?;
        verify_that!(table[1].bits, eq(1))?;
        verify_that!(table[1].value, eq(1))?;
        Ok(())
    }

    #[gtest]
    fn test_build_huffman_table_two_levels() -> Result<()> {
        const ROOT_BITS: c_int = 1;
        const NUM_SYMBOLS: usize = 3;
        let code_lengths: [c_int; NUM_SYMBOLS] = [1, 2, 2];
        let mut table: [HuffmanCode; 4] = unsafe { mem::zeroed() };
        let mut sorted: [u16; NUM_SYMBOLS] = [0; NUM_SYMBOLS];
        // SAFETY: Local stack arrays satisfy all `build_huffman_table` pointer and size contracts.
        let total_size = unsafe {
            build_huffman_table(
                table.as_mut_ptr(),
                ROOT_BITS,
                code_lengths.as_ptr(),
                NUM_SYMBOLS as c_int,
                sorted.as_mut_ptr(),
            )
        };
        verify_that!(total_size, eq(4))?;
        verify_that!(table[0].bits, eq(1))?;
        verify_that!(table[0].value, eq(0))?;
        verify_that!(table[1].bits, eq((ROOT_BITS + 1) as u8))?; // 1 extra bit for 2nd level
        verify_that!(table[1].value, eq(1))?; // offset = table_start(2) - current(1) = 1
        verify_that!(table[2].bits, eq(1))?; // 2-1=1 bit in 2nd table
        verify_that!(table[2].value, eq(1))?; // symbol 1
        verify_that!(table[3].bits, eq(1))?; // 2-1=1 bit in 2nd table
        verify_that!(table[3].value, eq(2))?; // symbol 2
        Ok(())
    }

    #[gtest]
    fn test_vp8l_build_huffman_table_simple() -> Result<()> {
        const LEN: usize = 2;
        const ROOT_BITS: c_int = 1;
        let code_lengths: [c_int; LEN] = [1, 1];
        let mut tables: HuffmanTables = unsafe { mem::zeroed() };
        let result = vp8l_huffman_tables_allocate(/* max_table_size= */ 1024, &mut tables);
        verify_that!(result, eq(1))?;
        // SAFETY: `tables` was initialized by `vp8l_huffman_tables_allocate`, `ROOT_BITS` is in
        // `1..=MAX_ALLOWED_CODE_LENGTH`, and `code_lengths` has `LEN` initialized elements.
        let total_size = unsafe {
            vp8l_build_huffman_table(
                &mut tables,
                ROOT_BITS,
                code_lengths.as_ptr(),
                /* num_symbols= */ LEN as c_int,
            )
        };
        verify_that!(total_size, eq(1 << ROOT_BITS))?;
        let table = tables.root.start;
        verify_that!(unsafe { (*table.add(0)).bits }, eq(1))?;
        verify_that!(unsafe { (*table.add(0)).value }, eq(0))?;
        verify_that!(unsafe { (*table.add(1)).bits }, eq(1))?;
        verify_that!(unsafe { (*table.add(1)).value }, eq(1))?;
        vp8l_huffman_tables_deallocate(&mut tables);
        Ok(())
    }

    #[gtest]
    fn test_huffman_tables_ensure_capacity() -> Result<()> {
        let mut tables: HuffmanTables = unsafe { mem::zeroed() };
        let tables_ptr: *mut HuffmanTables = &raw mut tables;
        verify_that!(vp8l_huffman_tables_allocate(8, tables_ptr), eq(1))?;
        // Exact remaining capacity (8) must not allocate a new segment.
        verify_that!(unsafe { vp8l_huffman_tables_ensure_capacity(8, tables_ptr) }, eq(1))?;
        verify_that!(unsafe { (*tables_ptr).root.next.is_null() }, eq(true))?;
        unsafe {
            (*(*tables_ptr).curr_segment).curr_table =
                (*(*tables_ptr).curr_segment).curr_table.add(8);
        }
        // Requesting 1 more past capacity allocates a new segment.
        verify_that!(unsafe { vp8l_huffman_tables_ensure_capacity(1, tables_ptr) }, eq(1))?;
        verify_that!(unsafe { !(*tables_ptr).root.next.is_null() }, eq(true))?;
        verify_that!(
            unsafe { (*tables_ptr).curr_segment },
            eq(unsafe { (*tables_ptr).root.next })
        )?;
        vp8l_huffman_tables_deallocate(tables_ptr);
        Ok(())
    }
}
